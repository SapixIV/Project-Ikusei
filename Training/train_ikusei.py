import argparse
import io
import json
import math
import os
import shutil
import sys
from pathlib import Path

import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from PIL import Image
from torch.utils.data import DataLoader, IterableDataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoProcessor, get_cosine_schedule_with_warmup

VARIANT_DATASETS = {
    "maia": "Project-Ikusei/Project-Ikusei-MAIA-Mix",
    "archivist": "Project-Ikusei/Project-Ikusei-Archivist-Mix",
    "playwright": "Project-Ikusei/Project-Ikusei-Playwright-Mix",
}

TIER_UPCYCLED = {
    "tane": ("Tane", "Tane-Upcycled-Gemma-4-9B-A3B-PLE", "Gemma-4-9B-A3B-PLE-QAT", 28.0),
    "naegi": ("Naegi", "Naegi-Upcycled-Gemma-4-21B-A6B-PLE", "Gemma-4-21B-A6B-PLE-QAT", 95.0),
    "jumoku": ("Jumoku", "Jumoku-Upcycled-Gemma-4-46B-A15B", "Gemma-4-46B-A15B-QAT", 210.0),
    "sakura": ("Sakura", "Sakura-Upcycled-Gemma-4-114B-A39B", "Gemma-4-114B-A39B-QAT", 500.0),
}

def preflight_check(args) -> bool:
    failures = []
    _, upcycled_dir_name, _, min_vram_full = TIER_UPCYCLED[args.tier]
    upcycled_path = args.work_dir / upcycled_dir_name

    # 1. Verify Stage 2 Upcycled checkpoint
    if not upcycled_path.exists():
        failures.append(f"Missing upcycled checkpoint: {upcycled_path} (run `upcycle_moe.py --tier {args.tier}` first)")
    else:
        if not (upcycled_path / "ikusei_moe_config.json").exists():
            failures.append(f"Missing ikusei_moe_config.json in {upcycled_path}")
        if not list(upcycled_path.glob("*.safetensors")):
            failures.append(f"No .safetensors shards found in {upcycled_path}")

    # 2. Verify dataset availability (local folder or HF repo)
    ds_repo = VARIANT_DATASETS[args.variant]
    local_ds = args.data_dir / ds_repo.split("/")[-1] / "data"
    if local_ds.exists():
        for split in ("train", "qat", "verify"):
            if not list(local_ds.glob(f"{split}-*.parquet")):
                failures.append(f"Missing {split}-*.parquet shards in {local_ds}")
    else:
        print(f"[INFO] Local dataset not at {local_ds}; will download {ds_repo} during setup.")

    # 3. Verify GPU VRAM & required libraries for selected mode
    if not torch.cuda.is_available():
        failures.append("No CUDA GPU detected; training requires GPU acceleration.")
    else:
        total_vram = sum(torch.cuda.get_device_properties(i).total_memory for i in range(torch.cuda.device_count())) / (1024**3)
        req_vram = 28.0 if args.mode == "kaggle" else min_vram_full
        if total_vram < req_vram:
            failures.append(f"Insufficient VRAM for tier='{args.tier}' mode='{args.mode}': {total_vram:.1f} GB detected, need >= {req_vram:.1f} GB.")

    for pkg in ("peft", "bitsandbytes", "torchao"):
        try:
            __import__(pkg)
        except ImportError:
            failures.append(f"Missing required Python package: `{pkg}` (install via `pip install {pkg}`).")

    if failures:
        print("=" * 72)
        print(f"TRAINING PREFLIGHT FAILED ({len(failures)} issue(s)) — Halting:")
        for f in failures:
            print("  - " + f)
        print("=" * 72)
        return False
    return True

class IkuseiParquetStream(IterableDataset):
    """Streams messages + JPEG bytes from Parquet shards and formats via Gemma 4 AutoProcessor."""
    def __init__(self, shard_paths: list[Path], processor, max_length: int):
        self.shard_paths = sorted(shard_paths)
        self.processor = processor
        self.max_length = max_length

    def __iter__(self):
        for path in self.shard_paths:
            pf = pq.ParquetFile(path)
            for batch in pf.iter_batches(batch_size=32, columns=["messages", "images", "num_tokens"]):
                data = batch.to_pydict()
                for msgs, img_bytes_list, n_tok in zip(data["messages"], data["images"], data["num_tokens"]):
                    pil_images = []
                    for b in img_bytes_list:
                        try:
                            pil_images.append(Image.open(io.BytesIO(b)).convert("RGB"))
                        except Exception:
                            continue

                    # Insert image placeholders into first user turn if images are attached
                    formatted_msgs = []
                    img_cursor = 0
                    for m in msgs:
                        if m["role"] == "user" and img_cursor < len(pil_images):
                            content_blocks = [{"type": "image"} for _ in range(len(pil_images) - img_cursor)]
                            content_blocks.append({"type": "text", "text": m["content"]})
                            formatted_msgs.append({"role": "user", "content": content_blocks})
                            img_cursor = len(pil_images)
                        else:
                            formatted_msgs.append({"role": m["role"], "content": [{"type": "text", "text": m["content"]}]})

                    text = self.processor.apply_chat_template(formatted_msgs, tokenize=False, add_generation_prompt=False)
                    inputs = self.processor(
                        text=text,
                        images=pil_images if pil_images else None,
                        return_tensors="pt",
                        truncation=True,
                        max_length=self.max_length,
                    )
                    item = {k: v.squeeze(0) for k, v in inputs.items()}
                    item["labels"] = item["input_ids"].clone()
                    item["approx_tokens"] = int(min(n_tok, self.max_length))
                    yield item

def compute_ikusei_loss(outputs, labels: torch.Tensor, moe_cfg: dict) -> tuple[torch.Tensor, dict]:
    """Combines standard LM cross-entropy + router load-balancing/z-loss + Multi-Token Prediction (MTP) loss."""
    lm_loss = outputs.loss
    aux_loss = getattr(outputs, "aux_loss", None)
    if aux_loss is None:
        aux_loss = torch.tensor(0.0, device=lm_loss.device, dtype=lm_loss.dtype)

    # Multi-Token Prediction auxiliary objective across future horizons (t+2, t+3)
    mtp_loss = torch.tensor(0.0, device=lm_loss.device, dtype=lm_loss.dtype)
    if hasattr(outputs, "logits") and outputs.logits is not None and moe_cfg.get("num_mtp_heads", 0) > 0:
        logits = outputs.logits
        for h_idx in range(moe_cfg["num_mtp_heads"]):
            shift = h_idx + 2
            if logits.size(1) > shift:
                shift_logits = logits[:, :-shift, :].contiguous()
                shift_labels = labels[:, shift:].contiguous()
                mtp_loss = mtp_loss + F.cross_entropy(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1),
                    ignore_index=-100,
                )
        mtp_loss = mtp_loss / moe_cfg["num_mtp_heads"]

    total = lm_loss + (moe_cfg["router_aux_loss_coef"] * aux_loss) + (moe_cfg["mtp_loss_weight"] * mtp_loss)
    metrics = {"lm": lm_loss.item(), "aux": aux_loss.item(), "mtp": mtp_loss.item()}
    return total, metrics

def configure_phase1_trainable(model: nn.Module):
    """Phase 1 (0 -> 20M tokens): Freeze dense backbone & vision tower; train routed experts, router & MTP heads."""
    for name, param in model.named_parameters():
        is_moe_or_mtp = any(k in name for k in (".experts.", ".router.", "mtp_heads", "post_feedforward_layernorm_2"))
        param.requires_grad = is_moe_or_mtp

def configure_phase2_trainable(model: nn.Module, mode: str):
    """Phase 2 (20M -> 60M tokens): LoRA attention/shared in Kaggle mode; full differential LR in RunPod mode."""
    if mode == "kaggle":
        from peft import LoraConfig, get_peft_model
        lora_cfg = LoraConfig(
            r=32,
            lora_alpha=64,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            exclude_modules=[".*experts.*", ".*router.*", ".*vision.*", ".*audio.*"],
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_cfg)
        for name, param in model.named_parameters():
            if any(k in name for k in (".experts.", ".router.", "mtp_heads")):
                param.requires_grad = True
        return model

    # Full-parameter unfreeze (RunPod H100 mode)
    for name, param in model.named_parameters():
        if "vision_tower" in name or "audio_tower" in name:
            param.requires_grad = False  # Keep multimodal encoders stable
        else:
            param.requires_grad = True
    return model

def build_optimizer(model: nn.Module, mode: str, expert_lr: float, backbone_lr: float):
    import bitsandbytes as bnb
    expert_params, backbone_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if any(k in name for k in (".experts.", ".router.", "mtp_heads")):
            expert_params.append(p)
        else:
            backbone_params.append(p)

    param_groups = [
        {"params": expert_params, "lr": expert_lr},
        {"params": backbone_params, "lr": backbone_lr},
    ]
    if mode == "kaggle":
        return bnb.optim.PagedAdamW8bit(param_groups, weight_decay=0.01)
    return torch.optim.AdamW(param_groups, weight_decay=0.01, fused=True)

def save_rolling_checkpoint(model: nn.Module, processor, ckpt_root: Path, tag: str, keep_last: int = 2):
    out = ckpt_root / f"ckpt-{tag}"
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    processor.save_pretrained(out)
    print(f"  [CKPT] Saved checkpoint: {out}")

    existing = sorted(ckpt_root.glob("ckpt-*"), key=os.path.getmtime)
    while len(existing) > keep_last:
        oldest = existing.pop(0)
        shutil.rmtree(oldest, ignore_errors=True)

def run_token_stage(
    model: nn.Module,
    loader: DataLoader,
    optimizer,
    scheduler,
    moe_cfg: dict,
    target_tokens: int,
    grad_accum: int,
    use_fp16: bool,
    ckpt_root: Path,
    stage_name: str,
    processor,
):
    model.train()
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)
    amp_dtype = torch.float16 if use_fp16 else torch.bfloat16

    processed_tokens = 0
    step = 0
    next_ckpt_tokens = 15_000_000
    optimizer.zero_grad(set_to_none=True)

    pbar = tqdm(total=target_tokens, desc=stage_name, unit="tok")
    for batch in loader:
        if processed_tokens >= target_tokens:
            break

        approx_tok = int(batch.pop("approx_tokens").sum().item())
        batch = {k: v.to("cuda", non_blocking=True) for k, v in batch.items()}

        with torch.amp.autocast("cuda", dtype=amp_dtype):
            outputs = model(**batch)
            loss, metrics = compute_ikusei_loss(outputs, batch["labels"], moe_cfg)
            loss = loss / grad_accum

        scaler.scale(loss).backward()
        step += 1

        if step % grad_accum == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

        processed_tokens += approx_tok
        pbar.update(min(approx_tok, max(0, target_tokens - (processed_tokens - approx_tok))))
        if step % 25 == 0:
            pbar.set_postfix(lm=f"{metrics['lm']:.3f}", aux=f"{metrics['aux']:.3f}", mtp=f"{metrics['mtp']:.3f}")

        if processed_tokens >= next_ckpt_tokens:
            save_rolling_checkpoint(model, processor, ckpt_root, f"{stage_name}-{processed_tokens // 1_000_000}M")
            next_ckpt_tokens += 15_000_000

    pbar.close()

@torch.no_grad()
def run_verification_pass(model: nn.Module, loader: DataLoader, moe_cfg: dict, target_tokens: int, use_fp16: bool):
    model.eval()
    amp_dtype = torch.float16 if use_fp16 else torch.bfloat16
    total_lm, total_mtp, batches, seen_tokens = 0.0, 0.0, 0, 0

    for batch in tqdm(loader, desc="Stage 3c: Verification (10M)", unit="batch"):
        if seen_tokens >= target_tokens:
            break
        seen_tokens += int(batch.pop("approx_tokens").sum().item())
        batch = {k: v.to("cuda", non_blocking=True) for k, v in batch.items()}
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            outputs = model(**batch)
            _, metrics = compute_ikusei_loss(outputs, batch["labels"], moe_cfg)
        total_lm += metrics["lm"]
        total_mtp += metrics["mtp"]
        batches += 1

    avg_lm = total_lm / max(1, batches)
    ppl = math.exp(min(avg_lm, 20.0))
    print(f"\n[VERIFY SUMMARY] Avg LM Loss: {avg_lm:.4f} | Perplexity: {ppl:.2f} | Avg MTP Loss: {total_mtp / max(1, batches):.4f}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tier", choices=TIER_UPCYCLED.keys(), required=True)
    parser.add_argument("--variant", choices=VARIANT_DATASETS.keys(), required=True)
    parser.add_argument("--mode", choices=["kaggle", "full"], default="kaggle")
    parser.add_argument("--work-dir", type=Path, default=Path("./checkpoints"))
    parser.add_argument("--data-dir", type=Path, default=Path("../Datasets"))
    parser.add_argument("--grad-accum", type=int, default=16)
    args = parser.parse_args()

    if not preflight_check(args):
        sys.exit(1)

    tier_name, upcycled_dir_name, arch_suffix, _ = TIER_UPCYCLED[args.tier]
    upcycled_path = args.work_dir / upcycled_dir_name
    moe_cfg = json.loads((upcycled_path / "ikusei_moe_config.json").read_text(encoding="utf-8"))
    final_name = f"{tier_name}-{args.variant.upper() if args.variant == 'maia' else args.variant.capitalize()}-{arch_suffix}"
    ckpt_root = args.work_dir / f"runs_{final_name}"

    # Resolve dataset Parquet shards
    ds_repo = VARIANT_DATASETS[args.variant]
    local_ds = args.data_dir / ds_repo.split("/")[-1] / "data"
    if not local_ds.exists():
        dl_root = args.data_dir / ds_repo.split("/")[-1]
        snapshot_download(repo_id=ds_repo, repo_type="dataset", local_dir=str(dl_root))
        local_ds = dl_root / "data"

    use_fp16 = args.mode == "kaggle"
    dtype = torch.float16 if use_fp16 else torch.bfloat16
    max_seq = 4096 if args.mode == "kaggle" else 16384

    print(f"\nLoading upcycled model: {upcycled_path} (dtype={dtype}, max_seq={max_seq})")
    processor = AutoProcessor.from_pretrained(str(upcycled_path))
    model = AutoModelForCausalLM.from_pretrained(
        str(upcycled_path),
        torch_dtype=dtype,
        device_map="auto" if args.mode == "kaggle" else None,
    )
    model.gradient_checkpointing_enable()

    train_ds = IkuseiParquetStream(list(local_ds.glob("train-*.parquet")), processor, max_seq)
    qat_ds = IkuseiParquetStream(list(local_ds.glob("qat-*.parquet")), processor, max_seq)
    verify_ds = IkuseiParquetStream(list(local_ds.glob("verify-*.parquet")), processor, max_seq)

    train_loader = DataLoader(train_ds, batch_size=1)
    qat_loader = DataLoader(qat_ds, batch_size=1)
    verify_loader = DataLoader(verify_ds, batch_size=1)

    # --- Phase 1: Router, 32 Routed Experts & MTP Warmup (20M tokens) ---
    print("\n=== Phase 1: Router & Expert Warmup (20M Tokens) ===")
    configure_phase1_trainable(model)
    opt1 = build_optimizer(model, args.mode, expert_lr=1.5e-4, backbone_lr=0.0)
    sched1 = get_cosine_schedule_with_warmup(opt1, num_warmup_steps=100, num_training_steps=2000)
    run_token_stage(model, train_loader, opt1, sched1, moe_cfg, 20_000_000, args.grad_accum, use_fp16, ckpt_root, "phase1", processor)
    del opt1, sched1
    torch.cuda.empty_cache()

    # --- Phase 2: Full Unfreeze / LoRA Attention Adaptation (40M tokens) ---
    print(f"\n=== Phase 2: Domain & Attention Adaptation (40M Tokens | mode={args.mode}) ===")
    model = configure_phase2_trainable(model, args.mode)
    opt2 = build_optimizer(model, args.mode, expert_lr=5e-5, backbone_lr=1e-5)
    sched2 = get_cosine_schedule_with_warmup(opt2, num_warmup_steps=100, num_training_steps=4000)
    run_token_stage(model, train_loader, opt2, sched2, moe_cfg, 40_000_000, args.grad_accum, use_fp16, ckpt_root, "phase2", processor)
    del opt2, sched2
    torch.cuda.empty_cache()

    if args.mode == "kaggle" and hasattr(model, "merge_and_unload"):
        print("[MERGE] Folding Phase 2 LoRA adapters into base weights before 4-bit QAT...")
        model = model.merge_and_unload()

    # --- Phase 3: 4-Bit Quantization-Aware Training (15M tokens) ---
    print("\n=== Phase 3: 4-Bit Quantization-Aware Training (15M Tokens) ===")
    from torchao.quantization.prototype.qat import Int4WeightOnlyQATQuantizer
    qat_quantizer = Int4WeightOnlyQATQuantizer(groupsize=128)
    model = qat_quantizer.prepare(model)
    for name, p in model.named_parameters():
        if "vision_tower" in name or "audio_tower" in name:
            p.requires_grad = False
        elif args.mode == "kaggle":
            p.requires_grad = any(k in name for k in (".experts.", ".router.", "mtp_heads"))
        else:
            p.requires_grad = True


    opt3 = build_optimizer(model, args.mode, expert_lr=5e-6, backbone_lr=2e-6)
    sched3 = get_cosine_schedule_with_warmup(opt3, num_warmup_steps=50, num_training_steps=1500)
    run_token_stage(model, qat_loader, opt3, sched3, moe_cfg, 15_000_000, args.grad_accum, use_fp16, ckpt_root, "qat", processor)
    model = qat_quantizer.convert(model)

    # --- Phase 4: Disjoint Verification Pass (10M tokens) ---
    run_verification_pass(model, verify_loader, moe_cfg, 10_000_000, use_fp16)

    final_out = args.work_dir / final_name
    final_out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(final_out)
    processor.save_pretrained(final_out)
    print(f"\n[COMPLETE] Final QAT-calibrated model saved to: {final_out}")

if __name__ == "__main__":
    main()

