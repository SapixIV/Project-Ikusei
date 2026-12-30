import argparse
import json
import math
import shutil
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

TIER_ARCH = {
    "tane": {
        "name": "Tane",
        "heretic_dir": "Tane-Heretic-Gemma-4-E2B",
        "upcycled_dir": "Tane-Upcycled-Gemma-4-9B-A3B-PLE",
        "num_layers": 35,
        "hidden_size": 1536,
        "shared_intermediate": 6144,
        "expert_intermediate": 768,
        "num_routed_experts": 32,
        "num_experts_per_tok": 4,
        "num_mtp_heads": 2,
        "min_disk_gb": 20,
    },
    "naegi": {
        "name": "Naegi",
        "heretic_dir": "Naegi-Heretic-Gemma-4-E4B",
        "upcycled_dir": "Naegi-Upcycled-Gemma-4-21B-A6B-PLE",
        "num_layers": 42,
        "hidden_size": 2560,
        "shared_intermediate": 10240,
        "expert_intermediate": 1280,
        "num_routed_experts": 32,
        "num_experts_per_tok": 4,
        "num_mtp_heads": 2,
        "min_disk_gb": 45,
    },
    "jumoku": {
        "name": "Jumoku",
        "heretic_dir": "Jumoku-Heretic-Gemma-4-12B",
        "upcycled_dir": "Jumoku-Upcycled-Gemma-4-46B-A15B",
        "num_layers": 48,
        "hidden_size": 3840,
        "shared_intermediate": 15360,
        "expert_intermediate": 1920,
        "num_routed_experts": 32,
        "num_experts_per_tok": 4,
        "num_mtp_heads": 2,
        "min_disk_gb": 95,
    },
    "sakura": {
        "name": "Sakura",
        "heretic_dir": "Sakura-Heretic-Gemma-4-31B",
        "upcycled_dir": "Sakura-Upcycled-Gemma-4-114B-A39B",
        "num_layers": 60,
        "hidden_size": 5376,
        "shared_intermediate": 21504,
        "expert_intermediate": 2688,
        "num_routed_experts": 32,
        "num_experts_per_tok": 4,
        "num_mtp_heads": 2,
        "min_disk_gb": 235,
    },
}


def is_upcycled_ready(out_dir: Path) -> bool:
    shards = sorted(out_dir.glob("model-*.safetensors")) if out_dir.exists() else []
    has_index = (out_dir / "model.safetensors.index.json").exists() if len(shards) > 1 else True
    return (
        out_dir.exists()
        and (out_dir / "ikusei_moe_config.json").exists()
        and bool(shards)
        and has_index
    )


def preflight_check(tier: str, work_dir: Path) -> bool:
    spec = TIER_ARCH[tier]
    heretic_path = work_dir / spec["heretic_dir"]
    failures = []

    if not heretic_path.exists():
        failures.append(
            f"Missing Stage 1 Heretic directory: {heretic_path} "
            f"(run `prepare_heretic_base.py --tier {tier}` first)"
        )
    else:
        if not (heretic_path / "config.json").exists():
            failures.append(f"Missing config.json in {heretic_path}")
        if not list(heretic_path.glob("*.safetensors")):
            failures.append(f"No .safetensors shards found in {heretic_path}")

    if (
        spec["shared_intermediate"] % 8 != 0
        or spec["shared_intermediate"] // 8 != spec["expert_intermediate"]
    ):
        failures.append(
            f"Dimension mismatch in TIER_ARCH['{tier}']: "
            f"expert_intermediate must equal shared_intermediate // 8."
        )

    work_dir.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(work_dir).free / (1024**3)
    if free_gb < spec["min_disk_gb"]:
        failures.append(
            f"Insufficient disk space at '{work_dir}': "
            f"{free_gb:.1f} GB free, need >= {spec['min_disk_gb']} GB."
        )

    if failures:
        print("=" * 72)
        print(f"UPCYCLE PREFLIGHT FAILED ({len(failures)} issue(s)) — Halting:")
        for f in failures:
            print("  - " + f)
        print("=" * 72)
        return False
    return True


def slice_and_perturb_experts(
    weight: torch.Tensor,
    num_experts: int,
    expert_dim: int,
    is_down_proj: bool,
    gen: torch.Generator,
) -> list[torch.Tensor]:
    full_dim = weight.shape[1] if is_down_proj else weight.shape[0]
    experts = []
    for e in range(num_experts):
        start = (e * expert_dim) % full_dim
        end = start + expert_dim
        if is_down_proj:
            w_slice = weight[:, start:end].clone() * 0.25
        else:
            w_slice = weight[start:end, :].clone()

        noise = torch.randn(w_slice.shape, generator=gen, dtype=torch.float32) * 0.002
        w_slice = (w_slice.float() + noise).to(weight.dtype)
        experts.append(w_slice)
    return experts


def write_safetensors_index(out_dir: Path, pattern: str = "model-*.safetensors") -> Path | None:
    out_dir = Path(out_dir)
    shards = sorted(out_dir.glob(pattern))
    if not shards:
        return None

    weight_map: dict[str, str] = {}
    total_size = 0

    for shard in shards:
        total_size += shard.stat().st_size
        with safe_open(shard, framework="pt", device="cpu") as f:
            for key in f.keys():
                if key in weight_map:
                    raise ValueError(
                        f"Duplicate tensor key '{key}' across shards in {out_dir}"
                    )
                weight_map[key] = shard.name

    index_payload = {
        "metadata": {"total_size": total_size},
        "weight_map": weight_map,
    }
    index_path = out_dir / "model.safetensors.index.json"
    index_path.write_text(json.dumps(index_payload, indent=2), encoding="utf-8")
    print(
        f"  Wrote {index_path.name} "
        f"({len(weight_map)} tensors across {len(shards)} shards)"
    )
    return index_path


def upcycle_tier(tier: str, work_dir: Path) -> Path:
    spec = TIER_ARCH[tier]
    heretic_path = work_dir / spec["heretic_dir"]
    out_dir = work_dir / spec["upcycled_dir"]

    if is_upcycled_ready(out_dir):
        print(f"[SKIP] Upcycled MoE checkpoint already exists at: {out_dir}")
        return out_dir

    if not preflight_check(tier, work_dir):
        sys.exit(1)

    print(f"\n=== Stage 2: Native Gemma 4 Sparse MoE + MTP Upcycling ({spec['name']}) ===")
    out_dir.mkdir(parents=True, exist_ok=True)

    for cfg_file in heretic_path.glob("*"):
        if cfg_file.is_file() and not cfg_file.name.endswith(
            (".safetensors", "config.json")
        ):
            shutil.copy2(cfg_file, out_dir / cfg_file.name)

    hf_cfg = json.loads((heretic_path / "config.json").read_text(encoding="utf-8"))
    text_cfg = hf_cfg.get("text_config", hf_cfg)
    text_cfg["enable_moe_block"] = True
    text_cfg["num_experts"] = spec["num_routed_experts"]
    text_cfg["num_local_experts"] = spec["num_routed_experts"]
    text_cfg["top_k_experts"] = spec["num_experts_per_tok"]
    text_cfg["num_experts_per_tok"] = spec["num_experts_per_tok"]
    text_cfg["expert_intermediate_size"] = spec["expert_intermediate"]
    text_cfg["moe_intermediate_size"] = spec["expert_intermediate"]
    if isinstance(hf_cfg.get("text_config"), dict):
        hf_cfg["text_config"] = text_cfg
    (out_dir / "config.json").write_text(json.dumps(hf_cfg, indent=2), encoding="utf-8")

    gen = torch.Generator().manual_seed(42)
    shard_files = sorted(heretic_path.glob("*.safetensors"))
    out_tensors: dict[str, torch.Tensor] = {}
    shard_idx = 0
    bytes_in_shard = 0
    max_shard_bytes = 4_500_000_000

    def flush_shard() -> None:
        nonlocal out_tensors, shard_idx, bytes_in_shard
        if not out_tensors:
            return
        fname = out_dir / f"model-{shard_idx:05d}.safetensors"
        save_file(out_tensors, str(fname))
        print(f"  Saved {fname.name} ({len(out_tensors)} tensors)")
        out_tensors = {}
        bytes_in_shard = 0
        shard_idx += 1

    def add_tensor(k: str, t: torch.Tensor) -> None:
        nonlocal bytes_in_shard
        out_tensors[k] = t.contiguous()
        bytes_in_shard += t.numel() * t.element_size()
        if bytes_in_shard >= max_shard_bytes:
            flush_shard()

    pending_experts: dict[str, dict[str, list[torch.Tensor]]] = {}

    def maybe_flush_layer_experts(layer_prefix: str) -> None:
        bucket = pending_experts.get(layer_prefix)
        if not bucket:
            return
        if {"gate_proj", "up_proj", "down_proj"}.issubset(bucket.keys()):
            gate_stack = torch.stack(bucket["gate_proj"], dim=0)
            up_stack = torch.stack(bucket["up_proj"], dim=0)
            gate_up = torch.cat([gate_stack, up_stack], dim=1).contiguous()
            down_stack = torch.stack(bucket["down_proj"], dim=0).contiguous()

            expected_gate_up = (
                spec["num_routed_experts"],
                2 * spec["expert_intermediate"],
                spec["hidden_size"],
            )
            expected_down = (
                spec["num_routed_experts"],
                spec["hidden_size"],
                spec["expert_intermediate"],
            )
            if gate_up.shape != expected_gate_up:
                raise ValueError(
                    f"Unexpected gate_up_proj shape for {layer_prefix}: "
                    f"{tuple(gate_up.shape)} != {expected_gate_up}"
                )
            if down_stack.shape != expected_down:
                raise ValueError(
                    f"Unexpected down_proj shape for {layer_prefix}: "
                    f"{tuple(down_stack.shape)} != {expected_down}"
                )

            add_tensor(f"{layer_prefix}.experts.gate_up_proj", gate_up)
            add_tensor(f"{layer_prefix}.experts.down_proj", down_stack)
            del pending_experts[layer_prefix]

    embed_weight = None

    for sf in shard_files:
        print(f"Processing {sf.name}...")
        weights = load_file(str(sf), device="cpu")
        for key, tensor in weights.items():
            if key.endswith("embed_tokens.weight"):
                embed_weight = tensor

            add_tensor(key, tensor)

            if key.endswith(".post_feedforward_layernorm.weight"):
                layer_prefix = key.rsplit(".post_feedforward_layernorm.weight", 1)[0]
                add_tensor(
                    f"{layer_prefix}.post_feedforward_layernorm_1.weight",
                    tensor.clone(),
                )
                add_tensor(
                    f"{layer_prefix}.post_feedforward_layernorm_2.weight",
                    tensor.clone(),
                )
                add_tensor(
                    f"{layer_prefix}.pre_feedforward_layernorm_2.weight",
                    tensor.clone(),
                )

            if (
                ".mlp.gate_proj.weight" in key
                or ".mlp.up_proj.weight" in key
                or ".mlp.down_proj.weight" in key
            ):
                proj_name = key.split(".mlp.")[-1]
                layer_prefix = key.split(".mlp.")[0]
                proj_key = proj_name.removesuffix(".weight")

                is_down = proj_name.startswith("down_proj")
                expert_slices = slice_and_perturb_experts(
                    tensor,
                    spec["num_routed_experts"],
                    spec["expert_intermediate"],
                    is_down,
                    gen,
                )

                bucket = pending_experts.setdefault(layer_prefix, {})
                bucket[proj_key] = expert_slices
                maybe_flush_layer_experts(layer_prefix)

                if proj_name == "gate_proj.weight":
                    router_w = (
                        torch.randn(
                            (spec["num_routed_experts"], spec["hidden_size"]),
                            generator=gen,
                            dtype=torch.float32,
                        )
                        * (1.0 / math.sqrt(spec["hidden_size"]))
                    )
                    add_tensor(
                        f"{layer_prefix}.router.proj.weight",
                        router_w.to(tensor.dtype),
                    )
                    add_tensor(
                        f"{layer_prefix}.router.scale",
                        torch.ones(spec["hidden_size"], dtype=tensor.dtype),
                    )
                    add_tensor(
                        f"{layer_prefix}.router.per_expert_scale",
                        torch.ones(spec["num_routed_experts"], dtype=tensor.dtype),
                    )

    if pending_experts:
        incomplete = sorted(pending_experts.keys())
        print(
            f"[WARN] Incomplete MLP projection sets for layers: {incomplete}",
            file=sys.stderr,
        )

    ref_dtype = embed_weight.dtype if embed_weight is not None else torch.bfloat16
    for h_idx in range(spec["num_mtp_heads"]):
        mtp_proj = torch.eye(spec["hidden_size"], dtype=torch.float32)
        mtp_noise = (
            torch.randn((spec["hidden_size"], spec["hidden_size"]), generator=gen)
            * 0.005
        )
        add_tensor(
            f"model.mtp_heads.{h_idx}.proj.weight",
            (mtp_proj + mtp_noise).to(ref_dtype),
        )
        add_tensor(
            f"model.mtp_heads.{h_idx}.norm.weight",
            torch.ones(spec["hidden_size"], dtype=ref_dtype),
        )

    flush_shard()
    write_safetensors_index(out_dir)

    manifest = {
        **spec,
        "router_aux_loss_coef": 0.015,
        "router_z_loss_coef": 0.001,
        "mtp_loss_weight": 0.2,
    }
    (out_dir / "ikusei_moe_config.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(f"[DONE] Native Gemma 4 MoE + MTP skeleton saved to {out_dir}")
    return out_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tier", choices=TIER_ARCH.keys(), required=False)
    parser.add_argument("--work-dir", type=Path, default=Path("./checkpoints"))
    parser.add_argument(
        "--reindex-dir",
        type=Path,
        default=None,
        help="Write model.safetensors.index.json for an existing checkpoint directory and exit.",
    )
    args = parser.parse_args()

    if args.reindex_dir is not None:
        write_safetensors_index(args.reindex_dir)
        sys.exit(0)

    if args.tier is None:
        parser.error("--tier is required unless --reindex-dir is set.")

    upcycle_tier(args.tier, args.work_dir)
