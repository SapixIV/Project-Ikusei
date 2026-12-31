import argparse
import datetime
import gc
import inspect
import io
import json
import math
import os
import shutil
import sys
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import pyarrow.parquet as pq
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from PIL import Image
from safetensors import safe_open
from torch.distributed.fsdp import (
    CPUOffload,
    FullStateDictConfig,
    FullyShardedDataParallel as FSDP,
    MixedPrecision,
    ShardingStrategy,
    StateDictType,
)
from torch.distributed.fsdp.sharded_grad_scaler import ShardedGradScaler
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from torch.utils.data import DataLoader, IterableDataset
from tqdm import tqdm
from transformers import (
    AutoConfig,
    AutoImageProcessor,
    AutoModelForCausalLM,
    AutoProcessor,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)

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

BASE_REPO_BY_TIER = {
    "tane": "google/gemma-4-E2B-it",
    "naegi": "google/gemma-4-E4B-it",
    "jumoku": "google/gemma-4-12B-it",
    "sakura": "google/gemma-4-31B-it",
}

PHASE_ORDER = {"phase1": 1, "phase2": 2, "qat": 3}


def _mem_available_gib() -> float | None:
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    kb = float(line.split()[1])
                    return kb / (1024**2)
    except Exception:
        return None
    return None


def _log_mem_breadcrumb(stage: str, rank: int, is_main: bool = True):
    avail = _mem_available_gib()
    mem_str = f"{avail:.1f} GiB" if avail is not None else "unknown"
    if is_main or (avail is not None and avail < 16.0):
        print(f"[MEM r{rank}] {stage}: MemAvailable={mem_str}", flush=True)


def _release_memory(device: torch.device | None = None):
    gc.collect()
    if device is not None and device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif torch.cuda.is_available():
        torch.cuda.empty_cache()


def _unwrap_fsdp_to_cpu_state(model: nn.Module, is_main: bool) -> tuple[nn.Module, dict | None]:
    if not isinstance(model, FSDP):
        return model, None
    save_policy = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
    with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, save_policy):
        sd = model.state_dict() if is_main else None
        base = model.module
    return base, sd


@dataclass
class ProcessorBundle:
    processor: object
    tokenizer: object
    image_processor: object | None = None
    audio_processor: object | None = None
    video_processor: object | None = None
    supports_images: bool = False
    supports_audio: bool = False
    supports_video: bool = False

    def apply_chat_template(self, messages, tokenize: bool = False, add_generation_prompt: bool = False):
        target = self.processor if hasattr(self.processor, "apply_chat_template") else self.tokenizer
        if hasattr(target, "apply_chat_template"):
            return target.apply_chat_template(
                messages, tokenize=tokenize, add_generation_prompt=add_generation_prompt
            )
        return "\n".join(f"{m['role']}: {m['content']}" for m in messages)

    def __call__(self, *args, **kwargs):
        if not self.supports_images:
            kwargs.pop("images", None)
        if not self.supports_audio:
            kwargs.pop("audio", None)
        if not self.supports_video:
            kwargs.pop("videos", None)
        return self.processor(*args, **kwargs)


def init_dist_if_needed(backend: str, nccl_timeout_sec: int = 1800) -> tuple[int, int, int, torch.device, bool]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    if backend in ("cuda", "rocm") and torch.cuda.is_available():
        if world_size > 1:
            timeout_sec = max(600, int(nccl_timeout_sec))
            os.environ["TORCH_NCCL_ASYNC_ERROR_HANDLING"] = "1"
            os.environ["TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC"] = str(timeout_sec)
            os.environ["NCCL_TIMEOUT"] = str(timeout_sec)
            os.environ["TORCH_NCCL_BLOCKING_WAIT"] = "0"
            device = torch.device(f"cuda:{local_rank}")
            if not dist.is_initialized():
                pg_timeout = datetime.timedelta(seconds=timeout_sec)
                dist.init_process_group(backend="nccl", device_id=device, timeout=pg_timeout)
            torch.cuda.set_device(local_rank)
            return rank, local_rank, world_size, device, True
        return 0, 0, 1, torch.device("cuda"), False

    if backend == "xla":
        import torch_xla.core.xla_model as xm
        return xm.get_ordinal(), xm.get_ordinal(), xm.xrt_world_size(), xm.xla_device(), False

    return 0, 0, 1, torch.device("cpu"), False


def resolve_device(accelerator: str) -> tuple[str, torch.device]:
    if accelerator == "auto":
        try:
            import torch_xla.core.xla_model as xm
            return "xla", xm.xla_device()
        except Exception:
            pass
        if torch.cuda.is_available():
            backend = "rocm" if getattr(torch.version, "hip", None) else "cuda"
            return backend, torch.device("cuda")
        return "cpu", torch.device("cpu")
    if accelerator == "xla":
        import torch_xla.core.xla_model as xm
        return "xla", xm.xla_device()
    if accelerator in ("cuda", "rocm"):
        return accelerator, torch.device("cuda")
    return "cpu", torch.device("cpu")


def sync_accelerator(backend: str):
    if backend == "xla":
        import torch_xla.core.xla_model as xm
        xm.mark_step()
    elif backend in ("cuda", "rocm") and torch.cuda.is_available():
        torch.cuda.empty_cache()


def _build_image_processor(load_path: Path, proc_cfg: dict, tier: str | None, language_model_only: bool = False):
    if language_model_only:
        return None
    img_cfg = proc_cfg.get("image_processor") if isinstance(proc_cfg, dict) else None
    if isinstance(img_cfg, dict) and img_cfg:
        try:
            return AutoImageProcessor.from_dict(img_cfg)
        except Exception:
            pass
    try:
        from transformers.models.gemma4.image_processing_gemma4 import Gemma4ImageProcessor
        kwargs = {k: v for k, v in (img_cfg or {}).items() if k != "image_processor_type"}
        return Gemma4ImageProcessor(**kwargs)
    except Exception:
        pass
    if tier not in ("tane", "naegi") and (load_path / "preprocessor_config.json").is_file():
        try:
            return AutoImageProcessor.from_pretrained(str(load_path))
        except Exception:
            pass
    return None


def _build_audio_processor(load_path: Path, proc_cfg: dict, tier: str | None):
    audio_cfg = proc_cfg.get("audio_processor") if isinstance(proc_cfg, dict) else None
    for mod_name, cls_name in (
        ("transformers.models.gemma4.processing_gemma4", "Gemma4AudioProcessor"),
        ("transformers.models.gemma4.audio_processing_gemma4", "Gemma4AudioProcessor"),
        ("transformers", "AutoFeatureExtractor"),
    ):
        try:
            mod = __import__(mod_name, fromlist=[cls_name])
            cls = getattr(mod, cls_name, None)
            if cls is None:
                continue
            if cls_name == "AutoFeatureExtractor":
                if isinstance(audio_cfg, dict) and audio_cfg:
                    return cls.from_dict(audio_cfg)
            else:
                kwargs = {k: v for k, v in (audio_cfg or {}).items() if k != "processor_type"}
                return cls(**kwargs)
        except Exception:
            continue
    base_repo = BASE_REPO_BY_TIER.get(tier or "")
    if base_repo:
        try:
            downloaded = hf_hub_download(repo_id=base_repo, filename="processor_config.json")
            base_cfg = json.loads(Path(downloaded).read_text(encoding="utf-8"))
            base_audio = base_cfg.get("audio_processor")
            if isinstance(base_audio, dict):
                from transformers import AutoFeatureExtractor
                return AutoFeatureExtractor.from_dict(base_audio)
        except Exception:
            pass
    return None


def _build_video_processor(load_path: Path, proc_cfg: dict, tier: str | None):
    vid_cfg = proc_cfg.get("video_processor") if isinstance(proc_cfg, dict) else None
    for cls_name in ("AutoVideoProcessor", "BaseVideoProcessor"):
        try:
            mod = __import__("transformers", fromlist=[cls_name])
            cls = getattr(mod, cls_name, None)
            if cls is not None and isinstance(vid_cfg, dict) and vid_cfg and hasattr(cls, "from_dict"):
                return cls.from_dict(vid_cfg)
        except Exception:
            pass
    for mod_name, cls_name in (
        ("transformers.models.gemma4.video_processing_gemma4", "Gemma4VideoProcessor"),
        ("transformers.models.gemma4.processing_gemma4", "Gemma4VideoProcessor"),
    ):
        try:
            mod = __import__(mod_name, fromlist=[cls_name])
            cls = getattr(mod, cls_name, None)
            if cls is not None:
                kwargs = {k: v for k, v in (vid_cfg or {}).items() if k != "video_processor_type"}
                return cls(**kwargs)
        except Exception:
            continue
    base_repo = BASE_REPO_BY_TIER.get(tier or "")
    if base_repo:
        try:
            downloaded = hf_hub_download(repo_id=base_repo, filename="processor_config.json")
            base_cfg = json.loads(Path(downloaded).read_text(encoding="utf-8"))
            base_vid = base_cfg.get("video_processor")
            if isinstance(base_vid, dict):
                mod = __import__("transformers.models.gemma4.video_processing_gemma4", fromlist=["Gemma4VideoProcessor"])
                cls = getattr(mod, "Gemma4VideoProcessor", None)
                if cls is not None:
                    kwargs = {k: v for k, v in base_vid.items() if k != "video_processor_type"}
                    return cls(**kwargs)
        except Exception:
            pass
    return None


def _try_assemble_gemma4_processor(
    tokenizer,
    image_processor,
    audio_processor,
    video_processor,
    proc_cfg: dict,
):
    try:
        from transformers.models.gemma4.processing_gemma4 import Gemma4Processor
    except Exception:
        return None

    sig = inspect.signature(Gemma4Processor.__init__)
    params = sig.parameters
    kwargs = {}

    if "tokenizer" in params and tokenizer is not None:
        kwargs["tokenizer"] = tokenizer
    if "image_processor" in params and image_processor is not None:
        kwargs["image_processor"] = image_processor
    if "feature_extractor" in params and audio_processor is not None:
        kwargs["feature_extractor"] = audio_processor
    if "video_processor" in params and video_processor is not None:
        kwargs["video_processor"] = video_processor
    if "chat_template" in params and "chat_template" in proc_cfg:
        kwargs["chat_template"] = proc_cfg["chat_template"]

    missing = [
        name
        for name, p in params.items()
        if name != "self"
        and p.default is inspect.Parameter.empty
        and p.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
        and name not in kwargs
    ]
    if missing:
        return None

    try:
        return Gemma4Processor(**kwargs)
    except Exception:
        return None


def load_processor_safe(
    load_path: Path,
    tier: str | None = None,
    is_main: bool = True,
    language_model_only: bool = False,
) -> ProcessorBundle:
    tokenizer = AutoTokenizer.from_pretrained(str(load_path))
    proc_cfg_path = load_path / "processor_config.json"
    proc_cfg = json.loads(proc_cfg_path.read_text(encoding="utf-8")) if proc_cfg_path.exists() else {}

    image_processor = _build_image_processor(load_path, proc_cfg, tier, language_model_only=language_model_only)
    audio_processor = None if language_model_only else _build_audio_processor(load_path, proc_cfg, tier)
    video_processor = None if language_model_only else _build_video_processor(load_path, proc_cfg, tier)

    is_unified_edge_gemma4 = tier in ("tane", "naegi")
    if is_unified_edge_gemma4 or language_model_only:
        assembled = _try_assemble_gemma4_processor(
            tokenizer, image_processor, audio_processor, video_processor, proc_cfg
        )
        raw_proc = assembled if assembled is not None else tokenizer
        if is_main:
            mode_tag = "language-model-only" if language_model_only else "processor_config.json"
            print(
                f"[PROC] Loaded Gemma4 processor via {mode_tag} "
                f"(images={image_processor is not None}, audio={audio_processor is not None}, "
                f"video={video_processor is not None})"
            )
        return ProcessorBundle(
            processor=raw_proc,
            tokenizer=tokenizer,
            image_processor=image_processor,
            audio_processor=audio_processor,
            video_processor=video_processor,
            supports_images=image_processor is not None,
            supports_audio=audio_processor is not None,
            supports_video=video_processor is not None,
        )

    try:
        auto_proc = AutoProcessor.from_pretrained(str(load_path))
        img_p = getattr(auto_proc, "image_processor", None) or image_processor
        aud_p = (
            getattr(auto_proc, "audio_processor", None)
            or getattr(auto_proc, "feature_extractor", None)
            or audio_processor
        )
        vid_p = getattr(auto_proc, "video_processor", None) or video_processor
        return ProcessorBundle(
            processor=auto_proc,
            tokenizer=getattr(auto_proc, "tokenizer", tokenizer),
            image_processor=img_p,
            audio_processor=aud_p,
            video_processor=vid_p,
            supports_images=img_p is not None,
            supports_audio=aud_p is not None,
            supports_video=vid_p is not None,
        )
    except Exception as exc:
        assembled = _try_assemble_gemma4_processor(
            tokenizer, image_processor, audio_processor, video_processor, proc_cfg
        )
        if assembled is not None:
            return ProcessorBundle(
                processor=assembled,
                tokenizer=tokenizer,
                image_processor=image_processor,
                audio_processor=audio_processor,
                video_processor=video_processor,
                supports_images=image_processor is not None,
                supports_audio=audio_processor is not None,
                supports_video=video_processor is not None,
            )
        if is_main:
            print(f"[WARN] AutoProcessor fallback to tokenizer ({exc}).")
        return ProcessorBundle(
            processor=tokenizer,
            tokenizer=tokenizer,
            image_processor=None,
            audio_processor=None,
            video_processor=None,
            supports_images=False,
            supports_audio=False,
            supports_video=False,
        )


def save_processor_safe(processor, out_dir: Path):
    bundle = processor if isinstance(processor, ProcessorBundle) else None
    raw = bundle.processor if bundle is not None else processor
    try:
        raw.save_pretrained(out_dir)
    except Exception as exc:
        print(f"[WARN] processor.save_pretrained failed ({exc}); saving tokenizer fallback.")
        tok = bundle.tokenizer if bundle is not None else getattr(raw, "tokenizer", raw)
        if hasattr(tok, "save_pretrained"):
            tok.save_pretrained(out_dir)
    stray = out_dir / "preprocessor_config.json"
    if stray.exists():
        try:
            stray.unlink()
        except Exception:
            pass


def build_max_memory(backend: str, reserve_gib: float = 1.5) -> dict | None:
    if backend not in ("cuda", "rocm") or not torch.cuda.is_available():
        return None
    env_cap = os.environ.get("IKUSEI_GPU_MAX_MEM_GIB")
    max_mem = {}
    for i in range(torch.cuda.device_count()):
        if env_cap:
            max_mem[i] = f"{float(env_cap):.1f}GiB"
        else:
            total_gib = torch.cuda.get_device_properties(i).total_memory / (1024**3)
            usable_gib = max(4.0, total_gib - reserve_gib)
            max_mem[i] = f"{usable_gib:.1f}GiB"
    return max_mem


def _resolve_safetensors_shards(load_path: Path) -> list[Path]:
    index_path = load_path / "model.safetensors.index.json"
    if index_path.exists():
        weight_map = json.loads(index_path.read_text(encoding="utf-8")).get("weight_map", {})
        shard_names = sorted(set(weight_map.values()))
        return [load_path / name for name in shard_names if (load_path / name).exists()]
    return sorted(load_path.glob("*.safetensors"))


def _assign_tensor_to_module(model: nn.Module, key: str, tensor: torch.Tensor, dtype: torch.dtype) -> bool:
    candidates = [key]
    if not key.startswith("model.") and hasattr(model, "model"):
        candidates.append(f"model.{key}")
    if key.startswith("model."):
        candidates.append(key[len("model."):])

    for cand in candidates:
        parts = cand.split(".")
        mod = model
        ok = True
        for p in parts[:-1]:
            if hasattr(mod, p):
                mod = getattr(mod, p)
            else:
                ok = False
                break
        if not ok:
            continue
        attr = parts[-1]
        if attr in mod._parameters and mod._parameters[attr] is not None:
            param = mod._parameters[attr]
            val = tensor.to(dtype=dtype, device="cpu") if param.is_floating_point() else tensor.to(device="cpu")
            mod._parameters[attr] = nn.Parameter(val, requires_grad=param.requires_grad)
            return True
        if attr in mod._buffers and mod._buffers[attr] is not None:
            buf = mod._buffers[attr]
            val = tensor.to(dtype=dtype, device="cpu") if buf.is_floating_point() else tensor.to(device="cpu")
            mod._buffers[attr] = val
            return True
    return False


def load_model_rank_owned(
    load_path: Path,
    dtype: torch.dtype,
    rank: int,
    world_size: int,
    is_main: bool,
    mode: str = "kaggle",
) -> tuple[nn.Module, bool, bool]:
    """Disjoint shard-owned loading for FSDP across ranks.
    Each rank opens only its own subset of safetensors shards (`shards[rank::world_size]`)
    into a meta skeleton, avoiding rank-0 full-model CPU duplication and broadcast spikes.
    Falls back to rank-0 from_pretrained only if no safetensors shards are present.
    Returns (model, sync_module_states_fsdp, force_cpu_offload).
    """
    cfg = AutoConfig.from_pretrained(str(load_path))
    shards = _resolve_safetensors_shards(load_path)

    if not shards:
        if is_main:
            _log_mem_breadcrumb("rank-0 fallback load start (no shards)", rank, is_main=True)
            model = AutoModelForCausalLM.from_pretrained(
                str(load_path),
                dtype=dtype,
                low_cpu_mem_usage=True,
                device_map=None,
            )
            _log_mem_breadcrumb("rank-0 fallback load complete", rank, is_main=True)
        else:
            with torch.device("meta"):
                model = AutoModelForCausalLM.from_config(cfg, dtype=dtype)
        avail_gib = _mem_available_gib()
        suggest_offload = bool(avail_gib is not None and avail_gib < 10.0)
        return model, True, suggest_offload

    _log_mem_breadcrumb(f"disjoint shard load start (shards={len(shards)})", rank, is_main=is_main)
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(cfg, dtype=dtype)

    owned_indices = [i for i in range(len(shards)) if (i % world_size) == rank]
    assigned = 0
    for idx in owned_indices:
        shard_path = shards[idx]
        with safe_open(shard_path, framework="pt", device="cpu") as f:
            for key in f.keys():
                tensor = f.get_tensor(key)
                if _assign_tensor_to_module(model, key, tensor, dtype=dtype):
                    assigned += 1
                del tensor
        gc.collect()

    if hasattr(model, "tie_weights"):
        try:
            model.tie_weights()
        except Exception:
            pass

    if dist.is_initialized():
        dist.barrier()

    _log_mem_breadcrumb(f"disjoint shard load complete ({assigned} tensors)", rank, is_main=is_main)
    avail_gib = _mem_available_gib()
    suggest_offload = bool(avail_gib is not None and avail_gib < 10.0)
    # Disjoint shard loading already populates rank-owned weights; skip full rank-0 broadcast.
    return model, False, suggest_offload


def wrap_fsdp(
    model: nn.Module,
    strategy_name: str,
    use_fp16: bool,
    device: torch.device,
    cpu_offload: bool = False,
    sync_module_states: bool = True,
) -> FSDP:
    from torch.distributed.fsdp import BackwardPrefetch
    from torch.distributed.fsdp.wrap import _or_policy, size_based_auto_wrap_policy

    strategy_map = {
        "FULL_SHARD": ShardingStrategy.FULL_SHARD,
        "SHARD_GRAD_OP": ShardingStrategy.SHARD_GRAD_OP,
        "HYBRID_SHARD": ShardingStrategy.HYBRID_SHARD,
    }
    param_dtype = torch.float16 if use_fp16 else torch.bfloat16
    mp_policy = MixedPrecision(
        param_dtype=param_dtype,
        reduce_dtype=param_dtype,
        buffer_dtype=param_dtype,
    )

    layer_cls = set()
    for _, mod in model.named_modules():
        cls_name = type(mod).__name__
        if cls_name in {
            "Gemma4DecoderLayer",
            "Gemma4TextDecoderLayer",
            "Gemma4VisionLayer",
            "Gemma4TextExperts",
        }:
            layer_cls.add(type(mod))

    policies = []
    if layer_cls:
        policies.append(partial(transformer_auto_wrap_policy, transformer_layer_cls=layer_cls))
    # Cap large non-layer containers (e.g. lm_head / embeddings / experts) so FlatParamHandle._get_shard
    # does not allocate multi-GiB contiguous clones on 14.56 GiB T4 GPUs.
    policies.append(partial(size_based_auto_wrap_policy, min_num_params=25_000_000))
    auto_wrap_policy = partial(_or_policy, policies=policies) if policies else None

    def _meta_init_fn(module: nn.Module) -> None:
        for p in module.parameters(recurse=False):
            if p.is_meta:
                module.to_empty(device=device, recurse=False)
                return
        for b in module.buffers(recurse=False):
            if b.is_meta:
                module.to_empty(device=device, recurse=False)
                return

    has_meta = any(p.is_meta for p in model.parameters()) or any(b.is_meta for b in model.buffers())
    offload = CPUOffload(offload_params=True) if cpu_offload else None

    rank = dist.get_rank() if dist.is_initialized() else 0
    _release_memory(device)
    _log_mem_breadcrumb(
        f"pre-wrap_fsdp (strategy={strategy_name}, offload={cpu_offload}, sync={sync_module_states or has_meta})",
        rank,
        is_main=(rank == 0),
    )

    # Keep broadcast bucket modest on 14.56 GiB T4s to avoid multi-GiB staging spikes
    # during FSDP sync_module_states.
    try:
        from torch.distributed.fsdp import _init_utils as _fsdp_init_utils
        if hasattr(_fsdp_init_utils, "_sync_params_and_buffers"):
            pass
    except Exception:
        pass

    # For large MoE / vocab modules on tight VRAM, use a slightly higher size threshold
    # when strategy is FULL_SHARD and GPU VRAM <= 16 GiB so FlatParam buckets stay smaller.
    gpu_vram_gib = (
        torch.cuda.get_device_properties(device).total_memory / (1024**3)
        if device.type == "cuda" and torch.cuda.is_available()
        else 999.0
    )
    min_params = 15_000_000 if (strategy_name == "FULL_SHARD" and gpu_vram_gib <= 16.0) else 25_000_000
    policies_tuned = []
    if layer_cls:
        policies_tuned.append(partial(transformer_auto_wrap_policy, transformer_layer_cls=layer_cls))
    policies_tuned.append(partial(size_based_auto_wrap_policy, min_num_params=min_params))
    auto_wrap_policy = partial(_or_policy, policies=policies_tuned) if policies_tuned else None

    def _chunked_sync_from_rank0(root_module: nn.Module) -> None:
        if not dist.is_initialized() or dist.get_world_size() <= 1:
            return
        pg = dist.group.WORLD
        world_sz = dist.get_world_size()
        chunk_elems = 8 * 1024 * 1024  # ~16 MB in fp16 per collective

        def _sync_tensor(name: str, t: torch.Tensor) -> None:
            numel = t.numel()
            if numel == 0:
                if t.device.type == "meta":
                    _assign_tensor_to_module(root_module, name, torch.empty(t.shape, dtype=t.dtype, device="cpu"), dtype=t.dtype)
                return
            buf = torch.empty(min(numel, chunk_elems), dtype=t.dtype, device=device)
            if rank == 0:
                src_flat = t.detach().reshape(-1)
                merged = torch.empty(numel, dtype=t.dtype, device="cpu") if t.device.type == "meta" else None
                for start in range(0, numel, chunk_elems):
                    end = min(numel, start + chunk_elems)
                    n = end - start
                    buf[:n].copy_(src_flat[start:end], non_blocking=False)
                    dist.broadcast(buf[:n], src=0, group=pg)
                    if merged is not None:
                        merged[start:end].copy_(buf[:n].cpu(), non_blocking=False)
                if merged is not None:
                    _assign_tensor_to_module(root_module, name, merged.view(t.shape), dtype=t.dtype)
            else:
                merged = torch.empty(numel, dtype=t.dtype, device="cpu")
                for start in range(0, numel, chunk_elems):
                    end = min(numel, start + chunk_elems)
                    n = end - start
                    dist.broadcast(buf[:n], src=0, group=pg)
                    merged[start:end].copy_(buf[:n].cpu(), non_blocking=False)
                _assign_tensor_to_module(root_module, name, merged.view(t.shape), dtype=t.dtype)
            del buf

        if rank == 0:
            state_items = list(root_module.named_parameters()) + list(root_module.named_buffers())
            names = [n for n, _ in state_items]
            dist.broadcast_object_list([names], src=0)
            for idx, (name, tensor) in enumerate(state_items):
                _sync_tensor(name, tensor)
                if (idx + 1) % 16 == 0:
                    gc.collect()
        else:
            name_holder = [None]
            dist.broadcast_object_list(name_holder, src=0)
            names = name_holder[0] or []
            param_map = dict(root_module.named_parameters())
            buf_map = dict(root_module.named_buffers())
            for idx, name in enumerate(names):
                tensor = param_map.get(name) if name in param_map else buf_map.get(name)
                if tensor is not None:
                    _sync_tensor(name, tensor)
                if (idx + 1) % 16 == 0:
                    gc.collect()
        if world_sz > 1:
            dist.barrier()
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    do_chunked_sync = bool((sync_module_states or has_meta) and dist.is_initialized() and dist.get_world_size() > 1)
    if do_chunked_sync:
        if rank == 0:
            print("[FSDP] Syncing parameters/buffers in 8M-element chunks to avoid NCCL broadcast timeout...", flush=True)
        _chunked_sync_from_rank0(model)
        has_meta = any(p.is_meta for p in model.parameters()) or any(b.is_meta for b in model.buffers())

    fsdp_kwargs = dict(
        sharding_strategy=strategy_map[strategy_name],
        mixed_precision=mp_policy,
        auto_wrap_policy=auto_wrap_policy,
        cpu_offload=offload,
        device_id=device,
        param_init_fn=_meta_init_fn if has_meta else None,
        use_orig_params=True,
        sync_module_states=False,
        limit_all_gathers=True,
        backward_prefetch=BackwardPrefetch.BACKWARD_PRE,
        forward_prefetch=False,
    )

    try:
        wrapped = FSDP(model, **fsdp_kwargs)
    except torch.OutOfMemoryError as exc:
        _release_memory(device)
        already_wrapped = any(isinstance(m, FSDP) for m in model.modules())
        if already_wrapped:
            if rank == 0:
                print(
                    "[ERROR] FSDP wrap OOM after partial module wrapping; caller must reload/re-init "
                    "model cleanly before retrying with SHARD_GRAD_OP or CPU offload.",
                    flush=True,
                )
            raise
        if rank == 0:
            print(
                "[WARN] FSDP wrap OOM before wrapping; retrying with SHARD_GRAD_OP/offload and no prefetch.",
                flush=True,
            )
        fsdp_kwargs["sharding_strategy"] = ShardingStrategy.SHARD_GRAD_OP
        fsdp_kwargs["backward_prefetch"] = None
        fsdp_kwargs["forward_prefetch"] = False
        fsdp_kwargs["cpu_offload"] = CPUOffload(offload_params=True)
        wrapped = FSDP(model, **fsdp_kwargs)

    _release_memory(device)
    return wrapped


def preflight_check(args, is_main: bool = True) -> bool:
    failures = []
    _, upcycled_dir_name, _, min_vram_full = TIER_UPCYCLED[args.tier]
    upcycled_path = args.work_dir / upcycled_dir_name

    if not args.resume_from:
        if not upcycled_path.exists():
            failures.append(f"Missing upcycled checkpoint: {upcycled_path} (run `upcycle_moe.py --tier {args.tier}` first)")
        else:
            if not (upcycled_path / "ikusei_moe_config.json").exists():
                failures.append(f"Missing ikusei_moe_config.json in {upcycled_path}")
            if not list(upcycled_path.glob("*.safetensors")):
                failures.append(f"No .safetensors shards found in {upcycled_path}")

    ds_repo = VARIANT_DATASETS[args.variant]
    local_ds = args.data_dir / ds_repo.split("/")[-1] / "data"
    if local_ds.exists():
        for split in ("train", "qat", "verify"):
            if not list(local_ds.glob(f"{split}-*.parquet")):
                failures.append(f"Missing {split}-*.parquet shards in {local_ds}")
    elif is_main:
        print(f"[INFO] Local dataset not at {local_ds}; will download {ds_repo} during setup.")

    backend, _ = resolve_device(args.accelerator)
    if backend in ("cuda", "rocm"):
        if not torch.cuda.is_available():
            failures.append("No GPU detected; training requires GPU or XLA acceleration.")
        total_vram = sum(torch.cuda.get_device_properties(i).total_memory for i in range(torch.cuda.device_count())) / (1024**3)
        req_vram = 28.0 if args.mode == "kaggle" else min_vram_full
        if total_vram < req_vram:
            failures.append(f"Insufficient VRAM for tier='{args.tier}' mode='{args.mode}': {total_vram:.1f} GB detected, need >= {req_vram:.1f} GB.")

    pkgs = ["peft", "torchao", "safetensors"]
    if backend in ("cuda", "rocm") and args.mode == "kaggle" and not args.fsdp:
        pkgs.append("bitsandbytes")
    if backend == "xla":
        pkgs.append("torch_xla")
    for pkg in pkgs:
        try:
            __import__(pkg)
        except ImportError:
            failures.append(f"Missing required Python package: `{pkg}` (install via `pip install {pkg}`).")

    if failures and is_main:
        print("=" * 72)
        print(f"TRAINING PREFLIGHT FAILED ({len(failures)} issue(s)) — Halting:")
        for f in failures:
            print("  - " + f)
        print("=" * 72)
    return len(failures) == 0


def _decode_images(raw_images) -> list[Image.Image]:
    if not raw_images:
        return []
    decoded = []
    for item in raw_images:
        if isinstance(item, Image.Image):
            decoded.append(item.convert("RGB"))
        elif isinstance(item, dict) and item.get("bytes"):
            try:
                decoded.append(Image.open(io.BytesIO(item["bytes"])).convert("RGB"))
            except Exception:
                continue
        elif isinstance(item, (bytes, bytearray)):
            try:
                decoded.append(Image.open(io.BytesIO(item)).convert("RGB"))
            except Exception:
                continue
    return decoded


def _decode_audio(raw_audio) -> list:
    if not raw_audio:
        return []
    decoded = []
    for item in raw_audio:
        if item is None:
            continue
        if isinstance(item, dict):
            if item.get("array") is not None:
                decoded.append(item["array"])
            elif item.get("bytes"):
                decoded.append(item["bytes"])
        else:
            decoded.append(item)
    return decoded


class IkuseiParquetStream(IterableDataset):
    def __init__(self, shard_paths: list[Path], processor, max_length: int, rank: int = 0, world_size: int = 1):
        ordered = sorted(shard_paths)
        self.shard_paths = ordered[rank::world_size] if world_size > 1 and len(ordered) >= world_size else ordered
        self.processor = processor
        self.max_length = max_length

    def __iter__(self):
        has_vision = bool(getattr(self.processor, "supports_images", False))
        has_audio = bool(getattr(self.processor, "supports_audio", False))

        for path in self.shard_paths:
            pf = pq.ParquetFile(path)
            schema_names = set(pf.schema_arrow.names)
            cols = [c for c in ("messages", "images", "audio", "num_tokens") if c in schema_names]

            for batch in pf.iter_batches(batch_size=32, columns=cols):
                data = batch.to_pydict()
                messages_col = data.get("messages", [])
                images_col = data.get("images", [[]] * len(messages_col))
                audio_col = data.get("audio", [[]] * len(messages_col))
                tokens_col = data.get("num_tokens", [self.max_length] * len(messages_col))

                for msgs, raw_imgs, raw_aud, n_tok in zip(messages_col, images_col, audio_col, tokens_col):
                    pil_images = _decode_images(raw_imgs) if has_vision else []
                    audio_items = _decode_audio(raw_aud) if has_audio else []

                    formatted_msgs = []
                    img_cursor = 0
                    aud_cursor = 0
                    for m in msgs:
                        blocks = []
                        if m["role"] == "user":
                            if pil_images and img_cursor < len(pil_images):
                                blocks.extend({"type": "image"} for _ in range(len(pil_images) - img_cursor))
                                img_cursor = len(pil_images)
                            if audio_items and aud_cursor < len(audio_items):
                                blocks.extend({"type": "audio"} for _ in range(len(audio_items) - aud_cursor))
                                aud_cursor = len(audio_items)
                        if blocks:
                            blocks.append({"type": "text", "text": m["content"]})
                            formatted_msgs.append({"role": m["role"], "content": blocks})
                        else:
                            formatted_msgs.append({"role": m["role"], "content": m["content"]})

                    if hasattr(self.processor, "apply_chat_template"):
                        try:
                            text = self.processor.apply_chat_template(
                                formatted_msgs, tokenize=False, add_generation_prompt=False
                            )
                        except Exception:
                            text = "\n".join(f"{m['role']}: {m['content']}" for m in msgs)
                    else:
                        text = "\n".join(f"{m['role']}: {m['content']}" for m in msgs)

                    proc_kwargs = {
                        "text": text,
                        "return_tensors": "pt",
                        "truncation": True,
                        "max_length": self.max_length,
                    }
                    if pil_images:
                        proc_kwargs["images"] = pil_images
                    if audio_items:
                        proc_kwargs["audio"] = audio_items

                    try:
                        inputs = self.processor(**proc_kwargs)
                    except TypeError:
                        proc_kwargs.pop("audio", None)
                        if not has_vision:
                            proc_kwargs.pop("images", None)
                        inputs = self.processor(**proc_kwargs)

                    item = {k: v.squeeze(0) for k, v in inputs.items()}
                    item["labels"] = item["input_ids"].clone()
                    item["approx_tokens"] = int(min(n_tok, self.max_length))
                    yield item


def compute_ikusei_loss(outputs, labels: torch.Tensor, moe_cfg: dict) -> tuple[torch.Tensor, dict]:
    lm_loss = outputs.loss
    aux_loss = getattr(outputs, "aux_loss", None)
    if aux_loss is None:
        aux_loss = torch.tensor(0.0, device=lm_loss.device, dtype=lm_loss.dtype)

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
    for name, param in model.named_parameters():
        is_moe_or_mtp = any(k in name for k in (".experts.", ".router.", "mtp_heads", "post_feedforward_layernorm_2"))
        param.requires_grad = is_moe_or_mtp


def configure_phase2_trainable(model: nn.Module, mode: str, train_modal_towers: bool = False):
    if mode == "kaggle":
        from peft import LoraConfig, get_peft_model
        exclude = [".*experts.*", ".*router.*"]
        if not train_modal_towers:
            exclude.extend([".*vision.*", ".*audio.*"])
        lora_cfg = LoraConfig(
            r=32,
            lora_alpha=64,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            exclude_modules=exclude,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_cfg)
        for name, param in model.named_parameters():
            if any(k in name for k in (".experts.", ".router.", "mtp_heads")):
                param.requires_grad = True
        return model

    for name, param in model.named_parameters():
        if not train_modal_towers and ("vision_tower" in name or "audio_tower" in name):
            param.requires_grad = False
        else:
            param.requires_grad = True
    return model


def build_optimizer(model: nn.Module, mode: str, backend: str, expert_lr: float, backbone_lr: float, use_fsdp: bool = False):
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
    if mode == "kaggle" and backend in ("cuda", "rocm") and not use_fsdp:
        import bitsandbytes as bnb
        return bnb.optim.PagedAdamW8bit(param_groups, weight_decay=0.01)
    return torch.optim.AdamW(param_groups, weight_decay=0.01, fused=(backend in ("cuda", "rocm") and not use_fsdp))


def save_model_checkpoint(model: nn.Module, out_dir: Path, use_fsdp: bool, is_main: bool):
    if use_fsdp:
        save_policy = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
        with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, save_policy):
            state_dict = model.state_dict()
            if is_main:
                base = model.module if hasattr(model, "module") else model
                base.save_pretrained(out_dir, state_dict=state_dict)
            del state_dict
        gc.collect()
        if dist.is_initialized():
            dist.barrier()
        return

    if is_main:
        model.save_pretrained(out_dir)


def overwrite_latest_checkpoint(
    model: nn.Module,
    processor,
    latest_dir: Path,
    moe_cfg: dict,
    state: dict,
    ckpt_repo: str | None = None,
    use_fsdp: bool = False,
    is_main: bool = True,
):
    if is_main:
        if latest_dir.exists():
            shutil.rmtree(latest_dir, ignore_errors=True)
        latest_dir.mkdir(parents=True, exist_ok=True)
    if use_fsdp and dist.is_initialized():
        dist.barrier()

    save_model_checkpoint(model, latest_dir, use_fsdp=use_fsdp, is_main=is_main)

    if is_main:
        save_processor_safe(processor, latest_dir)
        (latest_dir / "ikusei_moe_config.json").write_text(json.dumps(moe_cfg, indent=2), encoding="utf-8")

        payload = {
            **state,
            "updated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        }
        (latest_dir / "checkpoint_state.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\n  [CKPT OVERWRITE] Saved latest ({state['phase']} @ {state['tokens_in_phase']:,} tok) -> {latest_dir}")

        if ckpt_repo:
            try:
                api = HfApi()
                api.create_repo(repo_id=ckpt_repo, repo_type="model", private=True, exist_ok=True)
                api.upload_folder(
                    folder_path=str(latest_dir),
                    repo_id=ckpt_repo,
                    repo_type="model",
                    delete_patterns=["*"],
                    commit_message=f"Overwrite latest checkpoint: {state['phase']} ({state['tokens_in_phase']} tok)",
                )
                print(f"  [HF OVERWRITE] Updated {ckpt_repo} with latest checkpoint.")
            except Exception as exc:
                print(f"  [WARN] HF checkpoint overwrite failed: {exc}")

    if use_fsdp and dist.is_initialized():
        dist.barrier()


def resolve_resume_checkpoint(resume_from: str, work_dir: Path, is_main: bool = True) -> tuple[Path, dict]:
    candidate = Path(resume_from)
    if candidate.exists():
        ckpt_dir = candidate
    else:
        ckpt_dir = work_dir / "latest_ckpt_resume"
        if is_main:
            if ckpt_dir.exists():
                shutil.rmtree(ckpt_dir, ignore_errors=True)
            print(f"[RESUME] Downloading latest checkpoint from HF repo '{resume_from}'...")
            snapshot_download(repo_id=resume_from, repo_type="model", local_dir=str(ckpt_dir))
        if dist.is_initialized():
            dist.barrier()

    state_file = ckpt_dir / "checkpoint_state.json"
    state = json.loads(state_file.read_text(encoding="utf-8")) if state_file.exists() else {}
    return ckpt_dir, state


def run_token_stage(
    model: nn.Module,
    loader: DataLoader,
    optimizer,
    scheduler,
    moe_cfg: dict,
    target_tokens: int,
    grad_accum: int,
    use_fp16: bool,
    latest_dir: Path,
    stage_name: str,
    processor,
    ckpt_repo: str | None,
    ckpt_every_tokens: int,
    initial_tokens_in_phase: int = 0,
    global_tokens_offset: int = 0,
    merged_lora: bool = False,
    backend: str = "cuda",
    device: torch.device | None = None,
    use_fsdp: bool = False,
    is_main: bool = True,
):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.train()
    use_cuda_amp = backend in ("cuda", "rocm")
    if use_fsdp and use_fp16:
        scaler = ShardedGradScaler(enabled=True)
    else:
        scaler = torch.amp.GradScaler("cuda", enabled=(use_fp16 and use_cuda_amp and not use_fsdp))
    amp_dtype = torch.float16 if use_fp16 else torch.bfloat16

    processed_tokens = 0
    step = 0
    next_ckpt_tokens = ((initial_tokens_in_phase // ckpt_every_tokens) + 1) * ckpt_every_tokens
    optimizer.zero_grad(set_to_none=True)

    pbar = tqdm(
        total=target_tokens,
        initial=min(initial_tokens_in_phase, target_tokens),
        desc=stage_name,
        unit="tok",
        disable=not is_main,
    )
    for batch in loader:
        approx_tok = int(batch.pop("approx_tokens").sum().item())

        if initial_tokens_in_phase > 0 and processed_tokens + approx_tok <= initial_tokens_in_phase:
            processed_tokens += approx_tok
            continue

        if processed_tokens >= target_tokens:
            break

        batch = {k: v.to(device, non_blocking=use_cuda_amp) for k, v in batch.items()}

        if use_cuda_amp:
            amp_ctx = torch.amp.autocast("cuda", dtype=amp_dtype)
        else:
            amp_ctx = torch.amp.autocast("cpu", enabled=False)
        with amp_ctx:
            outputs = model(**batch)
            loss, metrics = compute_ikusei_loss(outputs, batch["labels"], moe_cfg)
            loss = loss / grad_accum

        (scaler.scale(loss) if (use_cuda_amp and use_fp16) else loss).backward()
        step += 1

        if step % grad_accum == 0:
            if use_cuda_amp and use_fp16:
                scaler.unscale_(optimizer)
                if use_fsdp:
                    model.clip_grad_norm_(1.0)
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                if use_fsdp:
                    model.clip_grad_norm_(1.0)
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                if backend == "xla":
                    import torch_xla.core.xla_model as xm
                    xm.mark_step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

        prev_tokens = processed_tokens
        processed_tokens = min(target_tokens, processed_tokens + approx_tok)
        if processed_tokens > initial_tokens_in_phase:
            delta = processed_tokens - max(prev_tokens, initial_tokens_in_phase)
            pbar.update(max(0, delta))

        if is_main and step % 25 == 0:
            pbar.set_postfix(lm=f"{metrics['lm']:.3f}", aux=f"{metrics['aux']:.3f}", mtp=f"{metrics['mtp']:.3f}")

        if processed_tokens >= next_ckpt_tokens or processed_tokens >= target_tokens:
            overwrite_latest_checkpoint(
                model=model,
                processor=processor,
                latest_dir=latest_dir,
                moe_cfg=moe_cfg,
                state={
                    "phase": stage_name,
                    "tokens_in_phase": processed_tokens,
                    "global_tokens": global_tokens_offset + processed_tokens,
                    "merged_lora": merged_lora,
                },
                ckpt_repo=ckpt_repo,
                use_fsdp=use_fsdp,
                is_main=is_main,
            )
            next_ckpt_tokens += ckpt_every_tokens

    pbar.close()


@torch.no_grad()
def run_verification_pass(
    model: nn.Module,
    loader: DataLoader,
    moe_cfg: dict,
    target_tokens: int,
    use_fp16: bool,
    backend: str = "cuda",
    device: torch.device | None = None,
    is_main: bool = True,
):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda_amp = backend in ("cuda", "rocm")
    model.eval()
    amp_dtype = torch.float16 if use_fp16 else torch.bfloat16
    total_lm, total_mtp, batches, seen_tokens = 0.0, 0.0, 0, 0

    for batch in tqdm(loader, desc="Stage 3c: Verification (10M)", unit="batch", disable=not is_main):
        if seen_tokens >= target_tokens:
            break
        seen_tokens += int(batch.pop("approx_tokens").sum().item())
        batch = {k: v.to(device, non_blocking=use_cuda_amp) for k, v in batch.items()}
        amp_ctx = torch.amp.autocast("cuda", dtype=amp_dtype) if use_cuda_amp else torch.amp.autocast("cpu", enabled=False)
        with amp_ctx:
            outputs = model(**batch)
            _, metrics = compute_ikusei_loss(outputs, batch["labels"], moe_cfg)
        total_lm += metrics["lm"]
        total_mtp += metrics["mtp"]
        batches += 1

    if is_main:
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
    parser.add_argument("--llamacpp-dir", type=Path, default=Path.home() / "Fork" / "llama.cpp")
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--resume-from", type=str, default=None)
    parser.add_argument("--ckpt-repo", type=str, default=None)
    parser.add_argument("--ckpt-every-tokens", type=int, default=5_000_000)
    parser.add_argument("--accelerator", choices=["auto", "cuda", "rocm", "xla", "cpu"], default="auto")
    parser.add_argument("--fsdp", action="store_true")
    parser.add_argument(
        "--fsdp-sharding-strategy",
        choices=["FULL_SHARD", "SHARD_GRAD_OP", "HYBRID_SHARD"],
        default="SHARD_GRAD_OP",
    )
    parser.add_argument("--fsdp-cpu-offload", action="store_true")
    parser.add_argument("--nccl-timeout-sec", type=int, default=1800)
    parser.add_argument("--max-seq-len", type=int, default=None)
    parser.add_argument("--require-multimodal", action="store_true")
    parser.add_argument("--train-modal-towers", action="store_true")
    parser.add_argument("--language-model-only", action="store_true")
    args = parser.parse_args()

    backend, _ = resolve_device(args.accelerator)
    rank, _, world_size, device, use_fsdp = init_dist_if_needed(backend, nccl_timeout_sec=args.nccl_timeout_sec)
    if args.fsdp and not use_fsdp:
        args.fsdp = False
    is_main = (rank == 0)

    if not preflight_check(args, is_main=is_main):
        sys.exit(1)

    tier_name, upcycled_dir_name, arch_suffix, _ = TIER_UPCYCLED[args.tier]
    upcycled_path = args.work_dir / upcycled_dir_name
    final_name = f"{tier_name}-{args.variant.upper() if args.variant == 'maia' else args.variant.capitalize()}-{arch_suffix}"
    latest_dir = args.work_dir / f"latest_ckpt_{final_name}"

    resume_dir = None
    resume_state = {}
    if args.resume_from:
        resume_dir, resume_state = resolve_resume_checkpoint(args.resume_from, args.work_dir, is_main=is_main)
        if is_main:
            print(f"[RESUME] State: {resume_state}")

    cfg_source = resume_dir if (resume_dir and (resume_dir / "ikusei_moe_config.json").exists()) else upcycled_path
    moe_cfg = json.loads((cfg_source / "ikusei_moe_config.json").read_text(encoding="utf-8"))

    ds_repo = VARIANT_DATASETS[args.variant]
    local_ds = args.data_dir / ds_repo.split("/")[-1] / "data"
    if not local_ds.exists():
        if is_main:
            dl_root = args.data_dir / ds_repo.split("/")[-1]
            snapshot_download(repo_id=ds_repo, repo_type="dataset", local_dir=str(dl_root))
        if dist.is_initialized():
            dist.barrier()
        local_ds = args.data_dir / ds_repo.split("/")[-1] / "data"
    _release_memory(device)

    use_fp16 = (args.mode == "kaggle" and backend in ("cuda", "rocm"))
    dtype = torch.float16 if use_fp16 else torch.bfloat16
    default_max_seq = 2048 if args.mode == "kaggle" else 16384
    max_seq = args.max_seq_len or default_max_seq

    load_path = resume_dir or upcycled_path
    if is_main:
        print(f"\nLoading model from: {load_path} (dtype={dtype}, max_seq={max_seq}, fsdp={use_fsdp})")
    processor = load_processor_safe(
        load_path, tier=args.tier, is_main=is_main, language_model_only=args.language_model_only
    )
    has_img_proc = bool(getattr(processor, "supports_images", False))
    if args.require_multimodal and not has_img_proc:
        if is_main:
            print("[ERROR] --require-multimodal set, but no image_processor is available.", file=sys.stderr)
        sys.exit(1)

    use_device_map = (args.mode == "kaggle" and backend in ("cuda", "rocm") and not use_fsdp)
    max_memory = build_max_memory(backend) if use_device_map else None
    sync_module_states_fsdp = True
    effective_cpu_offload = args.fsdp_cpu_offload
    if use_fsdp and world_size > 1:
        model, sync_module_states_fsdp, force_offload = load_model_rank_owned(
            load_path=load_path,
            dtype=dtype,
            rank=rank,
            world_size=world_size,
            is_main=is_main,
            mode=args.mode,
        )
        force_offload_tensor = torch.tensor([1 if force_offload else 0], device=device, dtype=torch.int32)
        dist.all_reduce(force_offload_tensor, op=dist.ReduceOp.MAX)
        any_force_offload = bool(force_offload_tensor.item() > 0)
        if any_force_offload and not effective_cpu_offload:
            if is_main:
                print("[MEM] Host RAM < 10 GiB; enabling FSDP CPU offload symmetrically across ranks.", flush=True)
            effective_cpu_offload = True
            if args.fsdp_sharding_strategy == "FULL_SHARD":
                if is_main:
                    print(
                        "[MEM] Switching FSDP sharding strategy from FULL_SHARD to SHARD_GRAD_OP "
                        "to avoid CPU-offload broadcast stalls.",
                        flush=True,
                    )
                args.fsdp_sharding_strategy = "SHARD_GRAD_OP"
        dist.barrier()
        _release_memory(device)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            str(load_path),
            dtype=dtype,
            low_cpu_mem_usage=True,
            device_map="auto" if use_device_map else None,
            max_memory=max_memory,
        )
    if backend == "xla":
        model = model.to(device)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()

    train_ds = IkuseiParquetStream(list(local_ds.glob("train-*.parquet")), processor, max_seq, rank=rank, world_size=world_size)
    qat_ds = IkuseiParquetStream(list(local_ds.glob("qat-*.parquet")), processor, max_seq, rank=rank, world_size=world_size)
    verify_ds = IkuseiParquetStream(list(local_ds.glob("verify-*.parquet")), processor, max_seq, rank=rank, world_size=world_size)

    train_loader = DataLoader(train_ds, batch_size=1)
    qat_loader = DataLoader(qat_ds, batch_size=1)
    verify_loader = DataLoader(verify_ds, batch_size=1)

    res_phase = resume_state.get("phase", "")
    res_rank = PHASE_ORDER.get(res_phase, 0)
    res_tokens = int(resume_state.get("tokens_in_phase", 0))
    already_merged = bool(resume_state.get("merged_lora", False))

    if res_rank <= 1:
        p1_start = res_tokens if res_rank == 1 else 0
        if p1_start < 20_000_000:
            if is_main:
                print(f"\n=== Phase 1: Router & Expert Warmup (20M Tokens | start={p1_start:,}) ===")
            configure_phase1_trainable(model)
            if use_fsdp:
                if dist.is_initialized():
                    dist.barrier()
                if is_main:
                    print(f"[FSDP] Wrapping Phase 1 model (strategy={args.fsdp_sharding_strategy}, offload={effective_cpu_offload}, timeout={args.nccl_timeout_sec}s)...", flush=True)
                try:
                    model = wrap_fsdp(
                        model,
                        args.fsdp_sharding_strategy,
                        use_fp16=use_fp16,
                        device=device,
                        cpu_offload=effective_cpu_offload,
                        sync_module_states=sync_module_states_fsdp,
                    )
                except torch.OutOfMemoryError:
                    if is_main:
                        print(
                            "[RECOVERY] Reloading model cleanly for FSDP retry with SHARD_GRAD_OP + CPU offload...",
                            flush=True,
                        )
                    del model
                    _release_memory(device)
                    if dist.is_initialized():
                        dist.barrier()
                    model, sync_module_states_fsdp, _ = load_model_rank_owned(
                        load_path=load_path,
                        dtype=dtype,
                        rank=rank,
                        world_size=world_size,
                        is_main=is_main,
                        mode=args.mode,
                    )
                    model.config.use_cache = False
                    model.gradient_checkpointing_enable()
                    configure_phase1_trainable(model)
                    effective_cpu_offload = True
                    model = wrap_fsdp(
                        model,
                        "SHARD_GRAD_OP",
                        use_fp16=use_fp16,
                        device=device,
                        cpu_offload=True,
                        sync_module_states=sync_module_states_fsdp,
                    )
            opt1 = build_optimizer(model, args.mode, backend, expert_lr=1.5e-4, backbone_lr=0.0, use_fsdp=use_fsdp)
            sched1 = get_cosine_schedule_with_warmup(opt1, num_warmup_steps=100, num_training_steps=2000)
            run_token_stage(
                model=model,
                loader=train_loader,
                optimizer=opt1,
                scheduler=sched1,
                moe_cfg=moe_cfg,
                target_tokens=20_000_000,
                grad_accum=args.grad_accum,
                use_fp16=use_fp16,
                latest_dir=latest_dir,
                stage_name="phase1",
                processor=processor,
                ckpt_repo=args.ckpt_repo,
                ckpt_every_tokens=args.ckpt_every_tokens,
                initial_tokens_in_phase=p1_start,
                global_tokens_offset=0,
                merged_lora=False,
                backend=backend,
                device=device,
                use_fsdp=use_fsdp,
                is_main=is_main,
            )
            del opt1, sched1
            if use_fsdp and isinstance(model, FSDP):
                base, sd = _unwrap_fsdp_to_cpu_state(model, is_main=is_main)
                del model
                _release_memory(device)
                model = base
                if is_main and sd is not None:
                    model.load_state_dict(sd)
                del sd
                sync_module_states_fsdp = True
                _release_memory(device)
            sync_accelerator(backend)

    if res_rank <= 2:
        p2_start = res_tokens if res_rank == 2 else 0
        if p2_start < 40_000_000:
            if is_main:
                print(f"\n=== Phase 2: Domain & Attention Adaptation (40M Tokens | mode={args.mode} | start={p2_start:,}) ===")
            model = configure_phase2_trainable(model, args.mode, train_modal_towers=args.train_modal_towers)
            if use_fsdp:
                model = wrap_fsdp(
                    model,
                    args.fsdp_sharding_strategy,
                    use_fp16=use_fp16,
                    device=device,
                    cpu_offload=effective_cpu_offload,
                    sync_module_states=sync_module_states_fsdp,
                )
            opt2 = build_optimizer(model, args.mode, backend, expert_lr=5e-5, backbone_lr=1e-5, use_fsdp=use_fsdp)
            sched2 = get_cosine_schedule_with_warmup(opt2, num_warmup_steps=100, num_training_steps=4000)
            run_token_stage(
                model=model,
                loader=train_loader,
                optimizer=opt2,
                scheduler=sched2,
                moe_cfg=moe_cfg,
                target_tokens=40_000_000,
                grad_accum=args.grad_accum,
                use_fp16=use_fp16,
                latest_dir=latest_dir,
                stage_name="phase2",
                processor=processor,
                ckpt_repo=args.ckpt_repo,
                ckpt_every_tokens=args.ckpt_every_tokens,
                initial_tokens_in_phase=p2_start,
                global_tokens_offset=20_000_000,
                merged_lora=False,
                backend=backend,
                device=device,
                use_fsdp=use_fsdp,
                is_main=is_main,
            )
            del opt2, sched2
            if use_fsdp and isinstance(model, FSDP):
                base, sd = _unwrap_fsdp_to_cpu_state(model, is_main=is_main)
                del model
                _release_memory(device)
                model = base
                if is_main and sd is not None:
                    model.load_state_dict(sd)
                del sd
                sync_module_states_fsdp = True
                _release_memory(device)
            sync_accelerator(backend)

    if args.mode == "kaggle" and not already_merged and hasattr(model, "merge_and_unload"):
        if is_main:
            print("[MERGE] Folding Phase 2 LoRA adapters into base weights before 4-bit QAT...")
        model = model.merge_and_unload()
        already_merged = True
        _release_memory(device)

    if res_rank <= 3:
        q_start = res_tokens if res_rank == 3 else 0
        if is_main:
            print(f"\n=== Phase 3: 4-Bit Quantization-Aware Training (15M Tokens | start={q_start:,}) ===")
        from torchao.quantization.prototype.qat import Int4WeightOnlyQATQuantizer
        qat_quantizer = Int4WeightOnlyQATQuantizer(groupsize=128)
        model = qat_quantizer.prepare(model)
        for name, p in model.named_parameters():
            if not args.train_modal_towers and ("vision_tower" in name or "audio_tower" in name):
                p.requires_grad = False
            elif args.mode == "kaggle":
                p.requires_grad = any(k in name for k in (".experts.", ".router.", "mtp_heads"))
            else:
                p.requires_grad = True

        if use_fsdp:
            model = wrap_fsdp(
                model,
                args.fsdp_sharding_strategy,
                use_fp16=use_fp16,
                device=device,
                cpu_offload=effective_cpu_offload,
                sync_module_states=sync_module_states_fsdp,
            )
        opt3 = build_optimizer(model, args.mode, backend, expert_lr=5e-6, backbone_lr=2e-6, use_fsdp=use_fsdp)
        sched3 = get_cosine_schedule_with_warmup(opt3, num_warmup_steps=50, num_training_steps=1500)
        run_token_stage(
            model=model,
            loader=qat_loader,
            optimizer=opt3,
            scheduler=sched3,
            moe_cfg=moe_cfg,
            target_tokens=15_000_000,
            grad_accum=args.grad_accum,
            use_fp16=use_fp16,
            latest_dir=latest_dir,
            stage_name="qat",
            processor=processor,
            ckpt_repo=args.ckpt_repo,
            ckpt_every_tokens=args.ckpt_every_tokens,
            initial_tokens_in_phase=q_start,
            global_tokens_offset=60_000_000,
            merged_lora=already_merged,
            backend=backend,
            device=device,
            use_fsdp=use_fsdp,
            is_main=is_main,
        )
        del opt3, sched3
        _release_memory(device)
        if use_fsdp and isinstance(model, FSDP):
            base, sd = _unwrap_fsdp_to_cpu_state(model, is_main=is_main)
            del model
            _release_memory(device)
            model = base
            if is_main and sd is not None:
                model.load_state_dict(sd)
            del sd
            use_fsdp = False
            _release_memory(device)
        model = qat_quantizer.convert(model)

    run_verification_pass(model, verify_loader, moe_cfg, 10_000_000, use_fp16, backend=backend, device=device, is_main=is_main)

    final_out = args.work_dir / final_name
    if is_main:
        final_out.mkdir(parents=True, exist_ok=True)
    save_model_checkpoint(model, final_out, use_fsdp=use_fsdp, is_main=is_main)
    if is_main:
        save_processor_safe(processor, final_out)
        print(f"\n[COMPLETE] Final QAT-calibrated model saved to: {final_out}")

    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()