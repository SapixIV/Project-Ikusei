import argparse
import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent

TIERS = ("tane", "naegi", "jumoku", "sakura")
VARIANTS = ("maia", "archivist", "playwright")

TIER_SPECS = {
    "tane": {
        "name": "Tane",
        "heretic_dir": "Tane-Heretic-Gemma-4-E2B",
        "upcycled_dir": "Tane-Upcycled-Gemma-4-9B-A3B-PLE",
        "final_suffix": "Gemma-4-9B-A3B-PLE-QAT",
        "stage_disk_gb": {1: 25, 2: 45, 3: 55, 4: 35},
        "min_ram_gb": 32.0,
        "min_vram_full": 28.0,
    },
    "naegi": {
        "name": "Naegi",
        "heretic_dir": "Naegi-Heretic-Gemma-4-E4B",
        "upcycled_dir": "Naegi-Upcycled-Gemma-4-21B-A6B-PLE",
        "final_suffix": "Gemma-4-21B-A6B-PLE-QAT",
        "stage_disk_gb": {1: 50, 2: 95, 3: 110, 4: 60},
        "min_ram_gb": 64.0,
        "min_vram_full": 95.0,
    },
    "jumoku": {
        "name": "Jumoku",
        "heretic_dir": "Jumoku-Heretic-Gemma-4-12B",
        "upcycled_dir": "Jumoku-Upcycled-Gemma-4-46B-A15B",
        "final_suffix": "Gemma-4-46B-A15B-QAT",
        "stage_disk_gb": {1: 110, 2: 210, 3: 240, 4: 115},
        "min_ram_gb": 128.0,
        "min_vram_full": 210.0,
    },
    "sakura": {
        "name": "Sakura",
        "heretic_dir": "Sakura-Heretic-Gemma-4-31B",
        "upcycled_dir": "Sakura-Upcycled-Gemma-4-114B-A39B",
        "final_suffix": "Gemma-4-114B-A39B-QAT",
        "stage_disk_gb": {1: 260, 2: 500, 3: 550, 4: 260},
        "min_ram_gb": 256.0,
        "min_vram_full": 500.0,
    },
}

REQUIRED_SCRIPTS = [
    "prepare_heretic_base.py",
    "upcycle_moe.py",
    "train_ikusei.py",
    "export_gguf.py",
    "upload_models.py",
]

VARIANT_DATASETS = {
    "maia": "Project-Ikusei/Project-Ikusei-MAIA-Mix",
    "archivist": "Project-Ikusei/Project-Ikusei-Archivist-Mix",
    "playwright": "Project-Ikusei/Project-Ikusei-Playwright-Mix",
}


def get_final_model_name(tier: str, variant: str) -> str:
    spec = TIER_SPECS[tier]
    var_name = variant.upper() if variant == "maia" else variant.capitalize()
    return f"{spec['name']}-{var_name}-{spec['final_suffix']}"


def get_system_ram_gb() -> float:
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                return int(line.split()[1]) / (1024**2)
    return -1.0


def has_safetensors(directory: Path) -> bool:
    return directory.exists() and (directory / "config.json").exists() and any(directory.glob("*.safetensors"))


def preflight_check(args) -> bool:
    spec = TIER_SPECS[args.tier]
    failures = []

    # 1. Pipeline script files
    for script in REQUIRED_SCRIPTS:
        if not (SCRIPTS_DIR / script).exists():
            failures.append(f"Missing pipeline script: {SCRIPTS_DIR / script}")

    # 2. System RAM check
    ram_gb = get_system_ram_gb()
    if 0 < ram_gb < spec["min_ram_gb"]:
        failures.append(
            f"Insufficient system RAM for {spec['name']}: {ram_gb:.1f} GB detected, need >= {spec['min_ram_gb']:.0f} GB."
        )

    # 3. Cumulative free disk space across scheduled stages
    args.work_dir.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(args.work_dir).free / (1024**3)
    needed_gb = sum(
        gb for stg, gb in spec["stage_disk_gb"].items()
        if stg >= args.stage and not (stg == 4 and args.skip_gguf)
    )
    if free_gb < needed_gb:
        failures.append(
            f"Insufficient disk space at '{args.work_dir}': {free_gb:.1f} GB free, "
            f"need >= {needed_gb} GB for Stages {args.stage}–{4 if not args.skip_gguf else 3}."
        )

    # 4. Prerequisite checkpoints when resuming from --stage > 1
    if args.stage == 2 and not has_safetensors(args.work_dir / spec["heretic_dir"]):
        failures.append(f"Cannot start at Stage 2: missing Heretic base at {args.work_dir / spec['heretic_dir']}")
    elif args.stage == 3:
        upcycled_dir = args.work_dir / spec["upcycled_dir"]
        if not has_safetensors(upcycled_dir) or not (upcycled_dir / "ikusei_moe_config.json").exists():
            failures.append(f"Cannot start at Stage 3: missing upcycled MoE checkpoint at {upcycled_dir}")
    elif args.stage == 4 and not args.skip_gguf:
        final_dir = args.work_dir / get_final_model_name(args.tier, args.variant)
        if not has_safetensors(final_dir):
            failures.append(f"Cannot start at Stage 4: missing trained model at {final_dir}")

    # 5. Python packages, GPU VRAM, SM/CU count & compute architecture
    needed_pkgs = ["torch", "transformers", "safetensors", "huggingface_hub"]
    if args.stage <= 1:
        needed_pkgs.append("heretic")
    if args.stage <= 3:
        needed_pkgs.extend(["pyarrow", "PIL", "tqdm", "peft", "bitsandbytes", "torchao"])

    for pkg in needed_pkgs:
        if importlib.util.find_spec(pkg) is None:
            failures.append(f"Missing required Python package: `{pkg}`")

    if args.stage <= 3 and importlib.util.find_spec("torch") is not None:
        import torch
        if not torch.cuda.is_available():
            failures.append("No GPU detected (CUDA/ROCm unavailable); Stages 1 and 3 require GPU acceleration.")
        else:
            dev_count = torch.cuda.device_count()
            total_vram = 0.0
            is_rocm = getattr(torch.version, "hip", None) is not None
            unit_label = "CUs" if is_rocm else "SMs"
            for i in range(dev_count):
                props = torch.cuda.get_device_properties(i)
                vram_gb = props.total_memory / (1024**3)
                total_vram += vram_gb
                print(f"  [GPU {i}] {props.name} | {vram_gb:.1f} GB VRAM | {props.multi_processor_count} {unit_label} | arch {props.major}.{props.minor}")
                if args.mode == "full" and not is_rocm and props.major < 8:
                    failures.append(
                        f"GPU {i} ({props.name}) is compute {props.major}.{props.minor}; `--mode full` requires Ampere/Hopper (8.0+) for native bf16."
                    )
                elif not is_rocm and props.major < 7:
                    failures.append(
                        f"GPU {i} ({props.name}) is compute {props.major}.{props.minor}; Tensor Cores (7.0+ / T4+) are required for FP16/QAT."
                    )

            req_vram = 28.0 if args.mode == "kaggle" else spec["min_vram_full"]
            if total_vram < req_vram:
                failures.append(
                    f"Insufficient VRAM for tier='{args.tier}' mode='{args.mode}': "
                    f"{total_vram:.1f} GB detected across {dev_count} GPU(s), need >= {req_vram:.1f} GB."
                )

    # 6. Local dataset shards (if --data-dir exists locally)
    if args.stage <= 3:
        ds_repo = VARIANT_DATASETS[args.variant]
        local_ds = args.data_dir / ds_repo.split("/")[-1] / "data"
        if local_ds.exists():
            for split in ("train", "qat", "verify"):
                if not list(local_ds.glob(f"{split}-*.parquet")):
                    failures.append(f"Incomplete local dataset: missing {split}-*.parquet in {local_ds}")

    # 7. Stage 4 llama.cpp binaries & Stage 5 Hugging Face auth + model card
    if args.stage <= 4 and not args.skip_gguf:
        conv = args.llamacpp_dir / "convert_hf_to_gguf.py"
        quant = args.llamacpp_dir / "build" / "bin" / "llama-quantize"
        if not conv.exists():
            failures.append(f"Missing {conv} (pass --llamacpp-dir or --skip-gguf)")
        if not quant.exists():
            failures.append(f"Missing {quant} (compile llama.cpp first or pass --skip-gguf)")

    if (args.stage <= 1 or not args.skip_upload) and importlib.util.find_spec("huggingface_hub") is not None:
        from huggingface_hub import HfApi
        try:
            user_info = HfApi().whoami()
            orgs = {o["name"] for o in user_info.get("orgs", [])}
            if "Project-Ikusei" not in orgs and user_info.get("name") != "Project-Ikusei":
                failures.append(f"Logged in as '{user_info.get('name')}', lacking write access to 'Project-Ikusei'.")
        except Exception as exc:
            failures.append(f"Hugging Face auth check failed (run `hf auth login`): {exc}")

    if not args.skip_upload:
        final_name = get_final_model_name(args.tier, args.variant)
        readme = SCRIPTS_DIR.parent / "readme" / "model_cards" / final_name / "README.md"
        if not readme.exists() or readme.stat().st_size == 0:
            failures.append(f"Missing model card {readme} (run `python readme/generate-cards.py` first)")

    if failures:
        print("=" * 72)
        print(f"PIPELINE PREFLIGHT FAILED ({len(failures)} issue(s)) — Halting:")
        for f in failures:
            print("  - " + f)
        print("=" * 72)
        return False

    print(f"[PREFLIGHT OK] RAM ({ram_gb:.1f} GB), Disk ({free_gb:.1f} GB), GPU, packages & files verified.")
    return True


def run_step(step_label: str, cmd: list[str]):
    print("\n" + "=" * 72)
    print(f"RUNNING {step_label}")
    print("  $ " + " ".join(cmd))
    print("=" * 72)
    subprocess.run(cmd, check=True)


def main():
    parser = argparse.ArgumentParser(description="End-to-end Project Ikusei build pipeline (Stages 1-5)")
    parser.add_argument("--tier", choices=TIERS, required=True, help="Model size tier")
    parser.add_argument("--variant", choices=VARIANTS, required=True, help="Specialty variant")
    parser.add_argument("--mode", choices=["kaggle", "full"], default="kaggle", help="Training hardware mode")
    parser.add_argument("--work-dir", type=Path, default=Path("./checkpoints"), help="Checkpoint & artifact root")
    parser.add_argument("--data-dir", type=Path, default=Path("../Datasets"), help="Local Datasets root")
    parser.add_argument("--llamacpp-dir", type=Path, default=Path.home() / "Fork" / "llama.cpp", help="Path to llama.cpp repo")
    parser.add_argument("--grad-accum", type=int, default=16, help="Gradient accumulation steps for Stage 3")
    parser.add_argument("--stage", type=int, choices=[1, 2, 3, 4, 5], default=1, help="Start from stage N (default: 1)")
    parser.add_argument("--public-heretic", action="store_true", help="Make Stage 1 Heretic base repo public")
    parser.add_argument("--skip-gguf", action="store_true", help="Skip Stage 4 GGUF conversion & quantization")
    parser.add_argument("--skip-upload", action="store_true", help="Skip Stage 5 Hugging Face upload")
    parser.add_argument("--preflight-only", action="store_true", help="Run preflight check and exit")
    args = parser.parse_args()

    if not preflight_check(args):
        sys.exit(1)
    if args.preflight_only:
        return

    final_name = get_final_model_name(args.tier, args.variant)
    final_model_dir = args.work_dir / final_name

    if args.stage <= 1:
        cmd1 = [sys.executable, str(SCRIPTS_DIR / "prepare_heretic_base.py"), "--tier", args.tier, "--work-dir", str(args.work_dir)]
        if args.public_heretic:
            cmd1.append("--public")
        run_step("STAGE 1/5: Heretic Refusal Ablation", cmd1)

    if args.stage <= 2:
        run_step("STAGE 2/5: Sparse MoE + MTP Upcycling", [sys.executable, str(SCRIPTS_DIR / "upcycle_moe.py"), "--tier", args.tier, "--work-dir", str(args.work_dir)])

    if args.stage <= 3:
        if has_safetensors(final_model_dir):
            print(f"\n[SKIP] Stage 3 output already exists at: {final_model_dir}")
        else:
            run_step("STAGE 3/5: MoE Training, 4-Bit QAT & Verification", [sys.executable, str(SCRIPTS_DIR / "train_ikusei.py"), "--tier", args.tier, "--variant", args.variant, "--mode", args.mode, "--work-dir", str(args.work_dir), "--data-dir", str(args.data_dir), "--grad-accum", str(args.grad_accum)])

    if args.stage <= 4 and not args.skip_gguf:
        run_step("STAGE 4/5: GGUF Export & Protected Q4_K_M Quantization", [sys.executable, str(SCRIPTS_DIR / "export_gguf.py"), "--model-dir", str(final_model_dir), "--llamacpp-dir", str(args.llamacpp_dir)])

    if args.stage <= 5 and not args.skip_upload:
        run_step("STAGE 5/5: Sync Weights & Model Cards to Hugging Face", [sys.executable, str(SCRIPTS_DIR / "upload_models.py"), "--weights-dir", str(args.work_dir)])

    print(f"\n[ALL DONE] Completed Project Ikusei pipeline for {final_name}!")


if __name__ == "__main__":
    main()

