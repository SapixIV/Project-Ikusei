import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

from huggingface_hub import HfApi

SCRIPTS_DIR = Path(__file__).resolve().parent
DEFAULT_LLAMACPP_REPO = "https://github.com/SapixIV/llama.cpp.git"

TIERS = {
    "tane": {
        "display": "Tane",
        "heretic_repo": "Project-Ikusei/Tane-Heretic-Gemma-4-E2B",
        "upcycled_dir": "Tane-Upcycled-Gemma-4-9B-A3B-PLE",
        "final_suffix": "Gemma-4-9B-A3B-PLE-QAT",
        "min_disk_gb": 25.0,
    },
    "naegi": {
        "display": "Naegi",
        "heretic_repo": "Project-Ikusei/Naegi-Heretic-Gemma-4-E4B",
        "upcycled_dir": "Naegi-Upcycled-Gemma-4-21B-A6B-PLE",
        "final_suffix": "Gemma-4-21B-A6B-PLE-QAT",
        "min_disk_gb": 60.0,
    },
    "jumoku": {
        "display": "Jumoku",
        "heretic_repo": "Project-Ikusei/Jumoku-Heretic-Gemma-4-26B-A4B",
        "upcycled_dir": "Jumoku-Upcycled-Gemma-4-46B-A15B",
        "final_suffix": "Gemma-4-46B-A15B-QAT",
        "min_disk_gb": 130.0,
    },
    "sakura": {
        "display": "Sakura",
        "heretic_repo": "Project-Ikusei/Sakura-Heretic-Gemma-4-31B",
        "upcycled_dir": "Sakura-Upcycled-Gemma-4-114B-A39B",
        "final_suffix": "Gemma-4-114B-A39B-QAT",
        "min_disk_gb": 260.0,
    },
}

VARIANTS = ("maia", "archivist", "playwright")


def format_final_name(tier: str, variant: str) -> str:
    cfg = TIERS[tier]
    var_label = variant.upper() if variant == "maia" else variant.capitalize()
    return f"{cfg['display']}-{var_label}-{cfg['final_suffix']}"


def get_free_gb(path: Path) -> float:
    target = path if path.exists() else path.parent
    while not target.exists() and target != target.parent:
        target = target.parent
    usage = shutil.disk_usage(target)
    return usage.free / (1024**3)


def has_safetensors(directory: Path) -> bool:
    return directory.exists() and any(directory.glob("*.safetensors"))


def has_gguf(directory: Path) -> bool:
    return directory.exists() and any(directory.glob("*.gguf"))


def run_step(title: str, cmd: list[str], cwd: Path | None = None):
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)
    print("CMD:", " ".join(cmd))
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=True)


def ensure_llamacpp_ready(llamacpp_dir: Path, llamacpp_repo: str):
    convert_script = llamacpp_dir / "convert_hf_to_gguf.py"
    quantize_bin = llamacpp_dir / "build" / "bin" / "llama-quantize"
    cli_bin = llamacpp_dir / "build" / "bin" / "llama-cli"

    if not llamacpp_dir.exists():
        run_step(
            f"Cloning custom llama.cpp fork -> {llamacpp_dir}",
            ["git", "clone", "--depth", "1", llamacpp_repo, str(llamacpp_dir)],
        )
    elif not convert_script.exists():
        run_step(
            f"Updating existing llama.cpp directory -> {llamacpp_dir}",
            ["git", "-C", str(llamacpp_dir), "pull", "--ff-only"],
        )

    if not (quantize_bin.exists() and cli_bin.exists()):
        build_dir = llamacpp_dir / "build"
        nproc = str(os.cpu_count() or 4)
        run_step(
            "Configuring llama.cpp fork with CMake",
            ["cmake", "-B", str(build_dir), "-S", str(llamacpp_dir), "-DGGML_NATIVE=ON"],
        )
        run_step(
            f"Building llama-quantize & llama-cli ({nproc} threads)",
            ["cmake", "--build", str(build_dir), "--target", "llama-quantize", "llama-cli", "-j", nproc],
        )


def run_preflight(args) -> bool:
    failures = []
    warnings = []
    tier_cfg = TIERS[args.tier]
    final_name = format_final_name(args.tier, args.variant)
    final_model_dir = args.work_dir / final_name

    # 1. Disk space
    free_gb = get_free_gb(args.work_dir)
    min_gb = tier_cfg["min_disk_gb"]
    if free_gb < min_gb:
        failures.append(
            f"Insufficient disk space at {args.work_dir}: {free_gb:.1f} GB free, need >= {min_gb:.1f} GB for tier '{args.tier}'."
        )
    elif free_gb < min_gb * 1.5:
        warnings.append(
            f"Disk space at {args.work_dir} is {free_gb:.1f} GB free (recommended >= {min_gb * 1.5:.1f} GB for intermediate + GGUF artifacts)."
        )

    # 2. Hugging Face auth & write access
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    api = HfApi(token=token)
    try:
        who = api.whoami()
        user_name = who.get("name") or who.get("id") or "authenticated-user"
        print(f"[PREFLIGHT] Hugging Face authenticated as: {user_name}")
    except Exception as exc:
        failures.append(f"Hugging Face authentication failed: {exc}")

    target_repo = f"{args.hf_org}/{final_name}"
    try:
        api.repo_info(repo_id=target_repo, repo_type="model")
        print(f"[PREFLIGHT] Target HF repo exists: {target_repo}")
    except Exception:
        print(f"[PREFLIGHT] Target HF repo '{target_repo}' does not exist yet (will be created during Stage 5 if needed).")

    # 3. Required scripts & Python packages
    for script_name in (
        "prepare_heretic_base.py",
        "upcycle_moe.py",
        "train_ikusei.py",
        "export_gguf.py",
        "upload_models.py",
    ):
        if not (SCRIPTS_DIR / script_name).exists():
            failures.append(f"Missing pipeline script: {SCRIPTS_DIR / script_name}")

    for pkg in ("torch", "transformers", "safetensors", "huggingface_hub", "pyarrow", "PIL", "peft", "bitsandbytes", "torchao"):
        try:
            __import__(pkg)
        except ImportError:
            failures.append(f"Missing Python dependency: `{pkg}`")

    # 4. Stage-specific prerequisites
    upcycled_dir = args.work_dir / tier_cfg["upcycled_dir"]
    if args.stage <= 1 and not has_safetensors(final_model_dir):
        if shutil.which("heretic") is None:
            warnings.append("`heretic` CLI not found in PATH yet; Stage 1 will fail if it only reuses an existing repo or expects `heretic`.")

    if args.stage == 3 and not has_safetensors(final_model_dir) and not args.resume_from:
        if not has_safetensors(upcycled_dir):
            failures.append(
                f"Stage 3 selected, but upcycled checkpoint is missing at {upcycled_dir} and no --resume-from was provided."
            )

    if args.stage == 4 and not args.skip_gguf and not has_gguf(final_model_dir):
        if not has_safetensors(final_model_dir):
            failures.append(
                f"Stage 4 GGUF export selected, but model directory {final_model_dir} has no .safetensors files."
            )

    if args.stage == 5 and not has_safetensors(final_model_
