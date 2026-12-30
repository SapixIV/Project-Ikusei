import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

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



def get_upcycled_repo_id(args, tier_cfg: dict) -> str:
    if getattr(args, "upcycled_repo", None):
        return args.upcycled_repo
    return f"{args.hf_org}/{tier_cfg['upcycled_dir']}"


def hf_repo_has_safetensors(api: HfApi, repo_id: str) -> bool:
    try:
        info = api.repo_info(repo_id=repo_id, repo_type="model")
        siblings = getattr(info, "siblings", None) or []
        return any((s.rfilename or "").endswith(".safetensors") for s in siblings)
    except Exception:
        return False


def sync_upcycled_to_hf(local_dir: Path, repo_id: str, private: bool = True) -> bool:
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    api = HfApi(token=token)
    try:
        api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
        api.upload_folder(
            folder_path=str(local_dir),
            repo_id=repo_id,
            repo_type="model",
            commit_message=f"Sync upcycled MoE skeleton ({local_dir.name})",
        )
        print(f"[UPCYCLE-HF] Uploaded {local_dir} -> {repo_id}")
        return True
    except Exception as exc:
        print(f"[WARN] Failed to upload upcycled checkpoint to {repo_id}: {exc}")
        return False


def download_upcycled_from_hf(local_dir: Path, repo_id: str) -> bool:
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    try:
        print(f"[UPCYCLE-HF] Checking/downloading cached upcycled skeleton from {repo_id}...")
        local_dir.mkdir(parents=True, exist_ok=True)
        snapshot_download(
            repo_id=repo_id,
            repo_type="model",
            local_dir=str(local_dir),
            token=token,
        )
        if has_safetensors(local_dir):
            print(f"[UPCYCLE-HF] Restored upcycled skeleton to {local_dir}")
            return True
    except Exception as exc:
        print(f"[INFO] No cached upcycled checkpoint pulled from {repo_id} ({exc})")
    return False



def has_heretic_local(heretic_dir: Path) -> bool:
    return (
        heretic_dir.exists()
        and (heretic_dir / "config.json").exists()
        and any(heretic_dir.glob("*.safetensors"))
    )


def download_heretic_from_hf(heretic_dir: Path, repo_id: str) -> bool:
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    try:
        print(f"[HERETIC-HF] Checking/downloading base Heretic weights from {repo_id}...")
        heretic_dir.mkdir(parents=True, exist_ok=True)
        snapshot_download(
            repo_id=repo_id,
            repo_type="model",
            local_dir=str(heretic_dir),
            token=token,
        )
        if has_heretic_local(heretic_dir):
            print(f"[HERETIC-HF] Restored Heretic base to {heretic_dir}")
            return True
    except Exception as exc:
        print(f"[WARN] Failed to pull Heretic base from {repo_id}: {exc}")
    return False

def run_step(title: str, cmd: list[str], cwd: Path | None = None):
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)
    print("CMD:", " ".join(cmd))
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=True)


def resolve_accelerator(requested: str) -> str:
    if requested != "auto":
        return requested
    try:
        import torch_xla.core.xla_model as xm  # noqa: F401
        return "xla"
    except Exception:
        pass
    try:
        import torch
        if torch.cuda.is_available():
            return "rocm" if getattr(torch.version, "hip", None) else "cuda"
    except Exception:
        pass
    return "cpu"


def get_gpu_count() -> int:
    try:
        import torch
        return torch.cuda.device_count() if torch.cuda.is_available() else 0
    except Exception:
        return 0


def trigger_shutdown(grace_sec: int = 10):
    sys.stdout.flush()
    sys.stderr.flush()
    time.sleep(max(0, grace_sec))
    for cmd in (["shutdown", "-h", "now"], ["sudo", "-n", "shutdown", "-h", "now"], ["systemctl", "poweroff"]):
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if res.returncode == 0:
                return
        except FileNotFoundError:
            continue
    print("[SHUTDOWN] Export verified; no privileged shutdown binary available. Stop the session manually.")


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

    accel = resolve_accelerator(args.accelerator)
    required_pkgs = ["torch", "transformers", "safetensors", "huggingface_hub", "pyarrow", "PIL", "peft", "torchao"]
    if accel in ("cuda", "rocm") and args.mode == "kaggle" and not args.fsdp:
        required_pkgs.append("bitsandbytes")
    if accel == "xla":
        required_pkgs.append("torch_xla")
    for pkg in required_pkgs:
        try:
            __import__(pkg)
        except ImportError:
            failures.append(f"Missing Python dependency: `{pkg}`")

    if args.fsdp and accel not in ("cuda", "rocm"):
        warnings.append(f"--fsdp requested with accelerator='{accel}'; FSDP launch is only applied on cuda/rocm.")
    if args.fsdp and get_gpu_count() < 2:
        warnings.append("--fsdp requested with fewer than 2 GPUs; falling back to single-process execution.")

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

    if args.stage == 5 and not has_safetensors(final_model_dir) and not has_gguf(final_model_dir):
        failures.append(
            f"Stage 5 upload selected, but no model/GGUF artifacts found in {final_model_dir}."
        )

    print("\n" + "-" * 78)
    print(
        f"PREFLIGHT SUMMARY | Tier={args.tier} | Variant={args.variant} | Mode={args.mode} | "
        f"Accel={accel} | FSDP={args.fsdp} | CPUOffload={args.fsdp_cpu_offload} | StartStage={args.stage}"
    )
    print(f"Work Dir: {args.work_dir} ({free_gb:.1f} GB free)")
    print(f"Data Dir: {args.data_dir}")
    print(f"llama.cpp Dir: {args.llamacpp_dir} (repo: {args.llamacpp_repo})")
    if args.ckpt_repo:
        print(f"Checkpoint Sync Repo: {args.ckpt_repo} (every {args.ckpt_every_tokens:,} tokens)")
    if args.resume_from:
        print(f"Resume From: {args.resume_from}")
    print("-" * 78)

    for w in warnings:
        print("[WARN] " + w)

    if failures:
        print("\nPREFLIGHT FAILED:")
        for f in failures:
            print("  - " + f)
        return False

    print("[PREFLIGHT] All checks passed.")
    return True


def main():
    parser = argparse.ArgumentParser(description="End-to-end Project Ikusei cultivation pipeline.")
    parser.add_argument("--tier", choices=TIERS.keys(), required=True)
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--mode", choices=["kaggle", "full"], default="kaggle")
    parser.add_argument("--stage", type=int, choices=[1, 2, 3, 4, 5], default=1)
    parser.add_argument("--work-dir", type=Path, default=Path.home() / "checkpoints")
    parser.add_argument("--data-dir", type=Path, default=Path.home() / "datasets")
    parser.add_argument("--llamacpp-dir", type=Path, default=Path.home() / "Fork" / "llama.cpp")
    parser.add_argument("--llamacpp-repo", type=str, default=DEFAULT_LLAMACPP_REPO)
    parser.add_argument("--hf-org", type=str, default="Project-Ikusei")
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--skip-gguf", action="store_true")
    parser.add_argument("--skip-upload", action="store_true")
    parser.add_argument("--upcycled-repo", type=str, default=None, help="HF model repo ID for caching/reusing Stage 2 upcycled skeleton")
    parser.add_argument("--no-upcycled-cache", action="store_true", help="Disable checking/uploading the HF upcycled skeleton repo")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--resume-from", type=str, default=None, help="Local checkpoint path or HF model repo ID for Stage 3")
    parser.add_argument("--ckpt-repo", type=str, default=None, help="Private HF model repo overwritten with latest Stage 3 checkpoint")
    parser.add_argument("--ckpt-every-tokens", type=int, default=5_000_000, help="Overwrite latest Stage 3 checkpoint every N tokens")
    parser.add_argument("--accelerator", choices=["auto", "cuda", "rocm", "xla", "cpu"], default="auto")
    parser.add_argument("--fsdp", action="store_true", help="Enable PyTorch FSDP across multi-GPU CUDA/ROCm in Stage 3")
    parser.add_argument(
        "--fsdp-sharding-strategy",
        choices=["FULL_SHARD", "SHARD_GRAD_OP", "HYBRID_SHARD"],
        default="FULL_SHARD",
    )
    parser.add_argument("--fsdp-cpu-offload", action="store_true", help="Pass --fsdp-cpu-offload to Stage 3 FSDP")
    parser.add_argument("--shutdown-on-export", action="store_true", help="Shut down session only after export/upload succeeds")
    parser.add_argument("--shutdown-grace-sec", type=int, default=10)
    args = parser.parse_args()

    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.data_dir.mkdir(parents=True, exist_ok=True)

    if not run_preflight(args):
        sys.exit(1)

    if args.preflight_only:
        return

    tier_cfg = TIERS[args.tier]
    final_name = format_final_name(args.tier, args.variant)
    final_model_dir = args.work_dir / final_name
    upcycled_dir = args.work_dir / tier_cfg["upcycled_dir"]
    accel = resolve_accelerator(args.accelerator)
    gpu_count = get_gpu_count()
    use_fsdp_launch = args.fsdp and accel in ("cuda", "rocm") and gpu_count >= 2

    # Stage 1: Heretic base preparation
    if args.stage <= 1 and not has_safetensors(final_model_dir):
        cmd1 = [
            sys.executable,
            str(SCRIPTS_DIR / "prepare_heretic_base.py"),
            "--tier", args.tier,
            "--work-dir", str(args.work_dir),
            "--hf-org", args.hf_org,
        ]
        run_step("STAGE 1/5: Heretic Base Preparation", cmd1)

    # Stage 2: Sparse MoE upcycling (with HF cache check + upload)
    upcycled_repo = get_upcycled_repo_id(args, tier_cfg)
    use_upcycled_cache = not args.no_upcycled_cache
    if args.stage <= 2 and not has_safetensors(final_model_dir):
        if has_safetensors(upcycled_dir):
            print(f"\n[SKIP] Stage 2 upcycled model already exists at: {upcycled_dir}")
            if use_upcycled_cache and not args.skip_upload:
                api = HfApi(token=os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"))
                if not hf_repo_has_safetensors(api, upcycled_repo):
                    sync_upcycled_to_hf(upcycled_dir, upcycled_repo)
        else:
            pulled = False
            if use_upcycled_cache and not args.resume_from:
                pulled = download_upcycled_from_hf(upcycled_dir, upcycled_repo)
            if not pulled:
                heretic_dir = args.work_dir / f"{tier_cfg['display']}-Heretic-Gemma-4-E2B"
                if args.tier != "tane":
                    # Fall back to convention if needed
                    heretic_dir = args.work_dir / tier_cfg["heretic_repo"].split("/")[-1]
                if not has_heretic_local(heretic_dir) and tier_cfg.get("heretic_repo"):
                    download_heretic_from_hf(heretic_dir, tier_cfg["heretic_repo"])
                cmd2 = [
                    sys.executable,
                    str(SCRIPTS_DIR / "upcycle_moe.py"),
                    "--tier", args.tier,
                    "--work-dir", str(args.work_dir),
                ]
                run_step("STAGE 2/5: Sparse MoE + MTP Upcycling", cmd2)
                if use_upcycled_cache and not args.skip_upload and has_safetensors(upcycled_dir):
                    sync_upcycled_to_hf(upcycled_dir, upcycled_repo)

    # Stage 3: MoE training, 4-bit QAT & verification
    if args.stage <= 3:
        if has_safetensors(final_model_dir):
            print(f"\n[SKIP] Stage 3 output already exists at: {final_model_dir}")
        else:
            train_args = [
                str(SCRIPTS_DIR / "train_ikusei.py"),
                "--tier", args.tier,
                "--variant", args.variant,
                "--mode", args.mode,
                "--work-dir", str(args.work_dir),
                "--data-dir", str(args.data_dir),
                "--grad-accum", str(args.grad_accum),
                "--accelerator", accel,
                "--ckpt-every-tokens", str(args.ckpt_every_tokens),
            ]
            if args.resume_from:
                train_args.extend(["--resume-from", args.resume_from])
            if args.ckpt_repo:
                train_args.extend(["--ckpt-repo", args.ckpt_repo])
            if use_fsdp_launch:
                train_args.extend(["--fsdp", "--fsdp-sharding-strategy", args.fsdp_sharding_strategy])
                if args.fsdp_cpu_offload:
                    train_args.append("--fsdp-cpu-offload")
                cmd3 = [
                    "torchrun",
                    "--standalone",
                    f"--nproc_per_node={gpu_count}",
                    *train_args,
                ]
            else:
                cmd3 = [sys.executable, *train_args]
            run_step("STAGE 3/5: MoE Training, 4-Bit QAT & Verification", cmd3)

        if has_safetensors(final_model_dir) and upcycled_dir.exists():
            print(f"[CLEANUP] Removing intermediate upcycled folder to save disk space: {upcycled_dir}")
            shutil.rmtree(upcycled_dir, ignore_errors=True)

    # Stage 4: GGUF export & quantization
    if args.stage <= 4 and not args.skip_gguf:
        if has_gguf(final_model_dir):
            print(f"\n[SKIP] Stage 4 GGUF already exists in: {final_model_dir}")
        else:
            ensure_llamacpp_ready(args.llamacpp_dir, args.llamacpp_repo)
            cmd4 = [
                sys.executable,
                str(SCRIPTS_DIR / "export_gguf.py"),
                "--model-dir", str(final_model_dir),
                "--llamacpp-dir", str(args.llamacpp_dir),
            ]
            run_step("STAGE 4/5: GGUF Conversion & Quantization", cmd4)

    # Stage 5: Upload to Hugging Face Hub
    if args.stage <= 5 and not args.skip_upload:
        cmd5 = [
            sys.executable,
            str(SCRIPTS_DIR / "upload_models.py"),
            "--weights-dir", str(args.work_dir),
            "--hf-org", args.hf_org,
            "--only", final_name,
        ]
        run_step("STAGE 5/5: Upload Artifacts to Hugging Face Hub", cmd5)

    print("\n[PIPELINE COMPLETE] Finished requested Project Ikusei stages.")

    export_verified = has_safetensors(final_model_dir) or has_gguf(final_model_dir)
    if args.shutdown_on_export and export_verified:
        if accel == "xla":
            try:
                import torch_xla.core.xla_model as xm
                xm.rendezvous("ikusei_export_done")
            except Exception:
                pass
        trigger_shutdown(args.shutdown_grace_sec)


if __name__ == "__main__":
    main()