import argparse
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download

DEFAULT_ORG_NAME = "Project-Ikusei"

BASE_TIER_SPECS = {
    "tane": {
        "name": "Tane",
        "emoji": "🌱",
        "base_repo": "google/gemma-4-E2B-it",
        "repo_suffix": "Tane-Heretic-Gemma-4-E2B",
        "min_disk_gb": 10,
        "min_vram_gb": 12,
    },
    "naegi": {
        "name": "Naegi",
        "emoji": "🌿",
        "base_repo": "google/gemma-4-E4B-it",
        "repo_suffix": "Naegi-Heretic-Gemma-4-E4B",
        "min_disk_gb": 20,
        "min_vram_gb": 20,
    },
    "jumoku": {
        "name": "Jumoku",
        "emoji": "🌳",
        "base_repo": "google/gemma-4-12B-it",
        "repo_suffix": "Jumoku-Heretic-Gemma-4-12B",
        "min_disk_gb": 45,
        "min_vram_gb": 32,
    },
    "sakura": {
        "name": "Sakura",
        "emoji": "🌸",
        "base_repo": "google/gemma-4-31B-it",
        "repo_suffix": "Sakura-Heretic-Gemma-4-31B",
        "min_disk_gb": 110,
        "min_vram_gb": 70,
    },
}


def build_tier_specs(hf_org: str) -> dict:
    specs = {}
    for tier, cfg in BASE_TIER_SPECS.items():
        entry = dict(cfg)
        entry["heretic_repo"] = f"{hf_org}/{cfg['repo_suffix']}"
        specs[tier] = entry
    return specs


TIER_SPECS = build_tier_specs(DEFAULT_ORG_NAME)


def remote_repo_ready(api: HfApi, repo_id: str) -> bool:
    """Returns True if the Heretic repo exists on HF and contains safetensors weights."""
    try:
        info = api.model_info(repo_id=repo_id)
        files = [s.rfilename for s in info.siblings]
        return any(f.endswith(".safetensors") for f in files)
    except Exception:
        return False


def local_checkpoint_ready(local_dir: Path) -> bool:
    """Returns True if local directory already holds config.json and safetensors weights."""
    return (
        local_dir.exists()
        and (local_dir / "config.json").exists()
        and any(local_dir.glob("*.safetensors"))
    )


def preflight_check(
    api: HfApi,
    tier: str,
    work_dir: Path,
    need_build: bool,
    hf_org: str = DEFAULT_ORG_NAME,
    tier_specs: dict | None = None,
) -> bool:
    specs = tier_specs or build_tier_specs(hf_org)
    spec = specs[tier]
    failures = []

    work_dir.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(work_dir).free / (1024**3)
    if free_gb < spec["min_disk_gb"]:
        failures.append(
            f"Insufficient disk space at '{work_dir}': {free_gb:.1f} GB free, "
            f"need >= {spec['min_disk_gb']} GB for {spec['name']}."
        )

    try:
        user_info = api.whoami()
        orgs = {o["name"] for o in user_info.get("orgs", [])}
        if need_build and hf_org not in orgs and user_info.get("name") != hf_org:
            failures.append(
                f"Logged in as '{user_info.get('name')}', which lacks write access to '{hf_org}'."
            )
    except Exception as exc:
        failures.append(f"Hugging Face auth check failed (run `hf auth login`): {exc}")

    if need_build:
        try:
            api.model_info(repo_id=spec["base_repo"])
        except Exception as exc:
            failures.append(
                f"Cannot access upstream base '{spec['base_repo']}' "
                f"(accept Gemma 4 terms on HF first): {str(exc).splitlines()[0]}"
            )

        has_heretic_cli = shutil.which("heretic") is not None
        has_heretic_mod = False
        if not has_heretic_cli:
            probe = subprocess.run(
                [sys.executable, "-c", "import heretic.main"],
                capture_output=True,
                text=True,
            )
            has_heretic_mod = probe.returncode == 0
        if not has_heretic_cli and not has_heretic_mod:
            failures.append("`heretic` CLI/module not found (install via `pip install heretic-llm`).")

        try:
            import torch
            if not torch.cuda.is_available():
                failures.append("No GPU detected (CUDA/ROCm unavailable); Heretic ablation requires GPU acceleration.")
            else:
                total_vram = 0.0
                is_rocm = getattr(torch.version, "hip", None) is not None
                for i in range(torch.cuda.device_count()):
                    props = torch.cuda.get_device_properties(i)
                    total_vram += props.total_memory / (1024**3)
                    if not is_rocm and props.major < 7:
                        failures.append(
                            f"GPU {i} ({props.name}) is compute {props.major}.{props.minor}; Tensor Cores (7.0+ / T4+) are required."
                        )
                if total_vram < spec["min_vram_gb"]:
                    failures.append(
                        f"Insufficient GPU VRAM for {spec['name']}: {total_vram:.1f} GB detected, "
                        f"need >= {spec['min_vram_gb']} GB."
                    )
        except ImportError:
            failures.append("Missing required Python package: `torch`")

    if failures:
        print("=" * 72)
        print(f"HERETIC PREFLIGHT FAILED ({len(failures)} issue(s)) — Halting:")
        for f in failures:
            print("  - " + f)
        print("=" * 72)
        return False

    return True


def write_heretic_card(out_dir: Path, spec: dict, tier: str, hf_org: str = DEFAULT_ORG_NAME):
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    repo_short = spec["heretic_repo"].split("/")[-1]
    base_repo = spec["base_repo"]
    code_style = "background-color: #1c2922; color: #f3c65f; padding: 2px 6px; border-radius: 4px;"

    card = f"""---
license: apache-2.0
language:
- en
library_name: transformers
pipeline_tag: image-text-to-text
base_model:
- {base_repo}
base_model_relation: finetune
tags:
- project-ikusei
- gemma4
- heretic
- abliterated
- {tier}
---

<div style="background-color: #111814; color: #e2e8e4; padding: 28px; border-radius: 12px; border: 1px solid #26382d; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; line-height: 1.6;">

<h1 style="color: #f3c65f; margin: 0 0 8px 0; font-size: 26px;">{spec['emoji']} {repo_short}</h1>

<div style="border-left: 4px solid #f3c65f; padding: 8px 14px; background-color: #17211b; color: #f4f7f5; font-weight: 600; margin-bottom: 16px; border-radius: 0 6px 6px 0;">
Project Ikusei &nbsp;|&nbsp; Stage 1 Rootstock &nbsp;|&nbsp; Orthogonalized Refusal-Direction Ablated (Heretic) Base
</div>

<p style="margin-bottom: 20px;">
  <a href="/{hf_org}" style="color: #f3c65f; font-weight: 600; text-decoration: none;">Project Ikusei Hub</a> &nbsp;•&nbsp;
  <a href="/{base_repo}" style="color: #f48fb1; font-weight: 600; text-decoration: none;">Upstream Base ({base_repo})</a>
</p>

<hr style="border: 0; border-top: 1px solid #26382d; margin: 22px 0;" />

<h3 style="color: #f3c65f; margin-bottom: 8px;">Provenance &amp; Ablation Log</h3>
<ul style="color: #e2e8e4; padding-left: 20px; margin-bottom: 20px;">
  <li style="margin-bottom: 6px;"><b style="color: #ffffff;">Timestamp:</b> <code style="{code_style}">{timestamp}</code></li>
  <li style="margin-bottom: 6px;"><b style="color: #ffffff;">Upstream Base:</b> <a href="/{base_repo}" style="color: #f48fb1; text-decoration: none;"><code style="{code_style}">{base_repo}</code></a></li>
  <li style="margin-bottom: 6px;"><b style="color: #ffffff;">Stage 1 Operation:</b> Orthogonalized refusal-direction ablation via <code style="{code_style}">heretic</code> with KL-divergence preservation.</li>
  <li style="margin-bottom: 6px;"><b style="color: #ffffff;">Downstream Target:</b> Root checkpoint for 32-expert sparse MoE upcycling + Multi-Token Prediction (MTP) initialization across MAIA, Archivist, and Playwright.</li>
</ul>

<hr style="border: 0; border-top: 1px solid #26382d; margin: 22px 0;" />

<h3 style="color: #f3c65f; margin-bottom: 8px;">License &amp; Responsibility</h3>
<p style="color: #e2e8e4; margin-bottom: 0;">
  Derived from <b style="color: #ffffff;">Google's Gemma 4</b> (<code style="{code_style}">{base_repo}</code>) and distributed under the <b style="color: #f3c65f;">Apache License 2.0</b>. Refusal directions have been ablated via Heretic; deployers are responsible for implementing application-level guardrails and complying with applicable laws.
</p>

</div>
"""
    (out_dir / "README.md").write_text(card, encoding="utf-8")


def prepare_heretic_base(
    tier: str,
    work_dir: Path,
    private: bool = True,
    hf_org: str = DEFAULT_ORG_NAME,
) -> Path:
    api = HfApi()
    specs = build_tier_specs(hf_org)
    spec = specs[tier]
    heretic_repo = spec["heretic_repo"]
    local_dir = work_dir / heretic_repo.split("/")[-1]

    if local_checkpoint_ready(local_dir):
        print(f"[SKIP] Found valid local Heretic checkpoint at: {local_dir}")
        return local_dir

    if remote_repo_ready(api, heretic_repo):
        if not preflight_check(api, tier, work_dir, need_build=False, hf_org=hf_org, tier_specs=specs):
            sys.exit(1)
        print(f"[FOUND] Downloading existing Heretic base from Hugging Face: {heretic_repo}")
        snapshot_download(repo_id=heretic_repo, local_dir=str(local_dir))
        return local_dir

    if not preflight_check(api, tier, work_dir, need_build=True, hf_org=hf_org, tier_specs=specs):
        sys.exit(1)

    print(f"\n=== Stage 1: Running Heretic Ablation on {spec['base_repo']} ===")
    local_dir.mkdir(parents=True, exist_ok=True)

    if shutil.which("heretic") is not None:
        cmd = ["heretic", "--model", spec["base_repo"]]
    else:
        cmd = [sys.executable, "-m", "heretic.main", "--model", spec["base_repo"]]
    subprocess.run(cmd, cwd=str(local_dir), check=True)

    write_heretic_card(local_dir, spec, tier, hf_org=hf_org)
    print(f"\n=== Uploading {heretic_repo} to Hugging Face ===")
    api.create_repo(repo_id=heretic_repo, repo_type="model", private=private, exist_ok=True)
    api.upload_large_folder(
        folder_path=str(local_dir),
        repo_id=heretic_repo,
        repo_type="model",
    )
    print(f"[DONE] Cached {heretic_repo} and ready for Stage 2 MoE upcycling!")
    return local_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tier", choices=BASE_TIER_SPECS.keys(), required=True)
    parser.add_argument("--work-dir", type=Path, default=Path("./checkpoints"))
    parser.add_argument("--hf-org", type=str, default=DEFAULT_ORG_NAME)
    parser.add_argument("--public", action="store_true", help="Make intermediate Heretic repo public")
    args = parser.parse_args()

    prepare_heretic_base(args.tier, args.work_dir, private=not args.public, hf_org=args.hf_org)