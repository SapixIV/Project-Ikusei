import argparse
import shutil
import subprocess
import sys
from pathlib import Path


def preflight_check(model_dir: Path, llamacpp_dir: Path) -> bool:
    failures = []
    if not model_dir.exists():
        failures.append(f"Missing trained model directory: {model_dir}")
    else:
        if not (model_dir / "config.json").exists():
            failures.append(f"Missing config.json in {model_dir}")
        if not list(model_dir.glob("*.safetensors")):
            failures.append(f"No .safetensors shards found in {model_dir}")

    conv_script = llamacpp_dir / "convert_hf_to_gguf.py"
    quant_bin = llamacpp_dir / "build" / "bin" / "llama-quantize"
    if not conv_script.exists():
        failures.append(f"Missing {conv_script} (pass --llamacpp-dir pointing to your SapixIV/llama.cpp clone)")
    if not quant_bin.exists():
        failures.append(
            f"Missing compiled binary {quant_bin} "
            f"(build llama.cpp first: `cmake -B build && cmake --build build --target llama-quantize llama-cli -j`)"
        )

    space_anchor = model_dir.parent if model_dir.parent.exists() else Path(".")
    free_gb = shutil.disk_usage(space_anchor).free / (1024**3)
    if free_gb < 35.0:
        failures.append(f"Low disk space ({free_gb:.1f} GB free); need >= 35 GB scratch space for temporary F16 GGUF.")

    if failures:
        print("=" * 72)
        print(f"GGUF EXPORT PREFLIGHT FAILED ({len(failures)} issue(s)) — Halting:")
        for f in failures:
            print("  - " + f)
        print("=" * 72)
        return False
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, required=True, help="Path to finished QAT model folder")
    parser.add_argument("--llamacpp-dir", type=Path, default=Path.home() / "Fork" / "llama.cpp")
    parser.add_argument("--keep-f16", action="store_true", help="Keep intermediate F16 GGUF instead of deleting it")
    args = parser.parse_args()

    out_q4 = args.model_dir / f"{args.model_dir.name}-Q4_K_M.gguf"
    if out_q4.exists() and out_q4.stat().st_size > 0:
        print(f"[SKIP] Quantized GGUF already exists at: {out_q4}")
        return

    if not preflight_check(args.model_dir, args.llamacpp_dir):
        sys.exit(1)

    conv_script = args.llamacpp_dir / "convert_hf_to_gguf.py"
    quant_bin = args.llamacpp_dir / "build" / "bin" / "llama-quantize"
    cli_bin = args.llamacpp_dir / "build" / "bin" / "llama-cli"
    tmp_f16 = args.model_dir / f"{args.model_dir.name}-f16.gguf"

    print(f"\n=== Step 1: Converting {args.model_dir.name} to F16 GGUF ===")
    subprocess.run(
        [sys.executable, str(conv_script), str(args.model_dir), "--outfile", str(tmp_f16), "--outtype", "f16"],
        check=True,
    )

    print(f"\n=== Step 2: Quantizing to Q4_K_M (Protecting Router & MTP Heads) ===")
    subprocess.run(
        [
            str(quant_bin),
            "--tensor-type", "ffn_gate_inp=f32",
            "--tensor-type", "mtp.*=q8_0",
            str(tmp_f16),
            str(out_q4),
            "Q4_K_M",
        ],
        check=True,
    )

    if not args.keep_f16 and tmp_f16.exists():
        tmp_f16.unlink()
        print(f"  [CLEAN] Removed temporary F16 GGUF ({tmp_f16.name})")

    if cli_bin.exists():
        print("\n=== Step 3: Running 32-Token Smoke Test ===")
        subprocess.run(
            [str(cli_bin), "-m", str(out_q4), "-p", "Explain sparse mixture-of-experts in one sentence:", "-n", "32"],
            check=True,
        )

    print(f"\n[DONE] Ready-to-distribute GGUF saved to: {out_q4}")


if __name__ == "__main__":
    main()