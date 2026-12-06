import subprocess
import sys
from pathlib import Path

CONSTANTS_PATH = Path("gguf-py/gguf/constants.py")
GEMMA_CONV_PATH = Path("conversion/gemma.py")
PATCH_OUT_PATH = Path("project-ikusei-gemma4-mtp.patch")

CONSTANTS_ANCHOR = """        MODEL_TENSOR.PER_LAYER_PROJ_NORM,
        MODEL_TENSOR.PER_LAYER_POST_NORM,
    ],
    MODEL_ARCH.GEMMA4_ASSISTANT: ["""

CONSTANTS_REPLACEMENT = """        MODEL_TENSOR.PER_LAYER_PROJ_NORM,
        MODEL_TENSOR.PER_LAYER_POST_NORM,
        MODEL_TENSOR.NEXTN_EH_PROJ,
        MODEL_TENSOR.NEXTN_HNORM,
    ],
    MODEL_ARCH.GEMMA4_ASSISTANT: ["""

HPARAMS_ANCHOR = """        self.gguf_writer.add_rope_dimension_count(n_rot_full)
        self.gguf_writer.add_rope_dimension_count_swa(n_rot_swa)"""

HPARAMS_REPLACEMENT = """        self.gguf_writer.add_rope_dimension_count(n_rot_full)
        self.gguf_writer.add_rope_dimension_count_swa(n_rot_swa)

        n_mtp = self.find_hparam(["num_mtp_heads", "num_nextn_predict_layers"], optional=True)
        if n_mtp is not None and n_mtp > 0:
            self.gguf_writer.add_nextn_predict_layers(int(n_mtp))"""

TENSOR_ANCHOR = """        if ".per_expert_scale" in name:
            # convert per-expert scale to FFN down scale
            name = self.format_tensor_name(gguf.MODEL_TENSOR.FFN_DOWN_EXP, bid, ".scale")
            yield (name, data_torch)
            return"""

TENSOR_REPLACEMENT = """        if ".per_expert_scale" in name:
            # convert per-expert scale to FFN down scale
            name = self.format_tensor_name(gguf.MODEL_TENSOR.FFN_DOWN_EXP, bid, ".scale")
            yield (name, data_torch)
            return
        if name.startswith("model.mtp_heads."):
            parts = name.split(".")
            if len(parts) == 5 and parts[2].isdigit():
                mtp_bid = self.block_count + int(parts[2])
                if parts[3] == "proj" and parts[4] == "weight":
                    yield (self.format_tensor_name(gguf.MODEL_TENSOR.NEXTN_EH_PROJ, mtp_bid, ".weight"), data_torch)
                    return
                if parts[3] == "norm" and parts[4] == "weight":
                    yield (self.format_tensor_name(gguf.MODEL_TENSOR.NEXTN_HNORM, mtp_bid, ".weight"), data_torch)
                    return"""

def preflight_check() -> bool:
    failures = []
    if not CONSTANTS_PATH.exists():
        failures.append(f"Missing file: {CONSTANTS_PATH}")
    if not GEMMA_CONV_PATH.exists():
        failures.append(f"Missing file: {GEMMA_CONV_PATH}")

    if not failures:
        c_txt = CONSTANTS_PATH.read_text(encoding="utf-8")
        g_txt = GEMMA_CONV_PATH.read_text(encoding="utf-8")

        if CONSTANTS_REPLACEMENT in c_txt and HPARAMS_REPLACEMENT in g_txt and TENSOR_REPLACEMENT in g_txt:
            print("[SKIP] Gemma 4 MTP converter patch is already applied!")
            return True

        if CONSTANTS_ANCHOR not in c_txt:
            failures.append(f"Anchor not found in {CONSTANTS_PATH} (MODEL_ARCH.GEMMA4 tensor list).")
        if HPARAMS_ANCHOR not in g_txt:
            failures.append(f"Anchor not found in {GEMMA_CONV_PATH} (set_gguf_parameters rope block).")
        if TENSOR_ANCHOR not in g_txt:
            failures.append(f"Anchor not found in {GEMMA_CONV_PATH} (modify_tensors per_expert_scale block).")

    if failures:
        print("=" * 72)
        print(f"LLAMA.CPP PATCH PREFLIGHT FAILED ({len(failures)} issue(s)) — Halting:")
        for f in failures:
            print("  - " + f)
        print("=" * 72)
        return False

    return True

def main():
    if not preflight_check():
        sys.exit(1)

    c_txt = CONSTANTS_PATH.read_text(encoding="utf-8")
    if CONSTANTS_REPLACEMENT not in c_txt:
        CONSTANTS_PATH.write_text(c_txt.replace(CONSTANTS_ANCHOR, CONSTANTS_REPLACEMENT, 1), encoding="utf-8")
        print(f"[PATCHED] {CONSTANTS_PATH}")

    g_txt = GEMMA_CONV_PATH.read_text(encoding="utf-8")
    if HPARAMS_REPLACEMENT not in g_txt:
        g_txt = g_txt.replace(HPARAMS_ANCHOR, HPARAMS_REPLACEMENT, 1)
    if TENSOR_REPLACEMENT not in g_txt:
        g_txt = g_txt.replace(TENSOR_ANCHOR, TENSOR_REPLACEMENT, 1)
    GEMMA_CONV_PATH.write_text(g_txt, encoding="utf-8")
    print(f"[PATCHED] {GEMMA_CONV_PATH}")

    # Verify Python syntax of both patched files
    subprocess.run([sys.executable, "-m", "py_compile", str(CONSTANTS_PATH), str(GEMMA_CONV_PATH)], check=True)
    print("[OK] Python syntax check passed on both files.")

    # Export clean unified git diff for Hugging Face model cards & upstream PR review
    diff = subprocess.check_output(["git", "diff", str(CONSTANTS_PATH), str(GEMMA_CONV_PATH)], text=True)
    PATCH_OUT_PATH.write_text(diff, encoding="utf-8")
    print(f"[SAVED] Unified diff exported to {PATCH_OUT_PATH}")

if __name__ == "__main__":
    main()
