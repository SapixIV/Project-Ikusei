import argparse
import importlib.util
import sys
from pathlib import Path
from huggingface_hub import HfApi

ROOT_DIR = Path(__file__).resolve().parent.parent
README_DIR = ROOT_DIR / "readme"
sys.path.insert(0, str(README_DIR))

from config import HF_NAMESPACE, TIERS, VARIANTS

spec = importlib.util.spec_from_file_location("generate_cards", README_DIR / "generate-cards.py")
gen_cards = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gen_cards)
get_repo_name = gen_cards.get_repo_name

DEFAULT_CARDS_DIR = README_DIR / "model_cards"

COLLECTIONS = {
    "maia": ("Project Ikusei: MAIA Series", "Sparse-upcycled Gemma 4 MoE + MTP models tuned for multimodal personal assistance and agentic tool calling."),
    "archivist": ("Project Ikusei: Archivist Series", "Sparse-upcycled Gemma 4 MoE + MTP models specialized in archival digitization, OCR, and structured metadata."),
    "playwright": ("Project Ikusei: Playwright Series", "Sparse-upcycled Gemma 4 MoE + MTP models engineered for creative writing, worldbuilding, and roleplay."),
}

def preflight_check(api: HfApi, cards_dir: Path) -> bool:
    failures = []
    try:
        user_info = api.whoami()
        orgs = {o["name"] for o in user_info.get("orgs", [])}
        if HF_NAMESPACE not in orgs and user_info.get("name") != HF_NAMESPACE:
            failures.append(f"Logged in as '{user_info.get('name')}', lacking write access to '{HF_NAMESPACE}'.")
    except Exception as exc:
        failures.append(f"Hugging Face auth check failed (run `hf auth login`): {exc}")

    for t in TIERS:
        for v in VARIANTS:
            repo_name = get_repo_name(t, v)
            readme = cards_dir / repo_name / "README.md"
            if not readme.exists() or readme.stat().st_size == 0:
                failures.append(f"Missing {readme} (run `python readme/generate-cards.py` first)")

    if failures:
        print("=" * 72)
        print(f"MODEL UPLOAD PREFLIGHT FAILED ({len(failures)} issue(s)) — Halting:")
        for f in failures:
            print("  - " + f)
        print("=" * 72)
        return False
    return True

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cards-dir", type=Path, default=DEFAULT_CARDS_DIR)
    parser.add_argument("--weights-dir", type=Path, default=None, help="Optional folder containing trained model subdirectories")
    args = parser.parse_args()

    api = HfApi()
    if not preflight_check(api, args.cards_dir):
        sys.exit(1)

    existing_cols = {c.title: c.slug for c in api.list_collections(owner=HF_NAMESPACE)}
    col_slugs = {}
    for v_key, (title, desc) in COLLECTIONS.items():
        if title in existing_cols:
            col_slugs[v_key] = existing_cols[title]
        else:
            col = api.create_collection(title=title, namespace=HF_NAMESPACE, description=desc, private=False)
            col_slugs[v_key] = col.slug
            print(f"[COLLECTION] Created: {title}")

    for t in TIERS:
        for v in VARIANTS:
            repo_name = get_repo_name(t, v)
            repo_id = f"{HF_NAMESPACE}/{repo_name}"
            api.create_repo(repo_id=repo_id, repo_type="model", private=False, exist_ok=True)

            readme_path = args.cards_dir / repo_name / "README.md"
            api.upload_file(
                path_or_fileobj=str(readme_path),
                path_in_repo="README.md",
                repo_id=repo_id,
                repo_type="model",
                commit_message="Update Project Ikusei model card",
            )

            if args.weights_dir and (args.weights_dir / repo_name).exists():
                print(f"  Uploading weights for {repo_id}...")
                api.upload_large_folder(
                    folder_path=str(args.weights_dir / repo_name),
                    repo_id=repo_id,
                    repo_type="model",
                )

            try:
                api.add_collection_item(
                    collection_slug=col_slugs[v["key"]],
                    item_id=repo_id,
                    item_type="model",
                    exists_ok=True,
                )
            except Exception:
                pass
            print(f"[SYNCED] {repo_id}")

    print("\nAll 12 Project Ikusei repositories and 3 Collections are live on Hugging Face!")

if __name__ == "__main__":
    main()
