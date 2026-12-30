import argparse
import importlib.util
import os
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
    "maia": (
        "Project Ikusei: MAIA Series",
        "Sparse-upcycled Gemma 4 MoE + MTP models tuned for multimodal personal assistance and agentic tool calling.",
    ),
    "archivist": (
        "Project Ikusei: Archivist Series",
        "Sparse-upcycled Gemma 4 MoE + MTP models specialized in archival digitization, OCR, and structured metadata.",
    ),
    "playwright": (
        "Project Ikusei: Playwright Series",
        "Sparse-upcycled Gemma 4 MoE + MTP models engineered for creative writing, worldbuilding, and roleplay.",
    ),
}


def resolve_token(explicit_token: str | None = None) -> str | None:
    return (
        explicit_token
        or os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    )


def iter_targets(only: str | None):
    for t in TIERS:
        for v in VARIANTS:
            repo_name = get_repo_name(t, v)
            if only and only != repo_name and only != f"{t}-{v}":
                continue
            yield t, v, repo_name


def preflight_check(api: HfApi, cards_dir: Path, hf_org: str, only: str | None) -> bool:
    failures = []
    try:
        user_info = api.whoami()
        user_name = user_info.get("name") or user_info.get("id") or ""
        orgs = {o.get("name") for o in user_info.get("orgs", []) if isinstance(o, dict)}
        if hf_org not in orgs and user_name != hf_org:
            failures.append(
                f"Logged in as '{user_name}', lacking write access to '{hf_org}'."
            )
    except Exception as exc:
        failures.append(f"Hugging Face auth check failed (set HF_TOKEN or run `hf auth login`): {exc}")

    targets = list(iter_targets(only))
    if not targets:
        failures.append(f"No matching tier/variant targets for --only={only!r}.")

    for _, _, repo_name in targets:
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
    parser.add_argument(
        "--weights-dir",
        type=Path,
        default=None,
        help="Optional folder containing trained model subdirectories",
    )
    parser.add_argument("--hf-org", type=str, default=HF_NAMESPACE)
    parser.add_argument("--only", type=str, default=None, help="Optional repo name (or '<tier>-<variant>') to sync")
    parser.add_argument("--token", type=str, default=None, help="Optional HF token override")
    args = parser.parse_args()

    token = resolve_token(args.token)
    api = HfApi(token=token)
    if not preflight_check(api, args.cards_dir, args.hf_org, args.only):
        sys.exit(1)

    existing_cols = {}
    try:
        existing_cols = {c.title: c.slug for c in api.list_collections(owner=args.hf_org)}
    except Exception as exc:
        print(f"[WARN] Could not list collections for '{args.hf_org}': {exc}")

    col_slugs = {}
    for v_key, (title, desc) in COLLECTIONS.items():
        if title in existing_cols:
            col_slugs[v_key] = existing_cols[title]
        else:
            try:
                col = api.create_collection(
                    title=title,
                    namespace=args.hf_org,
                    description=desc,
                    private=False,
                )
                col_slugs[v_key] = col.slug
                print(f"[COLLECTION] Created: {title}")
            except Exception as exc:
                print(f"[WARN] Could not create collection '{title}': {exc}")

    for _, v, repo_name in iter_targets(args.only):
        repo_id = f"{args.hf_org}/{repo_name}"
        api.create_repo(repo_id=repo_id, repo_type="model", private=False, exist_ok=True)

        readme_path = args.cards_dir / repo_name / "README.md"
        api.upload_file(
            path_or_fileobj=str(readme_path),
            path_in_repo="README.md",
            repo_id=repo_id,
            repo_type="model",
            commit_message="Update Project Ikusei model card",
        )

        model_weights_dir = args.weights_dir / repo_name if args.weights_dir else None
        if model_weights_dir and model_weights_dir.exists():
            print(f"  Uploading weights for {repo_id}...")
            api.upload_large_folder(
                folder_path=str(model_weights_dir),
                repo_id=repo_id,
                repo_type="model",
            )

        slug = col_slugs.get(v)
        if slug:
            try:
                api.add_collection_item(
                    collection_slug=slug,
                    item_id=repo_id,
                    item_type="model",
                    exists_ok=True,
                )
            except Exception as exc:
                print(f"  [WARN] Could not add {repo_id} to collection '{slug}': {exc}")
        print(f"[SYNCED] {repo_id}")

    print("\nUpload sync complete.")


if __name__ == "__main__":
    main()