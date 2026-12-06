import sys
from pathlib import Path
import pyarrow.parquet as pq
from huggingface_hub import HfApi

ORG_NAME = "Project-Ikusei"
VERSION_TAG = "v1.0"

DATASET_FOLDERS = [
    "Project-Ikusei-MAIA-Mix",
    "Project-Ikusei-Archivist-Mix",
    "Project-Ikusei-Playwright-Mix",
]

def is_remote_tagged(api: HfApi, repo_id: str, tag: str) -> bool:
    try:
        refs = api.list_repo_refs(repo_id=repo_id, repo_type="dataset")
        return any(t.name == tag for t in refs.tags)
    except Exception:
        return False

def preflight_check(api: HfApi) -> tuple[bool, list[str]]:
    """Verifies HF authentication, org write access, and local README + Parquet integrity."""
    failures = []
    ready_folders = []

    # 1. Verify Hugging Face login & Project-Ikusei membership
    try:
        user_info = api.whoami()
        orgs = {o["name"] for o in user_info.get("orgs", [])}
        if ORG_NAME not in orgs and user_info.get("name") != ORG_NAME:
            failures.append(f"Logged in as '{user_info.get('name')}', which lacks membership in '{ORG_NAME}'.")
    except Exception as exc:
        failures.append(f"Hugging Face auth check failed (run `hf auth login`): {exc}")

    # 2. Verify local folders, README.md, and readable Parquet shards
    for folder_name in DATASET_FOLDERS:
        local_dir = Path(folder_name)
        readme = local_dir / "README.md"
        data_dir = local_dir / "data"

        if not local_dir.exists():
            failures.append(f"Missing folder: {local_dir}")
            continue
        if not readme.exists() or readme.stat().st_size == 0:
            failures.append(f"Missing or empty README.md in {local_dir} (run `python generate_dataset_cards.py`)")

        for split in ("train", "qat", "verify"):
            shard0 = data_dir / f"{split}-0000.parquet"
            if not shard0.exists() or shard0.stat().st_size == 0:
                failures.append(f"Missing {shard0} (run `python build_mix.py`)")
            else:
                try:
                    meta = pq.read_metadata(shard0)
                    if meta.num_rows == 0:
                        failures.append(f"{shard0} has 0 rows.")
                except Exception as exc:
                    failures.append(f"Corrupt Parquet file {shard0}: {exc}")

        if not any(folder_name in f for f in failures):
            ready_folders.append(folder_name)

    if failures:
        print("=" * 72)
        print(f"UPLOAD PREFLIGHT FAILED ({len(failures)} issue(s)) — Halting before upload:")
        for f in failures:
            print("  - " + f)
        print("=" * 72)
        return False, []

    return True, ready_folders

def main():
    api = HfApi()
    ok, folders = preflight_check(api)
    if not ok:
        sys.exit(1)

    for folder_name in folders:
        repo_id = f"{ORG_NAME}/{folder_name}"
        if is_remote_tagged(api, repo_id, VERSION_TAG):
            print(f"[SKIP] {repo_id} already has tag '{VERSION_TAG}' on Hugging Face.")
            continue

        print(f"\n=== Uploading {repo_id} ({VERSION_TAG}) ===")
        api.create_repo(
            repo_id=repo_id,
            repo_type="dataset",
            private=False,
            exist_ok=True,
        )

        # upload_large_folder handles multi-GB Parquet shards with automatic chunking & retries
        api.upload_large_folder(
            folder_path=str(Path(folder_name)),
            repo_id=repo_id,
            repo_type="dataset",
        )

        api.create_tag(
            repo_id=repo_id,
            tag=VERSION_TAG,
            repo_type="dataset",
            tag_message=f"Initial {VERSION_TAG} release (85M active tokens: 60M train / 15M QAT / 10M verify)",
            exist_ok=True,
        )
        print(f"  [DONE] Uploaded and tagged {repo_id} @ {VERSION_TAG}")

    print("\nAll datasets verified and synced to Hugging Face!")

if __name__ == "__main__":
    main()
