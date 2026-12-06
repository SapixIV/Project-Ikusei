from pathlib import Path
import pyarrow.parquet as pq

BASE_DIR = Path(__file__).resolve().parent
MIXES = [
    "Project-Ikusei-MAIA-Mix",
    "Project-Ikusei-Archivist-Mix",
    "Project-Ikusei-Playwright-Mix",
]

for mix in MIXES:
    mix_dir = BASE_DIR / mix
    data_dir = mix_dir / "data"
    print(f"\n=== Auditing {mix} ===")

    if not mix_dir.exists():
        print(f"  [MISSING] Directory not found: {mix_dir}")
        continue

    readme = mix_dir / "README.md"
    print(f"  README.md present: {readme.exists()}")

    shards = sorted(data_dir.glob("*.parquet")) if data_dir.exists() else []
    if not shards:
        print(f"  [ERROR] No .parquet shards found in {data_dir}")
        continue

    total_gb = sum(p.stat().st_size for p in shards) / (1024**3)
    print(f"  Found {len(shards)} shards in data/ ({total_gb:.2f} GiB)")

    splits = {
        "train": list((0, 0, 0)),
        "qat": list((0, 0, 0)),
        "verify": list((0, 0, 0)),
    }
    schema_cols = None

    for shard in shards:
        table = pq.read_table(shard)
        if schema_cols is None:
            schema_cols = table.column_names

        prefix = shard.stem.split("-")[0]
        if prefix in splits:
            num_rows = len(table)
            num_tokens = sum(table["num_tokens"].to_pylist())
            num_imgs = sum(len(x) for x in table["images"].to_pylist())
            splits[prefix][0] += num_rows
            splits[prefix][1] += num_tokens
            splits[prefix][2] += num_imgs

    print(f"  Columns: {schema_cols}")
    for split_name, (rows, tokens, imgs) in splits.items():
        print(f"  - {split_name:<6}: {rows:>7,} examples | {tokens:>11,} tokens | {imgs:>6,} images")
