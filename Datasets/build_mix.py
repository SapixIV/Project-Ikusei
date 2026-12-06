import json
import random
import shutil
import sys
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer
from tqdm import tqdm

from mix_filters import is_clean_text, normalize_row
from mix_recipes import (
    FALLBACK_SOURCES,
    MIX_RECIPES,
    TARGET_SHARD_TOKENS,
    TOKENS_PER_IMAGE,
    TOTAL_QAT_TOKENS,
    TOTAL_TRAIN_TOKENS,
    TOTAL_VERIFY_TOKENS,
)

TOKENIZER_ID = "google/gemma-4-E2B-it"

class Gemma4TokenCounter:
    """Fast token counter using Gemma 4's tokenizer.json directly without upgrading transformers."""
    def __init__(self, repo_id: str):
        tok_file = hf_hub_download(repo_id=repo_id, filename="tokenizer.json")
        self.tokenizer = Tokenizer.from_file(tok_file)

    def count_tokens(self, messages: list[dict], num_images: int) -> int:
        text = "\n".join(f"<start_of_turn>{m['role']}\n{m['content']}<end_of_turn>" for m in messages)
        text_tokens = len(self.tokenizer.encode(text, add_special_tokens=True).ids)
        return text_tokens + (num_images * TOKENS_PER_IMAGE)

def is_mix_complete(mix_name: str) -> bool:
    """Returns True only if train, qat, and verify Parquet shards all exist."""
    data_dir = Path(mix_name) / "data"
    required = [
        data_dir / "train-0000.parquet",
        data_dir / "qat-0000.parquet",
        data_dir / "verify-0000.parquet",
    ]
    return all(p.exists() and p.stat().st_size > 0 for p in required)

def verify_all_sources() -> bool:
    """Tests 1 row from every unbuilt mix's primary & fallback sources before streaming."""
    seen = {}
    failures = []
    checks = []

    for mix_name, buckets in MIX_RECIPES.items():
        if is_mix_complete(mix_name):
            continue
        for bucket_name, _, sources in buckets:
            for src in sources:
                checks.append((mix_name, bucket_name, src))
        for src in FALLBACK_SOURCES.get(mix_name, []):
            checks.append((mix_name, "FALLBACK", src))

    if not checks:
        return True

    print(f"Running preflight check across {len({c[2] for c in checks})} unique streams...\n")
    for mix_name, bucket_name, (repo_id, config_name, split) in checks:
        key = (repo_id, config_name, split)
        if key not in seen:
            try:
                ds = load_dataset(repo_id, config_name, split=split, streaming=True)
                row = next(iter(ds))
                parsed = normalize_row(row)
                if not parsed:
                    seen[key] = ("SCHEMA_SKIP", f"Unrecognized columns: {list(row.keys())}")
                else:
                    msgs, imgs = parsed
                    seen[key] = ("OK", f"{len(msgs)} turns | {len(imgs)} imgs")
            except Exception as exc:
                seen[key] = ("ERROR", str(exc).splitlines()[0][:120])

        status, detail = seen[key]
        cfg_str = f" ({config_name})" if config_name else ""
        line = f"[{status:<11}] {mix_name} -> {bucket_name}: {repo_id}{cfg_str} | {detail}"
        print(line)
        if status != "OK":
            failures.append(line)

    if failures:
        print("\n" + "=" * 72)
        print(f"PREFLIGHT FAILED ({len(failures)} issue(s)) — Halting before download:")
        for f in failures:
            print("  " + f)
        print("=" * 72)
        return False

    print("\nAll preflight checks passed! Starting dataset build...\n")
    return True

def stream_bucket_examples(
    sources: list,
    counter: Gemma4TokenCounter,
    target_tokens: int,
    filter_slop: bool,
    fallback_sources: list | None = None,
):
    def open_streams(src_list):
        opened = []
        for repo_id, config_name, split in src_list:
            try:
                ds = load_dataset(repo_id, config_name, split=split, streaming=True)
                opened.append(iter(ds.shuffle(seed=42, buffer_size=128)))
            except Exception as exc:
                print(f"  [WARN] Could not open {repo_id} ({config_name}): {exc}")
        return opened

    streams = open_streams(sources)
    collected_examples = []
    collected_tokens = 0
    stream_idx = 0
    using_fallback = False

    pbar = tqdm(total=target_tokens, unit="tok", leave=False)
    while collected_tokens < target_tokens:
        if not streams:
            if not using_fallback and fallback_sources:
                remaining = target_tokens - collected_tokens
                print(f"  [FALLBACK] Primary streams exhausted ({remaining:,} tokens left); switching to fallback pool...")
                streams = open_streams(fallback_sources)
                using_fallback = True
                stream_idx = 0
            if not streams:
                break

        it = streams[stream_idx % len(streams)]
        stream_idx += 1
        try:
            row = next(it)
        except StopIteration:
            streams.pop((stream_idx - 1) % len(streams))
            continue

        parsed = normalize_row(row)
        if not parsed:
            continue

        messages, images = parsed
        joined = "\n".join(m["content"] for m in messages)
        if not is_clean_text(joined, filter_slop=filter_slop):
            continue

        tok_count = counter.count_tokens(messages, len(images))
        collected_examples.append({
            "messages_json": json.dumps(messages, ensure_ascii=False),
            "images": images,
            "num_tokens": tok_count,
        })
        collected_tokens += tok_count
        pbar.update(min(tok_count, max(0, target_tokens - (collected_tokens - tok_count))))

    pbar.close()
    return collected_examples

def write_multimodal_shards(examples: list[dict], out_dir: Path, prefix: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    shard_items = []
    shard_tokens = 0
    shard_num = 0

    def flush():
        nonlocal shard_items, shard_tokens, shard_num
        if not shard_items:
            return
        table = pa.Table.from_pydict({
            "messages": [json.loads(x["messages_json"]) for x in shard_items],
            "images": [x["images"] for x in shard_items],
            "num_tokens": [x["num_tokens"] for x in shard_items],
        })
        path = out_dir / f"{prefix}-{shard_num:04d}.parquet"
        pq.write_table(table, path, compression="zstd")
        print(f"  Saved {path} ({len(shard_items):,} examples | ~{shard_tokens:,} tokens)")
        shard_items = []
        shard_tokens = 0
        shard_num += 1

    for ex in examples:
        shard_items.append(ex)
        shard_tokens += ex["num_tokens"]
        if shard_tokens >= TARGET_SHARD_TOKENS:
            flush()
    flush()

def slice_by_token_budget(examples: list[dict], budget: int, start_idx: int) -> tuple[list[dict], int]:
    picked = []
    acc = 0
    idx = start_idx
    while idx < len(examples) and acc < budget:
        picked.append(examples[idx])
        acc += examples[idx]["num_tokens"]
        idx += 1
    return picked, idx

def build_mix(mix_name: str, buckets: list, counter: Gemma4TokenCounter):
    if is_mix_complete(mix_name):
        print(f"\n[SKIP] {mix_name} already has complete train/qat/verify shards.")
        return

    base_dir = Path(mix_name) / "data"
    if base_dir.exists():
        print(f"\n[CLEAN] Removing incomplete shards in {base_dir}...")
        shutil.rmtree(base_dir)

    print(f"\n=== Building Multimodal {mix_name} (85M Tokens) ===")
    filter_slop = "Playwright" in mix_name
    total_target = TOTAL_TRAIN_TOKENS + TOTAL_QAT_TOKENS + TOTAL_VERIFY_TOKENS
    fallbacks = FALLBACK_SOURCES.get(mix_name, [])
    all_examples = []

    for bucket_name, weight, sources in buckets:
        bucket_tokens = int(total_target * weight)
        print(f"Sampling bucket '{bucket_name}' ({weight:.0%} -> {bucket_tokens:,} tokens)...")
        exs = stream_bucket_examples(sources, counter, bucket_tokens, filter_slop, fallbacks)
        all_examples.extend(exs)

    random.seed(42)
    random.shuffle(all_examples)

    actual_tokens = sum(x["num_tokens"] for x in all_examples)
    train_budget = int(actual_tokens * (TOTAL_TRAIN_TOKENS / total_target))
    qat_budget = int(actual_tokens * (TOTAL_QAT_TOKENS / total_target))

    train_split, cursor = slice_by_token_budget(all_examples, train_budget, 0)
    qat_split, cursor = slice_by_token_budget(all_examples, qat_budget, cursor)
    verify_split = all_examples[cursor:]

    write_multimodal_shards(train_split, base_dir, "train")
    write_multimodal_shards(qat_split, base_dir, "qat")
    write_multimodal_shards(verify_split, base_dir, "verify")

def main():
    if not verify_all_sources():
        sys.exit(1)

    print(f"Loading tokenizer: {TOKENIZER_ID}")
    counter = Gemma4TokenCounter(TOKENIZER_ID)
    for mix_name, buckets in MIX_RECIPES.items():
        build_mix(mix_name, buckets, counter)

if __name__ == "__main__":
    main()
