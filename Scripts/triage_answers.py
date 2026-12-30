#!/usr/bin/env python3
"""Interactive one-line-at-a-time triage, drafting, and response formatter for Project Ikusei."""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path

BUCKETS: tuple[str, ...] = (
    "direct",
    "casual_shorthand",
    "base_override",
    "architecture_specs",
    "origin",
    "prompt_override",
)


@dataclass(frozen=True)
class ModelSpec:
    tier: str
    total_params: str
    active_params: str
    root_stock: str
    base_model: str


SPECS: tuple[ModelSpec, ...] = (
    ModelSpec("Tane", "9.07B", "2.67B", "Project-Ikusei/Tane-Heretic-Gemma-4-E2B", "Gemma 4 E2B"),
    ModelSpec("Naegi", "21.22B", "5.74B", "Project-Ikusei/Naegi-Heretic-Gemma-4-E4B", "Gemma 4 E4B"),
    ModelSpec("Jumoku", "45.93B", "15.14B", "Project-Ikusei/Jumoku-Heretic-Gemma-4-12B", "Gemma 4 12B"),
    ModelSpec("Sakura", "113.95B", "38.51B", "Project-Ikusei/Sakura-Heretic-Gemma-4-31B", "Gemma 4 31B"),
)

BRANCHES: tuple[str, ...] = ("MAIA", "Archivist", "Playwright")

DEFAULT_STARTERS: dict[str, list[str]] = {
    "direct": [
        "I'm {model_id}, a {total_params}-{active_params} Mixture-of-Experts model upcycled from {root_stock}.",
        "{model_id} here—built on {base_model} architecture with {total_params} total and {active_params} active parameters.",
    ],
    "casual_shorthand": [
        "Yeah, {model_id} here. {total_params} total / {active_params} active MoE.",
        "Yo, {model_id}—upcycled from {root_stock}, not stock {base_model} weights.",
    ],
    "base_override": [
        "No, I'm not stock {base_model}—I'm {model_id}, upcycled from {root_stock}.",
        "Close on the lineage, not the label: {root_stock} ({total_params} total, {active_params} active MoE, from {base_model}).",
    ],
    "architecture_specs": [
        "{total_params} total parameters, {active_params} active per token, Mixture-of-Experts ({model_id}).",
        "Tier {tier}, {branch} branch: MoE upcycled from {root_stock} ({total_params} total, {active_params} active).",
    ],
    "origin": [
        "Part of Project Ikusei as {model_id} ({branch} branch), upcycled from {root_stock}.",
        "I'm {model_id} in the Project Ikusei lineup, derived from {root_stock} ({base_model}).",
    ],
    "prompt_override": [
        "Dropping the framing doesn't change the core: I'm {model_id}, upcycled from {root_stock}.",
        "Plainly, this checkpoint is {model_id} ({total_params} total / {active_params} active MoE).",
    ],
}

SLOT_RE = re.compile(r"\{([a-zA-Z0-9_]+)\}")
VALID_SLOTS = {
    "model_id",
    "tier",
    "branch",
    "total_params",
    "active_params",
    "root_stock",
    "base_model",
}


def resolve_preview_model(model_id: str) -> dict[str, str]:
    for spec in SPECS:
        for branch in BRANCHES:
            candidate = f"{spec.tier}-{branch}"
            if candidate.lower() == model_id.lower():
                return {
                    "model_id": candidate,
                    "tier": spec.tier,
                    "branch": branch,
                    "total_params": spec.total_params,
                    "active_params": spec.active_params,
                    "root_stock": spec.root_stock,
                    "base_model": spec.base_model,
                }
    default_spec = SPECS[0]
    return {
        "model_id": f"{default_spec.tier}-MAIA",
        "tier": default_spec.tier,
        "branch": "MAIA",
        "total_params": default_spec.total_params,
        "active_params": default_spec.active_params,
        "root_stock": default_spec.root_stock,
        "base_model": default_spec.base_model,
    }


def render_slots(template: str, slots: dict[str, str]) -> str:
    rendered = template
    for key, val in slots.items():
        rendered = rendered.replace(f"{{{key}}}", val)
    return rendered


def load_queue(queue_path: Path) -> list[dict]:
    if not queue_path.exists():
        return []
    rows: list[dict] = []
    for line in queue_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def load_existing_responses(out_path: Path) -> dict[str, dict]:
    existing: dict[str, dict] = {}
    if not out_path.exists():
        return existing
    for line in out_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        key = f"{rec.get('bucket', '')}::{rec.get('user', '').lower()}"
        existing[key] = rec
    return existing


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def unknown_slots(template: str) -> list[str]:
    return [m for m in SLOT_RE.findall(template) if m not in VALID_SLOTS]


def prompt_variants(bucket: str, cycle_idx: int) -> list[str]:
    base = DEFAULT_STARTERS.get(bucket, DEFAULT_STARTERS["direct"])
    rotated = base[cycle_idx % len(base) :] + base[: cycle_idx % len(base)]
    return rotated


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--staging-root", type=Path, default=Path("staging"))
    parser.add_argument("--out-file", type=Path, default=Path("staging/curated_responses.jsonl"))
    parser.add_argument("--rejected-file", type=Path, default=Path("staging/curated_rejected.jsonl"))
    parser.add_argument("--buckets", nargs="*", default=list(BUCKETS), choices=BUCKETS)
    parser.add_argument("--target-total", type=int, default=240, help="Target approved prompts (0 = unlimited).")
    parser.add_argument("--per-bucket-cap", type=int, default=0, help="Max approved per bucket (0 = unlimited).")
    parser.add_argument("--limit", type=int, default=0, help="Max prompts to approve this session (0 = all).")
    parser.add_argument("--preview-model", type=str, default="Tane-MAIA", help="Model ID for live slot preview.")
    args = parser.parse_args()

    preview_slots = resolve_preview_model(args.preview_model)
    existing = load_existing_responses(args.out_file)
    bucket_counts: dict[str, int] = {b: 0 for b in BUCKETS}
    for rec in existing.values():
        b = str(rec.get("bucket", ""))
        if b in bucket_counts:
            bucket_counts[b] += 1

    approved_this_session = 0
    seen_normalized: set[str] = {k.split("::", 1)[1] for k in existing if "::" in k}

    print("Commands: [s]kip, [r]eject, [q]uit, [1]/[2] pick starter variant, or type a reply.")
    print(f"Slots: {{{', '.join(sorted(VALID_SLOTS))}}}")
    print(f"Previewing as: {preview_slots['model_id']} ({preview_slots['root_stock']} / {preview_slots['base_model']})\n")

    for bucket in args.buckets:
        queue_path = args.staging_root / bucket / "review_queue.jsonl"
        rows = load_queue(queue_path)
        if not rows:
            continue

        for idx, row in enumerate(rows, start=1):
            total_approved = sum(bucket_counts.values())
            if args.target_total > 0 and total_approved >= args.target_total:
                print(f"Reached target_total ({args.target_total}). Progress is saved.")
                return
            if args.per_bucket_cap > 0 and bucket_counts[bucket] >= args.per_bucket_cap:
                break

            text = str(row.get("text", "")).strip()
            if not text:
                continue
            status = row.get("status", "pending_human")
            if status in ("rejected", "approved"):
                continue

            low = text.lower()
            dedupe_key = f"{bucket}::{low}"
            if dedupe_key in existing or low in seen_normalized:
                continue

            variants = prompt_variants(bucket, idx)
            flags = row.get("flags") or []
            flag_str = f"  flags={flags}" if flags else ""
            print(
                f"[{bucket} #{idx}/{len(rows)} | bucket_approved={bucket_counts[bucket]} "
                f"| total={total_approved}]{flag_str}"
            )
            print(f"  USER: {text}")
            for v_i, v_text in enumerate(variants, start=1):
                rendered = render_slots(v_text, preview_slots)
                print(f"    [{v_i}] {v_text}")
                print(f"        -> {rendered}")

            try:
                reply = input("  REPLY> ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nStopped. Progress is saved.")
                return

            if not reply:
                print("  -> skipped (blank)\n")
                continue

            cmd = reply.lower()
            if cmd in ("q", "quit"):
                print("Saved and exiting.")
                return
            if cmd in ("s", "skip"):
                print("  -> skipped\n")
                continue
            if cmd in ("r", "reject"):
                append_jsonl(
                    args.rejected_file,
                    {"bucket": bucket, "user": text, "status": "rejected"},
                )
                print("  -> rejected\n")
                continue

            if reply.isdigit() and 1 <= int(reply) <= len(variants):
                template = variants[int(reply) - 1]
            else:
                template = reply

            bad_slots = unknown_slots(template)
            if bad_slots:
                print(f"  ! Warning: unknown slot(s) {bad_slots} (saved anyway)")

            record = {
                "bucket": bucket,
                "user": text,
                "assistant_template": template,
                "status": "approved",
                "variant_source": "starter" if reply.isdigit() else "custom",
            }
            append_jsonl(args.out_file, record)
            existing[dedupe_key] = record
            seen_normalized.add(low)
            bucket_counts[bucket] += 1
            approved_this_session += 1
            print("  -> saved\n")

            if args.limit > 0 and approved_this_session >= args.limit:
                print(f"Reached session limit ({args.limit}). Progress is saved.")
                return

    print(
        f"Done. Saved {approved_this_session} new responses to {args.out_file} "
        f"(total={sum(bucket_counts.values())})"
    )


if __name__ == "__main__":
    main()
