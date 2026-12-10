"""Download a sample from Geralt-Targaryen/openwebtext2 and write JSONL.

No API key required (public dataset). Uses streaming so we never download
the full parquet set. Writes one JSON object per line: {"text": ...}.

Usage:
    python scripts/download_data.py --limit 20000 --out data/text_sample.jsonl
"""
import argparse
import json
import os
import sys

from datasets import load_dataset

MIN_CHARS = 200


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=20000)
    ap.add_argument("--out", default="data/text_sample.jsonl")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    print("loading dataset (streaming)...", flush=True)
    ds = load_dataset(
        "Geralt-Targaryen/openwebtext2",
        split="train",
        streaming=True,
    )

    kept = 0
    seen = 0
    with open(args.out, "w", encoding="utf-8") as f:
        for row in ds:
            seen += 1
            text = row.get("text", "")
            if len(text) < MIN_CHARS:
                continue
            # collapse pathological whitespace, keep paragraph breaks
            text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
            f.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
            kept += 1
            if kept % 1000 == 0:
                print(f"kept {kept} / seen {seen}", flush=True)
            if kept >= args.limit:
                break

    print(f"done: kept {kept} of {seen} -> {args.out}", flush=True)
    if kept == 0:
        print("ERROR: no rows kept, check dataset name / split", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
