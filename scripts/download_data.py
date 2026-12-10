"""Download a sample from Geralt-Targaryen/openwebtext2 and write chunked JSONL.

No API key required (public dataset). Streams rows so we never download the
full parquet set. Splits output into files under ~92 MB each to stay under
GitHub's 100 MB per-file push limit.

Writes: data/text_sample_00.jsonl, text_sample_01.jsonl, ...

Usage:
    python scripts/download_data.py --limit 20000 --outdir data --max-mb 92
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
    ap.add_argument("--outdir", default="data")
    ap.add_argument("--max-mb", type=float, default=92.0)
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    max_bytes = int(args.max_mb * 1024 * 1024)

    print("loading dataset (streaming)...", flush=True)
    ds = load_dataset(
        "Geralt-Targaryen/openwebtext2",
        split="train",
        streaming=True,
    )

    kept = 0
    seen = 0
    chunk_idx = 0
    chunk_bytes = 0
    paths = []

    def open_chunk(i):
        p = os.path.join(args.outdir, f"text_sample_{i:02d}.jsonl")
        paths.append(p)
        return open(p, "w", encoding="utf-8"), p

    f, path = open_chunk(chunk_idx)
    try:
        for row in ds:
            seen += 1
            text = row.get("text", "")
            if len(text) < MIN_CHARS:
                continue
            text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
            line = json.dumps({"text": text}, ensure_ascii=False) + "\n"
            b = len(line.encode("utf-8"))

            # roll to a new chunk *before* writing if this line would
            # push the current file over the cap
            if chunk_bytes + b > max_bytes and chunk_bytes > 0:
                f.close()
                print(f"closed {path} ({chunk_bytes/1e6:.1f} MB)", flush=True)
                chunk_idx += 1
                chunk_bytes = 0
                f, path = open_chunk(chunk_idx)

            f.write(line)
            chunk_bytes += b
            kept += 1

            if kept % 1000 == 0:
                print(f"kept {kept} / seen {seen} "
                      f"(chunk {chunk_idx}, {chunk_bytes/1e6:.1f} MB)", flush=True)
            if kept >= args.limit:
                break
    finally:
        f.close()
        print(f"closed {path} ({chunk_bytes/1e6:.1f} MB)", flush=True)

    print(f"done: kept {kept} of {seen} -> {len(paths)} files", flush=True)
    for p in paths:
        print(f"  {p}  {os.path.getsize(p)/1e6:.1f} MB", flush=True)
    if kept == 0:
        print("ERROR: no rows kept", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
