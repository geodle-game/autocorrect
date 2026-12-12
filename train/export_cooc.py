"""Export the co-occurrence table as a compact JSON for the browser engine.

Loads the clean text, rebuilds the same co-occurrence used in build_dataset.py,
and writes cooc.json: {word: [[neighbour, count], ...], ...} with each word's
neighbours sorted by count desc, truncated to top 40.

Usage:
    python train/export_cooc.py --clean-glob "data/text_sample_*.jsonl" --out cooc.json
"""
import argparse
import glob
import json
import os
import sys
from collections import Counter, defaultdict

COOC_WINDOW = 3
TOP_N = 40
MIN_COUNT = 3


def load_clean(paths):
    for p in paths:
        with open(p, encoding="utf-8") as f:
            for line in f:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if row.get("text"):
                    yield row["text"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean-glob", default="data/text_sample_*.jsonl")
    ap.add_argument("--out", default="cooc.json")
    ap.add_argument("--max-words", type=int, default=4096,
                    help="only export the top-N most frequent words as keys")
    args = ap.parse_args()

    clean_paths = sorted(glob.glob(args.clean_glob))
    if not clean_paths:
        print(f"ERROR: no files match {args.clean_glob}", file=sys.stderr)
        return 1

    print("building co-occurrence...", flush=True)
    freq = Counter()
    cooc = defaultdict(Counter)
    for text in load_clean(clean_paths):
        words = [w.lower() for w in text.split()]
        freq.update(words)
        for i, w in enumerate(words):
            lo, hi = max(0, i - COOC_WINDOW), min(len(words), i + COOC_WINDOW + 1)
            for j in range(lo, hi):
                if j != i:
                    cooc[w][words[j]] += 1

    top_words = [w for w, _ in freq.most_common(args.max_words)]
    out = {}
    for w in top_words:
        top = [(n, c) for n, c in cooc[w].most_common(TOP_N) if c >= MIN_COUNT and n in freq]
        if top:
            out[w] = top

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    print(f"wrote {args.out}: {len(out)} keys, {os.path.getsize(args.out)/1e6:.1f} MB", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
