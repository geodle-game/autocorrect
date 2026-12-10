"""Build masked-slot training tuples from clean text with co-occurrence hard negatives.

For each target word in a sentence:
  - target    = the real word at that position
  - distractor = a word sampled from the corpus-wide co-occurrence neighborhood
                 of the target, but NOT present in the actual local window

The distractor is contextually plausible by corpus statistics but wrong in
this specific sentence — a genuine hard negative, no human edit history needed.

Output: train/data.jsonl with tuples:
  {"prev": ..., "target": ..., "distractor": ..., "next": ..., "type": "masked"}

Usage:
    python train/build_dataset.py --max-tuples 50000 --out train/data.jsonl
"""
import argparse
import glob
import json
import os
import random
import sys
from collections import Counter, defaultdict

MIN_WORDS = 8
CONTEXT_WORDS = 6
COOC_WINDOW = 3          # co-occurrence window radius for building the neighborhood
COOC_MIN_COUNT = 3       # ignore ultra-rare co-occurrences
MASK_SAMPLES_PER_DOC = 3
NEG_SAMPLE_POOL = 30     # how many co-occurring words to sample distractor from


def load_clean(paths):
    for p in paths:
        with open(p, encoding="utf-8") as f:
            for line in f:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                text = row.get("text", "")
                if text:
                    yield text


def tokenize(text):
    return text.split()


def build_cooccurrence(clean_paths, vocab_size=5000):
    """Build co-occurrence counts: for each word, which words appear within
    COOC_WINDOW positions of it across the whole corpus."""
    print("building co-occurrence table...", flush=True)
    freq = Counter()
    cooc = defaultdict(Counter)

    for text in load_clean(clean_paths):
        words = [w.lower() for w in tokenize(text)]
        freq.update(words)
        for i, w in enumerate(words):
            if freq[w] < 2:          # skip ultra-rare words to save memory
                continue
            lo = max(0, i - COOC_WINDOW)
            hi = min(len(words), i + COOC_WINDOW + 1)
            for j in range(lo, hi):
                if j == i:
                    continue
                cooc[w][words[j]] += 1

    print(f"  vocab: {len(freq)}, cooc entries: {sum(len(v) for v in cooc.values())}", flush=True)
    return freq, cooc


def make_hard_negative(target, local_window, cooc, freq, rng):
    """Pick a distractor from the target's co-occurrence neighborhood that
    isn't already in the local window. Falls back to a random top-5k word."""
    neighborhood = cooc.get(target.lower(), Counter())
    # filter: must have appeared with the target >= COOC_MIN_COUNT times,
    # and must not be a word already visible in the local context
    local_set = set(w.lower() for w in local_window)
    candidates = [
        w for w, c in neighborhood.items()
        if c >= COOC_MIN_COUNT and w not in local_set and w != target.lower()
    ]
    if candidates:
        # sample from top-N by co-occurrence frequency for a harder negative
        candidates.sort(key=lambda w: -neighborhood[w])
        pool = candidates[:NEG_SAMPLE_POOL]
        return rng.choice(pool)
    # fallback: random from top-5k corpus frequency, not in local window
    top = [w for w, _ in freq.most_common(5000) if w not in local_set and w != target.lower()]
    return rng.choice(top) if top else "the"


def build_tuples(clean_paths, freq, cooc, max_out, rng):
    out = 0
    for text in load_clean(clean_paths):
        words = tokenize(text)
        if len(words) < MIN_WORDS:
            continue
        # sample a few mask positions per document
        possible = list(range(CONTEXT_WORDS, len(words) - CONTEXT_WORDS))
        rng.shuffle(possible)
        for i in possible[:MASK_SAMPLES_PER_DOC]:
            if out >= max_out:
                return
            prev = " ".join(words[max(0, i - CONTEXT_WORDS):i])
            next_ = " ".join(words[i + 1:i + 1 + CONTEXT_WORDS])
            target = words[i]
            # local window used to avoid picking a distractor that's actually visible
            local_window = words[max(0, i - COOC_WINDOW):i] + words[i + 1:i + 1 + COOC_WINDOW]
            distractor = make_hard_negative(target, local_window, cooc, freq, rng)
            yield {
                "prev": prev,
                "target": target,
                "distractor": distractor,
                "next": next_,
                "type": "masked",
            }
            out += 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean-glob", default="data/text_sample_*.jsonl")
    ap.add_argument("--max-tuples", type=int, default=50000)
    ap.add_argument("--out", default="train/data.jsonl")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    clean_paths = sorted(glob.glob(args.clean_glob))
    if not clean_paths:
        print(f"ERROR: no files match {args.clean_glob}", file=sys.stderr)
        return 1
    print(f"clean files: {clean_paths}", flush=True)

    rng = random.Random(args.seed)
    freq, cooc = build_cooccurrence(clean_paths)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    n = 0
    with open(args.out, "w", encoding="utf-8") as f:
        for t in build_tuples(clean_paths, freq, cooc, args.max_tuples, rng):
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
            n += 1
            if n % 5000 == 0:
                print(f"  wrote {n} tuples", flush=True)

    print(f"done: {n} tuples -> {args.out}", flush=True)
    if n == 0:
        print("ERROR: no tuples produced", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
