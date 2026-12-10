"""Build training tuples from clean text + real edit pairs.

Two tuple types:
  masked  -- from text_sample_*.jsonl, target is the real word, distractor
             is a sampled plausible word (hard negative)
  edit    -- from edits.jsonl, target is what the editor changed it TO,
             distractor is what was there before (real human signal)

Output: train/data.jsonl with the same tuple shape, plus a `type` field.

Usage:
    python train/build_dataset.py --max-masked 50000 --out train/data.jsonl
"""
import argparse
import glob
import json
import os
import random
import sys
from collections import Counter

MIN_WORDS = 8
CONTEXT_WORDS = 6          # words of context on each side
MASK_SAMPLES_PER_DOC = 2   # how many masked slots to extract per clean doc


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


def load_edits(path):
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def tokenize(text):
    return text.split()


def build_vocab(clean_paths, max_words=200000):
    """Frequency vocab used to sample hard negatives."""
    c = Counter()
    for text in load_clean(clean_paths):
        c.update(tokenize(text))
    return c


def sample_negatives(vocab, freq, k=20):
    """Sample `k` words weighted by frequency, to use as plausibility distractors."""
    words = freq.most_common(5000)   # top 5k as the plausibility pool
    return [w for w, _ in random.sample(words, min(k, len(words)))]


def masked_tuples(clean_paths, vocab, max_out):
    """Masked-slot objective: target is the real word, distractor is plausible."""
    out = 0
    for text in load_clean(clean_paths):
        words = tokenize(text)
        if len(words) < MIN_WORDS:
            continue
        # choose a mask position that has context on both sides
        for _ in range(MASK_SAMPLES_PER_DOC):
            if out >= max_out:
                return
            i = random.randint(CONTEXT_WORDS, len(words) - CONTEXT_WORDS - 1)
            prev = " ".join(words[max(0, i - CONTEXT_WORDS):i])
            next_ = " ".join(words[i + 1:i + 1 + CONTEXT_WORDS])
            target = words[i]
            # distractor pool: sample a plausible word (top-5k), exclude target
            pool = [w for w in sample_negatives(vocab, vocab, k=40) if w != target]
            if not pool:
                continue
            distractor = random.choice(pool)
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
    ap.add_argument("--edits", default="data/edits.jsonl")
    ap.add_argument("--max-masked", type=int, default=50000)
    ap.add_argument("--out", default="train/data.jsonl")
    args = ap.parse_args()

    clean_paths = sorted(glob.glob(args.clean_glob))
    if not clean_paths:
        print("ERROR: no clean text files match", args.clean_glob, file=sys.stderr)
        return 1
    print(f"clean files: {clean_paths}", flush=True)

    random.seed(0)
    vocab = build_vocab(clean_paths)
    print(f"vocab size: {len(vocab)}", flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    n_masked = n_edit = 0
    with open(args.out, "w", encoding="utf-8") as f:
        for t in masked_tuples(clean_paths, vocab, args.max_masked):
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
            n_masked += 1
            if n_masked % 5000 == 0:
                print(f"masked {n_masked}", flush=True)
        for t in load_edits(args.edits):
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
            n_edit += 1

    print(f"done: {n_masked} masked + {n_edit} edit -> {args.out}", flush=True)
    if n_masked + n_edit == 0:
        print("ERROR: no tuples produced", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
