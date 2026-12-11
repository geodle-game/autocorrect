"""Train the small context encoder with the masked-slot objective.

Features:
  - dev split (10%) never trained on, reported every epoch (overfit signal)
  - resample every N epochs (new mask positions/distractors from --data)
  - warm start from prior weights.json + vocab.json if present, so chained
    rounds continue learning instead of resetting the embedding table

Writes: weights.json (embed table) and vocab.json (word -> id map).

Usage:
    python train/train_base.py --epochs 20 --resample-every 5
"""
import argparse
import json
import os
import sys
from collections import Counter

import numpy as np

EMBED_DIM = 16
VOCAB_SIZE = 4096
MARGIN = 0.2
LR = 0.01
DEV_FRAC = 0.10


def fnv1a(s: str) -> int:
    h = 0x811c9dc5
    for ch in s:
        h ^= ord(ch)
        h = (h + ((h << 1) + (h << 4) + (h << 7) + (h << 8) + (h << 24))) & 0xFFFFFFFF
    return h


def token_id(word: str, vocab: dict) -> int:
    w = word.lower()
    if w in vocab:
        return vocab[w]
    return VOCAB_SIZE + (fnv1a(w) % VOCAB_SIZE)


def load_tuples(path):
    tuples = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                tuples.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return tuples


def build_vocab(tuples, n=VOCAB_SIZE):
    c = Counter()
    for t in tuples:
        for field in ("prev", "target", "next", "distractor"):
            c.update(t[field].lower().split())
    return {w: i for i, (w, _) in enumerate(c.most_common(n))}


def context_ids(prev: str, next_: str, vocab: dict) -> np.ndarray:
    ids = [token_id(w, vocab) for w in (prev + " " + next_).lower().split()]
    return np.array(ids, dtype=np.int64)


def encode_context(ctx: np.ndarray, E: np.ndarray) -> np.ndarray:
    if len(ctx) == 0:
        return np.zeros(EMBED_DIM, dtype=np.float32)
    return E[ctx].mean(axis=0)


def eval_hits(tuples, E, vocab):
    hits = 0
    for t in tuples:
        ctx = context_ids(t["prev"], t["next"], vocab)
        c = encode_context(ctx, E)
        s_t = c @ E[token_id(t["target"], vocab)]
        s_d = c @ E[token_id(t["distractor"], vocab)]
        if s_t - s_d >= MARGIN:
            hits += 1
    return hits, len(tuples)


def train_epoch(train_tuples, E, vocab, rng):
    total_loss = 0.0
    hits = 0
    order = rng.permutation(len(train_tuples))
    for idx in order:
        t = train_tuples[idx]
        ctx = context_ids(t["prev"], t["next"], vocab)
        ct = token_id(t["target"], vocab)
        cd = token_id(t["distractor"], vocab)
        c = encode_context(ctx, E)
        vt = E[ct]
        vd = E[cd]
        s_t = c @ vt
        s_d = c @ vd
        loss = max(0.0, MARGIN - (s_t - s_d))
        if loss == 0:
            hits += 1
            continue
        total_loss += loss
        grad_ctx = -vt + vd
        E[ct] -= LR * (-c)
        E[cd] -= LR * (c)
        if len(ctx) > 0:
            E[ctx] -= LR * grad_ctx[None, :] / len(ctx)
    return total_loss / max(1, len(train_tuples)), hits


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="train/data.jsonl")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--resample-every", type=int, default=5)
    ap.add_argument("--out-weights", default="weights.json")
    ap.add_argument("--out-vocab", default="vocab.json")
    args = ap.parse_args()

    tuples = load_tuples(args.data)
    if not tuples:
        print("ERROR: no training tuples", file=sys.stderr)
        return 1

    # --- vocab: prefer prior vocab so token ids stay stable across rounds ---
    if os.path.exists(args.out_vocab):
        try:
            vocab = json.load(open(args.out_vocab))
            print(f"loaded prior vocab ({len(vocab)} words)", flush=True)
        except Exception as e:
            print(f"could not load prior vocab ({e}), building fresh", flush=True)
            vocab = build_vocab(tuples)
    else:
        vocab = build_vocab(tuples)

    rng = np.random.default_rng(0)
    rng_shuffle = np.random.default_rng(1)
    perm = rng_shuffle.permutation(len(tuples))
    dev_n = int(len(tuples) * DEV_FRAC)
    dev_set = [tuples[i] for i in perm[:dev_n]]
    train_set = [tuples[i] for i in perm[dev_n:]]
    print(f"train: {len(train_set)}, dev: {len(dev_set)}, vocab: {len(vocab)}", flush=True)

    # --- embeddings: warm start from prior weights if present ---
    E = rng.normal(0, 0.1, (VOCAB_SIZE * 2, EMBED_DIM)).astype(np.float32)
    if os.path.exists(args.out_weights):
        try:
            prior = json.load(open(args.out_weights))
            if prior.get("embed_dim") == EMBED_DIM and prior.get("vocab_size") == VOCAB_SIZE:
                E = np.array(prior["E"], dtype=np.float32)
                print(f"warm start from {args.out_weights}", flush=True)
            else:
                print("weights.json dims mismatch, cold start", flush=True)
        except Exception as e:
            print(f"could not load prior weights ({e}), cold start", flush=True)

    for epoch in range(args.epochs):
        if epoch > 0 and args.resample_every > 0 and epoch % args.resample_every == 0:
            print(f"--- resampling at epoch {epoch+1} ---", flush=True)
            tuples = load_tuples(args.data)
            rng_shuffle = np.random.default_rng(epoch + 1)
            perm = rng_shuffle.permutation(len(tuples))
            dev_n = int(len(tuples) * DEV_FRAC)
            dev_set = [tuples[i] for i in perm[:dev_n]]
            train_set = [tuples[i] for i in perm[dev_n:]]

        loss, train_hits = train_epoch(train_set, E, vocab, rng)
        dev_hits, dev_total = eval_hits(dev_set, E, vocab)
        print(f"epoch {epoch+1:02d} loss={loss:.4f} "
              f"train_hits={train_hits}/{len(train_set)} "
              f"dev_hits={dev_hits}/{dev_total}", flush=True)

    out_w = {"embed_dim": EMBED_DIM, "vocab_size": VOCAB_SIZE, "E": E.astype(float).tolist()}
    with open(args.out_weights, "w") as f:
        json.dump(out_w, f)
    with open(args.out_vocab, "w") as f:
        json.dump(vocab, f)
    print(f"wrote {args.out_weights} and {args.out_vocab}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
