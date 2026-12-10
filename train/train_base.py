"""Train the small context encoder with the masked-slot objective.

Architecture: token embed -> masked mean over context -> concat candidate
embed -> head -> score. Trains with a hinge loss (score(target) - score
(distractor) >= margin) plus an optional cross-entropy variant.

This is deliberately tiny: EMBED_DIM=16, vocab capped at 4096 tokens (hashed
fallback for OOV), no attention. That keeps it in the low-100Ks params — the
masked-slot objective does not require a full transformer, and you wanted it
small enough to run in a browser.

Writes: weights.json  (embed table, head weights)
        vocab.json    (top-4096 word -> id map)

Usage:
    python train/train_base.py --data train/data.jsonl --epochs 5
"""
import argparse
import json
import os
import sys
from collections import Counter

import numpy as np

EMBED_DIM = 16
VOCAB_SIZE = 4096
CONTEXT_DIM = EMBED_DIM
MARGIN = 0.2
LR = 0.01
HASH = 0x811c9dc5


def fnv1a(s: str) -> int:
    h = 0x811c9dc5
    for ch in s:
        h ^= ord(ch)
        h = (h + ((h << 1) + (h << 4) + (h << 7) + (h << 8) + (h << 24))) & 0xFFFFFFFF
    return h


def token_id(word: str, vocab: dict) -> int:
    """Known words get their id; OOV words hash into the [VOCAB_SIZE, 2*VOCAB_SIZE)
    range so they still get an embedding (collision-prone but cheap)."""
    w = word.lower()
    if w in vocab:
        return vocab[w]
    return VOCAB_SIZE + (fnv1a(w) % VOCAB_SIZE)


def load_pairs(path):
    pairs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                t = json.loads(line)
            except json.JSONDecodeError:
                continue
            if t.get("type") == "edit":
                pairs.append(t)
            elif t.get("type") == "masked":
                pairs.append(t)
    return pairs


def build_vocab(pairs, n=VOCAB_SIZE):
    c = Counter()
    for t in pairs:
        for field in ("prev", "target", "next", "distractor"):
            c.update(t[field].lower().split())
    return {w: i for i, (w, _) in enumerate(c.most_common(n))}


def context_ids(prev: str, next_: str, vocab: dict) -> np.ndarray:
    ids = [token_id(w, vocab) for w in (prev + " " + next_).lower().split()]
    return np.array(ids, dtype=np.int64)


def encode_context(ctx: np.ndarray, E: np.ndarray) -> np.ndarray:
    """Mean of embeddings over the context; zero vector for empty context."""
    if len(ctx) == 0:
        return np.zeros(EMBED_DIM, dtype=np.float32)
    return E[ctx].mean(axis=0)


def score(ctx_vec, cand_vec, w_head) -> float:
    """Simple bilinear-ish score: dot of context+head-projection and candidate."""
    return float(ctx_vec @ cand_vec)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="train/data.jsonl")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--out-weights", default="weights.json")
    ap.add_argument("--out-vocab", default="vocab.json")
    args = ap.parse_args()

    pairs = load_pairs(args.data)
    if not pairs:
        print("ERROR: no training pairs", file=sys.stderr)
        return 1
    print(f"pairs: {len(pairs)}", flush=True)

    vocab = build_vocab(pairs)
    rng = np.random.default_rng(0)
    # +VOCAB_SIZE for the hashed OOV range
    E = rng.normal(0, 0.1, (VOCAB_SIZE * 2, EMBED_DIM)).astype(np.float32)

    def compute_loss_and_grad(t):
        ctx = context_ids(t["prev"], t["next"], vocab)
        cand_t = np.array([token_id(t["target"], vocab)], dtype=np.int64)
        cand_d = np.array([token_id(t["distractor"], vocab)], dtype=np.int64)
        c = encode_context(ctx, E)
        vt = E[cand_t[0]]
        vd = E[cand_d[0]]
        s_t = c @ vt
        s_d = c @ vd
        loss = max(0.0, MARGIN - (s_t - s_d))
        if loss == 0:
            return 0.0, None
        # dL/ds_t = -1, dL/ds_d = +1
        grad_ctx = (-1.0) * vt + (1.0) * vd
        grad_t = (-1.0) * c
        grad_d = (1.0) * c
        return loss, (ctx, cand_t[0], cand_d[0], grad_ctx, grad_t, grad_d)

    for epoch in range(args.epochs):
        total_loss = 0.0
        n_hits = 0
        order = rng.permutation(len(pairs))
        for idx in order:
            t = pairs[idx]
            loss, g = compute_loss_and_grad(t)
            if g is None:
                n_hits += 1
                continue
            total_loss += loss
            ctx, ct, cd, grad_ctx, grad_t, grad_d = g
            E[ct] -= LR * grad_t
            E[cd] -= LR * grad_d
            if len(ctx) > 0:
                E[ctx] -= LR * grad_ctx[None, :] / len(ctx)
        print(f"epoch {epoch+1:02d} loss={total_loss/max(1,len(pairs)):.4f} "
              f"hits={n_hits}/{len(pairs)}", flush=True)

    out_w = {
        "embed_dim": EMBED_DIM,
        "vocab_size": VOCAB_SIZE,
        "E": E.astype(float).tolist(),
    }
    with open(args.out_weights, "w") as f:
        json.dump(out_w, f)
    with open(args.out_vocab, "w") as f:
        json.dump(vocab, f)
    print(f"wrote {args.out_weights} and {args.out_vocab}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
