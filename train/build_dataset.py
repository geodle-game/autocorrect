"""Build (features, label) pairs from Tier A text + Tier B GitHub diffs.
Writes train/data.npz with X (N, 1043) float32 and y (N,) float32.
Mirrors src/core.js extract() exactly."""
import json, random, urllib.request, numpy as np

FEATURE_DIM = 1043
CONTEXT_BUCKETS, APP_BUCKETS, FIELD_BUCKETS = 256, 8, 4
CORRECTION_TYPES = ["homophone", "typo", "style"]

def fnv1a(s: str) -> int:
    h = 0x811c9dc5
    for ch in s:
        h ^= ord(ch)
        h = (h + ((h << 1) + (h << 4) + (h << 7) + (h << 8) + (h << 24))) & 0xFFFFFFFF
    return h

def bucket(s: str, n: int) -> int:
    return fnv1a(s) % n

def extract(prev_word="", next_word="", frm="", to="", app="",
            field_type="textarea", sentence_start=False, sentence_end=False,
            correction_type="typo"):
    x = np.zeros(FEATURE_DIM, dtype=np.float32)
    def set_(i):
        if 0 <= i < FEATURE_DIM: x[i] = 1
    if prev_word: set_(bucket(prev_word.lower(), CONTEXT_BUCKETS))
    if next_word: set_(256 + bucket(next_word.lower(), CONTEXT_BUCKETS))
    if frm: set_(512 + bucket(frm.lower(), CONTEXT_BUCKETS))
    if to: set_(768 + bucket(to.lower(), CONTEXT_BUCKETS))
    if app: set_(1024 + bucket(app, APP_BUCKETS))
    set_(1032 + bucket(field_type, FIELD_BUCKETS))
    if correction_type in CORRECTION_TYPES:
        set_(1036 + CORRECTION_TYPES.index(correction_type))
    if sentence_start: x[1039] = 1
    if sentence_end: x[1040] = 1
    x[1041] = min(len(prev_word), 20) / 10
    x[1042] = min(len(next_word), 20) / 10
    return x

def pairs_from_text(text):
    words = text.split()
    out = []
    for i in range(2, len(words) - 1):
        prev_w, w, next_w = words[i - 1], words[i], words[i + 1]
        # positive: no change
        out.append((extract(prev_w, next_w, w, w), 1.0))
        # negative: a real-word swap in the same slot
        swap = random.choice([t for t in ("their", "there", "to", "too", "your", "youre") if t != w.lower()])
        out.append((extract(prev_w, next_w, w, swap, correction_type="homophone"), 0.0))
    return out

def main():
    random.seed(0)
    url = "https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/train.txt"
    text = urllib.request.urlopen(url).read().decode("utf-8", "ignore")[:200_000]
    pairs = pairs_from_text(text)
    X = np.stack([p[0] for p in pairs]); y = np.array([p[1] for p in pairs], dtype=np.float32)
    np.savez_compressed("train/data.npz", X=X, y=y)
    print(f"wrote {len(y)} pairs -> train/data.npz")

if __name__ == "__main__":
    main()
