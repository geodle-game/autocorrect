// docs/correct.js — correction engine. Pure JS, no DOM.
let WEIGHTS = null, VOCAB = null, COOC = null, VOCAB_IDS = null;

export const EMBED_DIM = 16;
export const VOCAB_SIZE = 4096;
const COOC_WEIGHT = 0.35;
const EDIT_WEIGHT = 0.10;
const SCORE_THRESHOLD = 0.15;   // was 0.0 — raise to stop "hello→help"
const MAX_CANDIDATES = 40;
const COMMON_WORD_RANK = 1000;  // top-N frequent words are never "typos"

// Build a set of the most common words so we can skip them entirely.
let COMMON_WORDS = null;

export function fnv1a(str) {
  let h = 0x811c9dc5;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = (h + ((h << 1) + (h << 4) + (h << 7) + (h << 8) + (h << 24))) >>> 0;
  }
  return h >>> 0;
}

export function tokenId(word, vocab) {
  const w = word.toLowerCase();
  if (Object.prototype.hasOwnProperty.call(vocab, w)) return vocab[w];
  return VOCAB_SIZE + (fnv1a(w) % VOCAB_SIZE);
}

export async function loadModel(weightsUrl, vocabUrl, coocUrl) {
  async function getJSON(url, label) {
    let res;
    try {
      res = await fetch(url, { cache: "no-store" });
    } catch (e) {
      throw new Error(`${label}: fetch failed (${e.message}) url=${url}`);
    }
    if (!res.ok) throw new Error(`${label}: HTTP ${res.status} url=${url}`);
    const text = await res.text();
    if (!text || text.length === 0) throw new Error(`${label}: empty body url=${url}`);
    try {
      return JSON.parse(text);
    } catch (e) {
      throw new Error(`${label}: JSON parse failed (${e.message}) first80=${text.slice(0, 80)}`);
    }
  }

  WEIGHTS = await getJSON(weightsUrl, "weights");
  VOCAB = await getJSON(vocabUrl, "vocab");

  try {
    COOC = await getJSON(coocUrl, "cooc");
  } catch (e) {
    console.warn("[cooc] falling back to empty:", e.message);
    COOC = {};
  }

  if (WEIGHTS.embed_dim !== EMBED_DIM || WEIGHTS.vocab_size !== VOCAB_SIZE) {
    throw new Error(`weights dims mismatch: got ${WEIGHTS.embed_dim}/${WEIGHTS.vocab_size}, expected ${EMBED_DIM}/${VOCAB_SIZE}`);
  }

  // vocab is {word: id}; ids are assigned by frequency in build_vocab,
  // so the words with the smallest ids are the most common.
  const entries = Object.entries(VOCAB).sort((a, b) => a[1] - b[1]);
  COMMON_WORDS = new Set(entries.slice(0, COMMON_WORD_RANK).map(([w]) => w));

  VOCAB_IDS = new Map(entries.map(([w, id]) => [w, id]));
  return { params: WEIGHTS.E.length * EMBED_DIM, vocab: VOCAB_IDS.size, cooc: Object.keys(COOC).length };
}

function embedRow(id) {
  const off = id * EMBED_DIM;
  const v = new Float32Array(EMBED_DIM);
  for (let i = 0; i < EMBED_DIM; i++) v[i] = WEIGHTS.E[off + i];
  return v;
}

export function encodeContext(prev, next) {
  const words = (prev + " " + next).toLowerCase().split(/\s+/).filter(Boolean);
  if (words.length === 0) return new Float32Array(EMBED_DIM);
  const acc = new Float32Array(EMBED_DIM);
  for (const w of words) {
    const v = embedRow(tokenId(w, VOCAB));
    for (let i = 0; i < EMBED_DIM; i++) acc[i] += v[i];
  }
  for (let i = 0; i < EMBED_DIM; i++) acc[i] /= words.length;
  return acc;
}

function dot(a, b) {
  let s = 0;
  for (let i = 0; i < EMBED_DIM; i++) s += a[i] * b[i];
  return s;
}

function boundedEdit(a, b, max) {
  if (Math.abs(a.length - b.length) > max) return max + 1;
  let prev = Array.from({ length: b.length + 1 }, (_, i) => i);
  for (let i = 1; i <= a.length; i++) {
    const cur = [i];
    let rowMin = i;
    for (let j = 1; j <= b.length; j++) {
      const cost = a[i - 1] === b[j - 1] ? 0 : 1;
      cur[j] = Math.min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost);
      if (cur[j] < rowMin) rowMin = cur[j];
    }
    if (rowMin > max) return max + 1;
    prev = cur;
  }
  return prev[b.length];
}

function editDistanceCandidates(word, maxDist = 2) {
  const w = word.toLowerCase();
  const out = [];
  for (const [cand] of VOCAB_IDS) {
    if (cand === w) continue;
    if (Math.abs(cand.length - w.length) > maxDist) continue;
    if (cand[0] !== w[0] && cand.length !== w.length) continue;
    const d = boundedEdit(w, cand, maxDist);
    if (d > 0 && d <= maxDist) out.push({ word: cand, prior: EDIT_WEIGHT, dist: d });
    if (out.length >= MAX_CANDIDATES) break;
  }
  return out;
}

function coocNeighbours(word) {
  const w = word.toLowerCase();
  const entry = COOC[w];
  if (!entry) return [];
  return entry
    .filter(([cand]) => cand !== w && VOCAB_IDS.has(cand))
    .slice(0, MAX_CANDIDATES)
    .map(([cand]) => ({ word: cand, prior: COOC_WEIGHT, dist: null }));
}

// The gate: decide whether a typed word is worth scoring at all.
// Returns { consider: bool, reason: string, candidates: [...] }
export function shouldConsider(typedWord) {
  const w = typedWord.toLowerCase();
  if (w.length < 3) return { consider: false, reason: "too short", candidates: [] };

  const inVocab = VOCAB_IDS.has(w);
  const isCommon = COMMON_WORDS && COMMON_WORDS.has(w);

  // A correctly-typed common word is almost never a typo. Skip it.
  if (inVocab && isCommon) return { consider: false, reason: "common word", candidates: [] };

  // Generate candidates from both sources.
  const cands = new Map();
  for (const c of editDistanceCandidates(w)) cands.set(c.word, c);
  for (const c of coocNeighbours(w)) {
    if (cands.has(c.word)) {
      if (c.prior > cands.get(c.word).prior) cands.set(c.word, c);
    } else {
      cands.set(c.word, c);
    }
  }

  // Require at least one close candidate (edit distance 1) OR a co-occurring
  // neighbour that the model can actually rank against.
  const list = Array.from(cands.values());
  const hasClose = list.some(c => c.dist !== null && c.dist <= 1);
  const hasCooc = list.some(c => c.dist === null);
  if (!hasClose && !hasCooc) {
    return { consider: false, reason: "no close candidates", candidates: [] };
  }

  return { consider: true, reason: inVocab ? "rare word" : "OOV", candidates: list.slice(0, MAX_CANDIDATES) };
}

export function scoreCorrection(prev, typedWord, next) {
  if (!WEIGHTS) return null;

  const gate = shouldConsider(typedWord);
  if (!gate.consider) {
    return { suggestion: null, reason: gate.reason, alternatives: [] };
  }

  const ctx = encodeContext(prev, next);
  const typedVec = embedRow(tokenId(typedWord, VOCAB));
  const typedScore = dot(ctx, typedVec);

  let best = null;
  const alternatives = [];
  for (const { word, prior } of gate.candidates) {
    const vec = embedRow(tokenId(word, VOCAB));
    const s = dot(ctx, vec) + prior;
    alternatives.push({ word, score: s });
    if (!best || s > best.score) best = { word, score: s };
  }
  alternatives.sort((a, b) => b.score - a.score);

  if (!best || best.score - typedScore < SCORE_THRESHOLD) {
    return {
      suggestion: null,
      reason: best ? `margin too small (${(best.score - typedScore).toFixed(3)})` : "no candidates",
      typedScore,
      alternatives: alternatives.slice(0, 5),
    };
  }
  return {
    suggestion: best.word,
    confidence: best.score - typedScore,
    typedScore,
    reason: gate.reason,
    alternatives: alternatives.slice(0, 5),
  };
}
