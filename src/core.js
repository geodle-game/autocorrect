// src/core.js — vocab, extractor, Scorer. Pure. No DOM, no chrome.*.
export const FEATURE_VERSION = 1;
export const CONTEXT_BUCKETS = 256;
export const APP_BUCKETS = 8;
export const FIELD_BUCKETS = 4;
export const FEATURE_DIM = 1043;
export const PROJ_DIM = 8;
export const HIDDEN_DIM = 16;
const CORRECTION_TYPES = ["homophone", "typo", "style"];

export function fnv1a(str) {
  let h = 0x811c9dc5;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = (h + ((h << 1) + (h << 4) + (h << 7) + (h << 8) + (h << 24))) >>> 0;
  }
  return h >>> 0;
}
export const bucket = (s, n) => fnv1a(s) % n;

export function extract({
  prevWord = "", nextWord = "", from = "", to = "", app = "",
  fieldType = "textarea", sentenceStart = false, sentenceEnd = false,
  correctionType = "typo",
}) {
  const x = new Float32Array(FEATURE_DIM);
  const set = (i) => { if (i >= 0 && i < FEATURE_DIM) x[i] = 1; };
  if (prevWord) set(bucket(prevWord.toLowerCase(), CONTEXT_BUCKETS));
  if (nextWord) set(256 + bucket(nextWord.toLowerCase(), CONTEXT_BUCKETS));
  if (from)     set(512 + bucket(from.toLowerCase(), CONTEXT_BUCKETS));
  if (to)       set(768 + bucket(to.toLowerCase(), CONTEXT_BUCKETS));
  if (app)      set(1024 + bucket(app, APP_BUCKETS));
  set(1032 + bucket(fieldType, FIELD_BUCKETS));
  const ct = CORRECTION_TYPES.indexOf(correctionType);
  if (ct >= 0) set(1036 + ct);
  if (sentenceStart) x[1039] = 1;
  if (sentenceEnd)   x[1040] = 1;
  x[1041] = Math.min(prevWord.length, 20) / 10;
  x[1042] = Math.min(nextWord.length, 20) / 10;
  return x;
}

export function paramCount() {
  return FEATURE_DIM * PROJ_DIM + PROJ_DIM +
         PROJ_DIM * HIDDEN_DIM + HIDDEN_DIM + HIDDEN_DIM + 1;
}

export class Scorer {
  constructor(weights = null) {
    this.W1 = new Float32Array(FEATURE_DIM * PROJ_DIM);
    this.b1 = new Float32Array(PROJ_DIM);
    this.W2 = new Float32Array(PROJ_DIM * HIDDEN_DIM);
    this.b2 = new Float32Array(HIDDEN_DIM);
    this.w3 = new Float32Array(HIDDEN_DIM);
    this.b3 = 0;
    if (weights) this.load(weights);
  }

  load(w) {
    this.W1 = Float32Array.from(w.W1);
    this.b1 = Float32Array.from(w.b1);
    this.W2 = Float32Array.from(w.W2);
    this.b2 = Float32Array.from(w.b2);
    this.w3 = Float32Array.from(w.w3);
    this.b3 = w.b3;
  }

  forward(x) {
    const p = new Float32Array(PROJ_DIM);
    for (let i = 0; i < FEATURE_DIM; i++) {
      const xi = x[i];
      if (xi === 0) continue;
      const off = i * PROJ_DIM;
      for (let j = 0; j < PROJ_DIM; j++) p[j] += xi * this.W1[off + j];
    }
    for (let j = 0; j < PROJ_DIM; j++) p[j] = Math.tanh(p[j] + this.b1[j]);
    const h = new Float32Array(HIDDEN_DIM);
    for (let j = 0; j < PROJ_DIM; j++) {
      const pj = p[j], off = j * HIDDEN_DIM;
      for (let k = 0; k < HIDDEN_DIM; k++) h[k] += pj * this.W2[off + k];
    }
    for (let k = 0; k < HIDDEN_DIM; k++) h[k] = Math.tanh(h[k] + this.b2[k]);
    let z = this.b3;
    for (let k = 0; k < HIDDEN_DIM; k++) z += h[k] * this.w3[k];
    return 1 / (1 + Math.exp(-z));
  }

  serialize() {
    return {
      version: FEATURE_VERSION,
      dims: { FEATURE_DIM, PROJ_DIM, HIDDEN_DIM },
      W1: Array.from(this.W1), b1: Array.from(this.b1),
      W2: Array.from(this.W2), b2: Array.from(this.b2),
      w3: Array.from(this.w3), b3: this.b3,
    };
  }
}
