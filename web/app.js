// web/app.js — wires correct.js into the test harness.
import { loadModel, scoreCorrection } from "../src/correct.js";

const editor = document.getElementById("editor");
const toggle = document.getElementById("toggle");
const status = document.getElementById("status");
const logEl = document.getElementById("log");
const lastSuggestionEl = document.getElementById("lastSuggestion");

function log(line, cls = "") {
  const div = document.createElement("div");
  if (cls) div.className = cls;
  div.textContent = line;
  logEl.appendChild(div);
  logEl.scrollTop = logEl.scrollHeight;
}

let model = null;
let lastSuggestion = null;    // { word, start, end, original }
let suppressed = new Set();   // words rejected in this session

try {
  const info = await loadModel("../weights.json", "../vocab.json", "../cooc.json");
  status.textContent = `loaded — ${info.params.toLocaleString()} params, ${info.vocab} vocab, ${info.cooc} cooc keys`;
  log(`[init] model loaded (${info.params} params)`);
  model = true;
} catch (e) {
  status.textContent = "model load failed — see log";
  log(`[init] ${e.message}`);
}

function getPrevNext(text, wordStart, wordEnd) {
  const before = text.slice(0, wordStart).trim();
  const after = text.slice(wordEnd).trim();
  const prevWords = before.split(/\s+/).filter(Boolean).slice(-6).join(" ");
  const nextWords = after.split(/\s+/).filter(Boolean).slice(0, 6).join(" ");
  return [prevWords, nextWords];
}

function wordAt(text, caret) {
  let start = caret, end = caret;
  while (start > 0 && /[A-Za-z']/.test(text[start - 1])) start--;
  while (end < text.length && /[A-Za-z']/.test(text[end])) end++;
  if (start === end) return null;
  return { word: text.slice(start, end), start, end };
}

// Run on phrase boundary: space or punctuation
editor.addEventListener("input", () => {
  if (!toggle.checked || !model) return;
  const text = editor.value;
  const caret = editor.selectionStart;
  const boundary = caret > 0 ? text[caret - 1] : "";
  if (!/[ .,!?;:]/.test(boundary)) return;

  // find the word that just ended
  const w = wordAt(text, caret - 1);
  if (!w || w.word.length < 2) return;
  if (suppressed.has(w.word.toLowerCase())) return;

  const [prev, next] = getPrevNext(text, w.start, w.end);
  const result = scoreCorrection(prev, w.word, next);
  if (!result || !result.suggestion) {
    lastSuggestionEl.textContent = `"${w.word}" → no suggestion (typed=${result?.typedScore?.toFixed(2) ?? "?"})`;
    return;
  }

  lastSuggestion = {
    original: w.word, suggestion: result.suggestion,
    start: w.start, end: w.end,
    confidence: result.confidence,
  };
  lastSuggestionEl.textContent =
    `"${w.word}" → "${result.suggestion}" (conf ${result.confidence.toFixed(2)})`;

  // highlight the word so you can see what it would change
  editor.setSelectionRange(w.start, w.end);
});

// Accept / reject on a key:
//   Enter = accept suggestion
//   Esc   = reject suggestion (suppress this word for the session)
editor.addEventListener("keydown", (e) => {
  if (!lastSuggestion) return;
  if (e.key === "Enter") {
    e.preventDefault();
    const { start, end, suggestion, original, confidence } = lastSuggestion;
    editor.value = editor.value.slice(0, start) + suggestion + editor.value.slice(end);
    editor.setSelectionRange(start + suggestion.length, start + suggestion.length);
    log(`[accept] "${original}" → "${suggestion}" (conf ${confidence.toFixed(2)})`, "accepted");
    lastSuggestion = null;
    lastSuggestionEl.textContent = "";
  } else if (e.key === "Escape") {
    e.preventDefault();
    suppressed.add(lastSuggestion.original.toLowerCase());
    log(`[reject] "${lastSuggestion.original}" (suppressed for session)`, "rejected");
    lastSuggestion = null;
    lastSuggestionEl.textContent = "";
  }
});

toggle.addEventListener("change", () => {
  status.textContent = toggle.checked ? "autocorrect ON" : "autocorrect OFF";
  log(`[toggle] ${toggle.checked ? "ON" : "OFF"}`);
});

document.getElementById("export").addEventListener("click", () => {
  const text = logEl.textContent;
  const blob = new Blob([text], { type: "text/plain" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `session-${Date.now()}.log`;
  a.click();
});

document.getElementById("clear").addEventListener("click", () => { logEl.textContent = ""; });
