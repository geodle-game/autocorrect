// docs/app.js — harness. Sentence-boundary-only suggestions, three real buttons.
import { loadModel, scoreCorrection } from "./correct.js";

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

let modelReady = false;
let pending = null;            // { original, suggestion, start, end, confidence }
const suppressed = new Set();  // words rejected this session

try {
  const info = await loadModel("./weights.json", "./vocab.json", "./cooc.json");
  status.textContent = `loaded — ${info.params.toLocaleString()} params, ${info.vocab} vocab, ${info.cooc} cooc keys`;
  log(`[init] model loaded (${info.params} params)`);
  modelReady = true;
} catch (e) {
  status.textContent = "model load failed — open console";
  log(`[init] ${e.message}`);
}

// Find the sentence that just ended before `endIndex`.
// Returns { text, startIndex, endIndex } or null.
function sentenceJustEnded(text, caret) {
  const justTyped = caret > 0 ? text[caret - 1] : "";
  if (!/[.!?]/.test(justTyped)) return null;
  // need at least one word before the punctuation
  const before = text.slice(0, caret - 1).trimEnd();
  if (before.length === 0) return null;
  // find the start of this sentence: last . ! ? before `before`
  let start = 0;
  for (let i = before.length - 1; i >= 0; i--) {
    if (/[.!?]/.test(before[i])) { start = i + 1; break; }
  }
  const sentence = before.slice(start).trim();
  if (sentence.split(/\s+/).length < 2) return null;
  return { text: sentence, startIndex: start, endIndex: caret - 1 };
}

function wordsOf(sentence) {
  return sentence.split(/\s+/).filter(Boolean);
}

function findTargetWord(text, sentenceStart, sentenceEnd) {
  // pick the last non-trivial word in the sentence as the correction target
  const w = wordsOf(text);
  if (w.length === 0) return null;
  const last = w[w.length - 1].replace(/[^A-Za-z']/g, "");
  if (last.length < 3) return null;
  const idx = text.lastIndexOf(last);
  if (idx < 0) return null;
  return { word: last, start: sentenceStart + idx, end: sentenceStart + idx + last.length };
}

function contextAround(sentence, word) {
  const words = wordsOf(sentence);
  const wi = words.findIndex(x => x.replace(/[^A-Za-z']/g, "") === word);
  if (wi < 0) return ["", ""];
  const prev = words.slice(Math.max(0, wi - 6), wi).join(" ");
  const next = words.slice(wi + 1, wi + 7).join(" ");
  return [prev, next];
}

function clearSuggestionRow() {
  lastSuggestionEl.textContent = "";
  pending = null;
}

function renderSuggestion(original, suggestion, confidence, reason) {
  lastSuggestionEl.textContent = "";
  const label = document.createElement("span");
  label.textContent = `"${original}" → "${suggestion}" (conf ${confidence.toFixed(2)}, ${reason}) `;
  lastSuggestionEl.appendChild(label);

  const accept = document.createElement("button");
  accept.textContent = "Accept";
  accept.onclick = () => acceptPending();

  const ignore = document.createElement("button");
  ignore.textContent = "Ignore";
  ignore.onclick = () => { log(`[ignore] "${original}"`, "rejected"); clearSuggestionRow(); };

  const regen = document.createElement("button");
  regen.textContent = "Regenerate";
  regen.onclick = () => regeneratePending();

  lastSuggestionEl.appendChild(accept);
  lastSuggestionEl.appendChild(ignore);
  lastSuggestionEl.appendChild(regen);
}

function acceptPending() {
  if (!pending) return;
  const { original, suggestion, start, end, confidence } = pending;
  editor.value = editor.value.slice(0, start) + suggestion + editor.value.slice(end);
  editor.setSelectionRange(start + suggestion.length, start + suggestion.length);
  log(`[accept] "${original}" → "${suggestion}" (conf ${confidence.toFixed(2)})`, "accepted");
  clearSuggestionRow();
}

function regeneratePending() {
  if (!pending) return;
  const { original, start, end } = pending;
  // negative signal: this suggestion was rejected, suppress for session
  suppressed.add(original.toLowerCase());
  log(`[regenerate] "${original}" — negative signal, suppressed this session`, "rejected");
  // re-run the gate; the suppressed word will be skipped
  clearSuggestionRow();
  runCheckOnCaret();
}

function runCheckOnCaret() {
  if (!modelReady || !toggle.checked) return;
  const text = editor.value;
  const caret = editor.selectionStart;
  const sent = sentenceJustEnded(text, caret);
  if (!sent) return;

  const target = findTargetWord(sent.text, sent.startIndex, sent.endIndex);
  if (!target) return;
  if (suppressed.has(target.word.toLowerCase())) return;

  const [prev, next] = contextAround(sent.text, target.word);
  const result = scoreCorrection(prev, target.word, next);
  if (!result || !result.suggestion) {
    return;
  }
  pending = {
    original: target.word,
    suggestion: result.suggestion,
    start: target.start,
    end: target.end,
    confidence: result.confidence,
  };
  renderSuggestion(target.word, result.suggestion, result.confidence, result.reason);
}

// Trigger: any input event, but only acts on a sentence-ending punctuation.
editor.addEventListener("input", () => {
  runCheckOnCaret();
});

toggle.addEventListener("change", () => {
  status.textContent = toggle.checked ? "autocorrect ON" : "autocorrect OFF";
  log(`[toggle] ${toggle.checked ? "ON" : "OFF"}`);
});

document.getElementById("export").addEventListener("click", () => {
  const blob = new Blob([logEl.textContent], { type: "text/plain" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `session-${Date.now()}.log`;
  a.click();
});

document.getElementById("clear").addEventListener("click", () => { logEl.textContent = ""; });
