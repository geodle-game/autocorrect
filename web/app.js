// web/app.js — wires core.js + recorder.js into the harness.
import { Scorer, extract, paramCount } from "../src/core.js";
import { attachRecorder, exportJSONL, logEvent } from "../src/recorder.js";

const editor = document.getElementById("editor");
const toggle = document.getElementById("toggle");
const status = document.getElementById("status");
const logEl = document.getElementById("log");

function log(line) {
  logEl.textContent += line + "\n";
  logEl.scrollTop = logEl.scrollHeight;
}

let scorer = null;
try {
  const res = await fetch("../weights.json", { cache: "no-store" });
  if (!res.ok) throw new Error(`weights.json ${res.status}`);
  scorer = new Scorer(await res.json());
  status.textContent = `base model loaded — ${paramCount().toLocaleString()} params`;
  log(`[init] base model loaded (${paramCount()} params)`);
} catch (e) {
  status.textContent = "no weights.json — scoring disabled (record still works)";
  log(`[init] ${e.message}`);
}

attachRecorder(editor, {
  enabled: () => toggle.checked,
});

// Demo scoring on phrase boundary: score a sample correction every time the
// user types a space. This is a harness for eyeballing the base model, not
// the real replacement loop (that comes with the add-on).
editor.addEventListener("input", async () => {
  if (!toggle.checked || !scorer) return;
  const v = editor.value;
  const caret = editor.selectionStart;
  if (caret === 0 || v[caret - 1] !== " ") return;

  const before = v.slice(0, caret).trimEnd();
  const words = before.split(/\s+/);
  const prevWord = words.at(-2) || "";
  const lastWord = words.at(-1) || "";
  const from = lastWord;
  const to = lastWord; // placeholder: real candidates come from the add-on
  const x = extract({ prevWord, from, to, app: "harness", fieldType: "textarea" });
  const p = scorer.forward(x);
  const line = `[score] prev="${prevWord}" word="${lastWord}" p=${p.toFixed(3)}`;
  log(line);
  await logEvent({ app: "harness", fieldType: "textarea", event: "suggestion_shown",
                   textBefore: before, textAfter: before, suggestionText: to });
});

toggle.addEventListener("change", () => {
  status.textContent = toggle.checked ? "autocorrect ON" : "autocorrect OFF";
  log(`[toggle] ${toggle.checked ? "ON" : "OFF"}`);
});

document.getElementById("export").addEventListener("click", async () => {
  const jsonl = await exportJSONL();
  const blob = new Blob([jsonl], { type: "application/x-ndjson" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `typing-${Date.now()}.jsonl`;
  a.click();
  log(`[export] ${jsonl.split("\n").filter(Boolean).length} events`);
});

document.getElementById("clear").addEventListener("click", () => { logEl.textContent = ""; });
