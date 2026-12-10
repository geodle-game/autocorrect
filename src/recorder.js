// src/recorder.js — capture events, persist to IndexedDB, export JSONL.
const DB_NAME = "autocorrect";
const STORE = "events";

function openDB() {
  return new Promise((res, rej) => {
    const req = indexedDB.open(DB_NAME, 1);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(STORE)) {
        db.createObjectStore(STORE, { keyPath: "id", autoIncrement: true });
      }
    };
    req.onsuccess = () => res(req.result);
    req.onerror = () => rej(req.error);
  });
}

export async function logEvent(ev) {
  const db = await openDB();
  return new Promise((res, rej) => {
    const tx = db.transaction(STORE, "readwrite");
    tx.objectStore(STORE).add({ ...ev, ts: Date.now() });
    tx.oncomplete = () => res();
    tx.onerror = () => rej(tx.error);
  });
}

export async function exportJSONL() {
  const db = await openDB();
  return new Promise((res, rej) => {
    const tx = db.transaction(STORE, "readonly");
    const req = tx.objectStore(STORE).getAll();
    req.onsuccess = () => {
      const lines = req.result.map((e) => JSON.stringify(e)).join("\n");
      res(lines);
    };
    req.onerror = () => rej(req.error);
  });
}

export function attachRecorder(el, { app = "harness", fieldType = "textarea", enabled = () => true } = {}) {
  let lastValue = el.value;
  el.addEventListener("input", async () => {
    if (!enabled()) { lastValue = el.value; return; }
    const next = el.value;
    let i = 0;
    while (i < lastValue.length && i < next.length && lastValue[i] === next[i]) i++;
    await logEvent({
      app, fieldType,
      event: next.length >= lastValue.length ? "insert" : "delete",
      textBefore: lastValue, textAfter: next,
      cursor: el.selectionStart,
    });
    lastValue = next;
  });
}
