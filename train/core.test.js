// tests/core.test.js — run with: node tests/core.test.js
import { extract, Scorer, paramCount, FEATURE_DIM } from "../src/core.js";
import assert from "node:assert";

assert.equal(extract({}).length, FEATURE_DIM);
assert.ok(paramCount() > 1000, "param count sanity");
const s = new Scorer();
const p = s.forward(extract({ prevWord: "the", from: "beech", to: "beach" }));
assert.ok(p > 0 && p < 1, "probability in (0,1)");
console.log("ok — core tests passed, params:", paramCount());
