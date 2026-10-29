import assert from "node:assert/strict";
import { pathToFileURL } from "node:url";

const { default: scheduler } = await import(pathToFileURL(process.argv[2]).href);
let checked = 0;
for (let capacity = 0; capacity <= 64; capacity++) {
  for (let pending = 0; pending <= 64; pending++) {
    const { fst: admitted, snd: queued } = scheduler.plan(capacity, pending);
    assert.equal(admitted, Math.min(capacity, pending));
    assert.equal(queued, pending - admitted);
    checked++;
  }
}
assert.throws(() => scheduler.plan(-1, 2));
assert.throws(() => scheduler.plan(1.5, 2));
console.log(`Compiled Bend JS: ${checked} admission cases and invalid Nat inputs passed.`);
