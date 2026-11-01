import assert from "node:assert/strict";
import { readFileSync, writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";

const output = fileURLToPath(new URL("lifecycle_cases.txt", import.meta.url));
const { default: lifecycle } = await import(pathToFileURL(resolve(process.argv[2])).href);
const kinds = ["Submit", "Started", "Token", "Completed", "Failed", "Cancel", "CancelAck", "WorkerDied"];
const stateCodes = { Idle: 0, Running: 1, Cancelling: 3, Released: 4 };

function encode(step) {
  const state = stateCodes[step.state.$] + (step.state.$ === "Running" && step.state.started ? 1 : 0);
  return (state * 4 + Number(step.deliver) * 2 + Number(step.release)).toString(36);
}

function* sequences(prefix, remaining) {
  yield prefix;
  if (remaining === 0) return;
  for (let input = 0; input < 16; input++) {
    yield* sequences([...prefix, input], remaining - 1);
  }
}

const lines = [
  "# 69905 exhaustive sequences, lengths 0..4; input hex digit = event kind * 2 + generation match",
  "# kinds: Submit Started Token Completed Failed Cancel CancelAck WorkerDied; expected generation = 1",
  "# trace base36 digit per input = state * 4 + deliver * 2 + release; states: Idle 0, Running 1/2 (started), Cancelling 3, Released 4",
];
let checked = 0;
for (const sequence of sequences([], 4)) {
  let state = { $: "Idle" };
  let trace = "";
  for (const input of sequence) {
    const kind = { $: kinds[input >> 1] };
    const generation = input & 1;
    const step = lifecycle.transition(state, 1, { $: "Input", kind, generation });
    assert.equal(typeof step.deliver, "boolean");
    assert.equal(typeof step.release, "boolean");
    trace += encode(step);
    state = step.state;
  }
  lines.push(`${sequence.length === 0 ? "-" : sequence.map((input) => input.toString(16)).join("")} ${trace || "-"}`);
  checked++;
}
assert.equal(checked, 69905);
const content = lines.join("\n") + "\n";
if (process.argv[3] === "--check") {
  assert.equal(readFileSync(output, "utf8"), content, `${output} is stale`);
} else if (process.argv[3] === undefined) {
  writeFileSync(output, content);
} else {
  throw new Error("usage: generate_lifecycle_cases.mjs LIFECYCLE_MJS [--check]");
}
console.log(`Compiled Bend JS: ${checked} exhaustive lifecycle sequences passed.`);
