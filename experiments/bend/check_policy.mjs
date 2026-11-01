import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { pathToFileURL } from "node:url";

const { default: policy } = await import(pathToFileURL(process.argv[2]).href);
const input = readFileSync(process.argv[3], "utf8");
let checked = 0;
for (const [index, line] of input.split("\n").entries()) {
  if (!line || line.startsWith("#")) continue;
  const fields = line.split(" ").map(Number);
  assert.equal(fields.length, 9, `case ${index + 1}`);
  assert(fields.every(Number.isSafeInteger), `case ${index + 1}`);
  const expected = fields.pop();
  assert(expected === 0 || expected === 1, `case ${index + 1}`);
  assert.equal(policy.admit(...fields), expected === 1, `case ${index + 1}: ${line}`);
  checked++;
}
assert.equal(checked, 8609);
console.log(`Compiled Bend JS: ${checked} bounded-admission cases passed.`);
