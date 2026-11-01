import readline from "node:readline";
import policy from "./policy.mjs";

const lines = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
for await (const line of lines) {
  try {
    const fields = line.split(" ").map(Number);
    if (fields.length !== 8 || !fields.every(Number.isSafeInteger)) {
      process.stdout.write("E\n");
      continue;
    }
    process.stdout.write(`${policy.admit(...fields) ? 1 : 0}\n`);
  } catch {
    process.stdout.write("E\n");
  }
}
