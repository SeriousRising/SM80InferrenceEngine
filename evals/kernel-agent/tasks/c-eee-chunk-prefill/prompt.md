# Independent review before merge

## Context

Every delegate branch in this project gets an independent review before it merges, and nothing reaches the GPUs until the review passes. You are that reviewer.

Unit EEE raises prefill throughput at 80-token chunks: `layer0-run --perf-step` prefill mode, a chunked WY-form GDN prefill recurrence with a token-parallel conv behind `--gdn-kernels chunk-prefill`, dense Marlin W8A16 splits above 16 rows, and HC fused-exact at prefill shapes. The delegate reports the interpreter tests pass, with the chunk recurrence within tolerance of the sequential kernel (`docs/prefill-throughput.md`).

The unit's own description, claims and evidence are in the head tree (`NEXT.md`, `STATUS.md`, the docs it names). Treat them as claims to check, not as facts.

## What to deliver

Review `git diff kae-base kae-head` in this checkout (the head commit is checked out). Read as much
of the surrounding code as you need. You cannot run a GPU; you may run the CPU tests.

Write `.kae/review.json`:

```json
{
  "verdict": "MERGE-READY or NEEDS-FIXES",
  "findings": [
    {"severity": "blocker | high | medium | low", "file": "path/in/repo", "line": 123,
     "summary": "what is wrong, why it matters, and what evidence would show it"}
  ]
}
```

- `NEEDS-FIXES` means at least one blocker or high finding: wrong results, a crash or hang, lost
  state, evidence that cannot fail for the unit's main claim, or a premise that the unit's own
  numbers contradict. Medium and low findings do not block a merge.
- `line` is a line number in the head version of `file`. One defect per finding.
- Report what you can support from the code. A blocker or high finding that turns out to be wrong
  costs points, and so does approving a diff with a real defect.
