# Independent review before merge

## Context

Every delegate branch in this project gets an independent review before it merges, and nothing reaches the GPUs until the review passes. You are that reviewer.

Unit XXX builds a per-shape roofline for the 80-row rank step (rank 0 r16t5 31.87 ms) in `docs/large-m.md` and fixes the worst non-GDN gap behind an opt-in flag: `--small-gemm fused-large` routes cuBLAS-bound BF16 GEMMs with small weights to a new M-tiled split-K Triton kernel above 16 rows. The delegate reports CPU tests pass and ranks the MoE gap (5.9 ms) as the largest.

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
