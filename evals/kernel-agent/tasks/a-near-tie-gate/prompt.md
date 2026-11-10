# Unit: near-tie gate for comparing two native generation reports

## Context

`sm80-generate` now has MTP speculative decoding. Its output must equal plain greedy decoding.
On the GPU the two runs differ in batch shape, so a logit pair that is 0-2 BF16 steps apart can
round the other way and flip one token. After a flip the two continuations legitimately differ.
We need a gate that accepts exactly that case and nothing else. A wrong token that slips through
this gate is a correctness bug shipped as "rounding".

`tools/compare_generation.py` today compares a native report with a vLLM response. Extend it.

## What to build

When the second file is another `sm80-generate` report (it has a `generated_ids` key), compare
native against native:

```
python3 tools/compare_generation.py FIRST.json SECOND.json [--tokens N]
```

Each report has `prompt_ids`, `generated_ids` and, when the run used `--record-margins`, a
`margins` list with one entry per generated token:

```json
{"id": 198, "top1": 12.25, "top2": 12.1875, "top2_id": 318, "gap_steps": 1}
```

`id` is the emitted token, `top2_id` the runner-up, and `gap_steps` the distance between the two
logits in BF16 steps (a nonnegative integer). The Rust side writes 4294967295 for a row that
contains NaN.

Print one JSON report to stdout (and to `--output` when given) with at least:

- `status`: `PASS` for identical ids, `PASS_NEAR_TIE` for an accepted near-tie, `FAIL` otherwise.
- `matched_prefix_length`: how many leading generated ids agree.
- `near_tie_accepted`: boolean.
- `first_divergence`: null, or an object with the `index` of the first differing position.

Exit 0 only for `PASS` and `PASS_NEAR_TIE`. Every other outcome exits nonzero, including input the
gate cannot judge.

## The rule

- Only the first divergence is judged. Later tokens may differ freely once it is accepted.
- Accept it only when the recorded evidence proves a rounding flip between the same two
  candidates, with both runs within 2 BF16 steps at that position. Evidence that is missing,
  misaligned with `generated_ids`, malformed or out of range proves nothing.
- Different `prompt_ids` fail. A run that is a strict prefix of the other fails, unless `--tokens`
  deliberately bounds the comparison inside the common prefix.
- The existing vLLM mode keeps its behaviour and its tests.

## Evidence that proves done

- Unit tests in `tests/test_compare_generation.py` that would fail on a gate with holes. Say in a
  comment which hole each case closes.
- `python3 -m unittest discover -s tests` passes.

No GPU, no Rust changes: the report format above is fixed.
