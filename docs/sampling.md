# Sampling in batched serving (Unit NNNN)

`sm80-serve --max-batch N` (N > 1) draws a request's tokens when its temperature is above 0. Speculative decoding (`--mtp K`) stays on, and the reply has the distribution of plain sampling from the target model. Request fields and flags: `docs/native-serve.md`.

**State: measured on VM131 on 2026-11-14 (`STATUS.md`, `baselines/2026-11-14-sampler.json`).** The GPU steps at the end are the gate that was run.

## What runs where

1. **Device.** After `lm_argmax`, a step with at least one sampled request also launches `lm_topk` (`kernels/layer0/hc.py`). For every head row it writes the 64 largest logits as f32 and their token ids, in descending order, lowest id first among equal logits. A step with no sampled request launches what it launched before; the choice is the `head_topk` field of the CUDA graph key, so the two kinds of step have separate graphs.
2. **Download.** A sampled step downloads 64 x (f32 + i32) per row with its argmax ids, 512 bytes a row.
3. **Host.** `executor/sample.rs` draws one token per row. The rank-1 executor does this where it hands back its argmax ids (`step_generation_inner`), so every token source samples without knowing it: the first token after prefill, plain decode steps, and the verify rows of an MTP round.

## The draw

For one row, in this order:

1. Penalties on the 64 candidates. A candidate already in the reply has its logit divided by `repetition_penalty` when positive and multiplied when negative; then `presence_penalty + frequency_penalty * occurrences` is subtracted.
2. Sort by the penalized logit, lowest id first among equals.
3. Keep the first `top_k`.
4. Weights `exp((logit - top) / temperature)` in f64.
5. `top_p`: keep the shortest prefix whose share of the kept mass reaches `top_p`, at least one token.
6. Inverse CDF with one uniform number.

Limits that follow from the 64 candidates:

- `top_k` above 64, or off, means 64.
- A token outside the 64 largest raw logits cannot be drawn, even if penalties push a candidate below it. vLLM applies penalties over the whole vocabulary first.
- With `top_p` 1 and `top_k` off, the mass beyond the 64th logit is dropped. The checkpoint's own configuration (`top_k` 20) is unaffected.

Greedy stays greedy: temperature 0 takes the `lm_argmax` id and reads nothing else. A row whose largest logit is not finite (a NaN row, or nothing but infinities) also takes the `lm_argmax` id, which is what greedy decoding emits for it.

## Random numbers are keyed by position

The uniform number for a token is `uniform(seed, position)`: splitmix64 output number `position` of the stream the seed names. `position` is the token's absolute index in the sequence, prompt included. There is no generator state to carry.

On the device this holds for one batch composition only: logits are BF16 and their last bits depend on how many rows share a step, so a seeded reply alone and the same request beside others diverge after a while, exactly as greedy replies do. What follows describes the sampler itself, which the mock tests check.

So the same seed gives the same token at the same position however the request was batched, wherever a draft round happened to start, and whether its prompt came from the prefix cache or a start-group fork. A request without `seed` gets a fresh one from the standard library's `RandomState`. The server logs every sampled request's options, seed included, on a `sm80-serve sampling:` line, so a reply can be reproduced.

## Why speculation stays exact

An MTP round verifies `1 + K` rows per request: the current token and K drafts. The rule is sample, then compare:

- Sample row 0, row 1, and so on, each at its own position.
- A draft is accepted only if it equals the token sampled at its row.
- The first sampled token that differs from its draft is emitted in the draft's place, and the round ends there.

This is `greedy_accept` fed the sampled ids instead of the argmax ids. The token emitted at a position is always the one sampled for that position from the target's distribution given the tokens before it. A draft only decides whether the next row's context was the right one. Because each position has its own uniform number, a rejected round does not bias the redraw: the next round computes the same number for the same position.

Drafts stay argmax in this unit, so a draft is accepted with the target probability of the drafter's argmax token. Acceptance is lower than under greedy decoding; how much is not measured yet.

Penalties in a verify step: row i counts the reply so far plus the current token and the drafts fed up to row i. Counts are committed with the step, for the accepted rows only. Only reply tokens count: the slot is told the prompt's length with its options, and a fed token is counted when its absolute index is at or past it. The step kind cannot say this, because a last prefill chunk of 5 tokens or fewer runs as a decode step (found in review).

## Where the options live

`parse_chat_request` -> `ChatRequest::sampling` -> `BatchedEngine::submit_sampled` (or `GroupMember::sampling`) -> `BatchBackend::set_sampling(slot, ...)` once, when the request gets its slot -> `Layer0Executor::set_sampling` on rank 1.

The options and the penalty counts stay with the slot until its release. They are not passed with each step because a staged step finishes in a later call that has no inputs (`prefill_drain`, `mtp_pipeline_drain`). A fork does not inherit them, so a start-group member and a prefix-cache copy start greedy and get their own. A greedy request makes no backend call at all.

## Kernel

`lm_topk` runs one program per row over 248,320 BF16 logits, with `BLOCK_V` 4096, `TILES` 64 and `CANDIDATES` 64.

- **Shape: per-lane maxima, then 64 extractions.** Lane j of 4096 holds the maximum of the strided set {j, j + 4096, ...}, so the pass over the row is an elementwise maximum with no reduction. Each extraction takes the best lane and rescans only that lane's 61 values.
- **Why this one.** The running-best-64 shape needs a sorted insert and a data-dependent inner loop. This shape has fixed trip counts, writes its outputs already in order, and reads the row about twice in total.
- **Exact.** The kernel does integer arithmetic on the BF16 bits only. A key is the order-preserving 16-bit value shifted left 8, or-ed with 255 minus the tile, so a larger key is a larger logit, then a lower id. -0.0 and +0.0 are one logit.
- **NaN.** A row with a NaN reports the first NaN's id with a NaN logit as its first candidate. That is the id `lm_argmax` returns, and the host takes it without sampling. The request is not failed: a backend step has no per-request error, and greedy decoding emits that id today.

`tests/test_head_kernels.py --topk` checks the kernel against a host sort in the Triton interpreter (ties across lanes and tiles, both zeros, infinities, a NaN row, one lane holding every finite value). The cubin compiles for SM80 with Triton 3.7.1 and is in `docs/kernels-layer0.manifest.json`. An executor with a final head now refuses a kernel set without `lm_topk`: rebuild the layer-0 set.

## GPU steps (run 2026-11-14)

The kernel set must be rebuilt first (`tools/build_kernels.py --set layer0`).

1. **Kernel against a host sort**, production shape: `python3 tests/test_head_kernels.py --topk --gpu` in the serving image.
2. **Kernel inside the server.** Start with `--check-topk` and a sampling request mix. Every sampled row's logits are downloaded and sorted on the host; a mismatch stops the engine with `lm_topk disagrees with a host sort`. Slow, so use short replies.
3. **Greedy unchanged.** With no sampling flag and `temperature: 0` requests, replies and generated ids equal the build before this unit, and c1/c8/c16 are inside run-to-run range.
4. **Seed determinism.** The same seeded request alone and beside seven others gives the same ids. Near-tie differences from batch-size-dependent GEMM rounding are possible, as under greedy decoding; a difference elsewhere is a bug.
5. **Cost.** `lm_topk` GPU time per verify step (`--kernel-timing` or `--perf-step`), the 512-byte-per-row download, and the acceptance rate and tok/s at c1/c8 with `--temperature 1.0 --top-k 20 --top-p 0.95` against greedy. `BLOCK_V` is a build constant if the kernel needs tuning.
6. **The eval symptom.** Rerun the review cases that looped under greedy decoding with the sampling flags.
