# Sampling in batched serving (Unit NNNN)

`sm80-serve --max-batch N` (N > 1) draws a request's tokens when its temperature is above 0. Speculative decoding (`--mtp K`) stays on, and the reply has the distribution of plain sampling from the target model. Request fields and flags: `docs/native-serve.md`.

**State: measured on VM131 on 2026-11-14 (`STATUS.md`, `baselines/2026-11-14-sampler.json`).** The GPU steps at the end are the gate that was run. Sampled drafts (`--draft-sampling`, Unit SSSS, further down) have CPU checks only.

## Host cost of neutral penalties

When repetition is 1 and both additive penalties are zero, the batched sampler can usually draw the next token without consulting earlier reply tokens. It then keeps no count map for that request. The exception is a request that supplies negative zero for both additive penalties. A seen score of negative zero can become positive zero under that arithmetic and change which tied candidate wins.

A sampled MTP4 verification round typically has five rows of 64 candidates. On one Ryzen 7 9800X3D core, skipping history saved 2.39–5.15 µs per round across the four neutral cases below. With 24,000 prior reply tokens, the sample's retained count-map allocation fell from 147,472 bytes to zero. All 1,048,576 paired rounds produced identical target draws, acceptance lengths, emitted tokens and committed tokens. [Samples, work counts and trace hashes](../baselines/2026-11-19-neutral-sampling.json)

| Previous reply | Draft proposals | Median time per round, before / after | Median paired change |
|---|---|---:|---:|
| 32 tokens | Absent | 3.28 / 0.87 µs | −73.6% |
| 32 tokens | Present | 3.87 / 1.37 µs | −64.7% |
| 24,000 tokens | Absent | 5.73 / 0.87 µs | −84.9% |
| 24,000 tokens | Present | 6.53 / 1.40 µs | −78.6% |

The four controls used repetition 1.1, presence 0.5 and frequency −0.25. Their largest paired median increase was 0.12 µs. Timing covered the CPU draw, MTP acceptance and commit. Preparing the request's history and writing the output trace happened outside the timer. GPU execution and HTTP delivery have their own costs.

The release example writes a fixed-size record per round to a new directory. To repeat the comparison, build the same example against both runtime revisions, run eight pairs pinned to one logical CPU, and alternate which executable runs first. Compare matching output files with `cmp`. One measured cell uses 256 batches of 64 rounds after warmup.

```sh
cargo build --release --locked --offline --manifest-path runtime/Cargo.toml --example bench-slot-sampler
taskset -c 14 runtime/target/release/examples/bench-slot-sampler --execute .local/sampler-run-01 256
```

## Defaults by reply mode (`--model-card-sampling`, Unit VVVV)

**State: CPU checks only. Not run on the GPUs.** Default off, and off resolves every request as before.

A request that omits a sampling field takes the server's default for it. `--temperature`, `--top-p` and `--top-k` give one set for every reply. `--model-card-sampling` gives the model card's two sets, picked by whether the reply thinks:

| reply | temperature | top_p | top_k | presence_penalty |
|---|---:|---:|---:|---:|
| thinking | 1.0 | 0.95 | 20 | 0 |
| non-thinking | 0.7 | 0.80 | 20 | 1.5 |

`repetition_penalty` is 1 and `min_p` 0 in both, as without the flag.

- **The mode is the server's own thinking decision for that request:** `chat_template_kwargs.enable_thinking`, else `reasoning_effort`, else `--thinking` (`docs/native-serve.md`).
- **A field the request sends wins, field by field.** A non-thinking request that sends only `temperature: 0.2` is drawn with top_p 0.8, top_k 20 and presence penalty 1.5.
- **`temperature: 0` from the request is greedy.** The default presence penalty is not something the request asked for, so it is not a 400. A sampling value the request itself sends beside temperature 0 still is.
- **Start-up.** The flag cannot be combined with `--temperature`, `--top-p`, `--top-k` or `--allow-nongreedy-as-greedy`, and needs `--max-batch` 2 or more. The server prints both sets on a `sampling defaults (--model-card-sampling):` line.
- **Where it lives.** `SamplingPolicy::Sample` holds a thinking and a non-thinking `Sampling`; the card's values are `MODEL_CARD_THINKING` and `MODEL_CARD_NON_THINKING` (`runtime/src/serve/openai.rs`). `request_sampling` picks the set. The sampler, the engine and the kernels are unchanged.
- **Checks (CPU).** `model_card_defaults_follow_the_reply_mode_field_by_field` (`serve/openai.rs`): both modes through each of the three ways a request's mode is decided, with no field, each single field, and `temperature: 0`. `model_card_sampling_replaces_the_default_flags_and_needs_the_batched_path` (`bin/sm80-serve.rs`): the four conflicts in both orders and the solo path. Swapping the two sets fails the first test.
- **Not checked:** how replies read under the non-thinking set (a presence penalty of 1.5 inside 64 candidates, generated tokens only), the loop check of Unit NNNN, and `--draft-sampling` on non-thinking replies: drafts are drawn without penalties and verified against the penalised distribution, which stays exact but may accept fewer drafts.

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

The uniform number for a token is `uniform(seed, position, stream)`: splitmix64 output number `position` of the stream that the seed and `stream` name. `position` is the token's absolute index in the sequence, prompt included. There is no generator state to carry. Everything in this section uses the plain stream, whose values are the ones from before streams existed; `--draft-sampling` uses three more (below).

On the device this holds for one batch composition only: logits are BF16 and their last bits depend on how many rows share a step, so a seeded reply alone and the same request beside others diverge after a while, exactly as greedy replies do. What follows describes the sampler itself, which the mock tests check.

So the same seed gives the same token at the same position however the request was batched, wherever a draft round happened to start, and whether its prompt came from the prefix cache or a start-group fork. A request without `seed` gets a fresh one from the standard library's `RandomState`. The server logs every sampled request's options, seed included, on a `sm80-serve sampling:` line, so a reply can be reproduced.

## Why speculation stays exact

An MTP round verifies `1 + K` rows per request: the current token and K drafts. The rule is sample, then compare:

- Sample row 0, row 1, and so on, each at its own position.
- A draft is accepted only if it equals the token sampled at its row.
- The first sampled token that differs from its draft is emitted in the draft's place, and the round ends there.

This is `greedy_accept` fed the sampled ids instead of the argmax ids. The token emitted at a position is always the one sampled for that position from the target's distribution given the tokens before it. A draft only decides whether the next row's context was the right one. Because each position has its own uniform number, a rejected round does not bias the redraw: the next round computes the same number for the same position.

Drafts are the drafter's argmax unless `--draft-sampling` is on, so a draft is accepted with the target probability of the drafter's argmax token. Measured: 2.15 to 2.18 accepted of 4 on the bench prompts against 2.30 to 2.31 greedy, and 1.69 on agent traffic (`STATUS.md`, Units NNNN and PPPP).

Penalties in a verify step: row i counts the reply so far plus the current token and the drafts fed up to row i. Counts are committed with the step, for the accepted rows only. Only reply tokens count: the slot is told the prompt's length with its options, and a fed token is counted when its absolute index is at or past it. The step kind cannot say this, because a last prefill chunk of 5 tokens or fewer runs as a decode step (found in review).

## Sampled drafts (`--draft-sampling`, Unit SSSS)

**State: CPU checks only. Not measured on the GPUs yet.** Default off, and off is everything above, launch for launch and token for token. Only with `--max-batch` > 1 and `--mtp K`, for requests that sample; the solo path and greedy requests are untouched.

A fixed draft cannot be accepted more often than the target's probability of that one token. With the flag the draft is itself a draw, and the verify row uses the speculative-sampling rule:

1. **Draft.** `d` is drawn from `q`, the drafter's distribution for that position.
2. **Accept.** With the target's distribution `p` for the same position, keep `d` with probability `min(1, p(d) / q(d))`. The test is `u * q(d) < p(d)`.
3. **Reject.** Otherwise emit a draw from `max(p - q, 0)`, normalised, and end the round there.

**Why it is exact.** A token `x` is emitted as an accepted draft with probability `q(x) * min(1, p(x) / q(x)) = min(p(x), q(x))`. The round is rejected with probability `1 - sum(min(p, q))`, which equals `sum(max(p - q, 0))`, so `x` is emitted as the replacement with probability `max(p(x) - q(x), 0)`. The two add up to `p(x)`. This holds for any `q`: a poor drafter lowers the acceptance rate, `sum(min(p, q))`, and nothing else.

**What `q` is.**

- A drafter step that has a sampled request also launches `lm_topk` on the drafter's head logits, with `V` equal to the head's row stride, and downloads the 64 candidates per row with the argmax ids. The choice is the same `head_topk` graph-key field as on the target. No kernel changed.
- With a pruned draft head the candidates name head rows, and every row maps to a token id through the draft vocabulary. The head's rows are a multiple of 128; the rows past the file's ids hold the lowest token ids the file lacks (Unit YYYY), so every row is a distinct token id and no candidate is a copy. The serving draft vocabulary has 65,545 ids in 65,664 rows, so 119 rows are filled tokens; a filled token can win the drafter's argmax or be drawn as a draft like any other, and verification decides as for any draft. Before Unit YYYY those rows repeated row 0, tied with it, and took the candidate slots after it, shortening `q` when row 0's token was among the best 64.
- Then the request's temperature, top-k and top-p, with the code the target's draw uses. No penalties.
- `q` is the surviving tokens with their probabilities. Everything that truncates it (64 candidates, a pruned head, top-k, top-p) only makes it a different proposal; the rule is exact for all of them.
- The drawn token is what the next draft step is fed. Only a drafter step's last row is a draft, so only that row is drawn.

**What `p` is.** The distribution the plain draw uses for that row: penalties with the counts up to that row, temperature, top-k, top-p.

**Streams.** Each number is `uniform(seed, position, stream)` with the absolute index of the token it decides:

| stream | used for |
|---|---|
| plain | a token drawn straight from the target: the first token after prefill, the bonus row after K accepted drafts, plain decode steps, and every row of a fallback step |
| draft | the draft for that position |
| accept | the accept test of that draft |
| residual | the replacement of a rejected draft |

A drafter row at position `n` holds the target's hidden row of `n` and the token at `n + 1`, so it drafts the token at `n + 2`. That is the index the target's verify row uses for the same token, so a draft and its test are keyed alike however the round was aligned.

**Carrying the proposal.** A proposal is the draft's position, its token and `q`. The drafter keeps the proposals of a slot's latest chain; an absorb, which rewinds the chain, empties them, as do release, admit and fork. Just before a verify step (`mtp_round`, and `mtp_rank1_finish` for the pipelined flow) the backend moves them to the request's sampler on rank 1. The scheduler still sees draft ids only. The step's commit drops them.

**Fallback.** `SlotSampler::rows` applies the rule only when the drafts the step is fed are exactly the stashed proposals' tokens at their positions. Otherwise every row is a plain draw and a draft is accepted only when it equals it: sample, then compare, which is exact for any draft. This covers a draft row with no distribution (a NaN row keeps its argmax and has no proposal) and any caller that presents other drafts.

**Rounding.** A rejected row never reports its draft: the replacement is built from the other tokens. If rounding leaves `max(p - q, 0)` empty, the replacement is drawn from `p` without the draft.

**What a seed gives.** With the flag on, a seeded reply differs from the flag-off reply, because other numbers decide it. A token now also depends on whether its position was verified as a draft or drawn plainly, which the request's own rounds fix: the reply is the same alone, repeated, and (on the mock) beside other requests. The device caveat above is unchanged.

**Cost, not measured.** `lm_topk` on every drafter step of a sampled request, its prefill absorbs included, as on the target; 512 bytes a row more to download; a sort of 64 candidates per draft on the host.

**Checks (CPU).** `executor/sample.rs`: seven hand-written `(p, q)` pairs (q far from p, q missing part of p's support, drafts with `p(d) = 0`, q or p a single token), 40,000 seeds each: per token the accepted branch carries `min(p, q)` and the rejected branch `max(p - q, 0)` within 0.015, so the emitted token follows `p` and the acceptance rate is `sum(min(p, q))`; a rejected row never reports the draft; the plain stream reproduces five values recorded before streams existed; penalties still shape `p`. Mock driver (`executor/tests/sampling.rs`): the drafter's `lm_topk` launch, the mapped ids (filled rows included), positions, the hand-over, the fallback, flag off. Scheduler (`serve/engine.rs`): seeded replies with the flag off equal the ones recorded before the flag; with it on a reply is the same alone, repeated, beside others, in a start group, after a cache hit and after a cancelled request. Inverting the accept ratio, drawing the replacement from `p`, and drawing the draft on the plain stream each fail a test.

## Where the options live

`parse_chat_request` -> `ChatRequest::sampling` -> `BatchedEngine::submit_sampled` (or `GroupMember::sampling`) -> `BatchBackend::set_sampling(slot, ...)` once, when the request gets its slot -> `Layer0Executor::set_sampling` on rank 1.

With `--draft-sampling`, `BatchedMtpBackend::set_sampling` also calls `BatchedMtpDrafter::set_sampling` for the request's drafter slot.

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

## GPU steps for `--draft-sampling` (not run yet)

The layer-0 kernel set is unchanged. Use the card's settings, `--temperature 1.0 --top-k 20 --top-p 0.95`, and the production flags.

1. **Kernel at the draft head's width.** `python3 tests/test_head_kernels.py --topk --gpu` now also compares 9 rows of 65,536 with a host sort. `--check-topk` checks the target's head only.
2. **Flag off is today.** Without the flag: greedy replies and seeded sampled replies alone equal the previous build's, and c1/c8/c16 are inside run-to-run range.
3. **Acceptance and tok/s, off against on.** The server prints `sm80-serve: batched MTP acceptance after N request-rounds (last M): mean accepted A/4, mean emitted E tokens/round` every interval; compare `A` and aggregate tok/s at c1 and c8 on the short prompts, and on a thinking-on agent-style run (1.69 of 4 today).
4. **Round time.** The same stats line's verify, draft and gap times, and `--kernel-timing` for `lm_topk` on the drafter: the flag adds a kernel and a download to each of the 4 draft steps.
5. **Prefill.** Time to first text on a long prompt, off against on: a sampled request's prefill absorbs launch `lm_topk` on the drafter too.
6. **Seeds.** The same seeded request alone twice gives the same ids with the flag on.
7. **Loops.** The loop check of Unit NNNN (0 of 15 with sampling) stays clean.
