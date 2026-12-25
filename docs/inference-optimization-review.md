# Where to optimize inference next

**Follow-up.** The [A100 validation results](a100-inference-validation.md) supersede the open GPU tests below. The sampled Qwen4 control skipped valid stop tokens at seven draft steps. Use the corrected results for depth decisions. The original plan and CPU estimates remain here for context.

December 23, 2026. Prioritize Qwen4-35B-A3B with DFlash2-QSA. Validate batched prefill first, then measure verification and draft acceptance on interactive requests. Retire Qwen 3.8 Flash Next and Qwen 3.8 27B from the optimization queue. The engine code and historical results remain available.

The investigation used the working tree based on `ad4c2d3d`, including local Muse and Qwen sources absent from that commit. The live engines, power limits, compiler pin and production code are unchanged. The [previous A100 trial](muse-cuda-rust-a100.md) measured a median host handoff of 15.98 microseconds in one math trace. Further work on that handoff would address about 0.1% of a round.

## Qwen4 batched prefill

The [December 22 A100 profile A](../baselines/qwen4-35b-a3b-a100-80gb.json) ran Qwen4 on one card with seven draft steps. Its saved server log confirms batched prefill, 3,072 tokens per chunk and two prefix cache entries. The [scheduler](../runtime/src/serve/engine.rs#L4362) uses that path even for one request. The [serial path](../runtime/src/serve/engine.rs#L2636) already skips obsolete draft rows. The [batched path](../runtime/src/serve/engine.rs#L2729) projects every row.

That difference raises a correctness question. The [CUDA kernel](../kernels/qwen4_dflash2_cuda/dflash2_kernels.cu#L527) wraps each position into a 2,048-entry draft cache. In a full 3,072-row launch for one slot, 1,024 destinations each have two writers. The blocks can finish in either order. The saved run passed retrieval. It did not record the cache values or establish which writes won.

The isolated Rust prototype passes the distance to the [next cache save, fork or end of prompt](../runtime/src/serve/engine.rs#L3715) for each request. For each slot, it projects only the part of the chunk that will still be in the window at that read. A skipped slot still advances its logical position. A mixed batch keeps all target tap captures if any slot needs them. The target processes every input token, including the full [KV history shared with sparse attention](../runtime/src/executor/dflash2_taps.rs#L186).

| CPU replay of the saved prompt lengths | Current draft rows | Prototype draft rows |
|---|---:|---:|
| Cold prompt up to the 44,416-token cache save | 44,416 | 640 + 1,408 |
| Last 35 tokens after the save | 35 | 35 |
| **Cold total** | **44,451** | **2,083** |
| Warm follow-up with 44,416 cached tokens | 43 | 43 |

The scheduler test used synthetic token IDs. It removed 42,368 draft projections (95.3%) in the cold case. That percentage measures rows only. The CPU tests checked position, slot and source-row identity. They cannot establish GPU values, memory savings or elapsed time.

**Next A100 test.** Compare each retained draft cache with an ordered reference, including the 640-row matrix multiply that starts at row 2,432. Changing the matrix shape can change rounding. Check 2,047–2,049, 3,072, 8,191–8,193 and 44,451 tokens, mixed short and long slots, prefix hits and forks. The [drafter activates sparse attention](../runtime/src/qwen_dflash2/drafter.rs#L1589) at 8,192 in this profile. Confirm each branch refreshes its selection and final hidden state before drafting. Compare greedy tokens, fixed-seed samples, acceptance, retrieval and finish reasons before timing alternating cold and warm runs. Keep the current graph settings and weights fixed.

### Which Flash Next optimizations carry over

The saved A100 launcher already requested native tokenization, fine prefix cuts, fast host staging and fused MoE reduction. The log confirms the Qwen4 tokenizer and a 44,416-token prefix hit. Qwen4 also has [sampled draft proposals](../runtime/src/serve/engine.rs#L2456) and [acceptance with residual sampling](../runtime/src/executor/sample.rs#L292). Skip the old two-stage pipeline and MTP work. The launcher can still request packed lookahead, but the [flag has no effect](../runtime/src/executor/mod.rs#L1368). Two Qwen4 replicas still run independently.

The [V7 text retest](../STATUS.md#L91) scored Qwen4 at 343/400 and Flash Next at 348/400. On the [verified private visual cases](benchmark-v7-vision-deep.md#L65), Qwen4 scored 52/52 and Flash Next 47/52 under strict scoring. Keep these workloads separate when checking output quality.

### Qwen4 decode

Across the first 12 complete single-request log intervals of 256 rounds each, target verification accounted for 87.0% of the [reported round time](../runtime/src/serve/engine.rs#L2527). Taking the median of the interval averages gives 7.31 ms for verification and 8.40 ms for a round. The baseline's 7.24 and 8.34 ms describe one interval. These are wall-clock components of speculative decoding. They exclude prefill and request handling.

Hold the 262K profile fixed and compare three, five and seven draft steps on code, JSON, math and prose. Record emitted tokens per round, verification time, decode tokens/s and output quality separately for greedy and sampled requests. The old three-step run changed context, batching, prefix caching and repetitions together. It cannot isolate draft depth. The [server generates a block before truncating it](../runtime/src/serve/engine.rs#L2475), so fewer verified rows need not reduce draft cost.

The A100 rejected all 180 legacy cuBLASLt entries. Profile the [verification kernels](../runtime/src/serve/engine.rs#L2974) in a separate eager run and time the candidate with graphs restored. Test [card-specific plans](../runtime/src/cuda/blas.rs#L725) for the 126-SM and 122-SM cards separately. Keep these measurements independent of draft depth and the prefill prototype.

## Muse draft quality

The saved trial has 16 controls per fixed prompt, one request at a time, greedy decoding, CUDA graphs and prefix reuse disabled. Each response contains 256 tokens. The first comes from prefill. The [decode timer](../runtime/src/muse_glimmer/engine.rs#L4227) counts the other 255.

| Prompt | Rounds | Delivered per round | Median ms per round (range) | Median tokens/s | Rounds for 5% more tokens/s at fixed round cost |
|---|---:|---:|---:|---:|---:|
| Rust code | 61 | 4.18 | 16.23 (15.88 to 16.44) | 257.53 | 58 or fewer |
| JSON | 56 | 4.55 | 16.27 (15.93 to 16.48) | 279.90 | 53 or fewer |
| Math | 25 | 10.20 | 16.23 (15.86 to 16.43) | 628.56 | 23 or fewer |

The [acceptance counter](../runtime/src/muse_glimmer/engine.rs#L4292) runs before the output limit. On math, 245 matched proposals plus 25 bonus tokens would make 270 tokens. Only 255 reached the caller. This explains the earlier 10.80 figure. Use emitted tokens per round and total decode time for decisions. At 50 microseconds of added work per round, the code target tightens to 57 rounds. These thresholds are calculations for these prompts.

### Check correctness first

The saved code response digests differ under three histories. The first two sequences both sent math immediately before code. The first math request reused 41 tokens from an earlier request. Both restored servers started the math request cold. The code request then reused 149 tokens in all three sequences.

| History | Code hit | Code rounds | Response SHA-256 prefix |
|---|---:|---:|---|
| Original service | 149 | 59 | `3698599dc88ac487` |
| Both restorations | 149 | 60 | `ec50842f9f9f4f54` |
| Isolated control, reuse disabled | 0 | 61 | `4fb99ef113acf8e5` |

Three extra warm requests reproduced the restored response. Those hashes cover the parsed response text. The isolated comparison also checked token IDs across all 168 timed requests. A separate Wave 7 receipt records different code digests for ordinary and speculative greedy decode, although math matched. A cache fault, arithmetic differences between kernels and other effects remain possible. The evidence does not establish a cause.

Repeat with a fixed prompt, explicit predecessor requests and a reset between sequences. Compare cold, warm after math, exact repeats and a branch after a common prefix. Record input and output token digests, first divergent token, top two target logits, cache hit length and actual prefill chunk sizes. Test ordinary and speculative decode separately. The [short-tail dispatcher](../runtime/src/muse_glimmer/engine.rs#L4108) switches between small Marlin calls and BF16 prefill. The [one-row path](../runtime/src/muse_glimmer/engine.rs#L2839) also uses a different reduction from 16-row verification. Isolate both before attributing the divergence to reuse. A different digest at the same hit length precludes using hit count alone as the control.

### Test the ranking without changing the answer

The [draft graph](../runtime/src/muse_glimmer/engine.rs#L3120) retains 16 candidates at each of 15 positions. The [selector](../kernels/muse_glimmer_cuda/muse_ops.cu#L1573) adds a score for the transition from the previous token to each candidate's own logit. A greedy walk chooses one path. The target accepts only its matching prefix.

The local `muse-draft-audit.patch` adds a diagnostic gated by `MUSE_DRAFT_AUDIT=1` for greedy DFlash. It copies 17,280 bytes per round from existing candidate buffers. It checks the original path, anchor and emitted bonus token, then compares transition weights 0, 0.75, 1 and 1.25 at the original anchors. Weight 1 reads the original score directly. Alternatives reconstruct the transition contribution from stored float scores. The report contains aggregate gains, losses, the first miss's rank in the unadjusted top 16, and a token digest. Rank zero means absent. No prompt text or token list is logged.

Compare against the completed continuation. Verification rows after a mismatch depend on rejected inputs. The replay cannot predict new round boundaries. Exclude diagnostic runs from timing. If the target is usually missing, investigate candidate coverage before tuning the weight. Otherwise, take a setting with a net gain to an independent prompt set. Keep the sampled path unchanged.

For a timed candidate, match the control's greedy token IDs, length and finish reason for the same history. Allow rounds and acceptance counts to change. Alternate controls around each candidate in at least eight blocks, rotate prompts, and record decode time, first-token latency, p95 streaming gaps, cancellation, clocks and peak memory. A proposed promotion threshold is at least 5% faster median decode on held-out code and JSON, above control variation, with less than 3% slowdown on math. Reject output differences.

## Qwen 3.8 27B prefill

Parked. This separate dense engine supplied the original sliding-window example. Its byte counts apply only to 27B. The associated streaming and sampled verification proposals are also retired.

[Prefill currently copies five hidden layers and commits the drafter's KV state for every chunk](../runtime/src/qwen38_27b/engine.rs#L2973). The [drafter reads a sliding window](../kernels/qwen38_27b_cuda/qwen38_gdn_attn.cu#L2925). After prefill, a complete chunk ending at or before the prompt length minus the window has already been overwritten.

The isolated `qwen38-skip-early-taps.patch` enables this skip with `Q38_SKIP_EARLY_TAPS=1`. It retains every target forward, all recurrent and attention state, absolute positions, the final normalized row and all decode commits. It retains the whole boundary chunk, and falls back to the current behavior for windows smaller than a chunk. The optimization requires active DFlash. The current engine disables it for sampled requests.

With 2,048-token chunks and a 2,048-token window, exactly 16,384 input tokens need only the eighth draft commit. Each discarded copy group is 2,048 rows times 5,120 hidden values times five taps times two bytes. Seven groups remove 700 MiB of copy payload plus their projection work. This is neither a VRAM saving nor a timing result. With 14,067 tokens, chunk six overlaps the window. Only five full chunks can be skipped.

The CPU checks covered window inclusion for every length from 1 through 262,144 and final ring-slot identity for 30 boundary cases. GPU validation was deferred when Qwen4 became the priority.

## Other opportunities

| Path | First test | Reason to stop |
|---|---|---|
| Muse short prefill | Sweep uncached text tails around 16, 32, 48, 64, 80 and 81 tokens. Compare the current 16-row chunks against one BF16 call. Measure images separately. | Stop if gains are within timing variation or change greedy outputs. The cutoff depends on prompt shape. |
| Muse long context | Profile full-attention time and memory traffic at 2K, 32K, 64K, 128K and 250K. The [16-row kernel](../kernels/muse_glimmer_cuda/muse_ops.cu#L2929) uses four groups of four queries. Try more reuse per block only if memory reads dominate. | Four groups do not prove four HBM reads. L2 may serve duplicates. Reject spills, failed retrieval or changed token IDs. |
| NemoChonk sampling | [The current verifier copies BF16 logits to the host](../runtime/src/nemochonk/engine.rs#L3420). Measure how many entries survive the existing minimum-probability filter before testing GPU compaction. | A fixed top 64 can change top-p normalization. Preserve token order, cutoff, ties and RNG, with a full fallback on overflow. |

## Bend 2.0.41

The [December 10 release](https://github.com/bendlang/bend/releases/tag/v2.0.41) improves checking, diagnostics and base operations. The [native compiler](https://github.com/bendlang/bend/blob/v2.0.41/bend2/comp.ts#L5068) still uses NVRTC for CUDA. I found no BF16 tensor-core GEMM path in that compiler. The [native library target](https://github.com/bendlang/bend/blob/v2.0.41/WONTFIX.txt#L152) remains unscheduled. Neither Muse nor Qwen calls Bend in its token loop.

I verified the official Linux x64 archive against the published SHA-256 and built that release's BendTT with Lean 4.34.0 in isolation. The old artifact check caught changed JavaScript. After regenerating JavaScript and C, the C shim `runtime/bend/policy_bridge_shim.c` still referenced `spin_3`. The emitted function is now `spin_policy_admit`. The optional `bend-2.0.41.patch` updates the installer pin, both artifacts and that call. The laws are unchanged.

Both toolchains passed all three verdicts and native examples with their matching artifacts. The new copy passed 4,225 count examples, 8,609 admission cases and 69,905 lifecycle sequences. Rust differential and failure-path tests passed. GCC 13.3 at `-O3` emitted identical disassembly for `sm80_admit` on this x86-64 workstation. Treat the upgrade as maintenance.

The shim, both generated artifacts and the Rust differential tests were removed on 2026-12-24. The proof script is now the whole check, and only the installer part of the patch still applies.

## Local evidence

The Qwen4 candidate lives only in `.local/next-inference/qwen4/qwen4-batched-prefill.patch`. The same directory contains `a100-summary.json` with selected log metrics, the isolated source, CPU results and a CLI dry run. The unchanged library passed 303 tests. The candidate passed 306 library tests and six server tests. Both library runs skipped two checks requiring external libraries or archived kernel packs. Reapplying the patch to a fresh source copy reproduced the tested file byte for byte.

The earlier Muse, 27B and Bend experiments are in `.local/next-inference/` with their optional patches, logs, `measures.json` and `recompute.py`. The script reads local receipts without contacting a server. A clean checkout of the base commit lacks the Muse and 27B engine files. That isolated Rust build passed 309 library tests and four binary tests with two ignored. Both servers returned dry-run plans with fixture configurations. The project Python suite ran 334 tests with 38 skips. No model weights or GPU tests were needed for these checks.
