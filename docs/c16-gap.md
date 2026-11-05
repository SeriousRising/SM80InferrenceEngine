# Why vLLM is faster at c16

Research only; no GPU host was accessed and no engine code was changed. The
source references below are to the byte-verified retained reconstruction at
`.local/recovered/final-reconstruction/vllm`, based on upstream `a5a30471`
plus the patches inventoried in `docs/source-provenance.md`.

## Conclusion

**vLLM reads substantially fewer expert-weight bytes per generated token. It
does not win by overlapping request groups more effectively.** In steady c16
decode, vLLM verifies all 16 requests (80 rows) in one forward per PP rank.
The native engine verifies two groups of about eight requests (40 rows each)
to overlap the devices. Using the native realistic-routing observations as a
common-routing proxy, that is about 306 distinct experts per layer for vLLM
against `2 x 217.5 = 435` for the native pair.

Normalized per emitted token, the estimate is **729 MB of routed-expert
weights for vLLM versus 1,110 MB for native**, a 52% native premium. Native
also repeats the other target weights and launches for the second group. Its
pipeline hides much of that extra work: the implied time for a complete set
of c16 request-rounds is nevertheless close, 81.2 ms native against 78.1 ms
for vLLM at the central acceptance assumptions below.

The proposed all-16 native mode is therefore a trade, not a free win. It
removes duplicate weight reads, but the next verify of the same requests
cannot start until the previous rank-1 verify, acceptance, and drafting have
produced its input tokens. Full 80-row rank steps cannot retain the current
A/B overlap. Splitting layer ranges does not remove that dependency, and the
drafter cannot be pipelined with the next verify that consumes its drafts.
The existing no-pipeline mode is the required direct experiment. Eager
per-rank profiles predict that all-16 serial execution loses about 15%;
graphed full-step and host costs must be measured before writing a new c16
scheduler.

## 1. Retained vLLM c16 step composition

### Configuration and scheduling

The retained invocation has PP2, `max_num_seqs=16`,
`max_num_batched_tokens=2048`, MTP4, chunked prefill, and
`FULL_AND_PIECEWISE` graphs with exact capture sizes 16 and 80
(`profiles/vm131-observed.json:54-80`). It does not enable expert parallel,
DBO, or token microbatching. The greedy scripts only launch that retained
configuration and run the benchmark (`.local/run-vllm-greedy.sh:3-23` and
`.local/run-vllm-greedy2.sh:3-22`). The two greedy logs do not contain a c16
server trace; the matched c16 result is recorded in `NEXT.md:73-74`.

At steady c16 decode, each request schedules its current token plus four
drafts. The scheduler computes `num_new_tokens` from the speculative tokens
and schedules running requests before waiting ones
(`v1/core/sched/scheduler.py:619-674`). The model runner separately sums the
four draft ids per request and one bonus row for logits
(`v1/worker/gpu/model_runner.py:1300-1328`). Thus a full verify is
`16 * (1 + 4) = 80` rows on each PP rank, well below the 2,048-token budget.

PP2/async scheduling sets `next_decode_eligible_step = current_step + 2`
(`v1/core/sched/async_scheduler.py:46-49`), and the scheduler skips a request
until that step (`v1/core/sched/scheduler.py:642-646`). With a fixed set of
16 requests, this makes every other scheduler slot empty rather than making
two eight-request batches. It permits two PP scheduler positions per complete
request-round while preserving the sampled-token state cadence.

**There is no eight-request microbatch hidden in vLLM.** DBO requires both an
opt-in and `data_parallel_size > 1`
(`v1/worker/gpu/ubatch_utils.py:538-558`); this invocation is DP1 and passes
no DBO option. The model runner creates ubatch state only when the dispatched
batch has multiple ubatches (`v1/worker/gpu/model_runner.py:1798-1808`).
PP rank 0 returns intermediate tensors, and `gpu_worker` sends them with a
non-blocking `isend`; rank 1 receives with `irecv`
(`v1/worker/gpu_worker.py:1201-1245`). These are whole 80-row scheduler
batches, not two 40-row request groups.

The dependency matters. Non-last ranks consume sampled outputs from
`pp_size` steps earlier before executing the next request batch
(`v1/worker/gpu/model_runner.py:1101-1118`). The last rank samples and
broadcasts accepted tokens (`v1/worker/gpu/model_runner.py:2028-2071`).
Consequently, full-batch PP does **not** mean rank 0 verifies round N+1 while
rank 1 verifies round N of the same requests.

### MoE and shared expert

`Qwen4ExpSparseMoeBlock` inherits the Qwen3-Next MoE implementation
(`models/qwen4_exp/nvidia/model.py:159-170`). The latter constructs one
`FusedMoEFactory` and, unless ROCm-only fusion is active, a standalone shared
expert (`model_executor/models/qwen3_next.py:128-237`). There is no
sequence-parallel or expert-parallel split in this PP2/TP1 invocation; local
expert count is the physical expert count divided by `ep_size`
(`model_executor/models/qwen3_next.py:138-181`), which is one here.

The retained NVFP4 oracle tries Marlin and selects it when supported
(`model_executor/layers/fused_moe/oracle/nvfp4.py:182-203,291-305`), then
repacks with `prepare_nvfp4_moe_layer_for_marlin`
(`model_executor/layers/fused_moe/oracle/nvfp4.py:446-465`). At M=80, top-k
10, and 512 experts, the selection loop stops immediately at
`block_size_m=8`, because `80*10/512/8 < 0.9`
(`model_executor/layers/fused_moe/experts/marlin_moe.py:320-355`). The two
expert GEMMs use that same block size
(`model_executor/layers/fused_moe/experts/marlin_moe.py:131-155,195-219`).
This matches the native Marlin port's eight-row expert blocks.

The shared expert can overlap on an auxiliary CUDA stream when the batch is
at most 256 tokens; the default threshold is 256
(`model_executor/layers/fused_moe/runner/shared_experts.py:101-142` and
`envs.py:2037-2038`). It starts before the router and routed experts and is
joined afterward (`model_executor/layers/fused_moe/runner/moe_runner.py:887-920`).
Thus the 80-row shared expert overlaps routed work; this is not request-group
pipelining.

### GDN, QSA, and graphs

The GDN MTP path takes the whole speculative batch in one convolution update
and one fused post-convolution MTP operation per GDN layer
(`model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py:1702-1782`). It uses
per-request state indices, `query_start_loc`, and accepted counts; it is not
called once per request. QSA similarly indexes and attends over all
`num_actual_tokens`, with one packed top-k buffer and token-to-request map
(`models/qwen4_exp/nvidia/qsa.py:182-249,455-498`). Both are batched across
all 80 rows.

The target's uniform five-row decode dispatches to a FULL graph when the
exact key exists (`v1/cudagraph_dispatcher.py:203-229,300-309`), and the
retained size list includes 80. FULL replay calls the captured graph rather
than the raw model (`v1/worker/gpu/model_runner.py:1912-1922`). Drafter graphs
are PIECEWISE (`v1/spec_decode/llm_base_proposer.py:425-440`), including the
16-row chained-draft shapes. `VLLM_USE_BREAKABLE_CUDAGRAPH=1` enables the
retained piecewise implementation; it does not split requests into the
native A/B groups.

### Drafter relative to verify

The speculator exists only on the last PP rank
(`v1/worker/gpu/model_runner.py:272-279`). After target sampling, the last
rank starts an asynchronous output copy and then calls `propose`
(`v1/worker/gpu/model_runner.py:2093-2102,2135-2169`). The first drafter pass
absorbs the accepted target rows and produces draft one; a Python loop runs
three more one-row-per-request passes for MTP4
(`v1/spec_decode/llm_base_proposer.py:559-604,655-693,723-778`). QSA indices
are computed on the first pass and reused on the remaining passes
(`v1/spec_decode/llm_base_proposer.py:582-617`; the MTP implementation is
`models/qwen4_exp/nvidia/mtp.py:330-341`). The retained drafter has its own
W4A16 full-vocabulary Marlin head
(`models/qwen4_exp/nvidia/mtp.py:454-474,517-563`).

This gives four drafter forwards per request-round on GPU 1 after that
round's target verify. The output copy overlaps proposal, but the next verify
still needs the newly proposed drafts. Drafting is therefore on the critical
dependency chain, not an independent pipeline stage for the same requests.

## 2. Per-generated-token comparison

### Basis and limits

The native side is one A/B pair at 16 requests, idealized as eight requests
per group and 3.25 emitted tokens per request-round (the supplied range is
3.1-3.4). It therefore emits `16 * 3.25 = 52` tokens. The vLLM side is one
full 16-request round at its measured 3.48 acceptance length, or 55.68
tokens. At 640.2 and 713.1 aggregate tok/s, their implied complete-round
times are 81.22 and 78.08 ms.

The expert counts are **routing proxies, not a vLLM routing trace**. Native
`--perf-inputs random` measured 217.5 distinct experts/layer at 40 rows and
306 at 80 rows on rank 0 (`.local/run-yyy.log:22-25`). Each selected expert's
packed weights and scales occupy 2,764,800 bytes
(`docs/moe-large-m.md:17-22`). Non-expert weights use the shape inventory in
`docs/small-gemm.md:41-79`: native S=28 has 21 GDN layers on rank 0 and 15 on
rank 1. The retained vLLM target uses BF16 qkvz; native uses its int8 copy.
Drafter estimates use four forwards per round, native's 65,536-row int8 head,
and vLLM's packed full-vocabulary W4A16 head including scales and zero-point
storage.

| Quantity | Native: two 8-request groups | vLLM: one 16-request round |
|---|---:|---:|
| Emitted tokens | 52.00 | 55.68 |
| Implied complete-round time | 81.22 ms | 78.08 ms |
| Target verify rows per rank | 2 x 40 | 80 |
| Distinct expert reads/layer, proxy | 2 x 217.5 = 435 | 306 |
| Routed-expert bytes / round | 57,729 MB | 40,609 MB |
| **Routed-expert bytes / token** | **1,110 MB** | **729 MB** |
| Other target weight bytes / round | 14,266 MB | 8,643 MB |
| **Other target weight bytes / token** | **274 MB** | **155 MB** |
| Drafter weight bytes / round | 2,696 MB | 1,997 MB |
| **Drafter weight bytes / token** | **51.9 MB** | **35.9 MB** |
| Routed-expert launches, 5/layer | 480 (9.23/token) | 240 (4.31/token) |
| Aggregate expert bytes moved / second | 711 GB/s | 520 GB/s |

The five routed-expert launches counted per layer are align, W13, activation,
W2, and reduction. Router and shared-expert GEMMs are excluded because their
fusion differs. Total target graph-node counts were not traced. For scale,
the native TTT inventory is 211/215 launches at 40 rows on 24-layer ranks
and 205/209 at 80 rows (`docs/kernel-count.md:47-69`); it cannot be used as a
vLLM node count.

Device idle time also lacks a retained vLLM trace and must not be invented.
For native rank 0, two measured 40-row steps total 68.6 ms in the 81.22 ms
pair period, leaving 12.6 ms of host/idle headroom (0.24 ms/token). Applying
the native full-step profiles as a rough vLLM proxy gives 43.5 ms for a
24-layer rank-0 verify and 51.8 ms for a 24-layer rank-1 verify plus 7 ms of
drafting. Against the 78.08 ms round, those imply 26-35 ms/rank of idle,
communication, or unmeasured host time. This is an estimate, not proof that
vLLM has better device utilization; the byte/second row instead shows that
native's overlap moves more expert bytes per second.

### Arithmetic behind the weight rows

Routed experts:

- Native: `2 * 217.5 * 48 * 2.7648 MB / 52 = 1,110 MB/token`.
- vLLM: `306 * 48 * 2.7648 MB / 55.68 = 729 MB/token`.
- Extra native traffic: `(435 - 306) * 48 * 2.7648 = 17,120 MB/pair`.
At 1.2 TB/s that extra traffic alone would cost 14.3 ms if it were not
overlapped or cached. The actual complete-round difference is only 3.14 ms,
so the native pipeline hides most of the byte penalty.

Other target weights:

- Native repeats 7,133 MB of BF16 and int8 non-routed weights in each group:
  `2 * 7,133 / 52 = 274 MB/token`.
- vLLM reads 8,643 MB once, including BF16 rather than int8 qkvz:
  `8,643 / 55.68 = 155 MB/token`.

Drafter weights include about 169 MB of non-head projections per forward.
Native reads those eight times (two groups times four positions), while vLLM
reads them four times. Native's smaller 64k int8 draft head nearly offsets
vLLM's larger full-vocabulary W4A16 head, but it does not offset the repeated
non-head reads.

## 3. Ranked explanations for the 11% gap

### 1. Request-group pipelining increases work faster than its overlap pays at c16

This is the main structural explanation and also explains the crossover from
c8 to c16. At c16, native reads 129 extra experts/layer per pair. Under the
uniform top-10 model in `docs/moe-large-m.md:23-34`, two 20-row groups at c8
would touch about `2 * 166.9 = 333.8` experts against 279.4 for one 40-row
step, an excess of 54.4. The excess more than doubles from c8 to c16 while
the number of overlapped groups stays at two. Native's c8 advantage of 5.4%
becomes a c16 deficit of 10.2%.

The repeated non-expert weights and launches strengthen the effect. This is
not an assertion that every extra byte becomes critical-path time: the
measured 14.3 ms expert-traffic penalty is mostly hidden by overlap.

### 2. vLLM amortizes full-step graph, launch, and host costs over one 80-row batch

Native's two verifies require 480 routed-expert launches per pair against
vLLM's 240. vLLM also starts its output D2H copy before drafting
(`v1/worker/gpu/model_runner.py:2093-2102`) and overlaps the shared expert on
an auxiliary stream. Native's older serial c16 path had substantial commit,
download, and staging cost (`docs/batched-serving.md:1172-1188`). These
effects plausibly explain the remaining few milliseconds after acceptance,
but the retained logs do not provide a vLLM phase breakdown to apportion
them.

A useful bound comes from the native eager full-step profile:
`50.8 + 37.3 + 7 = 95.1 ms`, versus vLLM's implied 78.1 ms. Graph replay and
host overlap must account for that difference in any native all-16 design.

### 3. Acceptance contributes to the measured ratio, even though recent drafter experiments found no lever

At the central values, `3.48 / 3.25 = 1.0708`: acceptance alone would take
640.2 to 685.5 tok/s if round time were unchanged. Across the supplied native
range 3.1-3.4, the acceptance ratio is 2.4-12.3%. It therefore cannot be
assigned zero contribution from the raw measurements. MTP depth and the
full-vocab/native-BF16 draft-head experiments nevertheless found no
throughput gain (`STATUS.md:26-30`), so this is a smaller and less actionable
hypothesis than batch composition, not a recommendation to repeat them.

### 4. Shared-expert overlap and kernel differences are secondary

The vLLM shared expert overlaps routed MoE, while native executes its fused
router/shared-input GEMM and shared down projection in the MoE family. The
shared weights are only 9.84 MB/layer versus 2.76 MB per active routed expert,
so this can contribute but cannot explain the full gap. GDN snapshot traffic
and large-M Marlin efficiency remain native kernel costs; the failed
final-only GDN serving experiment and parked large-BF16 route are already
negative evidence against repeating those exact changes.

## 4. Experiments, ranked by expected gain

All GPU work below is a proposal for a future approved VM131 window, not work
performed here. Gains are relative to native 640.2 tok/s unless stated
otherwise and are estimates, not promised results.

### 1. Improve large-M Marlin MoE efficiency — **needs code**

**Expected gain: +4-7%.** Rank 0's full 80-row MoE takes 24.8 ms against a
19.7 ms weight-read floor; rank 1 takes about 17.7 ms against a 14.7 ms
floor. Closing half the two gaps saves about 4.1 ms per full serial round.
Apply the same improvement to both 40-row groups and the saving is similar
in total work, although less may reach the pipelined critical path.

Scope: large-M only scheduling/occupancy work in the existing NVFP4 Marlin
MoE kernel; do not revisit the already exhausted small-M tile table or the
slower Triton LUT16 route. Start with W13/W2 stream-K tails, CTA occupancy,
and activation materialization. Require random-routing r8/r16 MoE family
improvement, exact existing numerics, and c1/c8/c16 serving gates. If no
profiler is available, use controlled schedule variants and ABBA wall/kernel
timing rather than asserting a bandwidth cause.

### 2. Build a full-16 serial fast path only if the prerequisite A/B supports it — **needs code**

**Expected gain: +3-8%, conditional and high uncertainty.** Matching native
640.2 at 3.25 acceptance requires a full round below 81.2 ms; matching vLLM
at 3.48 requires 78.1 ms. The eager estimate is 95.1 ms, so graph and host
work must save 14-17 ms. This is possible only if measured graph replay and
host elimination supply that saving; the old unpipelined result argues
against assuming it.

Scope: one 80-row verify graph per rank, one peer payload and acceptance path
per round, fewer commit/download round trips, and auxiliary-stream shared
expert execution. Do **not** claim device overlap from splitting layer ranges
or from the drafter: both retain the same token dependency. Use the existing
no-pipeline scheduler and optimize it rather than adding another scheduler
first.

### 3. Fold rejected-prefix GDN replay into the next verify — **needs code**

**Expected gain: +1-3%.** Final-only snapshots improved full-accept perf-step
time by 1.18 ms on rank 0 and 0.79 ms on rank 1 at r16 but lost serving
throughput because replay sat on commit's critical path (`NEXT.md:85`).
Moving exact rejected-prefix recomputation into the next verify can recover
snapshot-write savings without adding a separate serial replay phase.

Scope: the parked `--gdn-snapshots final` follow-up, retaining exact rollback
state and graph keys. It must pass every partial-acceptance state test and
the same serving ids/reset gates. Do not rerun the already rejected
final-only mode unchanged.

### 4. Test asymmetric request groups — **needs code**

**Expected gain: 0-3%.** A 12+4 split (60 and 20 rows) reduces expected
expert duplication slightly versus 8+8, but makes the pipeline less
balanced. It is a small scheduler experiment, not the main answer. Make group
size configurable at admission, measure actual distinct experts and device
busy times, and keep it only if c16 improves without a c8/c1 regression.

### 5. Run the all-16 serial A/B and graph profile — **no code**

**Expected gain: -10 to -20% based on prior unpipelined serving; upside is
unproven.** This is the prerequisite for experiment 2 and the direct test of
the user's candidate. Use the exact `.local/run-yyy.sh` binary and flags at
`--max-batch 16 --batched-prefill`, changing only
`--pp-pipeline-mtp` on/off in ABBA order. Keep MTP4, S=28, warp align, wide
Marlin tiles, and all other flags fixed. Record acceptance, verify/draft/gap,
graph counters, ids, reset, and c16 aggregate/per-user medians.

Also measure both ranks with the existing commands at
`--perf-requests 16 --perf-tokens 5 --perf-inputs random`, eager versus
`--cuda-graph`, using `docs/moe-large-m.md:305-346`. If the full serial A/B
loses as expected, do not build a new all-16 scheduler; use its graph profile
to decide whether host/kernel work can close the measured gap.

### 6. Isolate vLLM's shared-expert and async-PP contributions — **no code**

**Expected gain: 0% direct; diagnostic value only.** Run matched retained
vLLM c16 cells with `VLLM_DISABLE_SHARED_EXPERTS_STREAM=1` and separately
with async scheduling disabled (`--no-async-scheduling`; confirm the flag in
`vllm serve --help`). The first bounds auxiliary-stream shared-expert gain;
the second demonstrates the full-batch PP cadence and its cost. Keep the
retained image, MTP4, graph sizes, and `decode_c16` harness fixed. Do not use
rec-v2 as a substitute for the retained 713.1 baseline.

## What would change the recommendation

A traced vLLM c16 run showing 40-row rather than 80-row target forwards would
invalidate the central byte comparison and should be collected before any
large scheduler investment. Conversely, one FULL 80-row graph replay per rank
in the trace, plus the source cadence above, confirms the model here. If the
native no-pipeline A/B already approaches 713 tok/s, adopt full-16 at c16 and
skip the kernel/scheduler program. If it loses by roughly the predicted 15%,
prioritize large-M MoE and the GDN replay follow-up rather than adding a new
full-batch pipeline.
