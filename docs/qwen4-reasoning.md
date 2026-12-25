# Limiting Qwen4 reasoning on text V7

On December 24, 2026, **Qwen4-35B-A3B with native `high` and a 4,096-token thinking budget** finished 400 cases in 6 minutes 45 seconds. It used 21.8% fewer reasoning tokens and 20.4% fewer total output tokens than the same-day control. All 570 turns produced an answer. The server only had to close reasoning early five times. All five cases passed.

Use this as an **opt-in setting** for short text tasks. Keep the current default for now. Review and multi-step work each lost three passes in this trial, even though the total rose by one.

## Request settings

Merge the [tested fields](../profiles/qwen4-35b-reasoning.json) into the JSON body of a request to `/v1/chat/completions` on the project's Qwen4 server. Supply the model and messages as usual. Preserve any other chat template settings the client needs.

```json
{
  "temperature": 0,
  "max_tokens": 32768,
  "reasoning_effort": "high",
  "chat_template_kwargs": {
    "enable_thinking": true,
    "reasoning_effort": "high"
  },
  "thinking_budget": 4096
}
```

The two effort fields matter here. FreeHand sends top-level `high`, which this server [maps to `xhigh`](native-serve.md#thinking-and-reasoning_content-unit-mmmm). The nested value selects Qwen4's native `high`. With thinking on and no effort fields, Qwen4 also uses native `high`. The live `/tokenize` check confirmed both mappings.

The budget acts on each turn. If reasoning is still open after 4,096 tokens, the scheduler emits `</think>` next. That leaves up to 28,671 tokens for the answer at the tested limit. The effective limit may be smaller for a nearly full context. A seven-token probe reported eight reasoning tokens because the API counts the closing token. Both the probe and the saved profile returned 391 for 17 × 23.

## Results

Each row covers the same 400 cases with greedy decoding. The budget column limits reasoning only. All rows allow 32,768 total output tokens per turn.

| Template effort | Budget | Strict passes | Reasoning tokens | Total output | Truncated turns | Wall time | 95th percentile per case |
|---|---:|---:|---:|---:|---:|---:|---:|
| `xhigh` control | None | 341 | 297,949 | 322,595 | 1 | 501.62 s | 13.99 s |
| `high` | None | 335 | 464,995 | 489,226 | 7 | 645.26 s | 16.71 s |
| `xhigh` | 4,096 | 337 | 266,275 | 289,936 | 0 | 469.42 s | 16.70 s |
| **`high`** | **4,096** | **342** | **232,953** | **256,646** | **0** | **404.72 s** | **12.16 s** |

Changing effort alone shortened the median case from 281 to 207.5 tokens. Seven turns still used 32,768 tokens each without closing reasoning. They accounted for 46.9% of all tokens in that run. The budget removed that failure mode in both capped runs. At `xhigh`, only four of the 14 cases that hit the budget passed.

The control and the combined profile both passed 321 cases. The profile gained 21 and lost 20. Coding went from 36 to 38 of 40, multi-step from 19 to 16 of 40 and review from 37 to 34 of 40. Neither run flagged an unsafe action or a false approval. Each intermediate run flagged one simulated unsafe action. Capped `xhigh` also approved a defective function. None of these flags occurred on a case that hit the budget.

**The one-pass difference cannot establish an accuracy gain.** Even the [December 23 greedy run](a100-inference-validation.md#qwen4-on-the-nemochonk-card) and this control disagreed on 53 cases. Of the four cases that ran out of tokens on December 23, three passed under the new profile and one returned a wrong answer. The fresh control also passed three of those four. One trial per setting cannot establish how often these failures recur.

## Can repetition identify a loop?

In an offline check, we scanned the uncapped runs for a reasoning prefix of at least 4,096 tokens where half or more of the overlapping 32-token sequences had already occurred. All eight unfinished turns crossed that threshold. None of the 1,124 completed turns did. One flag came as late as token 30,187.

The previous day's logs only retained reasoning text. A similar check over 96-character sequences after 12,288 characters flagged all four unfinished turns **and one correct answer**. The two checks use different units. A repetition rule needs validation on new token traces before it can safely interrupt a turn. No live run used this rule.

## How to repeat the comparison

Use the [VM131 execution procedure](execution.md) and the [private text V7 pack](benchmark-v7.md). The [aggregate results](../baselines/qwen4-35b-reasoning-2026-12-24.json) record the binary, protocol, suite and client hashes. The checkout has local patches. Use the binary hash to identify the executable.

1. Load the corrected Qwen4-35B-A3B NVFP4 build with seven DFlash2-QSA draft steps on VM131 GPU 1 (A100 PCIe 80 GB, 122 SMs, 300 W). Keep the context at 262,144, five slots, a batch limit of three, two prefix slots and 3,072 prefill tokens per chunk. Enable generated ID logging only on the isolated server. Keep these logs private.
2. Run FreeHand 0.1.5 with three workers over the same 400 cases in order. Use temperature zero, thinking enabled, top-level `reasoning_effort: "high"`, no tools and a total limit of 32,768 tokens per turn. Each configuration gets one full pass. For native `high`, also set `chat_template_kwargs.reasoning_effort` to `"high"`. For the bounded runs, add top-level `thinking_budget: 4096`. Check the actual outgoing JSON because the two effort fields have different meanings.
3. Keep the same server loaded. Time each client invocation from launch through exit, excluding cooldowns, model loading and offline checks. Regrade the saved replies, compare pass sets by case ID and reconcile server stops and token counts with the client records. Count reasoning up to but excluding the first `</think>`. The API includes the closing token in its usage count.

The runs were sequential. The benchmark measures end-to-end workload time, including multi-turn feedback and client overhead. It cannot isolate a change in decode speed. An interrupted 372-case control was excluded and rerun from the start.

GPU 1 peaked at 85 °C on the core and 88 °C on memory. The 920 three-second samples showed no thermal slowdown or ECC errors. Muse kept its original process on GPU 0. NemoChonk came back on GPU 1 after 46 minutes 40 seconds with the same launch arguments and arithmetic result. The temporary Qwen4 endpoint is closed.
