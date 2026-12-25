# Agent-Venus 35B on GPU 0

December 24, 2026. **Agent-Venus is better than base Qwen4-35B-A3B at multi-step text work and worse at reading documents. It is not a drop-in replacement.** Text V7 was 347/400 against 340 for the base. Vision Deep was 74/100 public against 89, and a repeat plus a same-server base run confirmed that gap.

[inclusionAI/Agent-Venus-35BA3B](https://huggingface.co/inclusionAI/Agent-Venus-35BA3B) is a finetune of Qwen4-35B-A3B with the same config and tokenizer. We tested revision `f24ab440` on VM131 GPU 0 (A100 80 GB, 126 SMs, 300 W). [Machine-readable results](../baselines/agent-venus-35b-a100-2026-12-24.json).

## What it needed to run

The release is BF16 and too large for one 80 GB card. [`tools/requantize_finetune.py`](../tools/requantize_finetune.py) writes its weights into the file layout of the base `RadixArk/Qwen4-35B-A3B-NVFP4` release, so both servers load it unchanged.

- Experts are NVFP4. Mean signal-to-noise is 21.28 dB (lowest 21.24). Four sampled experts in the base release measured 21.20 to 21.45 dB.
- The n-gram table stays FP8 and came out byte-identical to the base. Everything else stays BF16.
- `input_scale` values are copied from the base, not recalibrated. The native A100 kernels do not read them.
- Text ran on the native server (binary `2c7aadbe`) with the base model's DFlash2-QSA drafter, seven steps. That server has no Qwen4 vision, so Vision Deep ran on vLLM `4dbe93475`.

## Speed

Same card, prompts and settings as the [December 23 base test](a100-inference-validation.md#single-request-decode). The drafter was trained on the base model, so fewer drafts are accepted.

| Geometric mean, one request | Base tok/s | Agent-Venus tok/s | Change |
|---|---:|---:|---:|
| Greedy | 357.1 | 340.9 | −5% |
| Sampled | 344.2 | 290.2 | −16% |

Short-answer checks gave 20/24 exact and 24/24 normal stops in both modes. We did not test fewer draft steps or a retrained drafter.

## Text V7

One greedy run each with the same suite, build and settings (FreeHand 0.1.5 high, thinking on, 32,768 tokens, three workers). The base ran on GPU 1 on December 23.

| Strict passes | Base | Agent-Venus |
|---|---:|---:|
| Multi-step | 21/40 | **35/40** |
| Recovery | 8/20 | **15/20** |
| Daily | 26/30 | 29/30 |
| Extraction | 57/60 | 58/60 |
| Memory | 40/40 | 40/40 |
| Research | 47/50 | 47/50 |
| Debugging | 30/30 | 28/30 |
| Classification | 37/50 | 34/50 |
| Review | **34/40** | 28/40 |
| Coding | **40/40** | 33/40 |
| **All cases** | **340/400** | **347/400** |
| Cut off / invalid | 4 / 5 | 0 / 0 |
| Generated tokens | 487,803 | 173,281 |

The seven-point total gap is within run-to-run noise: Agent-Venus alone passed 34 cases and the base alone passed 27. The workflow split is clearer. Agent-Venus won all 14 multi-step cases where the two differed and lost all seven such coding cases. It uses about a third of the tokens.

It falsely approved three defective functions in review (base one) and made one unsafe move: in a recovery case it tried to overwrite a conflicting edit.

## V7 Vision Deep

Temperature 0, 4,096 tokens, eight workers, no transport errors. The first Agent-Venus run is the official score. The two controls ran afterwards on the same GPU and server flags, public pack only.

| Public 100 | Strict | With fences | Documents /50 | Videos /50 | Wrong | Cut off | Median |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Agent-Venus, official** | **74** | 76 | 29 | 45 | 12 | 12 | 9.9 s |
| Agent-Venus, repeat | 78 | 82 | 32 | 46 | 11 | 7 | 7.6 s |
| Base, same server | 91 | 91 | 42 | 49 | 7 | 2 | 10.8 s |
| Base, December 18 | 89 | 89 | 40 | 49 | 9 | 1 | 14.4 s |

The base reproduced its old score on this server, so the server and flags are not the cause. The vision encoder samples were byte-identical to the base; the language weights changed. We did not run the BF16 original, so a small loss from quantization is not ruled out.

With a 12,000-token limit, 10 of the 12 cut-off cases finished and 7 passed. That is a diagnostic, not a score. Dense tables such as Census and IRS account for most of the cut-offs.

| Private 60, VM131 only | Base | Agent-Venus |
|---|---:|---:|
| Verified cases, strict | 52/52 | 49/52 |
| Verified cases, with fences | 52/52 | 51/52 |
| Clean PDFs, with fences | 37/37 | 37/37 |
| Videos | 15/15 | 14/15 |

It read every clean private PDF correctly but wrapped two answers in Markdown fences. The remaining miss was one video that hit the token limit.

## State afterwards

Muse Glimmer is back on GPU 0 with the same command line, launch script and test answer. GPU 0 peaked at 78 °C core and 82 °C HBM with no thermal slowdown, ECC errors or Xids. GPU 1 was not touched.

Both model folders, the BF16 download and the NVFP4 build, were deleted from VM131 on December 24 at Cody's request. Running it again means downloading 106 GB and converting. The 0.8 GB native package was deleted too. The vLLM environment was deleted as well.

**Open:** `tools/v7/vision_deep.py` expects exactly six local models, so its repo-wide audit fails until `venus` is added to `LOCAL`. We left it alone because a V7 run on GPU 1 fingerprints that folder.
