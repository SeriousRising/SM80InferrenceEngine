# Qwen3.8-Flash-Next on NVIDIA SM80: feasibility

**Research date:** 2026-10-29  
**Scope:** current upstream code and model artifacts, the retained VM131 recipe, and whether a hobby engine should grow from vLLM or Flare. No packages, services, GPUs, or model weights were run for this research.

## Verdict

**Conditional go, using the retained NVFP4 + customized vLLM PP2 baseline. Do not start a clean-room engine yet, and do not substitute the official stock recipe.**

- The exact architecture is supported by current vLLM source, and current source contains SM80-compatible Marlin, Triton/FLA, pinned-host PLE, and main-QSA FP8 paths.
- The retained `nvidia/Qwen3.8-Flash-Next-NVFP4` artifact is the only inspected checkpoint whose GPU and host-memory split looks practical on the recorded 2×64 GiB SM80 / ~104 GiB RAM machine. Its FP8 PLE table is essential.
- Stock vLLM v0.32.0 is not a drop-in PP2 recipe: it rejects PLE with PP>1 and lacks the later pre-SM89 main-QSA FP8 byte decoder. Current main has changed both areas, but **main-based PP2 + NVFP4 on SM80 remains unverified**.
- Flare is explicitly SM120/SM121 and depends on FlashInfer/b12x, QAD checkpoints, and CSF scale handling. Borrow its preparation, explicit-state, capacity-planning, and graph-replay boundaries—not its kernels or presumed SM80 support.

The immediate blockers are source recovery and validation, not a lack of every required kernel. If the retained image cannot be reproduced or its PP2/NVFP4 output is wrong, there is no honest performance baseline from which to build a new engine.

## Evidence and source pins

Facts below are derived from the following primary sources on the research date. Runtime statements about VM131 are project-local observations, not new measurements from this research.

- Qwen BF16 checkpoint revision `de4b8e4d43b917e7706784d8bb445c9af86a3540`: [configuration](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/de4b8e4d43b917e7706784d8bb445c9af86a3540/config.json), [model card](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/de4b8e4d43b917e7706784d8bb445c9af86a3540/README.md). The FP8 comparison uses revision `236dfdf285828023ca3bcd3f37366c58a3469b13` ([configuration](https://huggingface.co/Qwen/Qwen3.8-Flash-Next-FP8/blob/236dfdf285828023ca3bcd3f37366c58a3469b13/config.json)).
- NVIDIA mixed-precision checkpoint revision `fc694b54fb0174e0913e6adf86691ef85a4ead47`: [configuration](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-NVFP4/blob/fc694b54fb0174e0913e6adf86691ef85a4ead47/config.json), [model card and required vLLM fixes](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-NVFP4/blob/fc694b54fb0174e0913e6adf86691ef85a4ead47/README.md).
- Intel W4A16 comparison revision `4c67bf686b7f7fd386bae6b07ab59e8ff1d5b897`: [configuration](https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound/blob/4c67bf686b7f7fd386bae6b07ab59e8ff1d5b897/config.json), [model card](https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound/blob/4c67bf686b7f7fd386bae6b07ab59e8ff1d5b897/README.md).
- Official [vLLM Qwen3.8-Flash-Next recipe](https://recipes.vllm.ai/Qwen/Qwen3.8-Flash-Next), accessed 2026-10-29: stable **≥0.30.0**, tuned on nightly; validated on H100/H200/GB200/GB300, not SM80.
- vLLM latest release at research time: [v0.32.0](https://github.com/vllm-project/vllm/releases/tag/v0.32.0), commit `5df63a7203cdb9328d824a27b682e77c7b9928be`.
- Audited vLLM main snapshot `98fc6da9d7355d2cc85141980439fded9a5fb61c`: [exact model registry](https://github.com/vllm-project/vllm/blob/98fc6da9d7355d2cc85141980439fded9a5fb61c/vllm/model_executor/models/registry.py#L628-L631), [QSA](https://github.com/vllm-project/vllm/blob/98fc6da9d7355d2cc85141980439fded9a5fb61c/vllm/models/qwen4_exp/nvidia/ops/qsa.py), [PLE storage](https://github.com/vllm-project/vllm/blob/98fc6da9d7355d2cc85141980439fded9a5fb61c/vllm/models/qwen4_exp/common/ngram_embedding.py), [GDN](https://github.com/vllm-project/vllm/blob/98fc6da9d7355d2cc85141980439fded9a5fb61c/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py), and [ModelOpt](https://github.com/vllm-project/vllm/blob/98fc6da9d7355d2cc85141980439fded9a5fb61c/vllm/model_executor/layers/quantization/modelopt.py).
- Retained VM131 base revision `a5a30471ff2bb7f0824f2da10e358af98d304472`, recorded in `profiles/vm131-observed.json`; this is **not** the complete source identity of its customized image.
- Flare snapshot `921afd5cd38bd272a6021b310b44e8e3b27bbb11`: [README](https://github.com/NVIDIA/flare-local-inference/blob/921afd5cd38bd272a6021b310b44e8e3b27bbb11/README.md), [core design](https://github.com/NVIDIA/flare-local-inference/blob/921afd5cd38bd272a6021b310b44e8e3b27bbb11/docs/core-design.md), [model preparation](https://github.com/NVIDIA/flare-local-inference/blob/921afd5cd38bd272a6021b310b44e8e3b27bbb11/docs/model-preparation.md).

Checkpoint byte counts were summed from Hugging Face `?blobs=true` file metadata on the research date. Runtime allocations must be measured separately.

The upstream artifact revisions and sizes do not establish the identity of every weight file retained on VM131. The project inventory hashes only local `config.json`; verify the local weight/draft-head manifest during source recovery and baseline preparation. Use `docs/architecture.md` for the agreed implementation order: read-only source recovery and CPU-only Rust/Bend contract prototypes may proceed before an exclusive GPU window.

## Exact architecture and recipe compatibility

The checkpoint declares `Qwen4ExpForConditionalGeneration` / `qwen4_exp`, not Qwen3-Next. It has 48 layers in a 3×Gated DeltaNet + 1×Qwen Sparse Attention layout, 512 routed experts with 10 active plus a shared expert, four-stream gated residuals, a vision tower, one MTP layer, and a PLE n-gram table. Qwen reports 125B language parameters with 6B active, plus 51B n-gram parameters and 4B MTP parameters. Active experts reduce compute, not total weight storage.

Current vLLM registers `Qwen4ExpForConditionalGeneration`, `Qwen4ExpForCausalLM`, and `Qwen4ExpMTP` to `vllm.models.qwen4_exp`. Do not use a Qwen3-Next implementation or assume its kernel/quantization behavior transfers.

The official recipe's H100/H200 FP8 commands use TP/TEP8 and Triton MoE; plain TP8 is incompatible with the checkpoint's 128-wide quantization blocks. GB300 uses TEP4. Those are not sensible instructions for two SM80 cards. The NVFP4 card documents TP8 on B200/B300, commit `d4d703caf908786416585ceb1f369e2e0363358b` for non-MTP serving, and the MTP fix in [PR #55513](https://github.com/vllm-project/vllm/pull/55513), merged as `60ad959b6f1a5c8f602edbd608c8decbc0788c50`.

## Concrete SM80 gates

| Area | Source-backed behavior | SM80 decision |
|---|---|---|
| Activation dtype | QSA requires BF16 activations; SM80 vLLM supports BF16. | Keep `--dtype bfloat16`; FP16 is not an alternative. |
| NVFP4 routed experts | NVIDIA validates this checkpoint only on B200/B300. vLLM's mixed-precision config says NVFP4 experts can run through Marlin W4A16 on SM75+, with no native FP8/FP4 tensor-core requirement. | Potentially runnable, but validate actual Marlin selection and output. Never choose a path that materializes BF16 copies of all experts. |
| GDN prefill | FlashInfer GDN prefill is enabled for SM90/SM10x/SM12x, not SM80; the fallback is Triton/FLA. | Require and log Triton/FLA prefill. Do not force FlashInfer or CuTeDSL. |
| GDN decode | The fused CUDA path accepts SM80+, BF16 convolution state, and BF16 or FP32 recurrent state if the custom op is built. | Verify `torch.ops._C.fused_gdn_decode_post_conv_mtp`; otherwise use the Triton fallback. |
| Main QSA KV, BF16 | BF16 K/V is supported by the Triton QSA path. | Safest initial cache configuration. |
| Main QSA KV, FP8 E4M3 | v0.32.0 views the cache as native FP8, which Triton does not lower before SM89. Main `98fc6da9` instead keeps raw `uint8` below SM89 and software-decodes in-kernel, with an SM80 tuning case. | Only test FP8 main KV on the newer/backported path, not stock v0.32.0. This is not native FP8 compute. |
| QSA indexer KV, FP8 | The indexer allocates `torch.float8_e4m3fn` and performs FP8×FP8 Triton dots; no pre-SM89 byte fallback is present in the audited source. Its default is BF16. | **Keep `--attention-config.indexer_kv_dtype bf16` / default. Do not copy the official FP8-indexer flag on SM80.** |
| PLE host lookup | `EngramConfig.cpu_offload` defaults to true for this model (`--engram-config '{"cpu_offload":true}'`). Pinned-host lookup copies raw bytes, explicitly covering FP8 dtypes Triton cannot lower before SM89. It requires UVA and pinned CPU memory. | FP8 PLE offload is architecturally usable on SM80; prove UVA, cgroup/pin limits, and actual row correctness. |
| PP + PLE/MTP | [v0.32.0 rejects PP>1](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/models/qwen4_exp/nvidia/model_state.py#L35-L41) and its MTP draft branches on global first-rank status. Main `98fc6da9` removes the guard and branches on `intermediate_tensors is None`; the online recipe still warns against PP. | Retain the custom PP2 baseline. Treat main PP2 as a separate validation candidate, not established support. Keep every PLE layer on PP rank 0. |
| Gated-residual / skinny GEMM | Fused HC down+SiLU is gated to SM90+; low-latency plans exist for SM90/100/103/121, not SM80. | Expect generic fallback kernels. This is a later profiling target, not a correctness blocker by itself. |
| Long context | Native limit is 262,144; 1M requires YaRN. The official recipe says startup and bounded evaluation were validated, **not a single 262K request**. | Make 262K an explicit acceptance test. Do not advertise 1M before separate memory and quality qualification. |

PLE/Engram offload is storage for the model's n-gram embedding table, not n-gram speculative decoding; the retained recipe's speculative method is MTP.

A community issue reports PP4 on 4×SM80 after the same two PP/MTP changes and includes measured serving results ([vLLM #54709](https://github.com/vllm-project/vllm/issues/54709)). This is useful evidence, not official SM80 validation or this project's baseline.

## Memory constraints

### Checkpoint placement

The PLE geometry is 16 n-gram heads × about 20M rows/head × 160 values/row, or about 51.2B values. That is approximately **95.37 GiB in BF16** and **47.68 GiB in FP8**, before small padding/scales.

| Checkpoint | Safetensors bytes | PLE format | Checkpoint minus estimated PLE | 2×64 GiB consequence |
|---|---:|---:|---:|---|
| `Qwen/Qwen3.8-Flash-Next` | 335.28 GiB | BF16, 95.37 GiB | 239.91 GiB | Not viable without major additional offload. |
| `Qwen/Qwen3.8-Flash-Next-FP8` | 172.78 GiB | FP8, 47.68 GiB | 125.10 GiB | Leaves only ~2.9 GiB aggregate before KV/state/workspace; not a useful baseline. |
| `Intel/Qwen3.8-Flash-Next-W4A16-AutoRound` | 168.75 GiB | BF16, 95.37 GiB | 73.38 GiB | GPU split is plausible, but the BF16 host table leaves unsafe headroom on ~104 GiB RAM. |
| `nvidia/Qwen3.8-Flash-Next-NVFP4` | 123.57 GiB | FP8, 47.68 GiB | **75.88 GiB** | Best inspected fit: PP2 plus host PLE is plausible. |

The subtraction is a lower-bound capacity model, not a runtime allocation report. It excludes weight-repacking differences, CUDA graphs, activations, cache pools, indexer workspaces, host loaders, and allocator fragmentation. PLE offload is mandatory for the NVFP4 baseline: keeping the entire 123.57 GiB checkpoint on the two GPUs would leave only ~4.4 GiB aggregate.

### Context and recurrent state

These are aggregate model costs, not per-rank reservations; PP/TP placement and page padding change each rank's allocation.

- Twelve target QSA layers use 24,576 B/token with BF16 main K/V or 12,288 B/token with FP8 main K/V. Their compressed indexer keys add 768 B/token in BF16 or 384 B/token in FP8. One MTP QSA layer adds one-twelfth of the corresponding total.
- At 262,144 tokens, target-only BF16 main KV + BF16 indexer is **6.1875 GiB**; with MTP it is **6.7031 GiB**. FP8 main KV + BF16 indexer is **3.1875 GiB** target-only and **3.4531 GiB** with MTP.
- With default FP32 GDN recurrent state, BF16 convolution state, and MTP4, the 36 GDN layers plus PLE short-convolution state are approximately **113.18 MiB per active sequence**, or **1.77 GiB at 16 sequences**. This excludes prefix snapshots, allocator padding, graphs, and other workspace.
- The sparse-indexer prefill logits budget defaults to **512 MiB**, plus a 1 MiB top-k workspace. Current main profiles that reservation during its dummy run; it still needs real long-prefill testing.
- `max_model_len=262144` and `max_num_seqs=16` do **not** promise 16 simultaneous 262K conversations. Admission is bounded by the measured cache pool and complete recurrent state.

For the NVFP4 card, host PLE needs about 47.68 GiB plus pinned/runtime headroom. The recorded ~104 GiB RAM machine can plausibly hold it, unlike the 95.37 GiB BF16-table alternative, but current free RAM and the actual pinned-allocation limit must be checked.

## Practical baseline plan

1. **Preserve and measure the retained recipe first.** Follow `docs/execution.md`: obtain an exclusive window and a restoration procedure; do not interrupt the changing workload automatically. Use the image and invocation in `profiles/vm131-observed.json`: local NVFP4, PP2, native 262K, 16 sequences, 2,048 batched tokens, lazy loading, aligned Mamba cache, CUDA graphs, and MTP4. Do not add FP8 KV/indexer flags or upgrade vLLM for this run.
2. **Pass preflight before loading weights.** Verify both 64 GiB devices, host free/pinnable RAM and `/dev/shm`, UVA, checkpoint/config hashes, local draft head, and that rank 0 owns the sole PLE layer. Fail on insufficient memory rather than changing VM RAM or drivers.
3. **Capture the actual baseline.** Record image ID, allowlisted execution settings (never credential values), loaded revision, PP partition, backend choices (Marlin, Triton/FLA GDN, CUDA GDN decode), PLE location/pinning, per-rank weight/cache/workspace allocations, and host RAM. Verify health/model identity, a correct short answer, streaming, and then one warmup plus three identical 256-token measurements. Save raw results and restore the prior service.
4. **Recover exact source, not an imagined upstream tree.** Extract the retained container's vLLM tree without starting it; diff against `a5a30471`. Inventory PP2, PLE host, SM80 FP8, MTP, Mamba block-alignment, and NVFP4 patches with provenance. Compare those patches to main `98fc6da9`, which already contains some analogous changes. Build a separate candidate while preserving the baseline image.
5. **Qualify a main-based fallback only after the retained baseline exists.** Start PP2 with the same NVFP4 artifact and host PLE, BF16 main/indexer KV, MTP0, short context, one sequence, and eager execution. Add MTP, graphs, and finally native 262K in separate steps. If PP/PLE or NVFP4 output differs, use the recovered patches rather than silently substituting a different checkpoint or official TP8 recipe.

## Optimization milestones

Each stage requires the previous stage's raw baseline, correctness checks, and a rollback. Measure prefill, decode, TTFT, MTP acceptance, memory, cold/warm prefixes, and cancellation; use the same prompts and sampling for paired comparisons.

1. **Reproducible source + memory manifest.** Prove output equivalence against the retained image on short greedy cases. Produce actual per-rank and host allocation receipts before changing a kernel.
2. **Complete-state correctness.** Test prefix reuse, branching, append, cancellation, MTP rejection/rollback, and long-context retrieval. Cover QSA raw/compressed keys, GDN recurrent/convolution state, PLE n-gram history, positions, and draft state together. Run a real 262K request; a short smoke test is insufficient.
3. **Main-QSA FP8 only.** Use the newer/backported `uint8` software-decode path while leaving the indexer BF16. Check numerical/output parity, needle retrieval, MTP acceptance, and speed. The expected saving is main-KV bytes, not a claim of faster FP8 tensor-core execution.
4. **PLE transfer/prefetch.** Measure lookup row bytes, cache hit rate, side-stream wait time, and effective PCIe traffic on the asymmetric Gen2 links. Optimize row caching/prefetch or staging only if measured hot. Do not duplicate the 47.68 GiB table per GPU or assume generic managed-memory behavior. Disk/mmap staging remains a separate, slower-path qualification if pinned RAM is unavailable.
5. **One measured GPU bottleneck at a time.** Candidates are NVFP4 Marlin grouped-MoE decode, SM80 QSA tile/dequant tuning, GDN decode, generic HC/skinny GEMM fallback, and graph bucket coverage. Keep Triton/FLA prefill and the verified GDN backend; do not port Flare/b12x merely for its architecture.
6. **Memory/quality tradeoffs after correctness.** Consider `--mamba-ssm-cache-dtype bfloat16` to reduce recurrent storage, sweep MTP depth and graph shapes, and tune concurrency. Require quality checks because the default recurrent state is FP32. Keep YaRN/1M as an independent experiment.
7. **Only then grow the hobby engine boundary.** Prepare an immutable checkpoint/capacity manifest; retain long-lived CUDA workers and captured graphs; make KV + QSA + recurrent + PLE + speculative rollback one explicit request-state contract; add bounded admission and cancellation. Reuse vLLM model/kernels initially. Flare's own warning against a wholesale rewrite applies directly here.

## Explicitly unverified / stop conditions

- No actual Qwen startup, kernel test, correctness evaluation, or throughput measurement was performed in this research.
- The retained custom source tree and whether its PP2/NVFP4/MTP4 output is correct are not yet reconstructed.
- Current main PP2 + NVFP4 on SM80 is code-plausible but not validated; v0.32.0's PP rejection and pre-SM89 QSA limitation must not be erased by the registry entry.
- SM80 Marlin execution of this exact mixed NVFP4 checkpoint, its quality relative to B200/B300, and absence of accidental BF16 expert materialization need runtime proof.
- FP8 main-QSA on SM80 is newer than v0.32.0 and unbenchmarked here. FP8 indexer on SM80 lacks a fallback and is not a milestone-1 option.
- Native 262K end-to-end behavior, long-prefill workspace, 16-request concurrency, 1M/YaRN quality, and disk-backed PLE performance are all unmeasured.
- Do not proceed to a new engine if the 75.88 GiB non-PLE checkpoint cannot be placed without OOM, the 47.68 GiB host table cannot be pinned/staged safely, or baseline outputs cannot be reproduced.
