use std::error::Error;
use std::path::PathBuf;

use serde_json::{Value, json};
use sm80_runtime::cuda::Context;
use sm80_runtime::execution_package::ExecutionPackage;
use sm80_runtime::executor::capture::{
    run_capture_comparison_with_bench, run_capture_graph_parity, run_capture_hc_parity,
};
use sm80_runtime::executor::e1::{
    BenchmarkReport, PhaseTiming, TimingSummary, run_e1_comparison_with_bench,
};
use sm80_runtime::executor::perf::{
    PERF_INPUT_SEED, PerfInputs, family_benchmarks, layer_family_benchmarks, run_perf_step,
    unaccounted_seconds,
};
use sm80_runtime::executor::replay::{ReplayEnvelope, ReplayOptions, run_capture_replay};
use sm80_runtime::executor::{
    DEFAULT_MAX_DECODE_TOKENS, ExecutorOptions, GdnKernels, GemmBackend, GemmFamily,
    HC_CUDA_DEFAULT_MAX_M, HC_CUDA_MAX_M, HcKernels, Int8ProjectionFamily, Layer0Executor,
    MAX_EXTENDED_TOKENS, MAX_LARGE_STEP_TOKENS, MAX_STEP_TOKENS, MAX_TOKENS, MOE_TUNE_M,
    MarlinDenseTiles, MoeAlign, MoeBackend, MoeTuningRouting, QsaDecodeCudaSplits, QwenHcCudaMode,
    QwenMoeBlockSize, SkinnyBf16Mode, SmallGemm, StepTiming, W8A16_TUNE_M, W8a16Backend,
    compare::verdict, open_host_tensors, pp_layer_ranges, validate_marlin_dense_decode_config,
};

enum Mode {
    E1 {
        input: PathBuf,
        expected: PathBuf,
    },
    Capture {
        directory: PathBuf,
        step: String,
    },
    /// `envelope` None: `--replay none`, statistics only (every gate fails).
    Replay {
        directory: PathBuf,
        envelope: Option<PathBuf>,
    },
    Tune {
        output: PathBuf,
    },
    TuneMoe {
        output: PathBuf,
        directory: PathBuf,
        step: String,
    },
    /// Synthetic timing-only steps (docs/perf-step.md): no reference compare.
    PerfStep {
        tokens: usize,
        requests: usize,
        inputs: PerfInputs,
        warmup: usize,
    },
}

struct Arguments {
    package: PathBuf,
    kernels: PathBuf,
    mode: Mode,
    device: i32,
    bench: usize,
    timing_json: Option<PathBuf>,
    compare_eager: bool,
    compare_hc_legacy: bool,
    options: ExecutorOptions,
}

fn arguments() -> Result<Option<Arguments>, String> {
    parse_arguments(std::env::args().skip(1))
}

fn parse_arguments(mut args: impl Iterator<Item = String>) -> Result<Option<Arguments>, String> {
    let mut package = None;
    let mut kernels = None;
    let mut input = None;
    let mut expected = None;
    let mut capture = None;
    let mut step = None;
    let mut replay = None;
    let mut device = 0;
    let mut bench = 0;
    let mut timing_json = None;
    let mut gemm = "triton".to_owned();
    let mut cublaslt = None;
    let mut tune = None;
    let mut tune_moe = None;
    let mut compare_eager = false;
    let mut compare_hc_legacy = false;
    let mut perf_step = false;
    let mut perf_inputs = PerfInputs::Zero;
    let mut perf_tokens = 5usize;
    let mut perf_requests = 1usize;
    let mut perf_warmup = 3usize;
    let mut pp_split = None;
    let mut qwen_hc_cuda_max_m_set = false;
    let mut options = ExecutorOptions::default();
    while let Some(argument) = args.next() {
        if argument == "--help" {
            println!(
                "usage:\n  layer0-run --package FILE.qep --kernels DIR --perf-step [--perf-inputs zero|random] [--perf-tokens 1..4096] [--max-step-tokens 80..4096] [--perf-requests 1..16] [--perf-warmup N] [--bench N] [--timing-json FILE] [--device N] [RANGE] [GEMM]\n    synthetic generation steps with per-family GPU breakdown (docs/perf-step.md); eager forces --kernel-timing, --cuda-graph times whole-step replay without per-kernel events;\n    --perf-tokens above 5 runs a single-request generation prefill chunk (the --prefill-chunk step), not a decode step; --cuda-graph accepts only 1..=5 because prefill is always eager;\n    --max-step-tokens N (80..=4096, default 80) opt-in scales prefill/flat-row scratch for chunks > 80 with zero extra VRAM at default;\n    --perf-requests N steps N requests of --perf-tokens (<= 5) rows each together (a batched decode/verify step)\n  layer0-run --package FILE.qep --kernels DIR --input INPUT.npz --expected EXPECTED.npz [--device N] [--bench N] [--timing-json FILE] [--kernel-timing] [--cuda-graph] [RANGE] [GEMM]\n  layer0-run --package FILE.qep --kernels DIR --capture DIR --step decode_000003 [--device N] [--bench N] [--timing-json FILE] [--kernel-timing] [--cuda-graph] [--compare-eager] [--compare-hc-legacy] [--dump-worst DIR] [RANGE] [GEMM]\n  layer0-run --package FILE.qep --kernels DIR --capture DIR --replay ENVELOPE.json|none [--device N] [--bench N] [--timing-json FILE] [--kernel-timing] [--cuda-graph] [--dump-worst DIR] [RANGE] [GEMM]\n    replays the whole capture from position 0 (chained and isolated, every layer) against tools/compare_range.py's envelope\n  layer0-run --package FILE.qep --kernels DIR --tune OUT.json [--device N] [--bench REPS] [RANGE]\n  layer0-run --package FILE.qep --kernels DIR --tune-moe OUT.json --capture DIR [--step decode_000003] [--device N] [--bench REPS] [RANGE]\n  --kernel-timing adds a CUDA event pair around every kernel for per-kernel GPU times (inflates host enqueue).\n  --cuda-graph captures each fixed-shape step bucket into a CUDA graph on first use and replays it with one cuGraphLaunch in perf-step, E1, capture-step and replay modes (default off; cannot combine with --kernel-timing).\n  --fast-draft-sampling enables split-V CUDA top-64, pipelined async D2H, and graphed uneven MTP drafter steps (--topk-cuda-kernels DIR defaults to DIR/../topk_cuda; default off).\n  --mtp-fc-w8a16 quantizes MTP input fusion weights (fc_embedding/fc_hidden) to Marlin dense W8A16 and drops BF16 copies (requires --w8a16-backend marlin; default off).\n  --mtp-fc-overlap overlaps Layer 48 mtp.fc_embedding/fc_hidden on moe_aux stream with dedicated secondary Marlin locks/c_tmp (~385 KiB on drafter; Wave D8; requires --mtp-fc-w8a16 and --moe-zero-copy-overlap; default off).\n  --mtp-single-graph enables single-graph chained MTP drafting with on-device link/sampling (requires --cuda-graph and --fast-draft-sampling; default off).\n  --mtp-reuse-qsa-selection reuses absorb's final-row QSA top-512 block selection across Layer 48 chained MTP steps when visible blocks > 512 (Wave D3; requires --mtp-single-graph; 0 B extra VRAM; default off).\n  --final-head runs the final HC mixer + lm_head + device argmax after the last layer (rank-1 packages with head tensors; docs/rank1.md).\n  --compare-eager (capture-step mode only) runs the step on eager and graph executors in lockstep and requires bit-identical outputs incl. at least two replayed steps.\n  --compare-hc-legacy (capture-step mode only) runs legacy and fused-exact AOT executors on identical inputs and requires bit-identical outputs.\n  --dump-worst DIR (capture-step and replay modes) writes DIR/worst.json: the largest-error elements per output (--dump-worst-top N, default 16) plus per-token router evidence for expert-set mismatches and over-limit MoE outputs; summarize with tools/explain_replay_dump.py.\nRANGE: [--layers 0..4|0..=3|0-3|N | --pp-split S] [--checkpoint-dir DIR] [--qsa-kernels DIR] [--max-context N]\n  --layers runs a contiguous subset of the package's layers (default: all of them);\n  --pp-split S selects layers 0..S-1, or S..47 with --final-head (2..=47; cannot combine with --layers);\n  --checkpoint-dir holds the checkpoint's PLE shards and by-reference weights; --ple-dir is an alias;\n  --qsa-kernels is a `build_kernels.py --set qsa` directory, required when a run includes a QSA layer;\n  --qsa-decode-fast enables direct-page packed-5 QSA decode scoring, direct-page split-K attention, and 4096-block score bucketing (opt-in; requires a `--decode-fast` QSA pack);\n  --qsa-prep-overlap overlaps decode qsa_qk_norm_rope_cache and qsa_index_prep on the secondary stream (Wave Q23b; 0 B extra VRAM; default off);\n  --qsa-prep-overlap-prefill overlaps prefill qsa_qk_norm_rope_cache and qsa_index_prep (WRITE_RING=False prefill spec) on the secondary stream (Wave P3; 0 B extra VRAM; default off);\n  --qsa-prefill-fast enables raw SM80 CUDA Tensor-Core QSA prefill attention with wave-balanced split-K (opt-in; --qsa-prefill-cuda-kernels defaults to DIR/../qsa_prefill_cuda);\n  --qsa-prefill-attn-tc enables Wave V5A 100% lossless multi-query SM80 Tensor-Core QSA prefill attention (QM=4, 6 warps, adaptive 4-way union KV sharing; 0 B extra VRAM; default off);\n  --qsa-decode-cuda enables raw SM80 CUDA Tensor-Core QSA decode attention at max_position >= 4096 reusing the qsa_prefill_cuda cubin with static graph-safe split-K (opt-in; --qsa-decode-cuda-splits auto|1|2|4|8|16|32, default auto; --qsa-prefill-cuda-kernels defaults to DIR/../qsa_prefill_cuda);\n  --qsa-decode-splits-v2 enables balanced deep-context QSA decode split-K (M=1 -> 32, 2<=M<=8 -> 16; Wave D3; requires --qsa-decode-cuda; 0 B extra VRAM; default off);\n  --qsa-coarse-graph-buckets enables 2-tier coarse QSA decode graph buckets (<=20480 blocks single-CTA select, >20480 max_context/4 split select; Wave D3; 0 B extra VRAM; default off);\n  --qsa-scores-cuda enables raw SM80 CUDA BF16 Tensor-Core tiled QSA prefill index scoring with zero extra VRAM (opt-in; --qsa-scores-cuda-kernels defaults to DIR/../qsa_scores_cuda);\n --qsa-prep-fused-cuda        Fuse linear QSA Q/K, index and ring preparation (default off).\n --qsa-visible-tile-loop      Reuse Q in wave-limited CUDA score tiles (requires --qsa-scores-cuda; default off).\n --qsa-scores-fused-hist      Accumulate split-select bins while scoring linear decode (requires --qsa-scores-cuda-decode and --qsa-cuda-select-split; default off).\n  --qsa-scores-prefill-m32 enables prefill BLOCK_M=32 QSA index scoring (qsa_index_scores_m32_cuda for tokens>=32; Wave P3; requires --qsa-scores-cuda; 0 B extra VRAM; default off);\n  --max-context is the per-request QSA cache capacity in positions (multiple of 64, default 4096).\nHC: [--hc-kernels legacy|fused-elementwise|fused-exact] [--qwen-hc-cuda off|bf16|w8a16] [--qwen-hc-cuda-kernels DIR] [--qwen-hc-cuda-max-m 1..=64] [--qwen-hc-up-repacked] [--qwen-hc-cuda-v5] [--qwen-skip-prefill-final-hc] selects the HC elementwise sequence (default legacy; projections unchanged; fused-exact fuses exact combine+RMS and covers prefill chunks to M=80; fused-elementwise stays at M<=5; --qwen-hc-cuda replaces fused-exact HC with SM80 CUDA kernels for M<=max_m (default 16; 17..=64 uses Wave P3 v6 m64 kernels and requires w8a16 + --qwen-hc-cuda-v5) and hc_combine_norm_cuda for all M, defaulting to DIR/../hc_cuda; --qwen-hc-up-repacked enables Wave Q26-up load-time MMA repack for W8A16 hc_up with 0 B extra steady-state VRAM; --qwen-hc-cuda-v5 enables Wave D6 stream-fused combine_norm+hc_down + repacked W_down_q + vectorized hc_up_v2; --qwen-skip-prefill-final-hc skips wasted FinalHC mixer on non-final prefill chunks and slices FinalHC to last rows on final prefill chunks, requiring --qwen-prefill-last-logits).\nGDN: [--gdn-kernels legacy|fused-exact|fused-batch|chunk-prefill|cuda-warp|cuda-hybrid|cuda-chunk] [--gdn-decode-fast] [--gdn-fused-norm] [--gdn-cuda-kernels DIR] [--gdn-chunk-cuda-kernels DIR] selects exact fusion (fused-batch uses smaller recurrent value tiles) for decode, chunked WY recurrence for prefill chunks above 5, raw-CUDA warp-private-row recurrence for both, cuda-hybrid (Triton WY prefill + CUDA warp decode), or cuda-chunk (SM80 CUDA BF16 Tensor-Core Chunk-64 WY prefill >=64 + CUDA warp tail/decode) (default legacy; --gdn-decode-fast fuses split_ba + conv_prepare into gdn_conv_prepare_ba_cuda on decode and replaces Triton gdn_gated_rms_norm with gdn_gated_rms_norm_cuda, requiring cuda-warp|cuda-hybrid|cuda-chunk, 0 B extra VRAM; --gdn-fused-norm fuses GDN decode gated RMSNorm into gdn_recurrent_warp_k8_fused_norm; --gdn-cuda-kernels defaults to DIR/../gdn_cuda, --gdn-chunk-cuda-kernels defaults to DIR/../gdn_chunk_cuda).\nGEMM: [--gemm triton|cublas] [--cublaslt LIBRARY] [--cublaslt-autotune-startup] [--cublaslt-tuning TABLE.json] [--save-cublaslt-tuning TABLE.json] [--gemm-triton-ops LIST] [--small-gemm cublas|fused|triton] [--w8a16-tuning TABLE.json] [--moe-tuning TABLE.json] [--moe-backend triton|marlin|marlin-hybrid] [--moe-align legacy|warp] [--marlin-kernels DIR] [--marlin-moe-fast] [--marlin-moe-fast-kernels DIR] [--marlin-moe-fast-config NAME] [--w8a16-backend triton|marlin] [--marlin-dense-kernels DIR] [--marlin-dense-tiles narrow|wide] [--marlin-dense-fast-decode] [--marlin-dense-decode-config auto|NAME] [--marlin-dense-sk4-decode] [--marlin-dense-dequant-cublas] [--prefill-dequant-cache-mib N] [--marlin-dense-batch-decode] [--shared-int8] [--fast-pipeline-stage] [--fast-ple-stage] [--moe-zero-copy-overlap] [--router-cuda-kernels DIR]\n  --moe-backend selects routed experts (default triton; marlin-hybrid keeps both layouts: Marlin for M>=2, Triton for M==1); --marlin-kernels defaults to DIR/../marlin_moe.\n  --marlin-moe-fast enables the Unit P11 SM80 Marlin NVFP4 MoE fast kernel set (contiguous expert-grouped part1, par_id skip, 3-stage/N=256 tiles; zero extra VRAM; default off); --marlin-moe-fast-kernels defaults to DIR/../marlin_moe_fast; --marlin-moe-fast-config selects auto or an explicit fast kernel symbol.\n  --w8a16-backend marlin runs the int8 qkvz projection (and W8A16 draft head) on dense Marlin in <=16-row calls (larger M splits; default triton); --marlin-dense-kernels defaults to DIR/../marlin_dense.\n  --marlin-dense-tiles wide serves Marlin calls above 16 rows on 32/48/64-row tiles (upstream marlin_mm split: M=40 one call, M=80 64+16; default narrow, docs/prefill-throughput.md §3).\n  --marlin-dense-fast-decode enables Wave Q18 multi-CTA high-occupancy SM80 M<=8 dense Marlin decode tiles with exact shared memory (requires --w8a16-backend marlin; default off); --marlin-dense-decode-config selects auto or an explicit m8 kernel symbol.\n  --marlin-dense-sk4-decode enables Wave D8 coalesced N=64 parallel self-cleaning Split-K=4 3-stage SM80 m8 decode tile (160 CTAs for N=2560; requires --w8a16-backend marlin; 0 B extra VRAM; default off).\n  --marlin-dense-dequant-cublas enables Wave P1a prefill (M>=512) lossless .marlin->BF16 dequantization + cuBLASLt BF16 GEMM (+80 MiB reusable scratch; large replaced W4A16 target heads use N panels; requires --w8a16-backend marlin --gemm cublas; default off).\n  --prefill-dequant-cache-mib N retains up to N MiB of pre-expanded P1a projections per device (requires --marlin-dense-dequant-cublas; default 0).\n  --int4-projections LIST enables lossy group-128 target W4A16 for gdn_out,qsa,lm_head (default empty; requires --w8a16-backend marlin). --int4-projections-replace releases their BF16 originals (requires wide tiles; default off).\n  --prefill-w8a8-int8-tc enables Wave V4A opt-in LOSSY prefill (M>=512) SM80 W8A8 INT8 Tensor Core GEMMs (M_tile=512; decode remains 100% lossless; ~75 MiB/GPU reusable scratch when on, 0 B when off; requires --w8a16-backend marlin --gemm cublas; default off).\n  --marlin-dense-batch-decode enables Wave P1b M=9..64 multi-CTA occupancy + Split-K=4 3-stage SM80 batch-decode tiles with exact shared memory (leaves M<=8 and M>64 untouched; requires --w8a16-backend marlin; 0 B extra VRAM; default off).\n  --shared-int8 runs the shared expert through load-time int8 W8A16 GEMV copies at M<=5 (opt-in; changes numerics; docs/kernels-moe.md).\n  --fast-pipeline-stage enables fused PLE gather+dequant, zero-waste staging/H2D elision, overlapped host staging, parallel rank-0 commit, and persistent device-1 worker (opt-in; bit-exact).\n  --fast-ple-stage enables the Unit P26 parallel PLE+embedding host staging pool, x86_64 L1 software prefetching, and skips per-row madvise(MADV_WILLNEED) syscalls (opt-in; bit-exact; default off).\n  --moe-zero-copy-overlap eliminates strided D2D split copies, uses the 1-warp CUDA router when router_cuda is loaded, and overlaps the shared expert on a secondary CUDA stream (opt-in); --router-cuda-kernels defaults to DIR/../router_cuda when present.\n\
  --qwen-fused-router-align fuses decode router_top10_cuda + marlin_moe_align8 into router_top10_align8_fused_e512_k10 at M<=16 (requires --moe-zero-copy-overlap and --moe-backend marlin; default off).\n  --qwen-router-align-v2 enables Wave D9 (Q49) fused no-512-exp/div router_top10_align8_m8_v2_e512_k10 + vectorized uint4 moe_reduce_shared_gate_strided_bf16_v2 at 1<=M<=8 (requires --moe-zero-copy-overlap and --moe-backend marlin; 0 B extra VRAM; default off).\n  --qwen-moe-reduce-v2-all-m lifts the M<=8 cap on moe_reduce_shared_gate_strided_bf16_v2 to all M=1..4096 (Wave P3; requires --moe-zero-copy-overlap; 0 B extra VRAM; default off).\n  --qwen-moe-fused-swiglu fuses uncapped SiLU-and-mul into Marlin NVFP4 W13 epilogue via load-time interleaved repack and reclaims gate_up VRAM (requires --moe-backend marlin and --marlin-moe-fast with auto tile selection; default off).\n  --qwen-moe-m8-grid4 launches M8 Marlin NVFP4 W13 decode (K>=2560) at 4 CTAs/SM while keeping W2 at 3 CTAs/SM (Wave Q23a; requires --marlin-moe-fast; 0 B extra VRAM; default off).\n  --qwen-moe-m8-dp uses persistent zero-lock DP M8 Marlin NVFP4 tiles at M<=8 (t32_n64 at M=1, t64_n128 at 2<=M<=8; Wave D1/Q41; requires --marlin-moe-fast; 0 B extra VRAM; default off).\n  --qwen-moe-w2-dp uses persistent zero-lock DP t32_n64 M8 Marlin NVFP4 tiles ONLY on W2 (K<=640, pairs<=80) and M==1 Layer 48 (pairs<=10), keeping target M=2..8 W13 on n256_t128_s3 (Wave D10a/Q50; requires --marlin-moe-fast; 0 B extra VRAM; default off).\n  --qwen-moe-w2-dp-batch lifts the --qwen-moe-w2-dp pairs cap from 80 to 640 (M<=64 W2 zero-lock DP; Wave P3; requires --qwen-moe-w2-dp; 0 B extra VRAM; default off).\n  --qwen-fast-moe-align-decode allows marlin_moe_align8_fast_e512_k10 for 9<=M<=80 decode/batched steps (Wave P3; requires Marlin MoE; 0 B extra VRAM; default off).\n  --fast-argmax-cuda uses multi-CTA Split-V CUDA argmax (lm_argmax_split_cuda/lm_argmax_merge_cuda) and fused mtp_chain_step_link_v4_cuda hidden norm (Wave D10b/Q50; requires --fast-draft-sampling; 0 B extra VRAM; default off).\n  --fast-presence-topk20 enables Wave D12 GPU presence-penalty bitmask in lm_topk20_penalized_split_cuda/lm_topk20_penalized_merge_cuda for solo Rank-1 top_k<=20 presence-only sampling (requires --fast-draft-sampling; ~31 KiB VRAM when active; default off).\n  --gdn-fused-norm fuses GDN decode gated RMSNorm into gdn_recurrent_warp_k8_fused_norm (Wave D10c/Q50; requires --gdn-decode-fast; default off).\n  --gdn-prefill-conv-fused fuses prefill GDN conv1d+SiLU+final_state+q/k/v+ba into gdn_conv_prepare_ba_prefill_cuda (Wave P5a; requires --gdn-kernels cuda-chunk; 0 B extra VRAM; default off).\n  --gdn-prefill-norm-cuda dispatches gdn_gated_rms_norm_cuda on prefill steps (Wave P5c; requires --gdn-kernels cuda-warp|cuda-hybrid|cuda-chunk; 0 B extra VRAM; default off).\n  --qwen-hc-gated-mix-cuda uses vectorized uint4 hc_gated_mix_chunks_cuda on prefill M>qwen_hc_cuda_max_m (Wave P5b; requires --qwen-hc-cuda bf16|w8a16; 0 B extra VRAM; default off).\n  --qwen-fused-mlp-tc uses zero-global-split-K SM80 Tensor-Core BF16 GEMM (bf16_gemm_tc_m8) for fused_mlp ([1800, 2560] at M=1..8; Wave D7/Q47; requires --small-gemm fused and --gemm cublas; --small-gemm-cuda-kernels DIR defaults to DIR/../small_gemm_cuda; 0 B extra VRAM; default off).\n  --qwen-fused-shared-down fuses silu_and_mul+shared_down into bf16_silu_mul_gemm_tc_m8_n8_cuda at M=1..8 [2560, 640] (Wave V2A; requires --gemm cublas; 0 B extra VRAM; default off).\n  --small-gemm-prepack-b prepacks small_gemm_cuda BF16 weights into dedicated pre-accounted VRAM (Wave V2A; requires --qwen-fused-mlp-tc or --qwen-fused-shared-down; default off).\n  --qwen-hc-down-n24-sk5 uses N_TILE=24 SPLIT_K=5 hc_down_w8a16_repacked_n24_sk5_cuda + hc_combine_norm_160_cuda at M<=8 (Wave V2A; requires --qwen-hc-cuda w8a16 --qwen-hc-cuda-v5; 0 B extra VRAM; default off).\n  --qwen-hc-combine-160 uses 160-thread zero-divergence hc_combine_norm_160_cuda (Wave V2A; requires --qwen-hc-cuda bf16|w8a16; 0 B extra VRAM; default off).\n  --gdn-linear-conv-window-commit uses O(1) sliding-window commit for linear GDN decode (Wave V2A; requires --gdn-decode-fast; 0 B extra VRAM; default off).\n  --gemm-triton-ops LIST routes those BF16 GEMM families to Triton under --gemm cublas (comma list of hc,router,shared,qsa,gdn,ple,final or all; default none).\n  --small-gemm cublas|fused|triton selects small decode-size BF16 GEMM routing (default cublas; docs/small-gemm.md).\n  --gemm cublas loads libcublasLt from --cublaslt, else libcublasLt.so.13/.12 via LD_LIBRARY_PATH;\n  --cublaslt is ignored with --gemm triton.\n  --cublaslt-autotune-startup runs Unit P23 startup-only cuBLASLt BF16 GEMM autotuning across fixed model shapes (zero mid-request tuning; requires --gemm cublas; default off).\n  --cublaslt-tuning TABLE.json loads and validates pre-tuned cuBLASLt BF16 GEMM algorithms at startup (requires --gemm cublas).\n  --save-cublaslt-tuning TABLE.json saves tuned cuBLASLt BF16 GEMM algorithms after startup autotuning (requires --cublaslt-autotune-startup).\n  --tune times every W8A16 variant at M in {W8A16_TUNE_M:?} (REPS default 50) and writes the table.\n  --tune-moe times every NVFP4 variant at M in {MOE_TUNE_M:?} (REPS default 50) and writes the table."
            );
            return Ok(None);
        }
        if argument == "--kernel-timing" {
            options.kernel_timing = true;
            continue;
        }
        if argument == "--cuda-graph" {
            options.cuda_graph = true;
            continue;
        }
        if argument == "--compare-eager" {
            compare_eager = true;
            continue;
        }
        if argument == "--compare-hc-legacy" {
            compare_hc_legacy = true;
            continue;
        }
        if argument == "--perf-step" {
            perf_step = true;
            continue;
        }
        if argument == "--final-head" {
            options.final_head = true;
            continue;
        }
        if argument == "--shared-int8" {
            options.shared_int8 = true;
            continue;
        }
        if argument == "--fast-pipeline-stage" {
            options.fast_pipeline_stage = true;
            continue;
        }
        if argument == "--fast-ple-stage" {
            options.fast_ple_stage = true;
            continue;
        }
        if argument == "--moe-zero-copy-overlap" {
            options.moe_zero_copy_overlap = true;
            continue;
        }
        if argument == "--qwen-shared-mlp-overlap" {
            options.qwen_shared_mlp_overlap = true;
            continue;
        }
        if argument == "--marlin-moe-fast" {
            options.marlin_moe_fast = true;
            continue;
        }
        if argument == "--marlin-dense-fast-decode" {
            options.marlin_dense_fast_decode = true;
            continue;
        }
        if argument == "--marlin-dense-n32-decode" {
            options.marlin_dense_n32_decode = true;
            continue;
        }
        if argument == "--marlin-dense-sk4-decode" {
            options.marlin_dense_sk4_decode = true;
            continue;
        }
        if argument == "--marlin-dense-dequant-cublas" {
            options.marlin_dense_dequant_cublas = true;
            continue;
        }
        if argument == "--prefill-w8a8-int8-tc" {
            options.prefill_w8a8_int8_tc = true;
            continue;
        }
        if argument == "--marlin-dense-batch-decode" {
            options.marlin_dense_batch_decode = true;
            continue;
        }
        if argument == "--qsa-decode-fast" {
            options.qsa_decode_fast = true;
            continue;
        }
        if argument == "--qsa-prep-overlap" {
            options.qsa_prep_overlap = true;
            continue;
        }
        if argument == "--qsa-prep-overlap-prefill" {
            options.qsa_prep_overlap_prefill = true;
            continue;
        }
        if argument == "--fast-commit" {
            options.fast_commit = true;
            continue;
        }
        if argument == "--qsa-cuda-select" {
            options.qsa_cuda_select = true;
            continue;
        }
        if argument == "--qsa-cuda-select-split" {
            options.qsa_cuda_select_split = true;
            continue;
        }
        if argument == "--qsa-prefill-fast" {
            options.qsa_prefill_fast = true;
            continue;
        }
        if argument == "--qsa-prefill-attn-tc" {
            options.qsa_prefill_attn_tc = true;
            continue;
        }
        if argument == "--qsa-decode-cuda" {
            options.qsa_decode_cuda = true;
            continue;
        }
        if argument == "--qsa-decode-splits-v2" {
            options.qsa_decode_splits_v2 = true;
            continue;
        }
        if argument == "--qsa-coarse-graph-buckets" {
            options.qsa_coarse_graph_buckets = true;
            continue;
        }
        if argument == "--qsa-scores-cuda" {
            options.qsa_scores_cuda = true;
            continue;
        }
        if argument == "--qsa-scores-cuda-decode" {
            options.qsa_scores_cuda_decode = true;
            continue;
        }
        if argument == "--qsa-prep-fused-cuda" {
            options.qsa_prep_fused_cuda = true;
            continue;
        }
        if argument == "--qsa-visible-tile-loop" {
            options.qsa_visible_tile_loop = true;
            continue;
        }
        if argument == "--qsa-scores-fused-hist" {
            options.qsa_scores_fused_hist = true;
            continue;
        }
        if argument == "--qsa-scores-prefill-m32" {
            options.qsa_scores_prefill_m32 = true;
            continue;
        }
        if argument == "--fast-draft-sampling" {
            options.fast_draft_sampling = true;
            continue;
        }
        if argument == "--fast-argmax-cuda" {
            options.fast_argmax_cuda = true;
            continue;
        }
        if argument == "--fast-presence-topk20" {
            options.fast_presence_topk20 = true;
            continue;
        }
        if argument == "--fast-batch-topk" {
            options.fast_batch_topk = true;
            continue;
        }
        if argument == "--mtp-fc-w8a16" {
            options.mtp_fc_w8a16 = true;
            continue;
        }
        if argument == "--mtp-fc-overlap" {
            options.mtp_fc_overlap = true;
            continue;
        }
        if argument == "--mtp-single-graph" {
            options.mtp_single_graph = true;
            continue;
        }
        if argument == "--mtp-batch-fast" {
            options.mtp_batch_fast = true;
            continue;
        }
        if argument == "--mtp-reuse-qsa-selection" {
            options.mtp_reuse_qsa_selection = true;
            continue;
        }
        if argument == "--cublaslt-autotune-startup" {
            options.cublaslt_autotune_startup = true;
            continue;
        }
        if argument == "--qwen-moe-m32-n256" {
            options.qwen_moe_m32_n256 = true;
            continue;
        }
        if argument == "--qwen-moe-fused-swiglu" {
            options.qwen_moe_fused_swiglu = true;
            continue;
        }
        if argument == "--qwen-moe-m8-grid4" {
            options.qwen_moe_m8_grid4 = true;
            continue;
        }
        if argument == "--qwen-moe-m32-grid3" {
            options.qwen_moe_m32_grid3 = true;
            continue;
        }
        if argument == "--mtp-prefill-cache-only" {
            options.mtp_prefill_cache_only = true;
            continue;
        }
        if argument == "--qwen-moe-m8-dp" {
            options.qwen_moe_m8_dp = true;
            continue;
        }
        if argument == "--qwen-moe-w2-dp" {
            options.qwen_moe_w2_dp = true;
            continue;
        }
        if argument == "--qwen-moe-w2-dp-batch" {
            options.qwen_moe_w2_dp_batch = true;
            continue;
        }
        if argument == "--qwen-fast-moe-align" {
            options.qwen_fast_moe_align = true;
            continue;
        }
        if argument == "--qwen-fast-moe-align-decode" {
            options.qwen_fast_moe_align_decode = true;
            continue;
        }
        if argument == "--qwen-fused-router-align" {
            options.qwen_fused_router_align = true;
            continue;
        }
        if argument == "--qwen-fused-mlp-tc" {
            options.qwen_fused_mlp_tc = true;
            continue;
        }
        if argument == "--qwen-fused-shared-down" {
            options.qwen_fused_shared_down = true;
            continue;
        }
        if argument == "--qwen-fused-shared-down-n16" {
            options.qwen_fused_shared_down_n16 = true;
            continue;
        }
        if argument == "--qwen-small-bf16-tc" {
            options.qwen_small_bf16_tc = true;
            continue;
        }
        if argument == "--small-gemm-prepack-b" {
            options.small_gemm_prepack_b = true;
            continue;
        }
        if argument == "--qwen-router-align-v2" {
            options.qwen_router_align_v2 = true;
            continue;
        }
        if argument == "--qwen-router-align-v2-batch" {
            options.qwen_router_align_v2_batch = true;
            continue;
        }
        if argument == "--qwen-moe-reduce-v2-all-m" {
            options.qwen_moe_reduce_v2_all_m = true;
            continue;
        }
        if argument == "--qwen-moe-reduce-v3" {
            options.qwen_moe_reduce_v3 = true;
            continue;
        }
        if argument == "--fast-gpu-embed-ple-upload" {
            options.fast_gpu_embed_ple_upload = true;
            continue;
        }
        if argument == "--ple-prefill-cuda" {
            options.ple_prefill_cuda = true;
            continue;
        }
        if argument == "--mtp-tree-implicit-short-selection" {
            options.mtp_tree_implicit_short_selection = true;
            continue;
        }
        if argument == "--qsa-merge-one-head-cta" {
            options.qsa_merge_one_head_cta = true;
            continue;
        }
        if argument == "--gdn-prefill-chunk-v4" {
            options.gdn_prefill_chunk_v4 = true;
            continue;
        }
        if argument == "--gdn-prefill-chunk-v5" {
            options.gdn_prefill_chunk_v5 = true;
            continue;
        }
        if argument == "--pp-prefill-lossless-pack" {
            options.pp_prefill_lossless_pack = true;
            continue;
        }
        if argument == "--qwen-hc-up-bf16-fused-large-m" {
            options.qwen_hc_up_bf16_fused_large_m = true;
            continue;
        }
        if argument == "--qwen-moe-dp-v2" {
            options.qwen_moe_dp_v2 = true;
            continue;
        }
        if argument == "--qwen-hc-up-repacked" {
            options.qwen_hc_up_repacked = true;
            continue;
        }
        if argument == "--qwen-hc-cuda-v5" {
            options.qwen_hc_cuda_v5 = true;
            continue;
        }
        if argument == "--qwen-hc-down-n24-sk5" {
            options.qwen_hc_down_n24_sk5 = true;
            continue;
        }
        if argument == "--qwen-hc-combine-160" {
            options.qwen_hc_combine_160 = true;
            continue;
        }
        if argument == "--qwen-hc-gated-mix-cuda" {
            options.qwen_hc_gated_mix_cuda = true;
            continue;
        }
        if argument == "--qwen-prefill-last-logits" {
            options.qwen_prefill_last_logits = true;
            continue;
        }
        if argument == "--qwen-skip-prefill-final-hc" {
            options.qwen_skip_prefill_final_hc = true;
            continue;
        }
        if argument == "--qwen-slim-scratch" {
            options.qwen_slim_scratch = true;
            continue;
        }
        if argument == "--int4-projections-replace" {
            options.int4_projections_replace = true;
            continue;
        }
        if argument == "--int8-projections-replace" {
            options.int8_projections_replace = true;
            continue;
        }
        if argument == "--gdn-decode-fast" {
            options.gdn_decode_fast = true;
            continue;
        }
        if argument == "--gdn-fused-norm" {
            options.gdn_fused_norm = true;
            continue;
        }
        if argument == "--gdn-delta-replay" {
            options.gdn_delta_replay = true;
            continue;
        }
        if argument == "--gdn-delta-replay-v2" {
            options.gdn_delta_replay_v2 = true;
            continue;
        }
        if argument == "--gdn-linear-conv-window-commit" {
            options.gdn_linear_conv_window_commit = true;
            continue;
        }
        if argument == "--gdn-prefill-conv-fused" {
            options.gdn_prefill_conv_fused = true;
            continue;
        }
        if argument == "--gdn-prefill-norm-cuda" {
            options.gdn_prefill_norm_cuda = true;
            continue;
        }
        let value = args
            .next()
            .ok_or_else(|| format!("missing value for {argument}"))?;
        match argument.as_str() {
            "--package" => package = Some(PathBuf::from(value)),
            "--kernels" => kernels = Some(PathBuf::from(value)),
            "--input" => input = Some(PathBuf::from(value)),
            "--expected" => expected = Some(PathBuf::from(value)),
            "--capture" => capture = Some(PathBuf::from(value)),
            "--step" => step = Some(value),
            "--replay" => replay = Some((value != "none").then(|| PathBuf::from(value))),
            "--device" => {
                device = value
                    .parse()
                    .map_err(|_| "--device must be an integer".to_owned())?
            }
            "--bench" => {
                bench = value
                    .parse()
                    .map_err(|_| "--bench must be a nonnegative integer".to_owned())?
            }
            "--timing-json" => timing_json = Some(PathBuf::from(value)),
            "--batch-topk-splits" => {
                options.batch_topk_splits_override = Some(
                    value
                        .parse::<u32>()
                        .ok()
                        .filter(|n| (1..=64).contains(n))
                        .ok_or_else(|| "--batch-topk-splits must be in 1..=64".to_owned())?,
                );
            }
            "--gemm" => gemm = value,
            "--hc-kernels" => options.hc_kernels = HcKernels::parse(&value)?,
            "--gdn-kernels" => options.gdn_kernels = GdnKernels::parse(&value)?,
            "--gdn-cuda-kernels" => options.gdn_cuda_kernels = Some(PathBuf::from(value)),
            "--gdn-chunk-cuda-kernels" => {
                options.gdn_chunk_cuda_kernels = Some(PathBuf::from(value))
            }
            "--gemm-triton-ops" => options.gemm_triton_families = GemmFamily::parse_list(&value)?,
            "--small-gemm" => options.small_gemm = SmallGemm::parse(&value)?,
            "--cublaslt" => cublaslt = Some(PathBuf::from(value)),
            "--cublaslt-tuning" => options.cublaslt_tuning = Some(PathBuf::from(value)),
            "--save-cublaslt-tuning" => options.save_cublaslt_tuning = Some(PathBuf::from(value)),
            "--w8a16-tuning" => options.w8a16_tuning = Some(PathBuf::from(value)),
            "--moe-tuning" => options.moe_tuning = Some(PathBuf::from(value)),
            "--moe-backend" => {
                options.moe_backend = match value.as_str() {
                    "triton" => MoeBackend::Triton,
                    "marlin" => MoeBackend::Marlin,
                    "marlin-hybrid" => MoeBackend::MarlinHybrid,
                    _ => {
                        return Err(
                            "--moe-backend must be triton, marlin or marlin-hybrid".to_owned()
                        );
                    }
                }
            }
            "--moe-align" => options.moe_align = MoeAlign::parse(&value)?,
            "--marlin-kernels" => options.marlin_kernels = Some(PathBuf::from(value)),
            "--marlin-moe-fast-kernels" => {
                options.marlin_moe_fast_kernels = Some(PathBuf::from(value))
            }
            "--marlin-moe-fast-config" => options.marlin_moe_fast_config = Some(value),
            "--router-cuda-kernels" => options.router_cuda_kernels = Some(PathBuf::from(value)),
            "--w8a16-backend" => options.w8a16_backend = W8a16Backend::parse(&value)?,
            "--marlin-dense-kernels" => options.marlin_dense_kernels = Some(PathBuf::from(value)),
            "--topk-cuda-kernels" => options.topk_cuda_kernels = Some(PathBuf::from(value)),
            "--marlin-dense-tiles" => options.marlin_dense_tiles = MarlinDenseTiles::parse(&value)?,
            "--marlin-dense-decode-config" => {
                validate_marlin_dense_decode_config(&value)?;
                options.marlin_dense_decode_config = Some(value);
            }
            "--qwen-moe-block-size" => {
                options.qwen_moe_block_size = QwenMoeBlockSize::parse(&value)?
            }
            "--qwen-hc-cuda" => options.qwen_hc_cuda = QwenHcCudaMode::parse(&value)?,
            "--qwen-hc-cuda-kernels" => options.qwen_hc_cuda_kernels = Some(PathBuf::from(value)),
            "--qwen-hc-cuda-max-m" => {
                options.qwen_hc_cuda_max_m = value
                    .parse::<usize>()
                    .ok()
                    .filter(|m| (1..=HC_CUDA_MAX_M as usize).contains(m))
                    .ok_or_else(|| {
                        format!("--qwen-hc-cuda-max-m must be in 1..={HC_CUDA_MAX_M}")
                    })?;
                qwen_hc_cuda_max_m_set = true;
            }
            "--qwen-skinny-bf16" => options.qwen_skinny_bf16 = SkinnyBf16Mode::parse(&value)?,
            "--qwen-skinny-bf16-kernels" => {
                options.qwen_skinny_bf16_kernels = Some(PathBuf::from(value))
            }
            "--small-gemm-cuda-kernels" => {
                options.small_gemm_cuda_kernels = Some(PathBuf::from(value))
            }
            "--int4-projections" => {
                options.int4_projections = Int8ProjectionFamily::parse_int4_list(&value)?
            }
            "--int8-projections" => {
                options.int8_projections = Int8ProjectionFamily::parse_list(&value)?
            }
            "--dump-worst" => options.dump_worst = Some(PathBuf::from(value)),
            "--dump-worst-top" => {
                options.dump_worst_top = value
                    .parse()
                    .map_err(|_| "--dump-worst-top must be a nonnegative integer".to_owned())?
            }
            "--perf-inputs" => perf_inputs = PerfInputs::parse(&value)?,
            "--perf-tokens" => {
                perf_tokens = value
                    .parse::<usize>()
                    .ok()
                    .filter(|count| (1..=MAX_LARGE_STEP_TOKENS).contains(count))
                    .ok_or_else(|| format!("--perf-tokens must be 1..={MAX_LARGE_STEP_TOKENS}"))?
            }
            "--max-step-tokens" => options.max_step_tokens = Some(
                value
                    .parse::<usize>()
                    .ok()
                    .filter(|count| (MAX_STEP_TOKENS..=MAX_LARGE_STEP_TOKENS).contains(count))
                    .ok_or_else(|| {
                        format!(
                            "--max-step-tokens must be {MAX_STEP_TOKENS}..={MAX_LARGE_STEP_TOKENS}"
                        )
                    })?,
            ),
            "--max-decode-tokens" => options.max_decode_tokens = Some(
                value
                    .parse::<usize>()
                    .ok()
                    .filter(|count| {
                        (DEFAULT_MAX_DECODE_TOKENS..=MAX_EXTENDED_TOKENS).contains(count)
                    })
                    .ok_or_else(|| {
                        format!(
                            "--max-decode-tokens must be {DEFAULT_MAX_DECODE_TOKENS}..={MAX_EXTENDED_TOKENS}"
                        )
                    })?,
            ),
            "--perf-requests" => {
                perf_requests = value
                    .parse::<usize>()
                    .ok()
                    .filter(|count| (1..=16).contains(count))
                    .ok_or_else(|| "--perf-requests must be 1..=16".to_owned())?
            }
            "--perf-warmup" => {
                perf_warmup = value
                    .parse()
                    .map_err(|_| "--perf-warmup must be a nonnegative integer".to_owned())?
            }
            "--tune" => tune = Some(PathBuf::from(value)),
            "--tune-moe" => tune_moe = Some(PathBuf::from(value)),
            "--layers" => options.layers = Some(parse_layers(&value)?),
            "--pp-split" => {
                let split = value
                    .parse::<u32>()
                    .map_err(|_| "--pp-split must be an integer".to_owned())?;
                pp_layer_ranges(split).map_err(|error| error.to_string())?;
                pp_split = Some(split);
            }
            "--ple-dir" | "--checkpoint-dir" => options.host_dir = Some(PathBuf::from(value)),
            "--qsa-kernels" => options.qsa_kernels = Some(PathBuf::from(value)),
            "--qsa-cuda-kernels" => options.qsa_cuda_kernels = Some(PathBuf::from(value)),
            "--qsa-prefill-cuda-kernels" => {
                options.qsa_prefill_cuda_kernels = Some(PathBuf::from(value))
            }
            "--qsa-decode-cuda-splits" => {
                options.qsa_decode_cuda_splits = Some(QsaDecodeCudaSplits::parse(&value)?)
            }
            "--qsa-scores-cuda-kernels" => {
                options.qsa_scores_cuda_kernels = Some(PathBuf::from(value))
            }
            "--prefill-dequant-cache-mib" => options.prefill_dequant_cache_mib = value.parse().map_err(|_| "--prefill-dequant-cache-mib requires a nonnegative integer")?,
            "--max-context" => {
                options.max_context = Some(
                    value
                        .parse()
                        .map_err(|_| "--max-context must be a positive integer".to_owned())?,
                )
            }
            _ => return Err(format!("unknown argument {argument}")),
        }
    }
    if let Some(split) = pp_split {
        if options.layers.is_some() {
            return Err("--pp-split cannot combine with --layers".to_owned());
        }
        let (rank0, rank1) = pp_layer_ranges(split).map_err(|error| error.to_string())?;
        options.layers = Some(if options.final_head { rank1 } else { rank0 });
    }
    options.gemm = match gemm.as_str() {
        "triton" => GemmBackend::Triton,
        "cublas" => GemmBackend::Cublas { library: cublaslt },
        _ => return Err("--gemm must be triton or cublas".to_owned()),
    };
    if options.save_cublaslt_tuning.is_some() && !options.cublaslt_autotune_startup {
        return Err("--save-cublaslt-tuning requires --cublaslt-autotune-startup".to_owned());
    }
    if options.cublaslt_autotune_startup && matches!(options.gemm, GemmBackend::Triton) {
        return Err(
            "--cublaslt-autotune-startup requires --gemm cublas (cannot combine with --gemm triton)"
                .to_owned(),
        );
    }
    if options.cublaslt_tuning.is_some() && matches!(options.gemm, GemmBackend::Triton) {
        return Err(
            "--cublaslt-tuning requires --gemm cublas (cannot combine with --gemm triton)"
                .to_owned(),
        );
    }
    if !matches!(options.moe_backend, MoeBackend::Triton) && tune_moe.is_some() {
        return Err("--tune-moe supports only --moe-backend triton".to_owned());
    }
    if matches!(options.moe_backend, MoeBackend::Triton) && options.marlin_kernels.is_some() {
        return Err("--marlin-kernels requires --moe-backend marlin or marlin-hybrid".to_owned());
    }
    if !options.marlin_moe_fast && options.marlin_moe_fast_kernels.is_some() {
        return Err("--marlin-moe-fast-kernels requires --marlin-moe-fast".to_owned());
    }
    if !options.marlin_moe_fast && options.marlin_moe_fast_config.is_some() {
        return Err("--marlin-moe-fast-config requires --marlin-moe-fast".to_owned());
    }
    if options.marlin_moe_fast && matches!(options.moe_backend, MoeBackend::Triton) {
        return Err("--marlin-moe-fast requires --moe-backend marlin or marlin-hybrid".to_owned());
    }
    if !options.marlin_dense_fast_decode && options.marlin_dense_decode_config.is_some() {
        return Err("--marlin-dense-decode-config requires --marlin-dense-fast-decode".to_owned());
    }
    options.validate_int4_projections()?;
    if options.marlin_dense_fast_decode && !matches!(options.w8a16_backend, W8a16Backend::Marlin) {
        return Err("--marlin-dense-fast-decode requires --w8a16-backend marlin".to_owned());
    }
    if options.marlin_dense_n32_decode && !matches!(options.w8a16_backend, W8a16Backend::Marlin) {
        return Err("--marlin-dense-n32-decode requires --w8a16-backend marlin".to_owned());
    }
    if options.marlin_dense_sk4_decode && !matches!(options.w8a16_backend, W8a16Backend::Marlin) {
        return Err("--marlin-dense-sk4-decode requires --w8a16-backend marlin".to_owned());
    }
    if options.marlin_dense_batch_decode && !matches!(options.w8a16_backend, W8a16Backend::Marlin) {
        return Err("--marlin-dense-batch-decode requires --w8a16-backend marlin".to_owned());
    }
    if options.prefill_dequant_cache_mib > 0 && !options.marlin_dense_dequant_cublas {
        return Err("--prefill-dequant-cache-mib requires --marlin-dense-dequant-cublas".into());
    }
    if options.marlin_dense_dequant_cublas {
        if !matches!(options.w8a16_backend, W8a16Backend::Marlin) {
            return Err("--marlin-dense-dequant-cublas requires --w8a16-backend marlin".to_owned());
        }
        if matches!(options.gemm, GemmBackend::Triton) {
            return Err("--marlin-dense-dequant-cublas requires --gemm cublas".to_owned());
        }
    }
    if options.prefill_w8a8_int8_tc {
        if !matches!(options.w8a16_backend, W8a16Backend::Marlin) {
            return Err("--prefill-w8a8-int8-tc requires --w8a16-backend marlin".to_owned());
        }
        if matches!(options.gemm, GemmBackend::Triton) {
            return Err("--prefill-w8a8-int8-tc requires --gemm cublas".to_owned());
        }
    }
    if options.qwen_moe_m8_grid4 && !options.marlin_moe_fast {
        return Err("--qwen-moe-m8-grid4 requires --marlin-moe-fast".to_owned());
    }
    if options.qwen_moe_m32_grid3 && !options.marlin_moe_fast {
        return Err("--qwen-moe-m32-grid3 requires --marlin-moe-fast".to_owned());
    }
    if options.qwen_moe_m8_dp {
        if !options.marlin_moe_fast {
            return Err("--qwen-moe-m8-dp requires --marlin-moe-fast".to_owned());
        }
        if options
            .marlin_moe_fast_config
            .as_deref()
            .is_some_and(|cfg| cfg != "auto")
        {
            return Err("--qwen-moe-m8-dp requires --marlin-moe-fast-config auto".to_owned());
        }
    }
    if options.qwen_moe_w2_dp {
        if !options.marlin_moe_fast {
            return Err("--qwen-moe-w2-dp requires --marlin-moe-fast".to_owned());
        }
        if options
            .marlin_moe_fast_config
            .as_deref()
            .is_some_and(|cfg| cfg != "auto")
        {
            return Err("--qwen-moe-w2-dp requires --marlin-moe-fast-config auto".to_owned());
        }
    }
    if options.qwen_moe_w2_dp_batch && !options.qwen_moe_w2_dp {
        return Err("--qwen-moe-w2-dp-batch requires --qwen-moe-w2-dp".to_owned());
    }
    if options.qwen_fast_moe_align_decode && !options.moe_backend.uses_marlin() {
        return Err(
            "--qwen-fast-moe-align-decode requires --moe-backend marlin or marlin-hybrid"
                .to_owned(),
        );
    }
    if options.qwen_moe_fused_swiglu {
        if !matches!(options.moe_backend, MoeBackend::Marlin) {
            return Err("--qwen-moe-fused-swiglu requires --moe-backend marlin".to_owned());
        }
        if !options.marlin_moe_fast {
            return Err("--qwen-moe-fused-swiglu requires --marlin-moe-fast".to_owned());
        }
        if options
            .marlin_moe_fast_config
            .as_deref()
            .is_some_and(|cfg| cfg != "auto")
        {
            return Err(
                "--qwen-moe-fused-swiglu requires --marlin-moe-fast-config auto".to_owned(),
            );
        }
    }
    let max_step = options.max_step_tokens.unwrap_or(MAX_STEP_TOKENS);
    let allow_router_cuda = options.moe_zero_copy_overlap
        || ((max_step > MAX_STEP_TOKENS
            || options.qwen_fast_moe_align
            || options.qwen_fast_moe_align_decode
            || options.qwen_moe_block_size.max_block_size() > 8)
            && options.moe_backend.uses_marlin());
    if !allow_router_cuda && options.router_cuda_kernels.is_some() {
        return Err(
            "--router-cuda-kernels requires --moe-zero-copy-overlap or large/fast Marlin MoE alignment"
                .to_owned(),
        );
    }
    if options.qwen_fused_router_align {
        if !options.moe_zero_copy_overlap {
            return Err("--qwen-fused-router-align requires --moe-zero-copy-overlap".to_owned());
        }
        if !matches!(options.moe_backend, MoeBackend::Marlin) {
            return Err("--qwen-fused-router-align requires --moe-backend marlin".to_owned());
        }
    }
    if options.qwen_router_align_v2 {
        if !options.moe_zero_copy_overlap {
            return Err("--qwen-router-align-v2 requires --moe-zero-copy-overlap".to_owned());
        }
        if !matches!(options.moe_backend, MoeBackend::Marlin) {
            return Err("--qwen-router-align-v2 requires --moe-backend marlin".to_owned());
        }
    }
    if options.qwen_router_align_v2_batch {
        if !options.moe_zero_copy_overlap {
            return Err("--qwen-router-align-v2-batch requires --moe-zero-copy-overlap".to_owned());
        }
        if !matches!(options.moe_backend, MoeBackend::Marlin) {
            return Err("--qwen-router-align-v2-batch requires --moe-backend marlin".to_owned());
        }
    }
    if options.qwen_moe_reduce_v2_all_m && !options.moe_zero_copy_overlap {
        return Err("--qwen-moe-reduce-v2-all-m requires --moe-zero-copy-overlap".to_owned());
    }
    if options.qwen_moe_reduce_v3 && !options.moe_zero_copy_overlap {
        return Err("--qwen-moe-reduce-v3 requires --moe-zero-copy-overlap".to_owned());
    }
    if options.fast_gpu_embed_ple_upload
        && (!options.moe_zero_copy_overlap || !options.fast_ple_stage)
    {
        return Err(
            "--fast-gpu-embed-ple-upload requires --moe-zero-copy-overlap and --fast-ple-stage"
                .to_owned(),
        );
    }
    if options.ple_prefill_cuda && !options.moe_zero_copy_overlap {
        return Err("--ple-prefill-cuda requires --moe-zero-copy-overlap".to_owned());
    }
    if options.pp_prefill_lossless_pack && !options.moe_zero_copy_overlap {
        return Err("--pp-prefill-lossless-pack requires --moe-zero-copy-overlap".to_owned());
    }
    if options.mtp_tree_implicit_short_selection
        && (!options.mtp_tree.enabled || !options.qsa_cuda_select)
    {
        return Err(
            "--mtp-tree-implicit-short-selection requires --mtp-tree and --qsa-cuda-select"
                .to_owned(),
        );
    }
    if options.qsa_merge_one_head_cta && !(options.qsa_decode_cuda || options.qsa_prefill_fast) {
        return Err(
            "--qsa-merge-one-head-cta requires --qsa-decode-cuda or --qsa-prefill-fast".to_owned(),
        );
    }
    if options.gdn_prefill_chunk_v4
        && (options.gdn_kernels != GdnKernels::CudaChunk || !options.gdn_prefill_conv_fused)
    {
        return Err(
            "--gdn-prefill-chunk-v4 requires --gdn-kernels cuda-chunk and --gdn-prefill-conv-fused"
                .to_owned(),
        );
    }
    if options.gdn_prefill_chunk_v5
        && (options.gdn_kernels != GdnKernels::CudaChunk || !options.gdn_prefill_conv_fused)
    {
        return Err(
            "--gdn-prefill-chunk-v5 requires --gdn-kernels cuda-chunk and --gdn-prefill-conv-fused"
                .to_owned(),
        );
    }
    if options.qwen_hc_up_bf16_fused_large_m && !options.qwen_hc_cuda.is_enabled() {
        return Err(
            "--qwen-hc-up-bf16-fused-large-m requires --qwen-hc-cuda bf16 or w8a16".to_owned(),
        );
    }
    if options.qwen_moe_dp_v2 && (!options.marlin_moe_fast || !options.qwen_moe_fused_swiglu) {
        return Err(
            "--qwen-moe-dp-v2 requires --marlin-moe-fast and --qwen-moe-fused-swiglu".to_owned(),
        );
    }
    if options.qwen_skip_prefill_final_hc && !options.qwen_prefill_last_logits {
        return Err("--qwen-skip-prefill-final-hc requires --qwen-prefill-last-logits".to_owned());
    }
    if options.qwen_shared_mlp_overlap {
        if !options.moe_zero_copy_overlap {
            return Err("--qwen-shared-mlp-overlap requires --moe-zero-copy-overlap".to_owned());
        }
        if options.small_gemm == SmallGemm::Triton {
            return Err("--qwen-shared-mlp-overlap conflicts with --small-gemm triton".to_owned());
        }
    }
    if !options.qwen_fused_mlp_tc
        && !options.qwen_fused_shared_down
        && !options.qwen_small_bf16_tc
        && options.small_gemm_cuda_kernels.is_some()
    {
        return Err(
            "--small-gemm-cuda-kernels requires --qwen-fused-mlp-tc, --qwen-fused-shared-down, or --qwen-small-bf16-tc"
                .to_owned(),
        );
    }
    if options.qwen_fused_mlp_tc {
        if options.small_gemm != SmallGemm::Fused {
            return Err("--qwen-fused-mlp-tc requires --small-gemm fused".to_owned());
        }
        if !matches!(options.gemm, GemmBackend::Cublas { .. }) {
            return Err("--qwen-fused-mlp-tc requires --gemm cublas".to_owned());
        }
        if options.qwen_shared_mlp_overlap {
            return Err("--qwen-fused-mlp-tc conflicts with --qwen-shared-mlp-overlap".to_owned());
        }
        if options.gemm_triton_families.contains(&GemmFamily::Router)
            || options
                .gemm_triton_families
                .contains(&GemmFamily::SharedExpert)
        {
            return Err(
                "--qwen-fused-mlp-tc conflicts with --gemm-triton-ops router/shared".to_owned(),
            );
        }
    }
    if options.qwen_fused_shared_down {
        if !matches!(options.gemm, GemmBackend::Cublas { .. }) {
            return Err("--qwen-fused-shared-down requires --gemm cublas".to_owned());
        }
        if options.shared_int8 {
            return Err("--qwen-fused-shared-down conflicts with --shared-int8".to_owned());
        }
        if options
            .int8_projections
            .contains(&Int8ProjectionFamily::Shared)
        {
            return Err(
                "--qwen-fused-shared-down conflicts with --int8-projections shared".to_owned(),
            );
        }
        if options
            .gemm_triton_families
            .contains(&GemmFamily::SharedExpert)
        {
            return Err(
                "--qwen-fused-shared-down conflicts with --gemm-triton-ops shared".to_owned(),
            );
        }
    }
    if options.qwen_fused_shared_down_n16 && !options.qwen_fused_shared_down {
        return Err("--qwen-fused-shared-down-n16 requires --qwen-fused-shared-down".to_owned());
    }
    if options.qwen_small_bf16_tc && !matches!(options.gemm, GemmBackend::Cublas { .. }) {
        return Err("--qwen-small-bf16-tc requires --gemm cublas".to_owned());
    }
    if options.small_gemm_prepack_b && !options.qwen_fused_mlp_tc && !options.qwen_fused_shared_down
    {
        return Err(
            "--small-gemm-prepack-b requires --qwen-fused-mlp-tc or --qwen-fused-shared-down"
                .to_owned(),
        );
    }
    if !options.qwen_hc_cuda.is_enabled() && options.qwen_hc_cuda_kernels.is_some() {
        return Err("--qwen-hc-cuda-kernels requires --qwen-hc-cuda bf16 or w8a16".to_owned());
    }
    if !options.qwen_hc_cuda.is_enabled() && qwen_hc_cuda_max_m_set {
        return Err("--qwen-hc-cuda-max-m requires --qwen-hc-cuda bf16 or w8a16".to_owned());
    }
    if options.qwen_hc_cuda_max_m > HC_CUDA_DEFAULT_MAX_M
        && (!options.qwen_hc_cuda.uses_w8a16() || !options.qwen_hc_cuda_v5)
    {
        return Err(format!(
            "--qwen-hc-cuda-max-m > {HC_CUDA_DEFAULT_MAX_M} requires --qwen-hc-cuda w8a16 and --qwen-hc-cuda-v5"
        ));
    }
    if options.qwen_hc_up_repacked && !options.qwen_hc_cuda.uses_w8a16() {
        return Err("--qwen-hc-up-repacked requires --qwen-hc-cuda w8a16".to_owned());
    }
    if options.qwen_hc_cuda_v5 && !options.qwen_hc_cuda.uses_w8a16() {
        return Err("--qwen-hc-cuda-v5 requires --qwen-hc-cuda w8a16".to_owned());
    }
    if options.qwen_hc_combine_160 && !options.qwen_hc_cuda.is_enabled() {
        return Err("--qwen-hc-combine-160 requires --qwen-hc-cuda bf16 or w8a16".to_owned());
    }
    if options.qwen_hc_down_n24_sk5
        && (!options.qwen_hc_cuda.uses_w8a16() || !options.qwen_hc_cuda_v5)
    {
        return Err(
            "--qwen-hc-down-n24-sk5 requires --qwen-hc-cuda w8a16 and --qwen-hc-cuda-v5".to_owned(),
        );
    }
    if options.qwen_hc_gated_mix_cuda && !options.qwen_hc_cuda.is_enabled() {
        return Err("--qwen-hc-gated-mix-cuda requires --qwen-hc-cuda bf16 or w8a16".to_owned());
    }
    if options.qwen_hc_cuda.is_enabled() {
        if options.hc_kernels != HcKernels::FusedExact {
            return Err("--qwen-hc-cuda requires --hc-kernels fused-exact".to_owned());
        }
        if options.int8_projections.contains(&Int8ProjectionFamily::Hc) {
            return Err("--qwen-hc-cuda conflicts with --int8-projections hc".to_owned());
        }
    }
    if perf_step && perf_tokens > max_step {
        return Err(format!(
            "--perf-tokens {perf_tokens} exceeds max_step_tokens={max_step}; pass --max-step-tokens {perf_tokens}"
        ));
    }
    if !(options.qsa_prefill_fast || options.qsa_decode_cuda || options.qsa_prefill_attn_tc)
        && options.qsa_prefill_cuda_kernels.is_some()
    {
        return Err(
            "--qsa-prefill-cuda-kernels requires --qsa-prefill-fast, --qsa-prefill-attn-tc or --qsa-decode-cuda"
                .to_owned(),
        );
    }
    if !options.qsa_decode_cuda && options.qsa_decode_cuda_splits.is_some() {
        return Err("--qsa-decode-cuda-splits requires --qsa-decode-cuda".to_owned());
    }
    if options.qsa_decode_splits_v2 && !options.qsa_decode_cuda {
        return Err("--qsa-decode-splits-v2 requires --qsa-decode-cuda".to_owned());
    }
    options.validate_qsa_score_options()?;
    if options.qsa_cuda_select_split && !options.qsa_cuda_select {
        return Err("--qsa-cuda-select-split requires --qsa-cuda-select".to_owned());
    }
    if !options.qsa_scores_cuda && options.qsa_scores_cuda_kernels.is_some() {
        return Err("--qsa-scores-cuda-kernels requires --qsa-scores-cuda".to_owned());
    }
    if options.qsa_scores_cuda_decode && !options.qsa_scores_cuda {
        return Err("--qsa-scores-cuda-decode requires --qsa-scores-cuda".to_owned());
    }
    if options.qsa_scores_prefill_m32 && !options.qsa_scores_cuda {
        return Err("--qsa-scores-prefill-m32 requires --qsa-scores-cuda".to_owned());
    }
    if !options.fast_draft_sampling && options.topk_cuda_kernels.is_some() {
        return Err("--topk-cuda-kernels requires --fast-draft-sampling".to_owned());
    }
    if options.fast_argmax_cuda && !options.fast_draft_sampling {
        return Err("--fast-argmax-cuda requires --fast-draft-sampling".to_owned());
    }
    if options.fast_presence_topk20 && !options.fast_draft_sampling {
        return Err("--fast-presence-topk20 requires --fast-draft-sampling".to_owned());
    }
    if options.fast_batch_topk && !options.fast_draft_sampling {
        return Err("--fast-batch-topk requires --fast-draft-sampling".to_owned());
    }
    if options.mtp_fc_w8a16 && !matches!(options.w8a16_backend, W8a16Backend::Marlin) {
        return Err("--mtp-fc-w8a16 requires --w8a16-backend marlin".to_owned());
    }
    if options.mtp_fc_overlap {
        if !options.mtp_fc_w8a16 {
            return Err("--mtp-fc-overlap requires --mtp-fc-w8a16".to_owned());
        }
        if !options.moe_zero_copy_overlap {
            return Err("--mtp-fc-overlap requires --moe-zero-copy-overlap".to_owned());
        }
    }
    if options.mtp_reuse_qsa_selection && !options.mtp_single_graph {
        return Err("--mtp-reuse-qsa-selection requires --mtp-single-graph".to_owned());
    }
    if options.mtp_batch_fast {
        if !options.cuda_graph {
            return Err("--mtp-batch-fast requires --cuda-graph".to_owned());
        }
        if !options.fast_draft_sampling {
            return Err("--mtp-batch-fast requires --fast-draft-sampling".to_owned());
        }
        if !options.mtp_single_graph {
            return Err("--mtp-batch-fast requires --mtp-single-graph".to_owned());
        }
    }
    if options.mtp_single_graph {
        if !options.cuda_graph {
            return Err("--mtp-single-graph requires --cuda-graph".to_owned());
        }
        if !options.fast_draft_sampling {
            return Err("--mtp-single-graph requires --fast-draft-sampling".to_owned());
        }
    }
    if !options.gdn_kernels.uses_gdn_cuda() && options.gdn_cuda_kernels.is_some() {
        return Err(
            "--gdn-cuda-kernels requires --gdn-kernels cuda-warp, cuda-hybrid, or cuda-chunk"
                .to_owned(),
        );
    }
    if options.gdn_decode_fast && !options.gdn_kernels.uses_gdn_cuda() {
        return Err(
            "--gdn-decode-fast requires --gdn-kernels cuda-warp, cuda-hybrid, or cuda-chunk"
                .to_owned(),
        );
    }
    if options.gdn_fused_norm && !options.gdn_decode_fast {
        return Err("--gdn-fused-norm requires --gdn-decode-fast".to_owned());
    }
    if options.gdn_linear_conv_window_commit && !options.gdn_decode_fast {
        return Err("--gdn-linear-conv-window-commit requires --gdn-decode-fast".to_owned());
    }
    if options.gdn_delta_replay_v2 && !options.gdn_delta_replay {
        return Err("--gdn-delta-replay-v2 requires --gdn-delta-replay".to_owned());
    }
    if options.gdn_delta_replay
        && !matches!(
            options.gdn_kernels,
            GdnKernels::CudaWarp | GdnKernels::CudaHybrid | GdnKernels::CudaChunk
        )
    {
        return Err(
            "--gdn-delta-replay requires --gdn-kernels cuda-warp|cuda-hybrid|cuda-chunk".to_owned(),
        );
    }
    if options.gdn_prefill_conv_fused && options.gdn_kernels != GdnKernels::CudaChunk {
        return Err("--gdn-prefill-conv-fused requires --gdn-kernels cuda-chunk".to_owned());
    }
    if options.gdn_prefill_norm_cuda && !options.gdn_kernels.uses_gdn_cuda() {
        return Err(
            "--gdn-prefill-norm-cuda requires --gdn-kernels cuda-warp, cuda-hybrid, or cuda-chunk"
                .to_owned(),
        );
    }
    if options.gdn_kernels != GdnKernels::CudaChunk && options.gdn_chunk_cuda_kernels.is_some() {
        return Err("--gdn-chunk-cuda-kernels requires --gdn-kernels cuda-chunk".to_owned());
    }
    if options.cuda_graph && options.kernel_timing {
        return Err(
            "--cuda-graph cannot combine with --kernel-timing (per-kernel events are not captured)"
                .to_owned(),
        );
    }
    if compare_eager && (capture.is_none() || step.is_none()) {
        return Err("--compare-eager needs capture-step mode (--capture with --step)".to_owned());
    }
    if compare_hc_legacy && (capture.is_none() || step.is_none()) {
        return Err(
            "--compare-hc-legacy needs capture-step mode (--capture with --step)".to_owned(),
        );
    }
    if compare_eager && compare_hc_legacy {
        return Err("--compare-eager cannot combine with --compare-hc-legacy".to_owned());
    }
    if options.dump_worst.is_some() && capture.is_none() {
        return Err("--dump-worst needs capture-step or replay mode (--capture)".to_owned());
    }
    if options.dump_worst.is_some() && (compare_eager || compare_hc_legacy) {
        return Err("--dump-worst cannot combine with capture parity modes".to_owned());
    }
    if !perf_step && perf_inputs != PerfInputs::Zero {
        return Err("--perf-inputs random requires --perf-step".to_owned());
    }
    if options.moe_align == MoeAlign::Warp && options.moe_backend == MoeBackend::Triton {
        return Err("--moe-align warp requires a Marlin MoE backend".to_owned());
    }
    if perf_step
        && options.cuda_graph
        && perf_tokens > MAX_TOKENS
        && perf_tokens <= MAX_EXTENDED_TOKENS
        && options.max_decode_tokens.is_none()
    {
        options.max_decode_tokens = Some(perf_tokens);
    }
    validate_perf_step_graph(perf_step, options.cuda_graph, perf_tokens)?;
    if perf_step
        && options.cuda_graph
        && let Some(cap) = options.max_decode_tokens
        && perf_tokens > cap
    {
        return Err(format!(
            "--perf-step --cuda-graph --perf-tokens {perf_tokens} exceeds --max-decode-tokens {cap}"
        ));
    }
    if perf_step {
        options.kernel_timing = !options.cuda_graph;
    }
    let mode = match (
        input, expected, capture, step, replay, tune, tune_moe, perf_step,
    ) {
        (Some(input), Some(expected), None, None, None, None, None, false) => {
            Mode::E1 { input, expected }
        }
        (None, None, Some(directory), Some(step), None, None, None, false) => {
            Mode::Capture { directory, step }
        }
        (None, None, Some(directory), None, Some(envelope), None, None, false) => Mode::Replay {
            directory,
            envelope,
        },
        (None, None, None, None, None, Some(output), None, false) => Mode::Tune { output },
        (None, None, Some(directory), step, None, None, Some(output), false) => Mode::TuneMoe {
            output,
            directory,
            step: step.unwrap_or_else(|| "decode_000003".to_owned()),
        },
        (None, None, None, None, None, None, None, true) => Mode::PerfStep {
            tokens: perf_tokens,
            requests: perf_requests,
            inputs: perf_inputs,
            warmup: perf_warmup,
        },
        _ => {
            return Err(
                "use exactly one of --input with --expected, --capture with --step or --replay, --tune, --tune-moe with --capture, or --perf-step"
                    .to_owned(),
            );
        }
    };
    if options.dump_worst.is_some() && !matches!(mode, Mode::Capture { .. } | Mode::Replay { .. }) {
        return Err("--dump-worst needs capture-step or replay mode".to_owned());
    }
    Ok(Some(Arguments {
        package: package.ok_or_else(|| "--package is required".to_owned())?,
        kernels: kernels.ok_or_else(|| "--kernels is required".to_owned())?,
        mode,
        device,
        bench,
        timing_json,
        compare_eager,
        compare_hc_legacy,
        options,
    }))
}

fn validate_perf_step_graph(
    perf_step: bool,
    cuda_graph: bool,
    perf_tokens: usize,
) -> Result<(), String> {
    if perf_step && cuda_graph && perf_tokens > MAX_EXTENDED_TOKENS {
        return Err(format!(
            "--perf-step --cuda-graph supports only --perf-tokens 1..={MAX_EXTENDED_TOKENS}; prefill always runs eagerly"
        ));
    }
    Ok(())
}

/// `A..B` (exclusive), `A..=B`, `A-B` (inclusive) or `N`, as an inclusive pair.
fn parse_layers(text: &str) -> Result<(u32, u32), String> {
    let number = |value: &str| {
        value
            .parse::<u32>()
            .map_err(|_| format!("invalid --layers value {text}"))
    };
    let (first, last) = if let Some((first, last)) = text.split_once("..=") {
        (number(first)?, number(last)?)
    } else if let Some((first, end)) = text.split_once("..") {
        let end = number(end)?;
        (
            number(first)?,
            end.checked_sub(1).ok_or("empty --layers range")?,
        )
    } else if let Some((first, last)) = text.split_once('-') {
        (number(first)?, number(last)?)
    } else {
        let layer = number(text)?;
        (layer, layer)
    };
    if first > last {
        return Err(format!("empty --layers range {text}"));
    }
    Ok((first, last))
}

fn milliseconds(seconds: f64) -> f64 {
    seconds * 1000.0
}

fn summary_json(summary: &TimingSummary) -> Value {
    json!({
        "median": milliseconds(summary.median_seconds),
        "p10": milliseconds(summary.p10_seconds),
        "p90": milliseconds(summary.p90_seconds),
    })
}

fn graph_json(step: &StepTiming) -> Value {
    json!({
        "instantiate_ms": step.graph.instantiate_seconds.map(milliseconds),
        "nodes": step.graph.nodes,
        "replay": step.graph.replay,
    })
}

fn step_json(step: &StepTiming) -> Value {
    json!({
        "host_enqueue_ms": milliseconds(step.host_enqueue_seconds),
        "gpu_ms": milliseconds(step.gpu_seconds),
        "graph": graph_json(step),
        "output_download_ms": milliseconds(step.output_download_seconds),
        "kernels": step.kernels.iter().map(|kernel| json!({
            "name": kernel.name,
            "family": kernel.family,
            "layer": kernel.layer,
            "layer_kind": kernel.layer_kind,
            "gpu_ms": milliseconds(kernel.gpu_seconds),
        })).collect::<Vec<_>>(),
    })
}

fn timing_json(timing: &PhaseTiming, benchmark: Option<&BenchmarkReport>) -> Value {
    json!({
        "package_read_ms": milliseconds(timing.package_read_seconds),
        "host_table_ms": milliseconds(timing.host_table_seconds),
        "package_validation_ms": milliseconds(timing.load.package_validation_seconds),
        "weight_upload_ms": milliseconds(timing.load.weight_upload_seconds),
        "pinned_staging_fill_ms": milliseconds(timing.load.pinned_staging_seconds),
        "device_range_hash_ms": milliseconds(timing.load.device_range_hash_seconds),
        "h2d_upload_fence_ms": milliseconds(timing.load.h2d_upload_seconds),
        "kernel_load_ms": milliseconds(timing.load.kernel_load_seconds),
        "step": step_json(&timing.step),
        "comparison_ms": milliseconds(timing.comparison_seconds),
        "benchmark": benchmark.map(|benchmark| json!({
            "host_enqueue_ms": summary_json(&benchmark.host_enqueue),
            "host_split_ms": benchmark.host_split.iter().map(|(name, summary)| {
                (name.to_string(), summary_json(summary))
            }).collect::<serde_json::Map<_, _>>(),
            "gpu_ms": summary_json(&benchmark.gpu),
            "graph_instantiate_ms": benchmark.graph_instantiate_seconds.map(milliseconds),
            "graph_replay_steps": benchmark.graph_replay_steps,
            "kernel_launches_per_step": benchmark.kernel_launches_per_step,
            "kernel_launches_per_step_min": benchmark.kernel_launches_per_step_min,
            "kernel_launches_per_step_max": benchmark.kernel_launches_per_step_max,
            "kernels": benchmark.kernels.iter().map(|kernel| json!({
                "name": kernel.name,
                "gpu_ms": summary_json(&kernel.gpu),
            })).collect::<Vec<_>>(),
            "families": family_benchmarks(&benchmark.steps).iter().map(|family| json!({
                "family": family.family,
                "launches_per_step": family.launches,
                "gpu_ms": summary_json(&family.gpu),
            })).collect::<Vec<_>>(),
            "layer_families": layer_family_benchmarks(&benchmark.steps).iter().map(|cell| json!({
                "layer": cell.layer,
                "layer_kind": cell.layer_kind,
                "family": cell.family,
                "launches_per_step": cell.launches,
                "gpu_ms": summary_json(&cell.gpu),
            })).collect::<Vec<_>>(),
            "unaccounted_gpu_ms": unaccounted_seconds(&benchmark.steps).map(milliseconds),
            "steps": benchmark.steps.iter().map(step_json).collect::<Vec<_>>(),
        })),
    })
}

fn print_timing(timing: &PhaseTiming, benchmark: Option<&BenchmarkReport>) {
    for (phase, seconds) in [
        ("package_read", timing.package_read_seconds),
        ("host_table", timing.host_table_seconds),
        ("package_validation", timing.load.package_validation_seconds),
        ("weight_upload", timing.load.weight_upload_seconds),
        ("pinned_staging_fill", timing.load.pinned_staging_seconds),
        ("device_range_hash", timing.load.device_range_hash_seconds),
        ("h2d_upload_fence", timing.load.h2d_upload_seconds),
        ("kernel_load", timing.load.kernel_load_seconds),
    ] {
        eprintln!("timing {phase}_ms={:.3}", milliseconds(seconds));
    }
    eprintln!(
        "timing step_host_enqueue_ms={:.3} step_gpu_ms={:.3}",
        milliseconds(timing.step.host_enqueue_seconds),
        milliseconds(timing.step.gpu_seconds)
    );
    if timing.step.graph.nodes.is_some()
        || timing.step.graph.instantiate_seconds.is_some()
        || timing.step.graph.replay
    {
        eprintln!(
            "timing step_graph_nodes={} step_graph_replay={} step_graph_instantiate_ms={}",
            timing
                .step
                .graph
                .nodes
                .map_or_else(|| "-".to_owned(), |nodes| nodes.to_string()),
            timing.step.graph.replay,
            timing.step.graph.instantiate_seconds.map_or_else(
                || "-".to_owned(),
                |seconds| format!("{:.3}", milliseconds(seconds))
            )
        );
    }
    for (index, kernel) in timing.step.kernels.iter().enumerate() {
        eprintln!(
            "timing step_kernel_index={index} name={} gpu_ms={:.3}",
            kernel.name,
            milliseconds(kernel.gpu_seconds)
        );
    }
    for (phase, seconds) in [
        ("output_download", timing.step.output_download_seconds),
        ("comparison", timing.comparison_seconds),
    ] {
        eprintln!("timing {phase}_ms={:.3}", milliseconds(seconds));
    }
    if let Some(benchmark) = benchmark {
        eprintln!(
            "timing bench_steps={} host_enqueue_median_ms={:.3} host_enqueue_p10_ms={:.3} host_enqueue_p90_ms={:.3} gpu_median_ms={:.3} gpu_p10_ms={:.3} gpu_p90_ms={:.3}",
            benchmark.steps.len(),
            milliseconds(benchmark.host_enqueue.median_seconds),
            milliseconds(benchmark.host_enqueue.p10_seconds),
            milliseconds(benchmark.host_enqueue.p90_seconds),
            milliseconds(benchmark.gpu.median_seconds),
            milliseconds(benchmark.gpu.p10_seconds),
            milliseconds(benchmark.gpu.p90_seconds),
        );
        if benchmark.graph_instantiate_seconds.is_some() || benchmark.graph_replay_steps > 0 {
            eprintln!(
                "timing bench_graph_replay_steps={} bench_graph_instantiate_ms={}",
                benchmark.graph_replay_steps,
                benchmark.graph_instantiate_seconds.map_or_else(
                    || "-".to_owned(),
                    |seconds| format!("{:.3}", milliseconds(seconds))
                )
            );
        }
        if let Some(launches) = benchmark.kernel_launches_per_step {
            eprintln!("timing bench_kernel_launches_per_step={launches}");
        }
        if let (Some(min), Some(max)) = (
            benchmark.kernel_launches_per_step_min,
            benchmark.kernel_launches_per_step_max,
        ) {
            eprintln!("timing bench_kernel_launches_per_step_min={min} max={max}");
        }
        for (name, summary) in &benchmark.host_split {
            eprintln!(
                "timing bench_host_{name}_median_ms={:.3}",
                milliseconds(summary.median_seconds)
            );
        }
        for kernel in &benchmark.kernels {
            eprintln!(
                "timing bench_kernel={} gpu_median_ms={:.3}",
                kernel.name,
                milliseconds(kernel.gpu.median_seconds)
            );
        }
        for family in family_benchmarks(&benchmark.steps) {
            eprintln!(
                "timing bench_family={} launches={} gpu_median_ms={:.3}",
                family.family,
                family.launches,
                milliseconds(family.gpu.median_seconds)
            );
        }
        for cell in layer_family_benchmarks(&benchmark.steps) {
            eprintln!(
                "timing bench_layer={} kind={} family={} launches={} gpu_median_ms={:.3}",
                cell.layer,
                cell.layer_kind,
                cell.family,
                cell.launches,
                milliseconds(cell.gpu.median_seconds)
            );
        }
        if let Some(seconds) = unaccounted_seconds(&benchmark.steps) {
            eprintln!(
                "timing bench_unaccounted_gpu_ms={:.3} (untimed D2D copies + launch gaps)",
                milliseconds(seconds)
            );
        }
    }
}

fn finish(passed: bool, failures: &[String]) {
    if passed {
        println!("OVERALL PASS");
        return;
    }
    if !failures.is_empty() {
        eprintln!("layer0-run: {}", failures.join("; "));
    }
    println!("OVERALL FAIL");
    std::process::exit(1);
}

fn run() -> Result<(), Box<dyn Error>> {
    let Some(arguments) =
        arguments().map_err(|message| format!("{message}\nuse --help for usage"))?
    else {
        return Ok(());
    };
    let context = Context::new(arguments.device)?;
    let info = context.device_info();
    if (info.compute_capability_major, info.compute_capability_minor) != (8, 0) {
        return Err("layer0-run requires an SM80 device".into());
    }
    match arguments.mode {
        Mode::E1 { input, expected } => {
            let report = run_e1_comparison_with_bench(
                &context,
                arguments.package,
                arguments.kernels,
                input,
                expected,
                arguments.bench,
                &arguments.options,
            )?;
            print_timing(&report.timing, report.benchmark.as_ref());
            if let Some(path) = arguments.timing_json {
                let mut value = timing_json(&report.timing, report.benchmark.as_ref());
                value["batch"] = json!(report.batch);
                value["tokens_per_request"] = json!(report.tokens_per_request);
                let mut bytes = serde_json::to_vec_pretty(&value)?;
                bytes.push(b'\n');
                std::fs::write(path, bytes)?;
            }
            let passed = report.vllm_envelope_passed;
            println!(
                "{{\"status\":\"{}\",\"batch\":{},\"tokens_per_request\":{},\"compared_values\":{},\"maximum_absolute_error\":{:.9},\"fixed_tolerance\":\"{}\",\"vllm_envelope\":\"{}\"}}",
                if passed { "passed" } else { "failed" },
                report.batch,
                report.tokens_per_request,
                report.compared_values,
                report.maximum_absolute_error,
                verdict(report.fixed_tolerance_passed),
                verdict(report.vllm_envelope_passed),
            );
            finish(passed, &report.failures);
        }
        Mode::Capture { directory, step } if arguments.compare_hc_legacy => {
            let report = run_capture_hc_parity(
                &context,
                arguments.package,
                arguments.kernels,
                directory,
                &step,
                &arguments.options,
            )?;
            let passed = report.first_difference.is_none();
            println!(
                "{{\"status\":\"{}\",\"step\":\"{}\",\"steps_compared\":{},\"first_difference\":{}}}",
                if passed { "passed" } else { "failed" },
                step,
                report.steps_compared,
                report
                    .first_difference
                    .as_ref()
                    .map_or_else(|| "null".to_owned(), |found| format!("\"{found}\"")),
            );
            let failures: Vec<String> = report
                .first_difference
                .map(|found| vec![format!("fused-exact AOT differs from legacy at {found}")])
                .unwrap_or_default();
            finish(passed, &failures);
        }
        Mode::Capture { directory, step } if arguments.compare_eager => {
            let report = run_capture_graph_parity(
                &context,
                arguments.package,
                arguments.kernels,
                directory,
                &step,
                &arguments.options,
            )?;
            let passed = report.first_difference.is_none() && report.replay_steps >= 2;
            println!(
                "{{\"status\":\"{}\",\"step\":\"{}\",\"steps_compared\":{},\"replay_steps\":{},\"first_difference\":{}}}",
                if passed { "passed" } else { "failed" },
                step,
                report.steps_compared,
                report.replay_steps,
                report
                    .first_difference
                    .as_ref()
                    .map_or_else(|| "null".to_owned(), |found| format!("\"{found}\"")),
            );
            let failures: Vec<String> = match (&report.first_difference, report.replay_steps) {
                (Some(found), _) => vec![format!("graph replay differs from eager at {found}")],
                (None, replays) if replays < 2 => vec![format!(
                    "only {replays} replayed steps in {} compared steps; replay unverified",
                    report.steps_compared
                )],
                _ => Vec::new(),
            };
            finish(passed, &failures);
        }
        Mode::Capture { directory, step } => {
            let report = run_capture_comparison_with_bench(
                &context,
                arguments.package,
                arguments.kernels,
                directory,
                &step,
                arguments.bench,
                &arguments.options,
            )?;
            print_timing(&report.timing, report.benchmark.as_ref());
            if let Some(path) = arguments.timing_json {
                let mut value = timing_json(&report.timing, report.benchmark.as_ref());
                value["step"] = json!(step);
                let mut bytes = serde_json::to_vec_pretty(&value)?;
                bytes.push(b'\n');
                std::fs::write(path, bytes)?;
            }
            finish(report.passed, &[]);
        }
        Mode::Replay {
            directory,
            envelope,
        } => {
            let envelope = envelope
                .map(|path| ReplayEnvelope::read(&path))
                .transpose()?;
            let report = run_capture_replay(
                &context,
                arguments.package,
                arguments.kernels,
                &directory,
                &ReplayOptions {
                    envelope: envelope.as_ref(),
                    benchmark_steps: arguments.bench,
                },
                &arguments.options,
            )?;
            print_timing(&report.timing, report.benchmark.as_ref());
            if let Some(path) = arguments.timing_json {
                let mut value = timing_json(&report.timing, report.benchmark.as_ref());
                value["replay"] = json!(directory);
                let mut bytes = serde_json::to_vec_pretty(&value)?;
                bytes.push(b'\n');
                std::fs::write(path, bytes)?;
            }
            finish(report.passed, &[]);
        }
        Mode::PerfStep {
            tokens,
            requests,
            inputs,
            warmup,
        } => {
            let bench = if arguments.bench == 0 {
                50
            } else {
                arguments.bench
            };
            let report = run_perf_step(
                &context,
                arguments.package,
                arguments.kernels,
                tokens,
                requests,
                inputs,
                warmup,
                bench,
                &arguments.options,
            )?;
            print_timing(&report.timing, Some(&report.benchmark));
            eprintln!(
                "perf inputs={} seed={} routing_source={} routing_sample=untimed_post_benchmark",
                report.inputs.name(),
                PERF_INPUT_SEED,
                report.routing_source
            );
            for (trial, rows) in [
                ("measured", &report.routing),
                ("discarded-model-router", &report.model_router_routing),
            ] {
                for row in rows {
                    eprintln!(
                        "perf routing trial={} layer={} pairs={} distinct_experts={} expected_distinct_experts={:.1} uniform_expectation_fraction={:.3} status={}",
                        trial,
                        row.layer,
                        row.pairs,
                        row.distinct_experts,
                        row.expected_distinct_experts,
                        row.uniform_expectation_fraction(),
                        row.status()
                    );
                }
            }
            if let Some(path) = arguments.timing_json {
                let mut value = timing_json(&report.timing, Some(&report.benchmark));
                value["mode"] = json!("perf-step");
                value["perf_inputs"] = json!(report.inputs.name());
                value["perf_input_seed"] = json!(PERF_INPUT_SEED);
                value["routing_sample"] = json!("untimed_post_benchmark");
                value["routing_source"] = json!(report.routing_source);
                for (key, rows) in [
                    ("routing", &report.routing),
                    ("model_router_routing", &report.model_router_routing),
                ] {
                    value[key] = json!(rows.iter().map(|row| json!({
                        "layer": row.layer, "pairs": row.pairs, "distinct_experts": row.distinct_experts,
                        "expected_distinct_experts": row.expected_distinct_experts,
                        "uniform_expectation_fraction": row.uniform_expectation_fraction(),
                        "status": row.status(),
                    })).collect::<Vec<_>>());
                }
                value["layers"] = json!(report.layers);
                value["tokens"] = json!(report.tokens);
                value["requests"] = json!(requests);
                value["prefill"] = json!(report.prefill);
                value["warmup_steps"] = json!(report.warmup_steps);
                value["bench_steps"] = json!(report.benchmark.steps.len());
                let mut bytes = serde_json::to_vec_pretty(&value)?;
                bytes.push(b'\n');
                std::fs::write(path, bytes)?;
            }
            println!(
                "{{\"status\":\"timed\",\"layers\":{:?},\"tokens\":{},\"prefill\":{},\"bench_steps\":{},\"gpu_median_ms\":{:.3}}}",
                report.layers,
                report.tokens,
                report.prefill,
                report.benchmark.steps.len(),
                milliseconds(report.benchmark.gpu.median_seconds),
            );
            finish(true, &[]);
        }
        Mode::Tune { output } => {
            let mapped = sm80_runtime::host_tensors::MappedFile::open(&arguments.package)?;
            let (options, _) = open_host_tensors(mapped.bytes(), &arguments.options)?;
            let (executor, _) = Layer0Executor::load_with_options(
                &context,
                ExecutionPackage::parse(mapped.bytes())?,
                &arguments.kernels,
                &options,
            )?;
            let repetitions = if arguments.bench == 0 {
                50
            } else {
                arguments.bench
            };
            let tuning = executor.tune_w8a16(&W8A16_TUNE_M, repetitions)?;
            for measurement in &tuning.measurements {
                eprintln!(
                    "tune n={} k={} m={} variant={} median_ms={:.4}",
                    measurement.n,
                    measurement.k,
                    measurement.m,
                    measurement.variant,
                    measurement.median_seconds * 1000.0
                );
            }
            for entry in &tuning.entries {
                println!("m<={} {}", entry.m_max, entry.variant);
            }
            std::fs::write(output, tuning.to_json())?;
        }
        Mode::TuneMoe {
            output,
            directory,
            step,
        } => {
            let bytes = std::fs::read(&arguments.package)?;
            let (options, _) = open_host_tensors(&bytes, &arguments.options)?;
            let (executor, _) = Layer0Executor::load_with_options(
                &context,
                ExecutionPackage::parse(&bytes)?,
                &arguments.kernels,
                &options,
            )?;
            let repetitions = if arguments.bench == 0 {
                50
            } else {
                arguments.bench
            };
            let routing = MoeTuningRouting::from_capture(&directory, &step)?;
            let tuning = executor.tune_moe(&MOE_TUNE_M, repetitions, &routing)?;
            for measurement in &tuning.measurements {
                eprintln!(
                    "tune-moe kernel={} m={} variant={} median_ms={:.4}",
                    measurement.kernel,
                    measurement.m,
                    measurement.variant,
                    measurement.median_seconds * 1000.0
                );
            }
            for entry in &tuning.entries {
                println!("{} m<={} {}", entry.kernel, entry.m_max, entry.variant);
            }
            std::fs::write(output, tuning.to_json())?;
        }
    }
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("layer0-run: {error}");
        let mut source = error.source();
        while let Some(error) = source {
            eprintln!("caused by: {error}");
            source = error.source();
        }
        println!("OVERALL FAIL");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::{
        GdnKernels, Int8ProjectionFamily, Mode, MoeAlign, PerfInputs, QwenHcCudaMode,
        QwenMoeBlockSize, parse_arguments, parse_layers, validate_perf_step_graph,
    };

    #[test]
    fn perf_input_flags_default_to_zero_and_reject_bad_combinations() {
        let parse = |flags: &[&str]| {
            parse_arguments(
                ["--package", "model.qep", "--kernels", "kernels"]
                    .into_iter()
                    .chain(flags.iter().copied())
                    .map(str::to_owned),
            )
        };
        let defaults = parse(&["--perf-step"]).unwrap().unwrap();
        assert!(matches!(
            defaults.mode,
            Mode::PerfStep {
                inputs: PerfInputs::Zero,
                ..
            }
        ));
        assert_eq!(defaults.options.moe_align, MoeAlign::Legacy);
        let random = parse(&[
            "--perf-step",
            "--perf-inputs",
            "random",
            "--moe-backend",
            "marlin",
            "--moe-align",
            "warp",
        ])
        .unwrap()
        .unwrap();
        assert!(matches!(
            random.mode,
            Mode::PerfStep {
                inputs: PerfInputs::Random,
                ..
            }
        ));
        assert_eq!(random.options.moe_align, MoeAlign::Warp);
        assert!(parse(&["--perf-step", "--perf-inputs", "nan"]).is_err());
        assert!(
            parse(&[
                "--perf-inputs",
                "random",
                "--input",
                "a.npz",
                "--expected",
                "b.npz"
            ])
            .is_err()
        );
        assert!(parse(&["--perf-step", "--moe-align", "warp"]).is_err());
        assert!(!defaults.options.marlin_moe_fast);
        assert!(parse(&["--perf-step", "--marlin-moe-fast"]).is_err());
        assert!(
            parse(&[
                "--perf-step",
                "--moe-backend",
                "marlin",
                "--marlin-moe-fast-kernels",
                "fast_dir"
            ])
            .is_err()
        );
        assert!(
            parse(&[
                "--perf-step",
                "--moe-backend",
                "marlin",
                "--marlin-moe-fast-config",
                "auto"
            ])
            .is_err()
        );
        let fast = parse(&[
            "--perf-step",
            "--moe-backend",
            "marlin",
            "--marlin-moe-fast",
            "--marlin-moe-fast-kernels",
            "fast_dir",
            "--marlin-moe-fast-config",
            "marlin_nvfp4_fast_m8_k64_n128_t128_s3",
        ])
        .unwrap()
        .unwrap();
        assert!(fast.options.marlin_moe_fast);
        assert_eq!(
            fast.options.marlin_moe_fast_kernels.as_deref(),
            Some(std::path::Path::new("fast_dir"))
        );
        assert_eq!(
            fast.options.marlin_moe_fast_config.as_deref(),
            Some("marlin_nvfp4_fast_m8_k64_n128_t128_s3")
        );

        // Wave Q18: --marlin-dense-fast-decode + --marlin-dense-decode-config.
        assert!(!defaults.options.marlin_dense_fast_decode);
        assert!(defaults.options.marlin_dense_decode_config.is_none());
        assert!(parse(&["--perf-step", "--marlin-dense-fast-decode"]).is_err());
        assert!(
            parse(&[
                "--perf-step",
                "--w8a16-backend",
                "marlin",
                "--marlin-dense-decode-config",
                "auto"
            ])
            .is_err()
        );
        assert!(
            parse(&[
                "--perf-step",
                "--w8a16-backend",
                "marlin",
                "--marlin-dense-fast-decode",
                "--marlin-dense-decode-config",
                "bogus"
            ])
            .is_err()
        );
        let q18 = parse(&[
            "--perf-step",
            "--w8a16-backend",
            "marlin",
            "--marlin-dense-fast-decode",
            "--marlin-dense-decode-config",
            "marlin_dense_u8_m8_k64_n128_t128_s3",
        ])
        .unwrap()
        .unwrap();
        assert!(q18.options.marlin_dense_fast_decode);
        assert_eq!(
            q18.options.marlin_dense_decode_config.as_deref(),
            Some("marlin_dense_u8_m8_k64_n128_t128_s3")
        );

        // Wave Q24: --mtp-fc-w8a16 and --mtp-single-graph default off and validate prerequisites.
        assert!(!defaults.options.mtp_fc_w8a16);
        assert!(!defaults.options.mtp_single_graph);
        assert!(parse(&["--perf-step", "--mtp-fc-w8a16"]).is_err());
        assert!(parse(&["--perf-step", "--mtp-single-graph"]).is_err());
        assert!(parse(&["--perf-step", "--cuda-graph", "--mtp-single-graph"]).is_err());
        let q24 = parse(&[
            "--perf-step",
            "--w8a16-backend",
            "marlin",
            "--cuda-graph",
            "--fast-draft-sampling",
            "--mtp-fc-w8a16",
            "--mtp-single-graph",
        ])
        .unwrap()
        .unwrap();
        assert!(q24.options.mtp_fc_w8a16);
        assert!(q24.options.mtp_single_graph);

        // Wave D8: --marlin-dense-sk4-decode and --mtp-fc-overlap default off and validate prerequisites.
        assert!(!defaults.options.marlin_dense_sk4_decode);
        assert!(!defaults.options.mtp_fc_overlap);
        assert!(parse(&["--perf-step", "--marlin-dense-sk4-decode"]).is_err());
        assert!(parse(&["--perf-step", "--mtp-fc-overlap"]).is_err());
        assert!(
            parse(&[
                "--perf-step",
                "--w8a16-backend",
                "marlin",
                "--mtp-fc-w8a16",
                "--mtp-fc-overlap"
            ])
            .is_err()
        );
        assert!(
            parse(&[
                "--perf-step",
                "--w8a16-backend",
                "marlin",
                "--moe-zero-copy-overlap",
                "--mtp-fc-overlap"
            ])
            .is_err()
        );
        let d8 = parse(&[
            "--perf-step",
            "--w8a16-backend",
            "marlin",
            "--moe-zero-copy-overlap",
            "--marlin-dense-sk4-decode",
            "--mtp-fc-w8a16",
            "--mtp-fc-overlap",
        ])
        .unwrap()
        .unwrap();
        assert!(d8.options.marlin_dense_sk4_decode);
        assert!(d8.options.mtp_fc_overlap);

        // Wave P1: --marlin-dense-dequant-cublas & --marlin-dense-batch-decode default off and validate prerequisites.
        assert!(!defaults.options.marlin_dense_dequant_cublas);
        assert!(!defaults.options.marlin_dense_batch_decode);
        assert!(parse(&["--perf-step", "--marlin-dense-batch-decode"]).is_err());
        assert!(parse(&["--perf-step", "--marlin-dense-dequant-cublas"]).is_err());
        assert!(
            parse(&[
                "--perf-step",
                "--w8a16-backend",
                "marlin",
                "--gemm",
                "triton",
                "--marlin-dense-dequant-cublas",
            ])
            .is_err()
        );
        let p1 = parse(&[
            "--perf-step",
            "--w8a16-backend",
            "marlin",
            "--gemm",
            "cublas",
            "--marlin-dense-dequant-cublas",
            "--marlin-dense-batch-decode",
        ])
        .unwrap()
        .unwrap();
        assert!(p1.options.marlin_dense_dequant_cublas);
        assert!(p1.options.marlin_dense_batch_decode);

        // Wave V4A: --prefill-w8a8-int8-tc defaults off and validates prerequisites.
        assert!(!defaults.options.prefill_w8a8_int8_tc);
        assert!(parse(&["--perf-step", "--prefill-w8a8-int8-tc"]).is_err());
        assert!(
            parse(&[
                "--perf-step",
                "--w8a16-backend",
                "marlin",
                "--gemm",
                "triton",
                "--prefill-w8a8-int8-tc",
            ])
            .is_err()
        );
        let v4a = parse(&[
            "--perf-step",
            "--w8a16-backend",
            "marlin",
            "--gemm",
            "cublas",
            "--prefill-w8a8-int8-tc",
        ])
        .unwrap()
        .unwrap();
        assert!(v4a.options.prefill_w8a8_int8_tc);

        // Unit P14: --qsa-prefill-fast defaults off; --qsa-prefill-cuda-kernels requires it.
        assert!(!defaults.options.qsa_prefill_fast);
        assert!(defaults.options.qsa_prefill_cuda_kernels.is_none());
        let err = parse(&[
            "--perf-step",
            "--qsa-prefill-cuda-kernels",
            "qsa_prefill_cuda",
        ])
        .err()
        .unwrap();
        assert!(err.contains("--qsa-prefill-fast"), "{err}");
        let enabled = parse(&[
            "--perf-step",
            "--qsa-prefill-fast",
            "--qsa-prefill-cuda-kernels",
            "qsa_prefill_cuda",
        ])
        .unwrap()
        .unwrap();
        assert!(enabled.options.qsa_prefill_fast);
        assert!(!enabled.options.qsa_prefill_attn_tc);
        assert_eq!(
            enabled.options.qsa_prefill_cuda_kernels,
            Some(std::path::PathBuf::from("qsa_prefill_cuda"))
        );

        // Wave V5A: --qsa-prefill-attn-tc defaults off and accepts --qsa-prefill-cuda-kernels.
        assert!(!defaults.options.qsa_prefill_attn_tc);
        let tc = parse(&[
            "--perf-step",
            "--qsa-prefill-attn-tc",
            "--qsa-prefill-cuda-kernels",
            "qsa_prefill_cuda",
        ])
        .unwrap()
        .unwrap();
        assert!(tc.options.qsa_prefill_attn_tc);
        assert!(!tc.options.qsa_prefill_fast);
        assert_eq!(
            tc.options.qsa_prefill_cuda_kernels,
            Some(std::path::PathBuf::from("qsa_prefill_cuda"))
        );

        // Unit P25 + Wave Q31: --qsa-scores-cuda-decode & --qsa-cuda-select-split default off and validate.
        assert!(!defaults.options.qsa_scores_cuda);
        assert!(!defaults.options.qsa_scores_cuda_decode);
        assert!(!defaults.options.qsa_prep_fused_cuda);
        assert!(!defaults.options.qsa_visible_tile_loop);
        assert!(!defaults.options.qsa_scores_fused_hist);
        assert!(parse(&["--perf-step", "--qsa-scores-fused-hist"]).is_err());
        assert!(parse(&["--perf-step", "--qsa-visible-tile-loop"]).is_err());
        assert!(!defaults.options.qsa_cuda_select_split);
        assert!(defaults.options.qsa_scores_cuda_kernels.is_none());
        let err = parse(&[
            "--perf-step",
            "--qsa-scores-cuda-kernels",
            "qsa_scores_cuda",
        ])
        .err()
        .unwrap();
        assert!(err.contains("--qsa-scores-cuda"), "{err}");
        let err = parse(&["--perf-step", "--qsa-scores-cuda-decode"])
            .err()
            .unwrap();
        assert!(err.contains("--qsa-scores-cuda"), "{err}");
        let err = parse(&["--perf-step", "--qsa-cuda-select-split"])
            .err()
            .unwrap();
        assert!(err.contains("--qsa-cuda-select"), "{err}");
        let scores_on = parse(&[
            "--perf-step",
            "--qsa-scores-cuda",
            "--qsa-scores-cuda-decode",
            "--qsa-scores-cuda-kernels",
            "qsa_scores_cuda",
            "--qsa-cuda-select",
            "--qsa-cuda-select-split",
            "--qsa-prep-fused-cuda",
            "--qsa-visible-tile-loop",
            "--qsa-scores-fused-hist",
        ])
        .unwrap()
        .unwrap();
        assert!(scores_on.options.qsa_scores_cuda);
        assert!(scores_on.options.qsa_scores_cuda_decode);
        assert!(scores_on.options.qsa_cuda_select);
        assert!(scores_on.options.qsa_prep_fused_cuda);
        assert!(scores_on.options.qsa_visible_tile_loop);
        assert!(scores_on.options.qsa_scores_fused_hist);
        assert!(scores_on.options.qsa_cuda_select_split);
        assert_eq!(
            scores_on.options.qsa_scores_cuda_kernels,
            Some(std::path::PathBuf::from("qsa_scores_cuda"))
        );

        // Unit P22 / Wave Q1b / Wave Q7b / Wave Q15: --max-step-tokens defaults to None (80); opt-in 80..=4096.
        assert!(defaults.options.max_step_tokens.is_none());
        assert!(!defaults.options.qwen_moe_fused_swiglu);
        assert!(parse(&["--perf-step", "--qwen-moe-fused-swiglu"]).is_err());
        assert!(
            parse(&[
                "--perf-step",
                "--moe-backend",
                "marlin-hybrid",
                "--marlin-moe-fast",
                "--qwen-moe-fused-swiglu",
            ])
            .is_err()
        );
        assert!(
            parse(&[
                "--perf-step",
                "--moe-backend",
                "marlin",
                "--qwen-moe-fused-swiglu",
            ])
            .is_err()
        );
        assert!(
            parse(&[
                "--perf-step",
                "--moe-backend",
                "marlin",
                "--marlin-moe-fast",
                "--marlin-moe-fast-config",
                "marlin_nvfp4_fast_m8_k64_n128_t128_s3",
                "--qwen-moe-fused-swiglu",
            ])
            .is_err()
        );
        assert!(parse(&["--perf-step", "--max-step-tokens", "79"]).is_err());
        assert!(parse(&["--perf-step", "--max-step-tokens", "4097"]).is_err());
        assert!(parse(&["--perf-step", "--perf-tokens", "4097"]).is_err());
        assert!(parse(&["--perf-step", "--perf-tokens", "160"]).is_err());
        for m in ["3072", "4096"] {
            let parsed = parse(&["--perf-step", "--perf-tokens", m, "--max-step-tokens", m])
                .unwrap()
                .unwrap();
            assert_eq!(parsed.options.max_step_tokens, Some(m.parse().unwrap()));
        }
        let large = parse(&[
            "--perf-step",
            "--perf-tokens",
            "1536",
            "--max-step-tokens",
            "2048",
            "--moe-backend",
            "marlin",
            "--marlin-moe-fast",
            "--qwen-moe-block-size",
            "auto64",
            "--qwen-moe-fused-swiglu",
            "--gdn-kernels",
            "cuda-hybrid",
            "--gdn-cuda-kernels",
            "gdn_cuda",
            "--w8a16-backend",
            "marlin",
            "--int8-projections",
            "gdn_out,lm_head",
            "--router-cuda-kernels",
            "router_cuda",
        ])
        .unwrap()
        .unwrap();
        assert_eq!(large.options.max_step_tokens, Some(2048));
        assert_eq!(large.options.qwen_moe_block_size, QwenMoeBlockSize::Auto64);
        assert!(large.options.qwen_moe_fused_swiglu);
        assert_eq!(large.options.gdn_kernels, GdnKernels::CudaHybrid);
        assert_eq!(
            large.options.gdn_cuda_kernels,
            Some(std::path::PathBuf::from("gdn_cuda"))
        );
        assert_eq!(
            large.options.int8_projections,
            vec![Int8ProjectionFamily::GdnOut, Int8ProjectionFamily::LmHead]
        );
        assert_eq!(
            large.options.router_cuda_kernels,
            Some(std::path::PathBuf::from("router_cuda"))
        );
        // Explicit router pack with --qwen-fast-moe-align is accepted even at default step cap.
        let fast_align = parse(&[
            "--perf-step",
            "--moe-backend",
            "marlin",
            "--qwen-fast-moe-align",
            "--router-cuda-kernels",
            "router_cuda",
        ])
        .unwrap()
        .unwrap();
        assert!(fast_align.options.qwen_fast_moe_align);
        assert_eq!(
            fast_align.options.router_cuda_kernels,
            Some(std::path::PathBuf::from("router_cuda"))
        );

        // Wave Q5c / Q8a / Q10a: --qwen-hc-cuda*, --gdn-kernels cuda-chunk, --qwen-fused-router-align.
        assert_eq!(defaults.options.qwen_hc_cuda, QwenHcCudaMode::Off);
        assert!(defaults.options.qwen_hc_cuda_kernels.is_none());
        assert_eq!(defaults.options.qwen_hc_cuda_max_m, 16);
        assert!(!defaults.options.qwen_hc_up_repacked);
        assert!(!defaults.options.qwen_hc_cuda_v5);
        assert!(defaults.options.gdn_chunk_cuda_kernels.is_none());
        assert!(!defaults.options.qwen_fused_router_align);
        assert!(!defaults.options.qwen_router_align_v2);
        assert!(parse(&["--perf-step", "--qwen-hc-cuda", "bf16"]).is_err());
        assert!(parse(&["--perf-step", "--qwen-hc-cuda-kernels", "hc_cuda"]).is_err());
        assert!(parse(&["--perf-step", "--qwen-hc-cuda-max-m", "8"]).is_err());
        assert!(parse(&["--perf-step", "--qwen-hc-cuda-max-m", "0"]).is_err());
        assert!(parse(&["--perf-step", "--qwen-hc-cuda-max-m", "17"]).is_err());
        assert!(parse(&["--perf-step", "--qwen-hc-up-repacked"]).is_err());
        assert!(parse(&["--perf-step", "--qwen-hc-cuda-v5"]).is_err());
        assert!(
            parse(&[
                "--perf-step",
                "--hc-kernels",
                "fused-exact",
                "--qwen-hc-cuda",
                "bf16",
                "--qwen-hc-up-repacked",
            ])
            .err()
            .unwrap()
            .contains("--qwen-hc-cuda w8a16")
        );
        assert!(
            parse(&[
                "--perf-step",
                "--hc-kernels",
                "fused-exact",
                "--qwen-hc-cuda",
                "bf16",
                "--qwen-hc-cuda-v5",
            ])
            .err()
            .unwrap()
            .contains("--qwen-hc-cuda w8a16")
        );
        assert!(parse(&["--perf-step", "--gdn-chunk-cuda-kernels", "gdn_chunk_cuda"]).is_err());
        for hc_mode in ["bf16", "w8a16"] {
            assert!(
                parse(&[
                    "--perf-step",
                    "--hc-kernels",
                    "fused-exact",
                    "--qwen-hc-cuda",
                    hc_mode,
                    "--w8a16-backend",
                    "marlin",
                    "--int8-projections",
                    "hc",
                ])
                .is_err()
            );
        }
        assert!(parse(&["--perf-step", "--qwen-fused-router-align"]).is_err());
        assert!(
            parse(&[
                "--perf-step",
                "--moe-zero-copy-overlap",
                "--qwen-fused-router-align",
            ])
            .is_err()
        );
        assert!(parse(&["--perf-step", "--qwen-router-align-v2"]).is_err());
        assert!(
            parse(&[
                "--perf-step",
                "--moe-zero-copy-overlap",
                "--qwen-router-align-v2",
            ])
            .is_err()
        );
        assert!(
            parse(&[
                "--perf-step",
                "--moe-zero-copy-overlap",
                "--moe-backend",
                "marlin-hybrid",
                "--qwen-router-align-v2",
            ])
            .is_err()
        );
        let hc_and_fused = parse(&[
            "--perf-step",
            "--hc-kernels",
            "fused-exact",
            "--qwen-hc-cuda",
            "w8a16",
            "--qwen-hc-cuda-kernels",
            "hc_cuda",
            "--qwen-hc-cuda-max-m",
            "12",
            "--qwen-hc-up-repacked",
            "--qwen-hc-cuda-v5",
            "--gdn-kernels",
            "cuda-chunk",
            "--gdn-cuda-kernels",
            "gdn_cuda",
            "--gdn-chunk-cuda-kernels",
            "gdn_chunk_cuda",
            "--moe-backend",
            "marlin",
            "--moe-zero-copy-overlap",
            "--qwen-fused-router-align",
            "--qwen-router-align-v2",
        ])
        .unwrap()
        .unwrap();
        assert_eq!(hc_and_fused.options.qwen_hc_cuda, QwenHcCudaMode::W8a16);
        assert_eq!(
            hc_and_fused.options.qwen_hc_cuda_kernels,
            Some(std::path::PathBuf::from("hc_cuda"))
        );
        assert_eq!(hc_and_fused.options.qwen_hc_cuda_max_m, 12);
        assert!(hc_and_fused.options.qwen_hc_up_repacked);
        assert!(hc_and_fused.options.qwen_hc_cuda_v5);
        assert_eq!(hc_and_fused.options.gdn_kernels, GdnKernels::CudaChunk);
        assert_eq!(
            hc_and_fused.options.gdn_chunk_cuda_kernels,
            Some(std::path::PathBuf::from("gdn_chunk_cuda"))
        );
        assert!(hc_and_fused.options.qwen_fused_router_align);
        assert!(hc_and_fused.options.qwen_router_align_v2);

        // Wave D7 (Q47): --qwen-fused-mlp-tc & --small-gemm-cuda-kernels.
        assert!(!defaults.options.qwen_fused_mlp_tc);
        assert!(defaults.options.small_gemm_cuda_kernels.is_none());
        assert!(
            parse(&[
                "--perf-step",
                "--small-gemm-cuda-kernels",
                "small_gemm_cuda"
            ])
            .err()
            .unwrap()
            .contains("--qwen-fused-mlp-tc")
        );
        assert!(
            parse(&["--perf-step", "--gemm", "cublas", "--qwen-fused-mlp-tc"])
                .err()
                .unwrap()
                .contains("--small-gemm fused")
        );
        assert!(
            parse(&[
                "--perf-step",
                "--small-gemm",
                "fused",
                "--qwen-fused-mlp-tc"
            ])
            .err()
            .unwrap()
            .contains("--gemm cublas")
        );
        let d7 = parse(&[
            "--perf-step",
            "--gemm",
            "cublas",
            "--small-gemm",
            "fused",
            "--qwen-fused-mlp-tc",
            "--small-gemm-cuda-kernels",
            "small_gemm_cuda",
        ])
        .unwrap()
        .unwrap();
        assert!(d7.options.qwen_fused_mlp_tc);
        assert_eq!(
            d7.options.small_gemm_cuda_kernels,
            Some(std::path::PathBuf::from("small_gemm_cuda"))
        );

        // Unit P23: startup-only & static-JSON cuBLASLt autotuning flags.
        assert!(!defaults.options.cublaslt_autotune_startup);
        assert!(defaults.options.cublaslt_tuning.is_none());
        assert!(defaults.options.save_cublaslt_tuning.is_none());
        let err = parse(&[
            "--perf-step",
            "--gemm",
            "cublas",
            "--save-cublaslt-tuning",
            "out.json",
        ])
        .err()
        .expect("--save-cublaslt-tuning without --cublaslt-autotune-startup must fail");
        assert!(
            err.contains("--save-cublaslt-tuning") && err.contains("--cublaslt-autotune-startup"),
            "{err}"
        );
        let err = parse(&["--perf-step", "--cublaslt-autotune-startup"])
            .err()
            .expect("--cublaslt-autotune-startup with default --gemm triton must fail");
        assert!(
            err.contains("--cublaslt-autotune-startup") && err.contains("--gemm cublas"),
            "{err}"
        );
        let err = parse(&["--perf-step", "--cublaslt-tuning", "in.json"])
            .err()
            .expect("--cublaslt-tuning with default --gemm triton must fail");
        assert!(
            err.contains("--cublaslt-tuning") && err.contains("--gemm cublas"),
            "{err}"
        );
        let p23 = parse(&[
            "--perf-step",
            "--gemm",
            "cublas",
            "--cublaslt-autotune-startup",
            "--cublaslt-tuning",
            "in.json",
            "--save-cublaslt-tuning",
            "out.json",
        ])
        .unwrap()
        .unwrap();
        assert!(p23.options.cublaslt_autotune_startup);
        assert_eq!(
            p23.options.cublaslt_tuning,
            Some(std::path::PathBuf::from("in.json"))
        );
        assert_eq!(
            p23.options.save_cublaslt_tuning,
            Some(std::path::PathBuf::from("out.json"))
        );

        // Unit P19: --qsa-decode-cuda defaults off; strict validation on splits and kernels.
        assert!(!defaults.options.qsa_decode_cuda);
        assert!(defaults.options.qsa_decode_cuda_splits.is_none());
        let err = parse(&["--perf-step", "--qsa-decode-cuda-splits", "auto"])
            .err()
            .unwrap();
        assert!(err.contains("--qsa-decode-cuda"), "{err}");
        let err = parse(&[
            "--perf-step",
            "--qsa-decode-cuda",
            "--qsa-decode-cuda-splits",
            "3",
        ])
        .err()
        .unwrap();
        assert!(err.contains("--qsa-decode-cuda-splits"), "{err}");
        let dec = parse(&[
            "--perf-step",
            "--qsa-decode-cuda",
            "--qsa-decode-cuda-splits",
            "4",
            "--qsa-prefill-cuda-kernels",
            "qsa_prefill_cuda",
        ])
        .unwrap()
        .unwrap();
        assert!(dec.options.qsa_decode_cuda);
        assert!(!dec.options.qsa_prefill_fast);
        assert_eq!(
            dec.options.qsa_decode_cuda_splits,
            Some(super::QsaDecodeCudaSplits::Fixed(4))
        );
        assert_eq!(
            dec.options.qsa_prefill_cuda_kernels,
            Some(std::path::PathBuf::from("qsa_prefill_cuda"))
        );

        // Unit P26: --fast-ple-stage defaults off and is opt-in.
        assert!(!defaults.options.fast_ple_stage);
        let p26 = parse(&["--perf-step", "--fast-ple-stage"])
            .unwrap()
            .unwrap();
        assert!(p26.options.fast_ple_stage);

        // Wave Q21: --gdn-decode-fast defaults off and requires cuda-warp|cuda-hybrid|cuda-chunk.
        assert!(!defaults.options.gdn_decode_fast);
        let err = parse(&["--perf-step", "--gdn-decode-fast"])
            .err()
            .expect("--gdn-decode-fast without cuda GDN mode must fail");
        assert!(err.contains("--gdn-decode-fast"), "{err}");
        for mode in ["cuda-warp", "cuda-hybrid", "cuda-chunk"] {
            let parsed = parse(&["--perf-step", "--gdn-kernels", mode, "--gdn-decode-fast"])
                .unwrap()
                .unwrap();
            assert!(parsed.options.gdn_decode_fast);
        }

        // Wave Q23a & Q23b: --qwen-moe-m8-grid4 and --qsa-prep-overlap default off;
        // --qwen-moe-m8-grid4 requires --marlin-moe-fast.
        assert!(!defaults.options.qwen_moe_m8_grid4);
        assert!(!defaults.options.qsa_prep_overlap);
        let err = parse(&["--perf-step", "--qwen-moe-m8-grid4"])
            .err()
            .expect("--qwen-moe-m8-grid4 without --marlin-moe-fast must fail");
        assert!(err.contains("--marlin-moe-fast"), "{err}");
        let q23 = parse(&[
            "--perf-step",
            "--moe-backend",
            "marlin",
            "--marlin-moe-fast",
            "--qwen-moe-m8-grid4",
            "--qsa-prep-overlap",
        ])
        .unwrap()
        .unwrap();
        assert!(q23.options.qwen_moe_m8_grid4);
        assert!(q23.options.qsa_prep_overlap);
        assert!(!q23.options.fast_commit);
        let d4 = parse(&["--perf-step", "--qsa-prep-overlap", "--fast-commit"])
            .unwrap()
            .unwrap();
        assert!(d4.options.fast_commit);

        // Wave D10: --qwen-moe-w2-dp, --fast-argmax-cuda, --gdn-fused-norm default off and
        // enforce their prerequisites cleanly.
        assert!(!defaults.options.qwen_moe_w2_dp);
        assert!(!defaults.options.fast_argmax_cuda);
        assert!(!defaults.options.gdn_fused_norm);
        assert!(
            parse(&["--perf-step", "--qwen-moe-w2-dp"])
                .err()
                .unwrap()
                .contains("--qwen-moe-w2-dp")
        );
        assert!(
            parse(&[
                "--perf-step",
                "--moe-backend",
                "marlin",
                "--marlin-moe-fast",
                "--marlin-moe-fast-config",
                "marlin_nvfp4_fast_m8_k64_n128_t128_s3",
                "--qwen-moe-w2-dp",
            ])
            .err()
            .unwrap()
            .contains("--marlin-moe-fast-config auto")
        );
        assert!(
            parse(&["--perf-step", "--fast-argmax-cuda"])
                .err()
                .unwrap()
                .contains("--fast-argmax-cuda")
        );
        assert!(
            parse(&[
                "--perf-step",
                "--gdn-kernels",
                "cuda-warp",
                "--gdn-fused-norm"
            ])
            .err()
            .unwrap()
            .contains("--gdn-fused-norm")
        );
        let d10 = parse(&[
            "--perf-step",
            "--moe-backend",
            "marlin",
            "--marlin-moe-fast",
            "--qwen-moe-w2-dp",
            "--fast-draft-sampling",
            "--fast-argmax-cuda",
            "--gdn-kernels",
            "cuda-warp",
            "--gdn-decode-fast",
            "--gdn-fused-norm",
        ])
        .unwrap()
        .unwrap();
        assert!(d10.options.qwen_moe_w2_dp);
        assert!(d10.options.fast_argmax_cuda);
        assert!(d10.options.gdn_fused_norm);

        // Wave D12: --fast-presence-topk20 defaults off and requires --fast-draft-sampling.
        assert!(!defaults.options.fast_presence_topk20);
        assert!(
            parse(&["--perf-step", "--fast-presence-topk20"])
                .err()
                .unwrap()
                .contains("--fast-presence-topk20")
        );
        let d12 = parse(&[
            "--perf-step",
            "--fast-draft-sampling",
            "--fast-presence-topk20",
        ])
        .unwrap()
        .unwrap();
        assert!(d12.options.fast_presence_topk20);

        // Wave P3: all new flags default off (qwen_hc_cuda_max_m=16) and validate dependencies.
        assert!(!defaults.options.qsa_scores_prefill_m32);
        assert!(!defaults.options.qsa_prep_overlap_prefill);
        assert!(!defaults.options.qwen_moe_reduce_v2_all_m);
        assert!(!defaults.options.qwen_moe_w2_dp_batch);
        assert!(!defaults.options.qwen_fast_moe_align_decode);
        assert!(!defaults.options.qwen_skip_prefill_final_hc);
        assert_eq!(defaults.options.qwen_hc_cuda_max_m, 16);

        assert!(parse(&["--perf-step", "--qsa-scores-prefill-m32"]).is_err());
        assert!(parse(&["--perf-step", "--qwen-moe-reduce-v2-all-m"]).is_err());
        assert!(parse(&["--perf-step", "--qwen-moe-w2-dp-batch"]).is_err());
        assert!(parse(&["--perf-step", "--qwen-fast-moe-align-decode"]).is_err());
        assert!(parse(&["--perf-step", "--qwen-skip-prefill-final-hc"]).is_err());
        assert!(
            parse(&[
                "--perf-step",
                "--hc-kernels",
                "fused-exact",
                "--qwen-hc-cuda",
                "w8a16",
                "--qwen-hc-cuda-max-m",
                "64",
            ])
            .is_err()
        );
        assert!(
            parse(&[
                "--perf-step",
                "--hc-kernels",
                "fused-exact",
                "--qwen-hc-cuda",
                "w8a16",
                "--qwen-hc-cuda-v5",
                "--qwen-hc-cuda-max-m",
                "65",
            ])
            .is_err()
        );

        let p3 = parse(&[
            "--perf-step",
            "--hc-kernels",
            "fused-exact",
            "--qwen-hc-cuda",
            "w8a16",
            "--qwen-hc-cuda-v5",
            "--qwen-hc-cuda-max-m",
            "64",
            "--qsa-scores-cuda",
            "--qsa-scores-prefill-m32",
            "--qsa-prep-overlap-prefill",
            "--moe-zero-copy-overlap",
            "--qwen-moe-reduce-v2-all-m",
            "--moe-backend",
            "marlin",
            "--marlin-moe-fast",
            "--qwen-moe-w2-dp",
            "--qwen-moe-w2-dp-batch",
            "--qwen-fast-moe-align-decode",
            "--qwen-prefill-last-logits",
            "--qwen-skip-prefill-final-hc",
        ])
        .unwrap()
        .unwrap();
        assert_eq!(p3.options.qwen_hc_cuda_max_m, 64);
        assert!(p3.options.qsa_scores_prefill_m32);
        assert!(p3.options.qsa_prep_overlap_prefill);
        assert!(p3.options.qwen_moe_reduce_v2_all_m);
        assert!(p3.options.qwen_moe_w2_dp_batch);
        assert!(p3.options.qwen_fast_moe_align_decode);
        assert!(p3.options.qwen_skip_prefill_final_hc);

        // Wave P4a + P4b: --fast-batch-topk and --mtp-batch-fast default off and validate prerequisites.
        assert!(!defaults.options.fast_batch_topk);
        assert!(!defaults.options.mtp_batch_fast);
        assert!(
            parse(&["--perf-step", "--fast-batch-topk"])
                .err()
                .unwrap()
                .contains("--fast-batch-topk")
        );
        assert!(
            parse(&[
                "--perf-step",
                "--cuda-graph",
                "--fast-draft-sampling",
                "--mtp-batch-fast",
            ])
            .err()
            .unwrap()
            .contains("--mtp-batch-fast requires --mtp-single-graph")
        );
        let p4 = parse(&[
            "--perf-step",
            "--cuda-graph",
            "--fast-draft-sampling",
            "--fast-batch-topk",
            "--mtp-single-graph",
            "--mtp-batch-fast",
        ])
        .unwrap()
        .unwrap();
        assert!(p4.options.fast_batch_topk);
        assert!(p4.options.mtp_batch_fast);
    }

    #[test]
    fn graph_perf_rejects_prefill_instead_of_silent_eager_timing() {
        let error = validate_perf_step_graph(true, true, 9).unwrap_err();
        assert!(error.contains("prefill always runs eagerly"));
        assert!(validate_perf_step_graph(true, true, 80).is_err());
        for tokens in 1..=8 {
            assert!(validate_perf_step_graph(true, true, tokens).is_ok());
        }
        assert!(validate_perf_step_graph(true, false, 80).is_ok());
        assert!(validate_perf_step_graph(false, true, 80).is_ok());

        // Wave Q27: --perf-step --cuda-graph --perf-tokens 6..=8 auto-sizes max_decode_tokens,
        // while 1..=5 leaves max_decode_tokens as None (0 B default delta).
        let parse = |extra: &[&str]| {
            let mut argv = vec![
                "--package".to_owned(),
                "p.qep".to_owned(),
                "--kernels".to_owned(),
                "k".to_owned(),
            ];
            argv.extend(extra.iter().map(|s| (*s).to_owned()));
            parse_arguments(argv.into_iter())
        };
        let base = parse(&["--perf-step", "--cuda-graph", "--perf-tokens", "5"])
            .unwrap()
            .unwrap();
        assert_eq!(base.options.max_decode_tokens, None);
        for tokens in [6usize, 7, 8] {
            let arg = tokens.to_string();
            let parsed = parse(&["--perf-step", "--cuda-graph", "--perf-tokens", &arg])
                .unwrap()
                .unwrap();
            assert_eq!(parsed.options.max_decode_tokens, Some(tokens));
        }
        assert!(
            parse(&[
                "--perf-step",
                "--cuda-graph",
                "--max-decode-tokens",
                "6",
                "--perf-tokens",
                "8",
            ])
            .is_err()
        );
        assert!(parse(&["--perf-step", "--max-decode-tokens", "4"]).is_err());
        assert!(parse(&["--perf-step", "--max-decode-tokens", "9"]).is_err());
    }

    #[test]
    fn layer_ranges_accept_rust_and_dash_forms() {
        assert_eq!(parse_layers("0..3"), Ok((0, 2)));
        assert_eq!(parse_layers("0..=2"), Ok((0, 2)));
        assert_eq!(parse_layers("1-2"), Ok((1, 2)));
        assert_eq!(parse_layers("2"), Ok((2, 2)));
        assert!(parse_layers("0..0").is_err());
        assert!(parse_layers("2-1").is_err());
        assert!(parse_layers("x").is_err());
    }

    #[test]
    fn wave_p5_prefill_gdn_hc_flags_default_off_and_validate() {
        let parse = |extra: &[&str]| {
            let mut argv = vec![
                "--package".to_owned(),
                "p.qep".to_owned(),
                "--kernels".to_owned(),
                "k".to_owned(),
            ];
            argv.extend(extra.iter().map(|s| (*s).to_owned()));
            parse_arguments(argv.into_iter())
        };
        let defaults = parse(&["--perf-step"]).unwrap().unwrap();
        assert!(!defaults.options.gdn_prefill_conv_fused);
        assert!(!defaults.options.gdn_prefill_norm_cuda);
        assert!(!defaults.options.qwen_hc_gated_mix_cuda);

        assert!(
            parse(&["--perf-step", "--gdn-prefill-conv-fused"])
                .err()
                .unwrap()
                .contains("--gdn-kernels cuda-chunk")
        );
        assert!(
            parse(&["--perf-step", "--gdn-prefill-norm-cuda"])
                .err()
                .unwrap()
                .contains("--gdn-prefill-norm-cuda")
        );
        assert!(
            parse(&["--perf-step", "--qwen-hc-gated-mix-cuda"])
                .err()
                .unwrap()
                .contains("--qwen-hc-cuda")
        );

        let p5 = parse(&[
            "--perf-step",
            "--gdn-kernels",
            "cuda-chunk",
            "--gdn-prefill-conv-fused",
            "--gdn-prefill-norm-cuda",
            "--hc-kernels",
            "fused-exact",
            "--qwen-hc-cuda",
            "w8a16",
            "--qwen-hc-gated-mix-cuda",
        ])
        .unwrap()
        .unwrap();
        assert!(p5.options.gdn_prefill_conv_fused);
        assert!(p5.options.gdn_prefill_norm_cuda);
        assert!(p5.options.qwen_hc_gated_mix_cuda);

        // Wave V2A flags: default off, validated, and accepted when prerequisites hold.
        assert!(!defaults.options.qwen_fused_shared_down);
        assert!(!defaults.options.small_gemm_prepack_b);
        assert!(!defaults.options.qwen_hc_down_n24_sk5);
        assert!(!defaults.options.qwen_hc_combine_160);
        assert!(!defaults.options.gdn_linear_conv_window_commit);
        assert!(parse(&["--perf-step", "--qwen-fused-shared-down"]).is_err());
        assert!(parse(&["--perf-step", "--small-gemm-prepack-b"]).is_err());
        assert!(parse(&["--perf-step", "--qwen-hc-combine-160"]).is_err());
        assert!(parse(&["--perf-step", "--qwen-hc-down-n24-sk5"]).is_err());
        assert!(parse(&["--perf-step", "--gdn-linear-conv-window-commit"]).is_err());
        let v2a = parse(&[
            "--perf-step",
            "--gemm",
            "cublas",
            "--qwen-fused-shared-down",
            "--small-gemm-prepack-b",
            "--small-gemm-cuda-kernels",
            "small_gemm_cuda",
            "--hc-kernels",
            "fused-exact",
            "--qwen-hc-cuda",
            "w8a16",
            "--qwen-hc-cuda-v5",
            "--qwen-hc-down-n24-sk5",
            "--qwen-hc-combine-160",
            "--gdn-kernels",
            "cuda-chunk",
            "--gdn-decode-fast",
            "--gdn-linear-conv-window-commit",
        ])
        .unwrap()
        .unwrap();
        assert!(v2a.options.qwen_fused_shared_down);
        assert!(v2a.options.small_gemm_prepack_b);
        assert!(v2a.options.qwen_hc_down_n24_sk5);
        assert!(v2a.options.qwen_hc_combine_160);
        assert!(v2a.options.gdn_linear_conv_window_commit);

        // Wave V5B flags: default off, validated, and accepted when prerequisites hold.
        assert!(!defaults.options.gdn_delta_replay_v2);
        assert!(!defaults.options.qwen_router_align_v2_batch);
        assert!(!defaults.options.qwen_small_bf16_tc);
        assert!(!defaults.options.qwen_fused_shared_down_n16);
        assert!(parse(&["--perf-step", "--gdn-delta-replay-v2"]).is_err());
        assert!(parse(&["--perf-step", "--qwen-router-align-v2-batch"]).is_err());
        assert!(parse(&["--perf-step", "--qwen-small-bf16-tc"]).is_err());
        assert!(parse(&["--perf-step", "--qwen-fused-shared-down-n16"]).is_err());
        let v5b = parse(&[
            "--perf-step",
            "--gemm",
            "cublas",
            "--moe-backend",
            "marlin",
            "--moe-zero-copy-overlap",
            "--qwen-router-align-v2-batch",
            "--qwen-fused-shared-down",
            "--qwen-fused-shared-down-n16",
            "--qwen-small-bf16-tc",
            "--small-gemm-cuda-kernels",
            "small_gemm_cuda",
            "--gdn-kernels",
            "cuda-chunk",
            "--gdn-delta-replay",
            "--gdn-delta-replay-v2",
        ])
        .unwrap()
        .unwrap();
        assert!(v5b.options.gdn_delta_replay_v2);
        assert!(v5b.options.qwen_router_align_v2_batch);
        assert!(v5b.options.qwen_small_bf16_tc);
        assert!(v5b.options.qwen_fused_shared_down_n16);
    }
}
