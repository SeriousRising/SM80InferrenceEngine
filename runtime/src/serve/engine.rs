//! Shared native-engine setup and the generation loop used by
//! `sm80-generate` (setup only; it keeps its reporting loop) and
//! `sm80-serve` (setup + [`NativeEngine`]). Executors borrow their worker's CUDA contexts.

use std::error::Error;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, mpsc};

use serde_json::Value;

use crate::cuda::{Context, CublasLtTuning};
use crate::execution_package::{ExecutionPackage, ExecutionShape, PackageError, ValidatedPackage};
use crate::executor::dspark::DSPARK_MAX_DRAFTS;
use crate::executor::generate::{
    BatchedGenerator, BatchedRequest, BatchedVerifyTiming, MtpDraftStop, MtpPipelineFinish,
    PeerAccess, PendingVerify, PpPayloadMode, PpPeerRequest, PrefillAbsorb, PrefillStepInput,
    TwoRankGenerator, absorb_prefill, draft_with_async_prefetch_and_post_launch,
};
use crate::executor::inkling2::MAX_STEP_TOKENS_LIMIT as MAX_INKLING2_STEP_TOKENS;
use crate::executor::inkling2::{Inkling2KernelDirs, MAX_SLOTS_LIMIT as INKLING2_MAX_SLOTS};
use crate::executor::mtp::{
    Accepted, AdaptiveMtpConfig, BatchedMtpDrafter, DEFAULT_ADAPTIVE_MTP_MIN_BATCH,
    DEFAULT_ADAPTIVE_MTP_MIN_DRAFTS, DEFAULT_ADAPTIVE_MTP_THRESHOLD, DraftNextInput, ForcedRows,
    MAX_DRAFTS, MtpDrafter, draft_next_round_with_hook, forced_accept, forced_rows_of,
    should_stop_adaptive,
};
use crate::executor::tree_spec::{
    DEFAULT_TREE_BRANCH_THRESHOLD, MAX_TREE_NODES, MtpTreeConfig, MtpTreeTopology, TreeProposals,
    TreeSpec,
};
use crate::executor::{
    DEFAULT_MAX_CONTEXT, DEFAULT_PP_SPLIT, DraftHead, DraftVocab, ExecutorError, ExecutorOptions,
    GdnKernels, GemmBackend, GemmFamily, HC_CUDA_DEFAULT_MAX_M, HC_CUDA_MAX_M, HIDDEN_SIZE,
    HcKernels, Int8ProjectionFamily, Layer0Executor, MAX_EXTENDED_DRAFTS, MAX_LARGE_STEP_TOKENS,
    MAX_REQUESTS, MAX_STEP_TOKENS, MarlinDenseTiles, MoeAlign, MoeBackend, QsaDecodeCudaSplits,
    QwenHcCudaMode, QwenMoeBlockSize, Request, SkinnyBf16Mode, SmallGemm, VOCAB_SIZE, W8a16Backend,
    open_host_tensors_deferred_ple_shared_cache, open_host_tensors_from_manifest_cached,
    open_host_tensors_from_manifest_shared_cache, pp_layer_ranges,
    validate_marlin_dense_decode_config,
};
use crate::host_tensors::{MappedFile, VerifiedHostCache};
use crate::ple::PrefetchRequest;

use super::lookup_shadow::{LookupShadow, LookupTotals};
use super::openai::ApiError;
use super::tokenizer::{DEFAULT_READ_TIMEOUT, TokenizerCommand};
use super::tool_calls::{HeaderIds, forced_next};
use crate::executor::sample::{Proposal, Sampling, draft, verify};

/// Default context position threshold for `--mtp-c1-deep-drafts` (Wave D13b):
/// 32,768 tokens (8,192 QSA compressed blocks), where linear `M * ctx` scoring
/// and attention cost begins to dominate solo `c1` verify latency.
pub const DEFAULT_MTP_C1_DEEP_CONTEXT: usize = 32_768;

/// Every engine flag shared by `sm80-generate` and `sm80-serve`.
#[derive(Clone)]
pub struct EngineConfig {
    pub inkling_loop_cd_logits: bool,
    pub inkling_loop_cd_omega: f32,
    pub inkling_loop_cd_adaptive: bool,
    pub inkling_loop_cd_non_thinking_only: bool,
    pub inkling_loop_cd_preserve_control_tokens: bool,
    inkling_loop_cd_cli: LoopCdCli,
    pub rank0_package: Option<PathBuf>,
    pub rank1_package: Option<PathBuf>,
    pub mtp_package: Option<PathBuf>,
    pub mtp: usize,
    /// Optional single-request (`c1`) Qwen 3.8 MTP draft width (`--mtp-c1-drafts N`, `1..=7`,
    /// Wave Q27). When set, solo requests draft `N` tokens while batched (`c2+`) requests draft
    /// `--mtp` tokens. Default `None` keeps fixed `--mtp` at all concurrencies.
    pub mtp_c1_drafts: Option<usize>,
    /// Wave D10d (Q50) / Wave D11c (`--mtp-c1-adaptive-ema`): pure-host per-request rolling EMA of
    /// accepted drafts (`alpha = 0.25`, initial `4.0`) mapping solo `c1` requests to 2 discrete
    /// hysteresis buckets (`Low = 4` below `2.45`, `High = c1_drafts` above `2.65`).
    /// Requires `--mtp-c1-drafts >= 6`; default off.
    pub mtp_c1_adaptive_ema: bool,
    /// Wave D13b (`--mtp-c1-deep-drafts N`): deterministic solo `c1` draft width once the solo
    /// slot's context position reaches `mtp_c1_deep_context` (default `32_768`).
    /// Requires `--mtp` and `--mtp-c1-drafts` with `1 <= N <= mtp_c1_drafts`; cannot combine with
    /// `--mtp-c1-adaptive-ema`; default `None` (off).
    pub mtp_c1_deep_drafts: Option<usize>,
    /// Wave D13b (`--mtp-c1-deep-context POS`): context position threshold for
    /// `--mtp-c1-deep-drafts` (default `32_768`, requires `--mtp-c1-deep-drafts`, must be `>= 1`).
    pub mtp_c1_deep_context: Option<usize>,
    /// Wave P4a (`--mtp-batch-drafts N`): optional batch-aware MTP draft width for high-batch
    /// rounds (`batch.len() >= 4`, e.g. `c8` = 4 reqs/group, `c16` = 8 reqs/group), leaving
    /// `c1` on `--mtp-c1-drafts`/`--mtp-c1-deep-drafts` and `batch 2..=3` on `--mtp`.
    /// Requires `--mtp` and `1 <= N <= mtp`; default `None` (off).
    pub mtp_batch_drafts: Option<usize>,
    /// Single-GPU Inkling-2 target package (`--package PATH`, shape `inkling2_loop`).
    pub package: Option<PathBuf>,
    /// Optional Inkling-2 DSpark drafter package (`--dspark-package PATH`, shape `inkling2_dspark`).
    pub dspark_package: Option<PathBuf>,
    /// Optional Inkling-2 DSpark speculative draft width (`--dspark-drafts K`, `0..=7`).
    pub dspark_drafts: Option<usize>,
    /// Inkling-2 SM80 MoE CUDA kernel pack directory (`--inkling-moe-kernels DIR`).
    pub inkling_moe_kernels: Option<PathBuf>,
    /// Inkling-2 SM80 Attention CUDA kernel pack directory (`--inkling-attn-kernels DIR`).
    pub inkling_attn_kernels: Option<PathBuf>,
    /// Inkling-2 SM80 Ops CUDA kernel pack directory (`--inkling-ops-kernels DIR`).
    pub inkling_ops_kernels: Option<PathBuf>,
    pub draft_vocab_file: Option<PathBuf>,
    pub draft_vocab_size: Option<usize>,
    pub pp_peer: PpPeerRequest,
    pub pp_split: u32,
    pub phase_timing: bool,
    pub prefill_chunk: usize,
    pub pp_overlap_prefill: bool,
    pub pp_peer_double_buffer: bool,
    pub pp_prefill_async_dma: bool,
    pub pp_prefill_lossless_pack: bool,
    pub kernels: Option<PathBuf>,
    pub parallel_rank_load: bool,
    /// `--fast-startup-parallel` (Wave V5C): overlap Rank 0's host-only PLE shard
    /// SHA-256 verification (parallel across up to 4 files) with concurrent Rank 0 &
    /// Rank 1 single-pass weight uploads (`--fast-startup-single-pass` + `--parallel-rank-load`,
    /// 100% cryptographically verified before returning; default off).
    pub fast_startup_parallel: bool,
    pub device0: i32,
    pub device1: i32,
    pub eos_id: Option<i64>,
    pub python: PathBuf,
    pub tokenizer_helper: PathBuf,
    pub tokenizer_command: Option<PathBuf>,
    pub tokenizer_timeout: std::time::Duration,
    pub options: ExecutorOptions,
    /// `sm80-serve --check-topk`: rank 1 checks `lm_topk` against a host
    /// sort on every sampled row (`ExecutorOptions::head_topk_check`).
    pub check_topk: bool,
    /// `sm80-serve --lookup-shadow` (docs/lookup-shadow.md).
    pub lookup_shadow: bool,
    /// `sm80-serve --draft-sampling` (docs/sampling.md).
    pub draft_sampling: bool,
    /// `sm80-serve --group-prefix-cache` (docs/prefix-cache.md).
    pub group_prefix_cache: bool,
    pub prefix_cache_fine_cut: bool,
    pub fast_tokenizer_ipc: bool,
    /// Encode supported Qwen3.8 ASCII prompts in-process (default off).
    pub fast_native_tokenizer: bool,
    /// `--fast-native-detokenizer` (Wave V5C): parse `<checkpoint_dir>/tokenizer.json`
    /// once at startup for in-process Rust `ByteLevel` detokenization (`0 B` VRAM;
    /// falls back cleanly to the subprocess helper if unsupported; default off).
    pub fast_native_detokenizer: bool,
    /// `sm80-serve --tool-call-header-newline` (docs/native-serve.md).
    pub tool_call_header_newline: bool,
    /// `--thinking-budget N` (`sm80-serve` only); None is off.
    pub thinking_budget: Option<usize>,
    /// `sm80-serve --overlap-mixed-turns`: overlap prefill and decode across
    /// ranks instead of draining between turns (default off).
    pub overlap_mixed_turns: bool,
    /// `sm80-serve --rebalance-groups`: rebalance A/B MTP pipeline groups at
    /// safe round boundaries when `|len(A) - len(B)| >= 2` (default off).
    pub rebalance_groups: bool,
    /// `--adaptive-mtp` (Unit P13): confidence-adaptive uniform-batch MTP
    /// early-exit (SpecDec++ / SVIP; default off).
    pub adaptive_mtp: bool,
    /// `--adaptive-mtp-threshold FLOAT`: cumulative draft confidence threshold
    /// in `(0, 1)` (default 0.35; requires `--adaptive-mtp`).
    pub adaptive_mtp_threshold: Option<f32>,
    /// `--adaptive-mtp-min-drafts K`: minimum drafts proposed before early-exit
    /// may trigger, `1..=--mtp` (default 1; requires `--adaptive-mtp`).
    pub adaptive_mtp_min_drafts: Option<usize>,
    /// `--adaptive-mtp-min-batch N`: minimum batch size at which `--adaptive-mtp`
    /// activates, `1..=MAX_REQUESTS` (default 1; requires `--adaptive-mtp`).
    pub adaptive_mtp_min_batch: Option<usize>,
    /// `--mtp-tree`: opt-in 100% lossless M<=8 MTP tree speculation for solo `c1`
    /// decode (default off; 0 B extra VRAM when off, < 1 MiB/card when on).
    pub mtp_tree: bool,
    /// `--mtp-tree-topology MODE`: preset tree topology (`adaptive|deep-asym|fork2|bal2|wide3|bush|fork5|chain`;
    /// default `adaptive`; requires `--mtp-tree`).
    pub mtp_tree_topology: Option<MtpTreeTopology>,
    /// `--mtp-tree-branch-threshold FLOAT`: root top-1 confidence threshold in `(0, 1]` below
    /// which `adaptive` switches from linear chain to a branching tree at short context
    /// (default `0.80`; requires `--mtp-tree`).
    pub mtp_tree_branch_threshold: Option<f32>,
    /// `--mtp-tree-single-graph` (Wave v16): draft `Fork5` via a single fused Layer-48
    /// chain graph (`draft_count = 3`) + host root-sibling draw (requires `--mtp-tree`; default off).
    pub mtp_tree_single_graph: bool,
    /// `--mtp-tree-deep-sampled` (Wave v16): allow adaptive `Fork5` tree drafting on sampled
    /// solo requests at deep context (`>= 32k`, requires `--mtp-tree`; default off).
    pub mtp_tree_deep_sampled: bool,
    pub mtp_tree_proposal_presence: bool,
    /// `--fast-ple-stage` (Unit P26v2): opt-in parallel PLE+embedding staging pool
    /// with 2-thread async speculative prefetching and parallel prefill `madvise`
    /// on rank 0 (default off).
    pub fast_ple_stage: bool,
    /// `--inkling-full-graphs` (Unit IK3): expand `Inkling2Executor` CUDA graph buckets
    /// from `[1, 4, 8]` to `1..=64` with 64-entry FIFO eviction (default off).
    pub inkling_full_graphs: bool,
    pub inkling_serve_graphs: bool,
    /// `--inkling-marlin-l1` (Unit IK3): request exact shared memory (~29 KB) instead of
    /// `max_per_cta` on stock NVFP4 Marlin MoE to reclaim SM80 L1 cache (default off).
    pub inkling_marlin_l1: bool,
    /// `--inkling-fused-proj` (Unit IK3): fuse attention `wq_r_sink_gate`, non-core SWA `wkv`,
    /// controller `[forget; gain]`, and `static_sconv4` residual epilogues with `0 B` extra
    /// weight/scratch VRAM (default off).
    pub inkling_fused_proj: bool,
    pub inkling_greedy_argmax: bool,
    pub inkling_fast_mgate: bool,
    pub inkling_fast_ops: bool,
    pub inkling_fast_ops_v2: bool,
    pub inkling_fast_moe_align: bool,
    pub inkling_moe_m64: bool,
    pub inkling_attnres_vec4: bool,
    pub inkling_skinny_bf16_gemm: bool,
    pub inkling_skinny_bf16_m4: bool,
    pub inkling_skinny_bf16_tc_reg: bool,
    pub inkling_skinny_bf16_tc_reg_m4: bool,
    pub inkling_attnres_smallm: bool,
    pub inkling_moe_sconv_par8: bool,
    pub inkling_packed_qkv_prep: bool,
    pub inkling_fast_sconv_v3: bool,
    pub inkling_attnres_v3: bool,
    pub inkling_prefill_bm20: bool,
    pub inkling_bm20_multiwave: bool,
    pub inkling_bm20_weighted: bool,
    pub inkling_global_bm20_fast: bool,
    pub inkling_swa_bm20_tc: bool,
    pub inkling_swa_bm20_split_fast: bool,
    pub inkling_fast_attn_merge: bool,
    pub inkling_mgate_vec4: bool,
    pub inkling_autotune_cublaslt: bool,
    pub inkling_prefill_bm80: bool,
    pub inkling_verify_bm5: bool,
    pub inkling_moe_e128: bool,
    pub inkling_moe_m16: bool,
    pub inkling_moe_m32: bool,
    pub inkling_moe_m32_n256: bool,
    pub inkling_fast_router_gemm: bool,
    pub inkling_fused_moe_sconv: bool,
    pub inkling_fused_moe_sconv_v2: bool,
    pub inkling_mxfp8_s3: bool,
    pub inkling_moe_fused_swiglu: bool,
    pub inkling_moe_fused_router: bool,
    pub inkling_fast_router_m64: bool,
    pub inkling_swa_splitk: bool,
    pub inkling_swa_splitk_fast: bool,
    pub inkling_batched_mgate: bool,
    pub dspark_fast_draft: bool,
    pub dspark_fused_head: bool,
    /// `--inkling-prefill-bm5` uses five-query SWA and Global tiles for prefill.
    pub inkling_prefill_bm5: bool,
    /// `--inkling-prefill-last-logits` (Unit IK3): run `unembed + lm_topk_softcap` only on
    /// sequence-final prefill rows instead of all `M=256` chunk rows (default off).
    pub inkling_prefill_last_logits: bool,
    /// `--dspark-cuda-graph` (Unit IK1): capture/replay CUDA graphs for `DSparkDrafter`'s
    /// 3-layer block-8 backbone + `unembed_eff` base GEMM (default off).
    pub dspark_cuda_graph: bool,
    /// `--dspark-fold-cache DIR` (Unit IK1): SHA-256-verified disk cache directory for
    /// FP64-folded `MarkovHead` weights (`<0.2 s` warm startup; default off).
    pub dspark_fold_cache: Option<PathBuf>,
    qwen_hc_cuda_max_m_cli: bool,
    gemm: String,
    cublaslt: Option<PathBuf>,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            rank0_package: None,
            rank1_package: None,
            mtp_package: None,
            mtp: 0,
            mtp_c1_drafts: None,
            mtp_c1_adaptive_ema: false,
            mtp_c1_deep_drafts: None,
            mtp_c1_deep_context: None,
            mtp_batch_drafts: None,
            package: None,
            dspark_package: None,
            dspark_drafts: None,
            inkling_moe_kernels: None,
            inkling_attn_kernels: None,
            inkling_ops_kernels: None,
            draft_vocab_file: None,
            draft_vocab_size: None,
            pp_peer: PpPeerRequest::Auto,
            pp_split: DEFAULT_PP_SPLIT,
            phase_timing: false,
            prefill_chunk: 5,
            pp_overlap_prefill: false,
            pp_peer_double_buffer: false,
            pp_prefill_async_dma: false,
            pp_prefill_lossless_pack: false,
            kernels: None,
            parallel_rank_load: false,
            fast_startup_parallel: false,
            device0: 0,
            device1: 1,
            eos_id: None,
            python: PathBuf::from("python3"),
            tokenizer_helper: PathBuf::from("../tools/tokenize_prompt.py"),
            tokenizer_command: None,
            tokenizer_timeout: DEFAULT_READ_TIMEOUT,
            options: ExecutorOptions::default(),
            check_topk: false,
            lookup_shadow: false,
            draft_sampling: false,
            group_prefix_cache: false,
            prefix_cache_fine_cut: false,
            fast_tokenizer_ipc: false,
            fast_native_tokenizer: false,
            fast_native_detokenizer: false,
            tool_call_header_newline: false,
            thinking_budget: None,
            overlap_mixed_turns: false,
            rebalance_groups: false,
            adaptive_mtp: false,
            adaptive_mtp_threshold: None,
            adaptive_mtp_min_drafts: None,
            adaptive_mtp_min_batch: None,
            mtp_tree: false,
            mtp_tree_topology: None,
            mtp_tree_branch_threshold: None,
            mtp_tree_single_graph: false,
            mtp_tree_deep_sampled: false,
            mtp_tree_proposal_presence: false,
            fast_ple_stage: false,
            inkling_full_graphs: false,
            inkling_serve_graphs: false,
            inkling_marlin_l1: false,
            inkling_fused_proj: false,
            inkling_loop_cd_logits: false,
            inkling_loop_cd_omega: 0.0,
            inkling_loop_cd_adaptive: true,
            inkling_loop_cd_non_thinking_only: true,
            inkling_loop_cd_preserve_control_tokens: true,
            inkling_loop_cd_cli: LoopCdCli::default(),
            inkling_greedy_argmax: false,
            inkling_fast_mgate: false,
            inkling_fast_ops: false,
            inkling_fast_ops_v2: false,
            inkling_fast_moe_align: false,
            inkling_moe_m64: false,
            inkling_attnres_vec4: false,
            inkling_skinny_bf16_gemm: false,
            inkling_skinny_bf16_m4: false,
            inkling_skinny_bf16_tc_reg: false,
            inkling_skinny_bf16_tc_reg_m4: false,
            inkling_attnres_smallm: false,
            inkling_moe_sconv_par8: false,
            inkling_packed_qkv_prep: false,
            inkling_fast_sconv_v3: false,
            inkling_attnres_v3: false,
            inkling_prefill_bm20: false,
            inkling_bm20_multiwave: false,
            inkling_bm20_weighted: false,
            inkling_global_bm20_fast: false,
            inkling_swa_bm20_tc: false,
            inkling_swa_bm20_split_fast: false,
            inkling_fast_attn_merge: false,
            inkling_mgate_vec4: false,
            inkling_autotune_cublaslt: false,
            inkling_prefill_bm80: false,
            inkling_verify_bm5: false,
            inkling_moe_e128: false,
            inkling_moe_m16: false,
            inkling_moe_m32: false,
            inkling_moe_m32_n256: false,
            inkling_fast_router_gemm: false,
            inkling_fused_moe_sconv: false,
            inkling_fused_moe_sconv_v2: false,
            inkling_mxfp8_s3: false,
            inkling_moe_fused_swiglu: false,
            inkling_moe_fused_router: false,
            inkling_fast_router_m64: false,
            inkling_swa_splitk: false,
            inkling_swa_splitk_fast: false,
            inkling_batched_mgate: false,
            dspark_fast_draft: false,
            dspark_fused_head: false,
            inkling_prefill_bm5: false,
            inkling_prefill_last_logits: false,
            dspark_cuda_graph: false,
            dspark_fold_cache: None,
            qwen_hc_cuda_max_m_cli: false,
            gemm: "triton".to_owned(),
            cublaslt: None,
        }
    }
}

pub const ENGINE_USAGE: &str = "\
 --rank0-package FILE.qep --rank1-package FILE.qep --kernels DIR --qsa-kernels DIR --checkpoint-dir DIR\n\
 --package FILE.qep [--dspark-package FILE.qep --dspark-drafts K]  single-GPU Inkling-2 target (inkling2_loop) + optional DSpark drafter (K in 0..=7)\n\
 --inkling-moe-kernels DIR --inkling-attn-kernels DIR --inkling-ops-kernels DIR  Inkling-2 SM80 CUDA kernel packs (default to siblings under --kernels)\n\
 --inkling-full-graphs        opt-in Inkling-2 CUDA graph buckets 1..=64 with 64-entry FIFO eviction (requires --cuda-graph; default off)\n\
 --inkling-marlin-l1          opt-in exact ~29 KB shared-memory request on stock NVFP4 Marlin MoE to reclaim SM80 L1 cache (default off)\n\
 --inkling-greedy-argmax      opt-in Inkling-2 greedy argmax kernels (default off)\n\
 --inkling-fast-mgate        opt-in Inkling-2 Tensor Core MessageGate, requires --inkling-fused-proj (default off)\n\
 --inkling-fused-proj         opt-in zero-VRAM fused Inkling-2 attention/MessageGate projections & static_sconv4 epilogues (default off)\n\
 --inkling-fast-ops          Use Wave 2 residual and convolution kernels (default off)\n\
 --inkling-fast-ops-v2       Use Wave 5 residual and convolution kernels (requires --inkling-fast-ops, default off)\n\
 --inkling-moe-m64          Use M64 Marlin MoE at 768 tokens or more (requires --marlin-moe-fast, default off)\n\
 --inkling-attnres-vec4     Use vec4 attention residual kernels above 64 tokens (default off)\n\
 --inkling-skinny-bf16-gemm Use skinny BF16 GEMM kernels for up to 8 rows (default off)\n\
 --inkling-skinny-bf16-m4 Cap scalar skinny BF16 GEMMs at 4 rows (requires --inkling-skinny-bf16-gemm, default off)\n\
 --inkling-skinny-bf16-tc-reg Use register-direct BF16 GEMMs through M=16 for dense N,K >= 256 (starts at M=5 with scalar, default off)\n\
 --inkling-skinny-bf16-tc-reg-m4 Start register-direct BF16 GEMMs at 4 rows (requires both scalar and register-direct flags, default off)\n\
 --inkling-attnres-smallm   Use 576-thread attention residual kernels for up to 64 tokens (default off)\n\
 --inkling-moe-sconv-par8   Fuse MoE reduction into parallel FIR during eager prefill (requires --inkling-fused-proj and --inkling-fast-ops, default off)\n\
 --inkling-fast-moe-align   Use fast MoE alignment and extend eligible fused routing to 64 tokens (default off)\n\
 --inkling-packed-qkv-prep  Prepare QKV directly from fused QRSG output (requires --inkling-fused-proj, default off)\n\
 --inkling-fast-sconv-v3    Use vectorized convolution epilogues and strided SWA KV (requires --inkling-fast-ops-v2 and --inkling-fused-proj, default off)\n\
 --inkling-loop-cd-logits     Enable Inkling-2 LoopCD logits during decode and verify (default off)\n\
 --inkling-loop-cd-omega N    Maximum contrast weight in 0..=2 (default 0.5 when enabled)\n\
 --inkling-loop-cd-adaptive | --inkling-loop-cd-fixed (default adaptive)\n\
 --inkling-loop-cd-non-thinking-only | --inkling-loop-cd-all-blocks (default non-thinking-only)\n\
 --inkling-loop-cd-preserve-control-tokens | --inkling-loop-cd-no-preserve-control-tokens (default preserve)\n\
 --inkling-swa-bm20-split-fast  Use the fast BM20 SWA Split-K kernel (requires --inkling-prefill-bm20, --inkling-swa-splitk-fast, and --inkling-bm20-multiwave, conflicts with --inkling-swa-bm20-tc, default off)\n\
 --inkling-global-bm20-fast  Use the fast weighted Global BM20 kernel (requires --inkling-prefill-bm20 and --inkling-bm20-weighted, conflicts with --inkling-prefill-bm80, default off)\n\
 --inkling-fast-router-m64   Use the eight-warp fused router for 9..=64-token steps with MOE_BLOCK_SIZE < 32 (requires --inkling-moe-fused-router and --inkling-fast-moe-align, conflicts with --marlin-moe-fast-config overrides forcing MOE_BLOCK_SIZE >= 32, default off)\n\
 --inkling-prefill-bm20      Use 20-query attention tiles for prefill (default off)\n\
 --inkling-prefill-bm80      Use BM20 SWA and BM80 Global prefill attention (default off)\n\
 --inkling-verify-bm5        Use 5-query attention tiles for speculative verification (default off)\n\
 --inkling-moe-e128          Select Marlin tiles for 128 experts (requires --marlin-moe-fast) (default off)\n\
 --inkling-moe-m16           Use 16-row MoE tiles for larger batches (requires --marlin-moe-fast) (default off)\n\
 --inkling-moe-fused-swiglu  Fuse SwiGLU into Marlin w13 (requires --marlin-moe-fast with auto tile selection) (default off)\n\
 --inkling-moe-fused-router  Fuse routing and alignment for eligible steps of up to 8 tokens (default off)\n\
 --inkling-swa-splitk        Use Split-K sliding-window attention on eligible decode and BM5 steps (default off)\n\
 --inkling-swa-splitk-fast   Enable fast BM20 SWA Split-K (requires --inkling-swa-splitk unless --inkling-swa-bm20-split-fast is set, default off)\n\
 --inkling-batched-mgate     Batch the Q/K/V MessageGate projections (requires --inkling-fast-ops-v2 and --inkling-fused-proj, default off)\n\
 --dspark-fast-draft         Use fused DSpark projections and device-resident greedy drafting (default off)\n\
 --inkling-prefill-bm5        opt-in SM80 BM_Q=5 query-tiled FlashAttention-2 Inkling-2 prefill kernels (default off)\n\
 --inkling-prefill-last-logits  opt-in sequence-final-only unembed + lm_topk during Inkling-2 prefill (default off)\n\
 --dspark-cuda-graph          opt-in CUDA graph capture/replay for DSpark 3-layer draft backbone (default off)\n\
 --dspark-fold-cache DIR      SHA-256-verified disk cache directory for FP64-folded DSpark MarkovHead weights (default off)\n\
 --device0 N --device1 N       CUDA ordinals (defaults 0 and 1)\n\
 --eos-id N                   the only end token (default: the checkpoint's eos ids and <|im_start|>)\n\
 --python PATH --tokenizer-helper PATH | --tokenizer-command PATH\n\
 --tokenizer-timeout-secs N   tokenizer helper reply deadline before kill+respawn (default 30)\n\
 --gemm triton|cublas --cublaslt LIBRARY [--cublaslt-autotune-startup] [--cublaslt-tuning FILE.json] [--save-cublaslt-tuning FILE.json] --w8a16-tuning TABLE.json\n\
 --cublaslt-autotune-startup  Unit P23 opt-in startup-only cuBLASLt BF16 GEMM autotuning across fixed model shapes (zero mid-request tuning; requires --gemm cublas; default off)\n\
 --cublaslt-tuning FILE.json  load and validate pre-tuned cuBLASLt BF16 GEMM algorithms from a static JSON table at startup (requires --gemm cublas)\n\
 --save-cublaslt-tuning FILE.json  write tuned cuBLASLt BF16 GEMM algorithms to FILE.json after startup autotuning (requires --cublaslt-autotune-startup)\n\
 --hc-kernels legacy|fused-elementwise|fused-exact  HC elementwise path (default legacy; projections unchanged; fused-exact to M=80, fused-elementwise M<=5)\n\
 --gdn-kernels legacy|fused-exact|fused-batch|chunk-prefill|cuda-warp|cuda-hybrid|cuda-chunk [--gdn-cuda-kernels DIR] [--gdn-chunk-cuda-kernels DIR]  GDN kernels: exact fusion or smaller value tiles for decode, chunked WY for prefill >5, raw-CUDA warp-private-row recurrence for both, cuda-hybrid (Triton WY prefill + CUDA warp decode), or cuda-chunk (SM80 CUDA TF32 Chunk-64 WY prefill >=64 + CUDA warp tail/decode) (default legacy)\n\
 --gemm-triton-ops LIST       BF16 GEMM families on Triton under --gemm cublas (hc,router,shared,qsa,gdn,ple,final,all)\n\
 --small-gemm cublas|fused|triton  small decode-size BF16 GEMM routing (default cublas; docs/small-gemm.md)\n\
 --moe-tuning TABLE.json --cuda-graph --max-context N\n\
 --slots S                    request slots per executor, 1..=16 (default 16); the per-slot device pools scale with S and with --max-context, so fewer slots fit a larger context (docs/slots.md)\n\
 --moe-align legacy|warp  stable Marlin alignment (default legacy)\n\
 --moe-backend triton|marlin|marlin-hybrid --marlin-kernels DIR  routed experts (default triton; hybrid: Marlin M>=2, Triton M==1, both layouts resident)\n\
 --marlin-moe-fast            Unit P11 opt-in SM80 Marlin NVFP4 MoE fast kernel set (zero extra VRAM; default off)\n\
 --marlin-moe-fast-kernels DIR  build_kernels.py --set marlin_moe_fast output (defaults to sibling marlin_moe_fast)\n\
 --marlin-moe-fast-config NAME  optional variant override for --marlin-moe-fast (auto or fast kernel symbol name)\n\
 --w8a16-backend triton|marlin --marlin-dense-kernels DIR  int8 qkvz/draft head on dense Marlin in <=16-row calls (default triton)\n\
 --fast-draft-sampling [--topk-cuda-kernels DIR]      coalesced single-sync D2H, graphed uneven batched drafter absorb, Split-V CUDA lm_topk+argmax (opt-in; bit-exact)\n\
 --fast-argmax-cuda           Wave D10b (Q50) opt-in multi-CTA Split-V CUDA argmax (lm_argmax_{split,merge}_cuda) and fused mtp_chain_step_link_v4_cuda hidden norm (requires --fast-draft-sampling; 0 B extra VRAM; default off)\n\
 --fast-presence-topk20       Wave D12 opt-in GPU presence-penalty bitmask in lm_topk20_penalized_{split,merge}_cuda for solo Rank-1 top_k<=20 presence-only sampling (requires --fast-draft-sampling; ~31 KiB VRAM when active; default off)\n\
 --fast-batch-topk            Wave P4b opt-in multi-slot M=17..64 Split-V CUDA lm_argmax and lm_topk20_penalized_batch_split_cuda (requires --fast-draft-sampling and topk_cuda_v8; <0.5 MiB GPU 1 when sampled, 0 B when off; default off)\n\
 --mtp-fc-w8a16               quantize MTP input fusion weights (fc_embedding/fc_hidden) to Marlin dense W8A16 and drop BF16 copies (-13 MiB VRAM; requires --mtp and --w8a16-backend marlin; default off)\n\
 --mtp-fc-overlap             Wave D8 opt-in concurrent Layer 48 mtp.fc_embedding/fc_hidden overlap on moe_aux stream with dedicated secondary Marlin locks/c_tmp (~385 KiB on drafter; requires --mtp, --mtp-fc-w8a16, --moe-zero-copy-overlap; default off)\n\
 --mtp-single-graph           execute single-request (c1) MTP absorb+chain in one GPU graph with on-device link/sampling (sm80-serve --max-batch >= 2; requires --mtp >= 2, --cuda-graph, --fast-draft-sampling, --draft-head w8a16 or w4a16, --draft-vocab; default off)\n\
 --mtp-batch-fast             Wave P4a opt-in multi-request (batch 2..8) MTP fast path: batch last-row absorb gather, uneven absorb graphs up to batch 8, and graphed multi-request MTP chains (requires --mtp-single-graph and topk_cuda_v8; ~33 KiB GPU 1 when on; default off)\n\
 --mtp-batch-drafts N         Wave P4a opt-in draft horizon N (1..=--mtp) for batches with >=4 requests, leaving c1 and batch 2..3 untouched (default unset)\n\
 --mtp-reuse-qsa-selection    Wave D3 opt-in Layer 48 QSA selection reuse across chained draft steps when every active slot has >512 visible blocks (requires --mtp-single-graph; 100% target-lossless, 0 B extra VRAM; default off)\n\
 --marlin-dense-tiles narrow|wide  dense Marlin calls above 16 rows on 32/48/64-row tiles (default narrow)\n\
 --marlin-dense-fast-decode   Wave Q18 opt-in multi-CTA high-occupancy SM80 M<=8 dense Marlin decode tiles with exact shared memory (requires --w8a16-backend marlin; default off)\n\
 --marlin-dense-n32-decode    Wave D5 opt-in zero-lock 3-stage SM80 N=32 narrow-N dense Marlin decode/absorb tiles for M<=32 (requires --w8a16-backend marlin; 0 B extra VRAM; default off)\n\
 --marlin-dense-sk4-decode    Wave D8 opt-in coalesced N=64 parallel self-cleaning Split-K=4 3-stage SM80 m8 decode tile (160 CTAs for N=2560; requires --w8a16-backend marlin; 0 B extra VRAM; default off)\n\
 --prefill-dequant-cache-mib N  retain up to N MiB of pre-expanded P1a projections per device (default 0)\n\
 --marlin-dense-dequant-cublas  Wave P1a opt-in prefill (M>=512) lossless .marlin->BF16 dequant + cuBLASLt Tensor-Core GEMM (+80 MiB/GPU reusable scratch; large replaced W4A16 target heads use N panels; requires --w8a16-backend marlin --gemm cublas; default off)\n\
 --prefill-w8a8-int8-tc       Wave V4A opt-in LOSSY prefill (M>=512) SM80 W8A8 INT8 Tensor Core GEMMs (M_tile=512; decode remains 100% lossless; ~75 MiB/GPU reusable scratch when on, 0 B when off; requires --w8a16-backend marlin --gemm cublas; default off)\n\
 --marlin-dense-batch-decode  Wave P1b opt-in M=9..64 multi-CTA occupancy + coalesced Split-K=4 3-stage SM80 batch-decode tiles with exact shared memory (leaves M<=8 and M>64 untouched; requires --w8a16-backend marlin; 0 B extra VRAM; default off)\n\
 --marlin-dense-decode-config auto|NAME  optional m8 tile override for --marlin-dense-fast-decode (default auto)\n\
 --mtp N --mtp-package FILE.qep  MTP speculative decoding with N drafts (1..=7, default off; >4 requires --gdn-kernels cuda-* --gdn-decode-fast and k8 kernels; docs/mtp.md)\n\
 --mtp-c1-drafts N            batch-aware Qwen 3.8 c1 MTP draft width (1..=7; requires --mtp; drafts N at c1 and --mtp at c2+, default off)\n\
 --mtp-c1-adaptive-ema        Wave D10d/D11c opt-in host-EMA adaptive c1 draft length (alpha=0.25, init=4.0, 2-bucket 2.45/2.65 -> 4/c1_drafts; requires --mtp-c1-drafts >= 6; 0 B VRAM; default off)\n\
 --mtp-c1-deep-drafts N       Wave D13b opt-in deterministic deep-context solo c1 draft width once slot position >= --mtp-c1-deep-context (1..=--mtp-c1-drafts; requires --mtp and --mtp-c1-drafts; incompatible with --mtp-c1-adaptive-ema; 0 B VRAM; default off)\n\
 --mtp-c1-deep-context POS    context position threshold for --mtp-c1-deep-drafts (default 32768; >= 1; requires --mtp-c1-deep-drafts)\n\
 --adaptive-mtp               confidence-adaptive uniform-batch MTP early-exit (SpecDec++/SVIP; requires --mtp >= 2; default off)\n\
 --adaptive-mtp-threshold P   cumulative draft confidence threshold in (0, 1) (default 0.35; requires --adaptive-mtp)\n\
 --adaptive-mtp-min-drafts K  minimum draft tokens before adaptive early-exit (1..=--mtp, default 1; requires --adaptive-mtp)\n\
 --adaptive-mtp-min-batch N   minimum batch size to activate --adaptive-mtp (1..=16, default 1; requires --adaptive-mtp)\n\
 --draft-head bf16|w8a16|w4a16  MTP proposal head format (default bf16). W4A16 uses grouped Marlin INT4 on the drafter only.\n\
 --draft-vocab FILE.json      pruned draft vocabulary: JSON list of token ids, most frequent first (requires --draft-head w8a16 or w4a16; verification uses the full target vocabulary)\n\
 --draft-vocab-size N         keep only the first N ids of --draft-vocab (default: the whole file)\n\
 --kernel-timing              per-kernel GPU times (eager only; refuses --cuda-graph)\n\
 --pp-peer auto|on|off        PP payload path (default auto: cuMemcpyPeerAsync when the probe passes, else pinned host)\n\
 --pp-split S                 rank 0 runs layers 0..S-1, rank 1 runs S..47 + head (2..=47, default 24)\n\
 --phase-timing               per-round wall-clock phase breakdown (no extra syncs)\n\
 --prefill-chunk N            prompt tokens per step (default 5, max 4096 on Qwen or 1024 on Inkling-2)\n\
 --inkling-moe-m32         use M32 MoE tiles at 384+ tokens (requires --marlin-moe-fast; default off)\n\
 --inkling-moe-m32-n256    prefer N256 for M32 MoE tiles (requires --inkling-moe-m32; default off)\n\
 --inkling-bm20-multiwave  use multiwave BM20 attention splits (requires --inkling-prefill-bm20; default off)\n\
 --inkling-fast-router-gemm  use the dedicated BF16 router GEMM at M <= 16 (default off)\n\
 --inkling-fused-moe-sconv   use wide fused MoE sconv and vectorized MoE reduction (default off)\n\
 --inkling-bm20-weighted  use cost-weighted global BM20 splits (requires --inkling-prefill-bm20, default off)\n\
 --inkling-swa-bm20-tc  use Tensor Core SWA BM20 attention (requires --inkling-prefill-bm20, default off)\n\
 --inkling-fast-attn-merge  use the fast split attention merge (default off)\n\
 --inkling-mgate-vec4  use vectorized MessageGate normalization (requires --inkling-fast-ops, default off)\n\
 --inkling-autotune-cublaslt  tune Inkling-2 and DSpark GEMMs at startup (requires --gemm cublas, default off)\n\
 --inkling-fused-moe-sconv-v2  fuse MoE reduction and sconv with active --inkling-fused-proj (default off)\n\
 --inkling-attnres-v3     use staged AttnRes v3 (requires --inkling-fast-ops, default off)\n\
 --inkling-mxfp8-s3        use M8 N128 3-stage MXFP8 MoE kernels (default off)\n\
                           takes precedence over --inkling-moe-e128 for M8 MXFP8\n\
 --inkling-serve-graphs    capture decode and uniform verify graphs (requires --cuda-graph; default off)\n\
 --dspark-fused-head       fuse the Markov projection and greedy argmax (requires --inkling-greedy-argmax; default off)\n\
 --pp-overlap-prefill          overlap rank 0 prefill step N+1 with rank 1 + drafter step N (opt-in; serial and batched serving)\n\
 --pp-peer-double-buffer       double-buffer rank 0 overlapped prefill peer payload into dedicated peer_staging VRAM to hide PCIe P2P wait (requires --pp-overlap-prefill and --pp-peer auto|on; default off)\n\
 --pp-prefill-async-dma        Wave P2 opt-in dedicated GPU-1 async P2P DMA stream + 2-slot receive ring and async MTP embed H2D overlap during overlapped prefill (requires --pp-overlap-prefill, --pp-peer-double-buffer, and --pp-peer auto|on; ~75 MiB GPU 1 / 0 B GPU 0 when on, 0 B when off; default off)\n\
 --pp-prefill-lossless-pack    Wave V3 (Astra A13) opt-in lossless bit-exact BF16 exponent-delta block compression on PP=2 prefill P2P transfers with incompressible raw fallback (requires --moe-zero-copy-overlap and --pp-peer auto|on; 0 B VRAM when off; default off)\n\
 --ple-decode-cuda           use CUDA PLE gate and short convolution on linear decode (requires --moe-zero-copy-overlap, default off)\n\
 --qsa-decode-fast            Unit P4a opt-in QSA decode fast path (direct pages, packed-5 scorer, bucketed score grid)\n\
 --qsa-prep-overlap           Wave Q23b opt-in secondary-stream overlap of decode qsa_qk_norm_rope_cache and qsa_index_prep (0 B extra VRAM; default off)\n\
 --fast-commit                Wave D4 opt-in single-launch batched multi-layer commit restore, zero-copy c1_shared_recurrent, async rank-0 commit overlap behind GPU-1 draft, and qsa_extended_ring prep overlap (default off)\n\
 --gdn-decode-fast            Wave Q21 opt-in SM80 CUDA GDN decode fusion (gdn_conv_prepare_ba_cuda + gdn_gated_rms_norm_cuda; requires --gdn-kernels cuda-warp|cuda-hybrid|cuda-chunk; 0 B extra VRAM; default off)\n\
 --gdn-fused-norm             Wave D10c (Q50) opt-in fused GDN decode gated RMSNorm epilogue in gdn_recurrent_warp_k8_fused_norm (requires --gdn-decode-fast; default off)\n\
 --gdn-batch-fused-norm      fuse GDN delta replay and gated RMSNorm at batch >= 4 (requires --gdn-delta-replay, default off)\n\
 --gdn-prefill-conv-fused     Wave P5a opt-in fused SM80 CUDA prefill conv1d+SiLU+final_state+q/k/v+ba (gdn_conv_prepare_ba_prefill_cuda; requires --gdn-kernels cuda-chunk; 0 B extra VRAM; default off)\n\
 --gdn-prefill-chunk-v5       Wave V3 opt-in direct-g + hoisted-P + 100%-warp-inv + coalesced w_out/u_out GDN chunk prefill v5 (requires --gdn-kernels cuda-chunk and --gdn-prefill-conv-fused; flat*6144 B when on, 0 B when off; default off)\n\
 --gdn-prefill-chunk-v6       Wave W4b opt-in grouped WY and pipelined GDN state scan with BF16 K (requires --gdn-kernels cuda-chunk and --gdn-prefill-conv-fused; takes priority over v4/v5; shared flat*6144 B P scratch when on; default off)\n\
 --gdn-prefill-norm-cuda      Wave P5c opt-in SM80 CUDA gdn_gated_rms_norm_cuda during prefill (requires --gdn-kernels cuda-warp|cuda-hybrid|cuda-chunk; 0 B extra VRAM; default off)\n\
 --qsa-cuda-select            Unit P4b opt-in raw SM80 CUDA 12-bit smem-histogram QSA selector (--qsa-cuda-kernels DIR)\n\
 --qsa-cuda-select-split      Wave Q31 opt-in 4-kernel multi-CTA split-block QSA decode selector for M<=40 in deep score buckets (requires --qsa-cuda-select; ~1.80 MiB scratch when on, 0 B when off)\n\
 --qwen-in-proj-ba-main-tc  Opt in to main-stream BF16 Tensor Core GDN in_proj_ba for M up to 64 (default off)\n\
 --qsa-prefill-fast           Unit P14 opt-in raw SM80 CUDA Tensor-Core QSA prefill attention (--qsa-prefill-cuda-kernels DIR)\n\
 --qsa-prefill-attn-tc-v2  Opt in to four-query SM80 CUDA prefill attention (default off)\n\
 --qsa-prefill-attn-tc        Wave V5A opt-in 100% lossless multi-query SM80 Tensor-Core QSA prefill attention (QM=4, 6 warps, adaptive 4-way union KV sharing; 0 B extra VRAM; default off)\n\
 --qsa-decode-cuda-all-pos  Opt in to SM80 CUDA decode attention at every position (default off)\n\
 --qsa-decode-cuda            Unit P19 opt-in raw SM80 CUDA Tensor-Core QSA decode attention at max_position >= 4096 reusing qsa_prefill_cuda with static graph-safe split-K (--qsa-decode-cuda-splits auto|1|2|4|8|16|32; --qsa-prefill-cuda-kernels DIR)\n\
 --qsa-stable-splits          keep QSA decode attention split counts fixed for each batch token count below position 4096 (default off)\n\
 --qsa-decode-splits-v2       Wave D3 opt-in balanced deep-context QSA decode split-K (M=1 -> 32, 2<=M<=8 -> 16; requires --qsa-decode-cuda; 0 B extra VRAM; default off)\n\
 --qsa-coarse-graph-buckets   Wave D3 opt-in 2-tier coarse QSA decode graph buckets (<=20480 blocks single-CTA select, >20480 max_context/4 split select; 0 B extra VRAM; default off)\n\
 --qsa-scores-cuda            Unit P25 opt-in raw SM80 CUDA BF16 Tensor-Core tiled QSA prefill index scorer (--qsa-scores-cuda-kernels DIR)\n\
 --qsa-scores-cuda-decode     Wave Q31 opt-in raw SM80 CUDA Tensor-Core QSA decode index scorer (m1 for M==1, m8 for M<=8, m16 for M>8; requires --qsa-scores-cuda; 0 B extra VRAM; default off)\n\
 --qsa-prep-fused-cuda        Fuse linear QSA Q/K, index and ring preparation (default off).\n\
 --qsa-visible-tile-loop      Reuse Q in wave-limited CUDA score tiles (requires --qsa-scores-cuda; default off).\n\
 --qsa-scores-fused-hist      Accumulate split-select bins while scoring linear decode (requires --qsa-scores-cuda-decode and --qsa-cuda-select-split; default off).\n\
 --qsa-scores-prefill-m32     Wave P3 opt-in prefill BLOCK_M=32 QSA index scorer (qsa_index_scores_m32_cuda for tokens>=32; requires --qsa-scores-cuda; 0 B extra VRAM; default off)\n\
 --qsa-prep-overlap-prefill   Wave P3 opt-in prefill overlap of qsa_qk_norm_rope_cache with qsa_index_prep (WRITE_RING=False prefill spec on moe_aux; 0 B extra VRAM; default off)\n\
 --shared-int8                shared expert via load-time int8 W8A16 GEMV copies at M<=5 (opt-in; docs/kernels-moe.md)\n\
 --fast-pipeline-stage        fused PLE gather+dequant, zero-waste H2D staging, overlapped rank-0 host staging, parallel rank-0 commit, and persistent device-1 worker (opt-in; bit-exact)\n\
 --fast-ple-stage             Unit P26v2 opt-in parallel PLE+embedding host staging pool, 2-thread async speculative prefetch, parallel prefill madvise, and x86_64 L1 software prefetching (opt-in; bit-exact; default off)\n\
 --moe-zero-copy-overlap      zero-copy strided splits, 1-warp CUDA router, and secondary-stream shared-expert overlap (opt-in)\n\
 --qwen-shared-mlp-overlap    Wave D5 opt-in pre-router moe_aux overlap unfusing shared_expert.gate_up_proj from BF16 router (requires --moe-zero-copy-overlap; 0 B extra VRAM; default off)\n\
 --router-cuda-kernels DIR    build_kernels.py --set router_cuda output (defaults to sibling router_cuda when present)\n\
 --qwen-moe-block-size 8|16|32|64|auto|auto64  opt-in Marlin NVFP4 MoE tile block size for Qwen prefill (requires --marlin-moe-fast; default 8)\n\
 --qwen-moe-m32-n256          prefer N256 for Qwen M32/M64 Marlin NVFP4 MoE tiles (requires --qwen-moe-block-size 32|64|auto|auto64; default off)\n\
 --qwen-moe-fused-swiglu      fuse uncapped SiLU-and-mul into Qwen Marlin NVFP4 W13 epilogue via load-time interleaved repack (requires --moe-backend marlin and --marlin-moe-fast with auto tile selection; default off)\n\
 --qwen-moe-m8-grid4          Wave Q23a opt-in 4 CTAs/SM grid for M8 Marlin NVFP4 W13 decode (K>=2560, keeps W2 at 3 CTAs/SM; requires --marlin-moe-fast; 0 B extra VRAM; default off)\n\
 --qwen-moe-m8-dp             Wave D1 (Q41) opt-in persistent zero-lock DP M8 Marlin NVFP4 kernels for M<=8 decode (t32_n64 at M=1, t64_n128 at 2<=M<=8; leaves M>8 untouched; requires --marlin-moe-fast; 0 B extra VRAM; default off)\n\
 --qwen-moe-w2-dp             Wave D10a (Q50) opt-in persistent zero-lock DP t32_n64 M8 Marlin NVFP4 kernel ONLY on W2 (K<=640, pairs<=80) and M==1 Layer 48 (pairs<=10), keeping target M=2..8 W13 untouched on n256_t128_s3 (requires --marlin-moe-fast; 0 B extra VRAM; default off)\n\
 --qwen-moe-w2-dp-batch       Wave P3 opt-in lifting --qwen-moe-w2-dp pairs cap from 80 to 640 (M<=64 W2 zero-lock DP; requires --qwen-moe-w2-dp; 0 B extra VRAM; default off)\n\
 --qwen-fast-moe-align        use 1024-thread E=512 K=10 fast MoE align kernels from router_cuda (opt-in; default off)\n\
 --qwen-fast-moe-align-decode Wave P3 opt-in using marlin_moe_align8_fast_e512_k10 for 9<=M<=80 decode/batched steps (requires Marlin MoE; 0 B extra VRAM; default off)\n\
 --qwen-fused-router-align    fuse decode router_top10_cuda + marlin_moe_align8 into one router_cuda kernel at M<=16 (requires --moe-zero-copy-overlap and --moe-backend marlin; default off)\n\
 --qwen-router-align-v2       Wave D9 (Q49) opt-in fused no-512-exp/div router + M<=8 bitonic align8 + vectorized uint4 moe_reduce_v2 at 1<=M<=8 (requires --moe-zero-copy-overlap and --moe-backend marlin; 0 B extra VRAM; default off)\n\
 --qwen-moe-reduce-v2-all-m   Wave P3 opt-in lifting M<=8 cap on vectorized uint4 moe_reduce_shared_gate_strided_bf16_v2 to all M=1..4096 (requires --moe-zero-copy-overlap; 0 B extra VRAM; default off)\n\
 --qwen-moe-silu-reduce-v2   vectorize shared-expert SiLU and MoE reduction (requires --moe-zero-copy-overlap, default off)\n\
 --qwen-hc-cuda off|bf16|w8a16  opt-in SM80 CUDA Hyper-Connections kernels (requires --hc-kernels fused-exact; default off)\n\
 --qwen-hc-cuda-kernels DIR   build_kernels.py --set hc_cuda output (defaults to sibling hc_cuda)\n\
 --qwen-hc-cuda-max-m N       max flattened tokens M in 1..=64 using fused hc_down/hc_up CUDA kernels (default 16; 17..=64 uses Wave P3 v6 m64 kernels and requires --qwen-hc-cuda w8a16 --qwen-hc-cuda-v5)\n\
 --qwen-hc-up-repacked        Wave Q26-up opt-in load-time MMA repack for W8A16 hc_up (requires --qwen-hc-cuda w8a16; 0 B extra steady-state VRAM; default off)\n\
 --qwen-hc-cuda-v5            Wave D6/D11a opt-in stream-fused combine_norm+hc_down (M<=5) + in-place repacked W_down_q (M=6..16) + vectorized hc_up_v2 (M<=8) (requires --qwen-hc-cuda w8a16; 0 B extra steady-state VRAM; default off)\n\
 --qwen-hc-down-n24-sk5       Wave V2A opt-in N_TILE=24 SPLIT_K=5 (70 CTAs) W8A16 repacked hc_down + 160-thread hc_combine_norm_160 for M<=8 (requires --qwen-hc-cuda w8a16 --qwen-hc-cuda-v5; 0 B extra VRAM; default off)\n\
 --qwen-hc-combine-160        Wave V2A opt-in 160-thread zero-divergence hc_combine_norm_160_cuda (requires --qwen-hc-cuda bf16|w8a16; 0 B extra VRAM; default off)\n\
 --qwen-hc-down-epilogue-cuda  use the CUDA HC down epilogue (requires --qwen-hc-cuda bf16|w8a16, default off)\n\
 --qwen-hc-gated-mix-cuda     Wave P5b opt-in vectorized uint4 SM80 CUDA hc_gated_mix_chunks_cuda for prefill M>qwen_hc_cuda_max_m (requires --qwen-hc-cuda bf16|w8a16; 0 B extra VRAM; default off)\n\
 --qwen-prefill-last-logits   compute Qwen prefill lm_head/argmax only on final chunk's last row per request (opt-in; default off)\n\
 --qwen-skip-prefill-final-hc Wave P3 opt-in skipping wasted FinalHC mixer on non-final prefill chunks (preserving Rank-1 hc_combine for MTP target_multi) and slicing FinalHC to last rows on final prefill chunks (requires --qwen-prefill-last-logits; 0 B extra VRAM; default off)\n\
 --qwen-slim-scratch          share QSA step scratch across layers and skip capture/isolated scratch for large Qwen chunks (opt-in; auto >256)\n\
 --qwen-skinny-bf16 off|scalar|tc-reg|auto  opt-in skinny-M SM80 BF16 GEMM kernels for Qwen decode (requires --gemm cublas; default off)\n\
 --qwen-skinny-bf16-kernels DIR  inkling_ops_cuda directory containing bf16_gemm_skinny/tc_reg cubins\n\
 --qwen-fused-mlp-tc          Wave D7 (Q47) opt-in zero-global-split-K SM80 Tensor-Core BF16 GEMM for fused_mlp ([1800, 2560] at M=1..8; requires --small-gemm fused and --gemm cublas; 0 B extra VRAM; default off)\n\
 --qwen-fused-shared-down     Wave V2A opt-in fused silu_and_mul+shared_down SM80 TC BF16 kernel for M=1..8 [2560, 640] (requires --gemm cublas; 0 B extra VRAM; default off)\n\
 --small-gemm-prepack-b       Wave V2A opt-in load-time tile-major MMA prepack of small_gemm_cuda BF16 weights into dedicated pre-accounted VRAM (requires --qwen-fused-mlp-tc or --qwen-fused-shared-down; default off)\n\
 --gdn-linear-conv-window-commit  Wave V2A opt-in O(1) sliding-window commit for linear GDN decode (T<=5, snapshot_ptr=nullptr, skips conv restore; requires --gdn-decode-fast; 0 B extra VRAM; default off)\n\
 --small-gemm-cuda-kernels DIR  build_kernels.py --set small_gemm_cuda output (defaults to sibling small_gemm_cuda)\n\
 --int4-projections LIST      lossy target W4A16 quantization for gdn_out,qsa,lm_head (default empty; requires --w8a16-backend marlin)\n\
 --int4-projections-replace   drop the selected BF16 weights and use W4A16 at all M (requires --int4-projections and --marlin-dense-tiles wide; default off)\n\
 --int8-projections LIST      opt-in load-time W8A16 dense Marlin quantization for Qwen families (gdn_out,shared,qsa,hc,ple,lm_head,all; requires --w8a16-backend marlin)\n\
 --int8-projections-replace   drop quantized BF16 originals and serve all M via wide Marlin dense tiles (requires --int8-projections and --marlin-dense-tiles wide)\n\
 --mtp-tree                   opt-in 100% lossless M<=8 MTP tree speculation for solo c1 decode (requires --mtp, --gdn-decode-fast, --qsa-cuda-select, and --max-batch >= 2; default off)\n\
 --mtp-tree-topology MODE     tree preset for --mtp-tree: adaptive (default), deep-asym, fork2, bal2, wide3, bush, fork5, chain\n\
 --mtp-tree-proposal-presence  apply committed reply presence penalties to Fork5 root proposals (default off)\n\
 --mtp-tree-branch-threshold F  adaptive EMA sensitivity scalar in (0, 1] controlling entry into Fork5 tree mode (default 0.80 -> enter EMA 2.00; requires --mtp-tree)\n\
 --fast-native-tokenizer      encode supported Qwen3.8 ASCII prompts in-process (default off; 0 B extra VRAM)\n\
 --fast-native-detokenizer    Wave V5C opt-in in-process Rust ByteLevel detokenizer parsed once from checkpoint tokenizer.json (0 B extra VRAM; falls back cleanly to helper if unsupported; default off)\n\
 --fast-startup-parallel      Wave V5C opt-in multi-threaded single-pass startup: overlaps parallel PLE shard hashing with concurrent Rank 0 & Rank 1 single-pass upload+SHA-256 (100% verified; default off)\n\
 --fast-startup-single-pass   Wave V5C opt-in single-pass hash-during-upload for inline .qep tensors and 8-wide AVX2 batched 256 MiB ping-pong device upload (100% verified; default off)";

#[derive(Clone, Debug, Default)]
struct LoopCdCli {
    omega: bool,
    adaptive: Option<bool>,
    non_thinking_only: Option<bool>,
    preserve_control_tokens: Option<bool>,
}

impl LoopCdCli {
    fn used(&self) -> bool {
        self.omega
            || self.adaptive.is_some()
            || self.non_thinking_only.is_some()
            || self.preserve_control_tokens.is_some()
    }

    fn mode(
        selected: &mut Option<bool>,
        argument: &str,
        positive: &str,
        negative: &str,
    ) -> Result<bool, String> {
        let value = argument == positive;
        if selected.is_some_and(|previous| previous != value) {
            return Err(format!("{positive} conflicts with {negative}"));
        }
        *selected = Some(value);
        Ok(value)
    }
}

impl EngineConfig {
    /// Consumes one engine flag (and its value, if any) from `args`.
    /// Returns false when `argument` is not an engine flag so the caller
    /// can handle its own flags.
    pub fn apply(
        &mut self,
        argument: &str,
        args: &mut impl Iterator<Item = String>,
    ) -> Result<bool, String> {
        match argument {
            "--cuda-graph" => self.options.cuda_graph = true,
            "--kernel-timing" => self.options.kernel_timing = true,
            "--phase-timing" => self.phase_timing = true,
            "--pp-overlap-prefill" => self.pp_overlap_prefill = true,
            "--pp-peer-double-buffer" => {
                self.pp_peer_double_buffer = true;
                self.options.pp_peer_double_buffer = true;
            }
            "--pp-prefill-async-dma" => {
                self.pp_prefill_async_dma = true;
                self.options.pp_prefill_async_dma = true;
            }
            "--pp-prefill-lossless-pack" => {
                self.pp_prefill_lossless_pack = true;
                self.options.pp_prefill_lossless_pack = true;
            }
            "--qsa-decode-fast" => self.options.qsa_decode_fast = true,
            "--qsa-prep-overlap" => self.options.qsa_prep_overlap = true,
            "--qsa-prep-overlap-prefill" => self.options.qsa_prep_overlap_prefill = true,
            "--fast-commit" => self.options.fast_commit = true,
            "--fast-native-tokenizer" => self.fast_native_tokenizer = true,
            "--prefix-cache-fine-cut" => self.prefix_cache_fine_cut = true,
            "--fast-packed-lookahead" => self.options.fast_packed_lookahead = true,
            "--fast-host-stage" => self.options.fast_host_stage = true,
            "--fast-startup-ordered-io" => self.options.fast_startup_ordered_io = true,
            "--fast-native-detokenizer" => self.fast_native_detokenizer = true,
            "--fast-startup-parallel" => {
                self.fast_startup_parallel = true;
                self.parallel_rank_load = true;
                self.options.fast_startup_single_pass = true;
            }
            "--fast-startup-single-pass" => self.options.fast_startup_single_pass = true,
            "--gdn-decode-fast" => self.options.gdn_decode_fast = true,
            "--gdn-fused-norm" => self.options.gdn_fused_norm = true,
            "--gdn-delta-replay" => self.options.gdn_delta_replay = true,
            "--gdn-delta-replay-v2" => self.options.gdn_delta_replay_v2 = true,
            "--gdn-batch-fused-norm" => self.options.gdn_batch_fused_norm = true,
            "--gdn-linear-conv-window-commit" => self.options.gdn_linear_conv_window_commit = true,
            "--gdn-prefill-conv-fused" => self.options.gdn_prefill_conv_fused = true,
            "--gdn-prefill-norm-cuda" => self.options.gdn_prefill_norm_cuda = true,
            "--qsa-cuda-select" => self.options.qsa_cuda_select = true,
            "--qsa-cuda-select-split" => self.options.qsa_cuda_select_split = true,
            "--qsa-prefill-fast" => self.options.qsa_prefill_fast = true,
            "--qsa-prefill-attn-tc-v2" => self.options.qsa_prefill_attn_tc_v2 = true,
            "--qsa-prefill-attn-tc" => self.options.qsa_prefill_attn_tc = true,
            "--qsa-decode-cuda-all-pos" => self.options.qsa_decode_cuda_all_pos = true,
            "--qsa-decode-cuda" => self.options.qsa_decode_cuda = true,
            "--qsa-stable-splits" => self.options.qsa_stable_splits = true,
            "--qsa-decode-splits-v2" => self.options.qsa_decode_splits_v2 = true,
            "--qsa-coarse-graph-buckets" => self.options.qsa_coarse_graph_buckets = true,
            "--qsa-scores-cuda" => self.options.qsa_scores_cuda = true,
            "--qsa-scores-cuda-decode" => self.options.qsa_scores_cuda_decode = true,
            "--qsa-prep-fused-cuda" => self.options.qsa_prep_fused_cuda = true,
            "--qsa-visible-tile-loop" => self.options.qsa_visible_tile_loop = true,
            "--qsa-scores-fused-hist" => self.options.qsa_scores_fused_hist = true,
            "--qsa-scores-prefill-m32" => self.options.qsa_scores_prefill_m32 = true,
            "--shared-int8" => self.options.shared_int8 = true,
            "--fast-pipeline-stage" => self.options.fast_pipeline_stage = true,
            "--fast-ple-stage" => {
                self.fast_ple_stage = true;
                self.options.fast_ple_stage = true;
            }
            "--moe-zero-copy-overlap" => self.options.moe_zero_copy_overlap = true,
            "--qwen-shared-mlp-overlap" => self.options.qwen_shared_mlp_overlap = true,
            "--marlin-moe-fast" => self.options.marlin_moe_fast = true,
            "--marlin-dense-fast-decode" => self.options.marlin_dense_fast_decode = true,
            "--marlin-dense-n32-decode" => self.options.marlin_dense_n32_decode = true,
            "--marlin-dense-sk4-decode" => self.options.marlin_dense_sk4_decode = true,
            "--marlin-dense-dequant-cublas" => self.options.marlin_dense_dequant_cublas = true,
            "--prefill-w8a8-int8-tc" => self.options.prefill_w8a8_int8_tc = true,
            "--marlin-dense-batch-decode" => self.options.marlin_dense_batch_decode = true,
            "--fast-draft-sampling" => self.options.fast_draft_sampling = true,
            "--fast-argmax-cuda" => self.options.fast_argmax_cuda = true,
            "--fast-presence-topk20" => self.options.fast_presence_topk20 = true,
            "--fast-batch-topk" => self.options.fast_batch_topk = true,
            "--mtp-fc-w8a16" => self.options.mtp_fc_w8a16 = true,
            "--mtp-fc-overlap" => self.options.mtp_fc_overlap = true,
            "--mtp-single-graph" => self.options.mtp_single_graph = true,
            "--mtp-batch-fast" => self.options.mtp_batch_fast = true,
            "--mtp-reuse-qsa-selection" => self.options.mtp_reuse_qsa_selection = true,
            "--mtp-prefill-cache-only" => self.options.mtp_prefill_cache_only = true,
            "--cublaslt-autotune-startup" => self.options.cublaslt_autotune_startup = true,
            "--qwen-moe-m32-n256" => self.options.qwen_moe_m32_n256 = true,
            "--qwen-moe-fused-swiglu" => self.options.qwen_moe_fused_swiglu = true,
            "--qwen-moe-m8-grid4" => self.options.qwen_moe_m8_grid4 = true,
            "--qwen-moe-m32-grid3" => self.options.qwen_moe_m32_grid3 = true,
            "--qwen-moe-m8-dp" => self.options.qwen_moe_m8_dp = true,
            "--qwen-moe-w2-dp" => self.options.qwen_moe_w2_dp = true,
            "--qwen-moe-w2-dp-batch" => self.options.qwen_moe_w2_dp_batch = true,
            "--qwen-fast-moe-align" => self.options.qwen_fast_moe_align = true,
            "--qwen-fast-moe-align-decode" => self.options.qwen_fast_moe_align_decode = true,
            "--qwen-fused-router-align" => self.options.qwen_fused_router_align = true,
            "--qwen-fused-mlp-tc" => self.options.qwen_fused_mlp_tc = true,
            "--qwen-fused-shared-down" => self.options.qwen_fused_shared_down = true,
            "--qwen-fused-shared-down-n16" => self.options.qwen_fused_shared_down_n16 = true,
            "--qwen-in-proj-ba-main-tc" => self.options.qwen_in_proj_ba_main_tc = true,
            "--qwen-small-bf16-tc" => self.options.qwen_small_bf16_tc = true,
            "--small-gemm-prepack-b" => self.options.small_gemm_prepack_b = true,
            "--qwen-router-align-v2" => self.options.qwen_router_align_v2 = true,
            "--qwen-router-align-v2-batch" => self.options.qwen_router_align_v2_batch = true,
            "--qwen-moe-reduce-v2-all-m" => self.options.qwen_moe_reduce_v2_all_m = true,
            "--qwen-moe-reduce-v3" => self.options.qwen_moe_reduce_v3 = true,
            "--qwen-moe-silu-reduce-v2" => self.options.qwen_moe_silu_reduce_v2 = true,
            "--fast-gpu-embed-ple-upload" => self.options.fast_gpu_embed_ple_upload = true,
            "--ple-prefill-cuda" => self.options.ple_prefill_cuda = true,
            "--ple-decode-cuda" => self.options.ple_decode_cuda = true,
            "--mtp-tree-implicit-short-selection" => {
                self.options.mtp_tree_implicit_short_selection = true
            }
            "--qsa-merge-one-head-cta" => self.options.qsa_merge_one_head_cta = true,
            "--gdn-prefill-chunk-v4" => self.options.gdn_prefill_chunk_v4 = true,
            "--gdn-prefill-chunk-v5" => self.options.gdn_prefill_chunk_v5 = true,
            "--gdn-prefill-chunk-v6" => self.options.gdn_prefill_chunk_v6 = true,
            "--qwen-hc-up-bf16-fused-large-m" => self.options.qwen_hc_up_bf16_fused_large_m = true,
            "--qwen-moe-dp-v2" => self.options.qwen_moe_dp_v2 = true,
            "--qwen-hc-up-repacked" => self.options.qwen_hc_up_repacked = true,
            "--qwen-hc-cuda-v5" => self.options.qwen_hc_cuda_v5 = true,
            "--qwen-hc-down-n24-sk5" => self.options.qwen_hc_down_n24_sk5 = true,
            "--qwen-hc-combine-160" => self.options.qwen_hc_combine_160 = true,
            "--qwen-hc-down-epilogue-cuda" => self.options.qwen_hc_down_epilogue_cuda = true,
            "--qwen-hc-gated-mix-cuda" => self.options.qwen_hc_gated_mix_cuda = true,
            "--qwen-prefill-last-logits" => self.options.qwen_prefill_last_logits = true,
            "--qwen-skip-prefill-final-hc" => self.options.qwen_skip_prefill_final_hc = true,
            "--qwen-slim-scratch" => self.options.qwen_slim_scratch = true,
            "--int4-projections-replace" => self.options.int4_projections_replace = true,
            "--int8-projections-replace" => self.options.int8_projections_replace = true,
            "--adaptive-mtp" => self.adaptive_mtp = true,
            "--mtp-c1-adaptive-ema" => self.mtp_c1_adaptive_ema = true,
            "--mtp-tree" => self.mtp_tree = true,
            "--mtp-tree-single-graph" => self.mtp_tree_single_graph = true,
            "--mtp-tree-proposal-presence" => self.mtp_tree_proposal_presence = true,
            "--mtp-tree-deep-sampled" => self.mtp_tree_deep_sampled = true,
            "--inkling-full-graphs" => self.inkling_full_graphs = true,
            "--inkling-serve-graphs" => self.inkling_serve_graphs = true,
            "--inkling-marlin-l1" => self.inkling_marlin_l1 = true,
            "--inkling-fused-proj" => self.inkling_fused_proj = true,
            "--inkling-loop-cd-logits" => {
                self.inkling_loop_cd_logits = true;
                if !self.inkling_loop_cd_cli.omega {
                    self.inkling_loop_cd_omega = 0.5;
                }
            }
            "--inkling-loop-cd-omega" => {
                self.inkling_loop_cd_omega = args
                    .next()
                    .ok_or("--inkling-loop-cd-omega needs a value")?
                    .parse()
                    .map_err(|_| "--inkling-loop-cd-omega must be finite and in 0.0..=2.0")?;
                if !(0.0..=2.0).contains(&self.inkling_loop_cd_omega) {
                    return Err(
                        "--inkling-loop-cd-omega must be finite and in 0.0..=2.0".to_owned()
                    );
                }
                self.inkling_loop_cd_cli.omega = true;
            }
            "--inkling-loop-cd-adaptive" | "--inkling-loop-cd-fixed" => {
                self.inkling_loop_cd_adaptive = LoopCdCli::mode(
                    &mut self.inkling_loop_cd_cli.adaptive,
                    argument,
                    "--inkling-loop-cd-adaptive",
                    "--inkling-loop-cd-fixed",
                )?;
            }
            "--inkling-loop-cd-non-thinking-only" | "--inkling-loop-cd-all-blocks" => {
                self.inkling_loop_cd_non_thinking_only = LoopCdCli::mode(
                    &mut self.inkling_loop_cd_cli.non_thinking_only,
                    argument,
                    "--inkling-loop-cd-non-thinking-only",
                    "--inkling-loop-cd-all-blocks",
                )?;
            }
            "--inkling-loop-cd-preserve-control-tokens"
            | "--inkling-loop-cd-no-preserve-control-tokens" => {
                self.inkling_loop_cd_preserve_control_tokens = LoopCdCli::mode(
                    &mut self.inkling_loop_cd_cli.preserve_control_tokens,
                    argument,
                    "--inkling-loop-cd-preserve-control-tokens",
                    "--inkling-loop-cd-no-preserve-control-tokens",
                )?;
            }
            "--inkling-greedy-argmax" => self.inkling_greedy_argmax = true,
            "--inkling-fast-mgate" => self.inkling_fast_mgate = true,
            "--inkling-fast-ops" => self.inkling_fast_ops = true,
            "--inkling-fast-ops-v2" => self.inkling_fast_ops_v2 = true,
            "--inkling-fast-moe-align" => self.inkling_fast_moe_align = true,
            "--inkling-moe-m64" => self.inkling_moe_m64 = true,
            "--inkling-attnres-vec4" => self.inkling_attnres_vec4 = true,
            "--inkling-skinny-bf16-gemm" => self.inkling_skinny_bf16_gemm = true,
            "--inkling-skinny-bf16-m4" => self.inkling_skinny_bf16_m4 = true,
            "--inkling-skinny-bf16-tc-reg" => self.inkling_skinny_bf16_tc_reg = true,
            "--inkling-skinny-bf16-tc-reg-m4" => self.inkling_skinny_bf16_tc_reg_m4 = true,
            "--inkling-attnres-smallm" => self.inkling_attnres_smallm = true,
            "--inkling-moe-sconv-par8" => self.inkling_moe_sconv_par8 = true,
            "--inkling-packed-qkv-prep" => self.inkling_packed_qkv_prep = true,
            "--inkling-fast-sconv-v3" => self.inkling_fast_sconv_v3 = true,
            "--inkling-attnres-v3" => self.inkling_attnres_v3 = true,
            "--inkling-prefill-bm20" => self.inkling_prefill_bm20 = true,
            "--inkling-bm20-multiwave" => self.inkling_bm20_multiwave = true,
            "--inkling-bm20-weighted" => self.inkling_bm20_weighted = true,
            "--inkling-global-bm20-fast" => self.inkling_global_bm20_fast = true,
            "--inkling-swa-bm20-tc" => self.inkling_swa_bm20_tc = true,
            "--inkling-swa-bm20-split-fast" => self.inkling_swa_bm20_split_fast = true,
            "--inkling-fast-attn-merge" => self.inkling_fast_attn_merge = true,
            "--inkling-mgate-vec4" => self.inkling_mgate_vec4 = true,
            "--inkling-autotune-cublaslt" => self.inkling_autotune_cublaslt = true,
            "--inkling-prefill-bm80" => self.inkling_prefill_bm80 = true,
            "--inkling-verify-bm5" => self.inkling_verify_bm5 = true,
            "--inkling-moe-e128" => self.inkling_moe_e128 = true,
            "--inkling-moe-m16" => self.inkling_moe_m16 = true,
            "--inkling-moe-m32" => self.inkling_moe_m32 = true,
            "--inkling-moe-m32-n256" => self.inkling_moe_m32_n256 = true,
            "--inkling-fast-router-gemm" => self.inkling_fast_router_gemm = true,
            "--inkling-fused-moe-sconv" => self.inkling_fused_moe_sconv = true,
            "--inkling-fused-moe-sconv-v2" => self.inkling_fused_moe_sconv_v2 = true,
            "--inkling-mxfp8-s3" => self.inkling_mxfp8_s3 = true,
            "--inkling-moe-fused-swiglu" => self.inkling_moe_fused_swiglu = true,
            "--inkling-moe-fused-router" => self.inkling_moe_fused_router = true,
            "--inkling-fast-router-m64" => self.inkling_fast_router_m64 = true,
            "--inkling-swa-splitk" => self.inkling_swa_splitk = true,
            "--inkling-swa-splitk-fast" => self.inkling_swa_splitk_fast = true,
            "--inkling-batched-mgate" => self.inkling_batched_mgate = true,
            "--dspark-fast-draft" => self.dspark_fast_draft = true,
            "--dspark-fused-head" => self.dspark_fused_head = true,
            "--inkling-prefill-bm5" => self.inkling_prefill_bm5 = true,
            "--inkling-prefill-last-logits" => self.inkling_prefill_last_logits = true,
            "--dspark-cuda-graph" => self.dspark_cuda_graph = true,
            "--rank0-package"
            | "--rank1-package"
            | "--mtp-package"
            | "--package"
            | "--dspark-package"
            | "--dspark-drafts"
            | "--dspark-fold-cache"
            | "--inkling-moe-kernels"
            | "--inkling-attn-kernels"
            | "--inkling-ops-kernels"
            | "--pp-peer"
            | "--pp-split"
            | "--prefill-dequant-cache-mib"
            | "--prefill-chunk"
            | "--mtp"
            | "--mtp-c1-drafts"
            | "--mtp-c1-deep-drafts"
            | "--mtp-c1-deep-context"
            | "--mtp-batch-drafts"
            | "--adaptive-mtp-threshold"
            | "--adaptive-mtp-min-drafts"
            | "--adaptive-mtp-min-batch"
            | "--mtp-tree-topology"
            | "--mtp-tree-branch-threshold"
            | "--batch-topk-splits"
            | "--draft-head"
            | "--draft-vocab"
            | "--draft-vocab-size"
            | "--kernels"
            | "--device0"
            | "--device1"
            | "--eos-id"
            | "--python"
            | "--tokenizer-helper"
            | "--tokenizer-command"
            | "--tokenizer-timeout-secs"
            | "--gemm"
            | "--hc-kernels"
            | "--gdn-kernels"
            | "--gdn-cuda-kernels"
            | "--gdn-chunk-cuda-kernels"
            | "--gemm-triton-ops"
            | "--small-gemm"
            | "--cublaslt"
            | "--cublaslt-tuning"
            | "--save-cublaslt-tuning"
            | "--w8a16-tuning"
            | "--moe-tuning"
            | "--moe-backend"
            | "--moe-align"
            | "--marlin-kernels"
            | "--marlin-moe-fast-kernels"
            | "--marlin-moe-fast-config"
            | "--router-cuda-kernels"
            | "--w8a16-backend"
            | "--marlin-dense-kernels"
            | "--topk-cuda-kernels"
            | "--marlin-dense-tiles"
            | "--marlin-dense-decode-config"
            | "--qwen-moe-block-size"
            | "--qwen-hc-cuda"
            | "--qwen-hc-cuda-kernels"
            | "--qwen-hc-cuda-max-m"
            | "--qwen-skinny-bf16"
            | "--qwen-skinny-bf16-kernels"
            | "--small-gemm-cuda-kernels"
            | "--int4-projections"
            | "--int8-projections"
            | "--checkpoint-dir"
            | "--ple-dir"
            | "--qsa-kernels"
            | "--qsa-cuda-kernels"
            | "--qsa-prefill-cuda-kernels"
            | "--qsa-decode-cuda-splits"
            | "--qsa-scores-cuda-kernels"
            | "--max-context"
            | "--slots" => {
                let value = args
                    .next()
                    .ok_or_else(|| format!("missing value for {argument}"))?;
                self.apply_value(argument, value)?;
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    fn apply_value(&mut self, argument: &str, value: String) -> Result<(), String> {
        match argument {
            "--rank0-package" => self.rank0_package = Some(PathBuf::from(value)),
            "--rank1-package" => self.rank1_package = Some(PathBuf::from(value)),
            "--mtp-package" => self.mtp_package = Some(PathBuf::from(value)),
            "--package" => self.package = Some(PathBuf::from(value)),
            "--dspark-package" => self.dspark_package = Some(PathBuf::from(value)),
            "--dspark-drafts" => {
                self.dspark_drafts = Some(
                    value
                        .parse::<usize>()
                        .ok()
                        .filter(|count| *count <= DSPARK_MAX_DRAFTS)
                        .ok_or_else(|| {
                            format!("--dspark-drafts must be in 0..={DSPARK_MAX_DRAFTS}")
                        })?,
                )
            }
            "--dspark-fold-cache" => self.dspark_fold_cache = Some(PathBuf::from(value)),
            "--inkling-moe-kernels" => self.inkling_moe_kernels = Some(PathBuf::from(value)),
            "--inkling-attn-kernels" => self.inkling_attn_kernels = Some(PathBuf::from(value)),
            "--inkling-ops-kernels" => self.inkling_ops_kernels = Some(PathBuf::from(value)),
            "--pp-peer" => {
                self.pp_peer = match value.as_str() {
                    "auto" => PpPeerRequest::Auto,
                    "on" => PpPeerRequest::On,
                    "off" => PpPeerRequest::Off,
                    _ => return Err("--pp-peer must be auto, on or off".to_owned()),
                }
            }
            "--pp-split" => {
                let split = value
                    .parse::<u32>()
                    .map_err(|_| "--pp-split must be an integer".to_owned())?;
                pp_layer_ranges(split).map_err(|error| error.to_string())?;
                self.pp_split = split;
            }
            "--prefill-dequant-cache-mib" => {
                self.options.prefill_dequant_cache_mib = value
                    .parse()
                    .map_err(|_| "--prefill-dequant-cache-mib requires a nonnegative integer")?
            }
            "--prefill-chunk" => {
                let max_prefill = MAX_LARGE_STEP_TOKENS.max(MAX_INKLING2_STEP_TOKENS);
                self.prefill_chunk = value
                    .parse::<usize>()
                    .ok()
                    .filter(|count| (1..=max_prefill).contains(count))
                    .ok_or_else(|| format!("--prefill-chunk must be in 1..={max_prefill}"))?
            }
            "--mtp" => {
                self.mtp = value
                    .parse::<usize>()
                    .ok()
                    .filter(|count| {
                        (1..=MAX_EXTENDED_DRAFTS.max(DSPARK_MAX_DRAFTS)).contains(count)
                    })
                    .ok_or_else(|| format!("--mtp must be in 1..={MAX_EXTENDED_DRAFTS}"))?
            }
            "--mtp-c1-drafts" => {
                self.mtp_c1_drafts = Some(
                    value
                        .parse::<usize>()
                        .ok()
                        .filter(|count| (1..=MAX_EXTENDED_DRAFTS).contains(count))
                        .ok_or_else(|| {
                            format!("--mtp-c1-drafts must be in 1..={MAX_EXTENDED_DRAFTS}")
                        })?,
                )
            }
            "--mtp-c1-deep-drafts" => {
                self.mtp_c1_deep_drafts = Some(
                    value
                        .parse::<usize>()
                        .ok()
                        .filter(|count| (1..=MAX_EXTENDED_DRAFTS).contains(count))
                        .ok_or_else(|| {
                            format!("--mtp-c1-deep-drafts must be in 1..={MAX_EXTENDED_DRAFTS}")
                        })?,
                )
            }
            "--mtp-c1-deep-context" => {
                self.mtp_c1_deep_context = Some(
                    value
                        .parse::<usize>()
                        .ok()
                        .filter(|pos| *pos >= 1)
                        .ok_or_else(|| "--mtp-c1-deep-context must be 1 or more".to_owned())?,
                )
            }
            "--mtp-batch-drafts" => {
                self.mtp_batch_drafts = Some(
                    value
                        .parse::<usize>()
                        .ok()
                        .filter(|count| (1..=MAX_EXTENDED_DRAFTS).contains(count))
                        .ok_or_else(|| {
                            format!("--mtp-batch-drafts must be in 1..={MAX_EXTENDED_DRAFTS}")
                        })?,
                )
            }
            "--adaptive-mtp-threshold" => {
                self.adaptive_mtp_threshold = Some(
                    value
                        .parse::<f32>()
                        .ok()
                        .filter(|t| t.is_finite() && *t > 0.0 && *t < 1.0)
                        .ok_or_else(|| {
                            "--adaptive-mtp-threshold must be strictly between 0 and 1".to_owned()
                        })?,
                )
            }
            "--adaptive-mtp-min-drafts" => {
                self.adaptive_mtp_min_drafts = Some(
                    value
                        .parse::<usize>()
                        .ok()
                        .filter(|k| (1..=MAX_EXTENDED_DRAFTS.max(DSPARK_MAX_DRAFTS)).contains(k))
                        .ok_or_else(|| {
                            format!(
                                "--adaptive-mtp-min-drafts must be in 1..={MAX_EXTENDED_DRAFTS}"
                            )
                        })?,
                )
            }
            "--adaptive-mtp-min-batch" => {
                self.adaptive_mtp_min_batch = Some(
                    value
                        .parse::<usize>()
                        .ok()
                        .filter(|n| (1..=MAX_REQUESTS).contains(n))
                        .ok_or_else(|| {
                            format!("--adaptive-mtp-min-batch must be in 1..={MAX_REQUESTS}")
                        })?,
                )
            }
            "--mtp-tree-topology" => {
                self.mtp_tree_topology = Some(MtpTreeTopology::parse(&value)?);
            }
            "--mtp-tree-branch-threshold" => {
                self.mtp_tree_branch_threshold = Some(
                    value
                        .parse::<f32>()
                        .ok()
                        .filter(|t| t.is_finite() && *t > 0.0 && *t <= 1.0)
                        .ok_or_else(|| {
                            "--mtp-tree-branch-threshold must be finite and in (0, 1]".to_owned()
                        })?,
                )
            }
            "--batch-topk-splits" => {
                self.options.batch_topk_splits_override = Some(
                    value
                        .parse::<u32>()
                        .ok()
                        .filter(|n| (1..=64).contains(n))
                        .ok_or_else(|| "--batch-topk-splits must be in 1..=64".to_owned())?,
                )
            }
            "--draft-head" => {
                self.options.draft_head = match value.as_str() {
                    "bf16" => DraftHead::Bf16,
                    "w8a16" => DraftHead::W8a16,
                    "w4a16" => DraftHead::W4a16,
                    _ => return Err("--draft-head must be bf16, w8a16 or w4a16".to_owned()),
                }
            }
            "--draft-vocab" => self.draft_vocab_file = Some(PathBuf::from(value)),
            "--draft-vocab-size" => {
                self.draft_vocab_size = Some(
                    value
                        .parse::<usize>()
                        .ok()
                        .filter(|count| *count > 0)
                        .ok_or_else(|| {
                            "--draft-vocab-size must be a positive integer".to_owned()
                        })?,
                )
            }
            "--kernels" => self.kernels = Some(PathBuf::from(value)),
            "--device0" => {
                self.device0 = value
                    .parse()
                    .map_err(|_| "--device0 must be an integer".to_owned())?
            }
            "--device1" => {
                self.device1 = value
                    .parse()
                    .map_err(|_| "--device1 must be an integer".to_owned())?
            }
            "--eos-id" => {
                self.eos_id = Some(
                    value
                        .parse()
                        .map_err(|_| "--eos-id must be an integer".to_owned())?,
                )
            }
            "--python" => self.python = PathBuf::from(value),
            "--tokenizer-helper" => self.tokenizer_helper = PathBuf::from(value),
            "--tokenizer-command" => self.tokenizer_command = Some(PathBuf::from(value)),
            "--tokenizer-timeout-secs" => {
                self.tokenizer_timeout = std::time::Duration::from_secs(
                    value
                        .parse::<u64>()
                        .ok()
                        .filter(|secs| *secs > 0)
                        .ok_or_else(|| {
                            "--tokenizer-timeout-secs must be a positive integer".to_owned()
                        })?,
                )
            }
            "--gemm" => self.gemm = value,
            "--hc-kernels" => self.options.hc_kernels = HcKernels::parse(&value)?,
            "--gdn-kernels" => self.options.gdn_kernels = GdnKernels::parse(&value)?,
            "--gdn-cuda-kernels" => self.options.gdn_cuda_kernels = Some(PathBuf::from(value)),
            "--gdn-chunk-cuda-kernels" => {
                self.options.gdn_chunk_cuda_kernels = Some(PathBuf::from(value))
            }
            "--gemm-triton-ops" => {
                self.options.gemm_triton_families = GemmFamily::parse_list(&value)?
            }
            "--small-gemm" => self.options.small_gemm = SmallGemm::parse(&value)?,
            "--cublaslt" => self.cublaslt = Some(PathBuf::from(value)),
            "--cublaslt-tuning" => self.options.cublaslt_tuning = Some(PathBuf::from(value)),
            "--save-cublaslt-tuning" => {
                self.options.save_cublaslt_tuning = Some(PathBuf::from(value))
            }
            "--w8a16-tuning" => self.options.w8a16_tuning = Some(PathBuf::from(value)),
            "--moe-tuning" => self.options.moe_tuning = Some(PathBuf::from(value)),
            "--moe-backend" => {
                self.options.moe_backend = match value.as_str() {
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
            "--moe-align" => self.options.moe_align = MoeAlign::parse(&value)?,
            "--marlin-kernels" => self.options.marlin_kernels = Some(PathBuf::from(value)),
            "--marlin-moe-fast-kernels" => {
                self.options.marlin_moe_fast_kernels = Some(PathBuf::from(value))
            }
            "--marlin-moe-fast-config" => self.options.marlin_moe_fast_config = Some(value),
            "--router-cuda-kernels" => {
                self.options.router_cuda_kernels = Some(PathBuf::from(value))
            }
            "--w8a16-backend" => self.options.w8a16_backend = W8a16Backend::parse(&value)?,
            "--marlin-dense-kernels" => {
                self.options.marlin_dense_kernels = Some(PathBuf::from(value))
            }
            "--topk-cuda-kernels" => self.options.topk_cuda_kernels = Some(PathBuf::from(value)),
            "--marlin-dense-tiles" => {
                self.options.marlin_dense_tiles = MarlinDenseTiles::parse(&value)?
            }
            "--marlin-dense-decode-config" => {
                validate_marlin_dense_decode_config(&value)?;
                self.options.marlin_dense_decode_config = Some(value);
            }
            "--qwen-moe-block-size" => {
                self.options.qwen_moe_block_size = QwenMoeBlockSize::parse(&value)?
            }
            "--qwen-hc-cuda" => self.options.qwen_hc_cuda = QwenHcCudaMode::parse(&value)?,
            "--qwen-hc-cuda-kernels" => {
                self.options.qwen_hc_cuda_kernels = Some(PathBuf::from(value))
            }
            "--qwen-hc-cuda-max-m" => {
                self.options.qwen_hc_cuda_max_m = value
                    .parse::<usize>()
                    .ok()
                    .filter(|m| (1..=HC_CUDA_MAX_M as usize).contains(m))
                    .ok_or_else(|| {
                        format!("--qwen-hc-cuda-max-m must be in 1..={HC_CUDA_MAX_M}")
                    })?;
                self.qwen_hc_cuda_max_m_cli = true;
            }
            "--qwen-skinny-bf16" => self.options.qwen_skinny_bf16 = SkinnyBf16Mode::parse(&value)?,
            "--qwen-skinny-bf16-kernels" => {
                self.options.qwen_skinny_bf16_kernels = Some(PathBuf::from(value))
            }
            "--small-gemm-cuda-kernels" => {
                self.options.small_gemm_cuda_kernels = Some(PathBuf::from(value))
            }
            "--int4-projections" => {
                self.options.int4_projections = Int8ProjectionFamily::parse_int4_list(&value)?
            }
            "--int8-projections" => {
                self.options.int8_projections = Int8ProjectionFamily::parse_list(&value)?
            }
            "--checkpoint-dir" | "--ple-dir" => self.options.host_dir = Some(PathBuf::from(value)),
            "--qsa-kernels" => self.options.qsa_kernels = Some(PathBuf::from(value)),
            "--qsa-cuda-kernels" => self.options.qsa_cuda_kernels = Some(PathBuf::from(value)),
            "--qsa-prefill-cuda-kernels" => {
                self.options.qsa_prefill_cuda_kernels = Some(PathBuf::from(value))
            }
            "--qsa-decode-cuda-splits" => {
                self.options.qsa_decode_cuda_splits = Some(QsaDecodeCudaSplits::parse(&value)?)
            }
            "--qsa-scores-cuda-kernels" => {
                self.options.qsa_scores_cuda_kernels = Some(PathBuf::from(value))
            }
            "--max-context" => {
                self.options.max_context = Some(
                    value
                        .parse()
                        .map_err(|_| "--max-context must be a positive integer".to_owned())?,
                )
            }
            "--slots" => {
                self.options.slots = Some(
                    value
                        .parse()
                        .ok()
                        .filter(|slots| (1..=INKLING2_MAX_SLOTS).contains(slots))
                        .ok_or_else(|| format!("--slots must be in 1..={MAX_REQUESTS}"))?,
                )
            }
            _ => unreachable!("apply() gates the flag list"),
        }
        Ok(())
    }

    /// Cross-flag checks both binaries share; resolves `--gemm`.
    pub fn finish(&mut self) -> Result<(), String> {
        let inkling2 = self.is_inkling2();
        self.options.validate_int4_projections()?;
        if inkling2
            && (!self.options.int4_projections.is_empty()
                || self.options.draft_head == DraftHead::W4a16)
        {
            return Err("W4A16 dense projections and draft heads require the Qwen executor".into());
        }
        let prefill_limit = if inkling2 {
            MAX_INKLING2_STEP_TOKENS
        } else {
            MAX_LARGE_STEP_TOKENS
        };
        if !(1..=prefill_limit).contains(&self.prefill_chunk) {
            return Err(format!("--prefill-chunk must be in 1..={prefill_limit}"));
        }
        if self.package.is_some() && self.rank0_package.is_some() {
            return Err("--package cannot be combined with --rank0-package".to_owned());
        }
        if self.package.is_some() && self.rank1_package.is_some() {
            return Err(
                "--package (single-GPU Inkling-2) cannot be combined with --rank1-package"
                    .to_owned(),
            );
        }
        if self.dspark_package.is_some() && self.mtp_package.is_some() {
            return Err("--dspark-package cannot be combined with --mtp-package".to_owned());
        }
        if self.dspark_drafts.is_some() && self.mtp > 0 {
            return Err("--dspark-drafts cannot be combined with --mtp".to_owned());
        }
        if !inkling2
            && let Some(slots) = self.options.slots
            && slots > MAX_REQUESTS
        {
            return Err(format!("--slots must be in 1..={MAX_REQUESTS}"));
        }
        if !inkling2 && self.mtp > MAX_EXTENDED_DRAFTS {
            return Err(format!("--mtp must be in 1..={MAX_EXTENDED_DRAFTS}"));
        }
        if !inkling2
            && let Some(min_drafts) = self.adaptive_mtp_min_drafts
            && min_drafts > MAX_EXTENDED_DRAFTS
        {
            return Err(format!(
                "--adaptive-mtp-min-drafts must be in 1..={MAX_EXTENDED_DRAFTS}"
            ));
        }
        if let Some(c1) = self.mtp_c1_drafts {
            if inkling2 {
                return Err(
                    "--mtp-c1-drafts is only supported on Qwen 3.8 (not Inkling-2)".to_owned(),
                );
            }
            if self.mtp == 0 {
                return Err("--mtp-c1-drafts requires --mtp".to_owned());
            }
            if !(1..=MAX_EXTENDED_DRAFTS).contains(&c1) {
                return Err(format!(
                    "--mtp-c1-drafts must be in 1..={MAX_EXTENDED_DRAFTS}"
                ));
            }
        }
        if self.mtp_c1_adaptive_ema {
            if inkling2 {
                return Err(
                    "--mtp-c1-adaptive-ema is only supported on Qwen 3.8 (not Inkling-2)"
                        .to_owned(),
                );
            }
            if self.mtp_c1_drafts.is_none_or(|c1| c1 < 6) {
                return Err("--mtp-c1-adaptive-ema requires --mtp-c1-drafts 6 or more".to_owned());
            }
        }
        if self.mtp_c1_deep_context.is_some() && self.mtp_c1_deep_drafts.is_none() {
            return Err("--mtp-c1-deep-context requires --mtp-c1-deep-drafts".to_owned());
        }
        if let Some(pos) = self.mtp_c1_deep_context
            && pos == 0
        {
            return Err("--mtp-c1-deep-context must be 1 or more".to_owned());
        }
        if let Some(deep) = self.mtp_c1_deep_drafts {
            if inkling2 {
                return Err(
                    "--mtp-c1-deep-drafts is only supported on Qwen 3.8 (not Inkling-2)".to_owned(),
                );
            }
            if self.mtp == 0 {
                return Err("--mtp-c1-deep-drafts requires --mtp".to_owned());
            }
            let Some(c1) = self.mtp_c1_drafts else {
                return Err("--mtp-c1-deep-drafts requires --mtp-c1-drafts".to_owned());
            };
            if deep == 0 || deep > c1 {
                return Err(format!(
                    "--mtp-c1-deep-drafts must be in 1..={c1}, got {deep}"
                ));
            }
            if self.mtp_c1_adaptive_ema {
                return Err(
                    "--mtp-c1-deep-drafts cannot be combined with --mtp-c1-adaptive-ema".to_owned(),
                );
            }
        }
        if let Some(batch_d) = self.mtp_batch_drafts {
            if inkling2 {
                return Err(
                    "--mtp-batch-drafts is only supported on Qwen 3.8 (not Inkling-2)".to_owned(),
                );
            }
            if self.mtp == 0 {
                return Err("--mtp-batch-drafts requires --mtp".to_owned());
            }
            if batch_d == 0 || batch_d > self.mtp {
                return Err(format!(
                    "--mtp-batch-drafts must be in 1..={}, got {batch_d}",
                    self.mtp
                ));
            }
        }

        self.options.gemm = match self.gemm.as_str() {
            "triton" => GemmBackend::Triton,
            "cublas" => GemmBackend::Cublas {
                library: self.cublaslt.clone(),
            },
            _ => return Err("--gemm must be triton or cublas".to_owned()),
        };
        if self.options.save_cublaslt_tuning.is_some() && !self.options.cublaslt_autotune_startup {
            return Err("--save-cublaslt-tuning requires --cublaslt-autotune-startup".to_owned());
        }
        if !inkling2
            && self.options.cublaslt_autotune_startup
            && matches!(self.options.gemm, GemmBackend::Triton)
        {
            return Err(
                "--cublaslt-autotune-startup requires --gemm cublas (cannot combine with --gemm triton)"
                    .to_owned(),
            );
        }
        if !inkling2
            && self.options.cublaslt_tuning.is_some()
            && matches!(self.options.gemm, GemmBackend::Triton)
        {
            return Err(
                "--cublaslt-tuning requires --gemm cublas (cannot combine with --gemm triton)"
                    .to_owned(),
            );
        }
        if !inkling2
            && matches!(self.options.moe_backend, MoeBackend::Triton)
            && self.options.marlin_kernels.is_some()
        {
            return Err(
                "--marlin-kernels requires --moe-backend marlin or marlin-hybrid".to_owned(),
            );
        }
        if !self.options.marlin_moe_fast && self.options.marlin_moe_fast_kernels.is_some() {
            return Err("--marlin-moe-fast-kernels requires --marlin-moe-fast".to_owned());
        }
        if !self.options.marlin_moe_fast && self.options.marlin_moe_fast_config.is_some() {
            return Err("--marlin-moe-fast-config requires --marlin-moe-fast".to_owned());
        }
        if !inkling2
            && self.options.marlin_moe_fast
            && matches!(self.options.moe_backend, MoeBackend::Triton)
        {
            return Err(
                "--marlin-moe-fast requires --moe-backend marlin or marlin-hybrid".to_owned(),
            );
        }
        if self.options.marlin_moe_fast && self.inkling_marlin_l1 {
            return Err(
                "--inkling-marlin-l1 cannot be combined with --marlin-moe-fast (Marlin fast kernels already use exact shared memory)"
                    .to_owned(),
            );
        }
        if self.inkling_prefill_bm5 && self.inkling_prefill_bm80 {
            return Err(
                "--inkling-prefill-bm5 and --inkling-prefill-bm80 are mutually exclusive"
                    .to_owned(),
            );
        }
        if self.inkling_fast_ops_v2 && !self.inkling_fast_ops {
            return Err("--inkling-fast-ops-v2 requires --inkling-fast-ops".to_owned());
        }
        if self.inkling_packed_qkv_prep && !self.inkling_fused_proj {
            return Err("--inkling-packed-qkv-prep requires --inkling-fused-proj".to_owned());
        }
        if self.inkling_fast_sconv_v3 && !(self.inkling_fast_ops_v2 && self.inkling_fused_proj) {
            return Err(
                "--inkling-fast-sconv-v3 requires --inkling-fast-ops-v2 and --inkling-fused-proj"
                    .to_owned(),
            );
        }
        if self.inkling_swa_splitk_fast
            && !(self.inkling_swa_splitk || self.inkling_swa_bm20_split_fast)
        {
            return Err("--inkling-swa-splitk-fast requires --inkling-swa-splitk".to_owned());
        }
        if self.inkling_batched_mgate && !(self.inkling_fast_ops_v2 && self.inkling_fused_proj) {
            return Err(
                "--inkling-batched-mgate requires --inkling-fast-ops-v2 and --inkling-fused-proj"
                    .to_owned(),
            );
        }
        if self.inkling_prefill_bm5 && self.inkling_prefill_bm20 {
            return Err(
                "--inkling-prefill-bm5 and --inkling-prefill-bm20 are mutually exclusive"
                    .to_owned(),
            );
        }
        if self.prefill_chunk <= 1 {
            for (enabled, flag) in [
                (self.inkling_prefill_bm5, "--inkling-prefill-bm5"),
                (self.inkling_prefill_bm20, "--inkling-prefill-bm20"),
                (self.inkling_prefill_bm80, "--inkling-prefill-bm80"),
            ] {
                if enabled {
                    return Err(format!("{flag} requires --prefill-chunk greater than 1"));
                }
            }
        }
        if self.inkling_moe_m16
            && self
                .options
                .marlin_moe_fast_config
                .as_deref()
                .is_some_and(|name| name.starts_with("marlin_nvfp4_fast_m8_"))
        {
            return Err(
                "--inkling-moe-m16 cannot be combined with an M8 --marlin-moe-fast-config"
                    .to_owned(),
            );
        }
        let fast_config = self.options.marlin_moe_fast_config.as_deref();
        if self.inkling_moe_m32
            && fast_config.is_some_and(|name| {
                name.starts_with("marlin_nvfp4_fast_m8_")
                    || name.starts_with("marlin_nvfp4_fast_m16_")
            })
        {
            return Err(
                "--inkling-moe-m32 conflicts with an M8/M16 --marlin-moe-fast-config".to_owned(),
            );
        }
        if !inkling2 && fast_config.is_some_and(|name| name.starts_with("marlin_nvfp4_fast_m32_")) {
            return Err(
                "an M32 --marlin-moe-fast-config requires an Inkling-2 package (--package)"
                    .to_owned(),
            );
        }
        for (enabled, flag) in [
            (self.inkling_moe_e128, "--inkling-moe-e128"),
            (self.inkling_moe_m16, "--inkling-moe-m16"),
            (self.inkling_moe_m32, "--inkling-moe-m32"),
            (self.inkling_moe_m64, "--inkling-moe-m64"),
            (self.inkling_moe_fused_swiglu, "--inkling-moe-fused-swiglu"),
        ] {
            if enabled && !self.options.marlin_moe_fast {
                return Err(format!("{flag} requires --marlin-moe-fast"));
            }
        }
        if self.inkling_moe_fused_swiglu
            && self
                .options
                .marlin_moe_fast_config
                .as_deref()
                .is_some_and(|name| name != "auto")
        {
            return Err(
                "--inkling-moe-fused-swiglu requires --marlin-moe-fast-config auto".to_owned(),
            );
        }
        if self.inkling_full_graphs && !self.options.cuda_graph {
            return Err("--inkling-full-graphs requires --cuda-graph".to_owned());
        }
        if self.inkling_serve_graphs && !self.options.cuda_graph {
            return Err("--inkling-serve-graphs requires --cuda-graph".to_owned());
        }
        if self.inkling_serve_graphs && self.inkling_full_graphs {
            return Err(
                "--inkling-serve-graphs and --inkling-full-graphs are mutually exclusive"
                    .to_owned(),
            );
        }
        if self.dspark_fused_head {
            if !self.inkling_greedy_argmax {
                return Err("--dspark-fused-head requires --inkling-greedy-argmax".to_owned());
            }
            if self.effective_dspark_drafts() == 0 || self.inkling2_dspark_package().is_none() {
                return Err(
                    "--dspark-fused-head requires a DSpark package and a positive draft count"
                        .to_owned(),
                );
            }
        }
        if self.dspark_cuda_graph && self.options.kernel_timing {
            return Err(
                "--dspark-cuda-graph needs graph steps; drop --kernel-timing or --dspark-cuda-graph"
                    .to_owned(),
            );
        }
        if self.inkling_fast_mgate && !self.inkling_fused_proj {
            return Err("--inkling-fast-mgate requires --inkling-fused-proj".to_owned());
        }
        let has_inkling_opt_flag = self.inkling_loop_cd_logits
            || self.inkling_loop_cd_cli.used()
            || self.inkling_full_graphs
            || self.inkling_serve_graphs
            || self.inkling_marlin_l1
            || self.inkling_fused_proj
            || self.inkling_greedy_argmax
            || self.inkling_fast_mgate
            || self.inkling_fast_ops
            || self.inkling_fast_ops_v2
            || self.inkling_fast_moe_align
            || self.inkling_moe_m64
            || self.inkling_attnres_vec4
            || self.inkling_skinny_bf16_gemm
            || self.inkling_skinny_bf16_m4
            || self.inkling_skinny_bf16_tc_reg
            || self.inkling_skinny_bf16_tc_reg_m4
            || self.inkling_attnres_smallm
            || self.inkling_moe_sconv_par8
            || self.inkling_packed_qkv_prep
            || self.inkling_fast_sconv_v3
            || self.inkling_attnres_v3
            || self.inkling_prefill_bm20
            || self.inkling_bm20_multiwave
            || self.inkling_bm20_weighted
            || self.inkling_global_bm20_fast
            || self.inkling_swa_bm20_tc
            || self.inkling_swa_bm20_split_fast
            || self.inkling_fast_attn_merge
            || self.inkling_mgate_vec4
            || self.inkling_autotune_cublaslt
            || self.inkling_prefill_bm80
            || self.inkling_verify_bm5
            || self.inkling_moe_e128
            || self.inkling_moe_m16
            || self.inkling_moe_m32
            || self.inkling_moe_m32_n256
            || self.inkling_fast_router_gemm
            || self.inkling_fused_moe_sconv
            || self.inkling_fused_moe_sconv_v2
            || self.inkling_mxfp8_s3
            || self.inkling_moe_fused_swiglu
            || self.inkling_moe_fused_router
            || self.inkling_fast_router_m64
            || self.inkling_swa_splitk
            || self.inkling_swa_splitk_fast
            || self.inkling_batched_mgate
            || self.dspark_fast_draft
            || self.dspark_fused_head
            || self.inkling_prefill_bm5
            || self.inkling_prefill_last_logits
            || self.dspark_cuda_graph
            || self.dspark_fold_cache.is_some();
        if !inkling2 && has_inkling_opt_flag {
            return Err(
                "--inkling-* and --dspark-* flags require an Inkling-2 package (--package)"
                    .to_owned(),
            );
        }
        if self.inkling_loop_cd_logits || self.inkling_loop_cd_cli.used() {
            let target = self.inkling2_target_package();
            if target.is_none_or(|path| {
                super::inkling2_engine::peek_package_shape(path)
                    .is_ok_and(|shape| !matches!(shape, ExecutionShape::Inkling2Loop(_)))
            }) {
                return Err("--inkling-loop-cd-* flags require an Inkling-2 package".to_owned());
            }
        }
        if self.inkling_loop_cd_cli.used() && !self.inkling_loop_cd_logits {
            return Err("LoopCD option flags require --inkling-loop-cd-logits".to_owned());
        }
        if self.inkling_moe_sconv_par8 && !self.inkling_fused_proj {
            return Err("--inkling-moe-sconv-par8 requires --inkling-fused-proj".to_owned());
        }
        if self.inkling_moe_sconv_par8 && !self.inkling_fast_ops {
            return Err("--inkling-moe-sconv-par8 requires --inkling-fast-ops".to_owned());
        }
        if self.inkling_moe_m32_n256 && !self.inkling_moe_m32 {
            return Err("--inkling-moe-m32-n256 requires --inkling-moe-m32".to_owned());
        }
        if self.inkling_bm20_multiwave && !self.inkling_prefill_bm20 {
            return Err("--inkling-bm20-multiwave requires --inkling-prefill-bm20".to_owned());
        }
        for (requested, requirement_met, message) in [
            (
                self.inkling_skinny_bf16_m4,
                self.inkling_skinny_bf16_gemm,
                "--inkling-skinny-bf16-m4 requires --inkling-skinny-bf16-gemm",
            ),
            (
                self.inkling_skinny_bf16_tc_reg_m4,
                self.inkling_skinny_bf16_gemm && self.inkling_skinny_bf16_tc_reg,
                "--inkling-skinny-bf16-tc-reg-m4 requires --inkling-skinny-bf16-gemm and --inkling-skinny-bf16-tc-reg",
            ),
            (
                self.inkling_swa_bm20_split_fast,
                self.inkling_prefill_bm20
                    && self.inkling_swa_splitk_fast
                    && self.inkling_bm20_multiwave,
                "--inkling-swa-bm20-split-fast requires --inkling-prefill-bm20, --inkling-swa-splitk-fast, and --inkling-bm20-multiwave",
            ),
            (
                self.inkling_global_bm20_fast,
                !self.inkling_prefill_bm80,
                "--inkling-global-bm20-fast conflicts with --inkling-prefill-bm80",
            ),
            (
                self.inkling_global_bm20_fast,
                self.inkling_prefill_bm20 && self.inkling_bm20_weighted,
                "--inkling-global-bm20-fast requires --inkling-prefill-bm20 and --inkling-bm20-weighted",
            ),
            (
                self.inkling_fast_router_m64,
                self.inkling_moe_fused_router && self.inkling_fast_moe_align,
                "--inkling-fast-router-m64 requires --inkling-moe-fused-router and --inkling-fast-moe-align",
            ),
            (
                self.inkling_swa_bm20_split_fast,
                !self.inkling_swa_bm20_tc,
                "--inkling-swa-bm20-split-fast conflicts with --inkling-swa-bm20-tc",
            ),
            (
                self.inkling_bm20_weighted,
                self.inkling_prefill_bm20,
                "--inkling-bm20-weighted requires --inkling-prefill-bm20",
            ),
            (
                self.inkling_swa_bm20_tc,
                self.inkling_prefill_bm20,
                "--inkling-swa-bm20-tc requires --inkling-prefill-bm20",
            ),
            (
                self.inkling_mgate_vec4,
                self.inkling_fast_ops,
                "--inkling-mgate-vec4 requires --inkling-fast-ops",
            ),
            (
                self.inkling_autotune_cublaslt,
                matches!(self.options.gemm, GemmBackend::Cublas { .. }),
                "--inkling-autotune-cublaslt requires --gemm cublas",
            ),
        ] {
            if requested && !requirement_met {
                return Err(message.to_owned());
            }
        }
        if self.inkling_attnres_v3 && !self.inkling_fast_ops {
            return Err("--inkling-attnres-v3 requires --inkling-fast-ops".to_owned());
        }
        if self.prefill_chunk > MAX_STEP_TOKENS {
            self.options.max_step_tokens = Some(self.prefill_chunk.max(MAX_STEP_TOKENS));
        }
        if !inkling2 && self.prefill_chunk > 256 {
            // Auto-enable slim generation scratch above chunk=256 so Qwen 512/1024 chunks
            // fit comfortably below All-21's chunk=256 VRAM footprint.
            self.options.qwen_slim_scratch = true;
        }
        if self.options.qwen_moe_block_size != QwenMoeBlockSize::M8
            && (!self.options.moe_backend.uses_marlin() || !self.options.marlin_moe_fast)
        {
            return Err(
                "--qwen-moe-block-size requires --moe-backend marlin|marlin-hybrid and --marlin-moe-fast"
                    .to_owned(),
            );
        }
        if self.options.qwen_moe_block_size != QwenMoeBlockSize::M8
            && self
                .options
                .marlin_moe_fast_config
                .as_deref()
                .is_some_and(|cfg| cfg != "auto")
        {
            return Err(
                "--marlin-moe-fast-config cannot pin a single kernel when --qwen-moe-block-size switches block sizes (use auto or omit)"
                    .to_owned(),
            );
        }
        if self.options.qwen_moe_m32_n256 && self.options.qwen_moe_block_size.max_block_size() < 32
        {
            return Err(
                "--qwen-moe-m32-n256 requires --qwen-moe-block-size 32, 64, auto or auto64"
                    .to_owned(),
            );
        }
        if self.options.qwen_moe_fused_swiglu {
            if inkling2 {
                return Err(
                    "--qwen-moe-fused-swiglu is for Qwen packages (use --inkling-moe-fused-swiglu for Inkling-2)"
                        .to_owned(),
                );
            }
            if !matches!(self.options.moe_backend, MoeBackend::Marlin) {
                return Err("--qwen-moe-fused-swiglu requires --moe-backend marlin".to_owned());
            }
            if !self.options.marlin_moe_fast {
                return Err("--qwen-moe-fused-swiglu requires --marlin-moe-fast".to_owned());
            }
            if self
                .options
                .marlin_moe_fast_config
                .as_deref()
                .is_some_and(|cfg| cfg != "auto")
            {
                return Err(
                    "--qwen-moe-fused-swiglu requires --marlin-moe-fast-config auto".to_owned(),
                );
            }
        }
        if self.options.qwen_moe_m8_grid4 {
            if inkling2 {
                return Err("--qwen-moe-m8-grid4 is for Qwen packages".to_owned());
            }
            if !self.options.marlin_moe_fast {
                return Err("--qwen-moe-m8-grid4 requires --marlin-moe-fast".to_owned());
            }
        }
        if self.options.qwen_moe_m32_grid3 {
            if inkling2 {
                return Err("--qwen-moe-m32-grid3 is for Qwen packages".to_owned());
            }
            if !self.options.marlin_moe_fast {
                return Err("--qwen-moe-m32-grid3 requires --marlin-moe-fast".to_owned());
            }
        }
        if self.options.mtp_prefill_cache_only {
            if inkling2 {
                return Err("--mtp-prefill-cache-only is for Qwen packages".to_owned());
            }
            if self.mtp == 0 {
                return Err("--mtp-prefill-cache-only requires --mtp".to_owned());
            }
        }
        if self.options.qwen_moe_m8_dp {
            if inkling2 {
                return Err("--qwen-moe-m8-dp is for Qwen packages".to_owned());
            }
            if !self.options.marlin_moe_fast {
                return Err("--qwen-moe-m8-dp requires --marlin-moe-fast".to_owned());
            }
            if self
                .options
                .marlin_moe_fast_config
                .as_deref()
                .is_some_and(|cfg| cfg != "auto")
            {
                return Err("--qwen-moe-m8-dp requires --marlin-moe-fast-config auto".to_owned());
            }
        }
        if self.options.qwen_moe_w2_dp {
            if inkling2 {
                return Err("--qwen-moe-w2-dp is for Qwen packages".to_owned());
            }
            if !self.options.marlin_moe_fast {
                return Err("--qwen-moe-w2-dp requires --marlin-moe-fast".to_owned());
            }
            if self
                .options
                .marlin_moe_fast_config
                .as_deref()
                .is_some_and(|cfg| cfg != "auto")
            {
                return Err("--qwen-moe-w2-dp requires --marlin-moe-fast-config auto".to_owned());
            }
        }
        if self.options.qwen_moe_w2_dp_batch && !self.options.qwen_moe_w2_dp {
            return Err("--qwen-moe-w2-dp-batch requires --qwen-moe-w2-dp".to_owned());
        }
        if self.options.qwen_fast_moe_align && !self.options.moe_backend.uses_marlin() {
            return Err(
                "--qwen-fast-moe-align requires --moe-backend marlin|marlin-hybrid".to_owned(),
            );
        }
        if self.options.qwen_fast_moe_align_decode && !self.options.moe_backend.uses_marlin() {
            return Err(
                "--qwen-fast-moe-align-decode requires --moe-backend marlin|marlin-hybrid"
                    .to_owned(),
            );
        }
        if self.options.qwen_fused_router_align {
            if !self.options.moe_zero_copy_overlap {
                return Err("--qwen-fused-router-align requires --moe-zero-copy-overlap".to_owned());
            }
            if !matches!(self.options.moe_backend, MoeBackend::Marlin) {
                return Err("--qwen-fused-router-align requires --moe-backend marlin".to_owned());
            }
        }
        if self.options.qwen_router_align_v2 {
            if !self.options.moe_zero_copy_overlap {
                return Err("--qwen-router-align-v2 requires --moe-zero-copy-overlap".to_owned());
            }
            if !matches!(self.options.moe_backend, MoeBackend::Marlin) {
                return Err("--qwen-router-align-v2 requires --moe-backend marlin".to_owned());
            }
        }
        if self.options.qwen_router_align_v2_batch {
            if !self.options.moe_zero_copy_overlap {
                return Err(
                    "--qwen-router-align-v2-batch requires --moe-zero-copy-overlap".to_owned(),
                );
            }
            if !matches!(self.options.moe_backend, MoeBackend::Marlin) {
                return Err("--qwen-router-align-v2-batch requires --moe-backend marlin".to_owned());
            }
        }
        if self.options.qwen_moe_reduce_v2_all_m && !self.options.moe_zero_copy_overlap {
            return Err("--qwen-moe-reduce-v2-all-m requires --moe-zero-copy-overlap".to_owned());
        }
        if self.options.qwen_moe_silu_reduce_v2 && !self.options.moe_zero_copy_overlap {
            return Err("--qwen-moe-silu-reduce-v2 requires --moe-zero-copy-overlap".to_owned());
        }
        if self.options.qwen_moe_reduce_v3 && !self.options.moe_zero_copy_overlap {
            return Err("--qwen-moe-reduce-v3 requires --moe-zero-copy-overlap".to_owned());
        }
        if self.options.fast_gpu_embed_ple_upload
            && (!self.options.moe_zero_copy_overlap
                || !(self.fast_ple_stage || self.options.fast_ple_stage))
        {
            return Err(
                "--fast-gpu-embed-ple-upload requires --moe-zero-copy-overlap and --fast-ple-stage"
                    .to_owned(),
            );
        }
        if self.options.ple_decode_cuda && !self.options.moe_zero_copy_overlap {
            return Err("--ple-decode-cuda requires --moe-zero-copy-overlap".to_owned());
        }
        if self.options.ple_prefill_cuda && !self.options.moe_zero_copy_overlap {
            return Err("--ple-prefill-cuda requires --moe-zero-copy-overlap".to_owned());
        }
        if self.options.mtp_tree_implicit_short_selection
            && (!(self.mtp_tree || self.options.mtp_tree.enabled) || !self.options.qsa_cuda_select)
        {
            return Err(
                "--mtp-tree-implicit-short-selection requires --mtp-tree and --qsa-cuda-select"
                    .to_owned(),
            );
        }
        if self.options.qsa_merge_one_head_cta
            && !(self.options.qsa_decode_cuda
                || self.options.qsa_decode_cuda_all_pos
                || self.options.qsa_prefill_fast)
        {
            return Err(
                "--qsa-merge-one-head-cta requires --qsa-decode-cuda, --qsa-decode-cuda-all-pos, or --qsa-prefill-fast"
                    .to_owned(),
            );
        }
        if self.options.gdn_prefill_chunk_v4
            && (self.options.gdn_kernels != GdnKernels::CudaChunk
                || !self.options.gdn_prefill_conv_fused)
        {
            return Err(
                "--gdn-prefill-chunk-v4 requires --gdn-kernels cuda-chunk and --gdn-prefill-conv-fused"
                    .to_owned(),
            );
        }
        if self.options.gdn_prefill_chunk_v5
            && (self.options.gdn_kernels != GdnKernels::CudaChunk
                || !self.options.gdn_prefill_conv_fused)
        {
            return Err(
                "--gdn-prefill-chunk-v5 requires --gdn-kernels cuda-chunk and --gdn-prefill-conv-fused"
                    .to_owned(),
            );
        }
        if self.options.gdn_prefill_chunk_v6
            && (self.options.gdn_kernels != GdnKernels::CudaChunk
                || !self.options.gdn_prefill_conv_fused)
        {
            return Err(
                "--gdn-prefill-chunk-v6 requires --gdn-kernels cuda-chunk and --gdn-prefill-conv-fused"
                    .to_owned(),
            );
        }
        if self.options.qwen_hc_up_bf16_fused_large_m && !self.options.qwen_hc_cuda.is_enabled() {
            return Err(
                "--qwen-hc-up-bf16-fused-large-m requires --qwen-hc-cuda bf16 or w8a16".to_owned(),
            );
        }
        if self.options.qwen_moe_dp_v2
            && (!self.options.marlin_moe_fast || !self.options.qwen_moe_fused_swiglu)
        {
            return Err(
                "--qwen-moe-dp-v2 requires --marlin-moe-fast and --qwen-moe-fused-swiglu"
                    .to_owned(),
            );
        }
        if self.options.qwen_skip_prefill_final_hc && !self.options.qwen_prefill_last_logits {
            return Err(
                "--qwen-skip-prefill-final-hc requires --qwen-prefill-last-logits".to_owned(),
            );
        }
        if self.options.qwen_shared_mlp_overlap {
            if !self.options.moe_zero_copy_overlap {
                return Err("--qwen-shared-mlp-overlap requires --moe-zero-copy-overlap".to_owned());
            }
            if self.options.small_gemm == SmallGemm::Triton {
                return Err(
                    "--qwen-shared-mlp-overlap conflicts with --small-gemm triton".to_owned(),
                );
            }
        }
        if !self.options.qwen_hc_cuda.is_enabled() && self.options.qwen_hc_cuda_kernels.is_some() {
            return Err("--qwen-hc-cuda-kernels requires --qwen-hc-cuda bf16 or w8a16".to_owned());
        }
        if !self.options.qwen_hc_cuda.is_enabled() && self.qwen_hc_cuda_max_m_cli {
            return Err("--qwen-hc-cuda-max-m requires --qwen-hc-cuda bf16 or w8a16".to_owned());
        }
        if self.options.qwen_hc_cuda_max_m > HC_CUDA_DEFAULT_MAX_M
            && (!self.options.qwen_hc_cuda.uses_w8a16() || !self.options.qwen_hc_cuda_v5)
        {
            return Err(format!(
                "--qwen-hc-cuda-max-m > {HC_CUDA_DEFAULT_MAX_M} requires --qwen-hc-cuda w8a16 and --qwen-hc-cuda-v5"
            ));
        }
        if self.options.qwen_hc_up_repacked && !self.options.qwen_hc_cuda.uses_w8a16() {
            return Err("--qwen-hc-up-repacked requires --qwen-hc-cuda w8a16".to_owned());
        }
        if self.options.qwen_hc_cuda_v5 && !self.options.qwen_hc_cuda.uses_w8a16() {
            return Err("--qwen-hc-cuda-v5 requires --qwen-hc-cuda w8a16".to_owned());
        }
        if self.options.qwen_hc_down_epilogue_cuda && !self.options.qwen_hc_cuda.is_enabled() {
            return Err(
                "--qwen-hc-down-epilogue-cuda requires --qwen-hc-cuda bf16 or w8a16".to_owned(),
            );
        }
        if self.options.qwen_hc_combine_160 && !self.options.qwen_hc_cuda.is_enabled() {
            return Err("--qwen-hc-combine-160 requires --qwen-hc-cuda bf16 or w8a16".to_owned());
        }
        if self.options.qwen_hc_down_n24_sk5
            && (!self.options.qwen_hc_cuda.uses_w8a16() || !self.options.qwen_hc_cuda_v5)
        {
            return Err(
                "--qwen-hc-down-n24-sk5 requires --qwen-hc-cuda w8a16 and --qwen-hc-cuda-v5"
                    .to_owned(),
            );
        }
        if self.options.qwen_hc_gated_mix_cuda && !self.options.qwen_hc_cuda.is_enabled() {
            return Err(
                "--qwen-hc-gated-mix-cuda requires --qwen-hc-cuda bf16 or w8a16".to_owned(),
            );
        }
        if self.options.qwen_hc_cuda.is_enabled() {
            if self.options.hc_kernels != HcKernels::FusedExact {
                return Err("--qwen-hc-cuda requires --hc-kernels fused-exact".to_owned());
            }
            if self
                .options
                .int8_projections
                .contains(&Int8ProjectionFamily::Hc)
            {
                return Err("--qwen-hc-cuda conflicts with --int8-projections hc".to_owned());
            }
        }
        if self.options.qwen_skinny_bf16.is_enabled()
            && !matches!(self.options.gemm, GemmBackend::Cublas { .. })
        {
            return Err("--qwen-skinny-bf16 requires --gemm cublas".to_owned());
        }
        if !self.options.qwen_skinny_bf16.is_enabled()
            && self.options.qwen_skinny_bf16_kernels.is_some()
        {
            return Err("--qwen-skinny-bf16-kernels requires --qwen-skinny-bf16".to_owned());
        }
        if !self.options.qwen_fused_mlp_tc
            && !self.options.qwen_fused_shared_down
            && !self.options.qwen_small_bf16_tc
            && !self.options.qwen_in_proj_ba_main_tc
            && self.options.small_gemm_cuda_kernels.is_some()
        {
            return Err(
                "--small-gemm-cuda-kernels requires --qwen-fused-mlp-tc, --qwen-fused-shared-down, --qwen-small-bf16-tc, or --qwen-in-proj-ba-main-tc"
                    .to_owned(),
            );
        }
        if self.options.qwen_fused_mlp_tc {
            if inkling2 {
                return Err("--qwen-fused-mlp-tc is for Qwen packages".to_owned());
            }
            if self.options.small_gemm != SmallGemm::Fused {
                return Err("--qwen-fused-mlp-tc requires --small-gemm fused".to_owned());
            }
            if !matches!(self.options.gemm, GemmBackend::Cublas { .. }) {
                return Err("--qwen-fused-mlp-tc requires --gemm cublas".to_owned());
            }
            if self.options.qwen_shared_mlp_overlap {
                return Err(
                    "--qwen-fused-mlp-tc conflicts with --qwen-shared-mlp-overlap".to_owned(),
                );
            }
            if self
                .options
                .gemm_triton_families
                .contains(&GemmFamily::Router)
                || self
                    .options
                    .gemm_triton_families
                    .contains(&GemmFamily::SharedExpert)
            {
                return Err(
                    "--qwen-fused-mlp-tc conflicts with --gemm-triton-ops router/shared".to_owned(),
                );
            }
        }
        if self.options.qwen_fused_shared_down {
            if inkling2 {
                return Err("--qwen-fused-shared-down is for Qwen packages".to_owned());
            }
            if !matches!(self.options.gemm, GemmBackend::Cublas { .. }) {
                return Err("--qwen-fused-shared-down requires --gemm cublas".to_owned());
            }
            if self.options.shared_int8 {
                return Err("--qwen-fused-shared-down conflicts with --shared-int8".to_owned());
            }
            if self
                .options
                .int8_projections
                .contains(&Int8ProjectionFamily::Shared)
            {
                return Err(
                    "--qwen-fused-shared-down conflicts with --int8-projections shared".to_owned(),
                );
            }
            if self
                .options
                .gemm_triton_families
                .contains(&GemmFamily::SharedExpert)
            {
                return Err(
                    "--qwen-fused-shared-down conflicts with --gemm-triton-ops shared".to_owned(),
                );
            }
        }
        if self.options.qwen_fused_shared_down_n16 && !self.options.qwen_fused_shared_down {
            return Err(
                "--qwen-fused-shared-down-n16 requires --qwen-fused-shared-down".to_owned(),
            );
        }
        if self.options.qwen_in_proj_ba_main_tc && inkling2 {
            return Err("--qwen-in-proj-ba-main-tc is for Qwen packages".to_owned());
        }
        if self.options.qwen_small_bf16_tc {
            if inkling2 {
                return Err("--qwen-small-bf16-tc is for Qwen packages".to_owned());
            }
            if !matches!(self.options.gemm, GemmBackend::Cublas { .. }) {
                return Err("--qwen-small-bf16-tc requires --gemm cublas".to_owned());
            }
        }
        if self.options.small_gemm_prepack_b
            && !self.options.qwen_fused_mlp_tc
            && !self.options.qwen_fused_shared_down
        {
            return Err(
                "--small-gemm-prepack-b requires --qwen-fused-mlp-tc or --qwen-fused-shared-down"
                    .to_owned(),
            );
        }
        if !self.options.marlin_dense_fast_decode
            && self.options.marlin_dense_decode_config.is_some()
        {
            return Err(
                "--marlin-dense-decode-config requires --marlin-dense-fast-decode".to_owned(),
            );
        }
        if self.options.marlin_dense_fast_decode
            && !matches!(self.options.w8a16_backend, W8a16Backend::Marlin)
        {
            return Err("--marlin-dense-fast-decode requires --w8a16-backend marlin".to_owned());
        }
        if self.options.marlin_dense_n32_decode
            && !matches!(self.options.w8a16_backend, W8a16Backend::Marlin)
        {
            return Err("--marlin-dense-n32-decode requires --w8a16-backend marlin".to_owned());
        }
        if self.options.marlin_dense_sk4_decode
            && !matches!(self.options.w8a16_backend, W8a16Backend::Marlin)
        {
            return Err("--marlin-dense-sk4-decode requires --w8a16-backend marlin".to_owned());
        }
        if self.options.marlin_dense_batch_decode
            && !matches!(self.options.w8a16_backend, W8a16Backend::Marlin)
        {
            return Err("--marlin-dense-batch-decode requires --w8a16-backend marlin".to_owned());
        }
        if self.options.prefill_dequant_cache_mib > 0 && !self.options.marlin_dense_dequant_cublas {
            return Err(
                "--prefill-dequant-cache-mib requires --marlin-dense-dequant-cublas".into(),
            );
        }
        if self.options.marlin_dense_dequant_cublas {
            if !matches!(self.options.w8a16_backend, W8a16Backend::Marlin) {
                return Err(
                    "--marlin-dense-dequant-cublas requires --w8a16-backend marlin".to_owned(),
                );
            }
            if matches!(self.options.gemm, GemmBackend::Triton) {
                return Err("--marlin-dense-dequant-cublas requires --gemm cublas".to_owned());
            }
        }
        if self.options.prefill_w8a8_int8_tc {
            if !matches!(self.options.w8a16_backend, W8a16Backend::Marlin) {
                return Err("--prefill-w8a8-int8-tc requires --w8a16-backend marlin".to_owned());
            }
            if matches!(self.options.gemm, GemmBackend::Triton) {
                return Err("--prefill-w8a8-int8-tc requires --gemm cublas".to_owned());
            }
        }
        if !self.options.int8_projections.is_empty()
            && !matches!(self.options.w8a16_backend, W8a16Backend::Marlin)
        {
            return Err("--int8-projections requires --w8a16-backend marlin".to_owned());
        }
        if self
            .options
            .int8_projections
            .contains(&Int8ProjectionFamily::Shared)
            && self.options.small_gemm == SmallGemm::Fused
            && !self.options.qwen_shared_mlp_overlap
            && matches!(self.options.gemm, GemmBackend::Cublas { .. })
            && !self
                .options
                .gemm_triton_families
                .contains(&GemmFamily::SharedExpert)
            && !self
                .options
                .gemm_triton_families
                .contains(&GemmFamily::Router)
        {
            return Err(
                "--int8-projections shared conflicts with --small-gemm fused (shared gate_up_proj is concatenated into the fused MLP weight)"
                    .to_owned(),
            );
        }
        if self.options.int8_projections_replace {
            if self.options.int8_projections.is_empty() {
                return Err("--int8-projections-replace requires --int8-projections".to_owned());
            }
            if !matches!(self.options.marlin_dense_tiles, MarlinDenseTiles::Wide) {
                return Err(
                    "--int8-projections-replace requires --marlin-dense-tiles wide".to_owned(),
                );
            }
        }
        let allow_router_cuda = self.options.moe_zero_copy_overlap
            || ((self.prefill_chunk > MAX_STEP_TOKENS
                || self.options.qwen_moe_block_size.max_block_size() > 8
                || self.options.qwen_fast_moe_align
                || self.options.qwen_fast_moe_align_decode)
                && self.options.moe_backend.uses_marlin());
        if !allow_router_cuda
            && !self.options.fast_packed_lookahead
            && self.options.router_cuda_kernels.is_some()
        {
            return Err(
                "--router-cuda-kernels requires --moe-zero-copy-overlap or large/fast Marlin MoE alignment"
                    .to_owned(),
            );
        }
        if !(self.options.qsa_prefill_fast
            || self.options.qsa_decode_cuda
            || self.options.qsa_decode_cuda_all_pos
            || self.options.qsa_prefill_attn_tc
            || self.options.qsa_prefill_attn_tc_v2)
            && self.options.qsa_prefill_cuda_kernels.is_some()
        {
            return Err(
                "--qsa-prefill-cuda-kernels requires --qsa-prefill-fast, --qsa-prefill-attn-tc, --qsa-prefill-attn-tc-v2, --qsa-decode-cuda or --qsa-decode-cuda-all-pos"
                    .to_owned(),
            );
        }
        if !(self.options.qsa_decode_cuda || self.options.qsa_decode_cuda_all_pos)
            && self.options.qsa_decode_cuda_splits.is_some()
        {
            return Err(
                "--qsa-decode-cuda-splits requires --qsa-decode-cuda or --qsa-decode-cuda-all-pos"
                    .to_owned(),
            );
        }
        if self.options.qsa_decode_splits_v2 && !self.options.qsa_decode_cuda {
            return Err("--qsa-decode-splits-v2 requires --qsa-decode-cuda".to_owned());
        }
        self.options.validate_qsa_score_options()?;
        if self.options.qsa_cuda_select_split && !self.options.qsa_cuda_select {
            return Err("--qsa-cuda-select-split requires --qsa-cuda-select".to_owned());
        }
        if !self.options.qsa_scores_cuda && self.options.qsa_scores_cuda_kernels.is_some() {
            return Err("--qsa-scores-cuda-kernels requires --qsa-scores-cuda".to_owned());
        }
        if self.options.qsa_scores_cuda_decode && !self.options.qsa_scores_cuda {
            return Err("--qsa-scores-cuda-decode requires --qsa-scores-cuda".to_owned());
        }
        if self.options.qsa_scores_prefill_m32 && !self.options.qsa_scores_cuda {
            return Err("--qsa-scores-prefill-m32 requires --qsa-scores-cuda".to_owned());
        }
        if !self.options.gdn_kernels.uses_gdn_cuda() && self.options.gdn_cuda_kernels.is_some() {
            return Err(
                "--gdn-cuda-kernels requires --gdn-kernels cuda-warp, cuda-hybrid, or cuda-chunk"
                    .to_owned(),
            );
        }
        if self.options.gdn_decode_fast && !self.options.gdn_kernels.uses_gdn_cuda() {
            return Err(
                "--gdn-decode-fast requires --gdn-kernels cuda-warp, cuda-hybrid, or cuda-chunk"
                    .to_owned(),
            );
        }
        if self.options.gdn_fused_norm && !self.options.gdn_decode_fast {
            return Err("--gdn-fused-norm requires --gdn-decode-fast".to_owned());
        }
        if self.options.gdn_linear_conv_window_commit && !self.options.gdn_decode_fast {
            return Err("--gdn-linear-conv-window-commit requires --gdn-decode-fast".to_owned());
        }
        if self.options.gdn_batch_fused_norm && !self.options.gdn_delta_replay {
            return Err("--gdn-batch-fused-norm requires --gdn-delta-replay".to_owned());
        }
        if self.options.gdn_delta_replay_v2 && !self.options.gdn_delta_replay {
            return Err("--gdn-delta-replay-v2 requires --gdn-delta-replay".to_owned());
        }
        if self.options.gdn_delta_replay
            && !matches!(
                self.options.gdn_kernels,
                GdnKernels::CudaWarp | GdnKernels::CudaHybrid | GdnKernels::CudaChunk
            )
        {
            return Err(
                "--gdn-delta-replay requires --gdn-kernels cuda-warp|cuda-hybrid|cuda-chunk"
                    .to_owned(),
            );
        }
        if self.options.gdn_prefill_conv_fused && self.options.gdn_kernels != GdnKernels::CudaChunk
        {
            return Err("--gdn-prefill-conv-fused requires --gdn-kernels cuda-chunk".to_owned());
        }
        if self.options.gdn_prefill_norm_cuda && !self.options.gdn_kernels.uses_gdn_cuda() {
            return Err(
                "--gdn-prefill-norm-cuda requires --gdn-kernels cuda-warp, cuda-hybrid, or cuda-chunk"
                    .to_owned(),
            );
        }
        if self.options.gdn_kernels != GdnKernels::CudaChunk
            && self.options.gdn_chunk_cuda_kernels.is_some()
        {
            return Err("--gdn-chunk-cuda-kernels requires --gdn-kernels cuda-chunk".to_owned());
        }
        let drafts = self.effective_drafts();
        if inkling2 {
            let dspark_pkg = self.inkling2_dspark_package();
            if self.inkling_verify_bm5 && (dspark_pkg.is_none() || drafts == 0) {
                return Err(
                    "--inkling-verify-bm5 requires a DSpark package and a positive draft count"
                        .to_owned(),
                );
            }
            if drafts > 0 && dspark_pkg.is_none() {
                return Err(
                    "--dspark-drafts / --mtp needs --dspark-package (or --mtp-package)".to_owned(),
                );
            }
            if drafts == 0 && dspark_pkg.is_some() {
                return Err(
                    "--dspark-package without --dspark-drafts (1..=7) or --mtp would never run"
                        .to_owned(),
                );
            }
        } else {
            if self.mtp > 0 && self.mtp_package.is_none() {
                return Err(
                    "--mtp needs --mtp-package (tools/export_package.py --mtp-package)".to_owned(),
                );
            }
            if self.mtp == 0 && self.mtp_package.is_some() {
                return Err("--mtp-package without --mtp would never run".to_owned());
            }
        }
        if !self.adaptive_mtp && self.adaptive_mtp_threshold.is_some() {
            return Err("--adaptive-mtp-threshold requires --adaptive-mtp".to_owned());
        }
        if !self.adaptive_mtp && self.adaptive_mtp_min_drafts.is_some() {
            return Err("--adaptive-mtp-min-drafts requires --adaptive-mtp".to_owned());
        }
        if !self.adaptive_mtp && self.adaptive_mtp_min_batch.is_some() {
            return Err("--adaptive-mtp-min-batch requires --adaptive-mtp".to_owned());
        }
        if !self.mtp_tree && self.mtp_tree_topology.is_some() {
            return Err("--mtp-tree-topology requires --mtp-tree".to_owned());
        }
        if !self.mtp_tree && self.mtp_tree_branch_threshold.is_some() {
            return Err("--mtp-tree-branch-threshold requires --mtp-tree".to_owned());
        }
        if !self.mtp_tree && self.mtp_tree_single_graph {
            return Err("--mtp-tree-single-graph requires --mtp-tree".to_owned());
        }
        if !self.mtp_tree && self.mtp_tree_proposal_presence {
            return Err("--mtp-tree-proposal-presence requires --mtp-tree".into());
        }
        if !self.mtp_tree && self.mtp_tree_deep_sampled {
            return Err("--mtp-tree-deep-sampled requires --mtp-tree".to_owned());
        }
        if self.mtp_tree {
            if inkling2 {
                return Err("--mtp-tree is not supported for Inkling2/DSpark".to_owned());
            }
            if self.mtp == 0 {
                return Err("--mtp-tree requires --mtp".to_owned());
            }
            if !self.options.gdn_decode_fast {
                return Err("--mtp-tree requires --gdn-decode-fast".to_owned());
            }
            if !self.options.qsa_cuda_select {
                return Err("--mtp-tree requires --qsa-cuda-select".to_owned());
            }
            let tree_cfg = MtpTreeConfig {
                enabled: true,
                topology: self.mtp_tree_topology.unwrap_or_default(),
                branch_threshold: self
                    .mtp_tree_branch_threshold
                    .unwrap_or(DEFAULT_TREE_BRANCH_THRESHOLD),
                single_graph: self.mtp_tree_single_graph,
                deep_sampled: self.mtp_tree_deep_sampled,
                proposal_presence: self.mtp_tree_proposal_presence,
            };
            tree_cfg.validate().map_err(|e| e.to_string())?;
            self.options.mtp_tree = tree_cfg;
        }
        if let Some(min_batch) = self.adaptive_mtp_min_batch
            && !(1..=MAX_REQUESTS).contains(&min_batch)
        {
            return Err(format!(
                "--adaptive-mtp-min-batch must be in 1..={MAX_REQUESTS}"
            ));
        }
        let adaptive_min_batch = self
            .adaptive_mtp_min_batch
            .unwrap_or(DEFAULT_ADAPTIVE_MTP_MIN_BATCH);
        // When `min_batch > 1`, adaptive early-exit never runs at `c1` (`batch == 1`),
        // so `--mtp-c1-drafts` is unconstrained by `--adaptive-mtp` / `--adaptive-mtp-min-drafts`.
        let min_active_drafts = if inkling2 {
            drafts
        } else if self.mtp == 0 {
            0
        } else if adaptive_min_batch > 1 {
            self.mtp.min(self.mtp_batch_drafts.unwrap_or(self.mtp))
        } else {
            self.mtp
                .min(self.mtp_c1_drafts.unwrap_or(self.mtp))
                .min(self.mtp_c1_deep_drafts.unwrap_or(self.mtp))
                .min(self.mtp_batch_drafts.unwrap_or(self.mtp))
        };
        if self.adaptive_mtp && drafts < 2 {
            return Err(if inkling2 {
                "--adaptive-mtp requires --dspark-drafts / --mtp 2 or more".to_owned()
            } else {
                "--adaptive-mtp requires --mtp 2 or more".to_owned()
            });
        }
        if self.adaptive_mtp && min_active_drafts < 2 {
            return Err(if self.mtp_batch_drafts.is_some_and(|d| d < 2) {
                "--adaptive-mtp requires --mtp-batch-drafts 2 or more".to_owned()
            } else if self.mtp_c1_deep_drafts.is_some_and(|d| d < 2) {
                "--adaptive-mtp requires --mtp-c1-deep-drafts 2 or more".to_owned()
            } else {
                "--adaptive-mtp requires --mtp-c1-drafts 2 or more".to_owned()
            });
        }
        if let Some(min_drafts) = self.adaptive_mtp_min_drafts
            && min_drafts > min_active_drafts
        {
            return Err(format!(
                "--adaptive-mtp-min-drafts {min_drafts} exceeds --mtp {min_active_drafts}"
            ));
        }
        if self.options.moe_align == MoeAlign::Warp
            && self.options.moe_backend == MoeBackend::Triton
        {
            return Err("--moe-align warp requires a Marlin MoE backend".to_owned());
        }
        if !inkling2 && self.mtp == 0 && self.options.draft_head != DraftHead::Bf16 {
            return Err(format!(
                "--draft-head {} requires --mtp",
                self.options.draft_head.as_str()
            ));
        }
        if self.draft_vocab_size.is_some() && self.draft_vocab_file.is_none() {
            return Err("--draft-vocab-size requires --draft-vocab".to_owned());
        }
        if !inkling2
            && self.draft_vocab_file.is_some()
            && self.options.draft_head == DraftHead::Bf16
        {
            return Err("--draft-vocab requires --draft-head w8a16 or w4a16".to_owned());
        }
        if inkling2 && self.draft_vocab_file.is_some() && drafts == 0 {
            return Err("--draft-vocab requires --dspark-drafts 1..=7 (or --mtp)".to_owned());
        }
        if self.dspark_fast_draft && drafts == 0 {
            return Err("--dspark-fast-draft requires --dspark-drafts 1..=7 (or --mtp)".to_owned());
        }
        if self.dspark_cuda_graph && drafts == 0 {
            return Err("--dspark-cuda-graph requires --dspark-drafts 1..=7 (or --mtp)".to_owned());
        }
        if self.dspark_fold_cache.is_some() && drafts == 0 {
            return Err("--dspark-fold-cache requires --dspark-drafts 1..=7 (or --mtp)".to_owned());
        }
        if !self.options.fast_draft_sampling && self.options.topk_cuda_kernels.is_some() {
            return Err("--topk-cuda-kernels requires --fast-draft-sampling".to_owned());
        }
        if self.options.fast_argmax_cuda && !self.options.fast_draft_sampling {
            return Err("--fast-argmax-cuda requires --fast-draft-sampling".to_owned());
        }
        if self.options.fast_presence_topk20 && !self.options.fast_draft_sampling {
            return Err("--fast-presence-topk20 requires --fast-draft-sampling".to_owned());
        }
        if self.options.fast_batch_topk && !self.options.fast_draft_sampling {
            return Err("--fast-batch-topk requires --fast-draft-sampling".to_owned());
        }
        if self.options.mtp_batch_fast {
            if inkling2 {
                return Err("--mtp-batch-fast is not supported for Inkling2/DSpark".to_owned());
            }
            if self.mtp == 0 {
                return Err("--mtp-batch-fast requires --mtp".to_owned());
            }
            if !self.options.fast_draft_sampling {
                return Err("--mtp-batch-fast requires --fast-draft-sampling".to_owned());
            }
            if !self.options.mtp_single_graph {
                return Err("--mtp-batch-fast requires --mtp-single-graph".to_owned());
            }
        }
        if self.options.mtp_fc_w8a16 {
            if inkling2 {
                return Err("--mtp-fc-w8a16 is not supported for Inkling2/DSpark".to_owned());
            }
            if self.mtp == 0 {
                return Err("--mtp-fc-w8a16 requires --mtp".to_owned());
            }
            if !matches!(self.options.w8a16_backend, W8a16Backend::Marlin) {
                return Err("--mtp-fc-w8a16 requires --w8a16-backend marlin".to_owned());
            }
        }
        if self.options.mtp_fc_overlap {
            if inkling2 {
                return Err("--mtp-fc-overlap is not supported for Inkling2/DSpark".to_owned());
            }
            if self.mtp == 0 {
                return Err("--mtp-fc-overlap requires --mtp".to_owned());
            }
            if !self.options.mtp_fc_w8a16 {
                return Err("--mtp-fc-overlap requires --mtp-fc-w8a16".to_owned());
            }
            if !self.options.moe_zero_copy_overlap {
                return Err("--mtp-fc-overlap requires --moe-zero-copy-overlap".to_owned());
            }
        }
        if self.options.mtp_reuse_qsa_selection && !self.options.mtp_single_graph {
            return Err("--mtp-reuse-qsa-selection requires --mtp-single-graph".to_owned());
        }
        if self.options.mtp_single_graph {
            if inkling2 {
                return Err("--mtp-single-graph is not supported for Inkling2/DSpark".to_owned());
            }
            if self.mtp < 2 {
                return Err("--mtp-single-graph requires --mtp 2 or more".to_owned());
            }
            if !self.options.cuda_graph {
                return Err("--mtp-single-graph requires --cuda-graph".to_owned());
            }
            if !self.options.fast_draft_sampling {
                return Err("--mtp-single-graph requires --fast-draft-sampling".to_owned());
            }
            if self.options.draft_head == DraftHead::Bf16 || self.draft_vocab_file.is_none() {
                return Err(
                    "--mtp-single-graph requires --draft-head w8a16 or w4a16 and --draft-vocab"
                        .to_owned(),
                );
            }
        }
        if self.options.kernel_timing && self.options.cuda_graph {
            return Err(
                "--kernel-timing needs eager steps; drop --cuda-graph for the timing run"
                    .to_owned(),
            );
        }
        let pp_peer_double_buffer =
            self.pp_peer_double_buffer || self.options.pp_peer_double_buffer;
        if pp_peer_double_buffer {
            if !self.pp_overlap_prefill {
                return Err("--pp-peer-double-buffer requires --pp-overlap-prefill".to_owned());
            }
            if self.pp_peer == PpPeerRequest::Off {
                return Err(
                    "--pp-peer-double-buffer requires --pp-peer auto or on (incompatible with --pp-peer off)"
                        .to_owned(),
                );
            }
        }
        self.pp_peer_double_buffer = pp_peer_double_buffer;
        self.options.pp_peer_double_buffer = pp_peer_double_buffer;
        let pp_prefill_async_dma = self.pp_prefill_async_dma || self.options.pp_prefill_async_dma;
        if pp_prefill_async_dma {
            if !self.pp_overlap_prefill {
                return Err("--pp-prefill-async-dma requires --pp-overlap-prefill".to_owned());
            }
            if !pp_peer_double_buffer {
                return Err("--pp-prefill-async-dma requires --pp-peer-double-buffer".to_owned());
            }
            if self.pp_peer == PpPeerRequest::Off {
                return Err(
                    "--pp-prefill-async-dma requires --pp-peer auto or on (incompatible with --pp-peer off)"
                        .to_owned(),
                );
            }
        }
        self.pp_prefill_async_dma = pp_prefill_async_dma;
        self.options.pp_prefill_async_dma = pp_prefill_async_dma;
        let pp_prefill_lossless_pack =
            self.pp_prefill_lossless_pack || self.options.pp_prefill_lossless_pack;
        if pp_prefill_lossless_pack {
            if !self.options.moe_zero_copy_overlap {
                return Err(
                    "--pp-prefill-lossless-pack requires --moe-zero-copy-overlap".to_owned(),
                );
            }
            if self.pp_peer == PpPeerRequest::Off {
                return Err(
                    "--pp-prefill-lossless-pack requires --pp-peer auto or on (incompatible with --pp-peer off)"
                        .to_owned(),
                );
            }
        }
        self.pp_prefill_lossless_pack = pp_prefill_lossless_pack;
        self.options.pp_prefill_lossless_pack = pp_prefill_lossless_pack;
        let fast_ple_stage = self.fast_ple_stage || self.options.fast_ple_stage;
        self.fast_ple_stage = fast_ple_stage;
        self.options.fast_ple_stage = fast_ple_stage;
        // Wave Q27: keep `max_decode_tokens == None` (5 tokens, 0 B extra VRAM) unless
        // Qwen MTP explicitly asks for > 4 drafts via `--mtp 5..=7` or `--mtp-c1-drafts 5..=7`.
        if !inkling2
            && (self.max_mtp_drafts() > MAX_DRAFTS || self.mtp_tree)
            && self.options.max_decode_tokens.is_none()
        {
            let target = self
                .max_mtp_drafts()
                .saturating_add(1)
                .max(if self.mtp_tree { MAX_TREE_NODES } else { 0 });
            self.options.max_decode_tokens = Some(target);
        }
        // Wave Q27 VRAM optimization: when `--mtp <= 4` and (`--mtp-c1-drafts > 4` or `--mtp-tree`),
        // only solo (`batch == 1`) requests ever run `> 5` decode tokens, so share
        // the extra `max_decode_tokens - 5` GDN recurrent rows across slots.
        if !inkling2
            && self.mtp > 0
            && self.mtp <= MAX_DRAFTS
            && (self.mtp_c1_drafts.is_some_and(|d| d > MAX_DRAFTS) || self.mtp_tree)
        {
            self.options.c1_shared_recurrent_k8 = true;
        }
        Ok(())
    }

    /// Returns `true` when this configuration targets a single-GPU `Inkling2Loop` model.
    ///
    /// Triggered by `--package`, any `--dspark-*` / `--inkling-*-kernels` flag, or a lone
    /// `--rank0-package` (without `--rank1-package`) whose package header declares
    /// `ExecutionShape::Inkling2Loop`.
    pub fn is_inkling2(&self) -> bool {
        if self.package.is_some()
            || self.dspark_package.is_some()
            || self.dspark_drafts.is_some()
            || self.inkling_moe_kernels.is_some()
            || self.inkling_attn_kernels.is_some()
            || self.inkling_ops_kernels.is_some()
        {
            return true;
        }
        if let (Some(path), None) = (self.rank0_package.as_deref(), self.rank1_package.as_deref())
            && matches!(
                super::inkling2_engine::peek_package_shape(path),
                Ok(ExecutionShape::Inkling2Loop(_))
            )
        {
            return true;
        }
        false
    }

    pub fn inkling2_target_package(&self) -> Option<&Path> {
        self.package.as_deref().or_else(|| {
            self.rank1_package
                .is_none()
                .then_some(self.rank0_package.as_deref())
                .flatten()
        })
    }

    pub fn inkling2_dspark_package(&self) -> Option<&Path> {
        self.dspark_package
            .as_deref()
            .or(self.mtp_package.as_deref())
    }

    pub fn effective_dspark_drafts(&self) -> usize {
        self.dspark_drafts.unwrap_or(self.mtp)
    }

    /// Effective speculative draft count (`0..=7` for both Inkling-2 and Qwen).
    pub fn effective_drafts(&self) -> usize {
        if self.is_inkling2() {
            self.effective_dspark_drafts()
        } else {
            self.mtp
        }
    }

    /// Maximum Qwen MTP draft count across all concurrencies (`max(--mtp, --mtp-c1-drafts)`).
    pub fn max_mtp_drafts(&self) -> usize {
        if self.mtp == 0 {
            0
        } else {
            self.mtp.max(self.mtp_c1_drafts.unwrap_or(0))
        }
    }

    /// Single-request (`c1`) Qwen MTP draft count (`--mtp-c1-drafts` if set, else `--mtp`).
    pub fn c1_effective_mtp(&self) -> usize {
        if self.mtp == 0 {
            0
        } else {
            self.mtp_c1_drafts.unwrap_or(self.mtp)
        }
    }

    /// Context position threshold for `--mtp-c1-deep-drafts` (default `32_768`).
    pub fn effective_mtp_c1_deep_context(&self) -> usize {
        self.mtp_c1_deep_context
            .unwrap_or(DEFAULT_MTP_C1_DEEP_CONTEXT)
    }

    pub fn cublaslt_library(&self) -> Option<&Path> {
        self.cublaslt.as_deref()
    }

    /// Resolves the SM80 CUDA kernel directories required by `Inkling2Executor`.
    pub fn inkling2_kernel_dirs(&self) -> Result<Inkling2KernelDirs, String> {
        let mut dirs = match self.kernels.as_deref() {
            Some(root) => Inkling2KernelDirs::from_root(root),
            None => Inkling2KernelDirs {
                marlin_moe: self.options.marlin_kernels.clone().ok_or_else(|| {
                    "Inkling-2 requires --kernels DIR or --marlin-kernels DIR".to_owned()
                })?,
                marlin_moe_fast: self.options.marlin_moe_fast_kernels.clone(),
                marlin_moe_fast_config: self.options.marlin_moe_fast_config.clone(),
                inkling_moe_cuda: self.inkling_moe_kernels.clone().ok_or_else(|| {
                    "Inkling-2 requires --kernels DIR or --inkling-moe-kernels DIR".to_owned()
                })?,
                inkling_attn_cuda: self.inkling_attn_kernels.clone().ok_or_else(|| {
                    "Inkling-2 requires --kernels DIR or --inkling-attn-kernels DIR".to_owned()
                })?,
                inkling_ops_cuda: self.inkling_ops_kernels.clone().ok_or_else(|| {
                    "Inkling-2 requires --kernels DIR or --inkling-ops-kernels DIR".to_owned()
                })?,
            },
        };
        if let Some(marlin) = &self.options.marlin_kernels {
            dirs.marlin_moe = marlin.clone();
        }
        if self.options.marlin_moe_fast {
            if let Some(fast) = &self.options.marlin_moe_fast_kernels {
                dirs.marlin_moe_fast = Some(fast.clone());
            } else if dirs.marlin_moe_fast.is_none() {
                dirs.marlin_moe_fast = dirs
                    .marlin_moe
                    .parent()
                    .map(|parent| parent.join("marlin_moe_fast"));
            }
            if let Some(cfg) = &self.options.marlin_moe_fast_config {
                dirs.marlin_moe_fast_config = Some(cfg.clone());
            }
        } else {
            dirs.marlin_moe_fast = None;
            dirs.marlin_moe_fast_config = None;
        }
        if let Some(moe) = &self.inkling_moe_kernels {
            dirs.inkling_moe_cuda = moe.clone();
        }
        if let Some(attn) = &self.inkling_attn_kernels {
            dirs.inkling_attn_cuda = attn.clone();
        }
        if let Some(ops) = &self.inkling_ops_kernels {
            dirs.inkling_ops_cuda = ops.clone();
        }
        Ok(dirs)
    }

    pub fn require_inkling2_packages(&self) -> Result<(&Path, Inkling2KernelDirs), String> {
        let target = self.inkling2_target_package().ok_or_else(|| {
            "--package FILE.qep (or --rank0-package FILE.qep) is required for Inkling-2".to_owned()
        })?;
        let dirs = self.inkling2_kernel_dirs()?;
        Ok((target, dirs))
    }

    pub fn require_packages(&self) -> Result<(&Path, &Path, &Path), String> {
        Ok((
            self.rank0_package
                .as_deref()
                .ok_or_else(|| "--rank0-package is required".to_owned())?,
            self.rank1_package
                .as_deref()
                .ok_or_else(|| "--rank1-package is required".to_owned())?,
            self.kernels
                .as_deref()
                .ok_or_else(|| "--kernels is required".to_owned())?,
        ))
    }

    pub fn resolve_inkling_loop_cd_tokens(
        &self,
        tokenizer: &mut dyn super::Tokenizer,
    ) -> Result<(Option<super::inkling2::Inkling2TokenIds>, Vec<i32>), String> {
        use super::inkling2::{Inkling2TokenIds, control_token_ids};

        let control_ids =
            if self.inkling_loop_cd_logits && self.inkling_loop_cd_preserve_control_tokens {
                control_token_ids(tokenizer).map_err(|error| {
                    format!("LoopCD control-token preservation requires tokenizer IDs: {error}")
                })?
            } else {
                Vec::new()
            };
        let ids = if self.inkling_loop_cd_logits && self.inkling_loop_cd_non_thinking_only {
            Some(
                Inkling2TokenIds::resolve_strict(tokenizer).map_err(|error| {
                    format!("LoopCD non-thinking-only mode requires tokenizer IDs: {error}")
                })?,
            )
        } else {
            None
        };
        Ok((ids, control_ids))
    }

    pub fn tokenizer_command(&self) -> Result<TokenizerCommand, String> {
        Ok(TokenizerCommand {
            python: self.python.clone(),
            helper: self.tokenizer_helper.clone(),
            command: self.tokenizer_command.clone(),
            read_timeout: self.tokenizer_timeout,
            prefix_cache: self.fast_tokenizer_ipc,
            native_tokenizer: self.fast_native_tokenizer,
            native_detokenizer: self.fast_native_detokenizer,
            checkpoint_dir: self
                .options
                .host_dir
                .clone()
                .ok_or_else(|| "--checkpoint-dir is required".to_owned())?,
        })
    }

    /// Effective per-request context cap (executor default when unset).
    pub fn max_context(&self) -> usize {
        self.options.max_context.unwrap_or(DEFAULT_MAX_CONTEXT)
    }

    /// Request slots every executor is loaded with (`--slots`).
    pub fn slots(&self) -> usize {
        self.options.slots.unwrap_or(MAX_REQUESTS)
    }

    /// Confidence-adaptive MTP config when `--adaptive-mtp` is enabled, else `None`.
    pub fn adaptive_mtp_config(&self) -> Option<AdaptiveMtpConfig> {
        self.adaptive_mtp.then(|| AdaptiveMtpConfig {
            threshold: self
                .adaptive_mtp_threshold
                .unwrap_or(DEFAULT_ADAPTIVE_MTP_THRESHOLD),
            min_drafts: self
                .adaptive_mtp_min_drafts
                .unwrap_or(DEFAULT_ADAPTIVE_MTP_MIN_DRAFTS),
            min_batch: self
                .adaptive_mtp_min_batch
                .unwrap_or(DEFAULT_ADAPTIVE_MTP_MIN_BATCH),
        })
    }
}

/// Reads a `--draft-vocab` file: a JSON list of token ids, most
/// frequent first (`tools/draft_vocab.py`). `size` keeps the first
/// `size` ids (the most frequent ones); asking for more ids than the
/// file holds is an error, never a silent clamp.
pub fn load_draft_vocab(path: &Path, size: Option<usize>) -> Result<DraftVocab, Box<dyn Error>> {
    let value: Value = serde_json::from_slice(&std::fs::read(path)?)?;
    let entries = value
        .as_array()
        .ok_or("--draft-vocab file must be a JSON list of token ids")?;
    if let Some(size) = size
        && size > entries.len()
    {
        return Err(format!(
            "--draft-vocab-size {size} exceeds the {} ids in {}",
            entries.len(),
            path.display()
        )
        .into());
    }
    let all = entries
        .iter()
        .map(|entry| {
            entry
                .as_i64()
                .and_then(|id| i32::try_from(id).ok())
                .ok_or_else(|| "--draft-vocab entries must be integer token ids".to_owned())
        })
        .collect::<Result<Vec<_>, _>>()?;
    let keep = size.unwrap_or(all.len());
    // tools/draft_vocab.py writes ids sorted ascending, not by frequency: truncating such a
    // file keeps the lowest ids (dropping EOS near 248044), so only whole files are allowed.
    if keep < all.len() && all.windows(2).all(|pair| pair[0] < pair[1]) {
        return Err(
            "--draft-vocab-size needs a frequency-ordered id file; this one is sorted by id \
                    (use the whole file or re-rank it most frequent first)"
                .into(),
        );
    }
    Ok(DraftVocab::new(all[..keep].to_vec())?)
}

fn append_eos_ids(ids: &mut Vec<i64>, value: &Value) {
    if let Some(id) = value.as_i64() {
        if !ids.contains(&id) {
            ids.push(id);
        }
    } else if let Some(values) = value.as_array() {
        for value in values {
            append_eos_ids(ids, value);
        }
    }
}

pub fn eos_ids_from_configs(config: &Value, generation: Option<&Value>) -> Vec<i64> {
    let mut ids = Vec::new();
    append_eos_ids(&mut ids, &config["text_config"]["eos_token_id"]);
    append_eos_ids(&mut ids, &config["eos_token_id"]);
    if let Some(generation) = generation {
        append_eos_ids(&mut ids, &generation["eos_token_id"]);
    }
    ids
}

/// The id `tokenizer_config.json` gives an added token string.
fn added_token_id(tokenizer_config: &Value, content: &str) -> Option<i64> {
    tokenizer_config["added_tokens_decoder"]
        .as_object()?
        .iter()
        .find(|(_, token)| token["content"] == content)
        .and_then(|(id, _)| id.parse().ok())
}

/// The id `tokenizer_config.json` gives `<|im_start|>`.
pub fn im_start_id(tokenizer_config: &Value) -> Option<i64> {
    added_token_id(tokenizer_config, "<|im_start|>")
}

/// End ids from the checkpoint configs plus `<|im_start|>` (Qwen) or Inkling-2
/// stop tokens (`<|content_model_end_sampling|>`, `<|endoftext|>`, `<|message_user|>`),
/// or exactly the `--eos-id` override.
pub fn eos_ids(config: &EngineConfig) -> Result<Vec<i64>, Box<dyn Error>> {
    if let Some(id) = config.eos_id {
        return Ok(vec![id]);
    }
    let checkpoint = config
        .options
        .host_dir
        .as_ref()
        .ok_or("--checkpoint-dir is required")?;
    let config_json: Value =
        serde_json::from_slice(&std::fs::read(checkpoint.join("config.json"))?)?;
    let generation = match std::fs::read(checkpoint.join("generation_config.json")) {
        Ok(bytes) => Some(serde_json::from_slice::<Value>(&bytes)?),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => None,
        Err(error) => return Err(error.into()),
    };
    let mut ids = eos_ids_from_configs(&config_json, generation.as_ref());
    let tok_cfg = std::fs::read(checkpoint.join("tokenizer_config.json"))
        .ok()
        .and_then(|bytes| serde_json::from_slice::<Value>(&bytes).ok());
    let inkling2 = config.is_inkling2()
        || super::inkling2_engine::is_inkling2_checkpoint_dir(checkpoint)
        || tok_cfg.as_ref().is_some_and(|tok| {
            added_token_id(tok, super::inkling2::RAW_CONTENT_MODEL_END_SAMPLING).is_some()
        });
    if inkling2 {
        if let Some(tok) = &tok_cfg {
            for marker in [
                super::inkling2::RAW_CONTENT_MODEL_END_SAMPLING,
                super::inkling2::RAW_END_OF_TEXT,
                super::inkling2::RAW_MESSAGE_USER,
            ] {
                if let Some(id) = added_token_id(tok, marker)
                    && !ids.contains(&id)
                {
                    ids.push(id);
                }
            }
        }
        if ids.is_empty() {
            return Err("checkpoint configs have no eos_token_id; use --eos-id".into());
        }
        return Ok(ids);
    }
    if ids.is_empty() {
        return Err("checkpoint configs have no eos_token_id; use --eos-id".into());
    }
    // A generated `<|im_start|>` opens a made-up next turn, so it ends the
    // reply too. Without the file or the token the set stays as it was.
    let im_start = tok_cfg.as_ref().and_then(im_start_id);
    match im_start {
        Some(id) if !ids.contains(&id) => ids.push(id),
        Some(_) => {}
        None => eprintln!(
            "no <|im_start|> id in the checkpoint's tokenizer_config.json: a generated <|im_start|> will not end a reply"
        ),
    }
    Ok(ids)
}

fn require_sm80(context: &Context) -> Result<(), String> {
    let info = context.device_info();
    if (info.compute_capability_major, info.compute_capability_minor) != (8, 0) {
        return Err(format!("device {} is not SM80", info.ordinal));
    }
    Ok(())
}

/// Gentle worker cap for background CPU pre-validation of `rank1` and `mtp`
/// inline tensors so Rank 0's PLE verification and H2D upload keep the bulk of
/// host cores while still finishing both packages well before Rank 0 completes.
const PREVALIDATE_MAX_WORKERS: usize = 2;

struct Prevalidator<'scope, 'files> {
    rank1_open_err: Option<std::io::Error>,
    rank1_rx: Option<mpsc::Receiver<Result<ValidatedPackage<'files>, PackageError>>>,
    mtp_open_err: Option<std::io::Error>,
    mtp_rx: Option<mpsc::Receiver<Result<ValidatedPackage<'files>, PackageError>>>,
    cancel: Arc<AtomicBool>,
    handle: Option<std::thread::ScopedJoinHandle<'scope, ()>>,
}

impl<'files> Prevalidator<'_, 'files> {
    fn take_rank1(&mut self) -> Result<ValidatedPackage<'files>, Box<dyn Error>> {
        if let Some(error) = self.rank1_open_err.take() {
            return Err(error.into());
        }
        let rx = self
            .rank1_rx
            .take()
            .ok_or("rank-1 package already consumed")?;
        let validated = rx
            .recv()
            .map_err(|_| "rank-1 pre-validation worker exited unexpectedly")?
            .map_err(ExecutorError::Package)?;
        Ok(validated)
    }

    fn take_mtp(&mut self) -> Result<Option<ValidatedPackage<'files>>, Box<dyn Error>> {
        if let Some(error) = self.mtp_open_err.take() {
            return Err(error.into());
        }
        let Some(rx) = self.mtp_rx.take() else {
            return Ok(None);
        };
        let validated = rx
            .recv()
            .map_err(|_| "MTP pre-validation worker exited unexpectedly")?
            .map_err(ExecutorError::Package)?;
        Ok(Some(validated))
    }
}

impl Drop for Prevalidator<'_, '_> {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Release);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

/// Maps `rank1_package` and optional `mtp_package` on the calling thread (holding
/// any open errors until the caller explicitly consumes them, preserving exact
/// `rank0 -> rank1 -> mtp` error precedence) and spawns one scoped background
/// thread to parse and SHA-256 validate `rank1` then `mtp` with `max_workers`
/// while `body` loads `rank0`.
///
/// The background thread is always cancelled and joined before returning.
#[cfg(test)]
fn run_with_prevalidated_packages<T, F>(
    rank1_package: &Path,
    mtp_package: Option<&Path>,
    max_workers: usize,
    body: F,
) -> Result<T, Box<dyn Error>>
where
    F: FnOnce(&mut Prevalidator<'_, '_>) -> Result<T, Box<dyn Error>>,
{
    run_with_prevalidated_packages_opt(Some(rank1_package), mtp_package, max_workers, body)
}

fn run_with_prevalidated_packages_opt<T, F>(
    rank1_package: Option<&Path>,
    mtp_package: Option<&Path>,
    max_workers: usize,
    body: F,
) -> Result<T, Box<dyn Error>>
where
    F: FnOnce(&mut Prevalidator<'_, '_>) -> Result<T, Box<dyn Error>>,
{
    let (mapped1, rank1_open_err) = match rank1_package {
        Some(path) => match MappedFile::open(path) {
            Ok(mapped) => (Some(mapped), None),
            Err(error) => (None, Some(error)),
        },
        None => (None, None),
    };
    let (mapped_mtp, mtp_open_err) = match mtp_package {
        Some(path) => match MappedFile::open(path) {
            Ok(mapped) => (Some(mapped), None),
            Err(error) => (None, Some(error)),
        },
        None => (None, None),
    };

    std::thread::scope(|scope| {
        let rank1_bytes = mapped1.as_ref().map(MappedFile::bytes);
        let mtp_bytes = mapped_mtp.as_ref().map(MappedFile::bytes);
        let (rank1_tx, rank1_rx) = if rank1_bytes.is_some() {
            let (tx, rx) = mpsc::channel();
            (Some(tx), Some(rx))
        } else {
            (None, None)
        };
        let (mtp_tx, mtp_rx) = if mtp_bytes.is_some() {
            let (tx, rx) = mpsc::channel();
            (Some(tx), Some(rx))
        } else {
            (None, None)
        };
        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_bg = Arc::clone(&cancel);
        let handle = if rank1_bytes.is_some() || mtp_bytes.is_some() {
            Some(scope.spawn(move || {
                if let (Some(bytes), Some(tx)) = (rank1_bytes, rank1_tx) {
                    if cancel_bg.load(Ordering::Acquire) {
                        return;
                    }
                    let validated = match ExecutionPackage::parse(bytes) {
                        Ok(pkg) => {
                            let Some(res) =
                                pkg.validate_with_max_workers_cancellable(max_workers, &cancel_bg)
                            else {
                                return;
                            };
                            res
                        }
                        Err(err) => Err(err),
                    };
                    let _ = tx.send(validated);
                }
                if let (Some(bytes), Some(tx)) = (mtp_bytes, mtp_tx) {
                    if cancel_bg.load(Ordering::Acquire) {
                        return;
                    }
                    let validated = match ExecutionPackage::parse(bytes) {
                        Ok(pkg) => {
                            let Some(res) =
                                pkg.validate_with_max_workers_cancellable(max_workers, &cancel_bg)
                            else {
                                return;
                            };
                            res
                        }
                        Err(err) => Err(err),
                    };
                    let _ = tx.send(validated);
                }
            }))
        } else {
            None
        };
        let mut prevalidator = Prevalidator {
            rank1_open_err,
            rank1_rx,
            mtp_open_err,
            mtp_rx,
            cancel,
            handle,
        };
        let result = body(&mut prevalidator);
        prevalidator.cancel.store(true, Ordering::Release);
        if let Some(handle) = prevalidator.handle.take() {
            handle
                .join()
                .expect("package pre-validation worker panicked");
        }
        result
    })
}

/// Builds the MTP drafter's [`ExecutorOptions`] from [`EngineConfig`], propagating
/// `qwen_hc_cuda*`, `max_step_tokens` (sized to `config.prefill_chunk` up to 4096 for
/// Wave Q9 device-side prefill absorb), and the shared cuBLASLt seed table.
///
/// Only the batched drafter path (`batched_drafter == true`, i.e. `sm80-serve`
/// with `--max-batch >= 2`) enables `mtp_single_graph`; non-batched callers
/// (`sm80-generate`, `NativeEngine`) use `MtpDrafter::draft_with_hook` and must
/// not allocate ~321 MiB of unused `MtpSingleGraphState`.
/// When `mtp_fc_w8a16` is enabled, the drafter forces `MarlinDenseTiles::Wide`
/// (affecting only the MTP drafter, never Rank 0/1) so large prefill absorb
/// chunks dispatch wide tiles instead of hundreds of 16-row launches.
fn mtp_drafter_options(
    config: &EngineConfig,
    draft_vocab: Option<Arc<DraftVocab>>,
    shared_cublaslt_tuning: Option<CublasLtTuning>,
    batched_drafter: bool,
) -> ExecutorOptions {
    let max_step_tokens = config
        .options
        .max_step_tokens
        .or_else(|| (config.prefill_chunk > MAX_STEP_TOKENS).then_some(config.prefill_chunk));
    let marlin_dense_tiles = if config.options.mtp_fc_w8a16 {
        MarlinDenseTiles::Wide
    } else {
        config.options.marlin_dense_tiles
    };
    ExecutorOptions {
        mtp_head: true,
        external_lm_head: true,
        int4_projections: Vec::new(),
        int4_projections_replace: false,
        draft_vocab,
        max_step_tokens,
        marlin_dense_tiles,
        cublaslt_tuning: if shared_cublaslt_tuning.is_some() {
            None
        } else {
            config.options.cublaslt_tuning.clone()
        },
        cublaslt_seed_tuning: shared_cublaslt_tuning,
        save_cublaslt_tuning: None,
        fast_ple_stage: false,
        fast_gpu_embed_ple_upload: false,
        gdn_delta_replay: false,
        gdn_delta_replay_v2: false,
        gdn_batch_fused_norm: false,
        gdn_linear_conv_window_commit: false,
        fast_presence_topk20: false,
        fast_batch_topk: false,
        pp_peer_double_buffer: false,
        pp_prefill_async_dma: config.pp_prefill_async_dma || config.options.pp_prefill_async_dma,
        pp_prefill_lossless_pack: false,
        prefill_dequant_cache_mib: 0,
        prefill_w8a8_int8_tc: false,
        qwen_hc_cuda: config.options.qwen_hc_cuda,
        qwen_hc_cuda_kernels: config.options.qwen_hc_cuda_kernels.clone(),
        qwen_hc_cuda_max_m: config.options.qwen_hc_cuda_max_m,
        qwen_hc_up_repacked: config.options.qwen_hc_up_repacked,
        qwen_hc_cuda_v5: config.options.qwen_hc_cuda_v5,
        qwen_hc_down_n24_sk5: config.options.qwen_hc_down_n24_sk5,
        qwen_hc_down_epilogue_cuda: config.options.qwen_hc_down_epilogue_cuda,
        qwen_moe_silu_reduce_v2: config.options.qwen_moe_silu_reduce_v2,
        ple_decode_cuda: config.options.ple_decode_cuda,
        qwen_hc_combine_160: config.options.qwen_hc_combine_160,
        qwen_hc_gated_mix_cuda: config.options.qwen_hc_gated_mix_cuda,
        qwen_fused_mlp_tc: config.options.qwen_fused_mlp_tc,
        qwen_fused_shared_down: config.options.qwen_fused_shared_down,
        qwen_fused_shared_down_n16: config.options.qwen_fused_shared_down_n16,
        qwen_small_bf16_tc: config.options.qwen_small_bf16_tc,
        qwen_in_proj_ba_main_tc: config.options.qwen_in_proj_ba_main_tc,
        small_gemm_prepack_b: config.options.small_gemm_prepack_b,
        small_gemm_cuda_kernels: config.options.small_gemm_cuda_kernels.clone(),
        mtp_fc_w8a16: config.options.mtp_fc_w8a16,
        mtp_fc_overlap: config.options.mtp_fc_overlap,
        mtp_single_graph: batched_drafter && config.options.mtp_single_graph,
        mtp_batch_fast: batched_drafter && config.options.mtp_batch_fast,
        mtp_reuse_qsa_selection: batched_drafter && config.options.mtp_reuse_qsa_selection,
        mtp_prefill_cache_only: config.options.mtp_prefill_cache_only,
        mtp_tree: if batched_drafter {
            config.options.mtp_tree
        } else {
            MtpTreeConfig::default()
        },
        mtp_tree_implicit_short_selection: batched_drafter
            && config.options.mtp_tree_implicit_short_selection,
        ..config.options.clone()
    }
}

/// A fully loaded two-rank engine plus its optional MTP drafter.
pub struct LoadedEngine<'ctx> {
    pub generator: TwoRankGenerator<'ctx, 'ctx>,
    pub drafter: Option<MtpDrafter<'ctx>>,
    pub draft_vocab: Option<Arc<DraftVocab>>,
    pub draft_head_additional_device_bytes: usize,
    pub payload_mode: PpPayloadMode,
    pub peer_access: Option<PeerAccess>,
}

fn draft_head_additional_device_bytes(
    config: &EngineConfig,
    draft_vocab: Option<&DraftVocab>,
) -> usize {
    if config.mtp == 0 {
        return 0;
    }
    if config.options.draft_head == DraftHead::Bf16 && config.options.replaces_target_head() {
        return VOCAB_SIZE * HIDDEN_SIZE * 2;
    }
    config.options.draft_head.device_bytes(draft_vocab)
}

/// The worker drops the borrowed engine before destroying these contexts, including on unwind.
#[derive(Default)]
pub struct EngineContexts {
    rank0: Option<Context>,
    rank1: Option<Context>,
}

struct EmptyRank0<'ctx>(&'ctx mut Option<Context>);

// SAFETY: constructed only for an empty, exclusively borrowed slot. Its newly created context
// is inaccessible to the owner until the scoped loader joins.
unsafe impl Send for EmptyRank0<'_> {}

impl<'ctx> EmptyRank0<'ctx> {
    fn new(slot: &'ctx mut Option<Context>) -> Self {
        assert!(slot.is_none());
        Self(slot)
    }

    fn init(self, context: Context) -> &'ctx Context {
        self.0.insert(context)
    }
}

struct StartupRank0<'ctx> {
    context: &'ctx Context,
    rank: Layer0Executor<'ctx>,
}

// SAFETY: only the private startup loader constructs this aggregate, from a fresh, unaliased
// context and its first executor. No CUDA resource escapes that loader, and all its streams
// and host work are drained before it returns. The scope joins before the caller can use the
// context slot. Layer0Executor::drop also binds the context on error and unwind.
unsafe impl Send for StartupRank0<'_> {}

fn load_rank_pair<'ctx, T>(
    contexts: &'ctx mut EngineContexts,
    config: &EngineConfig,
    create_context: fn(i32) -> crate::cuda::Result<Context>,
    load0: impl FnOnce(&'ctx Context) -> Result<Layer0Executor<'ctx>, Box<dyn Error + Send + Sync>>
    + Send,
    load1: impl FnOnce(&'ctx Context, Option<CublasLtTuning>, usize) -> Result<T, Box<dyn Error>>,
) -> Result<(Layer0Executor<'ctx>, T), Box<dyn Error>> {
    *contexts = EngineContexts::default();
    let load_device1 = |seed, used| {
        let ctx = contexts.rank1.insert(create_context(config.device1)?);
        require_sm80(ctx)?;
        load1(ctx, seed, used)
    };
    let cubins = crate::executor::StartupCubins::default();
    cubins.during(|| {
        if !config.parallel_rank_load
            || config.device0 == config.device1
            || config.options.cublaslt_autotune_startup
        {
            let ctx = contexts.rank0.insert(create_context(config.device0)?);
            require_sm80(ctx)?;
            let rank = load0(ctx).map_err(|error| -> Box<dyn Error> { error })?;
            let seed = rank
                .export_cublaslt_tuning()
                .filter(|table| !table.entries.is_empty());
            let used = if config.device0 == config.device1 {
                rank.prefill_dequant_cache_bytes()
            } else {
                0
            };
            return Ok((rank, load_device1(seed, used)?));
        }
        let slot = EmptyRank0::new(&mut contexts.rank0);
        std::thread::scope(|scope| {
            let worker = scope.spawn(|| {
                cubins.during(
                    || -> Result<StartupRank0<'ctx>, Box<dyn Error + Send + Sync>> {
                        let ctx = slot.init(create_context(config.device0)?);
                        require_sm80(ctx)?;
                        assert!(ctx.exclusively_owned());
                        let rank = load0(ctx)?;
                        rank.drain_for_startup_transfer()?;
                        Ok(StartupRank0 { context: ctx, rank })
                    },
                )
            });
            // Always receive the rank and bind its context before propagating a peer failure.
            let other =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| load_device1(None, 0)));
            let ready = worker
                .join()
                .map_err(|_| "rank-0 startup worker panicked")?
                .map_err(|error| -> Box<dyn Error> { error })?;
            ready.context.make_current()?;
            let other = other.unwrap_or_else(|panic| std::panic::resume_unwind(panic))?;
            Ok((ready.rank, other))
        })
    })
}

/// Loads both ranks, the drafter and the PP payload path for non-batched
/// callers (`sm80-generate`, `sm80-serve --max-batch 1`). Never enables
/// `mtp_single_graph` (which only `BatchedMtpDrafter` uses), avoiding ~321 MiB
/// of unused `MtpSingleGraphState` allocation.
pub fn load_engine<'ctx>(
    contexts: &'ctx mut EngineContexts,
    config: &EngineConfig,
    record_margins: bool,
) -> Result<LoadedEngine<'ctx>, Box<dyn Error>> {
    load_engine_with(contexts, config, record_margins, false)
}

/// Loads both ranks, the drafter and the PP payload path for batched serving
/// (`sm80-serve --max-batch >= 2` -> `native_batched_engine` / `BatchedMtpDrafter`),
/// allowing `--mtp-single-graph` when requested in `config`.
pub fn load_engine_batched<'ctx>(
    contexts: &'ctx mut EngineContexts,
    config: &EngineConfig,
    record_margins: bool,
) -> Result<LoadedEngine<'ctx>, Box<dyn Error>> {
    load_engine_with(contexts, config, record_margins, true)
}

fn load_engine_with<'ctx>(
    contexts: &'ctx mut EngineContexts,
    config: &EngineConfig,
    record_margins: bool,
    batched_drafter: bool,
) -> Result<LoadedEngine<'ctx>, Box<dyn Error>> {
    let (rank0_package, rank1_package, kernels) =
        config.require_packages().map_err(Box::<dyn Error>::from)?;
    let draft_vocab = match &config.draft_vocab_file {
        Some(path) => {
            let vocab = load_draft_vocab(path, config.draft_vocab_size)?;
            eprintln!(
                "draft vocabulary: {} ids from {}, {} filled to {} rows ({} device bytes)",
                vocab.file_len(),
                path.display(),
                vocab.len() - vocab.file_len(),
                vocab.len(),
                config.options.draft_head.device_bytes(Some(&vocab))
            );
            Some(Arc::new(vocab))
        }
        None => None,
    };
    let draft_head_additional_device_bytes =
        draft_head_additional_device_bytes(config, draft_vocab.as_deref());

    let ordered_io = config.options.fast_startup_ordered_io;
    let overlapped_startup = config.fast_startup_parallel || ordered_io;
    let parallel_ranks = config.parallel_rank_load
        && config.device0 != config.device1
        && !config.options.cublaslt_autotune_startup;
    let cpus = std::thread::available_parallelism().map_or(4, usize::from);
    let rank_hash_workers = (overlapped_startup && parallel_ranks)
        .then_some(cpus.div_euclid(2).max(if ordered_io { 1 } else { 2 }));
    let rank_budget = rank_hash_workers.unwrap_or(cpus);
    let deferred_workers = if ordered_io {
        (rank_budget / 4).clamp(1, 4)
    } else {
        4
    };
    let rank0_workers = if ordered_io {
        let available = rank_budget.saturating_sub(deferred_workers).max(1);
        Some(
            config
                .options
                .startup_hash_workers
                .unwrap_or(available)
                .min(available),
        )
    } else {
        rank_hash_workers.or(config.options.startup_hash_workers)
    };
    let host_cache = Arc::new(Mutex::new(VerifiedHostCache::new()));
    let (rank0_layers, rank1_layers) = pp_layer_ranges(config.pp_split)?;
    let options0 = ExecutorOptions {
        pipeline_payload: true,
        layers: Some(rank0_layers),
        save_cublaslt_tuning: None,
        fast_ple_stage: config.fast_ple_stage || config.options.fast_ple_stage,
        pp_peer_double_buffer: config.pp_peer_double_buffer || config.options.pp_peer_double_buffer,
        pp_prefill_async_dma: false,
        pp_prefill_lossless_pack: config.pp_prefill_lossless_pack
            || config.options.pp_prefill_lossless_pack,
        fast_batch_topk: false,
        mtp_fc_w8a16: false,
        mtp_fc_overlap: false,
        mtp_single_graph: false,
        mtp_batch_fast: false,
        mtp_reuse_qsa_selection: false,
        mtp_prefill_cache_only: false,
        mtp_tree: if batched_drafter {
            config.options.mtp_tree
        } else {
            MtpTreeConfig::default()
        },
        mtp_tree_implicit_short_selection: batched_drafter
            && config.options.mtp_tree_implicit_short_selection,
        fast_startup_single_pass: overlapped_startup || config.options.fast_startup_single_pass,
        startup_hash_workers: rank0_workers,
        ..config.options.clone()
    };
    let prevalidate_rank1 = (!overlapped_startup).then_some(rank1_package);
    let (rank0, (rank1, drafter, shared_cublaslt_tuning)) = run_with_prevalidated_packages_opt(
        prevalidate_rank1,
        config.mtp_package.as_deref().filter(|_| !ordered_io),
        PREVALIDATE_MAX_WORKERS,
        |prevalidator| {
            let (eager_mapped0, eager_options0) = if overlapped_startup {
                (None, None)
            } else {
                let mapped0 = MappedFile::open(rank0_package)?;
                // Keep the mapping with its uploader, so its file-backed pages can be
                // reclaimed as soon as rank 0 finishes (also on the serial path).
                let mut guard = host_cache
                    .lock()
                    .expect("verified host cache mutex poisoned");
                let (options0, _) = crate::executor::open_host_tensors_cached(
                    mapped0.bytes(),
                    &options0,
                    &mut guard,
                )?;
                (Some(mapped0), Some(options0))
            };
            let host_cache_rank0 = Arc::clone(&host_cache);
            let options0_fallback = options0.clone();
            load_rank_pair(
                contexts,
                config,
                Context::new,
                move |context0| {
                    let rank0 = if overlapped_startup {
                        let mapped0 = MappedFile::open(rank0_package)?;
                        let pkg0 = ExecutionPackage::parse(mapped0.bytes())?;
                        let (options0, deferred_ple, _) =
                            open_host_tensors_deferred_ple_shared_cache(
                                pkg0.manifest(),
                                &options0_fallback,
                                Some(host_cache_rank0),
                            )?;
                        if let Some(deferred) = deferred_ple {
                            let (load_res, ple_res) = std::thread::scope(|scope| {
                                let ple_handle =
                                    scope.spawn(move || deferred.verify(deferred_workers));
                                let load_res = Layer0Executor::load_with_options(
                                    context0, pkg0, kernels, &options0,
                                );
                                let ple_res = ple_handle.join().unwrap_or_else(|_| {
                                    Err(crate::host_tensors::HostTensorError::Package(
                                        PackageError::HashMismatch(
                                            "PLE shard verification worker panicked".to_owned(),
                                        ),
                                    ))
                                });
                                (load_res, ple_res)
                            });
                            let (rank0, _) = load_res?;
                            if let Err(err) = ple_res {
                                drop(rank0);
                                return Err(ExecutorError::Ple(err.to_string()).into());
                            }
                            rank0
                        } else {
                            let (rank0, _) = Layer0Executor::load_with_options(
                                context0, pkg0, kernels, &options0,
                            )?;
                            rank0
                        }
                    } else {
                        let mapped0 = eager_mapped0.expect("eager rank0 mapping");
                        let options0 = eager_options0.expect("eager rank0 options");
                        let (rank0, _) = Layer0Executor::load_with_options(
                            context0,
                            ExecutionPackage::parse(mapped0.bytes())?,
                            kernels,
                            &options0,
                        )?;
                        rank0
                    };
                    if !rank0.has_embedding() {
                        return Err("rank-0 package has no embed_tokens.weight".into());
                    }
                    eprintln!(
                        "loaded rank 0 (layers {}-{}) on device {}",
                        rank0_layers.0, rank0_layers.1, config.device0
                    );
                    Ok(rank0)
                },
                |context1, mut shared_cublaslt_tuning, cache_used| {
                    let defer_lm_head_drop =
                        config.mtp > 0 && config.options.replaces_target_head();
                    let options1 = ExecutorOptions {
                        final_head: true,
                        head_multi: config.mtp > 0,
                        head_margins: record_margins,
                        head_topk_check: config.check_topk,
                        layers: Some(rank1_layers),
                        cublaslt_tuning: if shared_cublaslt_tuning.is_some() {
                            None
                        } else {
                            config.options.cublaslt_tuning.clone()
                        },
                        cublaslt_seed_tuning: shared_cublaslt_tuning
                            .clone()
                            .or_else(|| config.options.cublaslt_seed_tuning.clone()),
                        save_cublaslt_tuning: None,
                        fast_ple_stage: false,
                        fast_gpu_embed_ple_upload: false,
                        pp_peer_double_buffer: false,
                        pp_prefill_async_dma: config.pp_prefill_async_dma
                            || config.options.pp_prefill_async_dma,
                        pp_prefill_lossless_pack: config.pp_prefill_lossless_pack
                            || config.options.pp_prefill_lossless_pack,
                        mtp_fc_w8a16: false,
                        mtp_fc_overlap: false,
                        mtp_single_graph: false,
                        mtp_batch_fast: false,
                        mtp_reuse_qsa_selection: false,
                        mtp_prefill_cache_only: false,
                        mtp_tree: if batched_drafter {
                            config.options.mtp_tree
                        } else {
                            MtpTreeConfig::default()
                        },
                        defer_replaced_lm_head_drop: defer_lm_head_drop,
                        fast_startup_single_pass: overlapped_startup
                            || config.options.fast_startup_single_pass,
                        startup_hash_workers: rank_hash_workers
                            .or(config.options.startup_hash_workers),
                        ..config.options.clone()
                    };
                    let mut rank1 = if overlapped_startup {
                        let mapped1 = MappedFile::open(rank1_package)?;
                        let pkg1 = ExecutionPackage::parse(mapped1.bytes())?;
                        let (options1, _) = open_host_tensors_from_manifest_shared_cache(
                            pkg1.manifest(),
                            &options1,
                            &host_cache,
                        )?;
                        let (rank1, _) = Layer0Executor::load_with_shared_scratch(
                            context1, pkg1, kernels, &options1, None, None, cache_used,
                        )?;
                        rank1
                    } else {
                        let validated_rank1 = prevalidator.take_rank1()?;
                        let (options1, _) = {
                            let mut guard = host_cache
                                .lock()
                                .expect("verified host cache mutex poisoned");
                            open_host_tensors_from_manifest_cached(
                                validated_rank1.manifest(),
                                &options1,
                                &mut guard,
                            )?
                        };
                        let (rank1, _) = Layer0Executor::load_validated_with_shared_scratch(
                            context1,
                            validated_rank1,
                            kernels,
                            &options1,
                            None,
                            None,
                            cache_used,
                        )?;
                        rank1
                    };
                    eprintln!(
                        "loaded rank 1 (layers {}-{}) on device {}",
                        rank1_layers.0, rank1_layers.1, config.device1
                    );
                    if let Some(table) = rank1.export_cublaslt_tuning()
                        && !table.entries.is_empty()
                    {
                        shared_cublaslt_tuning
                            .get_or_insert_with(CublasLtTuning::default)
                            .merge(table);
                    }
                    let shared_lm_head =
                        if config.mtp > 0 && config.options.draft_head != DraftHead::W8a16 {
                            Some(
                                rank1
                                    .shared_lm_head()
                                    .ok_or("rank 1 has no lm_head to share with the drafter")?,
                            )
                        } else {
                            None
                        };
                    // When `--int8-projections ...,lm_head --int8-projections-replace` or
                    // `--int4-projections ...,lm_head --int4-projections-replace` is active with
                    // MTP, extract the drafter's head while rank 1's BF16 `lm_head.weight` is still
                    // resident, then drop rank 1's BF16 copy before the drafter allocates (or after
                    // `install_w4_lm_head` for `DraftHead::W4a16`).
                    let pre_quantized_lm_head =
                        if defer_lm_head_drop && config.options.draft_head == DraftHead::W8a16 {
                            let head = match &draft_vocab {
                                Some(vocab) => rank1.quantized_lm_head_pruned(vocab)?,
                                None => rank1.quantized_lm_head()?,
                            };
                            Some(head)
                        } else {
                            None
                        };
                    if defer_lm_head_drop && config.options.draft_head != DraftHead::W4a16 {
                        rank1.drop_replaced_bf16_lm_head();
                    }
                    let validated_mtp = prevalidator.take_mtp()?;
                    let mapped_mtp = config
                        .mtp_package
                        .as_deref()
                        .filter(|_| ordered_io)
                        .map(MappedFile::open)
                        .transpose()?;
                    let raw_mtp = mapped_mtp
                        .as_ref()
                        .map(|mapped| ExecutionPackage::parse(mapped.bytes()))
                        .transpose()?;
                    let mtp_manifest = raw_mtp
                        .as_ref()
                        .map(ExecutionPackage::manifest)
                        .or_else(|| validated_mtp.as_ref().map(|package| package.manifest()));
                    let drafter = match mtp_manifest {
                        Some(manifest) => {
                            let mut options = mtp_drafter_options(
                                config,
                                draft_vocab.clone(),
                                shared_cublaslt_tuning.clone(),
                                batched_drafter,
                            );
                            if ordered_io {
                                options.startup_hash_workers =
                                    rank_hash_workers.or(options.startup_hash_workers);
                            }
                            let (options, _) = if overlapped_startup {
                                open_host_tensors_from_manifest_shared_cache(
                                    manifest,
                                    &options,
                                    &host_cache,
                                )?
                            } else {
                                let mut guard = host_cache
                                    .lock()
                                    .expect("verified host cache mutex poisoned");
                                open_host_tensors_from_manifest_cached(
                                    manifest, &options, &mut guard,
                                )?
                            };
                            let host = options.host_tensors.clone().ok_or(
                                "the MTP package needs its host tensors (--checkpoint-dir)",
                            )?;
                            let shared_qsa_step = if options.qwen_slim_scratch {
                                rank1.shared_qsa_step_scratch().filter(|shared| {
                                    options
                                        .effective_max_step_tokens()
                                        .is_ok_and(|flat| shared.max_flat_rows() == flat)
                                        && shared.max_context()
                                            == options.max_context.unwrap_or(DEFAULT_MAX_CONTEXT)
                                })
                            } else {
                                None
                            };
                            let shared_qsa_bytes = shared_qsa_step.as_ref().map(|s| s.byte_len());
                            let shared_marlin_dequant = if options.marlin_dense_dequant_cublas
                                || options.prefill_w8a8_int8_tc
                            {
                                rank1.shared_marlin_dense_dequant_scratch()
                            } else {
                                None
                            };
                            let already_cached = cache_used + rank1.prefill_dequant_cache_bytes();
                            let (mut executor, _) = if let Some(package) = raw_mtp {
                                Layer0Executor::load_with_shared_scratch(
                                    context1,
                                    package,
                                    kernels,
                                    &options,
                                    shared_qsa_step,
                                    shared_marlin_dequant,
                                    already_cached,
                                )?
                            } else {
                                Layer0Executor::load_validated_with_shared_scratch(
                                    context1,
                                    validated_mtp.expect("validated MTP package"),
                                    kernels,
                                    &options,
                                    shared_qsa_step,
                                    shared_marlin_dequant,
                                    already_cached,
                                )?
                            };
                            if let Some(table) = executor.export_cublaslt_tuning()
                                && !table.entries.is_empty()
                            {
                                shared_cublaslt_tuning
                                    .get_or_insert_with(CublasLtTuning::default)
                                    .merge(table);
                            }
                            match config.options.draft_head {
                                DraftHead::Bf16 => executor
                                    .install_shared_lm_head(shared_lm_head.ok_or(
                                        "rank 1 has no lm_head to share with the drafter",
                                    )?)?,
                                DraftHead::W4a16 => {
                                    executor.install_w4_lm_head(
                                        shared_lm_head.ok_or("missing BF16 draft donor")?,
                                    )?;
                                    if defer_lm_head_drop {
                                        rank1.drop_replaced_bf16_lm_head();
                                    }
                                }
                                DraftHead::W8a16 => {
                                    let head = match pre_quantized_lm_head {
                                        Some(head) => head,
                                        None => match &draft_vocab {
                                            Some(vocab) => rank1.quantized_lm_head_pruned(vocab)?,
                                            None => rank1.quantized_lm_head()?,
                                        },
                                    };
                                    executor.install_quantized_lm_head(head)?;
                                }
                            }
                            eprintln!(
                                "loaded MTP drafter on device {} with {} lm_head{}{}",
                                config.device1,
                                config.options.draft_head.as_str(),
                                draft_vocab.as_ref().map_or_else(String::new, |vocab| {
                                    format!(
                                        " pruned to {} ids ({} rows)",
                                        vocab.file_len(),
                                        vocab.len()
                                    )
                                }),
                                shared_qsa_bytes.map_or_else(String::new, |bytes| {
                                    format!(
                                        " (shared rank-1 QSA step scratch: {:.3} GiB saved)",
                                        bytes as f64 / (1u64 << 30) as f64
                                    )
                                })
                            );
                            let mut drafter = MtpDrafter::new(executor, host)?;
                            if let Some(adaptive) = config.adaptive_mtp_config() {
                                drafter.set_adaptive_mtp(Some(adaptive))?;
                                eprintln!(
                                    "adaptive MTP: on (threshold {:.3}, min drafts {}, min batch {}, max drafts {})",
                                    adaptive.threshold,
                                    adaptive.min_drafts,
                                    adaptive.min_batch,
                                    config.max_mtp_drafts()
                                );
                            }
                            Some(drafter)
                        }
                        None => None,
                    };
                    Ok((rank1, drafter, shared_cublaslt_tuning))
                },
            )
        },
    )?;
    if let Some(save_path) = config.options.save_cublaslt_tuning.as_deref() {
        let mut merged = rank0.export_cublaslt_tuning().unwrap_or_default();
        if let Some(peers) = shared_cublaslt_tuning {
            merged.merge(peers);
        }
        merged.write_atomic(save_path)?;
        eprintln!(
            "cublaslt tuning saved to {} ({} entries)",
            save_path.display(),
            merged.entries.len()
        );
    }
    let mut generator = TwoRankGenerator::new(rank0, rank1)?;
    generator.set_phase_timing(config.phase_timing);
    // PP payload path (docs/perf-step.md): probe + enable peer access once,
    // after every executor has allocated (peer mappings tax later allocs).
    let probe = match generator.peer_access() {
        Ok(access) => Some(access),
        Err(error) => {
            if config.pp_peer == PpPeerRequest::On {
                return Err(error.into());
            }
            eprintln!("pp peer access probe failed: {error} (pinned-host fallback)");
            None
        }
    };
    let (payload_mode, fallback) = generator.configure_payload(config.pp_peer, probe)?;
    if let Some(access) = &probe {
        eprintln!(
            "pp peer access: device{}->device{}={} device{}->device{}={}",
            config.device0,
            config.device1,
            access.rank0_to_rank1,
            config.device1,
            config.device0,
            access.rank1_to_rank0,
        );
    }
    eprintln!(
        "pp payload: {} (--pp-peer {}){}",
        payload_mode.as_str(),
        config.pp_peer.as_str(),
        fallback.map_or_else(String::new, |reason| format!(" (fallback: {reason})")),
    );
    Ok(LoadedEngine {
        generator,
        drafter,
        draft_vocab,
        draft_head_additional_device_bytes,
        payload_mode,
        peer_access: probe,
    })
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GenerateOutcome {
    /// Ran to EOS (`stop`) or the token cap (`length`).
    Finished { stop: bool },
    /// The emit callback refused a token (client went away).
    Aborted,
}

/// One greedy generation at a time. `emit` receives each committed
/// batch of generated ids (one prefill/decode step, or one MTP verify
/// round including a terminating EOS) and returns false to abort;
/// aborting is only observed between committed chunks/rounds, so engine
/// state stays releasable and the next request starts from a reset.
/// Batching lets the caller detokenize once per round, not per token.
///
/// Not `Send`: the native executor owns `Rc`/`RefCell` CUDA bookkeeping.
/// Engines are constructed on, and only ever used by, the worker thread
/// (`http::spawn_worker` takes a factory it runs there).
pub trait Engine {
    /// Cheap pre-flight (context length) run before the worker reports
    /// the request started, so a rejection is an HTTP error rather than
    /// a mid-stream failure. `generate` re-checks.
    fn validate(&self, _prompt_tokens: usize, _max_tokens: usize) -> Result<(), ApiError> {
        Ok(())
    }

    fn generate(
        &mut self,
        prompt_ids: &[i64],
        max_tokens: usize,
        eos_ids: &[i64],
        emit: &mut dyn FnMut(&[i32]) -> bool,
    ) -> Result<GenerateOutcome, ApiError>;

    /// Like [`Self::generate`], also consulting `should_abort` at safe
    /// inter-chunk prefill boundaries so a disconnected client stops occupying
    /// the serial worker through a long prompt prefill.
    fn generate_with_cancel(
        &mut self,
        prompt_ids: &[i64],
        max_tokens: usize,
        eos_ids: &[i64],
        emit: &mut dyn FnMut(&[i32]) -> bool,
        should_abort: &mut dyn FnMut() -> bool,
    ) -> Result<GenerateOutcome, ApiError> {
        if should_abort() {
            return Ok(GenerateOutcome::Aborted);
        }
        self.generate(prompt_ids, max_tokens, eos_ids, emit)
    }
}

/// The native two-rank engine behind [`Engine`]: the `sm80-generate`
/// prefill/decode/MTP loop without its report bookkeeping, reset before
/// every request after the first.
pub struct NativeEngine<'ctx> {
    generator: TwoRankGenerator<'ctx, 'ctx>,
    drafter: Option<MtpDrafter<'ctx>>,
    mtp: usize,
    prefill_chunk: usize,
    pp_overlap_prefill: bool,
    max_context: usize,
    dirty: bool,
}

/// Executes non-overlapped serial prompt chunks, checking `should_abort`
/// before each chunk and before drafter absorb/drafting so a disconnected
/// client aborts cleanly between chunks without occupying the serial worker
/// for the rest of a long prefill.
fn run_serial_prefill_chunks<Ctx, Step, RunChunk, Absorb>(
    ctx: &mut Ctx,
    chunks: &[&[i64]],
    should_abort: &mut dyn FnMut() -> bool,
    mut run_chunk: RunChunk,
    mut absorb: Absorb,
) -> Result<Option<Step>, ApiError>
where
    RunChunk: FnMut(&mut Ctx, usize, &[i64]) -> Result<Step, ApiError>,
    Absorb: FnMut(&mut Ctx, usize, &[i64], bool, &Step) -> Result<(), ApiError>,
{
    let mut last_step = None;
    for (index, chunk) in chunks.iter().enumerate() {
        if should_abort() {
            return Ok(None);
        }
        let step = run_chunk(ctx, index, chunk)?;
        let is_last = index + 1 == chunks.len();
        if should_abort() {
            return Ok(None);
        }
        absorb(ctx, index, chunk, is_last, &step)?;
        if is_last {
            last_step = Some(step);
        }
    }
    Ok(last_step)
}

impl<'ctx> NativeEngine<'ctx> {
    pub fn new(loaded: LoadedEngine<'ctx>, config: &EngineConfig) -> Self {
        Self {
            generator: loaded.generator,
            drafter: loaded.drafter,
            mtp: config.c1_effective_mtp(),
            prefill_chunk: config.prefill_chunk,
            pp_overlap_prefill: config.pp_overlap_prefill,
            max_context: config.max_context(),
            dirty: false,
        }
    }

    fn run(
        &mut self,
        prompt_ids: &[i64],
        max_tokens: usize,
        eos_ids: &[i64],
        emit: &mut dyn FnMut(&[i32]) -> bool,
        should_abort: &mut dyn FnMut() -> bool,
    ) -> Result<GenerateOutcome, ApiError> {
        let internal = |e: crate::executor::ExecutorError| ApiError::internal(e.to_string());
        self.validate(prompt_ids.len(), max_tokens)?;
        if should_abort() {
            return Ok(GenerateOutcome::Aborted);
        }
        if self.dirty {
            self.generator.reset().map_err(internal)?;
            if let Some(drafter) = self.drafter.as_mut() {
                drafter.reset().map_err(internal)?;
            }
            self.dirty = false;
        }
        self.dirty = true;

        let mut generated = 0usize;
        let mut drafts: Vec<i32> = Vec::new();
        let chunks: Vec<&[i64]> = prompt_ids.chunks(self.prefill_chunk).collect();
        let (mut last_token, mut stopped) = if self.pp_overlap_prefill {
            let Some(prefill) = self
                .generator
                .run_prefill_overlap_release_multi_cancellable(
                    prompt_ids,
                    self.prefill_chunk,
                    self.drafter.as_mut(),
                    self.mtp,
                    max_tokens > 1,
                    should_abort,
                )
                .map_err(internal)?
            else {
                return Ok(GenerateOutcome::Aborted);
            };
            drafts = prefill.drafts;
            let token = prefill
                .chunks
                .last()
                .ok_or_else(|| ApiError::internal("overlapped prefill returned no chunks"))?
                .step
                .next_token;
            generated += 1;
            if !emit(&[token]) {
                return Ok(GenerateOutcome::Aborted);
            }
            (token, eos_ids.contains(&i64::from(token)))
        } else {
            let drafter = &mut self.drafter;
            let mtp = self.mtp;
            let Some(step) = run_serial_prefill_chunks(
                &mut self.generator,
                &chunks,
                should_abort,
                |generator, _index, chunk| {
                    generator.run_prompt_chunk(chunk.to_vec()).map_err(internal)
                },
                |generator, index, chunk, is_last, step| {
                    if let Some(drafter) = drafter.as_mut() {
                        let mut next_ids: Vec<i64> = chunk[1..].to_vec();
                        next_ids.push(if is_last {
                            i64::from(step.next_token)
                        } else {
                            chunks[index + 1][0]
                        });
                        if is_last && max_tokens > 1 {
                            let first = step.next_token;
                            let round = drafter
                                .draft_after_prompt_with_hook(
                                    &next_ids,
                                    &step.multi_bf16,
                                    mtp,
                                    &mut |drafts_so_far| {
                                        generator
                                            .prefetch_rank0_verify(i64::from(first), drafts_so_far)
                                    },
                                )
                                .map_err(internal)?;
                            drafts = round.drafts;
                        } else {
                            drafter
                                .absorb(&next_ids, &step.multi_bf16)
                                .map_err(internal)?;
                        }
                    }
                    Ok(())
                },
            )?
            else {
                return Ok(GenerateOutcome::Aborted);
            };
            let token = step.next_token;
            generated += 1;
            if !emit(&[token]) {
                return Ok(GenerateOutcome::Aborted);
            }
            (token, eos_ids.contains(&i64::from(token)))
        };

        if let Some(drafter) = self.drafter.as_mut() {
            while generated < max_tokens && !stopped {
                let current = i64::from(last_token);
                let (accepted, step) = self
                    .generator
                    .verify_round(current, &drafts, Vec::new())
                    .map_err(internal)?;
                let remaining = max_tokens - generated;
                // One emit per verify round, truncated at the cap and at
                // (and including) the first EOS, as the per-token loop did.
                let mut batch: Vec<i32> = Vec::new();
                for token in accepted.emitted.iter().take(remaining) {
                    batch.push(*token);
                    last_token = *token;
                    generated += 1;
                    if eos_ids.contains(&i64::from(last_token)) {
                        stopped = true;
                        break;
                    }
                }
                if !batch.is_empty() && !emit(&batch) {
                    return Ok(GenerateOutcome::Aborted);
                }
                if !stopped && generated < max_tokens {
                    self.generator
                        .prefetch_rank0_verify(i64::from(accepted.bonus), &[]);
                    let generator = &self.generator;
                    let bonus = accepted.bonus;
                    let round = draft_next_round_with_hook(
                        drafter,
                        &accepted,
                        &drafts,
                        &step.multi_bf16,
                        self.mtp,
                        &mut |drafts_so_far| {
                            generator.prefetch_rank0_verify(i64::from(bonus), drafts_so_far)
                        },
                    )
                    .map_err(internal)?;
                    drafts = round.drafts;
                }
            }
            return Ok(GenerateOutcome::Finished { stop: stopped });
        }

        while generated < max_tokens && !stopped {
            let step = self
                .generator
                .run_chunk(vec![i64::from(last_token)], Vec::new())
                .map_err(internal)?;
            last_token = step.next_token;
            generated += 1;
            if !emit(&[last_token]) {
                return Ok(GenerateOutcome::Aborted);
            }
            stopped = eos_ids.contains(&i64::from(last_token));
        }
        Ok(GenerateOutcome::Finished { stop: stopped })
    }
}

/// Speculative KV positions touched past `prompt_tokens + max_tokens` by MTP.
/// A 1-token reply skips drafting and runs zero verify rounds (`reserve = 0`);
/// with `max_tokens >= 2` and `max_drafts = K >= 1`, the final verify round at
/// `generated <= max_tokens - 1` steps `1 + K` tokens reaching
/// `prompt_tokens + max_tokens + K - 1` total positions, and skips the next
/// draft chain when completing.
pub(crate) fn mtp_context_reserve(max_tokens: usize, max_drafts: usize) -> usize {
    if max_tokens <= 1 || max_drafts == 0 {
        0
    } else {
        max_drafts - 1
    }
}

/// Refuses a request whose prompt, cap and `reserve` (positions MTP steps
/// touch past the last emitted token) do not fit `max_context`. Checked:
/// an unchecked sum wraps in release for a huge cap. The error names the
/// limit a prompt can use: the reserved positions are not the client's,
/// and a refused prompt is then never below the limit it is told.
fn check_context(
    prompt_tokens: usize,
    max_tokens: usize,
    reserve: usize,
    max_context: usize,
) -> Result<(), ApiError> {
    let needed = prompt_tokens
        .checked_add(max_tokens)
        .and_then(|sum| sum.checked_add(reserve));
    if needed.is_none_or(|needed| needed > max_context) {
        return Err(ApiError::context_length_exceeded(
            max_context.saturating_sub(reserve),
            prompt_tokens,
        ));
    }
    Ok(())
}

impl Engine for NativeEngine<'_> {
    fn validate(&self, prompt_tokens: usize, max_tokens: usize) -> Result<(), ApiError> {
        let reserve = mtp_context_reserve(max_tokens, self.mtp);
        check_context(prompt_tokens, max_tokens, reserve, self.max_context)
    }

    fn generate(
        &mut self,
        prompt_ids: &[i64],
        max_tokens: usize,
        eos_ids: &[i64],
        emit: &mut dyn FnMut(&[i32]) -> bool,
    ) -> Result<GenerateOutcome, ApiError> {
        self.run(prompt_ids, max_tokens, eos_ids, emit, &mut || false)
    }

    fn generate_with_cancel(
        &mut self,
        prompt_ids: &[i64],
        max_tokens: usize,
        eos_ids: &[i64],
        emit: &mut dyn FnMut(&[i32]) -> bool,
        should_abort: &mut dyn FnMut() -> bool,
    ) -> Result<GenerateOutcome, ApiError> {
        self.run(prompt_ids, max_tokens, eos_ids, emit, should_abort)
    }
}

/// Deterministic engine for CPU tests and `sm80-serve --mock-engine`.
pub struct MockEngine {
    /// Reply used once the per-call queue is empty.
    pub reply: Vec<i32>,
    /// Per-call replies, consumed in order first.
    pub replies: std::collections::VecDeque<Vec<i32>>,
    pub max_context: usize,
    pub fail: bool,
    /// Emit this many tokens, then fail mid-generation (injected
    /// executor error; exercises the dead-engine path).
    pub fail_after: Option<usize>,
    /// Sleep per emitted token (exercises queueing/disconnect paths).
    pub token_delay: std::time::Duration,
    pub calls: usize,
}

// clippy::derivable_impls wants ..Default::default() where tests spell fields out.
impl Default for MockEngine {
    fn default() -> Self {
        Self {
            reply: super::tokenizer::mock_reply_ids("mock reply"),
            replies: std::collections::VecDeque::new(),
            max_context: DEFAULT_MAX_CONTEXT,
            fail: false,
            fail_after: None,
            token_delay: std::time::Duration::ZERO,
            calls: 0,
        }
    }
}

impl Engine for MockEngine {
    fn validate(&self, prompt_tokens: usize, max_tokens: usize) -> Result<(), ApiError> {
        check_context(prompt_tokens, max_tokens, 0, self.max_context)
    }

    fn generate(
        &mut self,
        prompt_ids: &[i64],
        max_tokens: usize,
        eos_ids: &[i64],
        emit: &mut dyn FnMut(&[i32]) -> bool,
    ) -> Result<GenerateOutcome, ApiError> {
        self.calls += 1;
        self.validate(prompt_ids.len(), max_tokens)?;
        if self.fail {
            return Err(ApiError::internal("mock engine failure"));
        }
        let reply = self
            .replies
            .pop_front()
            .unwrap_or_else(|| self.reply.clone());
        // Tokens this call would emit, truncated at the cap, EOS, and
        // the injected mid-step failure point; sent in batches of up to
        // four, like an MTP verify round.
        let limit = max_tokens.min(self.fail_after.unwrap_or(usize::MAX));
        let mut tokens: Vec<i32> = Vec::new();
        let mut stop = false;
        for token in reply.iter().take(limit) {
            tokens.push(*token);
            if eos_ids.contains(&i64::from(*token)) {
                stop = true;
                break;
            }
        }
        let failed = self.fail_after == Some(tokens.len()) && !stop;
        for batch in tokens.chunks(4) {
            if !self.token_delay.is_zero() {
                std::thread::sleep(self.token_delay * batch.len() as u32);
            }
            if !emit(batch) {
                return Ok(GenerateOutcome::Aborted);
            }
        }
        if failed {
            return Err(ApiError::internal("mock engine failure mid-step"));
        }
        Ok(GenerateOutcome::Finished { stop })
    }
}

/// One scheduler-visible outcome of a [`BatchedEngine::step`]: a token
/// committed for a request, or its finish (EOS `stop`, else the cap).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BatchEvent {
    Token {
        id: u64,
        token: i32,
    },
    Finished {
        id: u64,
        stop: bool,
    },
    /// The request's start group failed before its first decode round:
    /// another member was `cancelled`, or else a slot could not be forked.
    Failed {
        id: u64,
        cancelled: bool,
    },
}

/// One request handed to [`BatchedEngine::submit_request`], or one member
/// of a start group handed to [`BatchedEngine::submit_group`].
pub struct GroupMember {
    pub id: u64,
    pub prompt_ids: Vec<i64>,
    pub max_tokens: usize,
    pub sampling: Sampling,
    /// The reply starts inside its reasoning (the prompt ends with the
    /// `<think>` tag), as the HTTP layer decided for the request.
    pub thinking: bool,
}

/// The steppable multi-request engine the batched HTTP worker drives
/// (Unit GGG). Requests are submitted with caller-chosen ids, prefilled
/// one at a time between decode steps, and decoded together — one token
/// per request per step. `step` performs one unit of work (one prefill
/// chunk or one batched decode step) and appends its events. A `step`
/// error is fatal to the worker (the engine is marked dead, as with the
/// single-request path); the backend guarantees no pending executor step
/// survives it, so `cancel` can still release every slot.
pub trait BatchedEngine {
    fn validate(&self, prompt_tokens: usize, max_tokens: usize) -> Result<(), ApiError>;
    /// Requests that can still be submitted (active + prefilling counted).
    fn capacity(&self) -> usize;
    /// Returns the prompt tokens the request does not prefill because a
    /// retained prefix already holds them (`--prefix-cache`), else 0.
    fn submit(
        &mut self,
        id: u64,
        prompt_ids: Vec<i64>,
        max_tokens: usize,
    ) -> Result<usize, ApiError> {
        self.submit_sampled(id, prompt_ids, max_tokens, Sampling::GREEDY)
    }
    /// `submit` for a request whose tokens are drawn with `sampling`
    /// (docs/sampling.md); a greedy `sampling` is plain `submit`.
    fn submit_sampled(
        &mut self,
        id: u64,
        prompt_ids: Vec<i64>,
        max_tokens: usize,
        sampling: Sampling,
    ) -> Result<usize, ApiError> {
        self.submit_request(GroupMember {
            id,
            prompt_ids,
            max_tokens,
            sampling,
            thinking: false,
        })
    }
    /// `submit_sampled` for a request that also says whether its reply
    /// thinks.
    fn submit_request(&mut self, request: GroupMember) -> Result<usize, ApiError>;
    /// Submits a whole start group, or nothing (docs/tensorfold-port.md):
    /// the members' common prompt prefix is prefilled once, cut by
    /// `shared_prefixes`, and no member decodes before every member has
    /// its first token. Needs `capacity() >= members.len()`. Until that
    /// first decode round, cancelling one member fails the others with
    /// [`BatchEvent::Failed`].
    fn submit_group(
        &mut self,
        members: Vec<GroupMember>,
        shared_prefixes: &[usize],
    ) -> Result<(), ApiError>;
    /// Like `submit_group`, returning the number of previously cached prompt
    /// tokens supplied to each member.
    fn submit_group_cached(
        &mut self,
        members: Vec<GroupMember>,
        shared_prefixes: &[usize],
    ) -> Result<usize, ApiError> {
        self.submit_group(members, shared_prefixes)?;
        Ok(0)
    }
    /// Releases the request's slots; unknown ids are a no-op.
    fn cancel(&mut self, id: u64) -> Result<(), ApiError>;
    fn is_idle(&self) -> bool;
    fn step(&mut self, events: &mut Vec<BatchEvent>) -> Result<(), ApiError>;
}

/// One request's outcome of a batched MTP round (Unit III): the tokens
/// the round emits (accepted drafts, then the bonus), how many drafts
/// were accepted, and the next round's drafts for the request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MtpRoundOutcome {
    pub emitted: Vec<i32>,
    pub accepted: usize,
    pub next_drafts: Vec<i32>,
    /// The forced rows among `emitted` where the model chose another
    /// token, with that token; empty without forced rows.
    pub replaced: ForcedRows,
}

pub struct BatchPrefillInput<'a, S: Copy> {
    pub slot: S,
    pub token_ids: &'a [i64],
    pub next_first: Option<i64>,
    pub want_drafts: bool,
}

pub struct BatchPrefillOutcome {
    pub next_token: i32,
    pub drafts: Vec<i32>,
}

/// The two-rank operations the scheduler needs, abstracted so the
/// scheduler is testable against a deterministic fake. Implementations
/// must leave no pending executor step behind when they return an
/// error, so `release` always works afterwards.
pub trait BatchBackend {
    type Slot: Copy + Eq;
    /// Slots the backend can hold at once, requests and retained prefixes
    /// together (`--slots`).
    fn slots(&self) -> usize;
    fn admit(&mut self) -> Result<Self::Slot, ApiError>;
    /// Copies `source`'s committed state into a fresh slot. `source` must
    /// have no pending step; a failed fork leaks nothing.
    fn fork(&mut self, source: Self::Slot) -> Result<Self::Slot, ApiError>;
    /// A `fork` into a slot that only holds state for later forks
    /// (`--prefix-cache`): it is never stepped and is not a request, so
    /// it must not enter request accounting such as pipeline groups.
    fn retain(&mut self, source: Self::Slot) -> Result<Self::Slot, ApiError> {
        self.fork(source)
    }
    /// Samples every token `slot` yields from now until its release
    /// (docs/sampling.md); a slot is greedy until this is called. The
    /// options live with the slot, not in each step's inputs: a staged
    /// step finishes in a later call that carries none (`prefill_drain`,
    /// `mtp_pipeline_drain`), and the penalty counts are per slot. A fork
    /// does not inherit them. Only called with a non-greedy `sampling`.
    /// `reply_start` is the request's prompt length: penalties count the
    /// tokens from that index on.
    fn set_sampling(
        &mut self,
        slot: Self::Slot,
        sampling: Sampling,
        reply_start: usize,
    ) -> Result<(), ApiError>;
    /// Steps one prefill chunk and returns the token after its last row.
    fn prefill_chunk(&mut self, slot: Self::Slot, token_ids: &[i64]) -> Result<i32, ApiError>;
    /// Steps one target-only chunk when the next prompt token is known.
    fn prefill_chunk_with_next(
        &mut self,
        slot: Self::Slot,
        token_ids: &[i64],
        _next_first: Option<i64>,
    ) -> Result<i32, ApiError> {
        self.prefill_chunk(slot, token_ids)
    }
    /// Steps every `(slot, token)` pair as one batch; next tokens in order.
    ///
    /// `forced`, here and in the MTP rounds, is empty or holds one entry
    /// per input: the rows of that request's step whose token the caller
    /// fixes whatever the model chooses (`--tool-call-header-newline`;
    /// a decode step has row 0 only). The backend settles such a row
    /// before anything reads its token ([`forced_accept`]). Each next
    /// token comes with the token the model chose when a forced row
    /// replaced it.
    fn decode_step(
        &mut self,
        inputs: &[(Self::Slot, i64)],
        forced: &[ForcedRows],
    ) -> Result<Vec<(i32, Option<i32>)>, ApiError>;
    fn release(&mut self, slot: Self::Slot) -> Result<(), ApiError>;

    /// MTP drafts per round; 0 (the default) runs plain greedy decode.
    fn draft_count(&self) -> usize {
        0
    }

    /// Maximum MTP drafts any single request may propose (equals `draft_count()`
    /// unless `--mtp-c1-drafts` raises the `c1` horizon above `--mtp`).
    fn max_draft_count(&self) -> usize {
        self.draft_count()
    }

    /// Confidence-adaptive uniform-batch MTP early-exit (`--adaptive-mtp`,
    /// Unit P13): when true, each round may propose `1..=max_draft_count()` drafts
    /// uniformly across the verify group. Default off.
    fn adaptive_mtp_enabled(&self) -> bool {
        false
    }

    /// True when consecutive rounds or mixed joiner batches may carry varying
    /// draft counts in `1..=max_draft_count()` (`--adaptive-mtp` or `--mtp-c1-drafts`).
    fn variable_draft_lengths(&self) -> bool {
        self.adaptive_mtp_enabled()
    }

    /// MTP prefill chunk: steps the chunk, absorbs its rows into the
    /// slot's drafter state, and on the prompt's last chunk
    /// (`next_first == None`) with `want_drafts` drafts the first round.
    /// Returns the chunk's next token and those drafts (empty unless
    /// drafting). `next_first` is the next chunk's first prompt token,
    /// which the absorb needs as the token after this chunk's last row.
    /// Only called when `draft_count() > 0`.
    fn prefill_chunk_mtp(
        &mut self,
        slot: Self::Slot,
        token_ids: &[i64],
        next_first: Option<i64>,
        want_drafts: bool,
    ) -> Result<(i32, Vec<i32>), ApiError> {
        let _ = (next_first, want_drafts);
        Ok((self.prefill_chunk(slot, token_ids)?, Vec::new()))
    }

    /// Multi-request prefill. The default is the old serial sequence;
    /// native backends override it with one flattened step per executor.
    fn prefill_chunks(
        &mut self,
        inputs: &[BatchPrefillInput<'_, Self::Slot>],
    ) -> Result<Vec<BatchPrefillOutcome>, ApiError> {
        let mtp = self.draft_count() > 0;
        let mut outcomes = Vec::with_capacity(inputs.len());
        for input in inputs {
            let (next_token, drafts) = if mtp {
                self.prefill_chunk_mtp(
                    input.slot,
                    input.token_ids,
                    input.next_first,
                    input.want_drafts,
                )?
            } else {
                (self.prefill_chunk(input.slot, input.token_ids)?, Vec::new())
            };
            outcomes.push(BatchPrefillOutcome { next_token, drafts });
        }
        Ok(outcomes)
    }

    /// Overlapped prefill (Unit IIII, `--pp-overlap-prefill` with
    /// `--max-batch > 1`): when true, the scheduler drives
    /// `prefill_overlapped` and `prefill_drain` instead of the prefill
    /// calls above. Default off; every other path is unchanged.
    fn prefill_overlap_enabled(&self) -> bool {
        false
    }

    /// Runs `inputs` on rank 0 only and stages them, while the step the
    /// previous call staged finishes on device 1 (rank 1, its commit,
    /// the drafter absorb). `flattened` is the multi-request step of
    /// `prefill_chunks`; otherwise `inputs` is one request's chunk,
    /// stepped as `prefill_chunk` steps it. The finished step's outcome
    /// is dropped: the scheduler leaves only mid-prompt chunks staged
    /// across calls, and drains a step whose token or drafts it needs.
    fn prefill_overlapped(
        &mut self,
        inputs: &[BatchPrefillInput<'_, Self::Slot>],
        flattened: bool,
    ) -> Result<(), ApiError> {
        let _ = (inputs, flattened);
        Err(ApiError::internal(
            "batched backend has no overlapped prefill",
        ))
    }

    /// [`Self::prefill_overlapped`] with an optional lookahead hint
    /// `(slot, next_chunk_tokens)` for the next single-request chunk so Rank 0
    /// can overlap pure-host PLE + embed staging with Rank 0 GPU execution
    /// (Wave Q16).
    fn prefill_overlapped_with_hint(
        &mut self,
        inputs: &[BatchPrefillInput<'_, Self::Slot>],
        flattened: bool,
        next_chunk_hint: Option<(Self::Slot, &[i64])>,
    ) -> Result<(), ApiError> {
        let _ = next_chunk_hint;
        self.prefill_overlapped(inputs, flattened)
    }

    /// Whether a prefill step is currently staged on rank 0 waiting for
    /// its device-1 half.
    fn prefill_staged(&self) -> bool {
        false
    }

    /// Finishes the staged prefill step and returns its outcomes in
    /// input order (empty when nothing is staged). While a step is
    /// staged its requests' rank-1 and drafter state is one chunk
    /// behind, so the scheduler drains before a decode or MTP round, a
    /// fork, and a cancel.
    fn prefill_drain(&mut self) -> Result<Vec<BatchPrefillOutcome>, ApiError> {
        Ok(Vec::new())
    }

    /// Mixed-turn overlap (Unit P8, `--overlap-mixed-turns`): finishes the
    /// staged MTP verify batch on device 1 (rank 1 + accept + drafter + rank 0
    /// commit) while staging `inputs`'s prefill rank-0 half on device 0.
    /// Returns the completed MTP round outcomes; `inputs` stay staged as the
    /// pending prefill step.
    fn prefill_overlapped_with_mtp_finish(
        &mut self,
        inputs: &[BatchPrefillInput<'_, Self::Slot>],
        flattened: bool,
    ) -> Result<Vec<(Self::Slot, MtpRoundOutcome)>, ApiError> {
        let _ = (inputs, flattened);
        Err(ApiError::internal(
            "batched backend has no mixed-turn prefill+MTP overlap",
        ))
    }

    /// Mixed-turn overlap (Unit P8, `--overlap-mixed-turns`): finishes any
    /// staged prefill step on device 1 (rank 1 + drafter absorb) while staging
    /// `inputs`'s decode verify rank-0 half on device 0. The finished mid-prompt
    /// prefill step's outcomes are dropped, and `inputs` stay staged as the
    /// pending MTP batch.
    fn mtp_stage_overlapped_with_prefill_finish(
        &mut self,
        inputs: &[(Self::Slot, i64, Vec<i32>)],
        forced: &[ForcedRows],
    ) -> Result<(), ApiError> {
        let _ = (inputs, forced);
        Err(ApiError::internal(
            "batched backend has no mixed-turn MTP+prefill overlap",
        ))
    }

    fn mtp_stage_overlapped_with_prefill_finish_with_stop(
        &mut self,
        inputs: &[(Self::Slot, i64, Vec<i32>)],
        forced: &[ForcedRows],
        draft_stop: &MtpDraftStop,
    ) -> Result<(), ApiError> {
        let _ = draft_stop;
        self.mtp_stage_overlapped_with_prefill_finish(inputs, forced)
    }

    /// One batched MTP round over every `(slot, current, drafts)`
    /// input: a flattened verify step, per-request greedy acceptance
    /// and commits, then a batched drafter step for the next round's
    /// drafts (only for continuing requests when `draft_stop` is supplied).
    /// Only called when `draft_count() > 0`, with every `drafts` of that
    /// length. `forced` as in [`Self::decode_step`]: a forced row emits its
    /// token, and its draft is accepted only when it is that token.
    fn mtp_round(
        &mut self,
        inputs: &[(Self::Slot, i64, Vec<i32>)],
        forced: &[ForcedRows],
    ) -> Result<Vec<MtpRoundOutcome>, ApiError> {
        let _ = (inputs, forced);
        Err(ApiError::internal("batched backend has no MTP drafter"))
    }

    fn mtp_round_with_stop(
        &mut self,
        inputs: &[(Self::Slot, i64, Vec<i32>)],
        forced: &[ForcedRows],
        draft_stop: &MtpDraftStop,
    ) -> Result<Vec<MtpRoundOutcome>, ApiError> {
        let _ = draft_stop;
        self.mtp_round(inputs, forced)
    }

    /// Pipelined batched MTP (Unit OOO, `--pp-pipeline-mtp`): when
    /// true, the scheduler drives `mtp_round_pipelined` instead of
    /// `mtp_round`. Staged slots are never released; cancel drains
    /// first. Default off; every other path is unchanged.
    fn mtp_pipeline_enabled(&self) -> bool {
        false
    }

    /// One pipelined step over every decoding `(slot, current,
    /// drafts)` input: completes the group whose rank-0 verify was
    /// staged by the previous call (rank 1 + draft on device 1)
    /// while staging the other group's rank-0 verify (device 0).
    /// Returns outcomes only for the completed group's slots; the
    /// staged group's inputs are snapshotted by the backend and must
    /// be presented unchanged on the next call. The default is one
    /// whole `mtp_round` (correct, unpipelined). A staged group keeps
    /// the `forced` rows it was staged with.
    fn mtp_round_pipelined(
        &mut self,
        inputs: &[(Self::Slot, i64, Vec<i32>)],
        forced: &[ForcedRows],
    ) -> Result<Vec<(Self::Slot, MtpRoundOutcome)>, ApiError> {
        let slots: Vec<_> = inputs.iter().map(|(slot, _, _)| *slot).collect();
        Ok(slots
            .into_iter()
            .zip(self.mtp_round(inputs, forced)?)
            .collect())
    }

    fn mtp_round_pipelined_with_stop(
        &mut self,
        inputs: &[(Self::Slot, i64, Vec<i32>)],
        forced: &[ForcedRows],
        draft_stop: &MtpDraftStop,
    ) -> Result<Vec<(Self::Slot, MtpRoundOutcome)>, ApiError> {
        let slots: Vec<_> = inputs.iter().map(|(slot, _, _)| *slot).collect();
        Ok(slots
            .into_iter()
            .zip(self.mtp_round_with_stop(inputs, forced, draft_stop)?)
            .collect())
    }

    /// Whether a staged group is waiting for its device-1 half.
    fn mtp_pipeline_pending(&self) -> bool {
        false
    }

    /// Whether `slot` is in the staged group. Staged slots are
    /// never released; cancel drains first — but only a cancel of a
    /// staged slot needs that drain, so the scheduler asks here
    /// before paying it.
    fn mtp_pipeline_pending_contains(&self, slot: Self::Slot) -> bool {
        let _ = slot;
        false
    }

    /// Completes the staged group serially and returns its outcomes
    /// (empty when nothing is pending). Staged slots are never
    /// released; cancel drains first. The scheduler also drains
    /// before any prefill step, so no executor step is ever pending
    /// across a prefill.
    fn mtp_pipeline_drain(&mut self) -> Result<Vec<(Self::Slot, MtpRoundOutcome)>, ApiError> {
        Ok(Vec::new())
    }
}

impl BatchBackend for BatchedGenerator<'_, '_> {
    type Slot = BatchedRequest;

    fn slots(&self) -> usize {
        self.slot_count()
    }

    fn admit(&mut self) -> Result<Self::Slot, ApiError> {
        BatchedGenerator::admit(self).map_err(|e| ApiError::internal(e.to_string()))
    }

    fn fork(&mut self, source: Self::Slot) -> Result<Self::Slot, ApiError> {
        BatchedGenerator::fork(self, source).map_err(|e| ApiError::internal(e.to_string()))
    }

    fn set_sampling(
        &mut self,
        slot: Self::Slot,
        sampling: Sampling,
        reply_start: usize,
    ) -> Result<(), ApiError> {
        BatchedGenerator::set_sampling(self, slot, sampling, reply_start)
            .map_err(|e| ApiError::internal(e.to_string()))
    }

    fn prefill_chunk(&mut self, slot: Self::Slot, token_ids: &[i64]) -> Result<i32, ApiError> {
        BatchedGenerator::prefill_chunk(self, slot, token_ids)
            .map_err(|e| ApiError::internal(e.to_string()))
    }

    fn prefill_chunks(
        &mut self,
        inputs: &[BatchPrefillInput<'_, Self::Slot>],
    ) -> Result<Vec<BatchPrefillOutcome>, ApiError> {
        self.set_skip_prefill_lm_head(
            !inputs.is_empty() && inputs.iter().all(|i| i.next_first.is_some()),
        );
        let chunks: Vec<_> = inputs
            .iter()
            .map(|input| (input.slot, input.token_ids))
            .collect();
        let next = BatchedGenerator::prefill_chunks(self, &chunks)
            .map_err(|e| ApiError::internal(e.to_string()))?;
        Ok(next
            .into_iter()
            .map(|next_token| BatchPrefillOutcome {
                next_token,
                drafts: Vec::new(),
            })
            .collect())
    }

    fn prefill_overlap_enabled(&self) -> bool {
        self.overlap_prefill()
    }

    fn prefill_staged(&self) -> bool {
        BatchedGenerator::prefill_staged(self)
    }

    fn prefill_overlapped(
        &mut self,
        inputs: &[BatchPrefillInput<'_, Self::Slot>],
        flattened: bool,
    ) -> Result<(), ApiError> {
        BatchBackend::prefill_overlapped_with_hint(self, inputs, flattened, None)
    }

    fn prefill_overlapped_with_hint(
        &mut self,
        inputs: &[BatchPrefillInput<'_, Self::Slot>],
        flattened: bool,
        next_chunk_hint: Option<(Self::Slot, &[i64])>,
    ) -> Result<(), ApiError> {
        let steps: Vec<_> = inputs
            .iter()
            .map(|input| PrefillStepInput {
                request: input.slot,
                token_ids: input.token_ids,
                absorb: None,
                skip_lm_head: input.next_first.is_some(),
            })
            .collect();
        BatchedGenerator::prefill_overlapped_with_hint(
            self,
            None,
            &steps,
            flattened,
            0,
            next_chunk_hint,
        )
        .map_err(|e| ApiError::internal(e.to_string()))
    }

    fn prefill_drain(&mut self) -> Result<Vec<BatchPrefillOutcome>, ApiError> {
        BatchedGenerator::prefill_drain(self, None, 0)
            .map(prefill_outcomes)
            .map_err(|e| ApiError::internal(e.to_string()))
    }

    fn decode_step(
        &mut self,
        inputs: &[(Self::Slot, i64)],
        forced: &[ForcedRows],
    ) -> Result<Vec<(i32, Option<i32>)>, ApiError> {
        // Nothing has read a decode step's tokens yet: its commit covers the inputs only.
        BatchedGenerator::decode_step(self, inputs)
            .map_err(|e| ApiError::internal(e.to_string()))
            .and_then(|next| settle_decoded(next, forced))
    }

    fn release(&mut self, slot: Self::Slot) -> Result<(), ApiError> {
        BatchedGenerator::release(self, slot).map_err(|e| ApiError::internal(e.to_string()))
    }
}

/// A decode step's next tokens with each request's forced row 0 applied.
fn settle_decoded(
    next: Vec<i32>,
    forced: &[ForcedRows],
) -> Result<Vec<(i32, Option<i32>)>, ApiError> {
    next.into_iter()
        .enumerate()
        .map(|(index, token)| {
            let (accepted, replaced) = forced_accept(&[], &[token], forced_rows_of(forced, index))
                .map_err(|error| ApiError::internal(error.to_string()))?;
            Ok((accepted.bonus, replaced.first().map(|(_, token)| *token)))
        })
        .collect()
}

fn prefill_outcomes(finished: Vec<(i32, Vec<i32>)>) -> Vec<BatchPrefillOutcome> {
    finished
        .into_iter()
        .map(|(next_token, drafts)| BatchPrefillOutcome { next_token, drafts })
        .collect()
}

/// One served request's slots under batched MTP: its two-rank target
/// pair plus its own drafter slot (Unit III).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BatchedMtpSlot {
    pub target: BatchedRequest,
    pub drafter: Request,
}

/// Cumulative batched-MTP acceptance counters; `rounds` counts
/// per-request verify rounds, so the means are per request-round.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MtpAcceptanceStats {
    pub rounds: u64,
    pub drafted_tokens: u64,
    pub accepted_drafts: u64,
    pub emitted_tokens: u64,
}

impl MtpAcceptanceStats {
    pub fn mean_drafted_per_round(&self) -> f64 {
        self.drafted_tokens as f64 / self.rounds.max(1) as f64
    }

    pub fn mean_accepted_per_round(&self) -> f64 {
        self.accepted_drafts as f64 / self.rounds.max(1) as f64
    }

    pub fn mean_emitted_per_round(&self) -> f64 {
        self.emitted_tokens as f64 / self.rounds.max(1) as f64
    }
}

/// Acceptance stats are logged this often (per-request rounds); serve
/// exits by signal, so a shutdown-only log would never appear.
const MTP_STATS_LOG_INTERVAL: u64 = 256;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct VerifyPhaseTiming {
    rank0_stage_seconds: f64,
    rank0_ple_gather_seconds: f64,
    rank0_ple_dequant_seconds: f64,
    rank0_ple_upload_seconds: f64,
    rank0_enqueue_seconds: f64,
    rank0_gpu_seconds: f64,
    rank0_wait_seconds: f64,
    rank0_payload_download_seconds: f64,
    peer_copy_seconds: f64,
    rank1_stage_seconds: f64,
    rank1_enqueue_seconds: f64,
    rank1_gpu_seconds: f64,
    rank1_wait_seconds: f64,
    argmax_download_seconds: f64,
    multi_download_seconds: f64,
    accept_seconds: f64,
    commit_rank0_seconds: f64,
    commit_rank1_seconds: f64,
}

impl VerifyPhaseTiming {
    fn push(&mut self, step: &BatchedVerifyTiming) {
        self.rank0_stage_seconds += step.rank0.stage_inputs_seconds;
        self.rank0_ple_gather_seconds += step.rank0.ple.gather_seconds;
        self.rank0_ple_dequant_seconds += step.rank0.ple.dequant_seconds;
        self.rank0_ple_upload_seconds += step.rank0.ple.upload_seconds;
        self.rank0_enqueue_seconds +=
            step.rank0.host_enqueue_seconds - step.rank0.stage_inputs_seconds;
        self.rank0_gpu_seconds += step.rank0.gpu_seconds;
        self.rank0_wait_seconds += step.rank0.wait_seconds;
        self.rank0_payload_download_seconds += step.rank0.payload_download_seconds;
        self.peer_copy_seconds += step.peer_copy_seconds;
        self.rank1_stage_seconds += step.rank1.stage_inputs_seconds;
        self.rank1_enqueue_seconds +=
            step.rank1.host_enqueue_seconds - step.rank1.stage_inputs_seconds;
        self.rank1_gpu_seconds += step.rank1.gpu_seconds;
        self.rank1_wait_seconds += step.rank1.wait_seconds;
        self.argmax_download_seconds += step.rank1.argmax_download_seconds;
        self.multi_download_seconds += step.rank1.multi_download_seconds;
        self.accept_seconds += step.accept_seconds;
        self.commit_rank0_seconds += step.commit_rank0_seconds;
        self.commit_rank1_seconds += step.commit_rank1_seconds;
    }

    fn per_call_ms(self, calls: u64) -> Self {
        let scale = 1000.0 / calls.max(1) as f64;
        Self {
            rank0_stage_seconds: self.rank0_stage_seconds * scale,
            rank0_ple_gather_seconds: self.rank0_ple_gather_seconds * scale,
            rank0_ple_dequant_seconds: self.rank0_ple_dequant_seconds * scale,
            rank0_ple_upload_seconds: self.rank0_ple_upload_seconds * scale,
            rank0_enqueue_seconds: self.rank0_enqueue_seconds * scale,
            rank0_gpu_seconds: self.rank0_gpu_seconds * scale,
            rank0_wait_seconds: self.rank0_wait_seconds * scale,
            rank0_payload_download_seconds: self.rank0_payload_download_seconds * scale,
            peer_copy_seconds: self.peer_copy_seconds * scale,
            rank1_stage_seconds: self.rank1_stage_seconds * scale,
            rank1_enqueue_seconds: self.rank1_enqueue_seconds * scale,
            rank1_gpu_seconds: self.rank1_gpu_seconds * scale,
            rank1_wait_seconds: self.rank1_wait_seconds * scale,
            argmax_download_seconds: self.argmax_download_seconds * scale,
            multi_download_seconds: self.multi_download_seconds * scale,
            accept_seconds: self.accept_seconds * scale,
            commit_rank0_seconds: self.commit_rank0_seconds * scale,
            commit_rank1_seconds: self.commit_rank1_seconds * scale,
        }
    }
}

/// Wall-time accounting for batched MTP round calls. Counters reset at
/// every acceptance log line (`take_interval`), so the logged
/// verify/draft/gap means describe the interval since the previous
/// line, not the whole run. The gap between one round's end and the
/// next round's start is only counted while a batch is live:
/// `batch_drained` (the last slot released) clears the remembered
/// round end, so idle time spent waiting for the next request never
/// lands in `gap to next`.
#[derive(Clone, Copy, Debug, Default)]
struct MtpRoundTiming {
    /// Round calls completed in this interval.
    calls: u64,
    verify_seconds: f64,
    draft_seconds: f64,
    /// Wall time between one round call's end and the next one's start
    /// (scheduler, HTTP worker, interleaved prefill steps), over
    /// `gaps` such intervals in this log interval.
    gap_seconds: f64,
    gaps: u64,
    verify_phases: VerifyPhaseTiming,
    /// Concurrent pipeline steps (Unit OOO) and their wall/device
    /// split; `device0 + device1 - wall` per step is the overlap.
    pipeline_calls: u64,
    pipeline_wall_seconds: f64,
    pipeline_device0_seconds: f64,
    pipeline_device1_seconds: f64,
    last_round_end: Option<std::time::Instant>,
}

/// One log interval of [`MtpRoundTiming`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct MtpTimingInterval {
    calls: u64,
    verify_seconds: f64,
    draft_seconds: f64,
    gap_seconds: f64,
    gaps: u64,
    verify_phases: VerifyPhaseTiming,
    pipeline_calls: u64,
    pipeline_wall_seconds: f64,
    pipeline_device0_seconds: f64,
    pipeline_device1_seconds: f64,
}

impl MtpTimingInterval {
    fn verify_ms_per_call(&self) -> f64 {
        1e3 * self.verify_seconds / self.calls.max(1) as f64
    }

    fn draft_ms_per_call(&self) -> f64 {
        1e3 * self.draft_seconds / self.calls.max(1) as f64
    }

    fn gap_ms_per_gap(&self) -> f64 {
        1e3 * self.gap_seconds / self.gaps.max(1) as f64
    }

    fn pipeline_wall_ms_per_step(&self) -> f64 {
        1e3 * self.pipeline_wall_seconds / self.pipeline_calls.max(1) as f64
    }

    fn pipeline_device0_ms_per_step(&self) -> f64 {
        1e3 * self.pipeline_device0_seconds / self.pipeline_calls.max(1) as f64
    }

    fn pipeline_device1_ms_per_step(&self) -> f64 {
        1e3 * self.pipeline_device1_seconds / self.pipeline_calls.max(1) as f64
    }

    fn pipeline_overlap_ms_per_step(&self) -> f64 {
        self.pipeline_device0_ms_per_step() + self.pipeline_device1_ms_per_step()
            - self.pipeline_wall_ms_per_step()
    }
}

impl MtpRoundTiming {
    fn round_started(&mut self, started: std::time::Instant) {
        if let Some(end) = self.last_round_end {
            self.gap_seconds += started.duration_since(end).as_secs_f64();
            self.gaps += 1;
        }
    }

    fn round_ended(
        &mut self,
        verify_started: std::time::Instant,
        draft_started: std::time::Instant,
        round_end: std::time::Instant,
        verify: &BatchedVerifyTiming,
    ) {
        self.verify_seconds += draft_started.duration_since(verify_started).as_secs_f64();
        self.draft_seconds += round_end.duration_since(draft_started).as_secs_f64();
        self.verify_phases.push(verify);
        self.last_round_end = Some(round_end);
        self.calls += 1;
    }

    /// A pipelined group finished: `verify_seconds` is the group's
    /// rank-0 stage wall (spent in the staging call) plus its rank-1
    /// wall, so verify/draft stay comparable with the serial sums;
    /// the concurrent step's own split goes to the pipeline fields
    /// via [`Self::pipeline_step_ended`].
    fn pipeline_round_ended(
        &mut self,
        verify_seconds: f64,
        draft_seconds: f64,
        round_end: std::time::Instant,
        verify: &BatchedVerifyTiming,
    ) {
        self.verify_seconds += verify_seconds;
        self.draft_seconds += draft_seconds;
        self.verify_phases.push(verify);
        self.last_round_end = Some(round_end);
        self.calls += 1;
    }

    fn pipeline_step_ended(&mut self, step: &crate::executor::generate::MtpPipelineStepTiming) {
        self.pipeline_calls += 1;
        self.pipeline_wall_seconds += step.wall_seconds;
        self.pipeline_device0_seconds += step.device0_seconds;
        self.pipeline_device1_seconds += step.device1_seconds;
    }

    /// Every admitted slot was released (prefilling requests count as
    /// admitted): the next round starts a fresh batch, so the idle wait for
    /// it is not a gap. A serial prefill that overlaps no decode round still
    /// counts as one gap.
    fn batch_drained(&mut self) {
        self.last_round_end = None;
    }

    /// A pipeline fill staged a group on rank 0 and returned no outcome.
    /// The time from here to the finishing call is that group's verify,
    /// already in `verify_seconds`, so the finishing call opens no gap.
    fn fill_staged(&mut self) {
        self.last_round_end = None;
    }

    /// Snapshot and reset the interval counters. `last_round_end`
    /// survives: a gap spanning the log line belongs to the next
    /// interval, where its round start lands.
    fn take_interval(&mut self) -> MtpTimingInterval {
        let interval = MtpTimingInterval {
            calls: self.calls,
            verify_seconds: self.verify_seconds,
            draft_seconds: self.draft_seconds,
            gap_seconds: self.gap_seconds,
            gaps: self.gaps,
            verify_phases: self.verify_phases,
            pipeline_calls: self.pipeline_calls,
            pipeline_wall_seconds: self.pipeline_wall_seconds,
            pipeline_device0_seconds: self.pipeline_device0_seconds,
            pipeline_device1_seconds: self.pipeline_device1_seconds,
        };
        self.calls = 0;
        self.verify_seconds = 0.0;
        self.draft_seconds = 0.0;
        self.gap_seconds = 0.0;
        self.gaps = 0;
        self.verify_phases = VerifyPhaseTiming::default();
        self.pipeline_calls = 0;
        self.pipeline_wall_seconds = 0.0;
        self.pipeline_device0_seconds = 0.0;
        self.pipeline_device1_seconds = 0.0;
        interval
    }
}

/// The native batched-MTP backend: the two-rank [`BatchedGenerator`]
/// plus the multi-slot [`BatchedMtpDrafter`] (Unit III). Prefill is
/// serial per request by default and flattened under the scheduler's
/// batched-prefill option; decode rounds run one flattened
/// verify step and one flattened drafter round across every decoding
/// request. A verify or drafter error resolves every involved pending
/// step on all three executors before returning — the generator and
/// drafter each resolve their own — so `release` always works.
/// One pipelined group between its rank-0 stage and its device-1
/// finish: the scheduler-facing slot snapshot (inputs were consumed
/// by the staged step and must be re-presented unchanged) plus the
/// generator's pending verify.
struct PendingMtpGroup {
    /// `Some(0 | 1)` for a `--pp-pipeline-mtp` A/B group; `None` for a
    /// mixed-turn full-decode batch staged by `--overlap-mixed-turns`.
    group: Option<u8>,
    slots: Vec<BatchedMtpSlot>,
    inputs: Vec<(i64, Vec<i32>)>,
    draft_stop: MtpDraftStop,
    verify: PendingVerify,
}

/// One pipeline group's part of a round's inputs, with each request's
/// forced rows and remaining token budget beside it.
#[derive(Default)]
struct MtpGroupInputs {
    inputs: Vec<(BatchedMtpSlot, i64, Vec<i32>)>,
    forced: Vec<ForcedRows>,
    remaining: Vec<usize>,
}

/// Number of idle requests to move from the larger A/B pipeline group to the
/// smaller one so tails stay balanced across GPUs (`--rebalance-groups`).
/// Returns `0` when the groups already differ by fewer than 2 requests.
fn rebalance_move_count(larger: usize, smaller: usize) -> usize {
    if larger >= smaller + 2 {
        (larger - smaller) / 2
    } else {
        0
    }
}

#[derive(Default)]
struct MtpPipelineState {
    enabled: bool,
    next_fill_group: u8,
    pending: Option<Box<PendingMtpGroup>>,
}

impl MtpPipelineState {
    fn enabled(&self) -> bool {
        self.enabled
    }

    fn next_fill_group(&self) -> u8 {
        if self.enabled {
            self.next_fill_group
        } else {
            0
        }
    }

    fn set_next_fill_group(&mut self, next: u8) {
        if self.enabled {
            self.next_fill_group = next;
        }
    }

    fn pending(&self) -> Option<&PendingMtpGroup> {
        self.pending.as_deref()
    }

    fn take_pending(&mut self) -> Option<PendingMtpGroup> {
        self.pending.take().map(|pending| *pending)
    }

    fn stage(&mut self, pending: PendingMtpGroup) -> Result<(), ApiError> {
        if pending.group.is_some() && !self.enabled {
            return Err(ApiError::internal(
                "cannot stage a pipelined group while pipelining is disabled",
            ));
        }
        if self.pending.is_some() {
            return Err(ApiError::internal(
                "cannot stage a second pipelined group before draining the first",
            ));
        }
        self.pending = Some(Box::new(pending));
        Ok(())
    }

    fn set_enabled(&mut self, enabled: bool) -> Result<(), ApiError> {
        if !enabled && self.pending.is_some() {
            return Err(ApiError::internal(
                "cannot disable pipelining with a staged group",
            ));
        }
        if enabled && !self.enabled {
            self.next_fill_group = 0;
        }
        self.enabled = enabled;
        Ok(())
    }
}

/// Wave D10d (Q50) / Wave D11c (`--mtp-c1-adaptive-ema`): pure-host per-request rolling EMA of
/// accepted drafts (`alpha = 0.25`, initial `ema = 4.0`) mapping solo `c1` requests to a
/// 2-bucket hysteresis policy (`±0.10` around `2.55`):
/// - `High` (initial; exits to `Low` when `ema < 2.45`) -> `c1_drafts` (`7` when `--mtp-c1-drafts 7`)
/// - `Low` (exits to `High` when `ema > 2.65`) -> `4` (verify `M=5`)
///
/// Keeps short prompts (`acc >= 3.0`) locked in `High = c1_drafts` with zero mid-request
/// CUDA graph captures while dropping deep-context prompts (`acc ~ 2.0–2.3`) cleanly to `Low = 4`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum C1EmaBucket {
    Low,
    High,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct C1AdaptiveEma {
    ema: f64,
    bucket: C1EmaBucket,
}

impl C1AdaptiveEma {
    pub(crate) const ALPHA: f64 = 0.25;
    pub(crate) const INITIAL_EMA: f64 = 4.0;
    pub(crate) const LOW_ENTER: f64 = 2.45;
    pub(crate) const LOW_EXIT: f64 = 2.65;

    pub(crate) fn new() -> Self {
        Self {
            ema: Self::INITIAL_EMA,
            bucket: C1EmaBucket::High,
        }
    }

    #[cfg(test)]
    pub(crate) fn ema(&self) -> f64 {
        self.ema
    }

    #[cfg(test)]
    pub(crate) fn bucket(&self) -> C1EmaBucket {
        self.bucket
    }

    pub(crate) fn observe(&mut self, accepted: usize) {
        self.ema = (1.0 - Self::ALPHA) * self.ema + Self::ALPHA * (accepted as f64);
        self.bucket = match self.bucket {
            C1EmaBucket::High => {
                if self.ema < Self::LOW_ENTER {
                    C1EmaBucket::Low
                } else {
                    C1EmaBucket::High
                }
            }
            C1EmaBucket::Low => {
                if self.ema > Self::LOW_EXIT {
                    C1EmaBucket::High
                } else {
                    C1EmaBucket::Low
                }
            }
        };
    }

    pub(crate) fn draft_count(&self, c1_drafts: usize) -> usize {
        match self.bucket {
            C1EmaBucket::Low => 4.min(c1_drafts),
            C1EmaBucket::High => c1_drafts,
        }
    }
}

impl Default for C1AdaptiveEma {
    fn default() -> Self {
        Self::new()
    }
}

/// Pure-host rolling EMA of accepted drafts for `--mtp-tree-topology adaptive`.
///
/// Keeps high-acceptance solo rounds (Greedy Code/Math/JSON, structured Sampled) on `v14`'s
/// exact `--mtp-single-graph` linear fast path (`0.00 ms` overhead, 100% bit-exact) and
/// switches to `Fork5` (`M = 5`, `11.9 ms` verify, `1.51 ms` draft) at short context (`< 32k`)
/// once smoothed acceptance falls below `enter_tree` after `MIN_ROUNDS` warmup rounds.
/// Deep context (`>= 32k`) stays on `v14`'s `M = 5` single-graph `k = 4` path.
/// Uses right-censored ceiling credit (`accepted == max_depth -> 4.5`) in tree mode so
/// structured passages inside a request exit promptly back to `k = 7` linear drafting.
#[derive(Clone, Copy, Debug)]
struct TreeAdaptiveEma {
    ema: f64,
    enter_tree: f64,
    exit_tree: f64,
    rounds: u32,
    use_tree: bool,
}

impl TreeAdaptiveEma {
    const ALPHA: f64 = 0.15;
    const INITIAL_EMA: f64 = 3.5;
    const DEFAULT_ENTER_TREE: f64 = 2.00;
    const HYSTERESIS: f64 = 0.40;
    const MIN_ROUNDS: u32 = 4;
    const CENSORED_CEILING_CREDIT: f64 = 4.5;

    fn new(branch_threshold: f32) -> Self {
        let scale = (f64::from(branch_threshold) / 0.80).clamp(0.25, 1.50);
        let enter_tree = Self::DEFAULT_ENTER_TREE * scale;
        Self {
            ema: Self::INITIAL_EMA,
            enter_tree,
            exit_tree: enter_tree + Self::HYSTERESIS,
            rounds: 0,
            use_tree: false,
        }
    }

    fn observe(&mut self, accepted: usize, tree_max_depth: Option<usize>) {
        self.rounds = self.rounds.saturating_add(1);
        let sample = match tree_max_depth {
            Some(max_d) if accepted >= max_d => Self::CENSORED_CEILING_CREDIT,
            _ => accepted as f64,
        };
        self.ema = (1.0 - Self::ALPHA) * self.ema + Self::ALPHA * sample;
        if self.use_tree {
            if self.ema > self.exit_tree {
                self.use_tree = false;
            }
        } else if self.rounds >= Self::MIN_ROUNDS && self.ema < self.enter_tree {
            self.use_tree = true;
        }
    }

    fn use_tree(&self) -> bool {
        self.use_tree
    }
}

/// Minimum batch size (`batch.len() >= 4`) where `--mtp-batch-drafts N` (Wave P4a)
/// overrides `--mtp` for high-concurrency drafting, leaving `c1` and `batch 2..=3`
/// untouched.
pub const MTP_BATCH_DRAFTS_MIN_BATCH: usize = 4;

pub struct BatchedMtpBackend<'ctx> {
    generator: BatchedGenerator<'ctx, 'ctx>,
    drafter: BatchedMtpDrafter<'ctx>,
    draft_count: usize,
    /// Optional single-request (`c1`) draft width (`--mtp-c1-drafts`, Wave Q27).
    /// When set, solo requests (`live_slots <= 1 && batch_len <= 1`) draft `c1`
    /// tokens while batched (`c2+`) requests draft `draft_count`.
    c1_draft_count: Option<usize>,
    /// Wave D10d / Wave D11c (`--mtp-c1-adaptive-ema`): pure-host per-request rolling EMA
    /// 2-bucket adaptive `c1` draft length (`4` / `c1_draft_count`). Default off.
    c1_adaptive_ema: bool,
    /// Wave D13b (`--mtp-c1-deep-drafts` / `--mtp-c1-deep-context`): deterministic solo `c1`
    /// draft width once the solo slot's context position reaches `c1_deep_context`. Default off.
    c1_deep_drafts: Option<usize>,
    c1_deep_context: usize,
    /// Wave P4a (`--mtp-batch-drafts N`): optional batch-aware draft width applied when
    /// `batch_len >= MTP_BATCH_DRAFTS_MIN_BATCH` (4), leaving `c1` and `batch 2..=3` untouched.
    batch_draft_count: Option<usize>,
    /// Per-slot EMA state, indexed by target rank-0 slot index, reset on admit/release.
    c1_ema: [Option<C1AdaptiveEma>; MAX_REQUESTS],
    stats: MtpAcceptanceStats,
    /// `stats` as of the last log line; the line prints the delta.
    logged_stats: MtpAcceptanceStats,
    /// Per-interval verify/draft/gap wall times (logged with the
    /// acceptance stats).
    timing: MtpRoundTiming,
    /// Request slots not yet released; reaching zero means the batch
    /// drained, which ends gap accounting until the next batch.
    live_slots: usize,
    /// Pipelined MTP (`--pp-pipeline-mtp`, Unit OOO) and mixed-turn staged
    /// MTP (`--overlap-mixed-turns`, Unit P8), default off.
    pipeline: MtpPipelineState,
    /// Group (0 or 1) per live request slot, indexed by the target's rank-0
    /// slot index and checked against the full request identity. Assigned at
    /// admit to the smaller group; fixed unless `--rebalance-groups` moves
    /// idle slots at safe round boundaries. A retained slot (`retain`) has no
    /// entry.
    groups: [Option<(Request, u8)>; MAX_REQUESTS],
    /// `--draft-sampling`: a sampled request's drafts are drawn from the
    /// drafter's distribution and verified with the speculative-sampling
    /// rule (docs/sampling.md). Default off.
    draft_sampling: bool,
    /// `--overlap-mixed-turns` (Unit P8), default off.
    overlap_mixed_turns: bool,
    /// `--rebalance-groups` (Unit P8), default off.
    rebalance_groups: bool,
    /// `--mtp-tree`: opt-in 100% lossless M<=8 tree speculation for solo `c1` decode.
    mtp_tree: MtpTreeConfig,
    /// Per-slot pending branching `(TreeSpec, TreeProposals)` produced by the previous
    /// solo tree drafting round, indexed by target rank-0 slot index. Cleared on verify,
    /// `c1 -> c2+` primary-chain truncation, admit, or release.
    pending_slot_tree: [Option<(TreeSpec, TreeProposals)>; MAX_REQUESTS],
    /// Per-slot acceptance EMA gating `--mtp-tree-topology adaptive` (`Linear` single-graph
    /// when high-acceptance vs `Fork5` tree when low-acceptance).
    tree_ema: [Option<TreeAdaptiveEma>; MAX_REQUESTS],
    /// Telemetry counters for `--mtp-tree` rounds and non-primary-chain branch hits since the
    /// last acceptance log interval.
    tree_interval_rounds: u64,
    tree_interval_branch_hits: u64,
}

/// Trims a verify batch's drafts and forced rows to a uniform draft count
/// `k = min_i drafts_i.len()` when `--adaptive-mtp` is active and a boundary
/// transition (new prefill join, group rebalance, or mixed-turn merge) mixes
/// requests with different draft lengths. Always filters every request's forced
/// rows against its resulting draft length `drafts_i.len()` so a collapsed
/// branching tree (e.g. `Fork5` `4 -> 3` on solo `len == 1` or equal-length
/// peers) never passes an out-of-bounds forced row to `verify_step`.
fn normalize_drafts_and_forced<'a, S: Copy>(
    inputs: &'a [(S, i64, Vec<i32>)],
    forced: &'a [ForcedRows],
    adaptive: bool,
) -> (Vec<(S, i64, &'a [i32])>, Vec<ForcedRows>) {
    let uniform_k = if adaptive && !inputs.is_empty() {
        let min_len = inputs.iter().map(|(_, _, d)| d.len()).min().unwrap_or(0);
        let max_len = inputs.iter().map(|(_, _, d)| d.len()).max().unwrap_or(0);
        (min_len > 0 && min_len < max_len).then_some(min_len)
    } else {
        None
    };
    let verify_inputs: Vec<_> = inputs
        .iter()
        .map(|(slot, current, drafts)| {
            let slice = match uniform_k {
                Some(k) => &drafts[..k],
                None => drafts.as_slice(),
            };
            (*slot, *current, slice)
        })
        .collect();
    let verify_forced = if forced.is_empty() {
        Vec::new()
    } else {
        forced
            .iter()
            .enumerate()
            .map(|(index, rows)| {
                let max_row = verify_inputs
                    .get(index)
                    .map_or(0, |(_, _, drafts)| drafts.len());
                rows.iter()
                    .copied()
                    .filter(|(row, _)| *row <= max_row)
                    .collect()
            })
            .collect()
    };
    (verify_inputs, verify_forced)
}

fn normalize_verify_batch<'a>(
    inputs: &'a [(BatchedMtpSlot, i64, Vec<i32>)],
    forced: &'a [ForcedRows],
    adaptive: bool,
) -> (Vec<(BatchedRequest, i64, &'a [i32])>, Vec<ForcedRows>) {
    let (norm_inputs, verify_forced) = normalize_drafts_and_forced(inputs, forced, adaptive);
    let verify_inputs = norm_inputs
        .into_iter()
        .map(|(slot, current, slice)| (slot.target, current, slice))
        .collect();
    (verify_inputs, verify_forced)
}

/// Pure gating helper for routing solo `c1` rounds directly to `mtp_round_with_stop`
/// when `--pp-pipeline-mtp` is active and there is no second group or
/// pending staged group.
fn should_bypass_pipeline_for_solo(
    has_pending: bool,
    inputs_len: usize,
    live_slots: usize,
) -> bool {
    !has_pending && inputs_len == 1 && live_slots <= 1
}

impl<'ctx> BatchedMtpBackend<'ctx> {
    pub fn new(
        generator: BatchedGenerator<'ctx, 'ctx>,
        drafter: BatchedMtpDrafter<'ctx>,
        draft_count: usize,
    ) -> Result<Self, String> {
        let max_supported = generator
            .max_decode_tokens()
            .min(drafter.max_decode_tokens())
            .saturating_sub(1);
        if draft_count == 0 || draft_count > max_supported {
            return Err(format!(
                "batched MTP needs a draft count in 1..={max_supported}"
            ));
        }
        Ok(Self {
            generator,
            drafter,
            draft_count,
            c1_draft_count: None,
            c1_adaptive_ema: false,
            c1_deep_drafts: None,
            c1_deep_context: DEFAULT_MTP_C1_DEEP_CONTEXT,
            batch_draft_count: None,
            c1_ema: [None; MAX_REQUESTS],
            stats: MtpAcceptanceStats::default(),
            logged_stats: MtpAcceptanceStats::default(),
            timing: MtpRoundTiming::default(),
            live_slots: 0,
            pipeline: MtpPipelineState::default(),
            groups: [None; MAX_REQUESTS],
            draft_sampling: false,
            overlap_mixed_turns: false,
            rebalance_groups: false,
            mtp_tree: MtpTreeConfig::default(),
            pending_slot_tree: std::array::from_fn(|_| None),
            tree_ema: [None; MAX_REQUESTS],
            tree_interval_rounds: 0,
            tree_interval_branch_hits: 0,
        })
    }

    /// Sets the batch-aware `c1` draft count (`--mtp-c1-drafts`, Wave Q27).
    /// Default `None` uses `draft_count` at every concurrency.
    pub fn with_c1_draft_count(mut self, c1_draft_count: Option<usize>) -> Result<Self, String> {
        if let Some(c1) = c1_draft_count {
            let max_supported = self
                .generator
                .max_decode_tokens()
                .min(self.drafter.max_decode_tokens())
                .saturating_sub(1);
            if c1 == 0 || c1 > max_supported {
                return Err(format!(
                    "batched MTP c1 draft count must be in 1..={max_supported}, got {c1}"
                ));
            }
            // Only validate `c1` against `adaptive` when adaptive early-exit
            // actually applies at `batch == 1` (`min_batch == 1`); when
            // `min_batch > 1`, `c1` always drafts fixed `c1` tokens without
            // adaptive stopping, so `c1 < 2` or `c1 < min_drafts` is valid.
            if let Some(adaptive) = self.drafter.adaptive_mtp()
                && adaptive.applies_to_batch(1)
            {
                adaptive.validate(c1).map_err(|error| error.to_string())?;
            }
        }
        self.c1_draft_count = c1_draft_count;
        Ok(self)
    }

    /// Enables or disables pure-host per-request EMA adaptive `c1` draft length
    /// (`--mtp-c1-adaptive-ema`, Wave D10d). Requires `c1_draft_count >= Some(6)`.
    pub fn with_c1_adaptive_ema(mut self, enabled: bool) -> Result<Self, String> {
        if enabled && self.c1_draft_count.is_none_or(|c1| c1 < 6) {
            return Err("--mtp-c1-adaptive-ema requires --mtp-c1-drafts 6 or more".to_owned());
        }
        if enabled && self.c1_deep_drafts.is_some() {
            return Err(
                "--mtp-c1-deep-drafts cannot be combined with --mtp-c1-adaptive-ema".to_owned(),
            );
        }
        self.c1_adaptive_ema = enabled;
        Ok(self)
    }

    /// Sets the deterministic context-position thresholded deep-context solo `c1` draft width
    /// (`--mtp-c1-deep-drafts` / `--mtp-c1-deep-context`, Wave D13b).
    /// When `c1_deep_drafts` is `Some(deep)`, solo `c1` requests whose context position
    /// (`committed_position + 1`) reaches `c1_deep_context` draft `deep` tokens instead of
    /// `c1_draft_count`. Requires `c1_draft_count`, `1 <= deep <= c1_draft_count`,
    /// `c1_deep_context >= 1`, and cannot be combined with `c1_adaptive_ema`.
    pub fn with_c1_deep_drafts(
        mut self,
        c1_deep_drafts: Option<usize>,
        c1_deep_context: usize,
    ) -> Result<Self, String> {
        if let Some(deep) = c1_deep_drafts {
            let Some(c1) = self.c1_draft_count else {
                return Err("--mtp-c1-deep-drafts requires --mtp-c1-drafts".to_owned());
            };
            if deep == 0 || deep > c1 {
                return Err(format!(
                    "--mtp-c1-deep-drafts must be in 1..={c1}, got {deep}"
                ));
            }
            if c1_deep_context == 0 {
                return Err("--mtp-c1-deep-context must be 1 or more".to_owned());
            }
            if self.c1_adaptive_ema {
                return Err(
                    "--mtp-c1-deep-drafts cannot be combined with --mtp-c1-adaptive-ema".to_owned(),
                );
            }
            if let Some(adaptive) = self.drafter.adaptive_mtp()
                && adaptive.applies_to_batch(1)
            {
                adaptive.validate(deep).map_err(|error| error.to_string())?;
            }
        }
        self.c1_deep_drafts = c1_deep_drafts;
        self.c1_deep_context = c1_deep_context;
        Ok(self)
    }

    /// Sets the batch-aware high-concurrency draft width (`--mtp-batch-drafts`, Wave P4a)
    /// applied when `batch.len() >= 4`, leaving `c1` (`c1_draft_count`/`c1_deep_drafts`)
    /// and `batch 2..=3` (`draft_count`) untouched. Default `None`.
    pub fn with_batch_draft_count(
        mut self,
        batch_draft_count: Option<usize>,
    ) -> Result<Self, String> {
        if let Some(batch_d) = batch_draft_count {
            if batch_d == 0 || batch_d > self.draft_count {
                return Err(format!(
                    "--mtp-batch-drafts must be in 1..={}, got {batch_d}",
                    self.draft_count
                ));
            }
            if let Some(adaptive) = self.drafter.adaptive_mtp() {
                adaptive
                    .validate(batch_d)
                    .map_err(|error| error.to_string())?;
            }
        }
        self.batch_draft_count = batch_draft_count;
        Ok(self)
    }

    /// Queries the active solo slot's authoritative context position (`committed_position + 1`,
    /// i.e., committed token count / next token's 0-based position) directly from `generator`.
    fn solo_slot_position(&self, solo_slot_index: Option<usize>) -> usize {
        let rank0_request = solo_slot_index
            .and_then(|idx| self.groups[idx].map(|(request, _)| request))
            .or_else(|| {
                self.groups
                    .iter()
                    .flatten()
                    .next()
                    .map(|(request, _)| *request)
            });
        let Some(request) = rank0_request else {
            return 0;
        };
        self.generator
            .rank0_committed_position(request)
            .ok()
            .map_or(0, |pos| (pos + 1).max(0) as usize)
    }

    /// Active draft width for the next drafting step: `c1_draft_count` (or `c1_deep_drafts`
    /// once solo slot context position `>= c1_deep_context`, or host-EMA bucket when
    /// `--mtp-c1-adaptive-ema` is on) when only one request is live and the batch has
    /// at most one request, otherwise `draft_count`.
    ///
    /// Pipelined invariant: this width ONLY controls the `draft_count` for the NEXT round's
    /// draft launch (`drafter.draft_next_round` / `absorb_prefill`). Any in-flight staged
    /// round always verifies against its own staged `PendingVerify::rows - 1` (`drafts.len()`),
    /// so a policy transition mid-pipeline cannot mismatch in-flight drafted vs verified
    /// token counts.
    fn active_draft_count_for_slots(&self, slots: &[BatchedMtpSlot]) -> usize {
        self.active_draft_count_for(slots.len(), (slots.len() == 1).then(|| slots[0]))
    }

    fn active_draft_count_for(&self, batch_len: usize, solo_slot: Option<BatchedMtpSlot>) -> usize {
        self.active_draft_count_for_index(
            batch_len,
            solo_slot.map(|slot| slot.target.rank0.slot_index()),
        )
    }

    fn active_draft_count_for_index(
        &self,
        batch_len: usize,
        solo_slot_index: Option<usize>,
    ) -> usize {
        if self.live_slots <= 1 && batch_len <= 1 {
            let base = self.c1_draft_count.unwrap_or(self.draft_count);
            if let Some(deep_drafts) = self.c1_deep_drafts {
                if self.solo_slot_position(solo_slot_index) >= self.c1_deep_context {
                    deep_drafts
                } else {
                    base
                }
            } else if self.c1_adaptive_ema {
                let ema = solo_slot_index
                    .and_then(|idx| self.c1_ema[idx])
                    .or_else(|| self.c1_ema.iter().flatten().copied().next())
                    .unwrap_or_else(C1AdaptiveEma::new);
                ema.draft_count(base)
            } else {
                base
            }
        } else if batch_len >= MTP_BATCH_DRAFTS_MIN_BATCH
            && let Some(batch_drafts) = self.batch_draft_count
        {
            batch_drafts
        } else {
            self.draft_count
        }
    }

    #[cfg(test)]
    pub(crate) fn c1_ema_state(&self, slot: BatchedMtpSlot) -> Option<C1AdaptiveEma> {
        self.c1_ema[slot.target.rank0.slot_index()]
    }

    /// Enables or disables confidence-adaptive uniform-batch MTP early-exit
    /// (`--adaptive-mtp`, Unit P13). Default off keeps fixed `draft_count`.
    pub fn with_adaptive_mtp(mut self, config: Option<AdaptiveMtpConfig>) -> Result<Self, String> {
        if let Some(adaptive) = config {
            adaptive
                .validate(self.draft_count)
                .map_err(|error| error.to_string())?;
            if let Some(c1) = self.c1_draft_count
                && adaptive.applies_to_batch(1)
            {
                adaptive.validate(c1).map_err(|error| error.to_string())?;
            }
            if let Some(deep) = self.c1_deep_drafts
                && adaptive.applies_to_batch(1)
            {
                adaptive.validate(deep).map_err(|error| error.to_string())?;
            }
            if let Some(batch_d) = self.batch_draft_count {
                adaptive
                    .validate(batch_d)
                    .map_err(|error| error.to_string())?;
            }
        }
        self.drafter
            .set_adaptive_mtp(config)
            .map_err(|error| error.to_string())?;
        Ok(self)
    }

    /// Enables sampled drafts (`--draft-sampling`). Default off keeps
    /// argmax drafts and the sample-then-compare verify.
    pub fn with_draft_sampling(mut self, enabled: bool) -> Self {
        self.draft_sampling = enabled;
        self
    }

    /// Enables pipelined batched MTP (`--pp-pipeline-mtp`): two
    /// stable request groups alternate across the devices. Default
    /// off keeps `mtp_round` exactly as before.
    pub fn with_pipeline_mtp(mut self, enabled: bool) -> Self {
        self.pipeline
            .set_enabled(enabled)
            .expect("a new backend has no staged group");
        self
    }

    /// Enables cross-GPU mixed prefill+decode turn overlap
    /// (`--overlap-mixed-turns`, Unit P8). Default off.
    pub fn with_overlap_mixed_turns(mut self, enabled: bool) -> Self {
        self.overlap_mixed_turns = enabled;
        self
    }

    /// Enables A/B pipeline group rebalancing at safe round boundaries
    /// (`--rebalance-groups`, Unit P8). Default off.
    pub fn with_rebalance_groups(mut self, enabled: bool) -> Self {
        self.rebalance_groups = enabled;
        self
    }

    /// Enables opt-in 100% lossless M<=8 MTP tree speculation (`--mtp-tree`). Default off.
    pub fn with_mtp_tree(mut self, config: MtpTreeConfig) -> Self {
        self.mtp_tree = config;
        self
    }

    fn observe_tree_ema(
        &mut self,
        slot_idx: usize,
        accepted: usize,
        tree_max_depth: Option<usize>,
    ) {
        if self.mtp_tree.enabled && self.mtp_tree.topology == MtpTreeTopology::Adaptive {
            let thr = self.mtp_tree.branch_threshold;
            let ema = self.tree_ema[slot_idx].get_or_insert_with(|| TreeAdaptiveEma::new(thr));
            ema.observe(accepted, tree_max_depth);
        }
    }

    fn should_draft_tree(&self, slot: BatchedMtpSlot) -> bool {
        if !self.mtp_tree.enabled {
            return false;
        }
        let slot_idx = slot.target.rank0.slot_index();
        match self.mtp_tree.topology {
            MtpTreeTopology::Chain => false,
            MtpTreeTopology::Adaptive => {
                // At deep context (`>= 32k`), `v14`'s `--mtp-c1-deep-drafts 4` already hits
                // `M = 5` with a single-graph 1.53 ms draft; keep deep greedy on that path,
                // and allow deep sampled `Fork5` when opt-in `--mtp-tree-deep-sampled` is on.
                if self.solo_slot_position(Some(slot_idx))
                    >= crate::executor::tree_spec::TREE_DEEP_CONTEXT_THRESHOLD
                    && (!self.mtp_tree.deep_sampled
                        || self.generator.slot_sampling(slot.target).is_none())
                {
                    return false;
                }
                self.tree_ema[slot_idx].is_some_and(|e| e.use_tree())
            }
            _ => true,
        }
    }

    /// Truncates any slot carrying a pending branching tree down to its primary linear
    /// chain (`nodes 1..=primary_len`) and transfers the corresponding branch-0 proposals
    /// back onto `self.drafter`, guaranteeing a 100% lossless `c1 -> c2+` transition.
    /// When multiple requests are active (`inputs.len() > 1 || self.live_slots > 1`),
    /// `primary` is also capped at `self.draft_count` so `DeepAsym` (`primary = 5`) never
    /// exceeds `c1_shared_recurrent_k8`'s `MAX_TOKENS = 5` batched limit.
    fn collapse_pending_trees_for_linear(
        &mut self,
        inputs: &[(BatchedMtpSlot, i64, Vec<i32>)],
    ) -> Vec<(BatchedMtpSlot, i64, Vec<i32>)> {
        let multi_active = inputs.len() > 1 || self.live_slots > 1;
        let max_len = if multi_active {
            self.draft_count
        } else {
            usize::MAX
        };
        let mut out = Vec::with_capacity(inputs.len());
        for (slot, current, drafts) in inputs {
            let idx = slot.target.rank0.slot_index();
            if let Some((tree, tree_props)) = self.pending_slot_tree[idx].take() {
                let primary = tree
                    .primary_chain_draft_len()
                    .min(drafts.len())
                    .min(max_len);
                let linear_props: Vec<Proposal> = tree_props
                    .proposals
                    .get(1..=primary)
                    .unwrap_or(&[])
                    .iter()
                    .filter_map(Clone::clone)
                    .collect();
                if !linear_props.is_empty() {
                    self.drafter.set_proposals(slot.drafter, linear_props);
                }
                out.push((*slot, *current, drafts[..primary].to_vec()));
            } else {
                out.push((*slot, *current, drafts.clone()));
            }
        }
        out
    }

    #[cfg(test)]
    pub(crate) fn set_pipeline_mtp(&mut self, enabled: bool) -> Result<(), ApiError> {
        self.pipeline.set_enabled(enabled)
    }

    /// Live request slots and the size of each pipeline group.
    #[cfg(test)]
    pub(crate) fn request_accounting(&self) -> (usize, [usize; 2]) {
        let mut counts = [0usize; 2];
        for entry in self.groups.iter().flatten() {
            counts[usize::from(entry.1)] += 1;
        }
        (self.live_slots, counts)
    }

    /// The stable pipeline group of a live slot, assigned at admit.
    /// A slot with no entry (backend built before admission tracked
    /// groups cannot happen — every slot comes from `admit`) is
    /// assigned to the smaller group on first sight.
    fn group_of(&mut self, slot: BatchedMtpSlot) -> u8 {
        let index = slot.target.rank0.slot_index();
        if let Some((request, group)) = self.groups[index]
            && request == slot.target.rank0
        {
            return group;
        }
        let group = self.smaller_group();
        self.groups[index] = Some((slot.target.rank0, group));
        group
    }

    fn smaller_group(&self) -> u8 {
        let mut counts = [0usize; 2];
        for entry in self.groups.iter().flatten() {
            counts[usize::from(entry.1)] += 1;
        }
        u8::from(counts[1] < counts[0])
    }

    /// Pairs a fresh target slot with its drafter slot, admitted or
    /// forked alike; a failed drafter half releases the target.
    fn pair(
        &mut self,
        target: BatchedRequest,
        drafter: Result<Request, crate::executor::ExecutorError>,
    ) -> Result<BatchedMtpSlot, ApiError> {
        match drafter {
            Ok(drafter) => Ok(BatchedMtpSlot { target, drafter }),
            Err(error) => {
                let _ = self.generator.release(target);
                Err(ApiError::internal(error.to_string()))
            }
        }
    }

    /// Makes a paired slot a request's: it counts as live and joins a
    /// pipeline group.
    fn enlist(&mut self, slot: BatchedMtpSlot) -> BatchedMtpSlot {
        self.live_slots += 1;
        // Stable pipeline group for the slot's whole life:
        // the smaller group, so joins rebalance the pair.
        let group = self.smaller_group();
        let index = slot.target.rank0.slot_index();
        self.groups[index] = Some((slot.target.rank0, group));
        self.c1_ema[index] = self.c1_adaptive_ema.then(C1AdaptiveEma::new);
        self.pending_slot_tree[index] = None;
        self.tree_ema[index] = None;
        slot
    }

    /// Records a finished pipelined group (timing + acceptance) and
    /// pairs its outcomes with their slots.
    ///
    /// For solo `c1` requests under `--mtp-c1-adaptive-ema`, observes the
    /// verified round's accepted count here so the NEXT draft launch queries
    /// the updated EMA bucket (while any already-drafted in-flight round
    /// continues verifying with its own `PendingVerify` draft count).
    fn finish_pipeline_outcomes(
        &mut self,
        slots: Vec<BatchedMtpSlot>,
        finish: MtpPipelineFinish,
    ) -> Vec<(BatchedMtpSlot, MtpRoundOutcome)> {
        let round_end = std::time::Instant::now();
        self.timing.pipeline_round_ended(
            finish.rank0_wall_seconds + finish.verify_wall_seconds,
            finish.draft_wall_seconds,
            round_end,
            &finish.timing,
        );
        if self.c1_adaptive_ema
            && self.live_slots <= 1
            && slots.len() == 1
            && finish.outcomes.len() == 1
        {
            let idx = slots[0].target.rank0.slot_index();
            self.c1_ema[idx]
                .get_or_insert_with(C1AdaptiveEma::new)
                .observe(finish.outcomes[0].accepted.count);
        }
        let counts: Vec<_> = finish
            .outcomes
            .iter()
            .map(|outcome| {
                (
                    finish.verified_drafts,
                    outcome.accepted.count,
                    outcome.accepted.emitted.len(),
                )
            })
            .collect();
        let outcomes: Vec<_> = slots
            .into_iter()
            .zip(finish.outcomes)
            .zip(finish.next_drafts)
            .map(|((slot, outcome), drafts)| {
                (
                    slot,
                    MtpRoundOutcome {
                        emitted: outcome.accepted.emitted,
                        accepted: outcome.accepted.count,
                        next_drafts: drafts,
                        replaced: outcome.replaced,
                    },
                )
            })
            .collect();
        self.note_acceptance(&counts);
        outcomes
    }

    /// Error cleanup for the pipelined paths: drop the pending group
    /// and resolve every involved target slot on both ranks. The
    /// drafter resolves its own pending steps inside its calls, and
    /// a group that reached its drafter round has no drafter step
    /// pending, so every slot stays releasable.
    fn reset_pipeline_pending(&mut self, extra: &[BatchedMtpSlot]) {
        let mut requests: Vec<BatchedRequest> = extra.iter().map(|slot| slot.target).collect();
        if let Some(pending) = self.pipeline.take_pending() {
            requests.extend(pending.slots.iter().map(|slot| slot.target));
        }
        self.generator.resolve_pending_requests(&requests);
    }

    pub fn stats(&self) -> MtpAcceptanceStats {
        self.stats
    }

    #[cfg(test)]
    pub(crate) fn generator(&self) -> &BatchedGenerator<'ctx, 'ctx> {
        &self.generator
    }

    #[cfg(test)]
    pub(crate) fn drafter(&self) -> &BatchedMtpDrafter<'ctx> {
        &self.drafter
    }
}

fn mtp_absorb<'a>(input: &BatchPrefillInput<'a, BatchedMtpSlot>) -> (PrefillAbsorb, &'a [i64]) {
    (
        PrefillAbsorb {
            drafter: input.slot.drafter,
            next_first: input.next_first,
            want_drafts: input.want_drafts,
        },
        input.token_ids,
    )
}

impl BatchBackend for BatchedMtpBackend<'_> {
    type Slot = BatchedMtpSlot;

    fn slots(&self) -> usize {
        self.generator.slot_count().min(self.drafter.slot_count())
    }

    fn admit(&mut self) -> Result<Self::Slot, ApiError> {
        let internal = |e: crate::executor::ExecutorError| ApiError::internal(e.to_string());
        let target = self.generator.admit().map_err(internal)?;
        let drafter = self.drafter.admit();
        let slot = self.pair(target, drafter)?;
        Ok(self.enlist(slot))
    }

    fn fork(&mut self, source: Self::Slot) -> Result<Self::Slot, ApiError> {
        let slot = self.retain(source)?;
        Ok(self.enlist(slot))
    }

    fn retain(&mut self, source: Self::Slot) -> Result<Self::Slot, ApiError> {
        let internal = |e: crate::executor::ExecutorError| ApiError::internal(e.to_string());
        let target = self.generator.fork(source.target).map_err(internal)?;
        let drafter = self.drafter.fork(source.drafter);
        self.pair(target, drafter)
    }

    fn set_sampling(
        &mut self,
        slot: Self::Slot,
        sampling: Sampling,
        reply_start: usize,
    ) -> Result<(), ApiError> {
        let internal = |e: crate::executor::ExecutorError| ApiError::internal(e.to_string());
        self.generator
            .set_sampling(slot.target, sampling, reply_start)
            .map_err(internal)?;
        if self.draft_sampling {
            self.drafter
                .set_sampling(slot.drafter, sampling)
                .map_err(internal)?;
        }
        Ok(())
    }

    fn prefill_chunk(&mut self, slot: Self::Slot, token_ids: &[i64]) -> Result<i32, ApiError> {
        self.generator
            .prefill_chunk(slot.target, token_ids)
            .map_err(|e| ApiError::internal(e.to_string()))
    }

    fn decode_step(
        &mut self,
        inputs: &[(Self::Slot, i64)],
        forced: &[ForcedRows],
    ) -> Result<Vec<(i32, Option<i32>)>, ApiError> {
        let inputs: Vec<_> = inputs
            .iter()
            .map(|(slot, token)| (slot.target, *token))
            .collect();
        self.generator
            .decode_step(&inputs)
            .map_err(|e| ApiError::internal(e.to_string()))
            .and_then(|next| settle_decoded(next, forced))
    }

    fn release(&mut self, slot: Self::Slot) -> Result<(), ApiError> {
        if self
            .pipeline
            .pending()
            .is_some_and(|pending| pending.slots.contains(&slot))
        {
            return Err(ApiError::internal(
                "cannot release a staged pipelined request before draining it",
            ));
        }
        if self.generator.prefill_staged_contains(slot.target) {
            return Err(ApiError::internal(
                "cannot release a request whose prefill chunk is staged before draining it",
            ));
        }
        // Both releases are attempted even when the first fails; the
        // first error wins (as in `BatchedGenerator::release`).
        // Staged slots are never released; cancel drains first. A
        // finished group's slots may be released while the other
        // group is staged — they have no pending step.
        let target = self.generator.release(slot.target);
        let drafter = self.drafter.release(slot.drafter);
        let index = slot.target.rank0.slot_index();
        // Only a request's slot was enlisted; a retained one leaves the
        // live count and the gap accounting alone.
        if matches!(self.groups[index], Some((request, _)) if request == slot.target.rank0) {
            self.groups[index] = None;
            self.c1_ema[index] = None;
            self.pending_slot_tree[index] = None;
            self.tree_ema[index] = None;
            self.live_slots = self.live_slots.saturating_sub(1);
            if self.live_slots == 0 {
                self.timing.batch_drained();
            }
        }
        target
            .and(drafter)
            .map_err(|e| ApiError::internal(e.to_string()))
    }

    fn draft_count(&self) -> usize {
        self.draft_count
    }

    fn max_draft_count(&self) -> usize {
        self.draft_count
            .max(self.c1_draft_count.unwrap_or(0))
            .max(if self.mtp_tree.enabled {
                MAX_TREE_NODES - 1
            } else {
                0
            })
    }

    fn adaptive_mtp_enabled(&self) -> bool {
        self.drafter.adaptive_mtp().is_some()
    }

    fn variable_draft_lengths(&self) -> bool {
        self.adaptive_mtp_enabled()
            || self.c1_draft_count.is_some_and(|c1| c1 != self.draft_count)
            || self.c1_adaptive_ema
            || self.c1_deep_drafts.is_some()
            || self.mtp_tree.enabled
            || self
                .batch_draft_count
                .is_some_and(|batch_d| batch_d != self.draft_count)
    }

    fn prefill_chunk_mtp(
        &mut self,
        slot: Self::Slot,
        token_ids: &[i64],
        next_first: Option<i64>,
        want_drafts: bool,
    ) -> Result<(i32, Vec<i32>), ApiError> {
        let internal = |e: crate::executor::ExecutorError| ApiError::internal(e.to_string());
        self.generator
            .set_skip_prefill_lm_head(next_first.is_some());
        let chunk = self
            .generator
            .prefill_chunk_mtp(slot.target, token_ids)
            .map_err(internal)?;
        // The token after each chunk row: the rest of the chunk, then
        // the next chunk's first token — or, on the last chunk, the
        // chunk's greedy next token (the serial engine's absorb ids).
        let absorb = PrefillAbsorb {
            drafter: slot.drafter,
            next_first,
            want_drafts,
        };
        let draft_count = self.active_draft_count_for(1, Some(slot));
        let mut drafts = absorb_prefill(
            &mut self.drafter,
            false,
            &[(absorb, token_ids)],
            std::slice::from_ref(&chunk),
            draft_count,
        )
        .map_err(internal)?;
        Ok((chunk.next_token, drafts.pop().expect("one absorbed chunk")))
    }

    fn prefill_chunks(
        &mut self,
        inputs: &[BatchPrefillInput<'_, Self::Slot>],
    ) -> Result<Vec<BatchPrefillOutcome>, ApiError> {
        let internal = |e: crate::executor::ExecutorError| ApiError::internal(e.to_string());
        self.generator.set_skip_prefill_lm_head(
            !inputs.is_empty() && inputs.iter().all(|i| i.next_first.is_some()),
        );
        let target_chunks: Vec<_> = inputs
            .iter()
            .map(|input| (input.slot.target, input.token_ids))
            .collect();
        let chunks = self
            .generator
            .prefill_chunks_mtp(&target_chunks)
            .map_err(internal)?;
        let absorbs: Vec<_> = inputs.iter().map(mtp_absorb).collect();
        let draft_count =
            self.active_draft_count_for(inputs.len(), (inputs.len() == 1).then(|| inputs[0].slot));
        let drafts = absorb_prefill(&mut self.drafter, true, &absorbs, &chunks, draft_count)
            .map_err(internal)?;
        Ok(chunks
            .into_iter()
            .zip(drafts)
            .map(|(chunk, drafts)| BatchPrefillOutcome {
                next_token: chunk.next_token,
                drafts,
            })
            .collect())
    }

    fn prefill_overlap_enabled(&self) -> bool {
        self.generator.overlap_prefill()
    }

    fn prefill_staged(&self) -> bool {
        self.generator.prefill_staged()
    }

    fn prefill_overlapped(
        &mut self,
        inputs: &[BatchPrefillInput<'_, Self::Slot>],
        flattened: bool,
    ) -> Result<(), ApiError> {
        BatchBackend::prefill_overlapped_with_hint(self, inputs, flattened, None)
    }

    fn prefill_overlapped_with_hint(
        &mut self,
        inputs: &[BatchPrefillInput<'_, Self::Slot>],
        flattened: bool,
        next_chunk_hint: Option<(Self::Slot, &[i64])>,
    ) -> Result<(), ApiError> {
        // The two stages exclude each other: each would step the other's
        // staged slots' executors out of order.
        if self.pipeline.pending().is_some() {
            return Err(ApiError::internal(
                "an overlapped prefill step needs the staged pipelined MTP group drained first",
            ));
        }
        let steps: Vec<_> = inputs
            .iter()
            .map(|input| PrefillStepInput {
                request: input.slot.target,
                token_ids: input.token_ids,
                absorb: Some(mtp_absorb(input).0),
                skip_lm_head: input.next_first.is_some(),
            })
            .collect();
        let draft_count =
            self.active_draft_count_for(inputs.len(), (inputs.len() == 1).then(|| inputs[0].slot));
        self.generator
            .prefill_overlapped_with_hint(
                Some(&mut self.drafter),
                &steps,
                flattened,
                draft_count,
                next_chunk_hint.map(|(slot, ids)| (slot.target, ids)),
            )
            .map_err(|e| ApiError::internal(e.to_string()))
    }

    fn prefill_drain(&mut self) -> Result<Vec<BatchPrefillOutcome>, ApiError> {
        let solo_index = (self.live_slots == 1)
            .then(|| {
                self.groups
                    .iter()
                    .flatten()
                    .next()
                    .map(|(request, _)| request.slot_index())
            })
            .flatten();
        let draft_count = self.active_draft_count_for_index(self.live_slots, solo_index);
        self.generator
            .prefill_drain(Some(&mut self.drafter), draft_count)
            .map(prefill_outcomes)
            .map_err(|e| ApiError::internal(e.to_string()))
    }

    fn prefill_overlapped_with_mtp_finish(
        &mut self,
        inputs: &[BatchPrefillInput<'_, Self::Slot>],
        flattened: bool,
    ) -> Result<Vec<(Self::Slot, MtpRoundOutcome)>, ApiError> {
        if !self.overlap_mixed_turns {
            return Err(ApiError::internal(
                "mixed prefill+MTP overlap called while --overlap-mixed-turns is disabled",
            ));
        }
        let Some(pending) = self.pipeline.take_pending() else {
            return Err(ApiError::internal(
                "mixed prefill+MTP overlap needs a staged MTP batch",
            ));
        };
        let finish_slots = pending.slots.clone();
        let finish_drafter_slots: Vec<_> = finish_slots.iter().map(|slot| slot.drafter).collect();
        let steps: Vec<_> = inputs
            .iter()
            .map(|input| PrefillStepInput {
                request: input.slot.target,
                token_ids: input.token_ids,
                absorb: Some(mtp_absorb(input).0),
                skip_lm_head: input.next_first.is_some(),
            })
            .collect();
        let started = std::time::Instant::now();
        self.timing.round_started(started);
        let draft_count = self.active_draft_count_for_slots(&finish_slots);
        match self
            .generator
            .prefill_stage_overlapped_with_verify_finish_with_stop(
                &mut self.drafter,
                pending.verify,
                &finish_drafter_slots,
                &steps,
                flattened,
                draft_count,
                pending.draft_stop,
            ) {
            Ok((finish, step_timing)) => {
                self.timing.pipeline_step_ended(&step_timing);
                Ok(self.finish_pipeline_outcomes(finish_slots, finish))
            }
            Err(error) => {
                let mut involved = finish_slots;
                involved.extend(inputs.iter().map(|input| input.slot));
                self.reset_pipeline_pending(&involved);
                Err(ApiError::internal(error.to_string()))
            }
        }
    }

    fn mtp_stage_overlapped_with_prefill_finish(
        &mut self,
        inputs: &[(Self::Slot, i64, Vec<i32>)],
        forced: &[ForcedRows],
    ) -> Result<(), ApiError> {
        self.mtp_stage_overlapped_with_prefill_finish_with_stop(
            inputs,
            forced,
            &MtpDraftStop::default(),
        )
    }

    fn mtp_stage_overlapped_with_prefill_finish_with_stop(
        &mut self,
        inputs: &[(Self::Slot, i64, Vec<i32>)],
        forced: &[ForcedRows],
        draft_stop: &MtpDraftStop,
    ) -> Result<(), ApiError> {
        if !self.overlap_mixed_turns {
            return Err(ApiError::internal(
                "mixed MTP+prefill overlap called while --overlap-mixed-turns is disabled",
            ));
        }
        if inputs.is_empty() {
            return Err(ApiError::internal(
                "mixed MTP+prefill overlap needs at least one decode input",
            ));
        }
        if !forced.is_empty() && forced.len() != inputs.len() {
            return Err(ApiError::internal(
                "mixed MTP+prefill overlap needs forced rows for every input or for none",
            ));
        }
        if self.pipeline.pending().is_some() {
            return Err(ApiError::internal(
                "cannot stage a mixed MTP batch while another MTP batch is staged",
            ));
        }
        let collapsed_inputs;
        let effective_inputs = if self.mtp_tree.enabled {
            collapsed_inputs = self.collapse_pending_trees_for_linear(inputs);
            collapsed_inputs.as_slice()
        } else {
            inputs
        };
        let (verify_inputs, verify_forced) =
            normalize_verify_batch(effective_inputs, forced, self.variable_draft_lengths());
        let slots: Vec<_> = inputs.iter().map(|(slot, _, _)| *slot).collect();
        let started = std::time::Instant::now();
        self.timing.round_started(started);
        let draft_count =
            self.active_draft_count_for(inputs.len(), (inputs.len() == 1).then(|| inputs[0].0));
        match self.generator.verify_stage_overlapped_with_prefill_finish(
            Some(&mut self.drafter),
            &verify_inputs,
            &verify_forced,
            draft_count,
        ) {
            Ok((verify, _prefill_outcomes)) => {
                if let Err(error) = self.pipeline.stage(PendingMtpGroup {
                    group: None,
                    slots: slots.clone(),
                    inputs: inputs
                        .iter()
                        .map(|(_, current, drafts)| (*current, drafts.clone()))
                        .collect(),
                    draft_stop: draft_stop.clone(),
                    verify,
                }) {
                    self.reset_pipeline_pending(&slots);
                    return Err(error);
                }
                self.timing.fill_staged();
                Ok(())
            }
            Err(error) => {
                self.reset_pipeline_pending(&slots);
                Err(ApiError::internal(error.to_string()))
            }
        }
    }

    fn mtp_round(
        &mut self,
        inputs: &[(Self::Slot, i64, Vec<i32>)],
        forced: &[ForcedRows],
    ) -> Result<Vec<MtpRoundOutcome>, ApiError> {
        self.mtp_round_with_stop(inputs, forced, &MtpDraftStop::default())
    }

    fn mtp_round_with_stop(
        &mut self,
        inputs: &[(Self::Slot, i64, Vec<i32>)],
        forced: &[ForcedRows],
        draft_stop: &MtpDraftStop,
    ) -> Result<Vec<MtpRoundOutcome>, ApiError> {
        let internal = |e: crate::executor::ExecutorError| ApiError::internal(e.to_string());
        // Opt-in solo (`batch == 1`) 100% lossless M<=8 MTP tree verify + draft path.
        if self.mtp_tree.enabled
            && inputs.len() == 1
            && !draft_stop.forbid_tree_verify
            && forced.iter().all(|rows| rows.is_empty())
        {
            let (slot, current, drafts) = &inputs[0];
            let slot_idx = slot.target.rank0.slot_index();
            let pending_tree = self.pending_slot_tree[slot_idx].take();
            if let Some((tree, ref tree_props)) = pending_tree
                && !tree.is_linear_chain()
                && drafts.len() + 1 == tree.len
            {
                let verify_started = std::time::Instant::now();
                self.timing.round_started(verify_started);
                let fast_commit = self.generator.fast_commit();
                let (outcome, multi, mut verify_timing) = self
                    .generator
                    .verify_tree_step_timed(
                        slot.target,
                        *current,
                        drafts,
                        tree,
                        Some(tree_props),
                        fast_commit,
                    )
                    .map_err(internal)?;
                let draft_started = std::time::Instant::now();
                let needs_draft = !draft_stop.finishes(0, &outcome.emitted_tokens);
                if self.c1_adaptive_ema && self.live_slots <= 1 {
                    let ema = self.c1_ema[slot_idx].get_or_insert_with(C1AdaptiveEma::new);
                    ema.observe(outcome.accepted_drafts);
                }
                if self.live_slots <= 1 {
                    self.observe_tree_ema(
                        slot_idx,
                        outcome.accepted_drafts,
                        Some(tree.max_depth()),
                    );
                }
                let draft_count = self.active_draft_count_for(1, Some(*slot));
                let mut next_drafts = Vec::new();
                let mut deferred_commit_r0_seconds = 0.0f64;
                if needs_draft {
                    if let Some(ev) = self.generator.take_rank1_streams_compact_event() {
                        self.drafter.wait_stream_event_raw(ev).map_err(internal)?;
                    }
                    let prefetcher = self.generator.rank0_ple_prefetcher();
                    let prefetch_ctx_bonus = if let Some(prefetcher) = &prefetcher {
                        let next_ctx = self
                            .generator
                            .rank0_ngram_context(slot.target)
                            .map_err(internal)?;
                        let bonus = i64::from(*outcome.emitted_tokens.last().expect("bonus"));
                        prefetcher.prefetch_async(vec![PrefetchRequest {
                            context: next_ctx.to_vec(),
                            tokens: vec![bonus],
                        }]);
                        Some((next_ctx, bonus))
                    } else {
                        None
                    };
                    let mut on_tree_draft =
                        |_req: crate::executor::Request, branch_drafts: &[i32]| {
                            if let (Some(prefetcher), Some((next_ctx, bonus))) =
                                (&prefetcher, prefetch_ctx_bonus)
                            {
                                let mut tokens = Vec::with_capacity(1 + branch_drafts.len());
                                tokens.push(bonus);
                                tokens.extend(branch_drafts.iter().map(|&id| i64::from(id)));
                                prefetcher.prefetch_async(vec![PrefetchRequest {
                                    context: next_ctx.to_vec(),
                                    tokens,
                                }]);
                            }
                        };
                    let draft_as_tree = self.live_slots <= 1
                        && !draft_stop.forbid_tree_verify
                        && self.should_draft_tree(*slot);
                    let (rank1, mut commit) = self.generator.draft_ranks();
                    let mut flush_r0 = || -> Result<(), crate::executor::ExecutorError> {
                        deferred_commit_r0_seconds += commit()?;
                        Ok(())
                    };
                    if draft_as_tree {
                        let emitted_i64: Vec<i64> = outcome
                            .emitted_tokens
                            .iter()
                            .map(|&id| i64::from(id))
                            .collect();
                        let draft_res = self.drafter.draft_tree_round_with_hooks(
                            slot.drafter,
                            &emitted_i64,
                            rank1.slot_sampler(slot.target.rank1),
                            multi,
                            draft_count,
                            &mut on_tree_draft,
                            &mut flush_r0,
                        );
                        let tail_flush = commit();
                        verify_timing.commit_rank0_seconds += deferred_commit_r0_seconds;
                        if let Ok(extra) = tail_flush {
                            verify_timing.commit_rank0_seconds += extra;
                        }
                        let (drafted, next_tree, next_props) = draft_res.map_err(internal)?;
                        tail_flush.map_err(internal)?;
                        if let Some(props) = next_props {
                            self.pending_slot_tree[slot_idx] = Some((next_tree, props));
                        }
                        next_drafts = drafted;
                    } else {
                        // Switch back to linear drafts (a peer joined, EMA crossed exit
                        // threshold, context reached >= 32k, or tree verify is forbidden near
                        // a forced-row boundary).
                        let accepted_linear = Accepted {
                            count: outcome.accepted_drafts,
                            bonus: *outcome.emitted_tokens.last().expect("bonus"),
                            emitted: outcome.emitted_tokens.clone(),
                        };
                        let accepted_branch_drafts = &outcome.committed_tokens[1..];
                        let draft_res = self.drafter.draft_next_round_with_hooks(
                            &[DraftNextInput {
                                request: slot.drafter,
                                accepted: &accepted_linear,
                                drafts: accepted_branch_drafts,
                                verify_multi: multi,
                            }],
                            draft_count,
                            &mut on_tree_draft,
                            &mut flush_r0,
                        );
                        let tail_flush = commit();
                        verify_timing.commit_rank0_seconds += deferred_commit_r0_seconds;
                        if let Ok(extra) = tail_flush {
                            verify_timing.commit_rank0_seconds += extra;
                        }
                        let mut active = draft_res.map_err(internal)?;
                        tail_flush.map_err(internal)?;
                        next_drafts = active.pop().unwrap_or_default();
                    }
                } else {
                    verify_timing.commit_rank0_seconds += self
                        .generator
                        .flush_deferred_rank0_commit()
                        .map_err(internal)?;
                }
                let round_end = std::time::Instant::now();
                self.timing
                    .round_ended(verify_started, draft_started, round_end, &verify_timing);
                self.tree_interval_rounds += 1;
                if outcome
                    .accepted_path
                    .iter()
                    .enumerate()
                    .any(|(depth, &node)| node != depth)
                {
                    self.tree_interval_branch_hits += 1;
                }
                self.note_acceptance(&[(
                    drafts.len(),
                    outcome.accepted_drafts,
                    outcome.emitted_tokens.len(),
                )]);
                return Ok(vec![MtpRoundOutcome {
                    emitted: outcome.emitted_tokens,
                    accepted: outcome.accepted_drafts,
                    next_drafts,
                    replaced: Vec::new(),
                }]);
            }
            // Restore if it did not match (will be safely collapsed below if non-empty).
            self.pending_slot_tree[slot_idx] = pending_tree;
        }

        let collapsed_inputs;
        let effective_inputs = if self.mtp_tree.enabled {
            collapsed_inputs = self.collapse_pending_trees_for_linear(inputs);
            collapsed_inputs.as_slice()
        } else {
            inputs
        };
        let variable = self.variable_draft_lengths();
        let (verify_inputs, verify_forced) =
            normalize_verify_batch(effective_inputs, forced, variable);
        let verified_drafts = verify_inputs.first().map_or(0, |(_, _, d)| d.len());
        // The proposals behind each request's drafts go to its verify rows
        // (empty unless `--draft-sampling` drew them).
        for (slot, _, _) in effective_inputs {
            let mut proposals = self.drafter.take_proposals(slot.drafter);
            if variable {
                proposals.truncate(verified_drafts);
            }
            self.generator
                .set_draft_proposals(slot.target, proposals)
                .map_err(internal)?;
        }
        let verify_started = std::time::Instant::now();
        self.timing.round_started(verify_started);
        let fast_commit = self.generator.fast_commit();
        let (verified, mut verify_timing) = if fast_commit {
            self.generator
                .verify_step_timed_defer_rank0(&verify_inputs, &verify_forced)
                .map_err(internal)?
        } else {
            self.generator
                .verify_step_timed(&verify_inputs, &verify_forced)
                .map_err(internal)?
        };
        let draft_started = std::time::Instant::now();
        let needs_draft: Vec<bool> = verified
            .iter()
            .enumerate()
            .map(|(index, outcome)| !draft_stop.finishes(index, &outcome.accepted.emitted))
            .collect();
        let mut active_indices = Vec::with_capacity(effective_inputs.len());
        let mut next_inputs = Vec::with_capacity(effective_inputs.len());
        for (index, (((slot, _, _), (_, _, drafts)), outcome)) in effective_inputs
            .iter()
            .zip(&verify_inputs)
            .zip(&verified)
            .enumerate()
        {
            if !needs_draft[index] {
                continue;
            }
            active_indices.push(index);
            next_inputs.push(DraftNextInput {
                request: slot.drafter,
                accepted: &outcome.accepted,
                drafts,
                verify_multi: outcome.multi,
            });
        }
        if self.c1_adaptive_ema && self.live_slots <= 1 && effective_inputs.len() == 1 {
            let idx = effective_inputs[0].0.target.rank0.slot_index();
            let ema = self.c1_ema[idx].get_or_insert_with(C1AdaptiveEma::new);
            ema.observe(verified[0].accepted.count);
        }
        if self.mtp_tree.enabled && self.live_slots <= 1 && effective_inputs.len() == 1 {
            let idx = effective_inputs[0].0.target.rank0.slot_index();
            self.observe_tree_ema(idx, verified[0].accepted.count, None);
        }
        let draft_count = self.active_draft_count_for(
            effective_inputs.len(),
            (effective_inputs.len() == 1).then(|| effective_inputs[0].0),
        );
        let mut next_drafts = vec![Vec::new(); effective_inputs.len()];
        let mut deferred_commit_r0_seconds = 0.0f64;
        if !next_inputs.is_empty() {
            // When `--mtp-tree` is enabled and we are solo `c1` (`live_slots <= 1`), draft the
            // next round as an M<=8 tree only when the active policy requests tree drafting;
            // high-acceptance `adaptive` rounds stay on `v14`'s `--mtp-single-graph` fast path.
            if self.mtp_tree.enabled
                && effective_inputs.len() == 1
                && self.live_slots <= 1
                && !draft_stop.forbid_tree_verify
                && self.should_draft_tree(effective_inputs[0].0)
            {
                let slot = effective_inputs[0].0;
                let slot_idx = slot.target.rank0.slot_index();
                let outcome = &verified[0];
                let prefetcher = self.generator.rank0_ple_prefetcher();
                let prefetch_ctx_bonus = if let Some(prefetcher) = &prefetcher {
                    let next_ctx = self
                        .generator
                        .rank0_ngram_context(slot.target)
                        .map_err(internal)?;
                    let bonus = i64::from(outcome.accepted.bonus);
                    prefetcher.prefetch_async(vec![PrefetchRequest {
                        context: next_ctx.to_vec(),
                        tokens: vec![bonus],
                    }]);
                    Some((next_ctx, bonus))
                } else {
                    None
                };
                let mut on_tree_draft = |_req: crate::executor::Request, branch_drafts: &[i32]| {
                    if let (Some(prefetcher), Some((next_ctx, bonus))) =
                        (&prefetcher, prefetch_ctx_bonus)
                    {
                        let mut tokens = Vec::with_capacity(1 + branch_drafts.len());
                        tokens.push(bonus);
                        tokens.extend(branch_drafts.iter().map(|&id| i64::from(id)));
                        prefetcher.prefetch_async(vec![PrefetchRequest {
                            context: next_ctx.to_vec(),
                            tokens,
                        }]);
                    }
                };
                let emitted_i64: Vec<i64> = outcome
                    .accepted
                    .emitted
                    .iter()
                    .map(|&id| i64::from(id))
                    .collect();
                let (rank1, mut commit) = self.generator.draft_ranks();
                let mut flush_r0 = || -> Result<(), crate::executor::ExecutorError> {
                    deferred_commit_r0_seconds += commit()?;
                    Ok(())
                };
                let multi_prefix = outcome.multi.prefix(emitted_i64.len()).ok_or_else(|| {
                    ApiError::internal("missing verify multi rows for tree draft")
                })?;
                let draft_res = self.drafter.draft_tree_round_with_hooks(
                    slot.drafter,
                    &emitted_i64,
                    rank1.slot_sampler(slot.target.rank1),
                    multi_prefix,
                    draft_count,
                    &mut on_tree_draft,
                    &mut flush_r0,
                );
                let tail_flush = commit();
                verify_timing.commit_rank0_seconds += deferred_commit_r0_seconds;
                if let Ok(extra) = tail_flush {
                    verify_timing.commit_rank0_seconds += extra;
                }
                let (drafted, next_tree, next_props) = draft_res.map_err(internal)?;
                tail_flush.map_err(internal)?;
                if let Some(props) = next_props {
                    self.pending_slot_tree[slot_idx] = Some((next_tree, props));
                }
                next_drafts[0] = drafted;
            } else {
                // Default mode skips synchronous rank-0 prefetch here (measured on SM80 Unit NNN,
                // serial madvise hints added ~1.8 ms to the draft phase). When `--fast-ple-stage`
                // is enabled, submit non-blocking prefetch jobs to the background 2-thread pool.
                let prefetcher = self.generator.rank0_ple_prefetcher();
                let draft_result = if let Some(prefetcher) = prefetcher {
                    let mut slot_contexts = Vec::with_capacity(next_inputs.len());
                    let mut bonus_items = Vec::with_capacity(next_inputs.len());
                    for (index, ((slot, _, _), outcome)) in
                        effective_inputs.iter().zip(&verified).enumerate()
                    {
                        if !needs_draft[index] {
                            continue;
                        }
                        let next_ctx = self
                            .generator
                            .rank0_ngram_context(slot.target)
                            .map_err(internal)?;
                        let bonus = i64::from(outcome.accepted.bonus);
                        slot_contexts.push((slot.drafter, next_ctx, bonus));
                        bonus_items.push(PrefetchRequest {
                            context: next_ctx.to_vec(),
                            tokens: vec![bonus],
                        });
                    }
                    if !bonus_items.is_empty() {
                        prefetcher.prefetch_async(bonus_items);
                    }
                    let mut flush_r0 = || -> Result<(), crate::executor::ExecutorError> {
                        deferred_commit_r0_seconds +=
                            self.generator.flush_deferred_rank0_commit()?;
                        Ok(())
                    };
                    draft_with_async_prefetch_and_post_launch(
                        &mut self.drafter,
                        &next_inputs,
                        draft_count,
                        &prefetcher,
                        &slot_contexts,
                        &mut flush_r0,
                    )
                } else {
                    let mut flush_r0 = || -> Result<(), crate::executor::ExecutorError> {
                        deferred_commit_r0_seconds +=
                            self.generator.flush_deferred_rank0_commit()?;
                        Ok(())
                    };
                    self.drafter.draft_next_round_with_hooks(
                        &next_inputs,
                        draft_count,
                        &mut |_, _| {},
                        &mut flush_r0,
                    )
                };
                let tail_flush = self.generator.flush_deferred_rank0_commit();
                verify_timing.commit_rank0_seconds += deferred_commit_r0_seconds;
                if let Ok(extra) = tail_flush {
                    verify_timing.commit_rank0_seconds += extra;
                }
                let active_drafts = draft_result.map_err(internal)?;
                tail_flush.map_err(internal)?;
                for (index, drafts) in active_indices.into_iter().zip(active_drafts) {
                    next_drafts[index] = drafts;
                }
            }
        } else {
            verify_timing.commit_rank0_seconds += self
                .generator
                .flush_deferred_rank0_commit()
                .map_err(internal)?;
        }
        let round_end = std::time::Instant::now();
        self.timing
            .round_ended(verify_started, draft_started, round_end, &verify_timing);
        let counts: Vec<_> = verify_inputs
            .iter()
            .zip(&verified)
            .map(|((_, _, drafts), outcome)| {
                (
                    drafts.len(),
                    outcome.accepted.count,
                    outcome.accepted.emitted.len(),
                )
            })
            .collect();
        let outcomes: Vec<_> = verified
            .into_iter()
            .zip(next_drafts)
            .map(|(outcome, drafts)| MtpRoundOutcome {
                emitted: outcome.accepted.emitted,
                accepted: outcome.accepted.count,
                next_drafts: drafts,
                replaced: outcome.replaced,
            })
            .collect();
        self.note_acceptance(&counts);
        Ok(outcomes)
    }

    fn mtp_pipeline_enabled(&self) -> bool {
        self.pipeline.enabled()
    }

    fn mtp_pipeline_pending(&self) -> bool {
        self.pipeline.pending().is_some()
    }

    fn mtp_pipeline_pending_contains(&self, slot: Self::Slot) -> bool {
        self.pipeline
            .pending()
            .is_some_and(|pending| pending.slots.contains(&slot))
    }

    fn mtp_round_pipelined(
        &mut self,
        inputs: &[(Self::Slot, i64, Vec<i32>)],
        forced: &[ForcedRows],
    ) -> Result<Vec<(Self::Slot, MtpRoundOutcome)>, ApiError> {
        self.mtp_round_pipelined_with_stop(inputs, forced, &MtpDraftStop::default())
    }

    fn mtp_round_pipelined_with_stop(
        &mut self,
        inputs: &[(Self::Slot, i64, Vec<i32>)],
        forced: &[ForcedRows],
        draft_stop: &MtpDraftStop,
    ) -> Result<Vec<(Self::Slot, MtpRoundOutcome)>, ApiError> {
        let internal = |e: crate::executor::ExecutorError| ApiError::internal(e.to_string());
        if !self.pipeline.enabled() {
            return Err(ApiError::internal(
                "pipelined MTP round called while pipelining is disabled",
            ));
        }
        if inputs.is_empty() {
            return Err(ApiError::internal(
                "pipelined MTP round needs at least one input",
            ));
        }
        // The groups below take their rows by input index.
        if !forced.is_empty() && forced.len() != inputs.len() {
            return Err(ApiError::internal(
                "pipelined MTP round needs forced rows for every input or for none",
            ));
        }
        // With one live request there is no second PP group to overlap. Finish
        // immediately, preserving ordinary pipeline staging as soon as a peer joins.
        if should_bypass_pipeline_for_solo(
            self.pipeline.pending().is_some(),
            inputs.len(),
            self.live_slots,
        ) {
            let slot = inputs[0].0;
            let mut outcomes = self.mtp_round_with_stop(inputs, forced, draft_stop)?;
            let outcome = outcomes
                .pop()
                .ok_or_else(|| ApiError::internal("solo MTP round returned no outcome"))?;
            return Ok(vec![(slot, outcome)]);
        }
        // Partition by stable group, preserving scheduler order
        // within each group (the group steps as its own flattened
        // batch, exactly like an unpipelined call over those slots).
        let mut by_group = [MtpGroupInputs::default(), MtpGroupInputs::default()];
        for (index, (slot, current, drafts)) in inputs.iter().enumerate() {
            let group = &mut by_group[usize::from(self.group_of(*slot))];
            group.inputs.push((*slot, *current, drafts.clone()));
            if !forced.is_empty() {
                group.forced.push(forced_rows_of(forced, index).to_vec());
            }
            if let Some(&rem) = draft_stop.remaining.get(index) {
                group.remaining.push(rem);
            }
        }
        let started = std::time::Instant::now();
        self.timing.round_started(started);
        let Some(pending) = self.pipeline.take_pending() else {
            // Rebalance A/B groups at safe round boundaries (nothing staged)
            // when `--rebalance-groups` is enabled and `|len(A) - len(B)| >= 2`.
            if self.rebalance_groups {
                let len0 = by_group[0].inputs.len();
                let len1 = by_group[1].inputs.len();
                let (from, to) = if len0 > len1 { (0, 1) } else { (1, 0) };
                let move_count =
                    rebalance_move_count(by_group[from].inputs.len(), by_group[to].inputs.len());
                if move_count > 0 {
                    let split_at = by_group[from].inputs.len() - move_count;
                    for (slot, _, _) in &by_group[from].inputs[split_at..] {
                        self.groups[slot.target.rank0.slot_index()] =
                            Some((slot.target.rank0, to as u8));
                    }
                    // Rebuild both groups in `inputs` order so a staged group's
                    // slot order matches the positional snapshot check on the
                    // next call.
                    by_group = [MtpGroupInputs::default(), MtpGroupInputs::default()];
                    for (index, (slot, current, drafts)) in inputs.iter().enumerate() {
                        let group = &mut by_group[usize::from(self.group_of(*slot))];
                        group.inputs.push((*slot, *current, drafts.clone()));
                        if !forced.is_empty() {
                            group.forced.push(forced_rows_of(forced, index).to_vec());
                        }
                        if let Some(&rem) = draft_stop.remaining.get(index) {
                            group.remaining.push(rem);
                        }
                    }
                }
            }
            // Pipeline fill: stage one present group on rank 0; its
            // outcomes land on the next call. Fills alternate the
            // preferred group, so a fill after a drain does not
            // always re-stage group 0.
            let preferred = self.pipeline.next_fill_group();
            let group = if by_group[usize::from(preferred)].inputs.is_empty() {
                1 - preferred
            } else {
                preferred
            };
            self.pipeline.set_next_fill_group(1 - group);
            let MtpGroupInputs {
                inputs: start,
                forced: start_forced,
                remaining: start_remaining,
            } = std::mem::take(&mut by_group[usize::from(group)]);
            let verify_start;
            let effective_start = if self.mtp_tree.enabled {
                verify_start = self.collapse_pending_trees_for_linear(&start);
                verify_start.as_slice()
            } else {
                start.as_slice()
            };
            let (verify_inputs, verify_forced) = normalize_verify_batch(
                effective_start,
                &start_forced,
                self.variable_draft_lengths(),
            );
            return match self
                .generator
                .verify_rank0_stage(&verify_inputs, &verify_forced)
            {
                Ok(verify) => {
                    self.pipeline.stage(PendingMtpGroup {
                        group: Some(group),
                        slots: start.iter().map(|(slot, _, _)| *slot).collect(),
                        inputs: start
                            .into_iter()
                            .map(|(_, current, drafts)| (current, drafts))
                            .collect(),
                        draft_stop: MtpDraftStop {
                            remaining: start_remaining,
                            eos_ids: draft_stop.eos_ids.clone(),
                            forbid_tree_verify: draft_stop.forbid_tree_verify,
                        },
                        verify,
                    })?;
                    self.timing.fill_staged();
                    Ok(Vec::new())
                }
                Err(error) => Err(internal(error)),
            };
        };
        let Some(pending_group) = pending.group else {
            // A mixed-turn full-decode batch stayed staged after prefill ended
            // (e.g. the last prefiller was cancelled): validate its snapshot
            // and finish it serially, returning the pipeline to Ready.
            let snapshot_ok = pending.slots.iter().zip(&pending.inputs).all(
                |(staged, (staged_current, staged_drafts))| {
                    inputs
                        .iter()
                        .find(|(slot, _, _)| slot == staged)
                        .is_some_and(|(_, current, drafts)| {
                            current == staged_current && drafts == staged_drafts
                        })
                },
            );
            if !snapshot_ok {
                self.pipeline.stage(pending)?;
                self.reset_pipeline_pending(&[]);
                return Err(ApiError::internal(
                    "pipelined MTP inputs changed for a staged request",
                ));
            }
            let finish_slots = pending.slots.clone();
            let finish_drafter_slots: Vec<_> =
                finish_slots.iter().map(|slot| slot.drafter).collect();
            let draft_count = self.active_draft_count_for_slots(&finish_slots);
            return match self.generator.verify_finish_pending_with_stop(
                &mut self.drafter,
                pending.verify,
                &finish_drafter_slots,
                draft_count,
                pending.draft_stop,
            ) {
                Ok(finish) => Ok(self.finish_pipeline_outcomes(finish_slots, finish)),
                Err(error) => Err(internal(error)),
            };
        };
        // The pending group's slots must be re-presented with the
        // exact inputs their staged step consumed; the scheduler
        // never touches a staged request's current token or drafts,
        // so a mismatch is a scheduler bug, never a new round.
        let presented = &by_group[usize::from(pending_group)].inputs;
        let snapshot_ok = presented.len() == pending.slots.len()
            && presented
                .iter()
                .zip(&pending.slots)
                .zip(&pending.inputs)
                .all(
                    |(((slot, current, drafts), staged), (staged_current, staged_drafts))| {
                        slot == staged && current == staged_current && drafts == staged_drafts
                    },
                );
        if !snapshot_ok {
            self.pipeline.stage(pending)?;
            self.reset_pipeline_pending(&[]);
            return Err(ApiError::internal(
                "pipelined MTP inputs changed for a staged request",
            ));
        }
        let finish_slots = pending.slots.clone();
        let finish_drafter_slots: Vec<_> = finish_slots.iter().map(|slot| slot.drafter).collect();
        let MtpGroupInputs {
            inputs: mut start,
            forced: mut start_forced,
            remaining: mut start_remaining,
        } = std::mem::take(&mut by_group[usize::from(1 - pending_group)]);
        if self.rebalance_groups {
            // Only idle slots in `start` may move; staged slots in `pending`
            // are never moved. Moved slots stay idle for this half-step and
            // join `pending_group` on the next round.
            let move_count = rebalance_move_count(start.len(), pending.slots.len());
            if move_count > 0 {
                let split_at = start.len() - move_count;
                for (slot, _, _) in start.drain(split_at..) {
                    self.groups[slot.target.rank0.slot_index()] =
                        Some((slot.target.rank0, pending_group));
                }
                if !start_forced.is_empty() {
                    start_forced.truncate(split_at);
                }
                if !start_remaining.is_empty() {
                    start_remaining.truncate(split_at);
                }
            }
        }
        if start.is_empty() {
            // Only the staged group is decoding: finish it serially
            // (no overlap partner this call).
            let draft_count = self.active_draft_count_for_slots(&finish_slots);
            return match self.generator.verify_finish_pending_with_stop(
                &mut self.drafter,
                pending.verify,
                &finish_drafter_slots,
                draft_count,
                pending.draft_stop,
            ) {
                Ok(finish) => Ok(self.finish_pipeline_outcomes(finish_slots, finish)),
                Err(error) => Err(internal(error)),
            };
        }
        let verify_start;
        let effective_start = if self.mtp_tree.enabled {
            verify_start = self.collapse_pending_trees_for_linear(&start);
            verify_start.as_slice()
        } else {
            start.as_slice()
        };
        let (start_inputs, start_verify_forced) = normalize_verify_batch(
            effective_start,
            &start_forced,
            self.variable_draft_lengths(),
        );
        let start_slots: Vec<_> = start.iter().map(|(slot, _, _)| *slot).collect();
        let draft_count = self.active_draft_count_for_slots(&finish_slots);
        match self.generator.verify_pipeline_step_with_stop(
            &mut self.drafter,
            pending.verify,
            &finish_drafter_slots,
            &start_inputs,
            &start_verify_forced,
            draft_count,
            pending.draft_stop,
        ) {
            Ok((verify, finish, step_timing)) => {
                self.timing.pipeline_step_ended(&step_timing);
                self.pipeline.stage(PendingMtpGroup {
                    group: Some(1 - pending_group),
                    slots: start_slots,
                    inputs: start
                        .into_iter()
                        .map(|(_, current, drafts)| (current, drafts))
                        .collect(),
                    draft_stop: MtpDraftStop {
                        remaining: start_remaining,
                        eos_ids: draft_stop.eos_ids.clone(),
                        forbid_tree_verify: draft_stop.forbid_tree_verify,
                    },
                    verify,
                })?;
                Ok(self.finish_pipeline_outcomes(finish_slots, finish))
            }
            Err(error) => {
                // The pending snapshot is already consumed; resolve
                // every involved slot explicitly so nothing stays
                // pending on either rank.
                let mut involved = finish_slots;
                involved.extend(start_slots);
                self.reset_pipeline_pending(&involved);
                Err(internal(error))
            }
        }
    }

    fn mtp_pipeline_drain(&mut self) -> Result<Vec<(Self::Slot, MtpRoundOutcome)>, ApiError> {
        let internal = |e: crate::executor::ExecutorError| ApiError::internal(e.to_string());
        let Some(pending) = self.pipeline.take_pending() else {
            return Ok(Vec::new());
        };
        let started = std::time::Instant::now();
        self.timing.round_started(started);
        let slots = pending.slots.clone();
        let drafter_slots: Vec<_> = slots.iter().map(|slot| slot.drafter).collect();
        let draft_count = self.active_draft_count_for_slots(&slots);
        match self.generator.verify_finish_pending_with_stop(
            &mut self.drafter,
            pending.verify,
            &drafter_slots,
            draft_count,
            pending.draft_stop,
        ) {
            Ok(finish) => Ok(self.finish_pipeline_outcomes(slots, finish)),
            Err(error) => Err(internal(error)),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn format_mtp_acceptance_log(
    total_rounds: u64,
    rounds: u64,
    drafted: u64,
    accepted: u64,
    emitted: u64,
    draft_count: usize,
    adaptive_mtp: bool,
    interval: &MtpTimingInterval,
    draft: crate::executor::mtp::DraftPhaseTiming,
) -> String {
    let phases = interval.verify_phases.per_call_ms(interval.calls);
    let pipeline = if interval.pipeline_calls > 0 {
        format!(
            "; pipeline ({} concurrent steps): step {:.2} ms, device0 {:.2} ms, \
             device1 {:.2} ms, overlap {:.2} ms",
            interval.pipeline_calls,
            interval.pipeline_wall_ms_per_step(),
            interval.pipeline_device0_ms_per_step(),
            interval.pipeline_device1_ms_per_step(),
            interval.pipeline_overlap_ms_per_step(),
        )
    } else {
        String::new()
    };
    let drafted_clause = if adaptive_mtp {
        format!(
            ", mean drafted {:.3}/{}",
            drafted as f64 / rounds.max(1) as f64,
            draft_count
        )
    } else {
        String::new()
    };
    format!(
        "sm80-serve: batched MTP acceptance after {} request-rounds (last {}): \
         mean accepted {:.3}/{}{drafted_clause}, mean emitted {:.3} tokens/round; \
         per round call ({} calls, {:.2} requests each): verify {:.2} ms, draft {:.2} ms, gap to next {:.2} ms; \
         verify phases ms: r0 stage {:.2}, ple gather {:.2}, dequant {:.2}, upload {:.2}, enqueue {:.2}, gpu {:.2}, wait {:.2}, payload {:.2}; \
         peer {:.2}; r1 stage {:.2}, enqueue {:.2}, gpu {:.2}, wait {:.2}; \
         argmax {:.2}, multi {:.2}, accept {:.2}, commits {:.2}/{:.2}{pipeline}; \
         draft phases ms: glue {:.2}, stage {:.2}, enqueue {:.2}, wait {:.2}, \
         download {:.2}, commit {:.2}",
        total_rounds,
        rounds,
        accepted as f64 / rounds.max(1) as f64,
        draft_count,
        emitted as f64 / rounds.max(1) as f64,
        interval.calls,
        rounds as f64 / interval.calls.max(1) as f64,
        interval.verify_ms_per_call(),
        interval.draft_ms_per_call(),
        interval.gap_ms_per_gap(),
        phases.rank0_stage_seconds,
        phases.rank0_ple_gather_seconds,
        phases.rank0_ple_dequant_seconds,
        phases.rank0_ple_upload_seconds,
        phases.rank0_enqueue_seconds,
        phases.rank0_gpu_seconds,
        phases.rank0_wait_seconds,
        phases.rank0_payload_download_seconds,
        phases.peer_copy_seconds,
        phases.rank1_stage_seconds,
        phases.rank1_enqueue_seconds,
        phases.rank1_gpu_seconds,
        phases.rank1_wait_seconds,
        phases.argmax_download_seconds,
        phases.multi_download_seconds,
        phases.accept_seconds,
        phases.commit_rank0_seconds,
        phases.commit_rank1_seconds,
        draft.glue_seconds,
        draft.stage_seconds,
        draft.enqueue_seconds,
        draft.wait_seconds,
        draft.download_seconds,
        draft.commit_seconds,
    )
}

impl<'ctx> BatchedMtpBackend<'ctx> {
    /// Acceptance accounting and the periodic log line, shared by the
    /// serial and pipelined round paths. `rounds` grows by the batch
    /// (or group) size per call, so log on crossing an interval.
    /// Values are the delta since the previous log line (except the
    /// leading cumulative round count), and gaps only span live
    /// batches, so an idle period between batches never inflates
    /// `gap to next`.
    fn note_acceptance(&mut self, rounds: &[(usize, usize, usize)]) {
        let logged_intervals = self.stats.rounds / MTP_STATS_LOG_INTERVAL;
        for &(drafted, accepted, emitted) in rounds {
            self.stats.rounds += 1;
            self.stats.drafted_tokens += drafted as u64;
            self.stats.accepted_drafts += accepted as u64;
            self.stats.emitted_tokens += emitted as u64;
        }
        if self.stats.rounds / MTP_STATS_LOG_INTERVAL > logged_intervals {
            let interval = self.timing.take_interval();
            let rounds = self.stats.rounds - self.logged_stats.rounds;
            let drafted = self.stats.drafted_tokens - self.logged_stats.drafted_tokens;
            let accepted = self.stats.accepted_drafts - self.logged_stats.accepted_drafts;
            let emitted = self.stats.emitted_tokens - self.logged_stats.emitted_tokens;
            self.logged_stats = self.stats;
            let draft = self.drafter.take_round_phases().per_call_ms(interval.calls);
            let tree_rounds = std::mem::take(&mut self.tree_interval_rounds);
            let tree_branch_hits = std::mem::take(&mut self.tree_interval_branch_hits);
            let base_line = format_mtp_acceptance_log(
                self.stats.rounds,
                rounds,
                drafted,
                accepted,
                emitted,
                self.max_draft_count(),
                self.variable_draft_lengths(),
                &interval,
                draft,
            );
            if tree_rounds > 0 {
                eprintln!(
                    "{base_line}; tree: rounds {tree_rounds}/{rounds}, branch_hits {tree_branch_hits}"
                );
            } else {
                eprintln!("{base_line}");
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ThinkBudgetState {
    Off,
    /// Inkling-2: waiting for `<|content_thinking|>` before counting budget tokens.
    WaitingForOpen {
        budget: ThinkingBudget,
    },
    /// Reasoning is open; `counted` reasoning tokens have been emitted since open.
    Open {
        budget: ThinkingBudget,
        counted: usize,
    },
}

impl ThinkBudgetState {
    fn from_first_token(budget: Option<ThinkingBudget>, first_token: i32) -> Self {
        let Some(budget) = budget else {
            return Self::Off;
        };
        match budget.open {
            None => {
                if budget.is_exit(first_token) {
                    Self::Off
                } else {
                    Self::Open { budget, counted: 1 }
                }
            }
            Some(open) => {
                if first_token == open {
                    Self::Open { budget, counted: 0 }
                } else {
                    Self::WaitingForOpen { budget }
                }
            }
        }
    }

    fn observe(&mut self, token: i32) {
        match *self {
            Self::Off => {}
            Self::WaitingForOpen { budget } => {
                if budget.open == Some(token) {
                    *self = Self::Open { budget, counted: 0 };
                }
            }
            Self::Open { budget, counted } => {
                if budget.is_exit(token) {
                    *self = Self::Off;
                } else {
                    *self = Self::Open {
                        budget,
                        counted: counted + 1,
                    };
                }
            }
        }
    }
}

struct DecodingState {
    generated: usize,
    last_token: i32,
    /// This request's drafts for its next MTP round (empty unless the
    /// backend drafts); owned per request from prefill to release.
    drafts: Vec<i32>,
    /// The reply's last tokens, `last_token` last, as many as the header
    /// rule reads (`HeaderIds::LONGEST`). Prompt tokens are never in it.
    reply: Vec<i32>,
    /// State of `--thinking-budget` for this reply.
    think_budget: ThinkBudgetState,
}

impl DecodingState {
    fn emit(&mut self, token: i32) {
        self.generated += 1;
        self.last_token = token;
        self.think_budget.observe(token);
        if self.reply.len() == HeaderIds::LONGEST {
            self.reply.remove(0);
        }
        self.reply.push(token);
    }
}

/// The rows of a request's next step that `--tool-call-header-newline`
/// fixes: row `r` yields the token after `reply` and `drafts[..r]`, so it
/// is forced when those end in a tool call's header ([`forced_next`]). A
/// decode step has no drafts and row 0 only.
fn header_forced_rows(ids: &HeaderIds, reply: &[i32], drafts: &[i32]) -> ForcedRows {
    let mut tail: Vec<i64> = reply[reply.len().saturating_sub(HeaderIds::LONGEST)..]
        .iter()
        .map(|token| i64::from(*token))
        .collect();
    let mut forced = Vec::new();
    for row in 0..=drafts.len() {
        if let Some(token) = forced_next(&tail, ids) {
            forced.push((row, token as i32));
        }
        if let Some(draft) = drafts.get(row) {
            tail.push(i64::from(*draft));
        }
    }
    forced
}

/// Maximum reasoning-exit token IDs tracked inline by [`ThinkingBudget`]
/// (Qwen has 1; Inkling-2 has 7 structural exit markers).
pub const MAX_THINK_EXIT_IDS: usize = 8;

/// `--thinking-budget N`: N, the close token id (`</think>` or `<|end_message|>`),
/// an optional explicit open token id (`Some(<|content_thinking|>)` for Inkling-2,
/// `None` for Qwen where `<think>\n` is already in the prompt), and the full set
/// of token IDs that exit reasoning (e.g. Inkling-2's `<|content_text|>` and tool
/// markers in addition to `<|end_message|>`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ThinkingBudget {
    pub tokens: usize,
    pub close: i32,
    pub open: Option<i32>,
    exit_ids: [i32; MAX_THINK_EXIT_IDS],
    exit_len: u8,
}

impl ThinkingBudget {
    pub fn qwen(tokens: usize, close: i32) -> Self {
        let mut budget = Self {
            tokens,
            close,
            open: None,
            exit_ids: [0; MAX_THINK_EXIT_IDS],
            exit_len: 0,
        };
        budget.add_exits(&[close]);
        budget
    }

    pub fn with_open(tokens: usize, open: i32, close: i32) -> Self {
        Self::with_open_and_exits(tokens, open, close, &[close])
    }

    pub fn with_open_and_exits(tokens: usize, open: i32, close: i32, exits: &[i32]) -> Self {
        let mut budget = Self {
            tokens,
            close,
            open: Some(open),
            exit_ids: [0; MAX_THINK_EXIT_IDS],
            exit_len: 0,
        };
        budget.add_exits(&[close]);
        budget.add_exits(exits);
        budget
    }

    pub fn inkling2(tokens: usize, close: i32, ids: &super::inkling2::Inkling2TokenIds) -> Self {
        Self::with_open_and_exits(tokens, ids.content_thinking, close, ids.exit_ids())
    }

    pub fn add_exits(&mut self, exits: &[i32]) {
        for &id in exits {
            let len = usize::from(self.exit_len);
            if !self.exit_ids[..len].contains(&id) && len < MAX_THINK_EXIT_IDS {
                self.exit_ids[len] = id;
                self.exit_len += 1;
            }
        }
    }

    pub fn exit_ids(&self) -> &[i32] {
        &self.exit_ids[..usize::from(self.exit_len)]
    }

    pub fn is_exit(&self, token: i32) -> bool {
        token == self.close || self.exit_ids().contains(&token)
    }
}

/// The row of a request's next step that `--thinking-budget` fixes: when
/// reasoning is open (or opens inside `drafts`), forces `close` once
/// `budget.tokens` reasoning tokens have been emitted without any reasoning
/// exit token.
fn budget_forced_row(
    budget: ThinkingBudget,
    decoding: &DecodingState,
    drafts: &[i32],
) -> Option<(usize, i32)> {
    match decoding.think_budget {
        ThinkBudgetState::Off => None,
        ThinkBudgetState::Open {
            budget: state_budget,
            counted,
        } => {
            let row = budget.tokens.checked_sub(counted)?;
            (row <= drafts.len()
                && !drafts[..row]
                    .iter()
                    .any(|&d| budget.is_exit(d) || state_budget.is_exit(d)))
            .then_some((row, budget.close))
        }
        ThinkBudgetState::WaitingForOpen {
            budget: state_budget,
        } => {
            let open = budget.open.or(state_budget.open)?;
            let open_pos = drafts.iter().position(|&d| d == open)?;
            let row = open_pos.checked_add(1)?.checked_add(budget.tokens)?;
            (row <= drafts.len()
                && !drafts[open_pos + 1..row]
                    .iter()
                    .any(|&d| budget.is_exit(d) || state_budget.is_exit(d)))
            .then_some((row, budget.close))
        }
    }
}

/// Returns `true` when verifying or drafting a branching `--mtp-tree` for
/// `decoding` could reach a `--thinking-budget` cap or a
/// `--tool-call-header-newline` trigger along a non-primary branch (even if
/// `forced_rows` on the primary chain is empty).
fn decoding_forbids_tree_verify(
    header: Option<&HeaderIds>,
    budget: Option<ThinkingBudget>,
    decoding: &DecodingState,
) -> bool {
    if let Some(budget) = budget {
        match decoding.think_budget {
            ThinkBudgetState::Off => {}
            ThinkBudgetState::Open {
                budget: state_budget,
                counted,
            } => {
                let limit = budget.tokens.min(state_budget.tokens);
                if limit.saturating_sub(counted) <= crate::executor::tree_spec::MAX_TREE_NODES {
                    return true;
                }
            }
            ThinkBudgetState::WaitingForOpen {
                budget: state_budget,
            } => {
                let limit = budget.tokens.min(state_budget.tokens);
                if limit <= crate::executor::tree_spec::MAX_TREE_NODES {
                    return true;
                }
            }
        }
    }
    if let Some(ids) = header {
        // Condition strictly on committed reply history, never on speculative `drafts`:
        // conditioning tree collapse on the drawn proposals biases the marginal target
        // distribution (Astra B5). A complete `<tool_call>\n<function=NAME>` header
        // needs at least 6 tokens before forcing `\n` on the 7th, exceeding every
        // branching tree preset's max depth (<= 5).
        if decoding
            .reply
            .iter()
            .any(|&tok| i64::from(tok) == ids.tool_call)
        {
            return true;
        }
    }
    false
}

/// Every row the two rules fix in a request's next step. On a row both
/// would fix, the budget's `</think>` stands.
fn forced_rows(
    header: Option<&HeaderIds>,
    budget: Option<ThinkingBudget>,
    decoding: &DecodingState,
    drafts: &[i32],
) -> ForcedRows {
    let mut forced = header.map_or_else(Vec::new, |ids| {
        header_forced_rows(ids, &decoding.reply, drafts)
    });
    if let Some(close) = budget.and_then(|budget| budget_forced_row(budget, decoding, drafts)) {
        forced.retain(|(row, _)| *row != close.0);
        forced.push(close);
    }
    forced
}

enum SchedPhase {
    Prefilling {
        prefilled: usize,
        /// The position at which the request still owes the prefix cache
        /// a copy of its slot; its prefill stops there for one step.
        retain_at: Option<usize>,
    },
    /// A start-group member whose prefill finished: its first token and
    /// drafts wait here until every member of its group has them.
    Held(DecodingState),
    Decoding(DecodingState),
}

/// A start group between `submit_group` and its first decode round.
struct StartGroup {
    /// Members that hold a slot. While `unforked` is non-empty,
    /// `members[0]` owns the shared prefix and stops prefilling at `cut`.
    members: Vec<u64>,
    cut: usize,
    /// Members waiting for a fork of the owner's slot at `cut`.
    unforked: Vec<GroupMember>,
}

/// One retained prompt prefix (`--prefix-cache`, docs/prefix-cache.md): a
/// backend slot holding the committed state after `tokens.len() - 1`
/// prompt tokens. It is no request and is never stepped. The last token
/// is the one the drafter absorbed the final row with, so a prompt can
/// continue from the slot only if it starts with all of `tokens`.
struct RetainedPrefix<S> {
    tokens: Vec<i64>,
    slot: S,
    kind: RetainedKind,
}

#[derive(Copy, Clone, PartialEq, Eq)]
enum RetainedKind {
    Leaf,
    Learned { leaf_end: usize },
    Group,
}

/// Hit, miss and eviction counts of the prefix cache since startup.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PrefixCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
}

const PREFIX_CACHE_LOG_INTERVAL: u64 = 16;

/// At most `limit` retained prefixes, least recently used first.
struct PrefixCache<S> {
    limit: usize,
    groups: bool,
    fine_cut: bool,
    entries: Vec<RetainedPrefix<S>>,
    stats: PrefixCacheStats,
}

impl<S> PrefixCache<S> {
    fn cut_grid(&self, chunk: usize) -> usize {
        let gdn_chunk = crate::executor::gdn_chunk_cuda::GDN_CHUNK_SIZE as usize;
        // The normal prefill steps must reach the cut from a whole GDN tile.
        if self.fine_cut && chunk.is_multiple_of(gdn_chunk) {
            gdn_chunk
        } else {
            chunk
        }
    }

    /// The deepest entry `prompt` can continue from.
    fn deepest(&self, prompt: &[i64]) -> Option<usize> {
        self.entries
            .iter()
            .enumerate()
            .filter(|(_, entry)| prompt.starts_with(&entry.tokens))
            .max_by_key(|(_, entry)| entry.tokens.len())
            .map(|(index, _)| index)
    }

    /// The key includes the lookahead token absorbed into the drafter's state.
    fn miss_cut(&self, prompt: &[i64], end_cut: usize, chunk: usize) -> usize {
        self.entries
            .iter()
            .filter(|entry| entry.kind == RetainedKind::Leaf)
            .map(|entry| {
                let common = prompt
                    .iter()
                    .zip(&entry.tokens)
                    .take_while(|(a, b)| a == b)
                    .count();
                end_cut.min(common.saturating_sub(1) / chunk * chunk)
            })
            .filter(|&cut| cut > 0)
            .max()
            .unwrap_or(end_cut)
    }

    /// Whether an entry already holds exactly `tokens`. A deeper entry
    /// does not count: a prompt that branches below it cannot use it.
    fn covers(&self, tokens: &[i64]) -> bool {
        self.entries.iter().any(|entry| entry.tokens == tokens)
    }

    fn count_lookup(&mut self, hit: bool) {
        let stats = &mut self.stats;
        if hit {
            stats.hits += 1;
        } else {
            stats.misses += 1;
        }
        if (stats.hits + stats.misses).is_multiple_of(PREFIX_CACHE_LOG_INTERVAL) {
            eprintln!(
                "sm80-serve: prefix cache: {} hits, {} misses, {} evictions, {} of {} entries held",
                stats.hits,
                stats.misses,
                stats.evictions,
                self.entries.len(),
                self.limit
            );
        }
    }
}

/// The shared-prefix length of a start group: the deepest hint, clamped
/// to the longest common prefix, on the prefill chunk grid. 0 means
/// nothing is shared.
fn prefix_cut(prompts: &[&[i64]], hints: &[usize], chunk: usize) -> usize {
    let first = prompts[0];
    let common = prompts[1..].iter().fold(first.len(), |common, prompt| {
        first
            .iter()
            .zip(*prompt)
            .take(common)
            .take_while(|(a, b)| a == b)
            .count()
    });
    let hint = hints.iter().copied().max().unwrap_or(0);
    // One common token stays past the cut: the drafter absorbs the last
    // prefix row with the token that follows it.
    hint.min(common.saturating_sub(1)) / chunk * chunk
}

struct SchedRequest<S: Copy> {
    id: u64,
    slot: S,
    prompt: Vec<i64>,
    max_tokens: usize,
    /// The active `--thinking-budget` rule when the request thinks.
    think_budget: Option<ThinkingBudget>,
    phase: SchedPhase,
    /// `--lookup-shadow`: built at the request's first MTP round.
    shadow: Option<LookupShadow>,
}

impl<S: Copy> SchedRequest<S> {
    fn new(
        id: u64,
        slot: S,
        prompt: Vec<i64>,
        max_tokens: usize,
        think_budget: Option<ThinkingBudget>,
    ) -> Self {
        Self {
            id,
            slot,
            prompt,
            max_tokens,
            think_budget,
            phase: SchedPhase::Prefilling {
                prefilled: 0,
                retain_at: None,
            },
            shadow: None,
        }
    }

    fn is_decoding(&self) -> bool {
        matches!(self.phase, SchedPhase::Decoding(_))
    }

    fn is_prefilling(&self) -> bool {
        matches!(self.phase, SchedPhase::Prefilling { .. })
    }

    fn is_held(&self) -> bool {
        matches!(self.phase, SchedPhase::Held(_))
    }

    fn prefilled(&self) -> Option<usize> {
        match self.phase {
            SchedPhase::Prefilling { prefilled, .. } => Some(prefilled),
            SchedPhase::Held(_) | SchedPhase::Decoding(_) => None,
        }
    }

    fn decoding(&self) -> Option<&DecodingState> {
        match &self.phase {
            SchedPhase::Decoding(state) => Some(state),
            SchedPhase::Prefilling { .. } | SchedPhase::Held(_) => None,
        }
    }

    fn decoding_mut(&mut self) -> Option<&mut DecodingState> {
        match &mut self.phase {
            SchedPhase::Decoding(state) => Some(state),
            SchedPhase::Prefilling { .. } | SchedPhase::Held(_) => None,
        }
    }

    fn advance_prefill(&mut self, end: usize) -> Result<(), ApiError> {
        match &mut self.phase {
            SchedPhase::Prefilling { prefilled, .. }
                if end >= *prefilled && end <= self.prompt.len() =>
            {
                *prefilled = end;
                Ok(())
            }
            SchedPhase::Prefilling { .. } => Err(ApiError::internal(
                "prefill chunk moved outside the remaining prompt",
            )),
            SchedPhase::Held(_) | SchedPhase::Decoding(_) => Err(ApiError::internal(
                "cannot prefill a request that is already decoding",
            )),
        }
    }

    /// `held` parks a start-group member until `start_decode`.
    fn complete_prefill(
        &mut self,
        next_token: i32,
        drafts: Vec<i32>,
        held: bool,
    ) -> Result<(), ApiError> {
        match self.phase {
            SchedPhase::Prefilling { prefilled, .. } if prefilled == self.prompt.len() => {
                let state = DecodingState {
                    generated: 1,
                    last_token: next_token,
                    drafts,
                    reply: vec![next_token],
                    think_budget: ThinkBudgetState::from_first_token(self.think_budget, next_token),
                };
                self.phase = if held {
                    SchedPhase::Held(state)
                } else {
                    SchedPhase::Decoding(state)
                };
                Ok(())
            }
            SchedPhase::Prefilling { .. } => Err(ApiError::internal(
                "cannot decode until the last prefill chunk commits",
            )),
            SchedPhase::Held(_) | SchedPhase::Decoding(_) => {
                Err(ApiError::internal("request completed prefill twice"))
            }
        }
    }

    /// Releases a held request into decode and returns its first token.
    fn start_decode(&mut self) -> Result<i32, ApiError> {
        let placeholder = SchedPhase::Prefilling {
            prefilled: 0,
            retain_at: None,
        };
        match std::mem::replace(&mut self.phase, placeholder) {
            SchedPhase::Held(state) => {
                let token = state.last_token;
                self.phase = SchedPhase::Decoding(state);
                Ok(token)
            }
            phase => {
                self.phase = phase;
                Err(ApiError::internal("only a held request can start decode"))
            }
        }
    }
}

/// Continuous-batching scheduler over a [`BatchBackend`]: FIFO
/// admission, serial or opt-in multi-request chunked prefill alternating
/// with batched decode steps over every decoding request, per-request
/// release at EOS / the token cap / cancel. No global reset: every
/// request owns fresh backend slots from `submit` to its release, which
/// is what makes concurrent outputs scheduling-independent.
pub struct BatchedScheduler<B: BatchBackend> {
    backend: B,
    max_batch: usize,
    prefill_chunk: usize,
    max_context: usize,
    eos_ids: Vec<i64>,
    requests: Vec<SchedRequest<B::Slot>>,
    prefill_turn: bool,
    batched_prefill: bool,
    /// `--overlap-mixed-turns` (Unit P8), default off.
    overlap_mixed_turns: bool,
    /// Events produced by a pipeline drain inside `cancel` (which
    /// has no event channel); flushed at the next `step`, ahead of
    /// that step's own events, so per-request order is preserved.
    queued_events: Vec<BatchEvent>,
    groups: Vec<StartGroup>,
    prefix_cache: PrefixCache<B::Slot>,
    /// `--lookup-shadow`: None is off, else the totals of every request
    /// that has ended (docs/lookup-shadow.md).
    lookup_shadow: Option<LookupTotals>,
    /// `--tool-call-header-newline`: None is off.
    header: Option<HeaderIds>,
    /// Tokens that rule has replaced since startup.
    header_newlines: u64,
    /// `--thinking-budget`: None is off.
    budget: Option<ThinkingBudget>,
    /// Tokens that rule has replaced since startup.
    thinking_closes: u64,
}

impl<B: BatchBackend> BatchedScheduler<B> {
    pub fn new(
        backend: B,
        max_batch: usize,
        prefill_chunk: usize,
        max_context: usize,
        eos_ids: Vec<i64>,
    ) -> Self {
        Self {
            backend,
            max_batch,
            prefill_chunk,
            max_context,
            eos_ids,
            requests: Vec::new(),
            prefill_turn: true,
            batched_prefill: false,
            overlap_mixed_turns: false,
            queued_events: Vec::new(),
            groups: Vec::new(),
            prefix_cache: PrefixCache {
                limit: 0,
                groups: false,
                fine_cut: false,
                entries: Vec::new(),
                stats: PrefixCacheStats::default(),
            },
            lookup_shadow: None,
            header: None,
            header_newlines: 0,
            budget: None,
            thinking_closes: 0,
        }
    }

    /// The token after a tool call's `<function=NAME>` is a newline
    /// whatever the model chose (`--tool-call-header-newline`,
    /// docs/native-serve.md). None, the default, is off.
    pub fn with_tool_call_header_newline(mut self, ids: Option<HeaderIds>) -> Self {
        self.header = ids;
        self
    }

    /// Tokens `--tool-call-header-newline` has replaced since startup.
    pub fn tool_call_header_newlines(&self) -> u64 {
        self.header_newlines
    }

    /// One log line per replaced token, so traffic shows how often the
    /// rule fires. `at` is the token's index in the request's reply.
    fn note_header_newline(&mut self, id: u64, at: usize, replaced: i32) {
        self.header_newlines += 1;
        eprintln!(
            "sm80-serve: tool-call header newline: request {id}, reply token {at}: the model \
             wrote token {replaced} after <function=NAME>, replaced by the newline ({} since start)",
            self.header_newlines
        );
    }

    /// A thinking reply with `tokens` reply tokens and no real `</think>`
    /// among them gets that token next, whatever the model chose
    /// (`--thinking-budget`, docs/native-serve.md). None, the default, is
    /// off.
    pub fn with_thinking_budget(mut self, budget: Option<ThinkingBudget>) -> Self {
        self.budget = budget;
        self
    }

    /// Tokens `--thinking-budget` has replaced since startup.
    pub fn thinking_budget_closes(&self) -> u64 {
        self.thinking_closes
    }

    /// The log line of a forced row where the model chose another token:
    /// only the budget rule forces the `</think>` id.
    fn note_replaced(&mut self, id: u64, at: usize, replaced: i32, by: i32) {
        if self.budget.is_none_or(|budget| budget.close != by) {
            return self.note_header_newline(id, at, replaced);
        }
        self.thinking_closes += 1;
        eprintln!(
            "sm80-serve: thinking budget: request {id}, reply token {at}: the model wrote token \
             {replaced} with its reasoning still open, replaced by </think> ({} since start)",
            self.thinking_closes
        );
    }

    /// The thinking-budget rule for a request when `--thinking-budget` is on.
    fn think_close(&self, thinking: bool) -> Option<ThinkingBudget> {
        self.budget.filter(|_| thinking)
    }

    /// Keeps up to `entries` prompt prefixes for later requests to fork
    /// (`--prefix-cache`, docs/prefix-cache.md). 0, the default, is off.
    /// Each entry holds a backend slot, so `sm80-serve` only passes a
    /// count that leaves `max_batch` of the executor's slots free.
    pub fn with_prefix_cache(mut self, entries: usize) -> Self {
        self.prefix_cache.limit = entries;
        self
    }

    /// Lets start groups use and populate the same retained prefixes.
    pub fn with_group_prefix_cache(mut self, enabled: bool) -> Self {
        self.prefix_cache.groups = enabled;
        self
    }

    pub fn with_prefix_cache_options(
        mut self,
        entries: usize,
        groups: bool,
        fine_cut: bool,
    ) -> Self {
        self.prefix_cache.limit = entries;
        self.prefix_cache.groups = groups;
        self.prefix_cache.fine_cut = fine_cut;
        self
    }

    pub fn prefix_cache_stats(&self) -> PrefixCacheStats {
        self.prefix_cache.stats
    }

    /// Measures lookup drafts on every MTP round without using them
    /// (`--lookup-shadow`, docs/lookup-shadow.md).
    pub fn with_lookup_shadow(mut self, enabled: bool) -> Self {
        self.lookup_shadow = enabled.then(LookupTotals::default);
        self
    }

    /// Prints an ended request's lookup-shadow line. A request that
    /// never ran an MTP round has no shadow and prints nothing.
    fn end_lookup_shadow(&mut self, shadow: Option<LookupShadow>, end: &str) {
        let drafts = self.backend.max_draft_count();
        if let (Some(sum), Some(mut shadow)) = (&mut self.lookup_shadow, shadow) {
            shadow.finish();
            // Also called from Drop: a closed stderr must not panic there.
            let _ = writeln!(std::io::stderr(), "{}", shadow.line(drafts, end));
            for (sum, bucket) in sum.iter_mut().zip(shadow.totals) {
                sum.rounds += bucket.rounds;
                sum.mtp += bucket.mtp;
                sum.a4 += bucket.a4;
                sum.a8 += bucket.a8;
            }
        }
    }

    pub fn with_batched_prefill(mut self, enabled: bool) -> Self {
        self.batched_prefill = enabled;
        self
    }

    /// Enables cross-GPU mixed prefill+decode turn overlap and batched-prefill
    /// prefix retention (`--overlap-mixed-turns`, Unit P8). Default off.
    pub fn with_overlap_mixed_turns(mut self, enabled: bool) -> Self {
        self.overlap_mixed_turns = enabled;
        self
    }

    fn mixed_overlap_active(&self) -> bool {
        self.overlap_mixed_turns
            && self.backend.draft_count() > 0
            && self.backend.prefill_overlap_enabled()
    }

    pub fn backend(&self) -> &B {
        &self.backend
    }

    pub fn backend_mut(&mut self) -> &mut B {
        &mut self.backend
    }

    fn finish(
        &mut self,
        id: u64,
        stop: bool,
        events: &mut Vec<BatchEvent>,
    ) -> Result<(), ApiError> {
        let Some(position) = self.requests.iter().position(|request| request.id == id) else {
            return Ok(());
        };
        let request = self.requests.remove(position);
        self.end_lookup_shadow(request.shadow, "finished");
        self.backend.release(request.slot)?;
        events.push(BatchEvent::Finished { id, stop });
        Ok(())
    }

    /// Where the request's prefill stops for now: the shared-prefix cut
    /// while its slot still has to be forked, the position of a copy it
    /// owes the prefix cache, else the prompt's end.
    fn prefill_limit(&self, request: &SchedRequest<B::Slot>) -> usize {
        if let SchedPhase::Prefilling {
            retain_at: Some(at),
            ..
        } = request.phase
        {
            return at;
        }
        self.groups
            .iter()
            .find(|group| !group.unforked.is_empty() && group.members[0] == request.id)
            .map_or(request.prompt.len(), |group| group.cut)
    }

    /// Requests that hold or are owed a slot.
    fn occupied(&self) -> usize {
        let unforked: usize = self.groups.iter().map(|group| group.unforked.len()).sum();
        self.requests.len() + unforked
    }

    fn fork_cached(
        &mut self,
        index: usize,
    ) -> Result<Option<(B::Slot, usize, RetainedKind)>, ApiError> {
        // A fork cannot run behind a staged prefill step. The staged
        // chunks are mid-prompt, so the drain emits nothing.
        self.backend.prefill_drain()?;
        let entry = self.prefix_cache.entries.remove(index);
        let forked = self.backend.fork(entry.slot);
        let position = entry.tokens.len() - 1;
        let kind = entry.kind;
        self.prefix_cache.entries.push(entry);
        match forked {
            Ok(slot) => Ok(Some((slot, position, kind))),
            Err(error) => {
                eprintln!("sm80-serve: prefix cache fork failed: {error}");
                Ok(None)
            }
        }
    }

    /// An ungrouped request's slot, cached row count and cut for a new copy.
    fn admit_cached(
        &mut self,
        prompt: &[i64],
    ) -> Result<(B::Slot, usize, Option<usize>), ApiError> {
        if self.prefix_cache.limit == 0 {
            return Ok((self.backend.admit()?, 0, None));
        }
        let grid = self.prefix_cache.cut_grid(self.prefill_chunk);
        let at = prefix_cut(&[prompt], &[prompt.len()], grid);
        let cut = if let Some(index) = self.prefix_cache.deepest(prompt) {
            if let Some((slot, position, kind)) = self.fork_cached(index)? {
                let keep_shared = match kind {
                    RetainedKind::Leaf => false,
                    RetainedKind::Learned { leaf_end } => at <= leaf_end,
                    RetainedKind::Group => at == position + self.prefill_chunk,
                };
                self.prefix_cache.count_lookup(true);
                return Ok((
                    slot,
                    position,
                    (position < at && !keep_shared).then_some(at),
                ));
            }
            at
        } else {
            self.prefix_cache.miss_cut(prompt, at, grid)
        };
        self.prefix_cache.count_lookup(false);
        Ok((self.backend.admit()?, 0, (cut > 0).then_some(cut)))
    }

    /// Runs after every prefill step: copies the slot of each request
    /// that reached the position it owes the prefix cache. That step
    /// ended at the request's prefill limit, so it is committed on every
    /// executor (an overlapped step was drained) and nothing is pending.
    fn retain_prefixes(&mut self) -> Result<(), ApiError> {
        let grid = self.prefix_cache.cut_grid(self.prefill_chunk);
        for index in 0..self.requests.len() {
            let request = &mut self.requests[index];
            let SchedPhase::Prefilling {
                prefilled,
                retain_at: Some(at),
            } = request.phase
            else {
                continue;
            };
            if prefilled == at {
                request.phase = SchedPhase::Prefilling {
                    prefilled,
                    retain_at: None,
                };
                let leaf_end = (request.prompt.len() - 1) / grid * grid;
                let (id, source, tokens) =
                    (request.id, request.slot, request.prompt[..=at].to_vec());
                let kind = if self.in_group(id) {
                    RetainedKind::Group
                } else {
                    // A shared cut can also be the shorter sibling's natural end.
                    // Remember both leaf depths in that case to prevent alternating
                    // short/long prompts from displacing each other in a one-slot cache.
                    let deepest_leaf = self
                        .prefix_cache
                        .entries
                        .iter()
                        .filter(|entry| {
                            entry.kind == RetainedKind::Leaf && entry.tokens.starts_with(&tokens)
                        })
                        .map(|entry| entry.tokens.len() - 1)
                        .fold(leaf_end, usize::max);
                    if at < deepest_leaf {
                        RetainedKind::Learned {
                            leaf_end: deepest_leaf,
                        }
                    } else {
                        RetainedKind::Leaf
                    }
                };
                self.retain(source, tokens, kind)?;
            }
        }
        Ok(())
    }

    /// Adds a copy of `source` as the most recently used entry, evicting
    /// one entry at the limit. Skipped when an entry already covers
    /// `tokens` or no executor slot can be spared. A failed copy is
    /// skipped too: the request it came from is unharmed.
    fn retain(
        &mut self,
        source: B::Slot,
        tokens: Vec<i64>,
        kind: RetainedKind,
    ) -> Result<(), ApiError> {
        let cache = &self.prefix_cache;
        let evict = cache.entries.len() >= cache.limit;
        let kept = cache.entries.len() - usize::from(evict);
        if cache.covers(&tokens) || self.occupied() + kept >= self.backend.slots() {
            return Ok(());
        }
        if evict {
            // An earlier position of this prompt goes before another
            // prompt's entry. The request was forked from it, so it is the
            // most recently used; plain LRU would cost another
            // conversation its entry on every turn.
            let entries = &mut self.prefix_cache.entries;
            let victim = if self.overlap_mixed_turns {
                // Never let a single longer prompt evict a shared entry ahead
                // of an unshared older entry: supersede an unshared prefix
                // first, else evict the LRU unshared entry, else fall back to
                // shared prefix / LRU.
                entries
                    .iter()
                    .position(|entry| {
                        entry.kind == RetainedKind::Leaf && tokens.starts_with(&entry.tokens)
                    })
                    .or_else(|| {
                        entries
                            .iter()
                            .position(|entry| entry.kind == RetainedKind::Leaf)
                    })
                    .or_else(|| {
                        entries
                            .iter()
                            .position(|entry| tokens.starts_with(&entry.tokens))
                    })
                    .unwrap_or(0)
            } else {
                entries
                    .iter()
                    .position(|entry| tokens.starts_with(&entry.tokens))
                    .unwrap_or(0)
            };
            let evicted = entries.remove(victim);
            self.prefix_cache.stats.evictions += 1;
            self.backend.release(evicted.slot)?;
        }
        match self.backend.retain(source) {
            Ok(slot) => self
                .prefix_cache
                .entries
                .push(RetainedPrefix { tokens, slot, kind }),
            Err(error) => eprintln!("sm80-serve: prefix cache copy failed: {error}"),
        }
        Ok(())
    }

    /// Releases every retained slot. A dead engine must not fork from
    /// them, and a caller that cancels its requests after a failed step
    /// gets every slot back.
    fn clear_prefix_cache(&mut self) {
        for entry in std::mem::take(&mut self.prefix_cache.entries) {
            let _ = self.backend.release(entry.slot);
        }
    }

    /// Hands a fresh slot its request's sampling options, releasing the
    /// slot when the backend refuses them. A greedy request makes no
    /// backend call, so greedy serving is unchanged.
    fn arm_sampling(
        &mut self,
        slot: B::Slot,
        sampling: Sampling,
        prompt_tokens: usize,
    ) -> Result<(), ApiError> {
        if sampling.is_greedy() {
            return Ok(());
        }
        self.backend
            .set_sampling(slot, sampling, prompt_tokens)
            .inspect_err(|_| {
                let _ = self.backend.release(slot);
            })
    }

    fn in_group(&self, id: u64) -> bool {
        self.groups.iter().any(|group| group.members.contains(&id))
    }

    /// Releases every slot of a start group and reports each member but
    /// `discard` (the one being cancelled) as failed.
    fn fail_group(
        &mut self,
        index: usize,
        discard: Option<u64>,
        events: &mut Vec<BatchEvent>,
    ) -> Result<(), ApiError> {
        let group = self.groups.remove(index);
        let mut released = Ok(());
        for id in &group.members {
            if let Some(position) = self.requests.iter().position(|request| request.id == *id) {
                let request = self.requests.remove(position);
                released = released.and(self.backend.release(request.slot));
            }
        }
        let unforked = group.unforked.iter().map(|member| member.id);
        for id in group.members.iter().copied().chain(unforked) {
            if discard != Some(id) {
                events.push(BatchEvent::Failed {
                    id,
                    cancelled: discard.is_some(),
                });
            }
        }
        released
    }

    /// Runs after every prefill step: forks a shared prefix that just
    /// reached its cut into the waiting members' slots, and releases a
    /// group into decode once every member holds its first token.
    fn advance_groups(&mut self, events: &mut Vec<BatchEvent>) -> Result<(), ApiError> {
        let mut index = 0;
        'groups: while index < self.groups.len() {
            let group = &self.groups[index];
            let cut = group.cut;
            let owner_at = self
                .requests
                .iter()
                .position(|request| request.id == group.members[0])
                .expect("group members hold requests");
            let owner = &self.requests[owner_at];
            let owner_slot = owner.slot;
            if !group.unforked.is_empty() && owner.prefilled() == Some(cut) {
                while !self.groups[index].unforked.is_empty() {
                    let member = &self.groups[index].unforked[0];
                    let (sampling, prompt_tokens) = (member.sampling, member.prompt_ids.len());
                    let think_close = self.think_close(member.thinking);
                    let forked = self.backend.fork(owner_slot).and_then(|slot| {
                        self.arm_sampling(slot, sampling, prompt_tokens)
                            .map(|()| slot)
                    });
                    let slot = match forked {
                        Ok(slot) => slot,
                        Err(error) => {
                            eprintln!("sm80-serve: start group fork failed: {error}");
                            self.fail_group(index, None, events)?;
                            continue 'groups;
                        }
                    };
                    let group = &mut self.groups[index];
                    let member = group.unforked.remove(0);
                    group.members.push(member.id);
                    let mut request = SchedRequest::new(
                        member.id,
                        slot,
                        member.prompt_ids,
                        member.max_tokens,
                        think_close,
                    );
                    request.phase = SchedPhase::Prefilling {
                        prefilled: cut,
                        retain_at: None,
                    };
                    // Behind the owner, not at the end: serial prefill takes
                    // requests in list order, and the group's tails must not
                    // wait for requests admitted after it.
                    self.requests
                        .insert(owner_at + group.members.len() - 1, request);
                }
            }
            let group = &self.groups[index];
            let ready = group.unforked.is_empty()
                && self
                    .requests
                    .iter()
                    .filter(|request| group.members.contains(&request.id))
                    .all(|request| request.is_held());
            if !ready {
                index += 1;
                continue;
            }
            let group = self.groups.remove(index);
            let mut finished = Vec::new();
            for request in self
                .requests
                .iter_mut()
                .filter(|request| group.members.contains(&request.id))
            {
                let token = request.start_decode()?;
                events.push(BatchEvent::Token {
                    id: request.id,
                    token,
                });
                let stop = self.eos_ids.contains(&i64::from(token));
                if stop || request.max_tokens <= 1 {
                    finished.push((request.id, stop));
                }
            }
            for (id, stop) in finished {
                self.finish(id, stop, events)?;
            }
        }
        Ok(())
    }

    /// One prefill step over the waiting requests: all that fit with
    /// `--batched-prefill`, else the first one's chunk (overlapped
    /// prefill only; the plain serial step stays in `step`).
    ///
    /// With overlapped prefill a request's `prefilled` counts what rank 0
    /// has committed. Rank 1 and the drafter trail by the staged step,
    /// which the backend owns. Only a step of mid-prompt chunks stays
    /// staged across turns: one that completes a prompt or reaches a
    /// fork cut is drained here, so first tokens, `Held`, forks and
    /// releases happen in the same turn as without the flag.
    fn step_prefill_batch(&mut self, events: &mut Vec<BatchEvent>) -> Result<(), ApiError> {
        let overlap = self.backend.prefill_overlap_enabled();
        let step_limit = self.prefill_chunk.max(MAX_STEP_TOKENS);
        let mut rows = 0usize;
        let mut plans = Vec::new();
        let mut boundary = false;
        let mut single_next_hint: Option<(B::Slot, &[i64])> = None;
        for request in self
            .requests
            .iter()
            .filter(|request| request.is_prefilling())
        {
            if rows == step_limit || (!self.batched_prefill && !plans.is_empty()) {
                break;
            }
            let start = request.prefilled().expect("prefill phase selected");
            let limit = self.prefill_limit(request);
            let end = (start + self.prefill_chunk)
                .min(limit)
                .min(start + step_limit - rows);
            boundary |= end == limit;
            let is_last = end == request.prompt.len();
            let next_first = (!is_last).then(|| request.prompt[end]);
            let want_drafts = is_last && request.max_tokens > 1;
            if overlap && plans.is_empty() && end < limit {
                let next_end = (end + self.prefill_chunk).min(limit);
                single_next_hint = Some((request.slot, &request.prompt[end..next_end]));
            }
            rows += end - start;
            plans.push((
                request.id,
                request.slot,
                request.prompt[start..end].to_vec(),
                end,
                next_first,
                want_drafts,
            ));
        }
        let next_chunk_hint = if overlap && !boundary && plans.len() == 1 {
            single_next_hint
        } else {
            None
        };
        let inputs: Vec<_> = plans
            .iter()
            .map(
                |(_, slot, chunk, _, next_first, want_drafts)| BatchPrefillInput {
                    slot: *slot,
                    token_ids: chunk,
                    next_first: *next_first,
                    want_drafts: *want_drafts,
                },
            )
            .collect();
        let (outcomes, mtp_outcomes) = if !overlap {
            (Some(self.backend.prefill_chunks(&inputs)?), None)
        } else if self.mixed_overlap_active() && self.backend.mtp_pipeline_pending() {
            let mtp_outcomes = self
                .backend
                .prefill_overlapped_with_mtp_finish(&inputs, self.batched_prefill)?;
            let outcomes = if boundary {
                Some(self.backend.prefill_drain()?)
            } else {
                None
            };
            (outcomes, Some(mtp_outcomes))
        } else {
            self.backend.prefill_overlapped_with_hint(
                &inputs,
                self.batched_prefill,
                next_chunk_hint,
            )?;
            let outcomes = if boundary {
                Some(self.backend.prefill_drain()?)
            } else {
                None
            };
            (outcomes, None)
        };
        if let Some(mtp_outcomes) = mtp_outcomes {
            self.apply_mtp_outcomes(mtp_outcomes, None, events)?;
        }
        if outcomes
            .as_ref()
            .is_some_and(|outcomes| outcomes.len() != plans.len())
        {
            return Err(ApiError::internal(
                "batched prefill backend returned the wrong outcome count",
            ));
        }
        let mut outcomes = outcomes.map(Vec::into_iter);
        let mut finished = Vec::new();
        let shared = plans.len() > 1;
        for (id, _, _, end, _, _) in plans {
            let outcome = outcomes.as_mut().and_then(Iterator::next);
            let held = self.in_group(id);
            let request = self
                .requests
                .iter_mut()
                .find(|request| request.id == id)
                .expect("prefill ids collected from requests");
            request.advance_prefill(end)?;
            // The kernels round by the step's flattened row count, and row
            // packing can leave the chunk grid: state from a shared step is
            // not what the request computes alone, so it is dropped by default.
            // With `--overlap-mixed-turns`, preserve `retain_at` so clean
            // retain boundaries still populate the prefix cache under batched
            // prefill.
            if let (true, SchedPhase::Prefilling { retain_at, .. }) =
                (shared && !self.overlap_mixed_turns, &mut request.phase)
            {
                *retain_at = None;
            }
            if end == request.prompt.len() {
                let outcome = outcome.ok_or_else(|| {
                    ApiError::internal("a prompt's last prefill chunk was left staged")
                })?;
                request.complete_prefill(outcome.next_token, outcome.drafts, held)?;
                if held {
                    continue;
                }
                events.push(BatchEvent::Token {
                    id,
                    token: outcome.next_token,
                });
                let stop = self.eos_ids.contains(&i64::from(outcome.next_token));
                let generated = request
                    .decoding()
                    .expect("just completed prefill")
                    .generated;
                if stop || generated >= request.max_tokens {
                    finished.push((id, stop));
                }
            }
        }
        for (id, stop) in finished {
            self.finish(id, stop, events)?;
        }
        Ok(())
    }

    fn collect_mtp_inputs(
        &self,
    ) -> Result<(Vec<(B::Slot, i64, Vec<i32>)>, Vec<ForcedRows>, MtpDraftStop), ApiError> {
        let draft_count = self.backend.max_draft_count();
        let variable = self.backend.variable_draft_lengths();
        let mut inputs = Vec::new();
        let mut forced = Vec::new();
        let mut remaining = Vec::new();
        let mut forbid_tree_verify = false;
        for request in self.requests.iter().filter(|request| request.is_decoding()) {
            let decoding = request.decoding().expect("decoding phase selected");
            if decoding.drafts.is_empty()
                || decoding.drafts.len() > draft_count
                || (!variable && decoding.drafts.len() != draft_count)
            {
                return Err(ApiError::internal(
                    "decoding request has no drafts for its MTP round",
                ));
            }
            inputs.push((
                request.slot,
                i64::from(decoding.last_token),
                decoding.drafts.clone(),
            ));
            remaining.push(request.max_tokens.saturating_sub(decoding.generated));
            if self.header.is_some() || self.budget.is_some() {
                forced.push(forced_rows(
                    self.header.as_ref(),
                    self.budget,
                    decoding,
                    &decoding.drafts,
                ));
                if decoding_forbids_tree_verify(self.header.as_ref(), self.budget, decoding) {
                    forbid_tree_verify = true;
                }
            }
        }
        let draft_stop = MtpDraftStop {
            remaining,
            eos_ids: self.eos_ids.clone(),
            forbid_tree_verify,
        };
        Ok((inputs, forced, draft_stop))
    }

    /// Mixed-turn decode half (`--overlap-mixed-turns`): finishes any staged
    /// mid-prompt prefill step on device 1 while staging every active decoder's
    /// verify step on device 0; the staged decoders' outcomes land on the next
    /// prefill turn (or on drain if prefill ends early).
    fn step_mtp_stage_overlapped(&mut self) -> Result<(), ApiError> {
        let (inputs, forced, draft_stop) = self.collect_mtp_inputs()?;
        self.backend
            .mtp_stage_overlapped_with_prefill_finish_with_stop(&inputs, &forced, &draft_stop)
    }

    /// One batched MTP round over every decoding request (Unit III):
    /// each request verifies its own drafts against its own current
    /// token, emits the round's tokens truncated at its cap and at (and
    /// including) its first EOS — the serial engine's per-round
    /// emission rule — and keeps the next round's drafts the backend
    /// drafted for it. Finished requests skip the next draft chain and
    /// release both their target and drafter slots through `finish`.
    fn step_mtp_round(&mut self, events: &mut Vec<BatchEvent>) -> Result<(), ApiError> {
        // A mixed-turn decode batch can remain staged after the last prefiller
        // cancels; if `--pp-pipeline-mtp` is off, finish it serially here.
        if self.backend.mtp_pipeline_pending() && !self.backend.mtp_pipeline_enabled() {
            return self.drain_mtp_pipeline(None, events);
        }
        let (inputs, forced, draft_stop) = self.collect_mtp_inputs()?;
        // Pipelined rounds return outcomes for the completed group
        // only; the staged group's requests keep their current token
        // and drafts untouched for the next call. While a request is
        // prefilling and nothing is staged, run the serial round
        // over every decoder instead: the next turn is a prefill
        // turn, which drains any staged group anyway, so staging
        // one group now would only starve the other group until
        // prefill ends.
        let has_prefill = self.requests.iter().any(|request| request.is_prefilling());
        let use_pipeline = self.backend.mtp_pipeline_enabled()
            && !(has_prefill && !self.backend.mtp_pipeline_pending());
        let outcomes = if use_pipeline {
            self.backend
                .mtp_round_pipelined_with_stop(&inputs, &forced, &draft_stop)?
        } else {
            let slots: Vec<_> = inputs.iter().map(|(slot, _, _)| *slot).collect();
            let outcomes = self
                .backend
                .mtp_round_with_stop(&inputs, &forced, &draft_stop)?;
            if outcomes.len() != slots.len() {
                return Err(ApiError::internal(
                    "batched MTP backend returned the wrong outcome count",
                ));
            }
            slots.into_iter().zip(outcomes).collect()
        };
        self.apply_mtp_outcomes(outcomes, None, events)
    }

    /// Completes any staged pipelined group and applies its
    /// outcomes. Called before prefill steps (both ranks and the
    /// drafter must be free of pending steps, and rank 0's payload
    /// rows must not be overwritten) and from `cancel` when the
    /// cancelled slot is staged (staged slots are never released;
    /// cancel drains first). The cost: while requests are being
    /// admitted, every prefill turn first pays the staged group's
    /// serial device-1 finish with no overlap partner.
    fn drain_mtp_pipeline(
        &mut self,
        discard: Option<u64>,
        events: &mut Vec<BatchEvent>,
    ) -> Result<(), ApiError> {
        if !self.backend.mtp_pipeline_pending() {
            return Ok(());
        }
        let outcomes = self.backend.mtp_pipeline_drain()?;
        self.apply_mtp_outcomes(outcomes, discard, events)
    }

    /// Emits one round's outcomes per request: tokens truncated at
    /// the cap and first EOS, next drafts kept, finished requests
    /// released — the serial engine's per-round rule. `discard`
    /// suppresses one request's events and finish (the cancel drain:
    /// its client is gone and `cancel` releases it).
    fn apply_mtp_outcomes(
        &mut self,
        outcomes: Vec<(B::Slot, MtpRoundOutcome)>,
        discard: Option<u64>,
        events: &mut Vec<BatchEvent>,
    ) -> Result<(), ApiError> {
        let draft_count = self.backend.max_draft_count();
        let variable = self.backend.variable_draft_lengths();
        let mut finished = Vec::new();
        let mut replaced = Vec::new();
        for (slot, outcome) in outcomes {
            if outcome.emitted.is_empty() || outcome.accepted >= outcome.emitted.len() {
                return Err(ApiError::internal(
                    "batched MTP backend returned an invalid round outcome",
                ));
            }
            let request = self
                .requests
                .iter_mut()
                .find(|request| request.slot == slot)
                .expect("round outcomes collected from requests");
            let id = request.id;
            if discard == Some(id) {
                continue;
            }
            let max_tokens = request.max_tokens;
            let mut shadow = request.shadow.take();
            let mut bucket = 0;
            if self.lookup_shadow.is_some()
                && let Some(decoding) = request.decoding()
            {
                // MTP rounds are the only decode steps of a drafting
                // backend, so at the first one the reply is the token
                // the prefill produced.
                bucket = shadow
                    .get_or_insert_with(|| LookupShadow::new(&request.prompt, decoding.last_token))
                    .round();
            }
            let decoding = request
                .decoding_mut()
                .expect("rounds need decoding requests");
            let remaining = max_tokens - decoding.generated;
            let before = decoding.generated;
            let mut stop = false;
            for token in outcome.emitted.iter().take(remaining) {
                decoding.emit(*token);
                events.push(BatchEvent::Token { id, token: *token });
                if let Some(shadow) = &mut shadow {
                    shadow.push(*token);
                }
                if self.eos_ids.contains(&i64::from(*token)) {
                    stop = true;
                    break;
                }
            }
            if let Some(shadow) = &mut shadow {
                shadow.credit(bucket, outcome.accepted.min(decoding.generated - before));
            }
            // A row past the cap or an end token was not delivered.
            let delivered = decoding.generated - before;
            replaced.extend(
                outcome
                    .replaced
                    .iter()
                    .filter(|(row, _)| *row < delivered)
                    .map(|(row, token)| (id, before + row, *token, outcome.emitted[*row])),
            );
            if stop || decoding.generated >= max_tokens {
                finished.push((id, stop));
            } else {
                if outcome.next_drafts.is_empty()
                    || outcome.next_drafts.len() > draft_count
                    || (!variable && outcome.next_drafts.len() != draft_count)
                {
                    return Err(ApiError::internal(
                        "batched MTP backend returned the wrong draft count",
                    ));
                }
                decoding.drafts = outcome.next_drafts;
            }
            request.shadow = shadow;
        }
        for (id, at, token, by) in replaced {
            self.note_replaced(id, at, token, by);
        }
        for (id, stop) in finished {
            self.finish(id, stop, events)?;
        }
        Ok(())
    }

    fn step_turn(&mut self, events: &mut Vec<BatchEvent>) -> Result<(), ApiError> {
        events.append(&mut self.queued_events);
        let has_prefill = self.requests.iter().any(|request| request.is_prefilling());
        let has_decode = self.requests.iter().any(|request| request.is_decoding());
        if has_prefill && (!has_decode || self.prefill_turn) {
            self.prefill_turn = false;
            // An exact hit is at its fork boundary before its first
            // prefill and must fork before any suffix rows are packed.
            let exact_group_fork = self.prefix_cache.groups
                && self.groups.iter().any(|group| {
                    !group.unforked.is_empty()
                        && self.requests.iter().any(|request| {
                            request.id == group.members[0] && request.prefilled() == Some(group.cut)
                        })
                });
            if exact_group_fork {
                self.drain_mtp_pipeline(None, events)?;
                self.backend.prefill_drain()?;
                self.advance_groups(events)?;
                if !self.requests.iter().any(SchedRequest::is_prefilling) {
                    return Ok(());
                }
            } else if !(self.mixed_overlap_active() && self.backend.mtp_pipeline_pending()) {
                // Prefill steps both ranks and the drafter; a staged
                // pipelined group must finish first unless mixed-turn
                // overlap will finish it beside this prefill's rank-0 half.
                self.drain_mtp_pipeline(None, events)?;
            }
            if self.batched_prefill || self.backend.prefill_overlap_enabled() {
                self.step_prefill_batch(events)?;
                self.retain_prefixes()?;
                return self.advance_groups(events);
            }
            let index = self
                .requests
                .iter()
                .position(|request| request.is_prefilling())
                .expect("has_prefill checked");
            let (id, slot, start, end) = {
                let request = &self.requests[index];
                let start = request.prefilled().expect("prefill phase selected");
                let end = (start + self.prefill_chunk).min(self.prefill_limit(request));
                (request.id, request.slot, start, end)
            };
            let held = self.in_group(id);
            let chunk: Vec<i64> = self.requests[index].prompt[start..end].to_vec();
            let request = &self.requests[index];
            let is_last = end == request.prompt.len();
            let next_first = (!is_last).then(|| request.prompt[end]);
            let (next, drafts) = if self.backend.draft_count() > 0 {
                // The last chunk drafts the first round if there is room beyond the first token.
                let want_drafts = is_last && request.max_tokens > 1;
                self.backend
                    .prefill_chunk_mtp(slot, &chunk, next_first, want_drafts)?
            } else {
                (
                    self.backend
                        .prefill_chunk_with_next(slot, &chunk, next_first)?,
                    Vec::new(),
                )
            };
            let request = &mut self.requests[index];
            request.advance_prefill(end)?;
            if end == request.prompt.len() {
                request.complete_prefill(next, drafts, held)?;
                if held {
                    return self.advance_groups(events);
                }
                events.push(BatchEvent::Token { id, token: next });
                let stop = self.eos_ids.contains(&i64::from(next));
                let generated = request
                    .decoding()
                    .expect("just completed prefill")
                    .generated;
                if stop || generated >= request.max_tokens {
                    self.finish(id, stop, events)?;
                }
            }
            self.retain_prefixes()?;
            return self.advance_groups(events);
        }
        if has_decode
            && has_prefill
            && self.mixed_overlap_active()
            && !self.backend.mtp_pipeline_pending()
        {
            self.prefill_turn = true;
            return self.step_mtp_stage_overlapped();
        }
        // A staged prefill step owes rank 1 and the drafter its chunk, and
        // in peer mode still names rank 0's payload rows.
        self.backend.prefill_drain()?;
        if has_decode && self.backend.draft_count() > 0 {
            self.prefill_turn = true;
            return self.step_mtp_round(events);
        }
        if has_decode {
            self.prefill_turn = true;
            let inputs: Vec<_> = self
                .requests
                .iter()
                .filter_map(|request| {
                    request
                        .decoding()
                        .map(|decoding| (request.slot, i64::from(decoding.last_token)))
                })
                .collect();
            let ids: Vec<u64> = self
                .requests
                .iter()
                .filter(|request| request.is_decoding())
                .map(|request| request.id)
                .collect();
            let forced: Vec<ForcedRows> = if self.header.is_some() || self.budget.is_some() {
                self.requests
                    .iter()
                    .filter_map(SchedRequest::decoding)
                    .map(|decoding| forced_rows(self.header.as_ref(), self.budget, decoding, &[]))
                    .collect()
            } else {
                Vec::new()
            };
            let next_tokens = self.backend.decode_step(&inputs, &forced)?;
            if next_tokens.len() != ids.len() {
                return Err(ApiError::internal(
                    "batched backend returned the wrong token count",
                ));
            }
            let mut finished = Vec::new();
            let mut replaced = Vec::new();
            for (id, (next, model)) in ids.into_iter().zip(next_tokens) {
                let request = self
                    .requests
                    .iter_mut()
                    .find(|request| request.id == id)
                    .expect("decoding ids collected from requests");
                let max_tokens = request.max_tokens;
                let decoding = request.decoding_mut().expect("decode ids are decoding");
                replaced.extend(model.map(|token| (id, decoding.generated, token, next)));
                decoding.emit(next);
                events.push(BatchEvent::Token { id, token: next });
                let stop = self.eos_ids.contains(&i64::from(next));
                if stop || decoding.generated >= max_tokens {
                    finished.push((id, stop));
                }
            }
            for (id, at, token, by) in replaced {
                self.note_replaced(id, at, token, by);
            }
            for (id, stop) in finished {
                self.finish(id, stop, events)?;
            }
        }
        Ok(())
    }
}

/// Shutdown and a dead worker both end by dropping the engine.
impl<B: BatchBackend> Drop for BatchedScheduler<B> {
    fn drop(&mut self) {
        self.clear_prefix_cache();
        // A failed step drops the engine with its requests still in it.
        for index in 0..self.requests.len() {
            let shadow = self.requests[index].shadow.take();
            self.end_lookup_shadow(shadow, "dropped");
        }
    }
}

impl<B: BatchBackend> BatchedEngine for BatchedScheduler<B> {
    fn validate(&self, prompt_tokens: usize, max_tokens: usize) -> Result<(), ApiError> {
        // Size the speculative reserve from actual work: a 1-token reply skips
        // drafting and runs zero verify rounds, and completing rounds skip the
        // next draft chain, so reserve `K - 1` only when `max_tokens >= 2`.
        let reserve = mtp_context_reserve(max_tokens, self.backend.max_draft_count());
        check_context(prompt_tokens, max_tokens, reserve, self.max_context)
    }

    fn capacity(&self) -> usize {
        // Retained prefixes hold executor slots. `sm80-serve` refuses a
        // --prefix-cache that could take one --max-batch needs, so the
        // slot bound only binds for a scheduler built past that check.
        let slots = self
            .backend
            .slots()
            .saturating_sub(self.prefix_cache.entries.len());
        self.max_batch.min(slots).saturating_sub(self.occupied())
    }

    fn submit_request(&mut self, request: GroupMember) -> Result<usize, ApiError> {
        let GroupMember {
            id,
            prompt_ids,
            max_tokens,
            sampling,
            thinking,
        } = request;
        if prompt_ids.is_empty() || max_tokens == 0 {
            return Err(ApiError::bad_request(
                "a batched request needs a nonempty prompt and max_tokens >= 1",
            ));
        }
        if self.capacity() == 0 {
            return Err(ApiError::internal(
                "batched scheduler submitted past its capacity",
            ));
        }
        self.validate(prompt_ids.len(), max_tokens)?;
        let (slot, cached, retain_at) = self.admit_cached(&prompt_ids)?;
        self.arm_sampling(slot, sampling, prompt_ids.len())?;
        let think_close = self.think_close(thinking);
        let mut request = SchedRequest::new(id, slot, prompt_ids, max_tokens, think_close);
        request.phase = SchedPhase::Prefilling {
            prefilled: cached,
            retain_at,
        };
        self.requests.push(request);
        Ok(cached)
    }

    fn submit_group(
        &mut self,
        members: Vec<GroupMember>,
        shared_prefixes: &[usize],
    ) -> Result<(), ApiError> {
        self.submit_group_cached(members, shared_prefixes)
            .map(|_| ())
    }

    fn submit_group_cached(
        &mut self,
        members: Vec<GroupMember>,
        shared_prefixes: &[usize],
    ) -> Result<usize, ApiError> {
        if members.is_empty()
            || members
                .iter()
                .any(|member| member.prompt_ids.is_empty() || member.max_tokens == 0)
        {
            return Err(ApiError::bad_request(
                "a start group needs members with a nonempty prompt and max_tokens >= 1",
            ));
        }
        if self.capacity() < members.len() {
            return Err(ApiError::internal(
                "batched scheduler submitted a start group past its capacity",
            ));
        }
        for member in &members {
            self.validate(member.prompt_ids.len(), member.max_tokens)?;
        }
        let prompts: Vec<&[i64]> = members
            .iter()
            .map(|member| member.prompt_ids.as_slice())
            .collect();
        let cut = prefix_cut(&prompts, shared_prefixes, self.prefill_chunk);
        let cache_group =
            self.prefix_cache.groups && self.prefix_cache.limit > 0 && members.len() > 1 && cut > 0;
        let (mut cached_slot, cached) = if cache_group {
            // Every member agrees through the cut's lookahead token.
            let hit = match self.prefix_cache.deepest(&prompts[0][..=cut]) {
                Some(index) => self.fork_cached(index)?,
                None => None,
            };
            self.prefix_cache.count_lookup(hit.is_some());
            hit.map_or((None, 0), |(slot, position, _)| (Some(slot), position))
        } else {
            (None, 0)
        };
        let mut unforked = members;
        let fresh: Vec<_> = unforked
            .drain(..if cut > 0 { 1 } else { unforked.len() })
            .collect();
        self.groups.push(StartGroup {
            members: Vec::new(),
            cut,
            unforked,
        });
        let index = self.groups.len() - 1;
        for member in fresh {
            let slot = match cached_slot.take().map_or_else(|| self.backend.admit(), Ok) {
                Ok(slot) => slot,
                Err(error) => {
                    let _ = self.fail_group(index, None, &mut Vec::new());
                    return Err(error);
                }
            };
            if let Err(error) = self.arm_sampling(slot, member.sampling, member.prompt_ids.len()) {
                let _ = self.fail_group(index, None, &mut Vec::new());
                return Err(error);
            }
            self.groups[index].members.push(member.id);
            let mut request = SchedRequest::new(
                member.id,
                slot,
                member.prompt_ids,
                member.max_tokens,
                self.think_close(member.thinking),
            );
            request.phase = SchedPhase::Prefilling {
                prefilled: cached,
                retain_at: (cache_group && cached < cut).then_some(cut),
            };
            self.requests.push(request);
        }
        Ok(cached)
    }

    fn cancel(&mut self, id: u64) -> Result<(), ApiError> {
        // A request with a staged prefill chunk cannot be released; the
        // staged chunks are mid-prompt, so the drain emits nothing.
        self.backend.prefill_drain()?;
        // Before its first decode round a start group fails as a whole;
        // no member has decoded, so none is staged in the MTP pipeline.
        if let Some(index) = self.groups.iter().position(|group| {
            group.members.contains(&id) || group.unforked.iter().any(|member| member.id == id)
        }) {
            let mut events = std::mem::take(&mut self.queued_events);
            let failed = self.fail_group(index, Some(id), &mut events);
            self.queued_events = events;
            return failed;
        }
        let Some(slot) = self
            .requests
            .iter()
            .find(|request| request.id == id)
            .map(|request| request.slot)
        else {
            return Ok(());
        };
        // Staged slots are never released; cancel drains first —
        // but only when the cancelled slot is the staged one. Any
        // other slot has no pending step, so cancelling it must not
        // pay a pipeline drain. When a drain runs, its other
        // requests' tokens queue for the next step and the
        // cancelled request's are discarded.
        if self.backend.mtp_pipeline_pending_contains(slot) {
            let mut events = std::mem::take(&mut self.queued_events);
            let drained = self.drain_mtp_pipeline(Some(id), &mut events);
            self.queued_events = events;
            drained?;
        }
        let Some(position) = self.requests.iter().position(|request| request.id == id) else {
            return Ok(());
        };
        let request = self.requests.remove(position);
        self.end_lookup_shadow(request.shadow, "cancelled");
        self.backend.release(request.slot)
    }

    fn is_idle(&self) -> bool {
        self.requests.is_empty()
    }

    fn step(&mut self, events: &mut Vec<BatchEvent>) -> Result<(), ApiError> {
        let stepped = self.step_turn(events);
        if stepped.is_err() {
            self.clear_prefix_cache();
        }
        stepped
    }
}

/// The native batched engine without MTP: the scheduler over the
/// two-rank batched generator.
pub type NativeBatchedEngine<'ctx> = BatchedScheduler<BatchedGenerator<'ctx, 'ctx>>;

/// The native batched engine with MTP (Unit III): the scheduler over
/// the generator + batched drafter backend.
pub type NativeBatchedMtpEngine<'ctx> = BatchedScheduler<BatchedMtpBackend<'ctx>>;

/// Builds the batched engine for `sm80-serve --max-batch > 1` from a
/// normally loaded engine: with a drafter loaded (`--mtp K`) it runs
/// batched MTP, otherwise plain batched greedy decode. Pipelined
/// decode applies only without MTP; pipelined MTP (`pipeline_mtp`,
/// Unit OOO) applies only with it. `config.pp_overlap_prefill` overlaps
/// the ranks across prefill steps (Unit IIII). `prefix_cache` retained
/// prefixes (Unit JJJJ) must fit beside `max_batch` in the executors'
/// `--slots`. `header` turns `--tool-call-header-newline` on. The caller
/// logs ignored combinations.
#[allow(clippy::too_many_arguments)]
pub fn native_batched_engine<'ctx>(
    loaded: LoadedEngine<'ctx>,
    config: &EngineConfig,
    max_batch: usize,
    pipeline_decode: bool,
    pipeline_mtp: bool,
    batched_prefill: bool,
    prefix_cache: usize,
    eos_ids: Vec<i64>,
    header: Option<HeaderIds>,
    budget: Option<ThinkingBudget>,
) -> Result<Box<dyn BatchedEngine + 'ctx>, String> {
    let LoadedEngine {
        generator, drafter, ..
    } = loaded;
    let mut generator = generator
        .into_batched()
        .map_err(|error| error.to_string())?;
    generator
        .set_overlap_prefill(config.pp_overlap_prefill)
        .map_err(|error| error.to_string())?;
    match drafter {
        Some(drafter) => {
            let drafter = drafter.into_batched().map_err(|error| error.to_string())?;
            let overlap_mixed =
                config.overlap_mixed_turns && config.pp_overlap_prefill && config.mtp > 0;
            let rebalance_groups = config.rebalance_groups && pipeline_mtp;
            let backend = BatchedMtpBackend::new(generator, drafter, config.mtp)?
                .with_c1_draft_count(config.mtp_c1_drafts)?
                .with_c1_adaptive_ema(config.mtp_c1_adaptive_ema)?
                .with_c1_deep_drafts(
                    config.mtp_c1_deep_drafts,
                    config.effective_mtp_c1_deep_context(),
                )?
                .with_batch_draft_count(config.mtp_batch_drafts)?
                .with_pipeline_mtp(pipeline_mtp)
                .with_draft_sampling(config.draft_sampling)
                .with_overlap_mixed_turns(overlap_mixed)
                .with_rebalance_groups(rebalance_groups)
                .with_mtp_tree(config.options.mtp_tree);
            Ok(Box::new(
                BatchedScheduler::new(
                    backend,
                    max_batch,
                    config.prefill_chunk,
                    config.max_context(),
                    eos_ids,
                )
                .with_batched_prefill(batched_prefill)
                .with_overlap_mixed_turns(overlap_mixed)
                .with_prefix_cache_options(
                    prefix_cache,
                    config.group_prefix_cache,
                    config.prefix_cache_fine_cut,
                )
                .with_lookup_shadow(config.lookup_shadow)
                .with_tool_call_header_newline(header)
                .with_thinking_budget(budget),
            ))
        }
        None => {
            generator.set_pipeline_decode(pipeline_decode);
            Ok(Box::new(
                BatchedScheduler::new(
                    generator,
                    max_batch,
                    config.prefill_chunk,
                    config.max_context(),
                    eos_ids,
                )
                .with_batched_prefill(batched_prefill)
                .with_prefix_cache_options(
                    prefix_cache,
                    config.group_prefix_cache,
                    config.prefix_cache_fine_cut,
                )
                .with_tool_call_header_newline(header)
                .with_thinking_budget(budget),
            ))
        }
    }
}

#[derive(Clone)]
pub struct FakeSlot {
    pub prompt: Vec<i64>,
    pub decode_count: usize,
    /// The token this slot last produced; its next decode input must equal
    /// it, so a scheduler that feeds one request's token to another fails.
    pub last_output: Option<i32>,
    /// MTP: the drafts this slot's next round must present, exactly.
    /// Drafts are prompt-derived, so one request presenting another's
    /// drafts fails validation.
    pub drafts: Vec<i32>,
    /// MTP: the generation index the slot emits next (prefill emits 0).
    pub generation: usize,
    /// MTP: committed-position proxy — `prompt_len - 1` after prefill,
    /// advancing by `accepted + 1` per round, so a wrong accepted
    /// count committed for the slot diverges from its emitted count.
    pub position: i64,
    /// MTP: the accepted count of every round, in order.
    pub accepts: Vec<usize>,
    /// MTP: prefill absorb calls witnessed for this slot.
    pub absorb_calls: usize,
    /// MTP: rounds completed (drives the planned acceptance cycle).
    pub round: usize,
    /// MTP: the token the drafter absorbed this slot's last prefill row
    /// with. The slot's next chunk must start with it, so a fork that
    /// continues with another token fails.
    pub absorbed_next: Option<i64>,
    /// Set by `set_sampling`; None is greedy.
    pub sampling: Option<Sampling>,
    /// What `drafts` were drawn from (`draft_sampling`); empty otherwise.
    pub proposals: Vec<Proposal>,
    /// Wave D10d: per-request rolling EMA for `--mtp-c1-adaptive-ema`.
    pub(crate) c1_ema: Option<C1AdaptiveEma>,
}

/// Deterministic [`BatchBackend`] for CPU tests and `sm80-serve
/// --mock-engine --max-batch > 1`. A request's generated tokens are a
/// pure function of its prompt and the generation index (printable
/// ASCII, then `eos_token` last), so solo and batched runs must agree
/// token for token. A sampled slot draws each token with the real
/// sampler among that token and its two successors, keyed like the
/// executor by the seed and the token's absolute position. With
/// `draft_sampling` a sampled slot's drafts are drawn too, from the same
/// candidates in the opposite order of preference, and verified with the
/// real rule. Call counters witness that decode steps really batch and
/// that releases really happen.
///
/// A prompt that starts with [`FakeBatchBackend::SCRIPT`] scripts its own
/// reply ([`FakeBatchBackend::scripted_prompt`]): the candidates of each
/// reply token in turn, most likely first, then the EOS. Its drafts are
/// each token's least likely candidate, or drawn like any others.
pub struct FakeBatchBackend {
    pub eos_token: i32,
    /// MTP drafts per round; 0 (the default) keeps plain greedy decode.
    pub mtp: usize,
    /// Optional `c1` MTP draft width (`--mtp-c1-drafts`, Wave Q27).
    pub c1_draft_count: Option<usize>,
    /// Wave D10d (`--mtp-c1-adaptive-ema`): host-EMA adaptive solo `c1` draft length.
    pub c1_adaptive_ema: bool,
    /// Wave D13b (`--mtp-c1-deep-drafts` / `--mtp-c1-deep-context`): deterministic
    /// solo `c1` draft width once slot context position reaches `c1_deep_context`.
    pub c1_deep_drafts: Option<usize>,
    pub c1_deep_context: usize,
    pub batch_draft_count: Option<usize>,
    /// `--adaptive-mtp` (Unit P13): uniform-batch confidence early-exit.
    pub adaptive_mtp: Option<AdaptiveMtpConfig>,
    /// Optional scripted per-step draft confidence probabilities for
    /// deterministic `--adaptive-mtp` tests.
    pub fake_draft_probs: Option<Vec<f32>>,
    /// Witness: verified draft lengths of every request in each `mtp_round`.
    pub verified_draft_lens: Vec<Vec<usize>>,
    /// `--draft-sampling` (docs/sampling.md).
    pub draft_sampling: bool,
    /// 1-indexed prefill/decode call that fails once (error-path tests).
    pub fail_prefill_on_call: Option<usize>,
    pub fail_decode_on_call: Option<usize>,
    /// 1-indexed MTP round call that fails (error-path tests).
    pub fail_mtp_on_call: Option<usize>,
    /// 1-indexed fork call that fails (error-path tests).
    pub fail_fork_on_call: Option<usize>,
    /// `set_sampling` fails (error-path tests).
    pub refuse_sampling: bool,
    pub fork_calls: usize,
    /// Forks that came through `retain` (prefix-cache copies).
    pub retain_calls: usize,
    /// Every fork: (source slot, new slot, rows the source had prefilled).
    pub forks: Vec<(usize, usize, usize)>,
    /// Every prefill chunk in call order: (slot, rows).
    pub prefill_log: Vec<(usize, usize)>,
    /// Prefix rows copied by forks, summed; shared like
    /// `shared_multi_decode_steps`.
    pub shared_fork_rows: Option<Arc<std::sync::atomic::AtomicUsize>>,
    /// Sleep per decode step (lets HTTP tests observe true concurrency).
    pub decode_delay: std::time::Duration,
    pub prefill_calls: usize,
    pub decode_calls: usize,
    pub mtp_calls: usize,
    /// Number of MTP verify rounds that launched a next-round draft chain
    /// (at least one request in the round did not finish).
    pub draft_chains_run: usize,
    /// Number of per-slot next-round draft chains generated across MTP rounds.
    pub drafted_slots: usize,
    /// Decode/MTP calls that carried more than one request, shared
    /// with the test that owns the backend through a worker thread
    /// (where the plain counters above are unreachable).
    pub shared_multi_decode_steps: Option<Arc<std::sync::atomic::AtomicUsize>>,
    pub max_decode_batch: usize,
    pub max_mtp_batch: usize,
    pub max_prefill_batch: usize,
    /// Chunk lengths in each multi-request prefill call, in FIFO order.
    pub prefill_batch_rows: Vec<Vec<usize>>,
    pub admitted: usize,
    pub released: usize,
    /// `released`, shared with a test that drops the engine.
    pub shared_released: Option<Arc<std::sync::atomic::AtomicUsize>>,
    pub slots: std::collections::HashMap<usize, FakeSlot>,
    /// Live slots the fake allows, like the executors' `--slots`.
    pub slot_limit: usize,
    /// Slots as they were at release, in release order (test witness
    /// for per-slot accepts/positions after a request finishes).
    pub finished_slots: Vec<FakeSlot>,
    /// Accepted counts of every MTP round call, in call order.
    pub round_accepts: Vec<Vec<usize>>,
    pub next_slot: usize,
    /// Pipelined MTP (Unit OOO): groups are slot parity, a staged
    /// group's round runs on the next pipelined call or drain.
    pub mtp_pipeline: bool,
    pub pipeline_pending: Option<Vec<FakeRoundInput>>,
    /// The staged group's forced rows, beside `pipeline_pending`.
    pub pipeline_forced: Vec<ForcedRows>,
    /// The staged group's completion stop criteria, beside `pipeline_pending`.
    pub pipeline_stop: MtpDraftStop,
    /// Pipelined calls that ran with a group staged (witness).
    pub pipeline_steps: usize,
    /// Parity the next pipeline fill prefers; toggles per fill.
    pub pipeline_next_fill: usize,
    /// Overlapped prefill (Unit IIII): a staged step's chunks reach the
    /// slots only when it finishes, and every call the real generator
    /// rejects while a step is staged fails here too.
    pub prefill_overlap: bool,
    pub prefill_staged: Option<FakeStagedPrefill>,
    /// Staged steps finished by the next overlapped call (witness).
    pub prefill_overlap_steps: usize,
    /// Staged steps finished by a drain (witness).
    pub prefill_drains: usize,
    /// Mixed-turn overlap (Unit P8, `--overlap-mixed-turns`).
    pub overlap_mixed_turns: bool,
    /// Rebalance A/B pipeline groups (Unit P8, `--rebalance-groups`).
    pub rebalance_groups: bool,
    /// Explicit A/B group overrides per slot (defaults to `slot % 2`).
    pub slot_groups: std::collections::HashMap<usize, usize>,
    /// Pipeline group (0 or 1) of `pipeline_pending`, or `None` when staged
    /// as a mixed-turn full-decode batch.
    pub pipeline_pending_group: Option<usize>,
    /// Witness: mixed steps finishing `PendingPrefill` on GPU 1 while staging
    /// decode verify on GPU 0.
    pub mixed_prefill_r1_decode_r0_steps: usize,
    /// Witness: mixed steps finishing `PendingMtp` on GPU 1 while staging
    /// prefill on GPU 0.
    pub mixed_decode_r1_prefill_r0_steps: usize,
    /// Witness: count of A/B rebalance moves performed.
    pub group_rebalances: usize,
    /// Witness: `(len_group_0, len_group_1)` observed at each `mtp_round_pipelined`
    /// boundary after any rebalancing.
    pub group_size_history: Vec<(usize, usize)>,
    /// 1-indexed failure injection for mixed-overlap calls.
    pub fail_mixed_prefill_overlap_on_call: Option<usize>,
    pub fail_mixed_decode_overlap_on_call: Option<usize>,
    pub mixed_prefill_overlap_calls: usize,
    pub mixed_decode_overlap_calls: usize,
    /// Witness (Wave Q16): recorded `next_chunk_hint` passed to
    /// `prefill_overlapped_with_hint` on each overlapped prefill call.
    pub recorded_prefill_hints: Vec<Option<(usize, Vec<i64>)>>,
}

/// One request's input to a round of the fake: slot, current token, drafts.
pub type FakeRoundInput = (usize, i64, Vec<i32>);

/// One staged prefill step of the fake: each chunk's slot, tokens,
/// `next_first` and `want_drafts`.
pub struct FakeStagedPrefill {
    pub chunks: Vec<(usize, Vec<i64>, Option<i64>, bool)>,
    pub flattened: bool,
}

impl Default for FakeBatchBackend {
    fn default() -> Self {
        Self {
            eos_token: super::tokenizer::MOCK_EOS,
            mtp: 0,
            c1_draft_count: None,
            c1_adaptive_ema: false,
            c1_deep_drafts: None,
            c1_deep_context: DEFAULT_MTP_C1_DEEP_CONTEXT,
            batch_draft_count: None,
            adaptive_mtp: None,
            fake_draft_probs: None,
            verified_draft_lens: Vec::new(),
            draft_sampling: false,
            fail_prefill_on_call: None,
            fail_decode_on_call: None,
            fail_mtp_on_call: None,
            fail_fork_on_call: None,
            refuse_sampling: false,
            fork_calls: 0,
            retain_calls: 0,
            forks: Vec::new(),
            prefill_log: Vec::new(),
            shared_fork_rows: None,
            decode_delay: std::time::Duration::ZERO,
            prefill_calls: 0,
            decode_calls: 0,
            mtp_calls: 0,
            draft_chains_run: 0,
            drafted_slots: 0,
            shared_multi_decode_steps: None,
            max_decode_batch: 0,
            max_mtp_batch: 0,
            max_prefill_batch: 0,
            prefill_batch_rows: Vec::new(),
            admitted: 0,
            released: 0,
            shared_released: None,
            slots: std::collections::HashMap::new(),
            slot_limit: MAX_REQUESTS,
            finished_slots: Vec::new(),
            round_accepts: Vec::new(),
            next_slot: 0,
            mtp_pipeline: false,
            pipeline_pending: None,
            pipeline_forced: Vec::new(),
            pipeline_stop: MtpDraftStop::default(),
            pipeline_steps: 0,
            pipeline_next_fill: 0,
            prefill_overlap: false,
            prefill_staged: None,
            prefill_overlap_steps: 0,
            prefill_drains: 0,
            overlap_mixed_turns: false,
            rebalance_groups: false,
            slot_groups: std::collections::HashMap::new(),
            pipeline_pending_group: None,
            mixed_prefill_r1_decode_r0_steps: 0,
            mixed_decode_r1_prefill_r0_steps: 0,
            group_rebalances: 0,
            group_size_history: Vec::new(),
            fail_mixed_prefill_overlap_on_call: None,
            fail_mixed_decode_overlap_on_call: None,
            mixed_prefill_overlap_calls: 0,
            mixed_decode_overlap_calls: 0,
            recorded_prefill_hints: Vec::new(),
        }
    }
}

impl FakeBatchBackend {
    pub fn fake_group_of(&self, slot: usize) -> usize {
        self.slot_groups.get(&slot).copied().unwrap_or(slot % 2)
    }
    pub fn live_slots(&self) -> usize {
        self.slots.len()
    }

    fn reply_len(prompt: &[i64]) -> usize {
        3 + (prompt.first().copied().unwrap_or(0).unsigned_abs() % 4) as usize
    }

    /// First id of a prompt that scripts its reply; no tokenizer yields it.
    pub const SCRIPT: i64 = -1;
    /// Ends each reply token's candidates in a scripted prompt.
    const SCRIPT_NEXT: i64 = -2;

    /// A prompt whose reply is `reply`, each token given as its
    /// candidates, most likely first, and then the EOS.
    pub fn scripted_prompt(reply: &[&[i32]]) -> Vec<i64> {
        let mut prompt = vec![Self::SCRIPT];
        for candidates in reply {
            prompt.extend(candidates.iter().map(|id| i64::from(*id)));
            prompt.push(Self::SCRIPT_NEXT);
        }
        prompt
    }

    /// A scripted prompt's candidates for reply token `generation`, or
    /// the EOS alone past its end. None for any other prompt.
    fn scripted(eos_token: i32, prompt: &[i64], generation: usize) -> Option<Vec<i32>> {
        let (first, script) = prompt.split_first()?;
        if *first != Self::SCRIPT {
            return None;
        }
        // The last piece is what follows the final separator: a token still being prefilled.
        let mut tokens: Vec<&[i64]> = script.split(|id| *id == Self::SCRIPT_NEXT).collect();
        tokens.pop();
        Some(
            tokens
                .get(generation)
                .map_or(vec![eos_token], |candidates| {
                    candidates.iter().map(|id| *id as i32).collect()
                }),
        )
    }

    fn token(eos_token: i32, prompt: &[i64], generation: usize) -> i32 {
        if let Some(candidates) = Self::scripted(eos_token, prompt, generation) {
            return candidates[0];
        }
        if generation + 1 >= Self::reply_len(prompt) {
            return eos_token;
        }
        let mut hash: u64 = 0x100_0000_01b3;
        for id in prompt {
            hash = (hash ^ (*id as u64).wrapping_add(1)).wrapping_mul(0x100_0000_0193);
        }
        hash ^= (generation as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        33 + (hash % 90) as i32
    }

    /// The target's candidates for one token: the greedy token and its two
    /// successors, most likely first, or the EOS alone.
    fn candidates(eos_token: i32, prompt: &[i64], generation: usize) -> (Vec<f32>, Vec<i32>) {
        if let Some(ids) = Self::scripted(eos_token, prompt, generation) {
            let logits = (0..ids.len()).map(|rank| 1.0 - 0.5 * rank as f32).collect();
            return (logits, ids);
        }
        let greedy = Self::token(eos_token, prompt, generation);
        if greedy == eos_token {
            (vec![0.0], vec![greedy])
        } else {
            (vec![1.0, 0.5, 0.0], vec![greedy, greedy + 1, greedy + 2])
        }
    }

    /// `token` for a slot with `sampling`: the reply keeps its length, and
    /// each token before the EOS is drawn among the greedy one and its two
    /// successors; with the `proposal` its draft came from, by the
    /// speculative-sampling rule.
    fn slot_token(
        eos_token: i32,
        prompt: &[i64],
        generation: usize,
        sampling: Option<&Sampling>,
        proposal: Option<&Proposal>,
    ) -> i32 {
        let Some(sampling) = sampling else {
            return Self::token(eos_token, prompt, generation);
        };
        let (logits, ids) = Self::candidates(eos_token, prompt, generation);
        verify(
            &logits,
            &ids,
            ids[0],
            sampling,
            (prompt.len() + generation) as u64,
            |_| 0,
            proposal,
        )
    }

    fn free_slot(&self) -> Result<(), ApiError> {
        if self.slots.len() >= self.slot_limit {
            return Err(ApiError::internal("fake backend has no free slot"));
        }
        Ok(())
    }

    fn no_staged_prefill(&self, what: &str) -> Result<(), ApiError> {
        if self.prefill_staged.is_some() {
            return Err(ApiError::internal(format!(
                "fake backend {what} while a prefill step is staged"
            )));
        }
        Ok(())
    }

    fn finish_staged_prefill(&mut self) -> Result<Vec<BatchPrefillOutcome>, ApiError> {
        let Some(staged) = self.prefill_staged.take() else {
            return Ok(Vec::new());
        };
        let inputs: Vec<_> = staged
            .chunks
            .iter()
            .map(|(slot, ids, next_first, want_drafts)| BatchPrefillInput {
                slot: *slot,
                token_ids: ids,
                next_first: *next_first,
                want_drafts: *want_drafts,
            })
            .collect();
        if staged.flattened {
            return self.prefill_chunks(&inputs);
        }
        let input = &inputs[0];
        let (next_token, drafts) = if self.mtp > 0 {
            self.prefill_chunk_mtp(
                input.slot,
                input.token_ids,
                input.next_first,
                input.want_drafts,
            )?
        } else {
            (self.prefill_chunk(input.slot, input.token_ids)?, Vec::new())
        };
        Ok(vec![BatchPrefillOutcome { next_token, drafts }])
    }

    /// Drafts the fake drafter produces for a slot about to emit
    /// generation `generation` in round `round`: the true next tokens
    /// for a planned prefix, then a token that is certainly wrong, so
    /// greedy acceptance lands exactly on the planned count. The plan
    /// cycles through `0..=drafts` across rounds and is offset per
    /// prompt, so one round mixes different accepted counts and every
    /// slot's drafts are its own.
    fn make_drafts(
        eos_token: i32,
        prompt: &[i64],
        generation: usize,
        round: usize,
        drafts: usize,
        sampling: Option<&Sampling>,
        draft_sampling: bool,
    ) -> (Vec<i32>, Vec<Proposal>) {
        // Drawn drafts: one per position from the drafter's distribution,
        // keyed like the executor's by the token's absolute position.
        if let (true, Some(sampling)) = (draft_sampling, sampling) {
            let proposals: Option<Vec<Proposal>> = (generation..generation + drafts)
                .map(|generation| {
                    let (mut logits, ids) = Self::candidates(eos_token, prompt, generation);
                    logits.reverse();
                    draft(&logits, &ids, sampling, (prompt.len() + generation) as u64)
                })
                .collect();
            if let Some(proposals) = proposals {
                return (proposals.iter().map(|p| p.token).collect(), proposals);
            }
        }
        if Self::scripted(eos_token, prompt, generation).is_some() {
            let drafts = (generation..generation + drafts)
                .map(|generation| {
                    let (_, ids) = Self::candidates(eos_token, prompt, generation);
                    *ids.last().expect("a scripted token has a candidate")
                })
                .collect();
            return (drafts, Vec::new());
        }
        let seed = prompt.iter().fold(0usize, |acc, id| {
            acc.wrapping_add(id.unsigned_abs() as usize)
        });
        let planned = (seed + round) % (drafts + 1);
        let drafts = (0..drafts)
            .map(|index| {
                let target =
                    Self::slot_token(eos_token, prompt, generation + index, sampling, None);
                if index < planned {
                    target
                } else {
                    target + 1000
                }
            })
            .collect();
        (drafts, Vec::new())
    }

    fn fake_draft_prob(prompt: &[i64], generation: usize, step: usize) -> f32 {
        let mut hash: u64 = 0x517c_c1b7_2722_0a95;
        for id in prompt {
            hash = (hash ^ (*id as u64).wrapping_add(1)).wrapping_mul(0x100_0000_0193);
        }
        hash ^= ((generation as u64) << 8) ^ (step as u64);
        hash = hash.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        0.15 + 0.80 * (((hash >> 32) % 100) as f32 / 99.0)
    }

    fn adaptive_draft_len(
        adaptive: Option<AdaptiveMtpConfig>,
        max_drafts: usize,
        fake_draft_probs: Option<&[f32]>,
        slots: &[(&[i64], usize, &[Proposal])],
    ) -> usize {
        let Some(config) = adaptive.filter(|cfg| cfg.applies_to_batch(slots.len())) else {
            return max_drafts;
        };
        let mut cum_conf = vec![1.0_f32; slots.len()];
        for step in 1..=max_drafts {
            let step_probs: Vec<f32> = slots
                .iter()
                .map(|(prompt, generation, proposals)| {
                    if let Some(scripted) = fake_draft_probs {
                        scripted.get(step - 1).copied().unwrap_or(1.0)
                    } else if let Some(proposal) = proposals.get(step - 1) {
                        proposal.drawn_prob()
                    } else {
                        Self::fake_draft_prob(prompt, *generation, step)
                    }
                })
                .collect();
            if should_stop_adaptive(config, step, max_drafts, &mut cum_conf, &step_probs) {
                return step;
            }
        }
        max_drafts
    }
}

impl BatchBackend for FakeBatchBackend {
    type Slot = usize;

    fn slots(&self) -> usize {
        self.slot_limit
    }

    fn admit(&mut self) -> Result<Self::Slot, ApiError> {
        self.free_slot()?;
        let slot = self.next_slot;
        self.next_slot += 1;
        self.admitted += 1;
        self.slots.insert(
            slot,
            FakeSlot {
                prompt: Vec::new(),
                decode_count: 0,
                last_output: None,
                drafts: Vec::new(),
                generation: 0,
                position: -1,
                accepts: Vec::new(),
                absorb_calls: 0,
                round: 0,
                absorbed_next: None,
                sampling: None,
                proposals: Vec::new(),
                c1_ema: self.c1_adaptive_ema.then(C1AdaptiveEma::new),
            },
        );
        Ok(slot)
    }

    fn fork(&mut self, source: Self::Slot) -> Result<Self::Slot, ApiError> {
        self.no_staged_prefill("fork")?;
        self.fork_calls += 1;
        if self.fail_fork_on_call == Some(self.fork_calls) {
            return Err(ApiError::internal("fake backend fork failure"));
        }
        let fake = self
            .slots
            .get(&source)
            .ok_or_else(|| ApiError::internal("fake backend fork of a released slot"))?;
        // A slot that has answered holds its own request's reply state;
        // a fork of it would hand that state to another request.
        if fake.decode_count > 0 || fake.generation > 0 {
            return Err(ApiError::internal(
                "fake backend fork of a slot that already generates",
            ));
        }
        let mut copy = fake.clone();
        copy.sampling = None;
        copy.proposals.clear();
        copy.c1_ema = self.c1_adaptive_ema.then(C1AdaptiveEma::new);
        self.free_slot()?;
        let slot = self.next_slot;
        self.next_slot += 1;
        self.forks.push((source, slot, copy.prompt.len()));
        if let Some(rows) = &self.shared_fork_rows {
            rows.fetch_add(copy.prompt.len(), std::sync::atomic::Ordering::Relaxed);
        }
        self.slots.insert(slot, copy);
        Ok(slot)
    }

    fn retain(&mut self, source: Self::Slot) -> Result<Self::Slot, ApiError> {
        self.retain_calls += 1;
        self.fork(source)
    }

    fn set_sampling(
        &mut self,
        slot: Self::Slot,
        sampling: Sampling,
        _reply_start: usize,
    ) -> Result<(), ApiError> {
        if self.refuse_sampling {
            return Err(ApiError::internal("fake backend sampling failure"));
        }
        let fake = self
            .slots
            .get_mut(&slot)
            .ok_or_else(|| ApiError::internal("fake backend sampling on a released slot"))?;
        fake.sampling = Some(sampling);
        Ok(())
    }

    fn prefill_chunk(&mut self, slot: Self::Slot, token_ids: &[i64]) -> Result<i32, ApiError> {
        self.no_staged_prefill("prefill")?;
        self.prefill_calls += 1;
        if self.fail_prefill_on_call == Some(self.prefill_calls) {
            return Err(ApiError::internal("fake backend prefill failure"));
        }
        self.prefill_log.push((slot, token_ids.len()));
        let fake = self
            .slots
            .get_mut(&slot)
            .ok_or_else(|| ApiError::internal("fake backend prefill on a released slot"))?;
        fake.prompt.extend_from_slice(token_ids);
        let token = Self::slot_token(
            self.eos_token,
            &fake.prompt,
            0,
            fake.sampling.as_ref(),
            None,
        );
        fake.last_output = Some(token);
        Ok(token)
    }

    fn decode_step(
        &mut self,
        inputs: &[(Self::Slot, i64)],
        forced: &[ForcedRows],
    ) -> Result<Vec<(i32, Option<i32>)>, ApiError> {
        self.no_staged_prefill("decode")?;
        self.decode_calls += 1;
        self.max_decode_batch = self.max_decode_batch.max(inputs.len());
        if inputs.len() > 1
            && let Some(counter) = &self.shared_multi_decode_steps
        {
            counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        if self.fail_decode_on_call == Some(self.decode_calls) {
            return Err(ApiError::internal("fake backend decode failure"));
        }
        if !self.decode_delay.is_zero() {
            std::thread::sleep(self.decode_delay);
        }
        let mut next = Vec::with_capacity(inputs.len());
        for (index, (slot, input)) in inputs.iter().enumerate() {
            let fake = self
                .slots
                .get_mut(slot)
                .ok_or_else(|| ApiError::internal("fake backend decode on a released slot"))?;
            if fake.last_output.map(i64::from) != Some(*input) {
                return Err(ApiError::internal(
                    "fake backend decode input is not this slot's last output",
                ));
            }
            fake.decode_count += 1;
            let token = Self::slot_token(
                self.eos_token,
                &fake.prompt,
                fake.decode_count,
                fake.sampling.as_ref(),
                None,
            );
            let (accepted, replaced) = forced_accept(&[], &[token], forced_rows_of(forced, index))
                .map_err(|error| ApiError::internal(error.to_string()))?;
            fake.last_output = Some(accepted.bonus);
            next.push((accepted.bonus, replaced.first().map(|(_, token)| *token)));
        }
        Ok(next)
    }

    fn release(&mut self, slot: Self::Slot) -> Result<(), ApiError> {
        if self
            .pipeline_pending
            .as_ref()
            .is_some_and(|pending| pending.iter().any(|(staged, _, _)| *staged == slot))
        {
            return Err(ApiError::internal(
                "fake backend release of a staged pipelined slot",
            ));
        }
        if self
            .prefill_staged
            .as_ref()
            .is_some_and(|staged| staged.chunks.iter().any(|chunk| chunk.0 == slot))
        {
            return Err(ApiError::internal(
                "fake backend release of a slot whose prefill chunk is staged",
            ));
        }
        self.slot_groups.remove(&slot);
        let Some(finished) = self.slots.remove(&slot) else {
            return Err(ApiError::internal("fake backend double release"));
        };
        self.finished_slots.push(finished);
        self.released += 1;
        if let Some(released) = &self.shared_released {
            released.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        Ok(())
    }

    fn draft_count(&self) -> usize {
        self.mtp
    }

    fn max_draft_count(&self) -> usize {
        if self.mtp == 0 {
            0
        } else {
            self.mtp.max(self.c1_draft_count.unwrap_or(0))
        }
    }

    fn adaptive_mtp_enabled(&self) -> bool {
        self.adaptive_mtp.is_some()
    }

    fn variable_draft_lengths(&self) -> bool {
        self.adaptive_mtp.is_some()
            || self.c1_draft_count.is_some_and(|c1| c1 != self.mtp)
            || self.c1_adaptive_ema
            || self.c1_deep_drafts.is_some()
            || self
                .batch_draft_count
                .is_some_and(|batch_d| batch_d != self.mtp)
    }

    fn prefill_chunk_mtp(
        &mut self,
        slot: Self::Slot,
        token_ids: &[i64],
        next_first: Option<i64>,
        want_drafts: bool,
    ) -> Result<(i32, Vec<i32>), ApiError> {
        self.no_staged_prefill("prefill")?;
        self.prefill_calls += 1;
        if self.fail_prefill_on_call == Some(self.prefill_calls) {
            return Err(ApiError::internal("fake backend prefill failure"));
        }
        self.prefill_log.push((slot, token_ids.len()));
        let eos = self.eos_token;
        let is_solo = self.slots.len() <= 1;
        let base_c1 = self.c1_draft_count.unwrap_or(self.mtp);
        let c1_deep_drafts = self.c1_deep_drafts;
        let c1_deep_context = self.c1_deep_context;
        let mtp = self.mtp;
        let adaptive_mtp = self.adaptive_mtp;
        let fake_draft_probs = self.fake_draft_probs.clone();
        let draft_sampling = self.draft_sampling;
        let fake = self
            .slots
            .get_mut(&slot)
            .ok_or_else(|| ApiError::internal("fake backend prefill on a released slot"))?;
        if fake
            .absorbed_next
            .is_some_and(|next| token_ids.first() != Some(&next))
        {
            return Err(ApiError::internal(
                "fake backend prefill chunk does not start with the token its drafter absorbed",
            ));
        }
        fake.absorbed_next = next_first;
        fake.absorb_calls += 1;
        fake.prompt.extend_from_slice(token_ids);
        let token = Self::slot_token(eos, &fake.prompt, 0, fake.sampling.as_ref(), None);
        if next_first.is_some() {
            return Ok((token, Vec::new()));
        }
        fake.last_output = Some(token);
        fake.generation = 1;
        fake.position = fake.prompt.len() as i64 - 1;
        fake.round = 0;
        let slot_position = (fake.position + 1).max(0) as usize;
        let drafts = if is_solo {
            if let Some(deep) = c1_deep_drafts
                && slot_position >= c1_deep_context
            {
                deep
            } else {
                base_c1
            }
        } else {
            mtp
        };
        let (mut drafted, mut proposals) = if want_drafts {
            let sampling = fake.sampling.as_ref();
            Self::make_drafts(eos, &fake.prompt, 1, 0, drafts, sampling, draft_sampling)
        } else {
            (Vec::new(), Vec::new())
        };
        if want_drafts && adaptive_mtp.is_some() {
            let k = Self::adaptive_draft_len(
                adaptive_mtp,
                drafts,
                fake_draft_probs.as_deref(),
                &[(&fake.prompt, 1, &proposals)],
            );
            drafted.truncate(k);
            proposals.truncate(k);
        }
        fake.drafts = drafted.clone();
        fake.proposals = proposals;
        Ok((token, drafted))
    }

    fn prefill_chunks(
        &mut self,
        inputs: &[BatchPrefillInput<'_, Self::Slot>],
    ) -> Result<Vec<BatchPrefillOutcome>, ApiError> {
        self.no_staged_prefill("prefill")?;
        self.max_prefill_batch = self.max_prefill_batch.max(inputs.len());
        self.prefill_batch_rows
            .push(inputs.iter().map(|input| input.token_ids.len()).collect());
        let mtp = self.mtp > 0;
        let batch_override = (inputs.len() >= MTP_BATCH_DRAFTS_MIN_BATCH)
            .then_some(self.batch_draft_count)
            .flatten();
        let mut outcomes = Vec::with_capacity(inputs.len());
        for input in inputs {
            let (next_token, mut drafts) = if mtp {
                self.prefill_chunk_mtp(
                    input.slot,
                    input.token_ids,
                    input.next_first,
                    input.want_drafts,
                )?
            } else {
                (self.prefill_chunk(input.slot, input.token_ids)?, Vec::new())
            };
            if let Some(batch_d) = batch_override
                && drafts.len() > batch_d
            {
                drafts.truncate(batch_d);
                if let Some(fake) = self.slots.get_mut(&input.slot) {
                    fake.drafts.truncate(batch_d);
                    fake.proposals.truncate(batch_d);
                }
            }
            outcomes.push(BatchPrefillOutcome { next_token, drafts });
        }
        Ok(outcomes)
    }

    fn mtp_round(
        &mut self,
        inputs: &[(Self::Slot, i64, Vec<i32>)],
        forced: &[ForcedRows],
    ) -> Result<Vec<MtpRoundOutcome>, ApiError> {
        self.mtp_round_with_stop(inputs, forced, &MtpDraftStop::default())
    }

    fn mtp_round_with_stop(
        &mut self,
        inputs: &[(Self::Slot, i64, Vec<i32>)],
        forced: &[ForcedRows],
        draft_stop: &MtpDraftStop,
    ) -> Result<Vec<MtpRoundOutcome>, ApiError> {
        self.no_staged_prefill("MTP round")?;
        self.mtp_calls += 1;
        self.max_mtp_batch = self.max_mtp_batch.max(inputs.len());
        if inputs.len() > 1
            && let Some(counter) = &self.shared_multi_decode_steps
        {
            counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        if self.fail_mtp_on_call == Some(self.mtp_calls) {
            return Err(ApiError::internal("fake backend MTP round failure"));
        }
        if !self.decode_delay.is_zero() {
            std::thread::sleep(self.decode_delay);
        }
        // Validate every input before mutating any slot: a round that
        // hands one request another's current token or drafts fails
        // here, exactly the cross-request mutations the tests inject.
        let adaptive = self.adaptive_mtp;
        let max_drafts = self.max_draft_count();
        let variable = self.variable_draft_lengths();
        for (slot, current, drafts) in inputs {
            let fake = self
                .slots
                .get(slot)
                .ok_or_else(|| ApiError::internal("fake backend MTP round on a released slot"))?;
            if fake.last_output.map(i64::from) != Some(*current) {
                return Err(ApiError::internal(
                    "fake backend MTP current token is not this slot's last output",
                ));
            }
            let len_bad = if variable {
                drafts.is_empty() || drafts.len() > max_drafts
            } else {
                drafts.len() != max_drafts
            };
            if len_bad || *drafts != fake.drafts {
                return Err(ApiError::internal(
                    "fake backend MTP drafts are not this slot's drafts",
                ));
            }
        }
        let verify_k = if variable {
            inputs.iter().map(|(_, _, d)| d.len()).min().unwrap_or(0)
        } else {
            self.mtp
        };
        self.verified_draft_lens.push(vec![verify_k; inputs.len()]);
        let eos = self.eos_token;
        let is_solo_c1 = self.slots.len() <= 1 && inputs.len() <= 1;
        let base_c1 = self.c1_draft_count.unwrap_or(self.mtp);
        let c1_adaptive_ema = self.c1_adaptive_ema;
        let c1_deep_drafts = self.c1_deep_drafts;
        let c1_deep_context = self.c1_deep_context;
        let mut draft_count = if is_solo_c1 {
            base_c1
        } else if inputs.len() >= MTP_BATCH_DRAFTS_MIN_BATCH
            && let Some(batch_d) = self.batch_draft_count
        {
            batch_d
        } else {
            self.mtp
        };
        let draft_sampling = self.draft_sampling;
        let mut verified = Vec::with_capacity(inputs.len());
        let mut next_candidates = Vec::with_capacity(inputs.len());
        for (index, (slot, _, drafts)) in inputs.iter().enumerate() {
            let fake = self.slots.get_mut(slot).expect("validated slot");
            let verify_drafts = &drafts[..verify_k];
            // The presented drafts are the slot's own (validated above), so its
            // proposals, when it has any, are theirs; the bonus row has none.
            let target: Vec<i32> = (0..=verify_k)
                .map(|index| {
                    let proposal = (index < verify_k)
                        .then(|| fake.proposals.get(index))
                        .flatten();
                    Self::slot_token(
                        eos,
                        &fake.prompt,
                        fake.generation + index,
                        fake.sampling.as_ref(),
                        proposal,
                    )
                })
                .collect();
            let slot_forced: ForcedRows = if variable && verify_k < drafts.len() {
                forced_rows_of(forced, index)
                    .iter()
                    .copied()
                    .filter(|(row, _)| *row <= verify_k)
                    .collect()
            } else {
                forced_rows_of(forced, index).to_vec()
            };
            let (accepted, replaced) = forced_accept(verify_drafts, &target, &slot_forced)
                .map_err(|error| ApiError::internal(error.to_string()))?;
            fake.position += accepted.count as i64 + 1;
            if is_solo_c1 {
                if let Some(deep) = c1_deep_drafts {
                    let slot_position = (fake.position + 1).max(0) as usize;
                    draft_count = if slot_position >= c1_deep_context {
                        deep
                    } else {
                        base_c1
                    };
                } else if c1_adaptive_ema {
                    let ema = fake.c1_ema.get_or_insert_with(C1AdaptiveEma::new);
                    ema.observe(accepted.count);
                    draft_count = ema.draft_count(base_c1);
                }
            }
            fake.accepts.push(accepted.count);
            fake.generation += accepted.emitted.len();
            fake.last_output = Some(*accepted.emitted.last().expect("round emits"));
            fake.round += 1;
            let finishing = draft_stop.finishes(index, &accepted.emitted);
            if finishing {
                verified.push((*slot, accepted, replaced));
                next_candidates.push(None);
            } else {
                let (next_drafts, proposals) = Self::make_drafts(
                    eos,
                    &fake.prompt,
                    fake.generation,
                    fake.round,
                    draft_count,
                    fake.sampling.as_ref(),
                    draft_sampling,
                );
                verified.push((*slot, accepted, replaced));
                next_candidates.push(Some((
                    fake.prompt.clone(),
                    fake.generation,
                    next_drafts,
                    proposals,
                )));
            }
        }
        let active_count = next_candidates.iter().filter(|c| c.is_some()).count();
        if active_count > 0 {
            self.draft_chains_run += 1;
            self.drafted_slots += active_count;
        }
        let next_k = if adaptive.is_some() && active_count > 0 {
            let meta: Vec<(&[i64], usize, &[Proposal])> = next_candidates
                .iter()
                .flatten()
                .map(|(prompt, generation, _, proposals)| {
                    (prompt.as_slice(), *generation, proposals.as_slice())
                })
                .collect();
            Self::adaptive_draft_len(
                adaptive,
                draft_count,
                self.fake_draft_probs.as_deref(),
                &meta,
            )
        } else {
            draft_count
        };
        let mut outcomes = Vec::with_capacity(inputs.len());
        for ((slot, accepted, replaced), candidate) in verified.into_iter().zip(next_candidates) {
            let fake = self.slots.get_mut(&slot).expect("validated slot");
            let next_drafts = match candidate {
                Some((_, _, mut next_drafts, mut proposals)) => {
                    next_drafts.truncate(next_k);
                    proposals.truncate(next_k);
                    fake.drafts = next_drafts.clone();
                    fake.proposals = proposals;
                    next_drafts
                }
                None => {
                    fake.drafts.clear();
                    fake.proposals.clear();
                    Vec::new()
                }
            };
            outcomes.push(MtpRoundOutcome {
                emitted: accepted.emitted,
                accepted: accepted.count,
                next_drafts,
                replaced,
            });
        }
        self.round_accepts
            .push(outcomes.iter().map(|outcome| outcome.accepted).collect());
        Ok(outcomes)
    }

    fn prefill_overlap_enabled(&self) -> bool {
        self.prefill_overlap
    }

    fn prefill_staged(&self) -> bool {
        self.prefill_staged.is_some()
    }

    fn prefill_overlapped(
        &mut self,
        inputs: &[BatchPrefillInput<'_, Self::Slot>],
        flattened: bool,
    ) -> Result<(), ApiError> {
        if self.pipeline_pending.is_some() {
            return Err(ApiError::internal(
                "fake backend overlapped prefill while an MTP group is staged",
            ));
        }
        if inputs.is_empty() || (!flattened && inputs.len() != 1) {
            return Err(ApiError::internal(
                "fake backend overlapped prefill needs one chunk unless flattened",
            ));
        }
        if self.prefill_staged.is_some() {
            self.prefill_overlap_steps += 1;
        }
        self.finish_staged_prefill()?;
        if inputs
            .iter()
            .any(|input| !self.slots.contains_key(&input.slot))
        {
            return Err(ApiError::internal(
                "fake backend prefill on a released slot",
            ));
        }
        self.prefill_staged = Some(FakeStagedPrefill {
            chunks: inputs
                .iter()
                .map(|input| {
                    (
                        input.slot,
                        input.token_ids.to_vec(),
                        input.next_first,
                        input.want_drafts,
                    )
                })
                .collect(),
            flattened,
        });
        Ok(())
    }

    fn prefill_overlapped_with_hint(
        &mut self,
        inputs: &[BatchPrefillInput<'_, Self::Slot>],
        flattened: bool,
        next_chunk_hint: Option<(Self::Slot, &[i64])>,
    ) -> Result<(), ApiError> {
        self.recorded_prefill_hints
            .push(next_chunk_hint.map(|(slot, ids)| (slot, ids.to_vec())));
        self.prefill_overlapped(inputs, flattened)
    }

    fn prefill_drain(&mut self) -> Result<Vec<BatchPrefillOutcome>, ApiError> {
        if self.prefill_staged.is_some() {
            self.prefill_drains += 1;
        }
        self.finish_staged_prefill()
    }

    fn prefill_overlapped_with_mtp_finish(
        &mut self,
        inputs: &[BatchPrefillInput<'_, Self::Slot>],
        flattened: bool,
    ) -> Result<Vec<(Self::Slot, MtpRoundOutcome)>, ApiError> {
        if !self.overlap_mixed_turns || !self.prefill_overlap || self.mtp == 0 {
            return Err(ApiError::internal(
                "fake backend mixed prefill+MTP overlap is disabled",
            ));
        }
        self.no_staged_prefill("mixed overlapped prefill")?;
        if inputs.is_empty() || (!flattened && inputs.len() != 1) {
            return Err(ApiError::internal(
                "fake backend mixed overlapped prefill needs one chunk unless flattened",
            ));
        }
        let Some(pending) = self.pipeline_pending.take() else {
            return Err(ApiError::internal(
                "fake backend mixed overlapped prefill needs a staged MTP batch",
            ));
        };
        self.pipeline_pending_group = None;
        let pending_forced = std::mem::take(&mut self.pipeline_forced);
        if inputs
            .iter()
            .any(|input| pending.iter().any(|(slot, _, _)| *slot == input.slot))
        {
            return Err(ApiError::internal(
                "fake backend mixed overlapped prefill shares a slot with staged MTP",
            ));
        }
        if inputs
            .iter()
            .any(|input| !self.slots.contains_key(&input.slot))
        {
            return Err(ApiError::internal(
                "fake backend prefill on a released slot",
            ));
        }
        self.mixed_prefill_overlap_calls += 1;
        if self.fail_mixed_prefill_overlap_on_call == Some(self.mixed_prefill_overlap_calls) {
            return Err(ApiError::internal(
                "fake backend mixed prefill+MTP overlap failure",
            ));
        }
        let slots: Vec<_> = pending.iter().map(|(slot, _, _)| *slot).collect();
        let pending_stop = std::mem::take(&mut self.pipeline_stop);
        let outcomes = self.mtp_round_with_stop(&pending, &pending_forced, &pending_stop)?;
        self.mixed_decode_r1_prefill_r0_steps += 1;
        self.prefill_staged = Some(FakeStagedPrefill {
            chunks: inputs
                .iter()
                .map(|input| {
                    (
                        input.slot,
                        input.token_ids.to_vec(),
                        input.next_first,
                        input.want_drafts,
                    )
                })
                .collect(),
            flattened,
        });
        Ok(slots.into_iter().zip(outcomes).collect())
    }

    fn mtp_stage_overlapped_with_prefill_finish(
        &mut self,
        inputs: &[(Self::Slot, i64, Vec<i32>)],
        forced: &[ForcedRows],
    ) -> Result<(), ApiError> {
        self.mtp_stage_overlapped_with_prefill_finish_with_stop(
            inputs,
            forced,
            &MtpDraftStop::default(),
        )
    }

    fn mtp_stage_overlapped_with_prefill_finish_with_stop(
        &mut self,
        inputs: &[(Self::Slot, i64, Vec<i32>)],
        forced: &[ForcedRows],
        draft_stop: &MtpDraftStop,
    ) -> Result<(), ApiError> {
        if !self.overlap_mixed_turns || !self.prefill_overlap || self.mtp == 0 {
            return Err(ApiError::internal(
                "fake backend mixed MTP+prefill overlap is disabled",
            ));
        }
        if self.pipeline_pending.is_some() {
            return Err(ApiError::internal(
                "fake backend mixed MTP stage while another MTP batch is staged",
            ));
        }
        if inputs.is_empty() {
            return Err(ApiError::internal(
                "fake backend mixed MTP stage needs at least one input",
            ));
        }
        if let Some(staged) = &self.prefill_staged
            && inputs
                .iter()
                .any(|(slot, _, _)| staged.chunks.iter().any(|chunk| chunk.0 == *slot))
        {
            return Err(ApiError::internal(
                "fake backend mixed MTP stage shares a slot with staged prefill",
            ));
        }
        for (slot, current, drafts) in inputs {
            let fake = self
                .slots
                .get(slot)
                .ok_or_else(|| ApiError::internal("fake backend MTP stage on a released slot"))?;
            if fake.last_output.map(i64::from) != Some(*current) {
                return Err(ApiError::internal(
                    "fake backend MTP current token is not this slot's last output",
                ));
            }
            let len_bad = if self.variable_draft_lengths() {
                drafts.is_empty() || drafts.len() > self.max_draft_count()
            } else {
                drafts.len() != self.mtp
            };
            if len_bad || *drafts != fake.drafts {
                return Err(ApiError::internal(
                    "fake backend MTP drafts are not this slot's drafts",
                ));
            }
        }
        self.mixed_decode_overlap_calls += 1;
        if self.fail_mixed_decode_overlap_on_call == Some(self.mixed_decode_overlap_calls) {
            self.prefill_staged = None;
            return Err(ApiError::internal(
                "fake backend mixed MTP+prefill overlap failure",
            ));
        }
        if self.prefill_staged.is_some() {
            self.mixed_prefill_r1_decode_r0_steps += 1;
            self.finish_staged_prefill()?;
        }
        self.pipeline_pending = Some(inputs.to_vec());
        self.pipeline_pending_group = None;
        self.pipeline_forced = if forced.is_empty() {
            Vec::new()
        } else {
            forced.to_vec()
        };
        self.pipeline_stop = draft_stop.clone();
        Ok(())
    }

    fn mtp_pipeline_enabled(&self) -> bool {
        self.mtp_pipeline && self.mtp > 0
    }

    fn mtp_pipeline_pending(&self) -> bool {
        self.pipeline_pending.is_some()
    }

    fn mtp_pipeline_pending_contains(&self, slot: Self::Slot) -> bool {
        self.pipeline_pending
            .as_ref()
            .is_some_and(|pending| pending.iter().any(|(staged, _, _)| *staged == slot))
    }

    fn mtp_round_pipelined(
        &mut self,
        inputs: &[(Self::Slot, i64, Vec<i32>)],
        forced: &[ForcedRows],
    ) -> Result<Vec<(Self::Slot, MtpRoundOutcome)>, ApiError> {
        self.mtp_round_pipelined_with_stop(inputs, forced, &MtpDraftStop::default())
    }

    fn mtp_round_pipelined_with_stop(
        &mut self,
        inputs: &[(Self::Slot, i64, Vec<i32>)],
        forced: &[ForcedRows],
        draft_stop: &MtpDraftStop,
    ) -> Result<Vec<(Self::Slot, MtpRoundOutcome)>, ApiError> {
        self.no_staged_prefill("pipelined MTP round")?;
        if inputs.is_empty() {
            return Err(ApiError::internal(
                "fake backend pipelined MTP round needs inputs",
            ));
        }
        // Partition by group, preserving scheduler order.
        let mut by_group: [(Vec<FakeRoundInput>, Vec<ForcedRows>, Vec<usize>); 2] = [
            (Vec::new(), Vec::new(), Vec::new()),
            (Vec::new(), Vec::new(), Vec::new()),
        ];
        for (index, input) in inputs.iter().enumerate() {
            let group = self.fake_group_of(input.0);
            by_group[group].0.push(input.clone());
            if !forced.is_empty() {
                by_group[group]
                    .1
                    .push(forced_rows_of(forced, index).to_vec());
            }
            if let Some(&rem) = draft_stop.remaining.get(index) {
                by_group[group].2.push(rem);
            }
        }
        let pending_group = self.pipeline_pending_group.take();
        let Some(pending) = self.pipeline_pending.take() else {
            if self.rebalance_groups {
                let len0 = by_group[0].0.len();
                let len1 = by_group[1].0.len();
                let (from, to) = if len0 > len1 { (0, 1) } else { (1, 0) };
                let move_count = rebalance_move_count(by_group[from].0.len(), by_group[to].0.len());
                if move_count > 0 {
                    let split_at = by_group[from].0.len() - move_count;
                    for (slot, _, _) in &by_group[from].0[split_at..] {
                        self.slot_groups.insert(*slot, to);
                    }
                    by_group = [
                        (Vec::new(), Vec::new(), Vec::new()),
                        (Vec::new(), Vec::new(), Vec::new()),
                    ];
                    for (index, input) in inputs.iter().enumerate() {
                        let group = self.fake_group_of(input.0);
                        by_group[group].0.push(input.clone());
                        if !forced.is_empty() {
                            by_group[group]
                                .1
                                .push(forced_rows_of(forced, index).to_vec());
                        }
                        if let Some(&rem) = draft_stop.remaining.get(index) {
                            by_group[group].2.push(rem);
                        }
                    }
                    self.group_rebalances += 1;
                }
            }
            self.group_size_history
                .push((by_group[0].0.len(), by_group[1].0.len()));
            // Fills alternate the preferred parity, like the real
            // backend's groups.
            let preferred = self.pipeline_next_fill;
            let parity = if !by_group[preferred].0.is_empty() {
                preferred
            } else {
                1 - preferred
            };
            self.pipeline_next_fill = 1 - parity;
            let (next, next_forced, next_remaining) = std::mem::take(&mut by_group[parity]);
            self.pipeline_pending = Some(next);
            self.pipeline_pending_group = Some(parity);
            self.pipeline_forced = next_forced;
            self.pipeline_stop = MtpDraftStop {
                remaining: next_remaining,
                eos_ids: draft_stop.eos_ids.clone(),
                forbid_tree_verify: draft_stop.forbid_tree_verify,
            };
            return Ok(Vec::new());
        };
        let Some(pending_parity) = pending_group else {
            // Mixed-turn full-decode batch finishing after prefill ended.
            for (slot, current, drafts) in &pending {
                let presented = inputs.iter().find(|(other, _, _)| other == slot);
                if presented.map(|(_, c, d)| (c, d)) != Some((current, drafts)) {
                    return Err(ApiError::internal(
                        "fake backend pipelined inputs changed for a staged slot",
                    ));
                }
            }
            let slots: Vec<_> = pending.iter().map(|(slot, _, _)| *slot).collect();
            let pending_forced = std::mem::take(&mut self.pipeline_forced);
            let pending_stop = std::mem::take(&mut self.pipeline_stop);
            let outcomes = self.mtp_round_with_stop(&pending, &pending_forced, &pending_stop)?;
            return Ok(slots.into_iter().zip(outcomes).collect());
        };
        self.pipeline_steps += 1;
        // Staged slots must come back in the exact same order with identical
        // inputs, matching `BatchedMtpBackend`'s positional snapshot contract.
        let presented = &by_group[pending_parity].0;
        let snapshot_ok = presented.len() == pending.len()
            && presented.iter().zip(&pending).all(
                |((slot, current, drafts), (staged, staged_current, staged_drafts))| {
                    slot == staged && current == staged_current && drafts == staged_drafts
                },
            );
        if !snapshot_ok {
            return Err(ApiError::internal(
                "fake backend pipelined inputs changed for a staged slot",
            ));
        }
        let (mut next, mut next_forced, mut next_remaining) =
            std::mem::take(&mut by_group[1 - pending_parity]);
        let mut moved = 0usize;
        if self.rebalance_groups {
            let move_count = rebalance_move_count(next.len(), pending.len());
            if move_count > 0 {
                let split_at = next.len() - move_count;
                for (slot, _, _) in next.drain(split_at..) {
                    self.slot_groups.insert(slot, pending_parity);
                }
                if !next_forced.is_empty() {
                    next_forced.truncate(split_at);
                }
                if !next_remaining.is_empty() {
                    next_remaining.truncate(split_at);
                }
                moved = move_count;
                self.group_rebalances += 1;
            }
        }
        let counts = if pending_parity == 0 {
            (pending.len() + moved, next.len())
        } else {
            (next.len(), pending.len() + moved)
        };
        self.group_size_history.push(counts);
        let slots: Vec<_> = pending.iter().map(|(slot, _, _)| *slot).collect();
        let pending_forced = std::mem::take(&mut self.pipeline_forced);
        let pending_stop = std::mem::take(&mut self.pipeline_stop);
        let outcomes = self.mtp_round_with_stop(&pending, &pending_forced, &pending_stop)?;
        self.pipeline_pending = (!next.is_empty()).then_some(next);
        self.pipeline_pending_group = self
            .pipeline_pending
            .is_some()
            .then_some(1 - pending_parity);
        self.pipeline_forced = next_forced;
        self.pipeline_stop = if self.pipeline_pending.is_some() {
            MtpDraftStop {
                remaining: next_remaining,
                eos_ids: draft_stop.eos_ids.clone(),
                forbid_tree_verify: draft_stop.forbid_tree_verify,
            }
        } else {
            MtpDraftStop::default()
        };
        Ok(slots.into_iter().zip(outcomes).collect())
    }

    fn mtp_pipeline_drain(&mut self) -> Result<Vec<(Self::Slot, MtpRoundOutcome)>, ApiError> {
        self.pipeline_pending_group = None;
        let Some(pending) = self.pipeline_pending.take() else {
            return Ok(Vec::new());
        };
        let slots: Vec<_> = pending.iter().map(|(slot, _, _)| *slot).collect();
        let pending_forced = std::mem::take(&mut self.pipeline_forced);
        let pending_stop = std::mem::take(&mut self.pipeline_stop);
        let outcomes = self.mtp_round_with_stop(&pending, &pending_forced, &pending_stop)?;
        Ok(slots.into_iter().zip(outcomes).collect())
    }
}

/// Mock batched engine for `sm80-serve --mock-engine --max-batch > 1`.
pub type MockBatchedEngine = BatchedScheduler<FakeBatchBackend>;

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn wave_v5c_flags_default_off_and_wire_tokenizer_command() {
        let mut default = EngineConfig::default();
        default.options.host_dir = Some(PathBuf::from("/tmp/ckpt"));
        assert!(!default.fast_native_detokenizer);
        assert!(!default.fast_startup_parallel);
        assert!(!default.parallel_rank_load);
        assert!(!default.options.fast_startup_single_pass);
        assert!(!default.tokenizer_command().unwrap().native_detokenizer);

        let mut detok = default.clone();
        assert!(
            detok
                .apply("--fast-native-detokenizer", &mut std::iter::empty())
                .unwrap()
        );
        assert!(detok.fast_native_detokenizer);
        assert!(detok.tokenizer_command().unwrap().native_detokenizer);
        assert!(!detok.fast_startup_parallel);
        assert!(!detok.options.fast_startup_single_pass);

        let mut single = default.clone();
        assert!(
            single
                .apply("--fast-startup-single-pass", &mut std::iter::empty())
                .unwrap()
        );
        assert!(single.options.fast_startup_single_pass);
        assert!(!single.fast_startup_parallel);
        assert!(!single.parallel_rank_load);

        let mut parallel = default;
        assert!(
            parallel
                .apply("--fast-startup-parallel", &mut std::iter::empty())
                .unwrap()
        );
        assert!(parallel.fast_startup_parallel);
        assert!(parallel.parallel_rank_load);
        assert!(parallel.options.fast_startup_single_pass);
    }

    #[test]
    fn parallel_rank_load_joins_rebinds_and_drops_both_contexts() {
        use crate::cuda::ffi::mock::{self, Operation};
        use std::thread;
        mock::reset();
        let driver = |ordinal| Context::with_driver(mock::driver(), ordinal);
        let caller = thread::current().id();
        for (device1, autotune, parallel) in [(1, false, true), (0, false, false), (1, true, false)]
        {
            let mut config = EngineConfig::default();
            config.parallel_rank_load = true;
            config.device1 = device1;
            config.options.cublaslt_autotune_startup = autotune;
            let (tx, rx) = mpsc::channel();
            let mut contexts = EngineContexts::default();
            let (rank0, rank1) = load_rank_pair(
                &mut contexts,
                &config,
                driver,
                move |ctx| {
                    assert_eq!(thread::current().id() != caller, parallel);
                    if parallel {
                        rx.recv_timeout(std::time::Duration::from_secs(5)).unwrap();
                    }
                    Ok(crate::executor::mock_startup_rank(ctx))
                },
                |ctx, _, _| {
                    assert_eq!(thread::current().id(), caller);
                    if parallel {
                        tx.send(()).unwrap();
                    }
                    Ok(crate::executor::mock_startup_rank(ctx))
                },
            )
            .unwrap();
            if parallel {
                assert_eq!(mock::current_context(), rank0.context_raw_handle());
            }
            drop((rank0, rank1));
            drop(contexts);
        }
        assert_eq!(
            mock::calls()
                .iter()
                .filter(|op| **op == Operation::ContextDestroy)
                .count(),
            6
        );
    }

    #[test]
    fn parallel_rank_load_preserves_error_precedence_and_joins_on_panic() {
        use crate::cuda::ffi::mock;
        mock::reset();
        let mut config = EngineConfig::default();
        config.parallel_rank_load = true;
        let driver = |ordinal| Context::with_driver(mock::driver(), ordinal);
        for rank0_fails in [false, true] {
            let mut contexts = EngineContexts::default();
            let result = load_rank_pair(
                &mut contexts,
                &config,
                driver,
                |ctx| {
                    if rank0_fails {
                        Err("rank 0 test error".into())
                    } else {
                        Ok(crate::executor::mock_startup_rank(ctx))
                    }
                },
                |_, _, _| Err::<(), _>("rank 1 test error".into()),
            );
            assert_eq!(
                result.err().unwrap().to_string(),
                if rank0_fails {
                    "rank 0 test error"
                } else {
                    "rank 1 test error"
                }
            );
        }
        let mut contexts = EngineContexts::default();
        let result = load_rank_pair(
            &mut contexts,
            &config,
            driver,
            |_| Err(std::io::Error::other("rank 0 upload").into()),
            |_, _, _| Ok(()),
        );
        assert!(
            result
                .err()
                .unwrap()
                .downcast_ref::<std::io::Error>()
                .is_some()
        );
        let done = AtomicBool::new(false);
        let panic = std::panic::catch_unwind(|| {
            let mut contexts = EngineContexts::default();
            let _ = load_rank_pair(
                &mut contexts,
                &config,
                driver,
                |ctx| {
                    let rank = crate::executor::mock_startup_rank(ctx);
                    done.store(true, Ordering::Release);
                    Ok(rank)
                },
                |_, _, _| -> Result<(), _> { panic!("rank 1 test panic") },
            );
        });
        assert!(panic.is_err() && done.load(Ordering::Acquire));
    }

    #[test]
    fn engine_accepts_bm80_with_or_without_explicit_bm20() {
        for bm20 in [false, true] {
            let mut config = EngineConfig {
                package: Some(PathBuf::from("inkling2.qep")),
                inkling_prefill_bm20: bm20,
                ..EngineConfig::default()
            };
            assert!(
                config
                    .apply("--inkling-prefill-bm80", &mut std::iter::empty())
                    .unwrap()
            );
            config.finish().unwrap();
            assert!(config.inkling_prefill_bm80);
            assert_eq!(config.inkling_prefill_bm20, bm20);
        }
    }

    #[test]
    fn sched_request_rejects_illegal_phase_transitions() {
        let mut request = SchedRequest::new(1, (), vec![11, 12], 4, None);
        assert!(request.complete_prefill(99, Vec::new(), false).is_err());
        request.advance_prefill(1).unwrap();
        assert!(request.complete_prefill(99, Vec::new(), false).is_err());
        assert!(request.decoding().is_none());
        request.advance_prefill(2).unwrap();
        assert!(request.advance_prefill(3).is_err());
        request.complete_prefill(99, vec![1, 2], false).unwrap();
        assert!(request.advance_prefill(2).is_err());
        assert!(request.complete_prefill(100, Vec::new(), false).is_err());
        let decoding = request.decoding().unwrap();
        assert_eq!(decoding.generated, 1);
        assert_eq!(decoding.last_token, 99);
        assert_eq!(decoding.drafts, [1, 2]);
        assert!(request.start_decode().is_err(), "only a held request");

        let mut held = SchedRequest::new(2, (), vec![11], 4, None);
        assert!(held.start_decode().is_err());
        held.advance_prefill(1).unwrap();
        held.complete_prefill(98, vec![3], true).unwrap();
        assert!(held.is_held() && !held.is_decoding() && !held.is_prefilling());
        assert!(held.advance_prefill(1).is_err());
        assert!(held.complete_prefill(98, Vec::new(), true).is_err());
        assert_eq!(held.start_decode().unwrap(), 98);
        assert_eq!(held.decoding().unwrap().drafts, [3]);
    }

    #[test]
    #[ignore = "release-mode CPU microbenchmark"]
    fn ppp_mock_scheduler_step_benchmark() {
        const BATCHES: usize = 250;
        const BATCH_SIZE: usize = 8;
        let backend = FakeBatchBackend {
            mtp: 4,
            mtp_pipeline: true,
            ..FakeBatchBackend::default()
        };
        let mut engine = BatchedScheduler::new(backend, BATCH_SIZE, 80, 4096, Vec::new())
            .with_batched_prefill(true);
        let prompt: Vec<i64> = (0..80).map(|index| index % 7 + 1).collect();
        let mut events = Vec::new();
        let mut steps = 0usize;
        let mut emitted = 0usize;
        let started = std::time::Instant::now();
        for batch in 0..BATCHES {
            for index in 0..BATCH_SIZE {
                let id = (batch * BATCH_SIZE + index + 1) as u64;
                engine.submit(id, prompt.clone(), 64).unwrap();
            }
            while !engine.is_idle() {
                engine.step(&mut events).unwrap();
                steps += 1;
                emitted += events
                    .drain(..)
                    .filter(|event| matches!(event, BatchEvent::Token { .. }))
                    .count();
            }
        }
        let elapsed = started.elapsed();
        assert_eq!(engine.backend().released, BATCHES * BATCH_SIZE);
        assert_eq!(engine.backend().live_slots(), 0);
        assert!(emitted >= BATCHES * BATCH_SIZE);
        println!(
            "PPP_SCHEDULER_BENCH steps={steps} emitted={emitted} elapsed_ms={:.3} ns_per_step={:.0}",
            elapsed.as_secs_f64() * 1e3,
            elapsed.as_nanos() as f64 / steps as f64
        );
    }

    /// Gap accounting with synthetic instants (a fake clock: offsets
    /// from one base `Instant`, so durations are exact): an hour of
    /// idle between a drained batch and the next batch contributes no
    /// gap, and `take_interval` reports only the delta since the last
    /// take while a gap spanning the take lands in the next interval.
    #[test]
    fn mtp_round_timing_excludes_idle_and_reports_per_interval() {
        use std::time::{Duration, Instant};
        let base = Instant::now();
        let at = |ms: u64| base + Duration::from_millis(ms);
        let mut timing = MtpRoundTiming::default();
        let no_phases = BatchedVerifyTiming::default();
        // Round 1: 10 ms verify + 5 ms draft; no predecessor, no gap.
        timing.round_started(at(0));
        timing.round_ended(at(0), at(10), at(15), &no_phases);
        // Round 2: 5 ms after round 1 ended -> one 5 ms gap.
        timing.round_started(at(20));
        timing.round_ended(at(20), at(30), at(35), &no_phases);
        // Batch drains; the next batch arrives an hour later. That
        // idle hour must not become a gap.
        timing.batch_drained();
        let hour = 3_600_000;
        timing.round_started(at(hour));
        timing.round_ended(at(hour), at(hour + 10), at(hour + 15), &no_phases);

        let interval = timing.take_interval();
        assert_eq!(interval.calls, 3);
        assert_eq!(interval.gaps, 1, "idle after a drain is not a gap");
        assert!((interval.gap_ms_per_gap() - 5.0).abs() < 1e-9);
        assert!((interval.verify_ms_per_call() - 10.0).abs() < 1e-9);
        assert!((interval.draft_ms_per_call() - 5.0).abs() < 1e-9);

        // Per-interval: the next take sees only what happened after,
        // and the gap from round 3's end (before the take) to round
        // 4's start is counted here, not lost.
        timing.round_started(at(hour + 22));
        timing.round_ended(at(hour + 22), at(hour + 32), at(hour + 37), &no_phases);
        let interval = timing.take_interval();
        assert_eq!(interval.calls, 1);
        assert_eq!(interval.gaps, 1);
        assert!((interval.gap_ms_per_gap() - 7.0).abs() < 1e-9);
        // Nothing since: an empty interval, with zero means.
        let interval = timing.take_interval();
        assert_eq!(interval, MtpTimingInterval::default());
        assert_eq!(interval.gap_ms_per_gap(), 0.0);

        // One request under the pipeline: every round is a fill call
        // (rank-0 stage, 8 ms here) and a finishing call. Only the
        // 1 ms before the fill is a gap; the stage is verify time.
        timing.pipeline_round_ended(0.016, 0.003, at(hour + 100), &no_phases);
        timing.round_started(at(hour + 101));
        timing.fill_staged();
        timing.round_started(at(hour + 109));
        timing.pipeline_round_ended(0.016, 0.003, at(hour + 120), &no_phases);
        let interval = timing.take_interval();
        assert_eq!((interval.calls, interval.gaps), (2, 1));
        assert!((interval.gap_ms_per_gap() - 1.0).abs() < 1e-9);
    }

    #[test]
    fn mtp_pipeline_timing_reports_per_device_and_overlap() {
        use crate::executor::generate::MtpPipelineStepTiming;
        let instant = std::time::Instant::now();
        let no_phases = BatchedVerifyTiming::default();
        let mut timing = MtpRoundTiming::default();
        // Two concurrent steps: device0 10 ms, device1 14 ms, wall
        // 16 ms each => 8 ms overlap per step.
        for _ in 0..2 {
            timing.pipeline_step_ended(&MtpPipelineStepTiming {
                wall_seconds: 0.016,
                device0_seconds: 0.010,
                device1_seconds: 0.014,
            });
            timing.pipeline_round_ended(0.024, 0.005, instant, &no_phases);
        }
        let interval = timing.take_interval();
        assert_eq!(interval.pipeline_calls, 2);
        assert_eq!(interval.calls, 2);
        assert!((interval.pipeline_wall_ms_per_step() - 16.0).abs() < 1e-9);
        assert!((interval.pipeline_device0_ms_per_step() - 10.0).abs() < 1e-9);
        assert!((interval.pipeline_device1_ms_per_step() - 14.0).abs() < 1e-9);
        assert!((interval.pipeline_overlap_ms_per_step() - 8.0).abs() < 1e-9);
        assert!((interval.verify_ms_per_call() - 24.0).abs() < 1e-9);
        // Reset clears the pipeline fields with the rest.
        let interval = timing.take_interval();
        assert_eq!(interval, MtpTimingInterval::default());
    }

    #[test]
    fn mtp_verify_phase_timing_averages_per_call_and_resets() {
        let instant = std::time::Instant::now();
        let mut step = BatchedVerifyTiming::default();
        step.rank0.stage_inputs_seconds = 0.010;
        step.rank0.ple.gather_seconds = 0.002;
        step.rank0.ple.dequant_seconds = 0.001;
        step.rank0.ple.upload_seconds = 0.0005;
        step.rank0.host_enqueue_seconds = 0.014;
        step.rank0.gpu_seconds = 0.020;
        step.rank0.wait_seconds = 0.021;
        step.rank0.payload_download_seconds = 0.003;
        step.peer_copy_seconds = 0.001;
        step.rank1.stage_inputs_seconds = 0.004;
        step.rank1.host_enqueue_seconds = 0.006;
        step.rank1.gpu_seconds = 0.022;
        step.rank1.wait_seconds = 0.023;
        step.rank1.argmax_download_seconds = 0.0002;
        step.rank1.multi_download_seconds = 0.0015;
        step.accept_seconds = 0.0001;
        step.commit_rank0_seconds = 0.003;
        step.commit_rank1_seconds = 0.004;

        let mut timing = MtpRoundTiming::default();
        timing.round_ended(instant, instant, instant, &step);
        timing.round_ended(instant, instant, instant, &step);
        let interval = timing.take_interval();
        assert_eq!(interval.calls, 2);
        assert_eq!(
            interval.verify_phases.per_call_ms(interval.calls),
            VerifyPhaseTiming {
                rank0_stage_seconds: 10.0,
                rank0_ple_gather_seconds: 2.0,
                rank0_ple_dequant_seconds: 1.0,
                rank0_ple_upload_seconds: 0.5,
                rank0_enqueue_seconds: 4.0,
                rank0_gpu_seconds: 20.0,
                rank0_wait_seconds: 21.0,
                rank0_payload_download_seconds: 3.0,
                peer_copy_seconds: 1.0,
                rank1_stage_seconds: 4.0,
                rank1_enqueue_seconds: 2.0,
                rank1_gpu_seconds: 22.0,
                rank1_wait_seconds: 23.0,
                argmax_download_seconds: 0.2,
                multi_download_seconds: 1.5,
                accept_seconds: 0.1,
                commit_rank0_seconds: 3.0,
                commit_rank1_seconds: 4.0,
            }
        );
        assert_eq!(timing.take_interval(), MtpTimingInterval::default());
    }

    #[test]
    fn wave10_flags_are_listed_and_require_an_inkling_package() {
        for (flag, prerequisites) in [
            ("--inkling-fast-moe-align", &[][..]),
            ("--inkling-packed-qkv-prep", &["--inkling-fused-proj"][..]),
            (
                "--inkling-fast-sconv-v3",
                &[
                    "--inkling-fast-ops",
                    "--inkling-fast-ops-v2",
                    "--inkling-fused-proj",
                ][..],
            ),
        ] {
            assert!(ENGINE_USAGE.contains(flag));
            let mut config = EngineConfig::default();
            let mut unused = std::iter::empty();
            for flag in [flag].into_iter().chain(prerequisites.iter().copied()) {
                assert!(config.apply(flag, &mut unused).unwrap());
            }
            assert!(
                config
                    .finish()
                    .unwrap_err()
                    .contains("require an Inkling-2")
            );
        }
    }

    #[test]
    fn wave7_and_wave8_flags_require_inkling_and_validate_prefill_chunk() {
        let parse = |flags: &[&str]| {
            let mut config = EngineConfig::default();
            let mut args = flags.iter().map(|flag| (*flag).to_owned());
            while let Some(flag) = args.next() {
                assert!(config.apply(&flag, &mut args)?);
            }
            config.finish().map(|()| config)
        };
        let default = parse(&[]).unwrap();
        assert!(!default.inkling_moe_m32_n256);
        assert!(!default.inkling_bm20_multiwave);
        assert!(!default.inkling_fast_router_gemm);
        assert!(!default.inkling_fused_moe_sconv);
        assert!(!default.inkling_bm20_weighted);
        assert!(!default.inkling_fused_moe_sconv_v2);
        assert!(!default.inkling_attnres_v3);
        for flag in [
            "--inkling-moe-m32-n256",
            "--inkling-bm20-multiwave",
            "--inkling-fast-router-gemm",
            "--inkling-fused-moe-sconv",
            "--inkling-bm20-weighted",
            "--inkling-fused-moe-sconv-v2",
            "--inkling-attnres-v3",
        ] {
            assert!(ENGINE_USAGE.contains(flag));
            assert!(
                parse(&[flag])
                    .err()
                    .unwrap()
                    .contains("require an Inkling-2")
            );
        }
        for (flag, prerequisite) in [
            ("--inkling-moe-m32-n256", "--inkling-moe-m32"),
            ("--inkling-bm20-multiwave", "--inkling-prefill-bm20"),
            ("--inkling-bm20-weighted", "--inkling-prefill-bm20"),
            ("--inkling-attnres-v3", "--inkling-fast-ops"),
        ] {
            assert_eq!(
                parse(&["--package", "inkling.qep", flag]).err().unwrap(),
                format!("{flag} requires {prerequisite}")
            );
        }
        let wave7 = parse(&[
            "--package",
            "inkling.qep",
            "--prefill-chunk",
            "1024",
            "--marlin-moe-fast",
            "--moe-backend",
            "marlin",
            "--inkling-moe-m32",
            "--inkling-moe-m32-n256",
            "--inkling-prefill-bm20",
            "--inkling-bm20-multiwave",
            "--inkling-fast-router-gemm",
            "--inkling-fused-moe-sconv",
        ])
        .unwrap();
        assert_eq!(wave7.prefill_chunk, 1024);
        assert_eq!(wave7.options.max_step_tokens, Some(1024));
        assert!(wave7.inkling_moe_m32_n256);
        assert!(wave7.inkling_bm20_multiwave);
        assert!(wave7.inkling_fast_router_gemm);
        assert!(wave7.inkling_fused_moe_sconv);
        assert_eq!(
            parse(&["--package", "inkling.qep", "--prefill-chunk", "1025"])
                .err()
                .unwrap(),
            "--prefill-chunk must be in 1..=1024"
        );
        let qwen_1024 = parse(&["--prefill-chunk", "1024"]).unwrap();
        assert_eq!(qwen_1024.prefill_chunk, 1024);
        assert_eq!(qwen_1024.options.max_step_tokens, Some(1024));
        assert!(qwen_1024.options.qwen_slim_scratch);
    }

    #[test]
    fn qwen_hillclimb_flags_are_opt_in_and_cross_checked() {
        let parse = |flags: &[&str]| {
            let mut config = EngineConfig::default();
            let mut args = flags.iter().map(|flag| (*flag).to_owned());
            while let Some(flag) = args.next() {
                assert!(config.apply(&flag, &mut args)?, "{flag}");
            }
            config.finish().map(|()| config)
        };
        let default = parse(&[]).unwrap();
        assert_eq!(default.options.qwen_moe_block_size, QwenMoeBlockSize::M8);
        assert!(!default.options.qwen_moe_m32_n256);
        assert!(!default.options.qwen_fast_moe_align);
        assert!(!default.options.qwen_fused_router_align);
        assert!(!default.options.qwen_router_align_v2);
        assert_eq!(default.options.qwen_hc_cuda, QwenHcCudaMode::Off);
        assert!(default.options.qwen_hc_cuda_kernels.is_none());
        assert_eq!(default.options.qwen_hc_cuda_max_m, 16);
        assert!(!default.options.qwen_hc_up_repacked);
        assert!(!default.options.qwen_hc_cuda_v5);
        assert!(default.options.gdn_chunk_cuda_kernels.is_none());
        assert!(!default.options.qwen_prefill_last_logits);
        assert!(!default.options.qwen_slim_scratch);
        assert_eq!(default.options.qwen_skinny_bf16, SkinnyBf16Mode::Off);
        assert!(default.options.qwen_skinny_bf16_kernels.is_none());
        assert!(default.options.int8_projections.is_empty());
        assert!(!default.options.int8_projections_replace);
        for flag in [
            "--qwen-moe-block-size",
            "--qwen-moe-m32-n256",
            "--qwen-fast-moe-align",
            "--qwen-fused-router-align",
            "--qwen-router-align-v2",
            "--qwen-hc-cuda",
            "--qwen-hc-cuda-kernels",
            "--qwen-hc-cuda-max-m",
            "--qwen-hc-up-repacked",
            "--qwen-hc-cuda-v5",
            "--gdn-chunk-cuda-kernels",
            "--qwen-prefill-last-logits",
            "--qwen-slim-scratch",
            "--qwen-skinny-bf16",
            "--qwen-skinny-bf16-kernels",
            "--int8-projections",
            "--int8-projections-replace",
        ] {
            assert!(
                ENGINE_USAGE.contains(flag),
                "missing {flag} in ENGINE_USAGE"
            );
        }
        // Valid combined Qwen hill-climb configuration.
        let full = parse(&[
            "--gemm",
            "cublas",
            "--hc-kernels",
            "fused-exact",
            "--moe-backend",
            "marlin",
            "--moe-zero-copy-overlap",
            "--marlin-moe-fast",
            "--w8a16-backend",
            "marlin",
            "--marlin-dense-tiles",
            "wide",
            "--prefill-chunk",
            "512",
            "--qwen-moe-block-size",
            "auto",
            "--qwen-moe-m32-n256",
            "--qwen-fast-moe-align",
            "--qwen-fused-router-align",
            "--qwen-router-align-v2",
            "--qwen-hc-cuda",
            "w8a16",
            "--qwen-hc-cuda-kernels",
            "/tmp/hc_cuda",
            "--qwen-hc-up-repacked",
            "--qwen-hc-cuda-v5",
            "--qwen-prefill-last-logits",
            "--qwen-slim-scratch",
            "--qwen-skinny-bf16",
            "auto",
            "--qwen-skinny-bf16-kernels",
            "/tmp/inkling_ops_cuda",
            "--int8-projections",
            "gdn_out,shared",
            "--int8-projections-replace",
        ])
        .unwrap();
        assert_eq!(full.prefill_chunk, 512);
        assert_eq!(full.options.qwen_moe_block_size, QwenMoeBlockSize::Auto);
        assert!(full.options.qwen_moe_m32_n256);
        assert!(full.options.qwen_fast_moe_align);
        assert!(full.options.qwen_fused_router_align);
        assert!(full.options.qwen_router_align_v2);
        assert!(mtp_drafter_options(&full, None, None, true).qwen_router_align_v2);
        assert!(mtp_drafter_options(&full, None, None, false).qwen_router_align_v2);
        assert_eq!(full.options.qwen_hc_cuda, QwenHcCudaMode::W8a16);
        assert_eq!(
            full.options.qwen_hc_cuda_kernels,
            Some(PathBuf::from("/tmp/hc_cuda"))
        );
        assert!(full.options.qwen_hc_up_repacked);
        assert!(mtp_drafter_options(&full, None, None, true).qwen_hc_up_repacked);
        assert!(full.options.qwen_hc_cuda_v5);
        assert!(mtp_drafter_options(&full, None, None, true).qwen_hc_cuda_v5);
        assert!(full.options.qwen_prefill_last_logits);
        assert!(full.options.qwen_slim_scratch);
        assert_eq!(full.options.qwen_skinny_bf16, SkinnyBf16Mode::Auto);
        assert_eq!(
            full.options.int8_projections,
            vec![Int8ProjectionFamily::GdnOut, Int8ProjectionFamily::Shared]
        );
        assert!(full.options.int8_projections_replace);

        // Prerequisite checks.
        assert!(parse(&["--qwen-moe-block-size", "32"]).is_err());
        assert!(parse(&["--qwen-moe-m32-n256"]).is_err());
        assert!(parse(&["--qwen-fast-moe-align"]).is_err());
        assert!(parse(&["--qwen-fused-router-align"]).is_err());
        assert!(parse(&["--moe-zero-copy-overlap", "--qwen-fused-router-align"]).is_err());
        assert!(
            parse(&[
                "--moe-zero-copy-overlap",
                "--moe-backend",
                "marlin-hybrid",
                "--qwen-fused-router-align",
            ])
            .is_err()
        );
        assert!(parse(&["--qwen-router-align-v2"]).is_err());
        assert!(parse(&["--moe-zero-copy-overlap", "--qwen-router-align-v2"]).is_err());
        assert!(
            parse(&[
                "--moe-zero-copy-overlap",
                "--moe-backend",
                "marlin-hybrid",
                "--qwen-router-align-v2",
            ])
            .is_err()
        );
        assert!(parse(&["--qwen-hc-cuda", "bf16"]).is_err());
        assert!(parse(&["--qwen-hc-cuda-kernels", "/tmp/hc_cuda"]).is_err());
        assert!(parse(&["--qwen-hc-cuda-max-m", "8"]).is_err());
        assert!(parse(&["--qwen-hc-cuda-max-m", "0"]).is_err());
        assert!(parse(&["--qwen-hc-cuda-max-m", "17"]).is_err());
        assert!(parse(&["--qwen-hc-up-repacked"]).is_err());
        assert!(parse(&["--qwen-hc-cuda-v5"]).is_err());
        assert!(
            parse(&[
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
        assert!(parse(&["--gdn-chunk-cuda-kernels", "/tmp/gdn_chunk_cuda"]).is_err());
        for hc_mode in ["bf16", "w8a16"] {
            assert!(
                parse(&[
                    "--hc-kernels",
                    "fused-exact",
                    "--qwen-hc-cuda",
                    hc_mode,
                    "--w8a16-backend",
                    "marlin",
                    "--int8-projections",
                    "hc",
                ])
                .err()
                .unwrap()
                .contains("conflicts with --int8-projections hc")
            );
        }
        let q10a = parse(&[
            "--hc-kernels",
            "fused-exact",
            "--qwen-hc-cuda",
            "bf16",
            "--qwen-hc-cuda-kernels",
            "/tmp/hc_cuda",
            "--qwen-hc-cuda-max-m",
            "12",
            "--gdn-kernels",
            "cuda-chunk",
            "--gdn-cuda-kernels",
            "/tmp/gdn_cuda",
            "--gdn-chunk-cuda-kernels",
            "/tmp/gdn_chunk_cuda",
            "--prefill-chunk",
            "2048",
            "--mtp",
            "4",
            "--mtp-package",
            "/tmp/mtp.ref.qep",
        ])
        .unwrap();
        assert_eq!(q10a.options.qwen_hc_cuda, QwenHcCudaMode::Bf16);
        assert_eq!(q10a.options.qwen_hc_cuda_max_m, 12);
        assert_eq!(q10a.options.gdn_kernels, GdnKernels::CudaChunk);
        assert_eq!(
            q10a.options.gdn_chunk_cuda_kernels,
            Some(PathBuf::from("/tmp/gdn_chunk_cuda"))
        );
        // Verify MTP drafter options propagate qwen_hc_cuda*, qwen_moe_fused_swiglu, and max_step_tokens=2048.
        let drafter_opts = mtp_drafter_options(&q10a, None, None, true);
        assert!(drafter_opts.mtp_head);
        assert_eq!(drafter_opts.max_step_tokens, Some(2048));
        assert_eq!(drafter_opts.qwen_hc_cuda, QwenHcCudaMode::Bf16);
        assert!(!drafter_opts.qwen_moe_fused_swiglu);

        // Wave Q13: --qwen-moe-fused-swiglu defaults off, requires marlin + marlin-moe-fast + auto,
        // rejects Inkling-2 packages, and propagates to MTP drafter options.
        let q13 = parse(&[
            "--moe-backend",
            "marlin",
            "--marlin-moe-fast",
            "--qwen-moe-fused-swiglu",
            "--mtp",
            "4",
            "--mtp-package",
            "/tmp/mtp.ref.qep",
        ])
        .unwrap();
        assert!(q13.options.qwen_moe_fused_swiglu);
        assert!(mtp_drafter_options(&q13, None, None, true).qwen_moe_fused_swiglu);

        // Wave Q23a & Q23b: --qwen-moe-m8-grid4 (requires --marlin-moe-fast, Qwen only)
        // and --qsa-prep-overlap both default off and propagate to MTP drafter options.
        assert!(!q13.options.qwen_moe_m8_grid4);
        assert!(!q13.options.qsa_prep_overlap);
        let q23 = parse(&[
            "--moe-backend",
            "marlin",
            "--marlin-moe-fast",
            "--qwen-moe-m8-grid4",
            "--qsa-prep-overlap",
            "--mtp",
            "4",
            "--mtp-package",
            "/tmp/mtp.ref.qep",
        ])
        .unwrap();
        assert!(q23.options.qwen_moe_m8_grid4);
        assert!(q23.options.qsa_prep_overlap);
        let q23_drafter = mtp_drafter_options(&q23, None, None, true);
        assert!(q23_drafter.qwen_moe_m8_grid4);
        assert!(q23_drafter.qsa_prep_overlap);
        assert!(!q23.options.fast_commit);
        let d4 = parse(&[
            "--qsa-prep-overlap",
            "--fast-commit",
            "--mtp",
            "4",
            "--mtp-package",
            "/tmp/mtp.ref.qep",
        ])
        .unwrap();
        assert!(d4.options.fast_commit);
        assert!(mtp_drafter_options(&d4, None, None, true).fast_commit);
        assert!(
            parse(&["--moe-backend", "marlin", "--qwen-moe-m8-grid4"])
                .err()
                .unwrap()
                .contains("--marlin-moe-fast")
        );
        assert!(
            parse(&[
                "--package",
                "/tmp/inkling2.qep",
                "--marlin-moe-fast",
                "--qwen-moe-m8-grid4",
            ])
            .err()
            .unwrap()
            .contains("--qwen-moe-m8-grid4 is for Qwen packages")
        );
        // Wave D1 (Q41): --qwen-moe-m8-dp defaults off, requires --marlin-moe-fast + Qwen + auto,
        // and propagates to MTP drafter options (for M=1 MTP Layer 48 t32_n64).
        assert!(!q13.options.qwen_moe_m8_dp);
        let d1 = parse(&[
            "--moe-backend",
            "marlin",
            "--marlin-moe-fast",
            "--qwen-moe-m8-dp",
            "--mtp",
            "4",
            "--mtp-package",
            "/tmp/mtp.ref.qep",
        ])
        .unwrap();
        assert!(d1.options.qwen_moe_m8_dp);
        assert!(mtp_drafter_options(&d1, None, None, true).qwen_moe_m8_dp);
        assert!(
            parse(&["--moe-backend", "marlin", "--qwen-moe-m8-dp"])
                .err()
                .unwrap()
                .contains("--marlin-moe-fast")
        );
        assert!(
            parse(&[
                "--package",
                "/tmp/inkling2.qep",
                "--marlin-moe-fast",
                "--qwen-moe-m8-dp",
            ])
            .err()
            .unwrap()
            .contains("--qwen-moe-m8-dp is for Qwen packages")
        );
        assert!(
            parse(&[
                "--moe-backend",
                "marlin",
                "--marlin-moe-fast",
                "--marlin-moe-fast-config",
                "marlin_nvfp4_fast_m8_k64_n128_t128_s3",
                "--qwen-moe-m8-dp",
            ])
            .err()
            .unwrap()
            .contains("--marlin-moe-fast-config auto")
        );
        assert!(
            parse(&["--qwen-moe-fused-swiglu"])
                .err()
                .unwrap()
                .contains("--moe-backend marlin")
        );
        assert!(
            parse(&[
                "--moe-backend",
                "marlin-hybrid",
                "--marlin-moe-fast",
                "--qwen-moe-fused-swiglu",
            ])
            .err()
            .unwrap()
            .contains("--moe-backend marlin")
        );
        assert!(
            parse(&["--moe-backend", "marlin", "--qwen-moe-fused-swiglu"])
                .err()
                .unwrap()
                .contains("--marlin-moe-fast")
        );
        assert!(
            parse(&[
                "--moe-backend",
                "marlin",
                "--marlin-moe-fast",
                "--marlin-moe-fast-config",
                "marlin_nvfp4_fast_m8_k64_n128_t128_s3",
                "--qwen-moe-fused-swiglu",
            ])
            .err()
            .unwrap()
            .contains("--marlin-moe-fast-config auto")
        );
        let mut inkling_cfg = EngineConfig::default();
        for flag in [
            "--package",
            "inkling2.qep",
            "--marlin-moe-fast",
            "--qwen-moe-fused-swiglu",
        ] {
            let mut empty = std::iter::empty::<String>();
            if flag == "--package" {
                let mut val = std::iter::once("inkling2.qep".to_owned());
                inkling_cfg.apply(flag, &mut val).unwrap();
            } else if flag != "inkling2.qep" {
                inkling_cfg.apply(flag, &mut empty).unwrap();
            }
        }
        assert!(
            inkling_cfg
                .finish()
                .err()
                .unwrap()
                .contains("--inkling-moe-fused-swiglu")
        );
        assert_eq!(
            drafter_opts.qwen_hc_cuda_kernels,
            Some(PathBuf::from("/tmp/hc_cuda"))
        );
        assert_eq!(drafter_opts.qwen_hc_cuda_max_m, 12);
        assert_eq!(drafter_opts.gdn_kernels, GdnKernels::CudaChunk);
        assert!(parse(&["--qwen-skinny-bf16", "auto"]).is_err());
        assert!(parse(&["--qwen-skinny-bf16-kernels", "/tmp/x"]).is_err());
        // Wave D7 (Q47): --qwen-fused-mlp-tc & --small-gemm-cuda-kernels.
        assert!(!default.options.qwen_fused_mlp_tc);
        assert!(default.options.small_gemm_cuda_kernels.is_none());
        assert!(ENGINE_USAGE.contains("--qwen-fused-mlp-tc"));
        assert!(ENGINE_USAGE.contains("--small-gemm-cuda-kernels"));
        assert!(
            parse(&["--small-gemm-cuda-kernels", "/tmp/sg"])
                .err()
                .unwrap()
                .contains("--qwen-fused-mlp-tc")
        );
        assert!(
            parse(&["--gemm", "cublas", "--qwen-fused-mlp-tc"])
                .err()
                .unwrap()
                .contains("--small-gemm fused")
        );
        assert!(
            parse(&["--small-gemm", "fused", "--qwen-fused-mlp-tc"])
                .err()
                .unwrap()
                .contains("--gemm cublas")
        );
        assert!(
            parse(&[
                "--gemm",
                "cublas",
                "--small-gemm",
                "fused",
                "--moe-zero-copy-overlap",
                "--qwen-shared-mlp-overlap",
                "--qwen-fused-mlp-tc",
            ])
            .err()
            .unwrap()
            .contains("--qwen-shared-mlp-overlap")
        );
        let d7 = parse(&[
            "--gemm",
            "cublas",
            "--small-gemm",
            "fused",
            "--qwen-fused-mlp-tc",
            "--small-gemm-cuda-kernels",
            "/tmp/small_gemm_cuda",
        ])
        .unwrap();
        assert!(d7.options.qwen_fused_mlp_tc);
        assert_eq!(
            d7.options.small_gemm_cuda_kernels,
            Some(PathBuf::from("/tmp/small_gemm_cuda"))
        );
        let d7_drafter = mtp_drafter_options(&d7, None, None, true);
        assert!(d7_drafter.qwen_fused_mlp_tc);
        assert_eq!(
            d7_drafter.small_gemm_cuda_kernels,
            Some(PathBuf::from("/tmp/small_gemm_cuda"))
        );
        assert!(parse(&["--int8-projections", "all"]).is_err());
        assert!(
            parse(&[
                "--w8a16-backend",
                "marlin",
                "--int8-projections",
                "gdn_out",
                "--int8-projections-replace",
            ])
            .is_err()
        );
        // Major 3: --int8-projections shared conflicts with --small-gemm fused.
        assert!(
            parse(&[
                "--gemm",
                "cublas",
                "--small-gemm",
                "fused",
                "--w8a16-backend",
                "marlin",
                "--int8-projections",
                "shared",
            ])
            .err()
            .unwrap()
            .contains("conflicts with --small-gemm fused")
        );
        // Major 5: pinned M8 fast config conflicts with switching block sizes.
        assert!(
            parse(&[
                "--moe-backend",
                "marlin",
                "--marlin-moe-fast",
                "--marlin-moe-fast-config",
                "marlin_nvfp4_fast_m8_k64_n128_t128_s3",
                "--qwen-moe-block-size",
                "auto",
            ])
            .err()
            .unwrap()
            .contains("cannot pin a single kernel")
        );
    }

    #[test]
    fn wave6_flags_are_opt_in_and_prefill_limit_depends_on_package() {
        let parse = |flags: &[&str]| {
            let mut config = EngineConfig::default();
            let mut args = flags.iter().map(|flag| (*flag).to_owned());
            while let Some(flag) = args.next() {
                assert!(config.apply(&flag, &mut args)?, "{flag}");
            }
            config.finish().map(|()| config)
        };
        let default = parse(&[]).unwrap();
        assert!(!default.inkling_moe_m32);
        assert!(!default.inkling_mxfp8_s3);
        assert!(!default.inkling_serve_graphs);
        assert!(!default.dspark_fused_head);
        assert!(!default.options.qwen_slim_scratch);
        for m in ["257", "512", "1024", "1536", "2048", "3072", "4096"] {
            let parsed = parse(&["--prefill-chunk", m]).unwrap();
            assert_eq!(parsed.options.max_step_tokens, Some(m.parse().unwrap()));
            assert!(parsed.options.qwen_slim_scratch);
        }
        assert_eq!(
            parse(&["--prefill-chunk", "4097"]).err().unwrap(),
            "--prefill-chunk must be in 1..=4096"
        );
        // Inkling-2 stays capped at 1024 even after Qwen's Wave Q15 4096 raise.
        assert_eq!(
            parse(&["--package", "inkling.qep", "--prefill-chunk", "1025"])
                .err()
                .unwrap(),
            "--prefill-chunk must be in 1..=1024"
        );
        let qwen_q15 = parse(&[
            "--prefill-chunk",
            "4096",
            "--mtp",
            "4",
            "--mtp-package",
            "/tmp/mtp.ref.qep",
        ])
        .unwrap();
        assert_eq!(qwen_q15.prefill_chunk, 4096);
        assert_eq!(qwen_q15.options.max_step_tokens, Some(4096));
        assert!(qwen_q15.options.qwen_slim_scratch);
        assert_eq!(
            mtp_drafter_options(&qwen_q15, None, None, true).max_step_tokens,
            Some(4096)
        );
        let qwen_q7b = parse(&[
            "--gemm",
            "cublas",
            "--moe-backend",
            "marlin",
            "--marlin-moe-fast",
            "--qwen-moe-block-size",
            "auto64",
            "--qwen-moe-m32-n256",
            "--qwen-fast-moe-align",
            "--prefill-chunk",
            "2048",
            "--gdn-kernels",
            "cuda-hybrid",
            "--gdn-cuda-kernels",
            "/tmp/gdn_cuda",
            "--w8a16-backend",
            "marlin",
            "--marlin-dense-tiles",
            "wide",
            "--int8-projections",
            "gdn_out,lm_head",
            "--int8-projections-replace",
        ])
        .unwrap();
        assert_eq!(qwen_q7b.prefill_chunk, 2048);
        assert_eq!(qwen_q7b.options.max_step_tokens, Some(2048));
        assert_eq!(
            qwen_q7b.options.qwen_moe_block_size,
            QwenMoeBlockSize::Auto64
        );
        assert_eq!(qwen_q7b.options.gdn_kernels, GdnKernels::CudaHybrid);
        assert!(!qwen_q7b.options.gdn_decode_fast);
        assert_eq!(
            qwen_q7b.options.int8_projections,
            vec![Int8ProjectionFamily::GdnOut, Int8ProjectionFamily::LmHead]
        );
        // Wave Q21: --gdn-decode-fast defaults off, requires cuda-warp|cuda-hybrid|cuda-chunk,
        // and propagates to rank 0, rank 1, and MTP drafter options.
        assert!(
            parse(&["--gdn-decode-fast"])
                .err()
                .unwrap()
                .contains("--gdn-decode-fast")
        );
        assert!(
            parse(&["--gdn-kernels", "fused-exact", "--gdn-decode-fast"])
                .err()
                .unwrap()
                .contains("--gdn-decode-fast")
        );
        for mode in ["cuda-warp", "cuda-hybrid", "cuda-chunk"] {
            let q21 = parse(&[
                "--gdn-kernels",
                mode,
                "--gdn-decode-fast",
                "--mtp",
                "4",
                "--mtp-package",
                "/tmp/mtp.ref.qep",
            ])
            .unwrap();
            assert!(q21.options.gdn_decode_fast);
            assert!(mtp_drafter_options(&q21, None, None, true).gdn_decode_fast);
        }
        let qwen_256 = parse(&["--prefill-chunk", "256"]).unwrap();
        assert_eq!(qwen_256.options.max_step_tokens, Some(256));
        assert!(!qwen_256.options.qwen_slim_scratch);
        let wave6 = parse(&[
            "--package",
            "inkling.qep",
            "--prefill-chunk",
            "512",
            "--marlin-moe-fast",
            "--moe-backend",
            "marlin",
            "--inkling-moe-m32",
            "--inkling-mxfp8-s3",
            "--cuda-graph",
            "--inkling-serve-graphs",
            "--dspark-package",
            "dspark.qep",
            "--dspark-drafts",
            "3",
            "--inkling-greedy-argmax",
            "--dspark-fused-head",
        ])
        .unwrap();
        assert_eq!(wave6.prefill_chunk, 512);
        assert!(
            wave6.inkling_moe_m32
                && wave6.inkling_mxfp8_s3
                && wave6.inkling_serve_graphs
                && wave6.dspark_fused_head
        );
        assert!(
            parse(&["--package", "inkling.qep", "--inkling-moe-m32"])
                .err()
                .unwrap()
                .contains("requires --marlin-moe-fast")
        );
        for tile in [
            "marlin_nvfp4_fast_m8_k64_n128_t128_s3",
            "marlin_nvfp4_fast_m16_k64_n128_t128_s3",
        ] {
            assert!(
                parse(&[
                    "--package",
                    "inkling.qep",
                    "--marlin-moe-fast",
                    "--inkling-moe-m32",
                    "--marlin-moe-fast-config",
                    tile
                ])
                .err()
                .unwrap()
                .contains("conflicts with an M8/M16")
            );
        }
        assert!(
            parse(&["--inkling-mxfp8-s3"])
                .err()
                .unwrap()
                .contains("require an Inkling-2")
        );
        assert!(
            parse(&["--package", "inkling.qep", "--inkling-serve-graphs"])
                .err()
                .unwrap()
                .contains("requires --cuda-graph")
        );
        assert!(
            parse(&[
                "--package",
                "inkling.qep",
                "--cuda-graph",
                "--inkling-serve-graphs",
                "--inkling-full-graphs",
            ])
            .err()
            .unwrap()
            .contains("mutually exclusive")
        );
        assert!(
            parse(&["--package", "inkling.qep", "--dspark-fused-head"])
                .err()
                .unwrap()
                .contains("requires --inkling-greedy-argmax")
        );
    }

    #[test]
    fn dspark_fused_head_requires_an_enabled_drafter() {
        for extra in [
            &[][..],
            &["--dspark-drafts", "3"][..],
            &["--dspark-package", "dspark.qep", "--dspark-drafts", "0"][..],
        ] {
            let mut config = EngineConfig::default();
            let mut args = [
                "--package",
                "inkling.qep",
                "--inkling-greedy-argmax",
                "--dspark-fused-head",
            ]
            .into_iter()
            .chain(extra.iter().copied())
            .map(str::to_owned);
            while let Some(flag) = args.next() {
                assert!(config.apply(&flag, &mut args).unwrap(), "{flag}");
            }
            assert_eq!(
                config.finish().unwrap_err(),
                "--dspark-fused-head requires a DSpark package and a positive draft count"
            );
        }
    }

    #[test]
    fn engine_flags_parse_and_cross_check() {
        let mut config = EngineConfig::default();
        let mut args = [
            "--cuda-graph",
            "--gemm",
            "cublas",
            "--moe-backend",
            "marlin",
            "--moe-align",
            "warp",
            "--prefill-chunk",
            "80",
            "--pp-overlap-prefill",
            "--pp-split",
            "28",
            "--mtp",
            "4",
            "--small-gemm",
            "fused",
        ]
        .into_iter()
        .map(str::to_owned);
        while let Some(arg) = args.clone().next() {
            let arg = args.next().unwrap_or(arg);
            assert!(config.apply(&arg, &mut args).unwrap(), "{arg}");
        }
        // --mtp without a package is the classic footgun finish() rejects.
        assert!(config.finish().is_err());
        let mut args = ["--mtp-package", "mtp.qep"].into_iter().map(str::to_owned);
        let flag = args.next().unwrap();
        assert!(config.apply(&flag, &mut args).unwrap());
        config.finish().unwrap();
        assert!(matches!(config.options.gemm, GemmBackend::Cublas { .. }));
        assert!(config.options.cuda_graph);
        assert_eq!(config.mtp, 4);
        assert_eq!(config.prefill_chunk, 80);
        assert!(config.options.max_step_tokens.is_none());
        assert!(config.pp_overlap_prefill);
        assert_eq!(config.pp_split, 28);
        assert_eq!(config.options.small_gemm, SmallGemm::Fused);
        assert_eq!(config.options.moe_align, MoeAlign::Warp);
        assert_eq!(EngineConfig::default().options.moe_align, MoeAlign::Legacy);
        assert_eq!(
            EngineConfig::default().options.small_gemm,
            SmallGemm::Cublas
        );
        assert_eq!(EngineConfig::default().pp_split, DEFAULT_PP_SPLIT);
        for invalid in ["gemv", ""] {
            let mut args = ["--small-gemm", invalid].into_iter().map(str::to_owned);
            let flag = args.next().unwrap();
            assert!(EngineConfig::default().apply(&flag, &mut args).is_err());
        }
        assert!(!EngineConfig::default().pp_overlap_prefill);
        assert!(!EngineConfig::default().pp_peer_double_buffer);
        assert!(!EngineConfig::default().options.pp_peer_double_buffer);
        // Wave Q14: --pp-peer-double-buffer validation and drafter option isolation.
        {
            let mut alone = EngineConfig::default();
            let mut args = ["--pp-peer-double-buffer"].into_iter().map(str::to_owned);
            let flag = args.next().unwrap();
            assert!(alone.apply(&flag, &mut args).unwrap());
            let err = alone.finish().unwrap_err();
            assert!(err.contains("--pp-overlap-prefill"), "{err}");

            let mut peer_off = EngineConfig::default();
            let mut args = [
                "--pp-overlap-prefill",
                "--pp-peer",
                "off",
                "--pp-peer-double-buffer",
            ]
            .into_iter()
            .map(str::to_owned);
            while let Some(arg) = args.next() {
                assert!(peer_off.apply(&arg, &mut args).unwrap());
            }
            let err = peer_off.finish().unwrap_err();
            assert!(err.contains("--pp-peer"), "{err}");

            let mut valid = EngineConfig::default();
            let mut args = [
                "--pp-overlap-prefill",
                "--pp-peer",
                "on",
                "--pp-peer-double-buffer",
            ]
            .into_iter()
            .map(str::to_owned);
            while let Some(arg) = args.next() {
                assert!(valid.apply(&arg, &mut args).unwrap());
            }
            valid.finish().unwrap();
            assert!(valid.pp_peer_double_buffer);
            assert!(valid.options.pp_peer_double_buffer);
            let drafter_opts = mtp_drafter_options(&valid, None, None, true);
            assert!(!drafter_opts.pp_peer_double_buffer);
            assert!(!drafter_opts.pp_prefill_async_dma);
        }
        // Wave P2: --pp-prefill-async-dma default off, validation, and drafter propagation.
        {
            assert!(!EngineConfig::default().pp_prefill_async_dma);
            assert!(!EngineConfig::default().options.pp_prefill_async_dma);

            let mut alone = EngineConfig::default();
            let mut args = ["--pp-prefill-async-dma"].into_iter().map(str::to_owned);
            let flag = args.next().unwrap();
            assert!(alone.apply(&flag, &mut args).unwrap());
            let err = alone.finish().unwrap_err();
            assert!(err.contains("--pp-overlap-prefill"), "{err}");

            let mut no_db = EngineConfig::default();
            let mut args = ["--pp-overlap-prefill", "--pp-prefill-async-dma"]
                .into_iter()
                .map(str::to_owned);
            while let Some(arg) = args.next() {
                assert!(no_db.apply(&arg, &mut args).unwrap());
            }
            let err = no_db.finish().unwrap_err();
            assert!(err.contains("--pp-peer-double-buffer"), "{err}");

            let mut peer_off = EngineConfig::default();
            let mut args = [
                "--pp-overlap-prefill",
                "--pp-peer-double-buffer",
                "--pp-peer",
                "off",
                "--pp-prefill-async-dma",
            ]
            .into_iter()
            .map(str::to_owned);
            while let Some(arg) = args.next() {
                assert!(peer_off.apply(&arg, &mut args).unwrap());
            }
            let err = peer_off.finish().unwrap_err();
            assert!(err.contains("--pp-peer"), "{err}");

            let mut valid = EngineConfig::default();
            let mut args = [
                "--pp-overlap-prefill",
                "--pp-peer",
                "on",
                "--pp-peer-double-buffer",
                "--pp-prefill-async-dma",
            ]
            .into_iter()
            .map(str::to_owned);
            while let Some(arg) = args.next() {
                assert!(valid.apply(&arg, &mut args).unwrap());
            }
            valid.finish().unwrap();
            assert!(valid.pp_prefill_async_dma);
            assert!(valid.options.pp_prefill_async_dma);
            let drafter_opts = mtp_drafter_options(&valid, None, None, true);
            assert!(drafter_opts.pp_prefill_async_dma);
            assert!(!drafter_opts.pp_peer_double_buffer);
        }
        for invalid in ["0", "4097", "many"] {
            let mut args = ["--prefill-chunk", invalid].into_iter().map(str::to_owned);
            let flag = args.next().unwrap();
            assert!(EngineConfig::default().apply(&flag, &mut args).is_err());
        }
        // Unit P22: --prefill-chunk in 81..=256 scales options.max_step_tokens and
        // allows --router-cuda-kernels with Marlin MoE; <= 80 leaves it None.
        let mut p22 = EngineConfig::default();
        let mut p22_args = [
            "--prefill-chunk",
            "256",
            "--moe-backend",
            "marlin",
            "--router-cuda-kernels",
            "router_cuda",
        ]
        .into_iter()
        .map(str::to_owned);
        while let Some(arg) = p22_args.next() {
            assert!(p22.apply(&arg, &mut p22_args).unwrap(), "{arg}");
        }
        p22.finish().unwrap();
        assert_eq!(p22.prefill_chunk, 256);
        assert_eq!(p22.options.max_step_tokens, Some(256));
        assert_eq!(
            p22.options.router_cuda_kernels,
            Some(PathBuf::from("router_cuda"))
        );
        for invalid in ["0", "1", "48", "many"] {
            let mut args = ["--pp-split", invalid].into_iter().map(str::to_owned);
            let flag = args.next().unwrap();
            assert!(EngineConfig::default().apply(&flag, &mut args).is_err());
        }
        // Unknown flags are the caller's business.
        let mut empty = std::iter::empty();
        assert!(
            !EngineConfig::default()
                .apply("--listen", &mut empty)
                .unwrap()
        );
        // Unit P6b: default off, opt-in flag + optional router-cuda-kernels dir.
        assert!(!EngineConfig::default().options.moe_zero_copy_overlap);
        assert!(
            EngineConfig::default()
                .options
                .router_cuda_kernels
                .is_none()
        );
        let mut p6b = EngineConfig::default();
        let mut p6b_args = ["--router-cuda-kernels", "router_cuda"]
            .into_iter()
            .map(str::to_owned);
        let flag = p6b_args.next().unwrap();
        assert!(p6b.apply(&flag, &mut p6b_args).unwrap());
        assert!(p6b.finish().is_err());
        let mut flag_only = std::iter::empty();
        assert!(
            p6b.apply("--moe-zero-copy-overlap", &mut flag_only)
                .unwrap()
        );
        p6b.finish().unwrap();
        assert!(p6b.options.moe_zero_copy_overlap);
        assert_eq!(
            p6b.options.router_cuda_kernels,
            Some(PathBuf::from("router_cuda"))
        );
        // Unit P11: default off, rejects kernels/config without --marlin-moe-fast,
        // and rejects --marlin-moe-fast without a Marlin MoE backend.
        assert!(!EngineConfig::default().options.marlin_moe_fast);
        assert!(
            EngineConfig::default()
                .options
                .marlin_moe_fast_kernels
                .is_none()
        );
        assert!(
            EngineConfig::default()
                .options
                .marlin_moe_fast_config
                .is_none()
        );
        let mut p11_k = EngineConfig::default();
        let mut p11_k_args = ["--marlin-moe-fast-kernels", "marlin_moe_fast"]
            .into_iter()
            .map(str::to_owned);
        let flag = p11_k_args.next().unwrap();
        assert!(p11_k.apply(&flag, &mut p11_k_args).unwrap());
        assert!(p11_k.finish().is_err());

        let mut p11_c = EngineConfig::default();
        let mut p11_c_args = ["--marlin-moe-fast-config", "auto"]
            .into_iter()
            .map(str::to_owned);
        let flag = p11_c_args.next().unwrap();
        assert!(p11_c.apply(&flag, &mut p11_c_args).unwrap());
        assert!(p11_c.finish().is_err());

        let mut p11 = EngineConfig::default();
        let mut flag_only = std::iter::empty();
        assert!(p11.apply("--marlin-moe-fast", &mut flag_only).unwrap());
        assert!(p11.finish().is_err()); // requires Marlin MoE backend
        let mut moe_args = [
            "--moe-backend",
            "marlin",
            "--marlin-moe-fast-kernels",
            "fast_dir",
            "--marlin-moe-fast-config",
            "marlin_nvfp4_fast_m8_k128_n128_t256_s3",
        ]
        .into_iter()
        .map(str::to_owned);
        while let Some(arg) = moe_args.next() {
            assert!(p11.apply(&arg, &mut moe_args).unwrap());
        }
        p11.finish().unwrap();
        assert!(p11.options.marlin_moe_fast);
        assert_eq!(
            p11.options.marlin_moe_fast_kernels,
            Some(PathBuf::from("fast_dir"))
        );
        assert_eq!(
            p11.options.marlin_moe_fast_config.as_deref(),
            Some("marlin_nvfp4_fast_m8_k128_n128_t256_s3")
        );

        // Wave Q18: --marlin-dense-fast-decode + --marlin-dense-decode-config.
        assert!(!EngineConfig::default().options.marlin_dense_fast_decode);
        assert!(
            EngineConfig::default()
                .options
                .marlin_dense_decode_config
                .is_none()
        );
        let mut q18_bad_backend = EngineConfig::default();
        assert!(
            q18_bad_backend
                .apply("--marlin-dense-fast-decode", &mut std::iter::empty())
                .unwrap()
        );
        assert!(q18_bad_backend.finish().is_err());

        let mut q18_missing_flag = EngineConfig::default();
        let mut args = [
            "--w8a16-backend",
            "marlin",
            "--marlin-dense-decode-config",
            "auto",
        ]
        .into_iter()
        .map(str::to_owned);
        while let Some(arg) = args.next() {
            assert!(q18_missing_flag.apply(&arg, &mut args).unwrap());
        }
        assert!(q18_missing_flag.finish().is_err());

        let mut q18_unknown = EngineConfig::default();
        let mut args = ["--marlin-dense-decode-config", "bogus"]
            .into_iter()
            .map(str::to_owned);
        let flag = args.next().unwrap();
        assert!(q18_unknown.apply(&flag, &mut args).is_err());

        let mut q18 = EngineConfig::default();
        let mut args = [
            "--w8a16-backend",
            "marlin",
            "--marlin-dense-fast-decode",
            "--marlin-dense-decode-config",
            "marlin_dense_u8_m8_k64_n64_t128_s3",
        ]
        .into_iter()
        .map(str::to_owned);
        while let Some(arg) = args.next() {
            assert!(q18.apply(&arg, &mut args).unwrap());
        }
        q18.finish().unwrap();
        assert!(q18.options.marlin_dense_fast_decode);
        assert_eq!(
            q18.options.marlin_dense_decode_config.as_deref(),
            Some("marlin_dense_u8_m8_k64_n64_t128_s3")
        );
        let drafter_opts = mtp_drafter_options(&q18, None, None, true);
        assert!(drafter_opts.marlin_dense_fast_decode);
        assert_eq!(
            drafter_opts.marlin_dense_decode_config.as_deref(),
            Some("marlin_dense_u8_m8_k64_n64_t128_s3")
        );
        assert_eq!(drafter_opts.marlin_dense_tiles, MarlinDenseTiles::Narrow);

        // Wave D5: --marlin-dense-n32-decode, --qwen-shared-mlp-overlap, --int8-projections shared,ple.
        assert!(!EngineConfig::default().options.marlin_dense_n32_decode);
        assert!(!EngineConfig::default().options.qwen_shared_mlp_overlap);
        for flag in ["--marlin-dense-n32-decode", "--qwen-shared-mlp-overlap"] {
            assert!(
                ENGINE_USAGE.lines().any(|line| {
                    line.trim_start().starts_with(flag) && line.contains("default off")
                }),
                "{flag} missing from ENGINE_USAGE"
            );
        }
        let mut d5_bad_n32 = EngineConfig::default();
        assert!(
            d5_bad_n32
                .apply("--marlin-dense-n32-decode", &mut std::iter::empty())
                .unwrap()
        );
        assert!(d5_bad_n32.finish().is_err());

        let mut d5_bad_overlap = EngineConfig::default();
        assert!(
            d5_bad_overlap
                .apply("--qwen-shared-mlp-overlap", &mut std::iter::empty())
                .unwrap()
        );
        assert!(d5_bad_overlap.finish().is_err());

        let mut d5_bad_triton = EngineConfig::default();
        let mut args = [
            "--moe-zero-copy-overlap",
            "--qwen-shared-mlp-overlap",
            "--small-gemm",
            "triton",
        ]
        .into_iter()
        .map(str::to_owned);
        while let Some(arg) = args.next() {
            assert!(d5_bad_triton.apply(&arg, &mut args).unwrap());
        }
        assert!(d5_bad_triton.finish().is_err());

        // --qwen-shared-mlp-overlap cleanly allows --small-gemm fused + --int8-projections shared,ple
        // and forwards both flags to mtp_drafter_options.
        let mut d5 = EngineConfig::default();
        let mut args = [
            "--gemm",
            "cublas",
            "--small-gemm",
            "fused",
            "--moe-zero-copy-overlap",
            "--qwen-shared-mlp-overlap",
            "--w8a16-backend",
            "marlin",
            "--marlin-dense-tiles",
            "wide",
            "--marlin-dense-fast-decode",
            "--marlin-dense-n32-decode",
            "--int8-projections",
            "gdn_out,shared,ple",
            "--int8-projections-replace",
        ]
        .into_iter()
        .map(str::to_owned);
        while let Some(arg) = args.next() {
            assert!(d5.apply(&arg, &mut args).unwrap());
        }
        d5.finish().unwrap();
        assert!(d5.options.marlin_dense_n32_decode);
        assert!(d5.options.qwen_shared_mlp_overlap);
        assert_eq!(
            d5.options.int8_projections,
            vec![
                Int8ProjectionFamily::GdnOut,
                Int8ProjectionFamily::Shared,
                Int8ProjectionFamily::Ple,
            ]
        );
        let d5_drafter = mtp_drafter_options(&d5, None, None, true);
        assert!(d5_drafter.marlin_dense_n32_decode);
        assert!(d5_drafter.qwen_shared_mlp_overlap);
        assert_eq!(d5_drafter.int8_projections, d5.options.int8_projections);

        // Wave Q24: --mtp-fc-w8a16 and --mtp-single-graph (default off, validated, drafter-only).
        assert!(!EngineConfig::default().options.mtp_fc_w8a16);
        assert!(!EngineConfig::default().options.mtp_single_graph);
        for flag in ["--mtp-fc-w8a16", "--mtp-single-graph"] {
            assert!(
                ENGINE_USAGE.lines().any(|line| {
                    line.trim_start().starts_with(flag) && line.contains("default off")
                }),
                "{flag} missing from ENGINE_USAGE"
            );
        }
        let apply_all = |flags: &[&str]| -> Result<EngineConfig, String> {
            let mut cfg = EngineConfig::default();
            let mut args = flags.iter().copied().map(str::to_owned);
            while let Some(arg) = args.next() {
                assert!(cfg.apply(&arg, &mut args)?);
            }
            cfg.finish()?;
            Ok(cfg)
        };
        assert!(apply_all(&["--mtp-fc-w8a16"]).is_err());
        assert!(apply_all(&["--mtp", "4", "--mtp-package", "mtp.qep", "--mtp-fc-w8a16"]).is_err());
        assert!(
            apply_all(&[
                "--mtp",
                "4",
                "--mtp-package",
                "mtp.qep",
                "--mtp-single-graph",
            ])
            .is_err()
        );
        assert!(
            apply_all(&[
                "--mtp",
                "4",
                "--mtp-package",
                "mtp.qep",
                "--cuda-graph",
                "--fast-draft-sampling",
                "--draft-head",
                "w8a16",
                "--mtp-single-graph",
            ])
            .is_err()
        );
        let q24 = apply_all(&[
            "--mtp",
            "4",
            "--mtp-package",
            "mtp.qep",
            "--w8a16-backend",
            "marlin",
            "--cuda-graph",
            "--fast-draft-sampling",
            "--draft-head",
            "w8a16",
            "--draft-vocab",
            "vocab.json",
            "--mtp-fc-w8a16",
            "--mtp-single-graph",
        ])
        .unwrap();
        assert!(q24.options.mtp_fc_w8a16);
        assert!(q24.options.mtp_single_graph);
        // Rank 0/1 keep default Narrow tiles unless requested; only the MTP drafter
        // switches to MarlinDenseTiles::Wide when --mtp-fc-w8a16 is active.
        assert_eq!(q24.options.marlin_dense_tiles, MarlinDenseTiles::Narrow);
        let q24_drafter_batched = mtp_drafter_options(&q24, None, None, true);
        assert!(q24_drafter_batched.mtp_head);
        assert!(q24_drafter_batched.mtp_fc_w8a16);
        assert!(q24_drafter_batched.mtp_single_graph);
        assert_eq!(
            q24_drafter_batched.marlin_dense_tiles,
            MarlinDenseTiles::Wide
        );
        // Non-batched load path (sm80-generate / NativeEngine) never enables
        // mtp_single_graph (avoids ~321 MiB unused MtpSingleGraphState).
        let q24_drafter_non_batched = mtp_drafter_options(&q24, None, None, false);
        assert!(q24_drafter_non_batched.mtp_head);
        assert!(q24_drafter_non_batched.mtp_fc_w8a16);
        assert!(!q24_drafter_non_batched.mtp_single_graph);
        assert_eq!(
            q24_drafter_non_batched.marlin_dense_tiles,
            MarlinDenseTiles::Wide
        );

        // Wave D8: --marlin-dense-sk4-decode and --mtp-fc-overlap (default off, validated, propagated).
        assert!(!EngineConfig::default().options.marlin_dense_sk4_decode);
        assert!(!EngineConfig::default().options.mtp_fc_overlap);
        for flag in ["--marlin-dense-sk4-decode", "--mtp-fc-overlap"] {
            assert!(
                ENGINE_USAGE.lines().any(|line| {
                    line.trim_start().starts_with(flag) && line.contains("default off")
                }),
                "{flag} missing from ENGINE_USAGE"
            );
        }
        assert!(apply_all(&["--marlin-dense-sk4-decode"]).is_err());
        assert!(apply_all(&["--mtp-fc-overlap"]).is_err());
        assert!(
            apply_all(&[
                "--mtp",
                "4",
                "--mtp-package",
                "mtp.qep",
                "--w8a16-backend",
                "marlin",
                "--moe-zero-copy-overlap",
                "--mtp-fc-overlap",
            ])
            .is_err()
        );
        assert!(
            apply_all(&[
                "--mtp",
                "4",
                "--mtp-package",
                "mtp.qep",
                "--w8a16-backend",
                "marlin",
                "--mtp-fc-w8a16",
                "--mtp-fc-overlap",
            ])
            .is_err()
        );
        let d8 = apply_all(&[
            "--mtp",
            "4",
            "--mtp-package",
            "mtp.qep",
            "--w8a16-backend",
            "marlin",
            "--moe-zero-copy-overlap",
            "--marlin-dense-sk4-decode",
            "--mtp-fc-w8a16",
            "--mtp-fc-overlap",
        ])
        .unwrap();
        assert!(d8.options.marlin_dense_sk4_decode);
        assert!(d8.options.mtp_fc_overlap);
        let d8_drafter = mtp_drafter_options(&d8, None, None, true);
        assert!(d8_drafter.marlin_dense_sk4_decode);
        assert!(d8_drafter.mtp_fc_overlap);

        // Wave P1: --marlin-dense-dequant-cublas & --marlin-dense-batch-decode
        // (default off, validated, documented in ENGINE_USAGE, propagated to drafter).
        assert!(!EngineConfig::default().options.marlin_dense_dequant_cublas);
        assert!(!EngineConfig::default().options.marlin_dense_batch_decode);
        for flag in [
            "--marlin-dense-dequant-cublas",
            "--marlin-dense-batch-decode",
        ] {
            assert!(
                ENGINE_USAGE.lines().any(|line| {
                    line.trim_start().starts_with(flag) && line.contains("default off")
                }),
                "{flag} missing from ENGINE_USAGE"
            );
        }
        assert!(apply_all(&["--marlin-dense-batch-decode"]).is_err());
        assert!(apply_all(&["--marlin-dense-dequant-cublas"]).is_err());
        assert!(
            apply_all(&[
                "--w8a16-backend",
                "marlin",
                "--gemm",
                "triton",
                "--marlin-dense-dequant-cublas",
            ])
            .is_err()
        );
        let p1 = apply_all(&[
            "--w8a16-backend",
            "marlin",
            "--gemm",
            "cublas",
            "--marlin-dense-dequant-cublas",
            "--marlin-dense-batch-decode",
        ])
        .unwrap();
        assert!(p1.options.marlin_dense_dequant_cublas);
        assert!(p1.options.marlin_dense_batch_decode);
        let p1_drafter = mtp_drafter_options(&p1, None, None, true);
        assert!(p1_drafter.marlin_dense_dequant_cublas);
        assert!(p1_drafter.marlin_dense_batch_decode);

        // Wave V4A: --prefill-w8a8-int8-tc (opt-in lossy INT8 TC prefill; default off,
        // validated, clearly documented in ENGINE_USAGE; disabled on drafter which never runs
        // M >= 512 prefill so it does not waste 75 MiB scratch on GPU 1).
        assert!(!EngineConfig::default().options.prefill_w8a8_int8_tc);
        assert!(
            ENGINE_USAGE.lines().any(|line| {
                line.trim_start().starts_with("--prefill-w8a8-int8-tc")
                    && line.to_ascii_lowercase().contains("lossy")
                    && line.contains("default off")
            }),
            "--prefill-w8a8-int8-tc missing or not marked lossy/default off in ENGINE_USAGE"
        );
        assert!(apply_all(&["--prefill-w8a8-int8-tc"]).is_err());
        assert!(
            apply_all(&[
                "--w8a16-backend",
                "marlin",
                "--gemm",
                "triton",
                "--prefill-w8a8-int8-tc",
            ])
            .is_err()
        );
        let v4a = apply_all(&[
            "--w8a16-backend",
            "marlin",
            "--gemm",
            "cublas",
            "--prefill-w8a8-int8-tc",
        ])
        .unwrap();
        assert!(v4a.options.prefill_w8a8_int8_tc);
        let v4a_drafter = mtp_drafter_options(&v4a, None, None, true);
        assert!(!v4a_drafter.prefill_w8a8_int8_tc);

        // Unit P14: default off, opt-in flag + optional qsa-prefill-cuda-kernels dir.
        assert!(!EngineConfig::default().options.qsa_prefill_fast);
        assert!(
            EngineConfig::default()
                .options
                .qsa_prefill_cuda_kernels
                .is_none()
        );
        let mut p14 = EngineConfig::default();
        let mut p14_args = ["--qsa-prefill-cuda-kernels", "qsa_prefill_cuda"]
            .into_iter()
            .map(str::to_owned);
        let flag = p14_args.next().unwrap();
        assert!(p14.apply(&flag, &mut p14_args).unwrap());
        assert!(p14.finish().is_err());
        let mut p14_flag = std::iter::empty();
        assert!(p14.apply("--qsa-prefill-fast", &mut p14_flag).unwrap());
        p14.finish().unwrap();
        assert!(p14.options.qsa_prefill_fast);
        assert!(!p14.options.qsa_prefill_attn_tc);
        assert_eq!(
            p14.options.qsa_prefill_cuda_kernels,
            Some(PathBuf::from("qsa_prefill_cuda"))
        );

        // Wave V5A: --qsa-prefill-attn-tc defaults off and accepts --qsa-prefill-cuda-kernels.
        assert!(!EngineConfig::default().options.qsa_prefill_attn_tc);
        let mut v5a = EngineConfig::default();
        let mut v5a_args = ["--qsa-prefill-cuda-kernels", "qsa_prefill_cuda"]
            .into_iter()
            .map(str::to_owned);
        let flag = v5a_args.next().unwrap();
        assert!(v5a.apply(&flag, &mut v5a_args).unwrap());
        let mut v5a_flag = std::iter::empty();
        assert!(v5a.apply("--qsa-prefill-attn-tc", &mut v5a_flag).unwrap());
        v5a.finish().unwrap();
        assert!(v5a.options.qsa_prefill_attn_tc);
        assert!(!v5a.options.qsa_prefill_fast);
        assert_eq!(
            v5a.options.qsa_prefill_cuda_kernels,
            Some(PathBuf::from("qsa_prefill_cuda"))
        );

        // Unit P25 + Wave Q31: default off, opt-in flags + validation.
        assert!(!EngineConfig::default().options.qsa_scores_cuda);
        assert!(!EngineConfig::default().options.qsa_scores_cuda_decode);
        assert!(!EngineConfig::default().options.qsa_cuda_select_split);
        assert!(
            EngineConfig::default()
                .options
                .qsa_scores_cuda_kernels
                .is_none()
        );
        let mut p25 = EngineConfig::default();
        let mut p25_args = ["--qsa-scores-cuda-kernels", "qsa_scores_cuda"]
            .into_iter()
            .map(str::to_owned);
        let flag = p25_args.next().unwrap();
        assert!(p25.apply(&flag, &mut p25_args).unwrap());
        assert!(p25.finish().is_err());
        let mut p25_flag = std::iter::empty();
        assert!(p25.apply("--qsa-scores-cuda", &mut p25_flag).unwrap());
        p25.finish().unwrap();
        assert!(p25.options.qsa_scores_cuda);
        assert_eq!(
            p25.options.qsa_scores_cuda_kernels,
            Some(PathBuf::from("qsa_scores_cuda"))
        );

        let mut q31_scores = EngineConfig::default();
        assert!(
            q31_scores
                .apply("--qsa-scores-cuda-decode", &mut std::iter::empty())
                .unwrap()
        );
        assert!(
            q31_scores
                .finish()
                .unwrap_err()
                .contains("--qsa-scores-cuda")
        );
        assert!(
            q31_scores
                .apply("--qsa-scores-cuda", &mut std::iter::empty())
                .unwrap()
        );
        q31_scores.finish().unwrap();
        assert!(q31_scores.options.qsa_scores_cuda_decode);

        let mut q31_split = EngineConfig::default();
        assert!(
            q31_split
                .apply("--qsa-cuda-select-split", &mut std::iter::empty())
                .unwrap()
        );
        assert!(
            q31_split
                .finish()
                .unwrap_err()
                .contains("--qsa-cuda-select")
        );
        assert!(
            q31_split
                .apply("--qsa-cuda-select", &mut std::iter::empty())
                .unwrap()
        );
        q31_split.finish().unwrap();
        assert!(q31_split.options.qsa_cuda_select_split);

        // Unit P19: --qsa-decode-cuda defaults off; strict validation on splits and kernels.
        assert!(!EngineConfig::default().options.qsa_decode_cuda);
        assert!(
            EngineConfig::default()
                .options
                .qsa_decode_cuda_splits
                .is_none()
        );
        let mut p19_bad = EngineConfig::default();
        let mut p19_bad_args = ["--qsa-decode-cuda-splits", "auto"]
            .into_iter()
            .map(str::to_owned);
        let flag = p19_bad_args.next().unwrap();
        assert!(p19_bad.apply(&flag, &mut p19_bad_args).unwrap());
        assert!(p19_bad.finish().is_err());

        let mut p19_invalid = EngineConfig::default();
        let mut p19_invalid_args = ["--qsa-decode-cuda-splits", "3"]
            .into_iter()
            .map(str::to_owned);
        let flag = p19_invalid_args.next().unwrap();
        assert!(p19_invalid.apply(&flag, &mut p19_invalid_args).is_err());

        let mut p19 = EngineConfig::default();
        let mut p19_args = [
            "--qsa-decode-cuda",
            "--qsa-decode-cuda-splits",
            "1",
            "--qsa-prefill-cuda-kernels",
            "qsa_prefill_cuda",
        ]
        .into_iter()
        .map(str::to_owned);
        while let Some(flag) = p19_args.next() {
            assert!(p19.apply(&flag, &mut p19_args).unwrap());
        }
        p19.finish().unwrap();
        assert!(p19.options.qsa_decode_cuda);
        assert!(!p19.options.qsa_prefill_fast);
        assert_eq!(
            p19.options.qsa_decode_cuda_splits,
            Some(QsaDecodeCudaSplits::Fixed(1))
        );

        // Wave D3: default off, validation, ENGINE_USAGE, and drafter forwarding.
        assert!(!EngineConfig::default().options.qsa_decode_splits_v2);
        assert!(!EngineConfig::default().options.qsa_coarse_graph_buckets);
        assert!(!EngineConfig::default().options.mtp_reuse_qsa_selection);
        for flag in [
            "--qsa-decode-splits-v2",
            "--qsa-coarse-graph-buckets",
            "--mtp-reuse-qsa-selection",
        ] {
            assert!(
                ENGINE_USAGE.contains(flag),
                "{flag} missing from ENGINE_USAGE"
            );
        }
        let mut d3_bad_v2 = EngineConfig::default();
        assert!(
            d3_bad_v2
                .apply("--qsa-decode-splits-v2", &mut std::iter::empty())
                .unwrap()
        );
        assert!(
            d3_bad_v2
                .finish()
                .unwrap_err()
                .contains("--qsa-decode-cuda")
        );
        let mut d3_bad_reuse = EngineConfig::default();
        assert!(
            d3_bad_reuse
                .apply("--mtp-reuse-qsa-selection", &mut std::iter::empty())
                .unwrap()
        );
        assert!(
            d3_bad_reuse
                .finish()
                .unwrap_err()
                .contains("--mtp-single-graph")
        );
        let mut d3 = EngineConfig::default();
        let mut d3_args = [
            "--mtp",
            "5",
            "--mtp-package",
            "mtp.qep",
            "--cuda-graph",
            "--fast-draft-sampling",
            "--draft-head",
            "w8a16",
            "--draft-vocab",
            "vocab.json",
            "--mtp-single-graph",
            "--mtp-reuse-qsa-selection",
            "--qsa-decode-cuda",
            "--qsa-decode-splits-v2",
            "--qsa-coarse-graph-buckets",
        ]
        .into_iter()
        .map(str::to_owned);
        while let Some(flag) = d3_args.next() {
            assert!(d3.apply(&flag, &mut d3_args).unwrap());
        }
        d3.finish().unwrap();
        assert!(d3.options.qsa_decode_splits_v2);
        assert!(d3.options.qsa_coarse_graph_buckets);
        assert!(d3.options.mtp_reuse_qsa_selection);
        let d3_drafter_batched = mtp_drafter_options(&d3, None, None, true);
        assert!(d3_drafter_batched.qsa_decode_splits_v2);
        assert!(d3_drafter_batched.qsa_coarse_graph_buckets);
        assert!(d3_drafter_batched.mtp_reuse_qsa_selection);
        let d3_drafter_non_batched = mtp_drafter_options(&d3, None, None, false);
        assert!(!d3_drafter_non_batched.mtp_reuse_qsa_selection);
        assert_eq!(
            p19.options.qsa_prefill_cuda_kernels,
            Some(PathBuf::from("qsa_prefill_cuda"))
        );

        // Unit P26: --fast-ple-stage defaults off and syncs EngineConfig + ExecutorOptions.
        assert!(!EngineConfig::default().fast_ple_stage);
        assert!(!EngineConfig::default().options.fast_ple_stage);
        let mut p26 = EngineConfig::default();
        let mut p26_flag = std::iter::empty();
        assert!(p26.apply("--fast-ple-stage", &mut p26_flag).unwrap());
        p26.finish().unwrap();
        assert!(p26.fast_ple_stage);
        assert!(p26.options.fast_ple_stage);
    }

    #[test]
    fn cublaslt_startup_tuning_engine_flags_default_off_and_validate() {
        let defaults = EngineConfig::default();
        assert!(!defaults.options.cublaslt_autotune_startup);
        assert!(defaults.options.cublaslt_tuning.is_none());
        assert!(defaults.options.save_cublaslt_tuning.is_none());

        let apply_all = |flags: &[&str]| -> Result<EngineConfig, String> {
            let mut config = EngineConfig::default();
            let mut iter = flags.iter().map(|s| (*s).to_owned());
            while let Some(arg) = iter.next() {
                assert!(config.apply(&arg, &mut iter)?, "unrecognized flag {arg}");
            }
            config.finish()?;
            Ok(config)
        };

        let err = apply_all(&["--gemm", "cublas", "--save-cublaslt-tuning", "out.json"])
            .err()
            .expect("--save-cublaslt-tuning requires --cublaslt-autotune-startup");
        assert!(
            err.contains("--save-cublaslt-tuning") && err.contains("--cublaslt-autotune-startup"),
            "{err}"
        );

        let err = apply_all(&["--cublaslt-autotune-startup"])
            .err()
            .expect("--cublaslt-autotune-startup requires --gemm cublas");
        assert!(
            err.contains("--cublaslt-autotune-startup") && err.contains("--gemm cublas"),
            "{err}"
        );

        let err = apply_all(&["--cublaslt-tuning", "in.json"])
            .err()
            .expect("--cublaslt-tuning requires --gemm cublas");
        assert!(
            err.contains("--cublaslt-tuning") && err.contains("--gemm cublas"),
            "{err}"
        );

        let config = apply_all(&[
            "--gemm",
            "cublas",
            "--cublaslt-autotune-startup",
            "--cublaslt-tuning",
            "in.json",
            "--save-cublaslt-tuning",
            "out.json",
        ])
        .unwrap();
        assert!(config.options.cublaslt_autotune_startup);
        assert_eq!(
            config.options.cublaslt_tuning,
            Some(PathBuf::from("in.json"))
        );
        assert_eq!(
            config.options.save_cublaslt_tuning,
            Some(PathBuf::from("out.json"))
        );
    }

    #[test]
    fn draft_vocab_file_parses_truncates_and_rejects_bad_lists() {
        let dir = std::env::temp_dir().join(format!(
            "sm80-serve-draft-vocab-test-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("ids.json");
        std::fs::write(&file, "[248046, 11, 7, 42, 1000]").unwrap();
        assert_eq!(
            load_draft_vocab(&file, None).unwrap().ids()[..5],
            [248046, 11, 7, 42, 1000]
        );
        let truncated = load_draft_vocab(&file, Some(3)).unwrap();
        assert_eq!(truncated.file_len(), 3);
        assert_eq!(truncated.ids()[..4], [248046, 11, 7, 0]);
        assert!(load_draft_vocab(&file, Some(6)).is_err(), "size above file");
        std::fs::write(&file, "[3, 7, 11, 248046]").unwrap();
        assert!(
            load_draft_vocab(&file, None).is_ok(),
            "whole id-sorted file"
        );
        assert!(
            load_draft_vocab(&file, Some(2)).is_err(),
            "truncating an id-sorted file"
        );
        std::fs::write(&file, "[1, 2, 2]").unwrap();
        assert!(load_draft_vocab(&file, None).is_err(), "duplicate id");
        std::fs::write(&file, "[-1, 5]").unwrap();
        assert!(load_draft_vocab(&file, None).is_err(), "negative id");
        std::fs::write(&file, "[7, 1.5]").unwrap();
        assert!(load_draft_vocab(&file, None).is_err(), "non-integer id");
        std::fs::write(&file, "[7, \"11\"]").unwrap();
        assert!(load_draft_vocab(&file, None).is_err(), "string id");
        std::fs::write(&file, "{\"ids\": [1]}").unwrap();
        assert!(load_draft_vocab(&file, None).is_err(), "not a list");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn eos_stops_on_the_union_of_both_checkpoint_configs() {
        let config = json!({"text_config": {"eos_token_id": 248044}});
        let generation = json!({"eos_token_id": [248046, 248044]});
        assert_eq!(
            eos_ids_from_configs(&config, Some(&generation)),
            [248044, 248046]
        );
        assert_eq!(eos_ids_from_configs(&config, None), [248044]);
    }

    #[test]
    fn draft_head_additional_device_bytes_accounts_for_replaced_bf16_and_w8a16_heads() {
        let mut cfg = EngineConfig::default();
        cfg.options.draft_head = DraftHead::Bf16;
        cfg.options.int8_projections = vec![Int8ProjectionFamily::LmHead];
        cfg.options.int8_projections_replace = true;

        // mtp == 0 always reports 0 additional device bytes even when LmHead is replaced.
        cfg.mtp = 0;
        assert_eq!(draft_head_additional_device_bytes(&cfg, None), 0);

        // mtp > 0 + DraftHead::Bf16 + replaced LmHead retains the full BF16 lm_head on GPU 1.
        cfg.mtp = 4;
        assert_eq!(
            draft_head_additional_device_bytes(&cfg, None),
            VOCAB_SIZE * HIDDEN_SIZE * 2
        );

        // Without replacement (or without LmHead in int8_projections), BF16 draft head shares
        // rank 1's already-resident BF16 lm_head at 0 additional bytes.
        cfg.options.int8_projections_replace = false;
        assert_eq!(draft_head_additional_device_bytes(&cfg, None), 0);
        cfg.options.int8_projections_replace = true;
        cfg.options.int8_projections = vec![Int8ProjectionFamily::Hc];
        assert_eq!(draft_head_additional_device_bytes(&cfg, None), 0);

        // DraftHead::W8a16 reports W8A16_LM_HEAD_BYTES (unpruned) or vocab.device_bytes() (pruned),
        // and 0 when mtp == 0.
        cfg.options.draft_head = DraftHead::W8a16;
        assert_eq!(
            draft_head_additional_device_bytes(&cfg, None),
            crate::executor::W8A16_LM_HEAD_BYTES
        );
        let vocab = DraftVocab::new((0..200).collect()).unwrap();
        assert_eq!(
            draft_head_additional_device_bytes(&cfg, Some(&vocab)),
            vocab.device_bytes()
        );
        cfg.mtp = 0;
        assert_eq!(draft_head_additional_device_bytes(&cfg, Some(&vocab)), 0);
    }

    #[test]
    fn im_start_joins_the_checkpoint_end_set_but_not_an_eos_id_override() {
        let dir = std::env::temp_dir().join(format!("sm80-im-start-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut config = EngineConfig::default();
        config.options.host_dir = Some(dir.clone());
        std::fs::write(
            dir.join("config.json"),
            r#"{"text_config": {"eos_token_id": 248044}}"#,
        )
        .unwrap();
        std::fs::write(
            dir.join("generation_config.json"),
            r#"{"eos_token_id": [248046, 248044]}"#,
        )
        .unwrap();
        // No tokenizer_config.json: as before.
        assert_eq!(eos_ids(&config).unwrap(), [248044, 248046]);
        let tokenizer = |names: &[(&str, &str)]| {
            let tokens: serde_json::Map<String, Value> = names
                .iter()
                .map(|(id, content)| ((*id).to_owned(), json!({"content": content})))
                .collect();
            json!({"added_tokens_decoder": tokens}).to_string()
        };
        // The file does not name the token: as before.
        std::fs::write(
            dir.join("tokenizer_config.json"),
            tokenizer(&[("248046", "<|im_end|>")]),
        )
        .unwrap();
        assert_eq!(eos_ids(&config).unwrap(), [248044, 248046]);
        // The id comes from the file, by content.
        std::fs::write(
            dir.join("tokenizer_config.json"),
            tokenizer(&[("248046", "<|im_end|>"), ("77", "<|im_start|>")]),
        )
        .unwrap();
        assert_eq!(eos_ids(&config).unwrap(), [248044, 248046, 77]);
        config.eos_id = Some(5);
        assert_eq!(eos_ids(&config).unwrap(), [5]);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn batched_scheduler_cuts_the_reply_at_a_second_end_token() {
        // The fake repeats its last token for ever; here that token is the
        // second id of the end set, standing in for `<|im_start|>`.
        let im_start = 258;
        let prompt = [7, 1, 2]; // five text tokens, then `im_start`
        let mut expected: Vec<i32> = (0..5)
            .map(|generation| FakeBatchBackend::token(im_start, &prompt, generation))
            .collect();
        expected.push(im_start);
        for mtp in [0, 4] {
            let mut engine = BatchedScheduler::new(
                FakeBatchBackend {
                    eos_token: im_start,
                    mtp,
                    ..FakeBatchBackend::default()
                },
                2,
                2,
                DEFAULT_MAX_CONTEXT,
                vec![
                    i64::from(super::super::tokenizer::MOCK_EOS),
                    i64::from(im_start),
                ],
            );
            engine.submit(1, prompt.to_vec(), 20).unwrap();
            let mut outputs = std::collections::HashMap::new();
            run_to_idle(&mut engine, &mut outputs);
            assert_eq!(outputs[&1], (expected.clone(), Some(true)), "mtp {mtp}");
            assert_eq!(engine.backend().live_slots(), 0);
        }
    }

    #[test]
    fn mock_engine_stops_on_eos_caps_and_aborts() {
        let mut engine = MockEngine {
            reply: vec![10, 11, 256, 12],
            ..MockEngine::default()
        };
        let mut emitted = Vec::new();
        let outcome = engine
            .generate(&[1, 2], 10, &[256], &mut |batch| {
                emitted.extend_from_slice(batch);
                true
            })
            .unwrap();
        assert_eq!(outcome, GenerateOutcome::Finished { stop: true });
        assert_eq!(emitted, [10, 11, 256]);
        let outcome = engine.generate(&[1], 2, &[256], &mut |_| true).unwrap();
        assert_eq!(outcome, GenerateOutcome::Finished { stop: false });
        let outcome = engine.generate(&[1], 4, &[256], &mut |_| false).unwrap();
        assert_eq!(outcome, GenerateOutcome::Aborted);
        assert!(engine.generate(&[1], 99999, &[256], &mut |_| true).is_err());
        // Checked arithmetic (H1): a wrapping sum must not pass validate.
        assert_eq!(engine.validate(27, usize::MAX).unwrap_err().status, 400);
        // Injected mid-step failure emits its tokens, then errs.
        let mut engine = MockEngine {
            fail_after: Some(2),
            ..MockEngine::default()
        };
        let mut emitted = Vec::new();
        let error = engine
            .generate(&[1], 10, &[256], &mut |batch| {
                emitted.extend_from_slice(batch);
                true
            })
            .unwrap_err();
        assert_eq!(error.status, 500);
        assert_eq!(emitted.len(), 2);
    }

    /// Runs a scheduler to idle, collecting per-request tokens and the
    /// finish flag. The step cap turns a scheduler wedge into a failure
    /// instead of a hang.
    fn run_to_idle(
        engine: &mut MockBatchedEngine,
        outputs: &mut std::collections::HashMap<u64, (Vec<i32>, Option<bool>)>,
    ) {
        let mut events = Vec::new();
        for _ in 0..10_000 {
            if engine.is_idle() {
                return;
            }
            engine.step(&mut events).unwrap();
            for event in events.drain(..) {
                match event {
                    BatchEvent::Token { id, token } => outputs.entry(id).or_default().0.push(token),
                    BatchEvent::Finished { id, stop } => {
                        outputs.entry(id).or_default().1 = Some(stop)
                    }
                    BatchEvent::Failed { id, .. } => panic!("request {id} failed with its group"),
                }
            }
        }
        panic!("scheduler did not go idle");
    }

    fn mock_scheduler(max_batch: usize) -> MockBatchedEngine {
        // Prefill chunk 2 forces multi-chunk prefills on the test prompts.
        BatchedScheduler::new(
            FakeBatchBackend::default(),
            max_batch,
            2,
            DEFAULT_MAX_CONTEXT,
            vec![i64::from(super::super::tokenizer::MOCK_EOS)],
        )
    }

    /// Solo reference: one request alone on a max_batch=1 scheduler.
    fn solo_output(prompt: &[i64], max_tokens: usize) -> (Vec<i32>, Option<bool>) {
        let mut engine = mock_scheduler(1);
        engine.submit(1, prompt.to_vec(), max_tokens).unwrap();
        let mut outputs = std::collections::HashMap::new();
        run_to_idle(&mut engine, &mut outputs);
        assert_eq!(engine.backend().live_slots(), 0);
        outputs.remove(&1).expect("solo request produced output")
    }

    #[test]
    fn batched_scheduler_concurrent_outputs_match_solo_runs() {
        // Short prompts (two prefill chunks each) and length-6 replies,
        // so all three are decoding together well before any finishes.
        let prompts: Vec<Vec<i64>> = vec![vec![7, 10, 11], vec![11, 20, 21], vec![15, 30, 31]];
        let solo: Vec<_> = prompts
            .iter()
            .map(|prompt| solo_output(prompt, 64))
            .collect();
        // Sanity: the fake really makes distinct, EOS-terminated replies.
        assert!(solo.iter().all(|(_, stop)| *stop == Some(true)));
        assert_ne!(solo[0].0, solo[1].0);

        let mut engine = mock_scheduler(3);
        for (index, prompt) in prompts.iter().enumerate() {
            engine.submit(index as u64 + 1, prompt.clone(), 64).unwrap();
        }
        assert_eq!(engine.capacity(), 0);
        let mut outputs = std::collections::HashMap::new();
        run_to_idle(&mut engine, &mut outputs);
        for (index, expected) in solo.iter().enumerate() {
            assert_eq!(
                outputs.get(&(index as u64 + 1)),
                Some(expected),
                "request {} diverged under batching",
                index + 1
            );
        }
        // The decode steps really batched, and every slot came back.
        assert_eq!(engine.backend().max_decode_batch, 3);
        assert_eq!(engine.backend().admitted, 3);
        assert_eq!(engine.backend().released, 3);
        assert_eq!(engine.backend().live_slots(), 0);
        assert_eq!(engine.capacity(), 3);
    }

    #[test]
    fn batched_scheduler_join_and_leave_mid_stream() {
        let long = vec![7, 40, 41, 42, 43]; // fake reply length 6
        let short = vec![4, 50, 51]; // fake reply length 3
        let late = vec![6, 60, 61, 62, 63]; // fake reply length 5
        let mut engine = mock_scheduler(2);
        engine.submit(1, long.clone(), 64).unwrap();
        let mut outputs: std::collections::HashMap<u64, (Vec<i32>, Option<bool>)> =
            std::collections::HashMap::new();
        // Step the long request into decode before anyone joins.
        let mut events = Vec::new();
        while outputs.get(&1).map_or(0, |(tokens, _)| tokens.len()) < 2 {
            engine.step(&mut events).unwrap();
            for event in events.drain(..) {
                if let BatchEvent::Token { id, token } = event {
                    outputs.entry(id).or_default().0.push(token);
                }
            }
        }
        engine.submit(2, short.clone(), 64).unwrap();
        // Run until the short request finishes; the long one must still
        // be mid-stream (it leaves later).
        let mut short_finished = false;
        for _ in 0..10_000 {
            if short_finished {
                break;
            }
            engine.step(&mut events).unwrap();
            for event in events.drain(..) {
                match event {
                    BatchEvent::Token { id, token } => outputs.entry(id).or_default().0.push(token),
                    BatchEvent::Finished { id, stop } => {
                        outputs.entry(id).or_default().1 = Some(stop);
                        short_finished = id == 2;
                    }
                    BatchEvent::Failed { id, .. } => panic!("request {id} failed with its group"),
                }
            }
        }
        assert!(short_finished);
        assert_eq!(outputs[&1].1, None, "long request finished too early");
        assert_eq!(engine.capacity(), 1, "finished slot must free capacity");
        // A new request joins the still-decoding long request.
        engine.submit(3, late.clone(), 64).unwrap();
        run_to_idle(&mut engine, &mut outputs);
        assert_eq!(outputs[&1], solo_output(&long, 64));
        assert_eq!(outputs[&2], solo_output(&short, 64));
        assert_eq!(outputs[&3], solo_output(&late, 64));
        assert_eq!(engine.backend().live_slots(), 0);
    }

    #[test]
    fn batched_scheduler_cancel_releases_its_slots() {
        let keep = vec![6, 70, 71, 72];
        let drop_prompt = vec![7, 80, 81, 82, 83];
        let mut engine = mock_scheduler(2);
        engine.submit(1, keep.clone(), 64).unwrap();
        engine.submit(2, drop_prompt, 64).unwrap();
        // A few steps in, cancel request 2; request 1 must be unaffected.
        let mut outputs = std::collections::HashMap::new();
        let mut events = Vec::new();
        for _ in 0..3 {
            engine.step(&mut events).unwrap();
            for event in events.drain(..) {
                if let BatchEvent::Token { id, token } = event {
                    outputs
                        .entry(id)
                        .or_insert((Vec::new(), None))
                        .0
                        .push(token);
                }
            }
        }
        assert_eq!(engine.backend().live_slots(), 2);
        engine.cancel(2).unwrap();
        assert_eq!(engine.backend().live_slots(), 1);
        assert_eq!(engine.backend().released, 1);
        assert_eq!(engine.capacity(), 1);
        // Cancelling again (or an unknown id) is a no-op, not an error.
        engine.cancel(2).unwrap();
        engine.cancel(99).unwrap();
        assert_eq!(engine.backend().released, 1);
        run_to_idle(&mut engine, &mut outputs);
        assert_eq!(outputs[&1], solo_output(&keep, 64));
        assert!(!outputs.contains_key(&2) || outputs[&2].1.is_none());
        assert_eq!(engine.backend().live_slots(), 0);
        assert_eq!(engine.backend().released, 2);
    }

    #[test]
    fn batched_scheduler_error_leaves_engine_resettable() {
        let prompt_a = vec![6, 90, 91, 92];
        let prompt_b = vec![5, 95, 96, 97, 98];
        let mut engine = mock_scheduler(2);
        engine.backend_mut().fail_decode_on_call = Some(1);
        engine.submit(1, prompt_a.clone(), 64).unwrap();
        engine.submit(2, prompt_b.clone(), 64).unwrap();
        let mut events = Vec::new();
        let mut error = None;
        for _ in 0..100 {
            match engine.step(&mut events) {
                Ok(()) => events.clear(),
                Err(failed) => {
                    error = Some(failed);
                    break;
                }
            }
        }
        let error = error.expect("injected decode failure must surface");
        assert_eq!(error.status, 500);
        // No pending-step wedge: both slots release cleanly after the
        // error, capacity returns, and fresh work runs solo-identical.
        engine.cancel(1).unwrap();
        engine.cancel(2).unwrap();
        assert_eq!(engine.backend().live_slots(), 0);
        assert_eq!(engine.capacity(), 2);
        engine.backend_mut().fail_decode_on_call = None;
        engine.submit(3, prompt_a.clone(), 64).unwrap();
        let mut outputs = std::collections::HashMap::new();
        run_to_idle(&mut engine, &mut outputs);
        assert_eq!(outputs[&3], solo_output(&prompt_a, 64));
    }

    #[test]
    fn batched_scheduler_caps_length_and_validates_context() {
        let mut engine = mock_scheduler(1);
        // The cap wins over the fake's longer reply: length, not stop.
        engine.submit(1, vec![7, 1, 2], 2).unwrap();
        let mut outputs = std::collections::HashMap::new();
        run_to_idle(&mut engine, &mut outputs);
        assert_eq!(outputs[&1].0.len(), 2);
        assert_eq!(outputs[&1].1, Some(false));
        // Context validation mirrors the single-request engine.
        assert_eq!(engine.validate(4090, 10).unwrap_err().status, 400);
        assert_eq!(engine.validate(27, usize::MAX).unwrap_err().status, 400);
        // Submitting past capacity is an internal error, never a queue.
        engine.submit(2, vec![1], 4).unwrap();
        assert_eq!(engine.submit(3, vec![1], 4).unwrap_err().status, 500);
        engine.cancel(2).unwrap();
        assert!(engine.submit(4, vec![], 4).is_err());
        assert!(engine.submit(4, vec![1], 0).is_err());
    }

    fn mock_mtp_scheduler(max_batch: usize) -> MockBatchedEngine {
        BatchedScheduler::new(
            FakeBatchBackend {
                mtp: 4,
                ..FakeBatchBackend::default()
            },
            max_batch,
            2,
            DEFAULT_MAX_CONTEXT,
            vec![i64::from(super::super::tokenizer::MOCK_EOS)],
        )
    }

    /// Single-request MTP reference: one request alone (its rounds run
    /// with a batch of one), the batched scheduler's serial MTP loop.
    fn solo_output_mtp(prompt: &[i64], max_tokens: usize) -> (Vec<i32>, Option<bool>) {
        let mut engine = mock_mtp_scheduler(1);
        engine.submit(1, prompt.to_vec(), max_tokens).unwrap();
        let mut outputs = std::collections::HashMap::new();
        run_to_idle(&mut engine, &mut outputs);
        assert_eq!(engine.backend().live_slots(), 0);
        assert_eq!(engine.backend().max_mtp_batch, 1, "solo run must stay solo");
        outputs.remove(&1).expect("solo request produced output")
    }

    #[test]
    fn batched_mtp_concurrent_matches_solo_mtp_and_plain_greedy() {
        // Distinct prompts whose fake draft plans start at every
        // accepted count 0..=4 (seed = prompt sum, plan = seed % 5).
        let prompts: Vec<Vec<i64>> = vec![
            vec![7, 10, 11],
            vec![11, 20, 21],
            vec![15, 30, 31],
            vec![4, 50, 51],
            vec![9, 10, 10],
            vec![13, 7, 7],
        ];
        for count in 2..=6 {
            let solo_mtp: Vec<_> = prompts[..count]
                .iter()
                .map(|prompt| solo_output_mtp(prompt, 64))
                .collect();
            // Greedy MTP is lossless: the plain non-MTP solo stream is
            // the same token for token.
            for (prompt, expected) in prompts[..count].iter().zip(&solo_mtp) {
                assert_eq!(*expected, solo_output(prompt, 64), "count={count}");
            }
            let mut engine = mock_mtp_scheduler(count);
            for (index, prompt) in prompts[..count].iter().enumerate() {
                engine.submit(index as u64 + 1, prompt.clone(), 64).unwrap();
            }
            let mut outputs = std::collections::HashMap::new();
            run_to_idle(&mut engine, &mut outputs);
            for (index, expected) in solo_mtp.iter().enumerate() {
                assert_eq!(
                    outputs.get(&(index as u64 + 1)),
                    Some(expected),
                    "request {} of {count} diverged under batched MTP",
                    index + 1
                );
            }
            let backend = engine.backend();
            assert_eq!(backend.decode_calls, 0, "MTP mode never plain-decodes");
            assert_eq!(backend.live_slots(), 0);
            assert_eq!(backend.released, count);
            assert_eq!(engine.capacity(), count);
            // Every request absorbed one drafter call per prefill chunk.
            for slot in &backend.finished_slots {
                assert_eq!(slot.absorb_calls, slot.prompt.len().div_ceil(2));
                // Committed position advances exactly by accepted + 1
                // per round for this slot.
                let advanced: i64 = slot.accepts.iter().map(|count| *count as i64 + 1).sum();
                assert_eq!(slot.position, slot.prompt.len() as i64 - 1 + advanced);
            }
            if count == 6 {
                // Acceptance really varied across the run, including
                // different counts inside one batched round call.
                let seen: std::collections::HashSet<usize> =
                    backend.round_accepts.iter().flatten().copied().collect();
                assert_eq!(seen, (0..=4).collect(), "every accepted count occurs");
            }
        }
    }

    #[test]
    fn batched_mtp_join_leave_and_cancel() {
        // Slow emitter: reply length 6, draft plan starts at 0 accepted
        // (1, then 2, then 3 tokens per round), so it is still decoding
        // when the second request's prefill completes and their rounds
        // really do batch together.
        let slow = vec![7, 1, 2];
        let joiner = vec![11, 20, 21];
        let mut engine = mock_mtp_scheduler(2);
        engine.submit(1, slow.clone(), 64).unwrap();
        let mut outputs: std::collections::HashMap<u64, (Vec<i32>, Option<bool>)> =
            std::collections::HashMap::new();
        let mut events = Vec::new();
        while outputs.get(&1).map_or(0, |(tokens, _)| tokens.len()) < 2 {
            engine.step(&mut events).unwrap();
            for event in events.drain(..) {
                if let BatchEvent::Token { id, token } = event {
                    outputs.entry(id).or_default().0.push(token);
                }
            }
        }
        engine.submit(2, joiner.clone(), 64).unwrap();
        run_to_idle(&mut engine, &mut outputs);
        assert_eq!(outputs[&1], solo_output_mtp(&slow, 64));
        assert_eq!(outputs[&2], solo_output_mtp(&joiner, 64));
        assert_eq!(
            engine.backend().max_mtp_batch,
            2,
            "the joined requests' rounds must batch: {:?}",
            engine.backend().round_accepts
        );
        assert_eq!(engine.backend().live_slots(), 0);

        // Cancel mid-stream releases the slot; the survivor is
        // unaffected and a later request reuses the freed slots.
        let keep = vec![15, 30, 31];
        let mut engine = mock_mtp_scheduler(2);
        engine.submit(1, keep.clone(), 64).unwrap();
        engine.submit(2, vec![9, 10, 10], 64).unwrap();
        let mut outputs = std::collections::HashMap::new();
        let mut events = Vec::new();
        for _ in 0..3 {
            engine.step(&mut events).unwrap();
            for event in events.drain(..) {
                if let BatchEvent::Token { id, token } = event {
                    outputs
                        .entry(id)
                        .or_insert((Vec::new(), None))
                        .0
                        .push(token);
                }
            }
        }
        assert_eq!(engine.backend().live_slots(), 2);
        engine.cancel(2).unwrap();
        assert_eq!(engine.backend().live_slots(), 1);
        assert_eq!(engine.capacity(), 1);
        run_to_idle(&mut engine, &mut outputs);
        assert_eq!(outputs[&1], solo_output_mtp(&keep, 64));
        assert_eq!(engine.backend().live_slots(), 0);
        assert_eq!(engine.backend().admitted, engine.backend().released);
    }

    /// Puts a request straight into decode with `first` as its first
    /// reply token, so a test can script its MTP rounds.
    fn push_decoding(engine: &mut MockBatchedEngine, id: u64, prompt: Vec<i64>, first: i32) {
        let slot = engine.backend_mut().admit().unwrap();
        let mut request = SchedRequest::new(id, slot, prompt, 64, None);
        request.advance_prefill(request.prompt.len()).unwrap();
        request.complete_prefill(first, vec![0; 4], false).unwrap();
        engine.requests.push(request);
    }

    /// Two scripted requests, every expected number worked out by hand
    /// in the comments; returns the events and the totals.
    fn scripted_lookup_shadow(enabled: bool) -> (Vec<BatchEvent>, Option<LookupTotals>) {
        const EOS: i32 = super::super::tokenizer::MOCK_EOS;
        let mut engine = mock_mtp_scheduler(2).with_lookup_shadow(enabled);
        let mut events = Vec::new();
        let mut round = |engine: &mut MockBatchedEngine, id: u64, accepted, emitted: &[i32]| {
            let slot = engine.requests.iter().find(|r| r.id == id).unwrap().slot;
            let outcome = MtpRoundOutcome {
                emitted: emitted.to_vec(),
                accepted,
                next_drafts: vec![0; 4],
                replaced: Vec::new(),
            };
            engine
                .apply_mtp_outcomes(vec![(slot, outcome)], None, &mut events)
                .unwrap();
        };
        // Request 1. Sequence before round 1 (index 0..=14):
        //   1 2 3 4 5 6 7 8 9 10 20 1 2 3 | 4
        push_decoding(
            &mut engine,
            1,
            vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 20, 1, 2, 3],
            4,
        );
        // Request 2: 100..=119, 99, 100..=115 | 116 (index 0..=37).
        let prompt2 = (100..120).chain([99]).chain(100..116).collect();
        push_decoding(&mut engine, 2, prompt2, 116);
        // p=15, suffix 1 2 3 4 found at 0: L=4, draft 5 6 7 8 9 10 20 1.
        round(&mut engine, 1, 2, &[5, 6, 7]);
        // p=38, suffix 113..116 found at 13: L=17, draft 117 118 119 99 ...
        round(&mut engine, 2, 1, &[117, 118]);
        // p=18, suffix 4 5 6 7 found at 3: L=7, draft 8 9 10 20 1 2 3 4.
        round(&mut engine, 1, 0, &[8]);
        // p=19, suffix 5 6 7 8: L=8, draft 9 10 20 1 2 3 4 5.
        round(&mut engine, 1, 4, &[9, 10, 20, 1, 2]);
        // p=40, suffix 115..118: L=19, draft 119 99 100 ...
        round(&mut engine, 2, 0, &[119]);
        // p=24, suffix 10 20 1 2 found at 9: L=13 (index 0..=12 equals
        // 11..=23), draft 3 4 5 6 7 8 9 10.
        round(&mut engine, 1, 1, &[3, 77]);
        // Request 2 is cancelled with 3 and 1 truth tokens:
        //   p=38: truth 117 118 119, a4=a8=3; p=40: truth 119, a4=a8=1.
        engine.cancel(2).unwrap();
        // p=26, suffix 1 2 3 77: unmatched. The outcome reports 2 accepted
        // drafts, but the first is the end token: only it reaches the
        // reply, so the MTP round is credited 1.
        round(&mut engine, 1, 2, &[EOS, 88, 89]);
        // Request 1 ended as 5 6 7 | 8 | 9 10 20 1 2 | 3 77 | EOS from 15:
        //   p=15: truth 5 6 7 8 9 10 20 1, a4=4, a8=8
        //   p=18: truth 8 9 10 20 1 2 3 77, a4=4, a8=7
        //   p=19: truth 9 10 20 1 2 3 77 EOS, a4=4, a8=6
        //   p=24: truth 3 77 EOS (request end), a4=1, a8=1
        assert!(engine.is_idle());
        assert_eq!(engine.backend().live_slots(), 0);
        (events, engine.lookup_shadow)
    }

    #[test]
    fn lookup_shadow_totals_match_a_hand_scored_stream() {
        use super::super::lookup_shadow::LookupBucket;
        let bucket = |rounds, mtp, a4, a8| LookupBucket {
            rounds,
            mtp,
            a4,
            a8,
        };
        let (events, totals) = scripted_lookup_shadow(true);
        assert_eq!(
            totals,
            Some([
                bucket(1, 1, 0, 0),
                bucket(2, 2, 8, 15),
                bucket(2, 5, 5, 7),
                bucket(2, 1, 4, 4),
            ])
        );
        let (plain_events, off) = scripted_lookup_shadow(false);
        assert_eq!(off, None);
        assert_eq!(events, plain_events);
        assert_eq!(
            events.last(),
            Some(&BatchEvent::Finished { id: 1, stop: true })
        );
    }

    /// The shadow changes no token, no round and no launch: whole runs
    /// on the fake, serial and pipelined, with the flag on and off.
    #[test]
    fn lookup_shadow_leaves_replies_and_rounds_unchanged() {
        // A long prompt whose reply the fake derives from it, plus the
        // prompts whose draft plans cover every accepted count.
        let prompts: Vec<Vec<i64>> = vec![
            vec![7, 10, 11, 7, 10, 11, 7, 10, 11],
            vec![11, 20, 21],
            vec![15, 30, 31],
            vec![4, 50, 51],
            vec![9, 10, 10],
        ];
        for pipeline in [false, true] {
            let run = |enabled: bool| {
                let mut engine = mock_mtp_scheduler(3).with_lookup_shadow(enabled);
                engine.backend_mut().mtp_pipeline = pipeline;
                let mut outputs = std::collections::HashMap::new();
                for (index, prompt) in prompts.iter().enumerate() {
                    if engine.capacity() == 0 {
                        let mut events = Vec::new();
                        while engine.capacity() == 0 {
                            engine.step(&mut events).unwrap();
                        }
                        for event in events {
                            match event {
                                BatchEvent::Token { id, token } => outputs
                                    .entry(id)
                                    .or_insert((Vec::new(), None))
                                    .0
                                    .push(token),
                                BatchEvent::Finished { id, stop } => {
                                    outputs.entry(id).or_default().1 = Some(stop)
                                }
                                BatchEvent::Failed { id, .. } => panic!("request {id} failed"),
                            }
                        }
                    }
                    engine.submit(index as u64 + 1, prompt.clone(), 64).unwrap();
                }
                run_to_idle(&mut engine, &mut outputs);
                let backend = engine.backend();
                (
                    outputs,
                    backend.round_accepts.clone(),
                    backend.prefill_log.clone(),
                    engine.lookup_shadow,
                )
            };
            let (outputs, rounds, prefills, totals) = run(true);
            let (plain_outputs, plain_rounds, plain_prefills, off) = run(false);
            assert_eq!(outputs, plain_outputs, "pipeline={pipeline}");
            assert_eq!(rounds, plain_rounds, "pipeline={pipeline}");
            assert_eq!(prefills, plain_prefills, "pipeline={pipeline}");
            assert_eq!(off, None);
            // Every round of every request was counted once. Its credit is
            // the accepted count the backend reported, less the drafts a
            // reply's last round lost to its end token or `max_tokens`.
            let totals = totals.unwrap();
            let accepted: Vec<usize> = rounds.into_iter().flatten().collect();
            assert!(!accepted.is_empty());
            assert_eq!(
                totals.iter().map(|bucket| bucket.rounds).sum::<u64>(),
                accepted.len() as u64
            );
            let credited = totals.iter().map(|bucket| bucket.mtp).sum::<u64>();
            let reported = accepted.iter().sum::<usize>() as u64;
            assert!(
                credited <= reported && reported <= credited + 4 * prompts.len() as u64,
                "credited {credited}, reported {reported}"
            );
        }
    }

    #[test]
    fn batched_mtp_error_leaves_slots_releasable() {
        let prompt_a = vec![6, 90, 91, 92];
        let prompt_b = vec![5, 95, 96, 97, 98];
        let mut engine = mock_mtp_scheduler(2);
        engine.backend_mut().fail_mtp_on_call = Some(1);
        engine.submit(1, prompt_a.clone(), 64).unwrap();
        engine.submit(2, prompt_b.clone(), 64).unwrap();
        let mut events = Vec::new();
        let mut error = None;
        for _ in 0..100 {
            match engine.step(&mut events) {
                Ok(()) => events.clear(),
                Err(failed) => {
                    error = Some(failed);
                    break;
                }
            }
        }
        assert_eq!(error.expect("injected MTP failure").status, 500);
        engine.cancel(1).unwrap();
        engine.cancel(2).unwrap();
        assert_eq!(engine.backend().live_slots(), 0);
        assert_eq!(engine.capacity(), 2);
        engine.backend_mut().fail_mtp_on_call = None;
        engine.submit(3, prompt_a.clone(), 64).unwrap();
        let mut outputs = std::collections::HashMap::new();
        run_to_idle(&mut engine, &mut outputs);
        assert_eq!(outputs[&3], solo_output_mtp(&prompt_a, 64));
    }

    fn mock_mtp_pipeline_scheduler(max_batch: usize) -> MockBatchedEngine {
        BatchedScheduler::new(
            FakeBatchBackend {
                mtp: 4,
                mtp_pipeline: true,
                ..FakeBatchBackend::default()
            },
            max_batch,
            2,
            DEFAULT_MAX_CONTEXT,
            vec![i64::from(super::super::tokenizer::MOCK_EOS)],
        )
    }

    #[test]
    fn batched_mtp_pipeline_concurrent_matches_solo() {
        // Same prompts as the unpipelined concurrent test: draft
        // plans start at every accepted count 0..=4.
        let prompts: Vec<Vec<i64>> = vec![
            vec![7, 10, 11],
            vec![11, 20, 21],
            vec![15, 30, 31],
            vec![4, 50, 51],
            vec![9, 10, 10],
            vec![13, 7, 7],
        ];
        for count in 2..=6 {
            let solo: Vec<_> = prompts[..count]
                .iter()
                .map(|prompt| solo_output_mtp(prompt, 64))
                .collect();
            let mut engine = mock_mtp_pipeline_scheduler(count);
            for (index, prompt) in prompts[..count].iter().enumerate() {
                engine.submit(index as u64 + 1, prompt.clone(), 64).unwrap();
            }
            let mut outputs = std::collections::HashMap::new();
            run_to_idle(&mut engine, &mut outputs);
            for (index, expected) in solo.iter().enumerate() {
                assert_eq!(
                    outputs.get(&(index as u64 + 1)),
                    Some(expected),
                    "request {} of {count} diverged under pipelined MTP",
                    index + 1
                );
            }
            let backend = engine.backend();
            assert!(backend.pipeline_steps > 0, "rounds really pipelined");
            assert!(!backend.mtp_pipeline_pending());
            assert_eq!(backend.live_slots(), 0);
            assert_eq!(backend.released, count);
            for slot in &backend.finished_slots {
                let advanced: i64 = slot.accepts.iter().map(|count| *count as i64 + 1).sum();
                assert_eq!(slot.position, slot.prompt.len() as i64 - 1 + advanced);
            }
            if count == 6 {
                let seen: std::collections::HashSet<usize> =
                    backend.round_accepts.iter().flatten().copied().collect();
                assert_eq!(seen, (0..=4).collect(), "every accepted count occurs");
            }
        }
    }

    #[test]
    fn batched_mtp_pipeline_cancel_drains_staged_group() {
        // Multiples-of-5 prompt sums: first-round plans accept 0, so
        // both requests are still decoding when a group stages.
        let prompts = [vec![7, 10, 13], vec![11, 20, 24]];
        let mut engine = mock_mtp_pipeline_scheduler(3);
        engine.submit(1, prompts[0].clone(), 64).unwrap();
        engine.submit(2, prompts[1].clone(), 64).unwrap();
        // Step until a group is staged mid-pipeline, then cancel the
        // staged request: its slot cannot release until the staged
        // round finishes, and the survivor's tokens must arrive whole.
        let mut outputs = std::collections::HashMap::new();
        let mut events = Vec::new();
        let mut staged_seen = false;
        for _ in 0..200 {
            engine.step(&mut events).unwrap();
            for event in events.drain(..) {
                if let BatchEvent::Token { id, token } = event {
                    outputs
                        .entry(id)
                        .or_insert((Vec::new(), None))
                        .0
                        .push(token);
                }
            }
            if engine.backend().mtp_pipeline_pending() {
                staged_seen = true;
                break;
            }
        }
        assert!(staged_seen, "a group must be staged before the cancel");
        // Fake slots are assigned in submit order: id = slot + 1.
        let staged_slot = engine.backend().pipeline_pending.as_ref().expect("staged")[0].0;
        let cancelled = staged_slot as u64 + 1;
        let survivor = if cancelled == 1 { 2 } else { 1 };
        engine.cancel(cancelled).unwrap();
        assert!(
            !engine.backend().mtp_pipeline_pending(),
            "cancelling the staged request drains"
        );
        assert_eq!(engine.backend().live_slots(), 1);
        assert_eq!(engine.capacity(), 2);
        // A late joiner reuses the freed capacity and pipelines with
        // the survivor; both outputs stay solo-identical.
        let late = vec![9, 10, 10];
        engine.submit(3, late.clone(), 64).unwrap();
        run_to_idle(&mut engine, &mut outputs);
        assert_eq!(
            outputs[&survivor],
            solo_output_mtp(&prompts[(survivor - 1) as usize], 64)
        );
        assert_eq!(outputs[&3], solo_output_mtp(&late, 64));
        assert_eq!(engine.backend().live_slots(), 0);
        assert_eq!(engine.backend().admitted, engine.backend().released);
    }

    #[test]
    fn batched_mtp_pipeline_cancel_of_unstaged_request_skips_drain() {
        // Staged slots are never released; cancel drains first —
        // but a request outside the staged group has no pending
        // step, so cancelling it releases it directly and leaves
        // the staged group pending for the next decode turn.
        let prompts = [vec![7, 10, 13], vec![11, 20, 24]];
        let mut engine = mock_mtp_pipeline_scheduler(3);
        engine.submit(1, prompts[0].clone(), 64).unwrap();
        engine.submit(2, prompts[1].clone(), 64).unwrap();
        let mut outputs: std::collections::HashMap<u64, (Vec<i32>, Option<bool>)> =
            std::collections::HashMap::new();
        let mut events = Vec::new();
        let mut staged_slot = None;
        for _ in 0..200 {
            engine.step(&mut events).unwrap();
            for event in events.drain(..) {
                match event {
                    BatchEvent::Token { id, token } => outputs.entry(id).or_default().0.push(token),
                    BatchEvent::Finished { id, stop } => {
                        outputs.entry(id).or_default().1 = Some(stop)
                    }
                    BatchEvent::Failed { id, .. } => panic!("request {id} failed with its group"),
                }
            }
            if let Some(pending) = &engine.backend().pipeline_pending {
                staged_slot = Some(pending[0].0);
                break;
            }
        }
        let staged_slot = staged_slot.expect("a group must be staged before the cancel");
        // Fake slots are assigned in submit order: id = slot + 1.
        let staged_id = staged_slot as u64 + 1;
        let cancelled_id = if staged_id == 1 { 2 } else { 1 };
        let mtp_calls_before = engine.backend().mtp_calls;
        engine.cancel(cancelled_id).unwrap();
        assert!(
            engine.backend().mtp_pipeline_pending(),
            "cancelling an unstaged request must not drain the pipeline"
        );
        assert_eq!(
            engine.backend().mtp_calls,
            mtp_calls_before,
            "no drain round ran for the unstaged cancel"
        );
        assert_eq!(engine.backend().live_slots(), 1);
        run_to_idle(&mut engine, &mut outputs);
        assert_eq!(
            outputs[&staged_id],
            solo_output_mtp(&prompts[(staged_id - 1) as usize], 64),
            "the staged survivor's tokens arrive whole"
        );
        assert_eq!(engine.backend().live_slots(), 0);
        assert_eq!(engine.backend().admitted, engine.backend().released);
    }

    #[test]
    fn batched_mtp_pipeline_prefill_drains_before_admitting() {
        // With a group staged, the next prefill turn must drain it
        // first: after the step that starts the joiner's prefill,
        // nothing is pending, and every output stays solo-identical.
        let first = vec![7, 1, 2];
        let second = vec![11, 20, 21];
        let joiner = vec![15, 30, 31];
        let mut engine = mock_mtp_pipeline_scheduler(3);
        engine.submit(1, first.clone(), 64).unwrap();
        engine.submit(2, second.clone(), 64).unwrap();
        let mut outputs = std::collections::HashMap::new();
        let mut events = Vec::new();
        let mut staged_seen = false;
        for _ in 0..200 {
            engine.step(&mut events).unwrap();
            for event in events.drain(..) {
                if let BatchEvent::Token { id, token } = event {
                    outputs
                        .entry(id)
                        .or_insert((Vec::new(), None))
                        .0
                        .push(token);
                }
            }
            if engine.backend().mtp_pipeline_pending() {
                staged_seen = true;
                break;
            }
        }
        assert!(staged_seen);
        let prefill_calls_before = engine.backend().prefill_calls;
        engine.submit(3, joiner.clone(), 64).unwrap();
        // Steps may alternate; the first step that prefills the
        // joiner must leave the pipeline drained.
        let mut drained_at_prefill = false;
        for _ in 0..10 {
            engine.step(&mut events).unwrap();
            for event in events.drain(..) {
                match event {
                    BatchEvent::Token { id, token } => outputs
                        .entry(id)
                        .or_insert((Vec::new(), None))
                        .0
                        .push(token),
                    BatchEvent::Finished { id, stop } => {
                        outputs.entry(id).or_default().1 = Some(stop)
                    }
                    BatchEvent::Failed { id, .. } => panic!("request {id} failed with its group"),
                }
            }
            if engine.backend().prefill_calls > prefill_calls_before {
                drained_at_prefill = !engine.backend().mtp_pipeline_pending();
                break;
            }
        }
        assert!(drained_at_prefill, "prefill ran only after a drain");
        run_to_idle(&mut engine, &mut outputs);
        assert_eq!(outputs[&1], solo_output_mtp(&first, 64));
        assert_eq!(outputs[&2], solo_output_mtp(&second, 64));
        assert_eq!(outputs[&3], solo_output_mtp(&joiner, 64));
        assert_eq!(engine.backend().live_slots(), 0);
    }

    #[test]
    fn batched_mtp_pipeline_both_groups_advance_during_prefill() {
        // Review finding (OOO): while a request prefills, the
        // scheduler alternates prefill/decode turns and every prefill
        // turn drains the staged group, so each decode turn started
        // with nothing pending and the fill always staged group 0 —
        // group 1 starved until prefill ended. Two decoding requests
        // (fake slots 0 and 1 = groups 0 and 1), then an 80-token
        // prompt joins (40 chunks at chunk size 2): both decoders
        // must keep emitting while the joiner is still prefilling.
        // Prompt sums are multiples of 5, so the fake's first-round
        // draft plan accepts 0 drafts and each request survives
        // several rounds (the fake EOS ends replies after 6 tokens).
        let first = vec![7, 10, 13];
        let second = vec![11, 20, 24];
        let mut engine = mock_mtp_pipeline_scheduler(3);
        engine.submit(1, first, 64).unwrap();
        engine.submit(2, second, 64).unwrap();
        let mut outputs: std::collections::HashMap<u64, (Vec<i32>, Option<bool>)> =
            std::collections::HashMap::new();
        let mut events = Vec::new();
        let collect =
            |events: &mut Vec<BatchEvent>,
             outputs: &mut std::collections::HashMap<u64, (Vec<i32>, Option<bool>)>| {
                for event in events.drain(..) {
                    match event {
                        BatchEvent::Token { id, token } => {
                            outputs.entry(id).or_default().0.push(token)
                        }
                        BatchEvent::Finished { id, stop } => {
                            outputs.entry(id).or_default().1 = Some(stop)
                        }
                        BatchEvent::Failed { id, .. } => {
                            panic!("request {id} failed with its group")
                        }
                    }
                }
            };
        // Step until both requests are decoding, then snapshot.
        for _ in 0..200 {
            if engine.requests.len() == 2 && engine.requests.iter().all(|r| r.is_decoding()) {
                break;
            }
            engine.step(&mut events).unwrap();
            collect(&mut events, &mut outputs);
        }
        assert_eq!(engine.requests.len(), 2, "both requests still live");
        assert!(
            engine.requests.iter().all(|r| r.is_decoding()),
            "both requests must reach decoding"
        );
        let before = (
            outputs.get(&1).map_or(0, |(tokens, _)| tokens.len()),
            outputs.get(&2).map_or(0, |(tokens, _)| tokens.len()),
        );
        // The joiner: 80 prompt tokens, 40 prefill chunks.
        engine.submit(3, vec![9; 80], 64).unwrap();
        // Four scheduler steps interleave two prefill chunks with
        // two decode turns, so the joiner is still prefilling
        // throughout this window.
        for _ in 0..4 {
            engine.step(&mut events).unwrap();
            collect(&mut events, &mut outputs);
        }
        assert!(
            engine.requests.iter().any(|r| !r.is_decoding()),
            "the joiner must still be prefilling at the measurement point"
        );
        let after = (
            outputs.get(&1).map_or(0, |(tokens, _)| tokens.len()),
            outputs.get(&2).map_or(0, |(tokens, _)| tokens.len()),
        );
        assert!(
            after.0 >= before.0 + 2 && after.1 >= before.1 + 2,
            "both pipeline groups must advance during a multi-chunk prefill: \
             group 0 request {before0} -> {after0} tokens, group 1 request \
             {before1} -> {after1} tokens",
            before0 = before.0,
            after0 = after.0,
            before1 = before.1,
            after1 = after.1,
        );
        run_to_idle(&mut engine, &mut outputs);
        assert_eq!(engine.backend().live_slots(), 0);
        assert_eq!(engine.backend().admitted, engine.backend().released);
    }

    #[test]
    fn batched_mtp_pipeline_error_leaves_slots_releasable() {
        let prompt_a = vec![6, 90, 91, 92];
        let prompt_b = vec![5, 95, 96, 97, 98];
        let mut engine = mock_mtp_pipeline_scheduler(2);
        engine.backend_mut().fail_mtp_on_call = Some(1);
        engine.submit(1, prompt_a.clone(), 64).unwrap();
        engine.submit(2, prompt_b.clone(), 64).unwrap();
        let mut events = Vec::new();
        let mut error = None;
        for _ in 0..100 {
            match engine.step(&mut events) {
                Ok(()) => events.clear(),
                Err(failed) => {
                    error = Some(failed);
                    break;
                }
            }
        }
        assert_eq!(error.expect("injected pipelined MTP failure").status, 500);
        assert!(!engine.backend().mtp_pipeline_pending());
        engine.cancel(1).unwrap();
        engine.cancel(2).unwrap();
        assert_eq!(engine.backend().live_slots(), 0);
        assert_eq!(engine.capacity(), 2);
        engine.backend_mut().fail_mtp_on_call = None;
        engine.submit(3, prompt_a.clone(), 64).unwrap();
        let mut outputs = std::collections::HashMap::new();
        run_to_idle(&mut engine, &mut outputs);
        assert_eq!(outputs[&3], solo_output_mtp(&prompt_a, 64));
    }

    #[test]
    fn batched_mtp_caps_length_and_reserves_draft_positions() {
        // A cap inside a round's emitted tokens truncates exactly.
        let mut engine = mock_mtp_scheduler(2);
        engine.submit(1, vec![7, 1, 2], 3).unwrap();
        engine.submit(2, vec![11, 3, 4], 1).unwrap();
        let mut outputs = std::collections::HashMap::new();
        run_to_idle(&mut engine, &mut outputs);
        assert_eq!(outputs[&1].0, solo_output_mtp(&[7, 1, 2], 3).0);
        assert_eq!(outputs[&1].0.len(), 3);
        assert_eq!(outputs[&1].1, Some(false), "cap is length, not stop");
        assert_eq!(outputs[&2].0.len(), 1, "cap 1 ends at the prefill token");
        // Validation reserves the draft positions the verify touches.
        let tight = BatchedScheduler::new(
            FakeBatchBackend {
                mtp: 4,
                ..FakeBatchBackend::default()
            },
            2,
            2,
            32,
            vec![i64::from(super::super::tokenizer::MOCK_EOS)],
        );
        // K = 4 reserves K - 1 = 3 for multi-token replies and 0 for 1-token replies.
        assert!(tight.validate(20, 9).is_ok(), "20 + 9 + 3 reserved fits 32");
        assert_eq!(tight.validate(20, 10).unwrap_err().status, 400);
        assert_eq!(tight.validate(27, usize::MAX).unwrap_err().status, 400);
        // A 1-token reply skips drafts (reserve = 0), so 31 + 1 fits 32 and 32 + 1 refuses with limit 32.
        assert!(tight.validate(31, 1).is_ok());
        let refused = tight.validate(32, 1).unwrap_err();
        assert!(
            refused.message.starts_with(
                "This model's maximum context length is 32 tokens. However, your messages resulted in 32 tokens."
            ),
            "{}",
            refused.message
        );
    }

    fn batched_prefill_scheduler(max_batch: usize, chunk: usize, mtp: usize) -> MockBatchedEngine {
        BatchedScheduler::new(
            FakeBatchBackend {
                mtp,
                ..FakeBatchBackend::default()
            },
            max_batch,
            chunk,
            DEFAULT_MAX_CONTEXT,
            vec![i64::from(super::super::tokenizer::MOCK_EOS)],
        )
        .with_batched_prefill(true)
    }

    #[test]
    fn batched_prefill_mixed_lengths_match_solo_with_and_without_mtp() {
        let prompts = [
            (0..7).map(|index| index + 1).collect::<Vec<_>>(),
            (0..3).map(|index| 11 + index * 2).collect::<Vec<_>>(),
            (0..12).map(|index| 21 + index * 3).collect::<Vec<_>>(),
        ];
        for mtp in [0, 4] {
            let mut engine = batched_prefill_scheduler(3, 5, mtp);
            for (index, prompt) in prompts.iter().enumerate() {
                engine.submit(index as u64 + 1, prompt.clone(), 64).unwrap();
            }
            let mut outputs = std::collections::HashMap::new();
            run_to_idle(&mut engine, &mut outputs);
            for (index, prompt) in prompts.iter().enumerate() {
                let expected = if mtp == 0 {
                    solo_output(prompt, 64)
                } else {
                    solo_output_mtp(prompt, 64)
                };
                assert_eq!(outputs[&(index as u64 + 1)], expected, "mtp={mtp}");
            }
            let backend = engine.backend();
            assert_eq!(backend.max_prefill_batch, 3);
            assert_eq!(backend.prefill_batch_rows[0], [5, 3, 5]);
            assert!(
                backend
                    .prefill_batch_rows
                    .iter()
                    .flatten()
                    .all(|rows| *rows <= 5)
            );
            assert!(
                backend
                    .prefill_batch_rows
                    .iter()
                    .all(|batch| batch.iter().sum::<usize>() <= MAX_STEP_TOKENS)
            );
            assert_eq!(backend.live_slots(), 0);
            if mtp > 0 {
                for slot in &backend.finished_slots {
                    assert_eq!(slot.absorb_calls, slot.prompt.len().div_ceil(5));
                }
            }
        }
        let mut serial = mock_scheduler(3);
        for (index, prompt) in prompts.iter().enumerate() {
            serial.submit(index as u64 + 1, prompt.clone(), 64).unwrap();
        }
        run_to_idle(&mut serial, &mut std::collections::HashMap::new());
        assert_eq!(serial.backend().max_prefill_batch, 0);
        assert!(serial.backend().prefill_batch_rows.is_empty());
    }

    #[test]
    fn batched_prefill_packs_exactly_80_rows_and_keeps_one_long_request() {
        let mut engine = batched_prefill_scheduler(3, 80, 0);
        for (id, length) in [(1, 50), (2, 50), (3, 90)] {
            engine.submit(id, vec![id as i64; length], 1).unwrap();
        }
        let mut outputs = std::collections::HashMap::new();
        run_to_idle(&mut engine, &mut outputs);
        assert_eq!(
            engine.backend().prefill_batch_rows,
            [vec![50, 30], vec![20, 60], vec![30]]
        );
        assert_eq!(engine.backend().max_prefill_batch, 2);
        for (id, length) in [(1, 50), (2, 50), (3, 90)] {
            assert_eq!(outputs[&id], solo_output(&vec![id as i64; length], 1));
        }

        let mut single = batched_prefill_scheduler(2, 80, 4);
        single.submit(9, vec![7; 90], 1).unwrap();
        let mut single_output = std::collections::HashMap::new();
        run_to_idle(&mut single, &mut single_output);
        assert_eq!(single.backend().prefill_batch_rows, [vec![80], vec![10]]);
        assert_eq!(single_output[&9], solo_output(&vec![7; 90], 1));
    }

    #[test]
    fn batched_prefill_joins_waiting_requests_while_others_decode() {
        let long = vec![7, 40, 41, 42, 43];
        let short = vec![4, 50, 51];
        let late = vec![6, 60, 61, 62, 63];
        let mut engine = batched_prefill_scheduler(3, 2, 4);
        engine.submit(1, long.clone(), 64).unwrap();
        let mut outputs: std::collections::HashMap<u64, (Vec<i32>, Option<bool>)> =
            std::collections::HashMap::new();
        let mut events = Vec::new();
        while outputs.get(&1).map_or(0, |(tokens, _)| tokens.len()) < 2 {
            engine.step(&mut events).unwrap();
            for event in events.drain(..) {
                if let BatchEvent::Token { id, token } = event {
                    outputs
                        .entry(id)
                        .or_insert((Vec::new(), None))
                        .0
                        .push(token);
                }
            }
        }
        engine.submit(2, short.clone(), 64).unwrap();
        engine.submit(3, late.clone(), 64).unwrap();
        run_to_idle(&mut engine, &mut outputs);
        assert_eq!(outputs[&1], solo_output_mtp(&long, 64));
        assert_eq!(outputs[&2], solo_output_mtp(&short, 64));
        assert_eq!(outputs[&3], solo_output_mtp(&late, 64));
        assert_eq!(engine.backend().max_prefill_batch, 2);
        assert!(
            engine
                .backend()
                .prefill_batch_rows
                .iter()
                .any(|batch| batch == &[2, 2]),
            "the two waiting requests join in one prefill step"
        );
        assert!(engine.backend().max_mtp_batch >= 2);
    }

    #[test]
    fn batched_prefill_cancel_mid_prefill_releases_only_that_request() {
        let long = vec![7; 12];
        let keep = vec![4, 50, 51];
        let mut engine = batched_prefill_scheduler(2, 5, 0);
        engine.submit(1, long, 64).unwrap();
        engine.submit(2, keep.clone(), 64).unwrap();
        let mut events = Vec::new();
        engine.step(&mut events).unwrap();
        let mut outputs: std::collections::HashMap<u64, (Vec<i32>, Option<bool>)> =
            std::collections::HashMap::new();
        for event in events.drain(..) {
            if let BatchEvent::Token { id, token } = event {
                outputs
                    .entry(id)
                    .or_insert((Vec::new(), None))
                    .0
                    .push(token);
            }
        }
        assert_eq!(engine.backend().prefill_batch_rows, [vec![5, 3]]);
        assert_eq!(engine.backend().live_slots(), 2);
        engine.cancel(1).unwrap();
        assert_eq!(engine.backend().live_slots(), 1);
        run_to_idle(&mut engine, &mut outputs);
        assert_eq!(outputs[&2], solo_output(&keep, 64));
        assert!(!outputs.contains_key(&1));
        assert_eq!(engine.backend().admitted, engine.backend().released);
    }

    #[test]
    fn batched_prefill_error_leaves_every_slot_releasable() {
        let prompt_a = vec![6, 90, 91, 92, 93, 94];
        let prompt_b = vec![5, 95, 96, 97];
        let mut engine = batched_prefill_scheduler(2, 5, 4);
        engine.backend_mut().fail_prefill_on_call = Some(2);
        engine.submit(1, prompt_a.clone(), 64).unwrap();
        engine.submit(2, prompt_b.clone(), 64).unwrap();
        let error = engine.step(&mut Vec::new()).unwrap_err();
        assert_eq!(error.status, 500);
        engine.cancel(1).unwrap();
        engine.cancel(2).unwrap();
        assert_eq!(engine.backend().live_slots(), 0);
        engine.backend_mut().fail_prefill_on_call = None;
        engine.submit(3, prompt_a.clone(), 64).unwrap();
        let mut outputs = std::collections::HashMap::new();
        run_to_idle(&mut engine, &mut outputs);
        assert_eq!(outputs[&3], solo_output_mtp(&prompt_a, 64));
    }

    /// The fake itself is the mutation oracle: a round presenting one
    /// slot with another slot's drafts (or current token) must fail,
    /// and a correct round must land on each slot's own planned
    /// accepted count and committed position.
    #[test]
    fn fake_mtp_backend_rejects_other_slots_drafts_and_tokens() {
        let mut backend = FakeBatchBackend {
            mtp: 4,
            ..FakeBatchBackend::default()
        };
        let a = backend.admit().unwrap();
        let b = backend.admit().unwrap();
        let prompt_a = vec![7, 10, 11]; // seed 28: first-round plan 3
        let prompt_b = vec![11, 20, 21]; // seed 52: first-round plan 2
        let (token_a, drafts_a) = backend.prefill_chunk_mtp(a, &prompt_a, None, true).unwrap();
        let (token_b, drafts_b) = backend.prefill_chunk_mtp(b, &prompt_b, None, true).unwrap();
        assert_ne!(drafts_a, drafts_b);
        let eos = backend.eos_token;
        // Swapped drafts and swapped currents are both rejected, and a
        // rejected round mutates neither slot.
        assert!(
            backend
                .mtp_round(
                    &[
                        (a, i64::from(token_a), drafts_b.clone()),
                        (b, i64::from(token_b), drafts_a.clone()),
                    ],
                    &[],
                )
                .is_err(),
            "request a carrying request b's drafts must fail"
        );
        assert!(
            backend
                .mtp_round(
                    &[
                        (a, i64::from(token_b), drafts_a.clone()),
                        (b, i64::from(token_a), drafts_b.clone()),
                    ],
                    &[],
                )
                .is_err(),
            "request a carrying request b's current token must fail"
        );
        assert!(backend.slots[&a].accepts.is_empty());
        assert_eq!(backend.slots[&a].position, 2);
        // The correct round accepts each slot's own planned count,
        // different counts in the same call, and commits each slot's
        // own position.
        let outcomes = backend
            .mtp_round(
                &[
                    (a, i64::from(token_a), drafts_a),
                    (b, i64::from(token_b), drafts_b),
                ],
                &[],
            )
            .unwrap();
        assert_eq!(outcomes[0].accepted, 3);
        assert_eq!(outcomes[1].accepted, 2);
        let stream_a: Vec<i32> = (1..=4)
            .map(|generation| FakeBatchBackend::token(eos, &prompt_a, generation))
            .collect();
        assert_eq!(
            outcomes[0].emitted, stream_a,
            "emitted is the greedy stream"
        );
        assert_eq!(backend.slots[&a].position, 2 + 4);
        assert_eq!(backend.slots[&b].position, 2 + 3);
        assert_eq!(backend.slots[&a].accepts, [3]);
        assert_eq!(backend.slots[&b].accepts, [2]);
        backend.release(a).unwrap();
        backend.release(b).unwrap();
        assert_eq!(backend.live_slots(), 0);
    }

    // ---- Start groups (Unit FFFF, docs/tensorfold-port.md) ----

    #[derive(Clone, Copy, Debug)]
    struct Mode {
        chunk: usize,
        mtp: usize,
        pipeline: bool,
        batched_prefill: bool,
    }

    const SERIAL: Mode = Mode {
        chunk: 2,
        mtp: 0,
        pipeline: false,
        batched_prefill: false,
    };

    fn mode_scheduler(max_batch: usize, mode: Mode) -> MockBatchedEngine {
        BatchedScheduler::new(
            FakeBatchBackend {
                mtp: mode.mtp,
                mtp_pipeline: mode.pipeline,
                ..FakeBatchBackend::default()
            },
            max_batch,
            mode.chunk,
            DEFAULT_MAX_CONTEXT,
            vec![i64::from(super::super::tokenizer::MOCK_EOS)],
        )
        .with_batched_prefill(mode.batched_prefill)
    }

    /// One request alone in `mode`: its output and its prefill chunk rows.
    fn mode_solo(
        prompt: &[i64],
        max_tokens: usize,
        mode: Mode,
    ) -> ((Vec<i32>, Option<bool>), Vec<usize>) {
        let mut engine = mode_scheduler(1, mode);
        engine.submit(1, prompt.to_vec(), max_tokens).unwrap();
        let mut outputs = std::collections::HashMap::new();
        run_to_idle(&mut engine, &mut outputs);
        let rows = engine
            .backend()
            .prefill_log
            .iter()
            .map(|log| log.1)
            .collect();
        (outputs.remove(&1).expect("solo output"), rows)
    }

    /// `count` prompts whose longest common prefix is exactly `prefix`
    /// tokens, with tails of one to four tokens.
    fn branch_prompts(prefix: usize, count: usize) -> Vec<Vec<i64>> {
        (0..count as i64)
            .map(|branch| {
                let mut prompt: Vec<i64> = (0..prefix as i64).map(|at| 7 + at * 4).collect();
                prompt.extend((0..=branch % 4).map(|at| 1000 + branch * 10 + at));
                prompt
            })
            .collect()
    }

    /// Members with ids 1.. in prompt order.
    fn group_of(prompts: &[Vec<i64>], max_tokens: &[usize]) -> Vec<GroupMember> {
        prompts
            .iter()
            .zip(max_tokens)
            .zip(1u64..)
            .map(|((prompt, max_tokens), id)| GroupMember {
                id,
                prompt_ids: prompt.clone(),
                max_tokens: *max_tokens,
                sampling: Sampling::GREEDY,
                thinking: false,
            })
            .collect()
    }

    fn step_events(engine: &mut MockBatchedEngine) -> Vec<BatchEvent> {
        let mut events = Vec::new();
        engine.step(&mut events).unwrap();
        events
    }

    fn token_ids(events: &[BatchEvent]) -> Vec<u64> {
        let mut ids: Vec<u64> = events
            .iter()
            .filter_map(|event| match event {
                BatchEvent::Token { id, .. } => Some(*id),
                _ => None,
            })
            .collect();
        ids.sort_unstable();
        ids.dedup();
        ids
    }

    fn failed_ids(events: &[BatchEvent]) -> Vec<u64> {
        let mut ids: Vec<u64> = events
            .iter()
            .filter_map(|event| match event {
                BatchEvent::Failed { id, .. } => Some(*id),
                _ => None,
            })
            .collect();
        ids.sort_unstable();
        ids
    }

    /// The chunks that cover the first `cut` rows.
    fn leading_chunks(rows: impl Iterator<Item = usize>, cut: usize) -> Vec<usize> {
        let mut total = 0;
        rows.take_while(|rows| {
            total += rows;
            total <= cut
        })
        .collect()
    }

    /// Every member's tokens and finish equal the same request alone,
    /// for 2, 3 and 12 members, with and without MTP, pipelined MTP and
    /// batched prefill, tails and caps of different lengths. The prefix
    /// is prefilled once, on the solo chunk grid, and every slot returns.
    #[test]
    fn start_group_members_match_solo_and_prefill_the_prefix_once() {
        let mut modes = Vec::new();
        for (mtp, pipeline) in [(0, false), (4, false), (4, true)] {
            for batched_prefill in [false, true] {
                modes.push(Mode {
                    chunk: 4,
                    mtp,
                    pipeline,
                    batched_prefill,
                });
            }
        }
        // 23 common tokens on a grid of 4: the cut is 20.
        let cut = 20;
        for count in [2, 3, 12] {
            for mode in &modes {
                let prompts = branch_prompts(23, count);
                let caps: Vec<usize> = (0..count).map(|branch| [64, 1, 3][branch % 3]).collect();
                let mut engine = mode_scheduler(count, *mode);
                engine
                    .submit_group(group_of(&prompts, &caps), &[23])
                    .unwrap();
                assert_eq!(engine.capacity(), 0, "unforked members hold capacity");
                let mut outputs = std::collections::HashMap::new();
                run_to_idle(&mut engine, &mut outputs);
                let (owner_solo, owner_solo_rows) = mode_solo(&prompts[0], caps[0], *mode);
                assert_eq!(outputs[&1], owner_solo, "{count} {mode:?}");
                for (index, prompt) in prompts.iter().enumerate().skip(1) {
                    let (solo, _) = mode_solo(prompt, caps[index], *mode);
                    assert_eq!(outputs[&(index as u64 + 1)], solo, "{count} {mode:?}");
                }
                let backend = engine.backend();
                assert_eq!(backend.admitted, 1, "{count} {mode:?}");
                assert_eq!(backend.forks.len(), count - 1);
                let owner = backend.forks[0].0;
                assert!(
                    backend
                        .forks
                        .iter()
                        .all(|fork| *fork == (owner, fork.1, cut))
                );
                let rows: usize = backend.prefill_log.iter().map(|log| log.1).sum();
                let tails: usize = prompts.iter().map(|prompt| prompt.len() - cut).sum();
                assert_eq!(rows, cut + tails, "{count} {mode:?}");
                let owner_rows = backend
                    .prefill_log
                    .iter()
                    .filter(|log| log.0 == owner)
                    .map(|log| log.1);
                assert_eq!(
                    leading_chunks(owner_rows, cut),
                    leading_chunks(owner_solo_rows.into_iter(), cut),
                    "{count} {mode:?}"
                );
                assert_eq!(backend.live_slots(), 0);
                assert_eq!(backend.released, count);
                assert_eq!(engine.capacity(), count);
            }
        }
    }

    /// All members get their first token in one scheduler step and all
    /// take their first decode step in the next, with and without a
    /// shared prefix; a request that was already decoding keeps
    /// emitting while the group prefills.
    #[test]
    fn start_group_enters_decode_in_one_round_while_others_keep_decoding() {
        for (mtp, hints, batched_prefill) in [
            (0, vec![6], false),
            (4, vec![6], false),
            (0, vec![], false),
            (0, vec![6], true),
            (4, vec![6], true),
            (0, vec![], true),
        ] {
            let mode = Mode {
                mtp,
                batched_prefill,
                ..SERIAL
            };
            let mut engine = mode_scheduler(4, mode);
            let other = vec![7, 90, 91];
            engine.submit(99, other.clone(), 64).unwrap();
            let mut outputs: std::collections::HashMap<u64, (Vec<i32>, Option<bool>)> =
                std::collections::HashMap::new();
            let mut record = |events: &[BatchEvent]| {
                for event in events {
                    match *event {
                        BatchEvent::Token { id, token } => {
                            outputs.entry(id).or_default().0.push(token)
                        }
                        BatchEvent::Finished { id, stop } => {
                            outputs.entry(id).or_default().1 = Some(stop)
                        }
                        BatchEvent::Failed { id, .. } => panic!("request {id} failed"),
                    }
                }
            };
            let mut events = step_events(&mut engine);
            while token_ids(&events).is_empty() {
                record(&events);
                events = step_events(&mut engine);
            }
            record(&events);

            let prompts = branch_prompts(6, 3);
            engine
                .submit_group(group_of(&prompts, &[64; 3]), &hints)
                .unwrap();
            let mut other_tokens = 0;
            loop {
                let events = step_events(&mut engine);
                record(&events);
                let ids = token_ids(&events);
                other_tokens += usize::from(ids.contains(&99));
                if ids.iter().any(|id| *id != 99) {
                    assert_eq!(
                        ids.iter().filter(|id| **id != 99).count(),
                        3,
                        "mtp={mtp} hints={hints:?}: members released apart: {events:?}"
                    );
                    break;
                }
            }
            assert!(other_tokens >= 2, "the decoding request starved");
            let next = token_ids(&step_events_recorded(&mut engine, &mut record));
            assert!(
                [1, 2, 3].iter().all(|id| next.contains(id)),
                "mtp={mtp} hints={hints:?}: first decode round was {next:?}"
            );
            assert_eq!(
                engine.backend().forks.len(),
                if hints.is_empty() { 0 } else { 2 }
            );
            while !engine.is_idle() {
                step_events_recorded(&mut engine, &mut record);
            }
            assert_eq!(outputs[&99], mode_solo(&other, 64, mode).0);
            for (index, prompt) in prompts.iter().enumerate() {
                assert_eq!(outputs[&(index as u64 + 1)], mode_solo(prompt, 64, mode).0);
            }
            assert_eq!(engine.backend().live_slots(), 0);
            assert!(
                engine.groups.is_empty(),
                "a start group outlived its barrier"
            );
        }
    }

    /// Serial prefill takes requests in list order: the forks stand
    /// directly behind their owner, so the group's tails prefill before
    /// a request admitted after the group.
    #[test]
    fn start_group_tails_prefill_ahead_of_a_later_request() {
        let mut engine = mode_scheduler(4, SERIAL);
        let prompts = branch_prompts(9, 3);
        engine
            .submit_group(group_of(&prompts, &[64; 3]), &[9])
            .unwrap();
        // Slot 1; the owner holds slot 0 and the forks get 2 and 3.
        engine.submit(99, vec![7, 90, 91], 64).unwrap();
        let mut outputs = std::collections::HashMap::new();
        run_to_idle(&mut engine, &mut outputs);
        let log = &engine.backend().prefill_log;
        let later = log.iter().position(|chunk| chunk.0 == 1).unwrap();
        let last_tail = log.iter().rposition(|chunk| chunk.0 != 1).unwrap();
        assert!(last_tail < later, "{log:?}");
        for (index, prompt) in prompts.iter().enumerate() {
            assert_eq!(
                outputs[&(index as u64 + 1)],
                mode_solo(prompt, 64, SERIAL).0
            );
        }
    }

    fn step_events_recorded(
        engine: &mut MockBatchedEngine,
        record: &mut impl FnMut(&[BatchEvent]),
    ) -> Vec<BatchEvent> {
        let events = step_events(engine);
        record(&events);
        events
    }

    /// Runs a group to idle and returns the prefix length its members
    /// were forked at (0 when every member prefilled its whole prompt).
    fn observed_cut(prompts: &[Vec<i64>], hints: &[usize], chunk: usize) -> usize {
        let mode = Mode {
            chunk,
            mtp: 4,
            ..SERIAL
        };
        let mut engine = mode_scheduler(prompts.len(), mode);
        engine
            .submit_group(group_of(prompts, &vec![64; prompts.len()]), hints)
            .unwrap();
        let mut outputs = std::collections::HashMap::new();
        run_to_idle(&mut engine, &mut outputs);
        for (index, prompt) in prompts.iter().enumerate() {
            assert_eq!(outputs[&(index as u64 + 1)], mode_solo(prompt, 64, mode).0);
        }
        let backend = engine.backend();
        assert_eq!(backend.live_slots(), 0);
        match backend.forks.first() {
            Some(fork) => {
                assert_eq!(backend.forks.len(), prompts.len() - 1);
                fork.2
            }
            None => {
                assert_eq!(backend.admitted, prompts.len());
                0
            }
        }
    }

    #[test]
    fn start_group_cut_follows_the_common_prefix_the_hints_and_the_chunk_grid() {
        let ten = branch_prompts(10, 3);
        // The token after the cut must be common: 10 common tokens cut at 9, on the grid 8.
        assert_eq!(observed_cut(&ten, &[10], 4), 8);
        assert_eq!(observed_cut(&ten, &[10], 3), 9);
        // A hint past the common prefix is clamped to it.
        assert_eq!(observed_cut(&ten, &[14], 4), 8);
        // A shallower hint caps the cut; the deepest hint wins.
        assert_eq!(observed_cut(&ten, &[6], 4), 4);
        assert_eq!(observed_cut(&ten, &[3, 6], 2), 6);
        assert_eq!(observed_cut(&ten, &[3, 6, 14], 2), 8);
        assert_eq!(observed_cut(&ten, &[], 4), 0);
        // The common prefix is every member's: the third leaves at token 4.
        let mut early = ten.clone();
        early[2][4] = 5000;
        assert_eq!(observed_cut(&early, &[10], 2), 2);
        // A common prefix that is an exact chunk multiple still leaves one common token.
        assert_eq!(observed_cut(&branch_prompts(8, 3), &[8], 4), 4);
        assert_eq!(observed_cut(&branch_prompts(3, 3), &[3], 4), 0);
        // Identical prompts: every member keeps a tail of at least one token.
        let same = |len: i64| vec![(0..len).map(|at| 7 + at * 4).collect::<Vec<i64>>(); 3];
        assert_eq!(observed_cut(&same(9), &[9], 4), 8);
        assert_eq!(observed_cut(&same(8), &[8], 4), 4);
        assert_eq!(observed_cut(&same(8), &[8], 8), 0);
    }

    /// Batched prefill packs 80 rows per step, so two long prompts ahead
    /// of the group leave its owner 8 rows a step, off the chunk grid.
    /// The owner must still stop exactly at the cut to be forked there.
    #[test]
    fn start_group_owner_stops_at_the_cut_when_batched_prefill_splits_its_chunks() {
        let mode = Mode {
            chunk: 36,
            batched_prefill: true,
            ..SERIAL
        };
        let mut engine = mode_scheduler(5, mode);
        let long = |first: i64| -> Vec<i64> { (0..200).map(|at| first + at).collect() };
        engine.submit(98, long(5), 64).unwrap();
        engine.submit(99, long(6), 64).unwrap();
        let prompts = branch_prompts(40, 3);
        engine
            .submit_group(group_of(&prompts, &[64; 3]), &[40])
            .unwrap();
        let mut outputs = std::collections::HashMap::new();
        run_to_idle(&mut engine, &mut outputs);
        let backend = engine.backend();
        assert_eq!(backend.prefill_batch_rows[0], [36, 36, 8]);
        assert_eq!(backend.forks.len(), 2);
        assert!(backend.forks.iter().all(|fork| fork.2 == 36));
        for (index, prompt) in prompts.iter().enumerate() {
            assert_eq!(outputs[&(index as u64 + 1)], mode_solo(prompt, 64, mode).0);
        }
        assert_eq!(outputs[&98], mode_solo(&long(5), 64, mode).0);
        assert_eq!(backend.live_slots(), 0);
    }

    /// A member cancelled while the prefix or the tails prefill fails
    /// the whole group: the others are reported failed, every slot
    /// comes back, and a later request runs as if alone.
    #[test]
    fn start_group_cancel_before_decode_fails_the_whole_group() {
        for mtp in [0, 4] {
            for (tail_phase, cancelled) in [(false, 2), (false, 1), (true, 3), (true, 1)] {
                let mode = Mode { mtp, ..SERIAL };
                let mut engine = mode_scheduler(3, mode);
                let prompts = branch_prompts(9, 3);
                engine
                    .submit_group(group_of(&prompts, &[64; 3]), &[9])
                    .unwrap();
                assert!(step_events(&mut engine).is_empty());
                if tail_phase {
                    while engine.backend().forks.is_empty() {
                        assert!(step_events(&mut engine).is_empty());
                    }
                    assert!(step_events(&mut engine).is_empty());
                    assert_eq!(engine.backend().live_slots(), 3);
                } else {
                    assert_eq!(engine.backend().live_slots(), 1);
                }
                engine.cancel(cancelled).unwrap();
                assert_eq!(engine.backend().live_slots(), 0, "mtp={mtp} {tail_phase}");
                assert_eq!(engine.capacity(), 3);
                let mut expected = vec![1, 2, 3];
                expected.retain(|id| *id != cancelled);
                let events = step_events(&mut engine);
                assert_eq!(failed_ids(&events), expected);
                assert_eq!(events.len(), 2, "no tokens from a failed group: {events:?}");
                let peer_cancel = |event: &BatchEvent| {
                    matches!(
                        event,
                        BatchEvent::Failed {
                            cancelled: true,
                            ..
                        }
                    )
                };
                assert!(events.iter().all(peer_cancel), "{events:?}");
                assert!(engine.is_idle());

                engine.submit(10, prompts[1].clone(), 64).unwrap();
                let mut outputs = std::collections::HashMap::new();
                run_to_idle(&mut engine, &mut outputs);
                assert_eq!(outputs[&10], mode_solo(&prompts[1], 64, mode).0);
                assert_eq!(engine.backend().live_slots(), 0);
            }
        }
    }

    /// Once the group decodes its members are ordinary requests: a
    /// cancel releases that member only.
    #[test]
    fn start_group_members_are_independent_once_decoding() {
        for mtp in [0, 4] {
            let mode = Mode { mtp, ..SERIAL };
            let mut engine = mode_scheduler(3, mode);
            let prompts = branch_prompts(9, 3);
            engine
                .submit_group(group_of(&prompts, &[64; 3]), &[9])
                .unwrap();
            let mut outputs: std::collections::HashMap<u64, (Vec<i32>, Option<bool>)> =
                std::collections::HashMap::new();
            let mut events = step_events(&mut engine);
            while events.is_empty() {
                events = step_events(&mut engine);
            }
            for event in events {
                if let BatchEvent::Token { id, token } = event {
                    outputs.entry(id).or_default().0.push(token);
                }
            }
            engine.cancel(2).unwrap();
            assert_eq!(engine.backend().live_slots(), 2);
            // `run_to_idle` panics on a `Failed` event.
            run_to_idle(&mut engine, &mut outputs);
            assert_eq!(outputs[&1], mode_solo(&prompts[0], 64, mode).0);
            assert_eq!(outputs[&3], mode_solo(&prompts[2], 64, mode).0);
            assert_eq!(outputs[&2].1, None);
            assert_eq!(engine.backend().live_slots(), 0);
        }
    }

    /// A fork that fails is the group's failure, not the engine's:
    /// every member is reported, the slots forked so far come back,
    /// and the scheduler keeps serving.
    #[test]
    fn start_group_fork_failure_fails_the_group_and_frees_every_slot() {
        for mtp in [0, 4] {
            let mode = Mode { mtp, ..SERIAL };
            let mut engine = mode_scheduler(3, mode);
            engine.backend_mut().fail_fork_on_call = Some(2);
            let prompts = branch_prompts(9, 3);
            engine
                .submit_group(group_of(&prompts, &[64; 3]), &[9])
                .unwrap();
            let mut events = Vec::new();
            while !engine.is_idle() {
                events.extend(step_events(&mut engine));
            }
            assert_eq!(failed_ids(&events), [1, 2, 3]);
            assert_eq!(events.len(), 3, "{events:?}");
            let fork_failure = |event: &BatchEvent| {
                matches!(
                    event,
                    BatchEvent::Failed {
                        cancelled: false,
                        ..
                    }
                )
            };
            assert!(events.iter().all(fork_failure), "{events:?}");
            let backend = engine.backend();
            assert_eq!((backend.admitted, backend.forks.len()), (1, 1));
            assert_eq!((backend.released, backend.live_slots()), (2, 0));
            assert_eq!(engine.capacity(), 3);

            engine
                .submit_group(group_of(&prompts, &[64; 3]), &[9])
                .unwrap();
            let mut outputs = std::collections::HashMap::new();
            run_to_idle(&mut engine, &mut outputs);
            for (index, prompt) in prompts.iter().enumerate() {
                assert_eq!(outputs[&(index as u64 + 1)], mode_solo(prompt, 64, mode).0);
            }
            assert_eq!(engine.backend().live_slots(), 0);
        }
    }

    /// A group is admitted whole or not at all: too little capacity or
    /// one invalid member leaves the scheduler exactly as it was.
    #[test]
    fn start_group_is_admitted_whole_or_not_at_all() {
        let mut engine = mode_scheduler(3, SERIAL);
        let other = vec![6, 90, 91];
        engine.submit(99, other.clone(), 64).unwrap();
        let prompts = branch_prompts(9, 3);
        let refused = engine
            .submit_group(group_of(&prompts, &[64; 3]), &[9])
            .unwrap_err();
        assert_eq!(refused.status, 500);
        let invalid = engine
            .submit_group(group_of(&prompts[..2], &[64, DEFAULT_MAX_CONTEXT]), &[9])
            .unwrap_err();
        assert_eq!(invalid.status, 400);
        assert_eq!(
            engine.submit_group(Vec::new(), &[]).unwrap_err().status,
            400
        );
        assert_eq!(engine.capacity(), 2);
        assert_eq!(engine.backend().live_slots(), 1);
        assert_eq!(engine.backend().admitted, 1);

        let mut outputs = std::collections::HashMap::new();
        run_to_idle(&mut engine, &mut outputs);
        assert_eq!(outputs[&99], mode_solo(&other, 64, SERIAL).0);
        engine
            .submit_group(group_of(&prompts, &[64; 3]), &[9])
            .unwrap();
        run_to_idle(&mut engine, &mut outputs);
        for (index, prompt) in prompts.iter().enumerate() {
            assert_eq!(
                outputs[&(index as u64 + 1)],
                mode_solo(prompt, 64, SERIAL).0
            );
        }
        assert_eq!(engine.backend().live_slots(), 0);
    }

    /// The fake refuses a fork that would hand one request's reply
    /// state to another, and a good fork copies the prefilled rows.
    #[test]
    fn fake_backend_rejects_a_fork_of_a_generating_slot() {
        let mut plain = FakeBatchBackend::default();
        let slot = plain.admit().unwrap();
        let first = plain.prefill_chunk(slot, &[7, 1]).unwrap();
        let fork = plain.fork(slot).unwrap();
        assert_eq!(plain.slots[&fork].prompt, [7, 1]);
        assert_eq!(plain.forks, [(slot, fork, 2)]);
        plain.decode_step(&[(slot, i64::from(first))], &[]).unwrap();
        assert!(plain.fork(slot).is_err());
        plain.release(fork).unwrap();
        assert!(plain.fork(fork).is_err(), "released slot");

        let mut mtp = FakeBatchBackend {
            mtp: 4,
            ..FakeBatchBackend::default()
        };
        let slot = mtp.admit().unwrap();
        mtp.prefill_chunk_mtp(slot, &[7, 1], Some(2), false)
            .unwrap();
        let fork = mtp.fork(slot).unwrap();
        assert_eq!(mtp.slots[&fork].absorb_calls, 1);
        mtp.prefill_chunk_mtp(slot, &[2], None, true).unwrap();
        assert!(mtp.fork(slot).is_err());
        assert_eq!(mtp.live_slots(), 2);
    }

    // ---- Overlapped batched prefill (Unit IIII, docs/pp-overlap-prefill.md) ----

    fn overlap_scheduler(max_batch: usize, mode: Mode, overlap: bool) -> MockBatchedEngine {
        let mut engine = mode_scheduler(max_batch, mode);
        engine.backend_mut().prefill_overlap = overlap;
        engine
    }

    /// Calls `script(step, engine)` before every step until the engine
    /// is idle at or past step `last`. Returns each step's events. After
    /// every step, a staged chunk is mid-prompt (its request cannot be
    /// `Held` or `Decoding`) and no MTP group is staged beside it.
    fn overlap_run(
        engine: &mut MockBatchedEngine,
        last: usize,
        script: &dyn Fn(usize, &mut MockBatchedEngine),
    ) -> Vec<Vec<BatchEvent>> {
        let mut steps = Vec::new();
        for step in 0..10_000 {
            script(step, engine);
            if engine.is_idle() {
                if step >= last {
                    return steps;
                }
                continue;
            }
            steps.push(step_events(engine));
            let backend = engine.backend();
            if let Some(staged) = &backend.prefill_staged {
                assert!(
                    staged.chunks.iter().all(|chunk| chunk.2.is_some()),
                    "a prompt's last chunk stayed staged across turns"
                );
                assert!(
                    backend.pipeline_pending.is_none(),
                    "a prefill step and an MTP group are staged together"
                );
            }
        }
        panic!("scheduler did not go idle");
    }

    fn long_prompt(first: i64, len: usize) -> Vec<i64> {
        (0..len as i64).map(|at| first + at * 3).collect()
    }

    /// Long and short requests arriving while others decode, a request
    /// that ends on its first token, and a start group with a forked
    /// prefix.
    fn mixed_load(step: usize, engine: &mut MockBatchedEngine) {
        match step {
            0 => {
                engine.submit(1, long_prompt(7, 19), 5).unwrap();
                engine.submit(2, vec![11, 20, 21], 6).unwrap();
            }
            4 => {
                let prompts = branch_prompts(13, 3);
                let members = prompts
                    .iter()
                    .zip([4, 1, 3])
                    .zip(10u64..)
                    .map(|((prompt, max_tokens), id)| GroupMember {
                        id,
                        prompt_ids: prompt.clone(),
                        max_tokens,
                        sampling: Sampling::GREEDY,
                        thinking: false,
                    })
                    .collect();
                engine.submit_group(members, &[13]).unwrap();
            }
            9 => drop(engine.submit(3, long_prompt(15, 9), 1).unwrap()),
            40 => drop(engine.submit(4, long_prompt(6, 26), 3).unwrap()),
            _ => {}
        }
    }

    /// With the flag the scheduler emits the same events in the same
    /// steps, and the backend sees the same prefill chunks, batches,
    /// forks, rounds and final slot states, as without it: long and short
    /// requests arriving while others decode, a request that ends on its
    /// first token, and a start group with a forked prefix, with and
    /// without MTP, pipelined MTP and batched prefill. With the flag,
    /// prefill steps really are finished by the following prefill step.
    #[test]
    fn overlapped_prefill_scheduler_matches_the_unflagged_one_step_for_step() {
        let script = mixed_load;
        for chunk in [4, 2] {
            for (mtp, pipeline) in [(0, false), (4, false), (4, true)] {
                for batched_prefill in [false, true] {
                    let mode = Mode {
                        chunk,
                        mtp,
                        pipeline,
                        batched_prefill,
                    };
                    let mut off = overlap_scheduler(8, mode, false);
                    let mut on = overlap_scheduler(8, mode, true);
                    let off_steps = overlap_run(&mut off, 40, &script);
                    let on_steps = overlap_run(&mut on, 40, &script);
                    assert_eq!(on_steps, off_steps, "{mode:?}");
                    let (on, off) = (on.backend(), off.backend());
                    assert_eq!(on.prefill_log, off.prefill_log, "{mode:?}");
                    assert_eq!(on.prefill_batch_rows, off.prefill_batch_rows, "{mode:?}");
                    assert_eq!(on.forks, off.forks, "{mode:?}");
                    assert_eq!(on.round_accepts, off.round_accepts, "{mode:?}");
                    let finished = |backend: &FakeBatchBackend| -> Vec<_> {
                        backend
                            .finished_slots
                            .iter()
                            .map(|slot| {
                                (
                                    slot.prompt.clone(),
                                    slot.position,
                                    slot.accepts.clone(),
                                    slot.absorb_calls,
                                    slot.decode_count,
                                )
                            })
                            .collect()
                    };
                    assert_eq!(finished(on), finished(off), "{mode:?}");
                    assert_eq!((on.live_slots(), on.released), (0, 7), "{mode:?}");
                    assert_eq!((off.prefill_overlap_steps, off.prefill_drains), (0, 0));
                    // Request 4 prefills alone: every chunk but its last is
                    // finished by the step after it.
                    assert!(
                        on.prefill_overlap_steps >= 26usize.div_ceil(chunk) - 1,
                        "{mode:?}"
                    );
                    assert!(on.prefill_drains > 0, "{mode:?}");
                }
            }
        }
    }

    /// One request alone: each chunk's rank-1 half runs beside the next
    /// chunk's rank-0 half, and only the last chunk is drained, in the
    /// step that emits the first token.
    #[test]
    fn overlapped_prefill_overlaps_every_chunk_but_the_last() {
        for batched_prefill in [false, true] {
            for mtp in [0, 4] {
                let mode = Mode {
                    chunk: 2,
                    mtp,
                    pipeline: false,
                    batched_prefill,
                };
                let prompt = long_prompt(7, 9);
                let mut engine = overlap_scheduler(1, mode, true);
                engine.submit(1, prompt.clone(), 3).unwrap();
                for chunk in 1..=5 {
                    let events = step_events(&mut engine);
                    let backend = engine.backend();
                    assert_eq!(backend.prefill_overlap_steps, chunk - 1, "{mode:?}");
                    assert_eq!(backend.prefill_staged.is_some(), chunk < 5, "{mode:?}");
                    assert_eq!(backend.prefill_drains, usize::from(chunk == 5));
                    // Rank 1 and the drafter trail rank 0 by the staged chunk.
                    assert_eq!(
                        backend.slots[&0].prompt.len(),
                        if chunk < 5 { 2 * (chunk - 1) } else { 9 },
                        "{mode:?}"
                    );
                    let first = BatchEvent::Token {
                        id: 1,
                        token: FakeBatchBackend::token(backend.eos_token, &prompt, 0),
                    };
                    assert_eq!(events, if chunk < 5 { vec![] } else { vec![first] });
                }
                run_to_idle(&mut engine, &mut std::collections::HashMap::new());
                assert_eq!(engine.backend().live_slots(), 0);
            }
        }
    }

    /// A decode turn that arrives between two prefill steps finishes the
    /// staged chunk before it steps, and so does a pipelined-MTP stage.
    #[test]
    fn overlapped_prefill_drains_before_a_decode_turn() {
        for (mtp, pipeline) in [(0, false), (4, false), (4, true)] {
            let mode = Mode {
                chunk: 2,
                mtp,
                pipeline,
                batched_prefill: false,
            };
            let decoder = vec![7, 1];
            let long = long_prompt(9, 9);
            let mut engine = overlap_scheduler(2, mode, true);
            engine.submit(1, decoder.clone(), 64).unwrap();
            engine.submit(2, long.clone(), 64).unwrap();
            let mut outputs: std::collections::HashMap<u64, (Vec<i32>, Option<bool>)> =
                std::collections::HashMap::new();
            let mut decode_turns_after_a_staged_chunk = 0;
            for _ in 0..200 {
                if engine.is_idle() {
                    break;
                }
                let staged = engine.backend().prefill_staged.is_some();
                let drains = engine.backend().prefill_drains;
                let rounds = engine.backend().decode_calls + engine.backend().mtp_calls;
                for event in step_events(&mut engine) {
                    match event {
                        BatchEvent::Token { id, token } => {
                            outputs.entry(id).or_default().0.push(token)
                        }
                        BatchEvent::Finished { id, stop } => {
                            outputs.entry(id).or_default().1 = Some(stop)
                        }
                        BatchEvent::Failed { id, .. } => panic!("request {id} failed"),
                    }
                }
                let backend = engine.backend();
                if staged && backend.decode_calls + backend.mtp_calls > rounds {
                    decode_turns_after_a_staged_chunk += 1;
                    assert_eq!(backend.prefill_drains, drains + 1, "{mode:?}");
                    assert!(backend.prefill_staged.is_none(), "{mode:?}");
                }
            }
            assert!(decode_turns_after_a_staged_chunk > 0, "{mode:?}");
            let solo = |prompt: &[i64]| mode_solo(prompt, 64, mode).0;
            assert_eq!(outputs[&1], solo(&decoder), "{mode:?}");
            assert_eq!(outputs[&2], solo(&long), "{mode:?}");
            assert_eq!(engine.backend().live_slots(), 0);
        }
    }

    /// An MTP group staged by the pipeline is drained before a prefill
    /// step is staged, and no group is staged while a request prefills.
    #[test]
    fn overlapped_prefill_and_a_staged_mtp_group_exclude_each_other() {
        let mode = Mode {
            chunk: 2,
            mtp: 4,
            pipeline: true,
            batched_prefill: false,
        };
        let (first, second, joiner) = (vec![7, 1, 2], vec![11, 20, 21], long_prompt(15, 9));
        let mut engine = overlap_scheduler(3, mode, true);
        engine.submit(1, first.clone(), 64).unwrap();
        engine.submit(2, second.clone(), 64).unwrap();
        let mut outputs: std::collections::HashMap<u64, (Vec<i32>, Option<bool>)> =
            std::collections::HashMap::new();
        let mut joined = false;
        let mut staged_prefill_seen = false;
        for _ in 0..200 {
            if engine.is_idle() {
                break;
            }
            if !joined && engine.backend().mtp_pipeline_pending() {
                engine.submit(3, joiner.clone(), 64).unwrap();
                joined = true;
            }
            for event in step_events(&mut engine) {
                match event {
                    BatchEvent::Token { id, token } => outputs.entry(id).or_default().0.push(token),
                    BatchEvent::Finished { id, stop } => {
                        outputs.entry(id).or_default().1 = Some(stop)
                    }
                    BatchEvent::Failed { id, .. } => panic!("request {id} failed"),
                }
            }
            let backend = engine.backend();
            staged_prefill_seen |= backend.prefill_staged.is_some();
            assert!(
                backend.prefill_staged.is_none() || backend.pipeline_pending.is_none(),
                "both stages hold a request group"
            );
        }
        assert!(joined && staged_prefill_seen);
        for (id, prompt) in [(1, &first), (2, &second), (3, &joiner)] {
            assert_eq!(outputs[&id], mode_solo(prompt, 64, mode).0, "request {id}");
        }
        assert_eq!(engine.backend().live_slots(), 0);
    }

    /// Cancelling a request finishes the staged chunk before its slot is
    /// released: the released slot holds every chunk rank 0 ran. A request
    /// that ends on its first token is released in the step that drains
    /// its last chunk.
    #[test]
    fn overlapped_prefill_drains_before_cancel_and_release() {
        for (mtp, batched_prefill) in [(0, false), (4, false), (0, true), (4, true)] {
            let mode = Mode {
                chunk: 2,
                mtp,
                pipeline: false,
                batched_prefill,
            };
            let (long, other) = (long_prompt(9, 9), long_prompt(8, 7));
            for cancelled in [1u64, 2] {
                let mut engine = overlap_scheduler(2, mode, true);
                engine.submit(1, long.clone(), 64).unwrap();
                engine.submit(2, other.clone(), 64).unwrap();
                step_events(&mut engine);
                step_events(&mut engine);
                let staged = engine.backend().prefill_staged.as_ref().expect("staged");
                let staged_rows: usize = staged
                    .chunks
                    .iter()
                    .filter(|chunk| chunk.0 as u64 + 1 == cancelled)
                    .map(|chunk| chunk.1.len())
                    .sum();
                let finished_rows = engine.backend().slots[&(cancelled as usize - 1)]
                    .prompt
                    .len();
                engine.cancel(cancelled).unwrap();
                let backend = engine.backend();
                assert_eq!(backend.prefill_drains, 1, "{mode:?}");
                assert!(backend.prefill_staged.is_none(), "{mode:?}");
                assert_eq!(backend.released, 1, "{mode:?}");
                assert_eq!(
                    backend.finished_slots[0].prompt.len(),
                    finished_rows + staged_rows,
                    "{mode:?}"
                );
                let mut outputs = std::collections::HashMap::new();
                run_to_idle(&mut engine, &mut outputs);
                let survivor = 3 - cancelled;
                let prompt = if survivor == 1 { &long } else { &other };
                assert_eq!(
                    outputs[&survivor],
                    mode_solo(prompt, 64, mode).0,
                    "{mode:?}"
                );
                assert!(!outputs.contains_key(&cancelled), "{mode:?}");
                assert_eq!(engine.backend().live_slots(), 0);
            }

            let mut engine = overlap_scheduler(1, mode, true);
            engine.submit(1, long.clone(), 1).unwrap();
            let mut steps = Vec::new();
            while !engine.is_idle() {
                steps.push(step_events(&mut engine));
            }
            let first = FakeBatchBackend::token(engine.backend().eos_token, &long, 0);
            assert_eq!(steps.len(), 5, "{mode:?}");
            assert!(steps[..4].iter().all(Vec::is_empty), "{mode:?}");
            assert_eq!(
                steps[4],
                [
                    BatchEvent::Token {
                        id: 1,
                        token: first
                    },
                    BatchEvent::Finished {
                        id: 1,
                        stop: first == engine.backend().eos_token
                    }
                ],
                "{mode:?}"
            );
            assert_eq!(engine.backend().finished_slots[0].prompt, long, "{mode:?}");
        }
    }

    /// A start group's prefix chunks overlap, and its forks copy the whole
    /// prefix: the cut chunk is finished on rank 1 and the drafter before
    /// any slot is forked, and the members' first tokens leave together.
    #[test]
    fn overlapped_prefill_forks_only_a_finished_prefix() {
        for (mtp, batched_prefill) in [(0, false), (4, false), (0, true), (4, true)] {
            let mode = Mode {
                chunk: 4,
                mtp,
                pipeline: false,
                batched_prefill,
            };
            let prompts = branch_prompts(23, 3);
            let mut engine = overlap_scheduler(3, mode, true);
            engine
                .submit_group(group_of(&prompts, &[64, 64, 64]), &[23])
                .unwrap();
            // Five prefix chunks reach the cut at 20; the fifth is the fork point.
            for chunk in 1..=5 {
                assert!(engine.backend().forks.is_empty(), "{mode:?}");
                assert!(step_events(&mut engine).is_empty(), "{mode:?}");
                assert_eq!(
                    engine.backend().prefill_overlap_steps,
                    chunk - 1,
                    "{mode:?}"
                );
            }
            let backend = engine.backend();
            assert!(backend.prefill_staged.is_none(), "{mode:?}");
            assert_eq!(backend.forks, [(0, 1, 20), (0, 2, 20)], "{mode:?}");
            let mut outputs = std::collections::HashMap::new();
            run_to_idle(&mut engine, &mut outputs);
            for (index, prompt) in prompts.iter().enumerate() {
                assert_eq!(
                    outputs[&(index as u64 + 1)],
                    mode_solo(prompt, 64, mode).0,
                    "{mode:?}"
                );
            }
            assert_eq!(engine.backend().live_slots(), 0);
        }
    }

    /// A backend failure while a staged chunk finishes, beside the next
    /// chunk or in a drain, is a step error that leaves nothing staged
    /// and every slot releasable.
    #[test]
    fn overlapped_prefill_error_leaves_every_slot_releasable() {
        let mode = Mode {
            chunk: 2,
            mtp: 4,
            pipeline: false,
            batched_prefill: false,
        };
        // Alone, the long request's second chunk fails beside its third.
        let mut engine = overlap_scheduler(2, mode, true);
        engine.backend_mut().fail_prefill_on_call = Some(2);
        engine.submit(1, long_prompt(9, 9), 64).unwrap();
        let mut events = Vec::new();
        engine.step(&mut events).unwrap();
        engine.step(&mut events).unwrap();
        assert!(engine.step(&mut events).is_err());
        assert!(engine.backend().prefill_staged.is_none());
        engine.cancel(1).unwrap();
        assert_eq!(engine.backend().live_slots(), 0);

        // Beside a decoder, the long request's first chunk fails in the
        // decode turn's drain.
        let mut engine = overlap_scheduler(2, mode, true);
        engine.backend_mut().fail_prefill_on_call = Some(2);
        engine.submit(1, vec![7, 1], 64).unwrap();
        engine.submit(2, long_prompt(9, 9), 64).unwrap();
        let mut failed_at = None;
        for step in 0..6 {
            if engine.step(&mut events).is_err() {
                failed_at = Some((step, engine.backend().mtp_calls));
                break;
            }
        }
        assert_eq!(failed_at, Some((3, 1)), "the drain fails before the round");
        assert!(engine.backend().prefill_staged.is_none());
        engine.cancel(1).unwrap();
        engine.cancel(2).unwrap();
        assert_eq!(engine.backend().live_slots(), 0);
    }

    /// The fake refuses what the real generator refuses while a prefill
    /// step is staged, so a scheduler that skips a drain fails the tests
    /// above instead of passing on stale slot state.
    #[test]
    fn fake_backend_rejects_steps_behind_a_staged_prefill() {
        let mut backend = FakeBatchBackend {
            mtp: 4,
            prefill_overlap: true,
            mtp_pipeline: true,
            ..FakeBatchBackend::default()
        };
        let decoding = backend.admit().unwrap();
        let (current, drafts) = backend
            .prefill_chunk_mtp(decoding, &[7, 1], None, true)
            .unwrap();
        let round = [(decoding, i64::from(current), drafts)];
        let staged = backend.admit().unwrap();
        let chunk = |token_ids| BatchPrefillInput {
            slot: staged,
            token_ids,
            next_first: Some(5),
            want_drafts: false,
        };
        backend
            .prefill_overlapped(&[chunk(&[9, 3])], false)
            .unwrap();
        assert!(backend.slots[&staged].prompt.is_empty());
        assert!(
            backend
                .decode_step(&[(decoding, i64::from(current))], &[])
                .is_err()
        );
        assert!(backend.mtp_round(&round, &[]).is_err());
        assert!(backend.mtp_round_pipelined(&round, &[]).is_err());
        assert!(backend.fork(staged).is_err());
        assert!(backend.release(staged).is_err());
        assert!(backend.prefill_chunk(staged, &[4]).is_err());
        assert!(backend.prefill_chunks(&[chunk(&[4])]).is_err());
        assert_eq!(backend.prefill_drain().unwrap().len(), 1);
        assert_eq!(backend.slots[&staged].prompt, [9, 3]);
        assert!(backend.prefill_drain().unwrap().is_empty());
        assert!(backend.mtp_round_pipelined(&round, &[]).unwrap().is_empty());
        assert!(
            backend
                .prefill_overlapped(&[chunk(&[4, 4])], false)
                .is_err()
        );
        assert!(
            FakeBatchBackend::default()
                .prefill_overlapped(&[], true)
                .is_err()
        );
    }

    // ---- Prefix cache (Unit JJJJ, docs/prefix-cache.md) ----

    const GRID: usize = 4;

    /// Every scheduler mode on a prefill chunk of `GRID`, with and without
    /// overlapped prefill.
    fn cache_modes() -> Vec<(Mode, bool)> {
        let mut modes = Vec::new();
        for (mtp, pipeline) in [(0, false), (4, false), (4, true)] {
            for batched_prefill in [false, true] {
                for overlap in [false, true] {
                    let mode = Mode {
                        chunk: GRID,
                        mtp,
                        pipeline,
                        batched_prefill,
                    };
                    modes.push((mode, overlap));
                }
            }
        }
        modes
    }

    const MTP: Mode = Mode {
        chunk: GRID,
        mtp: 4,
        pipeline: false,
        batched_prefill: false,
    };

    fn cache_scheduler(
        max_batch: usize,
        mode: Mode,
        overlap: bool,
        entries: usize,
    ) -> MockBatchedEngine {
        overlap_scheduler(max_batch, mode, overlap).with_prefix_cache(entries)
    }

    /// One request run alone to idle on `engine`: the cached tokens its
    /// submit reported, its output, and its prefill chunk rows.
    fn cached_turn(
        engine: &mut MockBatchedEngine,
        id: u64,
        prompt: &[i64],
        max_tokens: usize,
    ) -> (usize, (Vec<i32>, Option<bool>), Vec<usize>) {
        cached_turn_sampled(engine, id, prompt, max_tokens, Sampling::GREEDY)
    }

    fn cached_turn_sampled(
        engine: &mut MockBatchedEngine,
        id: u64,
        prompt: &[i64],
        max_tokens: usize,
        sampling: Sampling,
    ) -> (usize, (Vec<i32>, Option<bool>), Vec<usize>) {
        let logged = engine.backend().prefill_log.len();
        let cached = engine
            .submit_sampled(id, prompt.to_vec(), max_tokens, sampling)
            .unwrap();
        let mut outputs = std::collections::HashMap::new();
        run_to_idle(engine, &mut outputs);
        let rows = engine.backend().prefill_log[logged..]
            .iter()
            .map(|log| log.1)
            .collect();
        (cached, outputs.remove(&id).expect("turn output"), rows)
    }

    /// A conversation whose every turn resends the previous prompt plus
    /// more: each turn's tokens and finish equal the same request with
    /// the cache off, it prefills only the rows after the position the
    /// previous turn left, on the chunk grid a fresh request uses there,
    /// and it reports that position as its cached tokens. With one entry
    /// the deeper copy replaces the shallower one.
    #[test]
    fn prefix_cache_turns_match_uncached_turns_and_prefill_only_the_new_rows() {
        let turns = [(22, 64), (37, 2), (51, 64)];
        for (mode, overlap) in cache_modes() {
            for entries in [1, 2] {
                let mut engine = cache_scheduler(2, mode, overlap, entries);
                let mut position = 0;
                for (turn, (len, cap)) in turns.into_iter().enumerate() {
                    let context = format!("turn {turn} {mode:?} overlap={overlap} K={entries}");
                    let prompt = long_prompt(7, len);
                    let (cached, output, rows) =
                        cached_turn(&mut engine, turn as u64 + 1, &prompt, cap);
                    let (solo, solo_rows) = mode_solo(&prompt, cap, mode);
                    assert_eq!(output, solo, "{context}");
                    assert_eq!(cached, position, "{context}");
                    assert_eq!(rows.iter().sum::<usize>(), len - position, "{context}");
                    assert_eq!(rows, solo_rows[position / GRID..], "{context}");
                    position = (len - 1) / GRID * GRID;
                    assert_eq!(
                        engine.backend().live_slots(),
                        (turn + 1).min(entries),
                        "{context}"
                    );
                    assert_eq!(engine.capacity(), 2, "{context}");
                }
                assert_eq!(
                    engine.prefix_cache_stats(),
                    PrefixCacheStats {
                        hits: 2,
                        misses: 1,
                        evictions: 3 - entries as u64,
                    },
                    "{mode:?} overlap={overlap} K={entries}"
                );
                // Each copy came from the request's own slot at its position.
                let copies: Vec<usize> = engine.backend().forks.iter().map(|fork| fork.2).collect();
                assert_eq!(copies, [20, 20, 36, 36, 48], "{mode:?} overlap={overlap}");
                // Three of them are cache copies: no pipeline group, no live count.
                assert_eq!(
                    engine.backend().retain_calls,
                    3,
                    "{mode:?} overlap={overlap}"
                );
            }
        }
    }

    /// An entry at position P holds P + 1 tokens: the drafter absorbed row
    /// P - 1 with token P. A prompt that shares exactly P tokens misses, one
    /// that shares P + 1 hits, one that diverges earlier misses, and one
    /// that ends at P has nothing left to prefill from there.
    #[test]
    fn prefix_cache_needs_one_shared_token_past_the_position() {
        let base = long_prompt(7, 22);
        let diverging = |shared: usize| {
            let mut prompt = base[..shared].to_vec();
            prompt.extend([900, 901, 902]);
            prompt
        };
        for mode in [MTP, Mode { mtp: 0, ..MTP }] {
            for (prompt, expect) in [
                (diverging(20), 0),
                (diverging(21), 20),
                (diverging(22), 20),
                (diverging(10), 0),
                (base[..21].to_vec(), 20),
                (base[..20].to_vec(), 0),
            ] {
                let mut engine = cache_scheduler(1, mode, false, 4);
                assert_eq!(cached_turn(&mut engine, 1, &base, 64).0, 0);
                let (cached, output, rows) = cached_turn(&mut engine, 2, &prompt, 64);
                assert_eq!(cached, expect, "{} tokens {mode:?}", prompt.len());
                assert_eq!(output, mode_solo(&prompt, 64, mode).0, "{mode:?}");
                assert_eq!(rows.iter().sum::<usize>(), prompt.len() - expect);
            }
        }
    }

    /// With two entries on one conversation the deeper one is forked; a
    /// prompt that leaves the conversation between them gets the shallow
    /// one.
    #[test]
    fn prefix_cache_forks_the_deepest_entry_the_prompt_starts_with() {
        let mut engine = cache_scheduler(1, MTP, false, 4);
        let second = long_prompt(7, 37);
        assert_eq!(cached_turn(&mut engine, 1, &long_prompt(7, 22), 64).0, 0);
        assert_eq!(cached_turn(&mut engine, 2, &second, 64).0, 20);
        let third = long_prompt(7, 51);
        let (cached, output, _) = cached_turn(&mut engine, 3, &third, 64);
        assert_eq!(cached, 36);
        assert_eq!(output, mode_solo(&third, 64, MTP).0);
        let mut branch = second[..30].to_vec();
        branch.extend([900, 901]);
        let (cached, output, _) = cached_turn(&mut engine, 4, &branch, 64);
        assert_eq!(cached, 20);
        assert_eq!(output, mode_solo(&branch, 64, MTP).0);
    }

    /// A hit makes its entry the most recently used, and a new prefix
    /// evicts the least recently used one.
    #[test]
    fn prefix_cache_evicts_the_least_recently_used_entry() {
        let mut engine = cache_scheduler(3, MTP, false, 2);
        let (a, b, c) = (long_prompt(7, 22), long_prompt(8, 22), long_prompt(9, 22));
        assert_eq!(cached_turn(&mut engine, 1, &a, 64).0, 0);
        assert_eq!(cached_turn(&mut engine, 2, &b, 64).0, 0);
        assert_eq!(cached_turn(&mut engine, 3, &a, 64).0, 20);
        assert_eq!(
            cached_turn(&mut engine, 4, &c, 64).0,
            0,
            "c takes b's place"
        );
        assert_eq!(engine.backend().live_slots(), 2);
        assert_eq!(cached_turn(&mut engine, 5, &a, 64).0, 20, "a was used last");
        assert_eq!(cached_turn(&mut engine, 6, &b, 64).0, 0, "b was evicted");
        assert_eq!(
            cached_turn(&mut engine, 7, &a, 64).0,
            20,
            "b took c's place"
        );
        assert_eq!(cached_turn(&mut engine, 8, &c, 64).0, 0);
        assert_eq!(
            engine.prefix_cache_stats(),
            PrefixCacheStats {
                hits: 3,
                misses: 5,
                evictions: 3,
            }
        );
        assert_eq!(engine.backend().live_slots(), 2);
    }

    /// Two requests with one prompt, in flight together, leave one entry:
    /// the second copy would only push an older prefix out.
    #[test]
    fn prefix_cache_keeps_one_entry_for_requests_that_share_a_prefix() {
        for (mode, overlap) in cache_modes() {
            let mut engine = cache_scheduler(2, mode, overlap, 2);
            let (other, prompt) = (long_prompt(8, 22), long_prompt(7, 22));
            cached_turn(&mut engine, 1, &other, 64);
            engine.submit(2, prompt.clone(), 64).unwrap();
            engine.submit(3, prompt.clone(), 64).unwrap();
            let mut outputs = std::collections::HashMap::new();
            run_to_idle(&mut engine, &mut outputs);
            assert_eq!(outputs[&2], outputs[&3]);
            // Batched prefill steps the two together, and a shared step
            // leaves no copy at all.
            assert_eq!(
                engine.backend().live_slots(),
                if mode.batched_prefill { 1 } else { 2 },
                "{mode:?} overlap={overlap}"
            );
            assert_eq!(engine.prefix_cache_stats().evictions, 0, "{mode:?}");
            assert_eq!(cached_turn(&mut engine, 4, &other, 64).0, 20, "{mode:?}");
        }
    }

    /// Two conversations take turns on a cache of two: each deeper copy
    /// replaces its own conversation's entry, not the other one's, so
    /// every turn after the first is a hit.
    #[test]
    fn prefix_cache_full_keeps_one_entry_per_conversation() {
        let mut engine = cache_scheduler(2, MTP, false, 2);
        let mut cached = Vec::new();
        for (turn, len) in [22, 37, 51].into_iter().enumerate() {
            for first in [7, 8] {
                let id = (turn * 2) as u64 + first;
                cached.push(cached_turn(&mut engine, id, &long_prompt(first as i64, len), 64).0);
            }
        }
        assert_eq!(cached, [0, 0, 20, 20, 36, 36]);
        assert_eq!(engine.prefix_cache_stats().evictions, 4);
        assert_eq!(engine.backend().live_slots(), 2);
    }

    /// With the cache full and as many entries as `sm80-serve` allows
    /// beside `max_batch`, `max_batch` requests are admitted together and
    /// every one answers as it does alone: a copy taken at the limit gives
    /// its slot back first.
    #[test]
    fn prefix_cache_full_still_admits_max_batch_requests() {
        for (mode, overlap) in cache_modes() {
            let mut engine = cache_scheduler(14, mode, overlap, 2);
            let (a, b) = (long_prompt(7, 22), long_prompt(8, 22));
            cached_turn(&mut engine, 100, &a, 64);
            cached_turn(&mut engine, 101, &b, 64);
            assert_eq!(engine.backend().live_slots(), 2);
            assert_eq!(engine.capacity(), 14);
            let mut prompts = vec![long_prompt(7, 30), long_prompt(8, 27)];
            prompts.extend((0..12).map(|at| long_prompt(20 + at, 9 + at as usize)));
            for (prompt, id) in prompts.iter().zip(1u64..) {
                let cached = engine.submit(id, prompt.clone(), 64).unwrap();
                assert_eq!(cached, if id <= 2 { 20 } else { 0 }, "{mode:?}");
            }
            assert_eq!(engine.capacity(), 0);
            let mut outputs = std::collections::HashMap::new();
            run_to_idle(&mut engine, &mut outputs);
            for (prompt, id) in prompts.iter().zip(1u64..) {
                assert_eq!(outputs[&id], mode_solo(prompt, 64, mode).0, "{id} {mode:?}");
            }
            assert_eq!(
                engine.backend().live_slots(),
                2,
                "{mode:?} overlap={overlap}"
            );
            assert_eq!(engine.capacity(), 14);
        }
    }

    /// A scheduler built past `sm80-serve`'s check (16 requests and two
    /// entries cannot all hold one of the 16 slots) still never admits a
    /// request it has no slot for: entries count against capacity.
    #[test]
    fn prefix_cache_entries_count_against_capacity() {
        let mut engine = cache_scheduler(16, MTP, false, 2);
        cached_turn(&mut engine, 100, &long_prompt(7, 22), 64);
        cached_turn(&mut engine, 101, &long_prompt(8, 22), 64);
        assert_eq!(engine.capacity(), 14);
        let prompts: Vec<_> = (0..14).map(|at| long_prompt(20 + at, 9)).collect();
        for (prompt, id) in prompts.iter().zip(1u64..) {
            engine.submit(id, prompt.clone(), 64).unwrap();
        }
        assert_eq!(engine.capacity(), 0);
        assert_eq!(engine.submit(99, vec![5, 6], 4).unwrap_err().status, 500);
        let mut outputs = std::collections::HashMap::new();
        run_to_idle(&mut engine, &mut outputs);
        for (prompt, id) in prompts.iter().zip(1u64..) {
            assert_eq!(outputs[&id], mode_solo(prompt, 64, MTP).0, "{id}");
        }
    }

    /// With every slot held by a request no copy is taken and no request
    /// waits for one; the same prompt, with a slot to spare, leaves one.
    #[test]
    fn prefix_cache_skips_a_copy_when_no_slot_is_free() {
        let mut engine = cache_scheduler(16, MTP, false, 1);
        let prompts: Vec<_> = (0..16).map(|at| long_prompt(20 + at, 10)).collect();
        for (prompt, id) in prompts.iter().zip(1u64..) {
            engine.submit(id, prompt.clone(), 64).unwrap();
        }
        // Two steps take the first request to its copy position, 8.
        let mut events = Vec::new();
        engine.step(&mut events).unwrap();
        engine.step(&mut events).unwrap();
        assert_eq!(engine.backend().prefill_log, [(0, 4), (0, 4)]);
        assert_eq!(engine.backend().fork_calls, 0);
        let mut outputs = std::collections::HashMap::new();
        for event in events {
            if let BatchEvent::Token { id, token } = event {
                outputs
                    .entry(id)
                    .or_insert((Vec::new(), None))
                    .0
                    .push(token);
            }
        }
        run_to_idle(&mut engine, &mut outputs);
        for (prompt, id) in prompts.iter().zip(1u64..) {
            assert_eq!(outputs[&id], mode_solo(prompt, 64, MTP).0, "{id}");
        }
        assert_eq!(cached_turn(&mut engine, 50, &prompts[0], 64).0, 0);
        assert_eq!(cached_turn(&mut engine, 51, &prompts[0], 64).0, 8);
        assert_eq!(engine.backend().live_slots(), 1);
    }

    /// A prefill step that carries two requests leaves no copy of either:
    /// the kernels round by the step's flattened row count, and row packing
    /// can cut a chunk off the grid. Neither request is stopped for a copy,
    /// so the chunks are those of the cache-off run. A request prefilled
    /// alone at the same chunk size leaves its copy.
    #[test]
    fn prefix_cache_keeps_no_copy_from_a_shared_prefill_step() {
        // (chunk, prompt length, rows of the first and last step, position)
        for (chunk, len, first, last, at) in [
            (40, 100, [40, 40], vec![20, 20], 80),
            (50, 120, [50, 30], vec![10], 100),
        ] {
            let mode = Mode {
                chunk,
                batched_prefill: true,
                ..MTP
            };
            let prompts = [long_prompt(7, len), long_prompt(8, len)];
            let run = |entries: usize| {
                let mut engine = cache_scheduler(2, mode, false, entries);
                for (prompt, id) in prompts.iter().zip(1u64..) {
                    engine.submit(id, prompt.clone(), 64).unwrap();
                }
                let mut outputs = std::collections::HashMap::new();
                run_to_idle(&mut engine, &mut outputs);
                for (prompt, id) in prompts.iter().zip(1u64..) {
                    assert_eq!(outputs[&id], mode_solo(prompt, 64, mode).0, "{id}");
                }
                (engine.backend().prefill_batch_rows.clone(), engine)
            };
            let (rows, mut engine) = run(2);
            assert_eq!(rows[0], first, "chunk {chunk}");
            assert_eq!(rows.last(), Some(&last), "chunk {chunk}");
            assert_eq!(rows, run(0).0, "chunk {chunk}");
            assert_eq!(engine.backend().fork_calls, 0, "chunk {chunk}");
            assert_eq!(engine.backend().live_slots(), 0, "chunk {chunk}");

            assert_eq!(cached_turn(&mut engine, 3, &prompts[0], 64).0, 0);
            assert_eq!(engine.backend().retain_calls, 1, "chunk {chunk}");
            assert_eq!(engine.backend().forks.len(), 1, "chunk {chunk}");
            assert_eq!(engine.backend().forks[0].2, at, "chunk {chunk}");
            assert_eq!(cached_turn(&mut engine, 4, &prompts[0], 64).0, at);
        }
    }

    /// A prompt that branches below an entry leaves its own entry: the
    /// deeper one is no use to the branch's next turn.
    #[test]
    fn prefix_cache_keeps_a_copy_of_a_branch_below_a_deeper_entry() {
        let mut engine = cache_scheduler(1, MTP, false, 2);
        let base = long_prompt(7, 51);
        assert_eq!(cached_turn(&mut engine, 1, &base, 64).0, 0);
        let mut branch = base[..46].to_vec();
        branch.extend([900, 901]);
        assert_eq!(cached_turn(&mut engine, 2, &branch, 64).0, 0);
        branch.extend([902, 903, 904, 905, 906]);
        let (cached, output, _) = cached_turn(&mut engine, 3, &branch, 64);
        assert_eq!(cached, 44);
        assert_eq!(output, mode_solo(&branch, 64, MTP).0);
        assert_eq!(cached_turn(&mut engine, 4, &base, 64).0, 48);
    }

    #[test]
    fn prefix_cache_chunk_grid_can_place_the_default_cut_before_the_branch() {
        let mode = Mode { chunk: 6, ..MTP };
        let mut engine = cache_scheduler(3, mode, true, 2);
        for (id, prompt) in (1..).zip(branch_prompts(20, 5)) {
            let expected = if id == 1 { 0 } else { 18 };
            assert_eq!(cached_turn(&mut engine, id, &prompt, 64).0, expected);
        }
    }

    #[test]
    fn w2_prefix_cache_fine_cut_caps_every_repeat_remainder() {
        let mode = Mode { chunk: 3072, ..MTP };
        for remainder in 1..3072 {
            let prompt = long_prompt(7, mode.chunk + remainder);
            let mut fine =
                cache_scheduler(3, mode, false, 1).with_prefix_cache_options(1, false, true);
            fine.max_context = 8192;
            let cold = cached_turn(&mut fine, 1, &prompt, 1);
            let warm = cached_turn(&mut fine, 2, &prompt, 1);
            assert_eq!(warm.0, (prompt.len() - 1) / 64 * 64);
            assert_eq!(warm.1, cold.1);
            assert_eq!(warm.2, [prompt.len() - warm.0]);
            assert!((1..=64).contains(&warm.2[0]));
            assert!(
                cold.2[..cold.2.len() - 1]
                    .iter()
                    .all(|n| n.is_multiple_of(64))
            );
        }
        for len in [1, 63, 64, 65, 3072, 3073, 4097] {
            let prompt = long_prompt(7, len);
            for (fine, grid) in [(false, 3072), (true, 64)] {
                let mut engine =
                    cache_scheduler(3, mode, true, 1).with_prefix_cache_options(1, false, fine);
                engine.max_context = 8192;
                cached_turn(&mut engine, 1, &prompt, 1);
                assert_eq!(
                    cached_turn(&mut engine, 2, &prompt, 1).0,
                    (len - 1) / grid * grid
                );
            }
        }
    }

    #[test]
    fn w2_prefix_cache_fine_cut_learns_sibling_and_keeps_sampling_neutral() {
        let mode = Mode {
            chunk: 3072,
            pipeline: true,
            ..MTP
        };
        let source = long_prompt(7, 4200);
        let mut sibling = source[..197].to_vec();
        sibling.extend(long_prompt(991, 4030));
        let mut engine =
            cache_scheduler(3, mode, true, 1).with_prefix_cache_options(1, false, true);
        engine.max_context = 8192;
        engine.backend_mut().draft_sampling = true;
        assert_eq!(
            cached_turn_sampled(&mut engine, 1, &source, 16, warm(19)).0,
            0
        );
        assert_eq!(
            cached_turn_sampled(&mut engine, 2, &sibling, 16, warm(17)).0,
            0
        );
        assert_eq!(engine.prefix_cache.entries[0].tokens.len(), 193);
        assert_eq!(engine.backend().live_slots(), 1);
        for (id, sampling) in [(3, Sampling::GREEDY), (4, warm(22)), (5, warm(23))] {
            let mut cold = cache_scheduler(3, mode, true, 0);
            cold.max_context = 8192;
            cold.backend_mut().draft_sampling = true;
            let expected = cached_turn_sampled(&mut cold, id, &sibling, 16, sampling).1;
            let (credited, actual, rows) =
                cached_turn_sampled(&mut engine, id, &sibling, 16, sampling);
            assert_eq!(credited, 192);
            assert_eq!(actual, expected);
            assert_eq!(rows.iter().sum::<usize>(), sibling.len() - 192);
        }
        let no_lookahead = source[..192]
            .iter()
            .copied()
            .chain(1..4500)
            .collect::<Vec<_>>();
        assert_eq!(cached_turn(&mut engine, 6, &no_lookahead, 1).0, 0);
    }

    #[test]
    fn prefix_cache_learns_a_shared_cut_from_a_sibling_miss() {
        // All five leaves have a deepest cut at 20, but its drafter
        // lookahead token is already part of the divergent suffix.
        let prompts = branch_prompts(20, 5);
        for (mode, overlap) in cache_modes() {
            for entries in [1, 2] {
                for sampling in [Sampling::GREEDY, warm(17)] {
                    let mut engine = slot_scheduler(3 + entries, 3, mode, overlap, entries);
                    let mut uncached = cache_scheduler(3, mode, overlap, 0);
                    engine.backend_mut().draft_sampling = mode.mtp > 0;
                    uncached.backend_mut().draft_sampling = mode.mtp > 0;
                    let first_cut = if entries == 2 { 20 } else { 16 };
                    let turns = [
                        (0, 0),
                        (0, 20),
                        (1, 0),
                        (2, 16),
                        (1, 16),
                        (2, 16),
                        (3, 16),
                        (4, 16),
                        (0, first_cut),
                    ];
                    for (id, (branch, expected)) in (1..).zip(turns) {
                        let prompt = &prompts[branch];
                        let context = format!("{mode:?} overlap={overlap} K={entries} turn={id}");
                        let (cached, output, rows) =
                            cached_turn_sampled(&mut engine, id, prompt, 64, sampling);
                        let (_, solo, solo_rows) =
                            cached_turn_sampled(&mut uncached, id, prompt, 64, sampling);
                        assert_eq!(cached, expected, "{context}");
                        assert_eq!(output, solo, "{context}");
                        assert_eq!(rows, solo_rows[cached / GRID..], "{context}");
                    }
                    assert_eq!(engine.backend().live_slots(), entries);
                    assert_eq!(engine.capacity(), 3);
                    assert_eq!(
                        engine.prefix_cache_stats(),
                        PrefixCacheStats {
                            hits: 7,
                            misses: 2,
                            evictions: u64::from(entries == 1),
                        }
                    );

                    // A longer conversational turn can still move the
                    // cache forward, even when it started at the shared cut.
                    let mut next = prompts[1].clone();
                    next.extend(900..908);
                    for (id, expected) in [(10, 16), (11, 28)] {
                        let (cached, output, _) =
                            cached_turn_sampled(&mut engine, id, &next, 64, sampling);
                        let (_, solo, _) =
                            cached_turn_sampled(&mut uncached, id, &next, 64, sampling);
                        assert_eq!((cached, output), (expected, solo));
                    }
                }
            }
        }
    }

    #[test]
    fn prefix_cache_sibling_cut_uses_the_lcp_and_requires_a_shared_lookahead() {
        let base = &branch_prompts(20, 1)[0];
        let mut no_lookahead = base[..16].to_vec();
        no_lookahead.extend(900..906);
        let mut deeper = base[..20].to_vec();
        deeper.extend(900..910);
        for (prompt, expected) in [(long_prompt(8, 22), 20), (no_lookahead, 12), (deeper, 16)] {
            let mut engine = slot_scheduler(5, 3, MTP, true, 2);
            assert_eq!(cached_turn(&mut engine, 1, base, 64).0, 0);
            let (cached, output, _) = cached_turn(&mut engine, 2, &prompt, 64);
            assert_eq!((cached, output), (0, mode_solo(&prompt, 64, MTP).0));
            assert_eq!(cached_turn(&mut engine, 3, &prompt, 64).0, expected);
            assert_eq!(cached_turn(&mut engine, 4, base, 64).0, 20);
            assert_eq!(engine.backend().live_slots(), 2);
            assert_eq!(engine.capacity(), 3);
        }
    }

    #[test]
    fn learned_multichunk_prefix_survives_siblings_until_a_conversation_advances() {
        let mut engine = cache_scheduler(1, MTP, false, 1);
        let leaf = long_prompt(7, 57);
        let mut sibling = leaf[..19].to_vec();
        sibling.extend(900..925);
        assert_eq!(cached_turn(&mut engine, 1, &leaf, 64).0, 0);
        assert_eq!(cached_turn(&mut engine, 2, &sibling, 64).0, 0);
        for (id, prompt) in [(3, &leaf), (4, &sibling)] {
            let (cached, output, _) = cached_turn(&mut engine, id, prompt, 64);
            assert_eq!(cached, 16);
            assert_eq!(output, mode_solo(prompt, 64, MTP).0);
        }
        assert_eq!(engine.prefix_cache_stats().evictions, 1);
        sibling.extend(925..945);
        assert_eq!(cached_turn(&mut engine, 5, &sibling, 64).0, 16);
        assert_eq!(cached_turn(&mut engine, 6, &sibling, 64).0, 60);
    }

    #[test]
    fn shorter_siblings_natural_end_can_be_the_learned_branch() {
        let mut engine = cache_scheduler(1, MTP, false, 1);
        let leaf = long_prompt(7, 57);
        let mut short = leaf[..21].to_vec();
        short.extend([900, 901]);
        assert_eq!(cached_turn(&mut engine, 1, &leaf, 64).0, 0);
        assert_eq!(cached_turn(&mut engine, 2, &short, 64).0, 0);
        assert_eq!(cached_turn(&mut engine, 3, &leaf, 64).0, 20);
        assert_eq!(cached_turn(&mut engine, 4, &short, 64).0, 20);
        assert_eq!(engine.prefix_cache_stats().evictions, 1);
    }

    #[test]
    fn prefix_cache_sibling_cut_is_kept_only_after_prefill_reaches_it() {
        let prompts = branch_prompts(20, 3);
        for (steps, expected) in [(3, 0), (4, 16)] {
            let mut engine = slot_scheduler(4, 3, MTP, true, 1);
            assert_eq!(cached_turn(&mut engine, 1, &prompts[0], 64).0, 0);
            assert_eq!(engine.submit(2, prompts[1].clone(), 64).unwrap(), 0);
            for _ in 0..steps {
                step_events(&mut engine);
            }
            engine.cancel(2).unwrap();
            assert_eq!(engine.backend().live_slots(), 1);
            assert_eq!(engine.capacity(), 3);
            let (cached, output, _) = cached_turn(&mut engine, 3, &prompts[2], 64);
            assert_eq!(
                (cached, output),
                (expected, mode_solo(&prompts[2], 64, MTP).0)
            );
        }
    }

    /// A source that is cancelled before its copy position leaves nothing.
    /// One cancelled in the step that took the copy leaves a whole entry.
    /// A copy that fails is skipped and the request answers as usual. A
    /// failed fork of an entry falls back to a fresh slot.
    #[test]
    fn prefix_cache_source_cancel_or_failed_copy_leaves_no_slot_and_no_broken_entry() {
        let (prompt, next) = (long_prompt(7, 22), long_prompt(7, 37));
        for (mode, overlap) in cache_modes() {
            let context = format!("{mode:?} overlap={overlap}");
            let solo_next = mode_solo(&next, 64, mode).0;

            let mut engine = cache_scheduler(2, mode, overlap, 2);
            engine.submit(1, prompt.clone(), 64).unwrap();
            for _ in 0..4 {
                step_events(&mut engine);
            }
            engine.cancel(1).unwrap();
            assert_eq!(engine.backend().live_slots(), 0, "{context}");
            assert_eq!(cached_turn(&mut engine, 2, &next, 64).0, 0, "{context}");

            let mut engine = cache_scheduler(2, mode, overlap, 2);
            engine.submit(1, prompt.clone(), 64).unwrap();
            for _ in 0..5 {
                step_events(&mut engine);
            }
            engine.cancel(1).unwrap();
            assert_eq!(engine.backend().live_slots(), 1, "{context}");
            let (cached, output, _) = cached_turn(&mut engine, 2, &next, 64);
            assert_eq!((cached, &output), (20, &solo_next), "{context}");

            let mut engine = cache_scheduler(2, mode, overlap, 2);
            engine.backend_mut().fail_fork_on_call = Some(1);
            let (_, output, rows) = cached_turn(&mut engine, 1, &prompt, 64);
            let (solo, solo_rows) = mode_solo(&prompt, 64, mode);
            assert_eq!((output, rows), (solo, solo_rows), "{context}");
            assert_eq!(engine.backend().live_slots(), 0, "{context}");
            assert_eq!(cached_turn(&mut engine, 2, &next, 64).0, 0, "{context}");
            assert_eq!(engine.backend().live_slots(), 1, "{context}");

            let mut engine = cache_scheduler(2, mode, overlap, 2);
            cached_turn(&mut engine, 1, &prompt, 64);
            engine.backend_mut().fail_fork_on_call = Some(2);
            let (cached, output, rows) = cached_turn(&mut engine, 2, &next, 64);
            assert_eq!((cached, &output), (0, &solo_next), "{context}");
            assert_eq!(rows.iter().sum::<usize>(), next.len(), "{context}");
        }
    }

    /// A failed step kills the engine: every retained slot is released
    /// with it, the requests' slots still release, and nothing is cached
    /// for whoever uses the scheduler afterwards. Here the step that
    /// fails is the one that reaches the copy position.
    #[test]
    fn prefix_cache_is_released_when_a_step_fails() {
        let (kept, prompt) = (long_prompt(8, 22), long_prompt(7, 22));
        for (mode, overlap) in cache_modes() {
            let context = format!("{mode:?} overlap={overlap}");
            let mut engine = cache_scheduler(2, mode, overlap, 2);
            cached_turn(&mut engine, 1, &kept, 64);
            assert_eq!(engine.backend().live_slots(), 1, "{context}");
            let calls = engine.backend().prefill_calls;
            engine.backend_mut().fail_prefill_on_call = Some(calls + 5);
            engine.submit(2, prompt.clone(), 64).unwrap();
            let mut events = Vec::new();
            let failed = (0..100).any(|_| engine.step(&mut events).is_err());
            assert!(failed, "{context}");
            engine.cancel(2).unwrap();
            assert_eq!(engine.backend().live_slots(), 0, "{context}");
            assert_eq!(engine.capacity(), 2, "{context}");
            engine.backend_mut().fail_prefill_on_call = None;
            let (cached, output, _) = cached_turn(&mut engine, 3, &long_prompt(8, 30), 64);
            assert_eq!(cached, 0, "{context}");
            assert_eq!(output, mode_solo(&long_prompt(8, 30), 64, mode).0);
        }
    }

    /// Shutdown and a dead worker both drop the engine, which gives the
    /// retained slots back.
    #[test]
    fn prefix_cache_slots_are_released_when_the_engine_is_dropped() {
        let released = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let mut engine = cache_scheduler(2, MTP, false, 2);
        engine.backend_mut().shared_released = Some(Arc::clone(&released));
        cached_turn(&mut engine, 1, &long_prompt(7, 22), 64);
        cached_turn(&mut engine, 2, &long_prompt(8, 22), 64);
        assert_eq!(engine.backend().live_slots(), 2);
        assert_eq!(released.load(std::sync::atomic::Ordering::Relaxed), 2);
        drop(engine);
        assert_eq!(released.load(std::sync::atomic::Ordering::Relaxed), 4);
    }

    /// A request that continues an entry arrives while another request's
    /// prefill chunk is staged: the staged step is drained before the
    /// entry is forked, and both requests answer as they do alone.
    #[test]
    fn prefix_cache_fork_at_admission_drains_a_staged_prefill_step() {
        for mode in [MTP, Mode { mtp: 0, ..MTP }] {
            let mut engine = cache_scheduler(3, mode, true, 2);
            cached_turn(&mut engine, 1, &long_prompt(7, 22), 64);
            let (other, next) = (long_prompt(50, 41), long_prompt(7, 37));
            engine.submit(2, other.clone(), 64).unwrap();
            step_events(&mut engine);
            step_events(&mut engine);
            assert!(engine.backend().prefill_staged.is_some());
            assert_eq!(engine.submit(3, next.clone(), 64).unwrap(), 20);
            assert!(engine.backend().prefill_staged.is_none());
            let mut outputs = std::collections::HashMap::new();
            run_to_idle(&mut engine, &mut outputs);
            assert_eq!(outputs[&2], mode_solo(&other, 64, mode).0, "{mode:?}");
            assert_eq!(outputs[&3], mode_solo(&next, 64, mode).0, "{mode:?}");
        }
    }

    /// Requests that continue retained prefixes while others prefill and
    /// decode, a start group among them, each answer as they do alone in
    /// every mode, and afterwards only retained slots are live. Two solo
    /// turns leave the prefixes first: under batched prefill the load's
    /// own requests share steps and leave none.
    #[test]
    fn prefix_cache_under_concurrent_load_matches_solo_runs() {
        let singles: [(usize, u64, Vec<i64>, usize); 7] = [
            (0, 1, long_prompt(7, 22), 5),
            (0, 2, vec![11, 20, 21], 6),
            (3, 3, long_prompt(9, 30), 64),
            (16, 4, long_prompt(7, 37), 64),
            (17, 5, long_prompt(50, 41), 3),
            (19, 6, long_prompt(9, 45), 1),
            (21, 7, long_prompt(7, 51), 64),
        ];
        let group = branch_prompts(13, 3);
        let group_caps = [4, 1, 3];
        for (mode, overlap) in cache_modes() {
            let context = format!("{mode:?} overlap={overlap}");
            let mut engine = cache_scheduler(8, mode, overlap, 2);
            cached_turn(&mut engine, 100, &long_prompt(7, 22), 5);
            cached_turn(&mut engine, 101, &long_prompt(9, 10), 5);
            let steps = overlap_run(&mut engine, 21, &|step, engine| {
                for (at, id, prompt, cap) in &singles {
                    if *at == step {
                        engine.submit(*id, prompt.clone(), *cap).unwrap();
                    }
                }
                if step == 6 {
                    let members = group
                        .iter()
                        .zip(group_caps)
                        .zip(10u64..)
                        .map(|((prompt, max_tokens), id)| GroupMember {
                            id,
                            prompt_ids: prompt.clone(),
                            max_tokens,
                            sampling: Sampling::GREEDY,
                            thinking: false,
                        })
                        .collect();
                    engine.submit_group(members, &[13]).unwrap();
                }
            });
            let mut outputs: std::collections::HashMap<u64, (Vec<i32>, Option<bool>)> =
                std::collections::HashMap::new();
            for event in steps.into_iter().flatten() {
                match event {
                    BatchEvent::Token { id, token } => outputs.entry(id).or_default().0.push(token),
                    BatchEvent::Finished { id, stop } => {
                        outputs.entry(id).or_default().1 = Some(stop)
                    }
                    BatchEvent::Failed { id, .. } => panic!("request {id} failed: {context}"),
                }
            }
            for (_, id, prompt, cap) in &singles {
                assert_eq!(
                    outputs[id],
                    mode_solo(prompt, *cap, mode).0,
                    "{id} {context}"
                );
            }
            for ((prompt, cap), id) in group.iter().zip(group_caps).zip(10u64..) {
                assert_eq!(
                    outputs[&id],
                    mode_solo(prompt, cap, mode).0,
                    "{id} {context}"
                );
            }
            let stats = engine.prefix_cache_stats();
            assert_eq!(stats.hits + stats.misses, 9, "{context}");
            assert!(stats.hits >= 2, "{stats:?} {context}");
            assert_eq!(engine.backend().live_slots(), 2, "{context}");
            assert_eq!(engine.capacity(), 8, "{context}");
        }
    }

    /// Start groups neither use nor feed the cache: with it on, a group's
    /// steps, prefill chunks and forks are those of the same group with
    /// it off, and no slot stays behind.
    #[test]
    fn prefix_cache_leaves_start_groups_alone() {
        for (mode, overlap) in cache_modes() {
            let run = |entries: usize| {
                let mut engine = cache_scheduler(4, mode, overlap, entries);
                let prompts = branch_prompts(23, 3);
                engine
                    .submit_group(group_of(&prompts, &[64, 1, 3]), &[23])
                    .unwrap();
                let steps = overlap_run(&mut engine, 0, &|_, _| {});
                let backend = engine.backend();
                (
                    steps,
                    backend.prefill_log.clone(),
                    backend.forks.clone(),
                    backend.live_slots(),
                    engine.prefix_cache_stats(),
                )
            };
            let with_cache = run(2);
            assert_eq!(with_cache, run(0), "{mode:?} overlap={overlap}");
            assert_eq!(with_cache.3, 0);
            assert_eq!(with_cache.4, PrefixCacheStats::default());
        }
    }

    #[test]
    fn group_prefix_cache_reuses_full_cut_for_greedy_and_seeded_groups() {
        for (mode, overlap) in cache_modes() {
            for samplings in [[Sampling::GREEDY; 3], [warm(1), warm(2), warm(3)]] {
                let mut cached = cache_scheduler(3, mode, overlap, 2).with_group_prefix_cache(true);
                let mut control = cache_scheduler(3, mode, overlap, 2);
                let mut prompts = branch_prompts(23, 3);
                for expected_cached in [0, 20] {
                    let members = || {
                        let mut members = group_of(&prompts, &[64, 1, 17]);
                        for (member, sampling) in members.iter_mut().zip(samplings) {
                            member.sampling = sampling;
                        }
                        members
                    };
                    let rows_before = cached.backend().prefill_log.len();
                    let control_rows_before = control.backend().prefill_log.len();
                    let rounds_before = cached.backend().round_accepts.len();
                    let control_rounds_before = control.backend().round_accepts.len();
                    assert_eq!(control.submit_group_cached(members(), &[23]).unwrap(), 0);
                    assert_eq!(
                        cached.submit_group_cached(members(), &[23]).unwrap(),
                        expected_cached
                    );
                    let actual = overlap_run(&mut cached, 0, &|_, _| {});
                    let expected = overlap_run(&mut control, 0, &|_, _| {});
                    assert_eq!(
                        actual.iter().find(|step| !step.is_empty()),
                        expected.iter().find(|step| !step.is_empty())
                    );
                    let events_by_member = |steps: Vec<Vec<BatchEvent>>| {
                        let mut events: Vec<_> = steps.into_iter().flatten().collect();
                        // The mock partitions MTP by slot parity, which a retained slot can shift.
                        events.sort_by_key(|event| match event {
                            BatchEvent::Token { id, .. }
                            | BatchEvent::Finished { id, .. }
                            | BatchEvent::Failed { id, .. } => *id,
                        });
                        events
                    };
                    assert_eq!(events_by_member(actual), events_by_member(expected));
                    let rows = |engine: &MockBatchedEngine, before| -> usize {
                        engine.backend().prefill_log[before..]
                            .iter()
                            .map(|log| {
                                assert!(log.1 > 0);
                                log.1
                            })
                            .sum()
                    };
                    assert_eq!(
                        rows(&cached, rows_before) + expected_cached,
                        rows(&control, control_rows_before)
                    );
                    let request_rounds = |engine: &MockBatchedEngine, before| -> usize {
                        engine.backend().round_accepts[before..]
                            .iter()
                            .map(Vec::len)
                            .sum()
                    };
                    assert_eq!(
                        request_rounds(&cached, rounds_before),
                        request_rounds(&control, control_rounds_before)
                    );
                    assert_eq!(cached.backend().retain_calls, 1);
                    assert_eq!(cached.backend().live_slots(), 1);
                    for prompt in &mut prompts {
                        prompt[23] += 100;
                    }
                }
            }
        }
    }

    fn group_turn(engine: &mut MockBatchedEngine, prompts: &[Vec<i64>], hint: usize) -> usize {
        let capacity = engine.capacity();
        let cached = engine
            .submit_group_cached(group_of(prompts, &[64; 3]), &[hint])
            .unwrap();
        assert_eq!(engine.capacity(), capacity - prompts.len());
        let mut outputs = std::collections::HashMap::new();
        run_to_idle(engine, &mut outputs);
        assert_eq!(outputs.len(), 3);
        cached
    }

    #[test]
    fn group_prefix_cache_uses_deepest_ordinary_copy_at_or_before_the_cut() {
        let mut engine = cache_scheduler(3, MTP, true, 2).with_group_prefix_cache(true);
        engine.backend_mut().slot_limit = 5;
        let prompts = branch_prompts(35, 3);
        assert_eq!(cached_turn(&mut engine, 9, &prompts[0][..17], 1).0, 0);
        assert_eq!(cached_turn(&mut engine, 9, &prompts[0][..33], 1).0, 16);

        let mark = engine.backend().prefill_log.len();
        assert_eq!(group_turn(&mut engine, &prompts, 24), 16);
        let rows: usize = engine.backend().prefill_log[mark..]
            .iter()
            .map(|log| log.1)
            .sum();
        assert_eq!(rows, (24 - 16) + 12 + 13 + 14);
        assert_eq!(engine.prefix_cache_stats().evictions, 1);
        assert_eq!(group_turn(&mut engine, &prompts, 32), 32);
        assert_eq!(group_turn(&mut engine, &prompts, 24), 24);
        assert_eq!(engine.capacity(), 3);
    }

    #[test]
    fn group_prefix_cache_requires_the_lookahead_token_in_every_member() {
        let mut engine = cache_scheduler(3, MTP, true, 2).with_group_prefix_cache(true);
        let prompts = branch_prompts(23, 3);
        assert_eq!(group_turn(&mut engine, &prompts, 23), 0);
        let mut changed = prompts.clone();
        for prompt in &mut changed {
            prompt[20] += 1;
        }
        assert_eq!(group_turn(&mut engine, &changed, 23), 0);
        let mut fork_earlier = prompts.clone();
        fork_earlier[2][20] += 2;
        assert_eq!(group_turn(&mut engine, &fork_earlier, 23), 0);
        assert_eq!(engine.backend().forks.last().unwrap().2, 16);
        assert_eq!(group_turn(&mut engine, &fork_earlier, 23), 16);
        let stats = engine.prefix_cache_stats();
        assert_eq!(group_turn(&mut engine, &prompts, 0), 0);
        assert_eq!(engine.prefix_cache_stats(), stats);
    }

    #[test]
    fn group_prefix_cache_reserves_every_member_slot_and_evicts_by_lru() {
        let mut engine = cache_scheduler(3, MTP, true, 2).with_group_prefix_cache(true);
        engine.backend_mut().slot_limit = 5;
        for (family, expected_cached, retained) in [
            (0, 0, 1),
            (1, 0, 2),
            (0, 20, 2),
            (2, 0, 2),
            (0, 20, 2),
            (1, 0, 2),
        ] {
            let mut prompts = branch_prompts(23, 3);
            for prompt in &mut prompts {
                prompt[0] += family;
            }
            assert_eq!(group_turn(&mut engine, &prompts, 23), expected_cached);
            assert_eq!(engine.backend().live_slots(), retained);
            assert_eq!(engine.capacity(), 3);
        }
        assert_eq!(engine.prefix_cache_stats().evictions, 2);

        let mut tight = cache_scheduler(3, MTP, true, 2).with_group_prefix_cache(true);
        tight.backend_mut().slot_limit = 3;
        assert_eq!(group_turn(&mut tight, &branch_prompts(23, 3), 23), 0);
        assert_eq!(tight.backend().retain_calls, 0);
        assert_eq!(tight.backend().live_slots(), 0);
        assert_eq!(tight.capacity(), 3);
    }

    #[test]
    fn group_prefix_cache_skips_packed_leader_and_drains_an_unrelated_staged_chunk_on_hit() {
        let mode = Mode {
            chunk: 50,
            batched_prefill: true,
            ..MTP
        };
        let mut engine = cache_scheduler(4, mode, true, 1).with_group_prefix_cache(true);
        engine.backend_mut().slot_limit = 5;
        let prompts = branch_prompts(54, 3);
        let other = long_prompt(6, 180);

        engine.submit(99, other.clone(), 1).unwrap();
        assert_eq!(
            engine
                .submit_group_cached(group_of(&prompts, &[64; 3]), &[54])
                .unwrap(),
            0
        );
        let mut outputs = std::collections::HashMap::new();
        run_to_idle(&mut engine, &mut outputs);
        assert_eq!(outputs.len(), 4);
        assert_eq!(engine.backend().prefill_batch_rows[0], [50, 30]);
        assert_eq!(engine.backend().retain_calls, 0);
        assert_eq!(group_turn(&mut engine, &prompts, 54), 0);
        assert_eq!(engine.backend().retain_calls, 1);

        engine.submit(99, other, 1).unwrap();
        assert!(step_events(&mut engine).is_empty());
        assert!(engine.backend().prefill_staged.is_some());
        assert_eq!(
            engine
                .submit_group_cached(group_of(&prompts, &[64; 3]), &[54])
                .unwrap(),
            50
        );
        assert!(engine.backend().prefill_staged.is_none());
        outputs.clear();
        run_to_idle(&mut engine, &mut outputs);
        assert_eq!(outputs.len(), 4);
        for (id, prompt) in (1..).zip(&prompts) {
            assert_eq!(outputs[&id], mode_solo(prompt, 64, mode).0);
        }
    }

    #[test]
    fn group_prefix_cache_recovers_from_cancellation_and_failed_copies() {
        let mut engine = cache_scheduler(3, MTP, true, 2).with_group_prefix_cache(true);
        engine.backend_mut().slot_limit = 5;
        let prompts = branch_prompts(23, 3);
        let members = || group_of(&prompts, &[64; 3]);

        assert_eq!(engine.submit_group_cached(members(), &[23]).unwrap(), 0);
        assert!(step_events(&mut engine).is_empty());
        engine.cancel(2).unwrap();
        assert_eq!(failed_ids(&step_events(&mut engine)), [1, 3]);
        assert_eq!(engine.backend().live_slots(), 0);

        engine.backend_mut().fail_fork_on_call = Some(1);
        assert_eq!(group_turn(&mut engine, &prompts, 23), 0);
        assert_eq!(engine.backend().live_slots(), 0);
        assert_eq!(engine.submit_group_cached(members(), &[23]).unwrap(), 0);
        for _ in 0..5 {
            assert!(step_events(&mut engine).is_empty());
        }
        assert_eq!(engine.backend().live_slots(), 4);
        engine.cancel(1).unwrap();
        assert_eq!(failed_ids(&step_events(&mut engine)), [2, 3]);
        assert_eq!(engine.backend().live_slots(), 1);

        assert_eq!(engine.submit_group_cached(members(), &[23]).unwrap(), 20);
        engine.cancel(3).unwrap();
        assert_eq!(failed_ids(&step_events(&mut engine)), [1, 2]);
        assert_eq!(engine.backend().live_slots(), 1);

        engine.backend_mut().fail_fork_on_call = Some(engine.backend().fork_calls + 1);
        assert_eq!(group_turn(&mut engine, &prompts, 23), 0);
        assert_eq!(engine.backend().retain_calls, 2);
        assert_eq!(engine.backend().live_slots(), 1);

        engine.backend_mut().fail_fork_on_call = Some(engine.backend().fork_calls + 3);
        assert_eq!(engine.submit_group_cached(members(), &[23]).unwrap(), 20);
        assert_eq!(
            step_events(&mut engine),
            (1..=3)
                .map(|id| BatchEvent::Failed {
                    id,
                    cancelled: false
                })
                .collect::<Vec<_>>()
        );
        assert_eq!(engine.backend().live_slots(), 1);
        assert_eq!(engine.capacity(), 3);
        assert_eq!(group_turn(&mut engine, &prompts, 23), 20);
    }

    /// With the cache off, the mixed-load scenario gives the trace it gave
    /// on the commit before the cache existed (52bd546, where these
    /// digests were recorded with this same function): every step's
    /// events, every prefill chunk and batch, every fork and MTP round.
    #[test]
    fn prefix_cache_off_keeps_the_trace_recorded_before_the_cache_existed() {
        let recorded: [u64; 12] = [
            13468355146886997493,
            13468355146886997493,
            2153938708327463805,
            2153938708327463805,
            11063840403639294626,
            11063840403639294626,
            7048147454604749526,
            7048147454604749526,
            14143561841734126102,
            14143561841734126102,
            9454231587599917498,
            9454231587599917498,
        ];
        let mut digests = Vec::new();
        for (mode, overlap) in cache_modes() {
            let mut engine = overlap_scheduler(8, mode, overlap);
            let steps = overlap_run(&mut engine, 40, &mixed_load);
            let backend = engine.backend();
            let trace = format!(
                "{steps:?}{:?}{:?}{:?}{:?}{}{}",
                backend.prefill_log,
                backend.prefill_batch_rows,
                backend.forks,
                backend.round_accepts,
                backend.admitted,
                backend.released
            );
            // FNV-1a: stable across toolchains, unlike `DefaultHasher`.
            digests.push(trace.bytes().fold(0xcbf2_9ce4_8422_2325u64, |hash, byte| {
                (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3)
            }));
        }
        assert_eq!(digests, recorded);
    }

    /// With the default slot count, start groups and the prefix cache
    /// schedule as they did on the commit before the slot count was a
    /// runtime choice (a3fef96, where these digests were recorded with
    /// this same function).
    #[test]
    fn default_slots_keep_the_group_and_cache_trace_recorded_before_slots_were_a_choice() {
        let recorded: [u64; 12] = [
            11907586978236347951,
            11907586978236347951,
            8605899029861828174,
            8605899029861828174,
            15924820523215398766,
            15924820523215398766,
            1143603388845067070,
            1143603388845067070,
            13034974273810858458,
            13034974273810858458,
            14066637170827267026,
            14066637170827267026,
        ];
        let mut digests = Vec::new();
        for (mode, overlap) in cache_modes() {
            let mut engine = cache_scheduler(8, mode, overlap, 4);
            let steps = overlap_run(&mut engine, 40, &mixed_load);
            let capacity = engine.capacity();
            let stats = engine.prefix_cache_stats();
            let backend = engine.backend();
            let trace = format!(
                "{steps:?}{:?}{:?}{:?}{:?}{}{}{}{}{capacity}{stats:?}",
                backend.prefill_log,
                backend.prefill_batch_rows,
                backend.forks,
                backend.round_accepts,
                backend.admitted,
                backend.released,
                backend.retain_calls,
                backend.live_slots(),
            );
            digests.push(trace.bytes().fold(0xcbf2_9ce4_8422_2325u64, |hash, byte| {
                (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3)
            }));
        }
        assert_eq!(digests, recorded);
    }

    /// A scheduler over a backend with `slots` slots instead of sixteen.
    fn slot_scheduler(
        slots: usize,
        max_batch: usize,
        mode: Mode,
        overlap: bool,
        entries: usize,
    ) -> MockBatchedEngine {
        let mut engine = cache_scheduler(max_batch, mode, overlap, entries);
        engine.backend_mut().slot_limit = slots;
        engine
    }

    /// Four slots, three requests and one cached prefix (what `sm80-serve`
    /// accepts for `--slots 4`): the cache keeps its entry, three requests
    /// are admitted together, a fourth is not, and every reply equals the
    /// solo reply. The fake refuses a fifth live slot, so finishing at all
    /// shows the scheduler never asked for one.
    #[test]
    fn four_slots_admit_max_batch_beside_a_full_prefix_cache() {
        for (mode, overlap) in cache_modes() {
            let mut engine = slot_scheduler(4, 3, mode, overlap, 1);
            cached_turn(&mut engine, 100, &long_prompt(7, 22), 64);
            assert_eq!(engine.backend().live_slots(), 1);
            assert_eq!(engine.capacity(), 3);
            let prompts = [long_prompt(7, 30), long_prompt(8, 27), long_prompt(20, 9)];
            for (prompt, id) in prompts.iter().zip(1u64..) {
                let cached = engine.submit(id, prompt.clone(), 64).unwrap();
                assert_eq!(cached, if id == 1 { 20 } else { 0 }, "{mode:?}");
            }
            assert_eq!(engine.capacity(), 0);
            assert_eq!(engine.submit(99, vec![5, 6], 4).unwrap_err().status, 500);
            let mut outputs = std::collections::HashMap::new();
            run_to_idle(&mut engine, &mut outputs);
            for (prompt, id) in prompts.iter().zip(1u64..) {
                assert_eq!(outputs[&id], mode_solo(prompt, 64, mode).0, "{id} {mode:?}");
            }
            assert_eq!(engine.backend().live_slots(), 1, "{mode:?} {overlap}");
            assert_eq!(engine.capacity(), 3);
        }
    }

    /// Built past `sm80-serve`'s check (four requests and two entries do
    /// not fit four slots), the scheduler still counts entries against the
    /// backend's slots: two entries leave room for two requests, not four.
    #[test]
    fn four_slots_count_cache_entries_against_capacity() {
        let mut engine = slot_scheduler(4, 4, MTP, false, 2);
        assert_eq!(engine.capacity(), 4);
        cached_turn(&mut engine, 100, &long_prompt(7, 22), 64);
        cached_turn(&mut engine, 101, &long_prompt(8, 22), 64);
        assert_eq!(engine.backend().live_slots(), 2);
        assert_eq!(engine.capacity(), 2);
        let prompts = [long_prompt(20, 9), long_prompt(21, 9)];
        for (prompt, id) in prompts.iter().zip(1u64..) {
            engine.submit(id, prompt.clone(), 64).unwrap();
        }
        assert_eq!(engine.capacity(), 0);
        assert_eq!(engine.submit(99, vec![5, 6], 4).unwrap_err().status, 500);
        let mut outputs = std::collections::HashMap::new();
        run_to_idle(&mut engine, &mut outputs);
        for (prompt, id) in prompts.iter().zip(1u64..) {
            assert_eq!(outputs[&id], mode_solo(prompt, 64, MTP).0, "{id}");
        }
    }

    /// With all four slots held by requests no copy is taken; the same
    /// prompt alone leaves one. At the cache limit a new prompt evicts the
    /// oldest entry and gives its slot back, so live slots stay at the
    /// limit.
    #[test]
    fn four_slots_skip_a_copy_without_a_spare_slot_and_evict_at_the_limit() {
        let mut engine = slot_scheduler(4, 4, MTP, false, 1);
        let prompts: Vec<_> = (0..4).map(|at| long_prompt(20 + at, 10)).collect();
        for (prompt, id) in prompts.iter().zip(1u64..) {
            engine.submit(id, prompt.clone(), 64).unwrap();
        }
        // Two steps take the first request to its copy position, 8.
        let mut events = Vec::new();
        engine.step(&mut events).unwrap();
        engine.step(&mut events).unwrap();
        assert_eq!(engine.backend().prefill_log, [(0, 4), (0, 4)]);
        assert_eq!(engine.backend().fork_calls, 0);
        assert_eq!(engine.backend().live_slots(), 4);
        let mut outputs = std::collections::HashMap::new();
        for event in events {
            if let BatchEvent::Token { id, token } = event {
                outputs
                    .entry(id)
                    .or_insert((Vec::new(), None))
                    .0
                    .push(token);
            }
        }
        run_to_idle(&mut engine, &mut outputs);
        for (prompt, id) in prompts.iter().zip(1u64..) {
            assert_eq!(outputs[&id], mode_solo(prompt, 64, MTP).0, "{id}");
        }
        // Requests that reached their copy position after another had
        // finished left a copy; the cache keeps the one entry it allows.
        assert_eq!(engine.backend().live_slots(), 1);
        let mut engine = slot_scheduler(4, 4, MTP, false, 1);
        assert_eq!(cached_turn(&mut engine, 50, &prompts[0], 64).0, 0);
        assert_eq!(cached_turn(&mut engine, 51, &prompts[0], 64).0, 8);
        assert_eq!(engine.backend().live_slots(), 1);

        let mut engine = slot_scheduler(4, 2, MTP, false, 2);
        for (turn, first) in [7, 8, 9].into_iter().enumerate() {
            cached_turn(&mut engine, 100 + turn as u64, &long_prompt(first, 22), 64);
            assert_eq!(engine.backend().live_slots(), (turn + 1).min(2));
        }
        assert_eq!(engine.prefix_cache_stats().evictions, 1);
        assert_eq!(engine.capacity(), 2);
        // The evicted prompt misses; the two kept ones hit.
        assert_eq!(cached_turn(&mut engine, 200, &long_prompt(8, 26), 64).0, 20);
        assert_eq!(cached_turn(&mut engine, 201, &long_prompt(9, 26), 64).0, 20);
        assert_eq!(cached_turn(&mut engine, 202, &long_prompt(7, 26), 64).0, 0);
    }

    /// A start group is admitted against the backend's slots: four members
    /// fit four slots, and with one slot held by a cached prefix a group
    /// of four is refused whole while a group of three runs.
    #[test]
    fn four_slots_bound_start_group_admission() {
        let prompts = branch_prompts(23, 4);
        let run = |engine: &mut MockBatchedEngine, count: usize| {
            engine
                .submit_group(group_of(&prompts[..count], &vec![64; count]), &[23])
                .unwrap();
            assert_eq!(engine.capacity(), 0, "the group takes every slot left");
            let mut outputs = std::collections::HashMap::new();
            run_to_idle(engine, &mut outputs);
            for (prompt, id) in prompts[..count].iter().zip(1u64..) {
                assert_eq!(outputs[&id], mode_solo(prompt, 64, MTP).0, "{id}");
            }
        };
        let mut engine = slot_scheduler(4, 4, MTP, false, 0);
        run(&mut engine, 4);
        assert_eq!(engine.backend().live_slots(), 0);

        let mut engine = slot_scheduler(4, 4, MTP, false, 1);
        cached_turn(&mut engine, 100, &long_prompt(7, 22), 64);
        assert_eq!(engine.capacity(), 3);
        let admitted = engine.backend().admitted;
        assert!(
            engine
                .submit_group(group_of(&prompts, &[64; 4]), &[23])
                .is_err()
        );
        assert_eq!(
            engine.backend().admitted,
            admitted,
            "refused before any slot"
        );
        assert_eq!(engine.capacity(), 3);
        run(&mut engine, 3);
        assert_eq!(engine.backend().live_slots(), 1);
    }

    fn warm(seed: u64) -> Sampling {
        Sampling {
            temperature: 1.0,
            seed,
            ..Sampling::GREEDY
        }
    }

    /// Every scheduling mode the sampled paths run through: plain decode,
    /// MTP, pipelined MTP, each with serial, batched and overlapped prefill.
    fn sampling_modes() -> Vec<(Mode, bool)> {
        let mut modes = Vec::new();
        for (mtp, pipeline) in [(0, false), (4, false), (4, true)] {
            for (batched_prefill, overlap) in [(false, false), (true, false), (true, true)] {
                let mode = Mode {
                    chunk: 4,
                    mtp,
                    pipeline,
                    batched_prefill,
                };
                modes.push((mode, overlap));
            }
        }
        modes
    }

    fn sampled_solo(prompt: &[i64], sampling: Sampling, mode: Mode, overlap: bool) -> Vec<i32> {
        let mut engine = overlap_scheduler(1, mode, overlap);
        engine
            .submit_sampled(1, prompt.to_vec(), 64, sampling)
            .unwrap();
        let mut outputs = std::collections::HashMap::new();
        run_to_idle(&mut engine, &mut outputs);
        assert_eq!(engine.backend().live_slots(), 0);
        outputs.remove(&1).expect("solo output").0
    }

    /// `sampled_solo` on a backend with `--draft-sampling`.
    fn drafted_scheduler(max_batch: usize, mode: Mode, overlap: bool) -> MockBatchedEngine {
        let mut engine = overlap_scheduler(max_batch, mode, overlap);
        engine.backend_mut().draft_sampling = true;
        engine
    }

    fn drafted_solo(prompt: &[i64], sampling: Sampling, mode: Mode, overlap: bool) -> Vec<i32> {
        let mut engine = drafted_scheduler(1, mode, overlap);
        engine
            .submit_sampled(1, prompt.to_vec(), 64, sampling)
            .unwrap();
        let mut outputs = std::collections::HashMap::new();
        run_to_idle(&mut engine, &mut outputs);
        assert_eq!(engine.backend().live_slots(), 0);
        outputs.remove(&1).expect("solo output").0
    }

    /// Without `--draft-sampling` a seeded reply is the one it was before
    /// the flag existed: these were recorded on main at 25dd519.
    #[test]
    fn seeded_replies_without_draft_sampling_are_the_ones_from_before_it() {
        let short = branch_prompts(9, 1).remove(0);
        let long = branch_prompts(23, 1).remove(0);
        let recorded = [
            (1, [52, 51, 55, 46, 97, 256], [79, 58, 60, 86, 50, 256]),
            (2, [51, 51, 53, 46, 97, 256], [80, 56, 59, 86, 49, 256]),
            (7, [53, 50, 55, 47, 97, 256], [80, 58, 59, 86, 49, 256]),
        ];
        for (mode, overlap) in sampling_modes() {
            for (seed, short_reply, long_reply) in recorded {
                let says = format!("{mode:?} overlap={overlap} seed={seed}");
                assert_eq!(
                    sampled_solo(&short, warm(seed), mode, overlap),
                    short_reply,
                    "{says}"
                );
                assert_eq!(
                    sampled_solo(&long, warm(seed), mode, overlap),
                    long_reply,
                    "{says}"
                );
            }
        }
    }

    /// With `--draft-sampling` a sampled reply is still a function of its
    /// prompt and seed: the same alone, repeated, and beside other requests
    /// in every mode, each token one the target can draw at its position.
    /// The drafts are really drawn (the replies differ from the flag-off
    /// ones where a mode drafts), and greedy requests keep their replies.
    #[test]
    fn drawn_drafts_give_a_seeded_reply_alone_repeated_and_beside_others() {
        let prompts = branch_prompts(9, 2);
        for (mode, overlap) in sampling_modes() {
            let says = format!("{mode:?} overlap={overlap}");
            let greedy = mode_solo(&prompts[0], 64, mode).0.0;
            let solo: Vec<Vec<i32>> = (0..8)
                .map(|seed| drafted_solo(&prompts[0], warm(seed), mode, overlap))
                .collect();
            for (seed, reply) in (0..).zip(&solo) {
                assert_eq!(
                    *reply,
                    drafted_solo(&prompts[0], warm(seed), mode, overlap),
                    "{says}: seed {seed} repeated"
                );
                assert_eq!(reply.len(), greedy.len(), "{says}");
                assert!(
                    reply
                        .iter()
                        .zip(&greedy)
                        .all(|(token, greedy)| (0..3).contains(&(token - greedy))),
                    "{says}: {reply:?} is outside the target's candidates"
                );
            }
            let plain: Vec<Vec<i32>> = (0..8)
                .map(|seed| sampled_solo(&prompts[0], warm(seed), mode, overlap))
                .collect();
            assert_eq!(solo != plain, mode.mtp > 0, "{says}: drafts are drawn");

            let mut engine = drafted_scheduler(5, mode, overlap);
            engine.submit(1, prompts[1].clone(), 64).unwrap();
            for (id, seed) in [(2, 1), (3, 2), (4, 1)] {
                engine
                    .submit_sampled(id, prompts[0].clone(), 64, warm(seed))
                    .unwrap();
            }
            engine.submit(5, prompts[0].clone(), 64).unwrap();
            let mut outputs = std::collections::HashMap::new();
            run_to_idle(&mut engine, &mut outputs);
            assert_eq!(outputs[&2].0, solo[1], "{says}");
            assert_eq!(outputs[&3].0, solo[2], "{says}");
            assert_eq!(outputs[&4].0, solo[1], "{says}: same seed, same reply");
            assert_eq!(outputs[&5].0, greedy, "{says}: greedy beside sampled");
            assert_eq!(
                outputs[&1].0,
                mode_solo(&prompts[1], 64, mode).0.0,
                "{says}"
            );
            assert_eq!(engine.backend().live_slots(), 0, "{says}");
        }
    }

    /// With `--draft-sampling`, start-group members, a prefix-cache hit and
    /// a request that follows a cancelled one all reply as they do alone:
    /// no proposal outlives its request or crosses to another.
    #[test]
    fn drawn_drafts_keep_start_groups_cache_hits_and_cancels_clean() {
        for (mode, overlap) in sampling_modes() {
            if mode.mtp == 0 {
                continue;
            }
            let says = format!("{mode:?} overlap={overlap}");
            let prompts = branch_prompts(23, 3);
            let samplings = [warm(1), Sampling::GREEDY, warm(2)];
            let mut members = group_of(&prompts, &[64, 64, 64]);
            for (member, sampling) in members.iter_mut().zip(samplings) {
                member.sampling = sampling;
            }
            let mut engine = drafted_scheduler(3, mode, overlap);
            engine.submit_group(members, &[23]).unwrap();
            let mut outputs = std::collections::HashMap::new();
            run_to_idle(&mut engine, &mut outputs);
            assert_eq!(engine.backend().fork_calls, 2, "{says}");
            for (index, (prompt, sampling)) in prompts.iter().zip(samplings).enumerate() {
                assert_eq!(
                    outputs[&(index as u64 + 1)].0,
                    drafted_solo(prompt, sampling, mode, overlap),
                    "{says}: member {index}"
                );
            }
            assert_eq!(engine.backend().live_slots(), 0, "{says}");

            // The same prompt twice: the second forks the retained prefix.
            let mut engine = drafted_scheduler(2, mode, overlap).with_prefix_cache(1);
            let alone = drafted_solo(&prompts[0], warm(7), mode, overlap);
            for id in [1, 2] {
                let cached = engine
                    .submit_sampled(id, prompts[0].clone(), 64, warm(7))
                    .unwrap();
                assert_eq!(cached > 0, id == 2, "{says}");
                let mut outputs = std::collections::HashMap::new();
                run_to_idle(&mut engine, &mut outputs);
                assert_eq!(outputs[&id].0, alone, "{says}: request {id}");
            }

            // A request cancelled at any point, then its seed again.
            let again = drafted_solo(&prompts[0], warm(3), mode, overlap);
            for steps in 0..8 {
                let mut engine = drafted_scheduler(2, mode, overlap);
                for (id, seed) in [(1, 3), (2, 4)] {
                    engine
                        .submit_sampled(id, prompts[0].clone(), 64, warm(seed))
                        .unwrap();
                }
                let mut events = Vec::new();
                for _ in 0..steps {
                    engine.step(&mut events).unwrap();
                }
                engine.cancel(1).unwrap();
                let mut outputs = std::collections::HashMap::new();
                run_to_idle(&mut engine, &mut outputs);
                assert_eq!(engine.backend().live_slots(), 0, "{says} {steps}");
                if steps == 0 {
                    assert_eq!(
                        outputs[&2].0,
                        drafted_solo(&prompts[0], warm(4), mode, overlap),
                        "{says}: the survivor is unaffected"
                    );
                }
                engine
                    .submit_sampled(3, prompts[0].clone(), 64, warm(3))
                    .unwrap();
                let mut outputs = std::collections::HashMap::new();
                run_to_idle(&mut engine, &mut outputs);
                assert_eq!(outputs[&3].0, again, "{says}: after a cancel at {steps}");
                let backend = engine.backend();
                assert_eq!(backend.released, backend.admitted + backend.fork_calls);
            }
        }
    }

    /// A sampled reply is a function of its prompt and seed: the same alone
    /// and beside other requests in every mode, different for other seeds,
    /// and a greedy request beside sampled ones gets its greedy reply.
    #[test]
    fn sampled_reply_depends_on_its_seed_and_not_on_its_neighbours() {
        let prompts = branch_prompts(9, 2);
        for (mode, overlap) in sampling_modes() {
            let says = format!("{mode:?} overlap={overlap}");
            let greedy = sampled_solo(&prompts[0], Sampling::GREEDY, mode, overlap);
            assert_eq!(greedy, mode_solo(&prompts[0], 64, mode).0.0, "{says}");
            let solo: Vec<Vec<i32>> = (0..8)
                .map(|seed| sampled_solo(&prompts[0], warm(seed), mode, overlap))
                .collect();
            let mut distinct = solo.clone();
            distinct.sort();
            distinct.dedup();
            assert!(distinct.len() >= 4, "{says}: 8 seeds gave {distinct:?}");
            assert!(solo.iter().all(|reply| reply.len() == greedy.len()));

            let mut engine = overlap_scheduler(5, mode, overlap);
            engine.submit(1, prompts[1].clone(), 64).unwrap();
            for (id, seed) in [(2, 1), (3, 2), (4, 1)] {
                engine
                    .submit_sampled(id, prompts[0].clone(), 64, warm(seed))
                    .unwrap();
            }
            engine.submit(5, prompts[0].clone(), 64).unwrap();
            let mut outputs = std::collections::HashMap::new();
            run_to_idle(&mut engine, &mut outputs);
            assert_eq!(outputs[&2].0, solo[1], "{says}");
            assert_eq!(outputs[&3].0, solo[2], "{says}");
            assert_eq!(outputs[&4].0, solo[1], "{says}: same seed, same reply");
            assert_eq!(outputs[&5].0, greedy, "{says}: greedy beside sampled");
            assert_eq!(
                outputs[&1].0,
                mode_solo(&prompts[1], 64, mode).0.0,
                "{says}"
            );
            let backend = engine.backend();
            assert_eq!(backend.live_slots(), 0, "{says}");
            let sampled = backend
                .finished_slots
                .iter()
                .filter(|slot| slot.sampling.is_some())
                .count();
            assert_eq!(sampled, 3, "{says}: only the sampled requests' slots");
        }
    }

    /// Start-group members fork the owner's prefix but sample with their
    /// own options, and a prefix-cache hit changes nothing: the reply is
    /// keyed by position, not by how the slot reached it.
    #[test]
    fn sampled_start_group_and_prefix_cache_replies_match_solo() {
        for (mode, overlap) in sampling_modes() {
            let says = format!("{mode:?} overlap={overlap}");
            let prompts = branch_prompts(23, 3);
            let samplings = [warm(1), Sampling::GREEDY, warm(2)];
            let mut members = group_of(&prompts, &[64, 64, 64]);
            for (member, sampling) in members.iter_mut().zip(samplings) {
                member.sampling = sampling;
            }
            let mut engine = overlap_scheduler(3, mode, overlap);
            engine.submit_group(members, &[23]).unwrap();
            let mut outputs = std::collections::HashMap::new();
            run_to_idle(&mut engine, &mut outputs);
            assert_eq!(engine.backend().fork_calls, 2, "{says}");
            for (index, (prompt, sampling)) in prompts.iter().zip(samplings).enumerate() {
                assert_eq!(
                    outputs[&(index as u64 + 1)].0,
                    sampled_solo(prompt, sampling, mode, overlap),
                    "{says}: member {index}"
                );
            }
            assert_eq!(engine.backend().live_slots(), 0, "{says}");

            // The same prompt twice: the second forks the retained prefix.
            let mut engine = overlap_scheduler(2, mode, overlap).with_prefix_cache(1);
            let mut replies = Vec::new();
            for id in [1, 2] {
                let cached = engine
                    .submit_sampled(id, prompts[0].clone(), 64, warm(7))
                    .unwrap();
                assert_eq!(cached > 0, id == 2, "{says}");
                let mut outputs = std::collections::HashMap::new();
                run_to_idle(&mut engine, &mut outputs);
                replies.push(outputs.remove(&id).unwrap().0);
            }
            assert_eq!(replies[0], replies[1], "{says}: cache hit");
            assert_eq!(
                replies[0],
                sampled_solo(&prompts[0], warm(7), mode, overlap),
                "{says}"
            );
            // A greedy request forking the sampled request's prefix is greedy.
            engine.submit(3, prompts[0].clone(), 64).unwrap();
            let mut outputs = std::collections::HashMap::new();
            run_to_idle(&mut engine, &mut outputs);
            assert_eq!(
                outputs[&3].0,
                mode_solo(&prompts[0], 64, mode).0.0,
                "{says}"
            );
        }
    }

    /// A cancelled sampled request returns its slot at every point of its
    /// life, and a backend that refuses the options leaks none.
    #[test]
    fn sampled_cancel_and_refused_options_leak_no_slot() {
        let prompt = branch_prompts(9, 1).remove(0);
        for (mode, overlap) in sampling_modes() {
            for steps in 0..8 {
                let mut engine = overlap_scheduler(2, mode, overlap);
                engine
                    .submit_sampled(1, prompt.clone(), 64, warm(3))
                    .unwrap();
                engine
                    .submit_sampled(2, prompt.clone(), 64, warm(4))
                    .unwrap();
                let mut events = Vec::new();
                for _ in 0..steps {
                    engine.step(&mut events).unwrap();
                }
                engine.cancel(1).unwrap();
                let mut outputs = std::collections::HashMap::new();
                run_to_idle(&mut engine, &mut outputs);
                let backend = engine.backend();
                assert_eq!(backend.live_slots(), 0, "{mode:?} {steps}");
                assert_eq!(backend.released, backend.admitted + backend.fork_calls);
                if steps == 0 {
                    assert_eq!(
                        outputs[&2].0,
                        sampled_solo(&prompt, warm(4), mode, overlap),
                        "the survivor is unaffected"
                    );
                }
            }
            let mut engine = overlap_scheduler(3, mode, overlap);
            engine.backend_mut().refuse_sampling = true;
            let error = engine
                .submit_sampled(1, prompt.clone(), 64, warm(3))
                .unwrap_err();
            assert!(error.message.contains("sampling failure"), "{error:?}");
            assert_eq!(engine.backend().live_slots(), 0);
            assert!(engine.is_idle());
            // A group whose member is refused fails as a whole, with no slot held.
            let prompts = branch_prompts(23, 2);
            let mut members = group_of(&prompts, &[64, 64]);
            members[1].sampling = warm(5);
            let mut events = Vec::new();
            engine.submit_group(members, &[23]).unwrap();
            for _ in 0..64 {
                engine.step(&mut events).unwrap();
            }
            assert!(
                events
                    .iter()
                    .any(|event| matches!(event, BatchEvent::Failed { id: 2, .. })),
                "{mode:?}"
            );
            assert_eq!(engine.backend().live_slots(), 0, "{mode:?}");
            assert!(engine.is_idle());
        }
    }

    /// The tool-call header's ids in the mock tokenizer's vocabulary.
    const HEADER: HeaderIds = HeaderIds {
        tool_call: 262,
        newline: 10,
        lt: 60,
        function: 264,
        gt: 62,
    };
    const NEWLINE: i32 = 10;
    /// What the model wrote instead of the newline in the measured fault: `<`.
    const BAD: i32 = 60;

    /// A scripted reply: each token as its candidates, most likely first.
    type Script = Vec<Vec<i32>>;

    fn spell(script: &mut Script, text: &str) {
        script.extend(text.bytes().map(|byte| vec![i32::from(byte)]));
    }

    /// A reply that calls `name` with one `command` parameter, and the
    /// index of the token after the header, whose candidates are `after`.
    /// `opening` is the block's first token, or its text spelled out. With
    /// `prelude` two drawn letters come first, and the value's first two
    /// letters are drawn in any case; every other token has one candidate.
    /// The value holds a `>` that no newline follows.
    fn call_script(
        opening: &[Vec<i32>],
        prelude: bool,
        name: &str,
        after: &[i32],
    ) -> (Script, usize) {
        let mut script = Script::new();
        if prelude {
            script.extend([vec![111, 97, 101], vec![107, 104, 121]]);
        }
        script.extend(opening.iter().cloned());
        script.extend([vec![NEWLINE], vec![BAD], vec![HEADER.function as i32]]);
        spell(&mut script, &format!("={name}>"));
        let at = script.len();
        script.push(after.to_vec());
        spell(&mut script, "<parameter=command>\n");
        script.extend([vec![108, 109, 110], vec![115, 116, 117]]);
        spell(&mut script, ">f\n</parameter>\n</function>\n");
        script.push(vec![263]);
        (script, at)
    }

    fn real_call(prelude: bool, name: &str, after: &[i32]) -> (Script, usize) {
        call_script(&[vec![HEADER.tool_call as i32]], prelude, name, after)
    }

    struct HeaderRun {
        reply: Vec<i32>,
        /// Tokens the rule replaced.
        fired: u64,
        /// The request's accepted drafts, round by round.
        accepts: Vec<usize>,
    }

    /// One request with `prompt` beside an ordinary greedy neighbour.
    fn header_run_prompt(
        (mode, overlap, draft_sampling): (Mode, bool, bool),
        sampling: Sampling,
        prompt: Vec<i64>,
        max_tokens: usize,
        rule: bool,
    ) -> HeaderRun {
        let mut engine = overlap_scheduler(2, mode, overlap)
            .with_tool_call_header_newline(rule.then_some(HEADER));
        engine.backend_mut().draft_sampling = draft_sampling;
        engine
            .submit_sampled(1, prompt.clone(), max_tokens, sampling)
            .unwrap();
        engine.submit(2, vec![5, 6, 7], 64).unwrap();
        let mut outputs = std::collections::HashMap::new();
        run_to_idle(&mut engine, &mut outputs);
        assert_eq!(engine.backend().live_slots(), 0);
        assert_eq!(outputs[&2], mode_solo(&[5, 6, 7], 64, mode).0, "neighbour");
        let slot = engine
            .backend()
            .finished_slots
            .iter()
            .find(|slot| slot.prompt == prompt)
            .expect("the request's slot");
        HeaderRun {
            reply: outputs.remove(&1).expect("the request's reply").0,
            fired: engine.tool_call_header_newlines(),
            accepts: slot.accepts.clone(),
        }
    }

    fn header_run(
        how: (Mode, bool, bool),
        sampling: Sampling,
        script: &Script,
        rule: bool,
    ) -> HeaderRun {
        let reply: Vec<&[i32]> = script.iter().map(Vec::as_slice).collect();
        let prompt = FakeBatchBackend::scripted_prompt(&reply);
        header_run_prompt(how, sampling, prompt, 256, rule)
    }

    /// The tool call the HTTP layer would return for a reply.
    fn parsed_call(reply: &[i32]) -> Option<super::super::tool_calls::ToolCall> {
        use super::super::tokenizer::{MockTokenizer, Tokenizer};
        use super::super::tool_calls::{Piece, ToolCallStream};
        let text = MockTokenizer::default().decode(reply).unwrap();
        let mut stream = ToolCallStream::new(Vec::new());
        let mut pieces = stream.push(&text);
        pieces.extend(stream.finish());
        pieces.into_iter().find_map(|piece| match piece {
            Piece::Call(call) => Some(call),
            Piece::Content(_) => None,
        })
    }

    /// Runs `script` with the rule off and on. The two replies agree up
    /// to the token after the header. Where the model wrote the newline
    /// itself they are one reply, drawn tokens included. Where it did not,
    /// the rule's reply has the newline there and parses as a call, the
    /// other does not parse, and every token behind is the same again
    /// (no draw moved) unless drafts are drawn, where a token's draw
    /// depends on the round it falls in. Returns (off, on).
    fn header_pair(
        how: (Mode, bool, bool),
        sampling: Sampling,
        script: &Script,
        at: usize,
    ) -> (HeaderRun, HeaderRun) {
        let says = format!("{how:?} {sampling:?} at {at}");
        let off = header_run(how, sampling, script, false);
        let on = header_run(how, sampling, script, true);
        assert_eq!(off.fired, 0, "{says}");
        assert_eq!(off.reply.len(), script.len() + 1, "{says}");
        assert_eq!(on.reply[..at], off.reply[..at], "{says}");
        if off.reply[at] == NEWLINE {
            assert_eq!(on.reply, off.reply, "{says}: the model's own newline");
            assert_eq!(on.fired, 0, "{says}");
            return (off, on);
        }
        assert_eq!(on.reply[at], NEWLINE, "{says}");
        assert_eq!(on.fired, 1, "{says}");
        assert_eq!(on.reply.len(), off.reply.len(), "{says}");
        if how.2 {
            for (token, candidates) in on.reply[at + 1..].iter().zip(&script[at + 1..]) {
                assert!(candidates.contains(token), "{says}: {token}");
            }
        } else {
            assert_eq!(on.reply[at + 1..], off.reply[at + 1..], "{says}");
        }
        assert_eq!(parsed_call(&off.reply), None, "{says}: the fault");
        let call = parsed_call(&on.reply).unwrap_or_else(|| panic!("{says}: no call parsed"));
        let arguments: Value = serde_json::from_str(&call.arguments).unwrap();
        let value = arguments["command"].as_str().expect("the command");
        assert!(value.len() == 4 && value.ends_with(">f"), "{says}: {value}");
        (off, on)
    }

    /// Every scheduling mode, with drawn drafts where the mode drafts.
    fn header_modes(sampled: bool) -> Vec<(Mode, bool, bool)> {
        let mut modes = Vec::new();
        for (mode, overlap) in sampling_modes() {
            modes.push((mode, overlap, false));
            if sampled && mode.mtp > 0 {
                modes.push((mode, overlap, true));
            }
        }
        modes
    }

    #[test]
    fn header_newline_replaces_the_token_after_the_header_in_every_mode() {
        for prelude in [false, true] {
            let (script, at) = real_call(prelude, "bash", &[BAD]);
            let greedy: Vec<i32> = script.iter().map(|candidates| candidates[0]).collect();
            for how in header_modes(false) {
                let (off, on) = header_pair(how, Sampling::GREEDY, &script, at);
                assert_eq!(off.reply[..script.len()], greedy, "{how:?}");
                assert_eq!(off.reply[script.len()], super::super::tokenizer::MOCK_EOS);
                let mut fixed = greedy.clone();
                fixed[at] = NEWLINE;
                assert_eq!(on.reply[..script.len()], fixed, "{how:?}");
                let call = parsed_call(&on.reply).unwrap();
                assert_eq!(call.name, "bash");
                assert_eq!(call.arguments, r#"{"command":"ls>f"}"#);
            }
            for how in header_modes(true) {
                for seed in 0..6 {
                    let (_, on) = header_pair(how, warm(seed), &script, at);
                    assert_eq!(on.fired, 1, "{how:?} seed {seed}");
                }
            }
        }
    }

    /// The header ends on each row of a verify step in turn, the bonus
    /// row included, so it is split between steps at every place. A draft
    /// at the forced row is accepted when it is the newline, with the
    /// rows behind it, and rejected when it is the model's own token.
    #[test]
    fn header_newline_accepts_only_a_newline_draft_at_the_forced_row() {
        let mut rows = Vec::new();
        for pipeline in [false, true] {
            let mode = Mode {
                chunk: 4,
                mtp: 4,
                pipeline,
                batched_prefill: false,
            };
            let how = (mode, false, false);
            for name in ["b", "ba", "bas", "bash", "bashx"] {
                // The reply's token `at` is row `row` of round `round`: the prefill
                // gives token 0 and a round whose drafts all hold gives five more.
                let at = 4 + name.len() + 2;
                let (round, row) = ((at - 1) / 5, (at - 1) % 5);
                rows.push(row);
                // The scripted drafter proposes a token's last candidate.
                let (script, script_at) = real_call(false, name, &[BAD]);
                assert_eq!(script_at, at);
                let (off, on) = header_pair(how, Sampling::GREEDY, &script, at);
                assert_eq!(
                    off.accepts[round], 4,
                    "{name}: the model's own token drafted"
                );
                assert_eq!(
                    on.accepts[round],
                    row.min(4),
                    "{name}: that draft at a forced row"
                );
                assert_eq!(on.reply.len(), off.reply.len());
                let (script, _) = real_call(false, name, &[BAD, NEWLINE]);
                let (off, on) = header_pair(how, Sampling::GREEDY, &script, at);
                assert_eq!(
                    off.accepts[round],
                    row.min(4),
                    "{name}: a newline draft, rule off"
                );
                assert_eq!(
                    on.accepts[round], 4,
                    "{name}: a newline draft at a forced row"
                );
                assert!(on.accepts.len() <= off.accepts.len());
            }
        }
        rows.sort();
        rows.dedup();
        assert_eq!(rows, [0, 1, 2, 3, 4]);
    }

    /// The token after the header is drawn between the newline and `<`:
    /// each seed takes one branch of `header_pair`, with plain and with
    /// drawn drafts, and both branches occur.
    #[test]
    fn header_newline_leaves_a_sampled_reply_with_its_own_newline_alone() {
        for after in [[NEWLINE, BAD], [BAD, NEWLINE]] {
            let (script, at) = real_call(true, "bash", &after);
            let (mut own, mut replaced) = (0, 0);
            for how in header_modes(true) {
                for seed in 0..10 {
                    let (off, on) = header_pair(how, warm(seed), &script, at);
                    if on.fired == 0 {
                        own += 1;
                        assert_eq!(on.accepts, off.accepts, "{how:?} seed {seed}");
                    } else {
                        replaced += 1;
                    }
                }
            }
            assert!(
                own > 20 && replaced > 20,
                "{after:?}: {own} own, {replaced} replaced"
            );
        }
        // A reply whose only candidate there is the newline, greedy and sampled.
        let (script, at) = real_call(true, "bash", &[NEWLINE]);
        for how in header_modes(true) {
            for sampling in [Sampling::GREEDY, warm(3), warm(4)] {
                let (off, on) = header_pair(how, sampling, &script, at);
                assert_eq!((on.fired, &on.reply), (0, &off.reply));
                assert!(parsed_call(&on.reply).is_some());
            }
        }
    }

    #[test]
    fn header_newline_needs_the_real_token_in_the_reply_itself() {
        // `<tool_call>` quoted as text, then the same header and the same fault.
        let mut quoted = Script::new();
        spell(&mut quoted, "<tool_call>");
        let (script, at) = call_script(&quoted, false, "bash", &[BAD]);
        // A prompt that ends in the header: its tokens are not the reply's.
        let header = [262, 10, 60, 264, 61, 98, 62];
        for how in header_modes(true) {
            for sampling in [Sampling::GREEDY, warm(7)] {
                let off = header_run(how, sampling, &script, false);
                let on = header_run(how, sampling, &script, true);
                assert_eq!(off.reply[at], BAD, "{how:?}");
                assert_eq!((on.fired, &on.reply), (0, &off.reply), "{how:?}: quoted");
                let off = header_run_prompt(how, sampling, header.to_vec(), 64, false);
                let on = header_run_prompt(how, sampling, header.to_vec(), 64, true);
                assert_ne!(off.reply[0], NEWLINE);
                assert_eq!((on.fired, &on.reply), (0, &off.reply), "{how:?}: prompt");
            }
        }
        // A header that starts in the prompt and ends in the reply is not the reply's either.
        let mut tail = Script::new();
        spell(&mut tail, "=b>");
        tail.push(vec![BAD]);
        let reply: Vec<&[i32]> = tail.iter().map(Vec::as_slice).collect();
        let mut straddling = FakeBatchBackend::scripted_prompt(&reply);
        straddling.extend([262, 10, 60, 264]);
        for how in header_modes(true) {
            let off = header_run_prompt(how, Sampling::GREEDY, straddling.clone(), 64, false);
            let on = header_run_prompt(how, Sampling::GREEDY, straddling.clone(), 64, true);
            assert_eq!(off.reply[3], BAD, "{how:?}");
            assert_eq!(
                (on.fired, &on.reply),
                (0, &off.reply),
                "{how:?}: straddling"
            );
        }
    }

    /// A reply cut by its cap before the forced token has none replaced.
    #[test]
    fn header_newline_counts_only_a_delivered_token() {
        let (script, at) = real_call(false, "bash", &[BAD]);
        let reply: Vec<&[i32]> = script.iter().map(Vec::as_slice).collect();
        let prompt = FakeBatchBackend::scripted_prompt(&reply);
        for how in header_modes(false) {
            let cut = header_run_prompt(how, Sampling::GREEDY, prompt.clone(), at, true);
            assert_eq!((cut.reply.len(), cut.fired), (at, 0), "{how:?}");
            assert_eq!(cut.reply.last(), Some(&(HEADER.gt as i32)));
            let kept = header_run_prompt(how, Sampling::GREEDY, prompt.clone(), at + 1, true);
            assert_eq!((kept.reply.len(), kept.fired), (at + 1, 1), "{how:?}");
            assert_eq!(kept.reply.last(), Some(&NEWLINE));
        }
    }

    #[test]
    fn header_forced_rows_follow_the_reply_and_the_drafts_before_each_row() {
        let rows = |reply: &[i32], drafts: &[i32]| header_forced_rows(&HEADER, reply, drafts);
        let header = [262, 10, 60, 264, 61, 98, 62];
        assert_eq!(rows(&header, &[]), [(0, NEWLINE)]);
        assert_eq!(rows(&header, &[NEWLINE, 60, 1, 2]), [(0, NEWLINE)]);
        // The header ends inside the drafts: the row behind its last draft.
        for cut in 1..header.len() {
            let mut drafts = header[cut..].to_vec();
            drafts.resize(header.len(), 7);
            let row = header.len() - cut;
            assert_eq!(rows(&header[..cut], &drafts), [(row, NEWLINE)], "{cut}");
            assert_eq!(rows(&header[..cut], &drafts[..row - 1]), [], "{cut}");
        }
        assert_eq!(rows(&[], &header[..4]), []);
        assert_eq!(rows(&[5], &header[..6]), []);
        // Only the reply's end is read, and the longest name still fits.
        let mut long = vec![33; 500];
        long.extend([262, 10, 60, 264]);
        long.extend([97; 16]);
        long.push(62);
        assert_eq!(rows(&long, &[1]), [(0, NEWLINE)]);
        long.insert(504, 97);
        assert_eq!(rows(&long, &[1]), []);
    }

    // ---- `--thinking-budget` (Unit XXXX, docs/native-serve.md) ----

    /// The real `</think>` token in the mock tokenizer's vocabulary.
    const THINK_CLOSE: i32 = 261;

    struct BudgetRun {
        reply: Vec<i32>,
        /// Tokens each rule replaced: (the budget's, the header's).
        fired: (u64, u64),
        /// The request's accepted drafts, round by round.
        accepts: Vec<usize>,
    }

    /// One request with `prompt` beside a greedy neighbour that does not
    /// think. `budget` is the flag's N, None for off.
    fn budget_run_prompt(
        (mode, overlap, draft_sampling): (Mode, bool, bool),
        sampling: Sampling,
        prompt: Vec<i64>,
        max_tokens: usize,
        thinking: bool,
        budget: Option<usize>,
        header: bool,
    ) -> BudgetRun {
        let mut engine = overlap_scheduler(2, mode, overlap)
            .with_tool_call_header_newline(header.then_some(HEADER))
            .with_thinking_budget(budget.map(|tokens| ThinkingBudget::qwen(tokens, THINK_CLOSE)));
        engine.backend_mut().draft_sampling = draft_sampling;
        engine
            .submit_request(GroupMember {
                id: 1,
                prompt_ids: prompt.clone(),
                max_tokens,
                sampling,
                thinking,
            })
            .unwrap();
        engine.submit(2, vec![5, 6, 7], 64).unwrap();
        let mut outputs = std::collections::HashMap::new();
        run_to_idle(&mut engine, &mut outputs);
        assert_eq!(engine.backend().live_slots(), 0);
        assert_eq!(outputs[&2], mode_solo(&[5, 6, 7], 64, mode).0, "neighbour");
        let slot = engine
            .backend()
            .finished_slots
            .iter()
            .find(|slot| slot.prompt == prompt)
            .expect("the request's slot");
        BudgetRun {
            reply: outputs.remove(&1).expect("the request's reply").0,
            fired: (
                engine.thinking_budget_closes(),
                engine.tool_call_header_newlines(),
            ),
            accepts: slot.accepts.clone(),
        }
    }

    fn budget_run(
        how: (Mode, bool, bool),
        sampling: Sampling,
        script: &Script,
        thinking: bool,
        budget: Option<usize>,
    ) -> BudgetRun {
        let reply: Vec<&[i32]> = script.iter().map(Vec::as_slice).collect();
        let prompt = FakeBatchBackend::scripted_prompt(&reply);
        budget_run_prompt(how, sampling, prompt, 256, thinking, budget, false)
    }

    /// `len` reply tokens, each drawn from three letters. The scripted
    /// drafter proposes the last one, which the greedy model does not write.
    fn musing(len: usize) -> Script {
        (0..len as i32)
            .map(|at| vec![97 + at % 20, 65 + at % 20, 48 + at % 10])
            .collect()
    }

    /// `len` reply tokens of one candidate each, so every draft is the
    /// model's own token and a verify step accepts all four.
    fn recital(len: usize) -> Script {
        (0..len as i32).map(|at| vec![97 + at]).collect()
    }

    fn closes(reply: &[i32]) -> Vec<usize> {
        (0..reply.len())
            .filter(|at| reply[*at] == THINK_CLOSE)
            .collect()
    }

    /// A thinking reply that never closes, with the budget off and at
    /// `tokens`: the same reply up to token `tokens`, the `</think>` there
    /// and nowhere else, and every token behind as without the flag (no
    /// draw moved) unless drafts are drawn. Returns (off, on).
    fn budget_pair(
        how: (Mode, bool, bool),
        sampling: Sampling,
        script: &Script,
        tokens: usize,
    ) -> (BudgetRun, BudgetRun) {
        let says = format!("{how:?} {sampling:?} budget {tokens}");
        let off = budget_run(how, sampling, script, true, None);
        let on = budget_run(how, sampling, script, true, Some(tokens));
        assert_eq!(off.fired, (0, 0), "{says}");
        assert_eq!(closes(&off.reply), [0usize; 0], "{says}");
        assert_eq!(off.reply.len(), script.len() + 1, "{says}");
        assert_eq!(on.reply[..tokens], off.reply[..tokens], "{says}");
        assert_eq!(closes(&on.reply), [tokens], "{says}");
        assert_eq!(on.fired, (1, 0), "{says}");
        assert_eq!(on.reply.len(), off.reply.len(), "{says}");
        if how.2 {
            for (token, candidates) in on.reply[tokens + 1..].iter().zip(&script[tokens + 1..]) {
                assert!(candidates.contains(token), "{says}: {token}");
            }
        } else {
            assert_eq!(on.reply[tokens + 1..], off.reply[tokens + 1..], "{says}");
        }
        (off, on)
    }

    /// Budgets 1 to 11 put the close on every row of a verify step in two
    /// rounds, and on the first decode step after the prefill's token.
    #[test]
    fn thinking_budget_closes_the_reasoning_at_its_reply_token_in_every_mode() {
        let script = musing(14);
        for tokens in 1..=11 {
            for how in header_modes(false) {
                budget_pair(how, Sampling::GREEDY, &script, tokens);
                budget_pair(how, Sampling::GREEDY, &recital(14), tokens);
            }
            for how in header_modes(true) {
                for seed in 0..4 {
                    budget_pair(how, warm(seed), &script, tokens);
                }
            }
        }
    }

    /// A reply that closes its reasoning before the budget, or at it, and
    /// a reply that does not think are the replies of a server without
    /// the flag, drawn tokens included.
    #[test]
    fn thinking_budget_leaves_an_earlier_close_and_a_non_thinking_reply_alone() {
        const BUDGET: usize = 7;
        let same = |script: &Script, thinking: bool, says: &str| {
            for how in header_modes(true) {
                for sampling in [Sampling::GREEDY, warm(3), warm(4)] {
                    let off = budget_run(how, sampling, script, thinking, None);
                    let on = budget_run(how, sampling, script, thinking, Some(BUDGET));
                    assert_eq!(
                        (on.fired, &on.reply),
                        ((0, 0), &off.reply),
                        "{says} {how:?}"
                    );
                    assert_eq!(on.accepts, off.accepts, "{says} {how:?}");
                }
            }
        };
        // The model's own close: as the prefill's token, mid-reply, as the
        // last token inside the budget and as the budget's token itself.
        for at in [0, 3, BUDGET - 1, BUDGET] {
            let mut script = musing(14);
            script[at] = vec![THINK_CLOSE];
            same(&script, true, &format!("closed at {at}"));
        }
        same(&musing(14), false, "not thinking");
        // The budget's token is drawn between the close and a letter: a
        // seed that draws the close has the flagless reply.
        let mut script = musing(14);
        script[BUDGET] = vec![THINK_CLOSE, 97];
        let (mut own, mut replaced) = (0, 0);
        for how in header_modes(true) {
            for seed in 0..10 {
                let off = budget_run(how, warm(seed), &script, true, None);
                let on = budget_run(how, warm(seed), &script, true, Some(BUDGET));
                assert_eq!(closes(&on.reply), [BUDGET], "{how:?} seed {seed}");
                if off.reply[BUDGET] == THINK_CLOSE {
                    own += 1;
                    assert_eq!((on.fired, &on.reply), ((0, 0), &off.reply), "{how:?}");
                } else {
                    replaced += 1;
                    assert_eq!(on.fired, (1, 0), "{how:?} seed {seed}");
                }
            }
        }
        assert!(own > 20 && replaced > 20, "{own} own, {replaced} replaced");
    }

    /// The budget's token falls on each row of a verify step. The drafts
    /// before it are accepted. A draft at the row is accepted only when it
    /// is the close, with the rows behind it; any other ends the round.
    #[test]
    fn thinking_budget_accepts_only_a_close_draft_at_the_forced_row() {
        let mut rows = Vec::new();
        for pipeline in [false, true] {
            let mode = Mode {
                chunk: 4,
                mtp: 4,
                pipeline,
                batched_prefill: false,
            };
            let how = (mode, false, false);
            for tokens in 1..=10 {
                // The prefill gives token 0 and a round whose drafts all hold gives five more.
                let (round, row) = ((tokens - 1) / 5, (tokens - 1) % 5);
                rows.push(row);
                let script = recital(14);
                let (off, on) = budget_pair(how, Sampling::GREEDY, &script, tokens);
                assert_eq!(off.accepts[round], 4, "{tokens}: the model's token drafted");
                assert_eq!(
                    on.accepts[round],
                    row.min(4),
                    "{tokens}: that draft at the forced row"
                );
                // The model writes a letter there and the drafter the close.
                let mut drafted = script.clone();
                drafted[tokens] = vec![97, THINK_CLOSE];
                let off = budget_run(how, Sampling::GREEDY, &drafted, true, None);
                let on = budget_run(how, Sampling::GREEDY, &drafted, true, Some(tokens));
                assert_eq!(closes(&off.reply), [0usize; 0], "{tokens}");
                assert_eq!(
                    off.accepts[round],
                    row.min(4),
                    "{tokens}: a close draft, off"
                );
                assert_eq!((closes(&on.reply), on.fired), (vec![tokens], (1, 0)));
                assert_eq!(on.accepts[round], 4, "{tokens}: a close draft, forced row");
                assert_eq!(on.reply[tokens + 1..], off.reply[tokens + 1..], "{tokens}");
            }
        }
        rows.sort();
        rows.dedup();
        assert_eq!(rows, [0, 1, 2, 3, 4]);
    }

    /// The budget counts the reply's tokens: a prompt's length and a close
    /// token inside the prompt do not move it. A close past the reply's
    /// cap is not delivered and not counted: with a cap equal to the
    /// budget, a verify step has the forced row and the cap cuts it off.
    #[test]
    fn thinking_budget_counts_reply_tokens_and_only_a_delivered_close() {
        const BUDGET: usize = 4;
        let script = recital(14);
        let reply: Vec<&[i32]> = script.iter().map(Vec::as_slice).collect();
        let prompt = FakeBatchBackend::scripted_prompt(&reply);
        // Prompt tokens behind the script do not change the scripted reply.
        let mut closed_prompt = prompt.clone();
        closed_prompt.extend([i64::from(THINK_CLOSE); 3]);
        for how in header_modes(false) {
            let run = |prompt: &Vec<i64>, max_tokens: usize, budget: Option<usize>| {
                budget_run_prompt(
                    how,
                    Sampling::GREEDY,
                    prompt.clone(),
                    max_tokens,
                    true,
                    budget,
                    false,
                )
            };
            let off = run(&prompt, 256, None);
            for prompt in [&prompt, &closed_prompt] {
                let on = run(prompt, 256, Some(BUDGET));
                assert_eq!((closes(&on.reply), on.fired), (vec![BUDGET], (1, 0)));
                assert_eq!(on.reply[..BUDGET], off.reply[..BUDGET], "{how:?}");
            }
            // A budget at or past the cap never shows.
            for max_tokens in [1, BUDGET - 1, BUDGET] {
                let cut = run(&prompt, max_tokens, Some(BUDGET));
                assert_eq!(
                    cut.reply,
                    off.reply[..max_tokens],
                    "{how:?} cap {max_tokens}"
                );
                assert_eq!(cut.fired, (0, 0), "{how:?} cap {max_tokens}");
            }
            let kept = run(&prompt, BUDGET + 1, Some(BUDGET));
            assert_eq!((kept.reply.len(), kept.fired), (BUDGET + 1, (1, 0)));
            assert_eq!(kept.reply.last(), Some(&THINK_CLOSE), "{how:?}");
        }
    }

    /// Both rules on. Inside the reasoning a tool call's header ends at
    /// the budget's token: the close stands there, not the newline. The
    /// answer's own header then gets its newline.
    #[test]
    fn thinking_budget_wins_the_row_the_header_rule_would_also_fix() {
        let (call, after) = real_call(false, "bash", &[BAD]);
        let mut script = call[..=after].to_vec();
        let budget = after;
        script.extend(call.iter().cloned());
        let answer = budget + 1 + after;
        let reply: Vec<&[i32]> = script.iter().map(Vec::as_slice).collect();
        let prompt = FakeBatchBackend::scripted_prompt(&reply);
        for how in header_modes(true) {
            for sampling in [Sampling::GREEDY, warm(5)] {
                let says = format!("{how:?} {sampling:?}");
                let run = |budget: Option<usize>, header: bool| {
                    budget_run_prompt(how, sampling, prompt.clone(), 256, true, budget, header)
                };
                let header_only = run(None, true);
                assert_eq!(header_only.fired, (0, 2), "{says}");
                assert_eq!(header_only.reply[budget], NEWLINE, "{says}");
                let budget_only = run(Some(budget), false);
                assert_eq!(budget_only.fired, (1, 0), "{says}");
                assert_eq!(budget_only.reply[answer], BAD, "{says}");
                let both = run(Some(budget), true);
                assert_eq!(both.fired, (1, 1), "{says}");
                assert_eq!(closes(&both.reply), [budget], "{says}");
                assert_eq!(both.reply[answer], NEWLINE, "{says}");
                assert_eq!(both.reply[..answer], budget_only.reply[..answer], "{says}");
                let call = parsed_call(&both.reply[budget + 1..]).expect("the answer's call");
                assert_eq!(call.name, "bash", "{says}");
            }
        }
    }

    /// A start group: the members share a forked prompt prefix and each
    /// is held with its first token until all have one. The members that
    /// think and stay open close at the budget, each on its own count;
    /// the one that closes itself and the one that does not think are
    /// untouched.
    #[test]
    fn thinking_budget_follows_each_member_of_a_start_group() {
        const BUDGET: usize = 10;
        let mut prompts = Vec::new();
        for eighth in [THINK_CLOSE, 100, 101, 102] {
            let mut script = musing(14);
            script[8] = vec![eighth];
            let reply: Vec<&[i32]> = script.iter().map(Vec::as_slice).collect();
            prompts.push(FakeBatchBackend::scripted_prompt(&reply));
        }
        for (mode, overlap) in sampling_modes() {
            let says = format!("{mode:?} overlap={overlap}");
            let run = |budget: Option<usize>| {
                let mut members = group_of(&prompts, &[64; 4]);
                for member in &mut members[..3] {
                    member.thinking = true;
                }
                let mut engine = overlap_scheduler(4, mode, overlap).with_thinking_budget(
                    budget.map(|tokens| ThinkingBudget::qwen(tokens, THINK_CLOSE)),
                );
                engine.submit_group(members, &[16]).unwrap();
                let mut outputs = std::collections::HashMap::new();
                run_to_idle(&mut engine, &mut outputs);
                assert_eq!(engine.backend().fork_calls, 3, "{says}");
                let replies: Vec<Vec<i32>> = (1..=4).map(|id| outputs[&id].0.clone()).collect();
                (replies, engine.thinking_budget_closes())
            };
            let (off, none) = run(None);
            let (on, fired) = run(Some(BUDGET));
            assert_eq!((none, fired), (0, 2), "{says}");
            assert_eq!(on[0], off[0], "{says}: the member that closes itself");
            for member in [1, 2] {
                assert_eq!(closes(&off[member]), [0usize; 0], "{says}");
                assert_eq!(closes(&on[member]), [BUDGET], "{says}");
                assert_eq!(on[member][..BUDGET], off[member][..BUDGET], "{says}");
                assert_eq!(
                    on[member][BUDGET + 1..],
                    off[member][BUDGET + 1..],
                    "{says}"
                );
            }
            assert_eq!(on[3], off[3], "{says}: the member that does not think");
        }
    }

    #[test]
    fn budget_forced_row_is_the_budgets_reply_token_while_the_reasoning_is_open() {
        let budget = ThinkingBudget::qwen(6, THINK_CLOSE);
        let state = |generated: usize, open: bool| DecodingState {
            generated,
            last_token: 1,
            drafts: Vec::new(),
            reply: vec![1],
            think_budget: if open {
                ThinkBudgetState::Open {
                    budget,
                    counted: generated,
                }
            } else {
                ThinkBudgetState::Off
            },
        };
        let row = |generated, open, drafts: &[i32]| {
            budget_forced_row(budget, &state(generated, open), drafts)
        };
        let close = |row: usize| Some((row, THINK_CLOSE));
        // A decode step has row 0 only: reply token `generated`.
        assert_eq!(row(5, true, &[]), None);
        assert_eq!(row(6, true, &[]), close(0));
        assert_eq!(row(7, true, &[]), None);
        // A verify step's row `r` yields reply token `generated + r`.
        for generated in 1..=6 {
            assert_eq!(
                row(generated, true, &[1, 2, 3, 4]),
                close(6 - generated).filter(|(row, _)| *row <= 4)
            );
            assert_eq!(
                row(generated, false, &[1, 2, 3, 4]),
                None,
                "closed or not thinking"
            );
        }
        // A close among the drafts before the row closes the reasoning if the
        // round gets that far; the draft at the row itself does not count.
        assert_eq!(row(3, true, &[1, THINK_CLOSE, 3, 4]), None);
        assert_eq!(row(3, true, &[1, 2, 3, THINK_CLOSE]), close(3));
        // Both rules on one row: the close alone.
        let mut both = state(7, true);
        both.reply = vec![262, 10, 60, 264, 61, 98, 62];
        let seven = ThinkingBudget {
            tokens: 7,
            ..budget
        };
        assert_eq!(forced_rows(Some(&HEADER), None, &both, &[]), [(0, NEWLINE)]);
        assert_eq!(
            forced_rows(Some(&HEADER), Some(seven), &both, &[]),
            [(0, THINK_CLOSE)]
        );
        assert_eq!(
            forced_rows(None, Some(seven), &both, &[]),
            [(0, THINK_CLOSE)]
        );
        both.think_budget = ThinkBudgetState::Off;
        assert_eq!(
            forced_rows(Some(&HEADER), Some(seven), &both, &[]),
            [(0, NEWLINE)]
        );
        assert_eq!(forced_rows(None, None, &both, &[]), []);

        // Inkling-2 WaitingForOpen + MTP drafts: budget starts counting only after `open`.
        const THINK_OPEN: i32 = 42;
        let ink_budget = ThinkingBudget::with_open(2, THINK_OPEN, THINK_CLOSE);
        let waiting = DecodingState {
            generated: 0,
            last_token: 1,
            drafts: Vec::new(),
            reply: Vec::new(),
            think_budget: ThinkBudgetState::WaitingForOpen { budget: ink_budget },
        };
        assert_eq!(budget_forced_row(ink_budget, &waiting, &[1, 2, 3, 4]), None);
        // `open` at draft index 1 -> 2 reasoning drafts at indices 2, 3 -> force close at row 4.
        assert_eq!(
            budget_forced_row(ink_budget, &waiting, &[1, THINK_OPEN, 5, 6, 7]),
            Some((4, THINK_CLOSE))
        );
        // Early close inside the reasoning window cancels forced close.
        assert_eq!(
            budget_forced_row(ink_budget, &waiting, &[1, THINK_OPEN, THINK_CLOSE, 6, 7]),
            None
        );
        // Close at the forced row itself does not suppress forcing.
        assert_eq!(
            budget_forced_row(ink_budget, &waiting, &[1, THINK_OPEN, 5, 6, THINK_CLOSE]),
            Some((4, THINK_CLOSE))
        );
        // Not enough drafts after `open` to reach budget -> None.
        assert_eq!(
            budget_forced_row(ink_budget, &waiting, &[1, 2, THINK_OPEN, 5]),
            None
        );
    }

    fn mixed_overlap_scheduler(
        max_batch: usize,
        mode: Mode,
        overlap_mixed: bool,
        rebalance_groups: bool,
    ) -> BatchedScheduler<FakeBatchBackend> {
        let backend = FakeBatchBackend {
            mtp: mode.mtp,
            mtp_pipeline: mode.pipeline,
            prefill_overlap: true,
            overlap_mixed_turns: overlap_mixed,
            rebalance_groups,
            ..FakeBatchBackend::default()
        };
        let eos = i64::from(backend.eos_token);
        BatchedScheduler::new(backend, max_batch, mode.chunk, 4096, vec![eos])
            .with_batched_prefill(mode.batched_prefill)
            .with_overlap_mixed_turns(overlap_mixed)
    }

    #[test]
    fn unit_p8_default_flags_and_rebalance_move_count() {
        let defaults = EngineConfig::default();
        assert!(!defaults.overlap_mixed_turns);
        assert!(!defaults.rebalance_groups);
        assert_eq!(rebalance_move_count(0, 0), 0);
        assert_eq!(rebalance_move_count(1, 0), 0);
        assert_eq!(rebalance_move_count(2, 1), 0);
        assert_eq!(rebalance_move_count(2, 0), 1);
        assert_eq!(rebalance_move_count(4, 0), 2);
        assert_eq!(rebalance_move_count(4, 1), 1);
        assert_eq!(rebalance_move_count(5, 1), 2);
        assert_eq!(rebalance_move_count(6, 0), 3);
    }

    /// `--overlap-mixed-turns`: concurrent long prefill + active decode
    /// overlaps BOTH prefill-R1||decode-R0 and decode-R1||prefill-R0,
    /// produces 100% identical generated IDs to stock non-overlapped serving
    /// (greedy, sampled, and with forced rows), preserves 1:1 cadence, and
    /// never holds both staged prefill and staged MTP simultaneously.
    #[test]
    fn overlap_mixed_turns_matches_stock_and_triggers_both_overlap_directions() {
        // Scripted long-decoding prompts so decoders stay active across many
        // prefill chunks of a concurrent cold prompt.
        let decode_script_a = recital(22);
        let decode_script_b = recital(20);
        let decode_reply_a: Vec<&[i32]> = decode_script_a.iter().map(Vec::as_slice).collect();
        let decode_reply_b: Vec<&[i32]> = decode_script_b.iter().map(Vec::as_slice).collect();
        let decoder_a = FakeBatchBackend::scripted_prompt(&decode_reply_a);
        let decoder_b = FakeBatchBackend::scripted_prompt(&decode_reply_b);
        let cold_long = long_prompt(19, 30);

        for pipeline in [false, true] {
            for batched_prefill in [false, true] {
                for sampled in [false, true] {
                    let mode = Mode {
                        chunk: 3,
                        mtp: 4,
                        pipeline,
                        batched_prefill,
                    };
                    let says = format!("{mode:?} sampled={sampled}");
                    let run = |overlap_mixed: bool| {
                        let mut engine = mixed_overlap_scheduler(4, mode, overlap_mixed, false)
                            .with_thinking_budget(Some(ThinkingBudget::qwen(8, THINK_CLOSE)));
                        engine.backend_mut().draft_sampling = sampled;
                        let sampling = if sampled { warm(7) } else { Sampling::GREEDY };
                        engine
                            .submit_request(GroupMember {
                                id: 1,
                                prompt_ids: decoder_a.clone(),
                                max_tokens: 64,
                                sampling,
                                thinking: true,
                            })
                            .unwrap();
                        engine
                            .submit_request(GroupMember {
                                id: 2,
                                prompt_ids: decoder_b.clone(),
                                max_tokens: 64,
                                sampling,
                                thinking: false,
                            })
                            .unwrap();
                        let mut outputs: std::collections::HashMap<u64, (Vec<i32>, Option<bool>)> =
                            std::collections::HashMap::new();
                        let mut submitted_cold = false;
                        for _ in 0..400 {
                            if engine.is_idle() {
                                break;
                            }
                            if !submitted_cold
                                && outputs.contains_key(&1)
                                && outputs.contains_key(&2)
                            {
                                engine
                                    .submit_request(GroupMember {
                                        id: 3,
                                        prompt_ids: cold_long.clone(),
                                        max_tokens: 64,
                                        sampling,
                                        thinking: false,
                                    })
                                    .unwrap();
                                submitted_cold = true;
                            }
                            for event in step_events(&mut engine) {
                                match event {
                                    BatchEvent::Token { id, token } => {
                                        outputs.entry(id).or_default().0.push(token)
                                    }
                                    BatchEvent::Finished { id, stop } => {
                                        outputs.entry(id).or_default().1 = Some(stop)
                                    }
                                    BatchEvent::Failed { id, .. } => panic!("request {id} failed"),
                                }
                            }
                            let backend = engine.backend();
                            assert!(
                                backend.prefill_staged.is_none()
                                    || backend.pipeline_pending.is_none(),
                                "{says}: both stages active simultaneously"
                            );
                        }
                        assert!(submitted_cold, "{says}");
                        assert!(engine.is_idle(), "{says}");
                        assert_eq!(engine.backend().live_slots(), 0, "{says}");
                        (outputs, engine)
                    };

                    let (stock_outputs, stock_engine) = run(false);
                    let (mixed_outputs, mixed_engine) = run(true);
                    assert_eq!(mixed_outputs, stock_outputs, "{says}");
                    assert_eq!(
                        (
                            stock_engine.backend().mixed_prefill_r1_decode_r0_steps,
                            stock_engine.backend().mixed_decode_r1_prefill_r0_steps,
                        ),
                        (0, 0),
                        "{says}: default flag must not use mixed overlap"
                    );
                    assert!(
                        mixed_engine.backend().mixed_prefill_r1_decode_r0_steps >= 4,
                        "{says}: expected prefill-R1||decode-R0 overlap, got {}",
                        mixed_engine.backend().mixed_prefill_r1_decode_r0_steps
                    );
                    assert!(
                        mixed_engine.backend().mixed_decode_r1_prefill_r0_steps >= 4,
                        "{says}: expected decode-R1||prefill-R0 overlap, got {}",
                        mixed_engine.backend().mixed_decode_r1_prefill_r0_steps
                    );
                }
            }
        }
    }

    /// `--overlap-mixed-turns`: mid-flight cancellations (cancel staged
    /// decoder, cancel last prefiller while decoder is staged, cancel staged
    /// prefiller), EOS transition back to pure overlapped prefill, cap=1
    /// prefiller, and error recovery on both mixed-overlap calls.
    #[test]
    fn overlap_mixed_turns_handles_cancel_eos_and_error_recovery() {
        let decode_script = recital(20);
        let decode_reply: Vec<&[i32]> = decode_script.iter().map(Vec::as_slice).collect();
        let decoder = FakeBatchBackend::scripted_prompt(&decode_reply);
        let long = long_prompt(13, 21);

        // 1) Cancel staged decoder, cancel last prefiller while decoder is
        //    staged, and cancel staged prefiller — for both pipeline=false/true.
        for pipeline in [false, true] {
            let mode = Mode {
                chunk: 3,
                mtp: 4,
                pipeline,
                batched_prefill: false,
            };
            let solo_decode = mode_solo(&decoder, 64, mode).0;
            let solo_long = mode_solo(&long, 64, mode).0;

            // 1a) Cancel staged decoder while PendingMtp is staged.
            let mut engine = mixed_overlap_scheduler(3, mode, true, false);
            engine.submit(1, decoder.clone(), 64).unwrap();
            engine.submit(2, decoder.clone(), 64).unwrap();
            let mut outputs: std::collections::HashMap<u64, (Vec<i32>, Option<bool>)> =
                std::collections::HashMap::new();
            while outputs.len() < 2 {
                for event in step_events(&mut engine) {
                    if let BatchEvent::Token { id, token } = event {
                        outputs.entry(id).or_default().0.push(token);
                    }
                }
            }
            engine.submit(3, long.clone(), 64).unwrap();
            while !engine.backend().mtp_pipeline_pending() {
                for event in step_events(&mut engine) {
                    match event {
                        BatchEvent::Token { id, token } => {
                            outputs.entry(id).or_default().0.push(token)
                        }
                        BatchEvent::Finished { id, stop } => {
                            outputs.entry(id).or_default().1 = Some(stop)
                        }
                        BatchEvent::Failed { .. } => panic!("unexpected failure"),
                    }
                }
            }
            engine.cancel(1).unwrap();
            run_to_idle(&mut engine, &mut outputs);
            assert_eq!(outputs[&2], solo_decode, "pipeline={pipeline}");
            assert_eq!(outputs[&3], solo_long, "pipeline={pipeline}");
            assert_eq!(engine.backend().live_slots(), 0);

            // 1b) Cancel the last prefiller while decoders are staged in PendingMtp.
            let mut engine = mixed_overlap_scheduler(3, mode, true, false);
            engine.submit(1, decoder.clone(), 64).unwrap();
            let mut outputs: std::collections::HashMap<u64, (Vec<i32>, Option<bool>)> =
                std::collections::HashMap::new();
            while !outputs.contains_key(&1) {
                for event in step_events(&mut engine) {
                    if let BatchEvent::Token { id, token } = event {
                        outputs.entry(id).or_default().0.push(token);
                    }
                }
            }
            engine.submit(2, long.clone(), 64).unwrap();
            while !engine.backend().mtp_pipeline_pending() {
                for event in step_events(&mut engine) {
                    match event {
                        BatchEvent::Token { id, token } => {
                            outputs.entry(id).or_default().0.push(token)
                        }
                        BatchEvent::Finished { id, stop } => {
                            outputs.entry(id).or_default().1 = Some(stop)
                        }
                        BatchEvent::Failed { .. } => panic!("unexpected failure"),
                    }
                }
            }
            engine.cancel(2).unwrap();
            run_to_idle(&mut engine, &mut outputs);
            assert_eq!(outputs[&1], solo_decode, "pipeline={pipeline}");
            assert!(!outputs.contains_key(&2));
            assert_eq!(engine.backend().live_slots(), 0);

            // 1c) Cancel staged prefiller while PendingPrefill is staged.
            let mut engine = mixed_overlap_scheduler(3, mode, true, false);
            engine.submit(1, decoder.clone(), 64).unwrap();
            let mut outputs: std::collections::HashMap<u64, (Vec<i32>, Option<bool>)> =
                std::collections::HashMap::new();
            while !outputs.contains_key(&1) {
                for event in step_events(&mut engine) {
                    if let BatchEvent::Token { id, token } = event {
                        outputs.entry(id).or_default().0.push(token);
                    }
                }
            }
            engine.submit(2, long.clone(), 64).unwrap();
            while !engine.backend().prefill_staged() {
                for event in step_events(&mut engine) {
                    match event {
                        BatchEvent::Token { id, token } => {
                            outputs.entry(id).or_default().0.push(token)
                        }
                        BatchEvent::Finished { id, stop } => {
                            outputs.entry(id).or_default().1 = Some(stop)
                        }
                        BatchEvent::Failed { .. } => panic!("unexpected failure"),
                    }
                }
            }
            engine.cancel(2).unwrap();
            assert!(!engine.backend().prefill_staged());
            run_to_idle(&mut engine, &mut outputs);
            assert_eq!(outputs[&1], solo_decode, "pipeline={pipeline}");
            assert_eq!(engine.backend().live_slots(), 0);
        }

        // 2) Decoder hits EOS during an overlapped prefill turn, transitioning
        //    cleanly back to pure overlapped prefill for the remaining chunks;
        //    plus a cap=1 prefiller finishing on its first token.
        let mode = Mode {
            chunk: 3,
            mtp: 4,
            pipeline: false,
            batched_prefill: false,
        };
        let short_decode_script = recital(4);
        let short_reply: Vec<&[i32]> = short_decode_script.iter().map(Vec::as_slice).collect();
        let short_decoder = FakeBatchBackend::scripted_prompt(&short_reply);
        let mut engine = mixed_overlap_scheduler(3, mode, true, false);
        engine.submit(1, short_decoder.clone(), 64).unwrap();
        let mut outputs: std::collections::HashMap<u64, (Vec<i32>, Option<bool>)> =
            std::collections::HashMap::new();
        while !outputs.contains_key(&1) {
            for event in step_events(&mut engine) {
                if let BatchEvent::Token { id, token } = event {
                    outputs.entry(id).or_default().0.push(token);
                }
            }
        }
        engine.submit(2, long.clone(), 64).unwrap();
        engine.submit(3, long_prompt(21, 9), 1).unwrap();
        run_to_idle(&mut engine, &mut outputs);
        assert_eq!(outputs[&1], mode_solo(&short_decoder, 64, mode).0);
        assert_eq!(outputs[&2], mode_solo(&long, 64, mode).0);
        assert_eq!(outputs[&3].0.len(), 1);
        assert_eq!(engine.backend().live_slots(), 0);
        assert!(engine.backend().mixed_decode_r1_prefill_r0_steps > 0);
        assert!(engine.backend().prefill_overlap_steps > 0);

        // 3) Error recovery: inject failure in both mixed-overlap calls and
        //    verify nothing stays staged and all slots release cleanly.
        for fail_prefill_overlap in [true, false] {
            let mut engine = mixed_overlap_scheduler(3, mode, true, false).with_prefix_cache(1);
            if fail_prefill_overlap {
                engine.backend_mut().fail_mixed_prefill_overlap_on_call = Some(1);
            } else {
                engine.backend_mut().fail_mixed_decode_overlap_on_call = Some(1);
            }
            engine.submit(1, decoder.clone(), 64).unwrap();
            let mut events = Vec::new();
            while events.is_empty() {
                engine.step(&mut events).unwrap();
            }
            engine.submit(2, long.clone(), 64).unwrap();
            let mut failed = false;
            for _ in 0..50 {
                events.clear();
                if engine.step(&mut events).is_err() {
                    failed = true;
                    break;
                }
            }
            assert!(failed, "fail_prefill_overlap={fail_prefill_overlap}");
            assert!(!engine.backend().prefill_staged());
            assert!(!engine.backend().mtp_pipeline_pending());
            engine.cancel(1).unwrap();
            engine.cancel(2).unwrap();
            assert_eq!(engine.backend().live_slots(), 0);
        }
    }

    /// `--overlap-mixed-turns`: group fork barriers during mixed load,
    /// `retain_at` preservation under `--batched-prefill`, and shared-prefix
    /// eviction preferring unshared older entries over shared entries.
    #[test]
    fn overlap_mixed_turns_group_fork_barriers_retain_and_shared_eviction() {
        let decode_script = recital(18);
        let decode_reply: Vec<&[i32]> = decode_script.iter().map(Vec::as_slice).collect();
        let decoder = FakeBatchBackend::scripted_prompt(&decode_reply);
        let group_prompts = branch_prompts(23, 3);
        let mode = Mode {
            chunk: 4,
            mtp: 4,
            pipeline: true,
            batched_prefill: true,
        };

        // 1) Cold start group + exact prefix-cache hit start group while active
        //    decode is running under `--overlap-mixed-turns`.
        let mut engine = mixed_overlap_scheduler(5, mode, true, false)
            .with_prefix_cache(2)
            .with_group_prefix_cache(true);
        engine.backend_mut().slot_limit = 7;
        engine.submit(10, decoder.clone(), 64).unwrap();
        let mut outputs: std::collections::HashMap<u64, (Vec<i32>, Option<bool>)> =
            std::collections::HashMap::new();
        while !outputs.contains_key(&10) {
            for event in step_events(&mut engine) {
                if let BatchEvent::Token { id, token } = event {
                    outputs.entry(id).or_default().0.push(token);
                }
            }
        }
        assert_eq!(
            engine
                .submit_group_cached(group_of(&group_prompts, &[64; 3]), &[23])
                .unwrap(),
            0
        );
        run_to_idle(&mut engine, &mut outputs);
        assert_eq!(outputs[&10], mode_solo(&decoder, 64, mode).0);
        for (id, prompt) in (1u64..).zip(&group_prompts) {
            assert_eq!(outputs[&id], mode_solo(prompt, 64, mode).0);
        }
        assert!(engine.backend().mixed_prefill_r1_decode_r0_steps > 0);
        assert!(engine.backend().mixed_decode_r1_prefill_r0_steps > 0);
        assert!(engine.backend().retain_calls >= 1);

        // Second start group hits the retained group prefix while another
        // decoder is active (exercises exact_group_fork barrier).
        outputs.clear();
        engine.submit(20, decoder.clone(), 64).unwrap();
        while !outputs.contains_key(&20) {
            for event in step_events(&mut engine) {
                if let BatchEvent::Token { id, token } = event {
                    outputs.entry(id).or_default().0.push(token);
                }
            }
        }
        let members: Vec<_> = group_of(&group_prompts, &[64; 3])
            .into_iter()
            .enumerate()
            .map(|(i, mut m)| {
                m.id = 30 + i as u64;
                m
            })
            .collect();
        assert_eq!(engine.submit_group_cached(members, &[23]).unwrap(), 20);
        run_to_idle(&mut engine, &mut outputs);
        assert_eq!(outputs[&20], mode_solo(&decoder, 64, mode).0);
        for (i, prompt) in group_prompts.iter().enumerate() {
            assert_eq!(outputs[&(30 + i as u64)], mode_solo(prompt, 64, mode).0);
        }

        // 2) `retain_at` preserved under `--batched-prefill` when
        //    `--overlap-mixed-turns` is enabled (two concurrent prompts packed
        //    into `plans.len() > 1` still retain their prefixes).
        let packed_mode = Mode {
            chunk: 40,
            mtp: 4,
            pipeline: false,
            batched_prefill: true,
        };
        let prompts = [long_prompt(7, 100), long_prompt(8, 100)];
        let mut engine = mixed_overlap_scheduler(2, packed_mode, true, false).with_prefix_cache(2);
        engine.submit(1, prompts[0].clone(), 64).unwrap();
        engine.submit(2, prompts[1].clone(), 64).unwrap();
        let mut outputs = std::collections::HashMap::new();
        run_to_idle(&mut engine, &mut outputs);
        assert_eq!(outputs[&1], mode_solo(&prompts[0], 64, packed_mode).0);
        assert_eq!(outputs[&2], mode_solo(&prompts[1], 64, packed_mode).0);
        assert_eq!(
            engine.backend().retain_calls,
            2,
            "clean retain boundaries must be kept under --overlap-mixed-turns"
        );
        assert_eq!(cached_turn(&mut engine, 3, &prompts[0], 64).0, 80);
        assert_eq!(cached_turn(&mut engine, 4, &prompts[1], 64).0, 80);

        // 3) Shared-prefix eviction: cache of size 2 holds a `shared` prefix
        //    entry (len 20+1) and an unshared entry (len 20+1). A single longer
        //    prompt extending the shared prefix retains a deeper entry (len 40+1);
        //    with `--overlap-mixed-turns` it must evict the unshared entry, NOT
        //    the shared entry!
        let evict_mode = Mode {
            chunk: 4,
            mtp: 4,
            pipeline: false,
            batched_prefill: false,
        };
        let mut engine = mixed_overlap_scheduler(3, evict_mode, true, false)
            .with_prefix_cache(2)
            .with_group_prefix_cache(true);
        let shared_group = branch_prompts(23, 3);
        assert_eq!(group_turn(&mut engine, &shared_group, 23), 0);
        // Unrelated unshared entry fills slot 2 of the 2-entry cache.
        let unshared = long_prompt(99, 22);
        assert_eq!(cached_turn(&mut engine, 50, &unshared, 1).0, 0);
        assert_eq!(engine.prefix_cache_stats().evictions, 0);
        // A longer prompt extending `shared_group[0]` triggers eviction at cut 36.
        let mut extended = shared_group[0][..21].to_vec();
        extended.extend((0..18).map(|i| 500 + i));
        assert_eq!(cached_turn(&mut engine, 51, &extended, 1).0, 20);
        assert_eq!(engine.prefix_cache_stats().evictions, 1);
        // The shared group prefix (len 20) MUST still be cached for its sibling!
        let mut sibling = shared_group[1][..21].to_vec();
        sibling.extend([701, 702, 703]);
        assert_eq!(
            cached_turn(&mut engine, 52, &sibling, 1).0,
            20,
            "shared entry must not be evicted ahead of an unshared entry"
        );
    }

    /// `--rebalance-groups`: when A/B pipeline groups become imbalanced (e.g.
    /// group A finishes early leaving 0 vs 4, or 1 vs 4), idle requests move
    /// from the larger group to the smaller group to rebalance (2 vs 2 / 2 vs 3)
    /// without ever moving a staged slot, while producing 100% identical IDs to
    /// stock `--pp-pipeline-mtp`.
    #[test]
    fn rebalance_groups_balances_imbalanced_tails_without_moving_staged_slots() {
        let short_script = recital(3);
        let long_script = recital(26);
        let short_reply: Vec<&[i32]> = short_script.iter().map(Vec::as_slice).collect();
        let long_reply: Vec<&[i32]> = long_script.iter().map(Vec::as_slice).collect();
        let make_prompt = |reply: &[&[i32]], tag: i64| {
            let mut prompt = FakeBatchBackend::scripted_prompt(reply);
            prompt.push(tag);
            prompt
        };

        let mode = Mode {
            chunk: 80,
            mtp: 4,
            pipeline: true,
            batched_prefill: true,
        };

        // Scenario A: 4 short requests in group 0 (even slots 0,2,4,6) and
        // 4 long requests in group 1 (odd slots 1,3,5,7) -> leaves 0 vs 4 tail!
        // Scenario B: 3 short + 1 long in group 0, 4 long in group 1 -> leaves 1 vs 4 tail!
        for (name, group0_long) in [("0_vs_4", 0usize), ("1_vs_4", 1usize)] {
            let mut prompts = Vec::new();
            for slot in 0..8usize {
                let is_long = slot % 2 == 1 || (slot / 2) < group0_long;
                let reply = if is_long { &long_reply } else { &short_reply };
                prompts.push(make_prompt(reply, 1000 + slot as i64));
            }
            let run = |rebalance: bool, budget: Option<usize>| {
                let mut engine = mixed_overlap_scheduler(8, mode, false, rebalance)
                    .with_thinking_budget(
                        budget.map(|tokens| ThinkingBudget::qwen(tokens, THINK_CLOSE)),
                    );
                for (i, prompt) in prompts.iter().enumerate() {
                    engine
                        .submit_request(GroupMember {
                            id: (i + 1) as u64,
                            prompt_ids: prompt.clone(),
                            max_tokens: 64,
                            sampling: Sampling::GREEDY,
                            thinking: i % 2 == 1,
                        })
                        .unwrap();
                }
                let mut outputs: std::collections::HashMap<u64, (Vec<i32>, Option<bool>)> =
                    std::collections::HashMap::new();
                for _ in 0..400 {
                    if engine.is_idle() {
                        break;
                    }
                    // Verify staged slots never change their group assignment
                    // across a step while staged.
                    let staged_before: Vec<(usize, usize)> = engine
                        .backend()
                        .pipeline_pending
                        .as_ref()
                        .map(|pending| {
                            pending
                                .iter()
                                .map(|(slot, _, _)| (*slot, engine.backend().fake_group_of(*slot)))
                                .collect()
                        })
                        .unwrap_or_default();
                    let staged_group_before = engine.backend().pipeline_pending_group;
                    for event in step_events(&mut engine) {
                        match event {
                            BatchEvent::Token { id, token } => {
                                outputs.entry(id).or_default().0.push(token)
                            }
                            BatchEvent::Finished { id, stop } => {
                                outputs.entry(id).or_default().1 = Some(stop)
                            }
                            BatchEvent::Failed { id, .. } => panic!("request {id} failed"),
                        }
                    }
                    if let Some(group) = staged_group_before {
                        for (slot, before_group) in staged_before {
                            assert_eq!(before_group, group, "{name}: staged slot group mismatch");
                            if engine.backend().slots.contains_key(&slot) {
                                assert_eq!(
                                    engine.backend().fake_group_of(slot),
                                    before_group,
                                    "{name}: staged slot {slot} moved while finishing!"
                                );
                            }
                        }
                    }
                }
                assert!(engine.is_idle(), "{name}");
                assert_eq!(engine.backend().live_slots(), 0, "{name}");
                (outputs, engine)
            };

            for budget in [None, Some(10)] {
                let (stock_outputs, stock_engine) = run(false, budget);
                let (rebal_outputs, rebal_engine) = run(true, budget);
                assert_eq!(rebal_outputs, stock_outputs, "{name} budget={budget:?}");
                assert_eq!(
                    stock_engine.backend().group_rebalances,
                    0,
                    "{name}: default flag must not rebalance"
                );
                assert!(
                    rebal_engine.backend().group_rebalances > 0,
                    "{name}: expected rebalancing to trigger"
                );
                if group0_long == 0 {
                    // Stock collapses to (0, 4); rebalanced reaches (2, 2)!
                    assert!(
                        stock_engine.backend().group_size_history.contains(&(0, 4)),
                        "{name}: expected stock tail imbalance (0, 4), got {:?}",
                        stock_engine.backend().group_size_history
                    );
                    assert!(
                        rebal_engine.backend().group_size_history.contains(&(2, 2)),
                        "{name}: expected rebalanced tail (2, 2), got {:?}",
                        rebal_engine.backend().group_size_history
                    );
                } else {
                    // 1 vs 4 rebalances to (2, 3) (diff <= 1)!
                    assert!(
                        rebal_engine
                            .backend()
                            .group_size_history
                            .iter()
                            .any(|&(a, b)| (a == 2 && b == 3) || (a == 3 && b == 2)),
                        "{name}: expected 1 vs 4 to rebalance to 2 vs 3, got {:?}",
                        rebal_engine.backend().group_size_history
                    );
                }
            }
        }
    }

    /// Regression for Finding #1: when fill-step rebalancing moves an older
    /// slot from `from` into `to` ahead of a newer slot in `to` (e.g.
    /// `inputs = [s1(g1), s2(g1), s3(g1), s4(g0)]` with `preferred = 0`),
    /// both `by_group[to].inputs` and `by_group[to].forced` stay in `inputs`
    /// order so the next call's positional snapshot check succeeds and
    /// subsequent pipelined rounds match stock outputs.
    #[test]
    fn fill_step_rebalance_preserves_input_order_for_positional_snapshot() {
        let make_backend = |rebalance: bool| FakeBatchBackend {
            mtp: 4,
            mtp_pipeline: true,
            rebalance_groups: rebalance,
            ..FakeBatchBackend::default()
        };
        let prompts: Vec<Vec<i64>> = (0..4)
            .map(|i| {
                let script = recital(8 + i);
                let reply: Vec<&[i32]> = script.iter().map(Vec::as_slice).collect();
                let mut prompt = FakeBatchBackend::scripted_prompt(&reply);
                prompt.push(2000 + i as i64);
                prompt
            })
            .collect();

        // Verify the tightened positional snapshot check rejects out-of-order
        // re-presentation of staged slots on `FakeBatchBackend`.
        {
            let mut probe = make_backend(false);
            let s0 = probe.admit().unwrap();
            let s1 = probe.admit().unwrap();
            let (t0, d0) = probe
                .prefill_chunk_mtp(s0, &prompts[0], None, true)
                .unwrap();
            let (t1, d1) = probe
                .prefill_chunk_mtp(s1, &prompts[1], None, true)
                .unwrap();
            probe.slot_groups.insert(s0, 0);
            probe.slot_groups.insert(s1, 0);
            probe.pipeline_next_fill = 0;
            let ordered = vec![
                (s0, i64::from(t0), d0.clone()),
                (s1, i64::from(t1), d1.clone()),
            ];
            assert!(probe.mtp_round_pipelined(&ordered, &[]).unwrap().is_empty());
            let swapped = vec![(s1, i64::from(t1), d1), (s0, i64::from(t0), d0)];
            assert!(
                probe.mtp_round_pipelined(&swapped, &[]).is_err(),
                "positional snapshot check must reject swapped slot order"
            );
        }

        let run = |rebalance: bool| {
            let mut backend = make_backend(rebalance);
            let mut state: Vec<(usize, i64, Vec<i32>)> = Vec::new();
            let mut emitted: std::collections::BTreeMap<usize, Vec<i32>> =
                std::collections::BTreeMap::new();
            for prompt in &prompts {
                let slot = backend.admit().unwrap();
                let (tok, drafts) = backend.prefill_chunk_mtp(slot, prompt, None, true).unwrap();
                emitted.entry(slot).or_default().push(tok);
                state.push((slot, i64::from(tok), drafts));
            }
            // Place s1, s2, s3 in group 1 and s4 in group 0, with preferred = 0.
            backend.slot_groups.insert(state[0].0, 1);
            backend.slot_groups.insert(state[1].0, 1);
            backend.slot_groups.insert(state[2].0, 1);
            backend.slot_groups.insert(state[3].0, 0);
            backend.pipeline_next_fill = 0;

            let make_forced = |state: &[(usize, i64, Vec<i32>)],
                               emitted: &std::collections::BTreeMap<usize, Vec<i32>>|
             -> Vec<ForcedRows> {
                state
                    .iter()
                    .enumerate()
                    .map(|(idx, (slot, _, _))| {
                        if emitted[slot].len() == 1 && idx == 2 {
                            vec![(0, 77)]
                        } else if emitted[slot].len() == 1 && idx == 3 {
                            vec![(0, 88)]
                        } else {
                            Vec::new()
                        }
                    })
                    .collect()
            };

            // Round 0: fill step. With rebalance=true, s3 moves to group 0 ahead of s4.
            let fill = backend
                .mtp_round_pipelined(&state, &make_forced(&state, &emitted))
                .unwrap();
            assert!(fill.is_empty());
            if rebalance {
                let staged_slots: Vec<usize> = backend
                    .pipeline_pending
                    .as_ref()
                    .unwrap()
                    .iter()
                    .map(|(slot, _, _)| *slot)
                    .collect();
                assert_eq!(
                    staged_slots,
                    vec![state[2].0, state[3].0],
                    "moved slot s3 must appear ahead of s4 in inputs order"
                );
                assert_eq!(
                    backend.pipeline_forced,
                    vec![vec![(0, 77)], vec![(0, 88)]],
                    "forced rows must stay aligned with rebuilt inputs order"
                );
            }

            // Subsequent pipelined rounds must pass the positional snapshot check cleanly.
            for _ in 1..=6 {
                let forced = make_forced(&state, &emitted);
                let outcomes = backend.mtp_round_pipelined(&state, &forced).unwrap();
                assert!(!outcomes.is_empty());
                for (slot, outcome) in outcomes {
                    let last = *outcome.emitted.last().unwrap();
                    emitted.entry(slot).or_default().extend(outcome.emitted);
                    let entry = state.iter_mut().find(|(s, _, _)| *s == slot).unwrap();
                    entry.1 = i64::from(last);
                    entry.2 = outcome.next_drafts;
                }
            }
            for (slot, outcome) in backend.mtp_pipeline_drain().unwrap() {
                emitted.entry(slot).or_default().extend(outcome.emitted);
            }
            // Take the first 10 tokens per slot to compare prefixes independent
            // of how many rounds each group got before the fixed 6-step cutoff.
            emitted
                .into_iter()
                .map(|(slot, toks)| (slot, toks.into_iter().take(10).collect::<Vec<_>>()))
                .collect::<Vec<_>>()
        };

        let stock = run(false);
        let rebalanced = run(true);
        assert_eq!(rebalanced, stock);
    }

    /// Unit P13 (`--adaptive-mtp`) greedy bit-exactness and uniform-batch
    /// invariant across serial, `--pp-pipeline-mtp`, `--rebalance-groups`,
    /// `--overlap-mixed-turns`, and forced rows for 1, 2, and 4 requests,
    /// including when adaptive `k` varies round-to-round across `1..=4`.
    #[test]
    fn adaptive_mtp_scheduler_is_bit_exact_and_uniform_across_modes() {
        let prompts: Vec<Vec<i64>> = (0..4)
            .map(|i| {
                let script = recital(14 + i * 2);
                let reply: Vec<&[i32]> = script.iter().map(Vec::as_slice).collect();
                let mut prompt = FakeBatchBackend::scripted_prompt(&reply);
                prompt.push(3000 + i as i64);
                prompt
            })
            .collect();

        for count in [1usize, 2, 4] {
            for (pipeline, rebalance, mixed) in [
                (false, false, false),
                (true, false, false),
                (true, true, false),
                (false, false, true),
            ] {
                let run = |adaptive: Option<AdaptiveMtpConfig>, probs: Option<Vec<f32>>| {
                    let mut engine = BatchedScheduler::new(
                        FakeBatchBackend {
                            mtp: 4,
                            adaptive_mtp: adaptive,
                            fake_draft_probs: probs,
                            mtp_pipeline: pipeline,
                            rebalance_groups: rebalance,
                            prefill_overlap: mixed,
                            overlap_mixed_turns: mixed,
                            ..FakeBatchBackend::default()
                        },
                        4,
                        5,
                        1024,
                        vec![super::super::tokenizer::MOCK_EOS as i64],
                    )
                    .with_overlap_mixed_turns(mixed);
                    for i in 0..count {
                        engine.submit(i as u64 + 1, prompts[i].clone(), 20).unwrap();
                    }
                    let mut out: std::collections::BTreeMap<u64, Vec<i32>> =
                        std::collections::BTreeMap::new();
                    let mut events = Vec::new();
                    let mut steps = 0;
                    while !engine.is_idle() {
                        events.clear();
                        engine.step(&mut events).unwrap();
                        for event in &events {
                            if let BatchEvent::Token { id, token } = *event {
                                out.entry(id).or_default().push(token);
                            }
                        }
                        steps += 1;
                        assert!(steps < 500, "scheduler must finish");
                    }
                    let lens = engine.backend().verified_draft_lens.clone();
                    (out, lens)
                };

                let (fixed_out, fixed_lens) = run(None, None);
                assert!(
                    fixed_lens.iter().all(|row| row.iter().all(|&k| k == 4)),
                    "default off must always verify k=4"
                );

                // Varying k across rounds (deterministic pseudo-random confidence per round).
                let (adaptive_out, adaptive_lens) = run(
                    Some(AdaptiveMtpConfig {
                        threshold: 0.45,
                        min_drafts: 1,
                        ..AdaptiveMtpConfig::default()
                    }),
                    None,
                );
                assert_eq!(
                    adaptive_out, fixed_out,
                    "count={count} pipeline={pipeline} rebalance={rebalance} mixed={mixed}"
                );
                assert!(!adaptive_lens.is_empty());
                for row in &adaptive_lens {
                    assert!(!row.is_empty());
                    assert!(
                        row.iter().all(|&k| k == row[0] && (1..=4).contains(&k)),
                        "every verify batch must be strictly uniform: {row:?}"
                    );
                }
                assert!(
                    adaptive_lens.iter().any(|row| row[0] < 4),
                    "early exit must trigger on at least one round: {adaptive_lens:?}"
                );

                // Scripted high confidence: never triggers early exit (always k=4).
                let (high_out, high_lens) = run(
                    Some(AdaptiveMtpConfig {
                        threshold: 0.35,
                        min_drafts: 1,
                        ..AdaptiveMtpConfig::default()
                    }),
                    Some(vec![0.95, 0.95, 0.95, 0.95]),
                );
                assert_eq!(high_out, fixed_out);
                assert!(
                    high_lens.iter().all(|row| row.iter().all(|&k| k == 4)),
                    "high confidence must stay at k=4: {high_lens:?}"
                );

                // Scripted confidence dropping below 0.35 at step 2 -> every round k=2.
                let (k2_out, k2_lens) = run(
                    Some(AdaptiveMtpConfig {
                        threshold: 0.35,
                        min_drafts: 1,
                        ..AdaptiveMtpConfig::default()
                    }),
                    Some(vec![0.5, 0.5, 0.9, 0.9]),
                );
                assert_eq!(k2_out, fixed_out);
                assert!(
                    k2_lens.iter().all(|row| row.iter().all(|&k| k == 2)),
                    "0.5*0.5=0.25 < 0.35 must stop every round at k=2: {k2_lens:?}"
                );
            }
        }
    }

    /// Unit P13 sampled mode (`--draft-sampling` + `--adaptive-mtp`):
    /// - Fixed-seed adaptive runs are 100% deterministic across repeated runs.
    /// - Empirical token frequencies match the exact target distribution `p`
    ///   when adaptive early-exit stops at `k < 4`.
    #[test]
    fn adaptive_mtp_sampled_preserves_target_distribution_and_seed_determinism() {
        let prompt = FakeBatchBackend::scripted_prompt(&[
            &[10, 11, 12],
            &[20, 21, 22],
            &[30, 31, 32],
            &[40, 41, 42],
            &[50, 51, 52],
        ]);
        let run_once = |seed: u64, adaptive: Option<AdaptiveMtpConfig>| {
            let mut engine = BatchedScheduler::new(
                FakeBatchBackend {
                    mtp: 4,
                    draft_sampling: true,
                    adaptive_mtp: adaptive,
                    ..FakeBatchBackend::default()
                },
                2,
                5,
                256,
                vec![super::super::tokenizer::MOCK_EOS as i64],
            );
            let sampling = Sampling {
                temperature: 1.0,
                seed,
                ..Sampling::GREEDY
            };
            engine
                .submit_request(GroupMember {
                    id: 1,
                    prompt_ids: prompt.clone(),
                    max_tokens: 6,
                    sampling,
                    thinking: false,
                })
                .unwrap();
            let mut tokens = Vec::new();
            let mut events = Vec::new();
            while !engine.is_idle() {
                events.clear();
                engine.step(&mut events).unwrap();
                for event in &events {
                    if let BatchEvent::Token { token, .. } = *event {
                        tokens.push(token);
                    }
                }
            }
            (tokens, engine.backend().verified_draft_lens.clone())
        };

        let adaptive = Some(AdaptiveMtpConfig {
            threshold: 0.35,
            min_drafts: 1,
            ..AdaptiveMtpConfig::default()
        });
        // Fixed-seed determinism.
        let (first, lens1) = run_once(42, adaptive);
        let (second, lens2) = run_once(42, adaptive);
        assert_eq!(first, second);
        assert_eq!(lens1, lens2);
        assert!(
            lens1.iter().any(|row| row[0] < 4),
            "sampled adaptive early-exit must trigger: {lens1:?}"
        );

        // Distribution check across 4,000 seeds on reply token 2 (candidates [30, 31, 32]
        // with logits [1.0, 0.5, 0.0]): adaptive and fixed must match exact softmax of p.
        let weights = [1.0_f64.exp(), 0.5_f64.exp(), 0.0_f64.exp()];
        let total: f64 = weights.iter().sum();
        let expected = [weights[0] / total, weights[1] / total, weights[2] / total];
        let mut counts = [0u32; 3];
        let trials = 4_000u64;
        for seed in 0..trials {
            let (tokens, _) = run_once(seed, adaptive);
            match tokens[2] {
                30 => counts[0] += 1,
                31 => counts[1] += 1,
                32 => counts[2] += 1,
                other => panic!("unexpected token {other}"),
            }
        }
        for i in 0..3 {
            let observed = counts[i] as f64 / trials as f64;
            assert!(
                (observed - expected[i]).abs() < 0.025,
                "token {}: observed {observed:.4} vs expected {:.4}",
                30 + i,
                expected[i]
            );
        }
    }

    /// Wave Q30 (`--adaptive-mtp-min-batch 2`):
    /// - With 1 active request (`c1`), drafts full `c1_draft_count` (6) even when
    ///   draft confidence is far below threshold.
    /// - With 2+ active requests (`c2+`), early-exits uniformly identically to
    ///   `min_batch = 1`.
    /// - Preserves 100% bit-exact greedy outputs (serial and pipelined) and exact
    ///   target distribution in sampled mode (`--draft-sampling`).
    #[test]
    fn adaptive_mtp_min_batch_stays_off_at_c1_and_early_exits_at_c2_plus() {
        let prompts: Vec<Vec<i64>> = (0..4)
            .map(|i| {
                let script = recital(10 + i * 2);
                let reply: Vec<&[i32]> = script.iter().map(Vec::as_slice).collect();
                let mut prompt = FakeBatchBackend::scripted_prompt(&reply);
                prompt.push(4000 + i as i64);
                prompt
            })
            .collect();

        let min_batch_2 = Some(AdaptiveMtpConfig {
            threshold: 0.35,
            min_drafts: 1,
            min_batch: 2,
        });
        let low_probs = Some(vec![0.1, 0.1, 0.1, 0.1, 0.1, 0.1]);

        let run_greedy = |count: usize,
                          c1_drafts: Option<usize>,
                          adaptive: Option<AdaptiveMtpConfig>,
                          probs: Option<Vec<f32>>,
                          pipeline: bool| {
            let mut engine = BatchedScheduler::new(
                FakeBatchBackend {
                    mtp: 4,
                    c1_draft_count: c1_drafts,
                    adaptive_mtp: adaptive,
                    fake_draft_probs: probs,
                    mtp_pipeline: pipeline,
                    ..FakeBatchBackend::default()
                },
                4,
                64,
                1024,
                vec![super::super::tokenizer::MOCK_EOS as i64],
            )
            .with_batched_prefill(true);
            for (i, prompt) in prompts.iter().take(count).enumerate() {
                engine.submit(i as u64 + 1, prompt.clone(), 24).unwrap();
            }
            let mut out: std::collections::BTreeMap<u64, Vec<i32>> =
                std::collections::BTreeMap::new();
            let mut events = Vec::new();
            let mut steps = 0;
            while !engine.is_idle() {
                events.clear();
                engine.step(&mut events).unwrap();
                for event in &events {
                    if let BatchEvent::Token { id, token } = *event {
                        out.entry(id).or_default().push(token);
                    }
                }
                steps += 1;
                assert!(steps < 500, "scheduler must finish");
            }
            (out, engine.backend().verified_draft_lens.clone())
        };

        // 1) Solo request (c1) with min_batch=2 and c1_drafts=6:
        //    never early-exits despite p=0.1 < 0.35; every round verifies full k=6,
        //    and greedy tokens are 100% bit-exact against fixed mtp=4.
        let (baseline_c1, _) = run_greedy(1, None, None, None, false);
        let (c1_out, c1_lens) = run_greedy(1, Some(6), min_batch_2, low_probs.clone(), false);
        assert_eq!(c1_out, baseline_c1);
        assert!(!c1_lens.is_empty());
        assert!(
            c1_lens.iter().all(|row| row == &[6]),
            "c1 with min_batch=2 must keep full c1_drafts=6 despite low confidence: {c1_lens:?}"
        );

        // 2) Concurrent c2+ (serial c2/c4 and pipelined c4 so each pipeline group has >= 2):
        //    100% bit-exact greedy output; every batch >= 2 round early-exits at k=1
        //    (matching min_batch=1) while any trailing batch == 1 round keeps full width.
        for (count, pipeline) in [(2usize, false), (4, false), (4, true)] {
            let (baseline, _) = run_greedy(count, None, None, None, pipeline);
            let (mb2_out, mb2_lens) =
                run_greedy(count, Some(6), min_batch_2, low_probs.clone(), pipeline);
            assert_eq!(
                mb2_out, baseline,
                "count={count} pipeline={pipeline} must be bit-exact"
            );
            let batch2_rounds: Vec<&Vec<usize>> =
                mb2_lens.iter().filter(|row| row.len() >= 2).collect();
            assert!(
                !batch2_rounds.is_empty(),
                "count={count} pipeline={pipeline} must run multi-request rounds: {mb2_lens:?}"
            );
            // After the initial prefill round (which drafts per-slot at batch=1),
            // subsequent batch >= 2 decode rounds must early-exit at k=1.
            assert!(
                batch2_rounds.iter().any(|row| row.iter().all(|&k| k == 1)),
                "batch >= 2 rounds must early-exit at k=1 under min_batch=2: {mb2_lens:?}"
            );
        }

        // 3) Sampled mode (--draft-sampling + min_batch=2 + c1_drafts=6):
        //    - At c1 (1 request): stays at full k=6 on every round and matches exact target p.
        //    - At c2 (2 requests): early-exits at k < 4 on batch=2 rounds and matches exact target p.
        let sampled_prompt = FakeBatchBackend::scripted_prompt(&[
            &[10, 11, 12],
            &[20, 21, 22],
            &[30, 31, 32],
            &[40, 41, 42],
            &[50, 51, 52],
        ]);
        let run_sampled = |count: usize, seed: u64| {
            let mut engine = BatchedScheduler::new(
                FakeBatchBackend {
                    mtp: 4,
                    c1_draft_count: Some(6),
                    draft_sampling: true,
                    adaptive_mtp: min_batch_2,
                    ..FakeBatchBackend::default()
                },
                4,
                64,
                256,
                vec![super::super::tokenizer::MOCK_EOS as i64],
            )
            .with_batched_prefill(true);
            for i in 0..count {
                let sampling = Sampling {
                    temperature: 1.0,
                    seed: seed.wrapping_add(i as u64 * 10_000),
                    ..Sampling::GREEDY
                };
                engine
                    .submit_request(GroupMember {
                        id: i as u64 + 1,
                        prompt_ids: sampled_prompt.clone(),
                        max_tokens: 6,
                        sampling,
                        thinking: false,
                    })
                    .unwrap();
            }
            let mut out: std::collections::BTreeMap<u64, Vec<i32>> =
                std::collections::BTreeMap::new();
            let mut events = Vec::new();
            while !engine.is_idle() {
                events.clear();
                engine.step(&mut events).unwrap();
                for event in &events {
                    if let BatchEvent::Token { id, token } = *event {
                        out.entry(id).or_default().push(token);
                    }
                }
            }
            (out, engine.backend().verified_draft_lens.clone())
        };

        let (s1_a, s1_lens_a) = run_sampled(1, 42);
        let (s1_b, s1_lens_b) = run_sampled(1, 42);
        assert_eq!(s1_a, s1_b);
        assert_eq!(s1_lens_a, s1_lens_b);
        assert!(
            s1_lens_a.iter().all(|row| row == &[6]),
            "sampled c1 with min_batch=2 must keep full c1_drafts=6: {s1_lens_a:?}"
        );

        let (s2_a, s2_lens_a) = run_sampled(2, 42);
        let (s2_b, s2_lens_b) = run_sampled(2, 42);
        assert_eq!(s2_a, s2_b);
        assert_eq!(s2_lens_a, s2_lens_b);
        assert!(
            s2_lens_a
                .iter()
                .any(|row| row.len() == 2 && row.iter().all(|&k| k < 4)),
            "sampled c2 with min_batch=2 must early-exit below k=4: {s2_lens_a:?}"
        );

        // Verify exact target distribution for both c1 (full k=6) and c2 (adaptive early-exit).
        let weights = [1.0_f64.exp(), 0.5_f64.exp(), 0.0_f64.exp()];
        let total: f64 = weights.iter().sum();
        let expected = [weights[0] / total, weights[1] / total, weights[2] / total];
        let trials = 4_000u64;
        for count in [1usize, 2] {
            let mut counts = [0u32; 3];
            for seed in 0..trials {
                let (out, _) = run_sampled(count, seed);
                match out[&1][2] {
                    30 => counts[0] += 1,
                    31 => counts[1] += 1,
                    32 => counts[2] += 1,
                    other => panic!("unexpected token {other}"),
                }
            }
            for i in 0..3 {
                let observed = counts[i] as f64 / trials as f64;
                assert!(
                    (observed - expected[i]).abs() < 0.025,
                    "count={count} token {}: observed {observed:.4} vs expected {:.4}",
                    30 + i,
                    expected[i]
                );
            }
        }
    }

    /// `--phase-timing` / periodic acceptance log includes average drafted length
    /// when `--adaptive-mtp` is active and leaves the default-off format untouched.
    #[test]
    fn phase_timing_log_reports_mean_drafted_when_adaptive_mtp_is_active() {
        let interval = MtpTimingInterval {
            calls: 10,
            verify_seconds: 0.1,
            draft_seconds: 0.05,
            gap_seconds: 0.01,
            gaps: 9,
            ..MtpTimingInterval::default()
        };
        let draft = crate::executor::mtp::DraftPhaseTiming::default();
        let off = format_mtp_acceptance_log(256, 256, 1024, 512, 768, 4, false, &interval, draft);
        assert!(
            !off.contains("mean drafted"),
            "default-off log must stay unchanged: {off}"
        );
        assert!(off.contains("mean accepted 2.000/4, mean emitted 3.000 tokens/round"));

        let on = format_mtp_acceptance_log(256, 256, 640, 512, 768, 4, true, &interval, draft);
        assert!(
            on.contains(
                "mean accepted 2.000/4, mean drafted 2.500/4, mean emitted 3.000 tokens/round"
            ),
            "adaptive log must include mean drafted length: {on}"
        );
    }

    fn build_prevalidate_test_package(tensors: &[(&str, Vec<u8>, Option<[u8; 32]>)]) -> Vec<u8> {
        use crate::execution_package::{FORMAT_VERSION, Sha256, TENSOR_ALIGNMENT, sha256};

        let zero_hash = "0".repeat(64);
        let align = TENSOR_ALIGNMENT as usize;
        let data_offset = 16 * 1024usize;
        let mut records = Vec::with_capacity(tensors.len());
        let mut cursor = data_offset;
        for (name, bytes, override_digest) in tensors {
            let digest = match override_digest {
                Some(raw) => Sha256::from_bytes(*raw),
                None => sha256(bytes),
            };
            let hex: String = digest
                .as_bytes()
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect();
            records.push((*name, cursor, bytes.len(), hex));
            cursor += bytes.len().div_ceil(align) * align;
        }
        let total_bytes = cursor;

        let mut manifest = String::new();
        manifest.push_str(FORMAT_VERSION);
        manifest.push('\n');
        manifest.push_str("model synthetic-prevalidate\n");
        manifest.push_str(&format!("config_sha256 {zero_hash}\n"));
        manifest.push_str(&format!("checkpoint shard-0.safetensors {zero_hash}\n"));
        manifest.push_str(&format!("kernel test_kernel sm80 {zero_hash}\n"));
        manifest.push_str("exporter test-exporter rev1\n");
        manifest.push_str("shape gdn_decode 0 1 16 4\n");
        manifest.push_str(&format!("alignment {TENSOR_ALIGNMENT}\n"));
        manifest.push_str(&format!("file_bytes {total_bytes}\n"));
        manifest.push_str("state gdn_conv f32 2,2 row-major\n");
        manifest.push_str("state gdn_recurrent f32 2,2 row-major\n");
        manifest.push_str("state hc_streams bf16 2,2 row-major\n");
        manifest.push_str("state position i32 2 row-major\n");
        manifest.push_str("tolerance layer_output 0.01 0.01\n");
        manifest.push_str("tolerance gdn_recurrent 0.01 0.01\n");
        manifest.push_str("tolerance gdn_conv 0.01 0.01\n");
        manifest.push_str("tolerance hc_pending 0.01 0.01\n");
        manifest.push_str("tolerance logits 0.01 0.01\n");
        manifest.push_str(&format!("tensor_count {}\n", tensors.len()));
        for (name, offset, len, hex) in &records {
            manifest.push_str(&format!(
                "tensor {name} u8 {len} row-major {offset} {len} {hex}\n"
            ));
        }
        for (name, _, _, _) in &records {
            manifest.push_str(&format!("provenance {name} copy {name}\n"));
        }
        manifest.push_str("end\n");
        assert!(manifest.len() <= data_offset);

        let mut package = manifest.into_bytes();
        package.resize(total_bytes, 0);
        for ((_, bytes, _), (_, offset, _, _)) in tensors.iter().zip(&records) {
            package[*offset..*offset + bytes.len()].copy_from_slice(bytes);
        }
        package
    }

    #[test]
    fn concurrent_prevalidation_succeeds_and_preserves_error_precedence() {
        let dir =
            std::env::temp_dir().join(format!("sm80-serve-prevalidate-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let rank1_bytes: Vec<u8> = (0usize..4096).map(|i| ((i * 7 + 3) & 0xff) as u8).collect();
        let mtp_bytes: Vec<u8> = (0usize..8192)
            .map(|i| ((i * 13 + 5) & 0xff) as u8)
            .collect();
        let rank1_valid_path = dir.join("rank1.valid.qep");
        let rank1_corrupt_path = dir.join("rank1.corrupt.qep");
        let mtp_valid_path = dir.join("mtp.valid.qep");
        let mtp_corrupt_path = dir.join("mtp.corrupt.qep");
        let missing_path = dir.join("does-not-exist.qep");

        std::fs::write(
            &rank1_valid_path,
            build_prevalidate_test_package(&[("rank1.weight", rank1_bytes.clone(), None)]),
        )
        .unwrap();
        std::fs::write(
            &rank1_corrupt_path,
            build_prevalidate_test_package(&[(
                "rank1.corrupt_weight",
                rank1_bytes.clone(),
                Some([0xaa; 32]),
            )]),
        )
        .unwrap();
        std::fs::write(
            &mtp_valid_path,
            build_prevalidate_test_package(&[("mtp.weight", mtp_bytes.clone(), None)]),
        )
        .unwrap();
        std::fs::write(
            &mtp_corrupt_path,
            build_prevalidate_test_package(&[(
                "mtp.corrupt_weight",
                mtp_bytes.clone(),
                Some([0xbb; 32]),
            )]),
        )
        .unwrap();

        // Case 1: valid rank1 + valid mtp both pre-validate cleanly.
        let (r1_payload, mtp_payload) = run_with_prevalidated_packages(
            &rank1_valid_path,
            Some(&mtp_valid_path),
            PREVALIDATE_MAX_WORKERS,
            |prevalidator| {
                let r1 = prevalidator.take_rank1()?;
                let r1_data = r1.tensor("rank1.weight").unwrap().1.to_vec();
                let mtp = prevalidator.take_mtp()?.expect("mtp package expected");
                let mtp_data = mtp.tensor("mtp.weight").unwrap().1.to_vec();
                Ok((r1_data, mtp_data))
            },
        )
        .unwrap();
        assert_eq!(r1_payload, rank1_bytes);
        assert_eq!(mtp_payload, mtp_bytes);

        // Case 2: valid rank1 with no mtp returns Ok(None) for take_mtp.
        let no_mtp = run_with_prevalidated_packages(
            &rank1_valid_path,
            None,
            PREVALIDATE_MAX_WORKERS,
            |prevalidator| {
                let r1 = prevalidator.take_rank1()?;
                assert_eq!(r1.tensor("rank1.weight").unwrap().1, rank1_bytes.as_slice());
                assert!(prevalidator.take_mtp()?.is_none());
                Ok(())
            },
        );
        assert!(no_mtp.is_ok());

        // Case 3: rank0 error takes precedence over rank1/mtp open or hash errors.
        for (r1_path, mtp_path) in [
            (&missing_path, Some(missing_path.as_path())),
            (&rank1_corrupt_path, Some(mtp_corrupt_path.as_path())),
        ] {
            let err = run_with_prevalidated_packages(
                r1_path,
                mtp_path,
                PREVALIDATE_MAX_WORKERS,
                |_prevalidator| -> Result<(), Box<dyn Error>> {
                    Err("rank0 load failed first".into())
                },
            )
            .unwrap_err();
            assert_eq!(err.to_string(), "rank0 load failed first");
        }

        // Case 4: rank1 error (open or hash mismatch) takes precedence over mtp error.
        let r1_hash_err = run_with_prevalidated_packages(
            &rank1_corrupt_path,
            Some(&missing_path),
            PREVALIDATE_MAX_WORKERS,
            |prevalidator| {
                let _ = prevalidator.take_rank1()?;
                let _ = prevalidator.take_mtp()?;
                Ok(())
            },
        )
        .unwrap_err();
        assert!(
            r1_hash_err
                .downcast_ref::<ExecutorError>()
                .is_some_and(|e| matches!(e, ExecutorError::Package(_)))
                && r1_hash_err.to_string().contains("rank1.corrupt_weight"),
            "expected rank1 ExecutorError::Package(HashMismatch) to beat mtp error, got {r1_hash_err}"
        );

        let r1_open_err = run_with_prevalidated_packages(
            &missing_path,
            Some(&mtp_corrupt_path),
            PREVALIDATE_MAX_WORKERS,
            |prevalidator| {
                let _ = prevalidator.take_rank1()?;
                let _ = prevalidator.take_mtp()?;
                Ok(())
            },
        )
        .unwrap_err();
        assert!(
            r1_open_err
                .downcast_ref::<std::io::Error>()
                .is_some_and(|io_err| io_err.kind() == std::io::ErrorKind::NotFound),
            "expected rank1 NotFound IO error, got {r1_open_err}"
        );

        // Case 5: mtp error (hash mismatch and open failure) propagates cleanly after valid rank1.
        let mtp_hash_err = run_with_prevalidated_packages(
            &rank1_valid_path,
            Some(&mtp_corrupt_path),
            PREVALIDATE_MAX_WORKERS,
            |prevalidator| {
                let _ = prevalidator.take_rank1()?;
                let _ = prevalidator.take_mtp()?;
                Ok(())
            },
        )
        .unwrap_err();
        assert!(
            mtp_hash_err
                .downcast_ref::<ExecutorError>()
                .is_some_and(|e| matches!(e, ExecutorError::Package(_)))
                && mtp_hash_err.to_string().contains("mtp.corrupt_weight"),
            "expected mtp ExecutorError::Package(HashMismatch), got {mtp_hash_err}"
        );

        let mtp_open_err = run_with_prevalidated_packages(
            &rank1_valid_path,
            Some(&missing_path),
            PREVALIDATE_MAX_WORKERS,
            |prevalidator| {
                let _ = prevalidator.take_rank1()?;
                let _ = prevalidator.take_mtp()?;
                Ok(())
            },
        )
        .unwrap_err();
        assert!(
            mtp_open_err
                .downcast_ref::<std::io::Error>()
                .is_some_and(|io_err| io_err.kind() == std::io::ErrorKind::NotFound),
            "expected mtp NotFound IO error, got {mtp_open_err}"
        );

        // Case 6: panic inside `body` unwinds cleanly through `Prevalidator::drop`
        // (cancelling and joining the background thread without double-panic).
        let panicked = std::panic::catch_unwind(|| {
            let _ = run_with_prevalidated_packages(
                &rank1_valid_path,
                Some(&mtp_valid_path),
                PREVALIDATE_MAX_WORKERS,
                |_prevalidator| -> Result<(), Box<dyn Error>> {
                    panic!("simulated rank0 panic");
                },
            );
        });
        assert!(panicked.is_err());

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn wave_q16_scheduler_passes_next_chunk_hint_only_on_single_mid_prompt_chunks() {
        let backend = FakeBatchBackend {
            prefill_overlap: true,
            ..FakeBatchBackend::default()
        };
        let mut sched =
            BatchedScheduler::new(backend, 2, 4, 4096, Vec::new()).with_batched_prefill(false);
        let prompt: Vec<i64> = (10..21).collect(); // 11 tokens -> chunks [10..14], [14..18], [18..21]
        sched.submit(1, prompt.clone(), 1).unwrap();
        let mut events = Vec::new();
        while !sched.is_idle() {
            sched.step(&mut events).unwrap();
        }
        assert_eq!(
            sched.backend().recorded_prefill_hints,
            vec![
                Some((0, prompt[4..8].to_vec())),
                Some((0, prompt[8..11].to_vec())),
                None,
            ],
            "single-request overlapped prefill must hint exact next chunk on mid-prompt turns and None on final turn"
        );

        // Multi-request batched prefill (`plans.len() > 1`) must pass `None`.
        let backend_batched = FakeBatchBackend {
            prefill_overlap: true,
            ..FakeBatchBackend::default()
        };
        let mut sched_batched = BatchedScheduler::new(backend_batched, 2, 4, 4096, Vec::new())
            .with_batched_prefill(true);
        sched_batched.submit(1, prompt.clone(), 1).unwrap();
        sched_batched.submit(2, prompt.clone(), 1).unwrap();
        let mut events_b = Vec::new();
        sched_batched.step(&mut events_b).unwrap();
        assert_eq!(
            sched_batched.backend().recorded_prefill_hints[0],
            None,
            "multi-request batched prefill must pass None as next_chunk_hint"
        );
    }

    #[test]
    fn wave_q27_mtp_c1_drafts_cli_validation_and_scheduler_joiner_parity() {
        let parse_cfg = |args: &[&str]| -> Result<EngineConfig, String> {
            let mut config = EngineConfig::default();
            let mut iter = args.iter().map(|s| (*s).to_owned());
            while let Some(arg) = iter.next() {
                if !config.apply(&arg, &mut iter)? {
                    return Err(format!("unrecognized {arg}"));
                }
            }
            config.finish()?;
            Ok(config)
        };

        // 1) Default `--mtp 4` without `--mtp-c1-drafts` keeps `max_decode_tokens == None` (0 B delta).
        let base = parse_cfg(&["--mtp", "4", "--mtp-package", "mtp.qep"]).unwrap();
        assert_eq!(base.mtp, 4);
        assert_eq!(base.mtp_c1_drafts, None);
        assert_eq!(base.max_mtp_drafts(), 4);
        assert_eq!(base.c1_effective_mtp(), 4);
        assert_eq!(base.options.max_decode_tokens, None);
        assert!(!base.options.c1_shared_recurrent_k8);

        // 2) Extended `--mtp 5..=7` and `--mtp-c1-drafts 5..=7` auto-size `max_decode_tokens`
        //    and propagate to `mtp_drafter_options`. Only `--mtp <= 4 && --mtp-c1-drafts > 4`
        //    enables `c1_shared_recurrent_k8`.
        for k in 5..=7 {
            let k_str = k.to_string();
            let cfg = parse_cfg(&["--mtp", &k_str, "--mtp-package", "mtp.qep"]).unwrap();
            assert_eq!(cfg.options.max_decode_tokens, Some(k + 1));
            assert!(
                !cfg.options.c1_shared_recurrent_k8,
                "--mtp {k} (>4) must keep per-slot stride-8 recurrent rows"
            );
            assert_eq!(
                mtp_drafter_options(&cfg, None, None, true).max_decode_tokens,
                Some(k + 1)
            );
        }
        let multi_k5_c1_k7 = parse_cfg(&[
            "--mtp",
            "5",
            "--mtp-c1-drafts",
            "7",
            "--mtp-package",
            "mtp.qep",
        ])
        .unwrap();
        assert_eq!(multi_k5_c1_k7.options.max_decode_tokens, Some(8));
        assert!(!multi_k5_c1_k7.options.c1_shared_recurrent_k8);

        let c1_k4 = parse_cfg(&[
            "--mtp",
            "4",
            "--mtp-c1-drafts",
            "4",
            "--mtp-package",
            "mtp.qep",
        ])
        .unwrap();
        assert_eq!(c1_k4.options.max_decode_tokens, None);
        assert!(!c1_k4.options.c1_shared_recurrent_k8);

        let c1_cfg = parse_cfg(&[
            "--mtp",
            "4",
            "--mtp-c1-drafts",
            "6",
            "--mtp-package",
            "mtp.qep",
            "--adaptive-mtp",
            "--adaptive-mtp-min-drafts",
            "2",
        ])
        .unwrap();
        assert_eq!(c1_cfg.mtp, 4);
        assert_eq!(c1_cfg.mtp_c1_drafts, Some(6));
        assert_eq!(c1_cfg.max_mtp_drafts(), 6);
        assert_eq!(c1_cfg.c1_effective_mtp(), 6);
        assert_eq!(c1_cfg.options.max_decode_tokens, Some(7));
        assert!(c1_cfg.options.c1_shared_recurrent_k8);
        assert_eq!(
            mtp_drafter_options(&c1_cfg, None, None, true).max_decode_tokens,
            Some(7)
        );
        assert!(mtp_drafter_options(&c1_cfg, None, None, true).c1_shared_recurrent_k8);

        let c1_k7 = parse_cfg(&[
            "--mtp",
            "4",
            "--mtp-c1-drafts",
            "7",
            "--mtp-package",
            "mtp.qep",
        ])
        .unwrap();
        assert_eq!(c1_k7.options.max_decode_tokens, Some(8));
        assert!(c1_k7.options.c1_shared_recurrent_k8);

        // 3) Invalid flag combinations are cleanly rejected.
        assert!(parse_cfg(&["--mtp", "8", "--mtp-package", "mtp.qep"]).is_err());
        assert!(parse_cfg(&["--mtp-c1-drafts", "6"]).is_err());
        assert!(
            parse_cfg(&[
                "--mtp",
                "4",
                "--mtp-c1-drafts",
                "0",
                "--mtp-package",
                "mtp.qep"
            ])
            .is_err()
        );
        assert!(
            parse_cfg(&[
                "--mtp",
                "4",
                "--mtp-c1-drafts",
                "8",
                "--mtp-package",
                "mtp.qep"
            ])
            .is_err()
        );
        assert!(
            parse_cfg(&[
                "--package",
                "ink.qep",
                "--dspark-package",
                "ds.qep",
                "--mtp",
                "4",
                "--mtp-c1-drafts",
                "6",
            ])
            .is_err()
        );
        assert!(
            parse_cfg(&[
                "--mtp",
                "4",
                "--mtp-c1-drafts",
                "6",
                "--mtp-package",
                "mtp.qep",
                "--adaptive-mtp",
                "--adaptive-mtp-min-drafts",
                "5",
            ])
            .is_err()
        );

        // 4) Scheduler c1 -> c2 -> c1 joiner transition is bit-exact against solo mtp=4
        //    in both serial and pipelined MTP modes, and verifies 7 drafts at c1 vs 4 at c2.
        let prompt_a: Vec<i64> = (100..112).collect();
        let prompt_b: Vec<i64> = (200..212).collect();
        let collect_tokens = |events: &[BatchEvent], req_id: u64| -> Vec<i32> {
            events
                .iter()
                .filter_map(|ev| match *ev {
                    BatchEvent::Token { id, token } if id == req_id => Some(token),
                    _ => None,
                })
                .collect()
        };
        let run_solo = |prompt: &[i64], max_tokens: usize| -> Vec<i32> {
            let mut sched = BatchedScheduler::new(
                FakeBatchBackend {
                    mtp: 4,
                    ..FakeBatchBackend::default()
                },
                4,
                8,
                4096,
                Vec::new(),
            );
            sched.submit(1, prompt.to_vec(), max_tokens).unwrap();
            let mut events = Vec::new();
            while !sched.is_idle() {
                sched.step(&mut events).unwrap();
            }
            collect_tokens(&events, 1)
        };
        let expected_a = run_solo(&prompt_a, 32);
        let expected_b = run_solo(&prompt_b, 12);

        for pipeline in [false, true] {
            let mut sched = BatchedScheduler::new(
                FakeBatchBackend {
                    mtp: 4,
                    c1_draft_count: Some(7),
                    mtp_pipeline: pipeline,
                    ..FakeBatchBackend::default()
                },
                4,
                8,
                4096,
                Vec::new(),
            );
            let mut events = Vec::new();
            // Start A solo (c1 -> drafts 7).
            sched.submit(1, prompt_a.clone(), 32).unwrap();
            for _ in 0..4 {
                sched.step(&mut events).unwrap();
            }
            // Join B mid-stream (c1 -> c2 -> normalizes to 4 drafts).
            sched.submit(2, prompt_b.clone(), 12).unwrap();
            while !sched.is_idle() {
                sched.step(&mut events).unwrap();
            }
            assert_eq!(
                collect_tokens(&events, 1),
                expected_a,
                "request A tokens must be bit-exact across c1->c2->c1 (pipeline={pipeline})"
            );
            assert_eq!(
                collect_tokens(&events, 2),
                expected_b,
                "request B tokens must be bit-exact across joiner transition (pipeline={pipeline})"
            );
            let lens = &sched.backend().verified_draft_lens;
            assert!(
                lens.iter().any(|row| row == &[7]),
                "must verify 7 drafts while running solo at c1 (pipeline={pipeline}): {lens:?}"
            );
            assert!(
                lens.iter().any(|row| row.iter().all(|&k| k == 4)),
                "must drop to 4 drafts when c2 is active (pipeline={pipeline}): {lens:?}"
            );
        }
    }

    #[test]
    fn inkling2_thinking_budget_exits_on_content_text_and_preserves_full_abc_answer() {
        use super::super::inkling2::Inkling2TokenIds;
        use super::super::tokenizer::{
            MOCK_INKLING2_CONTENT_TEXT, MOCK_INKLING2_CONTENT_THINKING, MOCK_INKLING2_END_MESSAGE,
            MOCK_INKLING2_END_SAMPLING, MockTokenizer,
        };

        let ids = Inkling2TokenIds::resolve(&mut MockTokenizer::inkling2()).unwrap();
        let budget = ThinkingBudget::inkling2(3, MOCK_INKLING2_END_MESSAGE, &ids);
        assert!(budget.is_exit(MOCK_INKLING2_END_MESSAGE));
        assert!(budget.is_exit(MOCK_INKLING2_CONTENT_TEXT));

        // 1) Speculative simulation: Open with 1 reasoning token followed by content_text + ABC
        //    must NOT force END_MESSAGE onto 'B'.
        let open_state = DecodingState {
            generated: 2,
            last_token: i32::from(b'X'),
            drafts: Vec::new(),
            reply: vec![MOCK_INKLING2_CONTENT_THINKING, i32::from(b'X')],
            think_budget: ThinkBudgetState::Open { budget, counted: 1 },
        };
        assert_eq!(
            budget_forced_row(
                budget,
                &open_state,
                &[
                    MOCK_INKLING2_CONTENT_TEXT,
                    i32::from(b'A'),
                    i32::from(b'B'),
                    i32::from(b'C'),
                ],
            ),
            None,
            "content_text inside drafts exits reasoning before budget=3 fires"
        );
        // Speculative WaitingForOpen: content_thinking + 1 reasoning + content_text + AB -> no force.
        let waiting_state = DecodingState {
            generated: 0,
            last_token: 1,
            drafts: Vec::new(),
            reply: Vec::new(),
            think_budget: ThinkBudgetState::WaitingForOpen { budget },
        };
        assert_eq!(
            budget_forced_row(
                budget,
                &waiting_state,
                &[
                    MOCK_INKLING2_CONTENT_THINKING,
                    i32::from(b'X'),
                    MOCK_INKLING2_CONTENT_TEXT,
                    i32::from(b'A'),
                    i32::from(b'B'),
                ],
            ),
            None,
            "content_text inside WaitingForOpen drafts exits reasoning cleanly"
        );

        // 2) End-to-end scheduler (both plain decode and MTP=4): budget=3 with 1 reasoning token
        //    + content_text + "ABC" + end_message must emit the entire "ABC" answer intact.
        let expected = vec![
            MOCK_INKLING2_CONTENT_THINKING,
            i32::from(b'X'),
            MOCK_INKLING2_CONTENT_TEXT,
            i32::from(b'A'),
            i32::from(b'B'),
            i32::from(b'C'),
            MOCK_INKLING2_END_MESSAGE,
            MOCK_INKLING2_END_SAMPLING,
        ];
        let reply_steps: Vec<&[i32]> = expected.iter().map(std::slice::from_ref).collect();
        let prompt = FakeBatchBackend::scripted_prompt(&reply_steps);

        for mtp in [0, 4] {
            let mut scheduler = BatchedScheduler::new(
                FakeBatchBackend {
                    eos_token: MOCK_INKLING2_END_SAMPLING,
                    mtp,
                    ..FakeBatchBackend::default()
                },
                2,
                4,
                128,
                vec![i64::from(MOCK_INKLING2_END_SAMPLING)],
            )
            .with_thinking_budget(Some(budget));
            scheduler
                .submit_request(GroupMember {
                    id: 1,
                    prompt_ids: prompt.clone(),
                    max_tokens: 32,
                    sampling: Sampling::GREEDY,
                    thinking: true,
                })
                .unwrap();
            let mut outputs = std::collections::HashMap::new();
            run_to_idle(&mut scheduler, &mut outputs);
            assert_eq!(
                outputs[&1].0, expected,
                "full ABC answer must remain intact after content_text exit (mtp={mtp})"
            );
            assert_eq!(scheduler.thinking_budget_closes(), 0);
        }
    }

    #[test]
    fn batched_mtp_admits_60_plus_1_at_context_64_and_skips_draft_chain_on_completion() {
        use super::super::tokenizer::MOCK_EOS;

        // 1) 60-token prompt + 1 requested output at context 64 with 6 drafts must be admitted
        //    cleanly and run zero verification/draft rounds.
        let mut sched_64 = BatchedScheduler::new(
            FakeBatchBackend {
                mtp: 6,
                ..FakeBatchBackend::default()
            },
            2,
            16,
            64,
            vec![i64::from(MOCK_EOS)],
        );
        assert!(sched_64.validate(60, 1).is_ok());
        assert!(sched_64.validate(63, 1).is_ok());
        assert_eq!(sched_64.validate(64, 1).unwrap_err().status, 400);
        // Multi-token replies reserve K - 1 = 5: 57 + 2 + 5 = 64 fits; 58 + 2 + 5 = 65 refuses.
        assert!(sched_64.validate(57, 2).is_ok());
        assert_eq!(sched_64.validate(58, 2).unwrap_err().status, 400);

        let prompt_60: Vec<i64> = (1..=60).collect();
        sched_64.submit(1, prompt_60, 1).unwrap();
        let mut outputs = std::collections::HashMap::new();
        run_to_idle(&mut sched_64, &mut outputs);
        assert_eq!(outputs[&1].0.len(), 1);
        assert_eq!(sched_64.backend().mtp_calls, 0);
        assert_eq!(sched_64.backend().draft_chains_run, 0);
        assert_eq!(sched_64.backend().drafted_slots, 0);

        // 2) Completing on max_tokens (both serial and pipelined MTP) must run zero wasted
        //    next-round draft chains.
        for pipeline in [false, true] {
            let mut sched = BatchedScheduler::new(
                FakeBatchBackend {
                    mtp: 4,
                    mtp_pipeline: pipeline,
                    ..FakeBatchBackend::default()
                },
                2,
                8,
                64,
                vec![i64::from(MOCK_EOS)],
            );
            // Prefill produces 1 token, then 1 verify round emits >= 1 token reaching cap 2.
            sched.submit(1, vec![10, 20, 30], 2).unwrap();
            let mut outputs = std::collections::HashMap::new();
            run_to_idle(&mut sched, &mut outputs);
            assert_eq!(outputs[&1].0.len(), 2);
            assert_eq!(outputs[&1].1, Some(false));
            assert_eq!(sched.backend().mtp_calls, 1);
            assert_eq!(
                sched.backend().draft_chains_run,
                0,
                "cap-completing round must not launch a wasted draft chain (pipeline={pipeline})"
            );
            assert_eq!(sched.backend().drafted_slots, 0);
        }

        // 3) Completing on EOS inside a verify round must also run zero wasted draft chains.
        let eos_prompt = FakeBatchBackend::scripted_prompt(&[&[65], &[MOCK_EOS]]);
        let mut sched_eos = BatchedScheduler::new(
            FakeBatchBackend {
                mtp: 4,
                ..FakeBatchBackend::default()
            },
            2,
            8,
            64,
            vec![i64::from(MOCK_EOS)],
        );
        sched_eos.submit(1, eos_prompt, 32).unwrap();
        let mut outputs = std::collections::HashMap::new();
        run_to_idle(&mut sched_eos, &mut outputs);
        assert_eq!(outputs[&1].0, vec![65, MOCK_EOS]);
        assert_eq!(outputs[&1].1, Some(true));
        assert_eq!(sched_eos.backend().mtp_calls, 1);
        assert_eq!(
            sched_eos.backend().draft_chains_run,
            0,
            "EOS-completing round must not launch a wasted draft chain"
        );
        assert_eq!(sched_eos.backend().drafted_slots, 0);
    }

    #[test]
    fn qwen_serial_prefill_chunks_abort_cleanly_after_chunk_one() {
        let prompt: Vec<i64> = (1..=10).collect();
        let chunks: Vec<&[i64]> = prompt.chunks(2).collect();
        assert_eq!(chunks.len(), 5);

        let mut chunks_run = 0usize;
        let mut absorbs_run = 0usize;
        let disconnected = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&disconnected);
        let mut dummy_ctx = ();
        let outcome = run_serial_prefill_chunks(
            &mut dummy_ctx,
            &chunks,
            &mut || flag.load(Ordering::Relaxed),
            |_ctx, index, _chunk| {
                chunks_run += 1;
                if index == 0 {
                    // Client disconnects while chunk 1 is running.
                    disconnected.store(true, Ordering::Relaxed);
                }
                Ok(index)
            },
            |_ctx, _index, _chunk, _is_last, _step| {
                absorbs_run += 1;
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(outcome, None, "must abort cleanly after chunk 1");
        assert_eq!(chunks_run, 1, "must not run chunks 2..5 after disconnect");
        assert_eq!(
            absorbs_run, 0,
            "must skip drafter absorb once disconnect is observed"
        );
    }

    #[test]
    fn wave_d10_cli_flags_default_off_validate_prereqs_and_propagate_to_drafter() {
        let parse_cfg = |args: &[&str]| -> Result<EngineConfig, String> {
            let mut config = EngineConfig::default();
            let mut iter = args.iter().map(|s| (*s).to_owned());
            while let Some(arg) = iter.next() {
                if !config.apply(&arg, &mut iter)? {
                    return Err(format!("unrecognized {arg}"));
                }
            }
            config.finish()?;
            Ok(config)
        };

        let base = parse_cfg(&[]).unwrap();
        assert!(!base.options.qwen_moe_w2_dp);
        assert!(!base.options.fast_argmax_cuda);
        assert!(!base.options.gdn_fused_norm);
        assert!(!base.mtp_c1_adaptive_ema);

        // D10a: --qwen-moe-w2-dp requires --marlin-moe-fast and --marlin-moe-fast-config auto.
        let err = parse_cfg(&["--qwen-moe-w2-dp"]).err().unwrap();
        assert!(err.contains("--qwen-moe-w2-dp"), "{err}");
        let err = parse_cfg(&[
            "--moe-backend",
            "marlin",
            "--marlin-moe-fast",
            "--marlin-moe-fast-config",
            "marlin_nvfp4_fast_m8_k64_n128_t128_s3",
            "--qwen-moe-w2-dp",
        ])
        .err()
        .unwrap();
        assert!(err.contains("--marlin-moe-fast-config auto"), "{err}");
        let d10a = parse_cfg(&[
            "--moe-backend",
            "marlin",
            "--marlin-moe-fast",
            "--qwen-moe-w2-dp",
        ])
        .unwrap();
        assert!(d10a.options.qwen_moe_w2_dp);
        assert!(mtp_drafter_options(&d10a, None, None, true).qwen_moe_w2_dp);

        // D10b: --fast-argmax-cuda requires --fast-draft-sampling and propagates to drafter.
        let err = parse_cfg(&["--fast-argmax-cuda"]).err().unwrap();
        assert!(err.contains("--fast-argmax-cuda"), "{err}");
        let d10b = parse_cfg(&["--fast-draft-sampling", "--fast-argmax-cuda"]).unwrap();
        assert!(d10b.options.fast_argmax_cuda);
        assert!(mtp_drafter_options(&d10b, None, None, true).fast_argmax_cuda);

        // D12: --fast-presence-topk20 defaults off, requires --fast-draft-sampling,
        // and stays disabled on the MTP drafter (target Rank-1 only).
        assert!(!base.options.fast_presence_topk20);
        let err = parse_cfg(&["--fast-presence-topk20"]).err().unwrap();
        assert!(err.contains("--fast-presence-topk20"), "{err}");
        let d12 = parse_cfg(&["--fast-draft-sampling", "--fast-presence-topk20"]).unwrap();
        assert!(d12.options.fast_presence_topk20);
        assert!(!mtp_drafter_options(&d12, None, None, true).fast_presence_topk20);

        // D10c: --gdn-fused-norm requires --gdn-decode-fast.
        let err = parse_cfg(&["--gdn-kernels", "cuda-warp", "--gdn-fused-norm"])
            .err()
            .unwrap();
        assert!(err.contains("--gdn-fused-norm"), "{err}");
        let d10c = parse_cfg(&[
            "--gdn-kernels",
            "cuda-warp",
            "--gdn-decode-fast",
            "--gdn-fused-norm",
        ])
        .unwrap();
        assert!(d10c.options.gdn_fused_norm);

        // D10d: --mtp-c1-adaptive-ema requires --mtp-c1-drafts >= 6.
        let err = parse_cfg(&["--mtp-c1-adaptive-ema"]).err().unwrap();
        assert!(err.contains("--mtp-c1-adaptive-ema"), "{err}");
        let err = parse_cfg(&[
            "--mtp",
            "4",
            "--mtp-package",
            "mtp.qep",
            "--gdn-kernels",
            "cuda-warp",
            "--gdn-decode-fast",
            "--mtp-c1-drafts",
            "5",
            "--mtp-c1-adaptive-ema",
        ])
        .err()
        .unwrap();
        assert!(err.contains("--mtp-c1-drafts 6 or more"), "{err}");
        let d10d = parse_cfg(&[
            "--mtp",
            "4",
            "--mtp-package",
            "mtp.qep",
            "--gdn-kernels",
            "cuda-warp",
            "--gdn-decode-fast",
            "--mtp-c1-drafts",
            "7",
            "--mtp-c1-adaptive-ema",
        ])
        .unwrap();
        assert!(d10d.mtp_c1_adaptive_ema);
        assert_eq!(d10d.mtp_c1_drafts, Some(7));
    }

    #[test]
    fn wave_d10d_c1_adaptive_ema_buckets_hysteresis_reset_and_c2_untouched() {
        use super::super::tokenizer::MOCK_EOS;

        // 1. Unit tests of 2-bucket C1AdaptiveEma state machine:
        //    alpha=0.25, init=4.0, LOW_ENTER=2.45, LOW_EXIT=2.65.
        let mut ema = C1AdaptiveEma::new();
        assert_eq!(ema.ema(), 4.0);
        assert_eq!(ema.bucket(), C1EmaBucket::High);
        assert_eq!(ema.draft_count(7), 7);
        assert_eq!(ema.draft_count(6), 6);

        // Short prompt (acc >= 3.0) stays locked in High = c1_drafts forever.
        let mut short_ema = C1AdaptiveEma::new();
        for _ in 0..20 {
            short_ema.observe(3);
            assert_eq!(short_ema.bucket(), C1EmaBucket::High);
            assert_eq!(short_ema.draft_count(7), 7);
        }

        // Sustained low acceptance (acc = 1): holds High above 2.45, then drops High -> Low (k = 4).
        ema.observe(1); // 3.25 >= 2.45 -> High
        assert_eq!(ema.bucket(), C1EmaBucket::High);
        ema.observe(1); // 2.6875 >= 2.45 -> High
        assert_eq!(ema.bucket(), C1EmaBucket::High);
        ema.observe(1); // 2.265625 < 2.45 -> Low
        assert!(ema.ema() < C1AdaptiveEma::LOW_ENTER);
        assert_eq!(ema.bucket(), C1EmaBucket::Low);
        assert_eq!(ema.draft_count(7), 4);
        assert_eq!(ema.draft_count(6), 4);

        // Hysteresis band [2.45, 2.65]: holds High on the way down and holds Low on the way up.
        let mut hys = C1AdaptiveEma::new();
        for _ in 0..5 {
            hys.observe(2);
        }
        assert!(
            (C1AdaptiveEma::LOW_ENTER..=C1AdaptiveEma::LOW_EXIT).contains(&hys.ema()),
            "expected ema in [2.45, 2.65], got {}",
            hys.ema()
        );
        assert_eq!(
            hys.bucket(),
            C1EmaBucket::High,
            "High must hold inside hysteresis band 2.45..=2.65"
        );
        hys.observe(2); // ~2.356 < 2.45 -> Low
        assert!(hys.ema() < C1AdaptiveEma::LOW_ENTER);
        assert_eq!(hys.bucket(), C1EmaBucket::Low);
        assert_eq!(hys.draft_count(7), 4);

        hys.observe(3); // ~2.517 in [2.45, 2.65] -> stays Low!
        assert!((C1AdaptiveEma::LOW_ENTER..=C1AdaptiveEma::LOW_EXIT).contains(&hys.ema()));
        assert_eq!(hys.bucket(), C1EmaBucket::Low);
        hys.observe(3); // ~2.638 <= 2.65 -> stays Low!
        assert!((C1AdaptiveEma::LOW_ENTER..=C1AdaptiveEma::LOW_EXIT).contains(&hys.ema()));
        assert_eq!(hys.bucket(), C1EmaBucket::Low);
        hys.observe(3); // ~2.728 > 2.65 -> High!
        assert!(hys.ema() > C1AdaptiveEma::LOW_EXIT);
        assert_eq!(hys.bucket(), C1EmaBucket::High);
        assert_eq!(hys.draft_count(7), 7);

        // Reset on admit/fork/release in FakeBatchBackend.
        let mut fake_reset = FakeBatchBackend {
            mtp: 4,
            c1_draft_count: Some(7),
            c1_adaptive_ema: true,
            slot_limit: 4,
            ..FakeBatchBackend::default()
        };
        let src_slot = fake_reset.admit().unwrap();
        assert_eq!(
            fake_reset.slots[&src_slot].c1_ema.unwrap().bucket(),
            C1EmaBucket::High
        );
        // Push source EMA down to Low, then fork -> forked slot must start fresh in High (4.0).
        for _ in 0..4 {
            fake_reset
                .slots
                .get_mut(&src_slot)
                .unwrap()
                .c1_ema
                .as_mut()
                .unwrap()
                .observe(0);
        }
        assert_eq!(
            fake_reset.slots[&src_slot].c1_ema.unwrap().bucket(),
            C1EmaBucket::Low
        );
        let forked_slot = fake_reset.fork(src_slot).unwrap();
        let forked_ema = fake_reset.slots[&forked_slot].c1_ema.unwrap();
        assert_eq!(forked_ema.bucket(), C1EmaBucket::High);
        assert_eq!(forked_ema.ema(), C1AdaptiveEma::INITIAL_EMA);
        fake_reset.release(forked_slot).unwrap();
        fake_reset.release(src_slot).unwrap();

        // 2. End-to-end BatchedScheduler test: solo c1 adapts draft length cleanly (7 -> 4 -> 7,
        //    never stopping at an intermediate bucket) while preserving 100% lossless bit-exact
        //    output vs fixed c1=7, resets on release, and leaves c2+ batching untouched on --mtp 4!
        let mut scripted: Vec<&[i32]> = vec![&[65]]; // gen 0 (prefill)
        for _ in 0..6 {
            // 1 accepted + 1 bonus per round -> pulls EMA from 4.0 down into Low (4).
            scripted.push(&[65]);
            scripted.push(&[65, 66]);
        }
        // High-acceptance tail -> climbs EMA back from Low (4) -> High (7).
        scripted.extend(std::iter::repeat_n(&[65i32][..], 48));
        let prompt = FakeBatchBackend::scripted_prompt(&scripted);
        let run_solo = |ema_on: bool| -> (Vec<i32>, Vec<Vec<usize>>, Vec<Vec<usize>>) {
            let mut sched = BatchedScheduler::new(
                FakeBatchBackend {
                    mtp: 4,
                    c1_draft_count: Some(7),
                    c1_adaptive_ema: ema_on,
                    slot_limit: 4,
                    ..FakeBatchBackend::default()
                },
                4,
                64,
                256,
                vec![i64::from(MOCK_EOS)],
            );
            sched.submit(1, prompt.clone(), 55).unwrap();
            let mut outputs = std::collections::HashMap::new();
            run_to_idle(&mut sched, &mut outputs);
            let first_lens = sched.backend().verified_draft_lens.clone();
            let first_out = outputs.remove(&1).unwrap().0;
            // Second request after slot release must start fresh at k = 7 (EMA reset!).
            sched.submit(2, prompt.clone(), 12).unwrap();
            run_to_idle(&mut sched, &mut outputs);
            let second_lens = sched.backend().verified_draft_lens[first_lens.len()..].to_vec();
            (first_out, first_lens, second_lens)
        };
        let (ref_tokens, ref_lens, _) = run_solo(false);
        let (ema_tokens, ema_lens, second_ema_lens) = run_solo(true);
        assert_eq!(
            ema_tokens, ref_tokens,
            "c1 adaptive EMA must be 100% lossless"
        );
        assert!(ref_lens.len() >= 5 && ref_lens.iter().all(|row| row == &[7]));
        assert_eq!(ema_lens.first().unwrap(), &[7]);
        assert_eq!(ema_lens.last().unwrap(), &[7]);
        assert!(
            ema_lens.iter().any(|row| row == &[4]) && !ema_lens.iter().any(|row| row == &[6]),
            "expected 2-bucket EMA to drop directly 7 -> 4 and climb back to 7, got {ema_lens:?}"
        );
        // After release, the next solo request starts fresh at High (k=7).
        assert_eq!(second_ema_lens.first().unwrap(), &[7]);

        // 3. c2+ batching stays untouched at mtp=4 even when c1_adaptive_ema is enabled.
        let mut sched_c2 = BatchedScheduler::new(
            FakeBatchBackend {
                mtp: 4,
                c1_draft_count: Some(7),
                c1_adaptive_ema: true,
                slot_limit: 4,
                ..FakeBatchBackend::default()
            },
            4,
            64,
            256,
            vec![i64::from(MOCK_EOS)],
        );
        sched_c2.submit(1, prompt.clone(), 24).unwrap();
        sched_c2.submit(2, prompt.clone(), 24).unwrap();
        let mut outputs_c2 = std::collections::HashMap::new();
        run_to_idle(&mut sched_c2, &mut outputs_c2);
        let c2_rows: Vec<_> = sched_c2
            .backend()
            .verified_draft_lens
            .iter()
            .filter(|row| row.len() == 2)
            .collect();
        assert!(
            !c2_rows.is_empty() && c2_rows.iter().all(|row| *row == &[4, 4]),
            "c2+ batches must stay untouched on mtp=4, got {:?}",
            sched_c2.backend().verified_draft_lens
        );
    }

    #[test]
    fn wave_d10d_c1_adaptive_ema_pipelined_scheduler_and_c2_untouched() {
        use super::super::tokenizer::MOCK_EOS;

        let mut scripted: Vec<&[i32]> = vec![&[65]]; // gen 0 (prefill)
        for _ in 0..6 {
            // 1 accepted + 1 bonus per round -> pulls EMA from 4.0 down into Low (4).
            scripted.push(&[65]);
            scripted.push(&[65, 66]);
        }
        // High-acceptance tail -> climbs EMA back from Low (4) -> High (7).
        scripted.extend(std::iter::repeat_n(&[65i32][..], 48));
        let prompt = FakeBatchBackend::scripted_prompt(&scripted);

        let run_solo_pipelined = |ema_on: bool| -> (Vec<i32>, Vec<Vec<usize>>, Vec<Vec<usize>>) {
            let mut sched = BatchedScheduler::new(
                FakeBatchBackend {
                    mtp: 4,
                    mtp_pipeline: true,
                    c1_draft_count: Some(7),
                    c1_adaptive_ema: ema_on,
                    slot_limit: 4,
                    ..FakeBatchBackend::default()
                },
                4,
                64,
                256,
                vec![i64::from(MOCK_EOS)],
            );
            sched.submit(1, prompt.clone(), 55).unwrap();
            let mut outputs = std::collections::HashMap::new();
            run_to_idle(&mut sched, &mut outputs);
            assert!(!sched.backend().mtp_pipeline_pending());
            let first_lens = sched.backend().verified_draft_lens.clone();
            let first_out = outputs.remove(&1).unwrap().0;
            // Second request after release starts fresh at k = 7.
            sched.submit(2, prompt.clone(), 12).unwrap();
            run_to_idle(&mut sched, &mut outputs);
            let second_lens = sched.backend().verified_draft_lens[first_lens.len()..].to_vec();
            (first_out, first_lens, second_lens)
        };
        let (ref_tokens, ref_lens, _) = run_solo_pipelined(false);
        let (ema_tokens, ema_lens, second_ema_lens) = run_solo_pipelined(true);
        assert_eq!(
            ema_tokens, ref_tokens,
            "pipelined c1 adaptive EMA must remain 100% lossless"
        );
        assert!(ref_lens.len() >= 5 && ref_lens.iter().all(|row| row == &[7]));
        assert_eq!(ema_lens.first().unwrap(), &[7]);
        assert_eq!(ema_lens.last().unwrap(), &[7]);
        assert!(
            ema_lens.iter().any(|row| row == &[4]) && !ema_lens.iter().any(|row| row == &[6]),
            "expected pipelined 2-bucket EMA to drop directly 7 -> 4 and climb back to 7, got {ema_lens:?}"
        );
        assert_eq!(second_ema_lens.first().unwrap(), &[7]);

        // c2+ batching stays untouched at mtp=4 even with mtp_pipeline: true + c1_adaptive_ema: true.
        // Use 4 requests (2 in each pipeline group) and also check while all requests are live.
        let mut sched_c2 = BatchedScheduler::new(
            FakeBatchBackend {
                mtp: 4,
                mtp_pipeline: true,
                c1_draft_count: Some(7),
                c1_adaptive_ema: true,
                slot_limit: 4,
                ..FakeBatchBackend::default()
            },
            4,
            64,
            256,
            vec![i64::from(MOCK_EOS)],
        );
        for id in 1..=4 {
            sched_c2.submit(id, prompt.clone(), 24).unwrap();
        }
        let mut outputs_c2 = std::collections::HashMap::new();
        run_to_idle(&mut sched_c2, &mut outputs_c2);
        let c2_rows: Vec<_> = sched_c2
            .backend()
            .verified_draft_lens
            .iter()
            .filter(|row| row.len() >= 2)
            .collect();
        assert!(
            !c2_rows.is_empty() && c2_rows.iter().all(|row| row.iter().all(|&k| k == 4)),
            "pipelined c2+ batches must stay untouched on mtp=4, got {:?}",
            sched_c2.backend().verified_draft_lens
        );
    }

    #[test]
    fn wave_d13b_mtp_c1_deep_drafts_cli_validation() {
        let parse_cfg = |args: &[&str]| -> Result<EngineConfig, String> {
            let mut config = EngineConfig::default();
            let mut iter = args.iter().map(|s| (*s).to_owned());
            while let Some(arg) = iter.next() {
                if !config.apply(&arg, &mut iter)? {
                    return Err(format!("unrecognized {arg}"));
                }
            }
            config.finish()?;
            Ok(config)
        };

        // Defaults: off (`None`), default deep context threshold 32,768.
        let base = parse_cfg(&[]).unwrap();
        assert_eq!(base.mtp_c1_deep_drafts, None);
        assert_eq!(base.mtp_c1_deep_context, None);
        assert_eq!(base.effective_mtp_c1_deep_context(), 32_768);

        // Requires --mtp and --mtp-c1-drafts.
        let err = parse_cfg(&["--mtp-c1-deep-drafts", "4"]).err().unwrap();
        assert!(err.contains("--mtp-c1-deep-drafts"), "{err}");

        let err = parse_cfg(&[
            "--mtp",
            "4",
            "--mtp-package",
            "mtp.qep",
            "--mtp-c1-deep-drafts",
            "4",
        ])
        .err()
        .unwrap();
        assert!(err.contains("--mtp-c1-drafts"), "{err}");

        // Bounds: 1 <= deep <= c1_drafts.
        let err = parse_cfg(&[
            "--mtp",
            "4",
            "--mtp-package",
            "mtp.qep",
            "--gdn-kernels",
            "cuda-warp",
            "--gdn-decode-fast",
            "--mtp-c1-drafts",
            "6",
            "--mtp-c1-deep-drafts",
            "0",
        ])
        .err()
        .unwrap();
        assert!(err.contains("--mtp-c1-deep-drafts"), "{err}");

        let err = parse_cfg(&[
            "--mtp",
            "4",
            "--mtp-package",
            "mtp.qep",
            "--gdn-kernels",
            "cuda-warp",
            "--gdn-decode-fast",
            "--mtp-c1-drafts",
            "6",
            "--mtp-c1-deep-drafts",
            "7",
        ])
        .err()
        .unwrap();
        assert!(err.contains("1..=6"), "{err}");

        // --mtp-c1-deep-context requires --mtp-c1-deep-drafts and >= 1.
        let err = parse_cfg(&["--mtp-c1-deep-context", "32768"])
            .err()
            .unwrap();
        assert!(err.contains("--mtp-c1-deep-drafts"), "{err}");

        let err = parse_cfg(&[
            "--mtp",
            "4",
            "--mtp-package",
            "mtp.qep",
            "--gdn-kernels",
            "cuda-warp",
            "--gdn-decode-fast",
            "--mtp-c1-drafts",
            "7",
            "--mtp-c1-deep-drafts",
            "4",
            "--mtp-c1-deep-context",
            "0",
        ])
        .err()
        .unwrap();
        assert!(err.contains("--mtp-c1-deep-context"), "{err}");

        // Cannot combine --mtp-c1-deep-drafts with --mtp-c1-adaptive-ema.
        let err = parse_cfg(&[
            "--mtp",
            "4",
            "--mtp-package",
            "mtp.qep",
            "--gdn-kernels",
            "cuda-warp",
            "--gdn-decode-fast",
            "--mtp-c1-drafts",
            "7",
            "--mtp-c1-deep-drafts",
            "4",
            "--mtp-c1-adaptive-ema",
        ])
        .err()
        .unwrap();
        assert!(err.contains("cannot be combined"), "{err}");

        // Rejected on Inkling-2.
        let err = parse_cfg(&[
            "--package",
            "inkling.qep",
            "--dspark-package",
            "dspark.qep",
            "--dspark-drafts",
            "4",
            "--mtp-c1-deep-drafts",
            "2",
        ])
        .err()
        .unwrap();
        assert!(err.contains("Inkling-2"), "{err}");

        // Interacts cleanly with --adaptive-mtp: min_batch=1 rejects deep=1; min_batch=2 allows it.
        let err = parse_cfg(&[
            "--mtp",
            "4",
            "--mtp-package",
            "mtp.qep",
            "--gdn-kernels",
            "cuda-warp",
            "--gdn-decode-fast",
            "--mtp-c1-drafts",
            "7",
            "--mtp-c1-deep-drafts",
            "1",
            "--adaptive-mtp",
        ])
        .err()
        .unwrap();
        assert!(err.contains("--mtp-c1-deep-drafts"), "{err}");

        let adaptive_c2 = parse_cfg(&[
            "--mtp",
            "4",
            "--mtp-package",
            "mtp.qep",
            "--gdn-kernels",
            "cuda-warp",
            "--gdn-decode-fast",
            "--mtp-c1-drafts",
            "7",
            "--mtp-c1-deep-drafts",
            "1",
            "--adaptive-mtp",
            "--adaptive-mtp-min-batch",
            "2",
        ])
        .unwrap();
        assert_eq!(adaptive_c2.mtp_c1_deep_drafts, Some(1));

        // Valid with default deep context (32,768) and explicit override.
        let valid_default = parse_cfg(&[
            "--mtp",
            "4",
            "--mtp-package",
            "mtp.qep",
            "--gdn-kernels",
            "cuda-warp",
            "--gdn-decode-fast",
            "--mtp-c1-drafts",
            "7",
            "--mtp-c1-deep-drafts",
            "4",
        ])
        .unwrap();
        assert_eq!(valid_default.mtp_c1_drafts, Some(7));
        assert_eq!(valid_default.mtp_c1_deep_drafts, Some(4));
        assert_eq!(valid_default.mtp_c1_deep_context, None);
        assert_eq!(valid_default.effective_mtp_c1_deep_context(), 32_768);

        let valid_custom = parse_cfg(&[
            "--mtp",
            "4",
            "--mtp-package",
            "mtp.qep",
            "--gdn-kernels",
            "cuda-warp",
            "--gdn-decode-fast",
            "--mtp-c1-drafts",
            "7",
            "--mtp-c1-deep-drafts",
            "4",
            "--mtp-c1-deep-context",
            "16384",
        ])
        .unwrap();
        assert_eq!(valid_custom.mtp_c1_deep_drafts, Some(4));
        assert_eq!(valid_custom.mtp_c1_deep_context, Some(16_384));
        assert_eq!(valid_custom.effective_mtp_c1_deep_context(), 16_384);
    }

    #[test]
    fn wave_d13b_c1_deep_drafts_scheduler_short_deep_crossing_and_c2_untouched() {
        use super::super::tokenizer::MOCK_EOS;

        // Scripted prompt of 24 tokens (alternating 1-accept + 1-bonus so multiple rounds run).
        // `scripted_prompt` encodes 1 header + 2..3 tokens per reply step (~61 prompt tokens).
        let mut scripted: Vec<&[i32]> = vec![&[65]]; // gen 0 (prefill)
        for _ in 0..16 {
            scripted.push(&[65]);
            scripted.push(&[65, 66]);
        }
        let prompt = FakeBatchBackend::scripted_prompt(&scripted);
        let prompt_len = prompt.len();
        assert!(
            prompt_len >= 40,
            "expected >=40 prompt tokens, got {prompt_len}"
        );

        for (mtp_pipeline, prefill_overlap) in [(false, false), (true, true)] {
            let run_solo = |prompt: &[i64],
                            max_tokens: usize,
                            deep_drafts: Option<usize>,
                            deep_context: usize|
             -> (Vec<i32>, Vec<Vec<usize>>) {
                let mut sched = BatchedScheduler::new(
                    FakeBatchBackend {
                        mtp: 4,
                        mtp_pipeline,
                        prefill_overlap,
                        c1_draft_count: Some(7),
                        c1_deep_drafts: deep_drafts,
                        c1_deep_context: deep_context,
                        slot_limit: 4,
                        ..FakeBatchBackend::default()
                    },
                    4,
                    16,
                    256,
                    vec![i64::from(MOCK_EOS)],
                );
                sched.submit(1, prompt.to_vec(), max_tokens).unwrap();
                let mut outputs = std::collections::HashMap::new();
                run_to_idle(&mut sched, &mut outputs);
                assert!(!sched.backend().mtp_pipeline_pending());
                assert!(!sched.backend().prefill_staged());
                (
                    outputs.remove(&1).unwrap().0,
                    sched.backend().verified_draft_lens.clone(),
                )
            };

            // 1) Short solo c1 (threshold far above prompt_len + max_tokens):
            //    stays 100% locked on c1_drafts=7 with zero drops.
            let short_threshold = prompt_len + 64;
            let (ref_short, _) = run_solo(&prompt, 24, None, short_threshold);
            let (deep_short, short_lens) = run_solo(&prompt, 24, Some(4), short_threshold);
            assert_eq!(deep_short, ref_short);
            assert!(
                short_lens.len() >= 4 && short_lens.iter().all(|row| row == &[7]),
                "short solo c1 must stay locked on k=7 (pipeline={mtp_pipeline}): {short_lens:?}"
            );

            // 2) Deep solo c1 (threshold == prompt_len, multi-chunk prefill):
            //    starts drafting at k=4 from round 1 with ZERO wasted k=7 rounds!
            let (ref_deep, _) = run_solo(&prompt, 24, None, prompt_len);
            let (deep_out, deep_lens) = run_solo(&prompt, 24, Some(4), prompt_len);
            assert_eq!(deep_out, ref_deep);
            assert!(
                deep_lens.len() >= 4 && deep_lens.iter().all(|row| row == &[4]),
                "deep solo c1 must draft k=4 from round 1 with zero k=7 rounds (pipeline={mtp_pipeline}): {deep_lens:?}"
            );

            // 3) Mid-generation crossing (threshold = prompt_len + 8, generates 28 tokens):
            //    starts at k=7, crosses deterministically 7 -> 4 once pos >= threshold, never bounces!
            let cross_threshold = prompt_len + 8;
            let (ref_cross, _) = run_solo(&prompt, 28, None, cross_threshold);
            let (cross_out, cross_lens) = run_solo(&prompt, 28, Some(4), cross_threshold);
            assert_eq!(cross_out, ref_cross);
            assert_eq!(cross_lens.first().unwrap(), &[7]);
            assert_eq!(cross_lens.last().unwrap(), &[4]);
            let first_deep = cross_lens
                .iter()
                .position(|row| row == &[4])
                .expect("crossing must switch to k=4");
            assert!(
                cross_lens[..first_deep].iter().all(|row| row == &[7])
                    && cross_lens[first_deep..].iter().all(|row| row == &[4]),
                "crossing must be monotonic 7 -> 4 with zero bouncing (pipeline={mtp_pipeline}): {cross_lens:?}"
            );

            // 4) c2+ stays 100% untouched on mtp=4 even with deep prompts + c1_deep_drafts=3.
            let mut sched_c2 = BatchedScheduler::new(
                FakeBatchBackend {
                    mtp: 4,
                    mtp_pipeline,
                    prefill_overlap,
                    c1_draft_count: Some(7),
                    c1_deep_drafts: Some(3),
                    c1_deep_context: prompt_len,
                    slot_limit: 4,
                    ..FakeBatchBackend::default()
                },
                4,
                16,
                256,
                vec![i64::from(MOCK_EOS)],
            );
            for id in 1..=4 {
                sched_c2.submit(id, prompt.clone(), 20).unwrap();
            }
            let mut outputs_c2 = std::collections::HashMap::new();
            run_to_idle(&mut sched_c2, &mut outputs_c2);
            let c2_rows: Vec<_> = sched_c2
                .backend()
                .verified_draft_lens
                .iter()
                .filter(|row| row.len() >= 2)
                .collect();
            assert!(
                !c2_rows.is_empty() && c2_rows.iter().all(|row| row.iter().all(|&k| k == 4)),
                "c2+ batches must stay untouched on mtp=4 (pipeline={mtp_pipeline}), got {:?}",
                sched_c2.backend().verified_draft_lens
            );
        }
    }

    #[test]
    fn mtp_tree_cli_validation_and_option_propagation() {
        assert!(!EngineConfig::default().mtp_tree);
        assert!(!EngineConfig::default().options.mtp_tree.enabled);

        let parse_cfg = |raw: &[&str]| -> Result<EngineConfig, String> {
            let mut cfg = EngineConfig::default();
            let mut iter = raw.iter().map(|s| (*s).to_owned());
            while let Some(arg) = iter.next() {
                if !cfg.apply(&arg, &mut iter)? {
                    return Err(format!("unhandled {arg}"));
                }
            }
            cfg.finish()?;
            Ok(cfg)
        };

        // Missing prerequisites are rejected cleanly.
        assert!(parse_cfg(&["--mtp-tree-topology", "fork2"]).is_err());
        assert!(parse_cfg(&["--mtp-tree-branch-threshold", "0.75"]).is_err());
        assert!(parse_cfg(&["--mtp-tree"]).is_err());
        assert!(parse_cfg(&["--mtp", "4", "--mtp-tree", "--gdn-decode-fast"]).is_err());
        assert!(parse_cfg(&["--mtp", "4", "--mtp-tree", "--qsa-cuda-select"]).is_err());
        assert!(
            parse_cfg(&[
                "--mtp",
                "4",
                "--mtp-tree",
                "--gdn-decode-fast",
                "--qsa-cuda-select",
                "--mtp-tree-branch-threshold",
                "0.0",
            ])
            .is_err()
        );

        // Valid opt-in configuration sets max_decode_tokens=8 and c1_shared_recurrent_k8=true.
        let cfg = parse_cfg(&[
            "--mtp",
            "4",
            "--mtp-package",
            "mtp.qep",
            "--mtp-tree",
            "--mtp-tree-proposal-presence",
            "--mtp-tree-topology",
            "deep-asym",
            "--mtp-tree-branch-threshold",
            "0.72",
            "--gdn-kernels",
            "cuda-warp",
            "--gdn-decode-fast",
            "--qsa-cuda-select",
        ])
        .unwrap();
        assert!(cfg.mtp_tree);
        assert!(cfg.options.mtp_tree.enabled);
        assert!(cfg.options.mtp_tree.proposal_presence);
        assert!(!EngineConfig::default().options.mtp_tree.proposal_presence);
        assert!(parse_cfg(&["--mtp-tree-proposal-presence"]).is_err());
        assert_eq!(cfg.options.mtp_tree.topology, MtpTreeTopology::DeepAsym);
        assert!((cfg.options.mtp_tree.branch_threshold - 0.72).abs() < 1e-6);
        assert_eq!(cfg.options.max_decode_tokens, Some(MAX_TREE_NODES));
        assert!(cfg.options.c1_shared_recurrent_k8);

        // Batched drafter receives mtp_tree; non-batched drafter keeps it OFF.
        let batched_opts = mtp_drafter_options(&cfg, None, None, true);
        assert!(batched_opts.mtp_tree.enabled);
        let non_batched_opts = mtp_drafter_options(&cfg, None, None, false);
        assert!(!non_batched_opts.mtp_tree.enabled);

        // Right-censored EMA hysteresis stays linear on high acceptance, switches to Fork5 on
        // sustained low acceptance, and exits promptly back to linear on ceiling hits.
        let mut ema = TreeAdaptiveEma::new(0.80);
        for _ in 0..8 {
            ema.observe(4, None);
            assert!(!ema.use_tree());
        }
        // A brief 2-round cold streak on structured code/math must not falsely trip tree mode.
        ema.observe(0, None);
        ema.observe(1, None);
        assert!(!ema.use_tree());
        // Sustained high-entropy acceptance (~1.0) trips Fork5 tree mode cleanly.
        for _ in 0..10 {
            ema.observe(1, None);
        }
        assert!(ema.use_tree());
        // Repeated full-depth hits (3/3 in Fork5) receive censored credit (4.5) and exit back to linear.
        for _ in 0..6 {
            ema.observe(3, Some(3));
        }
        assert!(!ema.use_tree());
    }

    #[test]
    fn wave_p3_flags_default_off_validate_and_propagate_to_drafter() {
        let parse_cfg = |extra: &[&str]| -> Result<EngineConfig, String> {
            let mut cfg = EngineConfig::default();
            let mut it = extra.iter().map(|s| (*s).to_owned());
            while let Some(arg) = it.next() {
                assert!(cfg.apply(&arg, &mut it)?, "unrecognized {arg}");
            }
            cfg.finish()?;
            Ok(cfg)
        };

        let base = parse_cfg(&[]).unwrap();
        assert_eq!(base.options.qwen_hc_cuda_max_m, 16);
        assert!(!base.options.qsa_scores_prefill_m32);
        assert!(!base.options.qsa_prep_overlap_prefill);
        assert!(!base.options.qwen_moe_reduce_v2_all_m);
        assert!(!base.options.qwen_moe_w2_dp_batch);
        assert!(!base.options.qwen_fast_moe_align_decode);
        assert!(!base.options.qwen_skip_prefill_final_hc);

        assert!(parse_cfg(&["--qsa-scores-prefill-m32"]).is_err());
        assert!(parse_cfg(&["--qwen-moe-reduce-v2-all-m"]).is_err());
        assert!(parse_cfg(&["--qwen-moe-w2-dp-batch"]).is_err());
        assert!(parse_cfg(&["--qwen-fast-moe-align-decode"]).is_err());
        assert!(parse_cfg(&["--qwen-skip-prefill-final-hc"]).is_err());
        assert!(
            parse_cfg(&[
                "--hc-kernels",
                "fused-exact",
                "--qwen-hc-cuda",
                "w8a16",
                "--qwen-hc-cuda-max-m",
                "64",
            ])
            .err()
            .unwrap()
            .contains("--qwen-hc-cuda-v5")
        );
        assert!(
            parse_cfg(&[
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

        let full = parse_cfg(&[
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
        .unwrap();
        assert_eq!(full.options.qwen_hc_cuda_max_m, 64);
        assert!(full.options.qsa_scores_prefill_m32);
        assert!(full.options.qsa_prep_overlap_prefill);
        assert!(full.options.qwen_moe_reduce_v2_all_m);
        assert!(full.options.qwen_moe_w2_dp_batch);
        assert!(full.options.qwen_fast_moe_align_decode);
        assert!(full.options.qwen_skip_prefill_final_hc);

        let drafter = mtp_drafter_options(&full, None, None, true);
        assert_eq!(drafter.qwen_hc_cuda_max_m, 64);
        assert!(drafter.qsa_scores_prefill_m32);
        assert!(drafter.qsa_prep_overlap_prefill);
        assert!(drafter.qwen_moe_reduce_v2_all_m);
        assert!(drafter.qwen_moe_w2_dp_batch);
        assert!(drafter.qwen_fast_moe_align_decode);
        assert!(drafter.qwen_skip_prefill_final_hc);
    }

    #[test]
    fn wave_p4_flags_default_off_validate_and_route_batch_drafts() {
        let defaults = EngineConfig::default();
        assert!(!defaults.options.fast_batch_topk);
        assert!(!defaults.options.mtp_batch_fast);
        assert_eq!(defaults.mtp_batch_drafts, None);
        for flag in [
            "--fast-batch-topk",
            "--mtp-batch-fast",
            "--mtp-batch-drafts",
        ] {
            assert!(
                ENGINE_USAGE.lines().any(|line| {
                    line.trim_start().starts_with(flag)
                        && (line.contains("default off") || line.contains("default unset"))
                }),
                "{flag} missing from ENGINE_USAGE"
            );
        }

        let apply_all = |flags: &[&str]| -> Result<EngineConfig, String> {
            let mut cfg = EngineConfig::default();
            let mut args = flags.iter().copied().map(str::to_owned);
            while let Some(arg) = args.next() {
                assert!(cfg.apply(&arg, &mut args)?);
            }
            cfg.finish()?;
            Ok(cfg)
        };

        // --fast-batch-topk requires --fast-draft-sampling.
        assert!(
            apply_all(&["--fast-batch-topk"])
                .err()
                .unwrap()
                .contains("--fast-batch-topk")
        );
        let p4b = apply_all(&["--fast-draft-sampling", "--fast-batch-topk"]).unwrap();
        assert!(p4b.options.fast_batch_topk);
        // Drafter never enables target-only fast_batch_topk.
        let p4b_drafter = mtp_drafter_options(&p4b, None, None, true);
        assert!(!p4b_drafter.fast_batch_topk);

        // --mtp-batch-fast requires --mtp-single-graph (and its prerequisites).
        assert!(
            apply_all(&[
                "--mtp",
                "4",
                "--mtp-package",
                "mtp.qep",
                "--cuda-graph",
                "--fast-draft-sampling",
                "--draft-head",
                "w8a16",
                "--draft-vocab",
                "vocab.json",
                "--mtp-batch-fast",
            ])
            .err()
            .unwrap()
            .contains("--mtp-batch-fast requires --mtp-single-graph")
        );
        let p4a = apply_all(&[
            "--mtp",
            "4",
            "--mtp-package",
            "mtp.qep",
            "--cuda-graph",
            "--fast-draft-sampling",
            "--draft-head",
            "w8a16",
            "--draft-vocab",
            "vocab.json",
            "--mtp-single-graph",
            "--mtp-batch-fast",
            "--mtp-batch-drafts",
            "3",
            "--mtp-c1-drafts",
            "6",
        ])
        .unwrap();
        assert!(p4a.options.mtp_batch_fast);
        assert_eq!(p4a.mtp_batch_drafts, Some(3));
        assert!(mtp_drafter_options(&p4a, None, None, true).mtp_batch_fast);
        assert!(!mtp_drafter_options(&p4a, None, None, false).mtp_batch_fast);

        // --mtp-batch-drafts validation: requires --mtp >= 1, must be in 1..=mtp, rejects Inkling-2,
        // and enforces --adaptive-mtp min_drafts compatibility.
        assert!(apply_all(&["--mtp-batch-drafts", "3"]).is_err());
        assert!(
            apply_all(&[
                "--mtp",
                "4",
                "--mtp-package",
                "mtp.qep",
                "--mtp-batch-drafts",
                "0"
            ])
            .is_err()
        );
        assert!(
            apply_all(&[
                "--mtp",
                "4",
                "--mtp-package",
                "mtp.qep",
                "--mtp-batch-drafts",
                "5"
            ])
            .is_err()
        );
        assert!(
            apply_all(&[
                "--package",
                "inkling2.qep",
                "--dspark-drafts",
                "4",
                "--mtp-batch-drafts",
                "3"
            ])
            .is_err()
        );
        assert!(
            apply_all(&[
                "--mtp",
                "4",
                "--mtp-package",
                "mtp.qep",
                "--adaptive-mtp",
                "--mtp-batch-drafts",
                "1",
            ])
            .err()
            .unwrap()
            .contains("--mtp-batch-drafts")
        );

        // Routing on BatchedScheduler<FakeBatchBackend>:
        // c1 -> c1_draft_count=6, batch 2..=3 -> mtp=4, batch >= 4 -> mtp_batch_drafts=3.
        let run_batch = |n: usize| -> Vec<Vec<usize>> {
            let backend = FakeBatchBackend {
                mtp: 4,
                c1_draft_count: Some(6),
                batch_draft_count: Some(3),
                slot_limit: 8,
                ..FakeBatchBackend::default()
            };
            assert!(backend.variable_draft_lengths());
            let mut sched = BatchedScheduler::new(
                backend,
                8,
                16,
                256,
                vec![i64::from(super::super::tokenizer::MOCK_EOS)],
            )
            .with_batched_prefill(true);
            for id in 1..=n {
                sched
                    .submit(id as u64, vec![1, 2, 3, 4, id as i64], 24)
                    .unwrap();
            }
            let mut outputs = std::collections::HashMap::new();
            run_to_idle(&mut sched, &mut outputs);
            assert_eq!(outputs.len(), n);
            sched.backend().verified_draft_lens.clone()
        };

        let c1_lens = run_batch(1);
        assert!(
            !c1_lens.is_empty() && c1_lens.iter().all(|row| row == &[6]),
            "c1 must keep c1_draft_count=6 untouched: {c1_lens:?}"
        );

        for n in [2usize, 3] {
            let lens = run_batch(n);
            let full_rows: Vec<_> = lens.iter().filter(|row| row.len() == n).collect();
            assert!(
                !full_rows.is_empty() && full_rows.iter().all(|row| row.iter().all(|&k| k == 4)),
                "batch={n} must stay on --mtp 4: {lens:?}"
            );
        }

        for n in [4usize, 6] {
            let lens = run_batch(n);
            let full_rows: Vec<_> = lens.iter().filter(|row| row.len() == n).collect();
            assert!(
                !full_rows.is_empty() && full_rows.iter().all(|row| row.iter().all(|&k| k == 3)),
                "batch={n} (>=4) must route to --mtp-batch-drafts 3: {lens:?}"
            );
        }
    }

    #[test]
    fn wave_p5_prefill_gdn_hc_flags_default_off_validate_and_propagate() {
        let apply_all = |flags: &[&str]| -> Result<EngineConfig, String> {
            let mut config = EngineConfig::default();
            let mut iter = flags.iter().map(|s| (*s).to_owned());
            while let Some(arg) = iter.next() {
                if !config.apply(&arg, &mut iter)? {
                    return Err(format!("unrecognized {arg}"));
                }
            }
            config.finish()?;
            Ok(config)
        };

        let base = apply_all(&[]).unwrap();
        assert!(!base.options.gdn_prefill_conv_fused);
        assert!(!base.options.gdn_prefill_norm_cuda);
        assert!(!base.options.qwen_hc_gated_mix_cuda);

        // Dependency errors when prerequisites are missing.
        assert!(
            apply_all(&["--gdn-prefill-conv-fused"])
                .err()
                .unwrap()
                .contains("--gdn-kernels cuda-chunk")
        );
        assert!(
            apply_all(&["--gdn-kernels", "cuda-warp", "--gdn-prefill-conv-fused"])
                .err()
                .unwrap()
                .contains("--gdn-kernels cuda-chunk")
        );
        assert!(
            apply_all(&["--gdn-prefill-norm-cuda"])
                .err()
                .unwrap()
                .contains("--gdn-prefill-norm-cuda")
        );
        assert!(
            apply_all(&["--qwen-hc-gated-mix-cuda"])
                .err()
                .unwrap()
                .contains("--qwen-hc-cuda")
        );

        // Valid combination parses cleanly and propagates to MTP drafter options.
        let p5 = apply_all(&[
            "--gdn-kernels",
            "cuda-chunk",
            "--gdn-prefill-conv-fused",
            "--gdn-prefill-norm-cuda",
            "--hc-kernels",
            "fused-exact",
            "--qwen-hc-cuda",
            "bf16",
            "--qwen-hc-gated-mix-cuda",
        ])
        .unwrap();
        assert!(p5.options.gdn_prefill_conv_fused);
        assert!(p5.options.gdn_prefill_norm_cuda);
        assert!(p5.options.qwen_hc_gated_mix_cuda);
        let drafter = mtp_drafter_options(&p5, None, None, true);
        assert!(drafter.gdn_prefill_conv_fused);
        assert!(drafter.gdn_prefill_norm_cuda);
        assert!(drafter.qwen_hc_gated_mix_cuda);

        // --gdn-prefill-norm-cuda also accepts cuda-warp and cuda-hybrid.
        for gdn in ["cuda-warp", "cuda-hybrid"] {
            let cfg = apply_all(&["--gdn-kernels", gdn, "--gdn-prefill-norm-cuda"]).unwrap();
            assert!(cfg.options.gdn_prefill_norm_cuda);
        }
    }

    #[test]
    fn normalize_drafts_and_forced_filters_oob_forced_rows_without_uniform_k() {
        // Solo `len == 1` collapsed tree (`Fork5`: 4 -> 3 primary drafts): `uniform_k` is `None`,
        // yet row 4 from `forced_rows` computed on the pre-collapse drafts MUST be filtered out.
        let solo = vec![(0usize, 10i64, vec![11i32, 12, 13])];
        let solo_forced = vec![vec![(0usize, 90i32), (3, 91), (4, 92)]];
        for adaptive in [false, true] {
            let (norm_inputs, norm_forced) =
                normalize_drafts_and_forced(&solo, &solo_forced, adaptive);
            assert_eq!(norm_inputs[0].2, &[11, 12, 13]);
            assert_eq!(norm_forced, vec![vec![(0, 90), (3, 91)]]);
        }

        // Equal-length `len == 2` collapsed batch (`uniform_k == None`): still filters per-slot OOB.
        let pair_eq = vec![
            (0usize, 10i64, vec![11i32, 12, 13]),
            (1usize, 20i64, vec![21i32, 22, 23]),
        ];
        let pair_forced = vec![vec![(4usize, 92i32)], vec![(2, 93), (5, 94)]];
        let (_, norm_eq) = normalize_drafts_and_forced(&pair_eq, &pair_forced, true);
        assert_eq!(norm_eq, vec![vec![], vec![(2, 93)]]);

        // Mismatched-length `adaptive = true` (`uniform_k == Some(2)`): trims drafts and forced rows.
        let pair_var = vec![
            (0usize, 10i64, vec![11i32, 12, 13, 14]),
            (1usize, 20i64, vec![21i32, 22]),
        ];
        let pair_var_forced = vec![vec![(1usize, 80i32), (3, 81)], vec![(2, 82), (3, 83)]];
        let (norm_var_inputs, norm_var_forced) =
            normalize_drafts_and_forced(&pair_var, &pair_var_forced, true);
        assert_eq!(norm_var_inputs[0].2, &[11, 12]);
        assert_eq!(norm_var_inputs[1].2, &[21, 22]);
        assert_eq!(norm_var_forced, vec![vec![(1, 80)], vec![(2, 82)]]);
    }

    #[test]
    fn decoding_forbids_tree_verify_guards_budget_and_tool_header_horizons() {
        use crate::executor::tree_spec::MAX_TREE_NODES;

        let close = 999i32;
        let open = 998i32;
        let budget = ThinkingBudget::with_open(20, open, close);
        let header = HeaderIds {
            tool_call: 500,
            newline: 501,
            lt: 502,
            function: 503,
            gt: 504,
        };

        // Case 1: `--thinking-budget` Open far from cap (`remaining = MAX_TREE_NODES + 1`) -> allowed.
        let mut state = DecodingState {
            generated: 11,
            last_token: 7,
            drafts: vec![1, 2, 3, 4],
            reply: vec![7],
            think_budget: ThinkBudgetState::Open {
                budget,
                counted: 20 - (MAX_TREE_NODES + 1),
            },
        };
        assert!(!decoding_forbids_tree_verify(
            Some(&header),
            Some(budget),
            &state
        ));

        // Case 2: At/within `MAX_TREE_NODES` of cap — EVEN when primary draft is `</think>`
        // (so `budget_forced_row` returns `None`), tree verify must be forbidden so an alternate
        // root child cannot bypass the budget.
        state.think_budget = ThinkBudgetState::Open {
            budget,
            counted: 20 - 1,
        };
        state.drafts = vec![close, 2, 3, 42];
        assert_eq!(budget_forced_row(budget, &state, &state.drafts), None);
        assert!(decoding_forbids_tree_verify(None, Some(budget), &state));

        // Case 3: `ThinkBudgetState::Off` -> budget no longer forbids tree verify.
        state.think_budget = ThinkBudgetState::Off;
        state.drafts = vec![1, 2, 3, 4];
        assert!(!decoding_forbids_tree_verify(None, Some(budget), &state));

        // Case 4: `WaitingForOpen` with tiny budget (`<= MAX_TREE_NODES`) -> forbidden; large -> allowed.
        let small_budget = ThinkingBudget::with_open(MAX_TREE_NODES, open, close);
        state.think_budget = ThinkBudgetState::WaitingForOpen {
            budget: small_budget,
        };
        assert!(decoding_forbids_tree_verify(
            None,
            Some(small_budget),
            &state
        ));
        state.think_budget = ThinkBudgetState::WaitingForOpen { budget };
        assert!(!decoding_forbids_tree_verify(None, Some(budget), &state));

        // Case 5: `--tool-call-header-newline`: `<tool_call>` in committed `reply` window
        // forbids tree verify; a speculative `<tool_call>` in `drafts` alone must NOT
        // collapse the tree (conditioning policy on the speculative draw biases sampled
        // marginals, and a fresh header requires >= 6 tokens before forcing `\n`).
        state.think_budget = ThinkBudgetState::Off;
        state.reply = vec![10, 11, 12];
        state.drafts = vec![1, 2, 3, 4];
        assert!(!decoding_forbids_tree_verify(Some(&header), None, &state));

        // `<tool_call>` only in speculative draft must NOT condition tree collapse:
        state.drafts = vec![1, 2, 3, header.tool_call as i32];
        assert!(!decoding_forbids_tree_verify(Some(&header), None, &state));

        // `<tool_call>` in committed `reply` sliding window forbids tree verify:
        state.drafts = vec![1, 2, 3, 4];
        state.reply = vec![header.tool_call as i32, 501, 502];
        assert!(decoding_forbids_tree_verify(Some(&header), None, &state));
    }

    #[test]
    fn solo_pipeline_bypass_transitions_cleanly() {
        // An empty pipeline can bypass staging for either linear or tree drafting.
        assert!(should_bypass_pipeline_for_solo(false, 1, 1));
        assert!(!should_bypass_pipeline_for_solo(true, 1, 1));
        assert!(!should_bypass_pipeline_for_solo(false, 1, 2));
        assert!(!should_bypass_pipeline_for_solo(false, 2, 2));
    }

    #[test]
    fn v16_wave1b_cli_flags_default_off_and_validate() {
        let defaults = EngineConfig::default();
        assert!(!defaults.options.mtp_prefill_cache_only);
        assert!(!defaults.options.qwen_moe_m32_grid3);
        assert_eq!(defaults.options.batch_topk_splits_override, None);
        assert!(!defaults.mtp_tree_single_graph);
        assert!(!defaults.mtp_tree_deep_sampled);

        let parse_cfg = |extra: &[&str]| -> Result<EngineConfig, String> {
            let mut cfg = EngineConfig::default();
            let mut iter = extra.iter().map(|s| (*s).to_owned());
            while let Some(arg) = iter.next() {
                if !cfg.apply(&arg, &mut iter)? {
                    return Err(format!("unhandled {arg}"));
                }
            }
            cfg.finish()?;
            Ok(cfg)
        };

        assert!(parse_cfg(&["--mtp-prefill-cache-only"]).is_err());
        assert!(parse_cfg(&["--qwen-moe-m32-grid3"]).is_err());
        assert!(parse_cfg(&["--mtp-tree-single-graph"]).is_err());
        assert!(parse_cfg(&["--mtp-tree-deep-sampled"]).is_err());
        assert!(parse_cfg(&["--batch-topk-splits", "0"]).is_err());
        assert!(parse_cfg(&["--batch-topk-splits", "65"]).is_err());

        let full = parse_cfg(&[
            "--mtp",
            "4",
            "--mtp-package",
            "mtp.pkg",
            "--mtp-prefill-cache-only",
            "--gdn-kernels",
            "cuda-warp",
            "--gdn-decode-fast",
            "--qsa-cuda-select",
            "--mtp-tree",
            "--mtp-tree-single-graph",
            "--mtp-tree-deep-sampled",
            "--moe-backend",
            "marlin",
            "--marlin-moe-fast",
            "--qwen-moe-m32-grid3",
            "--batch-topk-splits",
            "2",
        ])
        .unwrap();
        assert!(full.options.mtp_prefill_cache_only);
        assert!(full.options.qwen_moe_m32_grid3);
        assert_eq!(full.options.batch_topk_splits_override, Some(2));
        assert!(full.options.mtp_tree.single_graph);
        assert!(full.options.mtp_tree.deep_sampled);
        let drafter_opts = mtp_drafter_options(&full, None, None, true);
        assert!(drafter_opts.mtp_prefill_cache_only);
        assert!(drafter_opts.mtp_tree.single_graph);
        assert!(drafter_opts.mtp_tree.deep_sampled);
    }

    #[test]
    fn wave_v2a_flags_default_off_validate_and_propagate() {
        let parse = |args: &[&str]| {
            let mut config = EngineConfig::default();
            let mut iter = args.iter().map(|s| (*s).to_owned());
            while let Some(arg) = iter.next() {
                assert!(config.apply(&arg, &mut iter)?, "unrecognized {arg}");
            }
            config.finish()?;
            Ok::<_, String>(config)
        };

        let default = parse(&[]).unwrap();
        assert!(!default.options.qwen_fused_shared_down);
        assert!(!default.options.small_gemm_prepack_b);
        assert!(!default.options.qwen_hc_down_n24_sk5);
        assert!(!default.options.qwen_hc_combine_160);
        assert!(!default.options.gdn_linear_conv_window_commit);
        for flag in [
            "--qwen-fused-shared-down",
            "--small-gemm-prepack-b",
            "--qwen-hc-down-n24-sk5",
            "--qwen-hc-combine-160",
            "--gdn-linear-conv-window-commit",
        ] {
            assert!(ENGINE_USAGE.contains(flag), "ENGINE_USAGE missing {flag}");
        }

        assert!(parse(&["--qwen-fused-shared-down"]).is_err());
        assert!(
            parse(&[
                "--gemm",
                "cublas",
                "--shared-int8",
                "--qwen-fused-shared-down"
            ])
            .is_err()
        );
        assert!(parse(&["--small-gemm-prepack-b"]).is_err());
        assert!(parse(&["--qwen-hc-combine-160"]).is_err());
        assert!(parse(&["--qwen-hc-down-n24-sk5"]).is_err());
        assert!(
            parse(&[
                "--hc-kernels",
                "fused-exact",
                "--qwen-hc-cuda",
                "w8a16",
                "--qwen-hc-down-n24-sk5",
            ])
            .is_err()
        );
        assert!(parse(&["--gdn-linear-conv-window-commit"]).is_err());

        let full = parse(&[
            "--gemm",
            "cublas",
            "--small-gemm",
            "fused",
            "--qwen-fused-mlp-tc",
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
        .unwrap();
        assert!(full.options.qwen_fused_shared_down);
        assert!(full.options.small_gemm_prepack_b);
        assert!(full.options.qwen_hc_down_n24_sk5);
        assert!(full.options.qwen_hc_combine_160);
        assert!(full.options.gdn_linear_conv_window_commit);

        let drafter = mtp_drafter_options(&full, None, None, true);
        assert!(drafter.qwen_fused_shared_down);
        assert!(drafter.small_gemm_prepack_b);
        assert!(drafter.qwen_hc_down_n24_sk5);
        assert!(drafter.qwen_hc_combine_160);
        assert!(!drafter.gdn_linear_conv_window_commit);

        // Wave V5B flags: default off, validated, and inherited appropriately on drafter.
        assert!(!default.options.gdn_delta_replay_v2);
        assert!(!default.options.qwen_router_align_v2_batch);
        assert!(!default.options.qwen_small_bf16_tc);
        assert!(!default.options.qwen_fused_shared_down_n16);
        assert!(parse(&["--gdn-delta-replay-v2"]).is_err());
        assert!(parse(&["--qwen-router-align-v2-batch"]).is_err());
        assert!(parse(&["--qwen-small-bf16-tc"]).is_err());
        assert!(parse(&["--qwen-fused-shared-down-n16"]).is_err());
        let v5b = parse(&[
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
        .unwrap();
        assert!(v5b.options.gdn_delta_replay_v2);
        assert!(v5b.options.qwen_router_align_v2_batch);
        assert!(v5b.options.qwen_small_bf16_tc);
        assert!(v5b.options.qwen_fused_shared_down_n16);
        let v5b_drafter = mtp_drafter_options(&v5b, None, None, true);
        assert!(!v5b_drafter.gdn_delta_replay_v2);
        assert!(v5b_drafter.qwen_router_align_v2_batch);
        assert!(v5b_drafter.qwen_small_bf16_tc);
        assert!(v5b_drafter.qwen_fused_shared_down_n16);
    }
}
