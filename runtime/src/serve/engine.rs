//! Shared native-engine setup and the generation loop used by
//! `sm80-generate` (setup only; it keeps its reporting loop) and
//! `sm80-serve` (setup + [`NativeEngine`]). Executors borrow their worker's CUDA contexts.

use std::error::Error;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, mpsc};

use serde_json::Value;

use crate::cuda::{Blas, Context, CublasLtTuning};
use crate::execution_package::{ExecutionPackage, PackageError, ValidatedPackage};
use crate::executor::generate::{
    BatchedGenerator, BatchedRequest, BatchedVerifyTiming, DFlash2VerifyOutcome, MtpDraftStop,
    MtpPipelineFinish, PeerAccess, PendingVerify, PpPayloadMode, PpPeerRequest, PrefillAbsorb,
    PrefillStepInput, SingleRankGenerator, TwoRankGenerator, absorb_prefill,
    draft_with_async_prefetch_and_post_launch,
};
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
    GdnKernels, GemmBackend, GemmFamily, HC_CUDA_DEFAULT_MAX_M, HC_CUDA_MAX_M, HcKernels,
    Int8ProjectionFamily, Layer0Executor, MAX_EXTENDED_DRAFTS, MAX_LARGE_STEP_TOKENS,
    MAX_REQUESTS, MAX_STEP_TOKENS, MarlinDenseTiles, MoeAlign, MoeBackend, QsaDecodeCudaSplits,
    QwenHcCudaMode, QwenModelSpec, QwenMoeBlockSize, Request, SkinnyBf16Mode, SmallGemm,
    W8a16Backend, open_host_tensors_deferred_ple_shared_cache,
    open_host_tensors_from_manifest_cached, open_host_tensors_from_manifest_shared_cache,
    pp_layer_ranges, validate_marlin_dense_decode_config,
};
use crate::host_tensors::{MappedFile, VerifiedHostCache};
use crate::ple::PrefetchRequest;
use crate::qwen_dflash2::{
    DFLASH2_QSA_DEFAULT_MIN_CTX, DFLASH2_SELECTOR_TOP_K, DFLASH2_STEPS, DFlash2KernelPack,
    DFlash2Manifest, DFlash2Weights, Qwen4DFlash2Drafter,
};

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
    /// Single-GPU full-model package (`--package FILE.qep`, mutually exclusive with
    /// `--rank0-package` / `--rank1-package`).
    pub package: Option<PathBuf>,
    pub rank0_package: Option<PathBuf>,
    pub rank1_package: Option<PathBuf>,
    pub mtp_package: Option<PathBuf>,
    pub mtp: usize,
    /// Native SM80 `Qwen4-35B-A3B-Dflash2` drafter package manifest (`--dflash2-package FILE`,
    /// single-GPU `--package` mode only, mutually exclusive with `--mtp-package`).
    pub dflash2_package: Option<PathBuf>,
    /// Directory containing `model.safetensors` for `--dflash2-package`
    /// (`--dflash2-checkpoint-dir DIR`; defaults to parent directory of `--dflash2-package`).
    pub dflash2_checkpoint_dir: Option<PathBuf>,
    /// Directory containing compiled `qwen4_dflash2.cubin` + `manifest.json`
    /// (`--dflash2-kernels DIR`; defaults to sibling `qwen4_dflash2` next to `--kernels`).
    pub dflash2_kernels: Option<PathBuf>,
    /// Number of DFlash2 draft steps verified per round (`--dflash2-draft-steps 1..=7`,
    /// default `7`).
    pub dflash2_draft_steps: Option<usize>,
    /// Quantize the 5-layer DFlash2 drafter backbone (`fc`, `qkv`, `o`, `gate_up`, `down`)
    /// to Marlin W8A16 on GPU at load time (`--dflash2-w8a16`, 100% lossless for target
    /// outputs, halves drafter backbone bytes and saves VRAM). Default off.
    pub dflash2_w8a16: bool,
    /// Keep `embed_tokens` in host RAM instead of uploading 0.95 GiB to GPU 0 for DFlash2
    /// (`--dflash2-host-embed`, stages 4 KiB anchor rows per round). Default off.
    pub dflash2_host_embed: bool,
    /// Minimum slot context length at which the optional DFly2 QSA-Sparse + MTPFusion sidecar
    /// activates (`--dflash2-qsa-min-ctx N`, default 8192 when manifest has QSA sidecar; 0 = always on).
    pub dflash2_qsa_min_ctx: Option<usize>,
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
    qwen_hc_cuda_max_m_cli: bool,
    pp_peer_cli: bool,
    pp_split_cli: bool,
    parallel_rank_load_cli: bool,
    gemm: String,
    cublaslt: Option<PathBuf>,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            package: None,
            rank0_package: None,
            rank1_package: None,
            mtp_package: None,
            mtp: 0,
            dflash2_package: None,
            dflash2_checkpoint_dir: None,
            dflash2_kernels: None,
            dflash2_draft_steps: None,
            dflash2_w8a16: false,
            dflash2_host_embed: false,
            dflash2_qsa_min_ctx: None,
            mtp_c1_drafts: None,
            mtp_c1_adaptive_ema: false,
            mtp_c1_deep_drafts: None,
            mtp_c1_deep_context: None,
            mtp_batch_drafts: None,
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
            qwen_hc_cuda_max_m_cli: false,
            pp_peer_cli: false,
            pp_split_cli: false,
            parallel_rank_load_cli: false,
            gemm: "triton".to_owned(),
            cublaslt: None,
        }
    }
}

pub const ENGINE_USAGE: &str = "\
 --package FILE.qep | --rank0-package FILE.qep --rank1-package FILE.qep  single-GPU full-model package OR two-rank PP packages\n\
 --kernels DIR --qsa-kernels DIR --checkpoint-dir DIR\n\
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
 --moe-gpu-layers N           keep routed MoE experts for layers 0..N on GPU and offload layers N..num_layers to host RAM (requires --moe-backend marlin; 100% bit-exact)\n\
 --moe-expert-cache-slots C   dynamic per-layer GPU LRU cache holding C hot offloaded MoE experts per offloaded layer (requires --moe-gpu-layers; top_k <= C < experts; 100% bit-exact)\n\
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
 --marlin-dense-batch-decode  Wave P1b opt-in M=9..64 multi-CTA occupancy + coalesced Split-K=4 3-stage SM80 batch-decode tiles with exact shared memory (leaves M<=8 and M>64 untouched; requires --w8a16-backend marlin; 0 B extra VRAM; default off)\n\
 --marlin-dense-decode-config auto|NAME  optional m8 tile override for --marlin-dense-fast-decode (default auto)\n\
 --mtp N --mtp-package FILE.qep  MTP speculative decoding with N drafts (1..=7, default off; >4 requires --gdn-kernels cuda-* --gdn-decode-fast and k8 kernels; docs/mtp.md)\n\
 --dflash2-package FILE.json  native SM80 Qwen4-35B-A3B-Dflash2 drafter manifest (single-GPU --package mode only; mutually exclusive with --mtp / --mtp-package; default off)\n\
 --dflash2-checkpoint-dir DIR  directory containing DFlash2 model.safetensors (defaults to parent of --dflash2-package)\n\
 --dflash2-kernels DIR        directory containing qwen4_dflash2.cubin + manifest.json (defaults to sibling qwen4_dflash2 next to --kernels)\n\
 --dflash2-draft-steps N      DFlash2 speculative draft steps per verify round, 1..=7 (default 7)\n\
 --dflash2-w8a16              quantize DFlash2 5-layer dense backbone weights to Marlin W8A16 on GPU at load (requires --dflash2-package; saves ~722 MiB VRAM and speeds up drafting; default off)\n\
 --dflash2-host-embed         keep DFlash2 embed_tokens on host RAM and stage anchor rows per round (requires --dflash2-package; saves ~0.95 GiB VRAM for 12 GiB GPUs; default off)\n\
 --dflash2-qsa-min-ctx N      minimum slot context length to activate the DFly2 QSA-Sparse + MTPFusion sidecar when present in --dflash2-package (default 8192; 0 = always on)\n\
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
 --prefill-chunk N            prompt tokens per step (default 5, max 4096)\n\
 --pp-overlap-prefill          overlap rank 0 prefill step N+1 with rank 1 + drafter step N (opt-in; serial and batched serving)\n\
 --pp-peer-double-buffer       double-buffer rank 0 overlapped prefill peer payload into dedicated peer_staging VRAM to hide PCIe P2P wait (requires --pp-overlap-prefill and --pp-peer auto|on; default off)\n\
 --pp-prefill-async-dma        Wave P2 opt-in dedicated GPU-1 async P2P DMA stream + 2-slot receive ring and async MTP embed H2D overlap during overlapped prefill (requires --pp-overlap-prefill, --pp-peer-double-buffer, and --pp-peer auto|on; ~75 MiB GPU 1 / 0 B GPU 0 when on, 0 B when off; default off)\n\
 --pp-prefill-lossless-pack    Wave V3 (Astra A13) opt-in lossless bit-exact BF16 exponent-delta block compression on PP=2 prefill P2P transfers with incompressible raw fallback (requires --moe-zero-copy-overlap and --pp-peer auto|on; 0 B VRAM when off; default off)\n\
 --ple-decode-cuda           use CUDA PLE gate and short convolution on linear decode (requires --moe-zero-copy-overlap, default off)\n\
 --qsa-decode-fast            Unit P4a opt-in QSA decode fast path (direct pages, packed-5 scorer, bucketed score grid)\n\
 --qsa-prep-overlap           Wave Q23b opt-in secondary-stream overlap of decode qsa_qk_norm_rope_cache and qsa_index_prep (0 B extra VRAM; default off)\n\
 --fast-commit                Wave D4 opt-in single-launch batched multi-layer commit restore, zero-copy c1_shared_recurrent, async rank-0 commit overlap behind GPU-1 draft, and qsa_extended_ring prep overlap (default off)\n\
 --gdn-decode-fast            Wave Q21 opt-in SM80 CUDA GDN decode fusion (gdn_conv_prepare_ba_cuda + gdn_gated_rms_norm_cuda; requires --gdn-kernels cuda-warp|cuda-hybrid|cuda-chunk; 0 B extra VRAM; default off)\n\
 --gdn-prefill-conv-fused     Wave P5a opt-in fused SM80 CUDA prefill conv1d+SiLU+final_state+q/k/v+ba (gdn_conv_prepare_ba_prefill_cuda; requires --gdn-kernels cuda-chunk; 0 B extra VRAM; default off)\n\
 --gdn-prefill-chunk-v5       Wave V3 opt-in direct-g + hoisted-P + 100%-warp-inv + coalesced w_out/u_out GDN chunk prefill v5 (requires --gdn-kernels cuda-chunk and --gdn-prefill-conv-fused; flat*6144 B when on, 0 B when off; default off)\n\
 --gdn-prefill-norm-cuda      Wave P5c opt-in SM80 CUDA gdn_gated_rms_norm_cuda during prefill (requires --gdn-kernels cuda-warp|cuda-hybrid|cuda-chunk; 0 B extra VRAM; default off)\n\
 --qsa-cuda-select            Unit P4b opt-in raw SM80 CUDA 12-bit smem-histogram QSA selector (--qsa-cuda-kernels DIR)\n\
 --qsa-cuda-select-split      Wave Q31 opt-in 4-kernel multi-CTA split-block QSA decode selector for M<=40 in deep score buckets (requires --qsa-cuda-select; ~1.80 MiB scratch when on, 0 B when off)\n\
 --qsa-prefill-fast           Unit P14 opt-in raw SM80 CUDA Tensor-Core QSA prefill attention (--qsa-prefill-cuda-kernels DIR)\n\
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
 --fast-startup-single-pass   Wave V5C opt-in single-pass hash-during-upload for inline .qep tensors and 8-wide AVX2 batched 256 MiB ping-pong device upload (100% verified; default off)\n\
 --keep-startup-page-cache    keep verified external checkpoint pages in the OS page cache across restarts instead of advising POSIX_FADV_DONTNEED (default off)";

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
            "--fast-native-detokenizer" => self.fast_native_detokenizer = true,
            "--fast-startup-parallel" => {
                self.fast_startup_parallel = true;
                self.parallel_rank_load = true;
                self.options.fast_startup_single_pass = true;
            }
            "--fast-startup-single-pass" => self.options.fast_startup_single_pass = true,
            "--keep-startup-page-cache" => self.options.keep_startup_page_cache = true,
            "--gdn-decode-fast" => self.options.gdn_decode_fast = true,
            "--gdn-fused-norm" => {
                return Err("--gdn-fused-norm was retired in v18; use --gdn-decode-fast".to_owned());
            }
            "--gdn-delta-replay" => self.options.gdn_delta_replay = true,
            "--gdn-delta-replay-v2" => {
                return Err(
                    "--gdn-delta-replay-v2 was retired in v18; use --gdn-delta-replay".to_owned(),
                );
            }
            "--gdn-linear-conv-window-commit" => self.options.gdn_linear_conv_window_commit = true,
            "--gdn-prefill-conv-fused" => self.options.gdn_prefill_conv_fused = true,
            "--gdn-prefill-norm-cuda" => self.options.gdn_prefill_norm_cuda = true,
            "--qsa-cuda-select" => self.options.qsa_cuda_select = true,
            "--qsa-cuda-select-split" => self.options.qsa_cuda_select_split = true,
            "--qsa-prefill-fast" => self.options.qsa_prefill_fast = true,
            "--qsa-prefill-attn-tc" => {
                return Err(
                    "--qsa-prefill-attn-tc was retired in v18; use --qsa-prefill-fast".to_owned(),
                );
            }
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
            "--prefill-w8a8-int8-tc" => {
                return Err("--prefill-w8a8-int8-tc was retired in v18; use --marlin-dense-dequant-cublas --prefill-dequant-cache-mib 1536".to_owned());
            }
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
            "--qwen-small-bf16-tc" => self.options.qwen_small_bf16_tc = true,
            "--small-gemm-prepack-b" => self.options.small_gemm_prepack_b = true,
            "--qwen-router-align-v2" => self.options.qwen_router_align_v2 = true,
            "--qwen-router-align-v2-batch" => self.options.qwen_router_align_v2_batch = true,
            "--qwen-moe-reduce-v2-all-m" => self.options.qwen_moe_reduce_v2_all_m = true,
            "--qwen-moe-reduce-v3" => {
                return Err(
                    "--qwen-moe-reduce-v3 was retired in v18; use --qwen-moe-silu-reduce-v2"
                        .to_owned(),
                );
            }
            "--qwen-moe-silu-reduce-v2" => self.options.qwen_moe_silu_reduce_v2 = true,
            "--fast-gpu-embed-ple-upload" => self.options.fast_gpu_embed_ple_upload = true,
            "--ple-prefill-cuda" => self.options.ple_prefill_cuda = true,
            "--ple-decode-cuda" => self.options.ple_decode_cuda = true,
            "--mtp-tree-implicit-short-selection" => {
                self.options.mtp_tree_implicit_short_selection = true
            }
            "--qsa-merge-one-head-cta" => {
                return Err(
                    "--qsa-merge-one-head-cta was retired in v18; use --qsa-decode-cuda".to_owned(),
                );
            }
            "--gdn-prefill-chunk-v4" => self.options.gdn_prefill_chunk_v4 = true,
            "--gdn-prefill-chunk-v5" => self.options.gdn_prefill_chunk_v5 = true,
            "--qwen-hc-up-bf16-fused-large-m" => {
                return Err("--qwen-hc-up-bf16-fused-large-m was retired in v18; use --qwen-hc-cuda w8a16 --qwen-hc-cuda-v5".to_owned());
            }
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
            "--dflash2-w8a16" => self.dflash2_w8a16 = true,
            "--dflash2-host-embed" => self.dflash2_host_embed = true,
            "--adaptive-mtp" => self.adaptive_mtp = true,
            "--mtp-c1-adaptive-ema" => self.mtp_c1_adaptive_ema = true,
            "--mtp-tree" => self.mtp_tree = true,
            "--mtp-tree-single-graph" => self.mtp_tree_single_graph = true,
            "--mtp-tree-proposal-presence" => self.mtp_tree_proposal_presence = true,
            "--mtp-tree-deep-sampled" => self.mtp_tree_deep_sampled = true,
            "--package"
            | "--rank0-package"
            | "--rank1-package"
            | "--mtp-package"
            | "--dflash2-package"
            | "--dflash2-checkpoint-dir"
            | "--dflash2-kernels"
            | "--dflash2-draft-steps"
            | "--dflash2-qsa-min-ctx"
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
            | "--moe-gpu-layers"
            | "--moe-expert-cache-slots"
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
            "--package" => self.package = Some(PathBuf::from(value)),
            "--rank0-package" => self.rank0_package = Some(PathBuf::from(value)),
            "--rank1-package" => self.rank1_package = Some(PathBuf::from(value)),
            "--mtp-package" => self.mtp_package = Some(PathBuf::from(value)),
            "--dflash2-package" => self.dflash2_package = Some(PathBuf::from(value)),
            "--dflash2-checkpoint-dir" => self.dflash2_checkpoint_dir = Some(PathBuf::from(value)),
            "--dflash2-kernels" => self.dflash2_kernels = Some(PathBuf::from(value)),
            "--dflash2-draft-steps" => {
                self.dflash2_draft_steps = Some(
                    value
                        .parse::<usize>()
                        .ok()
                        .filter(|steps| (1..=DFLASH2_STEPS).contains(steps))
                        .ok_or_else(|| {
                            format!("--dflash2-draft-steps must be in 1..={DFLASH2_STEPS}")
                        })?,
                )
            }
            "--dflash2-qsa-min-ctx" => {
                self.dflash2_qsa_min_ctx = Some(
                    value
                        .parse::<usize>()
                        .map_err(|_| "--dflash2-qsa-min-ctx must be a non-negative integer".to_owned())?,
                )
            }
            "--pp-peer" => {
                self.pp_peer_cli = true;
                self.pp_peer = match value.as_str() {
                    "auto" => PpPeerRequest::Auto,
                    "on" => PpPeerRequest::On,
                    "off" => PpPeerRequest::Off,
                    _ => return Err("--pp-peer must be auto, on or off".to_owned()),
                }
            }
            "--pp-split" => {
                self.pp_split_cli = true;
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
                let max_prefill = MAX_LARGE_STEP_TOKENS;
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
                    .filter(|count| (1..=MAX_EXTENDED_DRAFTS).contains(count))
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
                        .filter(|k| (1..=MAX_EXTENDED_DRAFTS).contains(k))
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
            "--moe-gpu-layers" => {
                self.options.moe_gpu_layers = Some(value.parse::<usize>().map_err(|_| {
                    "--moe-gpu-layers must be a nonnegative integer".to_owned()
                })?);
            }
            "--moe-expert-cache-slots" => {
                let slots = value
                    .parse::<usize>()
                    .ok()
                    .filter(|&c| c > 0)
                    .ok_or_else(|| {
                        "--moe-expert-cache-slots must be a positive integer".to_owned()
                    })?;
                self.options.moe_expert_cache_slots = Some(slots);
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
            "--qwen-skinny-bf16" => {
                let mode = SkinnyBf16Mode::parse(&value)?;
                if mode.is_enabled() {
                    return Err("--qwen-skinny-bf16 was retired in v18; omit it or pass --qwen-skinny-bf16 off (use --small-gemm fused --qwen-fused-mlp-tc)".to_owned());
                }
                self.options.qwen_skinny_bf16 = mode;
            }
            "--qwen-skinny-bf16-kernels" => {
                return Err(
                    "--qwen-skinny-bf16-kernels was retired in v18 with --qwen-skinny-bf16"
                        .to_owned(),
                );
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
                        .filter(|slots| (1..=MAX_REQUESTS).contains(slots))
                        .ok_or_else(|| format!("--slots must be in 1..={MAX_REQUESTS}"))?,
                )
            }
            _ => unreachable!("apply() gates the flag list"),
        }
        Ok(())
    }

    /// Marks that `--parallel-rank-load` was passed explicitly on the CLI
    /// (distinct from `--fast-startup-parallel`, which is valid in single-GPU mode).
    pub fn mark_parallel_rank_load_cli(&mut self) {
        self.parallel_rank_load = true;
        self.parallel_rank_load_cli = true;
    }

    pub fn is_single_gpu(&self) -> bool {
        self.package.is_some()
    }

    pub fn dflash2_enabled(&self) -> bool {
        self.dflash2_package.is_some()
    }

    pub fn dflash2_draft_steps(&self) -> usize {
        self.dflash2_draft_steps.unwrap_or(DFLASH2_STEPS)
    }

    pub fn require_single_gpu_package(&self) -> Result<(&Path, &Path), String> {
        Ok((
            self.package
                .as_deref()
                .ok_or_else(|| "--package is required".to_owned())?,
            self.kernels
                .as_deref()
                .ok_or_else(|| "--kernels is required".to_owned())?,
        ))
    }

    /// Cross-flag checks both binaries share; resolves `--gemm`.
    pub fn finish(&mut self) -> Result<(), String> {
        if self.package.is_some()
            && (self.rank0_package.is_some() || self.rank1_package.is_some())
        {
            return Err(
                "--package (single-GPU mode) cannot be combined with --rank0-package or --rank1-package"
                    .to_owned(),
            );
        }
        if self.package.is_some() {
            for (flag, enabled) in [
                ("--pp-split", self.pp_split_cli),
                ("--pp-peer", self.pp_peer_cli),
                ("--pp-overlap-prefill", self.pp_overlap_prefill),
                (
                    "--pp-peer-double-buffer",
                    self.pp_peer_double_buffer || self.options.pp_peer_double_buffer,
                ),
                (
                    "--pp-prefill-async-dma",
                    self.pp_prefill_async_dma || self.options.pp_prefill_async_dma,
                ),
                (
                    "--pp-prefill-lossless-pack",
                    self.pp_prefill_lossless_pack || self.options.pp_prefill_lossless_pack,
                ),
                ("--overlap-mixed-turns", self.overlap_mixed_turns),
                ("--rebalance-groups", self.rebalance_groups),
                ("--parallel-rank-load", self.parallel_rank_load_cli),
            ] {
                if enabled {
                    return Err(format!(
                        "{flag} cannot be used with --package (single-GPU mode)"
                    ));
                }
            }
        }
        self.options.validate_int4_projections()?;
        let prefill_limit = MAX_LARGE_STEP_TOKENS;
        if !(1..=prefill_limit).contains(&self.prefill_chunk) {
            return Err(format!("--prefill-chunk must be in 1..={prefill_limit}"));
        }
        if let Some(slots) = self.options.slots
            && slots > MAX_REQUESTS
        {
            return Err(format!("--slots must be in 1..={MAX_REQUESTS}"));
        }
        if self.mtp > MAX_EXTENDED_DRAFTS {
            return Err(format!("--mtp must be in 1..={MAX_EXTENDED_DRAFTS}"));
        }
        if let Some(steps) = self.dflash2_draft_steps
            && !(1..=DFLASH2_STEPS).contains(&steps)
        {
            return Err(format!(
                "--dflash2-draft-steps must be in 1..={DFLASH2_STEPS}"
            ));
        }
        if self.dflash2_package.is_none() {
            if self.dflash2_checkpoint_dir.is_some() {
                return Err("--dflash2-checkpoint-dir requires --dflash2-package".to_owned());
            }
            if self.dflash2_kernels.is_some() {
                return Err("--dflash2-kernels requires --dflash2-package".to_owned());
            }
            if self.dflash2_draft_steps.is_some() {
                return Err("--dflash2-draft-steps requires --dflash2-package".to_owned());
            }
        } else {
            if self.mtp_package.is_some() || self.mtp > 0 {
                return Err(
                    "--dflash2-package is mutually exclusive with --mtp / --mtp-package".to_owned(),
                );
            }
            if self.package.is_none() {
                return Err(
                    "--dflash2-package requires --package (single-GPU mode)".to_owned(),
                );
            }
        }
        if let Some(min_drafts) = self.adaptive_mtp_min_drafts
            && min_drafts > MAX_EXTENDED_DRAFTS
        {
            return Err(format!(
                "--adaptive-mtp-min-drafts must be in 1..={MAX_EXTENDED_DRAFTS}"
            ));
        }
        if let Some(c1) = self.mtp_c1_drafts {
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
        if self.options.cublaslt_autotune_startup
            && matches!(self.options.gemm, GemmBackend::Triton)
        {
            return Err(
                "--cublaslt-autotune-startup requires --gemm cublas (cannot combine with --gemm triton)"
                    .to_owned(),
            );
        }
        if self.options.cublaslt_tuning.is_some()
            && matches!(self.options.gemm, GemmBackend::Triton)
        {
            return Err(
                "--cublaslt-tuning requires --gemm cublas (cannot combine with --gemm triton)"
                    .to_owned(),
            );
        }
        if self.options.moe_gpu_layers.is_some()
            && !matches!(self.options.moe_backend, MoeBackend::Marlin)
        {
            return Err(
                "--moe-gpu-layers requires --moe-backend marlin (incompatible with triton and marlin-hybrid)"
                    .to_owned(),
            );
        }
        if self.options.moe_expert_cache_slots.is_some() && self.options.moe_gpu_layers.is_none() {
            return Err("--moe-expert-cache-slots requires --moe-gpu-layers".to_owned());
        }
        if matches!(self.options.moe_backend, MoeBackend::Triton)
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
        if self.options.marlin_moe_fast && matches!(self.options.moe_backend, MoeBackend::Triton) {
            return Err(
                "--marlin-moe-fast requires --moe-backend marlin or marlin-hybrid".to_owned(),
            );
        }
        if self.prefill_chunk > MAX_STEP_TOKENS {
            self.options.max_step_tokens = Some(self.prefill_chunk.max(MAX_STEP_TOKENS));
        }
        if self.prefill_chunk > 256 {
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
            if !self.options.marlin_moe_fast {
                return Err("--qwen-moe-m8-grid4 requires --marlin-moe-fast".to_owned());
            }
        }
        if self.options.qwen_moe_m32_grid3 {
            if !self.options.marlin_moe_fast {
                return Err("--qwen-moe-m32-grid3 requires --marlin-moe-fast".to_owned());
            }
        }
        if self.options.mtp_prefill_cache_only {
            if self.mtp == 0 {
                return Err("--mtp-prefill-cache-only requires --mtp".to_owned());
            }
        }
        if self.options.qwen_moe_m8_dp {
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
            && !(self.options.qsa_decode_cuda || self.options.qsa_prefill_fast)
        {
            return Err(
                "--qsa-merge-one-head-cta requires --qsa-decode-cuda or --qsa-prefill-fast"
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
        if self.options.qwen_skinny_bf16.is_enabled()
            && self.options.qwen_skinny_bf16_kernels.is_none()
        {
            return Err("--qwen-skinny-bf16 requires --qwen-skinny-bf16-kernels".to_owned());
        }
        if !self.options.qwen_skinny_bf16.is_enabled()
            && self.options.qwen_skinny_bf16_kernels.is_some()
        {
            return Err("--qwen-skinny-bf16-kernels requires --qwen-skinny-bf16".to_owned());
        }
        if !self.options.qwen_fused_mlp_tc
            && !self.options.qwen_fused_shared_down
            && !self.options.qwen_small_bf16_tc
            && self.options.small_gemm_cuda_kernels.is_some()
        {
            return Err(
                "--small-gemm-cuda-kernels requires --qwen-fused-mlp-tc, --qwen-fused-shared-down, or --qwen-small-bf16-tc"
                    .to_owned(),
            );
        }
        if self.options.qwen_fused_mlp_tc {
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
        if self.options.qwen_small_bf16_tc {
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
            || self.options.qsa_prefill_attn_tc)
            && self.options.qsa_prefill_cuda_kernels.is_some()
        {
            return Err(
                "--qsa-prefill-cuda-kernels requires --qsa-prefill-fast, --qsa-prefill-attn-tc or --qsa-decode-cuda"
                    .to_owned(),
            );
        }
        if !self.options.qsa_decode_cuda && self.options.qsa_decode_cuda_splits.is_some() {
            return Err("--qsa-decode-cuda-splits requires --qsa-decode-cuda".to_owned());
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
        if self.mtp > 0 && self.mtp_package.is_none() {
            return Err(
                "--mtp needs --mtp-package (tools/export_package.py --mtp-package)".to_owned(),
            );
        }
        if self.mtp == 0 && self.mtp_package.is_some() {
            return Err("--mtp-package without --mtp would never run".to_owned());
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
        let min_active_drafts = if self.mtp == 0 {
            0
        } else if adaptive_min_batch > 1 {
            self.mtp.min(self.mtp_batch_drafts.unwrap_or(self.mtp))
        } else {
            self.mtp
                .min(self.mtp_c1_drafts.unwrap_or(self.mtp))
                .min(self.mtp_c1_deep_drafts.unwrap_or(self.mtp))
                .min(self.mtp_batch_drafts.unwrap_or(self.mtp))
        };
        if self.adaptive_mtp && self.mtp < 2 {
            return Err("--adaptive-mtp requires --mtp 2 or more".to_owned());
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
        if self.dflash2_package.is_none()
            && (self.dflash2_w8a16
                || self.dflash2_host_embed
                || self.dflash2_qsa_min_ctx.is_some())
        {
            return Err(
                "--dflash2-w8a16, --dflash2-host-embed, and --dflash2-qsa-min-ctx require --dflash2-package"
                    .to_owned(),
            );
        }
        if self.mtp == 0 && self.dflash2_package.is_none() && self.options.draft_head != DraftHead::Bf16 {
            return Err(format!(
                "--draft-head {} requires --mtp or --dflash2-package",
                self.options.draft_head.as_str()
            ));
        }
        if self.draft_vocab_size.is_some() && self.draft_vocab_file.is_none() {
            return Err("--draft-vocab-size requires --draft-vocab".to_owned());
        }
        if self.draft_vocab_file.is_some() && self.options.draft_head == DraftHead::Bf16 {
            return Err("--draft-vocab requires --draft-head w8a16 or w4a16".to_owned());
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
            if self.mtp == 0 {
                return Err("--mtp-fc-w8a16 requires --mtp".to_owned());
            }
            if !matches!(self.options.w8a16_backend, W8a16Backend::Marlin) {
                return Err("--mtp-fc-w8a16 requires --w8a16-backend marlin".to_owned());
            }
        }
        if self.options.mtp_fc_overlap {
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
        // Qwen MTP explicitly asks for > 4 drafts via `--mtp 5..=7` or `--mtp-c1-drafts 5..=7`,
        // or Qwen4 DFlash2 asks for > 4 draft steps (default 7 -> 8 verify tokens).
        let dflash2_steps = if self.dflash2_enabled() {
            self.dflash2_draft_steps()
        } else {
            0
        };
        if (self.max_mtp_drafts() > MAX_DRAFTS || dflash2_steps > MAX_DRAFTS || self.mtp_tree)
            && self.options.max_decode_tokens.is_none()
        {
            let target = self
                .max_mtp_drafts()
                .max(dflash2_steps)
                .saturating_add(1)
                .max(if self.mtp_tree { MAX_TREE_NODES } else { 0 });
            self.options.max_decode_tokens = Some(target);
        }
        // Wave Q27 VRAM optimization: when `--mtp <= 4` and (`--mtp-c1-drafts > 4` or `--mtp-tree`),
        // only solo (`batch == 1`) requests ever run `> 5` decode tokens, so share
        // the extra `max_decode_tokens - 5` GDN recurrent rows across slots.
        if self.mtp > 0
            && self.mtp <= MAX_DRAFTS
            && (self.mtp_c1_drafts.is_some_and(|d| d > MAX_DRAFTS) || self.mtp_tree)
        {
            self.options.c1_shared_recurrent_k8 = true;
        }
        Ok(())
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

/// End ids from the checkpoint plus <|im_start|>, or the --eos-id override.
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
    let compat_tok_cfg = std::fs::read(
        checkpoint
            .join("tokenizer-compat")
            .join("tokenizer_config.json"),
    )
    .ok()
    .and_then(|bytes| serde_json::from_slice::<Value>(&bytes).ok());
    if ids.is_empty() {
        return Err("checkpoint configs have no eos_token_id; use --eos-id".into());
    }
    // A generated `<|im_start|>` opens a made-up next turn, so it ends the
    // reply too. Without the file or the token the set stays as it was.
    let im_start = tok_cfg
        .as_ref()
        .and_then(im_start_id)
        .or_else(|| compat_tok_cfg.as_ref().and_then(im_start_id));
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

fn require_supported_ampere_sm(context: &Context) -> Result<(), String> {
    let info = context.device_info();
    if !matches!(
        (info.compute_capability_major, info.compute_capability_minor),
        (8, 0) | (8, 6)
    ) {
        return Err(format!(
            "device {} is not SM80 or SM86 (found SM{}{})",
            info.ordinal, info.compute_capability_major, info.compute_capability_minor
        ));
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
        moe_gpu_layers: None,
        moe_expert_cache_slots: None,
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
        fast_packed_lookahead: config.pp_overlap_prefill && config.options.fast_packed_lookahead,
        router_cuda_kernels: if config.options.moe_zero_copy_overlap
            || ((config.prefill_chunk > MAX_STEP_TOKENS
                || config.options.qwen_moe_block_size.max_block_size() > 8
                || config.options.qwen_fast_moe_align
                || config.options.qwen_fast_moe_align_decode)
                && config.options.moe_backend.uses_marlin())
            || config.options.pp_prefill_lossless_pack
            || (config.pp_overlap_prefill && config.options.fast_packed_lookahead)
        {
            config.options.router_cuda_kernels.clone()
        } else {
            None
        },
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
    model: QwenModelSpec,
    config: &EngineConfig,
    draft_vocab: Option<&DraftVocab>,
) -> usize {
    if config.mtp == 0 {
        return 0;
    }
    if config.options.draft_head == DraftHead::Bf16 && config.options.replaces_target_head() {
        return model.vocab_size * model.hidden_size * 2;
    }
    config
        .options
        .draft_head
        .device_bytes_for(model, draft_vocab)
}

/// A fully loaded single-GPU full-model engine plus its optional same-GPU MTP drafter.
pub struct LoadedSingleRankEngine<'ctx> {
    pub generator: SingleRankGenerator<'ctx>,
    pub drafter: Option<MtpDrafter<'ctx>>,
    pub draft_vocab: Option<Arc<DraftVocab>>,
    pub draft_head_additional_device_bytes: usize,
}

/// A fully loaded single-GPU `Qwen4-35B-A3B` target plus its co-resident GPU-0
/// native SM80 `Qwen4DFlash2Drafter`.
pub struct LoadedSingleRankDFlash2Engine<'ctx> {
    pub generator: SingleRankGenerator<'ctx>,
    pub drafter: Qwen4DFlash2Drafter<'ctx>,
}

/// Loads one full-model `Qwen4-35B-A3B` package on `device_ordinal` with GPU-0
/// DFlash2 target hidden taps enabled, and loads the pure native Rust + SM80 CUDA
/// [`Qwen4DFlash2Drafter`] on the same device sharing `lm_head` and `embed_tokens`.
pub fn load_single_gpu_dflash2_engine<'ctx>(
    contexts: &'ctx mut EngineContexts,
    config: &EngineConfig,
    device_ordinal: i32,
    record_margins: bool,
) -> Result<LoadedSingleRankDFlash2Engine<'ctx>, Box<dyn Error>> {
    let (package_path, kernels) = config
        .require_single_gpu_package()
        .map_err(Box::<dyn Error>::from)?;
    let dflash2_pkg_path = config
        .dflash2_package
        .as_deref()
        .ok_or("--dflash2-package is required")?;
    let dflash2_checkpoint_dir = config
        .dflash2_checkpoint_dir
        .clone()
        .or_else(|| dflash2_pkg_path.parent().map(Path::to_path_buf))
        .unwrap_or_else(|| PathBuf::from("."));
    let dflash2_kernels_dir = config.dflash2_kernels.clone().unwrap_or_else(|| {
        kernels
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .join("qwen4_dflash2")
    });
    let topk_kernels_dir = config.options.topk_cuda_kernels.clone().unwrap_or_else(|| {
        kernels
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .join("topk_cuda")
    });
    let small_gemm_kernels_dir = config
        .options
        .small_gemm_cuda_kernels
        .clone()
        .unwrap_or_else(|| {
            kernels
                .parent()
                .unwrap_or_else(|| Path::new("."))
                .join("small_gemm_cuda")
        });

    let marlin_dense_kernels_dir = config
        .options
        .marlin_dense_kernels
        .clone()
        .unwrap_or_else(|| {
            kernels
                .parent()
                .unwrap_or_else(|| Path::new("."))
                .join("marlin_dense")
        });

    let t_start = std::time::Instant::now();
    let dflash2_manifest = DFlash2Manifest::load_file(dflash2_pkg_path)?;
    let mapped = MappedFile::open(package_path)?;
    let pkg = ExecutionPackage::parse(mapped.bytes())?;
    let model = QwenModelSpec::from_manifest(pkg.manifest())?;
    if model != QwenModelSpec::QWEN4_35B_A3B {
        return Err(format!(
            "Qwen4 DFlash2 requires target model {}, got {}",
            QwenModelSpec::QWEN4_35B_A3B.name,
            model.name
        )
        .into());
    }

    let fast_startup_parallel = config.fast_startup_parallel;
    let host_cache = Arc::new(Mutex::new(VerifiedHostCache::new()));
    let can_reuse_target_w8_head = config.options.draft_head == DraftHead::W8a16
        && config
            .options
            .int8_projections
            .contains(&crate::executor::Int8ProjectionFamily::LmHead);
    let can_reuse_target_w4_head = config.options.draft_head == DraftHead::W4a16
        && config
            .options
            .int4_projections
            .contains(&crate::executor::Int8ProjectionFamily::LmHead);
    let defer_lm_head_drop =
        config.options.replaces_target_head() && !can_reuse_target_w8_head && !can_reuse_target_w4_head;
    let base_options = ExecutorOptions {
        pipeline_payload: false,
        final_head: true,
        head_multi: false,
        head_margins: record_margins,
        head_topk_check: config.check_topk,
        layers: Some((0, model.last_layer)),
        save_cublaslt_tuning: None,
        fast_ple_stage: config.fast_ple_stage || config.options.fast_ple_stage,
        pp_peer_double_buffer: false,
        pp_prefill_async_dma: false,
        pp_prefill_lossless_pack: false,
        mtp_fc_w8a16: false,
        mtp_fc_overlap: false,
        mtp_single_graph: false,
        mtp_batch_fast: false,
        mtp_reuse_qsa_selection: false,
        mtp_prefill_cache_only: false,
        mtp_tree: MtpTreeConfig::default(),
        mtp_tree_implicit_short_selection: false,
        defer_replaced_lm_head_drop: defer_lm_head_drop,
        fast_startup_single_pass: fast_startup_parallel || config.options.fast_startup_single_pass,
        fast_packed_lookahead: false,
        router_cuda_kernels: if config.options.moe_zero_copy_overlap
            || ((config.prefill_chunk > MAX_STEP_TOKENS
                || config.options.qwen_moe_block_size.max_block_size() > 8
                || config.options.qwen_fast_moe_align
                || config.options.qwen_fast_moe_align_decode)
                && config.options.moe_backend.uses_marlin())
        {
            config.options.router_cuda_kernels.clone()
        } else {
            None
        },
        ..config.options.clone()
    };

    *contexts = EngineContexts::default();
    let context = contexts.rank0.insert(Context::new(device_ordinal)?);
    require_supported_ampere_sm(context)?;
    let qsa_min_ctx = config
        .dflash2_qsa_min_ctx
        .unwrap_or(DFLASH2_QSA_DEFAULT_MIN_CTX);
    let cubins = crate::executor::StartupCubins::default();
    let (mut executor, target_timing, shared_cublaslt_tuning, dflash2_mapped) = cubins.during(
        || -> Result<
            (
                Layer0Executor<'ctx>,
                crate::executor::LoadTiming,
                Option<CublasLtTuning>,
                MappedFile,
            ),
            Box<dyn Error>,
        > {
            let (mut executor, target_timing, dflash2_mapped) = if fast_startup_parallel {
                let (options, deferred_ple, _) = open_host_tensors_deferred_ple_shared_cache(
                    pkg.manifest(),
                    &base_options,
                    Some(Arc::clone(&host_cache)),
                )?;
                let (load_res, ple_res, df_res) = std::thread::scope(|scope| {
                    let ple_handle = deferred_ple.map(|d| scope.spawn(move || d.verify(12)));
                    let df_handle = scope.spawn(|| {
                        DFlash2Weights::verify_file(&dflash2_manifest, &dflash2_checkpoint_dir)
                    });
                    let load_res =
                        Layer0Executor::load_with_options(context, pkg, kernels, &options);
                    let ple_res = match ple_handle {
                        Some(handle) => handle.join().unwrap_or_else(|_| {
                            Err(crate::host_tensors::HostTensorError::Package(
                                PackageError::HashMismatch(
                                    "PLE shard verification worker panicked".to_owned(),
                                ),
                            ))
                        }),
                        None => Ok(()),
                    };
                    let df_res = df_handle.join().unwrap_or_else(|_| {
                        Err(ExecutorError::InvalidPackage(
                            "DFlash2 weights verification worker panicked".to_owned(),
                        ))
                    });
                    (load_res, ple_res, df_res)
                });
                let (executor, timing) = load_res?;
                if let Err(err) = ple_res {
                    drop(executor);
                    return Err(ExecutorError::Ple(err.to_string()).into());
                }
                let dflash2_mapped = df_res?;
                (executor, timing, dflash2_mapped)
            } else {
                let (options, _) = {
                    let mut guard = host_cache
                        .lock()
                        .expect("verified host cache mutex poisoned");
                    open_host_tensors_from_manifest_cached(
                        pkg.manifest(),
                        &base_options,
                        &mut guard,
                    )?
                };
                let (executor, timing) =
                    Layer0Executor::load_with_options(context, pkg, kernels, &options)?;
                let dflash2_mapped =
                    DFlash2Weights::verify_file(&dflash2_manifest, &dflash2_checkpoint_dir)?;
                (executor, timing, dflash2_mapped)
            };
            if !executor.has_embedding() {
                return Err("single-GPU package has no embed_tokens.weight".into());
            }
            let (combine_mean_fn, num_warps, smem) =
                DFlash2KernelPack::load_combine_mean_function(context, &dflash2_kernels_dir)?;
            executor.enable_dflash2_taps(
                combine_mean_fn,
                num_warps,
                smem,
                dflash2_manifest.config.target_layers_array()?,
            )?;
            if dflash2_manifest.has_qsa_sidecar {
                executor.enable_dflash2_qsa_sidecar_taps_with_min_ctx(qsa_min_ctx)?;
            }
            let shared_cublaslt_tuning = executor
                .export_cublaslt_tuning()
                .filter(|table| !table.entries.is_empty());
            Ok((executor, target_timing, shared_cublaslt_tuning, dflash2_mapped))
        },
    )?;

    if let Some(save_path) = config.options.save_cublaslt_tuning.as_deref() {
        let merged = shared_cublaslt_tuning.clone().unwrap_or_default();
        merged.write_atomic(save_path)?;
        eprintln!(
            "cublaslt tuning saved to {} ({} entries)",
            save_path.display(),
            merged.entries.len()
        );
    }

    let t_after_target = std::time::Instant::now();
    let host_embed = executor
        .host_embedding()
        .ok_or("single-GPU executor has no host embed_tokens.weight for DFlash2 drafter")?;
    let drafter_stream = context.stream()?;
    let need_drafter_marlin_dense =
        config.dflash2_w8a16 || config.options.draft_head != DraftHead::Bf16;
    let (kernel_pack, drafter_marlin_dense, topk, small_gemm) = cubins.during(
        || -> Result<_, Box<dyn Error>> {
            let kernel_pack = DFlash2KernelPack::load(context, &dflash2_kernels_dir)?;
            let drafter_marlin_dense = if need_drafter_marlin_dense {
                Some(
                    crate::executor::marlin_dense::MarlinDenseBackend::load_with_p1_options(
                        context,
                        &drafter_stream,
                        &marlin_dense_kernels_dir,
                        config.options.marlin_dense_tiles,
                        config.options.marlin_dense_fast_decode,
                        config.options.marlin_dense_decode_config.as_deref(),
                        config.options.marlin_dense_n32_decode,
                        config.options.marlin_dense_sk4_decode,
                        false,
                        config.options.marlin_dense_batch_decode,
                        false,
                        0,
                        None,
                        config.options.draft_head == DraftHead::W4a16,
                    )?,
                )
            } else {
                None
            };
            let topk = crate::executor::topk_cuda::TopkCudaBackend::load_with_spec(
                context,
                &topk_kernels_dir,
                model,
            )?;
            let small_gemm = if small_gemm_kernels_dir.join("manifest.json").exists() {
                Some(crate::executor::small_gemm_cuda::SmallGemmCudaBackend::load(
                    context,
                    &small_gemm_kernels_dir,
                )?)
            } else {
                None
            };
            Ok((kernel_pack, drafter_marlin_dense, topk, small_gemm))
        },
    )?;

    let dflash2_lm_head = match config.options.draft_head {
        DraftHead::Bf16 => {
            let shared_lm_head = executor
                .shared_lm_head()
                .ok_or("single-GPU executor has no BF16 lm_head to share with DFlash2 drafter")?;
            if defer_lm_head_drop {
                executor.drop_replaced_bf16_lm_head();
            }
            crate::qwen_dflash2::DFlash2LmHead::Bf16(shared_lm_head)
        }
        DraftHead::W8a16 => {
            let dense = drafter_marlin_dense.as_ref().expect("loaded above");
            if let Some((weight, scales, vocab_size)) = executor.shared_w8a16_lm_head() {
                crate::qwen_dflash2::DFlash2LmHead::Marlin {
                    weight,
                    scales,
                    format: crate::executor::DenseFormat::W8a16,
                    vocab_size,
                    owned_weight_bytes: 0,
                }
            } else {
                let shared_lm_head = executor.shared_lm_head().ok_or(
                    "single-GPU executor has no BF16 or W8A16 lm_head for DFlash2 W8A16 draft head",
                )?;
                let vocab_size = shared_lm_head.buffer().len() / model.hidden_size;
                let mut staging = std::collections::HashMap::new();
                dense.quantize_and_repack_bf16_tensor(
                    &drafter_stream,
                    &mut staging,
                    shared_lm_head.buffer(),
                    "lm_head.sm80_w8a16_q",
                    "lm_head.sm80_w8a16_scale",
                    vocab_size,
                    model.hidden_size,
                )?;
                drop(shared_lm_head);
                if defer_lm_head_drop {
                    executor.drop_replaced_bf16_lm_head();
                }
                let weight = match staging.remove("lm_head.sm80_w8a16_q.marlin") {
                    Some(crate::executor::TensorBuffer::U8(buf)) => buf,
                    _ => return Err("failed to pack DFlash2 W8A16 lm_head weights".into()),
                };
                let scales = match staging.remove("lm_head.sm80_w8a16_scale.marlin") {
                    Some(crate::executor::TensorBuffer::Bf16(buf)) => buf,
                    _ => return Err("failed to pack DFlash2 W8A16 lm_head scales".into()),
                };
                let owned_weight_bytes = weight.byte_len() + scales.byte_len();
                crate::qwen_dflash2::DFlash2LmHead::Marlin {
                    weight,
                    scales,
                    format: crate::executor::DenseFormat::W8a16,
                    vocab_size,
                    owned_weight_bytes,
                }
            }
        }
        DraftHead::W4a16 => {
            let dense = drafter_marlin_dense.as_ref().expect("loaded above");
            if let Some((weight, scales, vocab_size)) = executor.shared_w4a16_lm_head() {
                crate::qwen_dflash2::DFlash2LmHead::Marlin {
                    weight,
                    scales,
                    format: crate::executor::DenseFormat::W4a16,
                    vocab_size,
                    owned_weight_bytes: 0,
                }
            } else {
                let shared_lm_head = executor.shared_lm_head().ok_or(
                    "single-GPU executor has no BF16 or W4A16 lm_head for DFlash2 W4A16 draft head",
                )?;
                let vocab_size = shared_lm_head.buffer().len() / model.hidden_size;
                let (weight, scales) = dense.quantize_u4(
                    &drafter_stream,
                    shared_lm_head.buffer(),
                    None,
                    vocab_size,
                    model.hidden_size,
                )?;
                drop(shared_lm_head);
                if defer_lm_head_drop {
                    executor.drop_replaced_bf16_lm_head();
                }
                let owned_weight_bytes = weight.byte_len() + scales.byte_len();
                crate::qwen_dflash2::DFlash2LmHead::Marlin {
                    weight,
                    scales,
                    format: crate::executor::DenseFormat::W4a16,
                    vocab_size,
                    owned_weight_bytes,
                }
            }
        }
    };

    let weights = DFlash2Weights::load_verified_opts(
        context,
        &drafter_stream,
        &dflash2_manifest,
        &dflash2_mapped,
        &host_embed,
        !config.dflash2_host_embed,
    )?;
    let mut blas = Blas::new(context, config.cublaslt.as_deref())?;
    if let Some(table) = &shared_cublaslt_tuning {
        let _ = blas.load_tuning(
            table,
            crate::qwen_dflash2::DFLASH2_BLAS_WORKSPACE_BYTES,
        );
    }
    let slots = executor.slot_count();
    let max_project_rows = executor.max_step_tokens();
    let qsa_target_kv = if dflash2_manifest.has_qsa_sidecar {
        executor.dflash2_qsa_kv_shared()
    } else {
        None
    };
    let drafter = Qwen4DFlash2Drafter::new_with_qsa_sidecar(
        context,
        drafter_stream,
        blas,
        kernel_pack,
        weights,
        dflash2_lm_head,
        drafter_marlin_dense,
        topk,
        small_gemm,
        if config.dflash2_host_embed {
            Some(host_embed)
        } else {
            None
        },
        qsa_target_kv,
        qsa_min_ctx,
        slots,
        slots,
        max_project_rows,
        config.options.cuda_graph,
        config.options.small_gemm_prepack_b,
        config.dflash2_w8a16,
    )?;
    let t_after_drafter_init = std::time::Instant::now();
    eprintln!(
        "loaded single-GPU {} + native SM80 Qwen4 DFlash2 drafter on device {} (draft_steps={}, draft_head={}, w8a16_backbone={}, host_embed={}, prepack_b={}, qsa_sidecar={}, qsa_min_ctx={}, {:.3} GiB drafter VRAM) | startup_phases: target={:.2}s (pkg={:.2}s hash={:.2}s stage={:.2}s h2d={:.2}s upload={:.2}s kern={:.2}s) drafter={:.2}s total={:.2}s",
        model.name,
        device_ordinal,
        config.dflash2_draft_steps(),
        config.options.draft_head.as_str(),
        config.dflash2_w8a16,
        config.dflash2_host_embed,
        config.options.small_gemm_prepack_b && !config.dflash2_w8a16,
        drafter.has_qsa_sidecar(),
        qsa_min_ctx,
        drafter.device_bytes() as f64 / (1u64 << 30) as f64,
        t_after_target.duration_since(t_start).as_secs_f64(),
        target_timing.package_validation_seconds,
        target_timing.device_range_hash_seconds,
        target_timing.pinned_staging_seconds,
        target_timing.h2d_upload_seconds,
        target_timing.weight_upload_seconds,
        target_timing.kernel_load_seconds,
        t_after_drafter_init.duration_since(t_after_target).as_secs_f64(),
        t_after_drafter_init.duration_since(t_start).as_secs_f64(),
    );
    let generator = SingleRankGenerator::new(executor)?;
    Ok(LoadedSingleRankDFlash2Engine { generator, drafter })
}

/// Loads one full-model package (`layers 0..=last_layer` + embedding + PLE + final_head)
/// and optional same-GPU MTP drafter on `device_ordinal` for non-batched single-GPU serving.
pub fn load_single_gpu_engine<'ctx>(
    contexts: &'ctx mut EngineContexts,
    config: &EngineConfig,
    device_ordinal: i32,
    record_margins: bool,
) -> Result<LoadedSingleRankEngine<'ctx>, Box<dyn Error>> {
    load_single_gpu_engine_with(contexts, config, device_ordinal, record_margins, false)
}

/// Loads one full-model package and optional same-GPU MTP drafter on `device_ordinal` for
/// batched single-GPU serving (`--max-batch >= 2` or `--dp 2` with `--package`).
pub fn load_single_gpu_engine_batched<'ctx>(
    contexts: &'ctx mut EngineContexts,
    config: &EngineConfig,
    device_ordinal: i32,
    record_margins: bool,
) -> Result<LoadedSingleRankEngine<'ctx>, Box<dyn Error>> {
    load_single_gpu_engine_with(contexts, config, device_ordinal, record_margins, true)
}

fn load_single_gpu_engine_with<'ctx>(
    contexts: &'ctx mut EngineContexts,
    config: &EngineConfig,
    device_ordinal: i32,
    record_margins: bool,
    batched_drafter: bool,
) -> Result<LoadedSingleRankEngine<'ctx>, Box<dyn Error>> {
    let (package_path, kernels) = config
        .require_single_gpu_package()
        .map_err(Box::<dyn Error>::from)?;
    let mapped = MappedFile::open(package_path)?;
    let pkg = ExecutionPackage::parse(mapped.bytes())?;
    let model = QwenModelSpec::from_manifest(pkg.manifest())?;
    let draft_vocab = match &config.draft_vocab_file {
        Some(path) => {
            let vocab = load_draft_vocab(path, config.draft_vocab_size)?;
            eprintln!(
                "draft vocabulary: {} ids from {}, {} filled to {} rows ({} device bytes)",
                vocab.file_len(),
                path.display(),
                vocab.len() - vocab.file_len(),
                vocab.len(),
                config
                    .options
                    .draft_head
                    .device_bytes_for(model, Some(&vocab))
            );
            Some(Arc::new(vocab))
        }
        None => None,
    };
    let draft_head_additional_device_bytes =
        draft_head_additional_device_bytes(model, config, draft_vocab.as_deref());
    let fast_startup_parallel = config.fast_startup_parallel;
    let host_cache = Arc::new(Mutex::new(VerifiedHostCache::new()));
    let defer_lm_head_drop = config.mtp > 0 && config.options.replaces_target_head();
    let base_options = ExecutorOptions {
        pipeline_payload: false,
        final_head: true,
        head_multi: config.mtp > 0,
        head_margins: record_margins,
        head_topk_check: config.check_topk,
        layers: Some((0, model.last_layer)),
        save_cublaslt_tuning: None,
        fast_ple_stage: config.fast_ple_stage || config.options.fast_ple_stage,
        pp_peer_double_buffer: false,
        pp_prefill_async_dma: false,
        pp_prefill_lossless_pack: false,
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
        defer_replaced_lm_head_drop: defer_lm_head_drop,
        fast_startup_single_pass: fast_startup_parallel || config.options.fast_startup_single_pass,
        fast_packed_lookahead: false,
        router_cuda_kernels: if config.options.moe_zero_copy_overlap
            || ((config.prefill_chunk > MAX_STEP_TOKENS
                || config.options.qwen_moe_block_size.max_block_size() > 8
                || config.options.qwen_fast_moe_align
                || config.options.qwen_fast_moe_align_decode)
                && config.options.moe_backend.uses_marlin())
        {
            config.options.router_cuda_kernels.clone()
        } else {
            None
        },
        ..config.options.clone()
    };

    *contexts = EngineContexts::default();
    let context = contexts.rank0.insert(Context::new(device_ordinal)?);
    require_supported_ampere_sm(context)?;
    let cubins = crate::executor::StartupCubins::default();
    let (executor, drafter, shared_cublaslt_tuning) = cubins.during(
        || -> Result<
            (
                Layer0Executor<'ctx>,
                Option<MtpDrafter<'ctx>>,
                Option<CublasLtTuning>,
            ),
            Box<dyn Error>,
        > {
            run_with_prevalidated_packages_opt(
                None,
                config.mtp_package.as_deref(),
                PREVALIDATE_MAX_WORKERS,
                |prevalidator| {
                    let mut executor = if fast_startup_parallel {
                        let (options, deferred_ple, _) =
                            open_host_tensors_deferred_ple_shared_cache(
                                pkg.manifest(),
                                &base_options,
                                Some(Arc::clone(&host_cache)),
                            )?;
                        if let Some(deferred) = deferred_ple {
                            let (load_res, ple_res) = std::thread::scope(|scope| {
                                let ple_handle = scope.spawn(move || deferred.verify(4));
                                let load_res = Layer0Executor::load_with_options(
                                    context, pkg, kernels, &options,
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
                            let (executor, _) = load_res?;
                            if let Err(err) = ple_res {
                                drop(executor);
                                return Err(ExecutorError::Ple(err.to_string()).into());
                            }
                            executor
                        } else {
                            let (executor, _) = Layer0Executor::load_with_options(
                                context, pkg, kernels, &options,
                            )?;
                            executor
                        }
                    } else {
                        let (options, _) = {
                            let mut guard = host_cache
                                .lock()
                                .expect("verified host cache mutex poisoned");
                            open_host_tensors_from_manifest_cached(
                                pkg.manifest(),
                                &base_options,
                                &mut guard,
                            )?
                        };
                        let (executor, _) =
                            Layer0Executor::load_with_options(context, pkg, kernels, &options)?;
                        executor
                    };
                    if !executor.has_embedding() {
                        return Err("single-GPU package has no embed_tokens.weight".into());
                    }
                    eprintln!(
                        "loaded single-GPU {} (layers 0-{}) on device {}",
                        model.name, model.last_layer, device_ordinal
                    );
                    let mut shared_cublaslt_tuning = executor
                        .export_cublaslt_tuning()
                        .filter(|table| !table.entries.is_empty());
                    let shared_lm_head =
                        if config.mtp > 0 && config.options.draft_head != DraftHead::W8a16 {
                            Some(
                                executor
                                    .shared_lm_head()
                                    .ok_or("single-GPU executor has no lm_head to share with the drafter")?,
                            )
                        } else {
                            None
                        };
                    let pre_quantized_lm_head =
                        if defer_lm_head_drop && config.options.draft_head == DraftHead::W8a16 {
                            let head = match &draft_vocab {
                                Some(vocab) => executor.quantized_lm_head_pruned(vocab)?,
                                None => executor.quantized_lm_head()?,
                            };
                            Some(head)
                        } else {
                            None
                        };
                    if defer_lm_head_drop && config.options.draft_head != DraftHead::W4a16 {
                        executor.drop_replaced_bf16_lm_head();
                    }
                    let drafter = match prevalidator.take_mtp()? {
                        Some(validated_mtp) => {
                            let options = mtp_drafter_options(
                                config,
                                draft_vocab.clone(),
                                shared_cublaslt_tuning.clone(),
                                batched_drafter,
                            );
                            let (options, _) = if fast_startup_parallel {
                                open_host_tensors_from_manifest_shared_cache(
                                    validated_mtp.manifest(),
                                    &options,
                                    &host_cache,
                                )?
                            } else {
                                let mut guard = host_cache
                                    .lock()
                                    .expect("verified host cache mutex poisoned");
                                open_host_tensors_from_manifest_cached(
                                    validated_mtp.manifest(),
                                    &options,
                                    &mut guard,
                                )?
                            };
                            let host = options.host_tensors.clone().ok_or(
                                "the MTP package needs its host tensors (--checkpoint-dir)",
                            )?;
                            let shared_qsa_step = if options.qwen_slim_scratch {
                                executor.shared_qsa_step_scratch().filter(|shared| {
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
                                executor.shared_marlin_dense_dequant_scratch()
                            } else {
                                None
                            };
                            let (mut mtp_exec, _) =
                                Layer0Executor::load_validated_with_shared_scratch(
                                    context,
                                    validated_mtp,
                                    kernels,
                                    &options,
                                    shared_qsa_step,
                                    shared_marlin_dequant,
                                    executor.prefill_dequant_cache_bytes(),
                                )?;
                            if let Some(table) = mtp_exec.export_cublaslt_tuning()
                                && !table.entries.is_empty()
                            {
                                shared_cublaslt_tuning
                                    .get_or_insert_with(CublasLtTuning::default)
                                    .merge(table);
                            }
                            match config.options.draft_head {
                                DraftHead::Bf16 => mtp_exec.install_shared_lm_head(
                                    shared_lm_head.ok_or(
                                        "single-GPU executor has no lm_head to share with the drafter",
                                    )?,
                                )?,
                                DraftHead::W4a16 => {
                                    mtp_exec.install_w4_lm_head(
                                        shared_lm_head.ok_or("missing BF16 draft donor")?,
                                    )?;
                                    if defer_lm_head_drop {
                                        executor.drop_replaced_bf16_lm_head();
                                    }
                                }
                                DraftHead::W8a16 => {
                                    let head = match pre_quantized_lm_head {
                                        Some(head) => head,
                                        None => match &draft_vocab {
                                            Some(vocab) => {
                                                executor.quantized_lm_head_pruned(vocab)?
                                            }
                                            None => executor.quantized_lm_head()?,
                                        },
                                    };
                                    mtp_exec.install_quantized_lm_head(head)?;
                                }
                            }
                            eprintln!(
                                "loaded single-GPU MTP drafter (layer {}) on device {} with {} lm_head{}{}",
                                model.mtp_layer,
                                device_ordinal,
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
                                        " (shared QSA step scratch: {:.3} GiB saved)",
                                        bytes as f64 / (1u64 << 30) as f64
                                    )
                                })
                            );
                            let mut drafter = MtpDrafter::new(mtp_exec, host)?;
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
                    Ok((executor, drafter, shared_cublaslt_tuning))
                },
            )
        },
    )?;
    if let Some(save_path) = config.options.save_cublaslt_tuning.as_deref() {
        let mut merged = executor.export_cublaslt_tuning().unwrap_or_default();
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
    let generator = SingleRankGenerator::new(executor)?;
    Ok(LoadedSingleRankEngine {
        generator,
        drafter,
        draft_vocab,
        draft_head_additional_device_bytes,
    })
}

/// The worker drops the borrowed engine before destroying these contexts, including on unwind.
#[derive(Default)]
pub struct EngineContexts {
    rank0: Option<Context>,
    rank1: Option<Context>,
}

impl EngineContexts {
    #[cfg(test)]
    pub(super) fn mock_sm80_pair(&mut self) -> Result<[&Context; 2], String> {
        use crate::cuda::{cublaslt, ffi::mock};
        mock::reset();
        cublaslt::mock::reset();
        let a = self.rank0.insert(Context::with_driver(mock::driver(), 0).map_err(|e| e.to_string())?);
        let b = self.rank1.insert(Context::with_driver(mock::driver(), 1).map_err(|e| e.to_string())?);
        Ok([a, b])
    }

    pub(super) fn slots_mut(&mut self) -> [&mut Option<Context>; 2] {
        [&mut self.rank0, &mut self.rank1]
    }

    pub(super) fn sm80_pair(&mut self, ordinals: [i32; 2]) -> Result<[&Context; 2], String> {
        let [left, right] = ordinals;
        let rank0 = self
            .rank0
            .insert(Context::new(left).map_err(|e| e.to_string())?);
        require_sm80(rank0)?;
        let rank1 = self
            .rank1
            .insert(Context::new(right).map_err(|e| e.to_string())?);
        require_sm80(rank1)?;
        Ok([rank0, rank1])
    }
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
        require_supported_ampere_sm(ctx)?;
        load1(ctx, seed, used)
    };
    let cubins = crate::executor::StartupCubins::default();
    cubins.during(|| {
        if !config.parallel_rank_load
            || config.device0 == config.device1
            || config.options.cublaslt_autotune_startup
        {
            let ctx = contexts.rank0.insert(create_context(config.device0)?);
            require_supported_ampere_sm(ctx)?;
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
                        require_supported_ampere_sm(ctx)?;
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
    let draft_head_additional_device_bytes = draft_head_additional_device_bytes(
        QwenModelSpec::QWEN38_FLASH_NEXT,
        config,
        draft_vocab.as_deref(),
    );

    let fast_startup_parallel = config.fast_startup_parallel;
    let rank_hash_workers = if fast_startup_parallel
        && config.parallel_rank_load
        && config.device0 != config.device1
        && !config.options.cublaslt_autotune_startup
    {
        Some(
            std::thread::available_parallelism()
                .map_or(4, usize::from)
                .div_euclid(2)
                .max(2),
        )
    } else {
        None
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
        fast_startup_single_pass: fast_startup_parallel || config.options.fast_startup_single_pass,
        startup_hash_workers: rank_hash_workers.or(config.options.startup_hash_workers),
        fast_packed_lookahead: config.pp_overlap_prefill && config.options.fast_packed_lookahead,
        router_cuda_kernels: if config.options.moe_zero_copy_overlap
            || ((config.prefill_chunk > MAX_STEP_TOKENS
                || config.options.qwen_moe_block_size.max_block_size() > 8
                || config.options.qwen_fast_moe_align
                || config.options.qwen_fast_moe_align_decode)
                && config.options.moe_backend.uses_marlin())
            || config.options.pp_prefill_lossless_pack
            || (config.pp_overlap_prefill && config.options.fast_packed_lookahead)
        {
            config.options.router_cuda_kernels.clone()
        } else {
            None
        },
        ..config.options.clone()
    };
    let prevalidate_rank1 = (!fast_startup_parallel).then_some(rank1_package);
    let (rank0, (rank1, drafter, shared_cublaslt_tuning)) = run_with_prevalidated_packages_opt(
        prevalidate_rank1,
        config.mtp_package.as_deref(),
        PREVALIDATE_MAX_WORKERS,
        |prevalidator| {
            let (eager_mapped0, eager_options0) = if fast_startup_parallel {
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
                    let rank0 = if fast_startup_parallel {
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
                                let ple_handle = scope.spawn(move || deferred.verify(4));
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
                        fast_startup_single_pass: fast_startup_parallel
                            || config.options.fast_startup_single_pass,
                        startup_hash_workers: rank_hash_workers
                            .or(config.options.startup_hash_workers),
                        fast_packed_lookahead: false,
                        router_cuda_kernels: if config.options.moe_zero_copy_overlap
                            || ((config.prefill_chunk > MAX_STEP_TOKENS
                                || config.options.qwen_moe_block_size.max_block_size() > 8
                                || config.options.qwen_fast_moe_align
                                || config.options.qwen_fast_moe_align_decode)
                                && config.options.moe_backend.uses_marlin())
                            || config.options.pp_prefill_lossless_pack
                        {
                            config.options.router_cuda_kernels.clone()
                        } else {
                            None
                        },
                        ..config.options.clone()
                    };
                    let mut rank1 = if fast_startup_parallel {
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
                    let drafter = match prevalidator.take_mtp()? {
                        Some(validated_mtp) => {
                            let options = mtp_drafter_options(
                                config,
                                draft_vocab.clone(),
                                shared_cublaslt_tuning.clone(),
                                batched_drafter,
                            );
                            let (options, _) = if fast_startup_parallel {
                                open_host_tensors_from_manifest_shared_cache(
                                    validated_mtp.manifest(),
                                    &options,
                                    &host_cache,
                                )?
                            } else {
                                let mut guard = host_cache
                                    .lock()
                                    .expect("verified host cache mutex poisoned");
                                open_host_tensors_from_manifest_cached(
                                    validated_mtp.manifest(),
                                    &options,
                                    &mut guard,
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
                            let (mut executor, _) =
                                Layer0Executor::load_validated_with_shared_scratch(
                                    context1,
                                    validated_mtp,
                                    kernels,
                                    &options,
                                    shared_qsa_step,
                                    shared_marlin_dequant,
                                    cache_used + rank1.prefill_dequant_cache_bytes(),
                                )?;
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
pub(super) fn check_context(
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

/// Single-GPU serial native engine (`sm80-serve --package FILE.qep --max-batch 1`).
/// Runs all layers `0..=last_layer` + optional same-GPU MTP on one CUDA device
/// with zero PP=2 transfer.
pub struct SingleRankNativeEngine<'ctx> {
    generator: SingleRankGenerator<'ctx>,
    drafter: Option<BatchedMtpDrafter<'ctx>>,
    mtp: usize,
    prefill_chunk: usize,
    max_context: usize,
}

impl<'ctx> SingleRankNativeEngine<'ctx> {
    pub fn new(loaded: LoadedSingleRankEngine<'ctx>, config: &EngineConfig) -> Result<Self, String> {
        let drafter = match loaded.drafter {
            Some(drafter) => Some(drafter.into_batched().map_err(|e| e.to_string())?),
            None => None,
        };
        Ok(Self {
            generator: loaded.generator,
            drafter,
            mtp: config.c1_effective_mtp(),
            prefill_chunk: config.prefill_chunk,
            max_context: config.max_context(),
        })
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
        let target_slot = self.generator.admit().map_err(internal)?;
        let drafter_slot = match self.drafter.as_mut() {
            Some(drafter) => match drafter.admit() {
                Ok(slot) => Some(slot),
                Err(error) => {
                    let _ = self.generator.release(target_slot);
                    return Err(internal(error));
                }
            },
            None => None,
        };
        let outcome = self.run_admitted(
            target_slot,
            drafter_slot,
            prompt_ids,
            max_tokens,
            eos_ids,
            emit,
            should_abort,
        );
        let release_target = self.generator.release(target_slot);
        let release_drafter = match (self.drafter.as_mut(), drafter_slot) {
            (Some(drafter), Some(slot)) => drafter.release(slot),
            _ => Ok(()),
        };
        match outcome {
            Ok(res) => {
                release_target.and(release_drafter).map_err(internal)?;
                Ok(res)
            }
            Err(error) => Err(error),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_admitted(
        &mut self,
        target_slot: Request,
        drafter_slot: Option<Request>,
        prompt_ids: &[i64],
        max_tokens: usize,
        eos_ids: &[i64],
        emit: &mut dyn FnMut(&[i32]) -> bool,
        should_abort: &mut dyn FnMut() -> bool,
    ) -> Result<GenerateOutcome, ApiError> {
        let internal = |e: crate::executor::ExecutorError| ApiError::internal(e.to_string());
        let mut generated = 0usize;
        let mut drafts: Vec<i32> = Vec::new();
        let chunks: Vec<&[i64]> = prompt_ids.chunks(self.prefill_chunk).collect();
        let mut last_token = 0i32;
        for (index, chunk) in chunks.iter().enumerate() {
            if should_abort() {
                return Ok(GenerateOutcome::Aborted);
            }
            let is_last = index + 1 == chunks.len();
            self.generator.set_skip_prefill_lm_head(!is_last);
            if let (Some(drafter), Some(d_slot)) = (self.drafter.as_mut(), drafter_slot) {
                let prefill = self
                    .generator
                    .prefill_chunk_mtp(target_slot, chunk)
                    .map_err(internal)?;
                if should_abort() {
                    return Ok(GenerateOutcome::Aborted);
                }
                let next_first = (!is_last).then(|| chunks[index + 1][0]);
                let want_drafts = is_last && max_tokens > 1;
                let absorb = PrefillAbsorb {
                    drafter: d_slot,
                    next_first,
                    want_drafts,
                };
                let mut drafted = absorb_prefill(
                    drafter,
                    false,
                    &[(absorb, *chunk)],
                    std::slice::from_ref(&prefill),
                    self.mtp,
                )
                .map_err(internal)?;
                if want_drafts {
                    drafts = drafted.pop().unwrap_or_default();
                }
                if is_last {
                    last_token = prefill.next_token;
                }
            } else {
                let tok = self
                    .generator
                    .prefill_chunk(target_slot, chunk)
                    .map_err(internal)?;
                if is_last {
                    last_token = tok;
                }
            }
        }
        generated += 1;
        if !emit(&[last_token]) {
            return Ok(GenerateOutcome::Aborted);
        }
        let mut stopped = eos_ids.contains(&i64::from(last_token));
        if let (Some(drafter), Some(d_slot)) = (self.drafter.as_mut(), drafter_slot) {
            while generated < max_tokens && !stopped {
                if should_abort() {
                    return Ok(GenerateOutcome::Aborted);
                }
                let current = i64::from(last_token);
                let mut outcomes = self
                    .generator
                    .verify_step(&[(target_slot, current, drafts.as_slice())])
                    .map_err(internal)?;
                let outcome = outcomes.pop().expect("one verify outcome");
                let remaining = max_tokens - generated;
                let mut batch: Vec<i32> = Vec::new();
                for token in outcome.accepted.emitted.iter().take(remaining) {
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
                    let mut next = drafter
                        .draft_next_round(
                            &[DraftNextInput {
                                request: d_slot,
                                accepted: &outcome.accepted,
                                drafts: &drafts,
                                verify_multi: outcome.multi,
                            }],
                            self.mtp,
                        )
                        .map_err(internal)?;
                    drafts = next.pop().unwrap_or_default();
                }
            }
            return Ok(GenerateOutcome::Finished { stop: stopped });
        }
        while generated < max_tokens && !stopped {
            if should_abort() {
                return Ok(GenerateOutcome::Aborted);
            }
            let next = self
                .generator
                .decode_step(&[(target_slot, i64::from(last_token))])
                .map_err(internal)?;
            last_token = next[0];
            generated += 1;
            if !emit(&[last_token]) {
                return Ok(GenerateOutcome::Aborted);
            }
            stopped = eos_ids.contains(&i64::from(last_token));
        }
        Ok(GenerateOutcome::Finished { stop: stopped })
    }
}

impl Engine for SingleRankNativeEngine<'_> {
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
    /// Explicit live-slot limit for resident engines that can fill a prompt burst.
    fn resident_slot_limit(&self) -> Option<usize> {
        None
    }
    /// Prompt chunk size while the resident slots hold only fresh, single-chunk requests.
    fn initial_resident_chunk(&self) -> Option<usize> {
        None
    }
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

/// One request's input for continuous cross-step pipelined plain decode.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BatchDecodeInput<S: Copy> {
    pub slot: S,
    pub token: i64,
    pub forced: Option<i32>,
}

/// One request's outcome from continuous cross-step pipelined plain decode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BatchDecodeOutcome {
    pub next_token: i32,
    pub replaced: Option<i32>,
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
    /// A model with its own cache banks can restore a committed prompt cut on admission.
    /// An exact hit receives an empty final prefill chunk to project its saved hidden row.
    fn admit_prompt(&mut self, _prompt: &[i64]) -> Result<(Self::Slot, usize), ApiError> {
        self.admit().map(|slot| (slot, 0))
    }
    fn attach_request(
        &mut self,
        _slot: Self::Slot,
        _id: u64,
        _prompt: &[i64],
        _sampling: Sampling,
    ) {
    }
    fn finish_request(&mut self, slot: Self::Slot) -> Result<(), ApiError> {
        self.release(slot)
    }
    fn validate_prompt(&self, _prompt: &[i64]) -> Result<(), ApiError> {
        Ok(())
    }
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

    /// Same as [`Self::prefill_chunk_mtp`], informing sliding-window drafters how many
    /// additional prompt tokens will be prefilled into `slot` before any cache retention,
    /// fork, or decode reads the drafter ring buffer.
    fn prefill_chunk_mtp_with_tail(
        &mut self,
        slot: Self::Slot,
        token_ids: &[i64],
        next_first: Option<i64>,
        want_drafts: bool,
        remaining_before_read: usize,
    ) -> Result<(i32, Vec<i32>), ApiError> {
        let _ = remaining_before_read;
        self.prefill_chunk_mtp(slot, token_ids, next_first, want_drafts)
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

    /// Continuous cross-step A/B pipelining for plain (`draft_count() == 0`) decode:
    /// when true, `BatchedScheduler` partitions active decoding requests into two
    /// balanced groups and alternates submitting them to [`Self::decode_step_pipelined`]
    /// so GPU 0 (current group) overlaps continuously with GPU 1 (previous group) across
    /// decode steps without a per-step pipeline bubble. Default off.
    fn decode_pipeline_enabled(&self) -> bool {
        false
    }

    /// Whether a plain-decode group is currently staged on rank 0 waiting for its
    /// rank-1 completion.
    fn decode_pipeline_pending(&self) -> bool {
        false
    }

    /// Stages `inputs` on rank 0 while finishing the previously staged group on rank 1
    /// and returning the previously staged group's outcomes in its submission order.
    /// On an opening call when nothing is staged, launches `inputs` on rank 0 and
    /// returns an empty `Vec`. Every slot in `inputs` must be disjoint from any
    /// currently staged group.
    fn decode_step_pipelined(
        &mut self,
        inputs: &[BatchDecodeInput<Self::Slot>],
    ) -> Result<Vec<BatchDecodeOutcome>, ApiError> {
        let _ = inputs;
        Err(ApiError::internal(
            "batched backend has no continuous decode pipeline",
        ))
    }

    /// Finishes the last staged plain-decode group on rank 1 and returns its outcomes
    /// in submission order (empty when nothing is staged).
    fn decode_pipeline_drain(&mut self) -> Result<Vec<BatchDecodeOutcome>, ApiError> {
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

impl BatchBackend for SingleRankGenerator<'_> {
    type Slot = Request;

    fn slots(&self) -> usize {
        self.slot_count()
    }

    fn admit(&mut self) -> Result<Self::Slot, ApiError> {
        SingleRankGenerator::admit(self).map_err(|e| ApiError::internal(e.to_string()))
    }

    fn fork(&mut self, source: Self::Slot) -> Result<Self::Slot, ApiError> {
        SingleRankGenerator::fork(self, source).map_err(|e| ApiError::internal(e.to_string()))
    }

    fn set_sampling(
        &mut self,
        slot: Self::Slot,
        sampling: Sampling,
        reply_start: usize,
    ) -> Result<(), ApiError> {
        SingleRankGenerator::set_sampling(self, slot, sampling, reply_start)
            .map_err(|e| ApiError::internal(e.to_string()))
    }

    fn prefill_chunk(&mut self, slot: Self::Slot, token_ids: &[i64]) -> Result<i32, ApiError> {
        SingleRankGenerator::prefill_chunk(self, slot, token_ids)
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
        let next = SingleRankGenerator::prefill_chunks(self, &chunks)
            .map_err(|e| ApiError::internal(e.to_string()))?;
        Ok(next
            .into_iter()
            .map(|next_token| BatchPrefillOutcome {
                next_token,
                drafts: Vec::new(),
            })
            .collect())
    }

    fn decode_step(
        &mut self,
        inputs: &[(Self::Slot, i64)],
        forced: &[ForcedRows],
    ) -> Result<Vec<(i32, Option<i32>)>, ApiError> {
        SingleRankGenerator::decode_step(self, inputs)
            .map_err(|e| ApiError::internal(e.to_string()))
            .and_then(|next| settle_decoded(next, forced))
    }

    fn release(&mut self, slot: Self::Slot) -> Result<(), ApiError> {
        SingleRankGenerator::release(self, slot).map_err(|e| ApiError::internal(e.to_string()))
    }
}

/// One served request's slots under single-GPU batched MTP: its single-GPU target
/// slot plus its same-GPU drafter slot.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SingleRankMtpSlot {
    pub target: Request,
    pub drafter: Request,
}

/// Single-GPU batched MTP backend combining one [`SingleRankGenerator`] and one
/// same-GPU [`BatchedMtpDrafter`]. Plugs directly into [`BatchedScheduler`],
/// prefix caching, continuous batching, sampling, adaptive MTP, and optional
/// solo tree speculation with zero PP=2 transfer.
pub struct SingleRankMtpBackend<'ctx> {
    generator: SingleRankGenerator<'ctx>,
    drafter: BatchedMtpDrafter<'ctx>,
    draft_count: usize,
    c1_draft_count: Option<usize>,
    c1_adaptive_ema: bool,
    c1_deep_drafts: Option<usize>,
    c1_deep_context: usize,
    batch_draft_count: Option<usize>,
    c1_ema: [Option<C1AdaptiveEma>; MAX_REQUESTS],
    stats: MtpAcceptanceStats,
    logged_stats: MtpAcceptanceStats,
    timing: MtpRoundTiming,
    live_slots: usize,
    enlisted: [Option<Request>; MAX_REQUESTS],
    draft_sampling: bool,
    mtp_tree: MtpTreeConfig,
    pending_slot_tree: [Option<(TreeSpec, TreeProposals)>; MAX_REQUESTS],
    tree_ema: [Option<TreeAdaptiveEma>; MAX_REQUESTS],
    tree_interval_rounds: u64,
    tree_interval_branch_hits: u64,
}

impl<'ctx> SingleRankMtpBackend<'ctx> {
    pub fn new(
        generator: SingleRankGenerator<'ctx>,
        drafter: BatchedMtpDrafter<'ctx>,
        draft_count: usize,
    ) -> Result<Self, String> {
        if generator.model_spec() != drafter.model_spec() {
            return Err(format!(
                "single-GPU target model {} does not match drafter model {}",
                generator.model_spec().name,
                drafter.model_spec().name
            ));
        }
        let max_supported = generator
            .max_decode_tokens()
            .min(drafter.max_decode_tokens())
            .saturating_sub(1);
        if draft_count == 0 || draft_count > max_supported {
            return Err(format!(
                "single-GPU batched MTP needs a draft count in 1..={max_supported}"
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
            enlisted: [None; MAX_REQUESTS],
            draft_sampling: false,
            mtp_tree: MtpTreeConfig::default(),
            pending_slot_tree: std::array::from_fn(|_| None),
            tree_ema: [None; MAX_REQUESTS],
            tree_interval_rounds: 0,
            tree_interval_branch_hits: 0,
        })
    }

    pub fn with_c1_draft_count(mut self, c1_draft_count: Option<usize>) -> Result<Self, String> {
        if let Some(c1) = c1_draft_count {
            let max_supported = self
                .generator
                .max_decode_tokens()
                .min(self.drafter.max_decode_tokens())
                .saturating_sub(1);
            if c1 == 0 || c1 > max_supported {
                return Err(format!(
                    "single-GPU MTP c1 draft count must be in 1..={max_supported}, got {c1}"
                ));
            }
            if let Some(adaptive) = self.drafter.adaptive_mtp()
                && adaptive.applies_to_batch(1)
            {
                adaptive.validate(c1).map_err(|error| error.to_string())?;
            }
        }
        self.c1_draft_count = c1_draft_count;
        Ok(self)
    }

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
        }
        self.c1_deep_drafts = c1_deep_drafts;
        self.c1_deep_context = c1_deep_context;
        Ok(self)
    }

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
            if let Some(adaptive) = self.drafter.adaptive_mtp()
                && adaptive.applies_to_batch(MTP_BATCH_DRAFTS_MIN_BATCH)
            {
                adaptive
                    .validate(batch_d)
                    .map_err(|error| error.to_string())?;
            }
        }
        self.batch_draft_count = batch_draft_count;
        Ok(self)
    }

    pub fn with_adaptive_mtp(mut self, config: Option<AdaptiveMtpConfig>) -> Result<Self, String> {
        if let Some(cfg) = config {
            if cfg.applies_to_batch(1) {
                cfg.validate(self.c1_draft_count.unwrap_or(self.draft_count))
                    .map_err(|error| error.to_string())?;
            }
            cfg.validate(self.draft_count)
                .map_err(|error| error.to_string())?;
            if let Some(batch_d) = self.batch_draft_count
                && cfg.applies_to_batch(MTP_BATCH_DRAFTS_MIN_BATCH)
            {
                cfg.validate(batch_d).map_err(|error| error.to_string())?;
            }
        }
        self.drafter
            .set_adaptive_mtp(config)
            .map_err(|error| error.to_string())?;
        Ok(self)
    }

    pub fn with_draft_sampling(mut self, enabled: bool) -> Self {
        self.draft_sampling = enabled;
        self
    }

    pub fn with_mtp_tree(mut self, config: MtpTreeConfig) -> Self {
        self.mtp_tree = config;
        self
    }

    pub fn stats(&self) -> MtpAcceptanceStats {
        self.stats
    }

    pub fn generator(&self) -> &SingleRankGenerator<'ctx> {
        &self.generator
    }

    pub fn generator_mut(&mut self) -> &mut SingleRankGenerator<'ctx> {
        &mut self.generator
    }

    pub fn drafter(&self) -> &BatchedMtpDrafter<'ctx> {
        &self.drafter
    }

    pub fn drafter_mut(&mut self) -> &mut BatchedMtpDrafter<'ctx> {
        &mut self.drafter
    }

    fn solo_slot_position(&self, solo_slot_index: Option<usize>) -> usize {
        let Some(index) = solo_slot_index else {
            return 0;
        };
        let Some(request) = self.enlisted.get(index).copied().flatten() else {
            return 0;
        };
        let pos = self.generator.committed_position(request).unwrap_or(-1);
        if pos < 0 { 0 } else { (pos + 1) as usize }
    }

    fn active_draft_count_for(&self, batch_len: usize, solo: Option<SingleRankMtpSlot>) -> usize {
        if self.live_slots <= 1 && batch_len <= 1 {
            if let Some(c1) = self.c1_draft_count {
                let solo_index = solo.map(|slot| slot.target.slot_index());
                if let Some(deep) = self.c1_deep_drafts
                    && self.solo_slot_position(solo_index) >= self.c1_deep_context
                {
                    return deep;
                }
                if self.c1_adaptive_ema {
                    let ema_bucket = solo_index
                        .and_then(|idx| self.c1_ema[idx])
                        .map(|ema| ema.draft_count(c1))
                        .unwrap_or(c1);
                    return ema_bucket;
                }
                return c1;
            }
        }
        if batch_len >= MTP_BATCH_DRAFTS_MIN_BATCH
            && let Some(batch_d) = self.batch_draft_count
        {
            return batch_d;
        }
        self.draft_count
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

    fn should_draft_tree(&self, slot: SingleRankMtpSlot) -> bool {
        if !self.mtp_tree.enabled {
            return false;
        }
        let slot_idx = slot.target.slot_index();
        match self.mtp_tree.topology {
            MtpTreeTopology::Chain => false,
            MtpTreeTopology::Adaptive => {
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

    fn collapse_pending_trees_for_linear(
        &mut self,
        inputs: &[(SingleRankMtpSlot, i64, Vec<i32>)],
    ) -> Vec<(SingleRankMtpSlot, i64, Vec<i32>)> {
        let multi_active = inputs.len() > 1 || self.live_slots > 1;
        let max_len = if multi_active {
            self.draft_count
        } else {
            usize::MAX
        };
        let mut out = Vec::with_capacity(inputs.len());
        for (slot, current, drafts) in inputs {
            let idx = slot.target.slot_index();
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

    fn pair(
        &mut self,
        target: Request,
        drafter: Result<Request, crate::executor::ExecutorError>,
    ) -> Result<SingleRankMtpSlot, ApiError> {
        match drafter {
            Ok(drafter) => Ok(SingleRankMtpSlot { target, drafter }),
            Err(error) => {
                let _ = self.generator.release(target);
                Err(ApiError::internal(error.to_string()))
            }
        }
    }

    fn enlist(&mut self, slot: SingleRankMtpSlot) -> SingleRankMtpSlot {
        self.live_slots += 1;
        let index = slot.target.slot_index();
        self.enlisted[index] = Some(slot.target);
        self.c1_ema[index] = self.c1_adaptive_ema.then(C1AdaptiveEma::new);
        self.pending_slot_tree[index] = None;
        self.tree_ema[index] = None;
        slot
    }

    fn note_acceptance(&mut self, counts: &[(usize, usize, usize)]) {
        for &(drafted, accepted, emitted) in counts {
            self.stats.rounds += 1;
            self.stats.drafted_tokens += drafted as u64;
            self.stats.accepted_drafts += accepted as u64;
            self.stats.emitted_tokens += emitted as u64;
        }
        if self.stats.rounds.saturating_sub(self.logged_stats.rounds) < MTP_STATS_LOG_INTERVAL {
            return;
        }
        let delta = MtpAcceptanceStats {
            rounds: self.stats.rounds - self.logged_stats.rounds,
            drafted_tokens: self.stats.drafted_tokens - self.logged_stats.drafted_tokens,
            accepted_drafts: self.stats.accepted_drafts - self.logged_stats.accepted_drafts,
            emitted_tokens: self.stats.emitted_tokens - self.logged_stats.emitted_tokens,
        };
        self.logged_stats = self.stats;
        let _ = self.timing.take_interval();
        let _ = self.drafter.take_round_phases();
        let tree_rounds = std::mem::take(&mut self.tree_interval_rounds);
        let tree_branch_hits = std::mem::take(&mut self.tree_interval_branch_hits);
        if tree_rounds > 0 {
            eprintln!(
                "single-GPU MTP acceptance: {:.2} drafted, {:.2} accepted, {:.2} emitted / round ({} rounds; tree_rounds={} branch_hits={})",
                delta.mean_drafted_per_round(),
                delta.mean_accepted_per_round(),
                delta.mean_emitted_per_round(),
                delta.rounds,
                tree_rounds,
                tree_branch_hits,
            );
        } else {
            eprintln!(
                "single-GPU MTP acceptance: {:.2} drafted, {:.2} accepted, {:.2} emitted / round ({} rounds)",
                delta.mean_drafted_per_round(),
                delta.mean_accepted_per_round(),
                delta.mean_emitted_per_round(),
                delta.rounds,
            );
        }
    }
}

fn single_rank_mtp_absorb<'a>(
    input: &BatchPrefillInput<'a, SingleRankMtpSlot>,
) -> (PrefillAbsorb, &'a [i64]) {
    (
        PrefillAbsorb {
            drafter: input.slot.drafter,
            next_first: input.next_first,
            want_drafts: input.want_drafts,
        },
        input.token_ids,
    )
}

impl BatchBackend for SingleRankMtpBackend<'_> {
    type Slot = SingleRankMtpSlot;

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
        let target = self.generator.release(slot.target);
        let drafter = self.drafter.release(slot.drafter);
        let index = slot.target.slot_index();
        if self.enlisted[index] == Some(slot.target) {
            self.enlisted[index] = None;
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
        let absorbs: Vec<_> = inputs.iter().map(single_rank_mtp_absorb).collect();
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
            let slot_idx = slot.target.slot_index();
            let pending_tree = self.pending_slot_tree[slot_idx].take();
            if let Some((tree, ref tree_props)) = pending_tree
                && !tree.is_linear_chain()
                && drafts.len() + 1 == tree.len
            {
                let verify_started = std::time::Instant::now();
                self.timing.round_started(verify_started);
                let (outcome, multi, verify_timing) = self
                    .generator
                    .verify_tree_step_timed(
                        slot.target,
                        *current,
                        drafts,
                        tree,
                        Some(tree_props),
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
                if needs_draft {
                    if let Some(ev) = self.generator.take_streams_compact_event() {
                        self.drafter.wait_stream_event_raw(ev).map_err(internal)?;
                    }
                    let prefetcher = self.generator.ple_prefetcher();
                    let prefetch_ctx_bonus = if let Some(prefetcher) = &prefetcher {
                        let next_ctx = self
                            .generator
                            .ngram_context(slot.target)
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
                    let mut noop_flush = || Ok(());
                    if draft_as_tree {
                        let emitted_i64: Vec<i64> = outcome
                            .emitted_tokens
                            .iter()
                            .map(|&id| i64::from(id))
                            .collect();
                        let (drafted, next_tree, next_props) = self
                            .drafter
                            .draft_tree_round_with_hooks(
                                slot.drafter,
                                &emitted_i64,
                                self.generator.slot_sampler(slot.target),
                                multi,
                                draft_count,
                                &mut on_tree_draft,
                                &mut noop_flush,
                            )
                            .map_err(internal)?;
                        if let Some(props) = next_props {
                            self.pending_slot_tree[slot_idx] = Some((next_tree, props));
                        }
                        next_drafts = drafted;
                    } else {
                        let accepted_linear = Accepted {
                            count: outcome.accepted_drafts,
                            bonus: *outcome.emitted_tokens.last().expect("bonus"),
                            emitted: outcome.emitted_tokens.clone(),
                        };
                        let accepted_branch_drafts = &outcome.committed_tokens[1..];
                        let mut active = self
                            .drafter
                            .draft_next_round_with_hooks(
                                &[DraftNextInput {
                                    request: slot.drafter,
                                    accepted: &accepted_linear,
                                    drafts: accepted_branch_drafts,
                                    verify_multi: multi,
                                }],
                                draft_count,
                                &mut on_tree_draft,
                                &mut noop_flush,
                            )
                            .map_err(internal)?;
                        next_drafts = active.pop().unwrap_or_default();
                    }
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
        let (norm_inputs, verify_forced) =
            normalize_drafts_and_forced(effective_inputs, forced, variable);
        let verify_inputs: Vec<_> = norm_inputs
            .iter()
            .map(|(slot, current, slice)| (slot.target, *current, *slice))
            .collect();
        let verified_drafts = verify_inputs.first().map_or(0, |(_, _, d)| d.len());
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
        let (verified, verify_timing) = self
            .generator
            .verify_step_timed(&verify_inputs, &verify_forced)
            .map_err(internal)?;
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
            let idx = effective_inputs[0].0.target.slot_index();
            let ema = self.c1_ema[idx].get_or_insert_with(C1AdaptiveEma::new);
            ema.observe(verified[0].accepted.count);
        }
        if self.mtp_tree.enabled && self.live_slots <= 1 && effective_inputs.len() == 1 {
            let idx = effective_inputs[0].0.target.slot_index();
            self.observe_tree_ema(idx, verified[0].accepted.count, None);
        }
        let draft_count = self.active_draft_count_for(
            effective_inputs.len(),
            (effective_inputs.len() == 1).then(|| effective_inputs[0].0),
        );
        let mut next_drafts = vec![Vec::new(); effective_inputs.len()];
        if !next_inputs.is_empty() {
            if self.mtp_tree.enabled
                && effective_inputs.len() == 1
                && self.live_slots <= 1
                && !draft_stop.forbid_tree_verify
                && self.should_draft_tree(effective_inputs[0].0)
            {
                let slot = effective_inputs[0].0;
                let slot_idx = slot.target.slot_index();
                let outcome = &verified[0];
                let prefetcher = self.generator.ple_prefetcher();
                let prefetch_ctx_bonus = if let Some(prefetcher) = &prefetcher {
                    let next_ctx = self
                        .generator
                        .ngram_context(slot.target)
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
                let mut noop_flush = || Ok(());
                let multi_prefix = outcome.multi.prefix(emitted_i64.len()).ok_or_else(|| {
                    ApiError::internal("missing verify multi rows for tree draft")
                })?;
                let (drafted, next_tree, next_props) = self
                    .drafter
                    .draft_tree_round_with_hooks(
                        slot.drafter,
                        &emitted_i64,
                        self.generator.slot_sampler(slot.target),
                        multi_prefix,
                        draft_count,
                        &mut on_tree_draft,
                        &mut noop_flush,
                    )
                    .map_err(internal)?;
                if let Some(props) = next_props {
                    self.pending_slot_tree[slot_idx] = Some((next_tree, props));
                }
                next_drafts[0] = drafted;
            } else {
                let prefetcher = self.generator.ple_prefetcher();
                let mut noop_flush = || Ok(());
                let active_drafts = if let Some(prefetcher) = prefetcher {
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
                            .ngram_context(slot.target)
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
                    draft_with_async_prefetch_and_post_launch(
                        &mut self.drafter,
                        &next_inputs,
                        draft_count,
                        &prefetcher,
                        &slot_contexts,
                        &mut noop_flush,
                    )
                    .map_err(internal)?
                } else {
                    self.drafter
                        .draft_next_round(&next_inputs, draft_count)
                        .map_err(internal)?
                };
                for (index, drafts) in active_indices.into_iter().zip(active_drafts) {
                    next_drafts[index] = drafts;
                }
            }
        }
        let round_end = std::time::Instant::now();
        self.timing
            .round_ended(verify_started, draft_started, round_end, &verify_timing);
        let counts: Vec<_> = verified
            .iter()
            .map(|outcome| {
                (
                    verified_drafts,
                    outcome.accepted.count,
                    outcome.accepted.emitted.len(),
                )
            })
            .collect();
        self.note_acceptance(&counts);
        Ok(verified
            .into_iter()
            .zip(next_drafts)
            .map(|(outcome, next_drafts)| MtpRoundOutcome {
                emitted: outcome.accepted.emitted,
                accepted: outcome.accepted.count,
                next_drafts,
                replaced: outcome.replaced,
            })
            .collect())
    }
}

/// Builds exact lossless [`Proposal`] distributions for one DFlash2 draft block
/// from the GPU selector's `draft_tokens`, top-16 `cand_ids`, and normalized `q_rows`.
///
/// Returns an empty `Vec` if any active step's `q_rows` is degenerate or omits the
/// drawn draft token, allowing [`crate::executor::sample::SlotSampler`] to fall back
/// safely to exact `Stream::Plain` target sampling without distribution distortion.
pub fn build_dflash2_proposals(
    anchor_pos: u64,
    draft_tokens: &[u32; DFLASH2_STEPS],
    cand_ids: &[[u32; DFLASH2_SELECTOR_TOP_K]; DFLASH2_STEPS],
    q_rows: &[[f32; DFLASH2_SELECTOR_TOP_K]; DFLASH2_STEPS],
    draft_steps: usize,
) -> Vec<Proposal> {
    let steps = draft_steps.min(DFLASH2_STEPS);
    let mut proposals = Vec::with_capacity(steps);
    for s in 0..steps {
        let token = draft_tokens[s] as i32;
        let mut q: Vec<(i32, f64)> = Vec::with_capacity(DFLASH2_SELECTOR_TOP_K);
        let mut sum = 0.0f64;
        for k in 0..DFLASH2_SELECTOR_TOP_K {
            let p = f64::from(q_rows[s][k]);
            if !(p > 0.0 && p.is_finite()) {
                continue;
            }
            let id = cand_ids[s][k] as i32;
            if let Some((_, existing)) = q.iter_mut().find(|(cid, _)| *cid == id) {
                *existing += p;
            } else {
                q.push((id, p));
            }
            sum += p;
        }
        if !(sum > 0.0 && sum.is_finite()) {
            return Vec::new();
        }
        for (_, p) in &mut q {
            *p /= sum;
        }
        if !q.iter().any(|&(id, p)| id == token && p > 0.0) {
            return Vec::new();
        }
        proposals.push(Proposal {
            position: anchor_pos + 1 + s as u64,
            token,
            q,
        });
    }
    proposals
}

/// Single-GPU `BatchBackend` pairing a full-model [`SingleRankGenerator`] with a
/// co-resident GPU-0 [`Qwen4DFlash2Drafter`]: supports prefix caching, continuous
/// batching, greedy + exact lossless sampled verification via `SlotSampler`,
/// streaming, and cancellation with zero PCIe tap transfers.
pub struct SingleRankDFlash2Backend<'ctx> {
    generator: SingleRankGenerator<'ctx>,
    drafter: Qwen4DFlash2Drafter<'ctx>,
    draft_steps: usize,
    pending_proposals: [Vec<Proposal>; MAX_REQUESTS],
    stats: MtpAcceptanceStats,
    logged_stats: MtpAcceptanceStats,
    timing_rounds: u64,
    timing_verify_s: f64,
    timing_accept_s: f64,
    timing_commit_s: f64,
    timing_project_s: f64,
    timing_draft_s: f64,
}

impl<'ctx> SingleRankDFlash2Backend<'ctx> {
    pub fn new(
        generator: SingleRankGenerator<'ctx>,
        drafter: Qwen4DFlash2Drafter<'ctx>,
        draft_steps: usize,
    ) -> Result<Self, String> {
        if !generator.dflash2_taps_enabled() {
            return Err("SingleRankDFlash2Backend requires DFlash2 target taps enabled".to_owned());
        }
        let max_supported = generator
            .max_decode_tokens()
            .saturating_sub(1)
            .min(DFLASH2_STEPS);
        if draft_steps == 0 || draft_steps > max_supported {
            return Err(format!(
                "SingleRankDFlash2Backend draft_steps must be in 1..={max_supported}, got {draft_steps}"
            ));
        }
        if drafter.slot_count() < generator.slot_count() {
            return Err(format!(
                "DFlash2 drafter slots {} < target slots {}",
                drafter.slot_count(),
                generator.slot_count()
            ));
        }
        Ok(Self {
            generator,
            drafter,
            draft_steps,
            pending_proposals: std::array::from_fn(|_| Vec::new()),
            stats: MtpAcceptanceStats::default(),
            logged_stats: MtpAcceptanceStats::default(),
            timing_rounds: 0,
            timing_verify_s: 0.0,
            timing_accept_s: 0.0,
            timing_commit_s: 0.0,
            timing_project_s: 0.0,
            timing_draft_s: 0.0,
        })
    }

    pub fn stats(&self) -> MtpAcceptanceStats {
        self.stats
    }

    pub fn generator(&self) -> &SingleRankGenerator<'ctx> {
        &self.generator
    }

    pub fn generator_mut(&mut self) -> &mut SingleRankGenerator<'ctx> {
        &mut self.generator
    }

    pub fn drafter(&self) -> &Qwen4DFlash2Drafter<'ctx> {
        &self.drafter
    }

    pub fn drafter_mut(&mut self) -> &mut Qwen4DFlash2Drafter<'ctx> {
        &mut self.drafter
    }

    fn sync_qsa_slot_state(
        &mut self,
        slots: &[u32],
        src_rows: &[usize],
    ) -> Result<(), ApiError> {
        if !self.drafter.has_qsa_sidecar() || slots.is_empty() {
            return Ok(());
        }
        let internal = |e: crate::executor::ExecutorError| ApiError::internal(e.to_string());
        let (sel_buf, row_cap) = self
            .generator
            .dflash2_qsa_sel_buffer()
            .ok_or_else(|| ApiError::internal("missing DFlash2 QSA selection tap buffer"))?;
        let hid_buf = self
            .generator
            .dflash2_final_hidden_buffer()
            .ok_or_else(|| ApiError::internal("missing DFlash2 final hidden tap buffer"))?;
        self.drafter
            .update_qsa_slot_state_async(sel_buf, hid_buf, row_cap, slots, src_rows)
            .map_err(internal)
    }

    fn draft_for_slots(
        &mut self,
        slots: &[Request],
        anchors: &[u32],
        anchor_positions: &[u32],
    ) -> Result<Vec<Vec<i32>>, ApiError> {
        let batch = slots.len();
        if batch == 0 {
            return Ok(Vec::new());
        }
        let mut slot_indices = Vec::with_capacity(batch);
        let mut greedy_mask = Vec::with_capacity(batch);
        let mut temperatures = Vec::with_capacity(batch);
        let mut uniforms = Vec::with_capacity(batch);
        for b in 0..batch {
            slot_indices.push(slots[b].slot_index() as u32);
            if let Some(sampling) = self.generator.slot_sampling(slots[b]) {
                greedy_mask.push(false);
                temperatures.push(sampling.temperature);
                let mut u_row = [0.0f64; DFLASH2_STEPS];
                for (s, cell) in u_row.iter_mut().enumerate() {
                    *cell = crate::executor::sample::uniform(
                        sampling.seed,
                        u64::from(anchor_positions[b]) + 1 + s as u64,
                        crate::executor::sample::Stream::Draft,
                    );
                }
                uniforms.push(u_row);
            } else {
                greedy_mask.push(true);
                temperatures.push(0.0);
                uniforms.push([0.0; DFLASH2_STEPS]);
            }
        }

        let out = self
            .drafter
            .draft_block_for_serving(
                &slot_indices,
                anchors,
                anchor_positions,
                &greedy_mask,
                &temperatures,
                &uniforms,
            )
            .map_err(|e| ApiError::internal(e.to_string()))?;

        let mut drafts_out = Vec::with_capacity(batch);
        for b in 0..batch {
            let slot_idx = slots[b].slot_index();
            let drafts: Vec<i32> = out.draft_tokens[b][..self.draft_steps]
                .iter()
                .map(|&id| id as i32)
                .collect();
            if !greedy_mask[b] {
                self.pending_proposals[slot_idx] = build_dflash2_proposals(
                    u64::from(anchor_positions[b]),
                    &out.draft_tokens[b],
                    &out.cand_ids[b],
                    &out.q_rows[b],
                    self.draft_steps,
                );
            } else {
                self.pending_proposals[slot_idx].clear();
            }
            drafts_out.push(drafts);
        }
        Ok(drafts_out)
    }

    fn note_acceptance(&mut self, counts: &[(usize, usize, usize)]) {
        for &(drafted, accepted, emitted) in counts {
            self.stats.rounds += 1;
            self.stats.drafted_tokens += drafted as u64;
            self.stats.accepted_drafts += accepted as u64;
            self.stats.emitted_tokens += emitted as u64;
        }
        if self.stats.rounds.saturating_sub(self.logged_stats.rounds) < MTP_STATS_LOG_INTERVAL {
            return;
        }
        let delta = MtpAcceptanceStats {
            rounds: self.stats.rounds - self.logged_stats.rounds,
            drafted_tokens: self.stats.drafted_tokens - self.logged_stats.drafted_tokens,
            accepted_drafts: self.stats.accepted_drafts - self.logged_stats.accepted_drafts,
            emitted_tokens: self.stats.emitted_tokens - self.logged_stats.emitted_tokens,
        };
        self.logged_stats = self.stats;
        let denom = self.timing_rounds.max(1) as f64;
        let v_ms = (self.timing_verify_s / denom) * 1e3;
        let a_ms = (self.timing_accept_s / denom) * 1e3;
        let c_ms = (self.timing_commit_s / denom) * 1e3;
        let p_ms = (self.timing_project_s / denom) * 1e3;
        let d_ms = (self.timing_draft_s / denom) * 1e3;
        let (cache_hits, cache_misses) = self.generator.executor().moe_expert_cache_stats();
        let cache_total = cache_hits + cache_misses;
        let cache_suffix = if cache_total > 0 {
            format!(
                " | moe_cache={cache_hits}/{cache_total} ({:.1}%)",
                (cache_hits as f64 * 100.0) / cache_total as f64
            )
        } else {
            String::new()
        };
        eprintln!(
            "single-GPU DFlash2 acceptance: {:.2} drafted, {:.2} accepted, {:.2} emitted / round ({} rounds) | ms/round: verify={v_ms:.2} accept={a_ms:.2} commit={c_ms:.2} project={p_ms:.2} draft={d_ms:.2} total={:.2} | graphs={} eager={}{cache_suffix}",
            delta.mean_drafted_per_round(),
            delta.mean_accepted_per_round(),
            delta.mean_emitted_per_round(),
            delta.rounds,
            v_ms + a_ms + c_ms + p_ms + d_ms,
            self.drafter.graph_replays(),
            self.drafter.eager_drafts(),
        );
        self.timing_rounds = 0;
        self.timing_verify_s = 0.0;
        self.timing_accept_s = 0.0;
        self.timing_commit_s = 0.0;
        self.timing_project_s = 0.0;
        self.timing_draft_s = 0.0;
    }
}

impl BatchBackend for SingleRankDFlash2Backend<'_> {
    type Slot = Request;

    fn slots(&self) -> usize {
        self.generator.slot_count().min(self.drafter.slot_count())
    }

    fn admit(&mut self) -> Result<Self::Slot, ApiError> {
        let slot = self
            .generator
            .admit()
            .map_err(|e| ApiError::internal(e.to_string()))?;
        let idx = slot.slot_index();
        self.pending_proposals[idx].clear();
        if let Err(err) = self.drafter.release_slot(idx) {
            let _ = self.generator.release(slot);
            return Err(ApiError::internal(err.to_string()));
        }
        Ok(slot)
    }

    fn fork(&mut self, source: Self::Slot) -> Result<Self::Slot, ApiError> {
        self.retain(source)
    }

    fn retain(&mut self, source: Self::Slot) -> Result<Self::Slot, ApiError> {
        let internal = |e: crate::executor::ExecutorError| ApiError::internal(e.to_string());
        let src_idx = source.slot_index();
        let prefix_len = self.drafter.slot_ctx_len(src_idx).map_err(internal)?;
        let dst = self.generator.fork(source).map_err(internal)?;
        let dst_idx = dst.slot_index();
        self.pending_proposals[dst_idx].clear();
        if let Err(err) = self.drafter.fork_slot(src_idx, dst_idx, prefix_len) {
            let _ = self.generator.release(dst);
            return Err(internal(err));
        }
        Ok(dst)
    }

    fn set_sampling(
        &mut self,
        slot: Self::Slot,
        sampling: Sampling,
        reply_start: usize,
    ) -> Result<(), ApiError> {
        self.pending_proposals[slot.slot_index()].clear();
        self.generator
            .set_sampling(slot, sampling, reply_start)
            .map_err(|e| ApiError::internal(e.to_string()))
    }

    fn prefill_chunk(&mut self, slot: Self::Slot, token_ids: &[i64]) -> Result<i32, ApiError> {
        let (next_token, _) = self.prefill_chunk_mtp(slot, token_ids, None, false)?;
        Ok(next_token)
    }

    fn decode_step(
        &mut self,
        inputs: &[(Self::Slot, i64)],
        forced: &[ForcedRows],
    ) -> Result<Vec<(i32, Option<i32>)>, ApiError> {
        let internal = |e: crate::executor::ExecutorError| ApiError::internal(e.to_string());
        let mut start_positions = Vec::with_capacity(inputs.len());
        for &(slot, _) in inputs {
            let pos = self.generator.committed_position(slot).map_err(internal)?;
            start_positions.push((pos + 1).max(0) as u32);
        }
        let next = self.generator.decode_step(inputs).map_err(internal)?;
        let taps_buf = self
            .generator
            .dflash2_taps_buffer()
            .ok_or_else(|| ApiError::internal("missing DFlash2 target taps buffer"))?;
        let proj_slots: Vec<u32> = inputs
            .iter()
            .map(|(slot, _)| slot.slot_index() as u32)
            .collect();
        self.drafter
            .project_contiguous_rows(taps_buf, 0, &proj_slots, &start_positions)
            .map_err(internal)?;
        if self.drafter.has_qsa_sidecar() {
            let src_rows: Vec<usize> = (0..inputs.len()).collect();
            self.sync_qsa_slot_state(&proj_slots, &src_rows)?;
            self.drafter.sync_stream().map_err(internal)?;
        }
        settle_decoded(next, forced)
    }

    fn release(&mut self, slot: Self::Slot) -> Result<(), ApiError> {
        let idx = slot.slot_index();
        self.pending_proposals[idx].clear();
        let target = self.generator.release(slot);
        let drafter = self.drafter.release_slot(idx);
        target
            .and(drafter)
            .map_err(|e| ApiError::internal(e.to_string()))
    }

    fn draft_count(&self) -> usize {
        self.draft_steps
    }

    fn prefill_chunk_mtp(
        &mut self,
        slot: Self::Slot,
        token_ids: &[i64],
        next_first: Option<i64>,
        want_drafts: bool,
    ) -> Result<(i32, Vec<i32>), ApiError> {
        self.prefill_chunk_mtp_with_tail(slot, token_ids, next_first, want_drafts, 0)
    }

    fn prefill_chunk_mtp_with_tail(
        &mut self,
        slot: Self::Slot,
        token_ids: &[i64],
        next_first: Option<i64>,
        want_drafts: bool,
        remaining_before_read: usize,
    ) -> Result<(i32, Vec<i32>), ApiError> {
        let internal = |e: crate::executor::ExecutorError| ApiError::internal(e.to_string());
        let start_pos = (self.generator.committed_position(slot).map_err(internal)? + 1).max(0)
            as u32;
        let n = token_ids.len();
        let slot_idx = slot.slot_index() as u32;
        // DFlash2's SWA ring buffer holds only the most recent 2048 tokens; any rows that will
        // be overwritten before the next retention/fork/decode read need neither tap capture nor
        // ring KV projection (100% bit-exact).
        let ring_window = crate::qwen_dflash2::DFLASH2_SLIDING_WINDOW;
        let keep = if want_drafts {
            n.min(ring_window)
        } else {
            ring_window.saturating_sub(remaining_before_read).min(n)
        };
        let skip_taps = keep == 0;
        self.generator
            .set_skip_prefill_lm_head(next_first.is_some());
        self.generator.set_skip_dflash2_taps(skip_taps);
        let prefill_res = self.generator.prefill_chunk(slot, token_ids);
        self.generator.set_skip_dflash2_taps(false);
        let next_token = prefill_res.map_err(internal)?;

        if keep == 0 {
            self.drafter
                .advance_slot_ctx_len(slot_idx as usize, start_pos as usize + n)
                .map_err(internal)?;
        } else {
            let first_row = n - keep;
            let proj_slots = vec![slot_idx; keep];
            let proj_positions: Vec<u32> = (first_row..n)
                .map(|r| start_pos + r as u32)
                .collect();
            let taps_buf = self
                .generator
                .dflash2_taps_buffer()
                .ok_or_else(|| ApiError::internal("missing DFlash2 target taps buffer"))?;
            self.drafter
                .project_contiguous_rows(taps_buf, first_row, &proj_slots, &proj_positions)
                .map_err(internal)?;
        }

        let drafts = if want_drafts {
            self.sync_qsa_slot_state(&[slot_idx], &[0])?;
            let anchor_pos = start_pos + n as u32;
            let mut drafted = match self.draft_for_slots(
                &[slot],
                &[next_token as u32],
                &[anchor_pos],
            ) {
                Ok(d) => d,
                Err(e) => {
                    if self.drafter.has_qsa_sidecar() {
                        let _ = self.drafter.sync_stream();
                    }
                    return Err(e);
                }
            };
            drafted.pop().unwrap_or_default()
        } else {
            if next_first.is_none() && self.drafter.has_qsa_sidecar() {
                self.sync_qsa_slot_state(&[slot_idx], &[0])?;
                self.drafter.sync_stream().map_err(internal)?;
            }
            self.pending_proposals[slot.slot_index()].clear();
            Vec::new()
        };
        Ok((next_token, drafts))
    }

    fn prefill_chunks(
        &mut self,
        inputs: &[BatchPrefillInput<'_, Self::Slot>],
    ) -> Result<Vec<BatchPrefillOutcome>, ApiError> {
        if inputs.is_empty() {
            return Ok(Vec::new());
        }
        let internal = |e: crate::executor::ExecutorError| ApiError::internal(e.to_string());
        let mut start_positions = Vec::with_capacity(inputs.len());
        let mut total_rows = 0usize;
        for input in inputs {
            let pos = self
                .generator
                .committed_position(input.slot)
                .map_err(internal)?;
            start_positions.push((pos + 1).max(0) as u32);
            total_rows += input.token_ids.len();
        }
        self.generator
            .set_skip_prefill_lm_head(inputs.iter().all(|i| i.next_first.is_some()));
        let target_chunks: Vec<_> = inputs
            .iter()
            .map(|input| (input.slot, input.token_ids))
            .collect();
        let next_tokens = self
            .generator
            .prefill_chunks(&target_chunks)
            .map_err(internal)?;

        // Project every committed prefill tap row across the batch in one GPU-0 call.
        let mut proj_slots = Vec::with_capacity(total_rows);
        let mut proj_positions = Vec::with_capacity(total_rows);
        for (input, &start_pos) in inputs.iter().zip(&start_positions) {
            let slot_idx = input.slot.slot_index() as u32;
            for r in 0..input.token_ids.len() {
                proj_slots.push(slot_idx);
                proj_positions.push(start_pos + r as u32);
            }
        }
        let taps_buf = self
            .generator
            .dflash2_taps_buffer()
            .ok_or_else(|| ApiError::internal("missing DFlash2 target taps buffer"))?;
        self.drafter
            .project_contiguous_rows(taps_buf, 0, &proj_slots, &proj_positions)
            .map_err(internal)?;

        // Sync QSA-Sparse slot state for every request whose final chunk ran FinalHC
        // (even when want_drafts is false, so retained/forked or later-drafted slots are fresh).
        let mut qsa_sync_slots = Vec::new();
        let mut qsa_sync_rows = Vec::new();
        let mut draft_req_indices = Vec::new();
        let mut draft_slots = Vec::new();
        let mut draft_anchors = Vec::new();
        let mut draft_anchor_positions = Vec::new();
        for (idx, ((input, &next_tok), &start_pos)) in inputs
            .iter()
            .zip(&next_tokens)
            .zip(&start_positions)
            .enumerate()
        {
            if input.next_first.is_none() {
                qsa_sync_slots.push(input.slot.slot_index() as u32);
                qsa_sync_rows.push(idx);
            }
            if input.want_drafts {
                draft_req_indices.push(idx);
                draft_slots.push(input.slot);
                draft_anchors.push(next_tok as u32);
                draft_anchor_positions.push(start_pos + input.token_ids.len() as u32);
            } else {
                self.pending_proposals[input.slot.slot_index()].clear();
            }
        }
        let mut all_drafts = vec![Vec::new(); inputs.len()];
        if !qsa_sync_slots.is_empty() && self.drafter.has_qsa_sidecar() {
            self.sync_qsa_slot_state(&qsa_sync_slots, &qsa_sync_rows)?;
        }
        if !draft_slots.is_empty() {
            let drafted = match self.draft_for_slots(
                &draft_slots,
                &draft_anchors,
                &draft_anchor_positions,
            ) {
                Ok(d) => d,
                Err(e) => {
                    if self.drafter.has_qsa_sidecar() {
                        let _ = self.drafter.sync_stream();
                    }
                    return Err(e);
                }
            };
            for (req_idx, drafts) in draft_req_indices.into_iter().zip(drafted) {
                all_drafts[req_idx] = drafts;
            }
        } else if !qsa_sync_slots.is_empty() && self.drafter.has_qsa_sidecar() {
            self.drafter.sync_stream().map_err(internal)?;
        }

        Ok(next_tokens
            .into_iter()
            .zip(all_drafts)
            .map(|(next_token, drafts)| BatchPrefillOutcome { next_token, drafts })
            .collect())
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
        let verify_inputs: Vec<_> = inputs
            .iter()
            .map(|(slot, current, drafts)| (*slot, *current, drafts.as_slice()))
            .collect();
        for (slot, _, _) in inputs {
            let proposals = std::mem::take(&mut self.pending_proposals[slot.slot_index()]);
            self.generator
                .set_draft_proposals(*slot, proposals)
                .map_err(internal)?;
        }
        let verify_started = std::time::Instant::now();
        let (verified, verify_timing): (Vec<DFlash2VerifyOutcome>, _) = self
            .generator
            .verify_step_dflash2_timed(&verify_inputs, forced)
            .map_err(internal)?;
        let verify_wall_s = verify_started.elapsed().as_secs_f64();

        // Determine active slots upfront so project + draft run back-to-back on the
        // drafter stream without a pipeline-stalling mid-round synchronize.
        let mut active_indices = Vec::with_capacity(inputs.len());
        let mut active_slots = Vec::with_capacity(inputs.len());
        let mut active_anchors = Vec::with_capacity(inputs.len());
        let mut active_anchor_positions = Vec::with_capacity(inputs.len());
        for (idx, ((slot, _, _), outcome)) in inputs.iter().zip(&verified).enumerate() {
            if !draft_stop.finishes(idx, &outcome.accepted.emitted) {
                active_indices.push(idx);
                active_slots.push(*slot);
                active_anchors.push(outcome.accepted.bonus as u32);
                active_anchor_positions
                    .push((outcome.committed_start_pos + outcome.accepted.count + 1) as u32);
            } else {
                self.pending_proposals[slot.slot_index()].clear();
            }
        }

        // Project every committed tap row (`0..=accepted.count` per request) into
        // DFlash2's ring KV cache on GPU 0 (zero PCIe).
        let proj_started = std::time::Instant::now();
        let mut row_ranges = Vec::with_capacity(verified.len());
        let mut proj_slots = Vec::new();
        let mut proj_positions = Vec::new();
        for ((slot, _, _), outcome) in inputs.iter().zip(&verified) {
            let committed_rows = outcome.accepted.count + 1;
            row_ranges.push((outcome.first_tap_row, committed_rows));
            let slot_idx = slot.slot_index() as u32;
            for r in 0..committed_rows {
                proj_slots.push(slot_idx);
                proj_positions.push((outcome.committed_start_pos + r) as u32);
            }
        }
        let taps_buf = self
            .generator
            .dflash2_taps_buffer()
            .ok_or_else(|| ApiError::internal("missing DFlash2 target taps buffer"))?;
        if active_slots.is_empty() {
            self.drafter
                .project_committed_rows(taps_buf, &row_ranges, &proj_slots, &proj_positions)
                .map_err(internal)?;
            if self.drafter.has_qsa_sidecar() {
                let qsa_slots: Vec<u32> =
                    inputs.iter().map(|(slot, _, _)| slot.slot_index() as u32).collect();
                let qsa_rows: Vec<usize> = verified
                    .iter()
                    .map(|o| o.first_tap_row + o.accepted.count)
                    .collect();
                self.sync_qsa_slot_state(&qsa_slots, &qsa_rows)?;
                self.drafter.sync_stream().map_err(internal)?;
            }
        } else {
            self.drafter
                .project_committed_rows_async(taps_buf, &row_ranges, &proj_slots, &proj_positions)
                .map_err(internal)?;
            if self.drafter.has_qsa_sidecar() {
                let qsa_slots: Vec<u32> =
                    inputs.iter().map(|(slot, _, _)| slot.slot_index() as u32).collect();
                let qsa_rows: Vec<usize> = verified
                    .iter()
                    .map(|o| o.first_tap_row + o.accepted.count)
                    .collect();
                self.sync_qsa_slot_state(&qsa_slots, &qsa_rows)?;
            }
        }
        let project_s = proj_started.elapsed().as_secs_f64();

        // Batched GPU-0 draft for all requests that did not finish on this round.
        // Overlap async host PLE/embed prefetch of the committed bonus anchor behind GPU drafting.
        let ple_prefetcher = self.generator.ple_prefetcher();
        if let Some(prefetcher) = &ple_prefetcher
            && !active_slots.is_empty()
        {
            let mut bonus_items = Vec::with_capacity(active_slots.len());
            for (&slot, &anchor) in active_slots.iter().zip(&active_anchors) {
                if let Ok(next_ctx) = self.generator.ngram_context(slot) {
                    bonus_items.push(PrefetchRequest {
                        context: next_ctx.to_vec(),
                        tokens: vec![i64::from(anchor)],
                    });
                }
            }
            if !bonus_items.is_empty() {
                prefetcher.prefetch_async(bonus_items);
            }
        }
        let draft_started = std::time::Instant::now();
        let mut next_drafts = vec![Vec::new(); inputs.len()];
        if !active_slots.is_empty() {
            let drafted = match self.draft_for_slots(
                &active_slots,
                &active_anchors,
                &active_anchor_positions,
            ) {
                Ok(d) => d,
                Err(err) => {
                    let _ = self.drafter.sync_stream();
                    return Err(err);
                }
            };
            if let Some(prefetcher) = &ple_prefetcher {
                let mut draft_items = Vec::with_capacity(active_slots.len());
                for ((&slot, &anchor), drafts) in
                    active_slots.iter().zip(&active_anchors).zip(&drafted)
                {
                    if let Ok(next_ctx) = self.generator.ngram_context(slot) {
                        let mut toks = Vec::with_capacity(1 + drafts.len());
                        toks.push(i64::from(anchor));
                        toks.extend(drafts.iter().map(|&d| i64::from(d)));
                        draft_items.push(PrefetchRequest {
                            context: next_ctx.to_vec(),
                            tokens: toks,
                        });
                    }
                }
                if !draft_items.is_empty() {
                    prefetcher.prefetch_async(draft_items);
                }
            }
            for (req_idx, drafts) in active_indices.into_iter().zip(drafted) {
                next_drafts[req_idx] = drafts;
            }
        }
        let draft_s = draft_started.elapsed().as_secs_f64();
        self.timing_rounds += 1;
        if !verify_timing.rank1.kernels.is_empty()
            && (self.timing_rounds == 8 || self.timing_rounds.is_multiple_of(64))
        {
            let step = &verify_timing.rank1;
            let mut by_name: std::collections::HashMap<String, (usize, f64)> =
                std::collections::HashMap::new();
            let mut by_family: std::collections::HashMap<String, (usize, f64)> =
                std::collections::HashMap::new();
            let mut sum_k = 0.0f64;
            for k in &step.kernels {
                let e = by_name.entry(k.name.clone()).or_insert((0, 0.0));
                e.0 += 1;
                e.1 += k.gpu_seconds;
                let fam = format!("{:?}", k.family);
                let f = by_family.entry(fam).or_insert((0, 0.0));
                f.0 += 1;
                f.1 += k.gpu_seconds;
                sum_k += k.gpu_seconds;
            }
            let mut fams: Vec<_> = by_family.into_iter().collect();
            fams.sort_by(|a, b| b.1 .1.total_cmp(&a.1 .1));
            let mut names: Vec<_> = by_name.into_iter().collect();
            names.sort_by(|a, b| b.1 .1.total_cmp(&a.1 .1));
            eprintln!(
                "=== DFlash2 verify kernel-timing (round={}, batch={}, stage_ms={:.3}, enqueue_ms={:.3}, gpu_ms={:.3}, sum_k_ms={:.3}, wait_ms={:.3}) ===",
                self.timing_rounds,
                inputs.len(),
                step.stage_inputs_seconds * 1e3,
                step.host_enqueue_seconds * 1e3,
                step.gpu_seconds * 1e3,
                sum_k * 1e3,
                step.wait_seconds * 1e3,
            );
            for (fam, (cnt, sec)) in fams {
                eprintln!(
                    "  FAMILY {:20} calls={:4} gpu_ms={:6.3} ({:5.1}%)",
                    fam,
                    cnt,
                    sec * 1e3,
                    if sum_k > 0.0 { 100.0 * sec / sum_k } else { 0.0 }
                );
            }
            for (name, (cnt, sec)) in names.into_iter().take(25) {
                eprintln!(
                    "  KERNEL {:44} calls={:4} gpu_ms={:6.3} ({:5.1}%)",
                    name,
                    cnt,
                    sec * 1e3,
                    if sum_k > 0.0 { 100.0 * sec / sum_k } else { 0.0 }
                );
            }
        }
        self.timing_verify_s += (verify_wall_s
            - verify_timing.accept_seconds
            - verify_timing.commit_rank1_seconds)
            .max(0.0);
        self.timing_accept_s += verify_timing.accept_seconds;
        self.timing_commit_s += verify_timing.commit_rank1_seconds;
        self.timing_project_s += project_s;
        self.timing_draft_s += draft_s;

        let acceptance_counts: Vec<_> = inputs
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
        self.note_acceptance(&acceptance_counts);

        Ok(verified
            .into_iter()
            .zip(next_drafts)
            .map(|(outcome, next_drafts)| MtpRoundOutcome {
                emitted: outcome.accepted.emitted,
                accepted: outcome.accepted.count,
                next_drafts,
                replaced: outcome.replaced,
            })
            .collect())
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
    /// Waiting for an explicit reasoning opener before counting budget tokens.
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

/// Maximum reasoning-exit token IDs tracked inline by [`ThinkingBudget`].
pub const MAX_THINK_EXIT_IDS: usize = 8;

/// A reply-token cap with a forced close token and optional explicit opener.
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
    resident_slots: Option<usize>,
    last_prefill: Option<u64>,
    last_decode: Option<u64>,
    prefill_chunk: usize,
    max_context: usize,
    eos_ids: Vec<i64>,
    requests: Vec<SchedRequest<B::Slot>>,
    prefill_turn: bool,
    resident_fill_steps: usize,
    batched_prefill: bool,
    /// `--overlap-mixed-turns` (Unit P8), default off.
    overlap_mixed_turns: bool,
    /// Events produced by a pipeline drain inside `cancel` (which
    /// has no event channel); flushed at the next `step`, ahead of
    /// that step's own events, so per-request order is preserved.
    queued_events: Vec<BatchEvent>,
    /// Request IDs of the plain-decode group currently staged in-flight on
    /// GPU 0 (`backend.decode_pipeline_pending()`). Empty when nothing is staged.
    staged_decode_ids: Vec<u64>,
    /// Alternates which half of the active decoding window opens the plain
    /// decode pipeline after a drain so repeated fill/drain cycles stay fair.
    next_decode_fill_parity: bool,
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
            resident_slots: None,
            last_prefill: None,
            last_decode: None,
            prefill_chunk,
            max_context,
            eos_ids,
            requests: Vec::new(),
            prefill_turn: true,
            resident_fill_steps: 0,
            batched_prefill: false,
            overlap_mixed_turns: false,
            queued_events: Vec::new(),
            staged_decode_ids: Vec::new(),
            next_decode_fill_parity: false,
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

    /// Interleave prefill chunks across the resident slots. At most `max_batch` of
    /// those slots advance in each decode step, even when more KV banks are live.
    pub(super) fn with_resident_slots(mut self, slots: usize) -> Self {
        self.resident_slots = Some(slots);
        self.batched_prefill = true;
        self
    }

    fn rotate_after(&mut self, id: Option<u64>) {
        if self.requests.len() > self.max_batch
            && let Some(index) = self.requests.iter().position(|r| Some(r.id) == id)
        {
            self.requests.rotate_left(index + 1);
        }
    }

    fn decoding_window(&self) -> impl Iterator<Item = &SchedRequest<B::Slot>> {
        self.requests
            .iter()
            .filter(|r| r.is_decoding())
            .take(self.max_batch)
    }

    fn rotate_decode_window(&mut self) {
        if self.resident_slots.is_none() || self.requests.len() <= self.max_batch {
            return;
        }
        self.rotate_after(self.last_decode);
        let last = self.decoding_window().last().map(|r| r.id);
        self.last_decode = last;
    }

    fn complete_short_resident_burst(&self) -> bool {
        self.resident_slots.is_some_and(|slots| {
            self.requests.len() == slots
                && self.groups.is_empty()
                && self.resident_fill_steps < slots.div_ceil(self.max_batch)
                && self.requests.iter().all(|request| match &request.phase {
                    SchedPhase::Prefilling { prefilled, .. } => {
                        self.prefill_limit(request) == request.prompt.len()
                            && request.prompt.len() - prefilled <= self.prefill_chunk
                    }
                    SchedPhase::Decoding(state) => state.generated == 1,
                    SchedPhase::Held(_) => false,
                })
        })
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
        self.backend.finish_request(request.slot)?;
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
        // A fork cannot run behind a staged prefill or decode step.
        self.backend.prefill_drain()?;
        if self.backend.decode_pipeline_pending() || !self.staged_decode_ids.is_empty() {
            let mut events = std::mem::take(&mut self.queued_events);
            let drained = self.drain_decode_pipeline(None, &mut events);
            self.queued_events = events;
            drained?;
        }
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

    fn fine_leaf_end(&self, prompt: &[i64], grid: usize) -> usize {
        let raw_end = prompt.len().saturating_sub(1);
        let effective_end = if self.prefix_cache.fine_cut && raw_end >= grid {
            // Stop before a trailing chat-template turn closer (`<|im_end|>`) so follow-up
            // continuations that append to the user message hit the retained prefix immediately.
            let tail_start = prompt.len().saturating_sub(16);
            prompt[tail_start..]
                .iter()
                .position(|tok| self.eos_ids.contains(tok))
                .map_or(raw_end, |rel| (tail_start + rel).saturating_sub(1))
        } else {
            raw_end
        };
        effective_end / grid * grid
    }

    /// An ungrouped request's slot, cached row count and cut for a new copy.
    fn admit_cached(
        &mut self,
        prompt: &[i64],
    ) -> Result<(B::Slot, usize, Option<usize>), ApiError> {
        if self.prefix_cache.limit == 0 {
            let (slot, cached) = self.backend.admit_prompt(prompt)?;
            return Ok((slot, cached, None));
        }
        let grid = self.prefix_cache.cut_grid(self.prefill_chunk);
        let at = self.fine_leaf_end(prompt, grid);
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
            let in_group = self.in_group(self.requests[index].id);
            let leaf_end = self.fine_leaf_end(&self.requests[index].prompt, grid);
            let request = &mut self.requests[index];
            let SchedPhase::Prefilling {
                prefilled,
                retain_at: Some(at),
            } = request.phase
            else {
                continue;
            };
            if prefilled == at {
                // When the prefix cache can hold >= 2 entries and this cut saved an interior
                // sibling prefix (`at < leaf_end`), schedule a second retention at `leaf_end`
                // so a follow-up request on this longer prompt gets a full leaf hit too.
                let next_retain_at = (self.prefix_cache.limit >= 2
                    && !in_group
                    && at < leaf_end)
                    .then_some(leaf_end);
                request.phase = SchedPhase::Prefilling {
                    prefilled,
                    retain_at: next_retain_at,
                };
                let (source, tokens) =
                    (request.slot, request.prompt[..=at].to_vec());
                let kind = if in_group {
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
                    self.backend.attach_request(
                        slot,
                        member.id,
                        &member.prompt_ids,
                        member.sampling,
                    );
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
        let step_limit = if self.resident_slots.is_some() {
            // Each resident slot has its own staging bank; work is submitted per slot.
            self.rotate_after(self.last_prefill);
            self.max_batch.saturating_mul(self.prefill_chunk)
        } else {
            self.prefill_chunk.max(MAX_STEP_TOKENS)
        };
        let mut rows = 0usize;
        let mut plans = Vec::new();
        let mut boundary = false;
        let mut single_next_hint: Option<(B::Slot, &[i64])> = None;
        for request in self
            .requests
            .iter()
            .filter(|request| request.is_prefilling())
            .take(self.max_batch)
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
        self.last_prefill = plans.last().map(|plan| plan.0);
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
        for request in self.decoding_window() {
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

    fn collect_decode_inputs(&self, ids: &[u64]) -> Vec<BatchDecodeInput<B::Slot>> {
        let with_forced = self.header.is_some() || self.budget.is_some();
        ids.iter()
            .map(|&id| {
                let request = self
                    .requests
                    .iter()
                    .find(|request| request.id == id)
                    .expect("decoding ids collected from requests");
                let decoding = request.decoding().expect("decode ids are decoding");
                let forced = if with_forced {
                    forced_rows(self.header.as_ref(), self.budget, decoding, &[])
                        .into_iter()
                        .find_map(|(row, tok)| (row == 0).then_some(tok))
                } else {
                    None
                };
                BatchDecodeInput {
                    slot: request.slot,
                    token: i64::from(decoding.last_token),
                    forced,
                }
            })
            .collect()
    }

    fn apply_decode_outcomes(
        &mut self,
        ids: &[u64],
        outcomes: Vec<BatchDecodeOutcome>,
        discard: Option<u64>,
        events: &mut Vec<BatchEvent>,
    ) -> Result<(), ApiError> {
        if outcomes.len() != ids.len() {
            return Err(ApiError::internal(
                "batched backend returned the wrong token count",
            ));
        }
        let mut finished = Vec::new();
        let mut replaced = Vec::new();
        for (&id, outcome) in ids.iter().zip(outcomes) {
            if discard == Some(id) {
                continue;
            }
            let request = self
                .requests
                .iter_mut()
                .find(|request| request.id == id)
                .expect("decoding ids collected from requests");
            let max_tokens = request.max_tokens;
            let decoding = request.decoding_mut().expect("decode ids are decoding");
            replaced.extend(
                outcome
                    .replaced
                    .map(|token| (id, decoding.generated, token, outcome.next_token)),
            );
            decoding.emit(outcome.next_token);
            events.push(BatchEvent::Token {
                id,
                token: outcome.next_token,
            });
            let stop = self.eos_ids.contains(&i64::from(outcome.next_token));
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
        Ok(())
    }

    fn drain_decode_pipeline(
        &mut self,
        discard: Option<u64>,
        events: &mut Vec<BatchEvent>,
    ) -> Result<(), ApiError> {
        if !self.backend.decode_pipeline_pending() && self.staged_decode_ids.is_empty() {
            return Ok(());
        }
        let ids = std::mem::take(&mut self.staged_decode_ids);
        let outcomes = self.backend.decode_pipeline_drain()?;
        self.apply_decode_outcomes(&ids, outcomes, discard, events)
    }

    fn step_plain_decode(&mut self, events: &mut Vec<BatchEvent>) -> Result<(), ApiError> {
        let resident_overflow =
            self.resident_slots.is_some() && self.requests.len() > self.max_batch;
        if self.backend.decode_pipeline_pending()
            && (!self.backend.decode_pipeline_enabled() || resident_overflow)
        {
            return self.drain_decode_pipeline(None, events);
        }
        let has_prefill = self.requests.iter().any(|request| request.is_prefilling());
        let use_pipeline = self.backend.decode_pipeline_enabled()
            && !resident_overflow
            && !(has_prefill && !self.backend.decode_pipeline_pending());
        if use_pipeline {
            if self.staged_decode_ids.is_empty() {
                let window_ids: Vec<u64> = self.decoding_window().map(|r| r.id).collect();
                if window_ids.len() >= 2 {
                    let mid = window_ids.len() / 2;
                    let group_ids = if self.next_decode_fill_parity {
                        window_ids[mid..].to_vec()
                    } else {
                        window_ids[..mid].to_vec()
                    };
                    self.next_decode_fill_parity = !self.next_decode_fill_parity;
                    let inputs = self.collect_decode_inputs(&group_ids);
                    let outcomes = self.backend.decode_step_pipelined(&inputs)?;
                    if !outcomes.is_empty() {
                        return Err(ApiError::internal(
                            "decode pipeline opening fill returned unexpected outcomes",
                        ));
                    }
                    self.staged_decode_ids = group_ids;
                    return Ok(());
                }
            } else {
                let mut next_ids: Vec<u64> = self
                    .decoding_window()
                    .map(|r| r.id)
                    .filter(|id| !self.staged_decode_ids.contains(id))
                    .collect();
                if next_ids.is_empty() {
                    return self.drain_decode_pipeline(None, events);
                }
                // Zero-bubble group rebalancing: when the ready half outnumbers the
                // staged half by >= 2, defer half the excess for one half-step so
                // both halves stay balanced without paying a pipeline drain.
                if next_ids.len() >= self.staged_decode_ids.len() + 2 {
                    let move_count = (next_ids.len() - self.staged_decode_ids.len()) / 2;
                    next_ids.truncate(next_ids.len() - move_count);
                }
                let inputs = self.collect_decode_inputs(&next_ids);
                let outcomes = match self.backend.decode_step_pipelined(&inputs) {
                    Ok(outcomes) => outcomes,
                    Err(err) => {
                        self.staged_decode_ids.clear();
                        return Err(err);
                    }
                };
                let completed_ids = std::mem::replace(&mut self.staged_decode_ids, next_ids);
                if let Err(err) = self.apply_decode_outcomes(&completed_ids, outcomes, None, events)
                {
                    if self.backend.decode_pipeline_pending() {
                        let _ = self.backend.decode_pipeline_drain();
                    }
                    self.staged_decode_ids.clear();
                    return Err(err);
                }
                return Ok(());
            }
        }
        let inputs: Vec<_> = self
            .decoding_window()
            .filter_map(|request| {
                request
                    .decoding()
                    .map(|decoding| (request.slot, i64::from(decoding.last_token)))
            })
            .collect();
        let ids: Vec<u64> = self.decoding_window().map(|request| request.id).collect();
        let forced: Vec<ForcedRows> = if self.header.is_some() || self.budget.is_some() {
            self.decoding_window()
                .filter_map(SchedRequest::decoding)
                .map(|decoding| forced_rows(self.header.as_ref(), self.budget, decoding, &[]))
                .collect()
        } else {
            Vec::new()
        };
        let next_tokens = self.backend.decode_step(&inputs, &forced)?;
        let outcomes = next_tokens
            .into_iter()
            .map(|(next_token, replaced)| BatchDecodeOutcome {
                next_token,
                replaced,
            })
            .collect();
        self.apply_decode_outcomes(&ids, outcomes, None, events)
    }

    fn step_turn(&mut self, events: &mut Vec<BatchEvent>) -> Result<(), ApiError> {
        events.append(&mut self.queued_events);
        let has_prefill = self.requests.iter().any(|request| request.is_prefilling());
        let has_decode = self.requests.iter().any(|request| request.is_decoding());
        if !has_decode {
            self.resident_fill_steps = 0;
            if self.backend.decode_pipeline_pending() || !self.staged_decode_ids.is_empty() {
                self.drain_decode_pipeline(None, events)?;
            }
        }
        // A new short burst can span several bounded dispatch windows.
        // Finish those prompts before a first decode round can free their peers.
        let fill =
            has_prefill && has_decode && !self.prefill_turn && self.complete_short_resident_burst();
        if has_prefill && (!has_decode || self.prefill_turn || fill) {
            self.resident_fill_steps += usize::from(fill);
            self.prefill_turn = false;
            // Prefill needs both GPUs; drain any staged plain-decode group first.
            self.drain_decode_pipeline(None, events)?;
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
                .position(|r| r.is_prefilling())
                .expect("has_prefill checked");
            let (id, slot, start, end, remaining_before_read) = {
                let request = &self.requests[index];
                let start = request.prefilled().expect("prefill phase selected");
                let limit = self.prefill_limit(request);
                let end = (start + self.prefill_chunk).min(limit);
                (request.id, request.slot, start, end, limit.saturating_sub(end))
            };
            let held = self.in_group(id);
            let chunk: Vec<i64> = self.requests[index].prompt[start..end].to_vec();
            let request = &self.requests[index];
            let is_last = end == request.prompt.len();
            let next_first = (!is_last).then(|| request.prompt[end]);
            let (next, drafts) = if self.backend.draft_count() > 0 {
                // The last chunk drafts the first round if there is room beyond the first token.
                let want_drafts = is_last && request.max_tokens > 1;
                self.backend.prefill_chunk_mtp_with_tail(
                    slot,
                    &chunk,
                    next_first,
                    want_drafts,
                    remaining_before_read,
                )?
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
        if has_decode {
            self.resident_fill_steps = 0;
            if !self.backend.decode_pipeline_pending() && self.staged_decode_ids.is_empty() {
                self.rotate_decode_window();
            }
        }
        if has_decode && self.backend.draft_count() > 0 {
            self.prefill_turn = true;
            return self.step_mtp_round(events);
        }
        if has_decode {
            self.prefill_turn = true;
            return self.step_plain_decode(events);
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
        self.resident_slots
            .unwrap_or(self.max_batch)
            .min(slots)
            .saturating_sub(self.occupied())
    }

    fn resident_slot_limit(&self) -> Option<usize> {
        self.resident_slots
    }

    fn initial_resident_chunk(&self) -> Option<usize> {
        self.resident_slots.filter(|&slots| slots > 1)?;
        (self.groups.is_empty()
            && !self.requests.is_empty()
            && self.requests.iter().all(|r| {
                r.prompt.len() <= self.prefill_chunk
                    && match &r.phase {
                        SchedPhase::Prefilling { .. } => true,
                        SchedPhase::Decoding(state) => state.generated == 1,
                        SchedPhase::Held(_) => false,
                    }
            }))
        .then_some(self.prefill_chunk)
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
        self.backend.validate_prompt(&prompt_ids)?;
        let (slot, cached, retain_at) = self.admit_cached(&prompt_ids)?;
        self.arm_sampling(slot, sampling, prompt_ids.len())?;
        self.backend.attach_request(slot, id, &prompt_ids, sampling);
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
            self.backend.validate_prompt(&member.prompt_ids)?;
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
            self.backend
                .attach_request(slot, member.id, &member.prompt_ids, member.sampling);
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
        if self.staged_decode_ids.contains(&id) {
            let mut events = std::mem::take(&mut self.queued_events);
            let drained = self.drain_decode_pipeline(Some(id), &mut events);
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
        self.requests.is_empty() && !self.backend.decode_pipeline_pending()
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

/// Builds a batched [`BatchedScheduler`] backed by a single-GPU full-model
/// [`SingleRankGenerator`] (with optional same-GPU [`SingleRankMtpBackend`]).
#[allow(clippy::too_many_arguments)]
pub fn native_single_gpu_batched_engine<'ctx>(
    loaded: LoadedSingleRankEngine<'ctx>,
    config: &EngineConfig,
    max_batch: usize,
    batched_prefill: bool,
    prefix_cache: usize,
    eos_ids: Vec<i64>,
    header: Option<HeaderIds>,
    budget: Option<ThinkingBudget>,
) -> Result<Box<dyn BatchedEngine + 'ctx>, String> {
    let LoadedSingleRankEngine {
        generator, drafter, ..
    } = loaded;
    match drafter {
        Some(drafter) => {
            let drafter = drafter.into_batched().map_err(|error| error.to_string())?;
            let backend = SingleRankMtpBackend::new(generator, drafter, config.mtp)?
                .with_c1_draft_count(config.mtp_c1_drafts)?
                .with_c1_adaptive_ema(config.mtp_c1_adaptive_ema)?
                .with_c1_deep_drafts(
                    config.mtp_c1_deep_drafts,
                    config.effective_mtp_c1_deep_context(),
                )?
                .with_batch_draft_count(config.mtp_batch_drafts)?
                .with_draft_sampling(config.draft_sampling)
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
        None => Ok(Box::new(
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
        )),
    }
}

/// Builds a batched [`BatchedScheduler`] backed by a single-GPU full-model
/// `Qwen4-35B-A3B` target + co-resident GPU-0 [`SingleRankDFlash2Backend`].
#[allow(clippy::too_many_arguments)]
pub fn native_single_gpu_dflash2_engine<'ctx>(
    loaded: LoadedSingleRankDFlash2Engine<'ctx>,
    config: &EngineConfig,
    max_batch: usize,
    batched_prefill: bool,
    prefix_cache: usize,
    eos_ids: Vec<i64>,
    header: Option<HeaderIds>,
    budget: Option<ThinkingBudget>,
) -> Result<Box<dyn BatchedEngine + 'ctx>, String> {
    let LoadedSingleRankDFlash2Engine { generator, drafter } = loaded;
    let backend = SingleRankDFlash2Backend::new(generator, drafter, config.dflash2_draft_steps())?;
    Ok(Box::new(
        BatchedScheduler::new(
            backend,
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
        .with_lookup_shadow(config.lookup_shadow)
        .with_tool_call_header_newline(header)
        .with_thinking_budget(budget),
    ))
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
    /// Continuous cross-step A/B plain-decode pipelining (Wave N10-D).
    pub decode_pipeline: bool,
    pub decode_pipeline_pending: Option<Vec<BatchDecodeInput<usize>>>,
    pub decode_pipeline_overlaps: usize,
    pub decode_pipeline_drains: usize,
    pub decode_pipeline_sizes: Vec<usize>,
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
            decode_pipeline: false,
            decode_pipeline_pending: None,
            decode_pipeline_overlaps: 0,
            decode_pipeline_drains: 0,
            decode_pipeline_sizes: Vec::new(),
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
        if self.decode_pipeline_pending.is_some() {
            return Err(ApiError::internal(
                "fake backend prefill while plain-decode pipeline is pending",
            ));
        }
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
        if self
            .decode_pipeline_pending
            .as_ref()
            .is_some_and(|pending| pending.iter().any(|input| input.slot == slot))
        {
            return Err(ApiError::internal(
                "fake backend release of a slot staged in plain-decode pipeline",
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

    fn decode_pipeline_enabled(&self) -> bool {
        self.decode_pipeline && self.mtp == 0
    }

    fn decode_pipeline_pending(&self) -> bool {
        self.decode_pipeline_pending.is_some()
    }

    fn decode_step_pipelined(
        &mut self,
        inputs: &[BatchDecodeInput<Self::Slot>],
    ) -> Result<Vec<BatchDecodeOutcome>, ApiError> {
        self.no_staged_prefill("decode_step_pipelined")?;
        if !self.decode_pipeline_enabled() {
            return Err(ApiError::internal(
                "fake backend decode_step_pipelined called while disabled",
            ));
        }
        if inputs.is_empty() {
            return Err(ApiError::internal(
                "fake backend decode_step_pipelined requires non-empty inputs",
            ));
        }
        // Validate curr slots are distinct and match their last_output.
        let mut seen = std::collections::HashSet::new();
        for input in inputs {
            if !seen.insert(input.slot) {
                return Err(ApiError::internal(
                    "fake backend decode_step_pipelined duplicate slot",
                ));
            }
            let fake = self
                .slots
                .get(&input.slot)
                .ok_or_else(|| ApiError::internal("fake backend pipelined decode on released slot"))?;
            if fake.last_output.map(i64::from) != Some(input.token) {
                return Err(ApiError::internal(
                    "fake backend pipelined decode input is not this slot's last output",
                ));
            }
        }
        self.decode_pipeline_sizes.push(inputs.len());
        let prev = self.decode_pipeline_pending.take();
        if let Some(prev) = prev {
            for p in &prev {
                if seen.contains(&p.slot) {
                    return Err(ApiError::internal(
                        "fake backend decode_step_pipelined overlapping slot with staged group",
                    ));
                }
            }
            let pairs: Vec<(usize, i64)> = prev.iter().map(|i| (i.slot, i.token)).collect();
            let forced: Vec<ForcedRows> = prev
                .iter()
                .map(|i| i.forced.map_or_else(Vec::new, |t| vec![(0, t)]))
                .collect();
            let res = self.decode_step(&pairs, &forced)?;
            self.decode_pipeline_overlaps += 1;
            self.decode_pipeline_pending = Some(inputs.to_vec());
            Ok(res
                .into_iter()
                .map(|(next_token, replaced)| BatchDecodeOutcome {
                    next_token,
                    replaced,
                })
                .collect())
        } else {
            self.decode_pipeline_pending = Some(inputs.to_vec());
            Ok(Vec::new())
        }
    }

    fn decode_pipeline_drain(&mut self) -> Result<Vec<BatchDecodeOutcome>, ApiError> {
        let Some(prev) = self.decode_pipeline_pending.take() else {
            return Ok(Vec::new());
        };
        let pairs: Vec<(usize, i64)> = prev.iter().map(|i| (i.slot, i.token)).collect();
        let forced: Vec<ForcedRows> = prev
            .iter()
            .map(|i| i.forced.map_or_else(Vec::new, |t| vec![(0, t)]))
            .collect();
        let res = self.decode_step(&pairs, &forced)?;
        self.decode_pipeline_drains += 1;
        Ok(res
            .into_iter()
            .map(|(next_token, replaced)| BatchDecodeOutcome {
                next_token,
                replaced,
            })
            .collect())
    }
}

/// Mock batched engine for `sm80-serve --mock-engine --max-batch > 1`.
pub type MockBatchedEngine = BatchedScheduler<FakeBatchBackend>;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serve::{
        thinking::close_id,
        tokenizer::{MOCK_EOS, MockTokenizer},
    };

    const MTP: Mode = Mode {
        chunk: 4,
        mtp: 4,
        pipeline: false,
        batched_prefill: true,
    };

    #[derive(Clone, Copy)]
    struct Mode {
        chunk: usize,
        mtp: usize,
        pipeline: bool,
        batched_prefill: bool,
    }

    fn mode_scheduler(max_batch: usize, mode: Mode, overlap: bool) -> MockBatchedEngine {
        BatchedScheduler::new(
            FakeBatchBackend {
                mtp: mode.mtp,
                mtp_pipeline: mode.pipeline,
                prefill_overlap: overlap,
                ..FakeBatchBackend::default()
            },
            max_batch,
            mode.chunk,
            DEFAULT_MAX_CONTEXT,
            vec![i64::from(MOCK_EOS)],
        )
        .with_batched_prefill(mode.batched_prefill)
    }

    fn cache_scheduler(
        max_batch: usize,
        mode: Mode,
        overlap: bool,
        entries: usize,
    ) -> MockBatchedEngine {
        mode_scheduler(max_batch, mode, overlap).with_prefix_cache(entries)
    }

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

    fn long_prompt(first: i64, len: usize) -> Vec<i64> {
        (0..len as i64).map(|at| first + at * 3).collect()
    }

    fn warm(seed: u64) -> Sampling {
        Sampling {
            temperature: 1.0,
            seed,
            ..Sampling::GREEDY
        }
    }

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

    #[test]
    fn concurrent_decode_and_mtp_match_solo_and_release_slots() {
        let prompts = [
            [7, 10, 11],
            [11, 20, 21],
            [15, 30, 31],
            [4, 50, 51],
            [9, 10, 10],
            [13, 7, 7],
        ];
        let mut plain = mode_scheduler(1, Mode { mtp: 0, ..MTP }, false);
        let expected: Vec<_> = prompts
            .iter()
            .map(|p| cached_turn(&mut plain, 1, p, 64).1)
            .collect();
        for (mtp, pipeline, overlap) in [
            (0, false, false),
            (4, false, false),
            (4, true, false),
            (4, true, true),
        ] {
            let mut engine = mode_scheduler(
                6,
                Mode {
                    mtp,
                    pipeline,
                    ..MTP
                },
                overlap,
            );
            for (id, prompt) in (1..).zip(prompts) {
                engine.submit(id, prompt.to_vec(), 64).unwrap();
            }
            let mut out = std::collections::HashMap::new();
            run_to_idle(&mut engine, &mut out);
            for (id, tokens) in (1..).zip(&expected) {
                assert_eq!(
                    &out[&id], tokens,
                    "request {id}, mtp={mtp}, pipeline={pipeline}"
                );
                assert!(tokens.1.is_some());
            }
            let backend = engine.backend();
            assert_eq!(backend.live_slots(), 0);
            assert_eq!(backend.released, prompts.len());
            assert_eq!(backend.pipeline_steps > 0, pipeline);
            assert!(!backend.mtp_pipeline_pending());
            if mtp > 0 {
                let acceptance: std::collections::HashSet<_> =
                    backend.round_accepts.iter().flatten().copied().collect();
                assert_eq!(acceptance, (0..=mtp).collect());
                for slot in &backend.finished_slots {
                    let advanced: i64 = slot.accepts.iter().map(|count| *count as i64 + 1).sum();
                    assert_eq!(slot.position, slot.prompt.len() as i64 - 1 + advanced);
                }
            }
        }
    }

    #[test]
    fn cancelling_a_staged_mtp_request_drains_before_reusing_its_slot() {
        let prompts = [vec![7, 10, 13], vec![11, 20, 24]];
        let mut engine = mode_scheduler(
            3,
            Mode {
                chunk: 2,
                pipeline: true,
                ..MTP
            },
            false,
        );
        for (id, prompt) in (1..).zip(&prompts) {
            engine.submit(id, prompt.clone(), 64).unwrap();
        }
        let mut out = std::collections::HashMap::new();
        for _ in 0..200 {
            let mut events = Vec::new();
            engine.step(&mut events).unwrap();
            for event in events {
                if let BatchEvent::Token { id, token } = event {
                    out.entry(id)
                        .or_insert_with(|| (Vec::new(), None))
                        .0
                        .push(token);
                }
            }
            if engine.backend().mtp_pipeline_pending() {
                break;
            }
        }
        let cancelled = engine.backend().pipeline_pending.as_ref().expect("staged")[0].0 as u64 + 1;
        let survivor = 3 - cancelled;
        for id in [cancelled, cancelled, 99] {
            engine.cancel(id).unwrap();
        }
        assert!(!engine.backend().mtp_pipeline_pending());
        assert_eq!(engine.backend().released, 1);
        assert_eq!(engine.capacity(), 2);
        engine.submit(3, vec![9, 10, 10], 64).unwrap();
        run_to_idle(&mut engine, &mut out);
        let mut solo = mode_scheduler(1, MTP, false);
        assert_eq!(
            out[&survivor],
            cached_turn(&mut solo, survivor, &prompts[(survivor - 1) as usize], 64).1
        );
        assert_eq!(out[&3], cached_turn(&mut solo, 3, &[9, 10, 10], 64).1);
        assert_eq!(engine.backend().live_slots(), 0);
        assert_eq!(engine.backend().admitted, engine.backend().released);
    }

    #[test]
    fn group_prefix_cache_credits_only_previous_groups() {
        let mut cached = cache_scheduler(3, MTP, true, 2).with_group_prefix_cache(true);
        let mut control = cache_scheduler(3, MTP, true, 0);
        let mut prompts = vec![long_prompt(7, 23); 3];
        for (branch, prompt) in prompts.iter_mut().enumerate() {
            prompt.push(100 + branch as i64);
        }
        for expected_cached in [0, 20] {
            let members = || {
                let mut members = group_of(&prompts, &[12, 1, 17]);
                for member in &mut members {
                    member.sampling = warm(member.id);
                }
                members
            };
            let run = |engine: &mut MockBatchedEngine, expected| {
                let before = engine.backend().prefill_log.len();
                assert_eq!(
                    engine.submit_group_cached(members(), &[23]).unwrap(),
                    expected
                );
                let mut out = std::collections::HashMap::new();
                run_to_idle(engine, &mut out);
                let rows: usize = engine.backend().prefill_log[before..]
                    .iter()
                    .map(|row| row.1)
                    .sum();
                (out, rows)
            };
            let (cold, cold_rows) = run(&mut control, 0);
            let (warm, warm_rows) = run(&mut cached, expected_cached);
            assert_eq!(warm, cold);
            assert_eq!(warm_rows + expected_cached, cold_rows);
            assert_eq!(cached.backend().live_slots(), 1);
        }
        assert_eq!(cached.backend().retain_calls, 1);
    }

    #[test]
    fn thinking_budget_forces_the_close_on_exactly_one_verify_row() {
        let close = close_id(&mut MockTokenizer::default()).unwrap();
        let script: Vec<Vec<i32>> = (b'a'..=b'n').map(|id| vec![i32::from(id)]).collect();
        let reply: Vec<&[i32]> = script.iter().map(Vec::as_slice).collect();
        let prompt_ids = FakeBatchBackend::scripted_prompt(&reply);
        for (mtp, pipeline) in [(0, false), (4, false), (4, true)] {
            for (cap, thinking) in (1..=11).map(|cap| (cap, true)).chain([(4, false)]) {
                let mut engine = mode_scheduler(
                    3,
                    Mode {
                        mtp,
                        pipeline,
                        ..MTP
                    },
                    false,
                )
                .with_thinking_budget(Some(ThinkingBudget::qwen(cap, close)));
                engine
                    .submit_request(GroupMember {
                        id: 1,
                        prompt_ids: prompt_ids.clone(),
                        max_tokens: 20,
                        sampling: Sampling::GREEDY,
                        thinking,
                    })
                    .unwrap();
                let mut out = std::collections::HashMap::new();
                run_to_idle(&mut engine, &mut out);
                let mut expected: Vec<_> = script.iter().map(|tokens| tokens[0]).collect();
                if thinking {
                    expected[cap] = close;
                }
                expected.push(MOCK_EOS);
                assert_eq!(
                    out[&1].0, expected,
                    "mtp={mtp}, pipeline={pipeline}, cap={cap}"
                );
            }
        }
    }

    #[test]
    fn tree_verify_cannot_bypass_forced_tokens() {
        let window = crate::executor::tree_spec::MAX_TREE_NODES;
        let close = 999;
        let budget = ThinkingBudget::with_open(20, 998, close);
        let header = HeaderIds {
            tool_call: 500,
            newline: 501,
            lt: 502,
            function: 503,
            gt: 504,
        };
        let mut state = DecodingState {
            generated: 11,
            last_token: 7,
            drafts: vec![close, 2, 3, 4],
            reply: vec![7],
            think_budget: ThinkBudgetState::Off,
        };
        for remaining in [1, window, window + 1] {
            state.think_budget = ThinkBudgetState::Open {
                budget,
                counted: budget.tokens - remaining,
            };
            assert_eq!(
                decoding_forbids_tree_verify(Some(&header), Some(budget), &state),
                remaining <= window
            );
        }
        let small = ThinkingBudget::with_open(window, 998, close);
        for candidate in [small, budget] {
            state.think_budget = ThinkBudgetState::WaitingForOpen { budget: candidate };
            assert_eq!(
                decoding_forbids_tree_verify(None, Some(candidate), &state),
                candidate.tokens <= window
            );
        }
        state.think_budget = ThinkBudgetState::Off;
        state.drafts = vec![1, 2, header.tool_call as i32];
        assert!(!decoding_forbids_tree_verify(Some(&header), None, &state));
        state.reply.insert(0, header.tool_call as i32);
        assert!(decoding_forbids_tree_verify(Some(&header), None, &state));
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
    fn solo_pipeline_bypass_transitions_cleanly() {
        // An empty pipeline can bypass staging for either linear or tree drafting.
        assert!(should_bypass_pipeline_for_solo(false, 1, 1));
        assert!(!should_bypass_pipeline_for_solo(true, 1, 1));
        assert!(!should_bypass_pipeline_for_solo(false, 1, 2));
        assert!(!should_bypass_pipeline_for_solo(false, 2, 2));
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
    fn prefix_cache_failed_fork_replays_uncached_and_releases_request_slots() {
        let prompt = long_prompt(7, 22);
        let next = long_prompt(7, 37);
        for overlap in [false, true] {
            let mut engine = cache_scheduler(2, MTP, overlap, 2);
            let mut control = cache_scheduler(1, MTP, overlap, 0);
            let (_, expected, expected_rows) = cached_turn(&mut control, 1, &prompt, 12);
            engine.backend_mut().fail_fork_on_call = Some(1);
            assert_eq!(
                cached_turn(&mut engine, 1, &prompt, 12),
                (0, expected, expected_rows)
            );
            assert_eq!(engine.backend().live_slots(), 0);

            engine.backend_mut().fail_fork_on_call = None;
            cached_turn(&mut engine, 2, &prompt, 12);
            assert_eq!(engine.backend().live_slots(), 1);
            engine.backend_mut().fail_fork_on_call = Some(engine.backend().fork_calls + 1);
            let (_, expected, _) = cached_turn(&mut control, 2, &next, 12);
            let (cached, reply, rows) = cached_turn(&mut engine, 3, &next, 12);
            assert_eq!(cached, 0);
            assert_eq!(reply, expected);
            assert_eq!(rows.iter().sum::<usize>(), next.len());
            assert_eq!(
                engine.backend().live_slots(),
                engine.prefix_cache.entries.len()
            );
            assert_eq!(engine.capacity(), 2);
        }
    }

    #[test]
    fn continuous_decode_pipeline_matches_unpipelined_c16_uneven_lengths_and_rebalances() {
        use std::collections::BTreeMap;

        let run = |decode_pipeline: bool| -> (
            BTreeMap<u64, Vec<i32>>,
            BTreeMap<u64, bool>,
            usize,
            Vec<usize>,
        ) {
            let mut backend = FakeBatchBackend::default();
            backend.decode_pipeline = decode_pipeline;
            backend.slot_limit = 16;
            let mut engine = BatchedScheduler::new(backend, 16, 8, 256, vec![i64::from(MOCK_EOS)])
                .with_batched_prefill(true)
                .with_thinking_budget(Some(ThinkingBudget::qwen(3, 999)));
            for id in 1..=16u64 {
                let prompt = vec![10 + (id as i64) * 3, 20 + (id as i64) * 5, 30 + id as i64];
                let max_tokens = match id {
                    1 => 1,
                    2 => 2,
                    3..=6 => 4,
                    7..=10 => 7,
                    11..=14 => 11,
                    _ => 15,
                };
                let sampling = if id % 4 == 0 {
                    Sampling {
                        temperature: 0.8,
                        top_k: 4,
                        seed: 100 + id,
                        ..Sampling::GREEDY
                    }
                } else {
                    Sampling::GREEDY
                };
                engine
                    .submit_request(GroupMember {
                        id,
                        prompt_ids: prompt,
                        max_tokens,
                        sampling,
                        thinking: id % 3 == 0,
                    })
                    .unwrap();
            }
            let mut tokens: BTreeMap<u64, Vec<i32>> = BTreeMap::new();
            let mut finished: BTreeMap<u64, bool> = BTreeMap::new();
            let mut steps = 0usize;
            while !engine.is_idle() {
                let mut evs = Vec::new();
                engine.step(&mut evs).unwrap();
                steps += 1;
                for ev in evs {
                    match ev {
                        BatchEvent::Token { id, token } => tokens.entry(id).or_default().push(token),
                        BatchEvent::Finished { id, stop } => {
                            finished.insert(id, stop);
                        }
                        BatchEvent::Failed { id, .. } => panic!("unexpected failure for {id}"),
                    }
                }
                assert!(steps < 500, "scheduler did not converge");
            }
            assert!(!engine.backend().decode_pipeline_pending());
            assert_eq!(engine.backend().live_slots(), 0);
            assert_eq!(engine.capacity(), 16);
            (
                tokens,
                finished,
                engine.backend().decode_pipeline_overlaps,
                engine.backend().decode_pipeline_sizes.clone(),
            )
        };

        let (ref_tokens, ref_finished, ref_overlaps, _) = run(false);
        let (pipe_tokens, pipe_finished, pipe_overlaps, pipe_sizes) = run(true);
        assert_eq!(ref_overlaps, 0);
        assert!(pipe_overlaps >= 8, "expected steady-state overlaps, saw {pipe_overlaps}");
        // After request 1 finishes on prefill (max_tokens=1), 15 decoders split cleanly 7+8!
        assert!(
            matches!(pipe_sizes.as_slice(), [7, 8, ..] | [8, 7, ..]),
            "expected balanced initial A/B split, got {pipe_sizes:?}"
        );
        assert_eq!(pipe_tokens, ref_tokens);
        assert_eq!(pipe_finished, ref_finished);
    }

    #[test]
    fn continuous_decode_pipeline_cancel_staged_vs_unstaged_and_mid_decode_prefill() {
        use std::collections::BTreeMap;

        let mut backend = FakeBatchBackend::default();
        backend.decode_pipeline = true;
        backend.slot_limit = 16;
        let mut engine =
            BatchedScheduler::new(backend, 16, 4, 256, vec![i64::from(MOCK_EOS)])
                .with_batched_prefill(true);
        for id in 1..=8u64 {
            engine.submit(id, vec![10 + id as i64, 20 + id as i64], 8).unwrap();
        }
        // Step 1: prefill all 8 requests.
        let mut tokens: BTreeMap<u64, Vec<i32>> = BTreeMap::new();
        let mut finished: BTreeMap<u64, bool> = BTreeMap::new();
        let mut apply = |evs: Vec<BatchEvent>| {
            for ev in evs {
                match ev {
                    BatchEvent::Token { id, token } => tokens.entry(id).or_default().push(token),
                    BatchEvent::Finished { id, stop } => {
                        finished.insert(id, stop);
                    }
                    BatchEvent::Failed { id, .. } => panic!("unexpected failure for {id}"),
                }
            }
        };
        let mut evs = Vec::new();
        engine.step(&mut evs).unwrap();
        apply(evs);
        // Step 2: opening fill stages 4 requests (Group A: ids 1..=4).
        let mut evs = Vec::new();
        engine.step(&mut evs).unwrap();
        assert!(evs.is_empty());
        assert!(engine.backend().decode_pipeline_pending());
        assert_eq!(engine.backend().decode_pipeline_drains, 0);

        // Cancel an UNSTAGED request (id 8): must NOT drain the staged group!
        engine.cancel(8).unwrap();
        assert!(engine.backend().decode_pipeline_pending());
        assert_eq!(engine.backend().decode_pipeline_drains, 0);

        // Cancel a STAGED request (id 2): MUST drain the staged group and queue peers' tokens!
        engine.cancel(2).unwrap();
        assert!(!engine.backend().decode_pipeline_pending());
        assert_eq!(engine.backend().decode_pipeline_drains, 1);

        // Run one fill + one overlap step so a group is staged again, then submit a new prefill!
        let mut evs = Vec::new();
        engine.step(&mut evs).unwrap();
        apply(evs);
        assert!(engine.backend().decode_pipeline_pending());
        let drains_before_prefill = engine.backend().decode_pipeline_drains;

        // Mid-decode prefill arrives (id 99): next step must drain the staged decode group first!
        engine.submit(99, vec![50, 51, 52, 53, 54, 55], 6).unwrap();
        let mut evs = Vec::new();
        engine.step(&mut evs).unwrap();
        apply(evs);
        assert!(!engine.backend().decode_pipeline_pending());
        assert_eq!(
            engine.backend().decode_pipeline_drains,
            drains_before_prefill + 1
        );

        // Run all remaining requests to completion.
        while !engine.is_idle() {
            let mut evs = Vec::new();
            engine.step(&mut evs).unwrap();
            apply(evs);
        }
        assert!(!engine.backend().decode_pipeline_pending());
        assert_eq!(engine.backend().live_slots(), 0);
        assert!(!finished.contains_key(&2));
        assert!(!finished.contains_key(&8));

        // Verify every surviving request + late request 99 matches unpipelined reference exactly!
        let mut ref_engine = BatchedScheduler::new(
            FakeBatchBackend::default(),
            16,
            4,
            256,
            vec![i64::from(MOCK_EOS)],
        )
        .with_batched_prefill(true);
        for id in [1u64, 3, 4, 5, 6, 7] {
            ref_engine
                .submit(id, vec![10 + id as i64, 20 + id as i64], 8)
                .unwrap();
        }
        ref_engine
            .submit(99, vec![50, 51, 52, 53, 54, 55], 6)
            .unwrap();
        let mut ref_tokens: BTreeMap<u64, Vec<i32>> = BTreeMap::new();
        let mut ref_finished: BTreeMap<u64, bool> = BTreeMap::new();
        while !ref_engine.is_idle() {
            let mut evs = Vec::new();
            ref_engine.step(&mut evs).unwrap();
            for ev in evs {
                match ev {
                    BatchEvent::Token { id, token } => ref_tokens.entry(id).or_default().push(token),
                    BatchEvent::Finished { id, stop } => {
                        ref_finished.insert(id, stop);
                    }
                    BatchEvent::Failed { id, .. } => panic!("unexpected failure for {id}"),
                }
            }
        }
        assert_eq!(finished, ref_finished);
        for (&id, expected) in &ref_tokens {
            assert_eq!(tokens.get(&id), Some(expected), "request {id} mismatch");
        }
    }
}
