//! One QSA decoder-layer decode step as an ordered launch plan (docs/kernels-qsa.md).
//!
//! [`plan`] is the whole layer (HC, attention, MoE) and stays pure for tests; the range executor
//! runs its own HC/MoE launches and interprets [`attention_ops`], resolving each [`Buffer`] to
//! executor-owned scratch, metadata and per-slot caches.

use super::{
    ExecutorError, HC_STREAMS, HIDDEN_SIZE, MAX_FLAT_ROWS, MAX_REQUESTS, QwenModelSpec, RMS_EPS,
};

pub const NUM_HEADS: usize = 24;
pub const KV_HEADS: usize = 2;
pub const HEAD_DIM: usize = 256;
pub const INDEX_HEADS: usize = 4;
pub const INDEX_DIM: usize = 128;
pub const QKV_INDEX_ROWS: usize =
    2 * NUM_HEADS * HEAD_DIM + 2 * KV_HEADS * HEAD_DIM + (INDEX_HEADS + 1) * INDEX_DIM;
pub const ATTENTION_WIDTH: usize = NUM_HEADS * HEAD_DIM;
pub const COMPRESS_RATIO: usize = 4;
pub const BLOCK_TOPK: usize = 512;
/// Positions per KV page; compressed pages hold PAGE / COMPRESS_RATIO blocks under the same table.
pub const PAGE: usize = 64;
pub const RING: usize = 8;
pub const SELECTION_STRIDE: usize = BLOCK_TOPK * COMPRESS_RATIO + COMPRESS_RATIO;
pub const MAX_SPLITS: u32 = 16;
/// `qsa_select` build constants that size its scratch: blocks per group maximum and the
/// candidate capacity (checked against the manifest at load).
pub const SELECT_GROUP: usize = 16;
pub const SELECT_CANDIDATES: usize = 8192;
pub(super) const SELECT_TILE: u32 = 2048;
pub(super) const SELECT_MAX_CONTEXT: usize = 65_536 * COMPRESS_RATIO;
pub(super) const SELECT_TILES: &str = "qsa_select_tiles";
pub(super) const SELECT_JOIN: &str = "qsa_select_join";
pub(super) const SELECT_PACK: &str = "qsa_select_pack";
pub(super) const FULL80_ROWS: u32 = 80;
pub(super) const FULL80_ATTENTION: &str = "qsa_attention_direct_pages";
pub(super) const FULL80_SCORES: &str = "qsa_index_scores_full80";
pub(super) const DECODE_FAST_SCORES5: &str = "qsa_decode_scores5_direct";
pub(super) const DECODE_FAST_SCORES: &str = "qsa_index_scores_direct";
pub(super) const DECODE_FAST_ATTENTION_SPLIT: &str = "qsa_attention_split_direct";
pub(super) const DECODE_FAST_KERNEL_NAMES: [&str; 3] = [
    DECODE_FAST_SCORES5,
    DECODE_FAST_SCORES,
    DECODE_FAST_ATTENTION_SPLIT,
];
pub(super) const SCORE_BUCKET: u32 = 4096;
/// Coarse Tier-1 compressed-block ceiling for `--qsa-coarse-graph-buckets` (20,480 blocks = 80k tokens).
pub const COARSE_SCORE_TIER1: u32 = 20_480;
pub(super) const PARALLEL_KERNEL_NAMES: [&str; 3] = [SELECT_TILES, SELECT_JOIN, SELECT_PACK];
const LOWRANK: usize = 320;
const DOWN_INJECT_ROWS: usize = 336;
const EXPERTS: usize = 512;
const INTERMEDIATE: usize = 640;
const ATTENTION_TILE: usize = 32;

pub(crate) const QSA_KERNEL_NAMES: [&str; 8] = [
    "qsa_qk_norm_rope_cache",
    "qsa_index_prep",
    "qsa_index_ring_write",
    "qsa_index_scores",
    "qsa_select",
    "qsa_attention",
    "qsa_attention_split",
    "qsa_attention_merge",
];

pub(crate) fn qsa_expected_arguments(
    name: &str,
) -> Option<&'static [(&'static str, &'static str)]> {
    const QK: &[(&str, &str)] = &[
        ("qkv_ptr", "*bf16"),
        ("q_norm_ptr", "*bf16"),
        ("k_norm_ptr", "*bf16"),
        ("cos_sin_ptr", "*bf16"),
        ("positions_ptr", "*i32"),
        ("token_request_ptr", "*i32"),
        ("page_table_ptr", "*i32"),
        ("page_table_stride", "i32"),
        ("q_out_ptr", "*bf16"),
        ("k_cache_ptr", "*bf16"),
        ("v_cache_ptr", "*bf16"),
        ("eps", "fp32"),
    ];
    const INDEX_PREP: &[(&str, &str)] = &[
        ("qkv_ptr", "*bf16"),
        ("q_norm_ptr", "*bf16"),
        ("k_norm_ptr", "*bf16"),
        ("cos_sin_ptr", "*bf16"),
        ("positions_ptr", "*i32"),
        ("token_request_ptr", "*i32"),
        ("query_start_ptr", "*i32"),
        ("request_slot_ptr", "*i32"),
        ("page_table_ptr", "*i32"),
        ("page_table_stride", "i32"),
        ("index_q_ptr", "*bf16"),
        ("ring_ptr", "*bf16"),
        ("compressed_ptr", "*bf16"),
        ("eps", "fp32"),
    ];
    const RING_WRITE: &[(&str, &str)] = &[
        ("qkv_ptr", "*bf16"),
        ("positions_ptr", "*i32"),
        ("token_request_ptr", "*i32"),
        ("request_slot_ptr", "*i32"),
        ("ring_ptr", "*bf16"),
    ];
    const SCORES: &[(&str, &str)] = &[
        ("index_q_ptr", "*bf16"),
        ("compressed_ptr", "*bf16"),
        ("page_table_ptr", "*i32"),
        ("page_table_stride", "i32"),
        ("positions_ptr", "*i32"),
        ("token_request_ptr", "*i32"),
        ("scores_ptr", "*fp32"),
        ("scores_stride", "i32"),
    ];
    const SELECT: &[(&str, &str)] = &[
        ("scores_ptr", "*fp32"),
        ("scores_stride", "i32"),
        ("positions_ptr", "*i32"),
        ("selection_ptr", "*i32"),
        ("scratch_ptr", "*fp32"),
        ("scratch_stride", "i32"),
    ];
    const TILES: &[(&str, &str)] = &[
        ("scores", "*fp32"),
        ("score_stride", "i32"),
        ("positions", "*i32"),
        ("runs", "*i64"),
        ("run_stride", "i32"),
    ];
    const JOIN: &[(&str, &str)] = &[
        ("positions", "*i32"),
        ("source", "*i64"),
        ("source_stride", "i32"),
        ("target", "*i64"),
        ("target_stride", "i32"),
        ("span", "i32"),
    ];
    const PACK: &[(&str, &str)] = &[
        ("positions", "*i32"),
        ("source", "*i64"),
        ("source_stride", "i32"),
        ("output", "*i32"),
        ("span", "i32"),
    ];
    const ATTENTION: &[(&str, &str)] = &[
        ("q_ptr", "*bf16"),
        ("qkv_ptr", "*bf16"),
        ("k_cache_ptr", "*bf16"),
        ("v_cache_ptr", "*bf16"),
        ("selection_ptr", "*i32"),
        ("page_table_ptr", "*i32"),
        ("page_table_stride", "i32"),
        ("token_request_ptr", "*i32"),
        ("out_ptr", "*bf16"),
        ("partial_out_ptr", "*fp32"),
        ("partial_lse_ptr", "*fp32"),
        ("num_splits", "i32"),
        ("scale", "fp32"),
    ];
    const MERGE: &[(&str, &str)] = &[
        ("partial_out_ptr", "*fp32"),
        ("partial_lse_ptr", "*fp32"),
        ("qkv_ptr", "*bf16"),
        ("out_ptr", "*bf16"),
        ("num_splits", "i32"),
    ];
    match name {
        "qsa_qk_norm_rope_cache" => Some(QK),
        "qsa_index_prep" => Some(INDEX_PREP),
        "qsa_index_ring_write" => Some(RING_WRITE),
        "qsa_index_scores" | FULL80_SCORES | DECODE_FAST_SCORES5 | DECODE_FAST_SCORES => {
            Some(SCORES)
        }
        "qsa_select" => Some(SELECT),
        SELECT_TILES => Some(TILES),
        SELECT_JOIN => Some(JOIN),
        SELECT_PACK => Some(PACK),
        "qsa_attention"
        | "qsa_attention_split"
        | FULL80_ATTENTION
        | DECODE_FAST_ATTENTION_SPLIT => Some(ATTENTION),
        "qsa_attention_merge" => Some(MERGE),
        _ => None,
    }
}

/// Executor-owned device buffers a plan names.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum Buffer {
    Inputs,
    EntryBlock,
    EntryInjection,
    HasEntry,
    Ones,
    StreamsA,
    StreamsB,
    Normed,
    DownProjection,
    Lowrank,
    Gates,
    AttnInput,
    MlpInput,
    AttnInjection,
    MlpInjection,
    Qkv,
    Query,
    IndexQuery,
    Scores,
    Selection,
    SelectScratch,
    PartialOut,
    PartialLse,
    Gated,
    AttnOutput,
    RouterLogits,
    RouterIds,
    RouterWeights,
    ExpertAct,
    ExpertPartial,
    SharedGateUp,
    SharedHidden,
    SharedOutput,
    SharedGate,
    PendingBlock,
    Positions,
    TokenRequest,
    QueryStart,
    RequestSlot,
    PageTable,
    CosSin,
    KeyCache,
    ValueCache,
    Ring,
    Compressed,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Operand {
    Buffer(Buffer),
    /// Package tensor name without the `layers.N.` prefix.
    Weight(&'static str),
    I32(i32),
    F32(f32),
}

#[derive(Clone, Debug, PartialEq)]
pub enum Op {
    Launch {
        kernel: &'static str,
        m: u32,
        b: u32,
        n: u32,
        args: Vec<Operand>,
    },
    /// BF16 element copy between scratch buffers.
    Copy {
        source: Buffer,
        source_offset: usize,
        destination: Buffer,
        destination_offset: usize,
        len: usize,
    },
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QsaStep {
    pub tokens: u32,
    pub requests: u32,
    /// Largest position in the step; selection and scoring bounds follow from it.
    pub max_position: u32,
    /// Capacity in positions of one request's page table (a multiple of PAGE).
    pub max_context: u32,
    /// Attention split-K factor.
    pub splits: u32,
    /// Fully committed long prefill: defer all index-ring writes until pooling completes.
    pub prefill: bool,
    /// Use graph-stable launch shapes for decode steps that may be captured.
    pub cuda_graph: bool,
}

/// Split the attention so a small batch still fills the GPU; untuned heuristic (docs/kernels-qsa.md).
pub fn default_splits(tokens: u32, max_position: u32) -> u32 {
    default_splits_for_sms(tokens, max_position, 74)
}

/// Dynamic SM-aware split-K heuristic for Triton QSA attention.
/// Preserves the exact `128`-CTA target on `<= 80` SMs and scales to `sm_count * 2`
/// (`216`/`244`/`252` CTAs) on `108/122/126`-SM A100s.
pub fn default_splits_for_sms(tokens: u32, max_position: u32, sm_count: u32) -> u32 {
    let tiles = (max_position as usize + 1)
        .min(SELECTION_STRIDE - 1)
        .div_ceil(ATTENTION_TILE) as u32;
    let programs = tokens.max(1) * KV_HEADS as u32;
    let target = if sm_count <= 80 {
        128_u32
    } else {
        sm_count.saturating_mul(2)
    };
    target.div_ceil(programs).clamp(1, MAX_SPLITS.min(tiles))
}

/// Position-independent split-K for short decode (`max_position < 4096`).
/// Empty splits carry zero weight; like `--qsa-decode-splits-v2`, changing split-K
/// count is exact in real arithmetic but alters BF16 local-max softmax rounding
/// according to the split partitioning versus `default_splits`.
pub fn stable_splits(tokens: u32) -> u32 {
    stable_splits_for_sms(tokens, 74)
}

/// Dynamic SM-aware position-independent split-K for short decode (`max_position < 4096`).
pub fn stable_splits_for_sms(tokens: u32, sm_count: u32) -> u32 {
    let tokens = tokens.max(1);
    if sm_count <= 80 {
        if tokens >= 16 {
            1
        } else {
            128_u32.div_ceil(tokens * KV_HEADS as u32).clamp(1, 8)
        }
    } else {
        let programs = tokens * KV_HEADS as u32;
        if programs >= sm_count {
            1
        } else {
            sm_count.saturating_mul(2).div_ceil(programs).clamp(1, MAX_SPLITS)
        }
    }
}

/// Graph-bucketed score row count for `--qsa-decode-fast`: rounds visible
/// blocks up to multiples of `SCORE_BUCKET` (4096 compressed blocks = 16k
/// tokens) so graphed decode avoids launching full-262k dead tiles at 8k–185k
/// without churning graph buckets.
pub fn score_rows_fast(max_visible: u32, max_context: u32, cuda_graph: bool, prefill: bool) -> u32 {
    let cap = max_context / COMPRESS_RATIO as u32;
    if cuda_graph && !prefill {
        max_visible
            .div_ceil(SCORE_BUCKET)
            .saturating_mul(SCORE_BUCKET)
            .min(cap)
    } else {
        max_visible
    }
}

/// Coarse 2-tier graph-bucketed score row count for `--qsa-coarse-graph-buckets`:
/// buckets `max_visible` into `<= COARSE_SCORE_TIER1` (`20,480` blocks = `80k`
/// tokens, single-CTA select) and `> COARSE_SCORE_TIER1` (`max_context / 4`,
/// split select) so deep decode incurs at most 2 score-grid captures across 262k.
pub fn score_rows_coarse(
    max_visible: u32,
    max_context: u32,
    cuda_graph: bool,
    prefill: bool,
) -> u32 {
    let cap = max_context / COMPRESS_RATIO as u32;
    if cuda_graph && !prefill {
        if max_visible <= COARSE_SCORE_TIER1 {
            COARSE_SCORE_TIER1.min(cap)
        } else {
            cap
        }
    } else {
        max_visible
    }
}

/// Entries of one row of the `qsa_select` scratch: the candidates, then one maximum per group.
pub fn select_scratch_stride(max_context: usize) -> usize {
    SELECT_CANDIDATES + (max_context / COMPRESS_RATIO).div_ceil(SELECT_GROUP)
}

#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub(super) enum RingMode {
    Skip = 0,
    Direct = 1,
    Snapshot = 2,
    Prefill = 3,
}

impl RingMode {
    pub(super) fn for_step(prefill: bool, extended: bool, skip: bool) -> Self {
        if skip {
            Self::Skip
        } else if prefill {
            Self::Prefill
        } else if extended {
            Self::Snapshot
        } else {
            Self::Direct
        }
    }
}

/// The exact selector launch shape. A tree bucket covers every staged row.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(super) enum Selector {
    Single,
    Parallel { leaves: u32 },
}

pub(super) fn visible_blocks(position: u32) -> u32 {
    (position + 1) / COMPRESS_RATIO as u32
}

impl Selector {
    pub(super) fn for_visible(enabled: bool, visible: u32) -> Self {
        if enabled
            && visible > BLOCK_TOPK as u32
            && visible <= (SELECT_MAX_CONTEXT / COMPRESS_RATIO) as u32
        {
            Self::Parallel {
                leaves: visible.div_ceil(SELECT_TILE).next_power_of_two().max(2),
            }
        } else {
            Self::Single
        }
    }

    pub(super) fn scratch_elements(self, rows: usize) -> [usize; 2] {
        let strides = match self {
            Self::Single => [0, 0],
            Self::Parallel { leaves } => parallel_strides(leaves),
        };
        strides.map(|stride| rows * stride as usize * BLOCK_TOPK)
    }
}

pub(super) fn parallel_strides(leaves: u32) -> [u32; 2] {
    [leaves, if leaves > 2 { leaves / 2 } else { 0 }]
}

fn invalid(reason: &str) -> ExecutorError {
    ExecutorError::InvalidBatch(reason.to_owned())
}

/// The attention section of a step: the qkv/indexer GEMM through o_proj, reading `AttnInput`
/// and writing `AttnOutput`.
pub fn attention_ops(step: &QsaStep) -> Result<Vec<Op>, ExecutorError> {
    attention_ops_with_fast(step, false, MAX_FLAT_ROWS)
}

pub(crate) fn attention_ops_with_fast(
    step: &QsaStep,
    fast_decode: bool,
    max_flat_rows: usize,
) -> Result<Vec<Op>, ExecutorError> {
    attention_ops_with_bucketing(step, fast_decode, false, max_flat_rows)
}

pub(crate) fn attention_ops_with_bucketing(
    step: &QsaStep,
    fast_decode: bool,
    coarse_buckets: bool,
    max_flat_rows: usize,
) -> Result<Vec<Op>, ExecutorError> {
    attention_ops_with_spec(
        step,
        fast_decode,
        coarse_buckets,
        max_flat_rows,
        QwenModelSpec::QWEN38_FLASH_NEXT,
    )
}

pub(crate) fn attention_ops_with_spec(
    step: &QsaStep,
    fast_decode: bool,
    coarse_buckets: bool,
    max_flat_rows: usize,
    model: QwenModelSpec,
) -> Result<Vec<Op>, ExecutorError> {
    let (m, b) = (step.tokens, step.requests);
    if !(1..=MAX_REQUESTS as u32).contains(&b) || m < b || m > max_flat_rows as u32 {
        return Err(ExecutorError::InvalidBatch(format!(
            "a QSA step needs 1..={MAX_REQUESTS} requests and at most {max_flat_rows} flattened rows"
        )));
    }
    if step.max_context == 0
        || !(step.max_context as usize).is_multiple_of(PAGE)
        || step.max_position >= step.max_context
    {
        return Err(invalid(
            "max_context must be a page multiple above every position",
        ));
    }
    if !(1..=MAX_SPLITS).contains(&step.splits) {
        return Err(invalid("attention splits must be within 1..=16"));
    }
    use Buffer as B;
    use Operand::{Buffer as Buf, F32, I32, Weight};
    let page_stride = I32((step.max_context as usize / PAGE) as i32);
    let scores_stride = I32((step.max_context as usize / COMPRESS_RATIO) as i32);
    let mut ops = Vec::new();
    let launch = |ops: &mut Vec<Op>, kernel, n, args: Vec<Operand>| {
        ops.push(Op::Launch {
            kernel,
            m,
            b,
            n,
            args,
        })
    };
    let gemm = |ops: &mut Vec<Op>, input, weight, output, n: usize, k: usize| {
        let args = vec![
            Buf(input),
            Weight(weight),
            Buf(output),
            I32(m as i32),
            I32(n as i32),
            I32(k as i32),
        ];
        ops.push(Op::Launch {
            kernel: "bf16_gemm",
            m,
            b: m,
            n: n as u32,
            args,
        })
    };
    gemm(
        &mut ops,
        B::AttnInput,
        "self_attn.qkv_index_proj.weight",
        B::Qkv,
        model.qsa_qkv_index_rows(),
        model.hidden_size,
    );
    let paged = [Buf(B::PageTable), page_stride.clone()];
    let mut args = vec![
        Buf(B::Qkv),
        Weight("self_attn.q_norm.weight"),
        Weight("self_attn.k_norm.weight"),
        Buf(B::CosSin),
        Buf(B::Positions),
        Buf(B::TokenRequest),
    ];
    args.extend(paged.clone());
    args.extend([
        Buf(B::Query),
        Buf(B::KeyCache),
        Buf(B::ValueCache),
        F32(RMS_EPS),
    ]);
    launch(&mut ops, "qsa_qk_norm_rope_cache", 1, args);
    let mut args = vec![
        Buf(B::Qkv),
        Weight("self_attn.indexer.q_layernorm.weight"),
        Weight("self_attn.indexer.k_layernorm.weight"),
        Buf(B::CosSin),
        Buf(B::Positions),
        Buf(B::TokenRequest),
        Buf(B::QueryStart),
        Buf(B::RequestSlot),
    ];
    args.extend(paged.clone());
    args.extend([
        Buf(B::IndexQuery),
        Buf(B::Ring),
        Buf(B::Compressed),
        F32(RMS_EPS),
    ]);
    launch(&mut ops, "qsa_index_prep", 1, args);
    if step.prefill {
        let args = vec![
            Buf(B::Qkv),
            Buf(B::Positions),
            Buf(B::TokenRequest),
            Buf(B::RequestSlot),
            Buf(B::Ring),
        ];
        launch(&mut ops, "qsa_index_ring_write", 1, args);
    }
    let max_visible = (step.max_position + 1) / COMPRESS_RATIO as u32;
    // Rows within the budget select every block without reading scores.
    if max_visible as usize > BLOCK_TOPK {
        let mut args = vec![Buf(B::IndexQuery), Buf(B::Compressed)];
        args.extend(paged.clone());
        args.extend([
            Buf(B::Positions),
            Buf(B::TokenRequest),
            Buf(B::Scores),
            scores_stride.clone(),
        ]);
        // Graphed decode keeps a bucketed launch shape so buckets do not
        // churn every four positions. Other steps launch only visible tiles.
        let score_rows = if coarse_buckets {
            score_rows_coarse(max_visible, step.max_context, step.cuda_graph, step.prefill)
        } else if fast_decode {
            score_rows_fast(max_visible, step.max_context, step.cuda_graph, step.prefill)
        } else if step.cuda_graph && !step.prefill {
            step.max_context / COMPRESS_RATIO as u32
        } else {
            max_visible
        };
        launch(&mut ops, "qsa_index_scores", score_rows, args);
    }
    let args = vec![
        Buf(B::Scores),
        scores_stride,
        Buf(B::Positions),
        Buf(B::Selection),
        Buf(B::SelectScratch),
        I32(select_scratch_stride(step.max_context as usize) as i32),
    ];
    launch(&mut ops, "qsa_select", 1, args);
    let mut attention = vec![
        Buf(B::Query),
        Buf(B::Qkv),
        Buf(B::KeyCache),
        Buf(B::ValueCache),
        Buf(B::Selection),
    ];
    attention.extend(paged);
    attention.extend([
        Buf(B::TokenRequest),
        Buf(B::Gated),
        Buf(B::PartialOut),
        Buf(B::PartialLse),
        I32(step.splits as i32),
        F32((HEAD_DIM as f32).sqrt().recip()),
    ]);
    if step.splits == 1 {
        launch(&mut ops, "qsa_attention", 1, attention);
    } else {
        launch(&mut ops, "qsa_attention_split", step.splits, attention);
        let args = vec![
            Buf(B::PartialOut),
            Buf(B::PartialLse),
            Buf(B::Qkv),
            Buf(B::Gated),
            I32(step.splits as i32),
        ];
        launch(&mut ops, "qsa_attention_merge", 1, args);
    }
    gemm(
        &mut ops,
        B::Gated,
        "self_attn.o_proj.weight",
        B::AttnOutput,
        model.hidden_size,
        model.qsa_attention_width(),
    );
    Ok(ops)
}

/// The ordered launches and copies of one QSA layer step.
pub fn plan(step: &QsaStep) -> Result<Vec<Op>, ExecutorError> {
    let attention = attention_ops(step)?;
    let (m, b) = (step.tokens, step.requests);
    use Buffer as B;
    use Operand::{Buffer as Buf, F32, I32, Weight};
    let mut ops = Vec::new();
    let launch = |ops: &mut Vec<Op>, kernel, n, args: Vec<Operand>| {
        ops.push(Op::Launch {
            kernel,
            m,
            b,
            n,
            args,
        })
    };
    let gemm = |ops: &mut Vec<Op>, input, weight, output, n: usize, k: usize| {
        let args = vec![
            Buf(input),
            Weight(weight),
            Buf(output),
            I32(m as i32),
            I32(n as i32),
            I32(k as i32),
        ];
        ops.push(Op::Launch {
            kernel: "bf16_gemm",
            m,
            b: m,
            n: n as u32,
            args,
        })
    };
    let mix = |ops: &mut Vec<Op>, role: &str, streams, output, injection| {
        let [norm, down, up] = if role == "attn" {
            [
                "attn_hyper_connection.hc_norm.weight",
                "attn_hyper_connection.input_mix_weight_down_block_inject.weight",
                "attn_hyper_connection.input_mix_weight_up.weight",
            ]
        } else {
            [
                "mlp_hyper_connection.hc_norm.weight",
                "mlp_hyper_connection.input_mix_weight_down_block_inject.weight",
                "mlp_hyper_connection.input_mix_weight_up.weight",
            ]
        };
        let args = vec![Buf(streams), Weight(norm), Buf(B::Normed), F32(RMS_EPS)];
        launch(ops, "hc_gemma_rms_norm", 1, args);
        gemm(
            ops,
            B::Normed,
            down,
            B::DownProjection,
            DOWN_INJECT_ROWS,
            HC_STREAMS * HIDDEN_SIZE,
        );
        for token in 0..m as usize {
            ops.push(Op::Copy {
                source: B::DownProjection,
                source_offset: token * DOWN_INJECT_ROWS,
                destination: B::Lowrank,
                destination_offset: token * LOWRANK,
                len: LOWRANK,
            });
            ops.push(Op::Copy {
                source: B::DownProjection,
                source_offset: token * DOWN_INJECT_ROWS + LOWRANK,
                destination: injection,
                destination_offset: token * HC_STREAMS,
                len: HC_STREAMS,
            });
        }
        launch(
            ops,
            "hc_lowrank_silu",
            1,
            vec![Buf(B::Lowrank), Buf(B::Lowrank)],
        );
        gemm(
            ops,
            B::Lowrank,
            up,
            B::Gates,
            HC_STREAMS * HIDDEN_SIZE,
            LOWRANK,
        );
        let args = vec![Buf(B::Normed), Buf(B::Gates), Buf(output)];
        launch(ops, "hc_gated_mix", 1, args);
    };

    let entry = vec![
        Buf(B::Inputs),
        Buf(B::EntryBlock),
        Buf(B::EntryInjection),
        Buf(B::HasEntry),
        Buf(B::StreamsA),
    ];
    launch(&mut ops, "hc_combine", 1, entry);
    mix(
        &mut ops,
        "attn",
        B::StreamsA,
        B::AttnInput,
        B::AttnInjection,
    );

    ops.extend(attention);
    let args = vec![
        Buf(B::StreamsA),
        Buf(B::AttnOutput),
        Buf(B::AttnInjection),
        Buf(B::Ones),
        Buf(B::StreamsB),
    ];
    launch(&mut ops, "hc_combine", 1, args);
    mix(&mut ops, "mlp", B::StreamsB, B::MlpInput, B::MlpInjection);
    gemm(
        &mut ops,
        B::MlpInput,
        "mlp.gate.weight",
        B::RouterLogits,
        EXPERTS,
        HIDDEN_SIZE,
    );
    let args = vec![
        Buf(B::RouterLogits),
        Buf(B::RouterIds),
        Buf(B::RouterWeights),
    ];
    launch(&mut ops, "router_top10", 1, args);
    let args = vec![
        Buf(B::MlpInput),
        Weight("mlp.experts.w13_weight"),
        Weight("mlp.experts.w13_weight_scale"),
        Weight("mlp.experts.w13_weight_scale_2"),
        Buf(B::RouterIds),
        Buf(B::ExpertAct),
    ];
    launch(&mut ops, "nvfp4_gate_up", 1, args);
    let args = vec![
        Buf(B::ExpertAct),
        Weight("mlp.experts.w2_weight"),
        Weight("mlp.experts.w2_weight_scale"),
        Weight("mlp.experts.w2_weight_scale_2"),
        Buf(B::RouterWeights),
        Buf(B::RouterIds),
        Buf(B::ExpertPartial),
    ];
    launch(&mut ops, "nvfp4_down", 1, args);
    gemm(
        &mut ops,
        B::MlpInput,
        "mlp.shared_expert.gate_up_proj.weight",
        B::SharedGateUp,
        2 * INTERMEDIATE,
        HIDDEN_SIZE,
    );
    launch(
        &mut ops,
        "silu_and_mul",
        1,
        vec![Buf(B::SharedGateUp), Buf(B::SharedHidden)],
    );
    gemm(
        &mut ops,
        B::SharedHidden,
        "mlp.shared_expert.down_proj.weight",
        B::SharedOutput,
        HIDDEN_SIZE,
        INTERMEDIATE,
    );
    gemm(
        &mut ops,
        B::MlpInput,
        "mlp.shared_expert_gate.weight",
        B::SharedGate,
        1,
        HIDDEN_SIZE,
    );
    let args = vec![
        Buf(B::ExpertPartial),
        Buf(B::SharedOutput),
        Buf(B::SharedGate),
        Buf(B::PendingBlock),
    ];
    launch(&mut ops, "moe_reduce_shared_gate", 1, args);
    Ok(ops)
}

#[cfg(test)]
mod tests;
