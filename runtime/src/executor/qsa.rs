//! The attention section of a QSA decoder-layer step as an ordered launch plan
//! (docs/kernels-qsa.md).
//!
//! The range executor runs its own HC/MoE launches and interprets [`attention_ops`], resolving
//! each [`Buffer`] to executor-owned scratch, metadata and per-slot caches.

use super::{ExecutorError, MAX_REQUESTS, QwenModelSpec, RMS_EPS};

#[cfg(test)]
pub const NUM_HEADS: usize = 24;
pub const KV_HEADS: usize = 2;
pub const HEAD_DIM: usize = 256;
pub const INDEX_HEADS: usize = 4;
pub const INDEX_DIM: usize = 128;
#[cfg(test)]
pub const QKV_INDEX_ROWS: usize =
    2 * NUM_HEADS * HEAD_DIM + 2 * KV_HEADS * HEAD_DIM + (INDEX_HEADS + 1) * INDEX_DIM;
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
    AttnInput,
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

/// One kernel launch.
#[derive(Clone, Debug, PartialEq)]
pub struct Op {
    pub kernel: &'static str,
    pub m: u32,
    pub b: u32,
    pub n: u32,
    pub args: Vec<Operand>,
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
/// according to the split partitioning versus `default_splits_for_sms`.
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
    Direct = 1,
    Snapshot = 2,
    Prefill = 3,
}

impl RingMode {
    pub(super) fn for_step(prefill: bool, extended: bool) -> Self {
        if prefill {
            Self::Prefill
        } else if extended {
            Self::Snapshot
        } else {
            Self::Direct
        }
    }
}

/// The exact selector launch shape.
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
pub(crate) fn attention_ops(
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
        ops.push(Op {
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
        ops.push(Op {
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

#[cfg(test)]
mod tests;
