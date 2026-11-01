//! One QSA decoder-layer decode step as an ordered launch plan (docs/kernels-qsa.md).
//!
//! Self-contained so a layer-range step can call it: [`plan`] is pure, [`QsaLayer`] owns the
//! layer's uploaded weights, kernels and scratch, and [`QsaLayer::enqueue`] issues the plan on a
//! stream. The caller stages per-step metadata (positions, token-to-request, query starts, request
//! slots, page tables, HC inputs) into [`QsaScratch`] and owns page allocation.

use std::collections::HashMap;
use std::path::Path;

use super::abi::expected_arguments;
use super::grid::GridVariables;
use super::manifest::{KernelManifest, KernelSpec};
use super::{ExecutorError, HC_STREAMS, HIDDEN_SIZE, MAX_REQUESTS, MAX_TOKENS, RMS_EPS};
use super::{TensorBuffer, upload_tensor};
use crate::cuda::{Context, DeviceBuffer, KernelArg, LaunchConfig, Module, Stream};
use crate::execution_package::{ExecutionPackage, ExecutionShape, sha256};
use crate::reference::qsa::{ROPE_THETA, ROTARY_DIM, rope_cos_sin};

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
const STEP_TOKENS: usize = MAX_REQUESTS * MAX_TOKENS;
const LOWRANK: usize = 320;
const DOWN_INJECT_ROWS: usize = 336;
const EXPERTS: usize = 512;
const TOP_K: usize = 10;
const INTERMEDIATE: usize = 640;
const ATTENTION_TILE: usize = 32;

pub(crate) const QSA_KERNEL_NAMES: [&str; 7] = [
    "qsa_qk_norm_rope_cache",
    "qsa_index_prep",
    "qsa_index_scores",
    "qsa_select",
    "qsa_attention",
    "qsa_attention_split",
    "qsa_attention_merge",
];

/// Layer-0 kernels a QSA layer reuses for HC, dense GEMMs and the MoE.
const REUSED_KERNEL_NAMES: [&str; 10] = [
    "hc_combine",
    "hc_gemma_rms_norm",
    "bf16_gemm",
    "hc_lowrank_silu",
    "hc_gated_mix",
    "router_top10",
    "nvfp4_gate_up",
    "nvfp4_down",
    "silu_and_mul",
    "moe_reduce_shared_gate",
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
        "qsa_index_scores" => Some(SCORES),
        "qsa_select" => Some(SELECT),
        "qsa_attention" | "qsa_attention_split" => Some(ATTENTION),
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
    /// Attention split-K factor; [`default_splits`] picks one.
    pub splits: u32,
}

/// Split the attention so a small batch still fills the GPU; untuned heuristic (docs/kernels-qsa.md).
pub fn default_splits(tokens: u32, max_position: u32) -> u32 {
    let tiles = (max_position as usize + 1)
        .min(SELECTION_STRIDE - 1)
        .div_ceil(ATTENTION_TILE) as u32;
    let programs = tokens * KV_HEADS as u32;
    128_u32.div_ceil(programs).clamp(1, MAX_SPLITS.min(tiles))
}

fn invalid(reason: &str) -> ExecutorError {
    ExecutorError::InvalidBatch(reason.to_owned())
}

/// The ordered launches and copies of one QSA layer step.
pub fn plan(step: &QsaStep) -> Result<Vec<Op>, ExecutorError> {
    let (m, b) = (step.tokens, step.requests);
    if !(1..=MAX_REQUESTS as u32).contains(&b) || m < b || m > b * MAX_TOKENS as u32 {
        return Err(invalid("a QSA step needs 1..=16 requests of 1..=5 tokens"));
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

    gemm(
        &mut ops,
        B::AttnInput,
        "self_attn.qkv_index_proj.weight",
        B::Qkv,
        QKV_INDEX_ROWS,
        HIDDEN_SIZE,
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
        launch(&mut ops, "qsa_index_scores", max_visible, args);
    }
    let args = vec![
        Buf(B::Scores),
        scores_stride,
        Buf(B::Positions),
        Buf(B::Selection),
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
        HIDDEN_SIZE,
        ATTENTION_WIDTH,
    );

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

/// Scratch, metadata and cache buffers for one QSA layer at `max_context` positions per request.
/// Outputs of a step: `StreamsB` (streams), `PendingBlock` and `MlpInjection` (pending for the
/// next layer). Caches: `KeyCache`/`ValueCache` `[pages, PAGE, KV_HEADS, HEAD_DIM]`, `Compressed`
/// `[pages, PAGE / COMPRESS_RATIO, INDEX_DIM]`, `Ring` `[slots, RING, INDEX_DIM]`.
pub struct QsaScratch<'ctx> {
    bf16: HashMap<Buffer, DeviceBuffer<'ctx, u16>>,
    i32: HashMap<Buffer, DeviceBuffer<'ctx, i32>>,
    f32: HashMap<Buffer, DeviceBuffer<'ctx, f32>>,
}

impl<'ctx> QsaScratch<'ctx> {
    pub fn new(
        ctx: &'ctx Context,
        max_context: usize,
        pages: usize,
    ) -> Result<Self, ExecutorError> {
        use Buffer as B;
        let t = STEP_TOKENS;
        let width = HC_STREAMS * HIDDEN_SIZE;
        let bf16 = [
            (B::Inputs, t * width),
            (B::EntryBlock, t * HIDDEN_SIZE),
            (B::EntryInjection, t * HC_STREAMS),
            (B::StreamsA, t * width),
            (B::StreamsB, t * width),
            (B::Normed, t * width),
            (B::DownProjection, t * DOWN_INJECT_ROWS),
            (B::Lowrank, t * LOWRANK),
            (B::Gates, t * width),
            (B::AttnInput, t * HIDDEN_SIZE),
            (B::MlpInput, t * HIDDEN_SIZE),
            (B::AttnInjection, t * HC_STREAMS),
            (B::MlpInjection, t * HC_STREAMS),
            (B::Qkv, t * QKV_INDEX_ROWS),
            (B::Query, t * ATTENTION_WIDTH),
            (B::IndexQuery, t * INDEX_HEADS * INDEX_DIM),
            (B::Gated, t * ATTENTION_WIDTH),
            (B::AttnOutput, t * HIDDEN_SIZE),
            (B::RouterLogits, t * EXPERTS),
            (B::ExpertAct, t * TOP_K * INTERMEDIATE),
            (B::ExpertPartial, t * TOP_K * HIDDEN_SIZE),
            (B::SharedGateUp, t * 2 * INTERMEDIATE),
            (B::SharedHidden, t * INTERMEDIATE),
            (B::SharedOutput, t * HIDDEN_SIZE),
            (B::SharedGate, t),
            (B::PendingBlock, t * HIDDEN_SIZE),
            (B::CosSin, max_context * ROTARY_DIM),
            (B::KeyCache, pages * PAGE * KV_HEADS * HEAD_DIM),
            (B::ValueCache, pages * PAGE * KV_HEADS * HEAD_DIM),
            (B::Ring, MAX_REQUESTS * RING * INDEX_DIM),
            (B::Compressed, pages * PAGE / COMPRESS_RATIO * INDEX_DIM),
        ];
        let i32 = [
            (B::HasEntry, t),
            (B::Ones, t),
            (B::RouterIds, t * TOP_K),
            (B::Selection, t * SELECTION_STRIDE),
            (B::Positions, t),
            (B::TokenRequest, t),
            (B::QueryStart, MAX_REQUESTS + 1),
            (B::RequestSlot, MAX_REQUESTS),
            (B::PageTable, MAX_REQUESTS * max_context / PAGE),
        ];
        let f32 = [
            (B::RouterWeights, t * TOP_K),
            (B::Scores, t * max_context / COMPRESS_RATIO),
            (B::PartialOut, t * MAX_SPLITS as usize * ATTENTION_WIDTH),
            (B::PartialLse, t * MAX_SPLITS as usize * NUM_HEADS),
        ];
        let mut scratch = Self {
            bf16: HashMap::new(),
            i32: HashMap::new(),
            f32: HashMap::new(),
        };
        for (buffer, len) in bf16 {
            scratch.bf16.insert(buffer, ctx.allocate(len)?);
        }
        for (buffer, len) in i32 {
            scratch.i32.insert(buffer, ctx.allocate(len)?);
        }
        for (buffer, len) in f32 {
            scratch.f32.insert(buffer, ctx.allocate(len)?);
        }
        Ok(scratch)
    }

    pub fn bf16(&self, buffer: Buffer) -> Option<&DeviceBuffer<'ctx, u16>> {
        self.bf16.get(&buffer)
    }

    pub fn i32(&self, buffer: Buffer) -> Option<&DeviceBuffer<'ctx, i32>> {
        self.i32.get(&buffer)
    }

    fn arg(&self, buffer: Buffer) -> KernelArg<'ctx, '_> {
        if let Some(device) = self.bf16.get(&buffer) {
            device.as_arg()
        } else if let Some(device) = self.i32.get(&buffer) {
            device.as_arg()
        } else {
            self.f32[&buffer].as_arg()
        }
    }
}

/// A QSA layer's uploaded weights, verified kernels and scratch.
pub struct QsaLayer<'ctx> {
    prefix: String,
    tensors: HashMap<String, TensorBuffer<'ctx>>,
    modules: HashMap<String, Module<'ctx>>,
    kernels: HashMap<String, (String, KernelSpec)>,
    pub scratch: QsaScratch<'ctx>,
}

impl<'ctx> QsaLayer<'ctx> {
    /// `layer0_kernels` supplies the reused HC/GEMM/MoE builds; `qsa_kernels` is a
    /// `tools/build_kernels.py --set qsa` directory.
    pub fn load(
        ctx: &'ctx Context,
        stream: &Stream<'ctx>,
        package: ExecutionPackage<'_>,
        layer0_kernels: &Path,
        qsa_kernels: &Path,
        max_context: usize,
        pages: usize,
    ) -> Result<Self, ExecutorError> {
        let package = package.validate()?;
        let ExecutionShape::QsaDecode(shape) = package.manifest().shape else {
            return Err(ExecutorError::InvalidPackage(
                "not a qsa_decode package".to_owned(),
            ));
        };
        if max_context == 0 || !max_context.is_multiple_of(PAGE) {
            return Err(ExecutorError::InvalidPackage(
                "max_context must be a page multiple".to_owned(),
            ));
        }
        let mut tensors = HashMap::new();
        let mut copies = Vec::new();
        for descriptor in &package.manifest().tensors {
            let (_, bytes) = package.tensor(&descriptor.name).expect("validated tensor");
            upload_tensor(ctx, stream, descriptor, bytes, &mut tensors, &mut copies)?;
        }
        if let Some(last) = copies.last() {
            last.synchronize()?;
        }
        let mut layer = Self {
            prefix: format!("layers.{}.", shape.layer_index),
            tensors,
            modules: HashMap::new(),
            kernels: HashMap::new(),
            scratch: QsaScratch::new(ctx, max_context, pages)?,
        };
        // The reference's BF16 table, so native and reference RoPE use identical cos/sin.
        let mut table = ctx.allocate_pinned::<u16>(max_context * ROTARY_DIM)?;
        for (position, row) in table
            .as_mut_slice()?
            .as_chunks_mut::<ROTARY_DIM>()
            .0
            .iter_mut()
            .enumerate()
        {
            let (cos, sin) = rope_cos_sin(position, ROTARY_DIM, ROPE_THETA);
            for (target, value) in row.iter_mut().zip(cos.iter().chain(&sin)) {
                *target = (value.to_bits() >> 16) as u16;
            }
        }
        let cos_sin = layer
            .scratch
            .bf16(Buffer::CosSin)
            .expect("RoPE table buffer");
        stream
            .copy_from_host_async(&table, cos_sin)?
            .synchronize()?;
        layer.load_kernels(ctx, layer0_kernels, &REUSED_KERNEL_NAMES, true)?;
        layer.load_kernels(ctx, qsa_kernels, &QSA_KERNEL_NAMES, false)?;
        Ok(layer)
    }

    fn load_kernels(
        &mut self,
        ctx: &'ctx Context,
        directory: &Path,
        names: &[&str],
        layer0: bool,
    ) -> Result<(), ExecutorError> {
        let path = directory.join("manifest.json");
        let text = std::fs::read_to_string(&path).map_err(|source| ExecutorError::Io {
            path: path.clone(),
            source,
        })?;
        let manifest = if layer0 {
            KernelManifest::parse(&text)?
        } else {
            KernelManifest::parse_any(&text)?
        };
        for name in names {
            let spec = manifest
                .kernels
                .iter()
                .find(|spec| spec.name == *name)
                .ok_or_else(|| ExecutorError::Manifest(format!("missing kernel {name}")))?;
            let expected = if layer0 {
                expected_arguments(name)
            } else {
                qsa_expected_arguments(name)
            };
            let actual: Vec<_> = spec
                .arguments
                .iter()
                .map(|argument| (argument.name.as_str(), argument.argument_type.as_str()))
                .collect();
            if Some(actual.as_slice()) != expected {
                return Err(ExecutorError::KernelArgumentMismatch(spec.name.clone()));
            }
            let cubin = directory.join(&spec.cubin);
            let image = std::fs::read(&cubin).map_err(|source| ExecutorError::Io {
                path: cubin.clone(),
                source,
            })?;
            if sha256(&image).as_bytes() != &spec.sha256 {
                return Err(ExecutorError::KernelHashMismatch(spec.name.clone()));
            }
            let key = cubin.to_string_lossy().into_owned();
            if !self.modules.contains_key(&key) {
                self.modules.insert(key.clone(), ctx.load_module(&image)?);
            }
            self.modules[&key].get_function(&spec.entry_symbol)?;
            self.kernels.insert(spec.name.clone(), (key, spec.clone()));
        }
        Ok(())
    }

    /// Issue one step's plan; metadata and HC inputs must already be in `scratch`.
    pub fn enqueue(&self, stream: &Stream<'ctx>, step: &QsaStep) -> Result<(), ExecutorError> {
        for op in plan(step)? {
            match op {
                Op::Launch {
                    kernel,
                    m,
                    b,
                    n,
                    args,
                } => {
                    let (module, spec) = &self.kernels[kernel];
                    let mut values = Vec::with_capacity(args.len() + 2);
                    for operand in &args {
                        values.push(match operand {
                            Operand::Buffer(buffer) => self.scratch.arg(*buffer),
                            Operand::Weight(suffix) => {
                                let name = format!("{}{suffix}", self.prefix);
                                self.tensors
                                    .get(&name)
                                    .ok_or(ExecutorError::MissingTensor(name))?
                                    .as_arg()
                            }
                            Operand::I32(value) => (*value).into(),
                            Operand::F32(value) => (*value).into(),
                        });
                    }
                    // Triton's trailing global/profile scratch pointers; the manifests declare both unused.
                    values.extend([KernelArg::from(0u64), KernelArg::from(0u64)]);
                    let grid = spec.grid.evaluate(GridVariables { m, b, n })?;
                    let function = self.modules[module].get_function(&spec.entry_symbol)?;
                    let config = LaunchConfig::new(
                        grid,
                        [spec.num_warps * 32, 1, 1],
                        spec.shared_memory_bytes,
                    );
                    stream.launch(&function, config, &values)?;
                }
                Op::Copy {
                    source,
                    source_offset,
                    destination,
                    destination_offset,
                    len,
                } => {
                    let buffer = |buffer| self.scratch.bf16(buffer).expect("BF16 scratch buffer");
                    stream.copy_device_range(
                        buffer(source),
                        source_offset,
                        buffer(destination),
                        destination_offset,
                        len,
                    )?;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
