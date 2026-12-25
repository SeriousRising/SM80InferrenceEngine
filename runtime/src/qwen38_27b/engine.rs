//! Single-card SM80 native execution engine for `unsloth/Qwen3.8-27B-NVFP4`
//! (+ optional `z-lab/Qwen3.8-27B-DFlash2` W4G32 speculative drafter).
//!
//! Architecture:
//! - Target 27B hybrid dense backbone (`64L = 48 GDN + 16 Gated GQA`, `H=5120`, `I=17408`)
//! - FP8 (`F8_E4M3` + per-row BF16 scale) attention/GDN projections & `lm_head`
//! - NVFP4 (`U8` packed + `F8_E4M3` block-16 scale + pre-inverted `dequant_global_scale = 1/weight_global_scale`) dense MLP
//! - Prefill via `q38_nvfp4_direct_hmma_prefill` + `q38_fp8_dequant_bf16_2d` + `cuBLASLt` `Blas` + GDN/GQA prefill
//! - Decode `M=1` (`k=0`) and `M=8` DFlash2 verify + zero-replay GDN snapshot rollback with static CUDA Graph capture using device `d_pos`
//! - Optional `z-lab/Qwen3.8-27B-DFlash2` drafter quantized to W4G32 on load (`q38_quantize_bf16_to_w4g32`)

use std::cell::RefCell;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;
use std::time::Instant;

use crate::cuda::{
    Blas, CaptureMode, Context, DeviceBuffer, GraphExec, KernelArg, LaunchConfig, PinnedBuffer,
    Stream,
};
use crate::executor::marlin::MarlinNvfp4Repacker;
use crate::executor::marlin_dense::{
    MarlinDenseBackend, MarlinDenseTiles, Qwen38DenseMode, REPACKED_SUFFIX,
};
use crate::executor::marlin_fast::MarlinFastBackend;
use crate::executor::{DenseFormat, TensorBuffer};
pub use crate::nemochonk::engine::{resolve_thinking_budget, sample_logits_f32};

use super::config::{
    DFLASH2_NUM_TAPS, DFlash2Config, LayerKind, Qwen38Config, Qwen38Footprint, ShardedSafetensors,
};
use super::kernels::Qwen38Kernels;

const MAX_PREFILL_CHUNK: usize = 2048;
const BLAS_WORKSPACE_BYTES: usize = 32 * 1024 * 1024;
const BLAS_WORKSPACE_BYTES_80G: usize = 64 * 1024 * 1024;

/// Persistent 128-thread argmax/GEMV grid (`8` CTAs/SM): `592` on 74 SMs, `976` on 122 SMs, `1008` on 126 SMs.
pub(crate) fn q38_argmax_splits(sm_count: u32) -> u32 {
    sm_count.max(1).saturating_mul(8)
}

/// Persistent 128-thread GEMV grid cap (`8` CTAs/SM).
pub(crate) fn q38_persistent_grid_8(blocks: usize, sm_count: u32) -> u32 {
    (blocks as u32)
        .min(sm_count.max(1).saturating_mul(8))
        .max(1)
}

/// Persistent 256-thread dequant grid cap (`16` CTAs/SM = 2 full SM80 waves): `1184` on 74 SMs, `1952` on 122 SMs, `2016` on 126 SMs.
pub(crate) fn q38_persistent_grid_16(blocks: usize, sm_count: u32) -> u32 {
    (blocks as u32)
        .min(sm_count.max(1).saturating_mul(16))
        .max(1)
}

/// Dynamic Split-KV count for `q38_gqa_gated_decode` (`grid = [splits, hkv=4, 1]`, `47,872 B` SMEM).
/// Preserves `32` (`128` CTAs) on `<= 80`-SM GPUs and selects exact `2.0` CTAs/SM on
/// `108/122/126`-SM A100s (`54`/`61`/`63` splits = `216`/`244`/`252` CTAs, eliminating the 2x wave-2 tail!).
pub(crate) fn q38_gqa_decode_splits(sm_count: u32, hkv: u32) -> u32 {
    let sms = sm_count.max(1);
    let hkv = hkv.max(1);
    if sms <= 80 {
        32
    } else {
        (sms.saturating_mul(2) / hkv).clamp(32, 64)
    }
}

/// Block size for `q38_gdn_conv_step_multi` / `q38_gdn_prefill_conv_silu` (`10240` channels).
/// `256` (`40` CTAs) on `<= 79` SMs, `128` (`80` CTAs) on `80..=99` SMs, `64` (`160` CTAs) on `>= 100` SMs.
pub(crate) fn q38_gdn_conv_block_dim(sm_count: u32) -> u32 {
    if sm_count >= 100 {
        64
    } else if sm_count >= 80 {
        128
    } else {
        256
    }
}

/// Sub-tile Y grid for `q38_gdn_restore_snapshots_all` (`grid = [n_gdn_layers=48, sub_tiles, 1]`).
pub(crate) fn q38_gdn_restore_sub_tiles(sm_count: u32, n_gdn_layers: u32) -> u32 {
    if sm_count <= 80 {
        8
    } else {
        sm_count
            .saturating_mul(6)
            .div_ceil(n_gdn_layers.max(1))
            .clamp(8, 24)
    }
}
const DFLASH2_BLOCK_M: usize = 8;
const DFLASH2_DRAFT_K: usize = 7;

// Exact GEMM / GEMV launch geometry constants matching `qwen38_gemm_fp8_nvfp4.cu`.
const GEMV_BLOCK: u32 = 128;

fn profile_round_enabled() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| std::env::var("QWEN38_PROFILE").is_ok())
}

fn profile_decode_enabled() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| std::env::var("QWEN38_PROFILE_DECODE").is_ok())
}

fn marlin_dense_mode() -> Qwen38DenseMode {
    static MODE: OnceLock<Qwen38DenseMode> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("QWEN38_MARLIN_DENSE_MODE").as_deref() {
        Ok("sk4_all") => Qwen38DenseMode::Sk4All,
        Ok("streamk4") => Qwen38DenseMode::StreamK4,
        Ok("legacy") => Qwen38DenseMode::Legacy,
        _ => Qwen38DenseMode::Sk4Wide,
    })
}

fn marlin_nvfp4_use_dp_v2() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| {
        !matches!(
            std::env::var("QWEN38_MARLIN_NVFP4_MODE").as_deref(),
            Ok("streamk") | Ok("legacy")
        )
    })
}

#[derive(Clone, Debug)]
pub struct Qwen38EngineConfig {
    pub model_dir: PathBuf,
    pub dflash2_dir: Option<PathBuf>,
    pub kernels_dir: PathBuf,
    pub marlin_dense_dir: Option<PathBuf>,
    pub marlin_moe_dir: Option<PathBuf>,
    pub marlin_moe_fast_dir: Option<PathBuf>,
    pub cublaslt: Option<PathBuf>,
    pub device: i32,
    pub max_context: usize,
    pub use_cuda_graphs: bool,
}

#[derive(Clone, Debug)]
pub struct GenerateRequest {
    pub prompt_ids: Vec<i32>,
    pub eos_ids: Vec<i32>,
    pub think_open_id: Option<i32>,
    pub think_close_id: Option<i32>,
    pub prompt_opens_think: bool,
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub seed: u64,
    pub thinking_budget: Option<usize>,
    pub thinking_answer_reserve: Option<usize>,
    pub use_dflash2: bool,
    pub use_cuda_graphs: bool,
}

#[derive(Clone, Debug)]
pub struct GenerateStats {
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub decode_tok_s: f64,
    pub dflash2_accepted: usize,
    pub dflash2_proposed: usize,
    pub finish_reason: String,
}

/// Computes `dequant_global_scale` for an NVFP4 weight matrix.
///
/// - `weight_global_scale` (compressed-tensors / `unsloth/Qwen3.8-27B-NVFP4`):
///   stores the quantization scale, so `dequant_global_scale = 1.0f / raw_scale`.
/// - `weight_scale_2` (ModelOpt / `nvidia`/`RadixArk`):
///   already stores the dequant scale, so `dequant_global_scale = raw_scale`.
pub fn nvfp4_dequant_global_scale(is_weight_global_scale: bool, raw_scale: f32) -> Result<f32, String> {
    if !raw_scale.is_finite() || raw_scale <= 0.0 {
        return Err(format!("invalid NVFP4 global scale {raw_scale}"));
    }
    if is_weight_global_scale {
        Ok(1.0f32 / raw_scale)
    } else {
        Ok(raw_scale)
    }
}

/// Candidate tensor names for a checkpoint prefix (`model.language_model.` vs `model.`).
pub fn resolve_layer_prefix(reader: &ShardedSafetensors) -> &'static str {
    if reader.contains("model.language_model.embed_tokens.weight")
        || reader.contains("model.language_model.norm.weight")
    {
        "model.language_model"
    } else {
        "model"
    }
}

/// Resolves NVFP4 weight / scale / global-scale tensor names across `unsloth` (`weight_packed` +
/// `weight_global_scale`) and `nvidia`/`RadixArk` (`weight` + `weight_scale_2`) checkpoints.
pub fn resolve_nvfp4_tensor_names(
    reader: &ShardedSafetensors,
    base: &str,
) -> Result<(String, String, String, bool), String> {
    let w_name = reader.resolve_first(&[
        format!("{base}.weight_packed"),
        format!("{base}.weight"),
    ])?;
    let s_name = reader.resolve_first(&[format!("{base}.weight_scale")])?;
    let gs_candidates = [
        (format!("{base}.weight_global_scale"), true),
        (format!("{base}.weight_scale_2"), false),
    ];
    for (name, is_global_scale) in gs_candidates {
        if reader.contains(&name) {
            return Ok((w_name, s_name, name, is_global_scale));
        }
    }
    Err(format!(
        "missing NVFP4 global scale (`{base}.weight_global_scale` or `{base}.weight_scale_2`)"
    ))
}

struct MarlinU8Linear<'ctx> {
    weight: DeviceBuffer<'ctx, u8>,
    scales: DeviceBuffer<'ctx, u16>,
}

struct MarlinU4Linear<'ctx> {
    weight: DeviceBuffer<'ctx, u8>,
    scales: DeviceBuffer<'ctx, u16>,
    n: usize,
    k: usize,
}

struct MarlinNvfp4Matrix<'ctx> {
    weight: DeviceBuffer<'ctx, u8>,
    scales: DeviceBuffer<'ctx, u8>,
    global_scale: DeviceBuffer<'ctx, f32>,
}

enum MarlinNvfp4GateUp<'ctx> {
    FusedSwiglu(MarlinNvfp4Matrix<'ctx>),
    Separate {
        gate: MarlinNvfp4Matrix<'ctx>,
        up: MarlinNvfp4Matrix<'ctx>,
    },
}

struct MarlinNvfp4Mlp<'ctx> {
    gate_up: MarlinNvfp4GateUp<'ctx>,
    down: MarlinNvfp4Matrix<'ctx>,
}

/// Static 1-expert (`num_experts=1, top_k=1`) routing buffers for `marlin_nvfp4_fast` `m8` tiles.
/// Pre-allocated at load time so `M=1` and `M=8` CUDA Graphs capture with zero host syncs.
struct MarlinDenseRouting<'ctx> {
    sorted_token_ids: [DeviceBuffer<'ctx, i32>; DFLASH2_BLOCK_M],
    expert_ids: DeviceBuffer<'ctx, i32>,
    num_tokens_past_padded: DeviceBuffer<'ctx, i32>,
    topk_weights: DeviceBuffer<'ctx, f32>,
}

struct Fp8Linear<'ctx> {
    weight: DeviceBuffer<'ctx, u8>,
    scale: DeviceBuffer<'ctx, u16>,
    marlin_u8: Option<MarlinU8Linear<'ctx>>,
    n: usize,
    k: usize,
}

struct Nvfp4Linear<'ctx> {
    weight_packed: DeviceBuffer<'ctx, u8>,
    weight_scale: DeviceBuffer<'ctx, u8>,
    dequant_global_scale: f32,
}

struct W4g32Linear<'ctx> {
    weight_packed: DeviceBuffer<'ctx, u8>,
    weight_scale: DeviceBuffer<'ctx, u16>,
    n: usize,
    k: usize,
}

enum DFlash2Linear<'ctx> {
    W4g32(W4g32Linear<'ctx>),
    MarlinU4(MarlinU4Linear<'ctx>),
}

struct GdnLayerWeights<'ctx> {
    in_proj_qkv: Fp8Linear<'ctx>,
    in_proj_z: Fp8Linear<'ctx>,
    out_proj: Fp8Linear<'ctx>,
    /// Contiguous `[2 * hv, h]` BF16 concatenation of `[in_proj_a; in_proj_b]` (0 B extra VRAM).
    /// Enables single-launch `[96, 5120]` BF16 GEMV at `M=1` (-48 launches/tok, 2x CTAs).
    in_proj_ab: DeviceBuffer<'ctx, u16>,
    conv1d: DeviceBuffer<'ctx, u16>,
    norm: DeviceBuffer<'ctx, u16>,
    a_log: DeviceBuffer<'ctx, u16>,
    dt_bias: DeviceBuffer<'ctx, u16>,
}

struct GqaLayerWeights<'ctx> {
    q_proj: Fp8Linear<'ctx>,
    k_proj: Fp8Linear<'ctx>,
    v_proj: Fp8Linear<'ctx>,
    o_proj: Fp8Linear<'ctx>,
    q_norm: DeviceBuffer<'ctx, u16>,
    k_norm: DeviceBuffer<'ctx, u16>,
}

enum MixerWeights<'ctx> {
    Gdn(GdnLayerWeights<'ctx>),
    Gqa(GqaLayerWeights<'ctx>),
}

enum MlpWeights<'ctx> {
    Nvfp4 {
        gate_proj: Nvfp4Linear<'ctx>,
        up_proj: Nvfp4Linear<'ctx>,
        down_proj: Nvfp4Linear<'ctx>,
        marlin: Option<MarlinNvfp4Mlp<'ctx>>,
    },
    Fp8 {
        gate_proj: Fp8Linear<'ctx>,
        up_proj: Fp8Linear<'ctx>,
        down_proj: Fp8Linear<'ctx>,
    },
}

struct LayerWeights<'ctx> {
    input_layernorm: DeviceBuffer<'ctx, u16>,
    post_attention_layernorm: DeviceBuffer<'ctx, u16>,
    mixer: MixerWeights<'ctx>,
    mlp: MlpWeights<'ctx>,
    gdn_idx: Option<usize>,
    gqa_idx: Option<usize>,
}

struct GdnStateBufs<'ctx> {
    conv_state: DeviceBuffer<'ctx, u16>,
    ssm_state: DeviceBuffer<'ctx, f32>,
    snap_conv: Option<DeviceBuffer<'ctx, u16>>,
    snap_ssm: Option<DeviceBuffer<'ctx, f32>>,
}

struct GdnSnapPtrTables<'ctx> {
    snap_conv_ptrs: DeviceBuffer<'ctx, u64>,
    conv_ptrs: DeviceBuffer<'ctx, u64>,
    snap_ssm_ptrs: DeviceBuffer<'ctx, u64>,
    ssm_ptrs: DeviceBuffer<'ctx, u64>,
}

struct GqaStateBufs<'ctx> {
    k_cache: DeviceBuffer<'ctx, u16>,
    v_cache: DeviceBuffer<'ctx, u16>,
}

struct DFlash2ConvWeights<'ctx> {
    base_kernel: DeviceBuffer<'ctx, u16>,
    kernel_proj: DFlash2Linear<'ctx>,
}

struct DFlash2LayerWeights<'ctx> {
    input_layernorm: DeviceBuffer<'ctx, u16>,
    post_attention_layernorm: DeviceBuffer<'ctx, u16>,
    attn_conv: Option<DFlash2ConvWeights<'ctx>>,
    mlp_conv: Option<DFlash2ConvWeights<'ctx>>,
    q_proj: DFlash2Linear<'ctx>,
    k_proj: DFlash2Linear<'ctx>,
    v_proj: DFlash2Linear<'ctx>,
    o_proj: DFlash2Linear<'ctx>,
    q_norm: DeviceBuffer<'ctx, u16>,
    k_norm: DeviceBuffer<'ctx, u16>,
    gate_proj: DFlash2Linear<'ctx>,
    up_proj: DFlash2Linear<'ctx>,
    down_proj: DFlash2Linear<'ctx>,
}

struct DFlash2RingKv<'ctx> {
    k_ring: DeviceBuffer<'ctx, u16>,
    v_ring: DeviceBuffer<'ctx, u16>,
}

struct DFlash2State<'ctx> {
    cfg: DFlash2Config,
    fc: DFlash2Linear<'ctx>,
    hidden_norm: DeviceBuffer<'ctx, u16>,
    norm: DeviceBuffer<'ctx, u16>,
    draft_lm_head: W4g32Linear<'ctx>,
    layers: Vec<DFlash2LayerWeights<'ctx>>,
    ring_kv: Vec<DFlash2RingKv<'ctx>>,
    // Target hidden-state tap buffers [MAX_PREFILL_CHUNK, H] x 5
    taps: [DeviceBuffer<'ctx, u16>; DFLASH2_NUM_TAPS],
    // Working buffers for DFlash2 commit & M=8 block draft
    taps_concat: DeviceBuffer<'ctx, u16>,
    ctx_proj: DeviceBuffer<'ctx, u16>,
    ctx_norm: DeviceBuffer<'ctx, u16>,
    df_token_ids: DeviceBuffer<'ctx, i32>,
    df_hidden: DeviceBuffer<'ctx, u16>,
    df_norm: DeviceBuffer<'ctx, u16>,
    df_sub_in: DeviceBuffer<'ctx, u16>,
    df_conv_coef: DeviceBuffer<'ctx, u16>,
    df_q: DeviceBuffer<'ctx, u16>,
    df_k: DeviceBuffer<'ctx, u16>,
    df_v: DeviceBuffer<'ctx, u16>,
    df_q_rot: DeviceBuffer<'ctx, u16>,
    df_k_rot: DeviceBuffer<'ctx, u16>,
    df_attn_out: DeviceBuffer<'ctx, u16>,
    df_o: DeviceBuffer<'ctx, u16>,
    df_gate: DeviceBuffer<'ctx, u16>,
    df_up: DeviceBuffer<'ctx, u16>,
    d_ctx_len: DeviceBuffer<'ctx, i32>,
    host_df_tokens_pin: RefCell<PinnedBuffer<'ctx, i32>>,
    host_ctx_len_pin: RefCell<PinnedBuffer<'ctx, i32>>,
    ctx_len: usize,
}

struct Scratch<'ctx> {
    max_chunk: usize,
    blas_ws: DeviceBuffer<'ctx, u8>,
    fp8_deq: DeviceBuffer<'ctx, u16>,
    token_ids: DeviceBuffer<'ctx, i32>,
    hidden: DeviceBuffer<'ctx, u16>,
    normed: DeviceBuffer<'ctx, u16>,
    delta: DeviceBuffer<'ctx, u16>,
    // GDN scratch
    gdn_qkv: DeviceBuffer<'ctx, u16>,
    gdn_conv_out: DeviceBuffer<'ctx, u16>,
    gdn_z: DeviceBuffer<'ctx, u16>,
    gdn_a: DeviceBuffer<'ctx, u16>,
    gdn_b: DeviceBuffer<'ctx, u16>,
    gdn_y: DeviceBuffer<'ctx, u16>,
    // GQA scratch
    gqa_q_gate: DeviceBuffer<'ctx, u16>,
    gqa_k_in: DeviceBuffer<'ctx, u16>,
    gqa_v_in: DeviceBuffer<'ctx, u16>,
    gqa_q_out: DeviceBuffer<'ctx, u16>,
    gqa_gate_out: DeviceBuffer<'ctx, u16>,
    gqa_attn_out: DeviceBuffer<'ctx, u16>,
    gqa_split_m: DeviceBuffer<'ctx, f32>,
    gqa_split_l: DeviceBuffer<'ctx, f32>,
    gqa_split_o: DeviceBuffer<'ctx, f32>,
    num_gqa_splits: u32,
    // MLP scratch
    mlp_gate: DeviceBuffer<'ctx, u16>,
    mlp_up: DeviceBuffer<'ctx, u16>,
    // Logits & argmax
    final_row: DeviceBuffer<'ctx, u16>,
    logits_f32: DeviceBuffer<'ctx, f32>,
    argmax_vals: DeviceBuffer<'ctx, f32>,
    argmax_ids: DeviceBuffer<'ctx, i32>,
    num_argmax_splits: u32,
    barrier_cnt: DeviceBuffer<'ctx, i32>,
    argmax_out: DeviceBuffer<'ctx, i32>,
    // Static CUDA Graph scalars + pinned host staging
    d_pos: DeviceBuffer<'ctx, i32>,
    host_tokens_pin: RefCell<PinnedBuffer<'ctx, i32>>,
    host_pos_pin: RefCell<PinnedBuffer<'ctx, i32>>,
    host_argmax_pin: RefCell<PinnedBuffer<'ctx, i32>>,
    host_logits_pin: RefCell<PinnedBuffer<'ctx, f32>>,
}

pub struct Qwen38Engine<'ctx> {
    pub cfg: Qwen38Config,
    pub dflash2_cfg: Option<DFlash2Config>,
    pub footprint: Qwen38Footprint,
    pub max_context: usize,
    pub default_cuda_graphs: bool,
    pub load_time_s: f64,
    pub measured_vram_bytes: usize,
    sm_count: u32,
    stream: Stream<'ctx>,
    blas: Blas<'ctx>,
    kernels: Qwen38Kernels<'ctx>,
    marlin_dense: Option<MarlinDenseBackend<'ctx>>,
    marlin_nvfp4_repacker: Option<MarlinNvfp4Repacker<'ctx>>,
    marlin_nvfp4_fast: Option<MarlinFastBackend<'ctx>>,
    marlin_nvfp4_routing: Option<MarlinDenseRouting<'ctx>>,
    marlin_nvfp4_fused_swiglu: bool,
    dflash2_marlin_u4: bool,
    embed_tokens: DeviceBuffer<'ctx, u16>,
    final_norm: DeviceBuffer<'ctx, u16>,
    lm_head: Fp8Linear<'ctx>,
    layers: Vec<LayerWeights<'ctx>>,
    gdn_states: Vec<GdnStateBufs<'ctx>>,
    gdn_snap_tables: Option<GdnSnapPtrTables<'ctx>>,
    gqa_states: Vec<GqaStateBufs<'ctx>>,
    dflash2: Option<DFlash2State<'ctx>>,
    scratch: Scratch<'ctx>,
    // Lazily captured static CUDA Graphs using device `d_pos` / `d_ctx_len`
    graph_decode_m1_greedy: Option<GraphExec<'ctx>>,
    graph_decode_m1_logits: Option<GraphExec<'ctx>>,
    graph_verify_m8_greedy: Option<GraphExec<'ctx>>,
    graph_dflash2_draft_m8: Option<GraphExec<'ctx>>,
    seq_len: usize,
}

impl<'ctx> Qwen38Engine<'ctx> {
    fn upload_u8(
        ctx: &'ctx Context,
        stream: &Stream<'ctx>,
        data: &[u8],
        tag: &str,
    ) -> Result<DeviceBuffer<'ctx, u8>, String> {
        let buf = ctx
            .allocate::<u8>(data.len())
            .map_err(|e| format!("alloc u8 {tag}: {e}"))?;
        stream
            .copy_from_host_slice_at_async(data, &buf, 0)
            .map_err(|e| format!("htod u8 {tag}: {e}"))?;
        Ok(buf)
    }

    fn upload_u16(
        ctx: &'ctx Context,
        stream: &Stream<'ctx>,
        data: &[u16],
        tag: &str,
    ) -> Result<DeviceBuffer<'ctx, u16>, String> {
        let buf = ctx
            .allocate::<u16>(data.len())
            .map_err(|e| format!("alloc bf16 {tag}: {e}"))?;
        stream
            .copy_from_host_slice_at_async(data, &buf, 0)
            .map_err(|e| format!("htod bf16 {tag}: {e}"))?;
        Ok(buf)
    }

    fn upload_u64(
        ctx: &'ctx Context,
        stream: &Stream<'ctx>,
        data: &[u64],
        tag: &str,
    ) -> Result<DeviceBuffer<'ctx, u64>, String> {
        let buf = ctx
            .allocate::<u64>(data.len())
            .map_err(|e| format!("alloc u64 {tag}: {e}"))?;
        stream
            .copy_from_host_slice_at_async(data, &buf, 0)
            .map_err(|e| format!("htod u64 {tag}: {e}"))?;
        Ok(buf)
    }

    fn upload_i32(
        ctx: &'ctx Context,
        stream: &Stream<'ctx>,
        data: &[i32],
        tag: &str,
    ) -> Result<DeviceBuffer<'ctx, i32>, String> {
        let buf = ctx
            .allocate::<i32>(data.len())
            .map_err(|e| format!("alloc i32 {tag}: {e}"))?;
        stream
            .copy_from_host_slice_at_async(data, &buf, 0)
            .map_err(|e| format!("htod i32 {tag}: {e}"))?;
        Ok(buf)
    }

    fn upload_f32(
        ctx: &'ctx Context,
        stream: &Stream<'ctx>,
        data: &[f32],
        tag: &str,
    ) -> Result<DeviceBuffer<'ctx, f32>, String> {
        let buf = ctx
            .allocate::<f32>(data.len())
            .map_err(|e| format!("alloc f32 {tag}: {e}"))?;
        stream
            .copy_from_host_slice_at_async(data, &buf, 0)
            .map_err(|e| format!("htod f32 {tag}: {e}"))?;
        Ok(buf)
    }

    fn build_marlin_dense_routing(
        ctx: &'ctx Context,
        stream: &Stream<'ctx>,
    ) -> Result<MarlinDenseRouting<'ctx>, String> {
        let mut sorted_vec = Vec::with_capacity(DFLASH2_BLOCK_M);
        for m in 1..=DFLASH2_BLOCK_M {
            let mut ids = [m as i32; DFLASH2_BLOCK_M];
            for (i, slot) in ids.iter_mut().take(m).enumerate() {
                *slot = i as i32;
            }
            sorted_vec.push(Self::upload_i32(
                ctx,
                stream,
                &ids,
                &format!("marlin_sorted_ids_m{m}"),
            )?);
        }
        let sorted_token_ids: [DeviceBuffer<'ctx, i32>; DFLASH2_BLOCK_M] = sorted_vec
            .try_into()
            .map_err(|_| "failed to build Marlin sorted_token_ids array".to_owned())?;
        let expert_ids = Self::upload_i32(ctx, stream, &[0, 0, 0, 0], "marlin_expert_ids")?;
        let num_tokens_past_padded = Self::upload_i32(
            ctx,
            stream,
            &[DFLASH2_BLOCK_M as i32],
            "marlin_num_tokens_past_padded",
        )?;
        let topk_weights = Self::upload_f32(
            ctx,
            stream,
            &[1.0f32; DFLASH2_BLOCK_M],
            "marlin_topk_weights",
        )?;
        Ok(MarlinDenseRouting {
            sorted_token_ids,
            expert_ids,
            num_tokens_past_padded,
            topk_weights,
        })
    }

    fn repack_fp8_to_marlin_u8(
        ctx: &'ctx Context,
        kernels: &Qwen38Kernels<'ctx>,
        stream: &Stream<'ctx>,
        dense: &MarlinDenseBackend<'ctx>,
        weight: &DeviceBuffer<'ctx, u8>,
        scale: &DeviceBuffer<'ctx, u16>,
        n: usize,
        k: usize,
        tag: &str,
    ) -> Result<MarlinU8Linear<'ctx>, String> {
        let tmp_bf16 = ctx
            .allocate::<u16>(n * k)
            .map_err(|e| format!("alloc marlin_u8 dequant tmp {tag}: {e}"))?;
        let deq_ctas = q38_persistent_grid_16((n * (k / 8)).div_ceil(256), ctx.sm_count());
        stream
            .launch(
                &kernels.fp8_dequant_bf16_2d,
                LaunchConfig::new([deq_ctas, 1, 1], [256, 1, 1], 0),
                &[
                    weight.as_arg(),
                    scale.as_arg(),
                    tmp_bf16.as_arg(),
                    KernelArg::from(n as i32),
                    KernelArg::from(k as i32),
                ],
            )
            .map_err(|e| format!("q38_fp8_dequant_bf16_2d for marlin_u8 {tag}: {e}"))?;
        let mut staging: HashMap<String, TensorBuffer<'ctx>> = HashMap::new();
        dense
            .quantize_and_repack_bf16_tensor(stream, &mut staging, &tmp_bf16, "w", "s", n, k)
            .map_err(|e| format!("marlin_dense repack {tag}: {e}"))?;
        let m_weight = match staging.remove(&format!("w{REPACKED_SUFFIX}")) {
            Some(TensorBuffer::U8(buf)) => buf,
            _ => return Err(format!("marlin_dense missing repacked weight for {tag}")),
        };
        let m_scales = match staging.remove(&format!("s{REPACKED_SUFFIX}")) {
            Some(TensorBuffer::Bf16(buf)) => buf,
            _ => return Err(format!("marlin_dense missing repacked scales for {tag}")),
        };
        Ok(MarlinU8Linear {
            weight: m_weight,
            scales: m_scales,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn load_fp8_linear(
        ctx: &'ctx Context,
        kernels: &Qwen38Kernels<'ctx>,
        stream: &Stream<'ctx>,
        reader: &ShardedSafetensors,
        marlin_dense: Option<&MarlinDenseBackend<'ctx>>,
        base: &str,
        expected_n: usize,
        expected_k: usize,
    ) -> Result<Fp8Linear<'ctx>, String> {
        let w_name = format!("{base}.weight");
        let s_name = format!("{base}.weight_scale");
        let (w_meta, w_bytes) = reader.read_u8_or_fp8(&w_name)?;
        if w_bytes.len() != expected_n * expected_k {
            return Err(format!(
                "FP8 weight {w_name} bytes {} != {expected_n}*{expected_k} (shape {:?})",
                w_bytes.len(),
                w_meta.shape
            ));
        }
        let (_, mut s_bf16) = reader.read_bf16_flex(&s_name)?;
        if s_bf16.len() == 1 {
            // Broadcast scalar scale into per-row scale if a checkpoint uses per-tensor FP8 scale
            s_bf16 = vec![s_bf16[0]; expected_n];
        } else if s_bf16.len() != expected_n {
            return Err(format!(
                "FP8 scale {s_name} len {} != {expected_n}",
                s_bf16.len()
            ));
        }
        let weight = Self::upload_u8(ctx, stream, &w_bytes, &w_name)?;
        let scale = Self::upload_u16(ctx, stream, &s_bf16, &s_name)?;
        let marlin_u8 = match marlin_dense {
            Some(dense) if expected_n.is_multiple_of(128) && expected_k.is_multiple_of(128) => {
                Some(Self::repack_fp8_to_marlin_u8(
                    ctx,
                    kernels,
                    stream,
                    dense,
                    &weight,
                    &scale,
                    expected_n,
                    expected_k,
                    base,
                )?)
            }
            _ => None,
        };
        Ok(Fp8Linear {
            weight,
            scale,
            marlin_u8,
            n: expected_n,
            k: expected_k,
        })
    }

    fn load_nvfp4_linear(
        ctx: &'ctx Context,
        stream: &Stream<'ctx>,
        reader: &ShardedSafetensors,
        base: &str,
        expected_n: usize,
        expected_k: usize,
    ) -> Result<Nvfp4Linear<'ctx>, String> {
        let (w_name, s_name, gs_name, is_global_scale) =
            resolve_nvfp4_tensor_names(reader, base)?;
        let (_, w_bytes) = reader.read_u8_or_fp8(&w_name)?;
        let expected_w_bytes = expected_n * (expected_k / 2);
        if w_bytes.len() != expected_w_bytes {
            return Err(format!(
                "NVFP4 weight {w_name} bytes {} != {expected_w_bytes}",
                w_bytes.len()
            ));
        }
        let (_, s_bytes) = reader.read_u8_or_fp8(&s_name)?;
        let expected_s_bytes = expected_n * (expected_k / 16);
        if s_bytes.len() != expected_s_bytes {
            return Err(format!(
                "NVFP4 scale {s_name} bytes {} != {expected_s_bytes}",
                s_bytes.len()
            ));
        }
        let raw_gs = reader.read_f32_scalar(&gs_name)?;
        let dequant_global_scale = nvfp4_dequant_global_scale(is_global_scale, raw_gs)?;
        let weight_packed = Self::upload_u8(ctx, stream, &w_bytes, &w_name)?;
        let weight_scale = Self::upload_u8(ctx, stream, &s_bytes, &s_name)?;
        Ok(Nvfp4Linear {
            weight_packed,
            weight_scale,
            dequant_global_scale,
        })
    }

    fn quantize_bf16_buf_to_w4g32(
        ctx: &'ctx Context,
        kernels: &Qwen38Kernels<'ctx>,
        stream: &Stream<'ctx>,
        src_bf16: &DeviceBuffer<'ctx, u16>,
        n: usize,
        k: usize,
        tag: &str,
    ) -> Result<W4g32Linear<'ctx>, String> {
        if k % 32 != 0 {
            return Err(format!("W4G32 requires k % 32 == 0 for {tag}, got {k}"));
        }
        let weight_packed = ctx
            .allocate::<u8>(n * (k / 2))
            .map_err(|e| format!("alloc w4g32 packed {tag}: {e}"))?;
        let weight_scale = ctx
            .allocate::<u16>(n * (k / 32))
            .map_err(|e| format!("alloc w4g32 scale {tag}: {e}"))?;
        stream
            .launch(
                &kernels.quantize_bf16_to_w4g32,
                LaunchConfig::new([n as u32, 1, 1], [256, 1, 1], 0),
                &[
                    src_bf16.as_arg(),
                    weight_packed.as_arg(),
                    weight_scale.as_arg(),
                    KernelArg::from(n as i32),
                    KernelArg::from(k as i32),
                ],
            )
            .map_err(|e| format!("q38_quantize_bf16_to_w4g32 {tag}: {e}"))?;
        stream.synchronize().map_err(|e| e.to_string())?;
        Ok(W4g32Linear {
            weight_packed,
            weight_scale,
            n,
            k,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn load_bf16_as_dflash2_linear(
        ctx: &'ctx Context,
        kernels: &Qwen38Kernels<'ctx>,
        stream: &Stream<'ctx>,
        reader: &ShardedSafetensors,
        marlin_u4: Option<&MarlinDenseBackend<'ctx>>,
        name: &str,
        expected_n: usize,
        expected_k: usize,
    ) -> Result<DFlash2Linear<'ctx>, String> {
        let (_, bf16) = reader.read_bf16_flex(name)?;
        if bf16.len() != expected_n * expected_k {
            return Err(format!(
                "DFlash2 BF16 tensor {name} elems {} != {expected_n}*{expected_k}",
                bf16.len()
            ));
        }
        let tmp = Self::upload_u16(ctx, stream, &bf16, name)?;
        if let Some(dense) = marlin_u4
            && expected_n.is_multiple_of(128)
            && expected_k.is_multiple_of(128)
        {
            let (weight, scales) = dense
                .quantize_u4(stream, &tmp, None, expected_n, expected_k)
                .map_err(|e| format!("marlin_dense quantize_u4 {name}: {e}"))?;
            return Ok(DFlash2Linear::MarlinU4(MarlinU4Linear {
                weight,
                scales,
                n: expected_n,
                k: expected_k,
            }));
        }
        Ok(DFlash2Linear::W4g32(Self::quantize_bf16_buf_to_w4g32(
            ctx,
            kernels,
            stream,
            &tmp,
            expected_n,
            expected_k,
            name,
        )?))
    }

    fn load_bf16_as_w4g32(
        ctx: &'ctx Context,
        kernels: &Qwen38Kernels<'ctx>,
        stream: &Stream<'ctx>,
        reader: &ShardedSafetensors,
        name: &str,
        expected_n: usize,
        expected_k: usize,
    ) -> Result<W4g32Linear<'ctx>, String> {
        let (_, bf16) = reader.read_bf16_flex(name)?;
        if bf16.len() != expected_n * expected_k {
            return Err(format!(
                "DFlash2 BF16 tensor {name} elems {} != {expected_n}*{expected_k}",
                bf16.len()
            ));
        }
        let tmp = Self::upload_u16(ctx, stream, &bf16, name)?;
        Self::quantize_bf16_buf_to_w4g32(ctx, kernels, stream, &tmp, expected_n, expected_k, name)
    }

    /// Loads `unsloth/Qwen3.8-27B-NVFP4` and optional `z-lab/Qwen3.8-27B-DFlash2` onto one SM80 GPU.
    pub fn load(ctx: &'ctx Context, ecfg: &Qwen38EngineConfig) -> Result<Self, String> {
        let t0 = Instant::now();
        let (free_before, _) = ctx.memory_info().map_err(|e| e.to_string())?;

        if ecfg.marlin_moe_dir.is_some() != ecfg.marlin_moe_fast_dir.is_some() {
            return Err(
                "--marlin-moe-dir and --marlin-moe-fast-dir must be provided together".to_owned(),
            );
        }

        let cfg = Qwen38Config::from_dir(&ecfg.model_dir)?;
        let dflash2_cfg = match &ecfg.dflash2_dir {
            Some(dir) => {
                let df = DFlash2Config::from_dir(dir)?;
                df.validate_against(&cfg)?;
                Some(df)
            }
            None => None,
        };
        let footprint = cfg.estimate_footprint(ecfg.max_context, dflash2_cfg.as_ref());

        let stream = ctx.stream().map_err(|e| e.to_string())?;
        let blas = Blas::new(ctx, ecfg.cublaslt.as_deref()).map_err(|e| e.to_string())?;
        let kernels = Qwen38Kernels::load(ctx, &ecfg.kernels_dir)?;

        // Optional SM80 Marlin Dense backend (W8A16 for 64L FP8 projections + W4G128 for 5L DFlash2)
        let marlin_dense = match &ecfg.marlin_dense_dir {
            Some(dir) => {
                let caps = MarlinDenseBackend::probe_capabilities(dir)
                    .map_err(|e| format!("probe marlin_dense {}: {e}", dir.display()))?;
                if !caps.quantize_bf16_rows {
                    return Err(format!(
                        "marlin_dense pack {} is missing marlin_dense_quantize_bf16_rows",
                        dir.display()
                    ));
                }
                let load_w4 = dflash2_cfg.is_some() && caps.w4a16;
                let backend = MarlinDenseBackend::load_with_p1_options(
                    ctx,
                    &stream,
                    dir,
                    MarlinDenseTiles::Wide,
                    caps.fast_decode,
                    None,
                    false,
                    caps.sk4_decode,
                    false,
                    false,
                    false,
                    0,
                    None,
                    load_w4,
                )
                .map_err(|e| format!("load marlin_dense {}: {e}", dir.display()))?;
                Some(backend)
            }
            None => None,
        };

        // Optional SM80 Marlin NVFP4 Fast backend (100% lossless NVFP4 56L dense MLP)
        let (marlin_nvfp4_repacker, marlin_nvfp4_fast, marlin_nvfp4_routing) =
            match (&ecfg.marlin_moe_dir, &ecfg.marlin_moe_fast_dir) {
                (Some(moe_dir), Some(fast_dir)) => {
                    let repacker = MarlinNvfp4Repacker::load(ctx, &stream, moe_dir)
                        .map_err(|e| format!("load marlin_moe {}: {e}", moe_dir.display()))?;
                    let mut fast = MarlinFastBackend::load(ctx, fast_dir, None)
                        .map_err(|e| format!("load marlin_moe_fast {}: {e}", fast_dir.display()))?;
                    fast.m8_grid4 = true;
                    fast.dp_v2 = fast.has_dp_v2() && marlin_nvfp4_use_dp_v2();
                    if repacker.has_dual_w13_global_scale() != fast.has_dual_w13_global_scale() {
                        return Err(format!(
                            "marlin_moe (dual_w13_global_scale={}) and marlin_moe_fast (dual_w13_global_scale={}) disagree; use matching kernel packs",
                            repacker.has_dual_w13_global_scale(),
                            fast.has_dual_w13_global_scale()
                        ));
                    }
                    let routing = Self::build_marlin_dense_routing(ctx, &stream)?;
                    (Some(repacker), Some(fast), Some(routing))
                }
                _ => (None, None, None),
            };
        let mut marlin_nvfp4_fused_swiglu = false;

        let reader = ShardedSafetensors::open(&ecfg.model_dir)?;
        let pfx = resolve_layer_prefix(&reader);

        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let v = cfg.vocab_size;

        // 1. Embeddings, final norm, and FP8 lm_head (keep lm_head on 99.95%-of-HBM q38_lm_head_fp8_argmax)
        let embed_name = format!("{pfx}.embed_tokens.weight");
        let (_, embed_bf16) = reader.read_bf16_flex(&embed_name)?;
        if embed_bf16.len() != v * h {
            return Err(format!(
                "{embed_name} len {} != {v}*{h}",
                embed_bf16.len()
            ));
        }
        let embed_tokens = Self::upload_u16(ctx, &stream, &embed_bf16, &embed_name)?;

        let norm_name = format!("{pfx}.norm.weight");
        let (_, norm_bf16) = reader.read_bf16_flex(&norm_name)?;
        if norm_bf16.len() != h {
            return Err(format!("{norm_name} len {} != {h}", norm_bf16.len()));
        }
        let final_norm = Self::upload_u16(ctx, &stream, &norm_bf16, &norm_name)?;

        let lm_head = Self::load_fp8_linear(ctx, &kernels, &stream, &reader, None, "lm_head", v, h)?;

        // 2. Load 64 hybrid layers (48 GDN + 16 Gated GQA + 56 NVFP4 MLPs + 8 FP8 MLPs)
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        let mut gdn_states = Vec::with_capacity(cfg.num_linear_layers());
        let mut gqa_states = Vec::with_capacity(cfg.num_full_attn_layers());

        let qkv_d = cfg.gdn_qkv_dim();
        let val_d = cfg.gdn_v_dim();
        let hv = cfg.linear_num_value_heads;
        let conv_k = cfg.linear_conv_kernel_dim;
        let gqa_q_out = cfg.gqa_q_proj_out_dim();
        let gqa_q_d = cfg.gqa_q_dim();
        let gqa_kv_d = cfg.gqa_kv_dim();
        let has_dflash2 = dflash2_cfg.is_some();

        for (i, &kind) in cfg.layer_types.iter().enumerate() {
            let lp = format!("{pfx}.layers.{i}");
            let (_, in_ln) = reader.read_bf16_flex(&format!("{lp}.input_layernorm.weight"))?;
            let (_, post_ln) =
                reader.read_bf16_flex(&format!("{lp}.post_attention_layernorm.weight"))?;
            let input_layernorm = Self::upload_u16(ctx, &stream, &in_ln, &format!("{lp}.in_ln"))?;
            let post_attention_layernorm =
                Self::upload_u16(ctx, &stream, &post_ln, &format!("{lp}.post_ln"))?;

            let (mixer, gdn_idx, gqa_idx) = match kind {
                LayerKind::LinearAttention => {
                    let la = format!("{lp}.linear_attn");
                    let in_proj_qkv = Self::load_fp8_linear(
                        ctx,
                        &kernels,
                        &stream,
                        &reader,
                        marlin_dense.as_ref(),
                        &format!("{la}.in_proj_qkv"),
                        qkv_d,
                        h,
                    )?;
                    let in_proj_z = Self::load_fp8_linear(
                        ctx,
                        &kernels,
                        &stream,
                        &reader,
                        marlin_dense.as_ref(),
                        &format!("{la}.in_proj_z"),
                        val_d,
                        h,
                    )?;
                    let out_proj = Self::load_fp8_linear(
                        ctx,
                        &kernels,
                        &stream,
                        &reader,
                        marlin_dense.as_ref(),
                        &format!("{la}.out_proj"),
                        h,
                        val_d,
                    )?;
                    let (_, a_w) = reader.read_bf16_flex(&format!("{la}.in_proj_a.weight"))?;
                    let (_, b_w) = reader.read_bf16_flex(&format!("{la}.in_proj_b.weight"))?;
                    let mut ab_w = Vec::with_capacity(a_w.len() + b_w.len());
                    ab_w.extend_from_slice(&a_w);
                    ab_w.extend_from_slice(&b_w);
                    let (_, c_w) = reader.read_bf16_flex(&format!("{la}.conv1d.weight"))?;
                    let (_, n_w) = reader.read_bf16_flex(&format!("{la}.norm.weight"))?;
                    // Handle A_log / dt_bias cleanly whether stored as BF16 or F32!
                    let (_, a_log_w) = reader.read_bf16_flex(&format!("{la}.A_log"))?;
                    let (_, dt_bias_w) = reader.read_bf16_flex(&format!("{la}.dt_bias"))?;

                    let gdn_w = GdnLayerWeights {
                        in_proj_qkv,
                        in_proj_z,
                        out_proj,
                        in_proj_ab: Self::upload_u16(ctx, &stream, &ab_w, &format!("{la}.ab"))?,
                        conv1d: Self::upload_u16(ctx, &stream, &c_w, &format!("{la}.conv1d"))?,
                        norm: Self::upload_u16(ctx, &stream, &n_w, &format!("{la}.norm"))?,
                        a_log: Self::upload_u16(ctx, &stream, &a_log_w, &format!("{la}.A_log"))?,
                        dt_bias: Self::upload_u16(ctx, &stream, &dt_bias_w, &format!("{la}.dt_bias"))?,
                    };

                    let conv_elems = qkv_d * (conv_k - 1);
                    let ssm_elems = hv * cfg.linear_value_head_dim * cfg.linear_key_head_dim;
                    let conv_state = ctx
                        .allocate::<u16>(conv_elems)
                        .map_err(|e| format!("alloc gdn conv_state L{i}: {e}"))?;
                    let ssm_state = ctx
                        .allocate::<f32>(ssm_elems)
                        .map_err(|e| format!("alloc gdn ssm_state L{i}: {e}"))?;
                    let (snap_conv, snap_ssm) = if has_dflash2 {
                        let sc = ctx
                            .allocate::<u16>(DFLASH2_BLOCK_M * conv_elems)
                            .map_err(|e| format!("alloc gdn snap_conv L{i}: {e}"))?;
                        let ss = ctx
                            .allocate::<f32>(DFLASH2_BLOCK_M * ssm_elems)
                            .map_err(|e| format!("alloc gdn snap_ssm L{i}: {e}"))?;
                        (Some(sc), Some(ss))
                    } else {
                        (None, None)
                    };
                    let idx = gdn_states.len();
                    gdn_states.push(GdnStateBufs {
                        conv_state,
                        ssm_state,
                        snap_conv,
                        snap_ssm,
                    });
                    (MixerWeights::Gdn(gdn_w), Some(idx), None)
                }
                LayerKind::FullAttention => {
                    let sa = format!("{lp}.self_attn");
                    let q_proj = Self::load_fp8_linear(
                        ctx,
                        &kernels,
                        &stream,
                        &reader,
                        marlin_dense.as_ref(),
                        &format!("{sa}.q_proj"),
                        gqa_q_out,
                        h,
                    )?;
                    let k_proj = Self::load_fp8_linear(
                        ctx,
                        &kernels,
                        &stream,
                        &reader,
                        marlin_dense.as_ref(),
                        &format!("{sa}.k_proj"),
                        gqa_kv_d,
                        h,
                    )?;
                    let v_proj = Self::load_fp8_linear(
                        ctx,
                        &kernels,
                        &stream,
                        &reader,
                        marlin_dense.as_ref(),
                        &format!("{sa}.v_proj"),
                        gqa_kv_d,
                        h,
                    )?;
                    let o_proj = Self::load_fp8_linear(
                        ctx,
                        &kernels,
                        &stream,
                        &reader,
                        marlin_dense.as_ref(),
                        &format!("{sa}.o_proj"),
                        h,
                        gqa_q_d,
                    )?;
                    let (_, qn) = reader.read_bf16_flex(&format!("{sa}.q_norm.weight"))?;
                    let (_, kn) = reader.read_bf16_flex(&format!("{sa}.k_norm.weight"))?;

                    let gqa_w = GqaLayerWeights {
                        q_proj,
                        k_proj,
                        v_proj,
                        o_proj,
                        q_norm: Self::upload_u16(ctx, &stream, &qn, &format!("{sa}.q_norm"))?,
                        k_norm: Self::upload_u16(ctx, &stream, &kn, &format!("{sa}.k_norm"))?,
                    };

                    let kv_elems = ecfg.max_context * gqa_kv_d;
                    let k_cache = ctx
                        .allocate::<u16>(kv_elems)
                        .map_err(|e| format!("alloc k_cache L{i}: {e}"))?;
                    let v_cache = ctx
                        .allocate::<u16>(kv_elems)
                        .map_err(|e| format!("alloc v_cache L{i}: {e}"))?;
                    let idx = gqa_states.len();
                    gqa_states.push(GqaStateBufs { k_cache, v_cache });
                    (MixerWeights::Gqa(gqa_w), None, Some(idx))
                }
            };

            let mp = format!("{lp}.mlp");
            let mlp = if reader.contains(&format!("{mp}.gate_proj.weight_global_scale"))
                || reader.contains(&format!("{mp}.gate_proj.weight_scale_2"))
            {
                let gate_proj =
                    Self::load_nvfp4_linear(ctx, &stream, &reader, &format!("{mp}.gate_proj"), inter, h)?;
                let up_proj =
                    Self::load_nvfp4_linear(ctx, &stream, &reader, &format!("{mp}.up_proj"), inter, h)?;
                let down_proj =
                    Self::load_nvfp4_linear(ctx, &stream, &reader, &format!("{mp}.down_proj"), h, inter)?;
                let marlin = match (&marlin_nvfp4_repacker, &marlin_nvfp4_fast) {
                    (Some(repacker), Some(fast))
                        if inter.is_multiple_of(64) && h.is_multiple_of(64) =>
                    {
                        let can_fuse = fast.has_interleaved_repack_kernels()
                            && fast.has_swiglu_kernels()
                            && (repacker.has_dual_w13_global_scale()
                                || (gate_proj.dequant_global_scale - up_proj.dequant_global_scale)
                                    .abs()
                                    <= 1e-12);
                        let gate_up = if can_fuse {
                            marlin_nvfp4_fused_swiglu = true;
                            let (weight, scales, global_scale) = repacker
                                .repack_gate_up_interleaved(
                                    &stream,
                                    fast,
                                    &gate_proj.weight_packed,
                                    &gate_proj.weight_scale,
                                    gate_proj.dequant_global_scale,
                                    &up_proj.weight_packed,
                                    &up_proj.weight_scale,
                                    up_proj.dequant_global_scale,
                                    inter,
                                    h,
                                )
                                .map_err(|e| format!("marlin nvfp4 repack w13 L{i}: {e}"))?;
                            MarlinNvfp4GateUp::FusedSwiglu(MarlinNvfp4Matrix {
                                weight,
                                scales,
                                global_scale,
                            })
                        } else {
                            let (gw, gs, ggs) = repacker
                                .repack_single(
                                    &stream,
                                    &gate_proj.weight_packed,
                                    &gate_proj.weight_scale,
                                    gate_proj.dequant_global_scale,
                                    inter,
                                    h,
                                )
                                .map_err(|e| format!("marlin nvfp4 repack gate L{i}: {e}"))?;
                            let (uw, us, ugs) = repacker
                                .repack_single(
                                    &stream,
                                    &up_proj.weight_packed,
                                    &up_proj.weight_scale,
                                    up_proj.dequant_global_scale,
                                    inter,
                                    h,
                                )
                                .map_err(|e| format!("marlin nvfp4 repack up L{i}: {e}"))?;
                            MarlinNvfp4GateUp::Separate {
                                gate: MarlinNvfp4Matrix {
                                    weight: gw,
                                    scales: gs,
                                    global_scale: ggs,
                                },
                                up: MarlinNvfp4Matrix {
                                    weight: uw,
                                    scales: us,
                                    global_scale: ugs,
                                },
                            }
                        };
                        let (dw, ds, dgs) = repacker
                            .repack_single(
                                &stream,
                                &down_proj.weight_packed,
                                &down_proj.weight_scale,
                                down_proj.dequant_global_scale,
                                h,
                                inter,
                            )
                            .map_err(|e| format!("marlin nvfp4 repack down L{i}: {e}"))?;
                        Some(MarlinNvfp4Mlp {
                            gate_up,
                            down: MarlinNvfp4Matrix {
                                weight: dw,
                                scales: ds,
                                global_scale: dgs,
                            },
                        })
                    }
                    _ => None,
                };
                MlpWeights::Nvfp4 {
                    gate_proj,
                    up_proj,
                    down_proj,
                    marlin,
                }
            } else {
                // Unsloth Dynamic V3.0 retains sensitive late-layer MLPs (e.g., layers 56..63) in per-row FP8.
                MlpWeights::Fp8 {
                    gate_proj: Self::load_fp8_linear(
                        ctx,
                        &kernels,
                        &stream,
                        &reader,
                        marlin_dense.as_ref(),
                        &format!("{mp}.gate_proj"),
                        inter,
                        h,
                    )?,
                    up_proj: Self::load_fp8_linear(
                        ctx,
                        &kernels,
                        &stream,
                        &reader,
                        marlin_dense.as_ref(),
                        &format!("{mp}.up_proj"),
                        inter,
                        h,
                    )?,
                    down_proj: Self::load_fp8_linear(
                        ctx,
                        &kernels,
                        &stream,
                        &reader,
                        marlin_dense.as_ref(),
                        &format!("{mp}.down_proj"),
                        h,
                        inter,
                    )?,
                }
            };

            layers.push(LayerWeights {
                input_layernorm,
                post_attention_layernorm,
                mixer,
                mlp,
                gdn_idx,
                gqa_idx,
            });
        }

        // Build GPU pointer tables for single-launch 48-layer GDN snapshot rollback
        let gdn_snap_tables = if has_dflash2 && !gdn_states.is_empty() {
            let mut snap_conv_ptrs = Vec::with_capacity(gdn_states.len());
            let mut conv_ptrs = Vec::with_capacity(gdn_states.len());
            let mut snap_ssm_ptrs = Vec::with_capacity(gdn_states.len());
            let mut ssm_ptrs = Vec::with_capacity(gdn_states.len());
            for st in &gdn_states {
                snap_conv_ptrs.push(st.snap_conv.as_ref().unwrap().raw_address());
                conv_ptrs.push(st.conv_state.raw_address());
                snap_ssm_ptrs.push(st.snap_ssm.as_ref().unwrap().raw_address());
                ssm_ptrs.push(st.ssm_state.raw_address());
            }
            Some(GdnSnapPtrTables {
                snap_conv_ptrs: Self::upload_u64(ctx, &stream, &snap_conv_ptrs, "snap_conv_ptrs")?,
                conv_ptrs: Self::upload_u64(ctx, &stream, &conv_ptrs, "conv_ptrs")?,
                snap_ssm_ptrs: Self::upload_u64(ctx, &stream, &snap_ssm_ptrs, "snap_ssm_ptrs")?,
                ssm_ptrs: Self::upload_u64(ctx, &stream, &ssm_ptrs, "ssm_ptrs")?,
            })
        } else {
            None
        };

        // 3. Allocate runtime scratch buffers
        let sm_count = ctx.sm_count();
        let num_gqa_splits = q38_gqa_decode_splits(sm_count, cfg.num_key_value_heads as u32);
        let num_argmax_splits = q38_argmax_splits(sm_count);
        let (_, total_vram_b) = ctx.memory_info().map_err(|e| e.to_string())?;
        let blas_ws_bytes = if total_vram_b >= 72usize * 1024 * 1024 * 1024 {
            BLAS_WORKSPACE_BYTES_80G
        } else {
            BLAS_WORKSPACE_BYTES
        };
        let max_fp8_deq_elems = gqa_q_out.max(qkv_d).max(val_d).max(inter) * h.max(val_d);
        let scratch = Scratch {
            max_chunk: MAX_PREFILL_CHUNK,
            blas_ws: ctx.allocate::<u8>(blas_ws_bytes).map_err(|e| e.to_string())?,
            fp8_deq: ctx.allocate::<u16>(max_fp8_deq_elems).map_err(|e| e.to_string())?,
            token_ids: ctx.allocate::<i32>(MAX_PREFILL_CHUNK).map_err(|e| e.to_string())?,
            hidden: ctx.allocate::<u16>(MAX_PREFILL_CHUNK * h).map_err(|e| e.to_string())?,
            normed: ctx.allocate::<u16>(MAX_PREFILL_CHUNK * h).map_err(|e| e.to_string())?,
            delta: ctx.allocate::<u16>(MAX_PREFILL_CHUNK * h).map_err(|e| e.to_string())?,
            gdn_qkv: ctx.allocate::<u16>(MAX_PREFILL_CHUNK * qkv_d).map_err(|e| e.to_string())?,
            gdn_conv_out: ctx.allocate::<u16>(MAX_PREFILL_CHUNK * qkv_d).map_err(|e| e.to_string())?,
            gdn_z: ctx.allocate::<u16>(MAX_PREFILL_CHUNK * val_d).map_err(|e| e.to_string())?,
            gdn_a: ctx.allocate::<u16>(MAX_PREFILL_CHUNK * hv).map_err(|e| e.to_string())?,
            gdn_b: ctx.allocate::<u16>(MAX_PREFILL_CHUNK * hv).map_err(|e| e.to_string())?,
            gdn_y: ctx.allocate::<u16>(MAX_PREFILL_CHUNK * val_d).map_err(|e| e.to_string())?,
            gqa_q_gate: ctx.allocate::<u16>(MAX_PREFILL_CHUNK * gqa_q_out).map_err(|e| e.to_string())?,
            gqa_k_in: ctx.allocate::<u16>(MAX_PREFILL_CHUNK * gqa_kv_d).map_err(|e| e.to_string())?,
            gqa_v_in: ctx.allocate::<u16>(MAX_PREFILL_CHUNK * gqa_kv_d).map_err(|e| e.to_string())?,
            gqa_q_out: ctx.allocate::<u16>(MAX_PREFILL_CHUNK * gqa_q_d).map_err(|e| e.to_string())?,
            gqa_gate_out: ctx.allocate::<u16>(MAX_PREFILL_CHUNK * gqa_q_d).map_err(|e| e.to_string())?,
            gqa_attn_out: ctx.allocate::<u16>(MAX_PREFILL_CHUNK * gqa_q_d).map_err(|e| e.to_string())?,
            gqa_split_m: ctx
                .allocate::<f32>(DFLASH2_BLOCK_M * cfg.num_attention_heads * num_gqa_splits as usize)
                .map_err(|e| e.to_string())?,
            gqa_split_l: ctx
                .allocate::<f32>(DFLASH2_BLOCK_M * cfg.num_attention_heads * num_gqa_splits as usize)
                .map_err(|e| e.to_string())?,
            gqa_split_o: ctx
                .allocate::<f32>(
                    DFLASH2_BLOCK_M * cfg.num_attention_heads * num_gqa_splits as usize * cfg.head_dim,
                )
                .map_err(|e| e.to_string())?,
            num_gqa_splits,
            mlp_gate: ctx.allocate::<u16>(MAX_PREFILL_CHUNK * inter).map_err(|e| e.to_string())?,
            mlp_up: ctx.allocate::<u16>(MAX_PREFILL_CHUNK * inter).map_err(|e| e.to_string())?,
            final_row: ctx.allocate::<u16>(DFLASH2_BLOCK_M * h).map_err(|e| e.to_string())?,
            logits_f32: ctx.allocate::<f32>(v).map_err(|e| e.to_string())?,
            argmax_vals: ctx
                .allocate::<f32>(DFLASH2_BLOCK_M * num_argmax_splits as usize)
                .map_err(|e| e.to_string())?,
            argmax_ids: ctx
                .allocate::<i32>(DFLASH2_BLOCK_M * num_argmax_splits as usize)
                .map_err(|e| e.to_string())?,
            num_argmax_splits,
            barrier_cnt: ctx.allocate::<i32>(DFLASH2_BLOCK_M).map_err(|e| e.to_string())?,
            argmax_out: ctx.allocate::<i32>(DFLASH2_BLOCK_M).map_err(|e| e.to_string())?,
            d_pos: ctx.allocate::<i32>(1).map_err(|e| e.to_string())?,
            host_tokens_pin: RefCell::new(
                ctx.allocate_pinned::<i32>(DFLASH2_BLOCK_M).map_err(|e| e.to_string())?,
            ),
            host_pos_pin: RefCell::new(ctx.allocate_pinned::<i32>(1).map_err(|e| e.to_string())?),
            host_argmax_pin: RefCell::new(
                ctx.allocate_pinned::<i32>(DFLASH2_BLOCK_M).map_err(|e| e.to_string())?,
            ),
            host_logits_pin: RefCell::new(ctx.allocate_pinned::<f32>(v).map_err(|e| e.to_string())?),
        };
        stream.memset_zero(&scratch.barrier_cnt).map_err(|e| e.to_string())?;
        // Pre-warm cuBLASLt BF16 plan for M=8 GDN `in_proj_a`/`in_proj_b` [8, 48, 5120] before CUDA Graph capture.
        if let Some(MixerWeights::Gdn(gdn)) = layers.first().map(|l| &l.mixer) {
            blas.gemm_bf16_with_offsets(
                &stream,
                &scratch.blas_ws,
                &scratch.normed,
                &gdn.in_proj_ab,
                &scratch.gdn_a,
                [0, 0],
                DFLASH2_BLOCK_M as u32,
                hv as u32,
                h as u32,
            )
            .map_err(|e| format!("prewarm cuBLASLt bf16 ab m8: {e}"))?;
        }

        // 4. Optional `z-lab/Qwen3.8-27B-DFlash2` drafter (Marlin W4G128 when --marlin-dense-dir has W4, else W4G32)
        let dflash2_marlin_u4_backend = marlin_dense.as_ref().filter(|d| d.has_u4());
        let dflash2_marlin_u4 = dflash2_cfg.is_some() && dflash2_marlin_u4_backend.is_some();
        let dflash2 = match (&ecfg.dflash2_dir, &dflash2_cfg) {
            (Some(df_dir), Some(df_cfg)) => Some(Self::load_dflash2(
                ctx,
                &kernels,
                &stream,
                dflash2_marlin_u4_backend,
                df_dir,
                df_cfg,
                &lm_head,
            )?),
            _ => None,
        };

        stream.synchronize().map_err(|e| e.to_string())?;
        let (free_after, _) = ctx.memory_info().map_err(|e| e.to_string())?;
        let measured_vram_bytes = free_before.saturating_sub(free_after);

        Ok(Self {
            cfg,
            dflash2_cfg,
            footprint,
            max_context: ecfg.max_context,
            default_cuda_graphs: ecfg.use_cuda_graphs,
            load_time_s: t0.elapsed().as_secs_f64(),
            measured_vram_bytes,
            sm_count,
            stream,
            blas,
            kernels,
            marlin_dense,
            marlin_nvfp4_repacker,
            marlin_nvfp4_fast,
            marlin_nvfp4_routing,
            marlin_nvfp4_fused_swiglu,
            dflash2_marlin_u4,
            embed_tokens,
            final_norm,
            lm_head,
            layers,
            gdn_states,
            gdn_snap_tables,
            gqa_states,
            dflash2,
            scratch,
            graph_decode_m1_greedy: None,
            graph_decode_m1_logits: None,
            graph_verify_m8_greedy: None,
            graph_dflash2_draft_m8: None,
            seq_len: 0,
        })
    }

    fn load_dflash2(
        ctx: &'ctx Context,
        kernels: &Qwen38Kernels<'ctx>,
        stream: &Stream<'ctx>,
        marlin_u4: Option<&MarlinDenseBackend<'ctx>>,
        df_dir: &PathBuf,
        df_cfg: &DFlash2Config,
        target_lm_head: &Fp8Linear<'ctx>,
    ) -> Result<DFlash2State<'ctx>, String> {
        let reader = ShardedSafetensors::open(df_dir)?;
        let h = df_cfg.hidden_size;
        let inter = df_cfg.intermediate_size;
        let q_d = df_cfg.q_dim();
        let kv_d = df_cfg.kv_dim();
        let coef_d = df_cfg.conv_coef_dim();

        let fc_name = reader.resolve_first(&["fc.weight".to_owned(), "model.fc.weight".to_owned()])?;
        let fc = Self::load_bf16_as_dflash2_linear(
            ctx,
            kernels,
            stream,
            &reader,
            marlin_u4,
            &fc_name,
            h,
            DFLASH2_NUM_TAPS * h,
        )?;
        let hnorm_name = reader.resolve_first(&[
            "hidden_norm.weight".to_owned(),
            "model.hidden_norm.weight".to_owned(),
        ])?;
        let (_, hn) = reader.read_bf16_flex(&hnorm_name)?;
        let hidden_norm = Self::upload_u16(ctx, stream, &hn, &hnorm_name)?;

        let norm_name = reader.resolve_first(&["norm.weight".to_owned(), "model.norm.weight".to_owned()])?;
        let (_, nw) = reader.read_bf16_flex(&norm_name)?;
        let norm = Self::upload_u16(ctx, stream, &nw, &norm_name)?;

        // Build W4G32 draft lm_head (either from dflash2 checkpoint if present, or dequant+quantize target FP8 lm_head!)
        let draft_lm_head = if reader.contains("lm_head.weight") {
            Self::load_bf16_as_w4g32(
                ctx,
                kernels,
                stream,
                &reader,
                "lm_head.weight",
                target_lm_head.n,
                h,
            )?
        } else {
            // Chunked FP8 -> BF16 -> W4G32 conversion of target lm_head (uses only 16K-row temp BF16 buffer = 160 MiB!)
            let v = target_lm_head.n;
            let weight_packed = ctx
                .allocate::<u8>(v * (h / 2))
                .map_err(|e| format!("alloc draft lm_head packed: {e}"))?;
            let weight_scale = ctx
                .allocate::<u16>(v * (h / 32))
                .map_err(|e| format!("alloc draft lm_head scale: {e}"))?;
            let chunk_rows = 16_384usize.min(v);
            let tmp_bf16 = ctx
                .allocate::<u16>(chunk_rows * h)
                .map_err(|e| format!("alloc draft lm_head tmp: {e}"))?;
            let mut r0 = 0usize;
            while r0 < v {
                let rows = (v - r0).min(chunk_rows);
                stream
                    .launch(
                        &kernels.fp8_dequant_bf16_2d,
                        LaunchConfig::new([(h / 8).div_ceil(256) as u32, rows as u32, 1], [256, 1, 1], 0),
                        &[
                            target_lm_head.weight.as_arg_at(r0 * h).map_err(|e| e.to_string())?,
                            target_lm_head.scale.as_arg_at(r0).map_err(|e| e.to_string())?,
                            tmp_bf16.as_arg(),
                            KernelArg::from(rows as i32),
                            KernelArg::from(h as i32),
                        ],
                    )
                    .map_err(|e| format!("dequant target lm_head chunk: {e}"))?;
                stream
                    .launch(
                        &kernels.quantize_bf16_to_w4g32,
                        LaunchConfig::new([rows as u32, 1, 1], [256, 1, 1], 0),
                        &[
                            tmp_bf16.as_arg(),
                            weight_packed.as_arg_at(r0 * (h / 2)).map_err(|e| e.to_string())?,
                            weight_scale.as_arg_at(r0 * (h / 32)).map_err(|e| e.to_string())?,
                            KernelArg::from(rows as i32),
                            KernelArg::from(h as i32),
                        ],
                    )
                    .map_err(|e| format!("quantize draft lm_head chunk: {e}"))?;
                r0 += rows;
            }
            stream.synchronize().map_err(|e| e.to_string())?;
            W4g32Linear {
                weight_packed,
                weight_scale,
                n: v,
                k: h,
            }
        };

        let layer_pfx = if reader.contains("layers.0.input_layernorm.weight") {
            "layers"
        } else {
            "model.layers"
        };

        let mut layers = Vec::with_capacity(df_cfg.num_hidden_layers);
        let mut ring_kv = Vec::with_capacity(df_cfg.num_hidden_layers);
        for l in 0..df_cfg.num_hidden_layers {
            let lp = format!("{layer_pfx}.{l}");
            let (_, in_ln) = reader.read_bf16_flex(&format!("{lp}.input_layernorm.weight"))?;
            let (_, post_ln) =
                reader.read_bf16_flex(&format!("{lp}.post_attention_layernorm.weight"))?;

            let load_opt_conv = |sub: &str| -> Result<Option<DFlash2ConvWeights<'ctx>>, String> {
                let bk_name = format!("{lp}.{sub}.base_kernel");
                if !reader.contains(&bk_name) {
                    return Ok(None);
                }
                let (_, bk) = reader.read_bf16_flex(&bk_name)?;
                let kp_name = format!("{lp}.{sub}.kernel_projection.weight");
                let kernel_proj = Self::load_bf16_as_dflash2_linear(
                    ctx, kernels, stream, &reader, marlin_u4, &kp_name, coef_d, h,
                )?;
                Ok(Some(DFlash2ConvWeights {
                    base_kernel: Self::upload_u16(ctx, stream, &bk, &bk_name)?,
                    kernel_proj,
                }))
            };

            let attn_conv = load_opt_conv("attention_conv")?;
            let mlp_conv = load_opt_conv("mlp_conv")?;

            let sa = format!("{lp}.self_attn");
            let q_proj = Self::load_bf16_as_dflash2_linear(ctx, kernels, stream, &reader, marlin_u4, &format!("{sa}.q_proj.weight"), q_d, h)?;
            let k_proj = Self::load_bf16_as_dflash2_linear(ctx, kernels, stream, &reader, marlin_u4, &format!("{sa}.k_proj.weight"), kv_d, h)?;
            let v_proj = Self::load_bf16_as_dflash2_linear(ctx, kernels, stream, &reader, marlin_u4, &format!("{sa}.v_proj.weight"), kv_d, h)?;
            let o_proj = Self::load_bf16_as_dflash2_linear(ctx, kernels, stream, &reader, marlin_u4, &format!("{sa}.o_proj.weight"), h, q_d)?;
            let (_, qn) = reader.read_bf16_flex(&format!("{sa}.q_norm.weight"))?;
            let (_, kn) = reader.read_bf16_flex(&format!("{sa}.k_norm.weight"))?;

            let mp = format!("{lp}.mlp");
            let gate_proj = Self::load_bf16_as_dflash2_linear(ctx, kernels, stream, &reader, marlin_u4, &format!("{mp}.gate_proj.weight"), inter, h)?;
            let up_proj = Self::load_bf16_as_dflash2_linear(ctx, kernels, stream, &reader, marlin_u4, &format!("{mp}.up_proj.weight"), inter, h)?;
            let down_proj = Self::load_bf16_as_dflash2_linear(ctx, kernels, stream, &reader, marlin_u4, &format!("{mp}.down_proj.weight"), h, inter)?;

            layers.push(DFlash2LayerWeights {
                input_layernorm: Self::upload_u16(ctx, stream, &in_ln, &format!("{lp}.in_ln"))?,
                post_attention_layernorm: Self::upload_u16(ctx, stream, &post_ln, &format!("{lp}.post_ln"))?,
                attn_conv,
                mlp_conv,
                q_proj,
                k_proj,
                v_proj,
                o_proj,
                q_norm: Self::upload_u16(ctx, stream, &qn, &format!("{sa}.q_norm"))?,
                k_norm: Self::upload_u16(ctx, stream, &kn, &format!("{sa}.k_norm"))?,
                gate_proj,
                up_proj,
                down_proj,
            });

            let ring_elems = df_cfg.sliding_window * kv_d;
            ring_kv.push(DFlash2RingKv {
                k_ring: ctx.allocate::<u16>(ring_elems).map_err(|e| e.to_string())?,
                v_ring: ctx.allocate::<u16>(ring_elems).map_err(|e| e.to_string())?,
            });
        }

        let alloc_tap = || ctx.allocate::<u16>(MAX_PREFILL_CHUNK * h).map_err(|e| e.to_string());
        let taps = [alloc_tap()?, alloc_tap()?, alloc_tap()?, alloc_tap()?, alloc_tap()?];

        Ok(DFlash2State {
            cfg: df_cfg.clone(),
            fc,
            hidden_norm,
            norm,
            draft_lm_head,
            layers,
            ring_kv,
            taps,
            taps_concat: ctx
                .allocate::<u16>(MAX_PREFILL_CHUNK * DFLASH2_NUM_TAPS * h)
                .map_err(|e| e.to_string())?,
            ctx_proj: ctx.allocate::<u16>(MAX_PREFILL_CHUNK * h).map_err(|e| e.to_string())?,
            ctx_norm: ctx.allocate::<u16>(MAX_PREFILL_CHUNK * h).map_err(|e| e.to_string())?,
            df_token_ids: ctx.allocate::<i32>(DFLASH2_BLOCK_M).map_err(|e| e.to_string())?,
            df_hidden: ctx.allocate::<u16>(DFLASH2_BLOCK_M * h).map_err(|e| e.to_string())?,
            df_norm: ctx.allocate::<u16>(DFLASH2_BLOCK_M * h).map_err(|e| e.to_string())?,
            df_sub_in: ctx.allocate::<u16>(DFLASH2_BLOCK_M * h).map_err(|e| e.to_string())?,
            df_conv_coef: ctx
                .allocate::<u16>(DFLASH2_BLOCK_M * coef_d.max(16))
                .map_err(|e| e.to_string())?,
            df_q: ctx.allocate::<u16>(DFLASH2_BLOCK_M * q_d).map_err(|e| e.to_string())?,
            df_k: ctx.allocate::<u16>(MAX_PREFILL_CHUNK * kv_d).map_err(|e| e.to_string())?,
            df_v: ctx.allocate::<u16>(MAX_PREFILL_CHUNK * kv_d).map_err(|e| e.to_string())?,
            df_q_rot: ctx.allocate::<u16>(DFLASH2_BLOCK_M * q_d).map_err(|e| e.to_string())?,
            df_k_rot: ctx.allocate::<u16>(DFLASH2_BLOCK_M * kv_d).map_err(|e| e.to_string())?,
            df_attn_out: ctx.allocate::<u16>(DFLASH2_BLOCK_M * q_d).map_err(|e| e.to_string())?,
            df_o: ctx.allocate::<u16>(DFLASH2_BLOCK_M * h).map_err(|e| e.to_string())?,
            df_gate: ctx.allocate::<u16>(DFLASH2_BLOCK_M * inter).map_err(|e| e.to_string())?,
            df_up: ctx.allocate::<u16>(DFLASH2_BLOCK_M * inter).map_err(|e| e.to_string())?,
            d_ctx_len: ctx.allocate::<i32>(1).map_err(|e| e.to_string())?,
            host_df_tokens_pin: RefCell::new(
                ctx.allocate_pinned::<i32>(DFLASH2_BLOCK_M).map_err(|e| e.to_string())?,
            ),
            host_ctx_len_pin: RefCell::new(
                ctx.allocate_pinned::<i32>(1).map_err(|e| e.to_string())?,
            ),
            ctx_len: 0,
        })
    }

    pub fn has_dflash2(&self) -> bool {
        self.dflash2.is_some()
    }

    pub fn has_marlin_dense(&self) -> bool {
        self.marlin_dense.is_some()
    }

    pub fn has_marlin_nvfp4(&self) -> bool {
        self.marlin_nvfp4_repacker.is_some() && self.marlin_nvfp4_fast.is_some()
    }

    pub fn has_marlin_nvfp4_dual_scale(&self) -> bool {
        self.marlin_nvfp4_repacker
            .as_ref()
            .is_some_and(MarlinNvfp4Repacker::has_dual_w13_global_scale)
    }

    pub fn has_marlin_nvfp4_fused_swiglu(&self) -> bool {
        self.marlin_nvfp4_fused_swiglu
    }

    pub fn has_dflash2_marlin_u4(&self) -> bool {
        self.dflash2_marlin_u4
    }

    pub fn reset_sequence(&mut self) -> Result<(), String> {
        for st in &self.gdn_states {
            self.stream.memset_zero(&st.conv_state).map_err(|e| e.to_string())?;
            self.stream.memset_zero(&st.ssm_state).map_err(|e| e.to_string())?;
        }
        if let Some(df) = &mut self.dflash2 {
            df.ctx_len = 0;
        }
        self.seq_len = 0;
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Kernel Launch Helpers
    // -----------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn launch_marlin_dense_gemm(
        &self,
        dense: &MarlinDenseBackend<'ctx>,
        x: &DeviceBuffer<'ctx, u16>,
        weight: &DeviceBuffer<'ctx, u8>,
        scales: &DeviceBuffer<'ctx, u16>,
        format: DenseFormat,
        y: &DeviceBuffer<'ctx, u16>,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<(), String> {
        let (c_tmp_buf, locks_buf) = dense
            .workspace_buffers(false)
            .map_err(|e| format!("marlin_dense workspace: {e}"))?;
        let prob_m = m as u32;
        let prob_n = n as u32;
        let prob_k = k as u32;
        let blocks = match format {
            DenseFormat::W8a16 => dense.split(prob_m, prob_n),
            DenseFormat::W4a16 => dense.split_u4(prob_m, prob_n),
        };
        for (row_offset, rows) in blocks {
            let row_offset = row_offset as usize;
            let selected = match format {
                DenseFormat::W8a16 => dense
                    .select_for_qwen38_dense(rows, prob_n, prob_k, marlin_dense_mode())
                    .map_err(|e| format!("marlin_dense select W8: {e}"))?,
                DenseFormat::W4a16 => dense
                    .select_u4(rows, prob_n, prob_k)
                    .map_err(|e| format!("marlin_dense select W4: {e}"))?,
            };
            let arguments = [
                x.as_arg_at(row_offset * k).map_err(|e| e.to_string())?,
                weight.as_arg(),
                y.as_arg_at(row_offset * n).map_err(|e| e.to_string())?,
                c_tmp_buf.as_arg(),
                weight.as_arg(),
                c_tmp_buf.as_arg(),
                scales.as_arg(),
                c_tmp_buf.as_arg(),
                weight.as_arg(),
                KernelArg::from(rows as i32),
                KernelArg::from(prob_n as i32),
                KernelArg::from(prob_k as i32),
                KernelArg::from(prob_k as i32),
                locks_buf.as_arg(),
                KernelArg::from(0i32),
                KernelArg::from(0i32),
                KernelArg::from(1i32),
                KernelArg::from(selected.shared_memory as i32),
            ];
            let config = LaunchConfig::new(
                [selected.grid, 1, 1],
                [selected.spec.num_warps * 32, 1, 1],
                selected.shared_memory,
            );
            self.stream
                .launch(selected.function, config, &arguments)
                .map_err(|e| format!("marlin_dense {}: {e}", selected.spec.name))?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_marlin_nvfp4_gemm(
        &self,
        repacker: &MarlinNvfp4Repacker<'ctx>,
        fast: &MarlinFastBackend<'ctx>,
        routing: &MarlinDenseRouting<'ctx>,
        x: &DeviceBuffer<'ctx, u16>,
        mat: &MarlinNvfp4Matrix<'ctx>,
        y: &DeviceBuffer<'ctx, u16>,
        m: usize,
        prob_n: usize,
        prob_k: usize,
        fuse_swiglu: bool,
    ) -> Result<(), String> {
        let selected = fast
            .select_for_dense(m as u32, prob_n as u32, prob_k as u32, fuse_swiglu)
            .map_err(|e| format!("marlin_moe_fast select_for_dense: {e}"))?;
        // For fused uncapped SwiGLU, `a_scales` MUST be null (non-null signals softcap floats).
        let a_scales_arg: KernelArg<'ctx, '_> = if fuse_swiglu {
            KernelArg::from(0u64)
        } else {
            mat.global_scale.as_arg()
        };
        let arguments = [
            x.as_arg(),
            mat.weight.as_arg(),
            y.as_arg(),
            repacker.c_tmp_buffer().as_arg(),
            mat.weight.as_arg(),
            a_scales_arg,
            mat.scales.as_arg(),
            mat.global_scale.as_arg(),
            mat.weight.as_arg(),
            routing.sorted_token_ids[m - 1].as_arg(),
            routing.expert_ids.as_arg(),
            routing.num_tokens_past_padded.as_arg(),
            routing.topk_weights.as_arg(),
            KernelArg::from(1i32),
            KernelArg::from(0i32),
            KernelArg::from(m as i32),
            KernelArg::from(prob_n as i32),
            KernelArg::from(prob_k as i32),
            repacker.locks_buffer().as_arg(),
            KernelArg::from(0i32),
            KernelArg::from(0i32),
            KernelArg::from(1i32),
        ];
        let config = LaunchConfig::new(
            [selected.grid, 1, 1],
            [selected.spec.num_warps * 32, 1, 1],
            selected.shared_memory,
        );
        self.stream
            .launch(selected.function, config, &arguments)
            .map_err(|e| format!("marlin_moe_fast {}: {e}", selected.spec.name))
    }

    fn launch_fp8_linear(
        &self,
        x: &DeviceBuffer<'ctx, u16>,
        lin: &Fp8Linear<'ctx>,
        y: &DeviceBuffer<'ctx, u16>,
        m: usize,
        add_residual: bool,
    ) -> Result<(), String> {
        if m <= DFLASH2_BLOCK_M {
            if !add_residual
                && let (Some(dense), Some(m8)) = (&self.marlin_dense, &lin.marlin_u8)
            {
                return self.launch_marlin_dense_gemm(
                    dense,
                    x,
                    &m8.weight,
                    &m8.scales,
                    DenseFormat::W8a16,
                    y,
                    m,
                    lin.n,
                    lin.k,
                );
            }
            let gx = if m == 1 {
                q38_persistent_grid_8(lin.n.div_ceil(8), self.sm_count)
            } else {
                lin.n.div_ceil(16) as u32
            };
            self.stream
                .launch(
                    &self.kernels.fp8_gemv_bf16,
                    LaunchConfig::new(
                        [gx, 1, 1],
                        [GEMV_BLOCK, 1, 1],
                        0,
                    ),
                    &[
                        x.as_arg(),
                        lin.weight.as_arg(),
                        lin.scale.as_arg(),
                        y.as_arg(),
                        KernelArg::from(m as i32),
                        KernelArg::from(lin.n as i32),
                        KernelArg::from(lin.k as i32),
                        KernelArg::from(i32::from(add_residual)),
                    ],
                )
                .map_err(|e| format!("q38_fp8_gemv_bf16: {e}"))
        } else {
            // Prefill: 1D persistent 8-weight/thread FP8 -> BF16 dequant then cuBLASLt Tensor Core GEMM!
            let deq_ctas = q38_persistent_grid_16((lin.n * (lin.k / 8)).div_ceil(256), self.sm_count);
            self.stream
                .launch(
                    &self.kernels.fp8_dequant_bf16_2d,
                    LaunchConfig::new(
                        [deq_ctas, 1, 1],
                        [256, 1, 1],
                        0,
                    ),
                    &[
                        lin.weight.as_arg(),
                        lin.scale.as_arg(),
                        self.scratch.fp8_deq.as_arg(),
                        KernelArg::from(lin.n as i32),
                        KernelArg::from(lin.k as i32),
                    ],
                )
                .map_err(|e| format!("q38_fp8_dequant_bf16_2d: {e}"))?;
            self.blas
                .gemm_bf16(
                    &self.stream,
                    &self.scratch.blas_ws,
                    x,
                    &self.scratch.fp8_deq,
                    y,
                    m as u32,
                    lin.n as u32,
                    lin.k as u32,
                )
                .map_err(|e| format!("cuBLASLt gemm_bf16: {e}"))
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_bf16_linear_offset(
        &self,
        x: &DeviceBuffer<'ctx, u16>,
        w: &DeviceBuffer<'ctx, u16>,
        w_offset: usize,
        y: &DeviceBuffer<'ctx, u16>,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<(), String> {
        if m == 1 {
            self.stream
                .launch(
                    &self.kernels.bf16_gemv,
                    LaunchConfig::new(
                        [n.div_ceil(4) as u32, 1, 1],
                        [GEMV_BLOCK, 1, 1],
                        0,
                    ),
                    &[
                        x.as_arg(),
                        w.as_arg_at(w_offset).map_err(|e| e.to_string())?,
                        y.as_arg(),
                        KernelArg::from(m as i32),
                        KernelArg::from(n as i32),
                        KernelArg::from(k as i32),
                        KernelArg::from(0i32),
                    ],
                )
                .map_err(|e| format!("q38_bf16_gemv: {e}"))
        } else {
            self.blas
                .gemm_bf16_with_offsets(
                    &self.stream,
                    &self.scratch.blas_ws,
                    x,
                    w,
                    y,
                    [0, w_offset],
                    m as u32,
                    n as u32,
                    k as u32,
                )
                .map_err(|e| format!("cuBLASLt bf16 gemm: {e}"))
        }
    }

    fn log_marlin_dispatch_once(&self, m: usize) {
        static LOGGED: AtomicBool = AtomicBool::new(false);
        if m > DFLASH2_BLOCK_M || LOGGED.swap(true, Ordering::Relaxed) {
            return;
        }
        let m_u32 = m as u32;
        let h = self.cfg.hidden_size as u32;
        let inter = self.cfg.intermediate_size as u32;
        if let Some(dense) = &self.marlin_dense {
            let mode = marlin_dense_mode();
            let shapes = [
                ("gdn.qkv", self.cfg.gdn_qkv_dim() as u32, h),
                ("gdn.z", self.cfg.gdn_v_dim() as u32, h),
                ("gdn.out", h, self.cfg.gdn_v_dim() as u32),
                ("gqa.q", self.cfg.gqa_q_proj_out_dim() as u32, h),
                ("gqa.kv", self.cfg.gqa_kv_dim() as u32, h),
                ("gqa.o", h, self.cfg.gqa_q_dim() as u32),
                ("fp8.gu", inter, h),
                ("fp8.dn", h, inter),
            ];
            let mut parts = Vec::with_capacity(shapes.len());
            for (tag, n, k) in shapes {
                if let Ok(sel) = dense.select_for_qwen38_dense(m_u32, n, k, mode) {
                    parts.push(format!("{tag}={} (grid={}, smem={})", sel.spec.name, sel.grid, sel.shared_memory));
                }
            }
            eprintln!("[QWEN38_DISPATCH m={m} w8_mode={mode:?}] {}", parts.join(" | "));
        }
        if let Some(fast) = &self.marlin_nvfp4_fast {
            let mut parts = Vec::new();
            let gu_shape = if self.marlin_nvfp4_fused_swiglu {
                ("nv.w13", 2 * inter, h, true)
            } else {
                ("nv.gu", inter, h, false)
            };
            for (tag, n, k, fuse) in [gu_shape, ("nv.dn", h, inter, false)] {
                if let Ok(sel) = fast.select_for_dense(m_u32, n, k, fuse) {
                    parts.push(format!("{tag}={} (grid={}, smem={})", sel.spec.name, sel.grid, sel.shared_memory));
                }
            }
            eprintln!(
                "[QWEN38_DISPATCH m={m} nvfp4 dp_v2={} m8_grid4={}] {}",
                fast.dp_v2,
                fast.m8_grid4,
                parts.join(" | ")
            );
        }
        if let (Some(dense), Some(df)) = (&self.marlin_dense, &self.dflash2)
            && dense.has_u4()
        {
            let dh = df.cfg.hidden_size as u32;
            let dinter = df.cfg.intermediate_size as u32;
            let shapes = [
                ("df.fc", dh, (DFLASH2_NUM_TAPS as u32) * dh),
                ("df.kproj", df.cfg.conv_coef_dim() as u32, dh),
                ("df.q", df.cfg.q_dim() as u32, dh),
                ("df.kv", df.cfg.kv_dim() as u32, dh),
                ("df.o", dh, df.cfg.q_dim() as u32),
                ("df.gu", dinter, dh),
                ("df.dn", dh, dinter),
            ];
            let mut parts = Vec::with_capacity(shapes.len());
            for (tag, n, k) in shapes {
                if let Ok(sel) = dense.select_u4(m_u32, n, k) {
                    parts.push(format!("{tag}={} (grid={})", sel.spec.name, sel.grid));
                }
            }
            eprintln!("[QWEN38_DISPATCH m={m} dflash2_u4] {}", parts.join(" | "));
        }
    }

    fn launch_dflash2_linear(
        &self,
        x: &DeviceBuffer<'ctx, u16>,
        lin: &DFlash2Linear<'ctx>,
        y: &DeviceBuffer<'ctx, u16>,
        m: usize,
        add_residual: bool,
    ) -> Result<(), String> {
        match lin {
            DFlash2Linear::W4g32(w4) => self.launch_w4g32_linear(x, w4, y, m, add_residual),
            DFlash2Linear::MarlinU4(m4) => {
                if add_residual {
                    return Err("Marlin U4G128 DFlash2 linear does not support add_residual=true".to_owned());
                }
                let dense = self
                    .marlin_dense
                    .as_ref()
                    .ok_or_else(|| "Marlin U4G128 weight requires loaded MarlinDenseBackend".to_owned())?;
                self.launch_marlin_dense_gemm(
                    dense,
                    x,
                    &m4.weight,
                    &m4.scales,
                    DenseFormat::W4a16,
                    y,
                    m,
                    m4.n,
                    m4.k,
                )
            }
        }
    }

    fn launch_w4g32_linear(
        &self,
        x: &DeviceBuffer<'ctx, u16>,
        lin: &W4g32Linear<'ctx>,
        y: &DeviceBuffer<'ctx, u16>,
        m: usize,
        add_residual: bool,
    ) -> Result<(), String> {
        let gx = if m == 1 {
            q38_persistent_grid_8(lin.n.div_ceil(8), self.sm_count)
        } else {
            lin.n.div_ceil(16) as u32
        };
        self.stream
            .launch(
                &self.kernels.w4g32_gemv_bf16,
                LaunchConfig::new(
                    [gx, 1, 1],
                    [GEMV_BLOCK, 1, 1],
                    0,
                ),
                &[
                    x.as_arg(),
                    lin.weight_packed.as_arg(),
                    lin.weight_scale.as_arg(),
                    y.as_arg(),
                    KernelArg::from(m as i32),
                    KernelArg::from(lin.n as i32),
                    KernelArg::from(lin.k as i32),
                    KernelArg::from(i32::from(add_residual)),
                ],
            )
            .map_err(|e| format!("q38_w4g32_gemv_bf16: {e}"))
    }

    fn launch_rmsnorm(
        &self,
        x: &DeviceBuffer<'ctx, u16>,
        w: &DeviceBuffer<'ctx, u16>,
        y: &DeviceBuffer<'ctx, u16>,
        m: usize,
        h: usize,
        eps: f32,
        plus_one: bool,
    ) -> Result<(), String> {
        self.stream
            .launch(
                &self.kernels.rmsnorm,
                LaunchConfig::new([m as u32, 1, 1], [256, 1, 1], 0),
                &[
                    x.as_arg(),
                    w.as_arg(),
                    y.as_arg(),
                    KernelArg::from(m as i32),
                    KernelArg::from(h as i32),
                    KernelArg::from(eps),
                    KernelArg::from(i32::from(plus_one)),
                ],
            )
            .map_err(|e| format!("q38_rmsnorm: {e}"))
    }

    fn launch_add_rmsnorm(
        &self,
        residual: &DeviceBuffer<'ctx, u16>,
        delta: &DeviceBuffer<'ctx, u16>,
        w: &DeviceBuffer<'ctx, u16>,
        y: &DeviceBuffer<'ctx, u16>,
        m: usize,
        h: usize,
        eps: f32,
        plus_one: bool,
    ) -> Result<(), String> {
        self.stream
            .launch(
                &self.kernels.add_rmsnorm,
                LaunchConfig::new([m as u32, 1, 1], [256, 1, 1], 0),
                &[
                    residual.as_arg(),
                    delta.as_arg(),
                    w.as_arg(),
                    y.as_arg(),
                    KernelArg::from(m as i32),
                    KernelArg::from(h as i32),
                    KernelArg::from(eps),
                    KernelArg::from(i32::from(plus_one)),
                ],
            )
            .map_err(|e| format!("q38_add_rmsnorm: {e}"))
    }

    /// Enqueues the full 64-layer target forward pass on `self.stream`.
    /// - When `use_device_pos` is true (decode/verify graphs), reads position from `scratch.d_pos`.
    /// - When `use_device_pos` is false (prefill), passes `0u64` for `d_pos` and `pos_offset = pos_start`.
    fn enqueue_target_forward(
        &self,
        m: usize,
        pos_start: usize,
        use_device_pos: bool,
        save_gdn_snaps: bool,
        capture_dflash2_taps: bool,
        allow_profile: bool,
    ) -> Result<(), String> {
        let h = self.cfg.hidden_size;
        let inter = self.cfg.intermediate_size;
        let eps = self.cfg.rms_norm_eps;
        let max_ctx = self.max_context as i32;
        let rope_theta = self.cfg.rope_theta;
        let is_decode = use_device_pos;

        // 1. Embedding lookup + Layer 0 input RMSNorm
        self.stream
            .launch(
                &self.kernels.embed_lookup,
                LaunchConfig::new([m as u32, 1, 1], [256, 1, 1], 0),
                &[
                    self.embed_tokens.as_arg(),
                    self.scratch.token_ids.as_arg(),
                    self.scratch.hidden.as_arg(),
                    KernelArg::from(m as i32),
                    KernelArg::from(h as i32),
                ],
            )
            .map_err(|e| format!("q38_embed_lookup: {e}"))?;

        self.launch_rmsnorm(
            &self.scratch.hidden,
            &self.layers[0].input_layernorm,
            &self.scratch.normed,
            m,
            h,
            eps,
            true,
        )?;

        let tap_ids = self.dflash2.as_ref().map(|df| df.cfg.target_layer_ids);

        let prof_decode = allow_profile && profile_decode_enabled();
        if prof_decode {
            self.log_marlin_dispatch_once(m);
        }
        let mut p_gdn_qkv = 0.0f64;
        let mut p_gdn_z = 0.0f64;
        let mut p_gdn_ab = 0.0f64;
        let mut p_gdn_out = 0.0f64;
        let mut p_gdn_rec = 0.0f64;
        let mut p_gqa_proj = 0.0f64;
        let mut p_gqa_attn = 0.0f64;
        let mut p_mlp_nv_gu = 0.0f64;
        let mut p_mlp_nv_dn = 0.0f64;
        let mut p_mlp_fp8 = 0.0f64;
        let mut p_norms = 0.0f64;
        let sync_ms = |stream: &Stream<'ctx>, t: Instant| -> Result<f64, String> {
            stream.synchronize().map_err(|e| e.to_string())?;
            Ok(t.elapsed().as_secs_f64() * 1000.0)
        };

        // 2. 64 Hybrid Layers
        for (l, layer) in self.layers.iter().enumerate() {
            let t_phase = if prof_decode {
                self.stream.synchronize().map_err(|e| e.to_string())?;
                Some(Instant::now())
            } else {
                None
            };
            match &layer.mixer {
                MixerWeights::Gdn(gdn) => {
                    let st = &self.gdn_states[layer.gdn_idx.unwrap()];
                    let hv = self.cfg.linear_num_value_heads;
                    self.launch_fp8_linear(&self.scratch.normed, &gdn.in_proj_qkv, &self.scratch.gdn_qkv, m, false)?;
                    let t_z = if let Some(t) = t_phase {
                        p_gdn_qkv += sync_ms(&self.stream, t)?;
                        Some(Instant::now())
                    } else {
                        None
                    };
                    self.launch_fp8_linear(&self.scratch.normed, &gdn.in_proj_z, &self.scratch.gdn_z, m, false)?;
                    let t_ab = if let Some(t) = t_z {
                        p_gdn_z += sync_ms(&self.stream, t)?;
                        Some(Instant::now())
                    } else {
                        None
                    };
                    let (a_arg, b_arg) = if m == 1 {
                        // Fused `[96, 5120]` BF16 GEMV at M=1: 2x CTAs (24 vs 12) and -48 launches/tok!
                        self.launch_bf16_linear_offset(
                            &self.scratch.normed,
                            &gdn.in_proj_ab,
                            0,
                            &self.scratch.gdn_a,
                            1,
                            2 * hv,
                            h,
                        )?;
                        (
                            self.scratch.gdn_a.as_arg(),
                            self.scratch.gdn_a.as_arg_at(hv).map_err(|e| e.to_string())?,
                        )
                    } else {
                        self.launch_bf16_linear_offset(
                            &self.scratch.normed,
                            &gdn.in_proj_ab,
                            0,
                            &self.scratch.gdn_a,
                            m,
                            hv,
                            h,
                        )?;
                        self.launch_bf16_linear_offset(
                            &self.scratch.normed,
                            &gdn.in_proj_ab,
                            hv * h,
                            &self.scratch.gdn_b,
                            m,
                            hv,
                            h,
                        )?;
                        (self.scratch.gdn_a.as_arg(), self.scratch.gdn_b.as_arg())
                    };
                    if let Some(t) = t_ab {
                        p_gdn_ab += sync_ms(&self.stream, t)?;
                    }
                    let t_rec = if prof_decode { Some(Instant::now()) } else { None };

                    let conv_block = q38_gdn_conv_block_dim(self.sm_count);
                    let conv_blocks = self.cfg.gdn_qkv_dim().div_ceil(conv_block as usize) as u32;
                    if is_decode {
                        let snap_conv_arg = match &st.snap_conv {
                            Some(buf) if save_gdn_snaps => buf.as_arg(),
                            _ => KernelArg::from(0u64),
                        };
                        let snap_ssm_arg = match &st.snap_ssm {
                            Some(buf) if save_gdn_snaps => buf.as_arg(),
                            _ => KernelArg::from(0u64),
                        };
                        self.stream
                            .launch(
                                &self.kernels.gdn_conv_step_multi,
                                LaunchConfig::new([conv_blocks, 1, 1], [conv_block, 1, 1], 0),
                                &[
                                    self.scratch.gdn_qkv.as_arg(),
                                    gdn.conv1d.as_arg(),
                                    st.conv_state.as_arg(),
                                    snap_conv_arg,
                                    self.scratch.gdn_conv_out.as_arg(),
                                    KernelArg::from(m as i32),
                                    KernelArg::from(i32::from(save_gdn_snaps)),
                                ],
                            )
                            .map_err(|e| format!("q38_gdn_conv_step_multi L{l}: {e}"))?;
                        self.stream
                            .launch(
                                &self.kernels.gdn_recurrence_norm_multi,
                                LaunchConfig::new([hv as u32, 1, 1], [512, 1, 1], 0),
                                &[
                                    self.scratch.gdn_conv_out.as_arg(),
                                    self.scratch.gdn_z.as_arg(),
                                    a_arg,
                                    b_arg,
                                    gdn.a_log.as_arg(),
                                    gdn.dt_bias.as_arg(),
                                    gdn.norm.as_arg(),
                                    st.ssm_state.as_arg(),
                                    snap_ssm_arg,
                                    self.scratch.gdn_y.as_arg(),
                                    KernelArg::from(m as i32),
                                    KernelArg::from(i32::from(save_gdn_snaps)),
                                ],
                            )
                            .map_err(|e| format!("q38_gdn_recurrence_norm_multi L{l}: {e}"))?;
                    } else {
                        self.stream
                            .launch(
                                &self.kernels.gdn_prefill_conv_silu,
                                LaunchConfig::new([conv_blocks, 1, 1], [conv_block, 1, 1], 0),
                                &[
                                    self.scratch.gdn_qkv.as_arg(),
                                    gdn.conv1d.as_arg(),
                                    st.conv_state.as_arg(),
                                    self.scratch.gdn_conv_out.as_arg(),
                                    KernelArg::from(m as i32),
                                ],
                            )
                            .map_err(|e| format!("q38_gdn_prefill_conv_silu L{l}: {e}"))?;
                        self.stream
                            .launch(
                                &self.kernels.gdn_prefill_recurrence_norm,
                                LaunchConfig::new([hv as u32, 1, 1], [512, 1, 1], 0),
                                &[
                                    self.scratch.gdn_conv_out.as_arg(),
                                    self.scratch.gdn_z.as_arg(),
                                    a_arg,
                                    b_arg,
                                    gdn.a_log.as_arg(),
                                    gdn.dt_bias.as_arg(),
                                    gdn.norm.as_arg(),
                                    st.ssm_state.as_arg(),
                                    self.scratch.gdn_y.as_arg(),
                                    KernelArg::from(m as i32),
                                ],
                            )
                            .map_err(|e| format!("q38_gdn_prefill_recurrence_norm L{l}: {e}"))?;
                    }
                    if let Some(t) = t_rec {
                        p_gdn_rec += sync_ms(&self.stream, t)?;
                    }
                    let t_out = if prof_decode { Some(Instant::now()) } else { None };
                    self.launch_fp8_linear(&self.scratch.gdn_y, &gdn.out_proj, &self.scratch.delta, m, false)?;
                    if let Some(t) = t_out {
                        p_gdn_out += sync_ms(&self.stream, t)?;
                    }
                }
                MixerWeights::Gqa(gqa) => {
                    let st = &self.gqa_states[layer.gqa_idx.unwrap()];
                    self.launch_fp8_linear(&self.scratch.normed, &gqa.q_proj, &self.scratch.gqa_q_gate, m, false)?;
                    self.launch_fp8_linear(&self.scratch.normed, &gqa.k_proj, &self.scratch.gqa_k_in, m, false)?;
                    self.launch_fp8_linear(&self.scratch.normed, &gqa.v_proj, &self.scratch.gqa_v_in, m, false)?;
                    if let Some(t) = t_phase {
                        p_gqa_proj += sync_ms(&self.stream, t)?;
                    }
                    let t_attn = if prof_decode { Some(Instant::now()) } else { None };

                    let d_pos_arg = if use_device_pos {
                        self.scratch.d_pos.as_arg()
                    } else {
                        KernelArg::from(0u64)
                    };
                    let pos_off = if use_device_pos { 0i32 } else { pos_start as i32 };
                    let total_qk_heads =
                        (self.cfg.num_attention_heads + self.cfg.num_key_value_heads) as u32;
                    self.stream
                        .launch(
                            &self.kernels.attn_qk_norm_rope_kv_write,
                            LaunchConfig::new([m as u32, total_qk_heads, 1], [self.cfg.head_dim as u32, 1, 1], 0),
                            &[
                                self.scratch.gqa_q_gate.as_arg(),
                                self.scratch.gqa_k_in.as_arg(),
                                self.scratch.gqa_v_in.as_arg(),
                                gqa.q_norm.as_arg(),
                                gqa.k_norm.as_arg(),
                                self.scratch.gqa_q_out.as_arg(),
                                self.scratch.gqa_gate_out.as_arg(),
                                st.k_cache.as_arg(),
                                st.v_cache.as_arg(),
                                d_pos_arg.clone(),
                                KernelArg::from(pos_off),
                                KernelArg::from(m as i32),
                                KernelArg::from(max_ctx),
                                KernelArg::from(rope_theta),
                            ],
                        )
                        .map_err(|e| format!("q38_attn_qk_norm_rope_kv_write L{l}: {e}"))?;

                    if is_decode {
                        let gqa_splits = self.scratch.num_gqa_splits;
                        self.stream
                            .launch(
                                &self.kernels.gqa_gated_decode,
                                LaunchConfig::new(
                                    [gqa_splits, self.cfg.num_key_value_heads as u32, 1],
                                    [256, 1, 1],
                                    0,
                                ),
                                &[
                                    self.scratch.gqa_q_out.as_arg(),
                                    self.scratch.gqa_gate_out.as_arg(),
                                    st.k_cache.as_arg(),
                                    st.v_cache.as_arg(),
                                    self.scratch.gqa_split_m.as_arg(),
                                    self.scratch.gqa_split_l.as_arg(),
                                    self.scratch.gqa_split_o.as_arg(),
                                    self.scratch.gqa_attn_out.as_arg(),
                                    d_pos_arg,
                                    KernelArg::from(0i32),
                                    KernelArg::from(m as i32),
                                    KernelArg::from(max_ctx),
                                    KernelArg::from(gqa_splits as i32),
                                ],
                            )
                            .map_err(|e| format!("q38_gqa_gated_decode L{l}: {e}"))?;
                        self.stream
                            .launch(
                                &self.kernels.gqa_gated_decode_merge,
                                LaunchConfig::new(
                                    [self.cfg.num_attention_heads as u32, m as u32, 1],
                                    [self.cfg.head_dim as u32, 1, 1],
                                    0,
                                ),
                                &[
                                    self.scratch.gqa_split_m.as_arg(),
                                    self.scratch.gqa_split_l.as_arg(),
                                    self.scratch.gqa_split_o.as_arg(),
                                    self.scratch.gqa_gate_out.as_arg(),
                                    self.scratch.gqa_attn_out.as_arg(),
                                    KernelArg::from(m as i32),
                                    KernelArg::from(gqa_splits as i32),
                                ],
                            )
                            .map_err(|e| format!("q38_gqa_gated_decode_merge L{l}: {e}"))?;
                    } else {
                        self.stream
                            .launch(
                                &self.kernels.gqa_gated_prefill,
                                LaunchConfig::new(
                                    [m.div_ceil(32) as u32, self.cfg.num_attention_heads as u32, 1],
                                    [256, 1, 1],
                                    0,
                                ),
                                &[
                                    self.scratch.gqa_q_out.as_arg(),
                                    self.scratch.gqa_gate_out.as_arg(),
                                    st.k_cache.as_arg(),
                                    st.v_cache.as_arg(),
                                    self.scratch.gqa_attn_out.as_arg(),
                                    KernelArg::from(pos_start as i32),
                                    KernelArg::from(m as i32),
                                    KernelArg::from(max_ctx),
                                ],
                            )
                            .map_err(|e| format!("q38_gqa_gated_prefill L{l}: {e}"))?;
                    }
                    if let Some(t) = t_attn {
                        p_gqa_attn += sync_ms(&self.stream, t)?;
                    }
                    let t_o = if prof_decode { Some(Instant::now()) } else { None };
                    self.launch_fp8_linear(&self.scratch.gqa_attn_out, &gqa.o_proj, &self.scratch.delta, m, false)?;
                    if let Some(t) = t_o {
                        p_gqa_proj += sync_ms(&self.stream, t)?;
                    }
                }
            }

            // Residual add + post-attention RMSNorm (plus_one=1)
            let t_n1 = if prof_decode { Some(Instant::now()) } else { None };
            self.launch_add_rmsnorm(
                &self.scratch.hidden,
                &self.scratch.delta,
                &layer.post_attention_layernorm,
                &self.scratch.normed,
                m,
                h,
                eps,
                true,
            )?;
            if let Some(t) = t_n1 {
                p_norms += sync_ms(&self.stream, t)?;
            }

            // Dense MLP (NVFP4 layers 0..55, or per-row FP8 layers 56..63 in Unsloth Dynamic V3.0)
            let t_mlp1 = if prof_decode { Some(Instant::now()) } else { None };
            let mut mlp_deferred_residual = false;
            match &layer.mlp {
                MlpWeights::Nvfp4 {
                    gate_proj,
                    up_proj,
                    down_proj,
                    marlin,
                } => {
                    if m <= DFLASH2_BLOCK_M {
                        if let (Some(repacker), Some(fast), Some(routing), Some(m_mlp)) = (
                            &self.marlin_nvfp4_repacker,
                            &self.marlin_nvfp4_fast,
                            &self.marlin_nvfp4_routing,
                            marlin,
                        ) {
                            match &m_mlp.gate_up {
                                MarlinNvfp4GateUp::FusedSwiglu(w13) => {
                                    self.launch_marlin_nvfp4_gemm(
                                        repacker,
                                        fast,
                                        routing,
                                        &self.scratch.normed,
                                        w13,
                                        &self.scratch.mlp_gate,
                                        m,
                                        2 * inter,
                                        h,
                                        true,
                                    )?;
                                }
                                MarlinNvfp4GateUp::Separate { gate, up } => {
                                    self.launch_marlin_nvfp4_gemm(
                                        repacker,
                                        fast,
                                        routing,
                                        &self.scratch.normed,
                                        gate,
                                        &self.scratch.mlp_gate,
                                        m,
                                        inter,
                                        h,
                                        false,
                                    )?;
                                    self.launch_marlin_nvfp4_gemm(
                                        repacker,
                                        fast,
                                        routing,
                                        &self.scratch.normed,
                                        up,
                                        &self.scratch.mlp_up,
                                        m,
                                        inter,
                                        h,
                                        false,
                                    )?;
                                    let n_elems = m * inter;
                                    self.stream
                                        .launch(
                                            &self.kernels.swiglu_bf16,
                                            LaunchConfig::new(
                                                [n_elems.div_ceil(2048) as u32, 1, 1],
                                                [256, 1, 1],
                                                0,
                                            ),
                                            &[
                                                self.scratch.mlp_gate.as_arg(),
                                                self.scratch.mlp_up.as_arg(),
                                                self.scratch.mlp_gate.as_arg(),
                                                KernelArg::from(n_elems as i32),
                                            ],
                                        )
                                        .map_err(|e| format!("q38_swiglu_bf16 marlin nvfp4 L{l}: {e}"))?;
                                }
                            }
                            if let Some(t) = t_mlp1 {
                                p_mlp_nv_gu += sync_ms(&self.stream, t)?;
                            }
                            let t_dn = if prof_decode { Some(Instant::now()) } else { None };
                            self.launch_marlin_nvfp4_gemm(
                                repacker,
                                fast,
                                routing,
                                &self.scratch.mlp_gate,
                                &m_mlp.down,
                                &self.scratch.delta,
                                m,
                                h,
                                inter,
                                false,
                            )?;
                            if let Some(t) = t_dn {
                                p_mlp_nv_dn += sync_ms(&self.stream, t)?;
                            }
                            mlp_deferred_residual = true;
                        } else {
                            let gu_gx = if m == 1 {
                                q38_persistent_grid_8(inter.div_ceil(8), self.sm_count)
                            } else {
                                inter.div_ceil(32) as u32
                            };
                            let down_gx = if m == 1 {
                                q38_persistent_grid_8(h.div_ceil(4), self.sm_count)
                            } else {
                                h.div_ceil(16) as u32
                            };
                            self.stream
                                .launch(
                                    &self.kernels.nvfp4_gate_up_swiglu,
                                    LaunchConfig::new(
                                        [gu_gx, 1, 1],
                                        [GEMV_BLOCK, 1, 1],
                                        0,
                                    ),
                                    &[
                                        self.scratch.normed.as_arg(),
                                        gate_proj.weight_packed.as_arg(),
                                        gate_proj.weight_scale.as_arg(),
                                        KernelArg::from(gate_proj.dequant_global_scale),
                                        up_proj.weight_packed.as_arg(),
                                        up_proj.weight_scale.as_arg(),
                                        KernelArg::from(up_proj.dequant_global_scale),
                                        self.scratch.mlp_gate.as_arg(),
                                        KernelArg::from(m as i32),
                                        KernelArg::from(inter as i32),
                                        KernelArg::from(h as i32),
                                    ],
                                )
                                .map_err(|e| format!("q38_nvfp4_gate_up_swiglu L{l}: {e}"))?;
                            self.stream
                                .launch(
                                    &self.kernels.nvfp4_down_add,
                                    LaunchConfig::new(
                                        [down_gx, 1, 1],
                                        [GEMV_BLOCK, 1, 1],
                                        0,
                                    ),
                                    &[
                                        self.scratch.mlp_gate.as_arg(),
                                        down_proj.weight_packed.as_arg(),
                                        down_proj.weight_scale.as_arg(),
                                        KernelArg::from(down_proj.dequant_global_scale),
                                        self.scratch.hidden.as_arg(),
                                        KernelArg::from(m as i32),
                                        KernelArg::from(h as i32),
                                        KernelArg::from(inter as i32),
                                    ],
                                )
                                .map_err(|e| format!("q38_nvfp4_down_add L{l}: {e}"))?;
                        }
                    } else {
                        // Prefill: dequant NVFP4 -> BF16 (1D coalesced) + cuBLASLt BF16 Tensor Core GEMM
                        let deq_gu_ctas = q38_persistent_grid_16((inter * (h / 8)).div_ceil(256), self.sm_count);
                        let deq_dn_ctas = q38_persistent_grid_16((h * (inter / 8)).div_ceil(256), self.sm_count);
                        self.stream
                            .launch(
                                &self.kernels.nvfp4_dequant_bf16_2d,
                                LaunchConfig::new([deq_gu_ctas, 1, 1], [256, 1, 1], 0),
                                &[
                                    gate_proj.weight_packed.as_arg(),
                                    gate_proj.weight_scale.as_arg(),
                                    KernelArg::from(gate_proj.dequant_global_scale),
                                    self.scratch.fp8_deq.as_arg(),
                                    KernelArg::from(inter as i32),
                                    KernelArg::from(h as i32),
                                ],
                            )
                            .map_err(|e| format!("q38_nvfp4_dequant_bf16_2d gate L{l}: {e}"))?;
                        self.blas
                            .gemm_bf16(
                                &self.stream,
                                &self.scratch.blas_ws,
                                &self.scratch.normed,
                                &self.scratch.fp8_deq,
                                &self.scratch.mlp_gate,
                                m as u32,
                                inter as u32,
                                h as u32,
                            )
                            .map_err(|e| format!("cuBLASLt nvfp4 gate L{l}: {e}"))?;
                        self.stream
                            .launch(
                                &self.kernels.nvfp4_dequant_bf16_2d,
                                LaunchConfig::new([deq_gu_ctas, 1, 1], [256, 1, 1], 0),
                                &[
                                    up_proj.weight_packed.as_arg(),
                                    up_proj.weight_scale.as_arg(),
                                    KernelArg::from(up_proj.dequant_global_scale),
                                    self.scratch.fp8_deq.as_arg(),
                                    KernelArg::from(inter as i32),
                                    KernelArg::from(h as i32),
                                ],
                            )
                            .map_err(|e| format!("q38_nvfp4_dequant_bf16_2d up L{l}: {e}"))?;
                        self.blas
                            .gemm_bf16(
                                &self.stream,
                                &self.scratch.blas_ws,
                                &self.scratch.normed,
                                &self.scratch.fp8_deq,
                                &self.scratch.mlp_up,
                                m as u32,
                                inter as u32,
                                h as u32,
                            )
                            .map_err(|e| format!("cuBLASLt nvfp4 up L{l}: {e}"))?;
                        let n_elems = m * inter;
                        self.stream
                            .launch(
                                &self.kernels.swiglu_bf16,
                                LaunchConfig::new([n_elems.div_ceil(2048) as u32, 1, 1], [256, 1, 1], 0),
                                &[
                                    self.scratch.mlp_gate.as_arg(),
                                    self.scratch.mlp_up.as_arg(),
                                    self.scratch.mlp_gate.as_arg(),
                                    KernelArg::from(n_elems as i32),
                                ],
                            )
                            .map_err(|e| format!("q38_swiglu_bf16 L{l}: {e}"))?;
                        self.stream
                            .launch(
                                &self.kernels.nvfp4_dequant_bf16_2d,
                                LaunchConfig::new([deq_dn_ctas, 1, 1], [256, 1, 1], 0),
                                &[
                                    down_proj.weight_packed.as_arg(),
                                    down_proj.weight_scale.as_arg(),
                                    KernelArg::from(down_proj.dequant_global_scale),
                                    self.scratch.fp8_deq.as_arg(),
                                    KernelArg::from(h as i32),
                                    KernelArg::from(inter as i32),
                                ],
                            )
                            .map_err(|e| format!("q38_nvfp4_dequant_bf16_2d down L{l}: {e}"))?;
                        self.blas
                            .gemm_bf16(
                                &self.stream,
                                &self.scratch.blas_ws,
                                &self.scratch.mlp_gate,
                                &self.scratch.fp8_deq,
                                &self.scratch.delta,
                                m as u32,
                                h as u32,
                                inter as u32,
                            )
                            .map_err(|e| format!("cuBLASLt nvfp4 down L{l}: {e}"))?;
                        mlp_deferred_residual = true;
                    }
                }
                MlpWeights::Fp8 {
                    gate_proj,
                    up_proj,
                    down_proj,
                } => {
                    self.launch_fp8_linear(&self.scratch.normed, gate_proj, &self.scratch.mlp_gate, m, false)?;
                    self.launch_fp8_linear(&self.scratch.normed, up_proj, &self.scratch.mlp_up, m, false)?;
                    let n_elems = m * inter;
                    self.stream
                        .launch(
                            &self.kernels.swiglu_bf16,
                            LaunchConfig::new([n_elems.div_ceil(2048) as u32, 1, 1], [256, 1, 1], 0),
                            &[
                                self.scratch.mlp_gate.as_arg(),
                                self.scratch.mlp_up.as_arg(),
                                self.scratch.mlp_gate.as_arg(),
                                KernelArg::from(n_elems as i32),
                            ],
                        )
                        .map_err(|e| format!("q38_swiglu_bf16 fp8 mlp L{l}: {e}"))?;
                    if m <= DFLASH2_BLOCK_M
                        && (self.marlin_dense.is_none() || down_proj.marlin_u8.is_none())
                    {
                        self.launch_fp8_linear(&self.scratch.mlp_gate, down_proj, &self.scratch.hidden, m, true)?;
                    } else {
                        self.launch_fp8_linear(&self.scratch.mlp_gate, down_proj, &self.scratch.delta, m, false)?;
                        mlp_deferred_residual = true;
                    }
                    if let Some(t) = t_mlp1 {
                        p_mlp_fp8 += sync_ms(&self.stream, t)?;
                    }
                }
            }

            // Prepare RMSNorm for next layer or final norm (fusing deferred FP8 MLP prefill residual add before DFlash2 taps!)
            let t_n2 = if prof_decode { Some(Instant::now()) } else { None };
            let next_norm_w = if l + 1 < self.layers.len() {
                &self.layers[l + 1].input_layernorm
            } else {
                &self.final_norm
            };
            if mlp_deferred_residual {
                self.launch_add_rmsnorm(
                    &self.scratch.hidden,
                    &self.scratch.delta,
                    next_norm_w,
                    &self.scratch.normed,
                    m,
                    h,
                    eps,
                    true,
                )?;
            } else {
                self.launch_rmsnorm(
                    &self.scratch.hidden,
                    next_norm_w,
                    &self.scratch.normed,
                    m,
                    h,
                    eps,
                    true,
                )?;
            }

            // Capture DFlash2 target hidden-state taps if this layer is one of the 5 tap layers
            if capture_dflash2_taps
                && let (Some(df), Some(tids)) = (&self.dflash2, tap_ids)
            {
                for (tap_slot, &tid) in tids.iter().enumerate() {
                    if tid == l {
                        self.stream
                            .copy_device_range(&self.scratch.hidden, 0, &df.taps[tap_slot], 0, m * h)
                            .map_err(|e| format!("copy dflash2 tap {tap_slot} L{l}: {e}"))?;
                    }
                }
            }
            if let Some(t) = t_n2 {
                p_norms += sync_ms(&self.stream, t)?;
            }
        }
        if prof_decode {
            let p_gdn_proj = p_gdn_qkv + p_gdn_z + p_gdn_ab + p_gdn_out;
            let sum = p_gdn_proj + p_gdn_rec + p_gqa_proj + p_gqa_attn + p_mlp_nv_gu + p_mlp_nv_dn + p_mlp_fp8 + p_norms;
            eprintln!(
                "[QWEN38_PROF m={m}] total_64L={sum:.2}ms | gdn_proj={p_gdn_proj:.2} (qkv={p_gdn_qkv:.2} z={p_gdn_z:.2} ab={p_gdn_ab:.2} out={p_gdn_out:.2}) gdn_rec={p_gdn_rec:.2} gqa_proj={p_gqa_proj:.2} gqa_attn={p_gqa_attn:.2} nv_gu={p_mlp_nv_gu:.2} nv_dn={p_mlp_nv_dn:.2} fp8_mlp={p_mlp_fp8:.2} norms={p_norms:.2}"
            );
        }
        Ok(())
    }

    fn enqueue_target_lm_head_argmax(
        &self,
        hidden_in: &DeviceBuffer<'ctx, u16>,
        m: usize,
    ) -> Result<(), String> {
        self.stream
            .launch(
                &self.kernels.lm_head_fp8_argmax,
                LaunchConfig::new([self.scratch.num_argmax_splits, 1, 1], [128, 1, 1], 0),
                &[
                    hidden_in.as_arg(),
                    self.lm_head.weight.as_arg(),
                    self.lm_head.scale.as_arg(),
                    self.scratch.argmax_vals.as_arg(),
                    self.scratch.argmax_ids.as_arg(),
                    self.scratch.barrier_cnt.as_arg(),
                    self.scratch.argmax_out.as_arg(),
                    KernelArg::from(m as i32),
                    KernelArg::from(self.cfg.vocab_size as i32),
                    KernelArg::from(self.cfg.hidden_size as i32),
                ],
            )
            .map_err(|e| format!("q38_lm_head_fp8_argmax: {e}"))
    }

    fn enqueue_target_lm_head_logits_m1(&self, hidden_in: &DeviceBuffer<'ctx, u16>) -> Result<(), String> {
        self.stream
            .launch(
                &self.kernels.fp8_gemv_f32,
                LaunchConfig::new(
                    [self.cfg.vocab_size.div_ceil(16) as u32, 1, 1],
                    [GEMV_BLOCK, 1, 1],
                    0,
                ),
                &[
                    hidden_in.as_arg(),
                    self.lm_head.weight.as_arg(),
                    self.lm_head.scale.as_arg(),
                    self.scratch.logits_f32.as_arg(),
                    KernelArg::from(1i32),
                    KernelArg::from(self.cfg.vocab_size as i32),
                    KernelArg::from(self.cfg.hidden_size as i32),
                ],
            )
            .map_err(|e| format!("q38_fp8_gemv_f32 lm_head: {e}"))
    }

    // -----------------------------------------------------------------------
    // DFlash2 Commit + Draft + Rollback
    // -----------------------------------------------------------------------

    /// Commits `count` verified target taps at `pos_start..pos_start+count` into DFlash2's 5-layer SWA ring KV cache.
    fn dflash2_commit_taps(&mut self, pos_start: usize, count: usize) -> Result<(), String> {
        let Some(df) = &self.dflash2 else {
            return Ok(());
        };
        if count == 0 {
            return Ok(());
        }
        let h = df.cfg.hidden_size;
        let window = df.cfg.sliding_window as i32;
        let rope_theta = df.cfg.rope_theta;
        let eps = df.cfg.rms_norm_eps;
        let total_heads = (df.cfg.num_attention_heads + df.cfg.num_key_value_heads) as u32;

        // 1. Concat 5 taps [count, 5*H] -> W4G32 fc -> plain RMSNorm (plus_one=0)
        self.stream
            .launch(
                &self.kernels.dflash2_concat_taps,
                LaunchConfig::new([count as u32, DFLASH2_NUM_TAPS as u32, 1], [256, 1, 1], 0),
                &[
                    df.taps[0].as_arg(),
                    df.taps[1].as_arg(),
                    df.taps[2].as_arg(),
                    df.taps[3].as_arg(),
                    df.taps[4].as_arg(),
                    df.taps_concat.as_arg(),
                    KernelArg::from(count as i32),
                    KernelArg::from(h as i32),
                ],
            )
            .map_err(|e| format!("q38_dflash2_concat_taps: {e}"))?;

        self.launch_dflash2_linear(&df.taps_concat, &df.fc, &df.ctx_proj, count, false)?;
        self.launch_rmsnorm(&df.ctx_proj, &df.hidden_norm, &df.ctx_norm, count, h, eps, false)?;

        // 2. Write K/V into each drafter layer's SWA ring cache (q_in=null, write_ring=1)
        for (l, layer) in df.layers.iter().enumerate() {
            self.launch_dflash2_linear(&df.ctx_norm, &layer.k_proj, &df.df_k, count, false)?;
            self.launch_dflash2_linear(&df.ctx_norm, &layer.v_proj, &df.df_v, count, false)?;
            self.stream
                .launch(
                    &self.kernels.dflash2_qk_norm_rope_kv,
                    LaunchConfig::new([count as u32, total_heads, 1], [df.cfg.head_dim as u32, 1, 1], 0),
                    &[
                        KernelArg::from(0u64),
                        df.df_k.as_arg(),
                        df.df_v.as_arg(),
                        layer.q_norm.as_arg(),
                        layer.k_norm.as_arg(),
                        KernelArg::from(0u64),
                        KernelArg::from(0u64),
                        df.ring_kv[l].k_ring.as_arg(),
                        df.ring_kv[l].v_ring.as_arg(),
                        KernelArg::from(1i32),
                        KernelArg::from(0u64),
                        KernelArg::from(pos_start as i32),
                        KernelArg::from(count as i32),
                        KernelArg::from(window),
                        KernelArg::from(rope_theta),
                    ],
                )
                .map_err(|e| format!("q38_dflash2_qk_norm_rope_kv commit L{l}: {e}"))?;
        }
        if let Some(df_mut) = &mut self.dflash2 {
            df_mut.ctx_len = pos_start + count;
        }
        Ok(())
    }

    /// Enqueues the `M=8` DFlash2 block forward pass + W4G32 draft lm_head argmax for rows `1..8` (`7` draft tokens).
    fn enqueue_dflash2_draft_m8(&self, allow_profile: bool) -> Result<(), String> {
        let df = self
            .dflash2
            .as_ref()
            .ok_or_else(|| "DFlash2 not loaded".to_owned())?;
        let m = DFLASH2_BLOCK_M;
        let prof_decode = allow_profile && profile_decode_enabled();
        if prof_decode {
            self.log_marlin_dispatch_once(m);
            self.stream.synchronize().map_err(|e| e.to_string())?;
        }
        let t_draft_5l = if prof_decode { Some(Instant::now()) } else { None };
        let h = df.cfg.hidden_size;
        let inter = df.cfg.intermediate_size;
        let eps = df.cfg.rms_norm_eps;
        let window = df.cfg.sliding_window as i32;
        let rope_theta = df.cfg.rope_theta;
        let is_causal = i32::from(df.cfg.is_causal);
        let total_heads = (df.cfg.num_attention_heads + df.cfg.num_key_value_heads) as u32;

        self.stream
            .launch(
                &self.kernels.embed_lookup,
                LaunchConfig::new([m as u32, 1, 1], [256, 1, 1], 0),
                &[
                    self.embed_tokens.as_arg(),
                    df.df_token_ids.as_arg(),
                    df.df_hidden.as_arg(),
                    KernelArg::from(m as i32),
                    KernelArg::from(h as i32),
                ],
            )
            .map_err(|e| format!("dflash2 embed_lookup: {e}"))?;

        self.launch_rmsnorm(
            &df.df_hidden,
            &df.layers[0].input_layernorm,
            &df.df_norm,
            m,
            h,
            eps,
            false,
        )?;

        for (l, layer) in df.layers.iter().enumerate() {
            let attn_in = if let Some(conv) = &layer.attn_conv {
                self.launch_dflash2_linear(&df.df_norm, &conv.kernel_proj, &df.df_conv_coef, m, false)?;
                self.stream
                    .launch(
                        &self.kernels.dflash2_conv_side,
                        LaunchConfig::new([m as u32, 1, 1], [256, 1, 1], 0),
                        &[
                            df.df_norm.as_arg(),
                            conv.base_kernel.as_arg(),
                            df.df_conv_coef.as_arg(),
                            df.df_sub_in.as_arg(),
                            KernelArg::from(m as i32),
                            KernelArg::from(h as i32),
                            KernelArg::from(0i32),
                            KernelArg::from(0i32),
                            KernelArg::from(0u64),
                        ],
                    )
                    .map_err(|e| format!("dflash2 attn_conv side0 L{l}: {e}"))?;
                &df.df_sub_in
            } else {
                &df.df_norm
            };

            self.launch_dflash2_linear(attn_in, &layer.q_proj, &df.df_q, m, false)?;
            self.launch_dflash2_linear(attn_in, &layer.k_proj, &df.df_k, m, false)?;
            self.launch_dflash2_linear(attn_in, &layer.v_proj, &df.df_v, m, false)?;

            self.stream
                .launch(
                    &self.kernels.dflash2_qk_norm_rope_kv,
                    LaunchConfig::new([m as u32, total_heads, 1], [df.cfg.head_dim as u32, 1, 1], 0),
                    &[
                        df.df_q.as_arg(),
                        df.df_k.as_arg(),
                        df.df_v.as_arg(),
                        layer.q_norm.as_arg(),
                        layer.k_norm.as_arg(),
                        df.df_q_rot.as_arg(),
                        df.df_k_rot.as_arg(),
                        KernelArg::from(0u64),
                        KernelArg::from(0u64),
                        KernelArg::from(0i32),
                        self.scratch.d_pos.as_arg(),
                        KernelArg::from(0i32),
                        KernelArg::from(m as i32),
                        KernelArg::from(window),
                        KernelArg::from(rope_theta),
                    ],
                )
                .map_err(|e| format!("dflash2 qk_norm_rope L{l}: {e}"))?;

            self.stream
                .launch(
                    &self.kernels.dflash2_swa_attn,
                    LaunchConfig::new([m as u32, df.cfg.num_key_value_heads as u32, 1], [256, 1, 1], 0),
                    &[
                        df.df_q_rot.as_arg(),
                        df.df_k_rot.as_arg(),
                        df.df_v.as_arg(),
                        df.ring_kv[l].k_ring.as_arg(),
                        df.ring_kv[l].v_ring.as_arg(),
                        df.df_attn_out.as_arg(),
                        df.d_ctx_len.as_arg(),
                        KernelArg::from(0i32),
                        KernelArg::from(m as i32),
                        KernelArg::from(window),
                        KernelArg::from(is_causal),
                    ],
                )
                .map_err(|e| format!("dflash2 swa_attn L{l}: {e}"))?;

            self.launch_dflash2_linear(&df.df_attn_out, &layer.o_proj, &df.df_o, m, false)?;

            if let Some(conv) = &layer.attn_conv {
                self.stream
                    .launch(
                        &self.kernels.dflash2_conv_side,
                        LaunchConfig::new([m as u32, 1, 1], [256, 1, 1], 0),
                        &[
                            df.df_o.as_arg(),
                            conv.base_kernel.as_arg(),
                            df.df_conv_coef.as_arg(),
                            df.df_hidden.as_arg(),
                            KernelArg::from(m as i32),
                            KernelArg::from(h as i32),
                            KernelArg::from(1i32),
                            KernelArg::from(1i32),
                            df.df_hidden.as_arg(),
                        ],
                    )
                    .map_err(|e| format!("dflash2 attn_conv side1 L{l}: {e}"))?;
                self.launch_rmsnorm(
                    &df.df_hidden,
                    &layer.post_attention_layernorm,
                    &df.df_norm,
                    m,
                    h,
                    eps,
                    false,
                )?;
            } else {
                self.launch_add_rmsnorm(
                    &df.df_hidden,
                    &df.df_o,
                    &layer.post_attention_layernorm,
                    &df.df_norm,
                    m,
                    h,
                    eps,
                    false,
                )?;
            }

            let mlp_in = if let Some(conv) = &layer.mlp_conv {
                self.launch_dflash2_linear(&df.df_norm, &conv.kernel_proj, &df.df_conv_coef, m, false)?;
                self.stream
                    .launch(
                        &self.kernels.dflash2_conv_side,
                        LaunchConfig::new([m as u32, 1, 1], [256, 1, 1], 0),
                        &[
                            df.df_norm.as_arg(),
                            conv.base_kernel.as_arg(),
                            df.df_conv_coef.as_arg(),
                            df.df_sub_in.as_arg(),
                            KernelArg::from(m as i32),
                            KernelArg::from(h as i32),
                            KernelArg::from(0i32),
                            KernelArg::from(0i32),
                            KernelArg::from(0u64),
                        ],
                    )
                    .map_err(|e| format!("dflash2 mlp_conv side0 L{l}: {e}"))?;
                &df.df_sub_in
            } else {
                &df.df_norm
            };

            self.launch_dflash2_linear(mlp_in, &layer.gate_proj, &df.df_gate, m, false)?;
            self.launch_dflash2_linear(mlp_in, &layer.up_proj, &df.df_up, m, false)?;
            let n_elems = m * inter;
            self.stream
                .launch(
                    &self.kernels.swiglu_bf16,
                    LaunchConfig::new([n_elems.div_ceil(2048) as u32, 1, 1], [256, 1, 1], 0),
                    &[
                        df.df_gate.as_arg(),
                        df.df_up.as_arg(),
                        df.df_gate.as_arg(),
                        KernelArg::from(n_elems as i32),
                    ],
                )
                .map_err(|e| format!("dflash2 swiglu L{l}: {e}"))?;

            let next_norm_w = if l + 1 < df.layers.len() {
                &df.layers[l + 1].input_layernorm
            } else {
                &df.norm
            };
            self.launch_dflash2_linear(&df.df_gate, &layer.down_proj, &df.df_o, m, false)?;
            if let Some(conv) = &layer.mlp_conv {
                self.stream
                    .launch(
                        &self.kernels.dflash2_conv_side,
                        LaunchConfig::new([m as u32, 1, 1], [256, 1, 1], 0),
                        &[
                            df.df_o.as_arg(),
                            conv.base_kernel.as_arg(),
                            df.df_conv_coef.as_arg(),
                            df.df_hidden.as_arg(),
                            KernelArg::from(m as i32),
                            KernelArg::from(h as i32),
                            KernelArg::from(1i32),
                            KernelArg::from(1i32),
                            df.df_hidden.as_arg(),
                        ],
                    )
                    .map_err(|e| format!("dflash2 mlp_conv side1 L{l}: {e}"))?;
                self.launch_rmsnorm(&df.df_hidden, next_norm_w, &df.df_norm, m, h, eps, false)?;
            } else {
                self.launch_add_rmsnorm(
                    &df.df_hidden,
                    &df.df_o,
                    next_norm_w,
                    &df.df_norm,
                    m,
                    h,
                    eps,
                    false,
                )?;
            }
        }

        let layers_5l_ms = if let Some(t) = t_draft_5l {
            self.stream.synchronize().map_err(|e| e.to_string())?;
            Some(t.elapsed().as_secs_f64() * 1000.0)
        } else {
            None
        };
        let t_draft_head = if prof_decode { Some(Instant::now()) } else { None };

        // `df.df_norm` already holds final plain RMSNorm; run W4G32 draft lm_head argmax for rows [1..8]
        self.stream
            .launch(
                &self.kernels.lm_head_w4g32_argmax,
                LaunchConfig::new([self.scratch.num_argmax_splits, 1, 1], [128, 1, 1], 0),
                &[
                    df.df_norm.as_arg_at(h).map_err(|e| e.to_string())?,
                    df.draft_lm_head.weight_packed.as_arg(),
                    df.draft_lm_head.weight_scale.as_arg(),
                    self.scratch.argmax_vals.as_arg(),
                    self.scratch.argmax_ids.as_arg(),
                    self.scratch.barrier_cnt.as_arg(),
                    self.scratch.argmax_out.as_arg(),
                    KernelArg::from(DFLASH2_DRAFT_K as i32),
                    KernelArg::from(self.cfg.vocab_size as i32),
                    KernelArg::from(h as i32),
                ],
            )
            .map_err(|e| format!("q38_lm_head_w4g32_argmax: {e}"))?;
        if let (Some(l5), Some(th)) = (layers_5l_ms, t_draft_head) {
            self.stream.synchronize().map_err(|e| e.to_string())?;
            let head_ms = th.elapsed().as_secs_f64() * 1000.0;
            eprintln!(
                "[QWEN38_PROF_DRAFT m=8] total={:.2}ms | layers_5l={l5:.2}ms draft_lm_head={head_ms:.2}ms",
                l5 + head_ms
            );
        }
        Ok(())
    }

    fn restore_gdn_snapshot_slot(&self, snap_idx: usize) -> Result<(), String> {
        let Some(tables) = &self.gdn_snap_tables else {
            return Ok(());
        };
        let n_layers = self.gdn_states.len();
        let sub_tiles = q38_gdn_restore_sub_tiles(self.sm_count, n_layers as u32);
        self.stream
            .launch(
                &self.kernels.gdn_restore_snapshots_all,
                LaunchConfig::new([n_layers as u32, sub_tiles, 1], [256, 1, 1], 0),
                &[
                    tables.snap_conv_ptrs.as_arg(),
                    tables.conv_ptrs.as_arg(),
                    tables.snap_ssm_ptrs.as_arg(),
                    tables.ssm_ptrs.as_arg(),
                    KernelArg::from(n_layers as i32),
                    KernelArg::from(snap_idx as i32),
                ],
            )
            .map_err(|e| format!("q38_gdn_restore_snapshots_all: {e}"))
    }

    // -----------------------------------------------------------------------
    // Static CUDA Graph Capture & Execution Helpers
    // -----------------------------------------------------------------------

    fn run_decode_m1(
        &mut self,
        pos: usize,
        token_id: i32,
        temperature: f32,
        top_p: f32,
        min_p: f32,
        rng: &mut u64,
        use_graph: bool,
    ) -> Result<i32, String> {
        let greedy = temperature <= 0.0;
        {
            let mut h_tok = self.scratch.host_tokens_pin.borrow_mut();
            h_tok.as_mut_slice().map_err(|e| e.to_string())?[0] = token_id;
            self.stream
                .copy_from_host_prefix_async(&h_tok, &self.scratch.token_ids, 1)
                .map_err(|e| e.to_string())?;
        }
        {
            let mut h_pos = self.scratch.host_pos_pin.borrow_mut();
            h_pos.as_mut_slice().map_err(|e| e.to_string())?[0] = pos as i32;
            self.stream
                .copy_from_host_async(&h_pos, &self.scratch.d_pos)
                .map_err(|e| e.to_string())?;
        }

        if greedy {
            if use_graph {
                if self.graph_decode_m1_greedy.is_none() {
                    self.stream
                        .begin_capture(CaptureMode::ThreadLocal)
                        .map_err(|e| format!("begin_capture m1 greedy: {e}"))?;
                    let body = (|| {
                        self.enqueue_target_forward(1, 0, true, false, self.dflash2.is_some(), false)?;
                        self.enqueue_target_lm_head_argmax(&self.scratch.normed, 1)
                    })();
                    let graph = self.stream.end_capture().map_err(|e| format!("end_capture m1 greedy: {e}"))?;
                    body?;
                    self.graph_decode_m1_greedy = Some(graph.instantiate().map_err(|e| e.to_string())?);
                }
                self.stream
                    .launch_graph(self.graph_decode_m1_greedy.as_ref().unwrap())
                    .map_err(|e| e.to_string())?;
            } else {
                self.enqueue_target_forward(1, 0, true, false, self.dflash2.is_some(), true)?;
                self.enqueue_target_lm_head_argmax(&self.scratch.normed, 1)?;
            }
            let h_out = self.scratch.host_argmax_pin.borrow();
            self.stream
                .copy_to_host_range_len(&self.scratch.argmax_out, 0, &h_out, 1)
                .map_err(|e| e.to_string())?;
            Ok(h_out.as_slice().map_err(|e| e.to_string())?[0])
        } else {
            if use_graph {
                if self.graph_decode_m1_logits.is_none() {
                    self.stream
                        .begin_capture(CaptureMode::ThreadLocal)
                        .map_err(|e| format!("begin_capture m1 logits: {e}"))?;
                    let body = (|| {
                        self.enqueue_target_forward(1, 0, true, false, false, false)?;
                        self.enqueue_target_lm_head_logits_m1(&self.scratch.normed)
                    })();
                    let graph = self.stream.end_capture().map_err(|e| format!("end_capture m1 logits: {e}"))?;
                    body?;
                    self.graph_decode_m1_logits = Some(graph.instantiate().map_err(|e| e.to_string())?);
                }
                self.stream
                    .launch_graph(self.graph_decode_m1_logits.as_ref().unwrap())
                    .map_err(|e| e.to_string())?;
            } else {
                self.enqueue_target_forward(1, 0, true, false, false, true)?;
                self.enqueue_target_lm_head_logits_m1(&self.scratch.normed)?;
            }
            let h_logits = self.scratch.host_logits_pin.borrow();
            self.stream
                .copy_to_host(&self.scratch.logits_f32, &h_logits)
                .map_err(|e| e.to_string())?;
            Ok(sample_logits_f32(
                h_logits.as_slice().map_err(|e| e.to_string())?,
                temperature,
                top_p,
                min_p,
                rng,
            ))
        }
    }

    fn run_dflash2_draft_m8(
        &mut self,
        pos: usize,
        anchor_tok: i32,
        use_graph: bool,
    ) -> Result<[i32; DFLASH2_DRAFT_K], String> {
        let (mask_id, ctx_len) = {
            let df = self.dflash2.as_ref().ok_or("DFlash2 not loaded")?;
            (df.cfg.mask_token_id, df.ctx_len)
        };
        {
            let df = self.dflash2.as_ref().unwrap();
            let mut h_tok = df.host_df_tokens_pin.borrow_mut();
            let sl = h_tok.as_mut_slice().map_err(|e| e.to_string())?;
            sl[0] = anchor_tok;
            for item in &mut sl[1..DFLASH2_BLOCK_M] {
                *item = mask_id;
            }
            self.stream
                .copy_from_host_async(&h_tok, &df.df_token_ids)
                .map_err(|e| e.to_string())?;
            let mut h_ctx = df.host_ctx_len_pin.borrow_mut();
            h_ctx.as_mut_slice().map_err(|e| e.to_string())?[0] = ctx_len as i32;
            self.stream
                .copy_from_host_async(&h_ctx, &df.d_ctx_len)
                .map_err(|e| e.to_string())?;
        }
        {
            let mut h_pos = self.scratch.host_pos_pin.borrow_mut();
            h_pos.as_mut_slice().map_err(|e| e.to_string())?[0] = pos as i32;
            self.stream
                .copy_from_host_async(&h_pos, &self.scratch.d_pos)
                .map_err(|e| e.to_string())?;
        }

        if use_graph {
            if self.graph_dflash2_draft_m8.is_none() {
                self.stream
                    .begin_capture(CaptureMode::ThreadLocal)
                    .map_err(|e| format!("begin_capture dflash2 m8: {e}"))?;
                let body = self.enqueue_dflash2_draft_m8(false);
                let graph = self.stream.end_capture().map_err(|e| format!("end_capture dflash2 m8: {e}"))?;
                body?;
                self.graph_dflash2_draft_m8 = Some(graph.instantiate().map_err(|e| e.to_string())?);
            }
            self.stream
                .launch_graph(self.graph_dflash2_draft_m8.as_ref().unwrap())
                .map_err(|e| e.to_string())?;
        } else {
            self.enqueue_dflash2_draft_m8(true)?;
        }

        let h_out = self.scratch.host_argmax_pin.borrow();
        self.stream
            .copy_to_host_range_len(&self.scratch.argmax_out, 0, &h_out, DFLASH2_DRAFT_K)
            .map_err(|e| e.to_string())?;
        let sl = h_out.as_slice().map_err(|e| e.to_string())?;
        let mut drafts = [0i32; DFLASH2_DRAFT_K];
        drafts.copy_from_slice(&sl[..DFLASH2_DRAFT_K]);
        Ok(drafts)
    }

    fn run_target_verify_m8(
        &mut self,
        pos: usize,
        tokens: &[i32; DFLASH2_BLOCK_M],
        use_graph: bool,
    ) -> Result<[i32; DFLASH2_BLOCK_M], String> {
        {
            let mut h_tok = self.scratch.host_tokens_pin.borrow_mut();
            h_tok.as_mut_slice().map_err(|e| e.to_string())?.copy_from_slice(tokens);
            self.stream
                .copy_from_host_prefix_async(&h_tok, &self.scratch.token_ids, DFLASH2_BLOCK_M)
                .map_err(|e| e.to_string())?;
        }
        {
            let mut h_pos = self.scratch.host_pos_pin.borrow_mut();
            h_pos.as_mut_slice().map_err(|e| e.to_string())?[0] = pos as i32;
            self.stream
                .copy_from_host_async(&h_pos, &self.scratch.d_pos)
                .map_err(|e| e.to_string())?;
        }

        if use_graph {
            if self.graph_verify_m8_greedy.is_none() {
                self.stream
                    .begin_capture(CaptureMode::ThreadLocal)
                    .map_err(|e| format!("begin_capture verify m8: {e}"))?;
                let body = (|| {
                    self.enqueue_target_forward(DFLASH2_BLOCK_M, 0, true, true, true, false)?;
                    self.enqueue_target_lm_head_argmax(&self.scratch.normed, DFLASH2_BLOCK_M)
                })();
                let graph = self.stream.end_capture().map_err(|e| format!("end_capture verify m8: {e}"))?;
                body?;
                self.graph_verify_m8_greedy = Some(graph.instantiate().map_err(|e| e.to_string())?);
            }
            self.stream
                .launch_graph(self.graph_verify_m8_greedy.as_ref().unwrap())
                .map_err(|e| e.to_string())?;
        } else {
            self.enqueue_target_forward(DFLASH2_BLOCK_M, 0, true, true, true, true)?;
            self.enqueue_target_lm_head_argmax(&self.scratch.normed, DFLASH2_BLOCK_M)?;
        }

        let h_out = self.scratch.host_argmax_pin.borrow();
        self.stream
            .copy_to_host_range_len(&self.scratch.argmax_out, 0, &h_out, DFLASH2_BLOCK_M)
            .map_err(|e| e.to_string())?;
        let sl = h_out.as_slice().map_err(|e| e.to_string())?;
        let mut verified = [0i32; DFLASH2_BLOCK_M];
        verified.copy_from_slice(&sl[..DFLASH2_BLOCK_M]);
        Ok(verified)
    }

    /// Generates completion tokens for `req`, invoking `on_token(id)` for every emitted token.
    pub fn generate<F>(
        &mut self,
        req: &GenerateRequest,
        mut on_token: F,
    ) -> Result<(Vec<i32>, GenerateStats), String>
    where
        F: FnMut(i32),
    {
        if req.prompt_ids.is_empty() {
            return Err("prompt_ids must be non-empty".to_owned());
        }
        if req.prompt_ids.len() + req.max_tokens > self.max_context {
            return Err(format!(
                "prompt ({}) + max_tokens ({}) exceeds max_context ({})",
                req.prompt_ids.len(),
                req.max_tokens,
                self.max_context
            ));
        }
        self.reset_sequence()?;

        let t_prefill = Instant::now();
        let total_p = req.prompt_ids.len();
        let h = self.cfg.hidden_size;
        let can_dflash2 = req.use_dflash2 && self.dflash2.is_some() && req.temperature <= 0.0;

        // 1. Chunked Prefill
        let mut pos = 0usize;
        let mut last_chunk_len = 0usize;
        while pos < total_p {
            let chunk = (total_p - pos).min(self.scratch.max_chunk);
            self.stream
                .copy_from_host_slice_at_async(&req.prompt_ids[pos..pos + chunk], &self.scratch.token_ids, 0)
                .map_err(|e| e.to_string())?;
            self.enqueue_target_forward(chunk, pos, false, false, can_dflash2, false)?;
            if can_dflash2 {
                self.dflash2_commit_taps(pos, chunk)?;
            }
            last_chunk_len = chunk;
            pos += chunk;
        }
        self.seq_len = total_p;

        // Sample first token from last prompt row
        self.stream
            .copy_device_range(
                &self.scratch.normed,
                (last_chunk_len - 1) * h,
                &self.scratch.final_row,
                0,
                h,
            )
            .map_err(|e| e.to_string())?;
        let mut rng = req.seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let first_tok = if req.temperature <= 0.0 {
            self.enqueue_target_lm_head_argmax(&self.scratch.final_row, 1)?;
            let h_out = self.scratch.host_argmax_pin.borrow();
            self.stream
                .copy_to_host_range_len(&self.scratch.argmax_out, 0, &h_out, 1)
                .map_err(|e| e.to_string())?;
            h_out.as_slice().map_err(|e| e.to_string())?[0]
        } else {
            self.enqueue_target_lm_head_logits_m1(&self.scratch.final_row)?;
            let h_logits = self.scratch.host_logits_pin.borrow();
            self.stream
                .copy_to_host(&self.scratch.logits_f32, &h_logits)
                .map_err(|e| e.to_string())?;
            sample_logits_f32(
                h_logits.as_slice().map_err(|e| e.to_string())?,
                req.temperature,
                req.top_p,
                req.min_p,
                &mut rng,
            )
        };
        let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;

        // 2. Decode Loop (`M=1` or `M=8` DFlash2 speculative verify + rollback)
        let t_decode = Instant::now();
        let mut emitted = Vec::with_capacity(req.max_tokens);
        let mut finish_reason = "length".to_owned();
        let mut dflash2_accepted = 0usize;
        let mut dflash2_proposed = 0usize;

        let effective_think_cap = resolve_thinking_budget(
            req.max_tokens,
            req.thinking_budget,
            req.thinking_answer_reserve,
        );
        let mut in_think = req.prompt_opens_think;
        let mut think_tokens = 0usize;

        let mut emit_one = |tok: i32,
                            emitted: &mut Vec<i32>,
                            in_think: &mut bool,
                            think_tokens: &mut usize,
                            finish: &mut String|
         -> (i32, bool) {
            let mut actual = tok;
            if *in_think {
                *think_tokens += 1;
                if let (Some(cap), Some(close_id)) = (effective_think_cap, req.think_close_id)
                    && *think_tokens >= cap
                    && actual != close_id
                {
                    actual = close_id;
                }
            }
            if Some(actual) == req.think_open_id {
                *in_think = true;
            } else if Some(actual) == req.think_close_id {
                *in_think = false;
            }
            if req.eos_ids.contains(&actual) {
                *finish = "stop".to_owned();
                return (actual, false);
            }
            emitted.push(actual);
            on_token(actual);
            (actual, emitted.len() < req.max_tokens)
        };

        let (mut cur_tok, keep_going_first) = emit_one(
            first_tok,
            &mut emitted,
            &mut in_think,
            &mut think_tokens,
            &mut finish_reason,
        );
        if !keep_going_first {
            let decode_ms = t_decode.elapsed().as_secs_f64() * 1000.0;
            return Ok((
                emitted.clone(),
                GenerateStats {
                    prompt_tokens: total_p,
                    generated_tokens: emitted.len(),
                    prefill_ms,
                    decode_ms,
                    decode_tok_s: 0.0,
                    dflash2_accepted: 0,
                    dflash2_proposed: 0,
                    finish_reason,
                },
            ));
        }

        let use_graph = req.use_cuda_graphs && self.default_cuda_graphs;
        while emitted.len() < req.max_tokens {
            let remaining = req.max_tokens - emitted.len();
            let near_think_cap = in_think
                && effective_think_cap
                    .is_some_and(|cap| think_tokens + DFLASH2_BLOCK_M >= cap);
            let fits_block = self.seq_len + DFLASH2_BLOCK_M <= self.max_context;

            if profile_round_enabled() && can_dflash2 && !use_graph && emitted.len() == 1 {
                let base_pos = self.seq_len;
                let t0 = Instant::now();
                let drafts = self.run_dflash2_draft_m8(base_pos, cur_tok, false)?;
                let draft_ms = t0.elapsed().as_secs_f64() * 1000.0;
                dflash2_proposed += DFLASH2_DRAFT_K;

                let mut verify_in = [0i32; DFLASH2_BLOCK_M];
                verify_in[0] = cur_tok;
                verify_in[1..DFLASH2_BLOCK_M].copy_from_slice(&drafts);
                let t1 = Instant::now();
                let verified = self.run_target_verify_m8(base_pos, &verify_in, false)?;
                let verify_ms = t1.elapsed().as_secs_f64() * 1000.0;

                let accepted = count_accepted_drafts(&drafts, &verified);
                dflash2_accepted += accepted;
                let t2 = Instant::now();
                if accepted < DFLASH2_DRAFT_K {
                    self.restore_gdn_snapshot_slot(accepted)?;
                }
                let committed = accepted + 1;
                self.seq_len = base_pos + committed;
                self.dflash2_commit_taps(base_pos, committed)?;
                self.stream.synchronize().map_err(|e| e.to_string())?;
                let commit_ms = t2.elapsed().as_secs_f64() * 1000.0;
                eprintln!(
                    "[QWEN38_PROFILE] round1 (no-graph): draft={draft_ms:.2}ms verify={verify_ms:.2}ms commit+rb={commit_ms:.2}ms (accepted={accepted})"
                );
                let mut keep_going = true;
                for &t in &drafts[..accepted] {
                    let (_, cont) = emit_one(t, &mut emitted, &mut in_think, &mut think_tokens, &mut finish_reason);
                    if !cont {
                        keep_going = false;
                        break;
                    }
                }
                if !keep_going {
                    break;
                }
                let bonus = verified[accepted];
                let (actual_bonus, cont_bonus) = emit_one(bonus, &mut emitted, &mut in_think, &mut think_tokens, &mut finish_reason);
                cur_tok = actual_bonus;
                if !cont_bonus {
                    break;
                }
                continue;
            }
            if can_dflash2 && !near_think_cap && remaining >= 2 && fits_block {
                let base_pos = self.seq_len;
                let drafts = self.run_dflash2_draft_m8(base_pos, cur_tok, use_graph)?;
                dflash2_proposed += DFLASH2_DRAFT_K;

                let mut verify_in = [0i32; DFLASH2_BLOCK_M];
                verify_in[0] = cur_tok;
                verify_in[1..DFLASH2_BLOCK_M].copy_from_slice(&drafts);
                let verified = self.run_target_verify_m8(base_pos, &verify_in, use_graph)?;

                let accepted = count_accepted_drafts(&drafts, &verified);
                dflash2_accepted += accepted;

                // Zero-replay GDN rollback from snapshot slot `accepted`!
                if accepted < DFLASH2_DRAFT_K {
                    self.restore_gdn_snapshot_slot(accepted)?;
                }
                let committed = accepted + 1;
                self.seq_len = base_pos + committed;

                // Commit the `accepted + 1` verified target taps into DFlash2's SWA ring KV
                self.dflash2_commit_taps(base_pos, committed)?;

                let mut keep_going = true;
                for &t in &drafts[..accepted] {
                    let (_, cont) = emit_one(
                        t,
                        &mut emitted,
                        &mut in_think,
                        &mut think_tokens,
                        &mut finish_reason,
                    );
                    if !cont {
                        keep_going = false;
                        break;
                    }
                }
                if !keep_going {
                    break;
                }
                let bonus = verified[accepted];
                let (actual_bonus, cont_bonus) = emit_one(
                    bonus,
                    &mut emitted,
                    &mut in_think,
                    &mut think_tokens,
                    &mut finish_reason,
                );
                cur_tok = actual_bonus;
                if !cont_bonus {
                    break;
                }
            } else {
                let base_pos = self.seq_len;
                let next_tok = self.run_decode_m1(
                    base_pos,
                    cur_tok,
                    req.temperature,
                    req.top_p,
                    req.min_p,
                    &mut rng,
                    use_graph,
                )?;
                self.seq_len += 1;
                if can_dflash2 {
                    self.dflash2_commit_taps(base_pos, 1)?;
                }
                let (actual, cont) = emit_one(
                    next_tok,
                    &mut emitted,
                    &mut in_think,
                    &mut think_tokens,
                    &mut finish_reason,
                );
                cur_tok = actual;
                if !cont {
                    break;
                }
            }
        }

        let decode_ms = t_decode.elapsed().as_secs_f64() * 1000.0;
        let gen_n = emitted.len();
        let decode_tok_s = if decode_ms > 0.0 && gen_n > 1 {
            (gen_n - 1) as f64 / (decode_ms / 1000.0)
        } else {
            0.0
        };
        Ok((
            emitted,
            GenerateStats {
                prompt_tokens: total_p,
                generated_tokens: gen_n,
                prefill_ms,
                decode_ms,
                decode_tok_s,
                dflash2_accepted,
                dflash2_proposed,
                finish_reason,
            },
        ))
    }
}

/// Counts exact greedy prefix matches between `drafts[0..7]` and target `verified[0..8]`.
/// `verified[accepted]` is always the exact bonus/correction token!
pub fn count_accepted_drafts(
    drafts: &[i32; DFLASH2_DRAFT_K],
    verified: &[i32; DFLASH2_BLOCK_M],
) -> usize {
    let mut accepted = 0usize;
    for i in 0..DFLASH2_DRAFT_K {
        if verified[i] == drafts[i] {
            accepted += 1;
        } else {
            break;
        }
    }
    accepted
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nvfp4_dequant_global_scale_inverts_unsloth_and_preserves_modelopt() {
        let inv = nvfp4_dequant_global_scale(true, 125.0).unwrap();
        assert!((inv - 0.008).abs() < 1e-7);

        let direct = nvfp4_dequant_global_scale(false, 0.008).unwrap();
        assert!((direct - 0.008).abs() < 1e-7);

        assert!(nvfp4_dequant_global_scale(true, 0.0).is_err());
        assert!(nvfp4_dequant_global_scale(true, -1.0).is_err());
        assert!(nvfp4_dequant_global_scale(false, f32::NAN).is_err());
    }

    #[test]
    fn dflash2_speculative_acceptance_and_bonus_token_contract() {
        let drafts = [10, 20, 30, 40, 50, 60, 70];
        let verified_all = [10, 20, 30, 40, 50, 60, 70, 80];
        assert_eq!(count_accepted_drafts(&drafts, &verified_all), 7);
        assert_eq!(verified_all[7], 80);

        let verified_partial = [10, 20, 99, 40, 50, 60, 70, 80];
        assert_eq!(count_accepted_drafts(&drafts, &verified_partial), 2);
        assert_eq!(verified_partial[2], 99);

        let verified_zero = [11, 20, 30, 40, 50, 60, 70, 80];
        assert_eq!(count_accepted_drafts(&drafts, &verified_zero), 0);
        assert_eq!(verified_zero[0], 11);
    }

    #[test]
    fn reused_thinking_budget_and_sampler_match_contract() {
        assert_eq!(resolve_thinking_budget(256, Some(64), None), Some(64));
        assert_eq!(resolve_thinking_budget(256, None, Some(64)), Some(191));
        assert_eq!(resolve_thinking_budget(256, Some(200), Some(64)), Some(191));

        let logits = vec![-1.0, 2.5, 4.0, 3.9, 0.0];
        let mut rng = 777u64;
        assert_eq!(sample_logits_f32(&logits, 0.0, 1.0, 0.0, &mut rng), 2);
    }

    #[test]
    fn q38_dynamic_sm_scaling_across_70_to_126_sms() {
        for (sms, exp_p8, exp_p16, exp_gqa, exp_conv_blk, exp_restore) in [
            (70, 560, 1120, 32, 256, 8),
            (74, 592, 1184, 32, 256, 8),
            (80, 640, 1280, 32, 128, 8),
            (108, 864, 1728, 54, 64, 14),
            (122, 976, 1952, 61, 64, 16),
            (126, 1008, 2016, 63, 64, 16),
        ] {
            assert_eq!(q38_argmax_splits(sms), exp_p8);
            assert_eq!(q38_persistent_grid_8(100_000, sms), exp_p8);
            assert_eq!(q38_persistent_grid_16(100_000, sms), exp_p16);
            assert_eq!(q38_gqa_decode_splits(sms, 4), exp_gqa);
            assert_eq!(q38_gdn_conv_block_dim(sms), exp_conv_blk);
            assert_eq!(q38_gdn_restore_sub_tiles(sms, 48), exp_restore);
            // Zero 2x tail wave on 108/122/126 SMs (`4 * gqa == 2 * sms`).
            if sms >= 108 {
                assert_eq!(4 * q38_gqa_decode_splits(sms, 4), 2 * sms);
            }
        }
    }
}
