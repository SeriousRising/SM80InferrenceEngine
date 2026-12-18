//! Single-card SM80 native execution engine for Mistral 5 NemoChonk Nano (95B-A7B, MXFP4).
//!
//! Architecture:
//! - Host-resident `tok_embeddings.weight` (`1.50 GiB`, zero VRAM)
//! - GPU-side Marlin W8A16 dense projections (`GDP + DSA + Shared + Dense FFN + MTP`) or BF16
//! - Direct linear SM80 MXFP4 MoE (`512E`, top-10, `clamped_relu2`, zero-block skip)
//! - 32L GDP (`num_householder=3`), 8L DSA NoPE MQA (`528 B/tok` FP8 KV + `132 B/tok` Indexer),
//!   3-stream Wide Residual, MTP (`depth=3`) speculative decoding, and Pixtral 30L ViT.

use std::cell::RefCell;
use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Instant;

use crate::cuda::{
    Blas, CaptureMode, Context, DeviceBuffer, GraphExec, KernelArg, LaunchConfig, PinnedBuffer,
    Stream, SyncEvent,
};
use crate::executor::TensorBuffer;
use crate::executor::marlin_dense::{MarlinDenseBackend, MarlinDenseTiles};

use super::config::{
    BlockSpec, FfnKind, MixerKind, NemoChonkConfig, NemoChonkFootprint, ShardedSafetensors,
};
use super::kernels::NemoChonkKernels;
use super::tekken::{TOK_EOS, TOK_IMG, TOK_THINK, TOK_THINK_END};
use super::vision::{PixtralVisionEncoder, preprocess_rgb_image};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DensePrecision {
    Bf16,
    RowMajorW8a16,
    MarlinW8a16,
}

impl DensePrecision {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "bf16" => Ok(Self::Bf16),
            "w8a16" | "rowmajor-w8a16" => Ok(Self::RowMajorW8a16),
            "marlin-w8a16" => Ok(Self::MarlinW8a16),
            _ => Err(format!(
                "invalid dense precision `{s}` (expected bf16|w8a16|marlin-w8a16)"
            )),
        }
    }

    pub fn is_w8a16(&self) -> bool {
        matches!(self, Self::RowMajorW8a16 | Self::MarlinW8a16)
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::RowMajorW8a16 => "w8a16",
            Self::MarlinW8a16 => "marlin-w8a16",
        }
    }
}

#[derive(Clone, Debug)]
pub struct NemoChonkEngineConfig {
    pub model_dir: PathBuf,
    pub kernels_dir: PathBuf,
    pub marlin_dense_kernels_dir: Option<PathBuf>,
    pub cublaslt: Option<PathBuf>,
    pub device: i32,
    pub max_context: usize,
    pub precision: DensePrecision,
    pub lm_head_precision: DensePrecision,
    pub load_vision: bool,
    pub load_mtp: bool,
    pub mtp_draft_steps: usize,
    pub verify_sha256: bool,
}

#[derive(Clone, Debug)]
pub struct ImageInput {
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<u8>,
}

#[derive(Clone, Debug)]
pub struct GenerateRequest {
    pub prompt_ids: Vec<i32>,
    pub images: Vec<ImageInput>,
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub seed: u64,
    pub thinking_budget: Option<usize>,
    pub thinking_answer_reserve: Option<usize>,
    pub use_mtp: bool,
    pub mtp_steps: Option<usize>,
    pub use_cuda_graphs: bool,
}

#[derive(Clone, Debug)]
pub struct GenerateStats {
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub decode_tok_s: f64,
    pub mtp_accepted: usize,
    pub mtp_proposed: usize,
    pub finish_reason: String,
}

enum LinearWeight<'ctx> {
    Bf16(DeviceBuffer<'ctx, u16>),
    RowMajorW8a16 {
        weight: DeviceBuffer<'ctx, u8>,
        scales: DeviceBuffer<'ctx, f32>,
    },
    RowMajorW4g32A16 {
        weight: DeviceBuffer<'ctx, u8>,
        scales: DeviceBuffer<'ctx, u16>,
    },
    MarlinW8a16 {
        weight: DeviceBuffer<'ctx, u8>,
        scales: DeviceBuffer<'ctx, u16>,
    },
    #[allow(dead_code)]
    MarlinW4a16 {
        weight: DeviceBuffer<'ctx, u8>,
        scales: DeviceBuffer<'ctx, u16>,
    },
}

struct WideConnWeights<'ctx> {
    read_logit: DeviceBuffer<'ctx, u16>,
    write_logit: DeviceBuffer<'ctx, u16>,
    ret_logit: DeviceBuffer<'ctx, u16>,
}

struct GdpWeights<'ctx> {
    /// Fused `[wq(3072); wk(9216); wv(4608); wo_gate(1536)]` -> `[18432, 3072]`.
    w_qkvg: LinearWeight<'ctx>,
    wo: LinearWeight<'ctx>,
    /// Fused `[w_decay(24); w_beta(72)]` -> `[96, 3072]`.
    w_db: DeviceBuffer<'ctx, u16>,
    q_conv1d: DeviceBuffer<'ctx, u16>,
    k_conv1d: DeviceBuffer<'ctx, u16>,
    v_conv1d: DeviceBuffer<'ctx, u16>,
    a_log: DeviceBuffer<'ctx, u16>,
    dt_bias: DeviceBuffer<'ctx, u16>,
    o_norm: DeviceBuffer<'ctx, u16>,
}

struct DsaWeights<'ctx> {
    /// Fused `[wq(4096); wk(256); wv(256)]` -> `[4608, 3072]`.
    w_qkv: LinearWeight<'ctx>,
    wo: LinearWeight<'ctx>,
    idx_q_norm_w: DeviceBuffer<'ctx, u16>,
    idx_q_norm_b: DeviceBuffer<'ctx, u16>,
    idx_wq_b: LinearWeight<'ctx>,
    /// Fused `[idx_wk(128); idx_weights_proj(4)]` -> `[132, 3072]`.
    w_idx_kw: DeviceBuffer<'ctx, u16>,
    idx_k_norm_w: DeviceBuffer<'ctx, u16>,
    idx_k_norm_b: DeviceBuffer<'ctx, u16>,
}

struct DenseFfnWeights<'ctx> {
    ffn_norm: DeviceBuffer<'ctx, u16>,
    ffn_conn: WideConnWeights<'ctx>,
    w1: LinearWeight<'ctx>,
    w2: LinearWeight<'ctx>,
}

struct MoeWeights<'ctx> {
    ffn_norm: DeviceBuffer<'ctx, u16>,
    ffn_conn: Option<WideConnWeights<'ctx>>,
    shortcut_norm: DeviceBuffer<'ctx, u16>,
    shortcut_reader: Option<DeviceBuffer<'ctx, u16>>,
    /// Fused `[gate(512); down_proj(768)]` -> `[1280, 3072]` BF16.
    w_gate_down: DeviceBuffer<'ctx, u16>,
    router_biases: DeviceBuffer<'ctx, f32>,
    latent_norm: DeviceBuffer<'ctx, u16>,
    up_proj: LinearWeight<'ctx>,
    shared_w1: LinearWeight<'ctx>,
    shared_w2: LinearWeight<'ctx>,
    // Packed contiguous [num_experts, N, K/2] and [num_experts, N, K/32]
    exp_w1: DeviceBuffer<'ctx, u8>,
    exp_s1: DeviceBuffer<'ctx, u8>,
    exp_w2: DeviceBuffer<'ctx, u8>,
    exp_s2: DeviceBuffer<'ctx, u8>,
}

enum MixerWeights<'ctx> {
    Gdp(GdpWeights<'ctx>),
    Dsa(DsaWeights<'ctx>),
}

enum FfnWeights<'ctx> {
    None,
    Dense(DenseFfnWeights<'ctx>),
    Moe(MoeWeights<'ctx>),
}

struct BlockWeights<'ctx> {
    _spec: BlockSpec,
    attn_norm: DeviceBuffer<'ctx, u16>,
    attn_conn: WideConnWeights<'ctx>,
    mixer: MixerWeights<'ctx>,
    ffn: FfnWeights<'ctx>,
    gdp_state_idx: Option<usize>,
    dsa_state_idx: Option<usize>,
}

struct MtpWeights<'ctx> {
    norm_e: DeviceBuffer<'ctx, u16>,
    norm_h: DeviceBuffer<'ctx, u16>,
    linear: LinearWeight<'ctx>,
    attn_norm: DeviceBuffer<'ctx, u16>,
    dsa: DsaWeights<'ctx>,
    moe: MoeWeights<'ctx>,
    final_norm: DeviceBuffer<'ctx, u16>,
}

struct GdpStateBufs<'ctx> {
    conv_q: DeviceBuffer<'ctx, u16>,
    conv_k: DeviceBuffer<'ctx, u16>,
    conv_v: DeviceBuffer<'ctx, u16>,
    ssm: DeviceBuffer<'ctx, f32>,
    // Snapshot for MTP verify rollback (stores pre-verify state)
    snap_conv_q: Option<DeviceBuffer<'ctx, u16>>,
    snap_conv_k: Option<DeviceBuffer<'ctx, u16>>,
    snap_conv_v: Option<DeviceBuffer<'ctx, u16>>,
    snap_ssm: Option<DeviceBuffer<'ctx, f32>>,
}

struct DsaStateBufs<'ctx> {
    kv_cache: DeviceBuffer<'ctx, u8>,     // [max_ctx, 528] FP8 or [max_ctx, 1024] BF16
    idx_k_cache: DeviceBuffer<'ctx, u8>,  // [max_ctx, 132] FP8
    kv_is_fp8: bool,
}

struct Scratch<'ctx> {
    max_chunk: usize,
    blas_ws: DeviceBuffer<'ctx, u8>,
    streams: DeviceBuffer<'ctx, u16>,     // [max_chunk, 3, D]
    embeds: DeviceBuffer<'ctx, u16>,      // [max_chunk, D]
    x_mixer: DeviceBuffer<'ctx, u16>,     // [max_chunk, D]
    x_shortcut: DeviceBuffer<'ctx, u16>,  // [max_chunk, D]
    x_ffn: DeviceBuffer<'ctx, u16>,       // [max_chunk, D]
    y_mixer: DeviceBuffer<'ctx, u16>,     // [max_chunk, D]
    y_routed: DeviceBuffer<'ctx, u16>,    // [max_chunk, D]
    y_shared: DeviceBuffer<'ctx, u16>,    // [max_chunk, D]
    // GDP scratch (packed qkvg + packed db + Chunkwise WY Tensor-Core prefill factors)
    gdp_qkvg: DeviceBuffer<'ctx, u16>,
    gdp_q_c: DeviceBuffer<'ctx, u16>,
    gdp_k_c: DeviceBuffer<'ctx, u16>,
    gdp_v_c: DeviceBuffer<'ctx, u16>,
    gdp_db: DeviceBuffer<'ctx, u16>,
    gdp_y: DeviceBuffer<'ctx, u16>,
    gdp_o: DeviceBuffer<'ctx, u16>,
    wy_w: DeviceBuffer<'ctx, u16>,
    wy_u: DeviceBuffer<'ctx, u16>,
    wy_kdec_t: DeviceBuffer<'ctx, u16>,
    wy_qdec: DeviceBuffer<'ctx, u16>,
    wy_mq: DeviceBuffer<'ctx, u16>,
    wy_decay: DeviceBuffer<'ctx, f32>,
    // Reusable BF16 dequant scratch for RowMajorW8a16 + cuBLASLt prefill
    w8_deq: DeviceBuffer<'ctx, u16>,
    // DSA scratch (packed qkv + packed idx_kw)
    dsa_qkv: DeviceBuffer<'ctx, u16>,
    dsa_idx_qn: DeviceBuffer<'ctx, u16>,
    dsa_idx_q: DeviceBuffer<'ctx, u16>,
    dsa_idx_kw: DeviceBuffer<'ctx, u16>,
    dsa_idx_k: DeviceBuffer<'ctx, u16>,
    dsa_idx_q_fp8: DeviceBuffer<'ctx, u8>,
    dsa_idx_w_eff: DeviceBuffer<'ctx, f32>,
    dsa_scores: DeviceBuffer<'ctx, f32>,
    dsa_sel: DeviceBuffer<'ctx, i32>,
    dsa_valid: DeviceBuffer<'ctx, i32>,
    dsa_partial_o: DeviceBuffer<'ctx, f32>,
    dsa_partial_lse: DeviceBuffer<'ctx, f32>,
    dsa_attn_out: DeviceBuffer<'ctx, u16>,
    // FFN / MoE scratch
    dense_inter: DeviceBuffer<'ctx, u16>,
    shared_inter: DeviceBuffer<'ctx, u16>,
    router_logits: DeviceBuffer<'ctx, f32>,
    topk_ids: DeviceBuffer<'ctx, i32>,
    topk_weights: DeviceBuffer<'ctx, f32>,
    moe_z: DeviceBuffer<'ctx, u16>,
    moe_act: DeviceBuffer<'ctx, u16>,
    moe_nz_mask: DeviceBuffer<'ctx, u32>,
    moe_y_exp: DeviceBuffer<'ctx, u16>,
    moe_y_norm: DeviceBuffer<'ctx, u16>,
    moe_sorted_pairs: DeviceBuffer<'ctx, i32>,
    moe_tile_expert: DeviceBuffer<'ctx, i32>,
    moe_tile_start: DeviceBuffer<'ctx, i32>,
    moe_tile_len: DeviceBuffer<'ctx, i32>,
    moe_num_tiles: DeviceBuffer<'ctx, i32>,
    // MTP scratch
    mtp_e_norm: DeviceBuffer<'ctx, u16>,
    mtp_h_norm: DeviceBuffer<'ctx, u16>,
    mtp_concat: DeviceBuffer<'ctx, u16>,
    mtp_res: DeviceBuffer<'ctx, u16>,
    // Logits & argmax
    logits_f32: DeviceBuffer<'ctx, f32>,
    logits_bf16: DeviceBuffer<'ctx, u16>,
    argmax_vals: DeviceBuffer<'ctx, f32>,
    argmax_ids: DeviceBuffer<'ctx, i32>,
    argmax_out: DeviceBuffer<'ctx, i32>,
    // Device-side position scalars & self-resetting atomic barrier for static CUDA Graph capture
    d_pos: DeviceBuffer<'ctx, i32>,
    d_mtp_pos: DeviceBuffer<'ctx, i32>,
    barrier_cnt: DeviceBuffer<'ctx, i32>,
    // Pinned host staging buffers for zero-copy async HtoD/DtoH on M<=4 decode/MTP steps
    host_embeds_pin: RefCell<PinnedBuffer<'ctx, u16>>,
    host_pos_pin: RefCell<PinnedBuffer<'ctx, i32>>,
    host_argmax_pin: RefCell<PinnedBuffer<'ctx, i32>>,
    num_kv_splits_decode: u32,
    num_kv_splits_prefill: u32,
    num_argmax_splits: u32,
}

pub struct NemoChonkEngine<'ctx> {
    pub cfg: NemoChonkConfig,
    pub footprint: NemoChonkFootprint,
    pub max_context: usize,
    pub precision: DensePrecision,
    pub mtp_draft_steps: usize,
    pub load_time_s: f64,
    pub measured_vram_bytes: usize,
    pub shard_sha256: Vec<String>,
    ctx: &'ctx Context,
    stream: Stream<'ctx>,
    aux_stream: Stream<'ctx>,
    ev_fork: SyncEvent<'ctx>,
    ev_join: SyncEvent<'ctx>,
    blas: Blas<'ctx>,
    kernels: NemoChonkKernels<'ctx>,
    marlin: Option<MarlinDenseBackend<'ctx>>,
    vision: Option<PixtralVisionEncoder<'ctx>>,
    /// Host-resident `tok_embeddings.weight` (`[vocab_size, dim]` BF16 u16).
    host_embeddings: Vec<u16>,
    final_readout_logit: DeviceBuffer<'ctx, u16>,
    final_norm: DeviceBuffer<'ctx, u16>,
    lm_head: LinearWeight<'ctx>,
    /// Lossless W4A16 Marlin copy of `output.weight` for fast MTP drafting (`0.38 GiB`, `~0.25 ms`).
    draft_lm_head: Option<LinearWeight<'ctx>>,
    blocks: Vec<BlockWeights<'ctx>>,
    gdp_states: Vec<GdpStateBufs<'ctx>>,
    gdp_snap_table: Option<DeviceBuffer<'ctx, u64>>,
    dsa_states: Vec<DsaStateBufs<'ctx>>,
    mtp: Option<MtpWeights<'ctx>>,
    mtp_dsa_state: Option<DsaStateBufs<'ctx>>,
    scratch: Scratch<'ctx>,
    // Lazily captured static CUDA Graphs for decode (M=1), MTP verify (M=2..4), and MTP commit/draft (M=1..4)
    graph_decode_m1_greedy: Option<GraphExec<'ctx>>,
    graph_decode_m1_logits: Option<GraphExec<'ctx>>,
    graph_verify_m: [Option<GraphExec<'ctx>>; 3],
    graph_mtp_m: [Option<GraphExec<'ctx>>; 4],
    seq_len: usize,
}

impl<'ctx> NemoChonkEngine<'ctx> {
    fn quantize_bf16_to_rowmajor_w8(
        ctx: &'ctx Context,
        kernels: &NemoChonkKernels<'ctx>,
        stream: &Stream<'ctx>,
        bf16_buf: &DeviceBuffer<'ctx, u16>,
        n: usize,
        k: usize,
        tag: &str,
    ) -> Result<LinearWeight<'ctx>, String> {
        let weight = ctx
            .allocate::<u8>(n * k)
            .map_err(|e| format!("alloc w8 weight {tag}: {e}"))?;
        let scales = ctx
            .allocate::<f32>(n)
            .map_err(|e| format!("alloc w8 scales {tag}: {e}"))?;
        stream
            .launch(
                &kernels.quantize_bf16_to_w8_rowmajor,
                LaunchConfig::new([n as u32, 1, 1], [256, 1, 1], 0),
                &[
                    bf16_buf.as_arg(),
                    weight.as_arg(),
                    scales.as_arg(),
                    KernelArg::from(n as i32),
                    KernelArg::from(k as i32),
                ],
            )
            .map_err(|e| format!("quantize w8 {tag} [{n},{k}]: {e}"))?;
        stream.synchronize().map_err(|e| e.to_string())?;
        Ok(LinearWeight::RowMajorW8a16 { weight, scales })
    }

    fn quantize_bf16_to_rowmajor_w4g32(
        ctx: &'ctx Context,
        kernels: &NemoChonkKernels<'ctx>,
        stream: &Stream<'ctx>,
        bf16_buf: &DeviceBuffer<'ctx, u16>,
        n: usize,
        k: usize,
        tag: &str,
    ) -> Result<LinearWeight<'ctx>, String> {
        let weight = ctx
            .allocate::<u8>(n * (k / 2))
            .map_err(|e| format!("alloc w4g32 weight {tag}: {e}"))?;
        let scales = ctx
            .allocate::<u16>(n * (k / 32))
            .map_err(|e| format!("alloc w4g32 scales {tag}: {e}"))?;
        stream
            .launch(
                &kernels.quantize_bf16_to_w4g32_rowmajor,
                LaunchConfig::new([n as u32, 1, 1], [256, 1, 1], 0),
                &[
                    bf16_buf.as_arg(),
                    weight.as_arg(),
                    scales.as_arg(),
                    KernelArg::from(n as i32),
                    KernelArg::from(k as i32),
                ],
            )
            .map_err(|e| format!("quantize w4g32 {tag} [{n},{k}]: {e}"))?;
        stream.synchronize().map_err(|e| e.to_string())?;
        Ok(LinearWeight::RowMajorW4g32A16 { weight, scales })
    }

    fn convert_linear(
        ctx: &'ctx Context,
        kernels: &NemoChonkKernels<'ctx>,
        marlin: Option<&MarlinDenseBackend<'ctx>>,
        stream: &Stream<'ctx>,
        bf16_buf: DeviceBuffer<'ctx, u16>,
        precision: DensePrecision,
        n: usize,
        k: usize,
        tag: &str,
    ) -> Result<LinearWeight<'ctx>, String> {
        match precision {
            DensePrecision::Bf16 => Ok(LinearWeight::Bf16(bf16_buf)),
            DensePrecision::RowMajorW8a16 => {
                let lw = Self::quantize_bf16_to_rowmajor_w8(ctx, kernels, stream, &bf16_buf, n, k, tag)?;
                drop(bf16_buf);
                Ok(lw)
            }
            DensePrecision::MarlinW8a16 => {
                let m = marlin.ok_or_else(|| {
                    "Marlin W8A16 requested without --marlin-dense-kernels".to_owned()
                })?;
                let mut tmp = HashMap::new();
                m.quantize_and_repack_bf16_tensor(stream, &mut tmp, &bf16_buf, "w", "s", n, k)
                    .map_err(|e| format!("marlin w8a16 repack {tag} [{n},{k}]: {e}"))?;
                let weight = match tmp.remove("w.marlin") {
                    Some(TensorBuffer::U8(b)) => b,
                    _ => return Err(format!("missing repacked U8 weight for {tag}")),
                };
                let scales = match tmp.remove("s.marlin") {
                    Some(TensorBuffer::Bf16(b)) => b,
                    _ => return Err(format!("missing repacked BF16 scales for {tag}")),
                };
                stream.synchronize().map_err(|e| e.to_string())?;
                drop(bf16_buf);
                Ok(LinearWeight::MarlinW8a16 { weight, scales })
            }
        }
    }

    pub fn load(ctx: &'ctx Context, ecfg: &NemoChonkEngineConfig) -> Result<Self, String> {
        let t0 = Instant::now();
        let cfg = NemoChonkConfig::from_dir(&ecfg.model_dir)?;
        let w8a16 = ecfg.precision.is_w8a16();
        let footprint = cfg.estimate_footprint(
            ecfg.max_context,
            w8a16,
            ecfg.load_vision,
            ecfg.load_mtp,
        )?;
        let (free_b, total_b) = ctx.memory_info().map_err(|e| e.to_string())?;
        if footprint.total_vram_bytes > free_b {
            return Err(format!(
                "estimated VRAM {:.2} GiB exceeds free {:.2} GiB (total {:.2} GiB)",
                footprint.total_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                free_b as f64 / (1024.0 * 1024.0 * 1024.0),
                total_b as f64 / (1024.0 * 1024.0 * 1024.0),
            ));
        }

        let stream = ctx.stream().map_err(|e| format!("create stream: {e}"))?;
        let aux_stream = ctx.stream().map_err(|e| format!("create aux_stream: {e}"))?;
        let ev_fork = ctx.sync_event().map_err(|e| format!("create ev_fork: {e}"))?;
        let ev_join = ctx.sync_event().map_err(|e| format!("create ev_join: {e}"))?;
        let blas = Blas::new(ctx, ecfg.cublaslt.as_deref())
            .map_err(|e| format!("init cuBLASLt: {e}"))?;
        let kernels = NemoChonkKernels::load(ctx, &ecfg.kernels_dir)?;

        let need_marlin = ecfg.precision == DensePrecision::MarlinW8a16
            || ecfg.lm_head_precision == DensePrecision::MarlinW8a16;
        let marlin = if need_marlin {
            let dir = ecfg.marlin_dense_kernels_dir.as_deref().ok_or_else(|| {
                "--marlin-dense-kernels is required for Marlin W8A16/W4A16".to_owned()
            })?;
            let backend = MarlinDenseBackend::load_with_p1_options(
                ctx,
                &stream,
                dir,
                MarlinDenseTiles::Wide,
                true,  // fast_decode 3-stage m8
                None,
                false,
                true,  // sk4_decode
                false, // aux workspace
                true,  // batch_decode
                false, // native wide Marlin tiles
                0,
                None,
                ecfg.load_mtp, // load W4A16 kernels for lossless MTP draft head
            )
            .map_err(|e| format!("load MarlinDenseBackend: {e}"))?;
            Some(backend)
        } else {
            None
        };

        let sf = ShardedSafetensors::open(&ecfg.model_dir, ecfg.verify_sha256)?;
        let shard_sha256 = sf.shard_sha256.clone();

        let upload_bf16 = |name: &str| -> Result<DeviceBuffer<'ctx, u16>, String> {
            let (_meta, data) = sf.read_bf16_u16(name)?;
            let buf = ctx
                .allocate::<u16>(data.len())
                .map_err(|e| format!("alloc {name}: {e}"))?;
            stream
                .copy_from_host_slice_at_async(&data, &buf, 0)
                .map_err(|e| format!("upload {name}: {e}"))?;
            Ok(buf)
        };
        let upload_concat_bf16 = |names: &[String]| -> Result<DeviceBuffer<'ctx, u16>, String> {
            let mut combined: Vec<u16> = Vec::new();
            for name in names {
                let (_meta, data) = sf.read_bf16_u16(name)?;
                combined.extend_from_slice(&data);
            }
            let buf = ctx
                .allocate::<u16>(combined.len())
                .map_err(|e| format!("alloc concat {:?}: {e}", names.first()))?;
            stream
                .copy_from_host_slice_at_async(&combined, &buf, 0)
                .map_err(|e| format!("upload concat {:?}: {e}", names.first()))?;
            Ok(buf)
        };
        let upload_f32 = |name: &str| -> Result<DeviceBuffer<'ctx, f32>, String> {
            let (_meta, data) = sf.read_f32(name)?;
            let buf = ctx
                .allocate::<f32>(data.len())
                .map_err(|e| format!("alloc {name}: {e}"))?;
            stream
                .copy_from_host_slice_at_async(&data, &buf, 0)
                .map_err(|e| format!("upload {name}: {e}"))?;
            Ok(buf)
        };
        let upload_linear = |name: &str, n: usize, k: usize| -> Result<LinearWeight<'ctx>, String> {
            let bf16 = upload_bf16(name)?;
            Self::convert_linear(ctx, &kernels, marlin.as_ref(), &stream, bf16, ecfg.precision, n, k, name)
        };
        let upload_concat_linear =
            |names: &[String], n: usize, k: usize, tag: &str| -> Result<LinearWeight<'ctx>, String> {
                let bf16 = upload_concat_bf16(names)?;
                Self::convert_linear(ctx, &kernels, marlin.as_ref(), &stream, bf16, ecfg.precision, n, k, tag)
            };
        let upload_conn = |prefix: &str| -> Result<WideConnWeights<'ctx>, String> {
            Ok(WideConnWeights {
                read_logit: upload_bf16(&format!("{prefix}.reader.read_logit"))?,
                write_logit: upload_bf16(&format!("{prefix}.writer.write_logit"))?,
                ret_logit: upload_bf16(&format!("{prefix}.writer.discount.retention_logit"))?,
            })
        };
        let upload_dsa = |prefix: &str| -> Result<DsaWeights<'ctx>, String> {
            let d = cfg.dim;
            let qn = cfg.n_heads * cfg.head_dim;
            let kvn = cfg.head_dim;
            let iqn = cfg.dsa.n_heads * cfg.dsa.head_dim;
            let qkv_names = [
                format!("{prefix}.attention.wq.weight"),
                format!("{prefix}.attention.wk.weight"),
                format!("{prefix}.attention.wv.weight"),
            ];
            let idx_kw_names = [
                format!("{prefix}.attention.indexer.wk.weight"),
                format!("{prefix}.attention.indexer.weights_proj.weight"),
            ];
            Ok(DsaWeights {
                w_qkv: upload_concat_linear(&qkv_names, qn + 2 * kvn, d, &format!("{prefix}.dsa.qkv"))?,
                wo: upload_linear(&format!("{prefix}.attention.wo.weight"), d, qn)?,
                idx_q_norm_w: upload_bf16(&format!("{prefix}.attention.indexer.q_input_norm.weight"))?,
                idx_q_norm_b: upload_bf16(&format!("{prefix}.attention.indexer.q_input_norm.bias"))?,
                idx_wq_b: upload_linear(&format!("{prefix}.attention.indexer.wq_b.weight"), iqn, d)?,
                w_idx_kw: upload_concat_bf16(&idx_kw_names)?,
                idx_k_norm_w: upload_bf16(&format!("{prefix}.attention.indexer.k_norm.weight"))?,
                idx_k_norm_b: upload_bf16(&format!("{prefix}.attention.indexer.k_norm.bias"))?,
            })
        };
        let mut moe_stage_w1: Vec<u8> = Vec::new();
        let mut moe_stage_s1: Vec<u8> = Vec::new();
        let mut moe_stage_w2: Vec<u8> = Vec::new();
        let mut moe_stage_s2: Vec<u8> = Vec::new();
        let mut upload_moe = |prefix: &str, with_wide_conn: bool| -> Result<MoeWeights<'ctx>, String> {
            let d = cfg.dim;
            let inter = cfg.moe.expert_hidden_dim;
            let lat = cfg.moe.expert_latent_dim;
            let n_exp = cfg.moe.num_experts;

            let w1_e_bytes = inter * (lat / 2);
            let s1_e_bytes = inter * (lat / 32);
            let w2_e_bytes = lat * (inter / 2);
            let s2_e_bytes = lat * (inter / 32);

            if moe_stage_w1.len() != n_exp * w1_e_bytes {
                moe_stage_w1.resize(n_exp * w1_e_bytes, 0);
                moe_stage_s1.resize(n_exp * s1_e_bytes, 0);
                moe_stage_w2.resize(n_exp * w2_e_bytes, 0);
                moe_stage_s2.resize(n_exp * s2_e_bytes, 0);
            }

            for e in 0..n_exp {
                sf.read_raw_into(
                    &format!("{prefix}.experts.{e}.w1.weight"),
                    Some("U8"),
                    &mut moe_stage_w1[e * w1_e_bytes..(e + 1) * w1_e_bytes],
                )?;
                sf.read_raw_into(
                    &format!("{prefix}.experts.{e}.w1.weight_scale"),
                    Some("U8"),
                    &mut moe_stage_s1[e * s1_e_bytes..(e + 1) * s1_e_bytes],
                )?;
                sf.read_raw_into(
                    &format!("{prefix}.experts.{e}.w2.weight"),
                    Some("U8"),
                    &mut moe_stage_w2[e * w2_e_bytes..(e + 1) * w2_e_bytes],
                )?;
                sf.read_raw_into(
                    &format!("{prefix}.experts.{e}.w2.weight_scale"),
                    Some("U8"),
                    &mut moe_stage_s2[e * s2_e_bytes..(e + 1) * s2_e_bytes],
                )?;
            }

            let exp_w1 = ctx
                .allocate::<u8>(n_exp * w1_e_bytes)
                .map_err(|e| format!("alloc {prefix} exp_w1: {e}"))?;
            let exp_s1 = ctx
                .allocate::<u8>(n_exp * s1_e_bytes)
                .map_err(|e| format!("alloc {prefix} exp_s1: {e}"))?;
            let exp_w2 = ctx
                .allocate::<u8>(n_exp * w2_e_bytes)
                .map_err(|e| format!("alloc {prefix} exp_w2: {e}"))?;
            let exp_s2 = ctx
                .allocate::<u8>(n_exp * s2_e_bytes)
                .map_err(|e| format!("alloc {prefix} exp_s2: {e}"))?;

            stream
                .copy_from_host_slice_at_async(&moe_stage_w1, &exp_w1, 0)
                .map_err(|err| err.to_string())?;
            stream
                .copy_from_host_slice_at_async(&moe_stage_s1, &exp_s1, 0)
                .map_err(|err| err.to_string())?;
            stream
                .copy_from_host_slice_at_async(&moe_stage_w2, &exp_w2, 0)
                .map_err(|err| err.to_string())?;
            stream
                .copy_from_host_slice_at_async(&moe_stage_s2, &exp_s2, 0)
                .map_err(|err| err.to_string())?;
            stream.synchronize().map_err(|e| e.to_string())?;

            let gate_down_names = [
                format!("{prefix}.gate.weight"),
                format!("{prefix}.routed_expert_down_proj.weight"),
            ];
            Ok(MoeWeights {
                ffn_norm: upload_bf16(&format!("{prefix}.ffn_norm.weight"))?,
                ffn_conn: if with_wide_conn {
                    Some(upload_conn(&format!("{prefix}.ffn_connection"))?)
                } else {
                    None
                },
                shortcut_norm: upload_bf16(&format!("{prefix}.shortcut_moe_pre_norm.weight"))?,
                shortcut_reader: if with_wide_conn {
                    Some(upload_bf16(&format!("{prefix}.shortcut_moe_reader.read_logit"))?)
                } else {
                    None
                },
                w_gate_down: upload_concat_bf16(&gate_down_names)?,
                router_biases: upload_f32(&format!("{prefix}.router_biases"))?,
                latent_norm: upload_bf16(&format!("{prefix}.routed_expert_norm.weight"))?,
                up_proj: upload_linear(&format!("{prefix}.routed_expert_up_proj.weight"), d, lat)?,
                shared_w1: upload_linear(&format!("{prefix}.shared_experts.w1.weight"), inter, d)?,
                shared_w2: upload_linear(&format!("{prefix}.shared_experts.w2.weight"), d, inter)?,
                exp_w1,
                exp_s1,
                exp_w2,
                exp_s2,
            })
        };

        // Host-resident embeddings (saves 1.50 GiB VRAM!)
        let (_, host_embeddings) = sf.read_bf16_u16("tok_embeddings.weight")?;
        let final_readout_logit = upload_bf16("wide_residual_readout.read_logit")?;
        let final_norm = upload_bf16("norm.weight")?;
        let lm_head_bf16 = upload_bf16("output.weight")?;
        let draft_lm_head = if ecfg.load_mtp
            && cfg.mtp.is_some()
            && cfg.dim <= 3072
            && cfg.dim % 32 == 0
            && cfg.vocab_size >= 592 * 16
        {
            // Wave 11 native SM80 W4G32 draft head (0.42 GiB, ~0.27 ms @ 95% HBM2e peak; target verify stays lossless W8A16!)
            Some(Self::quantize_bf16_to_rowmajor_w4g32(
                ctx,
                &kernels,
                &stream,
                &lm_head_bf16,
                cfg.vocab_size,
                cfg.dim,
                "draft_lm_head_w4g32",
            )?)
        } else if ecfg.load_mtp
            && cfg.mtp.is_some()
            && ecfg.lm_head_precision == DensePrecision::Bf16
        {
            Some(Self::quantize_bf16_to_rowmajor_w8(
                ctx,
                &kernels,
                &stream,
                &lm_head_bf16,
                cfg.vocab_size,
                cfg.dim,
                "draft_lm_head",
            )?)
        } else {
            None
        };
        let lm_head = Self::convert_linear(
            ctx,
            &kernels,
            marlin.as_ref(),
            &stream,
            lm_head_bf16,
            ecfg.lm_head_precision,
            cfg.vocab_size,
            cfg.dim,
            "output.weight",
        )?;

        // Load all 40 decoder blocks
        let specs = cfg.blocks()?;
        let d = cfg.dim;
        let gdp_q = cfg.gdp.n_qk_heads * cfg.gdp.qk_head_dim;
        let gdp_k = gdp_q * cfg.gdp.num_householder;
        let gdp_v = cfg.gdp.n_v_heads * cfg.gdp.v_head_dim * cfg.gdp.num_householder;
        let gdp_o = cfg.gdp.n_v_heads * cfg.gdp.v_head_dim;

        let mut blocks = Vec::with_capacity(specs.len());
        let mut gdp_count = 0usize;
        let mut dsa_count = 0usize;
        for spec in specs {
            let li = spec.mixer_sublayer;
            let attn_norm = upload_bf16(&format!("layers.{li}.attention_norm.weight"))?;
            let attn_conn = upload_conn(&format!("layers.{li}.attention_connection"))?;
            let (mixer, gdp_state_idx, dsa_state_idx) = match spec.mixer {
                MixerKind::Gdp => {
                    let p = format!("layers.{li}.attention");
                    let idx = gdp_count;
                    gdp_count += 1;
                    let qkvg_names = [
                        format!("{p}.wq.weight"),
                        format!("{p}.wk.weight"),
                        format!("{p}.wv.weight"),
                        format!("{p}.wo_gate.weight"),
                    ];
                    let db_names = [
                        format!("{p}.w_decay.weight"),
                        format!("{p}.w_beta.weight"),
                    ];
                    (
                        MixerWeights::Gdp(GdpWeights {
                            w_qkvg: upload_concat_linear(
                                &qkvg_names,
                                gdp_q + gdp_k + gdp_v + gdp_o,
                                d,
                                &format!("{p}.qkvg"),
                            )?,
                            wo: upload_linear(&format!("{p}.wo.weight"), d, gdp_o)?,
                            w_db: upload_concat_bf16(&db_names)?,
                            q_conv1d: upload_bf16(&format!("{p}.q_conv1d.weight"))?,
                            k_conv1d: upload_bf16(&format!("{p}.k_conv1d.weight"))?,
                            v_conv1d: upload_bf16(&format!("{p}.v_conv1d.weight"))?,
                            a_log: upload_bf16(&format!("{p}.decay.A_log"))?,
                            dt_bias: upload_bf16(&format!("{p}.decay.dt_bias"))?,
                            o_norm: upload_bf16(&format!("{p}.o_norm.weight"))?,
                        }),
                        Some(idx),
                        None,
                    )
                }
                MixerKind::Dsa => {
                    let idx = dsa_count;
                    dsa_count += 1;
                    (
                        MixerWeights::Dsa(upload_dsa(&format!("layers.{li}"))?),
                        None,
                        Some(idx),
                    )
                }
            };
            let ffn = match spec.ffn {
                FfnKind::None => FfnWeights::None,
                FfnKind::Dense => {
                    let fi = spec.ffn_sublayer.unwrap();
                    FfnWeights::Dense(DenseFfnWeights {
                        ffn_norm: upload_bf16(&format!("layers.{fi}.ffn_norm.weight"))?,
                        ffn_conn: upload_conn(&format!("layers.{fi}.ffn_connection"))?,
                        w1: upload_linear(&format!("layers.{fi}.ffn.ffn.w1.weight"), cfg.hidden_dim, d)?,
                        w2: upload_linear(&format!("layers.{fi}.ffn.ffn.w2.weight"), d, cfg.hidden_dim)?,
                    })
                }
                FfnKind::Moe => FfnWeights::Moe(upload_moe(&format!("layers.{li}"), true)?),
            };
            blocks.push(BlockWeights {
                _spec: spec,
                attn_norm,
                attn_conn,
                mixer,
                ffn,
                gdp_state_idx,
                dsa_state_idx,
            });
        }

        // Optional MTP module
        let (mtp, mtp_dsa_state) = if ecfg.load_mtp && cfg.mtp.is_some() {
            let m = MtpWeights {
                norm_e: upload_bf16("mtp_norm_e.weight")?,
                norm_h: upload_bf16("mtp_norm_h.weight")?,
                linear: upload_linear("mtp_linear.weight", d, 2 * d)?,
                attn_norm: upload_bf16("mtp_layers.0.attention_norm.weight")?,
                dsa: upload_dsa("mtp_layers.0")?,
                moe: upload_moe("mtp_layers.0", false)?,
                final_norm: upload_bf16("mtp_norm.weight")?,
            };
            let st = DsaStateBufs {
                kv_cache: ctx.allocate::<u8>(ecfg.max_context * 1024).map_err(|e| e.to_string())?,
                idx_k_cache: ctx.allocate::<u8>(ecfg.max_context * 132).map_err(|e| e.to_string())?,
                kv_is_fp8: false,
            };
            (Some(m), Some(st))
        } else {
            (None, None)
        };

        // Optional Pixtral Vision Encoder
        let vision = if ecfg.load_vision {
            if let Some(vcfg) = &cfg.vision_encoder {
                Some(PixtralVisionEncoder::load(
                    ctx,
                    &stream,
                    &sf,
                    vcfg,
                    d,
                    cfg.norm_eps,
                )?)
            } else {
                None
            }
        } else {
            None
        };

        // Allocate GDP & DSA state pools (3 per-step snapshot slots per layer for zero-replay MTP k<=3)
        let mut gdp_states = Vec::with_capacity(gdp_count);
        let ssm_elems = cfg.gdp.n_v_heads * cfg.gdp.v_head_dim * cfg.gdp.qk_head_dim;
        let snap_slots = 3usize;
        for _ in 0..gdp_count {
            let alloc_snaps = mtp.is_some();
            gdp_states.push(GdpStateBufs {
                conv_q: ctx.allocate::<u16>(gdp_q * 3).map_err(|e| e.to_string())?,
                conv_k: ctx.allocate::<u16>(gdp_k * 3).map_err(|e| e.to_string())?,
                conv_v: ctx.allocate::<u16>(gdp_v * 3).map_err(|e| e.to_string())?,
                ssm: ctx.allocate::<f32>(ssm_elems).map_err(|e| e.to_string())?,
                snap_conv_q: if alloc_snaps {
                    Some(ctx.allocate::<u16>(snap_slots * gdp_q * 3).map_err(|e| e.to_string())?)
                } else {
                    None
                },
                snap_conv_k: if alloc_snaps {
                    Some(ctx.allocate::<u16>(snap_slots * gdp_k * 3).map_err(|e| e.to_string())?)
                } else {
                    None
                },
                snap_conv_v: if alloc_snaps {
                    Some(ctx.allocate::<u16>(snap_slots * gdp_v * 3).map_err(|e| e.to_string())?)
                } else {
                    None
                },
                snap_ssm: if alloc_snaps {
                    Some(ctx.allocate::<f32>(snap_slots * ssm_elems).map_err(|e| e.to_string())?)
                } else {
                    None
                },
            });
        }
        let gdp_snap_table = if mtp.is_some() && !gdp_states.is_empty() {
            let mut tbl = Vec::with_capacity(gdp_states.len() * 8);
            for st in &gdp_states {
                let sq = st.snap_conv_q.as_ref().unwrap();
                let sk = st.snap_conv_k.as_ref().unwrap();
                let sv = st.snap_conv_v.as_ref().unwrap();
                let ss = st.snap_ssm.as_ref().unwrap();
                tbl.extend_from_slice(&[
                    st.conv_q.raw_address(),
                    sq.raw_address(),
                    st.conv_k.raw_address(),
                    sk.raw_address(),
                    st.conv_v.raw_address(),
                    sv.raw_address(),
                    st.ssm.raw_address(),
                    ss.raw_address(),
                ]);
            }
            let buf = ctx.allocate::<u64>(tbl.len()).map_err(|e| e.to_string())?;
            stream
                .copy_from_host_slice_at_async(&tbl, &buf, 0)
                .map_err(|e| e.to_string())?;
            Some(buf)
        } else {
            None
        };

        let mut dsa_states = Vec::with_capacity(dsa_count);
        for _ in 0..dsa_count {
            dsa_states.push(DsaStateBufs {
                kv_cache: ctx
                    .allocate::<u8>(ecfg.max_context * 528)
                    .map_err(|e| e.to_string())?,
                idx_k_cache: ctx
                    .allocate::<u8>(ecfg.max_context * 132)
                    .map_err(|e| e.to_string())?,
                kv_is_fp8: true,
            });
        }

        // Allocate shared execution scratch (max_chunk = 3072 -> ~60 tok/expert = 94% TILE_M=64 fill!)
        let max_chunk = 3072usize;
        let max_wy_chunks = max_chunk.div_ceil(16);
        let num_kv_splits_decode = 64u32;
        let num_kv_splits_prefill = 4u32;
        let partial_slots = (4 * num_kv_splits_decode as usize)
            .max(64 * num_kv_splits_prefill as usize)
            .max(max_chunk);
        let num_argmax_splits = 128u32;
        let topk_e = cfg.moe.num_experts_per_tok;
        let dsa_topk = cfg.dsa.topk;
        let qn = cfg.n_heads * cfg.head_dim;
        let gdp_qkvg_n = gdp_q + gdp_k + gdp_v + gdp_o;
        let gdp_db_n = cfg.gdp.n_v_heads * (1 + cfg.gdp.num_householder);
        let dsa_qkv_n = qn + 2 * cfg.head_dim;
        let dsa_idx_kw_n = cfg.dsa.head_dim + cfg.dsa.n_heads;
        let dsa_scores_elems = (64 * 1024 * 1024usize).min(max_chunk * ecfg.max_context);
        let max_w8_deq_elems = (cfg.hidden_dim * d).max(gdp_qkvg_n * d).max(2 * d * d);

        let scratch = Scratch {
            max_chunk,
            blas_ws: ctx.allocate::<u8>(32 * 1024 * 1024).map_err(|e| e.to_string())?,
            streams: ctx.allocate::<u16>(max_chunk * 3 * d).map_err(|e| e.to_string())?,
            embeds: ctx.allocate::<u16>(max_chunk * d).map_err(|e| e.to_string())?,
            x_mixer: ctx.allocate::<u16>(max_chunk * d).map_err(|e| e.to_string())?,
            x_shortcut: ctx.allocate::<u16>(max_chunk * d).map_err(|e| e.to_string())?,
            x_ffn: ctx.allocate::<u16>(max_chunk * d).map_err(|e| e.to_string())?,
            y_mixer: ctx.allocate::<u16>(max_chunk * d).map_err(|e| e.to_string())?,
            y_routed: ctx.allocate::<u16>(max_chunk * d).map_err(|e| e.to_string())?,
            y_shared: ctx.allocate::<u16>(max_chunk * d).map_err(|e| e.to_string())?,
            gdp_qkvg: ctx.allocate::<u16>(max_chunk * gdp_qkvg_n).map_err(|e| e.to_string())?,
            gdp_q_c: ctx.allocate::<u16>(max_chunk * gdp_q).map_err(|e| e.to_string())?,
            gdp_k_c: ctx.allocate::<u16>(max_chunk * gdp_k).map_err(|e| e.to_string())?,
            gdp_v_c: ctx.allocate::<u16>(max_chunk * gdp_v).map_err(|e| e.to_string())?,
            gdp_db: ctx.allocate::<u16>(max_chunk * gdp_db_n).map_err(|e| e.to_string())?,
            gdp_y: ctx.allocate::<u16>(max_chunk * gdp_o).map_err(|e| e.to_string())?,
            gdp_o: ctx.allocate::<u16>(max_chunk * gdp_o).map_err(|e| e.to_string())?,
            wy_w: ctx
                .allocate::<u16>(max_wy_chunks * cfg.gdp.n_v_heads * 48 * 128)
                .map_err(|e| e.to_string())?,
            wy_u: ctx
                .allocate::<u16>(max_wy_chunks * cfg.gdp.n_v_heads * 48 * 64)
                .map_err(|e| e.to_string())?,
            wy_kdec_t: ctx
                .allocate::<u16>(max_wy_chunks * cfg.gdp.n_v_heads * 128 * 48)
                .map_err(|e| e.to_string())?,
            wy_qdec: ctx
                .allocate::<u16>(max_wy_chunks * cfg.gdp.n_v_heads * 16 * 128)
                .map_err(|e| e.to_string())?,
            wy_mq: ctx
                .allocate::<u16>(max_wy_chunks * cfg.gdp.n_v_heads * 16 * 48)
                .map_err(|e| e.to_string())?,
            wy_decay: ctx
                .allocate::<f32>(max_wy_chunks * cfg.gdp.n_v_heads)
                .map_err(|e| e.to_string())?,
            w8_deq: ctx
                .allocate::<u16>(max_w8_deq_elems)
                .map_err(|e| e.to_string())?,
            dsa_qkv: ctx.allocate::<u16>(max_chunk * dsa_qkv_n).map_err(|e| e.to_string())?,
            dsa_idx_qn: ctx.allocate::<u16>(max_chunk * d).map_err(|e| e.to_string())?,
            dsa_idx_q: ctx
                .allocate::<u16>(max_chunk * cfg.dsa.n_heads * cfg.dsa.head_dim)
                .map_err(|e| e.to_string())?,
            dsa_idx_kw: ctx
                .allocate::<u16>(max_chunk * dsa_idx_kw_n)
                .map_err(|e| e.to_string())?,
            dsa_idx_k: ctx
                .allocate::<u16>(max_chunk * cfg.dsa.head_dim)
                .map_err(|e| e.to_string())?,
            dsa_idx_q_fp8: ctx
                .allocate::<u8>(max_chunk * cfg.dsa.n_heads * cfg.dsa.head_dim)
                .map_err(|e| e.to_string())?,
            dsa_idx_w_eff: ctx
                .allocate::<f32>(max_chunk * cfg.dsa.n_heads)
                .map_err(|e| e.to_string())?,
            dsa_scores: ctx
                .allocate::<f32>(dsa_scores_elems)
                .map_err(|e| e.to_string())?,
            dsa_sel: ctx.allocate::<i32>(max_chunk * dsa_topk).map_err(|e| e.to_string())?,
            dsa_valid: ctx.allocate::<i32>(max_chunk).map_err(|e| e.to_string())?,
            dsa_partial_o: ctx
                .allocate::<f32>(partial_slots * cfg.n_heads * cfg.head_dim)
                .map_err(|e| e.to_string())?,
            dsa_partial_lse: ctx
                .allocate::<f32>(partial_slots * cfg.n_heads)
                .map_err(|e| e.to_string())?,
            dsa_attn_out: ctx.allocate::<u16>(max_chunk * qn).map_err(|e| e.to_string())?,
            dense_inter: ctx
                .allocate::<u16>(max_chunk * cfg.hidden_dim)
                .map_err(|e| e.to_string())?,
            shared_inter: ctx
                .allocate::<u16>(max_chunk * cfg.moe.expert_hidden_dim)
                .map_err(|e| e.to_string())?,
            router_logits: ctx
                .allocate::<f32>(max_chunk * cfg.moe.num_experts)
                .map_err(|e| e.to_string())?,
            topk_ids: ctx.allocate::<i32>(max_chunk * topk_e).map_err(|e| e.to_string())?,
            topk_weights: ctx.allocate::<f32>(max_chunk * topk_e).map_err(|e| e.to_string())?,
            moe_z: ctx
                .allocate::<u16>(max_chunk * cfg.moe.expert_latent_dim)
                .map_err(|e| e.to_string())?,
            moe_act: ctx
                .allocate::<u16>(max_chunk * topk_e * cfg.moe.expert_hidden_dim)
                .map_err(|e| e.to_string())?,
            moe_nz_mask: ctx.allocate::<u32>(max_chunk * topk_e * 4).map_err(|e| e.to_string())?,
            moe_y_exp: ctx
                .allocate::<u16>(max_chunk * topk_e * cfg.moe.expert_latent_dim)
                .map_err(|e| e.to_string())?,
            moe_y_norm: ctx
                .allocate::<u16>(max_chunk * cfg.moe.expert_latent_dim)
                .map_err(|e| e.to_string())?,
            moe_sorted_pairs: ctx
                .allocate::<i32>(max_chunk * topk_e)
                .map_err(|e| e.to_string())?,
            moe_tile_expert: ctx
                .allocate::<i32>(max_chunk * topk_e)
                .map_err(|e| e.to_string())?,
            moe_tile_start: ctx
                .allocate::<i32>(max_chunk * topk_e)
                .map_err(|e| e.to_string())?,
            moe_tile_len: ctx
                .allocate::<i32>(max_chunk * topk_e)
                .map_err(|e| e.to_string())?,
            moe_num_tiles: ctx.allocate::<i32>(1).map_err(|e| e.to_string())?,
            mtp_e_norm: ctx.allocate::<u16>(max_chunk * d).map_err(|e| e.to_string())?,
            mtp_h_norm: ctx.allocate::<u16>(max_chunk * d).map_err(|e| e.to_string())?,
            mtp_concat: ctx.allocate::<u16>(max_chunk * 2 * d).map_err(|e| e.to_string())?,
            mtp_res: ctx.allocate::<u16>(max_chunk * d).map_err(|e| e.to_string())?,
            logits_f32: ctx.allocate::<f32>(8 * cfg.vocab_size).map_err(|e| e.to_string())?,
            logits_bf16: ctx.allocate::<u16>(8 * cfg.vocab_size).map_err(|e| e.to_string())?,
            argmax_vals: ctx
                .allocate::<f32>(8 * (num_argmax_splits as usize).max(592))
                .map_err(|e| e.to_string())?,
            argmax_ids: ctx
                .allocate::<i32>(8 * (num_argmax_splits as usize).max(592))
                .map_err(|e| e.to_string())?,
            argmax_out: ctx.allocate::<i32>(8).map_err(|e| e.to_string())?,
            d_pos: ctx.allocate::<i32>(1).map_err(|e| e.to_string())?,
            d_mtp_pos: ctx.allocate::<i32>(1).map_err(|e| e.to_string())?,
            barrier_cnt: {
                let b = ctx.allocate::<i32>(1).map_err(|e| e.to_string())?;
                stream.memset_zero(&b).map_err(|e| e.to_string())?;
                b
            },
            host_embeds_pin: RefCell::new(
                ctx.allocate_pinned::<u16>(4 * d).map_err(|e| e.to_string())?,
            ),
            host_pos_pin: RefCell::new(
                ctx.allocate_pinned::<i32>(1).map_err(|e| e.to_string())?,
            ),
            host_argmax_pin: RefCell::new(
                ctx.allocate_pinned::<i32>(8).map_err(|e| e.to_string())?,
            ),
            num_kv_splits_decode,
            num_kv_splits_prefill,
            num_argmax_splits,
        };

        stream.synchronize().map_err(|e| e.to_string())?;
        let (free_after, total_after) = ctx.memory_info().map_err(|e| e.to_string())?;
        let measured_vram_bytes = total_after.saturating_sub(free_after);
        Ok(Self {
            cfg,
            footprint,
            max_context: ecfg.max_context,
            precision: ecfg.precision,
            mtp_draft_steps: ecfg.mtp_draft_steps.min(3),
            load_time_s: t0.elapsed().as_secs_f64(),
            measured_vram_bytes,
            shard_sha256,
            ctx,
            stream,
            aux_stream,
            ev_fork,
            ev_join,
            blas,
            kernels,
            marlin,
            vision,
            host_embeddings,
            final_readout_logit,
            final_norm,
            lm_head,
            draft_lm_head,
            blocks,
            gdp_states,
            gdp_snap_table,
            dsa_states,
            mtp,
            mtp_dsa_state,
            scratch,
            graph_decode_m1_greedy: None,
            graph_decode_m1_logits: None,
            graph_verify_m: [None, None, None],
            graph_mtp_m: [None, None, None, None],
            seq_len: 0,
        })
    }

    pub fn reset_sequence(&mut self) -> Result<(), String> {
        self.seq_len = 0;
        for st in &self.gdp_states {
            self.stream.memset_zero(&st.conv_q).map_err(|e| e.to_string())?;
            self.stream.memset_zero(&st.conv_k).map_err(|e| e.to_string())?;
            self.stream.memset_zero(&st.conv_v).map_err(|e| e.to_string())?;
            self.stream.memset_zero(&st.ssm).map_err(|e| e.to_string())?;
        }
        self.stream.synchronize().map_err(|e| e.to_string())
    }

    /// Zero-replay MTP rollback: restores every GDP layer's conv & SSM state to post-token `slot`
    /// (`slot = accepted` in `0..k`), written directly by the verify pass.
    fn restore_gdp_snapshot_slot(&self, slot: usize) -> Result<(), String> {
        if let (Some(tbl), Some(st0)) = (&self.gdp_snap_table, self.gdp_states.first()) {
            return self
                .stream
                .launch(
                    &self.kernels.restore_gdp_snapshots_all,
                    LaunchConfig::new([self.gdp_states.len() as u32, 16, 1], [256, 1, 1], 0),
                    &[
                        tbl.as_arg(),
                        KernelArg::from(self.gdp_states.len() as i32),
                        KernelArg::from(slot as i32),
                        KernelArg::from(st0.conv_q.len() as i32),
                        KernelArg::from(st0.conv_k.len() as i32),
                        KernelArg::from(st0.conv_v.len() as i32),
                        KernelArg::from(st0.ssm.len() as i32),
                    ],
                )
                .map_err(|e| e.to_string());
        }
        for st in &self.gdp_states {
            if let (Some(sq), Some(sk), Some(sv), Some(ss)) =
                (&st.snap_conv_q, &st.snap_conv_k, &st.snap_conv_v, &st.snap_ssm)
            {
                let q_len = st.conv_q.len();
                let k_len = st.conv_k.len();
                let v_len = st.conv_v.len();
                let s_len = st.ssm.len();
                self.stream
                    .copy_device_range(sq, slot * q_len, &st.conv_q, 0, q_len)
                    .map_err(|e| e.to_string())?;
                self.stream
                    .copy_device_range(sk, slot * k_len, &st.conv_k, 0, k_len)
                    .map_err(|e| e.to_string())?;
                self.stream
                    .copy_device_range(sv, slot * v_len, &st.conv_v, 0, v_len)
                    .map_err(|e| e.to_string())?;
                self.stream
                    .copy_device_range(ss, slot * s_len, &st.ssm, 0, s_len)
                    .map_err(|e| e.to_string())?;
            }
        }
        Ok(())
    }

    fn launch_linear(
        &self,
        x: &DeviceBuffer<'ctx, u16>,
        w: &LinearWeight<'ctx>,
        y: &DeviceBuffer<'ctx, u16>,
        m: u32,
        n: u32,
        k: u32,
    ) -> Result<(), String> {
        self.launch_linear_ex(&self.stream, x, w, y, m, n, k, 0.0)
    }

    fn launch_linear_ex(
        &self,
        stream: &Stream<'ctx>,
        x: &DeviceBuffer<'ctx, u16>,
        w: &LinearWeight<'ctx>,
        y: &DeviceBuffer<'ctx, u16>,
        m: u32,
        n: u32,
        k: u32,
        clamp_scale: f32,
    ) -> Result<(), String> {
        let mut need_post_relu2 = clamp_scale > 0.0;
        match w {
            LinearWeight::Bf16(wb) => {
                if m <= 4 {
                    stream
                        .launch(
                            &self.kernels.bf16_gemv_bf16,
                            LaunchConfig::new([n.div_ceil(4), 1, 1], [128, 1, 1], 0),
                            &[
                                x.as_arg(),
                                wb.as_arg(),
                                y.as_arg(),
                                KernelArg::from(m as i32),
                                KernelArg::from(n as i32),
                                KernelArg::from(k as i32),
                            ],
                        )
                        .map_err(|e| e.to_string())?;
                } else {
                    self.blas
                        .gemm_bf16(stream, &self.scratch.blas_ws, x, wb, y, m, n, k)
                        .map_err(|e| e.to_string())?;
                }
            }
            LinearWeight::RowMajorW8a16 { weight, scales } => {
                if m == 1 {
                    stream
                        .launch(
                            &self.kernels.w8a16_gemv_bf16_m1,
                            LaunchConfig::new([n.div_ceil(16), 1, 1], [128, 1, 1], 0),
                            &[
                                x.as_arg(),
                                weight.as_arg(),
                                scales.as_arg(),
                                y.as_arg(),
                                KernelArg::from(n as i32),
                                KernelArg::from(k as i32),
                                KernelArg::from(clamp_scale),
                            ],
                        )
                        .map_err(|e| e.to_string())?;
                    need_post_relu2 = false;
                } else if m <= 4 {
                    let kfn = match m {
                        2 => &self.kernels.w8a16_gemv_bf16_m2,
                        3 => &self.kernels.w8a16_gemv_bf16_m3,
                        _ => &self.kernels.w8a16_gemv_bf16_m4,
                    };
                    stream
                        .launch(
                            kfn,
                            LaunchConfig::new([n.div_ceil(8), 1, 1], [128, 1, 1], 0),
                            &[
                                x.as_arg(),
                                weight.as_arg(),
                                scales.as_arg(),
                                y.as_arg(),
                                KernelArg::from(n as i32),
                                KernelArg::from(k as i32),
                                KernelArg::from(clamp_scale),
                            ],
                        )
                        .map_err(|e| e.to_string())?;
                    need_post_relu2 = false;
                } else if (n as usize) * (k as usize) <= self.scratch.w8_deq.len() {
                    stream
                        .launch(
                            &self.kernels.w8_dequant_bf16,
                            LaunchConfig::new([(k >> 3).div_ceil(256), n, 1], [256, 1, 1], 0),
                            &[
                                weight.as_arg(),
                                scales.as_arg(),
                                self.scratch.w8_deq.as_arg(),
                                KernelArg::from(n as i32),
                                KernelArg::from(k as i32),
                            ],
                        )
                        .map_err(|e| e.to_string())?;
                    let w_view = self
                        .scratch
                        .w8_deq
                        .view(0, (n as usize) * (k as usize))
                        .map_err(|e| e.to_string())?;
                    self.blas
                        .gemm_bf16(stream, &self.scratch.blas_ws, x, &w_view, y, m, n, k)
                        .map_err(|e| e.to_string())?;
                } else {
                    // Fallback chunked M<=4 GEMV when weight exceeds w8_deq scratch (e.g. lm_head)
                    let mut off = 0u32;
                    while off < m {
                        let chunk = (m - off).min(4);
                        let xv = x
                            .view((off as usize) * (k as usize), (chunk as usize) * (k as usize))
                            .map_err(|e| e.to_string())?;
                        let yv = y
                            .view((off as usize) * (n as usize), (chunk as usize) * (n as usize))
                            .map_err(|e| e.to_string())?;
                        self.launch_linear_ex(stream, &xv, w, &yv, chunk, n, k, clamp_scale)?;
                        off += chunk;
                    }
                    need_post_relu2 = false;
                }
            }
            LinearWeight::RowMajorW4g32A16 { .. } => {
                return Err("RowMajorW4g32A16 is only supported for fused M=1 draft lm_head argmax".to_owned());
            }
            LinearWeight::MarlinW8a16 { weight, scales } => {
                let dense = self.marlin.as_ref().unwrap();
                let c_tmp = dense.c_tmp_buffer();
                let locks = dense.locks_buffer();
                for (row_offset, rows) in dense.split(m, n) {
                    let row_offset = row_offset as usize;
                    let selected = dense
                        .select_for_workspace(rows, n, k, false)
                        .map_err(|e| format!("marlin u8 select(m={rows},n={n},k={k}): {e}"))?;
                    let args = [
                        x.as_arg_at(row_offset * k as usize).map_err(|e| e.to_string())?,
                        weight.as_arg(),
                        y.as_arg_at(row_offset * n as usize).map_err(|e| e.to_string())?,
                        c_tmp.as_arg(),
                        weight.as_arg(),
                        c_tmp.as_arg(),
                        scales.as_arg(),
                        c_tmp.as_arg(),
                        weight.as_arg(),
                        KernelArg::from(rows as i32),
                        KernelArg::from(n as i32),
                        KernelArg::from(k as i32),
                        KernelArg::from(k as i32),
                        locks.as_arg(),
                        KernelArg::from(0i32),
                        KernelArg::from(0i32),
                        KernelArg::from(1i32),
                        KernelArg::from(selected.shared_memory as i32),
                    ];
                    let cfg = LaunchConfig::new(
                        [selected.grid, 1, 1],
                        [selected.spec.num_warps * 32, 1, 1],
                        selected.shared_memory,
                    );
                    stream
                        .launch(selected.function, cfg, &args)
                        .map_err(|e| format!("marlin u8 launch: {e}"))?;
                }
            }
            LinearWeight::MarlinW4a16 { weight, scales } => {
                let dense = self.marlin.as_ref().unwrap();
                let c_tmp = dense.c_tmp_buffer();
                let locks = dense.locks_buffer();
                for (row_offset, rows) in dense.split_u4(m, n) {
                    let row_offset = row_offset as usize;
                    let selected = dense
                        .select_u4(rows, n, k)
                        .map_err(|e| format!("marlin u4 select(m={rows},n={n},k={k}): {e}"))?;
                    let args = [
                        x.as_arg_at(row_offset * k as usize).map_err(|e| e.to_string())?,
                        weight.as_arg(),
                        y.as_arg_at(row_offset * n as usize).map_err(|e| e.to_string())?,
                        c_tmp.as_arg(),
                        weight.as_arg(),
                        c_tmp.as_arg(),
                        scales.as_arg(),
                        c_tmp.as_arg(),
                        weight.as_arg(),
                        KernelArg::from(rows as i32),
                        KernelArg::from(n as i32),
                        KernelArg::from(k as i32),
                        KernelArg::from(k as i32),
                        locks.as_arg(),
                        KernelArg::from(0i32),
                        KernelArg::from(0i32),
                        KernelArg::from(1i32),
                        KernelArg::from(selected.shared_memory as i32),
                    ];
                    let cfg = LaunchConfig::new(
                        [selected.grid, 1, 1],
                        [selected.spec.num_warps * 32, 1, 1],
                        selected.shared_memory,
                    );
                    stream
                        .launch(selected.function, cfg, &args)
                        .map_err(|e| format!("marlin u4 launch: {e}"))?;
                }
            }
        }
        if need_post_relu2 {
            let elems = (m as i64) * (n as i64);
            stream
                .launch(
                    &self.kernels.clamped_relu2_bf16,
                    LaunchConfig::one_dimensional((elems as u32).div_ceil(256), 256),
                    &[
                        y.as_arg(),
                        KernelArg::from(elems),
                        KernelArg::from(clamp_scale),
                    ],
                )
                .map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    fn launch_bf16_gemm_on(
        &self,
        stream: &Stream<'ctx>,
        x: &DeviceBuffer<'ctx, u16>,
        w: &DeviceBuffer<'ctx, u16>,
        y: &DeviceBuffer<'ctx, u16>,
        m: u32,
        n: u32,
        k: u32,
    ) -> Result<(), String> {
        if m <= 4 {
            let (grid_x, block_x) = if n <= 256 { (n, 32) } else { (n.div_ceil(4), 128) };
            stream
                .launch(
                    &self.kernels.bf16_gemv_bf16,
                    LaunchConfig::new([grid_x, 1, 1], [block_x, 1, 1], 0),
                    &[
                        x.as_arg(),
                        w.as_arg(),
                        y.as_arg(),
                        KernelArg::from(m as i32),
                        KernelArg::from(n as i32),
                        KernelArg::from(k as i32),
                    ],
                )
                .map_err(|e| e.to_string())
        } else {
            self.blas
                .gemm_bf16(stream, &self.scratch.blas_ws, x, w, y, m, n, k)
                .map_err(|e| e.to_string())
        }
    }

    fn launch_bf16_gemm(
        &self,
        x: &DeviceBuffer<'ctx, u16>,
        w: &DeviceBuffer<'ctx, u16>,
        y: &DeviceBuffer<'ctx, u16>,
        m: u32,
        n: u32,
        k: u32,
    ) -> Result<(), String> {
        self.launch_bf16_gemm_on(&self.stream, x, w, y, m, n, k)
    }

    fn launch_bf16_gemm_f32(
        &self,
        x: &DeviceBuffer<'ctx, u16>,
        w: &DeviceBuffer<'ctx, u16>,
        y: &DeviceBuffer<'ctx, f32>,
        m: u32,
        n: u32,
        k: u32,
    ) -> Result<(), String> {
        if m <= 4 {
            self.stream
                .launch(
                    &self.kernels.bf16_gemv_f32,
                    LaunchConfig::new([n.div_ceil(4), 1, 1], [128, 1, 1], 0),
                    &[
                        x.as_arg(),
                        w.as_arg(),
                        y.as_arg(),
                        KernelArg::from(m as i32),
                        KernelArg::from(n as i32),
                        KernelArg::from(k as i32),
                    ],
                )
                .map_err(|e| e.to_string())
        } else {
            self.blas
                .gemm_bf16_to_f32(&self.stream, &self.scratch.blas_ws, x, w, y, m, n, k)
                .map_err(|e| e.to_string())
        }
    }

    fn run_dsa_attn_only(
        &self,
        h_in: &DeviceBuffer<'ctx, u16>,
        w: &DsaWeights<'ctx>,
        st: &DsaStateBufs<'ctx>,
        start_pos: usize,
        m: usize,
        pos_ptr: Option<&DeviceBuffer<'ctx, i32>>,
        allow_aux_overlap: bool,
    ) -> Result<(), String> {
        let d = self.cfg.dim as u32;
        let qn = (self.cfg.n_heads * self.cfg.head_dim) as u32;
        let kvn = self.cfg.head_dim as u32;
        let qkv_n = qn + 2 * kvn;
        let idx_qn = (self.cfg.dsa.n_heads * self.cfg.dsa.head_dim) as u32;
        let idx_kn = self.cfg.dsa.head_dim as u32;
        let idx_h = self.cfg.dsa.n_heads as u32;
        let idx_kw_n = idx_kn + idx_h;
        let m32 = m as u32;
        let pos_arg = || match pos_ptr {
            Some(b) => b.as_arg(),
            None => KernelArg::from(0u64),
        };

        // Wave 9/11 M=1..3 3-way fused DSA projections + fused idx_k LN KV write: 6 launches -> 2 launches!
        let use_fused_m123 = (1..=3).contains(&m)
            && st.kv_is_fp8
            && self.cfg.dim <= 3072
            && matches!(&w.w_qkv, LinearWeight::RowMajorW8a16 { .. })
            && matches!(&w.idx_wq_b, LinearWeight::RowMajorW8a16 { .. });

        if use_fused_m123 {
            if let (
                LinearWeight::RowMajorW8a16 { weight: qkv_w, scales: qkv_s },
                LinearWeight::RowMajorW8a16 { weight: iq_w, scales: iq_s },
            ) = (&w.w_qkv, &w.idx_wq_b)
            {
                let (kfn, qkv_ctas, iq_ctas) = match m {
                    1 => (&self.kernels.dsa_qkv_idx_fused_m1, qkv_n.div_ceil(16), idx_qn.div_ceil(16)),
                    2 => (&self.kernels.dsa_qkv_idx_fused_m2, qkv_n.div_ceil(8), idx_qn.div_ceil(8)),
                    _ => (&self.kernels.dsa_qkv_idx_fused_m3, qkv_n.div_ceil(8), idx_qn.div_ceil(8)),
                };
                let ikw_ctas = idx_kw_n.div_ceil(4);
                self.stream
                    .launch(
                        kfn,
                        LaunchConfig::new([qkv_ctas + ikw_ctas + iq_ctas, 1, 1], [128, 1, 1], 0),
                        &[
                            h_in.as_arg(),
                            qkv_w.as_arg(),
                            qkv_s.as_arg(),
                            w.w_idx_kw.as_arg(),
                            w.idx_q_norm_w.as_arg(),
                            w.idx_q_norm_b.as_arg(),
                            iq_w.as_arg(),
                            iq_s.as_arg(),
                            self.scratch.dsa_qkv.as_arg(),
                            self.scratch.dsa_idx_kw.as_arg(),
                            self.scratch.dsa_idx_q.as_arg(),
                            KernelArg::from(qkv_n as i32),
                            KernelArg::from(idx_kw_n as i32),
                            KernelArg::from(idx_qn as i32),
                            KernelArg::from(d as i32),
                            KernelArg::from(self.cfg.dsa.norm_eps),
                        ],
                    )
                    .map_err(|e| e.to_string())?;
                self.stream
                    .launch(
                        &self.kernels.dsa_write_fp8_kv_and_idx_ln,
                        LaunchConfig::new([m32, 1, 1], [256, 1, 1], 0),
                        &[
                            self.scratch.dsa_qkv.as_arg_at(qn as usize).map_err(|e| e.to_string())?,
                            self.scratch.dsa_qkv.as_arg_at((qn + kvn) as usize).map_err(|e| e.to_string())?,
                            self.scratch.dsa_idx_kw.as_arg(),
                            w.idx_k_norm_w.as_arg(),
                            w.idx_k_norm_b.as_arg(),
                            self.scratch.dsa_idx_q.as_arg(),
                            self.scratch.dsa_idx_kw.as_arg_at(idx_kn as usize).map_err(|e| e.to_string())?,
                            st.kv_cache.as_arg(),
                            st.idx_k_cache.as_arg(),
                            self.scratch.dsa_idx_q_fp8.as_arg(),
                            self.scratch.dsa_idx_w_eff.as_arg(),
                            KernelArg::from(start_pos as i32),
                            KernelArg::from(m as i32),
                            pos_arg(),
                            KernelArg::from(qkv_n as i32),
                            KernelArg::from(idx_qn as i32),
                            KernelArg::from(idx_kw_n as i32),
                            KernelArg::from(self.cfg.dsa.norm_eps),
                        ],
                    )
                    .map_err(|e| e.to_string())?;
            }
        } else {
            // 1. Indexer projections + norms (concurrent with w_qkv on aux_stream when available!)
            let idx_stream = if allow_aux_overlap && m <= 4 {
                self.stream.record_sync_event(&self.ev_fork).map_err(|e| e.to_string())?;
                self.aux_stream.wait_sync_event(&self.ev_fork).map_err(|e| e.to_string())?;
                &self.aux_stream
            } else {
                &self.stream
            };
            idx_stream
                .launch(
                    &self.kernels.layernorm_bf16,
                    LaunchConfig::new([m32, 1, 1], [256, 1, 1], 0),
                    &[
                        h_in.as_arg(),
                        w.idx_q_norm_w.as_arg(),
                        w.idx_q_norm_b.as_arg(),
                        self.scratch.dsa_idx_qn.as_arg(),
                        KernelArg::from(m as i32),
                        KernelArg::from(d as i32),
                        KernelArg::from(self.cfg.dsa.norm_eps),
                        KernelArg::from(d as i32),
                    ],
                )
                .map_err(|e| e.to_string())?;
            self.launch_linear_ex(idx_stream, &self.scratch.dsa_idx_qn, &w.idx_wq_b, &self.scratch.dsa_idx_q, m32, idx_qn, d, 0.0)?;
            self.launch_bf16_gemm_on(idx_stream, h_in, &w.w_idx_kw, &self.scratch.dsa_idx_kw, m32, idx_kw_n, d)?;
            if !st.kv_is_fp8 {
                idx_stream
                    .launch(
                        &self.kernels.layernorm_bf16,
                        LaunchConfig::new([m32, 1, 1], [256, 1, 1], 0),
                        &[
                            self.scratch.dsa_idx_kw.as_arg(),
                            w.idx_k_norm_w.as_arg(),
                            w.idx_k_norm_b.as_arg(),
                            self.scratch.dsa_idx_k.as_arg(),
                            KernelArg::from(m as i32),
                            KernelArg::from(idx_kn as i32),
                            KernelArg::from(self.cfg.dsa.norm_eps),
                            KernelArg::from(idx_kw_n as i32),
                        ],
                    )
                    .map_err(|e| e.to_string())?;
            }

            // 2. Main MQA fused Q+K+V [4608, 3072]
            self.launch_linear(h_in, &w.w_qkv, &self.scratch.dsa_qkv, m32, qkv_n, d)?;
            if allow_aux_overlap && m <= 4 {
                self.stream.join_stream(&self.aux_stream, &self.ev_join).map_err(|e| e.to_string())?;
            }

            // 3. Write KV + Indexer K caches (with fused 128-dim idx_k LN for FP8 KV!)
            if st.kv_is_fp8 {
                self.stream
                    .launch(
                        &self.kernels.dsa_write_fp8_kv_and_idx_ln,
                        LaunchConfig::new([m32, 1, 1], [256, 1, 1], 0),
                        &[
                            self.scratch.dsa_qkv.as_arg_at(qn as usize).map_err(|e| e.to_string())?,
                            self.scratch.dsa_qkv.as_arg_at((qn + kvn) as usize).map_err(|e| e.to_string())?,
                            self.scratch.dsa_idx_kw.as_arg(),
                            w.idx_k_norm_w.as_arg(),
                            w.idx_k_norm_b.as_arg(),
                            self.scratch.dsa_idx_q.as_arg(),
                            self.scratch.dsa_idx_kw.as_arg_at(idx_kn as usize).map_err(|e| e.to_string())?,
                            st.kv_cache.as_arg(),
                            st.idx_k_cache.as_arg(),
                            self.scratch.dsa_idx_q_fp8.as_arg(),
                            self.scratch.dsa_idx_w_eff.as_arg(),
                            KernelArg::from(start_pos as i32),
                            KernelArg::from(m as i32),
                            pos_arg(),
                            KernelArg::from(qkv_n as i32),
                            KernelArg::from(idx_qn as i32),
                            KernelArg::from(idx_kw_n as i32),
                            KernelArg::from(self.cfg.dsa.norm_eps),
                        ],
                    )
                    .map_err(|e| e.to_string())?;
            } else {
                self.stream
                    .launch(
                        &self.kernels.dsa_write_bf16_kv_and_idx,
                        LaunchConfig::new([m32, 1, 1], [256, 1, 1], 0),
                        &[
                            self.scratch.dsa_qkv.as_arg_at(qn as usize).map_err(|e| e.to_string())?,
                            self.scratch.dsa_qkv.as_arg_at((qn + kvn) as usize).map_err(|e| e.to_string())?,
                            self.scratch.dsa_idx_k.as_arg(),
                            self.scratch.dsa_idx_q.as_arg(),
                            self.scratch.dsa_idx_kw.as_arg_at(idx_kn as usize).map_err(|e| e.to_string())?,
                            st.kv_cache.as_arg(),
                            st.idx_k_cache.as_arg(),
                            self.scratch.dsa_idx_q_fp8.as_arg(),
                            self.scratch.dsa_idx_w_eff.as_arg(),
                            KernelArg::from(start_pos as i32),
                            KernelArg::from(m as i32),
                            pos_arg(),
                            KernelArg::from(qkv_n as i32),
                            KernelArg::from(idx_qn as i32),
                            KernelArg::from(idx_kw_n as i32),
                        ],
                    )
                    .map_err(|e| e.to_string())?;
            }
        }

        // 4. Indexer score + topk selection (fixed-grid graph-capturable when pos_ptr is Some;
        //    sub-batched inside dsa_scores cap when pos_ptr is None so full max_chunk=3072 works up to 1M ctx!)
        let topk = self.cfg.dsa.topk;
        if pos_ptr.is_some() {
            let score_stride = self.max_context.min(self.scratch.dsa_scores.len() / m.max(1));
            self.stream
                .launch(
                    &self.kernels.dsa_indexer_score,
                    LaunchConfig::new([512u32, m32, 1], [128, 1, 1], 0),
                    &[
                        self.scratch.dsa_idx_q_fp8.as_arg(),
                        self.scratch.dsa_idx_w_eff.as_arg(),
                        st.idx_k_cache.as_arg(),
                        self.scratch.dsa_scores.as_arg(),
                        KernelArg::from(start_pos as i32),
                        KernelArg::from(m as i32),
                        KernelArg::from(score_stride as i32),
                        KernelArg::from(topk as i32),
                        pos_arg(),
                    ],
                )
                .map_err(|e| e.to_string())?;
            self.stream
                .launch(
                    &self.kernels.dsa_indexer_topk,
                    LaunchConfig::new([m32, 1, 1], [512, 1, 1], 0),
                    &[
                        self.scratch.dsa_scores.as_arg(),
                        self.scratch.dsa_sel.as_arg(),
                        self.scratch.dsa_valid.as_arg(),
                        KernelArg::from(start_pos as i32),
                        KernelArg::from(m as i32),
                        KernelArg::from(score_stride as i32),
                        KernelArg::from(topk as i32),
                        pos_arg(),
                    ],
                )
                .map_err(|e| e.to_string())?;
        } else {
            let max_causal_all = start_pos + m;
            let sub_cap = if max_causal_all > topk {
                (self.scratch.dsa_scores.len() / max_causal_all.max(1)).max(1)
            } else {
                m
            };
            let mut off = 0usize;
            while off < m {
                let sub_m = (m - off).min(sub_cap);
                let sub_m32 = sub_m as u32;
                let sub_start = start_pos + off;
                let sub_max_causal = sub_start + sub_m;
                if sub_max_causal > topk {
                    if sub_m >= 16 {
                        self.stream
                            .launch(
                                &self.kernels.dsa_indexer_score_tc,
                                LaunchConfig::new(
                                    [(sub_max_causal as u32).div_ceil(64).max(1), sub_m32.div_ceil(16), 1],
                                    [128, 1, 1],
                                    0,
                                ),
                                &[
                                    self.scratch.dsa_idx_q_fp8.as_arg_at(off * idx_qn as usize).map_err(|e| e.to_string())?,
                                    self.scratch.dsa_idx_w_eff.as_arg_at(off * idx_h as usize).map_err(|e| e.to_string())?,
                                    st.idx_k_cache.as_arg(),
                                    self.scratch.dsa_scores.as_arg(),
                                    KernelArg::from(sub_start as i32),
                                    KernelArg::from(sub_m as i32),
                                    KernelArg::from(sub_max_causal as i32),
                                    KernelArg::from(topk as i32),
                                ],
                            )
                            .map_err(|e| e.to_string())?;
                    } else {
                        let gx = (sub_max_causal as u32).div_ceil(4).min(512).max(1);
                        self.stream
                            .launch(
                                &self.kernels.dsa_indexer_score,
                                LaunchConfig::new([gx, sub_m32, 1], [128, 1, 1], 0),
                                &[
                                    self.scratch.dsa_idx_q_fp8.as_arg_at(off * idx_qn as usize).map_err(|e| e.to_string())?,
                                    self.scratch.dsa_idx_w_eff.as_arg_at(off * idx_h as usize).map_err(|e| e.to_string())?,
                                    st.idx_k_cache.as_arg(),
                                    self.scratch.dsa_scores.as_arg(),
                                    KernelArg::from(sub_start as i32),
                                    KernelArg::from(sub_m as i32),
                                    KernelArg::from(sub_max_causal as i32),
                                    KernelArg::from(topk as i32),
                                    KernelArg::from(0u64),
                                ],
                            )
                            .map_err(|e| e.to_string())?;
                    }
                }
                self.stream
                    .launch(
                        &self.kernels.dsa_indexer_topk,
                        LaunchConfig::new([sub_m32, 1, 1], [512, 1, 1], 0),
                        &[
                            self.scratch.dsa_scores.as_arg(),
                            self.scratch.dsa_sel.as_arg_at(off * topk).map_err(|e| e.to_string())?,
                            self.scratch.dsa_valid.as_arg_at(off).map_err(|e| e.to_string())?,
                            KernelArg::from(sub_start as i32),
                            KernelArg::from(sub_m as i32),
                            KernelArg::from(sub_max_causal as i32),
                            KernelArg::from(topk as i32),
                            KernelArg::from(0u64),
                        ],
                    )
                    .map_err(|e| e.to_string())?;
                off += sub_m;
            }
        }

        // 5. Sparse MQA Attention: Tensor-Core direct prefill (M>=16 FP8 KV) or 16-Head-Shared Split-KV
        if m >= 16 && st.kv_is_fp8 && self.cfg.n_heads == 16 && self.cfg.head_dim == 256 {
            self.stream
                .launch(
                    &self.kernels.dsa_mqa_tc_prefill,
                    LaunchConfig::new([m32, 1, 1], [256, 1, 1], 0),
                    &[
                        self.scratch.dsa_qkv.as_arg(),
                        st.kv_cache.as_arg(),
                        self.scratch.dsa_sel.as_arg(),
                        self.scratch.dsa_valid.as_arg(),
                        self.scratch.dsa_attn_out.as_arg(),
                        KernelArg::from(m as i32),
                        KernelArg::from(topk as i32),
                        KernelArg::from(qkv_n as i32),
                    ],
                )
                .map_err(|e| e.to_string())?;
        } else {
            let splits = if m <= 4 {
                self.scratch.num_kv_splits_decode
            } else if m < 64 {
                self.scratch.num_kv_splits_prefill
            } else {
                1u32
            };
            self.stream
                .launch(
                    &self.kernels.dsa_mqa_splitkv,
                    LaunchConfig::new([splits, m32, 1], [512, 1, 1], 0),
                    &[
                        self.scratch.dsa_qkv.as_arg(),
                        st.kv_cache.as_arg(),
                        self.scratch.dsa_sel.as_arg(),
                        self.scratch.dsa_valid.as_arg(),
                        self.scratch.dsa_partial_o.as_arg(),
                        self.scratch.dsa_partial_lse.as_arg(),
                        KernelArg::from(m as i32),
                        KernelArg::from(self.cfg.n_heads as i32),
                        KernelArg::from(topk as i32),
                        KernelArg::from(splits as i32),
                        KernelArg::from(if st.kv_is_fp8 { 1i32 } else { 0i32 }),
                        KernelArg::from(qkv_n as i32),
                    ],
                )
                .map_err(|e| e.to_string())?;
            self.stream
                .launch(
                    &self.kernels.dsa_mqa_merge,
                    LaunchConfig::new([self.cfg.n_heads as u32, m32, 1], [256, 1, 1], 0),
                    &[
                        self.scratch.dsa_partial_o.as_arg(),
                        self.scratch.dsa_partial_lse.as_arg(),
                        self.scratch.dsa_attn_out.as_arg(),
                        KernelArg::from(m as i32),
                        KernelArg::from(self.cfg.n_heads as i32),
                        KernelArg::from(splits as i32),
                    ],
                )
                .map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    fn run_dsa(
        &self,
        h_in: &DeviceBuffer<'ctx, u16>,
        w: &DsaWeights<'ctx>,
        st: &DsaStateBufs<'ctx>,
        y_out: &DeviceBuffer<'ctx, u16>,
        start_pos: usize,
        m: usize,
        pos_ptr: Option<&DeviceBuffer<'ctx, i32>>,
        allow_aux_overlap: bool,
    ) -> Result<(), String> {
        let d = self.cfg.dim as u32;
        let qn = (self.cfg.n_heads * self.cfg.head_dim) as u32;
        self.run_dsa_attn_only(h_in, w, st, start_pos, m, pos_ptr, allow_aux_overlap)?;
        self.launch_linear(&self.scratch.dsa_attn_out, &w.wo, y_out, m as u32, d, qn)
    }

    fn run_moe_gate_down_on(
        &self,
        stream: &Stream<'ctx>,
        x_shortcut: &DeviceBuffer<'ctx, u16>,
        w: &MoeWeights<'ctx>,
        m: usize,
    ) -> Result<(), String> {
        let d = self.cfg.dim as u32;
        let lat = self.cfg.moe.expert_latent_dim as u32;
        let n_exp = self.cfg.moe.num_experts as u32;
        let m32 = m as u32;
        if m <= 4 {
            stream
                .launch(
                    &self.kernels.bf16_gemv_gate_down,
                    LaunchConfig::new([(n_exp + lat).div_ceil(4), 1, 1], [128, 1, 1], 0),
                    &[
                        x_shortcut.as_arg(),
                        w.w_gate_down.as_arg(),
                        self.scratch.router_logits.as_arg(),
                        self.scratch.moe_z.as_arg(),
                        KernelArg::from(m as i32),
                        KernelArg::from(n_exp as i32),
                        KernelArg::from(lat as i32),
                        KernelArg::from(d as i32),
                    ],
                )
                .map_err(|e| e.to_string())
        } else {
            let gate_view = w
                .w_gate_down
                .view(0, (n_exp as usize) * (d as usize))
                .map_err(|e| e.to_string())?;
            let down_view = w
                .w_gate_down
                .view((n_exp as usize) * (d as usize), (lat as usize) * (d as usize))
                .map_err(|e| e.to_string())?;
            self.blas
                .gemm_bf16_to_f32(stream, &self.scratch.blas_ws, x_shortcut, &gate_view, &self.scratch.router_logits, m32, n_exp, d)
                .map_err(|e| e.to_string())?;
            self.launch_bf16_gemm_on(stream, x_shortcut, &down_view, &self.scratch.moe_z, m32, lat, d)
        }
    }

    /// Runs top-k routing, MXFP4 grouped/GEMV w1+w2, and latent RMSNorm (writing `moe_y_norm`).
    /// Uses zero `blas_ws` / `w8_deq` so it safely overlaps on `aux_stream` with Mixer + Shared FFN!
    fn run_moe_experts_to_norm_on(
        &self,
        stream: &Stream<'ctx>,
        w: &MoeWeights<'ctx>,
        m: usize,
    ) -> Result<(), String> {
        let lat = self.cfg.moe.expert_latent_dim as u32;
        let inter = self.cfg.moe.expert_hidden_dim as u32;
        let n_exp = self.cfg.moe.num_experts as u32;
        let topk = self.cfg.moe.num_experts_per_tok as u32;
        let m32 = m as u32;

        // 2. Single-barrier warp-parallel Sigmoid+Bias Top-10 + fused nz_mask zeroing!
        stream
            .launch(
                &self.kernels.sigmoid_bias_topk,
                LaunchConfig::new([m32, 1, 1], [256, 1, 1], 0),
                &[
                    self.scratch.router_logits.as_arg(),
                    w.router_biases.as_arg(),
                    self.scratch.topk_ids.as_arg(),
                    self.scratch.topk_weights.as_arg(),
                    KernelArg::from(m as i32),
                    KernelArg::from(n_exp as i32),
                    KernelArg::from(topk as i32),
                    KernelArg::from(self.cfg.moe.routed_scale),
                    self.scratch.moe_nz_mask.as_arg(),
                ],
            )
            .map_err(|e| e.to_string())?;

        // 3. MXFP4 w1+clamped_relu2 -> MXFP4 w2+reduce_rmsnorm -> up_proj
        if m >= 16 && (lat % 128 == 0) && (inter % 128 == 0) {
            let num_pairs = (m32 * topk) as usize;
            let max_tiles = num_pairs.min(n_exp as usize + num_pairs / 64 + 1) as u32;
            stream
                .launch(
                    &self.kernels.moe_group_tokens,
                    LaunchConfig::new([1, 1, 1], [512, 1, 1], 0),
                    &[
                        self.scratch.topk_ids.as_arg(),
                        self.scratch.moe_sorted_pairs.as_arg(),
                        self.scratch.moe_tile_expert.as_arg(),
                        self.scratch.moe_tile_start.as_arg(),
                        self.scratch.moe_tile_len.as_arg(),
                        self.scratch.moe_num_tiles.as_arg(),
                        KernelArg::from(num_pairs as i32),
                        KernelArg::from(n_exp as i32),
                    ],
                )
                .map_err(|e| e.to_string())?;
            // Coalesced Z gather into moe_y_exp (reused as z_sorted_fp16, 0 B extra VRAM!) + zero tile_nz_mask!
            stream
                .launch(
                    &self.kernels.moe_gather_z_fp16,
                    LaunchConfig::new([num_pairs as u32, 1, 1], [96, 1, 1], 0),
                    &[
                        self.scratch.moe_z.as_arg(),
                        self.scratch.moe_sorted_pairs.as_arg(),
                        self.scratch.moe_y_exp.as_arg(),
                        self.scratch.moe_nz_mask.as_arg(),
                        KernelArg::from(num_pairs as i32),
                        KernelArg::from(max_tiles as i32),
                        KernelArg::from(topk as i32),
                        KernelArg::from(lat as i32),
                    ],
                )
                .map_err(|e| e.to_string())?;
            stream
                .launch(
                    &self.kernels.mxfp4_grouped_w1_relu2,
                    LaunchConfig::new([inter.div_ceil(256), max_tiles, 1], [256, 1, 1], 75_776),
                    &[
                        self.scratch.moe_y_exp.as_arg(),
                        w.exp_w1.as_arg(),
                        w.exp_s1.as_arg(),
                        self.scratch.moe_tile_expert.as_arg(),
                        self.scratch.moe_tile_start.as_arg(),
                        self.scratch.moe_tile_len.as_arg(),
                        self.scratch.moe_num_tiles.as_arg(),
                        self.scratch.moe_act.as_arg(),
                        self.scratch.moe_nz_mask.as_arg(),
                        KernelArg::from(inter as i32),
                        KernelArg::from(lat as i32),
                        KernelArg::from(self.cfg.squared_relu_tanh_clamp_scale),
                    ],
                )
                .map_err(|e| e.to_string())?;
            stream
                .launch(
                    &self.kernels.mxfp4_grouped_w2_exp,
                    LaunchConfig::new([lat.div_ceil(256), max_tiles, 1], [256, 1, 1], 76_048),
                    &[
                        self.scratch.moe_act.as_arg(),
                        self.scratch.moe_nz_mask.as_arg(),
                        w.exp_w2.as_arg(),
                        w.exp_s2.as_arg(),
                        self.scratch.moe_sorted_pairs.as_arg(),
                        self.scratch.moe_tile_expert.as_arg(),
                        self.scratch.moe_tile_start.as_arg(),
                        self.scratch.moe_tile_len.as_arg(),
                        self.scratch.moe_num_tiles.as_arg(),
                        self.scratch.moe_y_exp.as_arg(),
                        KernelArg::from(lat as i32),
                        KernelArg::from(inter as i32),
                    ],
                )
                .map_err(|e| e.to_string())?;
        } else {
            stream
                .launch(
                    &self.kernels.mxfp4_w1_relu2_gemv,
                    LaunchConfig::new([inter.div_ceil(32), m32 * topk, 1], [256, 1, 1], 0),
                    &[
                        self.scratch.moe_z.as_arg(),
                        w.exp_w1.as_arg(),
                        w.exp_s1.as_arg(),
                        self.scratch.topk_ids.as_arg(),
                        self.scratch.moe_act.as_arg(),
                        self.scratch.moe_nz_mask.as_arg(),
                        KernelArg::from(m as i32),
                        KernelArg::from(topk as i32),
                        KernelArg::from(inter as i32),
                        KernelArg::from(lat as i32),
                        KernelArg::from(self.cfg.squared_relu_tanh_clamp_scale),
                    ],
                )
                .map_err(|e| e.to_string())?;
            stream
                .launch(
                    &self.kernels.mxfp4_w2_exp_gemv,
                    LaunchConfig::new([lat.div_ceil(8), m32 * topk, 1], [256, 1, 1], 0),
                    &[
                        self.scratch.moe_act.as_arg(),
                        self.scratch.moe_nz_mask.as_arg(),
                        w.exp_w2.as_arg(),
                        w.exp_s2.as_arg(),
                        self.scratch.topk_ids.as_arg(),
                        self.scratch.moe_y_exp.as_arg(),
                        KernelArg::from(m as i32),
                        KernelArg::from(topk as i32),
                        KernelArg::from(lat as i32),
                        KernelArg::from(inter as i32),
                    ],
                )
                .map_err(|e| e.to_string())?;
        }
        stream
            .launch(
                &self.kernels.moe_reduce_rmsnorm_bf16,
                LaunchConfig::new([m32, 1, 1], [256, 1, 1], 0),
                &[
                    self.scratch.moe_y_exp.as_arg(),
                    self.scratch.topk_weights.as_arg(),
                    w.latent_norm.as_arg(),
                    self.scratch.moe_y_norm.as_arg(),
                    KernelArg::from(m as i32),
                    KernelArg::from(topk as i32),
                    KernelArg::from(lat as i32),
                    KernelArg::from(self.cfg.norm_eps),
                ],
            )
            .map_err(|e| e.to_string())
    }

    fn run_moe_routed_on(
        &self,
        stream: &Stream<'ctx>,
        x_shortcut: &DeviceBuffer<'ctx, u16>,
        w: &MoeWeights<'ctx>,
        m: usize,
    ) -> Result<(), String> {
        let d = self.cfg.dim as u32;
        let lat = self.cfg.moe.expert_latent_dim as u32;
        self.run_moe_gate_down_on(stream, x_shortcut, w, m)?;
        self.run_moe_experts_to_norm_on(stream, w, m)?;
        self.launch_linear_ex(stream, &self.scratch.moe_y_norm, &w.up_proj, &self.scratch.y_routed, m as u32, d, lat, 0.0)
    }

    fn run_moe_shared_on(
        &self,
        stream: &Stream<'ctx>,
        x_shared: &DeviceBuffer<'ctx, u16>,
        w: &MoeWeights<'ctx>,
        m: usize,
    ) -> Result<(), String> {
        let d = self.cfg.dim as u32;
        let inter = self.cfg.moe.expert_hidden_dim as u32;
        let m32 = m as u32;
        // Fused clamped_relu2 in W8A16 GEMV epilogue for M<=4 (eliminates 28 launches!)
        self.launch_linear_ex(
            stream,
            x_shared,
            &w.shared_w1,
            &self.scratch.shared_inter,
            m32,
            inter,
            d,
            self.cfg.squared_relu_tanh_clamp_scale,
        )?;
        self.launch_linear_ex(
            stream,
            &self.scratch.shared_inter,
            &w.shared_w2,
            &self.scratch.y_shared,
            m32,
            d,
            inter,
            0.0,
        )
    }

    fn fuse_wide_write_and_read_next(
        &self,
        upd1: &DeviceBuffer<'ctx, u16>,
        upd2: Option<&DeviceBuffer<'ctx, u16>>,
        conn: &WideConnWeights<'ctx>,
        next_blk: Option<&BlockWeights<'ctx>>,
        m: usize,
    ) -> Result<bool, String> {
        let d = self.cfg.dim;
        let m32 = m as u32;
        let wr_threads = if d == 3072 { 384u32 } else { 256u32 };
        let max_forget = self.cfg.residual.wide_residual.retention.max_forget;
        let upd2_arg = upd2.map(|b| b.as_arg()).unwrap_or_else(|| KernelArg::from(0u64));
        if let Some(nb) = next_blk {
            if let FfnWeights::Moe(next_moe) = &nb.ffn {
                let sc_reader = next_moe.shortcut_reader.as_ref().unwrap();
                self.stream
                    .launch(
                        &self.kernels.wide_write_read_dual_norm_bf16,
                        LaunchConfig::new([m32, 1, 1], [wr_threads, 1, 1], 0),
                        &[
                            self.scratch.streams.as_arg(),
                            upd1.as_arg(),
                            upd2_arg,
                            conn.write_logit.as_arg(),
                            conn.ret_logit.as_arg(),
                            nb.attn_conn.read_logit.as_arg(),
                            nb.attn_norm.as_arg(),
                            self.scratch.x_mixer.as_arg(),
                            sc_reader.as_arg(),
                            next_moe.shortcut_norm.as_arg(),
                            self.scratch.x_shortcut.as_arg(),
                            KernelArg::from(m as i32),
                            KernelArg::from(d as i32),
                            KernelArg::from(max_forget),
                            KernelArg::from(self.cfg.norm_eps),
                        ],
                    )
                    .map_err(|e| e.to_string())?;
                return Ok(false);
            }
            self.stream
                .launch(
                    &self.kernels.wide_write_read_norm_bf16,
                    LaunchConfig::new([m32, 1, 1], [wr_threads, 1, 1], 0),
                    &[
                        self.scratch.streams.as_arg(),
                        upd1.as_arg(),
                        upd2_arg,
                        conn.write_logit.as_arg(),
                        conn.ret_logit.as_arg(),
                        nb.attn_conn.read_logit.as_arg(),
                        nb.attn_norm.as_arg(),
                        self.scratch.x_mixer.as_arg(),
                        KernelArg::from(m as i32),
                        KernelArg::from(d as i32),
                        KernelArg::from(max_forget),
                        KernelArg::from(self.cfg.norm_eps),
                    ],
                )
                .map_err(|e| e.to_string())?;
            return Ok(false);
        }
        // Final block -> fuse wide_write with final readout + norm!
        self.stream
            .launch(
                &self.kernels.wide_write_read_norm_bf16,
                LaunchConfig::new([m32, 1, 1], [wr_threads, 1, 1], 0),
                &[
                    self.scratch.streams.as_arg(),
                    upd1.as_arg(),
                    upd2_arg,
                    conn.write_logit.as_arg(),
                    conn.ret_logit.as_arg(),
                    self.final_readout_logit.as_arg(),
                    self.final_norm.as_arg(),
                    self.scratch.x_mixer.as_arg(),
                    KernelArg::from(m as i32),
                    KernelArg::from(d as i32),
                    KernelArg::from(max_forget),
                    KernelArg::from(self.cfg.norm_eps),
                ],
            )
            .map_err(|e| e.to_string())?;
        Ok(false)
    }

    /// Execute one forward chunk of `m` tokens (embeddings already staged in `scratch.embeds`).
    /// Leaves post-readout normalized final hidden states `[m, D]` in `scratch.x_mixer`.
    /// When `use_pos_ptr` is true, DSA kernels read `start_pos` from `scratch.d_pos` (graph-capturable).
    /// When `save_gdp_snaps` is true and `m > 1`, GDP kernels save post-step states `0..m-2` for zero-replay MTP.
    fn forward_chunk(
        &self,
        start_pos: usize,
        m: usize,
        use_pos_ptr: bool,
        save_gdp_snaps: bool,
    ) -> Result<(), String> {
        let d = self.cfg.dim;
        let d32 = d as u32;
        let m32 = m as u32;
        let max_forget = self.cfg.residual.wide_residual.retention.max_forget;
        let gdp_q = self.cfg.gdp.n_qk_heads * self.cfg.gdp.qk_head_dim;
        let gdp_k = gdp_q * self.cfg.gdp.num_householder;
        let gdp_v = self.cfg.gdp.n_v_heads * self.cfg.gdp.v_head_dim * self.cfg.gdp.num_householder;
        let gdp_o = self.cfg.gdp.n_v_heads * self.cfg.gdp.v_head_dim;
        let gdp_qkvg_n = gdp_q + gdp_k + gdp_v + gdp_o;
        let gdp_db_n = self.cfg.gdp.n_v_heads * (1 + self.cfg.gdp.num_householder);

        // Replicate [m, D] -> [m, 3, D]
        self.stream
            .launch(
                &self.kernels.init_wide_residual_bf16,
                LaunchConfig::new([d32.div_ceil(256), m32, 1], [256, 1, 1], 0),
                &[
                    self.scratch.embeds.as_arg(),
                    self.scratch.streams.as_arg(),
                    KernelArg::from(m as i32),
                    KernelArg::from(d as i32),
                ],
            )
            .map_err(|e| e.to_string())?;

        // Initial pre-mixer wide read for block 0 (subsequent blocks are fused into prior wide_write!)
        if let Some(blk0) = self.blocks.first() {
            if let FfnWeights::Moe(moe_w) = &blk0.ffn {
                let sc_reader = moe_w.shortcut_reader.as_ref().unwrap();
                self.stream
                    .launch(
                        &self.kernels.wide_read_dual_norm_bf16,
                        LaunchConfig::new([m32, 1, 1], [256, 1, 1], 0),
                        &[
                            self.scratch.streams.as_arg(),
                            blk0.attn_conn.read_logit.as_arg(),
                            blk0.attn_norm.as_arg(),
                            self.scratch.x_mixer.as_arg(),
                            sc_reader.as_arg(),
                            moe_w.shortcut_norm.as_arg(),
                            self.scratch.x_shortcut.as_arg(),
                            KernelArg::from(m as i32),
                            KernelArg::from(d as i32),
                            KernelArg::from(self.cfg.norm_eps),
                        ],
                    )
                    .map_err(|e| e.to_string())?;
            } else {
                self.stream
                    .launch(
                        &self.kernels.wide_read_norm_bf16,
                        LaunchConfig::new([m32, 1, 1], [256, 1, 1], 0),
                        &[
                            self.scratch.streams.as_arg(),
                            blk0.attn_conn.read_logit.as_arg(),
                            blk0.attn_norm.as_arg(),
                            self.scratch.x_mixer.as_arg(),
                            KernelArg::from(m as i32),
                            KernelArg::from(d as i32),
                            KernelArg::from(self.cfg.norm_eps),
                        ],
                    )
                    .map_err(|e| e.to_string())?;
            }
        }

        for (bi, blk) in self.blocks.iter().enumerate() {
            let next_blk = self.blocks.get(bi + 1);
            let overlap_moe = matches!(&blk.ffn, FfnWeights::Moe(_)) && m <= 4;
            let overlap_moe_prefill = matches!(&blk.ffn, FfnWeights::Moe(_)) && m >= 16;

            // In MoE layers: x_shortcut is already ready before the mixer!
            // - Decode (m <= 4): fork aux_stream for the ENTIRE Routed MoE concurrently with Mixer + Shared FFN.
            // - Prefill (m >= 16): run router+down_proj on main_stream (cuBLASLt), then fork aux_stream for
            //   top-k + MXFP4 w1/w2 + reduce_rmsnorm (0 w8_deq / 0 blas_ws!) concurrently with Mixer + Shared FFN!
            if overlap_moe {
                if let FfnWeights::Moe(mw) = &blk.ffn {
                    self.stream.record_sync_event(&self.ev_fork).map_err(|e| e.to_string())?;
                    self.aux_stream.wait_sync_event(&self.ev_fork).map_err(|e| e.to_string())?;
                    self.run_moe_routed_on(&self.aux_stream, &self.scratch.x_shortcut, mw, m)?;
                }
            } else if overlap_moe_prefill {
                if let FfnWeights::Moe(mw) = &blk.ffn {
                    self.run_moe_gate_down_on(&self.stream, &self.scratch.x_shortcut, mw, m)?;
                    self.stream.record_sync_event(&self.ev_fork).map_err(|e| e.to_string())?;
                    self.aux_stream.wait_sync_event(&self.ev_fork).map_err(|e| e.to_string())?;
                    self.run_moe_experts_to_norm_on(&self.aux_stream, mw, m)?;
                }
            }

            // 1. Mixer (GDP or DSA) — defer wo so M=1 fuses wo + wide_write_read(_dual)_norm!
            let (wo_in, wo_w, wo_k): (&DeviceBuffer<'ctx, u16>, &LinearWeight<'ctx>, u32) = match &blk.mixer {
                MixerWeights::Gdp(gw) => {
                    let st = &self.gdp_states[blk.gdp_state_idx.unwrap()];
                    let can_fuse_m1 = m == 1
                        && !save_gdp_snaps
                        && self.cfg.gdp.n_v_heads == 24
                        && self.cfg.gdp.qk_head_dim == 128
                        && self.cfg.gdp.v_head_dim == 64
                        && self.cfg.gdp.num_householder == 3;
                    let can_fuse_multi = (2..=4).contains(&m)
                        && self.cfg.gdp.n_v_heads == 24
                        && self.cfg.gdp.qk_head_dim == 128
                        && self.cfg.gdp.v_head_dim == 64
                        && self.cfg.gdp.num_householder == 3;
                    if can_fuse_m1 {
                        // Fused w_qkvg (W8A16) + w_db (BF16) in 1 bit-exact launch (eliminates 32 w_db launches!)
                        if let LinearWeight::RowMajorW8a16 { weight, scales } = &gw.w_qkvg {
                            let qkvg_ctas = (gdp_qkvg_n as u32).div_ceil(16);
                            let db_ctas = (gdp_db_n as u32).div_ceil(4);
                            self.stream
                                .launch(
                                    &self.kernels.w8a16_qkvg_bf16_db_h2_m1,
                                    LaunchConfig::new([qkvg_ctas + db_ctas, 1, 1], [128, 1, 1], 0),
                                    &[
                                        self.scratch.x_mixer.as_arg(),
                                        weight.as_arg(),
                                        scales.as_arg(),
                                        gw.w_db.as_arg(),
                                        self.scratch.gdp_qkvg.as_arg(),
                                        self.scratch.gdp_db.as_arg(),
                                        KernelArg::from(gdp_qkvg_n as i32),
                                        KernelArg::from(gdp_db_n as i32),
                                        KernelArg::from(d as i32),
                                    ],
                                )
                                .map_err(|e| e.to_string())?;
                        } else {
                            self.launch_linear(&self.scratch.x_mixer, &gw.w_qkvg, &self.scratch.gdp_qkvg, 1, gdp_qkvg_n as u32, d32)?;
                            self.launch_bf16_gemm(&self.scratch.x_mixer, &gw.w_db, &self.scratch.gdp_db, 1, gdp_db_n as u32, d32)?;
                        }
                        // 3-in-1 fused GDP step (conv1d + SSM + o_norm_gate) -> bit-exact BF16 into gdp_o!
                        self.stream
                            .launch(
                                &self.kernels.gdp_step_fused_m1,
                                LaunchConfig::new([self.cfg.gdp.n_v_heads as u32, 1, 1], [512, 1, 1], 0),
                                &[
                                    self.scratch.gdp_qkvg.as_arg(),
                                    self.scratch.gdp_db.as_arg(),
                                    gw.q_conv1d.as_arg(),
                                    gw.k_conv1d.as_arg(),
                                    gw.v_conv1d.as_arg(),
                                    st.conv_q.as_arg(),
                                    st.conv_k.as_arg(),
                                    st.conv_v.as_arg(),
                                    gw.a_log.as_arg(),
                                    gw.dt_bias.as_arg(),
                                    gw.o_norm.as_arg(),
                                    st.ssm.as_arg(),
                                    self.scratch.gdp_o.as_arg(),
                                    KernelArg::from(self.cfg.gdp.n_v_heads as i32),
                                    KernelArg::from(self.cfg.norm_eps),
                                    KernelArg::from(0i32),
                                ],
                            )
                            .map_err(|e| e.to_string())?;
                    } else if can_fuse_multi {
                        // Wave 11 fused M=2/3 w_qkvg + w_db (1 launch) + 3-in-1 register-resident multi-step GDP!
                        if let (true, LinearWeight::RowMajorW8a16 { weight, scales }) = (m == 2 || m == 3, &gw.w_qkvg) {
                            let qkvg_ctas = (gdp_qkvg_n as u32).div_ceil(8);
                            let db_ctas = (gdp_db_n as u32).div_ceil(4);
                            let kfn = if m == 2 {
                                &self.kernels.w8a16_qkvg_bf16_db_m2
                            } else {
                                &self.kernels.w8a16_qkvg_bf16_db_m3
                            };
                            self.stream
                                .launch(
                                    kfn,
                                    LaunchConfig::new([qkvg_ctas + db_ctas, 1, 1], [128, 1, 1], 0),
                                    &[
                                        self.scratch.x_mixer.as_arg(),
                                        weight.as_arg(),
                                        scales.as_arg(),
                                        gw.w_db.as_arg(),
                                        self.scratch.gdp_qkvg.as_arg(),
                                        self.scratch.gdp_db.as_arg(),
                                        KernelArg::from(gdp_qkvg_n as i32),
                                        KernelArg::from(gdp_db_n as i32),
                                        KernelArg::from(d as i32),
                                    ],
                                )
                                .map_err(|e| e.to_string())?;
                        } else {
                            let overlap_db = !overlap_moe;
                            if overlap_db {
                                self.stream.record_sync_event(&self.ev_fork).map_err(|e| e.to_string())?;
                                self.aux_stream.wait_sync_event(&self.ev_fork).map_err(|e| e.to_string())?;
                                self.launch_bf16_gemm_on(
                                    &self.aux_stream,
                                    &self.scratch.x_mixer,
                                    &gw.w_db,
                                    &self.scratch.gdp_db,
                                    m32,
                                    gdp_db_n as u32,
                                    d32,
                                )?;
                            }
                            self.launch_linear(&self.scratch.x_mixer, &gw.w_qkvg, &self.scratch.gdp_qkvg, m32, gdp_qkvg_n as u32, d32)?;
                            if overlap_db {
                                self.stream.join_stream(&self.aux_stream, &self.ev_join).map_err(|e| e.to_string())?;
                            } else {
                                self.launch_bf16_gemm(&self.scratch.x_mixer, &gw.w_db, &self.scratch.gdp_db, m32, gdp_db_n as u32, d32)?;
                            }
                        }
                        let snap_q_arg = if save_gdp_snaps {
                            st.snap_conv_q.as_ref().map(|b| b.as_arg()).unwrap_or_else(|| KernelArg::from(0u64))
                        } else {
                            KernelArg::from(0u64)
                        };
                        let snap_k_arg = if save_gdp_snaps {
                            st.snap_conv_k.as_ref().map(|b| b.as_arg()).unwrap_or_else(|| KernelArg::from(0u64))
                        } else {
                            KernelArg::from(0u64)
                        };
                        let snap_v_arg = if save_gdp_snaps {
                            st.snap_conv_v.as_ref().map(|b| b.as_arg()).unwrap_or_else(|| KernelArg::from(0u64))
                        } else {
                            KernelArg::from(0u64)
                        };
                        let snap_ssm_arg = if save_gdp_snaps {
                            st.snap_ssm.as_ref().map(|b| b.as_arg()).unwrap_or_else(|| KernelArg::from(0u64))
                        } else {
                            KernelArg::from(0u64)
                        };
                        self.stream
                            .launch(
                                &self.kernels.gdp_step_fused_multi,
                                LaunchConfig::new([self.cfg.gdp.n_v_heads as u32, 1, 1], [512, 1, 1], 0),
                                &[
                                    self.scratch.gdp_qkvg.as_arg(),
                                    self.scratch.gdp_db.as_arg(),
                                    gw.q_conv1d.as_arg(),
                                    gw.k_conv1d.as_arg(),
                                    gw.v_conv1d.as_arg(),
                                    st.conv_q.as_arg(),
                                    st.conv_k.as_arg(),
                                    st.conv_v.as_arg(),
                                    gw.a_log.as_arg(),
                                    gw.dt_bias.as_arg(),
                                    gw.o_norm.as_arg(),
                                    st.ssm.as_arg(),
                                    self.scratch.gdp_o.as_arg(),
                                    snap_q_arg,
                                    snap_k_arg,
                                    snap_v_arg,
                                    snap_ssm_arg,
                                    KernelArg::from(m as i32),
                                    KernelArg::from(self.cfg.gdp.n_v_heads as i32),
                                    KernelArg::from(gdp_qkvg_n as i32),
                                    KernelArg::from(gdp_db_n as i32),
                                    KernelArg::from(self.cfg.norm_eps),
                                ],
                            )
                            .map_err(|e| e.to_string())?;
                    } else {
                        // Fused w_qkvg [18432, 3072] + fused w_db [96, 3072] (concurrent on aux_stream if free!)
                        let overlap_db = !overlap_moe && m <= 4;
                        if overlap_db {
                            self.stream.record_sync_event(&self.ev_fork).map_err(|e| e.to_string())?;
                            self.aux_stream.wait_sync_event(&self.ev_fork).map_err(|e| e.to_string())?;
                            self.launch_bf16_gemm_on(
                                &self.aux_stream,
                                &self.scratch.x_mixer,
                                &gw.w_db,
                                &self.scratch.gdp_db,
                                m32,
                                gdp_db_n as u32,
                                d32,
                            )?;
                        }
                        self.launch_linear(&self.scratch.x_mixer, &gw.w_qkvg, &self.scratch.gdp_qkvg, m32, gdp_qkvg_n as u32, d32)?;
                        if !overlap_db {
                            self.launch_bf16_gemm(&self.scratch.x_mixer, &gw.w_db, &self.scratch.gdp_db, m32, gdp_db_n as u32, d32)?;
                        }

                        // Fused Q+K+V causal conv1d + SiLU (2D tiled for prefill M>=32, 1D for decode/MTP!)
                        let tot_qkv_ch = (gdp_q + gdp_k + gdp_v) as u32;
                        if m >= 32 && !save_gdp_snaps {
                            self.stream
                                .launch(
                                    &self.kernels.gdp_conv1d_qkv_silu_prefill,
                                    LaunchConfig::new([tot_qkv_ch.div_ceil(256), m32.div_ceil(16), 1], [256, 1, 1], 0),
                                    &[
                                        self.scratch.gdp_qkvg.as_arg(),
                                        gw.q_conv1d.as_arg(),
                                        gw.k_conv1d.as_arg(),
                                        gw.v_conv1d.as_arg(),
                                        st.conv_q.as_arg(),
                                        st.conv_k.as_arg(),
                                        st.conv_v.as_arg(),
                                        self.scratch.gdp_q_c.as_arg(),
                                        self.scratch.gdp_k_c.as_arg(),
                                        self.scratch.gdp_v_c.as_arg(),
                                        KernelArg::from(m as i32),
                                        KernelArg::from(gdp_qkvg_n as i32),
                                        KernelArg::from(gdp_q as i32),
                                        KernelArg::from(gdp_k as i32),
                                        KernelArg::from(gdp_v as i32),
                                    ],
                                )
                                .map_err(|e| e.to_string())?;
                            self.stream
                                .launch(
                                    &self.kernels.gdp_conv1d_qkv_commit_state,
                                    LaunchConfig::one_dimensional(tot_qkv_ch.div_ceil(256), 256),
                                    &[
                                        self.scratch.gdp_qkvg.as_arg(),
                                        st.conv_q.as_arg(),
                                        st.conv_k.as_arg(),
                                        st.conv_v.as_arg(),
                                        KernelArg::from(m as i32),
                                        KernelArg::from(gdp_qkvg_n as i32),
                                        KernelArg::from(gdp_q as i32),
                                        KernelArg::from(gdp_k as i32),
                                        KernelArg::from(gdp_v as i32),
                                    ],
                                )
                                .map_err(|e| e.to_string())?;
                        } else {
                            let snap_q_arg = if save_gdp_snaps && m > 1 {
                                st.snap_conv_q.as_ref().map(|b| b.as_arg()).unwrap_or_else(|| KernelArg::from(0u64))
                            } else {
                                KernelArg::from(0u64)
                            };
                            let snap_k_arg = if save_gdp_snaps && m > 1 {
                                st.snap_conv_k.as_ref().map(|b| b.as_arg()).unwrap_or_else(|| KernelArg::from(0u64))
                            } else {
                                KernelArg::from(0u64)
                            };
                            let snap_v_arg = if save_gdp_snaps && m > 1 {
                                st.snap_conv_v.as_ref().map(|b| b.as_arg()).unwrap_or_else(|| KernelArg::from(0u64))
                            } else {
                                KernelArg::from(0u64)
                            };
                            self.stream
                                .launch(
                                    &self.kernels.gdp_conv1d_qkv_silu,
                                    LaunchConfig::one_dimensional(tot_qkv_ch.div_ceil(256), 256),
                                    &[
                                        self.scratch.gdp_qkvg.as_arg(),
                                        gw.q_conv1d.as_arg(),
                                        gw.k_conv1d.as_arg(),
                                        gw.v_conv1d.as_arg(),
                                        st.conv_q.as_arg(),
                                        st.conv_k.as_arg(),
                                        st.conv_v.as_arg(),
                                        self.scratch.gdp_q_c.as_arg(),
                                        self.scratch.gdp_k_c.as_arg(),
                                        self.scratch.gdp_v_c.as_arg(),
                                        KernelArg::from(m as i32),
                                        KernelArg::from(gdp_qkvg_n as i32),
                                        KernelArg::from(gdp_q as i32),
                                        KernelArg::from(gdp_k as i32),
                                        KernelArg::from(gdp_v as i32),
                                        snap_q_arg,
                                        snap_k_arg,
                                        snap_v_arg,
                                    ],
                                )
                                .map_err(|e| e.to_string())?;
                        }
                        if overlap_db {
                            self.stream.join_stream(&self.aux_stream, &self.ev_join).map_err(|e| e.to_string())?;
                        }

                        // Rank-3 Householder recurrence: Chunkwise Parallel WY Tensor-Core for prefill (m >= 32)!
                        if m >= 32 && !save_gdp_snaps {
                            let wy_chunks = (m as u32).div_ceil(16);
                            self.stream
                                .launch(
                                    &self.kernels.gdp_wy_prep,
                                    LaunchConfig::new([self.cfg.gdp.n_v_heads as u32, wy_chunks, 1], [128, 1, 1], 0),
                                    &[
                                        self.scratch.gdp_q_c.as_arg(),
                                        self.scratch.gdp_k_c.as_arg(),
                                        self.scratch.gdp_v_c.as_arg(),
                                        self.scratch.gdp_db.as_arg(),
                                        self.scratch.gdp_db.as_arg_at(self.cfg.gdp.n_v_heads).map_err(|e| e.to_string())?,
                                        gw.a_log.as_arg(),
                                        gw.dt_bias.as_arg(),
                                        self.scratch.wy_w.as_arg(),
                                        self.scratch.wy_u.as_arg(),
                                        self.scratch.wy_kdec_t.as_arg(),
                                        self.scratch.wy_qdec.as_arg(),
                                        self.scratch.wy_mq.as_arg(),
                                        self.scratch.wy_decay.as_arg(),
                                        KernelArg::from(m as i32),
                                        KernelArg::from(self.cfg.gdp.n_v_heads as i32),
                                        KernelArg::from(gdp_db_n as i32),
                                        KernelArg::from(gdp_db_n as i32),
                                    ],
                                )
                                .map_err(|e| e.to_string())?;
                            self.stream
                                .launch(
                                    &self.kernels.gdp_wy_scan,
                                    LaunchConfig::new([self.cfg.gdp.n_v_heads as u32, 2, 1], [256, 1, 1], 0),
                                    &[
                                        self.scratch.wy_w.as_arg(),
                                        self.scratch.wy_u.as_arg(),
                                        self.scratch.wy_kdec_t.as_arg(),
                                        self.scratch.wy_qdec.as_arg(),
                                        self.scratch.wy_mq.as_arg(),
                                        self.scratch.wy_decay.as_arg(),
                                        st.ssm.as_arg(),
                                        self.scratch.gdp_y.as_arg(),
                                        KernelArg::from(m as i32),
                                        KernelArg::from(self.cfg.gdp.n_v_heads as i32),
                                    ],
                                )
                                .map_err(|e| e.to_string())?;
                        } else {
                            let snap_ssm_arg = if save_gdp_snaps && m > 1 {
                                st.snap_ssm.as_ref().map(|b| b.as_arg()).unwrap_or_else(|| KernelArg::from(0u64))
                            } else {
                                KernelArg::from(0u64)
                            };
                            let gdp_grid_y = if m >= 16 { 16u32 } else { 4u32 };
                            self.stream
                                .launch(
                                    &self.kernels.gdp_recurrent,
                                    LaunchConfig::new([self.cfg.gdp.n_v_heads as u32, gdp_grid_y, 1], [128, 1, 1], 0),
                                    &[
                                        self.scratch.gdp_q_c.as_arg(),
                                        self.scratch.gdp_k_c.as_arg(),
                                        self.scratch.gdp_v_c.as_arg(),
                                        self.scratch.gdp_db.as_arg(),
                                        self.scratch.gdp_db.as_arg_at(self.cfg.gdp.n_v_heads).map_err(|e| e.to_string())?,
                                        gw.a_log.as_arg(),
                                        gw.dt_bias.as_arg(),
                                        st.ssm.as_arg(),
                                        self.scratch.gdp_y.as_arg(),
                                        KernelArg::from(m as i32),
                                        KernelArg::from(self.cfg.gdp.n_v_heads as i32),
                                        snap_ssm_arg,
                                        KernelArg::from(gdp_db_n as i32),
                                        KernelArg::from(gdp_db_n as i32),
                                    ],
                                )
                                .map_err(|e| e.to_string())?;
                        }

                        // Mamba-2 grouped RMSNormGated reading gate directly from packed gdp_qkvg + wo
                        self.stream
                            .launch(
                                &self.kernels.gdp_o_norm_gate,
                                LaunchConfig::new([self.cfg.gdp.n_v_heads as u32, m32, 1], [64, 1, 1], 0),
                                &[
                                    self.scratch.gdp_y.as_arg(),
                                    self.scratch.gdp_qkvg.as_arg_at(gdp_q + gdp_k + gdp_v).map_err(|e| e.to_string())?,
                                    gw.o_norm.as_arg(),
                                    self.scratch.gdp_o.as_arg(),
                                    KernelArg::from(m as i32),
                                    KernelArg::from(self.cfg.gdp.n_v_heads as i32),
                                    KernelArg::from(self.cfg.norm_eps),
                                    KernelArg::from(gdp_qkvg_n as i32),
                                ],
                            )
                            .map_err(|e| e.to_string())?;
                    }
                    (&self.scratch.gdp_o, &gw.wo, gdp_o as u32)
                }
                MixerWeights::Dsa(dw) => {
                    let st = &self.dsa_states[blk.dsa_state_idx.unwrap()];
                    let p = if use_pos_ptr { Some(&self.scratch.d_pos) } else { None };
                    self.run_dsa_attn_only(&self.scratch.x_mixer, dw, st, start_pos, m, p, !overlap_moe)?;
                    (&self.scratch.dsa_attn_out, &dw.wo, (self.cfg.n_heads * self.cfg.head_dim) as u32)
                }
            };

            // 2. Mixer wo + fused wide_write + FFN (or next-block / final readout) wide_read_norm
            self.launch_linear(wo_in, wo_w, &self.scratch.y_mixer, m32, d32, wo_k)?;
            match &blk.ffn {
                FfnWeights::None => {
                    self.fuse_wide_write_and_read_next(&self.scratch.y_mixer, None, &blk.attn_conn, next_blk, m)?;
                }
                FfnWeights::Dense(df) => {
                    let wr_threads = if d == 3072 { 384u32 } else { 256u32 };
                    self.stream
                        .launch(
                            &self.kernels.wide_write_read_norm_bf16,
                            LaunchConfig::new([m32, 1, 1], [wr_threads, 1, 1], 0),
                            &[
                                self.scratch.streams.as_arg(),
                                self.scratch.y_mixer.as_arg(),
                                KernelArg::from(0u64),
                                blk.attn_conn.write_logit.as_arg(),
                                blk.attn_conn.ret_logit.as_arg(),
                                df.ffn_conn.read_logit.as_arg(),
                                df.ffn_norm.as_arg(),
                                self.scratch.x_ffn.as_arg(),
                                KernelArg::from(m as i32),
                                KernelArg::from(d as i32),
                                KernelArg::from(max_forget),
                                KernelArg::from(self.cfg.norm_eps),
                            ],
                        )
                        .map_err(|e| e.to_string())?;
                    self.launch_linear_ex(
                        &self.stream,
                        &self.scratch.x_ffn,
                        &df.w1,
                        &self.scratch.dense_inter,
                        m32,
                        self.cfg.hidden_dim as u32,
                        d32,
                        self.cfg.squared_relu_tanh_clamp_scale,
                    )?;
                    self.launch_linear(&self.scratch.dense_inter, &df.w2, &self.scratch.y_shared, m32, d32, self.cfg.hidden_dim as u32)?;
                    self.fuse_wide_write_and_read_next(&self.scratch.y_shared, None, &df.ffn_conn, next_blk, m)?;
                }
                FfnWeights::Moe(mw) => {
                    let conn = mw.ffn_conn.as_ref().unwrap();
                    let wr_threads = if d == 3072 { 384u32 } else { 256u32 };
                    self.stream
                        .launch(
                            &self.kernels.wide_write_read_norm_bf16,
                            LaunchConfig::new([m32, 1, 1], [wr_threads, 1, 1], 0),
                            &[
                                self.scratch.streams.as_arg(),
                                self.scratch.y_mixer.as_arg(),
                                KernelArg::from(0u64),
                                blk.attn_conn.write_logit.as_arg(),
                                blk.attn_conn.ret_logit.as_arg(),
                                conn.read_logit.as_arg(),
                                mw.ffn_norm.as_arg(),
                                self.scratch.x_ffn.as_arg(),
                                KernelArg::from(m as i32),
                                KernelArg::from(d as i32),
                                KernelArg::from(max_forget),
                                KernelArg::from(self.cfg.norm_eps),
                            ],
                        )
                        .map_err(|e| e.to_string())?;
                    if !overlap_moe && !overlap_moe_prefill {
                        self.run_moe_routed_on(&self.stream, &self.scratch.x_shortcut, mw, m)?;
                    }
                    self.run_moe_shared_on(&self.stream, &self.scratch.x_ffn, mw, m)?;
                    if overlap_moe {
                        self.stream.join_stream(&self.aux_stream, &self.ev_join).map_err(|e| e.to_string())?;
                    } else if overlap_moe_prefill {
                        self.stream.join_stream(&self.aux_stream, &self.ev_join).map_err(|e| e.to_string())?;
                        let lat = self.cfg.moe.expert_latent_dim as u32;
                        self.launch_linear_ex(&self.stream, &self.scratch.moe_y_norm, &mw.up_proj, &self.scratch.y_routed, m32, d32, lat, 0.0)?;
                    }
                    self.fuse_wide_write_and_read_next(
                        &self.scratch.y_routed,
                        Some(&self.scratch.y_shared),
                        conn,
                        next_blk,
                        m,
                    )?;
                }
            }
        }
        Ok(())
    }

    fn upload_host_embeds(&self, token_ids: &[i32]) -> Result<(), String> {
        let d = self.cfg.dim;
        let total = token_ids.len() * d;
        if token_ids.len() <= 4 {
            let mut pin = self.scratch.host_embeds_pin.borrow_mut();
            {
                let dst = pin.as_mut_slice().map_err(|e| e.to_string())?;
                for (i, &tid) in token_ids.iter().enumerate() {
                    let id = (tid as usize).min(self.cfg.vocab_size - 1);
                    dst[i * d..(i + 1) * d]
                        .copy_from_slice(&self.host_embeddings[id * d..(id + 1) * d]);
                }
            }
            let src = pin.as_slice().map_err(|e| e.to_string())?;
            return self
                .stream
                .copy_from_host_slice_at_async(&src[..total], &self.scratch.embeds, 0)
                .map_err(|e| e.to_string());
        }
        let mut staged = vec![0u16; total];
        for (i, &tid) in token_ids.iter().enumerate() {
            let id = (tid as usize).min(self.cfg.vocab_size - 1);
            staged[i * d..(i + 1) * d].copy_from_slice(&self.host_embeddings[id * d..(id + 1) * d]);
        }
        self.stream
            .copy_from_host_slice_at_async(&staged, &self.scratch.embeds, 0)
            .map_err(|e| e.to_string())
    }

    fn upload_pos_pinned(&self, pos: usize, dst: &DeviceBuffer<'ctx, i32>) -> Result<(), String> {
        let mut pin = self.scratch.host_pos_pin.borrow_mut();
        pin.as_mut_slice().map_err(|e| e.to_string())?[0] = pos as i32;
        let src = pin.as_slice().map_err(|e| e.to_string())?;
        self.stream
            .copy_from_host_slice_at_async(&src[..1], dst, 0)
            .map_err(|e| e.to_string())
    }

    fn enqueue_head_logits(
        &self,
        h_in: &DeviceBuffer<'ctx, u16>,
        head: &LinearWeight<'ctx>,
        m_logits: usize,
        with_argmax: bool,
    ) -> Result<(), String> {
        let d = self.cfg.dim as u32;
        let v = self.cfg.vocab_size as u32;
        let m32 = m_logits as u32;
        let splits = self.scratch.num_argmax_splits;
        match head {
            LinearWeight::Bf16(wb) => {
                self.launch_bf16_gemm_f32(h_in, wb, &self.scratch.logits_f32, m32, v, d)?;
                if with_argmax {
                    self.stream
                        .launch(
                            &self.kernels.argmax_split_f32,
                            LaunchConfig::new([splits, m32, 1], [256, 1, 1], 0),
                            &[
                                self.scratch.logits_f32.as_arg(),
                                self.scratch.argmax_vals.as_arg(),
                                self.scratch.argmax_ids.as_arg(),
                                KernelArg::from(v as i32),
                                KernelArg::from(splits as i32),
                            ],
                        )
                        .map_err(|e| e.to_string())?;
                }
            }
            LinearWeight::RowMajorW4g32A16 { weight, scales }
                if with_argmax && m_logits == 1 && v >= 592 * 16 && d <= 3072 && d % 32 == 0 =>
            {
                // Wave 11 native SM80 W4G32 draft lm_head + register argmax + last-CTA merge (~0.27 ms!)
                self.stream
                    .launch(
                        &self.kernels.lm_head_w4g32_argmax_m1,
                        LaunchConfig::new([592, 1, 1], [128, 1, 1], 0),
                        &[
                            h_in.as_arg(),
                            weight.as_arg(),
                            scales.as_arg(),
                            self.scratch.argmax_vals.as_arg(),
                            self.scratch.argmax_ids.as_arg(),
                            self.scratch.argmax_out.as_arg(),
                            self.scratch.barrier_cnt.as_arg(),
                            KernelArg::from(v as i32),
                            KernelArg::from(d as i32),
                        ],
                    )
                    .map_err(|e| e.to_string())?;
                return Ok(());
            }
            LinearWeight::RowMajorW4g32A16 { .. } => {
                return Err("RowMajorW4g32A16 requires with_argmax=true, m_logits=1, d<=3072".to_owned());
            }
            LinearWeight::RowMajorW8a16 { weight, scales }
                if with_argmax
                    && (1..=3).contains(&m_logits)
                    && v >= 592 * 16
                    && d <= 3072 =>
            {
                // Wave 9/11 fused grid-strided lm_head + register argmax + last-CTA-wins merge (0 logit HBM writes!)
                let kfn = match m_logits {
                    1 => &self.kernels.lm_head_w8a16_argmax_m1,
                    2 => &self.kernels.lm_head_w8a16_argmax_m2,
                    _ => &self.kernels.lm_head_w8a16_argmax_m3,
                };
                self.stream
                    .launch(
                        kfn,
                        LaunchConfig::new([592, 1, 1], [128, 1, 1], 0),
                        &[
                            h_in.as_arg(),
                            weight.as_arg(),
                            scales.as_arg(),
                            self.scratch.argmax_vals.as_arg(),
                            self.scratch.argmax_ids.as_arg(),
                            self.scratch.argmax_out.as_arg(),
                            self.scratch.barrier_cnt.as_arg(),
                            KernelArg::from(v as i32),
                            KernelArg::from(d as i32),
                        ],
                    )
                    .map_err(|e| e.to_string())?;
                return Ok(());
            }
            LinearWeight::RowMajorW8a16 { .. }
            | LinearWeight::MarlinW8a16 { .. }
            | LinearWeight::MarlinW4a16 { .. } => {
                self.launch_linear(h_in, head, &self.scratch.logits_bf16, m32, v, d)?;
                if with_argmax {
                    self.stream
                        .launch(
                            &self.kernels.argmax_split_bf16,
                            LaunchConfig::new([splits, m32, 1], [256, 1, 1], 0),
                            &[
                                self.scratch.logits_bf16.as_arg(),
                                self.scratch.argmax_vals.as_arg(),
                                self.scratch.argmax_ids.as_arg(),
                                KernelArg::from(v as i32),
                                KernelArg::from(splits as i32),
                            ],
                        )
                        .map_err(|e| e.to_string())?;
                }
            }
        }
        if with_argmax {
            self.stream
                .launch(
                    &self.kernels.argmax_merge_f32,
                    LaunchConfig::new([m32, 1, 1], [256, 1, 1], 0),
                    &[
                        self.scratch.argmax_vals.as_arg(),
                        self.scratch.argmax_ids.as_arg(),
                        self.scratch.argmax_out.as_arg(),
                        KernelArg::from(splits as i32),
                    ],
                )
                .map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    fn compute_logits_and_sample(
        &self,
        hidden_row_offset: usize,
        m_logits: usize,
        temperature: f32,
        top_p: f32,
        min_p: f32,
        rng_state: &mut u64,
    ) -> Result<Vec<i32>, String> {
        let d = self.cfg.dim;
        let h_view = self
            .scratch
            .x_mixer
            .view(hidden_row_offset * d, m_logits * d)
            .map_err(|e| e.to_string())?;
        let greedy = temperature <= 0.0;
        self.enqueue_head_logits(&h_view, &self.lm_head, m_logits, greedy)?;
        if greedy {
            return self.read_argmax_ids(m_logits);
        }
        self.read_and_sample_logits(m_logits, temperature, top_p, min_p, rng_state)
    }

    /// Enqueue target `lm_head` (+ optional greedy `argmax`) for `m_logits` rows at row 0 (graph-capturable).
    fn enqueue_logits_from_zero(&self, m_logits: usize, with_argmax: bool) -> Result<(), String> {
        self.enqueue_head_logits(&self.scratch.x_mixer, &self.lm_head, m_logits, with_argmax)
    }

    /// Enqueue MTP draft `lm_head` (lossless Marlin W4A16 copy when loaded) + greedy `argmax` for 1 row at row 0.
    fn enqueue_draft_argmax_from_zero(&self) -> Result<(), String> {
        let head = self.draft_lm_head.as_ref().unwrap_or(&self.lm_head);
        self.enqueue_head_logits(&self.scratch.x_mixer, head, 1, true)
    }

    fn read_argmax_ids(&self, m_logits: usize) -> Result<Vec<i32>, String> {
        if m_logits <= 8 {
            let mut pin = self.scratch.host_argmax_pin.borrow_mut();
            {
                let dst = pin.as_mut_slice().map_err(|e| e.to_string())?;
                self.stream
                    .copy_to_host_slice_async(&self.scratch.argmax_out, 0, &mut dst[..m_logits])
                    .map_err(|e| e.to_string())?;
            }
            self.stream.synchronize().map_err(|e| e.to_string())?;
            let src = pin.as_slice().map_err(|e| e.to_string())?;
            return Ok(src[..m_logits].to_vec());
        }
        let mut ids = vec![0i32; m_logits];
        self.stream
            .copy_to_host_slice_async(&self.scratch.argmax_out, 0, &mut ids)
            .map_err(|e| e.to_string())?;
        self.stream.synchronize().map_err(|e| e.to_string())?;
        Ok(ids)
    }

    fn read_and_sample_logits(
        &self,
        m_logits: usize,
        temperature: f32,
        top_p: f32,
        min_p: f32,
        rng_state: &mut u64,
    ) -> Result<Vec<i32>, String> {
        let v = self.cfg.vocab_size;
        let host_logits: Vec<f32> = match self.lm_head {
            LinearWeight::Bf16(_) => {
                let mut buf = vec![0.0f32; m_logits * v];
                self.stream
                    .copy_to_host_slice_async(&self.scratch.logits_f32, 0, &mut buf)
                    .map_err(|e| e.to_string())?;
                self.stream.synchronize().map_err(|e| e.to_string())?;
                buf
            }
            LinearWeight::RowMajorW8a16 { .. }
            | LinearWeight::RowMajorW4g32A16 { .. }
            | LinearWeight::MarlinW8a16 { .. }
            | LinearWeight::MarlinW4a16 { .. } => {
                let mut raw = vec![0u16; m_logits * v];
                self.stream
                    .copy_to_host_slice_async(&self.scratch.logits_bf16, 0, &mut raw)
                    .map_err(|e| e.to_string())?;
                self.stream.synchronize().map_err(|e| e.to_string())?;
                raw.into_iter()
                    .map(|b| f32::from_bits((b as u32) << 16))
                    .collect()
            }
        };
        let mut out = Vec::with_capacity(m_logits);
        for row in 0..m_logits {
            let slice = &host_logits[row * v..(row + 1) * v];
            out.push(sample_logits_f32(slice, temperature, top_p, min_p, rng_state));
        }
        Ok(out)
    }

    fn capture_graph<F>(&self, f: F) -> Result<GraphExec<'ctx>, String>
    where
        F: FnOnce(&Self) -> Result<(), String>,
    {
        self.stream.synchronize().map_err(|e| e.to_string())?;
        self.stream
            .begin_capture(CaptureMode::ThreadLocal)
            .map_err(|e| format!("begin_capture: {e}"))?;
        let cap_res = f(self);
        let graph_res = self.stream.end_capture().map_err(|e| format!("end_capture: {e}"));
        cap_res?;
        let graph = graph_res?;
        graph.instantiate().map_err(|e| format!("graph instantiate: {e}"))
    }

    /// Execute one `M=1` target decode step (with CUDA Graph when `use_graph` is true).
    fn run_decode_m1(
        &mut self,
        pos: usize,
        tok: i32,
        temperature: f32,
        top_p: f32,
        min_p: f32,
        rng_state: &mut u64,
        use_graph: bool,
    ) -> Result<i32, String> {
        let greedy = temperature <= 0.0;
        self.upload_host_embeds(&[tok])?;
        if use_graph {
            self.upload_pos_pinned(pos, &self.scratch.d_pos)?;
            if greedy {
                if self.graph_decode_m1_greedy.is_none() {
                    let exec = self.capture_graph(|eng| {
                        eng.forward_chunk(0, 1, true, false)?;
                        eng.enqueue_logits_from_zero(1, true)
                    })?;
                    self.graph_decode_m1_greedy = Some(exec);
                }
                self.stream
                    .launch_graph(self.graph_decode_m1_greedy.as_ref().unwrap())
                    .map_err(|e| e.to_string())?;
                return Ok(self.read_argmax_ids(1)?[0]);
            } else {
                if self.graph_decode_m1_logits.is_none() {
                    let exec = self.capture_graph(|eng| {
                        eng.forward_chunk(0, 1, true, false)?;
                        eng.enqueue_logits_from_zero(1, false)
                    })?;
                    self.graph_decode_m1_logits = Some(exec);
                }
                self.stream
                    .launch_graph(self.graph_decode_m1_logits.as_ref().unwrap())
                    .map_err(|e| e.to_string())?;
                return Ok(self.read_and_sample_logits(1, temperature, top_p, min_p, rng_state)?[0]);
            }
        }
        self.forward_chunk(pos, 1, false, false)?;
        let ids = self.compute_logits_and_sample(0, 1, temperature, top_p, min_p, rng_state)?;
        Ok(ids[0])
    }

    /// Execute one `M = 1 + k` (`k in 1..=3`) target verify step with per-step GDP snapshots (zero-replay!).
    fn run_verify_step(
        &mut self,
        base_pos: usize,
        verify_in: &[i32],
        use_graph: bool,
    ) -> Result<Vec<i32>, String> {
        let m = verify_in.len();
        let k = m - 1;
        self.upload_host_embeds(verify_in)?;
        if use_graph && (1..=3).contains(&k) {
            self.upload_pos_pinned(base_pos, &self.scratch.d_pos)?;
            if self.graph_verify_m[k - 1].is_none() {
                let exec = self.capture_graph(|eng| {
                    eng.forward_chunk(0, m, true, true)?;
                    eng.enqueue_logits_from_zero(m, true)
                })?;
                self.graph_verify_m[k - 1] = Some(exec);
            }
            self.stream
                .launch_graph(self.graph_verify_m[k - 1].as_ref().unwrap())
                .map_err(|e| e.to_string())?;
            return self.read_argmax_ids(m);
        }
        self.forward_chunk(base_pos, m, false, true)?;
        let mut dummy_rng = 0u64;
        self.compute_logits_and_sample(0, m, 0.0, 1.0, 0.0, &mut dummy_rng)
    }

    /// Execute an `m`-token (`1..=4`) MTP commit/draft step (`h_in` in `x_mixer[0..m*D]`, `toks` in `embeds[0..m*D]`).
    /// Leaves final `mtp_h` copied to `x_mixer[0..D]` and returns greedy next draft token ID!
    fn run_mtp_step_and_sample(
        &mut self,
        mtp_pos: usize,
        toks: &[i32],
        use_graph: bool,
    ) -> Result<i32, String> {
        let m = toks.len();
        let d = self.cfg.dim;
        self.upload_host_embeds(toks)?;
        if use_graph && (1..=4).contains(&m) {
            self.upload_pos_pinned(mtp_pos, &self.scratch.d_mtp_pos)?;
            if self.graph_mtp_m[m - 1].is_none() {
                let exec = self.capture_graph(|eng| {
                    eng.run_mtp_chunk(0, m, true)?;
                    if m > 1 {
                        eng.stream
                            .copy_device_range(
                                &eng.scratch.x_mixer,
                                (m - 1) * d,
                                &eng.scratch.x_mixer,
                                0,
                                d,
                            )
                            .map_err(|e| e.to_string())?;
                    }
                    eng.enqueue_draft_argmax_from_zero()
                })?;
                self.graph_mtp_m[m - 1] = Some(exec);
            }
            self.stream
                .launch_graph(self.graph_mtp_m[m - 1].as_ref().unwrap())
                .map_err(|e| e.to_string())?;
            return Ok(self.read_argmax_ids(1)?[0]);
        }
        self.run_mtp_chunk(mtp_pos, m, false)?;
        if m > 1 {
            self.stream
                .copy_device_range(&self.scratch.x_mixer, (m - 1) * d, &self.scratch.x_mixer, 0, d)
                .map_err(|e| e.to_string())?;
        }
        self.enqueue_draft_argmax_from_zero()?;
        Ok(self.read_argmax_ids(1)?[0])
    }

    /// Execute an `m`-token MTP chunk (`h_in` in `scratch.x_mixer[0..m*D]`, shifted `e_in` in `scratch.embeds[0..m*D]`).
    /// Updates MTP's DSA KV cache at `mtp_pos..mtp_pos+m` and writes normalized `mtp_h` into `scratch.x_mixer[0..m*D]`.
    fn run_mtp_chunk(&self, mtp_pos: usize, m: usize, use_pos_ptr: bool) -> Result<(), String> {
        let mtp = self.mtp.as_ref().ok_or_else(|| "MTP not loaded".to_owned())?;
        let mtp_st = self.mtp_dsa_state.as_ref().unwrap();
        let d = self.cfg.dim;
        let d32 = d as u32;
        let m32 = m as u32;
        let elems = (m * d) as i64;
        let add_blocks = (elems as u32).div_ceil(256);

        self.stream
            .launch(
                &self.kernels.rmsnorm_bf16,
                LaunchConfig::new([m32, 1, 1], [256, 1, 1], 0),
                &[
                    self.scratch.embeds.as_arg(),
                    mtp.norm_e.as_arg(),
                    self.scratch.mtp_e_norm.as_arg(),
                    KernelArg::from(m as i32),
                    KernelArg::from(d as i32),
                    KernelArg::from(self.cfg.norm_eps),
                ],
            )
            .map_err(|e| e.to_string())?;
        self.stream
            .launch(
                &self.kernels.rmsnorm_bf16,
                LaunchConfig::new([m32, 1, 1], [256, 1, 1], 0),
                &[
                    self.scratch.x_mixer.as_arg(),
                    mtp.norm_h.as_arg(),
                    self.scratch.mtp_h_norm.as_arg(),
                    KernelArg::from(m as i32),
                    KernelArg::from(d as i32),
                    KernelArg::from(self.cfg.norm_eps),
                ],
            )
            .map_err(|e| e.to_string())?;
        // Exact concat order: [e_norm, h_norm]
        self.stream
            .launch(
                &self.kernels.concat_2_bf16,
                LaunchConfig::new([d32.div_ceil(256), m32, 1], [256, 1, 1], 0),
                &[
                    self.scratch.mtp_e_norm.as_arg(),
                    self.scratch.mtp_h_norm.as_arg(),
                    self.scratch.mtp_concat.as_arg(),
                    KernelArg::from(m as i32),
                    KernelArg::from(d as i32),
                ],
            )
            .map_err(|e| e.to_string())?;
        self.launch_linear(&self.scratch.mtp_concat, &mtp.linear, &self.scratch.mtp_res, m32, d32, 2 * d32)?;

        // Pre-attention norm + shortcut pre-norm both read pre-attn mtp_res
        self.stream
            .launch(
                &self.kernels.rmsnorm_bf16,
                LaunchConfig::new([m32, 1, 1], [256, 1, 1], 0),
                &[
                    self.scratch.mtp_res.as_arg(),
                    mtp.attn_norm.as_arg(),
                    self.scratch.x_mixer.as_arg(),
                    KernelArg::from(m as i32),
                    KernelArg::from(d as i32),
                    KernelArg::from(self.cfg.norm_eps),
                ],
            )
            .map_err(|e| e.to_string())?;
        self.stream
            .launch(
                &self.kernels.rmsnorm_bf16,
                LaunchConfig::new([m32, 1, 1], [256, 1, 1], 0),
                &[
                    self.scratch.mtp_res.as_arg(),
                    mtp.moe.shortcut_norm.as_arg(),
                    self.scratch.x_shortcut.as_arg(),
                    KernelArg::from(m as i32),
                    KernelArg::from(d as i32),
                    KernelArg::from(self.cfg.norm_eps),
                ],
            )
            .map_err(|e| e.to_string())?;

        let p = if use_pos_ptr {
            Some(&self.scratch.d_mtp_pos)
        } else {
            None
        };
        let overlap_mtp_moe = m <= 4;
        if overlap_mtp_moe {
            self.stream.record_sync_event(&self.ev_fork).map_err(|e| e.to_string())?;
            self.aux_stream.wait_sync_event(&self.ev_fork).map_err(|e| e.to_string())?;
            self.run_moe_routed_on(&self.aux_stream, &self.scratch.x_shortcut, &mtp.moe, m)?;
        }
        self.run_dsa(&self.scratch.x_mixer, &mtp.dsa, mtp_st, &self.scratch.y_mixer, mtp_pos, m, p, !overlap_mtp_moe)?;
        self.stream
            .launch(
                &self.kernels.add_bf16,
                LaunchConfig::one_dimensional(add_blocks, 256),
                &[
                    self.scratch.mtp_res.as_arg(),
                    self.scratch.y_mixer.as_arg(),
                    self.scratch.mtp_res.as_arg(),
                    KernelArg::from(elems),
                ],
            )
            .map_err(|e| e.to_string())?;
        self.stream
            .launch(
                &self.kernels.rmsnorm_bf16,
                LaunchConfig::new([m32, 1, 1], [256, 1, 1], 0),
                &[
                    self.scratch.mtp_res.as_arg(),
                    mtp.moe.ffn_norm.as_arg(),
                    self.scratch.x_ffn.as_arg(),
                    KernelArg::from(m as i32),
                    KernelArg::from(d as i32),
                    KernelArg::from(self.cfg.norm_eps),
                ],
            )
            .map_err(|e| e.to_string())?;
        if !overlap_mtp_moe {
            self.run_moe_routed_on(&self.stream, &self.scratch.x_shortcut, &mtp.moe, m)?;
        }
        self.run_moe_shared_on(&self.stream, &self.scratch.x_ffn, &mtp.moe, m)?;
        if overlap_mtp_moe {
            self.stream.join_stream(&self.aux_stream, &self.ev_join).map_err(|e| e.to_string())?;
        }
        self.stream
            .launch(
                &self.kernels.add_bf16,
                LaunchConfig::one_dimensional(add_blocks, 256),
                &[
                    self.scratch.mtp_res.as_arg(),
                    self.scratch.y_routed.as_arg(),
                    self.scratch.mtp_res.as_arg(),
                    KernelArg::from(elems),
                ],
            )
            .map_err(|e| e.to_string())?;
        self.stream
            .launch(
                &self.kernels.add_bf16,
                LaunchConfig::one_dimensional(add_blocks, 256),
                &[
                    self.scratch.mtp_res.as_arg(),
                    self.scratch.y_shared.as_arg(),
                    self.scratch.mtp_res.as_arg(),
                    KernelArg::from(elems),
                ],
            )
            .map_err(|e| e.to_string())?;
        self.stream
            .launch(
                &self.kernels.rmsnorm_bf16,
                LaunchConfig::new([m32, 1, 1], [256, 1, 1], 0),
                &[
                    self.scratch.mtp_res.as_arg(),
                    mtp.final_norm.as_arg(),
                    self.scratch.x_mixer.as_arg(),
                    KernelArg::from(m as i32),
                    KernelArg::from(d as i32),
                    KernelArg::from(self.cfg.norm_eps),
                ],
            )
            .map_err(|e| e.to_string())
    }

    /// Generate tokens for a multimodal or text prompt, invoking `on_token(id)` for each emitted token.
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
        // 1. Encode any input images via Pixtral ViT and map onto `[IMG]` (id=10) token positions
        let mut all_vis_emb: Vec<u16> = Vec::new();
        let mut vis_pos_map: HashMap<usize, usize> = HashMap::new();
        if !req.images.is_empty() {
            let vis = self
                .vision
                .as_ref()
                .ok_or_else(|| "images supplied but vision encoder is not loaded".to_owned())?;
            for img_in in &req.images {
                let pre = preprocess_rgb_image(&img_in.rgb, img_in.height, img_in.width, &vis.cfg)?;
                let d_emb = vis.encode(
                    self.ctx,
                    &self.stream,
                    &self.blas,
                    &self.scratch.blas_ws,
                    &self.kernels,
                    &pre,
                )?;
                let mut host_emb = vec![0u16; d_emb.len()];
                self.stream
                    .copy_to_host_slice_async(&d_emb, 0, &mut host_emb)
                    .map_err(|e| e.to_string())?;
                self.stream.synchronize().map_err(|e| e.to_string())?;
                all_vis_emb.extend_from_slice(&host_emb);
            }
            let mut v_idx = 0usize;
            for (pos, &tid) in req.prompt_ids.iter().enumerate() {
                if tid == TOK_IMG {
                    vis_pos_map.insert(pos, v_idx);
                    v_idx += 1;
                }
            }
            if v_idx * self.cfg.dim != all_vis_emb.len() {
                return Err(format!(
                    "prompt [IMG] token count ({v_idx}) != encoded vision token count ({})",
                    all_vis_emb.len() / self.cfg.dim
                ));
            }
        }

        let eff_mtp_steps = req.mtp_steps.unwrap_or(self.mtp_draft_steps).min(3);
        let can_mtp =
            req.use_mtp && self.mtp.is_some() && eff_mtp_steps > 0 && req.temperature <= 0.0;

        // 2. Chunked prefill (full max_chunk=3072 across all context lengths; dsa_scores sub-batches internally!)
        let d = self.cfg.dim;
        let total_p = req.prompt_ids.len();
        let mut pos = 0usize;
        let mut last_chunk_len = 0usize;
        let mut last_chunk_start = 0usize;
        while pos < total_p {
            let chunk = (total_p - pos).min(self.scratch.max_chunk);
            let mut staged = vec![0u16; chunk * d];
            for i in 0..chunk {
                let gpos = pos + i;
                if let Some(&v_idx) = vis_pos_map.get(&gpos) {
                    staged[i * d..(i + 1) * d]
                        .copy_from_slice(&all_vis_emb[v_idx * d..(v_idx + 1) * d]);
                } else {
                    let id = (req.prompt_ids[gpos] as usize).min(self.cfg.vocab_size - 1);
                    staged[i * d..(i + 1) * d]
                        .copy_from_slice(&self.host_embeddings[id * d..(id + 1) * d]);
                }
            }
            self.stream
                .copy_from_host_slice_at_async(&staged, &self.scratch.embeds, 0)
                .map_err(|e| e.to_string())?;
            self.forward_chunk(pos, chunk, false, false)?;

            // Populate MTP KV cache for non-final chunks using shifted prompt tokens
            if can_mtp && pos + chunk < total_p {
                let mut shifted = vec![0u16; chunk * d];
                for i in 0..chunk {
                    let next_gpos = pos + i + 1;
                    if let Some(&v_idx) = vis_pos_map.get(&next_gpos) {
                        shifted[i * d..(i + 1) * d]
                            .copy_from_slice(&all_vis_emb[v_idx * d..(v_idx + 1) * d]);
                    } else {
                        let id = (req.prompt_ids[next_gpos] as usize).min(self.cfg.vocab_size - 1);
                        shifted[i * d..(i + 1) * d]
                            .copy_from_slice(&self.host_embeddings[id * d..(id + 1) * d]);
                    }
                }
                self.stream
                    .copy_from_host_slice_at_async(&shifted, &self.scratch.embeds, 0)
                    .map_err(|e| e.to_string())?;
                self.run_mtp_chunk(pos, chunk, false)?;
            }

            last_chunk_start = pos;
            last_chunk_len = chunk;
            pos += chunk;
        }
        self.seq_len = total_p;

        let mut rng = req.seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let first_tok = self.compute_logits_and_sample(
            last_chunk_len - 1,
            1,
            req.temperature,
            req.top_p,
            req.min_p,
            &mut rng,
        )?[0];
        let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;

        // 3. Decode loop (with optional EAGLE-style greedy MTP depth-3 speculation + thinking-budget guard)
        let t_decode = Instant::now();
        let mut emitted = Vec::with_capacity(req.max_tokens);
        let mut finish_reason = "length".to_owned();
        let mut mtp_accepted = 0usize;
        let mut mtp_proposed = 0usize;

        let effective_think_cap = resolve_thinking_budget(
            req.max_tokens,
            req.thinking_budget,
            req.thinking_answer_reserve,
        );
        let mut in_think = false;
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
                if let Some(cap) = effective_think_cap
                    && *think_tokens >= cap
                    && actual != TOK_THINK_END
                {
                    actual = TOK_THINK_END;
                }
            }
            if actual == TOK_THINK {
                *in_think = true;
            } else if actual == TOK_THINK_END {
                *in_think = false;
            }
            if actual == TOK_EOS {
                *finish = "stop".to_owned();
                return (actual, false);
            }
            emitted.push(actual);
            on_token(actual);
            (actual, emitted.len() < req.max_tokens)
        };

        let (mut cur_tok, keep_going_first) =
            emit_one(first_tok, &mut emitted, &mut in_think, &mut think_tokens, &mut finish_reason);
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
                    mtp_accepted: 0,
                    mtp_proposed: 0,
                    finish_reason,
                },
            ));
        }

        // Complete MTP prefill for the final prompt chunk using [prompt_ids[last+1..], cur_tok]
        let mut next_draft0: Option<i32> = None;
        let mut dummy_rng = 0u64;
        if can_mtp {
            let mut shifted = vec![0u16; last_chunk_len * d];
            for i in 0..last_chunk_len {
                if i + 1 < last_chunk_len {
                    let next_gpos = last_chunk_start + i + 1;
                    if let Some(&v_idx) = vis_pos_map.get(&next_gpos) {
                        shifted[i * d..(i + 1) * d]
                            .copy_from_slice(&all_vis_emb[v_idx * d..(v_idx + 1) * d]);
                    } else {
                        let id = (req.prompt_ids[next_gpos] as usize).min(self.cfg.vocab_size - 1);
                        shifted[i * d..(i + 1) * d]
                            .copy_from_slice(&self.host_embeddings[id * d..(id + 1) * d]);
                    }
                } else {
                    let id = (cur_tok as usize).min(self.cfg.vocab_size - 1);
                    shifted[i * d..(i + 1) * d]
                        .copy_from_slice(&self.host_embeddings[id * d..(id + 1) * d]);
                }
            }
            self.stream
                .copy_from_host_slice_at_async(&shifted, &self.scratch.embeds, 0)
                .map_err(|e| e.to_string())?;
            self.run_mtp_chunk(last_chunk_start, last_chunk_len, false)?;
            let d0 = self.compute_logits_and_sample(
                last_chunk_len - 1,
                1,
                0.0,
                1.0,
                0.0,
                &mut dummy_rng,
            )?[0];
            if last_chunk_len > 1 {
                self.stream
                    .copy_device_range(
                        &self.scratch.x_mixer,
                        (last_chunk_len - 1) * d,
                        &self.scratch.x_mixer,
                        0,
                        d,
                    )
                    .map_err(|e| e.to_string())?;
            }
            next_draft0 = Some(d0);
        }

        let use_graph = req.use_cuda_graphs;
        while emitted.len() < req.max_tokens {
            let near_think_cap = in_think
                && effective_think_cap
                    .is_some_and(|cap| think_tokens + eff_mtp_steps + 1 >= cap);
            if can_mtp
                && !near_think_cap
                && req.max_tokens - emitted.len() >= 2
                && let Some(d0) = next_draft0.take()
            {
                // Draft k tokens via MTP (d0 already ready; run steps 1..k-1 with CUDA Graph)
                let k = eff_mtp_steps.min(req.max_tokens - emitted.len() - 1);
                let mut drafts = Vec::with_capacity(k);
                drafts.push(d0);
                for step in 1..k {
                    let dtok = self.run_mtp_step_and_sample(
                        self.seq_len + step - 1,
                        &[drafts[step - 1]],
                        use_graph,
                    )?;
                    drafts.push(dtok);
                }
                mtp_proposed += k;

                // Single graph-captured verify pass with per-step GDP snapshots -> ZERO target replay!
                let mut verify_in = Vec::with_capacity(1 + k);
                verify_in.push(cur_tok);
                verify_in.extend_from_slice(&drafts);
                let base_pos = self.seq_len;
                let verified = self.run_verify_step(base_pos, &verify_in, use_graph)?;

                let mut accepted = 0usize;
                for i in 0..k {
                    if verified[i] == drafts[i] {
                        accepted += 1;
                    } else {
                        break;
                    }
                }
                mtp_accepted += accepted;

                // Zero-replay rollback: restore GDP conv & SSM state from snapshot slot `accepted`!
                // scratch.x_mixer[0..(accepted+1)*D] ALREADY holds target h_{base_pos..=base_pos+accepted}.
                if accepted < k {
                    self.restore_gdp_snapshot_slot(accepted)?;
                }
                self.seq_len = base_pos + accepted + 1;

                let mut keep_going = true;
                let mut mtp_next = Vec::with_capacity(accepted + 1);
                for &t in &drafts[..accepted] {
                    let (actual, cont) =
                        emit_one(t, &mut emitted, &mut in_think, &mut think_tokens, &mut finish_reason);
                    mtp_next.push(actual);
                    if !cont {
                        keep_going = false;
                        break;
                    }
                }
                if !keep_going {
                    break;
                }
                let bonus = verified[accepted];
                let (actual_bonus, cont_bonus) =
                    emit_one(bonus, &mut emitted, &mut in_think, &mut think_tokens, &mut finish_reason);
                cur_tok = actual_bonus;
                mtp_next.push(actual_bonus);
                if !cont_bonus {
                    break;
                }

                // Commit verified (h, next_tok) pairs into MTP KV cache and predict next draft_0 (100% graphed!)
                let next_d0 = self.run_mtp_step_and_sample(base_pos, &mtp_next, use_graph)?;
                next_draft0 = Some(next_d0);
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
                if can_mtp {
                    let next_d0 = self.run_mtp_step_and_sample(base_pos, &[cur_tok], use_graph)?;
                    next_draft0 = Some(next_d0);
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
                mtp_accepted,
                mtp_proposed,
                finish_reason,
            },
        ))
    }
}

pub fn resolve_thinking_budget(
    max_tokens: usize,
    explicit_budget: Option<usize>,
    answer_reserve: Option<usize>,
) -> Option<usize> {
    let reserve_cap = answer_reserve.map(|r| max_tokens.saturating_sub(r + 1).max(1));
    match (explicit_budget, reserve_cap) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    }
}

pub fn sample_logits_f32(
    logits: &[f32],
    temperature: f32,
    top_p: f32,
    min_p: f32,
    rng_state: &mut u64,
) -> i32 {
    let mut max_l = f32::NEG_INFINITY;
    let mut argmax = 0usize;
    for (i, &v) in logits.iter().enumerate() {
        if v > max_l {
            max_l = v;
            argmax = i;
        }
    }
    if temperature <= 0.0 || !max_l.is_finite() {
        return argmax as i32;
    }
    let inv_t = 1.0 / temperature;
    let mut probs: Vec<(usize, f32)> = Vec::new();
    let mut sum = 0.0f32;
    // Fast min_p cutoff in log space: log(p_i / p_max) >= log(min_p)
    let log_cut = if min_p > 0.0 { min_p.ln() } else { -30.0 };
    for (i, &v) in logits.iter().enumerate() {
        let diff = (v - max_l) * inv_t;
        if diff >= log_cut {
            let p = diff.exp();
            sum += p;
            probs.push((i, p));
        }
    }
    if probs.is_empty() || sum <= 0.0 {
        return argmax as i32;
    }
    if top_p < 1.0 {
        probs.sort_by(|a, b| b.1.total_cmp(&a.1));
        let mut cum = 0.0f32;
        let mut keep = probs.len();
        for (idx, &(_, p)) in probs.iter().enumerate() {
            cum += p / sum;
            if cum >= top_p {
                keep = idx + 1;
                break;
            }
        }
        probs.truncate(keep);
        sum = probs.iter().map(|x| x.1).sum();
    }
    // SplitMix64 PRNG
    *rng_state = rng_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *rng_state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    let u = ((z >> 11) as f64 / ((1u64 << 53) as f64)) as f32 * sum;
    let mut acc = 0.0f32;
    for &(id, p) in &probs {
        acc += p;
        if acc >= u {
            return id as i32;
        }
    }
    probs.last().map(|x| x.0 as i32).unwrap_or(argmax as i32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sampler_greedy_and_min_p_deterministic() {
        let logits = vec![-2.0, 0.5, 4.0, 3.8, -1.0];
        let mut rng = 12345u64;
        assert_eq!(sample_logits_f32(&logits, 0.0, 1.0, 0.0, &mut rng), 2);
        let mut r1 = 42u64;
        let mut r2 = 42u64;
        let s1 = sample_logits_f32(&logits, 1.0, 1.0, 0.005, &mut r1);
        let s2 = sample_logits_f32(&logits, 1.0, 1.0, 0.005, &mut r2);
        assert_eq!(s1, s2);
        assert!(s1 == 2 || s1 == 3);
    }

    #[test]
    fn thinking_budget_resolution_matches_contract() {
        assert_eq!(resolve_thinking_budget(192, Some(64), None), Some(64));
        assert_eq!(resolve_thinking_budget(192, None, Some(80)), Some(111));
        assert_eq!(resolve_thinking_budget(192, Some(150), Some(80)), Some(111));
        assert_eq!(resolve_thinking_budget(192, Some(48), Some(80)), Some(48));
    }
}
