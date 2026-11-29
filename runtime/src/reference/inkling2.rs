//! Exact CPU reference for `thinkingmachines/Inkling-2-Mini` (`inkling2_loop` 48-visit looped MoE)
//! and its bundled `dspark` block-8 speculative drafter, matching `tools/reference_inkling2.py` and
//! upstream `mlx_vlm`.

use super::npz::Npz;
use super::{ReferenceError, decode_e2m1, decode_fp8_e4m3};
use serde_json::Value;

// ---------------------------------------------------------------------------
// Low-level numeric primitives
// ---------------------------------------------------------------------------

#[inline]
pub fn bf16_round(value: f32) -> f32 {
    let bits = value.to_bits();
    let abs_bits = bits & 0x7fff_ffff;
    if abs_bits > 0x7f80_0000 {
        return f32::from_bits(0x7fc0_0000);
    }
    if abs_bits == 0x7f80_0000 {
        return f32::from_bits(bits & 0xffff_0000);
    }
    let rounding = 0x7fff_u32 + ((bits >> 16) & 1);
    f32::from_bits(bits.wrapping_add(rounding) & 0xffff_0000)
}

#[inline]
pub fn decode_ue8m0(byte: u8) -> f32 {
    if byte == 255 {
        f32::NAN
    } else {
        2.0_f32.powi(i32::from(byte) - 127)
    }
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline]
fn silu_f32(x: f32) -> f32 {
    x * sigmoid_f32(x)
}

#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut sum = 0.0_f64;
    for (&x, &y) in a.iter().zip(b) {
        sum += f64::from(x) * f64::from(y);
    }
    sum as f32
}

fn linear_bf16_rows(
    x: &[f32],
    rows: usize,
    in_dim: usize,
    weight: &[f32],
    out_dim: usize,
    bias: Option<&[f32]>,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; rows * out_dim];
    for r in 0..rows {
        let xr = &x[r * in_dim..(r + 1) * in_dim];
        let or = &mut out[r * out_dim..(r + 1) * out_dim];
        for o in 0..out_dim {
            let wr = &weight[o * in_dim..(o + 1) * in_dim];
            let mut acc = dot_f32(xr, wr);
            if let Some(b) = bias {
                acc += b[o];
            }
            or[o] = bf16_round(acc);
        }
    }
    out
}

fn rms_norm_no_gamma_slice(x: &[f32], eps: f32, out: &mut [f32]) {
    let mean_sq =
        (x.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / x.len() as f64) as f32;
    let inv_rms = 1.0_f32 / (mean_sq + eps).sqrt();
    for (dst, &src) in out.iter_mut().zip(x) {
        *dst = src * inv_rms;
    }
}

fn rms_norm_slice(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    let mean_sq =
        (x.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / x.len() as f64) as f32;
    let inv_rms = 1.0_f32 / (mean_sq + eps).sqrt();
    for ((dst, &src), &w) in out.iter_mut().zip(x).zip(weight) {
        *dst = src * inv_rms * w;
    }
}

fn l2_clip_vec(x: &[f32], threshold: f32, scale: Option<&[f32]>, out: &mut [f32]) {
    let mut sq = 0.0_f64;
    for i in 0..x.len() {
        let v = match scale {
            Some(s) => x[i] * s[i],
            None => x[i],
        };
        out[i] = v;
        sq += f64::from(v) * f64::from(v);
    }
    let norm = (sq as f32).sqrt();
    let factor = (threshold / (norm + 1e-6_f32)).min(1.0_f32);
    for v in out.iter_mut() {
        *v = bf16_round(*v * factor);
    }
}

fn softcapped_swiglu_vec(up: &[f32], gate: &[f32], gate_cap: f32, up_cap: f32) -> Vec<f32> {
    let mut out = vec![0.0_f32; gate.len()];
    for i in 0..gate.len() {
        let g = gate[i];
        let u = up[i];
        let v = (g / gate_cap).tanh() * gate_cap * sigmoid_f32(g) * (u / up_cap).tanh() * up_cap;
        out[i] = bf16_round(v);
    }
    out
}

pub fn dequantize_nvfp4(
    packed: &[u8],
    scales_fp8: &[u8],
    weight_scale_2: f32,
    rows: usize,
    cols: usize,
) -> Result<Vec<f32>, ReferenceError> {
    const GROUP: usize = 16;
    if !cols.is_multiple_of(GROUP)
        || packed.len() != rows * (cols / 2)
        || scales_fp8.len() != rows * (cols / GROUP)
    {
        return Err(ReferenceError(
            "NVFP4 dimensions or buffer sizes are invalid".to_owned(),
        ));
    }
    let packed_cols = cols / 2;
    let groups = cols / GROUP;
    let mut out = vec![0.0_f32; rows * cols];
    for r in 0..rows {
        let p_row = &packed[r * packed_cols..(r + 1) * packed_cols];
        let s_row = &scales_fp8[r * groups..(r + 1) * groups];
        let o_row = &mut out[r * cols..(r + 1) * cols];
        for g in 0..groups {
            let scale = decode_fp8_e4m3(s_row[g]) * weight_scale_2;
            let byte_base = g * (GROUP / 2);
            let col_base = g * GROUP;
            for b in 0..(GROUP / 2) {
                let byte = p_row[byte_base + b];
                o_row[col_base + 2 * b] = decode_e2m1(byte & 0x0f) * scale;
                o_row[col_base + 2 * b + 1] = decode_e2m1(byte >> 4) * scale;
            }
        }
    }
    Ok(out)
}

pub fn dequantize_mxfp8(
    weights_fp8: &[u8],
    scales_ue8m0: &[u8],
    rows: usize,
    cols: usize,
) -> Result<Vec<f32>, ReferenceError> {
    const GROUP: usize = 32;
    if !cols.is_multiple_of(GROUP)
        || weights_fp8.len() != rows * cols
        || scales_ue8m0.len() != rows * (cols / GROUP)
    {
        return Err(ReferenceError(
            "MXFP8 dimensions or buffer sizes are invalid".to_owned(),
        ));
    }
    let groups = cols / GROUP;
    let mut out = vec![0.0_f32; rows * cols];
    for r in 0..rows {
        let w_row = &weights_fp8[r * cols..(r + 1) * cols];
        let s_row = &scales_ue8m0[r * groups..(r + 1) * groups];
        let o_row = &mut out[r * cols..(r + 1) * cols];
        for g in 0..groups {
            let scale = decode_ue8m0(s_row[g]);
            let base = g * GROUP;
            for c in 0..GROUP {
                o_row[base + c] = decode_fp8_e4m3(w_row[base + c]) * scale;
            }
        }
    }
    Ok(out)
}

fn apply_rope_neox(
    x: &[f32],
    seq_len: usize,
    heads: usize,
    head_dim: usize,
    offset: usize,
    rope_theta: f32,
) -> Vec<f32> {
    let half = head_dim / 2;
    let inv_freq: Vec<f32> = (0..half)
        .map(|j| 1.0_f32 / rope_theta.powf((2 * j) as f32 / head_dim as f32))
        .collect();
    let mut out = vec![0.0_f32; x.len()];
    for t in 0..seq_len {
        let pos = (offset + t) as f32;
        for h in 0..heads {
            let base = (t * heads + h) * head_dim;
            for j in 0..half {
                let angle = pos * inv_freq[j];
                let (sin, cos) = angle.sin_cos();
                let x0 = x[base + j];
                let x1 = x[base + j + half];
                out[base + j] = bf16_round(x0 * cos - x1 * sin);
                out[base + j + half] = bf16_round(x0 * sin + x1 * cos);
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Configuration types
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
pub struct LoopConfig {
    pub core_start: usize,
    pub core_end: usize,
    pub num_passes: usize,
    pub gate_rank: usize,
    pub is_varloop: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Inkling2Config {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub vocab_size: usize,
    pub unpadded_vocab_size: usize,
    pub rms_norm_eps: f32,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub swa_num_attention_heads: usize,
    pub swa_num_key_value_heads: usize,
    pub swa_head_dim: usize,
    pub sliding_window_size: usize,
    pub local_layer_ids: Option<Vec<usize>>,
    pub layer_types: Option<Vec<String>>,
    pub d_rel: usize,
    pub rel_extent: usize,
    pub log_scaling_n_floor: Option<usize>,
    pub log_scaling_alpha: f32,
    pub sconv_kernel_size: usize,
    pub intermediate_size: usize,
    pub n_routed_experts: usize,
    pub num_experts_per_tok: usize,
    pub route_scale: f32,
    pub qk_l2_clip_threshold: f32,
    pub rel_l2_clip_threshold: f32,
    pub n_layers_per_attn_res_block: usize,
    pub attn_res_normalize_values: bool,
    pub use_value_norm_no_gamma: bool,
    pub mlp_gate_softcap: f32,
    pub mlp_up_softcap: f32,
    pub final_logit_softcapping: f32,
    pub loop_config: Option<LoopConfig>,
}

impl Inkling2Config {
    pub fn layer_schedule(&self) -> Vec<usize> {
        let Some(lc) = &self.loop_config else {
            return (0..self.num_hidden_layers).collect();
        };
        let mut sched = Vec::with_capacity(
            lc.core_start
                + (lc.core_end - lc.core_start) * lc.num_passes
                + (self.num_hidden_layers - lc.core_end),
        );
        sched.extend(0..lc.core_start);
        for _ in 0..lc.num_passes {
            sched.extend(lc.core_start..lc.core_end);
        }
        sched.extend(lc.core_end..self.num_hidden_layers);
        sched
    }

    pub fn layer_is_sliding(&self, index: usize) -> bool {
        if let Some(types) = &self.layer_types {
            return types[index] == "hybrid_sliding";
        }
        if let Some(locals) = &self.local_layer_ids {
            return locals.contains(&index);
        }
        !(index + 1).is_multiple_of(6)
    }

    pub fn layer_in_loop(&self, index: usize) -> bool {
        self.loop_config
            .as_ref()
            .is_some_and(|lc| index >= lc.core_start && index < lc.core_end)
    }

    pub fn attn_dims(&self, layer_idx: usize) -> (usize, usize, usize, usize, usize) {
        let is_sliding = self.layer_is_sliding(layer_idx);
        let n_heads = if is_sliding {
            self.swa_num_attention_heads
        } else {
            self.num_attention_heads
        };
        let n_kv = if is_sliding {
            self.swa_num_key_value_heads
        } else {
            self.num_key_value_heads
        };
        let head_dim = if is_sliding {
            self.swa_head_dim
        } else {
            self.head_dim
        };
        let sliding = if is_sliding {
            self.sliding_window_size
        } else {
            0
        };
        let rel_extent = if sliding > 0 {
            sliding
        } else {
            self.rel_extent
        };
        (n_heads, n_kv, head_dim, sliding, rel_extent)
    }

    pub fn from_json(text: &str) -> Result<Self, ReferenceError> {
        let root: Value = serde_json::from_str(text)
            .map_err(|e| ReferenceError(format!("invalid Inkling2 config JSON: {e}")))?;
        let v = root.get("text_config").unwrap_or(&root);
        let loop_config = match v.get("loop_config") {
            Some(Value::Object(obj)) => Some(LoopConfig {
                core_start: json_usize(obj.get("core_start"), "core_start")?,
                core_end: json_usize(obj.get("core_end"), "core_end")?,
                num_passes: json_usize(obj.get("num_passes"), "num_passes")?,
                gate_rank: json_usize(obj.get("gate_rank"), "gate_rank")?,
                is_varloop: obj
                    .get("is_varloop")
                    .and_then(Value::as_bool)
                    .unwrap_or(false),
            }),
            _ => None,
        };
        let vocab_size = json_usize(v.get("vocab_size"), "vocab_size")?;
        let unpadded_vocab_size = v
            .get("unpadded_vocab_size")
            .and_then(Value::as_u64)
            .map(|x| x as usize)
            .unwrap_or(vocab_size);
        let num_attention_heads = json_usize(v.get("num_attention_heads"), "num_attention_heads")?;
        let num_key_value_heads = json_usize(v.get("num_key_value_heads"), "num_key_value_heads")?;
        let head_dim = json_usize(v.get("head_dim"), "head_dim")?;
        let cfg = Self {
            hidden_size: json_usize(v.get("hidden_size"), "hidden_size")?,
            num_hidden_layers: json_usize(v.get("num_hidden_layers"), "num_hidden_layers")?,
            vocab_size,
            unpadded_vocab_size,
            rms_norm_eps: json_f32_opt(v.get("rms_norm_eps"), 1e-6),
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            swa_num_attention_heads: v
                .get("swa_num_attention_heads")
                .and_then(Value::as_u64)
                .map(|x| x as usize)
                .unwrap_or(num_attention_heads),
            swa_num_key_value_heads: v
                .get("swa_num_key_value_heads")
                .and_then(Value::as_u64)
                .map(|x| x as usize)
                .unwrap_or(num_key_value_heads),
            swa_head_dim: v
                .get("swa_head_dim")
                .and_then(Value::as_u64)
                .map(|x| x as usize)
                .unwrap_or(head_dim),
            sliding_window_size: json_usize(v.get("sliding_window_size"), "sliding_window_size")?,
            local_layer_ids: match v.get("local_layer_ids") {
                Some(Value::Array(arr)) => Some(
                    arr.iter()
                        .map(|x| {
                            x.as_u64()
                                .map(|n| n as usize)
                                .ok_or_else(|| ReferenceError("invalid local_layer_ids".to_owned()))
                        })
                        .collect::<Result<Vec<_>, _>>()?,
                ),
                _ => None,
            },
            layer_types: match v.get("layer_types") {
                Some(Value::Array(arr)) => Some(
                    arr.iter()
                        .map(|x| {
                            x.as_str()
                                .map(str::to_owned)
                                .ok_or_else(|| ReferenceError("invalid layer_types".to_owned()))
                        })
                        .collect::<Result<Vec<_>, _>>()?,
                ),
                _ => None,
            },
            d_rel: json_usize(v.get("d_rel"), "d_rel")?,
            rel_extent: json_usize(v.get("rel_extent"), "rel_extent")?,
            log_scaling_n_floor: v
                .get("log_scaling_n_floor")
                .and_then(Value::as_u64)
                .map(|x| x as usize),
            log_scaling_alpha: json_f32_opt(v.get("log_scaling_alpha"), 0.1),
            sconv_kernel_size: json_usize(v.get("sconv_kernel_size"), "sconv_kernel_size")?,
            intermediate_size: json_usize(v.get("intermediate_size"), "intermediate_size")?,
            n_routed_experts: json_usize(v.get("n_routed_experts"), "n_routed_experts")?,
            num_experts_per_tok: json_usize(v.get("num_experts_per_tok"), "num_experts_per_tok")?,
            route_scale: json_f32_opt(v.get("route_scale"), 8.0),
            qk_l2_clip_threshold: json_f32_opt(v.get("qk_l2_clip_threshold"), 22.627_417),
            rel_l2_clip_threshold: json_f32_opt(v.get("rel_l2_clip_threshold"), 8.0),
            n_layers_per_attn_res_block: json_usize(
                v.get("n_layers_per_attn_res_block"),
                "n_layers_per_attn_res_block",
            )?,
            attn_res_normalize_values: v
                .get("attn_res_normalize_values")
                .and_then(Value::as_bool)
                .unwrap_or(true),
            use_value_norm_no_gamma: v
                .get("use_value_norm_no_gamma")
                .and_then(Value::as_bool)
                .unwrap_or(true),
            mlp_gate_softcap: json_f32_opt(v.get("mlp_gate_softcap"), 4.0),
            mlp_up_softcap: json_f32_opt(v.get("mlp_up_softcap"), 25.0),
            final_logit_softcapping: json_f32_opt(v.get("final_logit_softcapping"), 30.0),
            loop_config,
        };
        if cfg.unpadded_vocab_size > cfg.vocab_size {
            return Err(ReferenceError(
                "unpadded_vocab_size cannot exceed vocab_size".to_owned(),
            ));
        }
        if cfg.sconv_kernel_size == 0 {
            return Err(ReferenceError(
                "sconv_kernel_size must be at least 1".to_owned(),
            ));
        }
        if let Some(lc) = &cfg.loop_config {
            let blk = cfg.n_layers_per_attn_res_block;
            if lc.core_start == 0
                || lc.core_start >= lc.core_end
                || lc.core_end > cfg.num_hidden_layers
                || !lc.core_start.is_multiple_of(blk)
                || !lc.core_end.is_multiple_of(blk)
                || lc.num_passes == 0
                || lc.gate_rank == 0
                || lc.is_varloop
            {
                return Err(ReferenceError(
                    "invalid or unsupported Inkling 2 loop configuration".to_owned(),
                ));
            }
        }
        Ok(cfg)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct DSparkConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub markov_rank: usize,
    pub sliding_window_size: usize,
    pub rope_theta: f32,
    pub rms_norm_eps: f32,
    pub target_layer_ids: Vec<usize>,
    pub local_layer_ids: Vec<usize>,
    pub block_size: usize,
    pub vocab_size: usize,
    pub unpadded_vocab_size: usize,
    pub final_logit_softcapping: f32,
}

impl DSparkConfig {
    pub fn layer_is_local(&self, index: usize) -> bool {
        self.local_layer_ids.contains(&index)
    }

    pub fn from_json(text: &str) -> Result<Self, ReferenceError> {
        let root: Value = serde_json::from_str(text)
            .map_err(|e| ReferenceError(format!("invalid DSpark config JSON: {e}")))?;
        let v = root.get("mtp_config").unwrap_or(&root);
        let text_cfg = root.get("text_config");
        let vocab_val = v
            .get("vocab_size")
            .filter(|val| !val.is_null())
            .or_else(|| text_cfg.and_then(|t| t.get("vocab_size")));
        let vocab_size = json_usize(vocab_val, "vocab_size")?;
        let unpadded_vocab_size = v
            .get("unpadded_vocab_size")
            .filter(|val| !val.is_null())
            .or_else(|| text_cfg.and_then(|t| t.get("unpadded_vocab_size")))
            .and_then(Value::as_u64)
            .map(|x| x as usize)
            .unwrap_or(vocab_size);
        let final_logit_softcapping = json_f32_opt(
            v.get("final_logit_softcapping")
                .filter(|val| !val.is_null())
                .or_else(|| text_cfg.and_then(|t| t.get("final_logit_softcapping"))),
            30.0,
        );
        let cfg = Self {
            hidden_size: json_usize(v.get("hidden_size"), "hidden_size")?,
            intermediate_size: json_usize(v.get("intermediate_size"), "intermediate_size")?,
            num_hidden_layers: json_usize(v.get("num_hidden_layers"), "num_hidden_layers")?,
            num_attention_heads: json_usize(v.get("num_attention_heads"), "num_attention_heads")?,
            num_key_value_heads: json_usize(v.get("num_key_value_heads"), "num_key_value_heads")?,
            head_dim: json_usize(v.get("head_dim"), "head_dim")?,
            markov_rank: json_usize(v.get("markov_rank"), "markov_rank")?,
            sliding_window_size: json_usize(v.get("sliding_window_size"), "sliding_window_size")?,
            rope_theta: json_f32_opt(v.get("rope_theta"), 1_000_000.0),
            rms_norm_eps: json_f32_opt(v.get("rms_norm_eps"), 1e-6),
            target_layer_ids: json_usize_vec(v.get("target_layer_ids"), "target_layer_ids")?,
            local_layer_ids: json_usize_vec(v.get("local_layer_ids"), "local_layer_ids")?,
            block_size: json_usize(v.get("block_size"), "block_size")?,
            vocab_size,
            unpadded_vocab_size,
            final_logit_softcapping,
        };
        if cfg.unpadded_vocab_size > cfg.vocab_size {
            return Err(ReferenceError(
                "DSpark unpadded_vocab_size cannot exceed vocab_size".to_owned(),
            ));
        }
        if cfg.num_hidden_layers == 0 || cfg.block_size < 2 || cfg.markov_rank == 0 {
            return Err(ReferenceError(
                "invalid DSpark num_hidden_layers, block_size, or markov_rank".to_owned(),
            ));
        }
        Ok(cfg)
    }
}

fn json_usize(value: Option<&Value>, name: &str) -> Result<usize, ReferenceError> {
    value
        .and_then(Value::as_u64)
        .map(|n| n as usize)
        .ok_or_else(|| ReferenceError(format!("missing or invalid integer field {name}")))
}

fn json_usize_vec(value: Option<&Value>, name: &str) -> Result<Vec<usize>, ReferenceError> {
    let arr = value
        .and_then(Value::as_array)
        .ok_or_else(|| ReferenceError(format!("missing or invalid array field {name}")))?;
    arr.iter()
        .map(|x| {
            x.as_u64()
                .map(|n| n as usize)
                .ok_or_else(|| ReferenceError(format!("invalid entry in {name}")))
        })
        .collect()
}

fn json_f32_opt(value: Option<&Value>, default: f32) -> f32 {
    value
        .and_then(Value::as_f64)
        .map(|x| x as f32)
        .unwrap_or(default)
}

// ---------------------------------------------------------------------------
// Weight containers
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct MessageGateWeights {
    pub down_proj: Vec<f32>,   // [rank, 2*H]
    pub forget_proj: Vec<f32>, // [H, rank]
    pub gain_proj: Vec<f32>,   // [H, rank]
}

#[derive(Clone, Debug)]
pub enum ExpertWeights {
    Bf16 {
        w13: Vec<f32>, // [E, 2*I, H] interleaved
        w2: Vec<f32>,  // [E, H, I]
    },
    Nvfp4 {
        w13: Vec<u8>,          // [E, 2*I, H/2]
        w13_scale: Vec<u8>,    // [E, 2*I, H/16] F8_E4M3
        w13_scale_2: Vec<f32>, // [E]
        w2: Vec<u8>,           // [E, H, I/2]
        w2_scale: Vec<u8>,     // [E, H, I/16] F8_E4M3
        w2_scale_2: Vec<f32>,  // [E]
    },
    Mxfp8 {
        w13: Vec<u8>,       // [E, 2*I, H] F8_E4M3
        w13_scale: Vec<u8>, // [E, 2*I, H/32] UE8M0
        w2: Vec<u8>,        // [E, H, I] F8_E4M3
        w2_scale: Vec<u8>,  // [E, H, I/32] UE8M0
    },
}

impl ExpertWeights {
    /// Dequantize a single expert into `(gate [I, H], up [I, H], down [H, I])`.
    fn dequantize_expert(
        &self,
        expert_id: usize,
        hidden: usize,
        inter: usize,
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>), ReferenceError> {
        let (w13, w2) = match self {
            ExpertWeights::Bf16 { w13, w2 } => {
                let s13 = 2 * inter * hidden;
                let s2 = hidden * inter;
                (
                    w13[expert_id * s13..(expert_id + 1) * s13].to_vec(),
                    w2[expert_id * s2..(expert_id + 1) * s2].to_vec(),
                )
            }
            ExpertWeights::Nvfp4 {
                w13,
                w13_scale,
                w13_scale_2,
                w2,
                w2_scale,
                w2_scale_2,
            } => {
                let p13 = 2 * inter * (hidden / 2);
                let sc13 = 2 * inter * (hidden / 16);
                let p2 = hidden * (inter / 2);
                let sc2 = hidden * (inter / 16);
                let d13 = dequantize_nvfp4(
                    &w13[expert_id * p13..(expert_id + 1) * p13],
                    &w13_scale[expert_id * sc13..(expert_id + 1) * sc13],
                    w13_scale_2[expert_id],
                    2 * inter,
                    hidden,
                )?;
                let d2 = dequantize_nvfp4(
                    &w2[expert_id * p2..(expert_id + 1) * p2],
                    &w2_scale[expert_id * sc2..(expert_id + 1) * sc2],
                    w2_scale_2[expert_id],
                    hidden,
                    inter,
                )?;
                (d13, d2)
            }
            ExpertWeights::Mxfp8 {
                w13,
                w13_scale,
                w2,
                w2_scale,
            } => {
                let p13 = 2 * inter * hidden;
                let sc13 = 2 * inter * (hidden / 32);
                let p2 = hidden * inter;
                let sc2 = hidden * (inter / 32);
                let d13 = dequantize_mxfp8(
                    &w13[expert_id * p13..(expert_id + 1) * p13],
                    &w13_scale[expert_id * sc13..(expert_id + 1) * sc13],
                    2 * inter,
                    hidden,
                )?;
                let d2 = dequantize_mxfp8(
                    &w2[expert_id * p2..(expert_id + 1) * p2],
                    &w2_scale[expert_id * sc2..(expert_id + 1) * sc2],
                    hidden,
                    inter,
                )?;
                (d13, d2)
            }
        };
        // Interleaved w13: row 2*i = gate[i], row 2*i + 1 = up[i].
        let mut gate = Vec::with_capacity(inter * hidden);
        let mut up = Vec::with_capacity(inter * hidden);
        for i in 0..inter {
            let g_start = (2 * i) * hidden;
            let u_start = (2 * i + 1) * hidden;
            gate.extend_from_slice(&w13[g_start..g_start + hidden]);
            up.extend_from_slice(&w13[u_start..u_start + hidden]);
        }
        Ok((gate, up, w2))
    }
}

#[derive(Clone, Debug)]
pub struct DecoderLayerWeights {
    pub layer_idx: usize,
    pub is_sliding: bool,
    pub attention_input_query: Option<Vec<f32>>, // None on layer 0; [H] (SWA) or [3*H] (Global)
    pub mlp_input_query: Vec<f32>,               // [H]
    pub input_layernorm: Option<Vec<f32>>,
    pub q_input_layernorm: Option<Vec<f32>>,
    pub k_input_layernorm: Option<Vec<f32>>,
    pub v_input_layernorm: Option<Vec<f32>>,
    pub post_attention_layernorm: Vec<f32>,
    pub wq_du: Vec<f32>,
    pub wk_dv: Vec<f32>,
    pub wv_dv: Vec<f32>,
    pub wr_du: Vec<f32>,
    pub wo_ud: Vec<f32>,
    pub gate_attn: Vec<f32>,
    pub sink_proj: Vec<f32>,
    pub q_scale: Vec<f32>,
    pub rel_scale: Vec<f32>,
    pub rel_proj: Vec<f32>,
    pub k_sconv_weight: Option<Vec<f32>>,
    pub v_sconv_weight: Option<Vec<f32>>,
    pub k_sconv_static_w: Option<Vec<f32>>,
    pub k_sconv_weight_proj: Option<Vec<f32>>,
    pub v_sconv_static_w: Option<Vec<f32>>,
    pub v_sconv_weight_proj: Option<Vec<f32>>,
    pub attn_sconv_weight: Vec<f32>,
    pub mlp_sconv_weight: Vec<f32>,
    pub gate_weight: Vec<f32>,
    pub e_score_correction_bias: Vec<f32>,
    pub experts: ExpertWeights,
    pub q_message_gate: Option<MessageGateWeights>,
    pub k_message_gate: Option<MessageGateWeights>,
    pub v_message_gate: Option<MessageGateWeights>,
    pub mlp_message_gate: Option<MessageGateWeights>,
}

#[derive(Clone, Debug)]
pub struct Inkling2Reference {
    pub config: Inkling2Config,
    pub embed_tokens: Vec<f32>,
    pub embed_norm: Vec<f32>,
    pub layers: Vec<DecoderLayerWeights>,
    pub final_input_query: Vec<f32>,
    pub norm: Vec<f32>,
    pub unembed: Vec<f32>,
    pub message_queries: Option<Vec<f32>>, // [core_len * 4 * H]
}

// ---------------------------------------------------------------------------
// Caches and speculative rollback state
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
pub struct VisitCache {
    pub is_sliding: bool,
    pub sliding_window_size: usize,
    pub kernel_size: usize,
    pub kv_channels: usize,
    pub hidden_size: usize,
    pub k: Vec<f32>,                // [stored * kv_channels]
    pub v: Vec<f32>,                // [stored * kv_channels]
    pub stored: usize,              // number of cached KV rows currently stored
    pub offset: usize,              // total tokens seen so far
    pub conv_states: [Vec<f32>; 4], // [k, v, attn, mlp], each [(K-1) * C] FP32
}

impl VisitCache {
    fn new(
        is_sliding: bool,
        sliding_window_size: usize,
        kernel_size: usize,
        kv_channels: usize,
        hidden_size: usize,
    ) -> Self {
        let w = kernel_size - 1;
        Self {
            is_sliding,
            sliding_window_size,
            kernel_size,
            kv_channels,
            hidden_size,
            k: Vec::new(),
            v: Vec::new(),
            stored: 0,
            offset: 0,
            conv_states: [
                vec![0.0; w * kv_channels],
                vec![0.0; w * kv_channels],
                vec![0.0; w * hidden_size],
                vec![0.0; w * hidden_size],
            ],
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Inkling2Cache {
    pub visits: Vec<VisitCache>,
}

impl Inkling2Cache {
    pub fn empty(config: &Inkling2Config) -> Self {
        let visits = config
            .layer_schedule()
            .into_iter()
            .map(|layer_idx| {
                let is_sliding = config.layer_is_sliding(layer_idx);
                let (_, n_kv, head_dim, _, _) = config.attn_dims(layer_idx);
                VisitCache::new(
                    is_sliding,
                    if is_sliding {
                        config.sliding_window_size
                    } else {
                        0
                    },
                    config.sconv_kernel_size,
                    n_kv * head_dim,
                    config.hidden_size,
                )
            })
            .collect();
        Self { visits }
    }
}

#[derive(Clone, Debug)]
struct VisitTransaction {
    prev_offset: usize,
    prev_stored: usize,
    prev_k: Vec<f32>,
    prev_v: Vec<f32>,
    new_k: Vec<f32>,
    new_v: Vec<f32>,
    conv_windows: [Vec<f32>; 4],
}

#[derive(Clone, Debug)]
pub struct SpeculativeTransaction {
    pub num_tokens: usize,
    visits: Vec<VisitTransaction>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ForwardOutput {
    pub tokens: usize,
    pub logits: Vec<f32>,        // [T * unpadded_vocab_size] FP32
    pub pre_norm: Vec<f32>,      // [T * H] FP32
    pub normalized: Vec<f32>,    // [T * H] BF16-in-f32
    pub captures: Vec<Vec<f32>>, // one [T * H] per requested capture_layer_id
}

// ---------------------------------------------------------------------------
// Inkling-2 Forward Implementation
// ---------------------------------------------------------------------------

fn attention_residual(
    blocks: &[Vec<f32>],
    partial: &[f32],
    t_len: usize,
    hidden: usize,
    query: &[f32],
    num_queries: usize,
    normalize_values: bool,
    eps: f32,
) -> Vec<f32> {
    let n_states = blocks.len() + 1;
    let inv_sqrt_h = (hidden as f32).sqrt().recip();
    let mut out = vec![0.0_f32; t_len * num_queries * hidden];
    let mut keys = vec![0.0_f32; n_states * hidden];
    let mut raw_states = vec![0.0_f32; n_states * hidden];
    let mut scores = vec![0.0_f32; n_states];
    let mut weights = vec![0.0_f32; n_states];

    for t in 0..t_len {
        for (s, blk) in blocks.iter().enumerate() {
            let src = &blk[t * hidden..(t + 1) * hidden];
            raw_states[s * hidden..(s + 1) * hidden].copy_from_slice(src);
            rms_norm_no_gamma_slice(src, eps, &mut keys[s * hidden..(s + 1) * hidden]);
        }
        let p_src = &partial[t * hidden..(t + 1) * hidden];
        raw_states[(n_states - 1) * hidden..n_states * hidden].copy_from_slice(p_src);
        rms_norm_no_gamma_slice(
            p_src,
            eps,
            &mut keys[(n_states - 1) * hidden..n_states * hidden],
        );

        let vals = if normalize_values { &keys } else { &raw_states };
        for q_idx in 0..num_queries {
            let q = &query[q_idx * hidden..(q_idx + 1) * hidden];
            let mut max_s = f32::NEG_INFINITY;
            for s in 0..n_states {
                let sc = dot_f32(&keys[s * hidden..(s + 1) * hidden], q) * inv_sqrt_h;
                scores[s] = sc;
                if sc > max_s {
                    max_s = sc;
                }
            }
            let mut denom = 0.0_f32;
            for s in 0..n_states {
                let e = (scores[s] - max_s).exp();
                weights[s] = e;
                denom += e;
            }
            let dst = &mut out
                [(t * num_queries + q_idx) * hidden..(t * num_queries + q_idx + 1) * hidden];
            for d in 0..hidden {
                let mut acc = 0.0_f64;
                for s in 0..n_states {
                    let w = weights[s] / denom;
                    acc += f64::from(w) * f64::from(vals[s * hidden + d]);
                }
                dst[d] = acc as f32;
            }
        }
    }
    out
}

fn message_gate(
    hidden: &[f32],
    message: &[f32],
    t_len: usize,
    h_dim: usize,
    rank: usize,
    weights: &MessageGateWeights,
    eps: f32,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; t_len * h_dim];
    let mut cat = vec![0.0_f32; 2 * h_dim];
    let mut gate = vec![0.0_f32; rank];
    for t in 0..t_len {
        let h_row = &hidden[t * h_dim..(t + 1) * h_dim];
        let m_row = &message[t * h_dim..(t + 1) * h_dim];
        rms_norm_no_gamma_slice(h_row, eps, &mut cat[..h_dim]);
        rms_norm_no_gamma_slice(m_row, eps, &mut cat[h_dim..]);
        for v in &mut cat {
            *v = bf16_round(*v);
        }
        for r in 0..rank {
            gate[r] = bf16_round(dot_f32(
                &cat,
                &weights.down_proj[r * (2 * h_dim)..(r + 1) * (2 * h_dim)],
            ));
        }
        let dst = &mut out[t * h_dim..(t + 1) * h_dim];
        for d in 0..h_dim {
            let forget = dot_f32(&gate, &weights.forget_proj[d * rank..(d + 1) * rank]).tanh();
            let gain = dot_f32(&gate, &weights.gain_proj[d * rank..(d + 1) * rank]).tanh();
            dst[d] = (1.0_f32 - forget) * h_row[d] + gain * m_row[d];
        }
    }
    out
}

fn static_short_conv(
    x: &[f32],
    t_len: usize,
    channels: usize,
    weight: &[f32], // [C, K]
    kernel_size: usize,
    conv_idx: usize,
    visit_cache: Option<&mut VisitCache>,
    txn: Option<&mut VisitTransaction>,
) -> Vec<f32> {
    let w = kernel_size - 1;
    let mut context = Vec::with_capacity((w + t_len) * channels);
    if let Some(vc) = visit_cache.as_deref() {
        context.extend_from_slice(&vc.conv_states[conv_idx]);
    } else {
        context.resize(w * channels, 0.0_f32);
    }
    context.extend_from_slice(x);
    if let Some(vc) = visit_cache {
        if let Some(vt) = txn {
            vt.conv_windows[conv_idx] = context.clone();
        }
        if w > 0 {
            let start = t_len * channels;
            vc.conv_states[conv_idx].copy_from_slice(&context[start..start + w * channels]);
        }
    }
    let divisor = ((kernel_size + 1) as f32).sqrt();
    let mut out = vec![0.0_f32; t_len * channels];
    for t in 0..t_len {
        for c in 0..channels {
            let mut acc = 0.0_f32;
            for j in 0..kernel_size {
                acc += context[(t + j) * channels + c] * weight[c * kernel_size + j];
            }
            out[t * channels + c] = bf16_round((acc + x[t * channels + c]) / divisor);
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn dynamic_short_conv(
    x: &[f32],
    dynamic_input: &[f32],
    t_len: usize,
    hidden_size: usize,
    num_kv: usize,
    head_dim: usize,
    static_w: &[f32],    // [K, C]
    weight_proj: &[f32], // [num_kv * K, H]
    kernel_size: usize,
    conv_idx: usize,
    visit_cache: Option<&mut VisitCache>,
    txn: Option<&mut VisitTransaction>,
) -> Vec<f32> {
    let channels = num_kv * head_dim;
    let w = kernel_size - 1;
    let mut context = Vec::with_capacity((w + t_len) * channels);
    if let Some(vc) = visit_cache.as_deref() {
        context.extend_from_slice(&vc.conv_states[conv_idx]);
    } else {
        context.resize(w * channels, 0.0_f32);
    }
    context.extend_from_slice(x);
    if let Some(vc) = visit_cache {
        if let Some(vt) = txn {
            vt.conv_windows[conv_idx] = context.clone();
        }
        if w > 0 {
            let start = t_len * channels;
            vc.conv_states[conv_idx].copy_from_slice(&context[start..start + w * channels]);
        }
    }
    let dyn_weights = linear_bf16_rows(
        dynamic_input,
        t_len,
        hidden_size,
        weight_proj,
        num_kv * kernel_size,
        None,
    );
    let divisor = ((2 * kernel_size + 1) as f32).sqrt();
    let mut out = vec![0.0_f32; t_len * channels];
    for t in 0..t_len {
        for h in 0..num_kv {
            let dyn_base = (t * num_kv + h) * kernel_size;
            for d in 0..head_dim {
                let c = h * head_dim + d;
                let mut acc = 0.0_f32;
                // lag=0 -> t (context[t + K - 1]), lag=K-1 -> t - (K-1) (context[t])
                for lag in 0..kernel_size {
                    let row = t + (kernel_size - 1 - lag);
                    let w_val = static_w[lag * channels + c] + dyn_weights[dyn_base + lag];
                    acc += context[row * channels + c] * w_val;
                }
                out[t * channels + c] = bf16_round((acc + x[t * channels + c]) / divisor);
            }
        }
    }
    out
}

impl Inkling2Reference {
    pub fn embed(&self, token_ids: &[i32]) -> Result<Vec<f32>, ReferenceError> {
        let h = self.config.hidden_size;
        let mut out = vec![0.0_f32; token_ids.len() * h];
        for (i, &id) in token_ids.iter().enumerate() {
            let idx = usize::try_from(id)
                .map_err(|_| ReferenceError(format!("negative token id {id}")))?;
            if idx >= self.config.vocab_size {
                return Err(ReferenceError(format!(
                    "token id {idx} out of bounds for vocab {}",
                    self.config.vocab_size
                )));
            }
            let src = &self.embed_tokens[idx * h..(idx + 1) * h];
            let dst = &mut out[i * h..(i + 1) * h];
            rms_norm_slice(src, &self.embed_norm, self.config.rms_norm_eps, dst);
            for v in dst.iter_mut() {
                *v = bf16_round(*v);
            }
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn attention(
        &self,
        layer: &DecoderLayerWeights,
        x_q: &[f32],
        x_k: &[f32],
        x_v: &[f32],
        t_len: usize,
        mut visit_cache: Option<&mut VisitCache>,
        mut txn: Option<&mut VisitTransaction>,
    ) -> Vec<f32> {
        let cfg = &self.config;
        let h_dim = cfg.hidden_size;
        let (n_heads, n_kv, head_dim, sliding, rel_extent) = cfg.attn_dims(layer.layer_idx);
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv * head_dim;

        let k_raw = linear_bf16_rows(x_k, t_len, h_dim, &layer.wk_dv, kv_dim, None);
        let v_raw = linear_bf16_rows(x_v, t_len, h_dim, &layer.wv_dv, kv_dim, None);

        let (k_conv, v_conv) = if layer.is_sliding {
            let kc = static_short_conv(
                &k_raw,
                t_len,
                kv_dim,
                layer.k_sconv_weight.as_ref().unwrap(),
                cfg.sconv_kernel_size,
                0,
                visit_cache.as_deref_mut(),
                txn.as_deref_mut(),
            );
            let vc = static_short_conv(
                &v_raw,
                t_len,
                kv_dim,
                layer.v_sconv_weight.as_ref().unwrap(),
                cfg.sconv_kernel_size,
                1,
                visit_cache.as_deref_mut(),
                txn.as_deref_mut(),
            );
            (kc, vc)
        } else {
            let kc = dynamic_short_conv(
                &k_raw,
                x_k,
                t_len,
                h_dim,
                n_kv,
                head_dim,
                layer.k_sconv_static_w.as_ref().unwrap(),
                layer.k_sconv_weight_proj.as_ref().unwrap(),
                cfg.sconv_kernel_size,
                0,
                visit_cache.as_deref_mut(),
                txn.as_deref_mut(),
            );
            let vc = dynamic_short_conv(
                &v_raw,
                x_v,
                t_len,
                h_dim,
                n_kv,
                head_dim,
                layer.v_sconv_static_w.as_ref().unwrap(),
                layer.v_sconv_weight_proj.as_ref().unwrap(),
                cfg.sconv_kernel_size,
                1,
                visit_cache.as_deref_mut(),
                txn.as_deref_mut(),
            );
            (kc, vc)
        };

        let q_proj = linear_bf16_rows(x_q, t_len, h_dim, &layer.wq_du, q_dim, None);
        let mut q = vec![0.0_f32; t_len * q_dim];
        for t in 0..t_len {
            for head in 0..n_heads {
                let off = (t * n_heads + head) * head_dim;
                let s_off = head * head_dim;
                l2_clip_vec(
                    &q_proj[off..off + head_dim],
                    cfg.qk_l2_clip_threshold,
                    Some(&layer.q_scale[s_off..s_off + head_dim]),
                    &mut q[off..off + head_dim],
                );
            }
        }

        let mut k = vec![0.0_f32; t_len * kv_dim];
        for t in 0..t_len {
            for head in 0..n_kv {
                let off = (t * n_kv + head) * head_dim;
                l2_clip_vec(
                    &k_conv[off..off + head_dim],
                    cfg.qk_l2_clip_threshold,
                    None,
                    &mut k[off..off + head_dim],
                );
            }
        }

        let mut v = v_conv;
        if cfg.use_value_norm_no_gamma {
            let mut tmp = vec![0.0_f32; head_dim];
            for t in 0..t_len {
                for head in 0..n_kv {
                    let off = (t * n_kv + head) * head_dim;
                    rms_norm_no_gamma_slice(&v[off..off + head_dim], cfg.rms_norm_eps, &mut tmp);
                    for d in 0..head_dim {
                        v[off + d] = bf16_round(tmp[d]);
                    }
                }
            }
        }

        let r_dim = n_heads * cfg.d_rel;
        let r_proj = linear_bf16_rows(x_q, t_len, h_dim, &layer.wr_du, r_dim, None);
        let mut r = vec![0.0_f32; t_len * r_dim];
        for t in 0..t_len {
            for head in 0..n_heads {
                let off = (t * n_heads + head) * cfg.d_rel;
                let s_off = head * cfg.d_rel;
                l2_clip_vec(
                    &r_proj[off..off + cfg.d_rel],
                    cfg.rel_l2_clip_threshold,
                    Some(&layer.rel_scale[s_off..s_off + cfg.d_rel]),
                    &mut r[off..off + cfg.d_rel],
                );
            }
        }

        let prev_offset = visit_cache.as_deref().map_or(0, |vc| vc.offset);
        if !layer.is_sliding
            && let Some(floor) = cfg.log_scaling_n_floor
        {
            for t in 0..t_len {
                let pos = (prev_offset + t + 1) as f32;
                let tau = 1.0_f32 + cfg.log_scaling_alpha * (pos / floor as f32).max(1.0_f32).ln();
                for val in &mut q[t * q_dim..(t + 1) * q_dim] {
                    *val = bf16_round(*val * tau);
                }
                for val in &mut r[t * r_dim..(t + 1) * r_dim] {
                    *val = bf16_round(*val * tau);
                }
            }
        }

        let (k_eff, v_eff, s_len) = if let Some(vc) = visit_cache {
            if let Some(vt) = txn {
                vt.new_k = k.clone();
                vt.new_v = v.clone();
            }
            let mut k_all = Vec::with_capacity((vc.stored + t_len) * kv_dim);
            let mut v_all = Vec::with_capacity((vc.stored + t_len) * kv_dim);
            k_all.extend_from_slice(&vc.k);
            k_all.extend_from_slice(&k);
            v_all.extend_from_slice(&vc.v);
            v_all.extend_from_slice(&v);
            let total_eff = vc.stored + t_len;
            vc.offset += t_len;
            if layer.is_sliding {
                let keep = total_eff.min(sliding);
                let drop = total_eff - keep;
                vc.k = k_all[drop * kv_dim..].to_vec();
                vc.v = v_all[drop * kv_dim..].to_vec();
                vc.stored = keep;
            } else {
                vc.k = k_all.clone();
                vc.v = v_all.clone();
                vc.stored = total_eff;
            }
            (k_all, v_all, total_eff)
        } else {
            (k, v, t_len)
        };

        // Precompute relative logits: [T, n_heads, rel_extent] BF16
        let mut rel_logits = vec![0.0_f32; t_len * n_heads * rel_extent];
        for t in 0..t_len {
            for head in 0..n_heads {
                let r_vec =
                    &r[(t * n_heads + head) * cfg.d_rel..(t * n_heads + head + 1) * cfg.d_rel];
                let dst = &mut rel_logits
                    [(t * n_heads + head) * rel_extent..(t * n_heads + head + 1) * rel_extent];
                for dist in 0..rel_extent {
                    let mut acc = 0.0_f64;
                    for d in 0..cfg.d_rel {
                        acc +=
                            f64::from(r_vec[d]) * f64::from(layer.rel_proj[d * rel_extent + dist]);
                    }
                    dst[dist] = bf16_round(acc as f32);
                }
            }
        }

        let sinks = linear_bf16_rows(x_q, t_len, h_dim, &layer.sink_proj, n_heads, None);
        let q_offset = s_len - t_len;
        let group = n_heads / n_kv;
        let scale = (head_dim as f32).sqrt().recip();
        let mut attn_out = vec![0.0_f32; t_len * q_dim];
        let mut scores = vec![0.0_f32; s_len];
        let mut probs = vec![0.0_f32; s_len];

        for t in 0..t_len {
            let qp = (q_offset + t) as isize;
            for head in 0..n_heads {
                let kv_h = head / group;
                let q_vec =
                    &q[(t * n_heads + head) * head_dim..(t * n_heads + head + 1) * head_dim];
                let rl_vec = &rel_logits
                    [(t * n_heads + head) * rel_extent..(t * n_heads + head + 1) * rel_extent];
                let sink = sinks[t * n_heads + head];
                let mut max_s = sink;
                for j in 0..s_len {
                    let dist = qp - j as isize;
                    if dist < 0 || (sliding > 0 && dist >= sliding as isize) {
                        scores[j] = f32::NEG_INFINITY;
                    } else {
                        let k_vec =
                            &k_eff[(j * n_kv + kv_h) * head_dim..(j * n_kv + kv_h + 1) * head_dim];
                        let bias = if (dist as usize) < rel_extent {
                            rl_vec[dist as usize]
                        } else {
                            0.0_f32
                        };
                        let sc = dot_f32(q_vec, k_vec) * scale + bias;
                        scores[j] = sc;
                        if sc > max_s {
                            max_s = sc;
                        }
                    }
                }
                let mut denom = (sink - max_s).exp();
                for j in 0..s_len {
                    let e = if scores[j].is_finite() {
                        (scores[j] - max_s).exp()
                    } else {
                        0.0_f32
                    };
                    probs[j] = e;
                    denom += e;
                }
                let dst = &mut attn_out
                    [(t * n_heads + head) * head_dim..(t * n_heads + head + 1) * head_dim];
                for d in 0..head_dim {
                    let mut acc = 0.0_f64;
                    for j in 0..s_len {
                        let p = probs[j] / denom;
                        if p == 0.0 {
                            continue;
                        }
                        acc += f64::from(p) * f64::from(v_eff[(j * n_kv + kv_h) * head_dim + d]);
                    }
                    dst[d] = bf16_round(acc as f32);
                }
            }
        }

        let gate = linear_bf16_rows(x_q, t_len, h_dim, &layer.gate_attn, q_dim, None);
        let mut gated = vec![0.0_f32; t_len * q_dim];
        for i in 0..gated.len() {
            gated[i] = bf16_round(attn_out[i] * sigmoid_f32(gate[i]));
        }
        linear_bf16_rows(&gated, t_len, q_dim, &layer.wo_ud, h_dim, None)
    }

    fn moe(
        &self,
        layer: &DecoderLayerWeights,
        x: &[f32],
        t_len: usize,
    ) -> Result<Vec<f32>, ReferenceError> {
        let cfg = &self.config;
        let h_dim = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let e_cnt = cfg.n_routed_experts;
        let mut out = vec![0.0_f32; t_len * h_dim];
        let mut scores = vec![0.0_f32; e_cnt];
        let mut biased = vec![0.0_f32; e_cnt];
        let mut deq_cache: Vec<Option<(Vec<f32>, Vec<f32>, Vec<f32>)>> = vec![None; e_cnt];

        for t in 0..t_len {
            let xt = &x[t * h_dim..(t + 1) * h_dim];
            for e in 0..e_cnt {
                let logit = dot_f32(xt, &layer.gate_weight[e * h_dim..(e + 1) * h_dim]);
                let sc = sigmoid_f32(logit);
                scores[e] = sc;
                biased[e] = sc + layer.e_score_correction_bias[e];
            }
            let mut order: Vec<usize> = (0..e_cnt).collect();
            order.sort_by(|&a, &b| {
                let norm = |x: f32| if x == 0.0 { 0.0 } else { x };
                norm(biased[b])
                    .total_cmp(&norm(biased[a]))
                    .then_with(|| a.cmp(&b))
            });
            order.truncate(cfg.num_experts_per_tok);
            let sum_sel: f32 = order.iter().map(|&e| scores[e]).sum();
            let denom = sum_sel + 1e-20_f32;

            let mut acc = vec![0.0_f32; h_dim];
            for &eid in &order {
                let w_route = (scores[eid] / denom) * cfg.route_scale;
                if deq_cache[eid].is_none() {
                    deq_cache[eid] = Some(layer.experts.dequantize_expert(eid, h_dim, inter)?);
                }
                let (w_gate, w_up, w_down) = deq_cache[eid].as_ref().unwrap();
                let gate_out = linear_bf16_rows(xt, 1, h_dim, w_gate, inter, None);
                let up_out = linear_bf16_rows(xt, 1, h_dim, w_up, inter, None);
                let act = softcapped_swiglu_vec(
                    &up_out,
                    &gate_out,
                    cfg.mlp_gate_softcap,
                    cfg.mlp_up_softcap,
                );
                let expert_out = linear_bf16_rows(&act, 1, inter, w_down, h_dim, None);
                for d in 0..h_dim {
                    acc[d] += expert_out[d] * w_route;
                }
            }
            let dst = &mut out[t * h_dim..(t + 1) * h_dim];
            for d in 0..h_dim {
                dst[d] = bf16_round(acc[d]);
            }
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn decoder_layer(
        &self,
        layer: &DecoderLayerWeights,
        x: &[f32],
        t_len: usize,
        blocks: &mut Vec<Vec<f32>>,
        mut visit_cache: Option<&mut VisitCache>,
        messages: Option<&[f32]>,
        mut txn: Option<&mut VisitTransaction>,
    ) -> Result<Vec<f32>, ReferenceError> {
        let cfg = &self.config;
        let h_dim = cfg.hidden_size;
        let is_block_boundary = layer
            .layer_idx
            .is_multiple_of(cfg.n_layers_per_attn_res_block);

        let (mixed, num_q) = if let Some(q) = &layer.attention_input_query {
            let nq = if layer.is_sliding { 1 } else { 3 };
            (
                attention_residual(
                    blocks,
                    x,
                    t_len,
                    h_dim,
                    q,
                    nq,
                    cfg.attn_res_normalize_values,
                    1e-6_f32,
                ),
                nq,
            )
        } else {
            (x.to_vec(), 1)
        };

        let attn = if layer.is_sliding && messages.is_none() {
            let norm_w = layer.input_layernorm.as_ref().unwrap();
            let mut normed = vec![0.0_f32; t_len * h_dim];
            for t in 0..t_len {
                let dst = &mut normed[t * h_dim..(t + 1) * h_dim];
                rms_norm_slice(
                    &mixed[t * h_dim..(t + 1) * h_dim],
                    norm_w,
                    cfg.rms_norm_eps,
                    dst,
                );
                for v in dst.iter_mut() {
                    *v = bf16_round(*v);
                }
            }
            self.attention(
                layer,
                &normed,
                &normed,
                &normed,
                t_len,
                visit_cache.as_deref_mut(),
                txn.as_deref_mut(),
            )
        } else {
            let mut parts: [Vec<f32>; 3] = std::array::from_fn(|i| {
                let q_slot = i.min(num_q - 1);
                let mut part = vec![0.0_f32; t_len * h_dim];
                for t in 0..t_len {
                    let src =
                        &mixed[(t * num_q + q_slot) * h_dim..(t * num_q + q_slot + 1) * h_dim];
                    part[t * h_dim..(t + 1) * h_dim].copy_from_slice(src);
                }
                part
            });
            if let Some(msgs) = messages {
                let rank = cfg.loop_config.as_ref().unwrap().gate_rank;
                let gates = [
                    layer.q_message_gate.as_ref().unwrap(),
                    layer.k_message_gate.as_ref().unwrap(),
                    layer.v_message_gate.as_ref().unwrap(),
                ];
                for i in 0..3 {
                    let mut msg_i = vec![0.0_f32; t_len * h_dim];
                    for t in 0..t_len {
                        let src = &msgs[(t * 4 + i) * h_dim..(t * 4 + i + 1) * h_dim];
                        msg_i[t * h_dim..(t + 1) * h_dim].copy_from_slice(src);
                    }
                    parts[i] = message_gate(
                        &parts[i],
                        &msg_i,
                        t_len,
                        h_dim,
                        rank,
                        gates[i],
                        cfg.rms_norm_eps,
                    );
                }
            }
            let norms: [&[f32]; 3] = if layer.is_sliding {
                let w = layer.input_layernorm.as_deref().unwrap();
                [w, w, w]
            } else {
                [
                    layer.q_input_layernorm.as_deref().unwrap(),
                    layer.k_input_layernorm.as_deref().unwrap(),
                    layer.v_input_layernorm.as_deref().unwrap(),
                ]
            };
            let mut normed: [Vec<f32>; 3] = std::array::from_fn(|_| vec![0.0_f32; t_len * h_dim]);
            for i in 0..3 {
                for t in 0..t_len {
                    let dst = &mut normed[i][t * h_dim..(t + 1) * h_dim];
                    rms_norm_slice(
                        &parts[i][t * h_dim..(t + 1) * h_dim],
                        norms[i],
                        cfg.rms_norm_eps,
                        dst,
                    );
                    for v in dst.iter_mut() {
                        *v = bf16_round(*v);
                    }
                }
            }
            self.attention(
                layer,
                &normed[0],
                &normed[1],
                &normed[2],
                t_len,
                visit_cache.as_deref_mut(),
                txn.as_deref_mut(),
            )
        };

        let mut residual = static_short_conv(
            &attn,
            t_len,
            h_dim,
            &layer.attn_sconv_weight,
            cfg.sconv_kernel_size,
            2,
            visit_cache.as_deref_mut(),
            txn.as_deref_mut(),
        );
        if is_block_boundary {
            blocks.push(x.to_vec());
        } else {
            for (r, &xv) in residual.iter_mut().zip(x) {
                *r += xv;
            }
        }

        let mut hidden = attention_residual(
            blocks,
            &residual,
            t_len,
            h_dim,
            &layer.mlp_input_query,
            1,
            cfg.attn_res_normalize_values,
            1e-6_f32,
        );
        if let Some(msgs) = messages {
            let rank = cfg.loop_config.as_ref().unwrap().gate_rank;
            let mut msg_mlp = vec![0.0_f32; t_len * h_dim];
            for t in 0..t_len {
                let src = &msgs[(t * 4 + 3) * h_dim..(t * 4 + 4) * h_dim];
                msg_mlp[t * h_dim..(t + 1) * h_dim].copy_from_slice(src);
            }
            hidden = message_gate(
                &hidden,
                &msg_mlp,
                t_len,
                h_dim,
                rank,
                layer.mlp_message_gate.as_ref().unwrap(),
                cfg.rms_norm_eps,
            );
        }

        let mut mlp_in = vec![0.0_f32; t_len * h_dim];
        for t in 0..t_len {
            let dst = &mut mlp_in[t * h_dim..(t + 1) * h_dim];
            rms_norm_slice(
                &hidden[t * h_dim..(t + 1) * h_dim],
                &layer.post_attention_layernorm,
                cfg.rms_norm_eps,
                dst,
            );
            for v in dst.iter_mut() {
                *v = bf16_round(*v);
            }
        }
        let mlp_out = self.moe(layer, &mlp_in, t_len)?;
        let mlp_conv = static_short_conv(
            &mlp_out,
            t_len,
            h_dim,
            &layer.mlp_sconv_weight,
            cfg.sconv_kernel_size,
            3,
            visit_cache,
            txn,
        );
        let mut out = vec![0.0_f32; t_len * h_dim];
        for i in 0..out.len() {
            out[i] = bf16_round(residual[i] + mlp_conv[i]);
        }
        Ok(out)
    }

    fn forward_impl(
        &self,
        token_ids: &[i32],
        mut cache: Option<&mut Inkling2Cache>,
        capture_layer_ids: Option<&[usize]>,
        record_transaction: bool,
    ) -> Result<(ForwardOutput, Option<SpeculativeTransaction>), ReferenceError> {
        let cfg = &self.config;
        let schedule = cfg.layer_schedule();
        if let Some(c) = cache.as_deref()
            && c.visits.len() != schedule.len()
        {
            return Err(ReferenceError(format!(
                "expected {} visit caches, got {}",
                schedule.len(),
                c.visits.len()
            )));
        }
        let capture_list = capture_layer_ids.unwrap_or(&[]);
        for (idx, &cid) in capture_list.iter().enumerate() {
            if cid > schedule.len() || capture_list[..idx].contains(&cid) {
                return Err(ReferenceError(format!(
                    "invalid capture_layer_ids: {capture_list:?}"
                )));
            }
        }
        let mut captured: Vec<Option<Vec<f32>>> = vec![None; capture_list.len()];

        let mut x = self.embed(token_ids)?;
        let t_len = token_ids.len();
        let h_dim = cfg.hidden_size;
        let mut blocks: Vec<Vec<f32>> = Vec::new();
        let mut pre_loop: Option<(Vec<f32>, Vec<Vec<f32>>)> = None;
        let mut previous: Option<(Vec<Vec<f32>>, Vec<f32>)> = None;

        let mut txn = if record_transaction {
            let c = cache
                .as_deref()
                .ok_or_else(|| ReferenceError("speculative_verify requires a cache".to_owned()))?;
            Some(SpeculativeTransaction {
                num_tokens: t_len,
                visits: c
                    .visits
                    .iter()
                    .map(|v| VisitTransaction {
                        prev_offset: v.offset,
                        prev_stored: v.stored,
                        prev_k: v.k.clone(),
                        prev_v: v.v.clone(),
                        new_k: Vec::new(),
                        new_v: Vec::new(),
                        conv_windows: [Vec::new(), Vec::new(), Vec::new(), Vec::new()],
                    })
                    .collect(),
            })
        } else {
            None
        };

        for (visit_idx, &layer_idx) in schedule.iter().enumerate() {
            let layer = &self.layers[layer_idx];
            let mut messages: Option<Vec<f32>> = None;
            if let Some(lc) = &cfg.loop_config {
                if layer_idx == lc.core_start {
                    if let Some((pl_x, pl_blocks)) = &pre_loop {
                        let prev_blocks = blocks[pl_blocks.len() + 1..].to_vec();
                        previous = Some((prev_blocks, x));
                        x = pl_x.clone();
                        blocks = pl_blocks.clone();
                    } else {
                        pre_loop = Some((x.clone(), blocks.clone()));
                    }
                }
                if let Some((prev_blocks, prev_partial)) = &previous
                    && layer_idx < lc.core_end
                {
                    let mq = self.message_queries.as_ref().unwrap();
                    let rel_l = layer_idx - lc.core_start;
                    let q_slice = &mq[rel_l * 4 * h_dim..(rel_l + 1) * 4 * h_dim];
                    messages = Some(attention_residual(
                        prev_blocks,
                        prev_partial,
                        t_len,
                        h_dim,
                        q_slice,
                        4,
                        true,
                        1e-6_f32,
                    ));
                }
            }
            if let Some(pos) = capture_list.iter().position(|&cid| cid == visit_idx) {
                captured[pos] = Some(x.clone());
            }
            let vc = cache.as_deref_mut().map(|c| &mut c.visits[visit_idx]);
            let vt = txn.as_mut().map(|t| &mut t.visits[visit_idx]);
            x = self.decoder_layer(layer, &x, t_len, &mut blocks, vc, messages.as_deref(), vt)?;
        }

        let pre_norm = attention_residual(
            &blocks,
            &x,
            t_len,
            h_dim,
            &self.final_input_query,
            1,
            cfg.attn_res_normalize_values,
            1e-6_f32,
        );
        let mut normalized = vec![0.0_f32; t_len * h_dim];
        for t in 0..t_len {
            let dst = &mut normalized[t * h_dim..(t + 1) * h_dim];
            rms_norm_slice(
                &pre_norm[t * h_dim..(t + 1) * h_dim],
                &self.norm,
                cfg.rms_norm_eps,
                dst,
            );
            for v in dst.iter_mut() {
                *v = bf16_round(*v);
            }
        }
        if let Some(pos) = capture_list.iter().position(|&cid| cid == schedule.len()) {
            captured[pos] = Some(normalized.clone());
        }

        // FP32 logits from BF16-rounded normalized hidden + unembed, softcap, slice to unpadded_vocab_size.
        let unpadded = cfg.unpadded_vocab_size;
        let cap = cfg.final_logit_softcapping;
        let mut logits = vec![0.0_f32; t_len * unpadded];
        for t in 0..t_len {
            let h_row = &normalized[t * h_dim..(t + 1) * h_dim];
            let l_row = &mut logits[t * unpadded..(t + 1) * unpadded];
            for v_idx in 0..unpadded {
                let mut val = dot_f32(h_row, &self.unembed[v_idx * h_dim..(v_idx + 1) * h_dim]);
                if cap != 0.0 {
                    val = (val / cap).tanh() * cap;
                }
                l_row[v_idx] = val;
            }
        }

        let captures = captured.into_iter().map(Option::unwrap).collect();
        Ok((
            ForwardOutput {
                tokens: t_len,
                logits,
                pre_norm,
                normalized,
                captures,
            },
            txn,
        ))
    }

    pub fn step_prefill(
        &self,
        token_ids: &[i32],
        cache: Option<&mut Inkling2Cache>,
        capture_layer_ids: Option<&[usize]>,
    ) -> Result<ForwardOutput, ReferenceError> {
        let (out, _) = self.forward_impl(token_ids, cache, capture_layer_ids, false)?;
        Ok(out)
    }

    pub fn step_decode(
        &self,
        token_id: i32,
        cache: &mut Inkling2Cache,
        capture_layer_ids: Option<&[usize]>,
    ) -> Result<ForwardOutput, ReferenceError> {
        let (out, _) = self.forward_impl(&[token_id], Some(cache), capture_layer_ids, false)?;
        Ok(out)
    }

    pub fn step_speculative_verify(
        &self,
        token_ids: &[i32],
        cache: &mut Inkling2Cache,
        capture_layer_ids: Option<&[usize]>,
    ) -> Result<(ForwardOutput, SpeculativeTransaction), ReferenceError> {
        let (out, txn) = self.forward_impl(token_ids, Some(cache), capture_layer_ids, true)?;
        Ok((out, txn.unwrap()))
    }

    pub fn rollback(
        &self,
        cache: &mut Inkling2Cache,
        transaction: &SpeculativeTransaction,
        accepted: usize,
    ) -> Result<(), ReferenceError> {
        let keep = accepted.checked_add(1).ok_or_else(|| {
            ReferenceError(format!(
                "accepted={accepted} overflows verify length {}",
                transaction.num_tokens
            ))
        })?;
        if keep > transaction.num_tokens {
            return Err(ReferenceError(format!(
                "accepted={accepted} out of bounds for verify length {}",
                transaction.num_tokens
            )));
        }
        if cache.visits.len() != transaction.visits.len() {
            return Err(ReferenceError(
                "transaction visit count does not match cache".to_owned(),
            ));
        }
        for (vc, vt) in cache.visits.iter_mut().zip(&transaction.visits) {
            vc.offset = vt.prev_offset + keep;
            let kv_dim = vc.kv_channels;
            let mut merged_k = Vec::with_capacity((vt.prev_stored + keep) * kv_dim);
            let mut merged_v = Vec::with_capacity((vt.prev_stored + keep) * kv_dim);
            merged_k.extend_from_slice(&vt.prev_k);
            merged_k.extend_from_slice(&vt.new_k[..keep * kv_dim]);
            merged_v.extend_from_slice(&vt.prev_v);
            merged_v.extend_from_slice(&vt.new_v[..keep * kv_dim]);
            let total = vt.prev_stored + keep;
            if vc.is_sliding {
                let win = total.min(vc.sliding_window_size);
                let drop = total - win;
                vc.k = merged_k[drop * kv_dim..].to_vec();
                vc.v = merged_v[drop * kv_dim..].to_vec();
                vc.stored = win;
            } else {
                vc.k = merged_k;
                vc.v = merged_v;
                vc.stored = total;
            }
            let w = vc.kernel_size - 1;
            if w > 0 {
                let widths = [
                    vc.kv_channels,
                    vc.kv_channels,
                    vc.hidden_size,
                    vc.hidden_size,
                ];
                for slot in 0..4 {
                    let c = widths[slot];
                    let start = keep * c;
                    vc.conv_states[slot]
                        .copy_from_slice(&vt.conv_windows[slot][start..start + w * c]);
                }
            }
        }
        Ok(())
    }

    pub fn from_npz(npz: &Npz, prefix: &str) -> Result<Self, ReferenceError> {
        let cfg_text = npz_string(npz, &format!("{prefix}config_json"))?;
        let config = Inkling2Config::from_json(&cfg_text)?;
        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for idx in 0..config.num_hidden_layers {
            let is_sliding = config.layer_is_sliding(idx);
            let p = format!("{prefix}layers.{idx}.");
            let fmt_code = npz_i32(npz, &format!("{p}expert_format"))?[0];
            let experts = match fmt_code {
                0 => ExpertWeights::Bf16 {
                    w13: npz_f32(npz, &format!("{p}w13_weight"))?,
                    w2: npz_f32(npz, &format!("{p}w2_weight"))?,
                },
                1 => ExpertWeights::Nvfp4 {
                    w13: npz_u8_from_i32(npz, &format!("{p}w13_weight"))?,
                    w13_scale: npz_u8_from_i32(npz, &format!("{p}w13_scale"))?,
                    w13_scale_2: npz_f32(npz, &format!("{p}w13_scale_2"))?,
                    w2: npz_u8_from_i32(npz, &format!("{p}w2_weight"))?,
                    w2_scale: npz_u8_from_i32(npz, &format!("{p}w2_scale"))?,
                    w2_scale_2: npz_f32(npz, &format!("{p}w2_scale_2"))?,
                },
                2 => ExpertWeights::Mxfp8 {
                    w13: npz_u8_from_i32(npz, &format!("{p}w13_weight"))?,
                    w13_scale: npz_u8_from_i32(npz, &format!("{p}w13_scale"))?,
                    w2: npz_u8_from_i32(npz, &format!("{p}w2_weight"))?,
                    w2_scale: npz_u8_from_i32(npz, &format!("{p}w2_scale"))?,
                },
                _ => {
                    return Err(ReferenceError(format!(
                        "unsupported expert_format code {fmt_code}"
                    )));
                }
            };
            let load_mg = |name: &str| -> Result<Option<MessageGateWeights>, ReferenceError> {
                if config.layer_in_loop(idx) {
                    Ok(Some(MessageGateWeights {
                        down_proj: npz_f32(npz, &format!("{p}{name}_mg.down_proj"))?,
                        forget_proj: npz_f32(npz, &format!("{p}{name}_mg.forget_proj"))?,
                        gain_proj: npz_f32(npz, &format!("{p}{name}_mg.gain_proj"))?,
                    }))
                } else {
                    Ok(None)
                }
            };
            layers.push(DecoderLayerWeights {
                layer_idx: idx,
                is_sliding,
                attention_input_query: if idx > 0 {
                    Some(npz_f32(npz, &format!("{p}attention_input_query"))?)
                } else {
                    None
                },
                mlp_input_query: npz_f32(npz, &format!("{p}mlp_input_query"))?,
                input_layernorm: if is_sliding {
                    Some(npz_f32(npz, &format!("{p}input_layernorm"))?)
                } else {
                    None
                },
                q_input_layernorm: if is_sliding {
                    None
                } else {
                    Some(npz_f32(npz, &format!("{p}q_input_layernorm"))?)
                },
                k_input_layernorm: if is_sliding {
                    None
                } else {
                    Some(npz_f32(npz, &format!("{p}k_input_layernorm"))?)
                },
                v_input_layernorm: if is_sliding {
                    None
                } else {
                    Some(npz_f32(npz, &format!("{p}v_input_layernorm"))?)
                },
                post_attention_layernorm: npz_f32(npz, &format!("{p}post_attention_layernorm"))?,
                wq_du: npz_f32(npz, &format!("{p}wq_du"))?,
                wk_dv: npz_f32(npz, &format!("{p}wk_dv"))?,
                wv_dv: npz_f32(npz, &format!("{p}wv_dv"))?,
                wr_du: npz_f32(npz, &format!("{p}wr_du"))?,
                wo_ud: npz_f32(npz, &format!("{p}wo_ud"))?,
                gate_attn: npz_f32(npz, &format!("{p}gate_attn"))?,
                sink_proj: npz_f32(npz, &format!("{p}sink_proj"))?,
                q_scale: npz_f32(npz, &format!("{p}q_scale"))?,
                rel_scale: npz_f32(npz, &format!("{p}rel_scale"))?,
                rel_proj: npz_f32(npz, &format!("{p}rel_proj"))?,
                k_sconv_weight: if is_sliding {
                    Some(npz_f32(npz, &format!("{p}k_sconv_weight"))?)
                } else {
                    None
                },
                v_sconv_weight: if is_sliding {
                    Some(npz_f32(npz, &format!("{p}v_sconv_weight"))?)
                } else {
                    None
                },
                k_sconv_static_w: if is_sliding {
                    None
                } else {
                    Some(npz_f32(npz, &format!("{p}k_sconv_static_w"))?)
                },
                k_sconv_weight_proj: if is_sliding {
                    None
                } else {
                    Some(npz_f32(npz, &format!("{p}k_sconv_weight_proj"))?)
                },
                v_sconv_static_w: if is_sliding {
                    None
                } else {
                    Some(npz_f32(npz, &format!("{p}v_sconv_static_w"))?)
                },
                v_sconv_weight_proj: if is_sliding {
                    None
                } else {
                    Some(npz_f32(npz, &format!("{p}v_sconv_weight_proj"))?)
                },
                attn_sconv_weight: npz_f32(npz, &format!("{p}attn_sconv_weight"))?,
                mlp_sconv_weight: npz_f32(npz, &format!("{p}mlp_sconv_weight"))?,
                gate_weight: npz_f32(npz, &format!("{p}gate_weight"))?,
                e_score_correction_bias: npz_f32(npz, &format!("{p}e_score_correction_bias"))?,
                experts,
                q_message_gate: load_mg("q")?,
                k_message_gate: load_mg("k")?,
                v_message_gate: load_mg("v")?,
                mlp_message_gate: load_mg("mlp")?,
            });
        }
        let message_queries = if config.loop_config.is_some() {
            Some(npz_f32(npz, &format!("{prefix}message_queries"))?)
        } else {
            None
        };
        Ok(Self {
            config,
            embed_tokens: npz_f32(npz, &format!("{prefix}embed_tokens"))?,
            embed_norm: npz_f32(npz, &format!("{prefix}embed_norm"))?,
            layers,
            final_input_query: npz_f32(npz, &format!("{prefix}final_input_query"))?,
            norm: npz_f32(npz, &format!("{prefix}norm"))?,
            unembed: npz_f32(npz, &format!("{prefix}unembed"))?,
            message_queries,
        })
    }
}

// ---------------------------------------------------------------------------
// DSpark Drafter
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct DraftLayerWeights {
    pub input_layernorm: Vec<f32>,
    pub post_attention_layernorm: Vec<f32>,
    pub dflare_norm: Vec<f32>,
    pub q_proj: Vec<f32>,
    pub k_proj: Vec<f32>,
    pub v_proj: Vec<f32>,
    pub k_proj_ctx: Vec<f32>,
    pub v_proj_ctx: Vec<f32>,
    pub o_proj: Vec<f32>,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    pub k_norm_ctx: Vec<f32>,
    pub gate_proj: Vec<f32>,
    pub up_proj: Vec<f32>,
    pub down_proj: Vec<f32>,
}

#[derive(Clone, Debug)]
pub struct MarkovHeadWeights {
    pub dflare_norm: Vec<f32>,
    pub markov_w1: Vec<f32>,         // [V, rank]
    pub rnn_proj_weight: Vec<f32>,   // [3*rank, 2*rank + 2*H]
    pub rnn_proj_bias: Vec<f32>,     // [3*rank]
    pub hidden_out_weight: Vec<f32>, // [H, rank]
    pub hidden_out_bias: Vec<f32>,   // [H]
}

#[derive(Clone, Debug, PartialEq)]
pub struct DraftLayerCache {
    pub window: Option<usize>,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub stored: usize,
    pub offset: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DSparkCache {
    pub layers: Vec<DraftLayerCache>,
}

impl DSparkCache {
    pub fn empty(config: &DSparkConfig) -> Self {
        Self {
            layers: (0..config.num_hidden_layers)
                .map(|i| DraftLayerCache {
                    window: if config.layer_is_local(i) {
                        Some(config.sliding_window_size)
                    } else {
                        None
                    },
                    k: Vec::new(),
                    v: Vec::new(),
                    stored: 0,
                    offset: 0,
                })
                .collect(),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct DraftOutput {
    pub tokens: Vec<i32>,
    pub logits: Vec<f32>, // [count * unpadded_vocab_size] BF16-in-f32
}

#[derive(Clone, Debug)]
pub struct DSparkReference {
    pub config: DSparkConfig,
    pub fuse_weight: Vec<f32>, // [(num_layers + 1) * num_taps]
    pub mask_embed: Vec<f32>,  // [H]
    pub norm: Vec<f32>,        // [H]
    pub layers: Vec<DraftLayerWeights>,
    pub markov_head: MarkovHeadWeights,
    fold_weight: Vec<f32>, // [V * rank] BF16-in-f32 (folded in FP64)
    fold_bias: Vec<f32>,   // [V] BF16-in-f32 (folded in FP64)
}

impl DSparkReference {
    pub fn bind(&mut self, target: &Inkling2Reference) {
        // One-time FP64 fold of markov_head.hidden_out with target unembed (dspark.py:139-167).
        let vocab = target.config.vocab_size;
        let h_dim = self.config.hidden_size;
        let rank = self.config.markov_rank;
        let mh = &self.markov_head;
        let mut fold_w = vec![0.0_f32; vocab * rank];
        let mut fold_b = vec![0.0_f32; vocab];
        for v in 0..vocab {
            let head_row = &target.unembed[v * h_dim..(v + 1) * h_dim];
            let mut b_acc = 0.0_f64;
            for d in 0..h_dim {
                b_acc += f64::from(head_row[d]) * f64::from(mh.hidden_out_bias[d]);
            }
            fold_b[v] = bf16_round(b_acc as f32);
            for r in 0..rank {
                let mut w_acc = 0.0_f64;
                for d in 0..h_dim {
                    w_acc += f64::from(head_row[d]) * f64::from(mh.hidden_out_weight[d * rank + r]);
                }
                fold_w[v * rank + r] = bf16_round(w_acc as f32);
            }
        }
        self.fold_weight = fold_w;
        self.fold_bias = fold_b;
    }

    pub fn from_npz(
        npz: &Npz,
        target: &Inkling2Reference,
        prefix: &str,
    ) -> Result<Self, ReferenceError> {
        let cfg_text = npz_string(npz, &format!("{prefix}config_json"))?;
        let config = DSparkConfig::from_json(&cfg_text)?;
        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            let p = format!("{prefix}layers.{i}.");
            layers.push(DraftLayerWeights {
                input_layernorm: npz_f32(npz, &format!("{p}input_layernorm"))?,
                post_attention_layernorm: npz_f32(npz, &format!("{p}post_attention_layernorm"))?,
                dflare_norm: npz_f32(npz, &format!("{p}dflare_norm"))?,
                q_proj: npz_f32(npz, &format!("{p}q_proj"))?,
                k_proj: npz_f32(npz, &format!("{p}k_proj"))?,
                v_proj: npz_f32(npz, &format!("{p}v_proj"))?,
                k_proj_ctx: npz_f32(npz, &format!("{p}k_proj_ctx"))?,
                v_proj_ctx: npz_f32(npz, &format!("{p}v_proj_ctx"))?,
                o_proj: npz_f32(npz, &format!("{p}o_proj"))?,
                q_norm: npz_f32(npz, &format!("{p}q_norm"))?,
                k_norm: npz_f32(npz, &format!("{p}k_norm"))?,
                k_norm_ctx: npz_f32(npz, &format!("{p}k_norm_ctx"))?,
                gate_proj: npz_f32(npz, &format!("{p}gate_proj"))?,
                up_proj: npz_f32(npz, &format!("{p}up_proj"))?,
                down_proj: npz_f32(npz, &format!("{p}down_proj"))?,
            });
        }
        let markov_head = MarkovHeadWeights {
            dflare_norm: npz_f32(npz, &format!("{prefix}markov_head.dflare_norm"))?,
            markov_w1: npz_f32(npz, &format!("{prefix}markov_head.markov_w1"))?,
            rnn_proj_weight: npz_f32(npz, &format!("{prefix}markov_head.rnn_proj_weight"))?,
            rnn_proj_bias: npz_f32(npz, &format!("{prefix}markov_head.rnn_proj_bias"))?,
            hidden_out_weight: npz_f32(npz, &format!("{prefix}markov_head.hidden_out_weight"))?,
            hidden_out_bias: npz_f32(npz, &format!("{prefix}markov_head.hidden_out_bias"))?,
        };
        let mut model = Self {
            config,
            fuse_weight: npz_f32(npz, &format!("{prefix}fuse_weight"))?,
            mask_embed: npz_f32(npz, &format!("{prefix}mask_embed"))?,
            norm: npz_f32(npz, &format!("{prefix}norm"))?,
            layers,
            markov_head,
            fold_weight: Vec::new(),
            fold_bias: Vec::new(),
        };
        model.bind(target);
        Ok(model)
    }

    fn mix(&self, hidden_taps: &[f32], ctx_len: usize, row: usize, norm_w: &[f32]) -> Vec<f32> {
        let h_dim = self.config.hidden_size;
        let n_taps = self.config.target_layer_ids.len();
        let fw_row = &self.fuse_weight[row * n_taps..(row + 1) * n_taps];
        let max_w = fw_row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = fw_row.iter().map(|&v| (v - max_w).exp()).collect();
        let sum_e: f32 = exps.iter().sum();
        let alpha: Vec<f32> = exps.iter().map(|&e| bf16_round(e / sum_e)).collect();

        let mut out = vec![0.0_f32; ctx_len * h_dim];
        let mut mixed = vec![0.0_f32; h_dim];
        for t in 0..ctx_len {
            mixed.fill(0.0);
            for tap in 0..n_taps {
                let src = &hidden_taps[(t * n_taps + tap) * h_dim..(t * n_taps + tap + 1) * h_dim];
                let a = alpha[tap];
                for d in 0..h_dim {
                    mixed[d] += src[d] * a;
                }
            }
            let dst = &mut out[t * h_dim..(t + 1) * h_dim];
            rms_norm_slice(&mixed, norm_w, self.config.rms_norm_eps, dst);
            for v in dst.iter_mut() {
                *v = bf16_round(*v);
            }
        }
        out
    }

    fn draft_attention(
        &self,
        layer: &DraftLayerWeights,
        x: &[f32],
        b_len: usize,
        context: &[f32],
        ctx_len: usize,
        cache: &mut DraftLayerCache,
    ) -> Vec<f32> {
        let cfg = &self.config;
        let h_dim = cfg.hidden_size;
        let n_heads = cfg.num_attention_heads;
        let n_kv = cfg.num_key_value_heads;
        let head_dim = cfg.head_dim;
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv * head_dim;

        let (ctx_slice, c_len) = if let Some(win) = cache.window
            && ctx_len > win
        {
            let skip = ctx_len - win;
            cache.offset += skip;
            (&context[skip * h_dim..], win)
        } else {
            (context, ctx_len)
        };

        let offset = cache.offset;
        if c_len > 0 {
            let mut k_ctx =
                linear_bf16_rows(ctx_slice, c_len, h_dim, &layer.k_proj_ctx, kv_dim, None);
            let mut tmp = vec![0.0_f32; head_dim];
            for t in 0..c_len {
                for kh in 0..n_kv {
                    let off = (t * n_kv + kh) * head_dim;
                    rms_norm_slice(
                        &k_ctx[off..off + head_dim],
                        &layer.k_norm_ctx,
                        cfg.rms_norm_eps,
                        &mut tmp,
                    );
                    for d in 0..head_dim {
                        k_ctx[off + d] = bf16_round(tmp[d]);
                    }
                }
            }
            let k_ctx_rope = apply_rope_neox(&k_ctx, c_len, n_kv, head_dim, offset, cfg.rope_theta);
            let v_ctx = linear_bf16_rows(ctx_slice, c_len, h_dim, &layer.v_proj_ctx, kv_dim, None);

            cache.k.extend_from_slice(&k_ctx_rope);
            cache.v.extend_from_slice(&v_ctx);
            cache.stored += c_len;
            cache.offset += c_len;
            if let Some(win) = cache.window
                && cache.stored > win
            {
                let drop = cache.stored - win;
                cache.k.drain(..drop * kv_dim);
                cache.v.drain(..drop * kv_dim);
                cache.stored = win;
            }
        }

        let block_offset = cache.offset;
        let mut q = linear_bf16_rows(x, b_len, h_dim, &layer.q_proj, q_dim, None);
        let mut tmp = vec![0.0_f32; head_dim];
        for t in 0..b_len {
            for head in 0..n_heads {
                let off = (t * n_heads + head) * head_dim;
                rms_norm_slice(
                    &q[off..off + head_dim],
                    &layer.q_norm,
                    cfg.rms_norm_eps,
                    &mut tmp,
                );
                for d in 0..head_dim {
                    q[off + d] = bf16_round(tmp[d]);
                }
            }
        }
        let q_rope = apply_rope_neox(&q, b_len, n_heads, head_dim, block_offset, cfg.rope_theta);

        let mut block_k = linear_bf16_rows(x, b_len, h_dim, &layer.k_proj, kv_dim, None);
        for t in 0..b_len {
            for kh in 0..n_kv {
                let off = (t * n_kv + kh) * head_dim;
                rms_norm_slice(
                    &block_k[off..off + head_dim],
                    &layer.k_norm,
                    cfg.rms_norm_eps,
                    &mut tmp,
                );
                for d in 0..head_dim {
                    block_k[off + d] = bf16_round(tmp[d]);
                }
            }
        }
        let block_k_rope = apply_rope_neox(
            &block_k,
            b_len,
            n_kv,
            head_dim,
            block_offset,
            cfg.rope_theta,
        );
        let block_v = linear_bf16_rows(x, b_len, h_dim, &layer.v_proj, kv_dim, None);

        // Temporary concat with persistent history (block K/V never saved to cache).
        let s_len = cache.stored + b_len;
        let mut k_all = Vec::with_capacity(s_len * kv_dim);
        let mut v_all = Vec::with_capacity(s_len * kv_dim);
        k_all.extend_from_slice(&cache.k);
        k_all.extend_from_slice(&block_k_rope);
        v_all.extend_from_slice(&cache.v);
        v_all.extend_from_slice(&block_v);

        let group = n_heads / n_kv;
        let scale = (head_dim as f32).sqrt().recip();
        let mut attn_out = vec![0.0_f32; b_len * q_dim];
        let mut scores = vec![0.0_f32; s_len];
        let mut probs = vec![0.0_f32; s_len];

        for t in 0..b_len {
            for head in 0..n_heads {
                let kv_h = head / group;
                let q_vec =
                    &q_rope[(t * n_heads + head) * head_dim..(t * n_heads + head + 1) * head_dim];
                let mut max_s = f32::NEG_INFINITY;
                for j in 0..s_len {
                    let k_vec =
                        &k_all[(j * n_kv + kv_h) * head_dim..(j * n_kv + kv_h + 1) * head_dim];
                    let sc = dot_f32(q_vec, k_vec) * scale;
                    scores[j] = sc;
                    if sc > max_s {
                        max_s = sc;
                    }
                }
                let mut denom = 0.0_f32;
                for j in 0..s_len {
                    let e = (scores[j] - max_s).exp();
                    probs[j] = e;
                    denom += e;
                }
                let dst = &mut attn_out
                    [(t * n_heads + head) * head_dim..(t * n_heads + head + 1) * head_dim];
                for d in 0..head_dim {
                    let mut acc = 0.0_f64;
                    for j in 0..s_len {
                        let p = probs[j] / denom;
                        acc += f64::from(p) * f64::from(v_all[(j * n_kv + kv_h) * head_dim + d]);
                    }
                    dst[d] = bf16_round(acc as f32);
                }
            }
        }
        linear_bf16_rows(&attn_out, b_len, q_dim, &layer.o_proj, h_dim, None)
    }

    pub fn draft_block(
        &self,
        target: &Inkling2Reference,
        anchor: i32,
        hidden_taps: &[f32], // [ctx_len * num_taps * H]
        ctx_len: usize,
        cache: &mut DSparkCache,
        block_size: Option<usize>,
    ) -> Result<DraftOutput, ReferenceError> {
        let cfg = &self.config;
        let h_dim = cfg.hidden_size;
        let n_taps = cfg.target_layer_ids.len();
        if hidden_taps.len() != ctx_len * n_taps * h_dim || ctx_len == 0 {
            return Err(ReferenceError(
                "invalid DSpark hidden_taps shape".to_owned(),
            ));
        }
        if self.layers.is_empty() || cache.layers.len() != self.layers.len() {
            return Err(ReferenceError(format!(
                "DSpark cache layer count {} does not match model layers {}",
                cache.layers.len(),
                self.layers.len()
            )));
        }
        if target.config.vocab_size != cfg.vocab_size
            || target.config.hidden_size != cfg.hidden_size
        {
            return Err(ReferenceError(
                "DSpark target vocab_size or hidden_size mismatch".to_owned(),
            ));
        }
        if self.fold_weight.len() != cfg.vocab_size * cfg.markov_rank
            || self.fold_bias.len() != cfg.vocab_size
        {
            return Err(ReferenceError(
                "DSpark MarkovHead must be folded with target unembed before drafting".to_owned(),
            ));
        }
        if cfg.unpadded_vocab_size > cfg.vocab_size {
            return Err(ReferenceError(
                "DSpark unpadded_vocab_size exceeds vocab_size".to_owned(),
            ));
        }
        let anchor_u = usize::try_from(anchor)
            .ok()
            .filter(|&id| id < cfg.vocab_size)
            .ok_or_else(|| ReferenceError(format!("anchor token {anchor} out of vocab range")))?;
        let _ = anchor_u;
        let bs = block_size.unwrap_or(cfg.block_size);
        let count = bs.saturating_sub(1);
        if bs == 0 || count >= cfg.block_size {
            return Err(ReferenceError(format!(
                "invalid block_size {bs} for trained block_size {}",
                cfg.block_size
            )));
        }
        if count == 0 {
            return Ok(DraftOutput {
                tokens: Vec::new(),
                logits: Vec::new(),
            });
        }

        let b_len = cfg.block_size;
        let embed = target.embed(&[anchor])?;
        let mut x = Vec::with_capacity(b_len * h_dim);
        x.extend_from_slice(&embed);
        for _ in 1..b_len {
            x.extend_from_slice(&self.mask_embed);
        }
        let mut residual: Option<Vec<f32>> = None;

        for (i, (layer, layer_cache)) in self.layers.iter().zip(&mut cache.layers).enumerate() {
            let ctx = self.mix(hidden_taps, ctx_len, i, &layer.dflare_norm);
            let summed: Vec<f32> = match &residual {
                None => x.clone(),
                Some(res) => x.iter().zip(res).map(|(&a, &b)| a + b).collect(),
            };
            let res_next: Vec<f32> = summed.iter().map(|&v| bf16_round(v)).collect();
            let mut attn_in = vec![0.0_f32; b_len * h_dim];
            for t in 0..b_len {
                let dst = &mut attn_in[t * h_dim..(t + 1) * h_dim];
                rms_norm_slice(
                    &summed[t * h_dim..(t + 1) * h_dim],
                    &layer.input_layernorm,
                    cfg.rms_norm_eps,
                    dst,
                );
                for v in dst.iter_mut() {
                    *v = bf16_round(*v);
                }
            }
            let attn_out = self.draft_attention(layer, &attn_in, b_len, &ctx, ctx_len, layer_cache);
            let summed2: Vec<f32> = attn_out
                .iter()
                .zip(&res_next)
                .map(|(&a, &b)| a + b)
                .collect();
            let mut mlp_in = vec![0.0_f32; b_len * h_dim];
            for t in 0..b_len {
                let dst = &mut mlp_in[t * h_dim..(t + 1) * h_dim];
                rms_norm_slice(
                    &summed2[t * h_dim..(t + 1) * h_dim],
                    &layer.post_attention_layernorm,
                    cfg.rms_norm_eps,
                    dst,
                );
                for v in dst.iter_mut() {
                    *v = bf16_round(*v);
                }
            }
            let gate = linear_bf16_rows(
                &mlp_in,
                b_len,
                h_dim,
                &layer.gate_proj,
                cfg.intermediate_size,
                None,
            );
            let up = linear_bf16_rows(
                &mlp_in,
                b_len,
                h_dim,
                &layer.up_proj,
                cfg.intermediate_size,
                None,
            );
            let act: Vec<f32> = gate
                .iter()
                .zip(&up)
                .map(|(&g, &u)| bf16_round(silu_f32(g) * u))
                .collect();
            x = linear_bf16_rows(
                &act,
                b_len,
                cfg.intermediate_size,
                &layer.down_proj,
                h_dim,
                None,
            );
            residual = Some(summed2.into_iter().map(bf16_round).collect());
        }

        let res = residual.unwrap();
        let mut final_x = vec![0.0_f32; count * h_dim];
        let mut sum_row = vec![0.0_f32; h_dim];
        for i in 0..count {
            let t = i + 1;
            for d in 0..h_dim {
                sum_row[d] = x[t * h_dim + d] + res[t * h_dim + d];
            }
            let dst = &mut final_x[i * h_dim..(i + 1) * h_dim];
            rms_norm_slice(&sum_row, &self.norm, cfg.rms_norm_eps, dst);
            for v in dst.iter_mut() {
                *v = bf16_round(*v);
            }
        }

        let vocab = cfg.vocab_size;
        let unpadded = cfg.unpadded_vocab_size;
        let base = linear_bf16_rows(&final_x, count, h_dim, &target.unembed, vocab, None);

        let mh = &self.markov_head;
        let rank = cfg.markov_rank;
        let last_tap_start = (ctx_len - 1) * n_taps * h_dim;
        let f_rnn = self.mix(
            &hidden_taps[last_tap_start..],
            1,
            cfg.num_hidden_layers,
            &mh.dflare_norm,
        );

        let rnn_in_cols = 2 * rank + 2 * h_dim;
        let mut context = vec![0.0_f32; count * 3 * rank];
        for i in 0..count {
            let x_row = &final_x[i * h_dim..(i + 1) * h_dim];
            for o in 0..(3 * rank) {
                let w_row = &mh.rnn_proj_weight[o * rnn_in_cols..(o + 1) * rnn_in_cols];
                let mut acc = mh.rnn_proj_bias[o];
                acc += dot_f32(x_row, &w_row[2 * rank..2 * rank + h_dim]);
                acc += dot_f32(&f_rnn, &w_row[2 * rank + h_dim..]);
                context[i * 3 * rank + o] = acc;
            }
        }

        let mut state = vec![0.0_f32; rank];
        let mut previous = usize::try_from(anchor)
            .map_err(|_| ReferenceError(format!("negative anchor {anchor}")))?;
        let mut tokens = Vec::with_capacity(count);
        let mut all_logits = vec![0.0_f32; count * unpadded];
        let mut raw = vec![0.0_f32; 3 * rank];
        let mut latent = vec![0.0_f32; rank];

        for i in 0..count {
            let w1_row = &mh.markov_w1[previous * rank..(previous + 1) * rank];
            for o in 0..(3 * rank) {
                let w_row = &mh.rnn_proj_weight[o * rnn_in_cols..(o + 1) * rnn_in_cols];
                let acc = dot_f32(&state, &w_row[..rank])
                    + dot_f32(w1_row, &w_row[rank..2 * rank])
                    + context[i * 3 * rank + o];
                raw[o] = bf16_round(acc);
            }
            for r in 0..rank {
                let gate = bf16_round(sigmoid_f32(raw[r]));
                let cand = bf16_round(raw[rank + r].tanh());
                let one_minus_gate = bf16_round(1.0_f32 - gate);
                state[r] =
                    bf16_round(bf16_round(gate * state[r]) + bf16_round(one_minus_gate * cand));
                latent[r] = bf16_round(raw[2 * rank + r].tanh());
            }

            let mut best_idx = 0_usize;
            let mut best_val = f32::NEG_INFINITY;
            let base_row = &base[i * vocab..(i + 1) * vocab];
            let dst = &mut all_logits[i * unpadded..(i + 1) * unpadded];
            let cap = cfg.final_logit_softcapping;
            for v_idx in 0..unpadded {
                let fw_row = &self.fold_weight[v_idx * rank..(v_idx + 1) * rank];
                let bias = bf16_round(self.fold_bias[v_idx] + dot_f32(&latent, fw_row));
                let mut logit = bf16_round(base_row[v_idx] + bias);
                if cap != 0.0 {
                    logit = bf16_round(cap * (logit / cap).tanh());
                }
                dst[v_idx] = logit;
                if logit > best_val {
                    best_val = logit;
                    best_idx = v_idx;
                }
            }
            previous = best_idx;
            tokens.push(best_idx as i32);
        }

        Ok(DraftOutput {
            tokens,
            logits: all_logits,
        })
    }
}

// ---------------------------------------------------------------------------
// NPZ helpers
// ---------------------------------------------------------------------------

fn npz_f32(npz: &Npz, name: &str) -> Result<Vec<f32>, ReferenceError> {
    npz.get(name)
        .and_then(|arr| arr.f32())
        .map(|slice| slice.to_vec())
        .map_err(|e| ReferenceError(format!("{name}: {e}")))
}

fn npz_i32(npz: &Npz, name: &str) -> Result<Vec<i32>, ReferenceError> {
    npz.get(name)
        .and_then(|arr| arr.i32())
        .map(|slice| slice.to_vec())
        .map_err(|e| ReferenceError(format!("{name}: {e}")))
}

fn npz_u8_from_i32(npz: &Npz, name: &str) -> Result<Vec<u8>, ReferenceError> {
    let raw = npz_i32(npz, name)?;
    raw.into_iter()
        .map(|v| {
            u8::try_from(v)
                .map_err(|_| ReferenceError(format!("{name}: byte value {v} out of range 0..=255")))
        })
        .collect()
}

fn npz_string(npz: &Npz, name: &str) -> Result<String, ReferenceError> {
    let bytes = npz_u8_from_i32(npz, name)?;
    String::from_utf8(bytes).map_err(|e| ReferenceError(format!("{name}: invalid UTF-8: {e}")))
}

// ---------------------------------------------------------------------------
// Unit & Cross-Language Parity Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::process::Command;

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len(), "slice length mismatch");
        a.iter()
            .zip(b)
            .map(|(&x, &y)| (x - y).abs())
            .fold(0.0_f32, f32::max)
    }

    #[test]
    fn ue8m0_and_quant_decoders_match_spec() {
        assert_eq!(decode_ue8m0(127), 1.0);
        assert_eq!(decode_ue8m0(128), 2.0);
        assert_eq!(decode_ue8m0(0), 2.0_f32.powi(-127));
        assert!(decode_ue8m0(255).is_nan());

        // MXFP8: 1 row x 32 cols, FP8 0x38 (=1.0), UE8M0 128 (=2.0) -> 2.0
        let mxfp8 = dequantize_mxfp8(&[0x38; 32], &[128], 1, 32).unwrap();
        assert!(mxfp8.iter().all(|&v| v == 2.0));

        // NVFP4: low nibble 0x02 (=1.0), high nibble 0x0a (=-1.0), scale 0x38 (=1.0), scale2=0.5
        let nvfp4 = dequantize_nvfp4(&[0xa2; 8], &[0x38], 0.5, 1, 16).unwrap();
        for i in 0..8 {
            assert_eq!(nvfp4[2 * i], 0.5);
            assert_eq!(nvfp4[2 * i + 1], -0.5);
        }
    }

    #[test]
    fn cross_language_python_rust_parity() {
        let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .to_path_buf();
        let script = repo_root.join("tools/reference_inkling2.py");
        let tmp_dir = std::env::temp_dir().join(format!(
            "inkling2-parity-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&tmp_dir).unwrap();
        let fixture_path = tmp_dir.join("mini_inkling2_dspark.npz");

        let status = Command::new("python3")
            .arg(&script)
            .arg("--export-parity-fixture")
            .arg(&fixture_path)
            .arg("--seed")
            .arg("42")
            .status()
            .expect("failed to launch python3");
        assert!(status.success(), "python parity fixture export failed");

        let npz = Npz::read(&fixture_path).expect("failed to load NPZ fixture");
        let _ = std::fs::remove_dir_all(&tmp_dir);

        let target = Inkling2Reference::from_npz(&npz, "target.").expect("load target");
        let dspark = DSparkReference::from_npz(&npz, &target, "dspark.").expect("load dspark");
        assert_eq!(
            target.config.layer_schedule(),
            vec![0, 1, 2, 3, 2, 3, 2, 3, 4, 5]
        );

        let prefill_tokens = npz_i32(&npz, "fixture.prefill_tokens").unwrap();
        let verify_tokens = npz_i32(&npz, "fixture.verify_tokens").unwrap();
        let followup_token = npz_i32(&npz, "fixture.followup_token").unwrap()[0];
        let anchor1 = npz_i32(&npz, "fixture.anchor1").unwrap()[0];
        let anchor2 = npz_i32(&npz, "fixture.anchor2").unwrap()[0];
        let taps = dspark.config.target_layer_ids.clone();
        let h_dim = target.config.hidden_size;

        // 1. Full prefill vs Python golden
        let mut cache = Inkling2Cache::empty(&target.config);
        let prefill_out = target
            .step_prefill(&prefill_tokens, Some(&mut cache), Some(&taps))
            .unwrap();
        let prefill_logits_err = max_abs_diff(
            &prefill_out.logits,
            &npz_f32(&npz, "golden.prefill_logits").unwrap(),
        );
        let prefill_pre_norm_err = max_abs_diff(
            &prefill_out.pre_norm,
            &npz_f32(&npz, "golden.prefill_pre_norm").unwrap(),
        );
        let prefill_norm_err = max_abs_diff(
            &prefill_out.normalized,
            &npz_f32(&npz, "golden.prefill_normalized").unwrap(),
        );

        let mut prefill_taps = Vec::with_capacity(prefill_tokens.len() * taps.len() * h_dim);
        for t in 0..prefill_tokens.len() {
            for cap in &prefill_out.captures {
                prefill_taps.extend_from_slice(&cap[t * h_dim..(t + 1) * h_dim]);
            }
        }
        let prefill_taps_err = max_abs_diff(
            &prefill_taps,
            &npz_f32(&npz, "golden.prefill_taps").unwrap(),
        );
        assert!(
            prefill_logits_err <= 1e-5,
            "prefill_logits max_abs_err={prefill_logits_err}"
        );
        assert!(
            prefill_pre_norm_err <= 1e-5,
            "prefill_pre_norm max_abs_err={prefill_pre_norm_err}"
        );
        assert!(
            prefill_norm_err <= 1e-5,
            "prefill_norm max_abs_err={prefill_norm_err}"
        );
        assert!(
            prefill_taps_err <= 1e-5,
            "prefill_taps max_abs_err={prefill_taps_err}"
        );

        // 2. Chunked prefill [3, 4, 3] and token-by-token decode == full prefill
        let mut chunk_cache = Inkling2Cache::empty(&target.config);
        let mut chunk_logits = Vec::new();
        for chunk in [
            &prefill_tokens[0..3],
            &prefill_tokens[3..7],
            &prefill_tokens[7..10],
        ] {
            let out = target
                .step_prefill(chunk, Some(&mut chunk_cache), None)
                .unwrap();
            chunk_logits.extend_from_slice(&out.logits);
        }
        assert!(max_abs_diff(&chunk_logits, &prefill_out.logits) <= 1e-5);
        assert_eq!(chunk_cache.visits.len(), cache.visits.len());
        for (a, b) in chunk_cache.visits.iter().zip(&cache.visits) {
            assert_eq!(a.offset, b.offset);
            assert_eq!(a.stored, b.stored);
            assert!(max_abs_diff(&a.k, &b.k) <= 1e-5);
            assert!(max_abs_diff(&a.v, &b.v) <= 1e-5);
            for s in 0..4 {
                assert!(max_abs_diff(&a.conv_states[s], &b.conv_states[s]) <= 1e-5);
            }
        }

        let mut seq_cache = Inkling2Cache::empty(&target.config);
        let mut seq_logits = Vec::new();
        for &tok in &prefill_tokens {
            let out = target.step_decode(tok, &mut seq_cache, None).unwrap();
            seq_logits.extend_from_slice(&out.logits);
        }
        assert!(max_abs_diff(&seq_logits, &prefill_out.logits) <= 1e-5);
        for (a, b) in seq_cache.visits.iter().zip(&cache.visits) {
            assert!(max_abs_diff(&a.k, &b.k) <= 1e-5);
            assert!(max_abs_diff(&a.v, &b.v) <= 1e-5);
            for s in 0..4 {
                assert!(max_abs_diff(&a.conv_states[s], &b.conv_states[s]) <= 1e-5);
            }
        }

        // 3. DSpark draft step 1 vs Python golden
        let mut dspark_cache = DSparkCache::empty(&dspark.config);
        let draft1 = dspark
            .draft_block(
                &target,
                anchor1,
                &prefill_taps,
                prefill_tokens.len(),
                &mut dspark_cache,
                None,
            )
            .unwrap();
        assert_eq!(
            draft1.tokens,
            npz_i32(&npz, "golden.draft1_tokens").unwrap()
        );
        let draft1_err = max_abs_diff(
            &draft1.logits,
            &npz_f32(&npz, "golden.draft1_logits").unwrap(),
        );
        assert!(draft1_err <= 1e-5, "draft1_logits max_abs_err={draft1_err}");

        // 4. Speculative verify (8 tokens) vs Python golden
        let pre_verify_cache = cache.clone();
        let (verify_out, txn) = target
            .step_speculative_verify(&verify_tokens, &mut cache, Some(&taps))
            .unwrap();
        let verify_logits_err = max_abs_diff(
            &verify_out.logits,
            &npz_f32(&npz, "golden.verify_logits").unwrap(),
        );
        let mut verify_taps = Vec::with_capacity(verify_tokens.len() * taps.len() * h_dim);
        for t in 0..verify_tokens.len() {
            for cap in &verify_out.captures {
                verify_taps.extend_from_slice(&cap[t * h_dim..(t + 1) * h_dim]);
            }
        }
        let verify_taps_err =
            max_abs_diff(&verify_taps, &npz_f32(&npz, "golden.verify_taps").unwrap());
        assert!(
            verify_logits_err <= 1e-5,
            "verify_logits max_abs_err={verify_logits_err}"
        );
        assert!(
            verify_taps_err <= 1e-5,
            "verify_taps max_abs_err={verify_taps_err}"
        );

        // 5. DSpark draft step 2 (multi-step + SWA window truncation) vs Python golden
        let draft2 = dspark
            .draft_block(
                &target,
                anchor2,
                &verify_taps[..3 * taps.len() * h_dim],
                3,
                &mut dspark_cache,
                None,
            )
            .unwrap();
        assert_eq!(
            draft2.tokens,
            npz_i32(&npz, "golden.draft2_tokens").unwrap()
        );
        let draft2_err = max_abs_diff(
            &draft2.logits,
            &npz_f32(&npz, "golden.draft2_logits").unwrap(),
        );
        assert!(draft2_err <= 1e-5, "draft2_logits max_abs_err={draft2_err}");

        // 6. Rollback for EVERY accepted in 0..=7 vs Python golden AND fresh prefix-only run
        let mut max_rb_state_err = 0.0_f32;
        let mut max_rb_followup_err = 0.0_f32;
        for accepted in 0..verify_tokens.len() {
            let mut rb_cache = cache.clone();
            target.rollback(&mut rb_cache, &txn, accepted).unwrap();

            // Fresh prefix-only reference from pre_verify_cache
            let mut prefix_cache = pre_verify_cache.clone();
            target
                .step_prefill(&verify_tokens[..=accepted], Some(&mut prefix_cache), None)
                .unwrap();

            for (v_idx, (rb_v, px_v)) in
                rb_cache.visits.iter().zip(&prefix_cache.visits).enumerate()
            {
                assert_eq!(rb_v.offset, px_v.offset);
                assert_eq!(rb_v.stored, px_v.stored);
                // Rust rollback vs Rust prefix-only
                assert!(max_abs_diff(&rb_v.k, &px_v.k) <= 1e-5);
                assert!(max_abs_diff(&rb_v.v, &px_v.v) <= 1e-5);
                for s in 0..4 {
                    assert!(max_abs_diff(&rb_v.conv_states[s], &px_v.conv_states[s]) <= 1e-5);
                }
                // Rust rollback vs Python golden
                let gk = npz_f32(&npz, &format!("golden.rb{accepted}.visit{v_idx}.k")).unwrap();
                let gv = npz_f32(&npz, &format!("golden.rb{accepted}.visit{v_idx}.v")).unwrap();
                max_rb_state_err = max_rb_state_err
                    .max(max_abs_diff(&rb_v.k, &gk))
                    .max(max_abs_diff(&rb_v.v, &gv));
                for s in 0..4 {
                    let gs = npz_f32(&npz, &format!("golden.rb{accepted}.visit{v_idx}.sconv{s}"))
                        .unwrap();
                    max_rb_state_err =
                        max_rb_state_err.max(max_abs_diff(&rb_v.conv_states[s], &gs));
                }
            }

            let rb_follow = target
                .step_decode(followup_token, &mut rb_cache, None)
                .unwrap();
            let px_follow = target
                .step_decode(followup_token, &mut prefix_cache, None)
                .unwrap();
            assert!(max_abs_diff(&rb_follow.logits, &px_follow.logits) <= 1e-5);
            let py_follow = npz_f32(&npz, &format!("golden.rb{accepted}.followup_logits")).unwrap();
            max_rb_followup_err =
                max_rb_followup_err.max(max_abs_diff(&rb_follow.logits, &py_follow));
        }

        assert!(
            max_rb_state_err <= 1e-5,
            "rollback state max_abs_err={max_rb_state_err}"
        );
        assert!(
            max_rb_followup_err <= 1e-5,
            "rollback followup logits max_abs_err={max_rb_followup_err}"
        );
        eprintln!(
            "Inkling2+DSpark Python<->Rust parity: prefill_logits={prefill_logits_err:.2e}, \
             taps={prefill_taps_err:.2e}, verify_logits={verify_logits_err:.2e}, \
             draft1={draft1_err:.2e}, draft2={draft2_err:.2e}, \
             rb_state={max_rb_state_err:.2e}, rb_followup={max_rb_followup_err:.2e}"
        );
    }

    #[test]
    fn multi_block_core_cross_pass_parity() {
        // Exercises core_end - core_start = 4 with block = 2 so MessageAttentionResidual has
        // non-empty previous_blocks (2 states -> non-trivial softmax over previous pass blocks).
        let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .to_path_buf();
        let tmp_dir = std::env::temp_dir().join(format!(
            "inkling2-multiblock-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&tmp_dir).unwrap();
        let fixture_path = tmp_dir.join("multiblock.npz");

        let py_code = format!(
            "import sys, numpy as np; sys.path.insert(0, {:?}); \
             from reference_inkling2 import build_mini_inkling2_and_dspark, Inkling2Cache, pack_inkling2_to_dict; \
             t, _ = build_mini_inkling2_and_dspark(seed=11, num_hidden_layers=8, core_start=2, core_end=6, num_passes=3, n_layers_per_attn_res_block=2); \
             toks = np.array([2, 13, 7, 19, 4, 28, 10], dtype=np.int32); \
             caps = list(range(len(t.config.layer_schedule) + 1)); \
             out = t.step_prefill(toks, Inkling2Cache.empty(t.config), capture_layer_ids=caps); \
             d = pack_inkling2_to_dict(t); d['tokens'] = toks; d['logits'] = out.logits; \
             d['caps'] = np.stack(out.captures, axis=0); \
             np.savez({:?}, **d)",
            repo_root.join("tools").to_str().unwrap(),
            fixture_path.to_str().unwrap()
        );
        let status = Command::new("python3")
            .arg("-c")
            .arg(&py_code)
            .status()
            .expect("failed to launch python3");
        assert!(status.success());

        let npz = Npz::read(&fixture_path).unwrap();
        let _ = std::fs::remove_dir_all(&tmp_dir);

        let target = Inkling2Reference::from_npz(&npz, "target.").unwrap();
        assert_eq!(target.config.layer_schedule().len(), 16);
        let tokens = npz_i32(&npz, "tokens").unwrap();
        let mut cache = Inkling2Cache::empty(&target.config);
        let cap_ids: Vec<usize> = (0..=16).collect();
        let out = target
            .step_prefill(&tokens, Some(&mut cache), Some(&cap_ids))
            .unwrap();
        let py_caps = npz_f32(&npz, "caps").unwrap();
        let cap_size = tokens.len() * target.config.hidden_size;
        let mut max_cap_err = 0.0_f32;
        for (v, cap) in out.captures.iter().enumerate() {
            let d = max_abs_diff(cap, &py_caps[v * cap_size..(v + 1) * cap_size]);
            max_cap_err = max_cap_err.max(d);
        }
        let err = max_abs_diff(&out.logits, &npz_f32(&npz, "logits").unwrap());
        eprintln!(
            "Multi-block core (16 visits) Python<->Rust parity: logits={err:.2e}, max_cap={max_cap_err:.2e}"
        );
        assert!(err <= 1e-5, "multi-block core max_abs_err={err}");
        assert!(
            max_cap_err <= 1e-5,
            "multi-block core max_cap_err={max_cap_err}"
        );
    }

    #[test]
    fn dspark_config_parses_real_hf_root_json_and_rejects_invalid_bounds() {
        let hf_json = r#"{
            "model_type": "inkling2_loop",
            "text_config": {
                "hidden_size": 2304,
                "num_hidden_layers": 24,
                "vocab_size": 201024,
                "unpadded_vocab_size": 200058,
                "final_logit_softcapping": 30.0
            },
            "mtp_config": {
                "hidden_size": 2304,
                "num_hidden_layers": 3,
                "num_attention_heads": 24,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "intermediate_size": 9216,
                "rms_norm_eps": 1e-6,
                "rope_theta": 1000000.0,
                "local_layer_ids": [0, 2],
                "sliding_window_size": 1024,
                "block_size": 8,
                "markov_rank": 256,
                "target_layer_ids": [5, 23, 41, 48]
            }
        }"#;
        let dcfg = DSparkConfig::from_json(hf_json).expect("real HF config.json must parse");
        assert_eq!(dcfg.vocab_size, 201024);
        assert_eq!(dcfg.unpadded_vocab_size, 200058);
        assert_eq!(dcfg.final_logit_softcapping, 30.0);
        assert_eq!(dcfg.target_layer_ids, vec![5, 23, 41, 48]);

        let bad_unpadded = r#"{
            "text_config": { "vocab_size": 100, "unpadded_vocab_size": 101 },
            "mtp_config": {
                "hidden_size": 16, "num_hidden_layers": 1, "num_attention_heads": 2,
                "num_key_value_heads": 1, "head_dim": 8, "intermediate_size": 32,
                "local_layer_ids": [0], "sliding_window_size": 8, "block_size": 4,
                "markov_rank": 4, "target_layer_ids": [0, 1]
            }
        }"#;
        assert!(DSparkConfig::from_json(bad_unpadded).is_err());

        let bad_target = r#"{
            "hidden_size": 16, "num_hidden_layers": 2, "vocab_size": 32,
            "unpadded_vocab_size": 40, "num_attention_heads": 2, "num_key_value_heads": 1,
            "head_dim": 8, "sliding_window_size": 6, "d_rel": 4, "rel_extent": 8,
            "sconv_kernel_size": 4, "intermediate_size": 16, "n_routed_experts": 4,
            "num_experts_per_tok": 2, "n_layers_per_attn_res_block": 2
        }"#;
        let err = Inkling2Config::from_json(bad_target).unwrap_err().0;
        assert!(
            err.contains("unpadded_vocab_size"),
            "unexpected error: {err}"
        );

        let bad_sconv = r#"{
            "hidden_size": 16, "num_hidden_layers": 2, "vocab_size": 32,
            "unpadded_vocab_size": 32, "num_attention_heads": 2, "num_key_value_heads": 1,
            "head_dim": 8, "sliding_window_size": 6, "d_rel": 4, "rel_extent": 8,
            "sconv_kernel_size": 0, "intermediate_size": 16, "n_routed_experts": 4,
            "num_experts_per_tok": 2, "n_layers_per_attn_res_block": 2
        }"#;
        let err = Inkling2Config::from_json(bad_sconv).unwrap_err().0;
        assert!(err.contains("sconv_kernel_size"), "unexpected error: {err}");
    }
}
