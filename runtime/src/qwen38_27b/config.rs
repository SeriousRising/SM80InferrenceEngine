//! Configuration, DFlash2 config parser, VRAM footprint estimator, and
//! sharded safetensors reader for `unsloth/Qwen3.8-27B-NVFP4` (+ optional
//! `z-lab/Qwen3.8-27B-DFlash2`).

use std::collections::{BTreeSet, HashMap};
use std::fs::File;
use std::io::Read;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::Value;

pub const DEFAULT_VOCAB_SIZE: usize = 248_320;
pub const DEFAULT_HIDDEN_SIZE: usize = 5_120;
pub const DEFAULT_NUM_LAYERS: usize = 64;
pub const DEFAULT_INTERMEDIATE_SIZE: usize = 17_408;
pub const DEFAULT_MAX_POSITION_EMBEDDINGS: usize = 262_144;
pub const DEFAULT_RMS_NORM_EPS: f32 = 1e-6;
pub const DEFAULT_NUM_ATTN_HEADS: usize = 24;
pub const DEFAULT_NUM_KV_HEADS: usize = 4;
pub const DEFAULT_HEAD_DIM: usize = 256;
pub const DEFAULT_ROPE_THETA: f32 = 10_000_000.0;
pub const DEFAULT_PARTIAL_ROTARY_FACTOR: f32 = 0.25;
pub const DEFAULT_LINEAR_NUM_KEY_HEADS: usize = 16;
pub const DEFAULT_LINEAR_KEY_HEAD_DIM: usize = 128;
pub const DEFAULT_LINEAR_NUM_VALUE_HEADS: usize = 48;
pub const DEFAULT_LINEAR_VALUE_HEAD_DIM: usize = 128;
pub const DEFAULT_LINEAR_CONV_KERNEL_DIM: usize = 4;
pub const DEFAULT_FULL_ATTENTION_INTERVAL: usize = 4;

pub const DFLASH2_DEFAULT_BLOCK_SIZE: usize = 8;
pub const DFLASH2_DEFAULT_SLIDING_WINDOW: usize = 2_048;
pub const DFLASH2_DEFAULT_MASK_TOKEN_ID: i32 = 248_077;
pub const DFLASH2_NUM_TAPS: usize = 5;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum LayerKind {
    LinearAttention,
    FullAttention,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Qwen38Config {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub intermediate_size: usize,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f32,
    pub tie_word_embeddings: bool,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub attn_output_gate: bool,
    pub rope_theta: f32,
    pub partial_rotary_factor: f32,
    pub linear_num_key_heads: usize,
    pub linear_key_head_dim: usize,
    pub linear_num_value_heads: usize,
    pub linear_value_head_dim: usize,
    pub linear_conv_kernel_dim: usize,
    pub full_attention_interval: usize,
    pub layer_types: Vec<LayerKind>,
    pub eos_token_ids: Vec<i32>,
}

fn json_usize(obj: &Value, key: &str) -> Option<usize> {
    obj.get(key).and_then(|v| v.as_u64()).map(|n| n as usize)
}

fn json_f32(obj: &Value, key: &str) -> Option<f32> {
    obj.get(key).and_then(|v| v.as_f64()).map(|n| n as f32)
}

fn json_bool(obj: &Value, key: &str) -> Option<bool> {
    obj.get(key).and_then(|v| v.as_bool())
}

fn parse_eos_ids(val: Option<&Value>) -> Vec<i32> {
    match val {
        Some(Value::Number(n)) => n
            .as_i64()
            .and_then(|v| i32::try_from(v).ok())
            .into_iter()
            .collect(),
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(|v| v.as_i64().and_then(|n| i32::try_from(n).ok()))
            .collect(),
        _ => Vec::new(),
    }
}

fn derive_layer_types(num_layers: usize, interval: usize) -> Vec<LayerKind> {
    let step = interval.max(1);
    (0..num_layers)
        .map(|i| {
            if (i + 1) % step == 0 {
                LayerKind::FullAttention
            } else {
                LayerKind::LinearAttention
            }
        })
        .collect()
}

impl Qwen38Config {
    /// Canonical `unsloth/Qwen3.8-27B-NVFP4` configuration (64L = 48 GDN + 16 Gated GQA).
    pub fn canonical_27b() -> Self {
        Self {
            hidden_size: DEFAULT_HIDDEN_SIZE,
            num_hidden_layers: DEFAULT_NUM_LAYERS,
            intermediate_size: DEFAULT_INTERMEDIATE_SIZE,
            vocab_size: DEFAULT_VOCAB_SIZE,
            max_position_embeddings: DEFAULT_MAX_POSITION_EMBEDDINGS,
            rms_norm_eps: DEFAULT_RMS_NORM_EPS,
            tie_word_embeddings: false,
            num_attention_heads: DEFAULT_NUM_ATTN_HEADS,
            num_key_value_heads: DEFAULT_NUM_KV_HEADS,
            head_dim: DEFAULT_HEAD_DIM,
            attn_output_gate: true,
            rope_theta: DEFAULT_ROPE_THETA,
            partial_rotary_factor: DEFAULT_PARTIAL_ROTARY_FACTOR,
            linear_num_key_heads: DEFAULT_LINEAR_NUM_KEY_HEADS,
            linear_key_head_dim: DEFAULT_LINEAR_KEY_HEAD_DIM,
            linear_num_value_heads: DEFAULT_LINEAR_NUM_VALUE_HEADS,
            linear_value_head_dim: DEFAULT_LINEAR_VALUE_HEAD_DIM,
            linear_conv_kernel_dim: DEFAULT_LINEAR_CONV_KERNEL_DIM,
            full_attention_interval: DEFAULT_FULL_ATTENTION_INTERVAL,
            layer_types: derive_layer_types(DEFAULT_NUM_LAYERS, DEFAULT_FULL_ATTENTION_INTERVAL),
            eos_token_ids: vec![248_044, 248_046],
        }
    }

    pub fn from_dir(model_dir: &Path) -> Result<Self, String> {
        let path = model_dir.join("config.json");
        let text = std::fs::read_to_string(&path)
            .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
        Self::from_json_str(&text)
            .map_err(|e| format!("failed to parse {}: {e}", path.display()))
    }

    pub fn from_json_str(text: &str) -> Result<Self, String> {
        let root: Value =
            serde_json::from_str(text).map_err(|e| format!("invalid JSON: {e}"))?;
        // Multimodal/VL checkpoints nest LLM config under `text_config`; flat checkpoints put fields at top level.
        let tc = root.get("text_config").unwrap_or(&root);
        let rope_params = tc
            .get("rope_parameters")
            .or_else(|| tc.get("rope_scaling"))
            .or_else(|| root.get("rope_parameters"));

        let hidden_size = json_usize(tc, "hidden_size").unwrap_or(DEFAULT_HIDDEN_SIZE);
        let num_hidden_layers =
            json_usize(tc, "num_hidden_layers").unwrap_or(DEFAULT_NUM_LAYERS);
        let intermediate_size =
            json_usize(tc, "intermediate_size").unwrap_or(DEFAULT_INTERMEDIATE_SIZE);
        let vocab_size = json_usize(tc, "vocab_size")
            .or_else(|| json_usize(&root, "vocab_size"))
            .unwrap_or(DEFAULT_VOCAB_SIZE);
        let max_position_embeddings = json_usize(tc, "max_position_embeddings")
            .unwrap_or(DEFAULT_MAX_POSITION_EMBEDDINGS);
        let rms_norm_eps = json_f32(tc, "rms_norm_eps").unwrap_or(DEFAULT_RMS_NORM_EPS);
        let tie_word_embeddings = json_bool(tc, "tie_word_embeddings")
            .or_else(|| json_bool(&root, "tie_word_embeddings"))
            .unwrap_or(false);
        let num_attention_heads =
            json_usize(tc, "num_attention_heads").unwrap_or(DEFAULT_NUM_ATTN_HEADS);
        let num_key_value_heads =
            json_usize(tc, "num_key_value_heads").unwrap_or(DEFAULT_NUM_KV_HEADS);
        let head_dim = json_usize(tc, "head_dim").unwrap_or(DEFAULT_HEAD_DIM);
        let attn_output_gate = json_bool(tc, "attn_output_gate").unwrap_or(true);
        let rope_theta = rope_params
            .and_then(|rp| json_f32(rp, "rope_theta"))
            .or_else(|| json_f32(tc, "rope_theta"))
            .unwrap_or(DEFAULT_ROPE_THETA);
        let partial_rotary_factor = rope_params
            .and_then(|rp| json_f32(rp, "partial_rotary_factor"))
            .or_else(|| json_f32(tc, "partial_rotary_factor"))
            .unwrap_or(DEFAULT_PARTIAL_ROTARY_FACTOR);
        let linear_num_key_heads =
            json_usize(tc, "linear_num_key_heads").unwrap_or(DEFAULT_LINEAR_NUM_KEY_HEADS);
        let linear_key_head_dim =
            json_usize(tc, "linear_key_head_dim").unwrap_or(DEFAULT_LINEAR_KEY_HEAD_DIM);
        let linear_num_value_heads =
            json_usize(tc, "linear_num_value_heads").unwrap_or(DEFAULT_LINEAR_NUM_VALUE_HEADS);
        let linear_value_head_dim =
            json_usize(tc, "linear_value_head_dim").unwrap_or(DEFAULT_LINEAR_VALUE_HEAD_DIM);
        let linear_conv_kernel_dim =
            json_usize(tc, "linear_conv_kernel_dim").unwrap_or(DEFAULT_LINEAR_CONV_KERNEL_DIM);
        let full_attention_interval =
            json_usize(tc, "full_attention_interval").unwrap_or(DEFAULT_FULL_ATTENTION_INTERVAL);

        let layer_types = match tc.get("layer_types").and_then(|v| v.as_array()) {
            Some(arr) => {
                let mut out = Vec::with_capacity(arr.len());
                for (idx, item) in arr.iter().enumerate() {
                    let s = item
                        .as_str()
                        .ok_or_else(|| format!("layer_types[{idx}] must be a string"))?;
                    match s {
                        "linear_attention" => out.push(LayerKind::LinearAttention),
                        "full_attention" => out.push(LayerKind::FullAttention),
                        other => {
                            return Err(format!("unsupported layer_types[{idx}] `{other}`"));
                        }
                    }
                }
                out
            }
            None => derive_layer_types(num_hidden_layers, full_attention_interval),
        };

        let mut eos_token_ids = parse_eos_ids(tc.get("eos_token_id"));
        if eos_token_ids.is_empty() {
            eos_token_ids = parse_eos_ids(root.get("eos_token_id"));
        }
        if eos_token_ids.is_empty() {
            eos_token_ids = vec![248_044, 248_046];
        }

        let cfg = Self {
            hidden_size,
            num_hidden_layers,
            intermediate_size,
            vocab_size,
            max_position_embeddings,
            rms_norm_eps,
            tie_word_embeddings,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            attn_output_gate,
            rope_theta,
            partial_rotary_factor,
            linear_num_key_heads,
            linear_key_head_dim,
            linear_num_value_heads,
            linear_value_head_dim,
            linear_conv_kernel_dim,
            full_attention_interval,
            layer_types,
            eos_token_ids,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.hidden_size == 0 || self.vocab_size == 0 || self.intermediate_size == 0 {
            return Err("hidden_size, vocab_size, and intermediate_size must be positive".to_owned());
        }
        if self.hidden_size % 16 != 0 || self.intermediate_size % 16 != 0 {
            return Err(format!(
                "NVFP4 requires hidden_size ({}) and intermediate_size ({}) divisible by 16",
                self.hidden_size, self.intermediate_size
            ));
        }
        if self.layer_types.len() != self.num_hidden_layers {
            return Err(format!(
                "layer_types len {} != num_hidden_layers {}",
                self.layer_types.len(),
                self.num_hidden_layers
            ));
        }
        if self.num_key_value_heads == 0
            || self.num_attention_heads % self.num_key_value_heads != 0
        {
            return Err(format!(
                "invalid GQA heads: num_attention_heads={} num_key_value_heads={}",
                self.num_attention_heads, self.num_key_value_heads
            ));
        }
        if self.linear_num_key_heads == 0
            || self.linear_num_value_heads % self.linear_num_key_heads != 0
        {
            return Err(format!(
                "invalid GDN heads: linear_num_key_heads={} linear_num_value_heads={}",
                self.linear_num_key_heads, self.linear_num_value_heads
            ));
        }
        if self.linear_conv_kernel_dim < 2 {
            return Err(format!(
                "linear_conv_kernel_dim must be >= 2, got {}",
                self.linear_conv_kernel_dim
            ));
        }
        if !self.rms_norm_eps.is_finite() || self.rms_norm_eps <= 0.0 {
            return Err(format!("invalid rms_norm_eps {}", self.rms_norm_eps));
        }
        if !self.rope_theta.is_finite() || self.rope_theta <= 0.0 {
            return Err(format!("invalid rope_theta {}", self.rope_theta));
        }
        Ok(())
    }

    pub fn num_linear_layers(&self) -> usize {
        self.layer_types
            .iter()
            .filter(|&&k| k == LayerKind::LinearAttention)
            .count()
    }

    pub fn num_full_attn_layers(&self) -> usize {
        self.layer_types
            .iter()
            .filter(|&&k| k == LayerKind::FullAttention)
            .count()
    }

    pub fn gdn_q_dim(&self) -> usize {
        self.linear_num_key_heads * self.linear_key_head_dim
    }

    pub fn gdn_k_dim(&self) -> usize {
        self.linear_num_key_heads * self.linear_key_head_dim
    }

    pub fn gdn_v_dim(&self) -> usize {
        self.linear_num_value_heads * self.linear_value_head_dim
    }

    pub fn gdn_qkv_dim(&self) -> usize {
        self.gdn_q_dim() + self.gdn_k_dim() + self.gdn_v_dim()
    }

    pub fn gqa_q_dim(&self) -> usize {
        self.num_attention_heads * self.head_dim
    }

    pub fn gqa_q_proj_out_dim(&self) -> usize {
        if self.attn_output_gate {
            2 * self.gqa_q_dim()
        } else {
            self.gqa_q_dim()
        }
    }

    pub fn gqa_kv_dim(&self) -> usize {
        self.num_key_value_heads * self.head_dim
    }

    pub fn estimate_footprint(
        &self,
        max_context: usize,
        dflash2: Option<&DFlash2Config>,
    ) -> Qwen38Footprint {
        let h = self.hidden_size;
        let inter = self.intermediate_size;
        let n_gdn = self.num_linear_layers();
        let n_gqa = self.num_full_attn_layers();
        let n_layers = self.num_hidden_layers;

        // GPU-resident BF16 embed_tokens + FP8 lm_head (+ BF16 per-row scale)
        let embed_bytes = self.vocab_size * h * 2;
        let lm_head_bytes = self.vocab_size * h + self.vocab_size * 2;

        // GDN layers: FP8 (in_proj_qkv, in_proj_z, out_proj) + BF16 (in_proj_a, in_proj_b, conv1d, norm, A_log, dt_bias, layer norms)
        let qkv_d = self.gdn_qkv_dim();
        let v_d = self.gdn_v_dim();
        let hv = self.linear_num_value_heads;
        let gdn_fp8_per_layer =
            (qkv_d * h + qkv_d * 2) + (v_d * h + v_d * 2) + (h * v_d + h * 2);
        let gdn_bf16_per_layer = (2 * hv * h
            + qkv_d * self.linear_conv_kernel_dim
            + self.linear_value_head_dim
            + 2 * hv
            + 2 * h)
            * 2;
        let gdn_weight_bytes = n_gdn * (gdn_fp8_per_layer + gdn_bf16_per_layer);

        // Full Gated GQA layers: FP8 (q_proj, k_proj, v_proj, o_proj) + BF16 (q_norm, k_norm, layer norms)
        let q_out = self.gqa_q_proj_out_dim();
        let q_d = self.gqa_q_dim();
        let kv_d = self.gqa_kv_dim();
        let gqa_fp8_per_layer =
            (q_out * h + q_out * 2) + 2 * (kv_d * h + kv_d * 2) + (h * q_d + h * 2);
        let gqa_bf16_per_layer = (2 * self.head_dim + 2 * h) * 2;
        let gqa_weight_bytes = n_gqa * (gqa_fp8_per_layer + gqa_bf16_per_layer);

        // NVFP4 dense MLP: packed u8 (0.5 B/elem) + F8_E4M3 block-16 scale (1/16 B/elem) = 9/16 B/elem
        let nvfp4_mat = |n: usize, k: usize| n * (k / 2) + n * (k / 16);
        let mlp_per_layer = 2 * nvfp4_mat(inter, h) + nvfp4_mat(h, inter);
        let mlp_nvfp4_bytes = n_layers * mlp_per_layer;

        // GDN recurrent state: conv_state [qkv_d, K-1] BF16 + ssm_state [hv, dv, dk] FP32
        // When DFlash2 is enabled, keep block_size snapshot slots for zero-replay rollback!
        let snap_mult = match dflash2 {
            Some(df) => 1 + df.block_size,
            None => 1,
        };
        let gdn_state_per_layer = qkv_d * (self.linear_conv_kernel_dim - 1) * 2
            + hv * self.linear_value_head_dim * self.linear_key_head_dim * 4;
        let gdn_state_bytes = n_gdn * gdn_state_per_layer * snap_mult;

        // GQA BF16 KV cache: K + V = 2 * kv_d * 2 B/tok per full-attention layer
        let kv_cache_bytes = n_gqa * max_context * 2 * kv_d * 2;

        // Optional DFlash2 W4G32 drafter + W4G32 draft lm_head + SWA ring KV
        let dflash2_weight_bytes = dflash2
            .map(|df| df.estimate_w4g32_vram_bytes(self.vocab_size))
            .unwrap_or(0);

        // Prefill/decode scratch, dequant workspace (max FP8 weight [12288, 5120] BF16 = 120 MiB), cuBLASLt workspace, CUDA context overhead
        let runtime_scratch_bytes = 1024usize * 1024 * 1024; // 1.00 GiB conservative

        let total_vram_bytes = embed_bytes
            + lm_head_bytes
            + gdn_weight_bytes
            + gqa_weight_bytes
            + mlp_nvfp4_bytes
            + gdn_state_bytes
            + kv_cache_bytes
            + dflash2_weight_bytes
            + runtime_scratch_bytes;

        let gib = 1024usize * 1024 * 1024;
        Qwen38Footprint {
            embed_bytes,
            lm_head_bytes,
            gdn_weight_bytes,
            gqa_weight_bytes,
            mlp_nvfp4_bytes,
            gdn_state_bytes,
            kv_cache_bytes,
            dflash2_weight_bytes,
            runtime_scratch_bytes,
            total_vram_bytes,
            fits_24gib: total_vram_bytes <= 24 * gib,
            fits_32gib: total_vram_bytes <= 32 * gib,
            fits_64gib_cmp170hx: total_vram_bytes <= 64 * gib,
            fits_80gib_a100: total_vram_bytes <= 80 * gib,
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct Qwen38Footprint {
    pub embed_bytes: usize,
    pub lm_head_bytes: usize,
    pub gdn_weight_bytes: usize,
    pub gqa_weight_bytes: usize,
    pub mlp_nvfp4_bytes: usize,
    pub gdn_state_bytes: usize,
    pub kv_cache_bytes: usize,
    pub dflash2_weight_bytes: usize,
    pub runtime_scratch_bytes: usize,
    pub total_vram_bytes: usize,
    pub fits_24gib: bool,
    pub fits_32gib: bool,
    pub fits_64gib_cmp170hx: bool,
    pub fits_80gib_a100: bool,
}

// ---------------------------------------------------------------------------
// Optional `z-lab/Qwen3.8-27B-DFlash2` Drafter Configuration
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DFlash2Config {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub intermediate_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub sliding_window: usize,
    pub block_size: usize,
    pub target_layer_ids: [usize; DFLASH2_NUM_TAPS],
    pub mask_token_id: i32,
    pub conv_kernel_size: usize,
    pub conv_group_size: usize,
    pub is_causal: bool,
}

impl DFlash2Config {
    pub fn canonical_qwen38_27b() -> Self {
        Self {
            hidden_size: DEFAULT_HIDDEN_SIZE,
            num_hidden_layers: 5,
            intermediate_size: DEFAULT_INTERMEDIATE_SIZE,
            num_attention_heads: 32,
            num_key_value_heads: 8,
            head_dim: 128,
            rms_norm_eps: DEFAULT_RMS_NORM_EPS,
            rope_theta: DEFAULT_ROPE_THETA,
            sliding_window: DFLASH2_DEFAULT_SLIDING_WINDOW,
            block_size: DFLASH2_DEFAULT_BLOCK_SIZE,
            target_layer_ids: [1, 16, 31, 46, 61],
            mask_token_id: DFLASH2_DEFAULT_MASK_TOKEN_ID,
            conv_kernel_size: 2,
            conv_group_size: 16,
            is_causal: false,
        }
    }

    pub fn from_dir(dflash2_dir: &Path) -> Result<Self, String> {
        let path = dflash2_dir.join("config.json");
        let text = std::fs::read_to_string(&path)
            .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
        Self::from_json_str(&text)
            .map_err(|e| format!("failed to parse {}: {e}", path.display()))
    }

    pub fn from_json_str(text: &str) -> Result<Self, String> {
        let root: Value =
            serde_json::from_str(text).map_err(|e| format!("invalid JSON: {e}"))?;
        let df = root.get("dflash_config").unwrap_or(&root);
        let rope_params = root
            .get("rope_parameters")
            .or_else(|| root.get("rope_scaling"));

        let hidden_size = json_usize(&root, "hidden_size").unwrap_or(DEFAULT_HIDDEN_SIZE);
        let num_hidden_layers = json_usize(&root, "num_hidden_layers").unwrap_or(5);
        let intermediate_size =
            json_usize(&root, "intermediate_size").unwrap_or(DEFAULT_INTERMEDIATE_SIZE);
        let num_attention_heads = json_usize(&root, "num_attention_heads").unwrap_or(32);
        let num_key_value_heads = json_usize(&root, "num_key_value_heads").unwrap_or(8);
        let head_dim = json_usize(&root, "head_dim")
            .unwrap_or_else(|| hidden_size / num_attention_heads.max(1));
        let rms_norm_eps = json_f32(&root, "rms_norm_eps").unwrap_or(DEFAULT_RMS_NORM_EPS);
        let rope_theta = rope_params
            .and_then(|rp| json_f32(rp, "rope_theta"))
            .or_else(|| json_f32(&root, "rope_theta"))
            .unwrap_or(DEFAULT_ROPE_THETA);
        let sliding_window = json_usize(&root, "sliding_window")
            .or_else(|| json_usize(df, "sliding_window"))
            .unwrap_or(DFLASH2_DEFAULT_SLIDING_WINDOW);
        let block_size = json_usize(df, "block_size")
            .or_else(|| json_usize(&root, "block_size"))
            .unwrap_or(DFLASH2_DEFAULT_BLOCK_SIZE);
        let mask_token_id = df
            .get("mask_token_id")
            .or_else(|| root.get("mask_token_id"))
            .and_then(|v| v.as_i64())
            .and_then(|v| i32::try_from(v).ok())
            .unwrap_or(DFLASH2_DEFAULT_MASK_TOKEN_ID);
        let conv_kernel_size = json_usize(df, "conv_kernel_size")
            .or_else(|| json_usize(&root, "conv_kernel_size"))
            .unwrap_or(2);
        let conv_group_size = json_usize(df, "conv_group_size")
            .or_else(|| json_usize(&root, "conv_group_size"))
            .unwrap_or(16);
        let is_causal = json_bool(df, "is_causal")
            .or_else(|| json_bool(&root, "is_causal"))
            .unwrap_or(false);

        let raw_taps = df
            .get("target_layer_ids")
            .or_else(|| root.get("target_layer_ids"))
            .and_then(|v| v.as_array())
            .ok_or_else(|| "dflash_config.target_layer_ids missing or not array".to_owned())?;
        if raw_taps.len() != DFLASH2_NUM_TAPS {
            return Err(format!(
                "dflash_config.target_layer_ids must have length {DFLASH2_NUM_TAPS}, got {}",
                raw_taps.len()
            ));
        }
        let mut target_layer_ids = [0usize; DFLASH2_NUM_TAPS];
        for (i, item) in raw_taps.iter().enumerate() {
            target_layer_ids[i] = item
                .as_u64()
                .ok_or_else(|| format!("target_layer_ids[{i}] must be unsigned int"))?
                as usize;
        }

        let cfg = Self {
            hidden_size,
            num_hidden_layers,
            intermediate_size,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            rms_norm_eps,
            rope_theta,
            sliding_window,
            block_size,
            target_layer_ids,
            mask_token_id,
            conv_kernel_size,
            conv_group_size,
            is_causal,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.hidden_size == 0 || self.num_hidden_layers == 0 || self.intermediate_size == 0 {
            return Err("dflash2 hidden_size, num_hidden_layers, intermediate_size must be positive".to_owned());
        }
        if self.hidden_size % 32 != 0 || self.intermediate_size % 32 != 0 {
            return Err(format!(
                "W4G32 requires dflash2 hidden_size ({}) and intermediate_size ({}) divisible by 32",
                self.hidden_size, self.intermediate_size
            ));
        }
        if self.block_size != DFLASH2_DEFAULT_BLOCK_SIZE {
            return Err(format!(
                "expected dflash2 block_size={DFLASH2_DEFAULT_BLOCK_SIZE}, got {}",
                self.block_size
            ));
        }
        if self.num_key_value_heads == 0
            || self.num_attention_heads % self.num_key_value_heads != 0
        {
            return Err(format!(
                "invalid dflash2 GQA heads: {}/{}",
                self.num_attention_heads, self.num_key_value_heads
            ));
        }
        if self.sliding_window == 0 {
            return Err("dflash2 sliding_window must be positive".to_owned());
        }
        Ok(())
    }

    pub fn validate_against(&self, target: &Qwen38Config) -> Result<(), String> {
        self.validate()?;
        if self.hidden_size != target.hidden_size {
            return Err(format!(
                "dflash2 hidden_size {} != target hidden_size {}",
                self.hidden_size, target.hidden_size
            ));
        }
        for &lid in &self.target_layer_ids {
            if lid >= target.num_hidden_layers {
                return Err(format!(
                    "dflash2 target_layer_id {lid} >= target num_hidden_layers {}",
                    target.num_hidden_layers
                ));
            }
        }
        Ok(())
    }

    pub fn q_dim(&self) -> usize {
        self.num_attention_heads * self.head_dim
    }

    pub fn kv_dim(&self) -> usize {
        self.num_key_value_heads * self.head_dim
    }

    pub fn conv_coef_dim(&self) -> usize {
        2 * self.conv_kernel_size * (self.hidden_size / self.conv_group_size.max(1))
    }

    pub fn estimate_w4g32_vram_bytes(&self, target_vocab_size: usize) -> usize {
        let w4g32 = |n: usize, k: usize| n * (k / 2) + n * (k / 32) * 2;
        let h = self.hidden_size;
        let inter = self.intermediate_size;
        let q_d = self.q_dim();
        let kv_d = self.kv_dim();
        let fc = w4g32(h, DFLASH2_NUM_TAPS * h);
        let per_layer = w4g32(q_d, h)
            + 2 * w4g32(kv_d, h)
            + w4g32(h, q_d)
            + 2 * w4g32(inter, h)
            + w4g32(h, inter)
            + 2 * (self.conv_coef_dim() * h * 2 + 2 * self.conv_kernel_size * h * 2)
            + (2 * h + 2 * self.head_dim) * 2;
        let draft_lm_head = w4g32(target_vocab_size, h);
        // SWA ring KV cache per layer: K + V [window, kv_heads, head_dim] BF16
        let ring_kv = self.num_hidden_layers * 2 * self.sliding_window * kv_d * 2;
        fc + self.num_hidden_layers * per_layer + draft_lm_head + ring_kv + 2 * h * 2
    }
}

// ---------------------------------------------------------------------------
// Numeric conversion helpers (IEEE BF16 <-> F32)
// ---------------------------------------------------------------------------

#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[inline]
pub fn f32_to_bf16_rn(v: f32) -> u16 {
    let bits = v.to_bits();
    if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
        // Preserve NaN as quiet NaN
        return ((bits >> 16) | 0x0040) as u16;
    }
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7FFF + lsb;
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

// ---------------------------------------------------------------------------
// Sharded Safetensors Reader (`model.safetensors` and `model-*.safetensors`)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct TensorMeta {
    pub shard_idx: usize,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data_offset: u64,
    pub byte_len: usize,
}

impl TensorMeta {
    pub fn numel(&self) -> usize {
        self.shape.iter().copied().product()
    }
}

pub struct ShardedSafetensors {
    pub shard_paths: Vec<PathBuf>,
    pub tensors: HashMap<String, TensorMeta>,
    shard_files: Vec<File>,
}

impl ShardedSafetensors {
    /// Opens single (`model.safetensors`) or sharded (`model-*.safetensors`) checkpoints,
    /// honouring `model.safetensors.index.json` when present.
    pub fn open(model_dir: &Path) -> Result<Self, String> {
        let mut shard_paths: Vec<PathBuf> = Vec::new();
        let index_path = model_dir.join("model.safetensors.index.json");
        if index_path.is_file() {
            let text = std::fs::read_to_string(&index_path)
                .map_err(|e| format!("read {}: {e}", index_path.display()))?;
            let root: Value = serde_json::from_str(&text)
                .map_err(|e| format!("parse {}: {e}", index_path.display()))?;
            if let Some(wmap) = root.get("weight_map").and_then(|v| v.as_object()) {
                let mut unique = BTreeSet::new();
                for fname in wmap.values().filter_map(|v| v.as_str()) {
                    unique.insert(model_dir.join(fname));
                }
                shard_paths.extend(unique);
            }
        }
        if shard_paths.is_empty() {
            let single = model_dir.join("model.safetensors");
            if single.is_file() {
                shard_paths.push(single);
            } else {
                let mut found: Vec<PathBuf> = std::fs::read_dir(model_dir)
                    .map_err(|e| format!("read_dir {}: {e}", model_dir.display()))?
                    .filter_map(|e| e.ok().map(|x| x.path()))
                    .filter(|p| {
                        p.file_name()
                            .and_then(|n| n.to_str())
                            .is_some_and(|n| {
                                (n.starts_with("model-") || n.starts_with("consolidated-"))
                                    && n.ends_with(".safetensors")
                            })
                    })
                    .collect();
                if found.is_empty() {
                    // Fallback: any `.safetensors` file in the directory
                    found = std::fs::read_dir(model_dir)
                        .map_err(|e| format!("read_dir {}: {e}", model_dir.display()))?
                        .filter_map(|e| e.ok().map(|x| x.path()))
                        .filter(|p| {
                            p.extension()
                                .and_then(|e| e.to_str())
                                .is_some_and(|e| e == "safetensors")
                        })
                        .collect();
                }
                found.sort();
                shard_paths = found;
            }
        }
        if shard_paths.is_empty() {
            return Err(format!(
                "no model.safetensors or model-*.safetensors found in {}",
                model_dir.display()
            ));
        }

        let mut tensors = HashMap::new();
        let mut shard_files = Vec::with_capacity(shard_paths.len());
        for (shard_idx, path) in shard_paths.iter().enumerate() {
            let mut f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
            let mut len_buf = [0u8; 8];
            f.read_exact(&mut len_buf)
                .map_err(|e| format!("read header len {}: {e}", path.display()))?;
            let hdr_len = u64::from_le_bytes(len_buf);
            let mut hdr_bytes = vec![0u8; hdr_len as usize];
            f.read_exact(&mut hdr_bytes)
                .map_err(|e| format!("read header {}: {e}", path.display()))?;
            let root: Value = serde_json::from_slice(&hdr_bytes)
                .map_err(|e| format!("parse header {}: {e}", path.display()))?;
            let obj = root
                .as_object()
                .ok_or_else(|| format!("safetensors header not object in {}", path.display()))?;
            let base = 8 + hdr_len;
            for (name, val) in obj {
                if name == "__metadata__" {
                    continue;
                }
                let dtype = val
                    .get("dtype")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| format!("missing dtype for {name}"))?
                    .to_owned();
                let shape: Vec<usize> = val
                    .get("shape")
                    .and_then(|v| v.as_array())
                    .ok_or_else(|| format!("missing shape for {name}"))?
                    .iter()
                    .map(|v| v.as_u64().unwrap_or(0) as usize)
                    .collect();
                let offs = val
                    .get("data_offsets")
                    .and_then(|v| v.as_array())
                    .ok_or_else(|| format!("missing data_offsets for {name}"))?;
                if offs.len() != 2 {
                    return Err(format!("invalid data_offsets for {name}"));
                }
                let o0 = offs[0].as_u64().unwrap_or(0);
                let o1 = offs[1].as_u64().unwrap_or(0);
                if o1 < o0 {
                    return Err(format!("negative data_offsets range for {name}"));
                }
                tensors.insert(
                    name.clone(),
                    TensorMeta {
                        shard_idx,
                        dtype,
                        shape,
                        data_offset: base + o0,
                        byte_len: (o1 - o0) as usize,
                    },
                );
            }
            shard_files.push(f);
        }

        Ok(Self {
            shard_paths,
            tensors,
            shard_files,
        })
    }

    pub fn open_file(path: &Path) -> Result<Self, String> {
        let mut f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let mut len_buf = [0u8; 8];
        f.read_exact(&mut len_buf)
            .map_err(|e| format!("read header len {}: {e}", path.display()))?;
        let hdr_len = u64::from_le_bytes(len_buf);
        let mut hdr_bytes = vec![0u8; hdr_len as usize];
        f.read_exact(&mut hdr_bytes)
            .map_err(|e| format!("read header {}: {e}", path.display()))?;
        let root: Value = serde_json::from_slice(&hdr_bytes)
            .map_err(|e| format!("parse header {}: {e}", path.display()))?;
        let obj = root
            .as_object()
            .ok_or_else(|| format!("safetensors header not object in {}", path.display()))?;
        let base = 8 + hdr_len;
        let mut tensors = HashMap::new();
        for (name, val) in obj {
            if name == "__metadata__" {
                continue;
            }
            let dtype = val
                .get("dtype")
                .and_then(|v| v.as_str())
                .ok_or_else(|| format!("missing dtype for {name}"))?
                .to_owned();
            let shape: Vec<usize> = val
                .get("shape")
                .and_then(|v| v.as_array())
                .ok_or_else(|| format!("missing shape for {name}"))?
                .iter()
                .map(|v| v.as_u64().unwrap_or(0) as usize)
                .collect();
            let offs = val
                .get("data_offsets")
                .and_then(|v| v.as_array())
                .ok_or_else(|| format!("missing data_offsets for {name}"))?;
            if offs.len() != 2 {
                return Err(format!("invalid data_offsets for {name}"));
            }
            let o0 = offs[0].as_u64().unwrap_or(0);
            let o1 = offs[1].as_u64().unwrap_or(0);
            if o1 < o0 {
                return Err(format!("negative data_offsets range for {name}"));
            }
            tensors.insert(
                name.clone(),
                TensorMeta {
                    shard_idx: 0,
                    dtype,
                    shape,
                    data_offset: base + o0,
                    byte_len: (o1 - o0) as usize,
                },
            );
        }
        Ok(Self {
            shard_paths: vec![path.to_path_buf()],
            tensors,
            shard_files: vec![f],
        })
    }

    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn meta(&self, name: &str) -> Result<&TensorMeta, String> {
        self.tensors
            .get(name)
            .ok_or_else(|| format!("missing tensor `{name}` in checkpoint"))
    }

    pub fn resolve_first(&self, candidates: &[String]) -> Result<String, String> {
        for c in candidates {
            if self.tensors.contains_key(c) {
                return Ok(c.clone());
            }
        }
        Err(format!(
            "none of candidate tensors found in checkpoint: {candidates:?}"
        ))
    }

    pub fn read_raw_into(
        &self,
        name: &str,
        expected_dtypes: Option<&[&str]>,
        dst: &mut [u8],
    ) -> Result<TensorMeta, String> {
        let meta = self.meta(name)?.clone();
        if let Some(allowed) = expected_dtypes
            && !allowed.iter().any(|&dt| dt == meta.dtype)
        {
            return Err(format!(
                "expected dtype in {allowed:?} for {name}, got {}",
                meta.dtype
            ));
        }
        if dst.len() != meta.byte_len {
            return Err(format!(
                "buffer len {} != tensor byte_len {} for {name}",
                dst.len(),
                meta.byte_len
            ));
        }
        self.shard_files[meta.shard_idx]
            .read_exact_at(dst, meta.data_offset)
            .map_err(|e| format!("pread {name}: {e}"))?;
        Ok(meta)
    }

    pub fn read_raw(&self, name: &str) -> Result<(TensorMeta, Vec<u8>), String> {
        let meta = self.meta(name)?.clone();
        let mut buf = vec![0u8; meta.byte_len];
        self.shard_files[meta.shard_idx]
            .read_exact_at(&mut buf, meta.data_offset)
            .map_err(|e| format!("pread {name}: {e}"))?;
        Ok((meta, buf))
    }

    pub fn read_u8_or_fp8(&self, name: &str) -> Result<(TensorMeta, Vec<u8>), String> {
        let (meta, bytes) = self.read_raw(name)?;
        if meta.dtype != "U8" && meta.dtype != "F8_E4M3" {
            return Err(format!(
                "expected U8 or F8_E4M3 for {name}, got {}",
                meta.dtype
            ));
        }
        Ok((meta, bytes))
    }

    pub fn read_bf16_u16(&self, name: &str) -> Result<(TensorMeta, Vec<u16>), String> {
        let (meta, bytes) = self.read_raw(name)?;
        if meta.dtype != "BF16" {
            return Err(format!("expected BF16 for {name}, got {}", meta.dtype));
        }
        let mut out = vec![0u16; bytes.len() / 2];
        for (i, ch) in bytes.chunks_exact(2).enumerate() {
            out[i] = u16::from_le_bytes([ch[0], ch[1]]);
        }
        Ok((meta, out))
    }

    pub fn read_f16_u16(&self, name: &str) -> Result<(TensorMeta, Vec<u16>), String> {
        let (meta, bytes) = self.read_raw(name)?;
        if meta.dtype != "F16" {
            return Err(format!("expected F16 for {name}, got {}", meta.dtype));
        }
        let mut out = vec![0u16; bytes.len() / 2];
        for (i, ch) in bytes.chunks_exact(2).enumerate() {
            out[i] = u16::from_le_bytes([ch[0], ch[1]]);
        }
        Ok((meta, out))
    }

    /// Reads a BF16 tensor directly or converts an F32 tensor into BF16 `Vec<u16>`.
    pub fn read_bf16_flex(&self, name: &str) -> Result<(TensorMeta, Vec<u16>), String> {
        let (meta, bytes) = self.read_raw(name)?;
        match meta.dtype.as_str() {
            "BF16" => {
                let mut out = vec![0u16; bytes.len() / 2];
                for (i, ch) in bytes.chunks_exact(2).enumerate() {
                    out[i] = u16::from_le_bytes([ch[0], ch[1]]);
                }
                Ok((meta, out))
            }
            "F32" => {
                let mut out = vec![0u16; bytes.len() / 4];
                for (i, ch) in bytes.chunks_exact(4).enumerate() {
                    let v = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                    out[i] = f32_to_bf16_rn(v);
                }
                Ok((meta, out))
            }
            other => Err(format!("expected BF16 or F32 for {name}, got {other}")),
        }
    }

    /// Reads an F32 tensor directly or converts a BF16 tensor into `Vec<f32>`.
    pub fn read_f32_flex(&self, name: &str) -> Result<(TensorMeta, Vec<f32>), String> {
        let (meta, bytes) = self.read_raw(name)?;
        match meta.dtype.as_str() {
            "F32" => {
                let mut out = vec![0f32; bytes.len() / 4];
                for (i, ch) in bytes.chunks_exact(4).enumerate() {
                    out[i] = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                }
                Ok((meta, out))
            }
            "BF16" => {
                let mut out = vec![0f32; bytes.len() / 2];
                for (i, ch) in bytes.chunks_exact(2).enumerate() {
                    out[i] = bf16_to_f32(u16::from_le_bytes([ch[0], ch[1]]));
                }
                Ok((meta, out))
            }
            other => Err(format!("expected F32 or BF16 for {name}, got {other}")),
        }
    }

    pub fn read_f32_scalar(&self, name: &str) -> Result<f32, String> {
        let (meta, vals) = self.read_f32_flex(name)?;
        if vals.len() != 1 {
            return Err(format!(
                "expected scalar (1 element) for {name}, got shape {:?} ({} elems)",
                meta.shape,
                vals.len()
            ));
        }
        Ok(vals[0])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(prefix: &str) -> PathBuf {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "sm80_qwen38_test_{prefix}_{}_{seq}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_safetensors(path: &Path, entries: &[(&str, &str, &[usize], &[u8])]) {
        let mut header = serde_json::Map::new();
        let mut payload = Vec::new();
        for &(name, dtype, shape, data) in entries {
            let start = payload.len();
            payload.extend_from_slice(data);
            let end = payload.len();
            header.insert(
                name.to_owned(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [start, end],
                }),
            );
        }
        let hdr_bytes = serde_json::to_vec(&Value::Object(header)).unwrap();
        let mut f = File::create(path).unwrap();
        f.write_all(&(hdr_bytes.len() as u64).to_le_bytes())
            .unwrap();
        f.write_all(&hdr_bytes).unwrap();
        f.write_all(&payload).unwrap();
    }

    #[test]
    fn canonical_27b_config_and_footprint_fit_single_64gib_card() {
        let cfg = Qwen38Config::canonical_27b();
        cfg.validate().unwrap();
        assert_eq!(cfg.num_linear_layers(), 48);
        assert_eq!(cfg.num_full_attn_layers(), 16);
        assert_eq!(cfg.gdn_qkv_dim(), 10_240);
        assert_eq!(cfg.gqa_q_proj_out_dim(), 12_288);

        let df = DFlash2Config::canonical_qwen38_27b();
        df.validate_against(&cfg).unwrap();

        let fp = cfg.estimate_footprint(131_072, Some(&df));
        assert!(
            fp.fits_64gib_cmp170hx,
            "expected 27B-NVFP4 + DFlash2 + 128k ctx to fit 64 GiB, got {:.2} GiB",
            fp.total_vram_bytes as f64 / 1073741824.0
        );
        assert!(fp.mlp_nvfp4_bytes > 8 * 1024 * 1024 * 1024);
        assert!(fp.dflash2_weight_bytes > 0);
    }

    #[test]
    fn parse_hf_nested_text_config_and_dflash_config() {
        let raw = r#"{
            "model_type": "qwen3_5",
            "text_config": {
                "hidden_size": 5120,
                "num_hidden_layers": 64,
                "intermediate_size": 17408,
                "vocab_size": 248320,
                "num_attention_heads": 24,
                "num_key_value_heads": 4,
                "head_dim": 256,
                "attn_output_gate": true,
                "full_attention_interval": 4,
                "rope_parameters": {
                    "rope_theta": 10000000.0,
                    "partial_rotary_factor": 0.25
                },
                "eos_token_id": [248044, 248046]
            }
        }"#;
        let cfg = Qwen38Config::from_json_str(raw).unwrap();
        assert_eq!(cfg.hidden_size, 5120);
        assert_eq!(cfg.num_linear_layers(), 48);
        assert_eq!(cfg.num_full_attn_layers(), 16);
        assert_eq!(cfg.layer_types[0], LayerKind::LinearAttention);
        assert_eq!(cfg.layer_types[3], LayerKind::FullAttention);
        assert_eq!(cfg.eos_token_ids, vec![248044, 248046]);

        let df_raw = r#"{
            "hidden_size": 5120,
            "num_hidden_layers": 5,
            "intermediate_size": 17408,
            "num_attention_heads": 40,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "sliding_window": 2048,
            "dflash_config": {
                "target_layer_ids": [1, 16, 31, 46, 61],
                "mask_token_id": 248077,
                "block_size": 8
            }
        }"#;
        let df = DFlash2Config::from_json_str(df_raw).unwrap();
        df.validate_against(&cfg).unwrap();
        assert_eq!(df.target_layer_ids, [1, 16, 31, 46, 61]);
        assert_eq!(df.mask_token_id, 248077);
    }

    #[test]
    fn sharded_safetensors_reads_all_required_dtypes() {
        let dir = temp_dir("shards");
        let fp8_bytes = [0x38u8, 0x40, 0x44, 0x48];
        let u8_bytes = [0x12u8, 0x34];
        let bf16_bytes: Vec<u8> = [f32_to_bf16_rn(1.5), f32_to_bf16_rn(-2.0)]
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .collect();
        let f32_bytes: Vec<u8> = [125.0f32].into_iter().flat_map(f32::to_le_bytes).collect();

        write_safetensors(
            &dir.join("model-00001-of-00002.safetensors"),
            &[
                ("w_fp8", "F8_E4M3", &[2, 2], &fp8_bytes),
                ("w_u8", "U8", &[1, 2], &u8_bytes),
            ],
        );
        write_safetensors(
            &dir.join("model-00002-of-00002.safetensors"),
            &[
                ("a_log_bf16", "BF16", &[2], &bf16_bytes),
                ("gscale", "F32", &[1], &f32_bytes),
            ],
        );

        let reader = ShardedSafetensors::open(&dir).unwrap();
        assert_eq!(reader.shard_paths.len(), 2);
        let (_, r_fp8) = reader.read_u8_or_fp8("w_fp8").unwrap();
        assert_eq!(r_fp8, fp8_bytes);
        let (_, r_u8) = reader.read_u8_or_fp8("w_u8").unwrap();
        assert_eq!(r_u8, u8_bytes);
        let (_, r_f32) = reader.read_f32_flex("a_log_bf16").unwrap();
        assert_eq!(r_f32, vec![1.5, -2.0]);
        assert_eq!(reader.read_f32_scalar("gscale").unwrap(), 125.0);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
