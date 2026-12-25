//! Configuration, DFlash-2 config parser, Vision config parser, and VRAM footprint estimator
//! for `meta-models/Muse-Glimmer-1.5-30B-NVFP4` (+ `-NVFP4-assistant`).

use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::Value;

pub use crate::qwen38_27b::config::{ShardedSafetensors, TensorMeta};

pub const DEFAULT_VOCAB_SIZE: usize = 202_048;
pub const DEFAULT_HIDDEN_SIZE: usize = 6_656;
pub const DEFAULT_INTERMEDIATE_SIZE: usize = 19_968;
pub const DEFAULT_NUM_LAYERS: usize = 52;
pub const DEFAULT_NUM_ATTN_HEADS: usize = 32;
pub const DEFAULT_NUM_KV_HEADS: usize = 2;
pub const DEFAULT_HEAD_DIM: usize = 128;
pub const DEFAULT_SLIDING_WINDOW: usize = 2_048;
pub const DEFAULT_RMS_NORM_EPS: f32 = 1e-5;
pub const DEFAULT_POST_NORM_EPS: f32 = 1e-8;
pub const DEFAULT_ROPE_THETA: f32 = 500_000.0;
pub const DEFAULT_QK_SCALE_FACTOR: f32 = 3.87;
pub const DEFAULT_OUTPUT_MULTIPLIER: f32 = 0.196_116_135_138_184_04;
pub const DEFAULT_FINAL_LOGIT_SOFTCAPPING: f32 = 20.0;
pub const DEFAULT_MAX_POSITION_EMBEDDINGS: usize = 1_048_576;

pub const DEFAULT_BOS_TOKEN_ID: i32 = 200_000;
pub const DEFAULT_EOS_TOKEN_ID: i32 = 200_001;
pub const DEFAULT_EOM_TOKEN_ID: i32 = 200_007;
pub const DEFAULT_EOT_TOKEN_ID: i32 = 200_008;
pub const DEFAULT_START_TOKEN_ID: i32 = 200_022;
pub const DEFAULT_MESSAGE_TOKEN_ID: i32 = 200_023;
pub const DEFAULT_IMAGE_START_ID: i32 = 200_080;
pub const DEFAULT_IMAGE_END_ID: i32 = 200_081;
pub const DEFAULT_VIDEO_TOKEN_ID: i32 = 200_091;
pub const DEFAULT_IMAGE_TOKEN_ID: i32 = 200_092;

pub const DFLASH2_BLOCK_SIZE: usize = 16;
pub const DFLASH2_NUM_TAPS: usize = 5;
pub const DFLASH2_DEFAULT_MASK_TOKEN_ID: i32 = 201_818;

pub const PULI_TERNARY_FORMAT: &str = "glimmer-ternary-v1";

/// Returns true if `model_dir` contains a Loyal Puli 1.5 `glimmer-ternary-v1` packed checkpoint.
pub fn is_puli_ternary_dir(model_dir: &Path) -> bool {
    let pack_path = model_dir.join("pack.json");
    let Ok(raw) = std::fs::read_to_string(&pack_path) else {
        return false;
    };
    let Ok(val) = serde_json::from_str::<Value>(&raw) else {
        return false;
    };
    val.get("format").and_then(Value::as_str) == Some(PULI_TERNARY_FORMAT)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum MuseLayerKind {
    SlidingAttention,
    FullAttention,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum MuseVisionLayerKind {
    WindowAttention,
    FullAttention,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MuseVisionConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub head_dim: usize,
    pub patch_size: usize,
    pub patch_temporal: usize,
    pub merge_size: usize,
    pub pos_emb_height: usize,
    pub pos_emb_width: usize,
    pub layer_norm_eps: f32,
    pub rope_theta: f32,
    pub use_ij_pos_encoding: bool,
    pub max_image_tokens: usize,
    pub out_hidden_size: usize,
    pub projector_hidden_size: usize,
    pub layer_types: Vec<MuseVisionLayerKind>,
}

impl Default for MuseVisionConfig {
    fn default() -> Self {
        let mut layer_types = Vec::with_capacity(50);
        for i in 0..50 {
            if (i + 1) % 4 == 0 || i == 49 {
                layer_types.push(MuseVisionLayerKind::FullAttention);
            } else {
                layer_types.push(MuseVisionLayerKind::WindowAttention);
            }
        }
        Self {
            hidden_size: 1_536,
            intermediate_size: 8_960,
            num_hidden_layers: 50,
            num_attention_heads: 16,
            head_dim: 96,
            patch_size: 14,
            patch_temporal: 2,
            merge_size: 2,
            pos_emb_height: 32,
            pos_emb_width: 32,
            layer_norm_eps: 1e-5,
            rope_theta: 10_000.0,
            use_ij_pos_encoding: true,
            max_image_tokens: 4_096,
            out_hidden_size: 6_144,
            projector_hidden_size: 4_096,
            layer_types,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MuseGlimmerConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub sliding_window: usize,
    pub rms_norm_eps: f32,
    pub post_norm_eps: f32,
    pub rope_theta: f32,
    pub qk_scale_factor: f32,
    pub output_multiplier: f32,
    pub final_logit_softcapping: f32,
    pub bos_token_id: i32,
    pub eos_token_ids: Vec<i32>,
    pub image_token_id: i32,
    pub video_token_id: i32,
    pub layer_types: Vec<MuseLayerKind>,
    pub layer_rope_theta: Vec<f32>,
    pub vision: MuseVisionConfig,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MuseDFlash2Config {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub sliding_window: usize,
    pub block_size: usize,
    pub mask_token_id: i32,
    pub target_layer_ids: Vec<usize>,
    pub conv_kernel_size: usize,
    pub conv_group_size: usize,
    pub selector_rank: usize,
    pub selector_top_k: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MuseFootprint {
    pub target_text_nvfp4_bytes: usize,
    pub target_embed_lm_head_bytes: usize,
    pub target_vision_bytes: usize,
    pub dflash2_weights_bytes: usize,
    pub target_kv_cache_bytes: usize,
    pub dflash2_kv_cache_bytes: usize,
    pub scratch_and_runtime_bytes: usize,
    pub total_bytes: usize,
    pub max_context: usize,
}

fn json_usize(obj: &Value, key: &str) -> Option<usize> {
    obj.get(key).and_then(|v| v.as_u64()).map(|n| n as usize)
}

fn json_i32(obj: &Value, key: &str) -> Option<i32> {
    obj.get(key).and_then(|v| v.as_i64()).and_then(|n| i32::try_from(n).ok())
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

impl MuseGlimmerConfig {
    pub fn from_dir(model_dir: &Path) -> Result<Self, String> {
        let cfg_path = model_dir.join("config.json");
        let raw = std::fs::read_to_string(&cfg_path)
            .map_err(|e| format!("failed to read {}: {e}", cfg_path.display()))?;
        let root: Value =
            serde_json::from_str(&raw).map_err(|e| format!("invalid {}: {e}", cfg_path.display()))?;
        let tc = root.get("text_config").unwrap_or(&root);

        let hidden_size = json_usize(tc, "hidden_size").unwrap_or(DEFAULT_HIDDEN_SIZE);
        let intermediate_size =
            json_usize(tc, "intermediate_size").unwrap_or(DEFAULT_INTERMEDIATE_SIZE);
        let num_hidden_layers =
            json_usize(tc, "num_hidden_layers").unwrap_or(DEFAULT_NUM_LAYERS);
        let num_attention_heads =
            json_usize(tc, "num_attention_heads").unwrap_or(DEFAULT_NUM_ATTN_HEADS);
        let num_key_value_heads =
            json_usize(tc, "num_key_value_heads").unwrap_or(DEFAULT_NUM_KV_HEADS);
        let head_dim = json_usize(tc, "head_dim").unwrap_or(DEFAULT_HEAD_DIM);
        let vocab_size = json_usize(tc, "vocab_size").unwrap_or(DEFAULT_VOCAB_SIZE);
        let max_position_embeddings =
            json_usize(tc, "max_position_embeddings").unwrap_or(DEFAULT_MAX_POSITION_EMBEDDINGS);
        let sliding_window = json_usize(tc, "sliding_window").unwrap_or(DEFAULT_SLIDING_WINDOW);
        let rms_norm_eps = json_f32(tc, "rms_norm_eps").unwrap_or(DEFAULT_RMS_NORM_EPS);
        let post_norm_eps = json_f32(tc, "post_norm_eps").unwrap_or(DEFAULT_POST_NORM_EPS);
        let rope_theta = tc
            .get("rope_parameters")
            .and_then(|rp| json_f32(rp, "rope_theta"))
            .or_else(|| json_f32(tc, "rope_theta"))
            .unwrap_or(DEFAULT_ROPE_THETA);
        let qk_scale_factor =
            json_f32(tc, "qk_scale_factor").unwrap_or(DEFAULT_QK_SCALE_FACTOR);
        let output_multiplier =
            json_f32(tc, "output_multiplier").unwrap_or(DEFAULT_OUTPUT_MULTIPLIER);
        let final_logit_softcapping =
            json_f32(tc, "final_logit_softcapping").unwrap_or(DEFAULT_FINAL_LOGIT_SOFTCAPPING);
        let bos_token_id = json_i32(tc, "bos_token_id").unwrap_or(DEFAULT_BOS_TOKEN_ID);
        let image_token_id = json_i32(&root, "image_token_id").unwrap_or(DEFAULT_IMAGE_TOKEN_ID);
        let video_token_id = json_i32(&root, "video_token_id").unwrap_or(DEFAULT_VIDEO_TOKEN_ID);

        let mut eos_token_ids = parse_eos_ids(tc.get("eos_token_id"));
        let gen_path = model_dir.join("generation_config.json");
        if let Ok(gen_raw) = std::fs::read_to_string(&gen_path)
            && let Ok(gen_val) = serde_json::from_str::<Value>(&gen_raw)
        {
            for id in parse_eos_ids(gen_val.get("eos_token_id")) {
                if !eos_token_ids.contains(&id) {
                    eos_token_ids.push(id);
                }
            }
        }
        if !eos_token_ids.contains(&DEFAULT_EOS_TOKEN_ID) {
            eos_token_ids.push(DEFAULT_EOS_TOKEN_ID);
        }
        if !eos_token_ids.contains(&DEFAULT_EOT_TOKEN_ID) {
            eos_token_ids.push(DEFAULT_EOT_TOKEN_ID);
        }

        let layer_types = if let Some(Value::Array(arr)) = tc.get("layer_types") {
            arr.iter()
                .map(|v| match v.as_str() {
                    Some("full_attention") => Ok(MuseLayerKind::FullAttention),
                    Some("sliding_attention") => Ok(MuseLayerKind::SlidingAttention),
                    other => Err(format!("unknown text layer_type: {other:?}")),
                })
                .collect::<Result<Vec<_>, _>>()?
        } else {
            (0..num_hidden_layers)
                .map(|i| {
                    if (i + 1) % 4 == 0 {
                        MuseLayerKind::FullAttention
                    } else {
                        MuseLayerKind::SlidingAttention
                    }
                })
                .collect()
        };
        if layer_types.len() != num_hidden_layers {
            return Err(format!(
                "layer_types len {} != num_hidden_layers {}",
                layer_types.len(),
                num_hidden_layers
            ));
        }

        let layer_rope_theta = if let Some(Value::Array(arr)) = tc.get("layer_rope_theta") {
            arr.iter()
                .map(|v| v.as_f64().unwrap_or(0.0) as f32)
                .collect()
        } else {
            layer_types
                .iter()
                .map(|k| match k {
                    MuseLayerKind::SlidingAttention => rope_theta,
                    MuseLayerKind::FullAttention => 0.0,
                })
                .collect()
        };

        let mut vision = MuseVisionConfig::default();
        vision.out_hidden_size =
            json_usize(&root, "out_hidden_size").unwrap_or(vision.out_hidden_size);
        vision.projector_hidden_size =
            json_usize(&root, "projector_hidden_size").unwrap_or(vision.projector_hidden_size);
        if let Some(vc) = root.get("vision_config") {
            vision.hidden_size = json_usize(vc, "hidden_size").unwrap_or(vision.hidden_size);
            vision.intermediate_size =
                json_usize(vc, "intermediate_size").unwrap_or(vision.intermediate_size);
            vision.num_hidden_layers =
                json_usize(vc, "num_hidden_layers").unwrap_or(vision.num_hidden_layers);
            vision.num_attention_heads =
                json_usize(vc, "num_attention_heads").unwrap_or(vision.num_attention_heads);
            vision.head_dim = vision.hidden_size / vision.num_attention_heads.max(1);
            vision.patch_size = json_usize(vc, "patch_size").unwrap_or(vision.patch_size);
            vision.patch_temporal =
                json_usize(vc, "patch_temporal").unwrap_or(vision.patch_temporal);
            vision.merge_size = json_usize(vc, "merge_size").unwrap_or(vision.merge_size);
            vision.pos_emb_height =
                json_usize(vc, "pos_emb_height").unwrap_or(vision.pos_emb_height);
            vision.pos_emb_width =
                json_usize(vc, "pos_emb_width").unwrap_or(vision.pos_emb_width);
            vision.layer_norm_eps =
                json_f32(vc, "layer_norm_eps").unwrap_or(vision.layer_norm_eps);
            vision.rope_theta = vc
                .get("rope_parameters")
                .and_then(|rp| json_f32(rp, "rope_theta"))
                .unwrap_or(vision.rope_theta);
            vision.use_ij_pos_encoding =
                json_bool(vc, "use_ij_pos_encoding").unwrap_or(vision.use_ij_pos_encoding);
            if let Some(Value::Array(arr)) = vc.get("layer_types") {
                vision.layer_types = arr
                    .iter()
                    .map(|v| match v.as_str() {
                        Some("full_attention") => Ok(MuseVisionLayerKind::FullAttention),
                        Some("window_attention") => Ok(MuseVisionLayerKind::WindowAttention),
                        other => Err(format!("unknown vision layer_type: {other:?}")),
                    })
                    .collect::<Result<Vec<_>, _>>()?;
            }
        }
        let proc_path = model_dir.join("processor_config.json");
        if let Ok(proc_raw) = std::fs::read_to_string(&proc_path)
            && let Ok(proc_val) = serde_json::from_str::<Value>(&proc_raw)
            && let Some(ip) = proc_val.get("image_processor")
            && let Some(max_tok) = json_usize(ip, "max_image_tokens")
        {
            vision.max_image_tokens = max_tok;
        }

        Ok(Self {
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            vocab_size,
            max_position_embeddings,
            sliding_window,
            rms_norm_eps,
            post_norm_eps,
            rope_theta,
            qk_scale_factor,
            output_multiplier,
            final_logit_softcapping,
            bos_token_id,
            eos_token_ids,
            image_token_id,
            video_token_id,
            layer_types,
            layer_rope_theta,
            vision,
        })
    }

    pub fn num_sliding_layers(&self) -> usize {
        self.layer_types
            .iter()
            .filter(|&&k| k == MuseLayerKind::SlidingAttention)
            .count()
    }

    pub fn num_full_layers(&self) -> usize {
        self.layer_types
            .iter()
            .filter(|&&k| k == MuseLayerKind::FullAttention)
            .count()
    }

    pub fn estimate_footprint(
        &self,
        max_context: usize,
        dflash2: Option<&MuseDFlash2Config>,
        load_vision: bool,
    ) -> MuseFootprint {
        let h = self.hidden_size;
        let inter = self.intermediate_size;
        let q_dim = self.num_attention_heads * self.head_dim;
        let kv_dim = self.num_key_value_heads * self.head_dim;
        let layer_params = (q_dim * 2 + kv_dim * 2) * h + h * q_dim + 3 * inter * h;
        // Each NVFP4 matrix is stored in both raw (for prefill dequant) and Marlin-repacked (for decode):
        // Wait: 14.155 GB raw + 14.155 GB repacked = 28.31 GB — easily fits in 64 GiB with 30+ GiB left!
        let nvfp4_bytes = |params: usize| params * 9 / 16;
        let target_text_nvfp4_bytes = self.num_hidden_layers * nvfp4_bytes(layer_params) * 2;
        // embed_tokens (raw NVFP4) + lm_head (raw NVFP4 + repacked Marlin padded to 202240)
        let target_embed_lm_head_bytes =
            nvfp4_bytes(self.vocab_size * h) + nvfp4_bytes(self.vocab_size * h) * 2;

        let target_vision_bytes = if load_vision {
            // 50L ViT: 4*1536^2 + 1536*8960 in MXFP8 (~1.03 B) + 8960*1536 in NVFP4 (0.5625 B) + adapter/proj BF16
            let vit_l_mxfp8 = (4 * 1536 * 1536 + 1536 * 8960) * 33 / 32;
            let vit_l_nvfp4 = nvfp4_bytes(8960 * 1536);
            let adapter_proj = (4096 * 6144 + 4096 * 4096 + 6656 * 4096) * 2;
            self.vision.num_hidden_layers * (vit_l_mxfp8 + vit_l_nvfp4) + adapter_proj
        } else {
            0
        };

        let dflash2_weights_bytes = dflash2.map_or(0, |dc| {
            let dq = dc.num_attention_heads * dc.head_dim;
            let dkv = dc.num_key_value_heads * dc.head_dim;
            let d_lp = (dq + 2 * dkv) * dc.hidden_size
                + dc.hidden_size * dq
                + 3 * dc.intermediate_size * dc.hidden_size;
            let fc_p = dc.hidden_size * (DFLASH2_NUM_TAPS * dc.hidden_size);
            let nvfp4_part = (dc.num_hidden_layers * nvfp4_bytes(d_lp) + nvfp4_bytes(fc_p)) * 2;
            let conv_part = dc.num_hidden_layers * 2 * (1664 * dc.hidden_size + 4 * dc.hidden_size) * 2;
            let sel_part = (dc.selector_rank * dc.hidden_size + 2 * dc.vocab_size * dc.selector_rank) * 2;
            nvfp4_part + conv_part + sel_part
        });

        let kv_row_bytes = 2 * kv_dim * 2; // K+V BF16
        let target_kv_cache_bytes = self.num_sliding_layers() * self.sliding_window * kv_row_bytes
            + self.num_full_layers() * max_context * kv_row_bytes;

        let dflash2_kv_cache_bytes = dflash2.map_or(0, |dc| {
            let dkv = dc.num_key_value_heads * dc.head_dim;
            dc.num_hidden_layers * dc.sliding_window * 2 * dkv * 2
        });

        let scratch_and_runtime_bytes: usize = 2_200_000_000;
        let total_bytes = target_text_nvfp4_bytes
            + target_embed_lm_head_bytes
            + target_vision_bytes
            + dflash2_weights_bytes
            + target_kv_cache_bytes
            + dflash2_kv_cache_bytes
            + scratch_and_runtime_bytes;

        MuseFootprint {
            target_text_nvfp4_bytes,
            target_embed_lm_head_bytes,
            target_vision_bytes,
            dflash2_weights_bytes,
            target_kv_cache_bytes,
            dflash2_kv_cache_bytes,
            scratch_and_runtime_bytes,
            total_bytes,
            max_context,
        }
    }
}

impl MuseDFlash2Config {
    pub fn from_dir(dir: &Path) -> Result<Self, String> {
        let cfg_path = dir.join("config.json");
        let raw = std::fs::read_to_string(&cfg_path)
            .map_err(|e| format!("failed to read {}: {e}", cfg_path.display()))?;
        let root: Value =
            serde_json::from_str(&raw).map_err(|e| format!("invalid {}: {e}", cfg_path.display()))?;
        let dc = root.get("dflash_config").unwrap_or(&root);

        let hidden_size = json_usize(&root, "hidden_size").unwrap_or(DEFAULT_HIDDEN_SIZE);
        let intermediate_size =
            json_usize(&root, "intermediate_size").unwrap_or(DEFAULT_INTERMEDIATE_SIZE);
        let num_hidden_layers = json_usize(&root, "num_hidden_layers").unwrap_or(5);
        let num_attention_heads =
            json_usize(&root, "num_attention_heads").unwrap_or(DEFAULT_NUM_ATTN_HEADS);
        let num_key_value_heads = json_usize(&root, "num_key_value_heads").unwrap_or(8);
        let head_dim = json_usize(&root, "head_dim").unwrap_or(DEFAULT_HEAD_DIM);
        let vocab_size = json_usize(&root, "vocab_size").unwrap_or(DEFAULT_VOCAB_SIZE);
        let rms_norm_eps = json_f32(&root, "rms_norm_eps").unwrap_or(DEFAULT_RMS_NORM_EPS);
        let rope_theta = root
            .get("rope_parameters")
            .and_then(|rp| json_f32(rp, "rope_theta"))
            .or_else(|| json_f32(&root, "rope_theta"))
            .unwrap_or(DEFAULT_ROPE_THETA);
        let sliding_window = json_usize(&root, "sliding_window").unwrap_or(DEFAULT_SLIDING_WINDOW);
        let block_size = json_usize(dc, "block_size").unwrap_or(DFLASH2_BLOCK_SIZE);
        let mask_token_id =
            json_i32(dc, "mask_token_id").unwrap_or(DFLASH2_DEFAULT_MASK_TOKEN_ID);
        let conv_kernel_size = json_usize(dc, "conv_kernel_size").unwrap_or(2);
        let conv_group_size = json_usize(dc, "conv_group_size").unwrap_or(16);
        let selector_rank = json_usize(dc, "selector_rank").unwrap_or(256);
        let selector_top_k = json_usize(dc, "selector_top_k").unwrap_or(16);

        let target_layer_ids = if let Some(Value::Array(arr)) = dc.get("target_layer_ids") {
            arr.iter()
                .filter_map(|v| v.as_u64().map(|n| n as usize))
                .collect()
        } else {
            vec![1, 13, 25, 37, 49]
        };
        if target_layer_ids.len() != DFLASH2_NUM_TAPS {
            return Err(format!(
                "expected {DFLASH2_NUM_TAPS} DFlash2 target_layer_ids, got {}",
                target_layer_ids.len()
            ));
        }

        Ok(Self {
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            vocab_size,
            rms_norm_eps,
            rope_theta,
            sliding_window,
            block_size,
            mask_token_id,
            target_layer_ids,
            conv_kernel_size,
            conv_group_size,
            selector_rank,
            selector_top_k,
        })
    }
}
