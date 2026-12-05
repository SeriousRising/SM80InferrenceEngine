//! `sm80-dflash2/v1` package manifest parser, cryptographic verification, and
//! GPU-0 weight uploader with on-device QKV and Gate+Up fusion.

use std::collections::BTreeMap;
use std::path::{Component, Path, PathBuf};

use serde::Deserialize;

use crate::cuda::{Context, DeviceBuffer, Stream};
use crate::execution_package::sha256;
use crate::executor::ExecutorError;
use crate::host_tensors::{HostTensors, MappedFile};

pub const DFLASH2_PACKAGE_FORMAT: &str = "sm80-dflash2/v1";
pub const DFLASH2_MODEL_TYPE: &str = "qwen4_dflash2";
pub const DFLASH2_NUM_LAYERS: usize = 5;
pub const DFLASH2_HIDDEN_SIZE: usize = 2048;
pub const DFLASH2_INTERMEDIATE_SIZE: usize = 6144;
pub const DFLASH2_NUM_Q_HEADS: usize = 16;
pub const DFLASH2_NUM_KV_HEADS: usize = 2;
pub const DFLASH2_HEAD_DIM: usize = 128;
pub const DFLASH2_SLIDING_WINDOW: usize = 2048;
pub const DFLASH2_BLOCK_SIZE: usize = 8;
pub const DFLASH2_STEPS: usize = 7;
pub const DFLASH2_TARGET_LAYER_IDS: [u32; 5] = [19, 23, 27, 31, 35];
pub const DFLASH2_MASK_TOKEN_ID: u32 = 248_077;
pub const DFLASH2_CONV_KERNEL_SIZE: usize = 2;
pub const DFLASH2_CONV_GROUP_SIZE: usize = 16;
pub const DFLASH2_SELECTOR_RANK: usize = 256;
pub const DFLASH2_SELECTOR_TOP_K: usize = 16;
pub const DFLASH2_VOCAB_SIZE: usize = 248_320;
pub const DFLASH2_EXPECTED_TENSOR_COUNT: usize = 81;
pub const DFLASH2_QSA_SIDECAR_TENSOR_COUNT: usize = 24;
pub const DFLASH2_QSA_SIDECAR_HEAD_DIM: usize = 256;
pub const DFLASH2_QSA_SIDECAR_Q_DIM: usize = DFLASH2_NUM_Q_HEADS * DFLASH2_QSA_SIDECAR_HEAD_DIM;
pub const DFLASH2_QSA_DEFAULT_MIN_CTX: usize = 8192;
pub const DFLASH2_ROPE_THETA: f64 = 10_000_000.0;
pub const DFLASH2_RMS_NORM_EPS: f64 = 1e-6;

/// Staging chunk size (in BF16 elements) for pinned H2D weight uploads (32 MiB).
const UPLOAD_CHUNK_BF16: usize = 16 * 1024 * 1024;

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct DFlash2Config {
    pub layers: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub sliding_window: usize,
    pub is_causal: bool,
    pub block_size: usize,
    pub steps: usize,
    pub target_layer_ids: Vec<u32>,
    pub mask_token_id: u32,
    pub conv_kernel_size: usize,
    pub conv_group_size: usize,
    pub selector_rank: usize,
    pub selector_top_k: usize,
    pub rope_theta: f64,
    pub rms_norm_eps: f64,
}

impl DFlash2Config {
    /// Canonical `Qwen4-35B-A3B-Dflash2` drafter configuration.
    pub fn qwen4_35b_a3b() -> Self {
        Self {
            layers: DFLASH2_NUM_LAYERS,
            hidden_size: DFLASH2_HIDDEN_SIZE,
            intermediate_size: DFLASH2_INTERMEDIATE_SIZE,
            num_attention_heads: DFLASH2_NUM_Q_HEADS,
            num_key_value_heads: DFLASH2_NUM_KV_HEADS,
            head_dim: DFLASH2_HEAD_DIM,
            sliding_window: DFLASH2_SLIDING_WINDOW,
            is_causal: true,
            block_size: DFLASH2_BLOCK_SIZE,
            steps: DFLASH2_STEPS,
            target_layer_ids: DFLASH2_TARGET_LAYER_IDS.to_vec(),
            mask_token_id: DFLASH2_MASK_TOKEN_ID,
            conv_kernel_size: DFLASH2_CONV_KERNEL_SIZE,
            conv_group_size: DFLASH2_CONV_GROUP_SIZE,
            selector_rank: DFLASH2_SELECTOR_RANK,
            selector_top_k: DFLASH2_SELECTOR_TOP_K,
            rope_theta: DFLASH2_ROPE_THETA,
            rms_norm_eps: DFLASH2_RMS_NORM_EPS,
        }
    }

    pub fn target_layers_array(&self) -> Result<[u32; 5], ExecutorError> {
        self.target_layer_ids.as_slice().try_into().map_err(|_| {
            ExecutorError::InvalidPackage(format!(
                "dflash2 config target_layer_ids must have length 5, got {}",
                self.target_layer_ids.len()
            ))
        })
    }

    pub fn validate(&self) -> Result<(), ExecutorError> {
        let expect = |cond: bool, msg: String| {
            if cond {
                Ok(())
            } else {
                Err(ExecutorError::InvalidPackage(msg))
            }
        };
        expect(
            self.layers == DFLASH2_NUM_LAYERS,
            format!(
                "dflash2 config layers must be {DFLASH2_NUM_LAYERS}, got {}",
                self.layers
            ),
        )?;
        expect(
            self.hidden_size == DFLASH2_HIDDEN_SIZE,
            format!(
                "dflash2 config hidden_size must be {DFLASH2_HIDDEN_SIZE}, got {}",
                self.hidden_size
            ),
        )?;
        expect(
            self.intermediate_size == DFLASH2_INTERMEDIATE_SIZE,
            format!(
                "dflash2 config intermediate_size must be {DFLASH2_INTERMEDIATE_SIZE}, got {}",
                self.intermediate_size
            ),
        )?;
        expect(
            self.num_attention_heads == DFLASH2_NUM_Q_HEADS,
            format!(
                "dflash2 config num_attention_heads must be {DFLASH2_NUM_Q_HEADS}, got {}",
                self.num_attention_heads
            ),
        )?;
        expect(
            self.num_key_value_heads == DFLASH2_NUM_KV_HEADS,
            format!(
                "dflash2 config num_key_value_heads must be {DFLASH2_NUM_KV_HEADS}, got {}",
                self.num_key_value_heads
            ),
        )?;
        expect(
            self.head_dim == DFLASH2_HEAD_DIM,
            format!(
                "dflash2 config head_dim must be {DFLASH2_HEAD_DIM}, got {}",
                self.head_dim
            ),
        )?;
        expect(
            self.sliding_window == DFLASH2_SLIDING_WINDOW,
            format!(
                "dflash2 config sliding_window must be {DFLASH2_SLIDING_WINDOW}, got {}",
                self.sliding_window
            ),
        )?;
        expect(
            self.is_causal,
            "dflash2 Qwen4-35B-A3B drafter requires is_causal == true".to_owned(),
        )?;
        expect(
            self.block_size == DFLASH2_BLOCK_SIZE,
            format!(
                "dflash2 config block_size must be {DFLASH2_BLOCK_SIZE}, got {}",
                self.block_size
            ),
        )?;
        expect(
            self.steps == DFLASH2_STEPS,
            format!(
                "dflash2 config steps must be {DFLASH2_STEPS}, got {}",
                self.steps
            ),
        )?;
        expect(
            self.target_layer_ids.as_slice() == DFLASH2_TARGET_LAYER_IDS,
            format!(
                "dflash2 config target_layer_ids must be {DFLASH2_TARGET_LAYER_IDS:?}, got {:?}",
                self.target_layer_ids
            ),
        )?;
        expect(
            self.mask_token_id == DFLASH2_MASK_TOKEN_ID,
            format!(
                "dflash2 config mask_token_id must be {DFLASH2_MASK_TOKEN_ID}, got {}",
                self.mask_token_id
            ),
        )?;
        expect(
            self.conv_kernel_size == DFLASH2_CONV_KERNEL_SIZE,
            format!(
                "dflash2 config conv_kernel_size must be {DFLASH2_CONV_KERNEL_SIZE}, got {}",
                self.conv_kernel_size
            ),
        )?;
        expect(
            self.conv_group_size == DFLASH2_CONV_GROUP_SIZE,
            format!(
                "dflash2 config conv_group_size must be {DFLASH2_CONV_GROUP_SIZE}, got {}",
                self.conv_group_size
            ),
        )?;
        expect(
            self.selector_rank == DFLASH2_SELECTOR_RANK,
            format!(
                "dflash2 config selector_rank must be {DFLASH2_SELECTOR_RANK}, got {}",
                self.selector_rank
            ),
        )?;
        expect(
            self.selector_top_k == DFLASH2_SELECTOR_TOP_K,
            format!(
                "dflash2 config selector_top_k must be {DFLASH2_SELECTOR_TOP_K}, got {}",
                self.selector_top_k
            ),
        )?;
        expect(
            self.rope_theta.is_finite()
                && (self.rope_theta - DFLASH2_ROPE_THETA).abs() / DFLASH2_ROPE_THETA < 1e-6,
            format!(
                "dflash2 config rope_theta must be {DFLASH2_ROPE_THETA}, got {}",
                self.rope_theta
            ),
        )?;
        expect(
            self.rms_norm_eps.is_finite()
                && (self.rms_norm_eps - DFLASH2_RMS_NORM_EPS).abs() / DFLASH2_RMS_NORM_EPS < 1e-5,
            format!(
                "dflash2 config rms_norm_eps must be {DFLASH2_RMS_NORM_EPS}, got {}",
                self.rms_norm_eps
            ),
        )?;
        Ok(())
    }
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq)]
pub struct DFlash2TensorEntry {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub offset: u64,
    pub nbytes: u64,
    pub sha256: String,
}

fn default_weights_file() -> String {
    "model.safetensors".to_owned()
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct DFlash2Manifest {
    pub format: String,
    pub model_type: String,
    pub config_sha256: String,
    #[serde(default = "default_weights_file")]
    pub weights_file: String,
    pub weights_sha256: String,
    pub weights_bytes: u64,
    pub config: DFlash2Config,
    #[serde(default)]
    pub has_qsa_sidecar: bool,
    pub tensors: BTreeMap<String, DFlash2TensorEntry>,
}

/// Returns the 24 optional DFly2 QSA-Sparse + MTP-fusion BF16 tensor names and shapes.
pub fn expected_qsa_sidecar_tensor_shapes() -> BTreeMap<String, Vec<usize>> {
    let h = DFLASH2_HIDDEN_SIZE;
    let q_dim = DFLASH2_QSA_SIDECAR_Q_DIM;
    let hd = DFLASH2_QSA_SIDECAR_HEAD_DIM;
    let mut shapes = BTreeMap::new();
    shapes.insert("mtp_fusion.enorm.weight".to_owned(), vec![h]);
    shapes.insert("mtp_fusion.hnorm.weight".to_owned(), vec![h]);
    shapes.insert("mtp_fusion.eh_proj.weight".to_owned(), vec![h, 2 * h]);
    shapes.insert("mtp_fusion.gate".to_owned(), vec![h]);
    for l in 0..DFLASH2_NUM_LAYERS {
        shapes.insert(format!("qsa_sidecars.{l}.input_layernorm.weight"), vec![h]);
        shapes.insert(format!("qsa_sidecars.{l}.q_proj.weight"), vec![2 * q_dim, h]);
        shapes.insert(format!("qsa_sidecars.{l}.q_norm.weight"), vec![hd]);
        shapes.insert(format!("qsa_sidecars.{l}.o_proj.weight"), vec![h, q_dim]);
    }
    debug_assert_eq!(shapes.len(), DFLASH2_QSA_SIDECAR_TENSOR_COUNT);
    shapes
}

/// Returns the canonical 81 BF16 tensor names and shapes for `Qwen4-35B-A3B-Dflash2`.
pub fn expected_tensor_shapes() -> BTreeMap<String, Vec<usize>> {
    let h = DFLASH2_HIDDEN_SIZE;
    let inter = DFLASH2_INTERMEDIATE_SIZE;
    let q_dim = DFLASH2_NUM_Q_HEADS * DFLASH2_HEAD_DIM;
    let kv_dim = DFLASH2_NUM_KV_HEADS * DFLASH2_HEAD_DIM;
    let hd = DFLASH2_HEAD_DIM;
    let taps = DFLASH2_CONV_KERNEL_SIZE;
    let group = DFLASH2_CONV_GROUP_SIZE;
    let conv_proj_out = 2 * taps * (h / group);
    let rank = DFLASH2_SELECTOR_RANK;
    let vocab = DFLASH2_VOCAB_SIZE;
    let fc_in = h * DFLASH2_TARGET_LAYER_IDS.len();

    let mut shapes = BTreeMap::new();
    shapes.insert("fc.weight".to_owned(), vec![h, fc_in]);
    shapes.insert("hidden_norm.weight".to_owned(), vec![h]);
    shapes.insert("norm.weight".to_owned(), vec![h]);
    shapes.insert(
        "candidate_selector.hidden_projection.weight".to_owned(),
        vec![rank, h],
    );
    shapes.insert(
        "candidate_selector.predecessor_codebook".to_owned(),
        vec![vocab, rank],
    );
    shapes.insert(
        "candidate_selector.successor_codebook".to_owned(),
        vec![vocab, rank],
    );
    for l in 0..DFLASH2_NUM_LAYERS {
        for conv in ["attention_conv", "mlp_conv"] {
            shapes.insert(format!("layers.{l}.{conv}.base_kernel"), vec![2, taps, h]);
            shapes.insert(
                format!("layers.{l}.{conv}.kernel_projection.weight"),
                vec![conv_proj_out, h],
            );
        }
        shapes.insert(format!("layers.{l}.input_layernorm.weight"), vec![h]);
        shapes.insert(
            format!("layers.{l}.post_attention_layernorm.weight"),
            vec![h],
        );
        shapes.insert(format!("layers.{l}.self_attn.q_norm.weight"), vec![hd]);
        shapes.insert(format!("layers.{l}.self_attn.k_norm.weight"), vec![hd]);
        shapes.insert(format!("layers.{l}.self_attn.q_proj.weight"), vec![q_dim, h]);
        shapes.insert(
            format!("layers.{l}.self_attn.k_proj.weight"),
            vec![kv_dim, h],
        );
        shapes.insert(
            format!("layers.{l}.self_attn.v_proj.weight"),
            vec![kv_dim, h],
        );
        shapes.insert(format!("layers.{l}.self_attn.o_proj.weight"), vec![h, q_dim]);
        shapes.insert(format!("layers.{l}.mlp.gate_proj.weight"), vec![inter, h]);
        shapes.insert(format!("layers.{l}.mlp.up_proj.weight"), vec![inter, h]);
        shapes.insert(format!("layers.{l}.mlp.down_proj.weight"), vec![h, inter]);
    }
    debug_assert_eq!(shapes.len(), DFLASH2_EXPECTED_TENSOR_COUNT);
    shapes
}

fn validate_sha256_hex(label: &str, value: &str) -> Result<[u8; 32], ExecutorError> {
    if value.len() != 64
        || !value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    {
        return Err(ExecutorError::InvalidPackage(format!(
            "dflash2 {label} must be 64 lowercase hexadecimal digits"
        )));
    }
    let mut out = [0u8; 32];
    for (idx, slot) in out.iter_mut().enumerate() {
        *slot = u8::from_str_radix(&value[idx * 2..idx * 2 + 2], 16).map_err(|_| {
            ExecutorError::InvalidPackage(format!("invalid hex in dflash2 {label}"))
        })?;
    }
    Ok(out)
}

fn validate_relative_weights_path(path: &str) -> Result<PathBuf, ExecutorError> {
    if path.is_empty() || path.contains('\0') {
        return Err(ExecutorError::InvalidPackage(
            "dflash2 weights_file must be a non-empty relative path".to_owned(),
        ));
    }
    let rel = Path::new(path);
    if rel.is_absolute() {
        return Err(ExecutorError::InvalidPackage(format!(
            "dflash2 weights_file must be relative, got {path:?}"
        )));
    }
    for component in rel.components() {
        match component {
            Component::Normal(_) | Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(ExecutorError::InvalidPackage(format!(
                    "unsafe dflash2 weights_file path {path:?}"
                )));
            }
        }
    }
    Ok(rel.to_path_buf())
}

fn is_bf16_dtype(dtype: &str) -> bool {
    dtype.eq_ignore_ascii_case("bf16") || dtype.eq_ignore_ascii_case("bfloat16")
}

impl DFlash2Manifest {
    pub fn parse(text: &str) -> Result<Self, ExecutorError> {
        let manifest: Self = serde_json::from_str(text).map_err(|error| {
            ExecutorError::InvalidPackage(format!("invalid dflash2 package JSON: {error}"))
        })?;
        manifest.validate()?;
        Ok(manifest)
    }

    pub fn load_file(path: &Path) -> Result<Self, ExecutorError> {
        let text = std::fs::read_to_string(path).map_err(|source| ExecutorError::Io {
            path: path.to_owned(),
            source,
        })?;
        Self::parse(&text)
    }

    pub fn validate(&self) -> Result<(), ExecutorError> {
        if self.format != DFLASH2_PACKAGE_FORMAT {
            return Err(ExecutorError::InvalidPackage(format!(
                "unsupported dflash2 package format {:?} (expected {DFLASH2_PACKAGE_FORMAT:?})",
                self.format
            )));
        }
        if self.model_type != DFLASH2_MODEL_TYPE {
            return Err(ExecutorError::InvalidPackage(format!(
                "unsupported dflash2 model_type {:?} (expected {DFLASH2_MODEL_TYPE:?})",
                self.model_type
            )));
        }
        validate_sha256_hex("config_sha256", &self.config_sha256)?;
        validate_sha256_hex("weights_sha256", &self.weights_sha256)?;
        validate_relative_weights_path(&self.weights_file)?;
        if self.weights_bytes == 0 {
            return Err(ExecutorError::InvalidPackage(
                "dflash2 weights_bytes must be positive".to_owned(),
            ));
        }
        self.config.validate()?;

        let mut expected = expected_tensor_shapes();
        if self.has_qsa_sidecar {
            expected.extend(expected_qsa_sidecar_tensor_shapes());
        }
        if self.tensors.len() != expected.len() {
            return Err(ExecutorError::InvalidPackage(format!(
                "dflash2 package expected {} tensors (has_qsa_sidecar={}), found {}",
                expected.len(),
                self.has_qsa_sidecar,
                self.tensors.len()
            )));
        }
        for (name, expected_shape) in &expected {
            let entry = self.tensors.get(name).ok_or_else(|| {
                ExecutorError::InvalidPackage(format!("dflash2 package missing tensor {name:?}"))
            })?;
            if !is_bf16_dtype(&entry.dtype) {
                return Err(ExecutorError::InvalidPackage(format!(
                    "dflash2 tensor {name:?} must be BF16, got {:?}",
                    entry.dtype
                )));
            }
            if entry.shape != *expected_shape {
                return Err(ExecutorError::InvalidPackage(format!(
                    "dflash2 tensor {name:?} expected shape {expected_shape:?}, got {:?}",
                    entry.shape
                )));
            }
            let expected_elems = expected_shape.iter().try_fold(1u64, |acc, &dim| {
                acc.checked_mul(dim as u64).ok_or_else(|| {
                    ExecutorError::InvalidPackage(format!(
                        "dflash2 tensor {name:?} shape overflow"
                    ))
                })
            })?;
            let expected_bytes = expected_elems.checked_mul(2).ok_or_else(|| {
                ExecutorError::InvalidPackage(format!(
                    "dflash2 tensor {name:?} byte size overflow"
                ))
            })?;
            if entry.nbytes != expected_bytes {
                return Err(ExecutorError::InvalidPackage(format!(
                    "dflash2 tensor {name:?} expected {expected_bytes} bytes, got {}",
                    entry.nbytes
                )));
            }
            if !entry.offset.is_multiple_of(2) {
                return Err(ExecutorError::InvalidPackage(format!(
                    "dflash2 tensor {name:?} offset {} is not 2-byte BF16 aligned",
                    entry.offset
                )));
            }
            let end = entry.offset.checked_add(entry.nbytes).ok_or_else(|| {
                ExecutorError::InvalidPackage(format!("dflash2 tensor {name:?} offset overflow"))
            })?;
            if end > self.weights_bytes {
                return Err(ExecutorError::InvalidPackage(format!(
                    "dflash2 tensor {name:?} range {}..{} exceeds weights_bytes {}",
                    entry.offset, end, self.weights_bytes
                )));
            }
            validate_sha256_hex(&format!("tensors.{name}.sha256"), &entry.sha256)?;
        }
        Ok(())
    }

    pub fn weights_path(&self, checkpoint_dir: &Path) -> Result<PathBuf, ExecutorError> {
        let rel = validate_relative_weights_path(&self.weights_file)?;
        Ok(checkpoint_dir.join(rel))
    }

    pub fn weights_sha256_bytes(&self) -> Result<[u8; 32], ExecutorError> {
        validate_sha256_hex("weights_sha256", &self.weights_sha256)
    }

    pub fn tensor_range(&self, name: &str) -> Result<(usize, usize), ExecutorError> {
        let entry = self
            .tensors
            .get(name)
            .ok_or_else(|| ExecutorError::MissingTensor(name.to_owned()))?;
        let offset = usize::try_from(entry.offset).map_err(|_| {
            ExecutorError::InvalidPackage(format!("dflash2 tensor {name:?} offset exceeds usize"))
        })?;
        let nbytes = usize::try_from(entry.nbytes).map_err(|_| {
            ExecutorError::InvalidPackage(format!("dflash2 tensor {name:?} nbytes exceeds usize"))
        })?;
        Ok((offset, nbytes))
    }
}

/// Per-layer device-resident BF16 weights for one `Qwen4-35B-A3B-Dflash2` layer.
pub struct DFlash2LayerWeights<'ctx> {
    pub input_layernorm: DeviceBuffer<'ctx, u16>,
    pub post_attention_layernorm: DeviceBuffer<'ctx, u16>,
    pub attn_conv_proj: DeviceBuffer<'ctx, u16>,
    pub attn_conv_base: DeviceBuffer<'ctx, u16>,
    pub attn_conv_base_side0: DeviceBuffer<'ctx, u16>,
    pub attn_conv_base_side1: DeviceBuffer<'ctx, u16>,
    pub mlp_conv_proj: DeviceBuffer<'ctx, u16>,
    pub mlp_conv_base: DeviceBuffer<'ctx, u16>,
    pub mlp_conv_base_side0: DeviceBuffer<'ctx, u16>,
    pub mlp_conv_base_side1: DeviceBuffer<'ctx, u16>,
    pub q_norm: DeviceBuffer<'ctx, u16>,
    pub k_norm: DeviceBuffer<'ctx, u16>,
    /// Fused `[2560, 2048]` BF16 (`q_proj[0..2048]`, `k_proj[2048..2304]`, `v_proj[2304..2560]`).
    pub qkv_proj: DeviceBuffer<'ctx, u16>,
    /// Zero-copy view of rows `2048..2560` of `qkv_proj` (`[512, 2048]`) for context KV projection.
    pub kv_proj: DeviceBuffer<'ctx, u16>,
    pub o_proj: DeviceBuffer<'ctx, u16>,
    /// Fused `[12288, 2048]` BF16 (`gate_proj[0..6144]`, `up_proj[6144..12288]`).
    pub gate_up_proj: DeviceBuffer<'ctx, u16>,
    pub down_proj: DeviceBuffer<'ctx, u16>,
}

/// Per-layer device-resident BF16 weights for the optional DFly2 QSA-Sparse cross-attention sidecar.
pub struct DFlash2QsaSidecarLayerWeights<'ctx> {
    pub input_layernorm: DeviceBuffer<'ctx, u16>,
    /// `[8192, 2048]` BF16 (`16 heads * 2 [Q, gate] * 256 head_dim`).
    pub q_proj: DeviceBuffer<'ctx, u16>,
    /// `[256]` BF16 Gemma unit-offset Q RMSNorm.
    pub q_norm: DeviceBuffer<'ctx, u16>,
    /// `[2048, 4096]` BF16 output projection.
    pub o_proj: DeviceBuffer<'ctx, u16>,
}

/// Optional GPU-0 resident BF16 weights for the DFly2 QSA-Sparse + MTP-fusion sidecar (`24` tensors).
pub struct DFlash2QsaSidecarWeights<'ctx> {
    pub mtp_enorm: DeviceBuffer<'ctx, u16>,
    pub mtp_hnorm: DeviceBuffer<'ctx, u16>,
    pub mtp_eh_proj: DeviceBuffer<'ctx, u16>,
    pub mtp_gate: DeviceBuffer<'ctx, u16>,
    pub layers: Vec<DFlash2QsaSidecarLayerWeights<'ctx>>,
}

/// Complete GPU-0 resident BF16 weights for `Qwen4-35B-A3B-Dflash2`, including the
/// target's uploaded `embed_tokens [248320, 2048]` for zero-host-copy block embedding.
pub struct DFlash2Weights<'ctx> {
    pub config: DFlash2Config,
    pub fc: DeviceBuffer<'ctx, u16>,
    pub hidden_norm: DeviceBuffer<'ctx, u16>,
    pub norm: DeviceBuffer<'ctx, u16>,
    pub sel_proj: DeviceBuffer<'ctx, u16>,
    pub pred_cb: DeviceBuffer<'ctx, u16>,
    pub succ_cb: DeviceBuffer<'ctx, u16>,
    pub embed_tokens: Option<DeviceBuffer<'ctx, u16>>,
    pub layers: Vec<DFlash2LayerWeights<'ctx>>,
    pub qsa_sidecar: Option<DFlash2QsaSidecarWeights<'ctx>>,
    pub device_bytes: usize,
}

fn upload_bf16_bytes_with_staging<'ctx>(
    stream: &Stream<'ctx>,
    staging: &mut crate::cuda::PinnedBuffer<'ctx, u16>,
    raw: &[u8],
    dest: &DeviceBuffer<'ctx, u16>,
    dest_offset_elems: usize,
) -> Result<(), ExecutorError> {
    if !raw.len().is_multiple_of(2) {
        return Err(ExecutorError::InvalidPackage(
            "BF16 tensor byte length must be even".to_owned(),
        ));
    }
    let total_elems = raw.len() / 2;
    let end = dest_offset_elems.checked_add(total_elems).ok_or_else(|| {
        ExecutorError::InvalidPackage("BF16 upload destination offset overflow".to_owned())
    })?;
    if end > dest.len() {
        return Err(ExecutorError::InvalidPackage(format!(
            "BF16 upload range {dest_offset_elems}..{end} exceeds device buffer len {}",
            dest.len()
        )));
    }
    if total_elems == 0 {
        return Ok(());
    }
    let chunk_elems = staging.len().min(total_elems);
    let mut copied = 0usize;
    while copied < total_elems {
        let take = (total_elems - copied).min(chunk_elems);
        let byte_start = copied * 2;
        let byte_len = take * 2;
        staging.as_mut_bytes()?[..byte_len]
            .copy_from_slice(&raw[byte_start..byte_start + byte_len]);
        stream.copy_from_host_subrange_async(staging, 0, dest, dest_offset_elems + copied, take)?;
        stream.synchronize()?;
        copied += take;
    }
    Ok(())
}

fn alloc_and_upload_bf16<'ctx>(
    ctx: &'ctx Context,
    stream: &Stream<'ctx>,
    staging: &mut crate::cuda::PinnedBuffer<'ctx, u16>,
    raw: &[u8],
) -> Result<DeviceBuffer<'ctx, u16>, ExecutorError> {
    if !raw.len().is_multiple_of(2) || raw.is_empty() {
        return Err(ExecutorError::InvalidPackage(
            "BF16 tensor must be non-empty and even-sized".to_owned(),
        ));
    }
    let buf = ctx.allocate::<u16>(raw.len() / 2)?;
    upload_bf16_bytes_with_staging(stream, staging, raw, &buf, 0)?;
    Ok(buf)
}

impl<'ctx> DFlash2Weights<'ctx> {
    /// Opens and SHA-256 verifies the DFlash2 weights file on CPU so callers can
    /// overlap verification with target model loading on a background thread.
    pub fn verify_file(
        manifest: &DFlash2Manifest,
        checkpoint_dir: &Path,
    ) -> Result<MappedFile, ExecutorError> {
        manifest.validate()?;
        let weights_path = manifest.weights_path(checkpoint_dir)?;
        let mapped = MappedFile::open(&weights_path).map_err(|source| ExecutorError::Io {
            path: weights_path.clone(),
            source,
        })?;
        let file_bytes = mapped.bytes();
        if file_bytes.len() as u64 != manifest.weights_bytes {
            return Err(ExecutorError::InvalidPackage(format!(
                "dflash2 weights file {} length {} != manifest weights_bytes {}",
                weights_path.display(),
                file_bytes.len(),
                manifest.weights_bytes
            )));
        }
        let expected_digest = manifest.weights_sha256_bytes()?;
        let actual_digest = *sha256(file_bytes).as_bytes();
        if actual_digest != expected_digest {
            return Err(ExecutorError::InvalidPackage(format!(
                "dflash2 weights file {} SHA-256 mismatch",
                weights_path.display()
            )));
        }
        Ok(mapped)
    }

    /// Uploads a previously verified [`MappedFile`] (from [`Self::verify_file`]) and
    /// optionally uploads target `embed_tokens` to GPU 0 (`upload_embed = false` saves
    /// 0.95 GiB VRAM for `--dflash2-host-embed`).
    pub fn load_verified_opts(
        ctx: &'ctx Context,
        stream: &Stream<'ctx>,
        manifest: &DFlash2Manifest,
        mapped: &MappedFile,
        host_tensors: &HostTensors,
        upload_embed: bool,
    ) -> Result<Self, ExecutorError> {
        let embed_bytes = if upload_embed {
            let (embed_desc, embed_bytes) = host_tensors
                .get(crate::executor::EMBEDDING)
                .ok_or_else(|| {
                    ExecutorError::MissingTensor(crate::executor::EMBEDDING.to_owned())
                })?;
            let expected_embed_bytes = DFLASH2_VOCAB_SIZE * DFLASH2_HIDDEN_SIZE * 2;
            if embed_bytes.len() != expected_embed_bytes {
                return Err(ExecutorError::InvalidPackage(format!(
                    "target {} expected {expected_embed_bytes} bytes ({DFLASH2_VOCAB_SIZE}x{DFLASH2_HIDDEN_SIZE} BF16), got {} (shape {:?})",
                    crate::executor::EMBEDDING,
                    embed_bytes.len(),
                    embed_desc.shape
                )));
            }
            Some(embed_bytes)
        } else {
            None
        };
        Self::load_from_slices_opt(ctx, stream, manifest, mapped.bytes(), embed_bytes)
    }

    /// Uploads a previously verified [`MappedFile`] (from [`Self::verify_file`]) and
    /// target `embed_tokens` to GPU 0.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn load_verified(
        ctx: &'ctx Context,
        stream: &Stream<'ctx>,
        manifest: &DFlash2Manifest,
        mapped: &MappedFile,
        host_tensors: &HostTensors,
    ) -> Result<Self, ExecutorError> {
        Self::load_verified_opts(ctx, stream, manifest, mapped, host_tensors, true)
    }

    /// Verifies `weights_sha256` (full file SHA-256) and per-tensor bounds, uploads
    /// all 81 BF16 weights to GPU 0 with on-device QKV and Gate+Up fusion, and
    /// uploads `embed_tokens [248320, 2048]` BF16 from `host_tensors`.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn load(
        ctx: &'ctx Context,
        stream: &Stream<'ctx>,
        manifest: &DFlash2Manifest,
        checkpoint_dir: &Path,
        host_tensors: &HostTensors,
    ) -> Result<Self, ExecutorError> {
        let mapped = Self::verify_file(manifest, checkpoint_dir)?;
        Self::load_verified(ctx, stream, manifest, &mapped, host_tensors)
    }

    /// Uploads verified raw weight bytes and target `embed_tokens` bytes to GPU 0.
    /// Useful for both production `load()` and mock-driver unit tests.
    pub fn load_from_slices(
        ctx: &'ctx Context,
        stream: &Stream<'ctx>,
        manifest: &DFlash2Manifest,
        weights_bytes: &[u8],
        embed_bytes: &[u8],
    ) -> Result<Self, ExecutorError> {
        Self::load_from_slices_opt(ctx, stream, manifest, weights_bytes, Some(embed_bytes))
    }

    pub fn load_from_slices_opt(
        ctx: &'ctx Context,
        stream: &Stream<'ctx>,
        manifest: &DFlash2Manifest,
        weights_bytes: &[u8],
        embed_bytes: Option<&[u8]>,
    ) -> Result<Self, ExecutorError> {
        manifest.validate()?;
        if weights_bytes.len() as u64 != manifest.weights_bytes {
            return Err(ExecutorError::InvalidPackage(format!(
                "dflash2 weights slice length {} != manifest weights_bytes {}",
                weights_bytes.len(),
                manifest.weights_bytes
            )));
        }
        let slice_of = |name: &str| -> Result<&[u8], ExecutorError> {
            let (offset, nbytes) = manifest.tensor_range(name)?;
            weights_bytes.get(offset..offset + nbytes).ok_or_else(|| {
                ExecutorError::InvalidPackage(format!(
                    "dflash2 tensor {name:?} range {offset}..{} out of bounds",
                    offset + nbytes
                ))
            })
        };

        let max_elems = (weights_bytes
            .len()
            .max(embed_bytes.map_or(0, <[u8]>::len))
            / 2)
            .clamp(1, UPLOAD_CHUNK_BF16);
        let mut staging = ctx.allocate_pinned::<u16>(max_elems)?;
        let mut total_bytes = 0usize;
        let load_one = |name: &str,
                        staging: &mut crate::cuda::PinnedBuffer<'ctx, u16>,
                        total: &mut usize|
         -> Result<DeviceBuffer<'ctx, u16>, ExecutorError> {
            let buf = alloc_and_upload_bf16(ctx, stream, staging, slice_of(name)?)?;
            *total += buf.byte_len();
            Ok(buf)
        };

        let fc = load_one("fc.weight", &mut staging, &mut total_bytes)?;
        let hidden_norm = load_one("hidden_norm.weight", &mut staging, &mut total_bytes)?;
        let norm = load_one("norm.weight", &mut staging, &mut total_bytes)?;
        let sel_proj = load_one(
            "candidate_selector.hidden_projection.weight",
            &mut staging,
            &mut total_bytes,
        )?;
        let pred_cb = load_one(
            "candidate_selector.predecessor_codebook",
            &mut staging,
            &mut total_bytes,
        )?;
        let succ_cb = load_one(
            "candidate_selector.successor_codebook",
            &mut staging,
            &mut total_bytes,
        )?;
        let embed_tokens = match embed_bytes {
            Some(bytes) => {
                let buf = alloc_and_upload_bf16(ctx, stream, &mut staging, bytes)?;
                total_bytes += buf.byte_len();
                Some(buf)
            }
            None => None,
        };

        let h = DFLASH2_HIDDEN_SIZE;
        let q_dim = DFLASH2_NUM_Q_HEADS * DFLASH2_HEAD_DIM;
        let kv_dim = DFLASH2_NUM_KV_HEADS * DFLASH2_HEAD_DIM;
        let inter = DFLASH2_INTERMEDIATE_SIZE;
        let side_elems = DFLASH2_CONV_KERNEL_SIZE * h;

        let mut layers = Vec::with_capacity(DFLASH2_NUM_LAYERS);
        for l in 0..DFLASH2_NUM_LAYERS {
            let input_layernorm = load_one(
                &format!("layers.{l}.input_layernorm.weight"),
                &mut staging,
                &mut total_bytes,
            )?;
            let post_attention_layernorm = load_one(
                &format!("layers.{l}.post_attention_layernorm.weight"),
                &mut staging,
                &mut total_bytes,
            )?;
            let attn_conv_proj = load_one(
                &format!("layers.{l}.attention_conv.kernel_projection.weight"),
                &mut staging,
                &mut total_bytes,
            )?;
            let attn_conv_base = load_one(
                &format!("layers.{l}.attention_conv.base_kernel"),
                &mut staging,
                &mut total_bytes,
            )?;
            let attn_conv_base_side0 = attn_conv_base.view(0, side_elems)?;
            let attn_conv_base_side1 = attn_conv_base.view(side_elems, side_elems)?;

            let mlp_conv_proj = load_one(
                &format!("layers.{l}.mlp_conv.kernel_projection.weight"),
                &mut staging,
                &mut total_bytes,
            )?;
            let mlp_conv_base = load_one(
                &format!("layers.{l}.mlp_conv.base_kernel"),
                &mut staging,
                &mut total_bytes,
            )?;
            let mlp_conv_base_side0 = mlp_conv_base.view(0, side_elems)?;
            let mlp_conv_base_side1 = mlp_conv_base.view(side_elems, side_elems)?;

            let q_norm = load_one(
                &format!("layers.{l}.self_attn.q_norm.weight"),
                &mut staging,
                &mut total_bytes,
            )?;
            let k_norm = load_one(
                &format!("layers.{l}.self_attn.k_norm.weight"),
                &mut staging,
                &mut total_bytes,
            )?;

            // Fuse q_proj [2048, 2048] + k_proj [256, 2048] + v_proj [256, 2048] -> qkv_proj [2560, 2048].
            let qkv_proj = ctx.allocate::<u16>((q_dim + 2 * kv_dim) * h)?;
            upload_bf16_bytes_with_staging(
                stream,
                &mut staging,
                slice_of(&format!("layers.{l}.self_attn.q_proj.weight"))?,
                &qkv_proj,
                0,
            )?;
            upload_bf16_bytes_with_staging(
                stream,
                &mut staging,
                slice_of(&format!("layers.{l}.self_attn.k_proj.weight"))?,
                &qkv_proj,
                q_dim * h,
            )?;
            upload_bf16_bytes_with_staging(
                stream,
                &mut staging,
                slice_of(&format!("layers.{l}.self_attn.v_proj.weight"))?,
                &qkv_proj,
                (q_dim + kv_dim) * h,
            )?;
            let kv_proj = qkv_proj.view(q_dim * h, 2 * kv_dim * h)?;
            total_bytes += qkv_proj.byte_len();

            let o_proj = load_one(
                &format!("layers.{l}.self_attn.o_proj.weight"),
                &mut staging,
                &mut total_bytes,
            )?;

            // Fuse gate_proj [6144, 2048] + up_proj [6144, 2048] -> gate_up_proj [12288, 2048].
            let gate_up_proj = ctx.allocate::<u16>((2 * inter) * h)?;
            upload_bf16_bytes_with_staging(
                stream,
                &mut staging,
                slice_of(&format!("layers.{l}.mlp.gate_proj.weight"))?,
                &gate_up_proj,
                0,
            )?;
            upload_bf16_bytes_with_staging(
                stream,
                &mut staging,
                slice_of(&format!("layers.{l}.mlp.up_proj.weight"))?,
                &gate_up_proj,
                inter * h,
            )?;
            total_bytes += gate_up_proj.byte_len();

            let down_proj = load_one(
                &format!("layers.{l}.mlp.down_proj.weight"),
                &mut staging,
                &mut total_bytes,
            )?;

            layers.push(DFlash2LayerWeights {
                input_layernorm,
                post_attention_layernorm,
                attn_conv_proj,
                attn_conv_base,
                attn_conv_base_side0,
                attn_conv_base_side1,
                mlp_conv_proj,
                mlp_conv_base,
                mlp_conv_base_side0,
                mlp_conv_base_side1,
                q_norm,
                k_norm,
                qkv_proj,
                kv_proj,
                o_proj,
                gate_up_proj,
                down_proj,
            });
        }

        let qsa_sidecar = if manifest.has_qsa_sidecar {
            let mtp_enorm = load_one("mtp_fusion.enorm.weight", &mut staging, &mut total_bytes)?;
            let mtp_hnorm = load_one("mtp_fusion.hnorm.weight", &mut staging, &mut total_bytes)?;
            let mtp_eh_proj =
                load_one("mtp_fusion.eh_proj.weight", &mut staging, &mut total_bytes)?;
            let mtp_gate = load_one("mtp_fusion.gate", &mut staging, &mut total_bytes)?;
            let mut sidecar_layers = Vec::with_capacity(DFLASH2_NUM_LAYERS);
            for l in 0..DFLASH2_NUM_LAYERS {
                sidecar_layers.push(DFlash2QsaSidecarLayerWeights {
                    input_layernorm: load_one(
                        &format!("qsa_sidecars.{l}.input_layernorm.weight"),
                        &mut staging,
                        &mut total_bytes,
                    )?,
                    q_proj: load_one(
                        &format!("qsa_sidecars.{l}.q_proj.weight"),
                        &mut staging,
                        &mut total_bytes,
                    )?,
                    q_norm: load_one(
                        &format!("qsa_sidecars.{l}.q_norm.weight"),
                        &mut staging,
                        &mut total_bytes,
                    )?,
                    o_proj: load_one(
                        &format!("qsa_sidecars.{l}.o_proj.weight"),
                        &mut staging,
                        &mut total_bytes,
                    )?,
                });
            }
            Some(DFlash2QsaSidecarWeights {
                mtp_enorm,
                mtp_hnorm,
                mtp_eh_proj,
                mtp_gate,
                layers: sidecar_layers,
            })
        } else {
            None
        };

        Ok(Self {
            config: manifest.config.clone(),
            fc,
            hidden_norm,
            norm,
            sel_proj,
            pred_cb,
            succ_cb,
            embed_tokens,
            layers,
            qsa_sidecar,
            device_bytes: total_bytes,
        })
    }

    /// Replaces the 5-layer dense BF16 matrices (`fc`, `qkv_proj`, `o_proj`,
    /// `gate_up_proj`, `down_proj`, plus optional QSA-sidecar `eh_proj`/`q_proj`/`o_proj`)
    /// with 1-element placeholders after `--dflash2-w8a16` has quantized them to Marlin W8A16,
    /// preserving each layer's 2 MiB `kv_proj` in a standalone buffer.
    pub(crate) fn drop_quantized_bf16(
        &mut self,
        ctx: &'ctx Context,
        stream: &Stream<'ctx>,
    ) -> Result<usize, ExecutorError> {
        let mut freed = 0usize;
        let dummy = || ctx.allocate::<u16>(1);
        freed += self.fc.byte_len();
        self.fc = dummy()?;
        for layer in &mut self.layers {
            let standalone_kv = ctx.allocate::<u16>(layer.kv_proj.len())?;
            stream.copy_device_range(&layer.kv_proj, 0, &standalone_kv, 0, layer.kv_proj.len())?;
            freed = freed.saturating_sub(standalone_kv.byte_len());
            layer.kv_proj = standalone_kv;
            freed += layer.qkv_proj.byte_len();
            layer.qkv_proj = dummy()?;
            freed += layer.o_proj.byte_len();
            layer.o_proj = dummy()?;
            freed += layer.gate_up_proj.byte_len();
            layer.gate_up_proj = dummy()?;
            freed += layer.down_proj.byte_len();
            layer.down_proj = dummy()?;
        }
        if let Some(sidecar) = &mut self.qsa_sidecar {
            freed += sidecar.mtp_eh_proj.byte_len();
            sidecar.mtp_eh_proj = dummy()?;
            for sl in &mut sidecar.layers {
                freed += sl.q_proj.byte_len();
                sl.q_proj = dummy()?;
                freed += sl.o_proj.byte_len();
                sl.o_proj = dummy()?;
            }
        }
        stream.synchronize()?;
        self.device_bytes = self.device_bytes.saturating_sub(freed);
        Ok(freed)
    }

    /// Allocates exact-shape virtual GPU buffers on a mock CUDA driver without
    /// staging ~1.7 GiB of host RAM (for fast CPU unit & E2E tests).
    #[cfg(test)]
    pub(crate) fn allocate_mock(ctx: &'ctx Context) -> Result<Self, ExecutorError> {
        let h = DFLASH2_HIDDEN_SIZE;
        let inter = DFLASH2_INTERMEDIATE_SIZE;
        let q_dim = DFLASH2_NUM_Q_HEADS * DFLASH2_HEAD_DIM;
        let kv_dim = DFLASH2_NUM_KV_HEADS * DFLASH2_HEAD_DIM;
        let hd = DFLASH2_HEAD_DIM;
        let taps = DFLASH2_CONV_KERNEL_SIZE;
        let conv_proj_out = 2 * taps * (h / DFLASH2_CONV_GROUP_SIZE);
        let side_elems = taps * h;
        let mut total_bytes = 0usize;
        let mut alloc = |elems: usize| -> Result<DeviceBuffer<'ctx, u16>, ExecutorError> {
            let buf = ctx.allocate::<u16>(elems)?;
            total_bytes += buf.byte_len();
            Ok(buf)
        };
        let fc = alloc(h * h * DFLASH2_TARGET_LAYER_IDS.len())?;
        let hidden_norm = alloc(h)?;
        let norm = alloc(h)?;
        let sel_proj = alloc(DFLASH2_SELECTOR_RANK * h)?;
        let pred_cb = alloc(DFLASH2_VOCAB_SIZE * DFLASH2_SELECTOR_RANK)?;
        let succ_cb = alloc(DFLASH2_VOCAB_SIZE * DFLASH2_SELECTOR_RANK)?;
        let embed_tokens = alloc(DFLASH2_VOCAB_SIZE * h)?;
        let mut layers = Vec::with_capacity(DFLASH2_NUM_LAYERS);
        for _ in 0..DFLASH2_NUM_LAYERS {
            let input_layernorm = alloc(h)?;
            let post_attention_layernorm = alloc(h)?;
            let attn_conv_proj = alloc(conv_proj_out * h)?;
            let attn_conv_base = alloc(2 * side_elems)?;
            let attn_conv_base_side0 = attn_conv_base.view(0, side_elems)?;
            let attn_conv_base_side1 = attn_conv_base.view(side_elems, side_elems)?;
            let mlp_conv_proj = alloc(conv_proj_out * h)?;
            let mlp_conv_base = alloc(2 * side_elems)?;
            let mlp_conv_base_side0 = mlp_conv_base.view(0, side_elems)?;
            let mlp_conv_base_side1 = mlp_conv_base.view(side_elems, side_elems)?;
            let q_norm = alloc(hd)?;
            let k_norm = alloc(hd)?;
            let qkv_proj = alloc((q_dim + 2 * kv_dim) * h)?;
            let kv_proj = qkv_proj.view(q_dim * h, 2 * kv_dim * h)?;
            let o_proj = alloc(h * q_dim)?;
            let gate_up_proj = alloc(2 * inter * h)?;
            let down_proj = alloc(h * inter)?;
            layers.push(DFlash2LayerWeights {
                input_layernorm,
                post_attention_layernorm,
                attn_conv_proj,
                attn_conv_base,
                attn_conv_base_side0,
                attn_conv_base_side1,
                mlp_conv_proj,
                mlp_conv_base,
                mlp_conv_base_side0,
                mlp_conv_base_side1,
                q_norm,
                k_norm,
                qkv_proj,
                kv_proj,
                o_proj,
                gate_up_proj,
                down_proj,
            });
        }
        Ok(Self {
            config: DFlash2Config::qwen4_35b_a3b(),
            fc,
            hidden_norm,
            norm,
            sel_proj,
            pred_cb,
            succ_cb,
            embed_tokens: Some(embed_tokens),
            layers,
            qsa_sidecar: None,
            device_bytes: total_bytes,
        })
    }

    #[cfg(test)]
    pub(crate) fn allocate_mock_with_qsa_sidecar(ctx: &'ctx Context) -> Result<Self, ExecutorError> {
        let mut base = Self::allocate_mock(ctx)?;
        let h = DFLASH2_HIDDEN_SIZE;
        let q_dim = DFLASH2_QSA_SIDECAR_Q_DIM;
        let hd = DFLASH2_QSA_SIDECAR_HEAD_DIM;
        let mut extra = 0usize;
        let mut alloc = |elems: usize| -> Result<DeviceBuffer<'ctx, u16>, ExecutorError> {
            let buf = ctx.allocate::<u16>(elems)?;
            extra += buf.byte_len();
            Ok(buf)
        };
        let mtp_enorm = alloc(h)?;
        let mtp_hnorm = alloc(h)?;
        let mtp_eh_proj = alloc(h * 2 * h)?;
        let mtp_gate = alloc(h)?;
        let mut layers = Vec::with_capacity(DFLASH2_NUM_LAYERS);
        for _ in 0..DFLASH2_NUM_LAYERS {
            layers.push(DFlash2QsaSidecarLayerWeights {
                input_layernorm: alloc(h)?,
                q_proj: alloc(2 * q_dim * h)?,
                q_norm: alloc(hd)?,
                o_proj: alloc(h * q_dim)?,
            });
        }
        base.qsa_sidecar = Some(DFlash2QsaSidecarWeights {
            mtp_enorm,
            mtp_hnorm,
            mtp_eh_proj,
            mtp_gate,
            layers,
        });
        base.device_bytes += extra;
        Ok(base)
    }
}
