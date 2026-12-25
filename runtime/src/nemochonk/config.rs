//! Configuration, 72-sublayer pattern parser, VRAM footprint estimator, and
//! zero-copy sharded safetensors reader for Mistral 5 NemoChonk Nano.

use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use sha2::{Digest, Sha256};

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct DsaConfig {
    pub topk: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub rope_head_dim: usize,
    pub match_nope: bool,
    pub ssmax_scaling: bool,
    pub norm_eps: f32,
    pub sharing: Option<String>,
    pub fp8_indexer: bool,
    pub fp8_kv_cache: bool,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct MoeConfig {
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub routed_scale: f32,
    pub expert_hidden_dim: usize,
    pub num_shared_experts: usize,
    pub expert_latent_dim: usize,
    pub expert_latent_rms_norm: bool,
    pub shortcut_moe_pos1: bool,
    pub experts_fake_quant: Option<String>,
    pub renorm_strategy: Option<String>,
    pub use_load_balancing_bias: bool,
    pub router_bias_space: String,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct VisionEncoderConfig {
    pub image_token_id: i32,
    pub image_break_token_id: i32,
    pub image_end_token_id: i32,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub mm_projector_id: String,
    pub spatial_merge_size: usize,
    pub hidden_size: usize,
    pub num_channels: usize,
    pub image_size: usize,
    pub max_image_size: usize,
    pub patch_size: usize,
    pub rope_theta: f32,
    pub add_pre_mm_projector_layer_norm: bool,
    pub adapter_bias: bool,
    pub projector_gelu_tanh_approximate: bool,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct MtpConfig {
    pub n_layers: usize,
    pub depth: usize,
    pub norm_strategy: String,
    pub is_moe: bool,
    pub shortcut_moe: bool,
    pub dsa: DsaConfig,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct GdpDecayConfig {
    pub activation: String,
    pub lower_bound: Option<f32>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct GdpConfig {
    pub n_qk_heads: usize,
    pub n_v_heads: usize,
    pub qk_head_dim: usize,
    pub v_head_dim: usize,
    pub conv_kernel_size: usize,
    pub output_gate: String,
    pub decay: GdpDecayConfig,
    pub num_householder: usize,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct WideResidualRetention {
    pub init: f32,
    pub max_forget: f32,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct WideResidualConfig {
    pub num_residuals: usize,
    pub wide_embedding: bool,
    pub write_init_scale: f32,
    pub retention: WideResidualRetention,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ResidualConfig {
    pub wide_residual: WideResidualConfig,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct NemoChonkConfig {
    pub dim: usize,
    pub n_layers: usize,
    pub head_dim: usize,
    pub hidden_dim: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub norm_eps: f32,
    pub vocab_size: usize,
    pub tied_embeddings: bool,
    pub max_position_embeddings: usize,
    pub dsa: DsaConfig,
    pub moe: MoeConfig,
    pub vision_encoder: Option<VisionEncoderConfig>,
    pub mtp: Option<MtpConfig>,
    pub hybrid_layer_pattern: String,
    pub ffn_type: String,
    pub squared_relu_tanh_clamp_scale: f32,
    pub unemb_logits_in_fp32: bool,
    pub gdp: GdpConfig,
    pub residual: ResidualConfig,
}

impl NemoChonkConfig {
    pub fn from_dir(model_dir: &Path) -> Result<Self, String> {
        let path = model_dir.join("params.json");
        let text = std::fs::read_to_string(&path)
            .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
        let cfg: Self = serde_json::from_str(&text)
            .map_err(|e| format!("failed to parse {}: {e}", path.display()))?;
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.dim == 0 || self.vocab_size == 0 {
            return Err("dim and vocab_size must be positive".to_owned());
        }
        if self.hybrid_layer_pattern.len() != self.n_layers {
            return Err(format!(
                "hybrid_layer_pattern len {} != n_layers {}",
                self.hybrid_layer_pattern.len(),
                self.n_layers
            ));
        }
        if self.residual.wide_residual.num_residuals != 3 {
            return Err(format!(
                "expected num_residuals=3, got {}",
                self.residual.wide_residual.num_residuals
            ));
        }
        if self.gdp.num_householder != 3 || self.gdp.conv_kernel_size != 4 {
            return Err(format!(
                "expected GDP num_householder=3 and conv_kernel_size=4, got {}/{}",
                self.gdp.num_householder, self.gdp.conv_kernel_size
            ));
        }
        if self.n_kv_heads != 1 || self.head_dim != 256 {
            return Err(format!(
                "expected DSA MQA n_kv_heads=1, head_dim=256, got {}/{}",
                self.n_kv_heads, self.head_dim
            ));
        }
        Ok(())
    }

    pub fn blocks(&self) -> Result<Vec<BlockSpec>, String> {
        parse_hybrid_pattern(&self.hybrid_layer_pattern, self.dsa.sharing.as_deref())
    }

    pub fn estimate_footprint(
        &self,
        max_context: usize,
        w8a16_dense: bool,
        load_vision: bool,
        load_mtp: bool,
    ) -> Result<NemoChonkFootprint, String> {
        let blocks = self.blocks()?;
        let n_gdp = blocks.iter().filter(|b| b.mixer == MixerKind::Gdp).count();
        let n_dsa = blocks.iter().filter(|b| b.mixer == MixerKind::Dsa).count();
        let n_dense = blocks.iter().filter(|b| b.ffn == FfnKind::Dense).count();
        let n_moe = blocks.iter().filter(|b| b.ffn == FfnKind::Moe).count();

        let d = self.dim;
        let dense_bpe = if w8a16_dense { 1usize } else { 2usize };

        // Routed MXFP4 experts: w1 [E, inter, lat/2] + s1 [E, inter, lat/32] + w2 [E, lat, inter/2] + s2 [E, lat, inter/32]
        let e = self.moe.num_experts;
        let inter = self.moe.expert_hidden_dim;
        let lat = self.moe.expert_latent_dim;
        let expert_layer_bytes = e
            * (inter * (lat / 2) + inter * (lat / 32) + lat * (inter / 2) + lat * (inter / 32));
        let routed_experts_bytes = n_moe * expert_layer_bytes;

        // Dense weights quantized when w8a16_dense=true (GDP wq/wk/wv/wo_gate/wo, DSA wq/wk/wv/wo/idx_wq_b, Shared w1/w2, Dense w1/w2)
        let gdp_q = self.gdp.n_qk_heads * self.gdp.qk_head_dim;
        let gdp_k = gdp_q * self.gdp.num_householder;
        let gdp_v = self.gdp.n_v_heads * self.gdp.v_head_dim * self.gdp.num_householder;
        let gdp_o = self.gdp.n_v_heads * self.gdp.v_head_dim;
        let gdp_quant_elems = (gdp_q + gdp_k + gdp_v + gdp_o) * d + d * gdp_o;
        let gdp_bf16_elems = (self.gdp.n_v_heads + self.gdp.n_v_heads * self.gdp.num_householder) * d
            + (gdp_q + gdp_k + gdp_v) * self.gdp.conv_kernel_size
            + gdp_o
            + d;

        let dsa_quant_elems = (self.n_heads * self.head_dim + 2 * self.head_dim) * d
            + d * (self.n_heads * self.head_dim)
            + (self.dsa.n_heads * self.dsa.head_dim) * d;
        let dsa_bf16_elems = (self.dsa.head_dim + self.dsa.n_heads) * d + 2 * d;

        let dense_ffn_quant_elems = 2 * self.hidden_dim * d;
        let shared_quant_elems = 2 * inter * d;
        let moe_bf16_elems = e * d + 2 * lat * d + lat + 2 * d;

        let main_dense_bytes = n_gdp * (gdp_quant_elems * dense_bpe + gdp_bf16_elems * 2)
            + n_dsa * (dsa_quant_elems * dense_bpe + dsa_bf16_elems * 2)
            + n_dense * (dense_ffn_quant_elems * dense_bpe + d * 2)
            + n_moe * (shared_quant_elems * dense_bpe + moe_bf16_elems * 2);

        // LM head stays BF16 (tok_embeddings is host-resident!)
        let lm_head_bytes = self.vocab_size * d * 2;
        let host_embed_bytes = self.vocab_size * d * 2;

        // Vision encoder (30L Pixtral ViT + merger + VL adapter, kept BF16)
        let vision_bytes = if load_vision {
            if let Some(v) = &self.vision_encoder {
                let vd = v.hidden_size;
                let vi = v.intermediate_size;
                let per_l = (4 * vd * vd + 3 * vi * vd + 2 * vd) * 2;
                let patch = vd * v.num_channels * v.patch_size * v.patch_size * 2;
                let merger = vd * (vd * v.spatial_merge_size * v.spatial_merge_size) * 2;
                let adapter = (d * vd + d * d) * 2;
                v.num_hidden_layers * per_l + patch + merger + adapter
            } else {
                0
            }
        } else {
            0
        };

        // MTP module (1L DSA + 512E MXFP4 MoE + shared + mtp_linear)
        let mtp_bytes = if load_mtp && self.mtp.is_some() {
            expert_layer_bytes
                + (dsa_quant_elems + shared_quant_elems + d * 2 * d) * dense_bpe
                + (dsa_bf16_elems + moe_bf16_elems + 4 * d) * 2
        } else {
            0
        };

        // GDP recurrent + conv state (+ 3 rollback snapshots when MTP enabled = 4 total copies)
        let snap_mult = if load_mtp { 4 } else { 1 };
        let gdp_state_per_layer =
            self.gdp.n_v_heads * self.gdp.v_head_dim * self.gdp.qk_head_dim * 4
                + (gdp_q + gdp_k + gdp_v) * (self.gdp.conv_kernel_size - 1) * 2;
        let gdp_state_bytes = n_gdp * gdp_state_per_layer * snap_mult;

        // DSA KV + Indexer cache: 528 B/tok FP8 KV + 132 B/tok FP8 Indexer = 660 B/tok/layer
        // MTP DSA layer: 1024 B/tok BF16 KV + 132 B/tok FP8 Indexer = 1156 B/tok
        let main_kv_bytes = n_dsa * max_context * (528 + 132);
        let mtp_kv_bytes = if load_mtp && self.mtp.is_some() {
            max_context * (1024 + 132)
        } else {
            0
        };
        let kv_cache_bytes = main_kv_bytes + mtp_kv_bytes;

        // Working scratch + Marlin dense workspace + cuBLASLt workspace + CUDA context overhead
        let runtime_scratch_bytes: usize = 1536 * 1024 * 1024; // 1.50 GiB conservative

        let total_vram_bytes = routed_experts_bytes
            + main_dense_bytes
            + lm_head_bytes
            + vision_bytes
            + mtp_bytes
            + gdp_state_bytes
            + kv_cache_bytes
            + runtime_scratch_bytes;

        Ok(NemoChonkFootprint {
            routed_experts_bytes,
            main_dense_bytes,
            lm_head_bytes,
            vision_bytes,
            mtp_bytes,
            gdp_state_bytes,
            kv_cache_bytes,
            runtime_scratch_bytes,
            total_vram_bytes,
            host_embed_bytes,
            fits_64gib_cmp170hx: total_vram_bytes <= 64usize * 1024 * 1024 * 1024,
            fits_80gib_a100: total_vram_bytes <= 80usize * 1024 * 1024 * 1024,
        })
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct NemoChonkFootprint {
    pub routed_experts_bytes: usize,
    pub main_dense_bytes: usize,
    pub lm_head_bytes: usize,
    pub vision_bytes: usize,
    pub mtp_bytes: usize,
    pub gdp_state_bytes: usize,
    pub kv_cache_bytes: usize,
    pub runtime_scratch_bytes: usize,
    pub total_vram_bytes: usize,
    pub host_embed_bytes: usize,
    pub fits_64gib_cmp170hx: bool,
    pub fits_80gib_a100: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MixerKind {
    Gdp,
    Dsa,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FfnKind {
    None,
    Dense,
    Moe,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockSpec {
    pub block_idx: usize,
    pub mixer_sublayer: usize,
    pub ffn_sublayer: Option<usize>,
    pub mixer: MixerKind,
    pub ffn: FfnKind,
    pub has_dsa_indexer: bool,
}

pub fn parse_hybrid_pattern(
    pattern: &str,
    dsa_sharing: Option<&str>,
) -> Result<Vec<BlockSpec>, String> {
    let bytes = pattern.as_bytes();
    let sharing: Vec<&str> = dsa_sharing
        .map(|s| s.split(',').collect())
        .unwrap_or_default();
    let mut blocks = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        let mixer_sublayer = i;
        let mixer = match bytes[i] {
            b'M' => MixerKind::Gdp,
            b'*' => MixerKind::Dsa,
            other => {
                return Err(format!(
                    "unexpected non-mixer '{}' at sublayer {i}",
                    other as char
                ));
            }
        };
        let has_dsa_indexer = if mixer_sublayer < sharing.len() {
            sharing[mixer_sublayer] == "full"
        } else {
            mixer == MixerKind::Dsa
        };
        let (ffn, ffn_sublayer, step) = if i + 1 < bytes.len() {
            match bytes[i + 1] {
                b'-' => (FfnKind::Dense, Some(i + 1), 2),
                b'E' => (FfnKind::Moe, Some(i), 2),
                _ => (FfnKind::None, None, 1),
            }
        } else {
            (FfnKind::None, None, 1)
        };
        blocks.push(BlockSpec {
            block_idx: blocks.len(),
            mixer_sublayer,
            ffn_sublayer,
            mixer,
            ffn,
            has_dsa_indexer,
        });
        i += step;
    }
    Ok(blocks)
}

// ---------------------------------------------------------------------------
// Zero-copy Sharded Safetensors Reader + Parallel SHA-256 Verifier
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct TensorMeta {
    pub shard_idx: usize,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data_offset: u64,
    pub byte_len: usize,
}

pub struct ShardedSafetensors {
    pub shard_paths: Vec<PathBuf>,
    pub shard_sha256: Vec<String>,
    pub tensors: HashMap<String, TensorMeta>,
    shard_files: Vec<File>,
}

impl ShardedSafetensors {
    pub fn open(model_dir: &Path, verify_sha256: bool) -> Result<Self, String> {
        let mut shard_paths: Vec<PathBuf> = std::fs::read_dir(model_dir)
            .map_err(|e| format!("read_dir {}: {e}", model_dir.display()))?
            .filter_map(|e| e.ok().map(|x| x.path()))
            .filter(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with("consolidated-") && n.ends_with(".safetensors"))
            })
            .collect();
        shard_paths.sort();
        if shard_paths.is_empty() {
            return Err(format!(
                "no consolidated-*.safetensors found in {}",
                model_dir.display()
            ));
        }

        let shard_sha256 = if verify_sha256 {
            std::thread::scope(|scope| -> Result<Vec<String>, String> {
                let handles: Vec<_> = shard_paths
                    .iter()
                    .map(|p| {
                        scope.spawn(move || -> Result<String, String> {
                            let mut f = File::open(p)
                                .map_err(|e| format!("open {}: {e}", p.display()))?;
                            let mut hasher = Sha256::new();
                            let mut buf = vec![0u8; 4 * 1024 * 1024];
                            loop {
                                let n = f
                                    .read(&mut buf)
                                    .map_err(|e| format!("read {}: {e}", p.display()))?;
                                if n == 0 {
                                    break;
                                }
                                hasher.update(&buf[..n]);
                            }
                            let digest = hasher.finalize();
                            let mut hex = String::with_capacity(64);
                            for b in digest {
                                use std::fmt::Write;
                                let _ = write!(&mut hex, "{b:02x}");
                            }
                            Ok(hex)
                        })
                    })
                    .collect();
                let mut out = Vec::with_capacity(handles.len());
                for h in handles {
                    out.push(h.join().map_err(|_| "sha256 worker panicked".to_owned())??);
                }
                Ok(out)
            })?
        } else {
            Vec::new()
        };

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
            let root: serde_json::Value = serde_json::from_slice(&hdr_bytes)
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
                let o0 = offs[0].as_u64().unwrap_or(0);
                let o1 = offs[1].as_u64().unwrap_or(0);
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
            shard_sha256,
            tensors,
            shard_files,
        })
    }

    pub fn meta(&self, name: &str) -> Result<&TensorMeta, String> {
        self.tensors
            .get(name)
            .ok_or_else(|| format!("missing tensor `{name}` in checkpoint"))
    }

    pub fn read_raw_into(&self, name: &str, expected_dtype: Option<&str>, dst: &mut [u8]) -> Result<TensorMeta, String> {
        let meta = self.meta(name)?.clone();
        if let Some(dt) = expected_dtype
            && meta.dtype != dt
        {
            return Err(format!("expected {dt} for {name}, got {}", meta.dtype));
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

    pub fn read_bf16_u16(&self, name: &str) -> Result<(TensorMeta, Vec<u16>), String> {
        let meta = self.meta(name)?.clone();
        if meta.dtype != "BF16" {
            return Err(format!("expected BF16 for {name}, got {}", meta.dtype));
        }
        if meta.byte_len % 2 != 0 {
            return Err(format!("odd BF16 byte_len {} for {name}", meta.byte_len));
        }
        #[cfg(target_endian = "little")]
        {
            let mut out = vec![0u16; meta.byte_len / 2];
            // SAFETY: out is uniquely owned, aligned u16 storage with length meta.byte_len bytes.
            let dst_bytes = unsafe {
                std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, meta.byte_len)
            };
            self.shard_files[meta.shard_idx]
                .read_exact_at(dst_bytes, meta.data_offset)
                .map_err(|e| format!("pread {name}: {e}"))?;
            Ok((meta, out))
        }
        #[cfg(not(target_endian = "little"))]
        {
            let (meta, bytes) = self.read_raw(name)?;
            let mut out = vec![0u16; bytes.len() / 2];
            for (i, ch) in bytes.chunks_exact(2).enumerate() {
                out[i] = u16::from_le_bytes([ch[0], ch[1]]);
            }
            Ok((meta, out))
        }
    }

    pub fn read_f32(&self, name: &str) -> Result<(TensorMeta, Vec<f32>), String> {
        let meta = self.meta(name)?.clone();
        if meta.dtype != "F32" {
            return Err(format!("expected F32 for {name}, got {}", meta.dtype));
        }
        if meta.byte_len % 4 != 0 {
            return Err(format!("unaligned F32 byte_len {} for {name}", meta.byte_len));
        }
        #[cfg(target_endian = "little")]
        {
            let mut out = vec![0f32; meta.byte_len / 4];
            // SAFETY: out is uniquely owned, aligned f32 storage with length meta.byte_len bytes.
            let dst_bytes = unsafe {
                std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, meta.byte_len)
            };
            self.shard_files[meta.shard_idx]
                .read_exact_at(dst_bytes, meta.data_offset)
                .map_err(|e| format!("pread {name}: {e}"))?;
            Ok((meta, out))
        }
        #[cfg(not(target_endian = "little"))]
        {
            let (meta, bytes) = self.read_raw(name)?;
            let mut out = vec![0f32; bytes.len() / 4];
            for (i, ch) in bytes.chunks_exact(4).enumerate() {
                out[i] = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
            }
            Ok((meta, out))
        }
    }

    pub fn read_u8(&self, name: &str) -> Result<(TensorMeta, Vec<u8>), String> {
        let (meta, bytes) = self.read_raw(name)?;
        if meta.dtype != "U8" {
            return Err(format!("expected U8 for {name}, got {}", meta.dtype));
        }
        Ok((meta, bytes))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hybrid_pattern_parses_40_blocks() {
        let pat = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
        let sharing: String = (0..72)
            .map(|i| {
                if [5, 12, 21, 30, 39, 48, 57, 64].contains(&i) {
                    "full"
                } else {
                    "off"
                }
            })
            .collect::<Vec<_>>()
            .join(",");
        let blocks = parse_hybrid_pattern(pat, Some(&sharing)).unwrap();
        assert_eq!(blocks.len(), 40);
        assert_eq!(blocks.iter().filter(|b| b.mixer == MixerKind::Gdp).count(), 32);
        assert_eq!(blocks.iter().filter(|b| b.mixer == MixerKind::Dsa).count(), 8);
        assert_eq!(blocks.iter().filter(|b| b.ffn == FfnKind::Dense).count(), 4);
        assert_eq!(blocks.iter().filter(|b| b.ffn == FfnKind::Moe).count(), 28);
        assert_eq!(blocks.iter().filter(|b| b.ffn == FfnKind::None).count(), 8);
    }

    #[test]
    fn footprint_fits_single_64gib_cmp170hx_with_w8a16_vision_mtp_1m() {
        let real_params = Path::new(
            "/media/charrison/WDBlack/NemoChonk.2026.Nano.95BA7B.MXFP4-MiSTRAL/params.json",
        );
        if !real_params.exists() {
            return;
        }
        let cfg = NemoChonkConfig::from_dir(real_params.parent().unwrap()).unwrap();
        let fp = cfg.estimate_footprint(1_048_576, true, true, true).unwrap();
        assert!(
            fp.fits_64gib_cmp170hx,
            "expected full multimodal + MTP + W8A16 + 1M ctx to fit 64 GiB, got {:.2} GiB",
            fp.total_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
        );
    }
}
