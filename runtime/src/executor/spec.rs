//! Model geometry specifications for Qwen4-family execution packages.
//!
//! `QwenModelSpec::QWEN38_FLASH_NEXT` matches the 48-layer Qwen3.8-Flash-Next
//! checkpoint (`qwen4_exp`, H=2560, E=512, top_k=10, GDN HV=48, QSA Q=24).
//! `QwenModelSpec::QWEN4_35B_A3B` matches the 40-layer Qwen4-35B-A3B
//! checkpoint (`qwen4_moe`, H=2048, E=256, top_k=8, GDN HV=32, QSA Q=16).

use crate::execution_package::{
    ExecutionShape, MODEL_QWEN4_EXP, MODEL_QWEN4_MOE, Manifest,
};

use super::{ExecutorError, PLE_STATE_LEN};

/// Complete architectural geometry for a Qwen4-family model (both PP=2 and
/// single-GPU full-model serving).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct QwenModelSpec {
    /// Canonical package `model` identifier (`"qwen4_exp"` or `"qwen4_moe"`).
    pub name: &'static str,
    /// Total decoder layers (`48` for Qwen3.8, `40` for Qwen4-35B-A3B).
    pub num_layers: u32,
    /// Last decoder layer index (`num_layers - 1`).
    pub last_layer: u32,
    /// Package layer index of the MTP draft layer (`last_layer + 1`).
    pub mtp_layer: u32,
    /// Default 2-rank PP split (`24` for 48L, `20` for 40L).
    pub default_pp_split: u32,
    /// Model hidden dimension (`H`: `2560` vs `2048`).
    pub hidden_size: usize,
    /// Hyper-connection stream count (`HC`: `4`).
    pub hc_streams: usize,
    /// Hyper-connection low-rank projection dimension (`R`: `320` vs `256`).
    pub hc_lowrank: usize,
    /// Padded rows of `input_mix_weight_down_block_inject` (`R + 16`: `336` vs `272`).
    pub hc_down_n: usize,
    /// Checkpoint vocabulary size (`248320`).
    pub vocab_size: usize,
    /// Routed MoE expert count (`E`: `512` vs `256`).
    pub experts: usize,
    /// Active routed experts per token (`TOPK`: `10` vs `8`).
    pub top_k: usize,
    /// Per-expert and shared-expert MoE intermediate width (`640` vs `512`).
    pub moe_intermediate: usize,
    /// GDN key/query head count (`16`).
    pub gdn_num_k_heads: usize,
    /// GDN value head count (`HV`: `48` vs `32`).
    pub gdn_num_v_heads: usize,
    /// GDN key head dimension (`128`).
    pub gdn_k_dim: usize,
    /// GDN value head dimension (`128`).
    pub gdn_v_dim: usize,
    /// QSA query head count (`HEADS`: `24` vs `16`).
    pub qsa_num_heads: usize,
    /// QSA KV head count (`2`).
    pub qsa_kv_heads: usize,
    /// QSA attention head dimension (`256`).
    pub qsa_head_dim: usize,
    /// QSA indexer head count (`4`).
    pub qsa_index_heads: usize,
    /// QSA indexer head dimension (`128`).
    pub qsa_index_dim: usize,
    /// PLE per-token embedding dimension (`2560` vs `2048`).
    pub ple_embed: usize,
    /// Native checkpoint context ceiling (`262144` for Qwen3.8, `1048576` for Qwen4-35B-A3B).
    pub max_position_embeddings: usize,
}

impl QwenModelSpec {
    /// Qwen3.8-Flash-Next (48L, H=2560, HC=4, R=320, down_n=336, E=512, top_k=10,
    /// inter=640, GDN HV=48, QSA Q=24, PLE=2560, vocab=248320, last_layer=47, mtp_layer=48).
    pub const QWEN38_FLASH_NEXT: Self = Self {
        name: MODEL_QWEN4_EXP,
        num_layers: 48,
        last_layer: 47,
        mtp_layer: 48,
        default_pp_split: 24,
        hidden_size: 2560,
        hc_streams: 4,
        hc_lowrank: 320,
        hc_down_n: 336,
        vocab_size: 248_320,
        experts: 512,
        top_k: 10,
        moe_intermediate: 640,
        gdn_num_k_heads: 16,
        gdn_num_v_heads: 48,
        gdn_k_dim: 128,
        gdn_v_dim: 128,
        qsa_num_heads: 24,
        qsa_kv_heads: 2,
        qsa_head_dim: 256,
        qsa_index_heads: 4,
        qsa_index_dim: 128,
        ple_embed: 2560,
        max_position_embeddings: 262_144,
    };

    /// Qwen4-35B-A3B (40L, H=2048, HC=4, R=256, down_n=272, E=256, top_k=8,
    /// inter=512, GDN HV=32, QSA Q=16, PLE=2048, vocab=248320, last_layer=39, mtp_layer=40).
    pub const QWEN4_35B_A3B: Self = Self {
        name: MODEL_QWEN4_MOE,
        num_layers: 40,
        last_layer: 39,
        mtp_layer: 40,
        default_pp_split: 20,
        hidden_size: 2048,
        hc_streams: 4,
        hc_lowrank: 256,
        hc_down_n: 272,
        vocab_size: 248_320,
        experts: 256,
        top_k: 8,
        moe_intermediate: 512,
        gdn_num_k_heads: 16,
        gdn_num_v_heads: 32,
        gdn_k_dim: 128,
        gdn_v_dim: 128,
        qsa_num_heads: 16,
        qsa_kv_heads: 2,
        qsa_head_dim: 256,
        qsa_index_heads: 4,
        qsa_index_dim: 128,
        ple_embed: 2048,
        max_position_embeddings: 1_048_576,
    };

    /// Auto-detects the model specification from a package manifest's `model` ID
    /// and declared tensor/state shapes.
    pub fn from_manifest(manifest: &Manifest) -> Result<Self, ExecutorError> {
        let model_id = manifest.model.model_id.as_str();
        let by_name = if model_id == MODEL_QWEN4_MOE
            || model_id.starts_with("qwen4_moe")
            || model_id.to_ascii_lowercase().contains("35b-a3b")
            || model_id.to_ascii_lowercase().contains("35b_a3b")
        {
            Some(Self::QWEN4_35B_A3B)
        } else if model_id == MODEL_QWEN4_EXP
            || model_id.starts_with("qwen4_exp")
            || model_id.to_ascii_lowercase().contains("qwen3.8")
        {
            Some(Self::QWEN38_FLASH_NEXT)
        } else {
            None
        };

        let inferred_hidden = infer_hidden_size(manifest);
        let by_shape = match inferred_hidden {
            Some(2048) => Some(Self::QWEN4_35B_A3B),
            Some(2560) => Some(Self::QWEN38_FLASH_NEXT),
            Some(other) => {
                return Err(ExecutorError::InvalidPackage(format!(
                    "unsupported Qwen hidden_size {other} in manifest for model {model_id:?}"
                )));
            }
            None => None,
        };

        match (by_name, by_shape) {
            (Some(named), Some(shaped)) if named != shaped => {
                Err(ExecutorError::InvalidPackage(format!(
                    "manifest model {model_id:?} expects hidden_size={} ({}) but tensor/state shapes have hidden_size={}",
                    named.hidden_size, named.name, shaped.hidden_size
                )))
            }
            (Some(spec), _) => Ok(spec),
            (None, Some(spec)) => Ok(spec),
            (None, None) => {
                // Fallback for minimal/synthetic manifests without model id or HC shapes:
                // inspect layer range if it exceeds Qwen4-35B-A3B's MTP layer.
                match manifest.shape {
                    ExecutionShape::GdnDecode(s) | ExecutionShape::HybridDecode(s)
                        if s.last_layer == Self::QWEN4_35B_A3B.last_layer =>
                    {
                        Ok(Self::QWEN4_35B_A3B)
                    }
                    _ => Ok(Self::QWEN38_FLASH_NEXT),
                }
            }
        }
    }

    pub const fn hc_width(self) -> usize {
        self.hc_streams * self.hidden_size
    }

    /// Split-K factor for `hc_down_w8a16_repacked_n24_sk5_cuda`: `5` for
    /// `HC_WIDTH = 10240`, `4` for `HC_WIDTH = 8192`.
    pub const fn hc_down_n24_split_k(self) -> u32 {
        if self.hc_width().is_multiple_of(320) {
            5
        } else {
            4
        }
    }

    /// Split factor `NSPLIT_H` for Triton `hc_combine_norm_{partial,finish}` and
    /// `hc_gated_mix_chunks` (`16` for H=2560, `8` for H=2048).
    pub const fn hc_rms_splits(self) -> usize {
        if self.hidden_size == 2560 { 16 } else { 8 }
    }

    /// Split-K factor `MOE_SPLITS` for Triton `nvfp4_*` splitk MoE builds
    /// (`5` for H=2560, `4` for H=2048).
    pub const fn moe_splits(self) -> usize {
        if self.hidden_size == 2560 { 5 } else { 4 }
    }

    /// K alignment required by `hc_down_w8a16_repacked_n24_sk5_cuda` (`320` for
    /// split-K 5, `256` for split-K 4).
    pub const fn hc_down_n24_k_align(self) -> usize {
        self.hc_down_n24_split_k() as usize * 64
    }

    /// Thread count for `hc_combine_norm_160_cuda` (`160` for H=2560, `128` for H=2048).
    pub const fn hc_combine_160_threads(self) -> u32 {
        (self.hidden_size / 16) as u32
    }

    /// Warp count for `hc_combine_norm_160_cuda` (`5` for H=2560, `4` for H=2048).
    pub const fn hc_combine_160_warps(self) -> u32 {
        self.hc_combine_160_threads() / 32
    }

    /// Grid Y chunk count for `hc_gated_mix_chunks_cuda` (`5` for H=2560, `4` for H=2048).
    pub const fn hc_gated_mix_chunks(self) -> u32 {
        (self.hidden_size / 512) as u32
    }

    /// Element / byte size of int8 `W_up_q[HC_WIDTH, R]`.
    pub const fn hc_up_repack_elements(self) -> usize {
        self.hc_width() * self.hc_lowrank
    }

    /// Logical unpadded rows of `hc_down_block_inject` (`R + HC`: `324` vs `260`).
    pub const fn hc_down_out_cols(self) -> usize {
        self.hc_lowrank + self.hc_streams
    }

    pub const fn fused_mlp_rows(self) -> usize {
        self.experts + self.shared_gate_up_n() + 1
    }

    pub const fn fused_mlp_pad_rows(self) -> usize {
        (8 - (self.fused_mlp_rows() % 8)) % 8
    }

    pub const fn fused_mlp_n(self) -> usize {
        self.fused_mlp_rows() + self.fused_mlp_pad_rows()
    }

    pub const fn fused_mlp_layer_bytes(self) -> usize {
        self.fused_mlp_n() * self.hidden_size * 2
    }

    pub fn pp_layer_ranges(self, split: u32) -> Result<super::PpLayerRanges, ExecutorError> {
        if !(super::MIN_PP_SPLIT..=self.last_layer).contains(&split) {
            return Err(ExecutorError::InvalidPackage(format!(
                "PP split must be in {}..={} so PLE stays on rank 0 and both ranks are nonempty",
                super::MIN_PP_SPLIT,
                self.last_layer
            )));
        }
        Ok(((0, split - 1), (split, self.last_layer)))
    }

    pub fn validate_pp_layers(self, rank0: &[u32], rank1: &[u32]) -> Result<(), ExecutorError> {
        let split = rank0.last().map_or(0, |last| last.saturating_add(1));
        let (expected0, expected1) = self.pp_layer_ranges(split)?;
        let expected0: Vec<_> = (expected0.0..=expected0.1).collect();
        let expected1: Vec<_> = (expected1.0..=expected1.1).collect();
        if rank0 != expected0 || rank1 != expected1 {
            return Err(ExecutorError::InvalidPackage(format!(
                "two-rank generation needs complementary contiguous ranges 0..S-1 and S..{} with PLE on rank 0; got {rank0:?} and {rank1:?}",
                self.last_layer
            )));
        }
        Ok(())
    }

    pub const fn moe_gate_up_n(self) -> usize {
        2 * self.moe_intermediate
    }

    pub const fn shared_gate_up_n(self) -> usize {
        2 * self.moe_intermediate
    }

    pub const fn shared_down_k(self) -> usize {
        self.moe_intermediate
    }

    pub const fn shared_int8_layer_bytes(self) -> usize {
        self.shared_gate_up_n() * self.hidden_size
            + self.shared_gate_up_n() * 4
            + self.hidden_size * self.shared_down_k()
            + self.hidden_size * 4
    }

    pub const fn gdn_key_dim(self) -> usize {
        self.gdn_num_k_heads * self.gdn_k_dim
    }

    pub const fn gdn_value_dim(self) -> usize {
        self.gdn_num_v_heads * self.gdn_v_dim
    }

    pub const fn gdn_conv_dim(self) -> usize {
        2 * self.gdn_key_dim() + self.gdn_value_dim()
    }

    pub const fn gdn_conv_chunks(self) -> u32 {
        (self.gdn_conv_dim() / self.gdn_k_dim) as u32
    }

    pub const fn gdn_conv_history_elements(self) -> usize {
        self.gdn_conv_dim() * 3
    }

    pub const fn gdn_conv_state_seq_stride(self) -> u32 {
        (self.gdn_conv_dim() * 7) as u32
    }

    pub const fn gdn_qkvz_width(self) -> usize {
        self.gdn_conv_dim() + self.gdn_value_dim()
    }

    pub const fn gdn_ba_stride(self) -> usize {
        2 * self.gdn_num_v_heads
    }

    pub const fn gdn_recurrent_elements(self) -> usize {
        self.gdn_num_v_heads * self.gdn_v_dim * self.gdn_k_dim
    }

    pub const fn qsa_attention_width(self) -> usize {
        self.qsa_num_heads * self.qsa_head_dim
    }

    pub const fn qsa_qkv_index_rows(self) -> usize {
        2 * self.qsa_num_heads * self.qsa_head_dim
            + 2 * self.qsa_kv_heads * self.qsa_head_dim
            + (self.qsa_index_heads + 1) * self.qsa_index_dim
    }

    pub const fn qsa_prep_grid_y(self) -> u32 {
        (self.qsa_num_heads + 2 * self.qsa_kv_heads + self.qsa_index_heads + 1) as u32
    }

    pub const fn qsa_tree_qk_grid_y(self) -> u32 {
        (self.qsa_num_heads + 2 * self.qsa_kv_heads) as u32
    }

    pub const fn qsa_merge_grid_y(self) -> u32 {
        (self.qsa_num_heads / 4) as u32
    }

    pub const fn ple_kv_width(self) -> usize {
        self.hc_width() + self.hidden_size
    }

    pub const fn ple_state_elements(self) -> usize {
        self.hc_width() * PLE_STATE_LEN
    }

    pub const fn ple_conv_grid_y(self) -> u32 {
        (self.hc_width() / 512) as u32
    }

    pub const fn router_reduce_grid_y(self) -> u32 {
        (self.hidden_size / 256) as u32
    }

    pub const fn silu_v1_grid_y(self) -> u32 {
        (self.moe_intermediate / 128) as u32
    }

    pub const fn silu_v2_warps(self) -> u32 {
        (self.moe_intermediate / 128) as u32
    }

    pub const fn moe_reduce_v4_warps(self) -> u32 {
        (self.hidden_size / 512) as u32
    }

    pub const fn embed_ple_grid_y(self) -> u32 {
        (self.hidden_size / 512) as u32
    }

    /// Peak temporary bytes during NVFP4 Marlin expert repacking for one layer.
    pub const fn marlin_repack_peak_bytes(self) -> usize {
        let w13_w = self.experts * self.moe_gate_up_n() * (self.hidden_size / 2);
        let w13_s = self.experts * self.moe_gate_up_n() * (self.hidden_size / 16);
        let w2_w = self.experts * self.hidden_size * (self.moe_intermediate / 2);
        let w2_s = self.experts * self.hidden_size * (self.moe_intermediate / 16);
        w13_w + w13_s + w2_w + w2_s
    }

    /// Extra resident bytes per layer when keeping both ModelOpt and Marlin copies.
    pub const fn marlin_hybrid_layer_extra_bytes(self, dual_w13_global_scale: bool) -> usize {
        let scales = if dual_w13_global_scale {
            4 * self.experts * 4
        } else {
            2 * self.experts * 4
        };
        self.marlin_repack_peak_bytes() + scales
    }

    pub const fn marlin_max_pairs(self, max_flat_rows: usize) -> usize {
        max_flat_rows * self.top_k
    }

    pub const fn marlin_max_tokens_padded(self, max_flat_rows: usize, block_size: usize) -> usize {
        self.marlin_max_pairs(max_flat_rows) + self.experts * (block_size - 1)
    }

    pub const fn marlin_max_m_blocks(self, max_flat_rows: usize, block_size: usize) -> usize {
        self.marlin_max_tokens_padded(max_flat_rows, block_size) / block_size
    }
}

fn infer_hidden_size(manifest: &Manifest) -> Option<usize> {
    // Prefer `hc_streams` state `[_, 4, H]` since every Qwen package declares it.
    if let Some(hc) = manifest.states.iter().find(|s| s.name == "hc_streams")
        && hc.shape.len() == 3
    {
        return Some(hc.shape[2].get() as usize);
    }
    // Check inline/device/host tensors with unambiguous hidden_size dimension.
    for (name, shape) in manifest
        .tensors
        .iter()
        .map(|t| (t.name.as_str(), t.shape.as_slice()))
        .chain(
            manifest
                .device_tensors
                .iter()
                .map(|t| (t.name.as_str(), t.shape.as_slice())),
        )
        .chain(
            manifest
                .host_tensors
                .iter()
                .map(|t| (t.name.as_str(), t.shape.as_slice())),
        )
    {
        if (name == "lm_head.weight" || name == "embed_tokens.weight") && shape.len() == 2 {
            return Some(shape[1].get() as usize);
        }
        if name.ends_with(".mlp.gate.weight") && shape.len() == 2 {
            return Some(shape[1].get() as usize);
        }
        if (name.ends_with(".attn_hyper_connection.hc_norm.weight")
            || name == "hyper_connection_mixer.hc_norm.weight")
            && shape.len() == 1
        {
            let w = shape[0].get() as usize;
            if w.is_multiple_of(4) {
                return Some(w / 4);
            }
        }
    }
    None
}

// Compile-time sanity checks confirming exact parity with Qwen3.8 constants and
// the Qwen4-35B-A3B specification.
const _: () = {
    let q38 = QwenModelSpec::QWEN38_FLASH_NEXT;
    assert!(q38.hc_width() == 10_240);
    assert!(q38.hc_down_n24_split_k() == 5);
    assert!(q38.hc_down_n24_k_align() == 320);
    assert!(q38.hc_combine_160_threads() == 160);
    assert!(q38.hc_combine_160_warps() == 5);
    assert!(q38.hc_gated_mix_chunks() == 5);
    assert!(q38.gdn_conv_dim() == 10_240);
    assert!(q38.gdn_value_dim() == 6_144);
    assert!(q38.gdn_qkvz_width() == 16_384);
    assert!(q38.gdn_ba_stride() == 96);
    assert!(q38.gdn_conv_state_seq_stride() == 71_680);
    assert!(q38.qsa_attention_width() == 6_144);
    assert!(q38.qsa_qkv_index_rows() == 13_952);
    assert!(q38.qsa_prep_grid_y() == 33);
    assert!(q38.qsa_tree_qk_grid_y() == 28);
    assert!(q38.qsa_merge_grid_y() == 6);
    assert!(q38.ple_kv_width() == 12_800);
    assert!(q38.ple_conv_grid_y() == 20);
    assert!(q38.router_reduce_grid_y() == 10);
    assert!(q38.silu_v1_grid_y() == 5);
    assert!(q38.embed_ple_grid_y() == 5);
    assert!(q38.marlin_repack_peak_bytes() == 1_415_577_600);

    let q4 = QwenModelSpec::QWEN4_35B_A3B;
    assert!(q4.num_layers == 40);
    assert!(q4.last_layer == 39);
    assert!(q4.mtp_layer == 40);
    assert!(q4.hc_width() == 8_192);
    assert!(q4.hc_down_n == 272);
    assert!(q4.hc_down_n24_split_k() == 4);
    assert!(q4.hc_down_n24_k_align() == 256);
    assert!(q4.hc_combine_160_threads() == 128);
    assert!(q4.hc_combine_160_warps() == 4);
    assert!(q4.hc_gated_mix_chunks() == 4);
    assert!(q4.gdn_conv_dim() == 8_192);
    assert!(q4.gdn_value_dim() == 4_096);
    assert!(q4.gdn_qkvz_width() == 12_288);
    assert!(q4.gdn_ba_stride() == 64);
    assert!(q4.gdn_conv_state_seq_stride() == 57_344);
    assert!(q4.gdn_conv_chunks() == 64);
    assert!(q4.qsa_attention_width() == 4_096);
    assert!(q4.qsa_qkv_index_rows() == 9_856);
    assert!(q4.qsa_prep_grid_y() == 25);
    assert!(q4.qsa_tree_qk_grid_y() == 20);
    assert!(q4.qsa_merge_grid_y() == 4);
    assert!(q4.ple_kv_width() == 10_240);
    assert!(q4.ple_conv_grid_y() == 16);
    assert!(q4.router_reduce_grid_y() == 8);
    assert!(q4.silu_v1_grid_y() == 4);
    assert!(q4.silu_v2_warps() == 4);
    assert!(q4.moe_reduce_v4_warps() == 4);
    assert!(q4.embed_ple_grid_y() == 4);
};
