//! Kernel pack loading, strict ABI/SHA-256 verification, and SM80 tile/split
//! selectors for `Inkling2Executor` (`marlin_moe`, optional `marlin_moe_fast`,
//! `inkling_moe_cuda`, `inkling_attn_cuda`, and `inkling_ops_cuda`).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};

use crate::cuda::{Context, Function, LaunchConfig};

use super::super::ExecutorError;
use super::super::grid::Grid;
use super::super::manifest::{KernelManifest, KernelSpec, VerifiedCubins, verify_cubins};
use super::super::marlin::MarlinLaunch;
use super::super::marlin::{DUAL_W13_GLOBAL_SCALE_KEY, parse_dual_w13_global_scale};
use super::super::marlin_fast::{M64_KERNEL_NAMES, MarlinFastBackend, m64_ctas_per_sm};

use super::{
    Inkling2ExecutorOptions, TOPK_SPLITS, UNPADDED_VOCAB_SIZE, VOCAB_SIZE, fused_router_kernel,
};

const NVFP4_GROUP_SIZE: u32 = 16;
const NVFP4_STAGES: u32 = 4;
const MXFP8_GROUP_SIZE: u32 = 32;
const MXFP8_GROUP_BLOCKS: u32 = 2;
const MXFP8_STAGES: u32 = 4;

pub(crate) const REPACK_NVFP4_SHARED_BYTES: u32 = 4096;
pub(crate) const REPACK_MXFP8_SHARED_BYTES: u32 = 8192;

const ATTN_BN: usize = 32;
const ATTN_KV_HEADS: usize = 8;
pub(crate) const GLOBAL_ATTN_MAX_SPLITS: usize = 32;

/// Directories holding compiled SM80 CUDA kernel packs for `Inkling2Executor`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Inkling2KernelDirs {
    pub marlin_moe: PathBuf,
    pub marlin_moe_fast: Option<PathBuf>,
    pub marlin_moe_fast_config: Option<String>,
    pub inkling_moe_cuda: PathBuf,
    pub inkling_attn_cuda: PathBuf,
    pub inkling_ops_cuda: PathBuf,
}

impl Inkling2KernelDirs {
    /// Resolves the standard sibling kernel pack directories under `root`
    /// (e.g. `build/kernels`), automatically enabling `marlin_moe_fast` when
    /// `root/marlin_moe_fast/manifest.json` is present.
    pub fn from_root(root: &Path) -> Self {
        let fast_dir = root.join("marlin_moe_fast");
        let marlin_moe_fast = fast_dir.join("manifest.json").is_file().then_some(fast_dir);
        Self {
            marlin_moe: root.join("marlin_moe"),
            marlin_moe_fast,
            marlin_moe_fast_config: None,
            inkling_moe_cuda: root.join("inkling_moe_cuda"),
            inkling_attn_cuda: root.join("inkling_attn_cuda"),
            inkling_ops_cuda: root.join("inkling_ops_cuda"),
        }
    }
}

const MARLIN_GEMM_ARGS: &[(&str, &str)] = &[
    ("A", "*bf16"),
    ("B", "*u8"),
    ("C", "*bf16"),
    ("C_tmp", "*fp32"),
    ("b_bias", "*bf16"),
    ("a_scales", "*fp32"),
    ("scales", "*u8"),
    ("global_scale", "*fp32"),
    ("zp", "*u8"),
    ("sorted_token_ids", "*i32"),
    ("expert_ids", "*i32"),
    ("num_tokens_past_padded", "*i32"),
    ("topk_weights", "*fp32"),
    ("top_k", "i32"),
    ("mul_topk_weights", "i32"),
    ("prob_m", "i32"),
    ("prob_n", "i32"),
    ("prob_k", "i32"),
    ("locks", "*i32"),
    ("has_bias", "i32"),
    ("use_atomic_add", "i32"),
    ("use_fp32_reduce", "i32"),
];

pub(crate) const NVFP4_GEMM_NAMES: [&str; 3] = [
    "marlin_nvfp4_m8_k128_n128_t256",
    "marlin_nvfp4_m8_k64_n128_t128",
    "marlin_nvfp4_m8_k128_n64_t128",
];

const NVFP4_REQUIRED_PREPROCESS: [&str; 5] = [
    "marlin_repack_nvfp4",
    "marlin_zero_i32",
    "marlin_nvfp4_scale_reduce",
    "marlin_nvfp4_process_scales",
    "marlin_nvfp4_process_global_scales",
];

const NVFP4_OPTIONAL_ALIGN: [&str; 3] = [
    "marlin_moe_align8",
    "marlin_moe_align8_warp",
    "marlin_moe_align8_chunk256",
];

pub(crate) const MXFP8_GEMM_NAMES: [&str; 3] = [
    "marlin_mxfp8_m8_k128_n128_t256",
    "marlin_mxfp8_m8_k64_n128_t128",
    "marlin_mxfp8_m8_k128_n64_t128",
];

const MXFP8_M8_S3: &str = "marlin_mxfp8_m8_k64_n128_t128_s3";
const MXFP8_M32_S3: &str = "marlin_mxfp8_m32_k64_n128_t128_s3";
const MXFP8_M32_N256: &str = "marlin_mxfp8_m32_k64_n256_t128_s3";
const MXFP8_M32_N256_SWIGLU: &str = "marlin_mxfp8_m32_k64_n256_t128_s3_swiglu";

pub(super) const MXFP8_M64_KERNEL_NAMES: [&str; 4] = [
    "marlin_mxfp8_m64_k64_n128_t128_s3",
    "marlin_mxfp8_m64_k64_n256_t256_s3",
    "marlin_mxfp8_m64_k64_n128_t128_s3_swiglu",
    "marlin_mxfp8_m64_k64_n256_t256_s3_swiglu",
];

const MXFP8_SWIGLU_NAMES: [&str; 6] = [
    "marlin_mxfp8_m8_k64_n128_t128_swiglu",
    "marlin_mxfp8_m8_k64_n256_t128_s3_swiglu",
    "marlin_mxfp8_m16_k64_n256_t128_s3_swiglu",
    "marlin_mxfp8_m16_k64_n128_t128_s3_swiglu",
    "marlin_mxfp8_m8_k64_n128_t128_s3_swiglu",
    "marlin_mxfp8_m32_k64_n128_t128_s3_swiglu",
];

// The pack ABI still advertises the kernel capacity. Dispatch uses the measured crossover.
const FUSED_ROUTER_CAPACITY: u32 = 16;
pub(super) const FUSED_ROUTER_MAX_TOKENS: usize = 8;
pub(super) const FUSED_ROUTER_M8: &str = "router_sigmoid_top8_align8_e128_k8_cuda";
pub(super) const FUSED_ROUTER_M16: &str = "router_sigmoid_top8_align16_e128_k8_cuda";

pub(super) const FUSED_ROUTER_M64_MAX_TOKENS: usize = 64;
pub(super) const FUSED_ROUTER_M8_M64: &str = "router_sigmoid_top8_align8_m64_e128_k8_cuda";
pub(super) const FUSED_ROUTER_M16_M64: &str = "router_sigmoid_top8_align16_m64_e128_k8_cuda";
pub(super) const FUSED_ROUTER_M8_M64_FAST: &str =
    "router_sigmoid_top8_align8_m64_fast_e128_k8_cuda";
pub(super) const FUSED_ROUTER_M16_M64_FAST: &str =
    "router_sigmoid_top8_align16_m64_fast_e128_k8_cuda";
pub(super) const FAST_MOE_ALIGN: [&str; 3] = [
    "marlin_moe_align8_fast_e128_k8",
    "marlin_moe_align16_fast_e128_k8",
    "marlin_moe_align32_fast_e128_k8",
];

pub(super) const FAST_MOE_ALIGN64: &str = "marlin_moe_align64_fast_e128_k8";

const INKLING_MOE_OPTIONAL: [&str; 29] = [
    "marlin_moe_align16_e128_k8",
    "marlin_moe_align32_e128_k8",
    "marlin_mxfp8_m8_k64_n256_t128_s3",
    MXFP8_M8_S3,
    MXFP8_M32_S3,
    MXFP8_M32_N256,
    MXFP8_M32_N256_SWIGLU,
    "marlin_mxfp8_m16_k64_n256_t128_s3",
    "marlin_mxfp8_m16_k64_n128_t128_s3",
    MXFP8_SWIGLU_NAMES[0],
    MXFP8_SWIGLU_NAMES[1],
    MXFP8_SWIGLU_NAMES[2],
    MXFP8_SWIGLU_NAMES[3],
    MXFP8_SWIGLU_NAMES[4],
    MXFP8_SWIGLU_NAMES[5],
    FUSED_ROUTER_M8,
    FUSED_ROUTER_M16,
    FUSED_ROUTER_M8_M64,
    FUSED_ROUTER_M16_M64,
    FUSED_ROUTER_M8_M64_FAST,
    FUSED_ROUTER_M16_M64_FAST,
    FAST_MOE_ALIGN[0],
    FAST_MOE_ALIGN[1],
    FAST_MOE_ALIGN[2],
    FAST_MOE_ALIGN64,
    MXFP8_M64_KERNEL_NAMES[0],
    MXFP8_M64_KERNEL_NAMES[1],
    MXFP8_M64_KERNEL_NAMES[2],
    MXFP8_M64_KERNEL_NAMES[3],
];

pub(super) fn moe_align_kernel(block_size: u32) -> &'static str {
    match block_size {
        8 => "marlin_moe_align8_e128_k8",
        16 => "marlin_moe_align16_e128_k8",
        32 => "marlin_moe_align32_e128_k8",
        _ => unreachable!("validated Inkling MoE block size"),
    }
}

pub(super) fn fast_moe_align_kernel(block_size: u32) -> &'static str {
    match block_size {
        8 => FAST_MOE_ALIGN[0],
        16 => FAST_MOE_ALIGN[1],
        32 => FAST_MOE_ALIGN[2],
        64 => FAST_MOE_ALIGN64,
        _ => unreachable!("validated Inkling MoE block size"),
    }
}

fn is_mxfp8_gemm(name: &str) -> bool {
    name.starts_with("marlin_mxfp8_m")
}

const INKLING_MOE_REQUIRED: [&str; 7] = [
    "marlin_repack_mxfp8",
    "marlin_mxfp8_process_scales",
    "marlin_moe_align8_e128_k8",
    "router_sigmoid_top8_bf16_cuda",
    "router_sigmoid_top8_f32_cuda",
    "softcapped_swiglu_interleaved_cuda",
    "moe_reduce_top8_bf16_cuda",
];

const INKLING_ATTN_REQUIRED: [&str; 4] = [
    "inkling_qkv_prep_cuda",
    "inkling_swa_attn_cuda",
    "inkling_global_attn_split_cuda",
    "inkling_global_attn_merge_cuda",
];

pub(super) const SWA_SPLIT: &str = "inkling_swa_attn_split_cuda";
pub(super) const SWA_BM5_SPLIT: &str = "inkling_swa_prefill_bm5_split_cuda";
pub(super) const SWA_BM20_TC: &str = "inkling_swa_prefill_bm20_tc_cuda";
pub(super) const SWA_BM20_TC_SPLIT: &str = "inkling_swa_prefill_bm20_tc_split_cuda";
pub(super) const FAST_ATTN_MERGE: &str = "inkling_global_attn_merge_fast_cuda";
pub(super) const SWA_BM20_SPLIT: &str = "inkling_swa_prefill_bm20_split_cuda";
pub(super) const SWA_BM20_SPLIT_FAST: &str = "inkling_swa_prefill_bm20_split_fast_cuda";
pub(super) const GLOBAL_BM20_FAST: &str = "inkling_global_prefill_bm20_fast_cuda";
const GLOBAL_BM20_FAST_SMEM_BYTES: u32 = 54_512;
pub(super) const GLOBAL_BM20_WEIGHTED: &str = "inkling_global_prefill_bm20_weighted_cuda";
pub(super) const GLOBAL_BM80: &str = "inkling_global_prefill_bm80_cuda";
const GLOBAL_BM80_SMEM_BYTES: u32 = 92_800;

pub(super) const PACKED_QKV_PREP: &str = "inkling_qkv_prep_packed_cuda";

const BM20_PREFILL_KERNELS: [&str; 2] = [
    "inkling_swa_prefill_bm20_cuda",
    "inkling_global_prefill_bm20_cuda",
];
const SWA_BASE_STRIDE_KERNELS: [&str; 2] = ["inkling_qkv_prep_cuda", "inkling_swa_attn_cuda"];
const SWA_SPLITK_STRIDE_KERNELS: [&str; 2] = [SWA_SPLIT, SWA_BM5_SPLIT];

const INKLING_ATTN_OPTIONAL: [&str; 18] = [
    PACKED_QKV_PREP,
    "inkling_rel_logits_cuda",
    "inkling_swa_prefill_bm5_cuda",
    "inkling_global_prefill_bm5_cuda",
    "dspark_ctx_kv_rope_cache_cuda",
    "dspark_bidir_block_attn_cuda",
    BM20_PREFILL_KERNELS[0],
    BM20_PREFILL_KERNELS[1],
    GLOBAL_BM20_WEIGHTED,
    GLOBAL_BM20_FAST,
    SWA_SPLIT,
    SWA_BM5_SPLIT,
    SWA_BM20_SPLIT,
    SWA_BM20_SPLIT_FAST,
    SWA_BM20_TC,
    SWA_BM20_TC_SPLIT,
    FAST_ATTN_MERGE,
    GLOBAL_BM80,
];

const INKLING_OPS_REQUIRED: [&str; 13] = [
    "attn_residual_cuda",
    "dual_rmsnorm_concat_bf16_cuda",
    "message_gate_apply_cuda",
    "message_gate_fused_cuda",
    "rmsnorm_f32_to_bf16_cuda",
    "rmsnorm_bf16_to_bf16_cuda",
    "bf16_to_f32_cuda",
    "residual_add_f32_to_bf16_cuda",
    "static_sconv4_cuda",
    "dynamic_sconv4_cuda",
    "sconv4_commit_cuda",
    "lm_topk_softcap_f32_split_cuda",
    "lm_topk_softcap_f32_merge_cuda",
];

pub(super) const ROUTER_GEMM: &str = "router_gemm_bf16_cuda";
pub(super) const MOE_SCONV_W16: &str = "static_sconv4_moe_epilogue_w16_cuda";
pub(super) const MOE_REDUCE_VEC8: &str = "moe_reduce_top8_vec8_bf16_cuda";
pub(super) const MOE_SCONV_VEC8: &str = "static_sconv4_moe_epilogue_vec8_cuda";
pub(super) const MOE_SCONV_TILED: &str = "static_sconv4_moe_epilogue_tiled_cuda";
pub(super) const MOE_SCONV_ADVANCE: &str = "sconv4_advance_state_moe_cuda";
pub(super) const MOE_SCONV_TILE_TOKENS: usize = 32;
pub(super) const ATTN_RESIDUAL_V3: &str = "attn_residual_fast_v3_cuda";
pub(super) const ATTN_RESIDUAL_NORM_V3: &str = "attn_residual_rmsnorm_bf16_v3_cuda";

pub(super) const DUAL_RMSNORM_VEC4: &str = "dual_rmsnorm_concat_vec4_cuda";
pub(super) const BATCHED_DUAL_RMSNORM_VEC4: &str = "batched_dual_rmsnorm_concat_vec4_cuda";
pub(super) const MGATE_RMSNORM_VEC4: &str = "message_gate_apply_fg_rmsnorm_vec4_cuda";

pub(super) const SCONV_EPILOGUE_VEC8: &str = "static_sconv4_epilogue_vec8_cuda";
pub(super) const KV_SCONV_STRIDED_VEC8: &str = "static_kv_sconv4_strided_vec8_cuda";
pub(super) const KV_SCONV_STRIDED_PAR: &str = "static_kv_sconv4_strided_par_cuda";
pub(super) const KV_SCONV_ADVANCE_STRIDED: &str = "sconv4_advance_state_dual_strided_cuda";
pub(super) const SCONV_EPILOGUE_PAR_VEC4: &str = "static_sconv4_epilogue_par_vec4_cuda";
pub(super) const FAST_SCONV_V3: [&str; 5] = [
    SCONV_EPILOGUE_VEC8,
    KV_SCONV_STRIDED_VEC8,
    KV_SCONV_STRIDED_PAR,
    KV_SCONV_ADVANCE_STRIDED,
    SCONV_EPILOGUE_PAR_VEC4,
];

pub(super) const ATTN_RESIDUAL_VEC4: &str = "attn_residual_fast_vec4_cuda";
pub(super) const ATTN_RESIDUAL_NORM_VEC4: &str = "attn_residual_rmsnorm_vec4_cuda";
pub(super) const ATTN_RESIDUAL_SMALLM: &str = "attn_residual_fast_smallm_cuda";
pub(super) const ATTN_RESIDUAL_NORM_SMALLM: &str = "attn_residual_rmsnorm_smallm_cuda";
pub(super) const SKINNY_BF16: &str = "bf16_gemm_skinny_bf16_cuda";
pub(super) const SKINNY_F32: &str = "bf16_gemm_skinny_f32_cuda";
pub(super) const SKINNY_BATCHED_SMALLN: &str = "bf16_gemm_skinny_batched_smalln_bf16_cuda";
pub(super) const SKINNY_BATCHED_K64: &str = "bf16_gemm_skinny_batched_k64_f32_cuda";
pub(super) const SKINNY_TC_REG_BF16: &str = "bf16_gemm_tc_reg_bf16_cuda";
pub(super) const SKINNY_TC_REG_F32: &str = "bf16_gemm_tc_reg_f32_cuda";
pub(super) const SKINNY_TC_REG_TILE_N: u32 = 8;
const SKINNY_TC_REG_GEMMS: [&str; 2] = [SKINNY_TC_REG_BF16, SKINNY_TC_REG_F32];
const SKINNY_GEMMS: [&str; 4] = [
    SKINNY_BF16,
    SKINNY_F32,
    SKINNY_BATCHED_SMALLN,
    SKINNY_BATCHED_K64,
];
const SMALLM_ATTN_RESIDUALS: [&str; 2] = [ATTN_RESIDUAL_SMALLM, ATTN_RESIDUAL_NORM_SMALLM];
pub(super) const MOE_SCONV_PAR8: &str = "static_sconv4_moe_epilogue_par8_cuda";
pub(super) const MOE_SCONV_ADVANCE_VEC8: &str = "sconv4_advance_state_moe_vec8_cuda";

const FUSED_PROJECTION_OPS: [&str; 4] = [
    "unpack_qrsg_bf16_cuda",
    "unpack_kv_bf16_cuda",
    "message_gate_apply_fg_cuda",
    "static_sconv4_epilogue_cuda",
];

const FAST_OPS: [&str; 7] = [
    "attn_residual_fast_cuda",
    "attn_residual_rmsnorm_bf16_cuda",
    "static_sconv4_par_cuda",
    "static_sconv4_epilogue_par_cuda",
    "dynamic_sconv4_par_cuda",
    "sconv4_advance_state_cuda",
    "sconv4_commit_batched_cuda",
];

pub(crate) const LOOP_CD_STATS: &str = "loop_cd_logits_stats_split_f32_cuda";
pub(crate) const LOOP_CD_APPLY: &str = "loop_cd_logits_apply_f32_cuda";
const LOOP_CD_KERNELS: [&str; 2] = [LOOP_CD_STATS, LOOP_CD_APPLY];

const INKLING_OPS_OPTIONAL: [&str; 66] = [
    LOOP_CD_STATS,
    LOOP_CD_APPLY,
    SCONV_EPILOGUE_VEC8,
    KV_SCONV_STRIDED_VEC8,
    KV_SCONV_STRIDED_PAR,
    KV_SCONV_ADVANCE_STRIDED,
    SCONV_EPILOGUE_PAR_VEC4,
    "dflare_mix_norm_cuda",
    "fused_add_rmsnorm_bf16_cuda",
    "silu_mul_bf16_cuda",
    "dspark_markov_rnn_step_cuda",
    "dspark_add_bias_softcap_bf16_cuda",
    "lm_topk_softcap_bf16_split_cuda",
    "lm_topk_softcap_bf16_merge_cuda",
    "unpack_qrsg_bf16_cuda",
    "unpack_kv_bf16_cuda",
    "message_gate_apply_fg_cuda",
    "static_sconv4_epilogue_cuda",
    "attn_residual_fast_cuda",
    "attn_residual_rmsnorm_bf16_cuda",
    "static_sconv4_par_cuda",
    "static_sconv4_epilogue_par_cuda",
    "dynamic_sconv4_par_cuda",
    "sconv4_advance_state_cuda",
    "sconv4_commit_batched_cuda",
    "dspark_pack_rnn_in_cuda",
    "dspark_markov_rnn_step_aug_cuda",
    "lm_argmax_softcap_f32_split_cuda",
    "lm_argmax_softcap_f32_merge_cuda",
    "dspark_add_bias_softcap_argmax_bf16_split_cuda",
    "lm_argmax_softcap_bf16_merge_cuda",
    "dspark_markov_head_argmax_split_cuda",
    "dspark_gather_taps_cuda",
    "message_gate_up_apply_tc_cuda",
    "attn_residual_fast_v2_cuda",
    "attn_residual_rmsnorm_bf16_v2_cuda",
    "batched_dual_rmsnorm_concat_bf16_cuda",
    "message_gate_apply_fg_rmsnorm_bf16_cuda",
    "static_sconv4_moe_epilogue_cuda",
    "static_sconv4_epilogue_64_cuda",
    "static_kv_sconv4_cuda",
    "static_kv_sconv4_par_cuda",
    "sconv4_advance_state_dual_cuda",
    ROUTER_GEMM,
    MOE_SCONV_W16,
    MOE_REDUCE_VEC8,
    MOE_SCONV_VEC8,
    MOE_SCONV_TILED,
    MOE_SCONV_ADVANCE,
    ATTN_RESIDUAL_V3,
    ATTN_RESIDUAL_NORM_V3,
    ATTN_RESIDUAL_VEC4,
    ATTN_RESIDUAL_NORM_VEC4,
    ATTN_RESIDUAL_SMALLM,
    ATTN_RESIDUAL_NORM_SMALLM,
    SKINNY_BF16,
    SKINNY_F32,
    SKINNY_BATCHED_SMALLN,
    SKINNY_BATCHED_K64,
    SKINNY_TC_REG_BF16,
    SKINNY_TC_REG_F32,
    MOE_SCONV_PAR8,
    MOE_SCONV_ADVANCE_VEC8,
    DUAL_RMSNORM_VEC4,
    BATCHED_DUAL_RMSNORM_VEC4,
    MGATE_RMSNORM_VEC4,
];

struct MarlinGemmConfig {
    spec: KernelSpec,
    registers: i32,
}

pub(crate) struct Inkling2Kernels<'ctx> {
    sms: i32,
    max_shared: i32,
    nvfp4_dual_global_scale: bool,
    nvfp4_gemms: Vec<MarlinGemmConfig>,
    nvfp4_fast: Option<MarlinFastBackend<'ctx>>,
    mxfp8_gemms: Vec<MarlinGemmConfig>,
    specs: HashMap<String, KernelSpec>,
    functions: HashMap<String, Function<'ctx>>,
}

impl<'ctx> Inkling2Kernels<'ctx> {
    pub(crate) fn load(
        ctx: &'ctx Context,
        dirs: &Inkling2KernelDirs,
        options: &Inkling2ExecutorOptions,
    ) -> Result<Self, ExecutorError> {
        let wave11 = options.moe_m64 || options.attnres_vec4 || options.moe_sconv_par8;
        let wave12 =
            options.swa_bm20_split_fast || options.global_bm20_fast || options.fast_router_m64;
        let wave13 = options.skinny_bf16_gemm || options.attnres_smallm;
        let read_manifest = |directory: &Path, pack| {
            let manifest =
                KernelManifest::read_native(directory, pack).map_err(|error| match error {
                    ExecutorError::Manifest(_) => error,
                    _ if wave11 || wave12 || wave13 || options.skinny_bf16_tc_reg => {
                        ExecutorError::Manifest(format!("{pack}: {error}"))
                    }
                    _ => error,
                })?;
            if let Some(spec) = manifest
                .kernels
                .iter()
                .find(|spec| !spec.variants.is_empty())
            {
                return Err(ExecutorError::Manifest(format!(
                    "{pack} kernel {} does not support variants",
                    spec.name
                )));
            }
            Ok(manifest)
        };
        let nvfp4_manifest = read_manifest(&dirs.marlin_moe, "marlin_moe")?;
        let fast_manifest = dirs
            .marlin_moe_fast
            .as_ref()
            .map(|dir| read_manifest(dir, "marlin_moe_fast"))
            .transpose()?;
        let moe_manifest = read_manifest(&dirs.inkling_moe_cuda, "inkling_moe_cuda")?;
        let attn_manifest = read_manifest(&dirs.inkling_attn_cuda, "inkling_attn_cuda")?;
        let mut ops_manifest = read_manifest(&dirs.inkling_ops_cuda, "inkling_ops_cuda")?;
        if options.loop_cd_logits {
            require_entries(
                &ops_manifest,
                &LOOP_CD_KERNELS,
                "--inkling-loop-cd-logits requires",
                "inkling_ops_cuda",
            )?;
        }
        if options.skinny_bf16_tc_reg {
            require_entries(
                &ops_manifest,
                &SKINNY_TC_REG_GEMMS,
                "--inkling-skinny-bf16-tc-reg requires",
                "inkling_ops_cuda",
            )?;
        }
        let forced_block = fast_manifest
            .as_ref()
            .zip(
                dirs.marlin_moe_fast_config
                    .as_deref()
                    .filter(|&name| name != "auto"),
            )
            .and_then(|(manifest, name)| manifest.kernels.iter().find(|spec| spec.name == name))
            .and_then(|spec| spec.constexprs.get("MOE_BLOCK_SIZE"))
            .copied();
        validate_wave11_manifests(
            options,
            fast_manifest.as_ref(),
            &moe_manifest,
            &ops_manifest,
        )?;

        let sms = ctx.multi_processor_count()?;
        let max_shared = ctx.max_shared_memory_per_block_optin()?;
        if sms <= 0 || max_shared <= 0 {
            return Err(ExecutorError::Manifest(
                "invalid SM/shared-memory device attributes".to_owned(),
            ));
        }

        let (moe_images, attn_images) = validate_wave12_manifests(
            options,
            forced_block,
            &dirs.inkling_moe_cuda,
            &moe_manifest,
            &dirs.inkling_attn_cuda,
            &attn_manifest,
            max_shared as u32,
        )?;
        for (enabled, names, requirement) in [
            (
                options.skinny_bf16_gemm,
                SKINNY_GEMMS.as_slice(),
                "--inkling-skinny-bf16-gemm requires",
            ),
            (
                options.attnres_smallm,
                SMALLM_ATTN_RESIDUALS.as_slice(),
                "--inkling-attnres-smallm requires",
            ),
        ] {
            if enabled {
                require_entries(&ops_manifest, names, requirement, "inkling_ops_cuda")?;
            }
        }
        let ops_images = prepare_native_pack(
            &dirs.inkling_ops_cuda,
            "inkling_ops_cuda",
            &ops_manifest,
            &INKLING_OPS_REQUIRED,
            &INKLING_OPS_OPTIONAL,
            validate_inkling_ops_spec,
            max_shared as u32,
        )?;
        let nvfp4_images = prepare_native_pack(
            &dirs.marlin_moe,
            "marlin_moe",
            &nvfp4_manifest,
            &NVFP4_GEMM_NAMES
                .iter()
                .chain(&NVFP4_REQUIRED_PREPROCESS)
                .copied()
                .collect::<Vec<_>>(),
            &NVFP4_OPTIONAL_ALIGN,
            validate_marlin_nvfp4_spec,
            max_shared as u32,
        )?;
        for spec in &nvfp4_manifest.kernels {
            if NVFP4_GEMM_NAMES.contains(&spec.name.as_str()) {
                validate_nvfp4_gemm_config(spec, max_shared - 512)?;
            }
        }
        let nvfp4_dual_global_scale = parse_dual_w13_global_scale(
            nvfp4_manifest
                .kernels
                .iter()
                .find(|spec| spec.name == "marlin_nvfp4_process_global_scales")
                .expect("validated marlin_nvfp4_process_global_scales"),
        )?;
        for spec in &nvfp4_manifest.kernels {
            if NVFP4_GEMM_NAMES.contains(&spec.name.as_str())
                && parse_dual_w13_global_scale(spec)? != nvfp4_dual_global_scale
            {
                return Err(ExecutorError::Manifest(format!(
                    "marlin_moe kernel {} disagrees with marlin_nvfp4_process_global_scales on {DUAL_W13_GLOBAL_SCALE_KEY}",
                    spec.name
                )));
            }
        }
        let fast = dirs
            .marlin_moe_fast
            .as_ref()
            .zip(fast_manifest)
            .map(|(dir, manifest)| {
                MarlinFastBackend::prepare(
                    dir,
                    dirs.marlin_moe_fast_config.as_deref(),
                    manifest,
                    max_shared,
                )
            })
            .transpose()?;
        let moe_images = match moe_images {
            Some(images) => images,
            None => prepare_moe_images(&dirs.inkling_moe_cuda, &moe_manifest, max_shared as u32)?,
        };
        let attn_images = match attn_images {
            Some(images) => images,
            None => {
                prepare_attn_images(&dirs.inkling_attn_cuda, &attn_manifest, max_shared as u32)?
            }
        };
        let mut names = HashSet::new();
        for spec in [
            &nvfp4_manifest,
            &moe_manifest,
            &attn_manifest,
            &ops_manifest,
        ]
        .into_iter()
        .flat_map(|manifest| &manifest.kernels)
        {
            if !names.insert(&spec.name) {
                return Err(ExecutorError::Manifest(format!(
                    "duplicate kernel {} across Inkling2 kernel packs",
                    spec.name
                )));
            }
        }

        for (block, enabled) in [
            (8, true),
            (16, options.marlin_m16_moe || forced_block == Some(16)),
            (32, options.marlin_m32_moe || forced_block == Some(32)),
        ] {
            let name = moe_align_kernel(block);
            if enabled
                && let Some(spec) = moe_manifest.kernels.iter().find(|spec| spec.name == name)
            {
                let capacity = spec.constexprs["MAX_TOKENS"] as usize;
                if options.max_step_tokens > capacity {
                    return Err(ExecutorError::Manifest(format!(
                        "{name} MAX_TOKENS={capacity} cannot support max_step_tokens={}; rebuild inkling_moe_cuda",
                        options.max_step_tokens
                    )));
                }
            }
        }

        let (mut specs, mut functions) = load_native_pack(
            ctx,
            nvfp4_manifest,
            nvfp4_images,
            |spec| NVFP4_GEMM_NAMES.contains(&spec.name.as_str()),
            max_shared as u32,
        )?;
        let mut nvfp4_gemms = Vec::with_capacity(NVFP4_GEMM_NAMES.len());
        for name in NVFP4_GEMM_NAMES {
            let spec = specs[name].clone();
            let registers = functions[name].num_registers()?;
            nvfp4_gemms.push(MarlinGemmConfig { spec, registers });
        }
        let nvfp4_fast = fast
            .map(|prepared| MarlinFastBackend::load_prepared(ctx, prepared, sms))
            .transpose()?;
        if let Some(fast) = &nvfp4_fast
            && fast.has_dual_w13_global_scale() != nvfp4_dual_global_scale
        {
            return Err(ExecutorError::Manifest(format!(
                "marlin_moe (dual_w13_global_scale={nvfp4_dual_global_scale}) and marlin_moe_fast \
                 (dual_w13_global_scale={}) disagree on the NVFP4 global-scale layout; rebuild both packs together",
                fast.has_dual_w13_global_scale(),
            )));
        }
        let (moe_specs, moe_fns) = load_native_pack(
            ctx,
            moe_manifest,
            moe_images,
            needs_moe_optin_smem,
            max_shared as u32,
        )?;
        let mut mxfp8_gemms = Vec::new();
        for name in MXFP8_GEMM_NAMES.into_iter().chain(
            INKLING_MOE_OPTIONAL
                .into_iter()
                .filter(|name| is_mxfp8_gemm(name)),
        ) {
            let Some(spec) = moe_specs.get(name).cloned() else {
                continue;
            };
            let registers = moe_fns[name].num_registers()?;
            mxfp8_gemms.push(MarlinGemmConfig { spec, registers });
        }
        specs.extend(moe_specs);
        functions.extend(moe_fns);

        let (attn_specs, attn_fns) = load_native_pack(
            ctx,
            attn_manifest,
            attn_images,
            needs_attn_optin_smem,
            max_shared as u32,
        )?;
        specs.extend(attn_specs);
        functions.extend(attn_fns);

        if !options.loop_cd_logits {
            ops_manifest
                .kernels
                .retain(|spec| !LOOP_CD_KERNELS.contains(&spec.name.as_str()));
        }
        let (ops_specs, ops_fns) =
            load_native_pack(ctx, ops_manifest, ops_images, |_| false, max_shared as u32)?;
        specs.extend(ops_specs);
        functions.extend(ops_fns);

        Ok(Self {
            sms,
            max_shared,
            nvfp4_dual_global_scale,
            nvfp4_gemms,
            nvfp4_fast,
            mxfp8_gemms,
            specs,
            functions,
        })
    }

    pub(crate) fn sms(&self) -> i32 {
        self.sms
    }

    pub(super) fn has_dual_w13_global_scale(&self) -> bool {
        self.nvfp4_dual_global_scale
    }

    pub(crate) fn function(&self, name: &str) -> &Function<'ctx> {
        &self.functions[name]
    }

    pub(crate) fn has_function(&self, name: &str) -> bool {
        self.functions.contains_key(name)
    }

    pub(crate) fn supports_swa_slot_stride(&self, name: &str) -> bool {
        self.specs
            .get(name)
            .and_then(|spec| spec.constexprs.get("SWA_RING_USES_SLOT_STRIDE"))
            == Some(&1)
    }

    pub(super) fn has_greedy_argmax_ops(&self) -> bool {
        self.has_function("lm_argmax_softcap_f32_split_cuda")
            && self.has_function("lm_argmax_softcap_f32_merge_cuda")
    }

    pub(crate) fn has_fused_projection_ops(&self) -> bool {
        FUSED_PROJECTION_OPS
            .into_iter()
            .all(|name| self.has_function(name))
    }

    pub(crate) fn has_prefill_bm5_attn(&self) -> bool {
        self.has_function("inkling_swa_prefill_bm5_cuda")
            && self.has_function("inkling_global_prefill_bm5_cuda")
    }

    pub(crate) fn has_fast_ops(&self) -> bool {
        FAST_OPS.into_iter().all(|name| self.has_function(name))
    }

    pub(crate) fn has_fast_ops_v2(&self) -> bool {
        [
            "attn_residual_fast_v2_cuda",
            "attn_residual_rmsnorm_bf16_v2_cuda",
            "batched_dual_rmsnorm_concat_bf16_cuda",
            "message_gate_apply_fg_rmsnorm_bf16_cuda",
            "static_sconv4_moe_epilogue_cuda",
            "static_sconv4_epilogue_64_cuda",
            "static_kv_sconv4_cuda",
            "static_kv_sconv4_par_cuda",
            "sconv4_advance_state_dual_cuda",
        ]
        .into_iter()
        .all(|name| self.has_function(name))
    }

    pub(crate) fn has_prefill_bm20_attn(&self) -> bool {
        BM20_PREFILL_KERNELS
            .into_iter()
            .all(|name| self.has_function(name))
    }

    pub(crate) fn has_swa_splitk_attn(&self) -> bool {
        SWA_BASE_STRIDE_KERNELS
            .into_iter()
            .chain(SWA_SPLITK_STRIDE_KERNELS)
            .all(|name| self.supports_swa_slot_stride(name))
    }

    pub(crate) fn has_moe_fused_swiglu(&self, marlin_m16: bool) -> bool {
        self.nvfp4_fast
            .as_ref()
            .is_some_and(MarlinFastBackend::has_swiglu_kernels)
            && MXFP8_SWIGLU_NAMES[..4]
                .iter()
                .filter(|name| marlin_m16 || name.starts_with("marlin_mxfp8_m8_"))
                .all(|name| self.has_function(name))
    }

    pub(crate) fn has_m16_moe(&self) -> bool {
        self.has_function("marlin_moe_align16_e128_k8")
            && self
                .nvfp4_fast
                .as_ref()
                .is_none_or(MarlinFastBackend::has_m16_kernels)
            && self.mxfp8_gemms.iter().any(|config| {
                config.spec.constexprs["MOE_BLOCK_SIZE"] == 16
                    && config.spec.constexprs.get("FUSE_SWIGLU") != Some(&1)
            })
    }

    pub(crate) fn has_m32_moe(&self) -> bool {
        self.max_align_tokens(32) != 0
            && self.has_function(MXFP8_M32_S3)
            && self
                .nvfp4_fast
                .as_ref()
                .is_some_and(MarlinFastBackend::has_m32_kernels)
    }

    pub(crate) fn has_m32_moe_swiglu(&self) -> bool {
        self.has_function(MXFP8_SWIGLU_NAMES[5])
            && self
                .nvfp4_fast
                .as_ref()
                .is_some_and(MarlinFastBackend::has_m32_swiglu_kernel)
    }

    pub(super) fn has_m32_n256_moe(&self, fuse_swiglu: bool) -> bool {
        self.has_function(MXFP8_M32_N256)
            && (!fuse_swiglu || self.has_function(MXFP8_M32_N256_SWIGLU))
            && self
                .nvfp4_fast
                .as_ref()
                .is_some_and(|fast| fast.has_m32_n256_kernels(fuse_swiglu))
    }

    pub(super) fn enable_m32_n256_moe(&mut self) {
        if let Some(fast) = &mut self.nvfp4_fast {
            fast.prefer_m32_n256 = true;
        }
    }

    pub(crate) fn has_mxfp8_s3(&self, fuse_swiglu: bool) -> bool {
        self.has_function(MXFP8_M8_S3) && (!fuse_swiglu || self.has_function(MXFP8_SWIGLU_NAMES[4]))
    }

    pub(crate) fn max_align_tokens(&self, block_size: u32) -> usize {
        self.specs
            .get(moe_align_kernel(block_size))
            .map_or(0, |spec| spec.constexprs["MAX_TOKENS"] as usize)
    }

    pub(crate) fn forced_moe_block_size(&self) -> Option<u32> {
        self.nvfp4_fast
            .as_ref()
            .and_then(MarlinFastBackend::forced_moe_block_size)
    }

    pub(crate) fn has_marlin_moe_fast(&self) -> bool {
        self.nvfp4_fast.is_some()
    }

    pub(crate) fn config(
        &self,
        name: &str,
        grid: [u32; 3],
        shared_memory_bytes: u32,
    ) -> LaunchConfig {
        let spec = &self.specs[name];
        LaunchConfig::new(grid, [spec.num_warps * 32, 1, 1], shared_memory_bytes)
    }

    pub(crate) fn shared_memory_bytes(&self, name: &str) -> u32 {
        self.specs[name].shared_memory_bytes
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn select_nvfp4(
        &self,
        prob_m: u32,
        prob_n: u32,
        prob_k: u32,
        top_k: u32,
        exact_cache_smem: bool,
        e128_select: bool,
        moe_block_size: u32,
        fuse_swiglu: bool,
    ) -> Result<MarlinLaunch<'_, 'ctx>, ExecutorError> {
        if let Some(fast) = &self.nvfp4_fast {
            let moe_block_size = if moe_block_size == 64 {
                64
            } else {
                fast.forced_moe_block_size().unwrap_or(moe_block_size)
            };
            return if e128_select || moe_block_size >= 16 {
                if fuse_swiglu {
                    fast.select_for_experts_with_swiglu(
                        prob_m,
                        prob_n,
                        prob_k,
                        top_k,
                        128,
                        moe_block_size,
                        true,
                    )
                } else {
                    fast.select_for_experts(prob_m, prob_n, prob_k, top_k, 128, moe_block_size)
                }
            } else {
                fast.select_with_swiglu(prob_m, prob_n, prob_k, top_k, fuse_swiglu)
            };
        }
        if fuse_swiglu {
            return Err(ExecutorError::Manifest(
                "NVFP4 fused SwiGLU requires --marlin-moe-fast".to_owned(),
            ));
        }
        self.select_from(
            self.nvfp4_gemms.iter(),
            prob_m,
            prob_n,
            prob_k,
            top_k,
            exact_cache_smem,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn select_mxfp8(
        &self,
        prob_m: u32,
        prob_n: u32,
        prob_k: u32,
        top_k: u32,
        e128_select: bool,
        moe_block_size: u32,
        fuse_swiglu: bool,
        mxfp8_s3_moe: bool,
    ) -> Result<MarlinLaunch<'_, 'ctx>, ExecutorError> {
        let m32_n256_enabled = self
            .nvfp4_fast
            .as_ref()
            .is_some_and(MarlinFastBackend::m32_n256_enabled);
        let m64_n256_enabled = self
            .nvfp4_fast
            .as_ref()
            .is_some_and(|fast| fast.prefer_m32_n256);
        let compatible = self.mxfp8_gemms.iter().filter(|config| {
            config.spec.constexprs["MOE_BLOCK_SIZE"] == moe_block_size
                && (config.spec.constexprs.get("FUSE_SWIGLU") == Some(&1)) == fuse_swiglu
                && (mxfp8_s3_moe || config.spec.name != MXFP8_SWIGLU_NAMES[4])
                && (m32_n256_enabled
                    || moe_block_size != 32
                    || config.spec.constexprs["THREAD_N"] != 256)
                && (m64_n256_enabled
                    || moe_block_size != 64
                    || config.spec.constexprs["THREAD_N"] != 256)
        });
        if moe_block_size == 8 && mxfp8_s3_moe {
            let configs = compatible.filter(|config| {
                config.spec.constexprs["STAGES"] == 3 && config.spec.constexprs["THREAD_N"] == 128
            });
            return self.select_from(configs, prob_m, prob_n, prob_k, top_k, true);
        }
        let has_compatible_s3 = compatible.clone().any(|config| {
            config.spec.constexprs["STAGES"] == 3
                && prob_k.is_multiple_of(config.spec.constexprs["THREAD_K"])
                && prob_n.is_multiple_of(config.spec.constexprs["THREAD_N"])
        });
        let fast_mxfp8 = moe_block_size >= 16 || (e128_select && has_compatible_s3);
        if !fast_mxfp8 {
            let configs =
                compatible.filter(|config| config.spec.constexprs["STAGES"] == MXFP8_STAGES);
            return self.select_from(configs, prob_m, prob_n, prob_k, top_k, true);
        }
        let configs = compatible;
        let sms = self.sms as u32;
        let pairs = prob_m.saturating_mul(top_k);
        configs.filter_map(|config| {
            let k = config.spec.constexprs["THREAD_K"];
            let n = config.spec.constexprs["THREAD_N"];
            let threads = config.spec.constexprs["THREADS"];
            let stages = config.spec.constexprs["STAGES"];
            if !prob_k.is_multiple_of(k) || !prob_n.is_multiple_of(n) {
                return None;
            }
            let cache = config.spec.shared_memory_bytes;
            let max_shared = self.max_shared as u32;
            let reg_size = config.registers.max(1) as u32 * threads * 4;
            let single_k_warp = n == 256 && threads == 128;
            let cap = match (single_k_warp, prob_k >= 2304 && pairs >= 512) {
                (true, true) => 2,
                (true, false) => 3,
                _ => 4,
            };
            let tiles_n = prob_n / n;
            let tiles = pairs.min(128).saturating_mul(tiles_n);
            let work = pairs.saturating_mul(tiles_n).saturating_mul(4);
            let register_limit = if moe_block_size == 64 {
                m64_ctas_per_sm(config.registers, threads)
            } else {
                255 * 1024 / reg_size
            };
            let allow = register_limit
                .min(max_shared / (cache + 1536))
                .min(work / sms)
                .clamp(1, cap);
            if allow > 1 && cache > max_shared / allow - 1024 {
                return None;
            }
            let grid = if single_k_warp { (sms * allow).min(tiles) } else { sms * allow };
            let key = (moe_block_size >= 32 && n == 256, stages == 3, threads < n, tiles >= grid, grid / sms * threads, n, k);
            Some((key, MarlinLaunch {
                spec: &config.spec,
                function: &self.functions[&config.spec.name],
                grid,
                shared_memory: cache,
            }))
        }).max_by_key(|(key, _)| *key).map(|(_, launch)| launch).ok_or_else(|| {
            ExecutorError::Manifest(format!(
                "no MXFP8 Marlin config supports M={prob_m} N={prob_n} K={prob_k} MOE_BLOCK_SIZE={moe_block_size}"
            ))
        })
    }

    fn select_from<'a>(
        &'a self,
        gemms: impl Iterator<Item = &'a MarlinGemmConfig>,
        prob_m: u32,
        prob_n: u32,
        prob_k: u32,
        top_k: u32,
        exact_cache_smem: bool,
    ) -> Result<MarlinLaunch<'a, 'ctx>, ExecutorError> {
        let mut best: Option<MarlinLaunch<'a, 'ctx>> = None;
        let mut best_count = 0_u32;
        for config in gemms {
            let thread_k = config.spec.constexprs["THREAD_K"];
            let thread_n = config.spec.constexprs["THREAD_N"];
            let threads = config.spec.constexprs["THREADS"];
            if !prob_k.is_multiple_of(thread_k) || !prob_n.is_multiple_of(thread_n) {
                continue;
            }
            let cache = config.spec.shared_memory_bytes;
            let reg_size = config.registers.max(1) as u32 * threads * 4;
            let mut allow = (255 * 1024 / reg_size)
                .min(self.max_shared as u32 / (cache + 1536))
                .clamp(1, 4);
            let work = prob_n / thread_n * prob_m * top_k * 4;
            if work < self.sms as u32 * allow {
                allow = (work / self.sms as u32).max(1);
            }
            if allow > best_count {
                let max_per_cta = if allow > 1 {
                    self.max_shared as u32 / allow - 1024
                } else {
                    self.max_shared as u32
                };
                if cache > max_per_cta {
                    continue;
                }
                best_count = allow;
                best = Some(MarlinLaunch {
                    spec: &config.spec,
                    function: &self.functions[&config.spec.name],
                    grid: self.sms as u32 * allow,
                    shared_memory: if exact_cache_smem { cache } else { max_per_cta },
                });
            }
        }
        best.ok_or_else(|| {
            ExecutorError::Manifest(format!(
                "no Marlin config supports M={prob_m} N={prob_n} K={prob_k}"
            ))
        })
    }
}

/// Exact Rust port of `tools/inkling_attn_cuda.py:global_attn_splits`.
/// Chooses a wave-balanced Split-K count in `1..=GLOBAL_ATTN_MAX_SPLITS`.
pub fn global_attn_splits(tokens: usize, max_position: usize, sm_count: i32) -> u32 {
    let tokens = tokens.max(1);
    let sm_count = usize::try_from(sm_count.max(1)).unwrap_or(1);
    let attended = max_position.saturating_add(1);
    let tiles = attended.div_ceil(ATTN_BN);
    if tiles <= 4 {
        return 1;
    }
    let base = tokens.saturating_mul(ATTN_KV_HEADS);
    let min_tiles_per_split = if base < sm_count { 4 } else { 8 };
    let max_s = (tiles / min_tiles_per_split).clamp(1, GLOBAL_ATTN_MAX_SPLITS);
    wave_balanced_splits(base, max_s, sm_count)
}

/// Exact Rust port of `tools/inkling_attn_cuda.py:swa_attn_splits`.
pub fn swa_attn_splits(
    tokens_or_groups: usize,
    max_position: usize,
    sliding_window: usize,
    sm_count: i32,
) -> u32 {
    let attended = max_position.saturating_add(1).min(sliding_window.max(1));
    let tiles = attended.div_ceil(ATTN_BN);
    let base = tokens_or_groups.max(1).saturating_mul(ATTN_KV_HEADS);
    let sm_count = sm_count.max(1) as usize;
    if tiles <= 6 || base >= sm_count {
        return 1;
    }
    wave_balanced_splits(base, (tiles / 4).min(16), sm_count)
}

/// Lower the Split-K threshold for underfilled decode and BM5 grids.
pub fn swa_fast_attn_splits(
    tokens_or_groups: usize,
    max_position: usize,
    sliding_window: usize,
    sm_count: i32,
) -> u32 {
    let attended = max_position.saturating_add(1).min(sliding_window.max(1));
    let tiles = attended.div_ceil(ATTN_BN);
    if tiles > 6 {
        return swa_attn_splits(tokens_or_groups, max_position, sliding_window, sm_count);
    }
    let base = tokens_or_groups.max(1).saturating_mul(ATTN_KV_HEADS);
    let sm_count = sm_count.max(1) as usize;
    if tiles < 2 || base >= sm_count {
        return 1;
    }
    let max_s = if tiles <= 3 && base <= 16 {
        tiles
    } else {
        (tiles / 2).clamp(1, GLOBAL_ATTN_MAX_SPLITS)
    };
    wave_balanced_splits(base, max_s, sm_count)
}

/// Fill the three CTA slots per SM available to BM20 without starting a second wave.
pub fn swa_bm20_attn_splits(
    num_groups: usize,
    max_position: usize,
    sliding_window: usize,
    sm_count: i32,
) -> u32 {
    let attended = max_position.saturating_add(1).min(sliding_window.max(1));
    let tiles = attended.div_ceil(ATTN_BN);
    let base = num_groups.max(1).saturating_mul(ATTN_KV_HEADS);
    let slot_cap = (sm_count.max(1) as usize).saturating_mul(3);
    if tiles <= 6 || base >= slot_cap {
        return 1;
    }
    let max_s = (tiles / 6)
        .clamp(1, GLOBAL_ATTN_MAX_SPLITS)
        .min(slot_cap / base.max(1));
    wave_balanced_splits(base, max_s, slot_cap)
}

fn wave_balanced_splits(base: usize, max_s: usize, sm_count: usize) -> u32 {
    let max_s = max_s.clamp(1, GLOBAL_ATTN_MAX_SPLITS);
    let desired = sm_count
        .saturating_mul(4)
        .div_ceil(base.max(1))
        .clamp(1, max_s);
    scan_split_waves(base, desired, max_s, sm_count)
}

pub(super) fn swa_bm20_multiwave_splits(
    num_groups: usize,
    max_position: usize,
    sliding_window: usize,
    sm_count: i32,
) -> u32 {
    let tiles = max_position
        .saturating_add(1)
        .min(sliding_window.max(1))
        .div_ceil(ATTN_BN);
    if tiles <= 6 {
        return 1;
    }
    let base = num_groups.max(1).saturating_mul(ATTN_KV_HEADS);
    let slot_cap = (sm_count.max(1) as usize).saturating_mul(3);
    let four_waves = slot_cap.saturating_mul(4);
    let max_s = (tiles / 6)
        .clamp(1, GLOBAL_ATTN_MAX_SPLITS)
        .min(four_waves / base.max(1))
        .max(1);
    let desired = if base < slot_cap {
        // Include a candidate that almost fills the first wave.
        slot_cap / base.max(1)
    } else if base < slot_cap.saturating_mul(2) {
        slot_cap.saturating_mul(3).div_ceil(base.max(1))
    } else {
        four_waves.div_ceil(base.max(1))
    }
    .clamp(1, max_s);
    scan_split_waves(base, desired, max_s, slot_cap)
}

pub(super) fn global_bm20_multiwave_splits(
    num_groups: usize,
    max_position: usize,
    sm_count: i32,
) -> u32 {
    let tiles = max_position.saturating_add(1).div_ceil(ATTN_BN);
    if tiles <= 8 {
        return global_attn_splits(num_groups, max_position, sm_count);
    }
    let base = num_groups.max(1).saturating_mul(ATTN_KV_HEADS);
    let slot_cap = (sm_count.max(1) as usize).saturating_mul(3);
    let max_s = (tiles / 8).clamp(1, GLOBAL_ATTN_MAX_SPLITS);
    let desired = slot_cap
        .saturating_mul(3)
        .div_ceil(base.max(1))
        .max(2)
        .min(max_s);
    scan_split_waves(base, desired, max_s, slot_cap)
}

fn scan_split_waves(base: usize, desired: usize, max_s: usize, slot_cap: usize) -> u32 {
    if desired == max_s {
        return desired as u32;
    }
    let base = base.max(1) as u128;
    let slot_cap = slot_cap.max(1) as u128;
    let mut best_s = 0;
    let mut best_slots = 1;
    for s in desired..=max_s {
        let ctas = base * s as u128;
        let slots = ctas.div_ceil(slot_cap) * slot_cap;
        if ctas * 100 >= slots * 94 {
            return s as u32;
        }
        // Cancel the common base in the ratio comparison to bound the products.
        if s as u128 * best_slots > best_s as u128 * slots {
            best_s = s;
            best_slots = slots;
        }
    }
    best_s as u32
}

fn validate_wave11_manifests(
    options: &Inkling2ExecutorOptions,
    fast: Option<&KernelManifest>,
    moe: &KernelManifest,
    ops: &KernelManifest,
) -> Result<(), ExecutorError> {
    if options.moe_m64 {
        let fast = fast.ok_or_else(|| {
            ExecutorError::Manifest("--inkling-moe-m64 requires --marlin-moe-fast".to_owned())
        })?;
        let required_count = if options.moe_fused_swiglu { 4 } else { 2 };
        require_entries(
            fast,
            &M64_KERNEL_NAMES[..required_count],
            "--inkling-moe-m64 requires",
            "marlin_moe_fast",
        )?;
        require_entries(
            moe,
            &MXFP8_M64_KERNEL_NAMES[..required_count],
            "--inkling-moe-m64 requires",
            "inkling_moe_cuda",
        )?;
        require_entries(
            moe,
            &[FAST_MOE_ALIGN64],
            "--inkling-moe-m64 requires",
            "inkling_moe_cuda",
        )?;
    }
    if options.attnres_vec4 {
        require_entries(
            ops,
            &[ATTN_RESIDUAL_VEC4, ATTN_RESIDUAL_NORM_VEC4],
            "--inkling-attnres-vec4 requires",
            "inkling_ops_cuda",
        )?;
    }
    if options.moe_sconv_par8 {
        let pack = "inkling_ops_cuda";
        require_entries(
            ops,
            &[MOE_SCONV_PAR8, MOE_SCONV_ADVANCE_VEC8],
            "--inkling-moe-sconv-par8 requires",
            pack,
        )?;
        require_entries(
            ops,
            &FAST_OPS,
            "--inkling-moe-sconv-par8 requires active --inkling-fast-ops with",
            pack,
        )?;
        require_entries(
            ops,
            &FUSED_PROJECTION_OPS,
            "--inkling-moe-sconv-par8 requires active --inkling-fused-proj with",
            pack,
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn validate_wave12_manifests(
    options: &Inkling2ExecutorOptions,
    forced_block: Option<u32>,
    moe_dir: &Path,
    moe: &KernelManifest,
    attn_dir: &Path,
    attn: &KernelManifest,
    max_shared: u32,
) -> Result<(Option<VerifiedCubins>, Option<VerifiedCubins>), ExecutorError> {
    let validate_attn = |name, flag, require_stride| {
        let spec = required_spec(attn, name, flag, "inkling_attn_cuda")?;
        validate_inkling_attn_spec(spec)?;
        if require_stride && spec.constexprs.get("SWA_RING_USES_SLOT_STRIDE") != Some(&1) {
            return Err(ExecutorError::Manifest(format!(
                "{flag} requires SWA ring stride support in {name}; rebuild inkling_attn_cuda"
            )));
        }
        Ok(())
    };
    if options.swa_bm20_split_fast {
        let flag = "--inkling-swa-bm20-split-fast";
        for name in SWA_SPLITK_STRIDE_KERNELS
            .into_iter()
            .chain([SWA_BM20_SPLIT, SWA_BM20_SPLIT_FAST])
        {
            validate_attn(name, flag, true)?;
        }
    }
    if options.global_bm20_fast {
        let flag = "--inkling-global-bm20-fast";
        for name in [GLOBAL_BM20_WEIGHTED, GLOBAL_BM20_FAST] {
            validate_attn(name, flag, false)?;
        }
    }
    if options.swa_bm20_split_fast || options.global_bm20_fast {
        let flag = "--inkling-prefill-bm20";
        for name in SWA_BASE_STRIDE_KERNELS {
            validate_attn(name, flag, true)?;
        }
        for name in BM20_PREFILL_KERNELS {
            validate_attn(name, flag, name == "inkling_swa_prefill_bm20_cuda")?;
        }
    }
    if options.fast_router_m64 {
        let flag = "--inkling-fast-router-m64";
        if let Some(block) = forced_block.filter(|&block| block >= 32) {
            return Err(ExecutorError::Manifest(format!(
                "{flag} conflicts with --marlin-moe-fast-config forcing MOE_BLOCK_SIZE={block}"
            )));
        }
        for name in FAST_MOE_ALIGN.into_iter().chain([
            FUSED_ROUTER_M8_M64,
            FUSED_ROUTER_M16_M64,
            FUSED_ROUTER_M8_M64_FAST,
            FUSED_ROUTER_M16_M64_FAST,
            "router_sigmoid_top8_bf16_cuda",
            fused_router_kernel(forced_block.unwrap_or(8)),
        ]) {
            validate_inkling_moe_spec(required_spec(moe, name, flag, "inkling_moe_cuda")?)?;
        }
    }
    // Keep the verified bytes for module loading, even if a pack's files change in between.
    let moe_images = options
        .fast_router_m64
        .then(|| prepare_moe_images(moe_dir, moe, max_shared))
        .transpose()?;
    let attn_images = (options.swa_bm20_split_fast || options.global_bm20_fast)
        .then(|| prepare_attn_images(attn_dir, attn, max_shared))
        .transpose()?;
    Ok((moe_images, attn_images))
}

fn required_spec<'a>(
    manifest: &'a KernelManifest,
    name: &str,
    requirement: &str,
    pack: &str,
) -> Result<&'a KernelSpec, ExecutorError> {
    manifest
        .kernels
        .iter()
        .find(|spec| spec.name == name)
        .ok_or_else(|| {
            ExecutorError::Manifest(format!("{requirement} requires {name}; rebuild {pack}"))
        })
}

fn require_entries(
    manifest: &KernelManifest,
    names: &[&str],
    requirement: &str,
    pack: &str,
) -> Result<(), ExecutorError> {
    let missing: Vec<_> = names
        .iter()
        .copied()
        .filter(|&name| !manifest.kernels.iter().any(|spec| spec.name == name))
        .collect();
    if !missing.is_empty() {
        return Err(ExecutorError::Manifest(format!(
            "{requirement} {}; rebuild {pack}",
            missing.join(", ")
        )));
    }
    Ok(())
}

fn needs_moe_optin_smem(spec: &KernelSpec) -> bool {
    is_mxfp8_gemm(&spec.name)
}

fn needs_attn_optin_smem(spec: &KernelSpec) -> bool {
    spec.shared_memory_bytes > 48 * 1024
}

fn prepare_moe_images(
    directory: &Path,
    manifest: &KernelManifest,
    max_shared: u32,
) -> Result<VerifiedCubins, ExecutorError> {
    let images = prepare_native_pack(
        directory,
        "inkling_moe_cuda",
        manifest,
        &MXFP8_GEMM_NAMES
            .iter()
            .chain(&INKLING_MOE_REQUIRED)
            .copied()
            .collect::<Vec<_>>(),
        &INKLING_MOE_OPTIONAL,
        validate_inkling_moe_spec,
        max_shared,
    )?;
    let max_mxfp8_shared = i32::try_from(max_shared).unwrap_or(i32::MAX) - 512;
    for spec in &manifest.kernels {
        if is_mxfp8_gemm(&spec.name) {
            validate_mxfp8_gemm_config(spec, max_mxfp8_shared)?;
        }
    }
    Ok(images)
}

fn prepare_attn_images(
    directory: &Path,
    manifest: &KernelManifest,
    max_shared: u32,
) -> Result<VerifiedCubins, ExecutorError> {
    prepare_native_pack(
        directory,
        "inkling_attn_cuda",
        manifest,
        &INKLING_ATTN_REQUIRED,
        &INKLING_ATTN_OPTIONAL,
        validate_inkling_attn_spec,
        max_shared,
    )
}

fn prepare_native_pack(
    directory: &Path,
    pack_label: &str,
    manifest: &KernelManifest,
    required: &[&str],
    optional: &[&str],
    validate_spec: fn(&KernelSpec) -> Result<(), ExecutorError>,
    max_shared: u32,
) -> Result<VerifiedCubins, ExecutorError> {
    for spec in &manifest.kernels {
        if !required.contains(&spec.name.as_str()) && !optional.contains(&spec.name.as_str()) {
            return Err(ExecutorError::Manifest(format!(
                "{pack_label} kernel set has unexpected entry {}",
                spec.name
            )));
        }
        validate_spec(spec)?;
        if spec.shared_memory_bytes > max_shared {
            return Err(ExecutorError::Manifest(format!(
                "{}: {} B of dynamic shared memory exceeds the device limit of {} B",
                spec.name, spec.shared_memory_bytes, max_shared
            )));
        }
    }
    for &name in required {
        if !manifest.kernels.iter().any(|spec| spec.name == name) {
            return Err(ExecutorError::Manifest(format!(
                "{pack_label} kernel set is missing {name}"
            )));
        }
    }

    verify_cubins(directory, &manifest.kernels)
}

fn load_native_pack<'ctx>(
    ctx: &'ctx Context,
    manifest: KernelManifest,
    images: VerifiedCubins,
    needs_optin_smem: impl Fn(&KernelSpec) -> bool,
    max_shared: u32,
) -> Result<(HashMap<String, KernelSpec>, HashMap<String, Function<'ctx>>), ExecutorError> {
    let mut specs = HashMap::new();
    let mut modules = HashMap::new();
    let mut functions = HashMap::new();
    for spec in manifest.kernels {
        if !modules.contains_key(&spec.cubin) {
            modules.insert(spec.cubin.clone(), ctx.load_module(&images[&spec.cubin].0)?);
        }
        let function = modules[&spec.cubin].get_function(&spec.entry_symbol)?;
        if needs_optin_smem(&spec) {
            function.set_max_dynamic_shared_memory(max_shared)?;
        }
        functions.insert(spec.name.clone(), function);
        specs.insert(spec.name.clone(), spec);
    }
    Ok((specs, functions))
}

fn check_arguments(spec: &KernelSpec, expected: &[(&str, &str)]) -> Result<(), ExecutorError> {
    if spec.entry_symbol != spec.name {
        return Err(ExecutorError::Manifest(format!(
            "{}: entry_symbol must match kernel name",
            spec.name
        )));
    }
    let actual: Vec<(&str, &str)> = spec
        .arguments
        .iter()
        .map(|arg| (arg.name.as_str(), arg.argument_type.as_str()))
        .collect();
    if actual != expected {
        return Err(ExecutorError::KernelArgumentMismatch(spec.name.clone()));
    }
    Ok(())
}

fn nvfp4_cache_size(thread_k: u32, thread_n: u32) -> u32 {
    let tb_groups = thread_k.div_ceil(NVFP4_GROUP_SIZE);
    let sh_b = NVFP4_STAGES * (thread_k * thread_n / 8) * 4;
    let sh_a = NVFP4_STAGES * 16 * thread_k * 2;
    let sh_red = 16 * (thread_n + 8) * 2;
    let sh_bias = thread_n * 2;
    let tmp = sh_b.max(sh_red).max(sh_b.min(sh_red) + sh_bias);
    let sh_s = tb_groups * thread_n * 2 * NVFP4_STAGES;
    let block_meta = 16 * 16;
    tmp + sh_a + sh_s + block_meta
}

pub(crate) fn mxfp8_cache_size(thread_k: u32, thread_n: u32, stages: u32, block: u32) -> u32 {
    let tb_groups = thread_k.div_ceil(MXFP8_GROUP_SIZE);
    let sh_meta = block * 16;
    let sh_b = stages * thread_k * thread_n;
    let m_rows = block.max(16);
    let sh_red = m_rows * (thread_n + 8) * 2;
    let sh_bias = thread_n * 2;
    let tmp = sh_b.max(sh_red).max(sh_b.min(sh_red) + sh_bias);
    let sh_s = stages * tb_groups * thread_n;
    let sh_a = ((stages - 1) * block + m_rows) * thread_k * 2;
    sh_meta + tmp + sh_s + sh_a
}

fn validate_nvfp4_gemm_config(spec: &KernelSpec, max_shared: i32) -> Result<(), ExecutorError> {
    let get = |k: &str| -> Result<u32, ExecutorError> {
        spec.constexprs
            .get(k)
            .copied()
            .ok_or_else(|| ExecutorError::Manifest(format!("{}: missing constexpr {k}", spec.name)))
    };
    let thread_k = get("THREAD_K")?;
    let thread_n = get("THREAD_N")?;
    let threads = get("THREADS")?;
    let expected_tile = match spec.name.as_str() {
        "marlin_nvfp4_m8_k128_n128_t256" => (128, 128, 256),
        "marlin_nvfp4_m8_k64_n128_t128" => (64, 128, 128),
        "marlin_nvfp4_m8_k128_n64_t128" => (128, 64, 128),
        _ => unreachable!("validated stock NVFP4 kernel name"),
    };
    if get("MOE_BLOCK_SIZE")? != 8
        || get("STAGES")? != NVFP4_STAGES
        || get("GROUP_BLOCKS")? != 1
        || spec.num_warps * 32 != threads
        || (thread_k, thread_n, threads) != expected_tile
    {
        return Err(ExecutorError::Manifest(format!(
            "invalid NVFP4 Marlin config for {}",
            spec.name
        )));
    }
    let cache = nvfp4_cache_size(thread_k, thread_n);
    if cache != spec.shared_memory_bytes || cache as i32 > max_shared {
        return Err(ExecutorError::Manifest(format!(
            "wrong NVFP4 Marlin shared-memory size for {}",
            spec.name
        )));
    }
    Ok(())
}

fn validate_mxfp8_gemm_config(spec: &KernelSpec, max_shared: i32) -> Result<(), ExecutorError> {
    let name = spec.name.strip_suffix("_swiglu").unwrap_or(&spec.name);
    let (expected_k, expected_n, expected_threads, stages, block) = match name {
        "marlin_mxfp8_m8_k128_n128_t256" => (128, 128, 256, 4, 8),
        "marlin_mxfp8_m8_k64_n128_t128" => (64, 128, 128, 4, 8),
        "marlin_mxfp8_m8_k128_n64_t128" => (128, 64, 128, 4, 8),
        "marlin_mxfp8_m8_k64_n256_t128_s3" => (64, 256, 128, 3, 8),
        "marlin_mxfp8_m8_k64_n128_t128_s3" => (64, 128, 128, 3, 8),
        "marlin_mxfp8_m16_k64_n256_t128_s3" => (64, 256, 128, 3, 16),
        "marlin_mxfp8_m16_k64_n128_t128_s3" => (64, 128, 128, 3, 16),
        MXFP8_M32_S3 => (64, 128, 128, 3, 32),
        MXFP8_M32_N256 => (64, 256, 128, 3, 32),
        "marlin_mxfp8_m64_k64_n128_t128_s3" => (64, 128, 128, 3, 64),
        "marlin_mxfp8_m64_k64_n256_t256_s3" => (64, 256, 256, 3, 64),
        _ => {
            return Err(ExecutorError::Manifest(format!(
                "unknown MXFP8 Marlin kernel {}",
                spec.name
            )));
        }
    };
    let mut expected: BTreeMap<String, u32> = [
        ("GROUP_BLOCKS", MXFP8_GROUP_BLOCKS),
        ("MOE_BLOCK_SIZE", block),
        ("STAGES", stages),
        ("THREADS", expected_threads),
        ("THREAD_K", expected_k),
        ("THREAD_N", expected_n),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_owned(), v))
    .collect();
    if spec.name.ends_with("_swiglu") {
        expected.insert("FUSE_SWIGLU".to_owned(), 1);
    } else if spec.constexprs.get("FUSE_SWIGLU") == Some(&0) {
        expected.insert("FUSE_SWIGLU".to_owned(), 0);
    }
    if spec.constexprs != expected || spec.num_warps * 32 != expected_threads {
        return Err(ExecutorError::Manifest(format!(
            "invalid MXFP8 Marlin config for {}",
            spec.name
        )));
    }
    let cache = mxfp8_cache_size(expected_k, expected_n, stages, block);
    if cache != spec.shared_memory_bytes || cache as i32 > max_shared {
        return Err(ExecutorError::Manifest(format!(
            "wrong MXFP8 Marlin shared-memory size for {} (expected {cache}, got {})",
            spec.name, spec.shared_memory_bytes
        )));
    }
    Ok(())
}

fn validate_marlin_nvfp4_spec(spec: &KernelSpec) -> Result<(), ExecutorError> {
    let expected: &[(&str, &str)] = if NVFP4_GEMM_NAMES.contains(&spec.name.as_str()) {
        MARLIN_GEMM_ARGS
    } else {
        match spec.name.as_str() {
            "marlin_repack_nvfp4" => &[
                ("input", "*u8"),
                ("output", "*u8"),
                ("size_k", "i32"),
                ("size_n", "i32"),
                ("input_expert_stride", "i32"),
                ("output_expert_stride", "i32"),
            ],
            "marlin_zero_i32" => &[("values", "*i32"), ("count", "i32")],
            "marlin_nvfp4_scale_reduce" => {
                &[("scales", "*u8"), ("max_scaled", "*u32"), ("count", "i32")]
            }
            "marlin_nvfp4_process_scales" => &[
                ("input", "*u8"),
                ("output", "*u8"),
                ("max_scaled", "*u32"),
                ("groups", "i32"),
                ("size_n", "i32"),
            ],
            "marlin_nvfp4_process_global_scales" => &[
                ("input", "*fp32"),
                ("output", "*fp32"),
                ("max_scaled", "*u32"),
                ("experts", "i32"),
                ("input_stride", "i32"),
            ],
            "marlin_moe_align8" | "marlin_moe_align8_warp" | "marlin_moe_align8_chunk256" => &[
                ("topk_ids", "*i32"),
                ("sorted_token_ids", "*i32"),
                ("expert_ids", "*i32"),
                ("total_tokens_post_pad", "*i32"),
                ("tokens", "i32"),
                ("max_num_tokens_padded", "i32"),
                ("max_num_m_blocks", "i32"),
            ],
            other => {
                return Err(ExecutorError::Manifest(format!(
                    "unknown marlin_moe kernel {other}"
                )));
            }
        }
    };
    check_arguments(spec, expected)
}

fn validate_inkling_moe_spec(spec: &KernelSpec) -> Result<(), ExecutorError> {
    let expected: &[(&str, &str)] = if is_mxfp8_gemm(&spec.name) {
        MARLIN_GEMM_ARGS
    } else {
        match spec.name.as_str() {
            "marlin_repack_mxfp8" => {
                if spec.shared_memory_bytes != REPACK_MXFP8_SHARED_BYTES || spec.num_warps != 8 {
                    return Err(ExecutorError::Manifest(
                        "marlin_repack_mxfp8 must declare 8 warps and 8192 shared bytes".to_owned(),
                    ));
                }
                &[
                    ("input", "*u8"),
                    ("output", "*u8"),
                    ("size_k", "i32"),
                    ("size_n", "i32"),
                    ("input_expert_stride", "i32"),
                    ("output_expert_stride", "i32"),
                ]
            }
            "marlin_mxfp8_process_scales" => {
                if spec.num_warps != 8 {
                    return Err(ExecutorError::Manifest(
                        "marlin_mxfp8_process_scales must declare 8 warps".to_owned(),
                    ));
                }
                &[
                    ("input", "*u8"),
                    ("output", "*u8"),
                    ("groups", "i32"),
                    ("size_n", "i32"),
                ]
            }
            "marlin_moe_align8_e128_k8"
            | "marlin_moe_align16_e128_k8"
            | "marlin_moe_align32_e128_k8"
            | "marlin_moe_align8_fast_e128_k8"
            | "marlin_moe_align16_fast_e128_k8"
            | "marlin_moe_align32_fast_e128_k8"
            | FAST_MOE_ALIGN64 => {
                let fast =
                    FAST_MOE_ALIGN.contains(&spec.name.as_str()) || spec.name == FAST_MOE_ALIGN64;
                let block = if spec.name == FAST_MOE_ALIGN64 {
                    64
                } else {
                    [8, 16, 32]
                        .into_iter()
                        .find(|&block| {
                            spec.name
                                == if fast {
                                    fast_moe_align_kernel(block)
                                } else {
                                    moe_align_kernel(block)
                                }
                        })
                        .expect("known MoE alignment kernel")
                };
                let max_tokens = spec.constexprs.get("MAX_TOKENS");
                let valid_capacity = if fast {
                    max_tokens == Some(&1024)
                } else {
                    matches!(max_tokens, Some(512 | 1024))
                        || (block < 32 && max_tokens == Some(&256))
                };
                if spec.num_warps != if fast { 32 } else { 8 }
                    || spec.shared_memory_bytes != 0
                    || spec.constexprs.get("EXPERTS") != Some(&128)
                    || spec.constexprs.get("TOPK") != Some(&8)
                    || spec.constexprs.get("MOE_BLOCK_SIZE") != Some(&block)
                    || !valid_capacity
                {
                    return Err(ExecutorError::Manifest(format!(
                        "{} geometry mismatch",
                        spec.name
                    )));
                }
                &[
                    ("topk_ids", "*i32"),
                    ("sorted_token_ids", "*i32"),
                    ("expert_ids", "*i32"),
                    ("total_tokens_post_pad", "*i32"),
                    ("tokens", "i32"),
                    ("max_num_tokens_padded", "i32"),
                    ("max_num_m_blocks", "i32"),
                ]
            }
            "router_sigmoid_top8_bf16_cuda" => {
                if spec.num_warps != 4 {
                    return Err(ExecutorError::Manifest(
                        "router_sigmoid_top8_bf16_cuda must declare 4 warps".to_owned(),
                    ));
                }
                &[
                    ("logits", "*bf16"),
                    ("bias", "*fp32"),
                    ("ids", "*i32"),
                    ("weights", "*fp32"),
                    ("route_scale", "fp32"),
                    ("logits_stride", "i32"),
                    ("tokens", "i32"),
                ]
            }
            "router_sigmoid_top8_f32_cuda" => {
                if spec.num_warps != 4 {
                    return Err(ExecutorError::Manifest(
                        "router_sigmoid_top8_f32_cuda must declare 4 warps".to_owned(),
                    ));
                }
                &[
                    ("logits", "*fp32"),
                    ("bias", "*fp32"),
                    ("ids", "*i32"),
                    ("weights", "*fp32"),
                    ("route_scale", "fp32"),
                    ("logits_stride", "i32"),
                    ("tokens", "i32"),
                ]
            }
            FUSED_ROUTER_M8
            | FUSED_ROUTER_M16
            | FUSED_ROUTER_M8_M64
            | FUSED_ROUTER_M16_M64
            | FUSED_ROUTER_M8_M64_FAST
            | FUSED_ROUTER_M16_M64_FAST => {
                let name = spec.name.as_str();
                let block = if matches!(
                    name,
                    FUSED_ROUTER_M16 | FUSED_ROUTER_M16_M64 | FUSED_ROUTER_M16_M64_FAST
                ) {
                    16
                } else {
                    8
                };
                let (warps, capacity) = match name {
                    FUSED_ROUTER_M8_M64 | FUSED_ROUTER_M16_M64 => {
                        (32, FUSED_ROUTER_M64_MAX_TOKENS as u32)
                    }
                    FUSED_ROUTER_M8_M64_FAST | FUSED_ROUTER_M16_M64_FAST => {
                        if spec.constexprs.len() != 4 || spec.grid != Grid::parse("(1, 1, 1)")? {
                            return Err(ExecutorError::Manifest(format!(
                                "{} geometry mismatch",
                                spec.name
                            )));
                        }
                        (8, FUSED_ROUTER_M64_MAX_TOKENS as u32)
                    }
                    _ => (8, FUSED_ROUTER_CAPACITY),
                };
                if spec.num_warps != warps
                    || spec.shared_memory_bytes != 0
                    || spec.constexprs.get("EXPERTS") != Some(&128)
                    || spec.constexprs.get("TOPK") != Some(&8)
                    || spec.constexprs.get("MAX_TOKENS") != Some(&capacity)
                    || spec.constexprs.get("MOE_BLOCK_SIZE") != Some(&block)
                {
                    return Err(ExecutorError::Manifest(format!(
                        "{} geometry mismatch",
                        spec.name
                    )));
                }
                &[
                    ("logits", "*bf16"),
                    ("bias", "*fp32"),
                    ("topk_ids", "*i32"),
                    ("topk_weights", "*fp32"),
                    ("sorted_token_ids", "*i32"),
                    ("expert_ids", "*i32"),
                    ("total_tokens_post_pad", "*i32"),
                    ("route_scale", "fp32"),
                    ("logits_stride", "i32"),
                    ("tokens", "i32"),
                    ("max_num_tokens_padded", "i32"),
                    ("max_num_m_blocks", "i32"),
                ]
            }
            "softcapped_swiglu_interleaved_cuda" => {
                if spec.num_warps != 4 {
                    return Err(ExecutorError::Manifest(
                        "softcapped_swiglu_interleaved_cuda must declare 4 warps".to_owned(),
                    ));
                }
                &[
                    ("x", "*bf16"),
                    ("out", "*bf16"),
                    ("rows", "i32"),
                    ("inter", "i32"),
                    ("gate_cap", "fp32"),
                    ("up_cap", "fp32"),
                ]
            }
            "moe_reduce_top8_bf16_cuda" => {
                if spec.num_warps != 4 {
                    return Err(ExecutorError::Manifest(
                        "moe_reduce_top8_bf16_cuda must declare 4 warps".to_owned(),
                    ));
                }
                &[
                    ("partial", "*bf16"),
                    ("topk_weights", "*fp32"),
                    ("out", "*bf16"),
                    ("tokens", "i32"),
                    ("hidden", "i32"),
                    ("apply_weights", "i32"),
                ]
            }
            other => {
                return Err(ExecutorError::Manifest(format!(
                    "unknown inkling_moe_cuda kernel {other}"
                )));
            }
        }
    };
    check_arguments(spec, expected)
}

fn validate_inkling_attn_spec(spec: &KernelSpec) -> Result<(), ExecutorError> {
    if spec.name == GLOBAL_BM80 {
        if spec.num_warps != 8
            || !(GLOBAL_BM80_SMEM_BYTES..=99 * 1024).contains(&spec.shared_memory_bytes)
        {
            return Err(ExecutorError::Manifest(format!(
                "{}: expected num_warps=8 and {GLOBAL_BM80_SMEM_BYTES} B through 99 KiB of dynamic shared memory",
                spec.name,
            )));
        }
    } else {
        let shared = if spec.name == GLOBAL_BM20_FAST {
            GLOBAL_BM20_FAST_SMEM_BYTES
        } else {
            0
        };
        if spec.num_warps != 4 || spec.shared_memory_bytes != shared {
            return Err(ExecutorError::Manifest(format!(
                "{}: expected num_warps=4 and {shared} B of dynamic shared memory",
                spec.name
            )));
        }
    }
    if matches!(spec.name.as_str(), GLOBAL_BM20_FAST | SWA_BM20_SPLIT_FAST) {
        // The Global entry hardwires weighted Split-K and reverse group order in CUDA.
        let mut constexprs = BTreeMap::from([
            ("HEADS".to_owned(), 24),
            ("KV_HEADS".to_owned(), 8),
            ("GQA".to_owned(), 3),
            ("D".to_owned(), 128),
            ("D_REL".to_owned(), 16),
            ("REL_EXTENT".to_owned(), 1024),
            ("BN".to_owned(), 32),
            ("BM_Q".to_owned(), 20),
        ]);
        if spec.name == SWA_BM20_SPLIT_FAST {
            constexprs.insert("SLIDING_WINDOW".to_owned(), 1024);
            constexprs.insert("SWA_RING_USES_SLOT_STRIDE".to_owned(), 1);
        }
        if spec.constexprs != constexprs || spec.grid != Grid::parse("(M, N, 8)")? {
            return Err(ExecutorError::Manifest(format!(
                "{} geometry mismatch",
                spec.name
            )));
        }
    }
    let expected: &[(&str, &str)] = match spec.name.as_str() {
        "inkling_qkv_prep_cuda" => &[
            ("q_in_ptr", "*bf16"),
            ("r_in_ptr", "*bf16"),
            ("k_in_ptr", "*bf16"),
            ("v_in_ptr", "*bf16"),
            ("q_scale_ptr", "*bf16"),
            ("rel_scale_ptr", "*bf16"),
            ("slot_ids_ptr", "*i32"),
            ("positions_ptr", "*i32"),
            ("q_out_ptr", "*bf16"),
            ("r_out_ptr", "*bf16"),
            ("k_cache_ptr", "*bf16"),
            ("v_cache_ptr", "*bf16"),
            ("kv_cache_slot_stride", "i32"),
            ("sliding_window_size", "i32"),
            ("is_sliding", "i32"),
            ("log_scaling_n_floor", "i32"),
            ("log_scaling_alpha", "fp32"),
            ("qk_clip_thresh", "fp32"),
            ("rel_clip_thresh", "fp32"),
            ("rms_norm_eps", "fp32"),
            ("use_value_norm", "i32"),
        ],
        PACKED_QKV_PREP => &[
            ("packed_qrsg_ptr", "*bf16"),
            ("k_in_ptr", "*bf16"),
            ("v_in_ptr", "*bf16"),
            ("q_scale_ptr", "*bf16"),
            ("rel_scale_ptr", "*bf16"),
            ("slot_ids_ptr", "*i32"),
            ("positions_ptr", "*i32"),
            ("q_out_ptr", "*bf16"),
            ("r_out_ptr", "*bf16"),
            ("sink_out_ptr", "*bf16"),
            ("gate_out_ptr", "*bf16"),
            ("k_cache_ptr", "*bf16"),
            ("v_cache_ptr", "*bf16"),
            ("M", "i32"),
            ("kv_cache_slot_stride", "i32"),
            ("sliding_window_size", "i32"),
            ("is_sliding", "i32"),
            ("log_scaling_n_floor", "i32"),
            ("log_scaling_alpha", "fp32"),
            ("qk_clip_thresh", "fp32"),
            ("rel_clip_thresh", "fp32"),
            ("rms_norm_eps", "fp32"),
            ("use_value_norm", "i32"),
        ],
        "inkling_rel_logits_cuda" => &[
            ("r_ptr", "*bf16"),
            ("rel_proj_ptr", "*bf16"),
            ("rel_logits_ptr", "*bf16"),
            ("rel_extent", "i32"),
        ],
        "inkling_swa_attn_cuda" => &[
            ("q_ptr", "*bf16"),
            ("r_ptr", "*bf16"),
            ("rel_proj_ptr", "*bf16"),
            ("sink_logits_ptr", "*bf16"),
            ("gate_attn_ptr", "*bf16"),
            ("k_cache_ptr", "*bf16"),
            ("v_cache_ptr", "*bf16"),
            ("slot_ids_ptr", "*i32"),
            ("positions_ptr", "*i32"),
            ("out_ptr", "*bf16"),
            ("kv_cache_slot_stride", "i32"),
            ("sliding_window_size", "i32"),
            ("rel_extent", "i32"),
            ("scale", "fp32"),
        ],
        "inkling_global_attn_split_cuda" => &[
            ("q_ptr", "*bf16"),
            ("r_ptr", "*bf16"),
            ("rel_proj_ptr", "*bf16"),
            ("sink_logits_ptr", "*bf16"),
            ("k_cache_ptr", "*bf16"),
            ("v_cache_ptr", "*bf16"),
            ("slot_ids_ptr", "*i32"),
            ("positions_ptr", "*i32"),
            ("partial_o_ptr", "*fp32"),
            ("partial_m_ptr", "*fp32"),
            ("partial_l_ptr", "*fp32"),
            ("kv_cache_slot_stride", "i32"),
            ("rel_extent", "i32"),
            ("num_splits", "i32"),
            ("scale", "fp32"),
        ],
        SWA_SPLIT => &[
            ("q_ptr", "*bf16"),
            ("r_ptr", "*bf16"),
            ("rel_proj_ptr", "*bf16"),
            ("sink_logits_ptr", "*bf16"),
            ("k_cache_ptr", "*bf16"),
            ("v_cache_ptr", "*bf16"),
            ("slot_ids_ptr", "*i32"),
            ("positions_ptr", "*i32"),
            ("partial_o_ptr", "*fp32"),
            ("partial_m_ptr", "*fp32"),
            ("partial_l_ptr", "*fp32"),
            ("kv_cache_slot_stride", "i32"),
            ("sliding_window_size", "i32"),
            ("rel_extent", "i32"),
            ("num_splits", "i32"),
            ("scale", "fp32"),
        ],
        "inkling_global_attn_merge_cuda" | FAST_ATTN_MERGE => &[
            ("partial_o_ptr", "*fp32"),
            ("partial_m_ptr", "*fp32"),
            ("partial_l_ptr", "*fp32"),
            ("gate_attn_ptr", "*bf16"),
            ("out_ptr", "*bf16"),
            ("num_splits", "i32"),
        ],
        "inkling_swa_prefill_bm5_cuda" | "inkling_swa_prefill_bm20_cuda" | SWA_BM20_TC => &[
            ("q_ptr", "*bf16"),
            ("r_ptr", "*bf16"),
            ("rel_proj_ptr", "*bf16"),
            ("sink_logits_ptr", "*bf16"),
            ("gate_attn_ptr", "*bf16"),
            ("k_cache_ptr", "*bf16"),
            ("v_cache_ptr", "*bf16"),
            ("slot_ids_ptr", "*i32"),
            ("positions_ptr", "*i32"),
            ("group_starts_ptr", "*i32"),
            ("group_lens_ptr", "*i32"),
            ("out_ptr", "*bf16"),
            ("kv_cache_slot_stride", "i32"),
            ("sliding_window_size", "i32"),
            ("rel_extent", "i32"),
            ("scale", "fp32"),
        ],
        "inkling_global_prefill_bm5_cuda"
        | "inkling_global_prefill_bm20_cuda"
        | GLOBAL_BM20_WEIGHTED
        | GLOBAL_BM20_FAST
        | GLOBAL_BM80 => &[
            ("q_ptr", "*bf16"),
            ("r_ptr", "*bf16"),
            ("rel_proj_ptr", "*bf16"),
            ("sink_logits_ptr", "*bf16"),
            ("k_cache_ptr", "*bf16"),
            ("v_cache_ptr", "*bf16"),
            ("slot_ids_ptr", "*i32"),
            ("positions_ptr", "*i32"),
            ("group_starts_ptr", "*i32"),
            ("group_lens_ptr", "*i32"),
            ("partial_o_ptr", "*fp32"),
            ("partial_m_ptr", "*fp32"),
            ("partial_l_ptr", "*fp32"),
            ("kv_cache_slot_stride", "i32"),
            ("rel_extent", "i32"),
            ("num_splits", "i32"),
            ("scale", "fp32"),
        ],
        SWA_BM5_SPLIT | SWA_BM20_SPLIT | SWA_BM20_SPLIT_FAST | SWA_BM20_TC_SPLIT => &[
            ("q_ptr", "*bf16"),
            ("r_ptr", "*bf16"),
            ("rel_proj_ptr", "*bf16"),
            ("sink_logits_ptr", "*bf16"),
            ("k_cache_ptr", "*bf16"),
            ("v_cache_ptr", "*bf16"),
            ("slot_ids_ptr", "*i32"),
            ("positions_ptr", "*i32"),
            ("group_starts_ptr", "*i32"),
            ("group_lens_ptr", "*i32"),
            ("partial_o_ptr", "*fp32"),
            ("partial_m_ptr", "*fp32"),
            ("partial_l_ptr", "*fp32"),
            ("kv_cache_slot_stride", "i32"),
            ("sliding_window_size", "i32"),
            ("rel_extent", "i32"),
            ("num_splits", "i32"),
            ("scale", "fp32"),
        ],
        "dspark_ctx_kv_rope_cache_cuda" => &[
            ("k_ctx_in_ptr", "*bf16"),
            ("v_ctx_in_ptr", "*bf16"),
            ("k_norm_ctx_w_ptr", "*bf16"),
            ("slot_ids_ptr", "*i32"),
            ("positions_ptr", "*i32"),
            ("k_cache_ptr", "*bf16"),
            ("v_cache_ptr", "*bf16"),
            ("kv_cache_slot_stride", "i32"),
            ("sliding_window_size", "i32"),
            ("is_sliding", "i32"),
            ("rope_theta", "fp32"),
            ("rms_norm_eps", "fp32"),
        ],
        "dspark_bidir_block_attn_cuda" => &[
            ("q_in_ptr", "*bf16"),
            ("block_k_in_ptr", "*bf16"),
            ("block_v_in_ptr", "*bf16"),
            ("q_norm_w_ptr", "*bf16"),
            ("k_norm_w_ptr", "*bf16"),
            ("k_cache_ptr", "*bf16"),
            ("v_cache_ptr", "*bf16"),
            ("slot_ids_ptr", "*i32"),
            ("ctx_kv_lens_ptr", "*i32"),
            ("out_ptr", "*bf16"),
            ("kv_cache_slot_stride", "i32"),
            ("sliding_window_size", "i32"),
            ("is_sliding", "i32"),
            ("block_len", "i32"),
            ("rope_theta", "fp32"),
            ("rms_norm_eps", "fp32"),
            ("scale", "fp32"),
        ],
        other => {
            return Err(ExecutorError::Manifest(format!(
                "unknown inkling_attn_cuda kernel {other}"
            )));
        }
    };
    check_arguments(spec, expected)
}

pub(crate) fn validate_inkling_ops_spec(spec: &KernelSpec) -> Result<(), ExecutorError> {
    let expected_cubin = match spec.name.as_str() {
        SKINNY_BF16 | SKINNY_F32 | SKINNY_BATCHED_SMALLN | SKINNY_BATCHED_K64 => {
            Some("bf16_gemm_skinny.cubin")
        }
        SKINNY_TC_REG_BF16 | SKINNY_TC_REG_F32 => Some("bf16_gemm_tc_reg.cubin"),
        ATTN_RESIDUAL_SMALLM | ATTN_RESIDUAL_NORM_SMALLM => Some("attn_residual_smallm.cubin"),
        LOOP_CD_STATS | LOOP_CD_APPLY => Some("loop_cd.cubin"),
        _ => None,
    };
    if let Some(expected) = expected_cubin
        && spec.cubin != expected
    {
        return Err(ExecutorError::Manifest(format!(
            "{}: expected CUBIN {expected}, got {}",
            spec.name, spec.cubin
        )));
    }
    if SKINNY_TC_REG_GEMMS.contains(&spec.name.as_str()) {
        let grid = format!("(cdiv(N, {SKINNY_TC_REG_TILE_N}), 1, 1)");
        if spec.grid != Grid::parse(&grid)? {
            return Err(ExecutorError::Manifest(format!(
                "{}: expected grid {grid}",
                spec.name
            )));
        }
    }
    if LOOP_CD_KERNELS.contains(&spec.name.as_str())
        && (spec.grid != Grid::parse("(64, M, 1)")?
            || spec.constexprs
                != BTreeMap::from([
                    ("MAX_SPLITS".to_owned(), TOPK_SPLITS as u32),
                    ("VOCAB".to_owned(), VOCAB_SIZE as u32),
                    ("UNPADDED_VOCAB".to_owned(), UNPADDED_VOCAB_SIZE as u32),
                ]))
    {
        return Err(ExecutorError::Manifest(format!(
            "{}: LoopCD geometry mismatch",
            spec.name
        )));
    }
    const MOE_SCONV_ARGS: &[(&str, &str)] = &[
        ("moe_partial_ptr", "*bf16"),
        ("topk_weights_ptr", "*fp32"),
        ("weight_ptr", "*bf16"),
        ("state_ptr", "*fp32"),
        ("window_ptr", "*fp32"),
        ("residual_in_ptr", "*fp32"),
        ("residual_out_ptr", "*fp32"),
        ("x_bf16_out_ptr", "*bf16"),
        ("slot_ids_ptr", "*i32"),
        ("seq_starts_ptr", "*i32"),
        ("B", "i32"),
        ("C", "i32"),
        ("window_stride", "i32"),
        ("record_window", "i32"),
        ("apply_weights", "i32"),
        ("epilogue_mode", "i32"),
    ];
    let warps = match spec.name.as_str() {
        MOE_SCONV_W16
        | MOE_SCONV_VEC8
        | MOE_SCONV_TILED
        | MOE_SCONV_ADVANCE
        | SCONV_EPILOGUE_VEC8
        | SKINNY_TC_REG_BF16
        | SKINNY_TC_REG_F32
        | KV_SCONV_STRIDED_VEC8 => 1,
        ROUTER_GEMM
        | MOE_REDUCE_VEC8
        | SKINNY_BF16
        | SKINNY_F32
        | SKINNY_BATCHED_SMALLN
        | SKINNY_BATCHED_K64 => 4,
        ATTN_RESIDUAL_SMALLM | ATTN_RESIDUAL_NORM_SMALLM => 18,
        "static_sconv4_moe_epilogue_cuda"
        | "static_sconv4_epilogue_64_cuda"
        | "static_kv_sconv4_cuda"
        | "sconv4_advance_state_dual_cuda"
        | KV_SCONV_ADVANCE_STRIDED => 2,
        _ => 8,
    };
    if spec.num_warps != warps || spec.shared_memory_bytes != 0 {
        return Err(ExecutorError::Manifest(format!(
            "{}: expected num_warps={warps} and 0 dynamic shared memory",
            spec.name
        )));
    }
    let expected: &[(&str, &str)] = match spec.name.as_str() {
        LOOP_CD_STATS => &[
            ("z3_ptr", "*fp32"),
            ("row_active_mask_ptr", "*u8"),
            ("part_stats_ptr", "*fp32"),
            ("splits", "i32"),
            ("M", "i32"),
            ("V_stride", "i32"),
            ("V_active", "i32"),
            ("cap", "fp32"),
        ],
        LOOP_CD_APPLY => &[
            ("z3_ptr", "*fp32"),
            ("z1_ptr", "*fp32"),
            ("control_mask_bits_ptr", "*u32"),
            ("row_active_mask_ptr", "*u8"),
            ("part_stats_ptr", "*fp32"),
            ("omega_max", "fp32"),
            ("adaptive", "i32"),
            ("cap", "fp32"),
            ("splits", "i32"),
            ("M", "i32"),
            ("V_stride", "i32"),
            ("V_active", "i32"),
        ],
        SKINNY_BF16
        | SKINNY_F32
        | SKINNY_BATCHED_SMALLN
        | SKINNY_BATCHED_K64
        | SKINNY_TC_REG_BF16
        | SKINNY_TC_REG_F32 => {
            let out_type = if matches!(
                spec.name.as_str(),
                SKINNY_F32 | SKINNY_BATCHED_K64 | SKINNY_TC_REG_F32
            ) {
                "*fp32"
            } else {
                "*bf16"
            };
            let args = [
                ("x_ptr", "*bf16"),
                ("w_ptr", "*bf16"),
                ("out_ptr", out_type),
                ("M", "i32"),
                ("N", "i32"),
                ("K", "i32"),
                ("batch_count", "i32"),
                ("x_stride", "i64"),
                ("w_stride", "i64"),
                ("out_stride", "i64"),
            ];
            let len = if matches!(
                spec.name.as_str(),
                SKINNY_BATCHED_SMALLN | SKINNY_BATCHED_K64
            ) {
                10
            } else {
                6
            };
            return check_arguments(spec, &args[..len]);
        }
        "attn_residual_cuda"
        | "attn_residual_fast_cuda"
        | "attn_residual_fast_v2_cuda"
        | ATTN_RESIDUAL_V3
        | ATTN_RESIDUAL_VEC4
        | ATTN_RESIDUAL_SMALLM => &[
            ("blocks_ptr", "*fp32"),
            ("partial_ptr", "*fp32"),
            ("queries_ptr", "*fp32"),
            ("out_ptr", "*fp32"),
            ("M", "i32"),
            ("H", "i32"),
            ("num_blocks", "i32"),
            ("num_queries", "i32"),
            ("normalize_values", "i32"),
        ],
        "dual_rmsnorm_concat_bf16_cuda" | DUAL_RMSNORM_VEC4 => &[
            ("hidden_ptr", "*fp32"),
            ("message_ptr", "*fp32"),
            ("out_ptr", "*bf16"),
            ("M", "i32"),
            ("H", "i32"),
            ("eps", "fp32"),
        ],
        "message_gate_apply_cuda" => &[
            ("hidden_ptr", "*fp32"),
            ("message_ptr", "*fp32"),
            ("forget_pre_ptr", "*fp32"),
            ("gain_pre_ptr", "*fp32"),
            ("out_ptr", "*fp32"),
            ("M", "i32"),
            ("H", "i32"),
        ],
        "message_gate_fused_cuda" => &[
            ("hidden_ptr", "*fp32"),
            ("message_ptr", "*fp32"),
            ("down_w_ptr", "*bf16"),
            ("forget_w_ptr", "*bf16"),
            ("gain_w_ptr", "*bf16"),
            ("out_ptr", "*fp32"),
            ("M", "i32"),
            ("H", "i32"),
            ("rank", "i32"),
            ("eps", "fp32"),
        ],
        "rmsnorm_f32_to_bf16_cuda" => &[
            ("x_ptr", "*fp32"),
            ("w_ptr", "*bf16"),
            ("out_ptr", "*bf16"),
            ("M", "i32"),
            ("H", "i32"),
            ("eps", "fp32"),
        ],
        "rmsnorm_bf16_to_bf16_cuda" => &[
            ("x_ptr", "*bf16"),
            ("w_ptr", "*bf16"),
            ("out_ptr", "*bf16"),
            ("M", "i32"),
            ("H", "i32"),
            ("eps", "fp32"),
        ],
        "bf16_to_f32_cuda" => &[("x_ptr", "*bf16"), ("out_ptr", "*fp32"), ("N", "i32")],
        "residual_add_f32_to_bf16_cuda" => &[
            ("a_ptr", "*fp32"),
            ("b_ptr", "*fp32"),
            ("out_ptr", "*bf16"),
            ("N", "i32"),
        ],
        "static_sconv4_cuda" => &[
            ("x_ptr", "*bf16"),
            ("weight_ptr", "*bf16"),
            ("state_ptr", "*fp32"),
            ("window_ptr", "*fp32"),
            ("out_ptr", "*bf16"),
            ("slot_ids_ptr", "*i32"),
            ("seq_starts_ptr", "*i32"),
            ("B", "i32"),
            ("C", "i32"),
            ("window_stride", "i32"),
            ("record_window", "i32"),
        ],
        "dynamic_sconv4_cuda" => &[
            ("x_ptr", "*bf16"),
            ("static_w_ptr", "*bf16"),
            ("dynamic_ptr", "*bf16"),
            ("state_ptr", "*fp32"),
            ("window_ptr", "*fp32"),
            ("out_ptr", "*bf16"),
            ("slot_ids_ptr", "*i32"),
            ("seq_starts_ptr", "*i32"),
            ("B", "i32"),
            ("C", "i32"),
            ("head_dim", "i32"),
            ("window_stride", "i32"),
            ("record_window", "i32"),
        ],
        "sconv4_commit_cuda" => &[
            ("window_ptr", "*fp32"),
            ("state_ptr", "*fp32"),
            ("slot_ids_ptr", "*i32"),
            ("accepted_ptr", "*i32"),
            ("B", "i32"),
            ("C", "i32"),
            ("window_stride", "i32"),
        ],
        "dflare_mix_norm_cuda" => &[
            ("taps_ptr", "*bf16"),
            ("fuse_w_ptr", "*bf16"),
            ("norm_w_ptr", "*bf16"),
            ("out_ptr", "*bf16"),
            ("M", "i32"),
            ("H", "i32"),
            ("row_idx", "i32"),
            ("eps", "fp32"),
        ],
        "fused_add_rmsnorm_bf16_cuda" => &[
            ("x_ptr", "*bf16"),
            ("res_ptr", "*bf16"),
            ("w_ptr", "*bf16"),
            ("res_out_ptr", "*bf16"),
            ("norm_out_ptr", "*bf16"),
            ("M", "i32"),
            ("H", "i32"),
            ("has_residual", "i32"),
            ("eps", "fp32"),
        ],
        "silu_mul_bf16_cuda" => &[
            ("gate_ptr", "*bf16"),
            ("up_ptr", "*bf16"),
            ("out_ptr", "*bf16"),
            ("N", "i32"),
        ],
        "dspark_markov_rnn_step_cuda" => &[
            ("state_in_ptr", "*bf16"),
            ("raw_ptr", "*bf16"),
            ("state_out_ptr", "*bf16"),
            ("latent_out_ptr", "*bf16"),
            ("B", "i32"),
            ("rank", "i32"),
        ],
        "dspark_add_bias_softcap_bf16_cuda" => &[
            ("base_ptr", "*bf16"),
            ("bias_ptr", "*bf16"),
            ("out_ptr", "*bf16"),
            ("B", "i32"),
            ("V_stride", "i32"),
            ("V_active", "i32"),
            ("cap", "fp32"),
        ],
        "lm_topk_softcap_f32_split_cuda" => {
            let expected_grid = Grid::parse("(64, M, 1)")?;
            if spec.grid != expected_grid {
                return Err(ExecutorError::Manifest(
                    "lm_topk_softcap_f32_split_cuda grid must be (64, M, 1)".to_owned(),
                ));
            }
            &[
                ("logits_ptr", "*fp32"),
                ("part_keys_ptr", "*u64"),
                ("part_nan_ptr", "*i32"),
                ("V_stride", "i32"),
                ("V_active", "i32"),
                ("cap", "fp32"),
            ]
        }
        "lm_topk_softcap_f32_merge_cuda" => &[
            ("part_keys_ptr", "*u64"),
            ("part_nan_ptr", "*i32"),
            ("out_logits_ptr", "*fp32"),
            ("out_ids_ptr", "*i32"),
            ("out_argmax_ptr", "*i32"),
            ("map_ptr", "*i32"),
            ("splits", "i32"),
            ("V_active", "i32"),
            ("mapped", "i32"),
        ],
        "lm_topk_softcap_bf16_split_cuda" => &[
            ("logits_ptr", "*bf16"),
            ("part_keys_ptr", "*u64"),
            ("part_nan_ptr", "*i32"),
            ("V_stride", "i32"),
            ("V_active", "i32"),
            ("cap", "fp32"),
        ],
        "lm_topk_softcap_bf16_merge_cuda" => &[
            ("part_keys_ptr", "*u64"),
            ("part_nan_ptr", "*i32"),
            ("out_logits_ptr", "*fp32"),
            ("out_ids_ptr", "*i32"),
            ("out_argmax_ptr", "*i32"),
            ("map_ptr", "*i32"),
            ("splits", "i32"),
            ("V_active", "i32"),
            ("mapped", "i32"),
        ],
        "unpack_qrsg_bf16_cuda" => &[
            ("packed_ptr", "*bf16"),
            ("q_out_ptr", "*bf16"),
            ("r_out_ptr", "*bf16"),
            ("sink_out_ptr", "*bf16"),
            ("gate_out_ptr", "*bf16"),
            ("M", "i32"),
            ("q_dim", "i32"),
            ("r_dim", "i32"),
            ("s_dim", "i32"),
            ("g_dim", "i32"),
        ],
        "unpack_kv_bf16_cuda" => &[
            ("packed_kv_ptr", "*bf16"),
            ("k_out_ptr", "*bf16"),
            ("v_out_ptr", "*bf16"),
            ("M", "i32"),
            ("k_dim", "i32"),
            ("v_dim", "i32"),
        ],
        "message_gate_apply_fg_cuda" => &[
            ("hidden_ptr", "*fp32"),
            ("message_ptr", "*fp32"),
            ("fg_pre_ptr", "*fp32"),
            ("out_ptr", "*fp32"),
            ("M", "i32"),
            ("H", "i32"),
        ],
        "static_sconv4_epilogue_cuda" | "static_sconv4_epilogue_64_cuda" | SCONV_EPILOGUE_VEC8 => {
            &[
                ("x_ptr", "*bf16"),
                ("weight_ptr", "*bf16"),
                ("state_ptr", "*fp32"),
                ("window_ptr", "*fp32"),
                ("residual_in_ptr", "*fp32"),
                ("residual_out_ptr", "*fp32"),
                ("x_bf16_out_ptr", "*bf16"),
                ("slot_ids_ptr", "*i32"),
                ("seq_starts_ptr", "*i32"),
                ("B", "i32"),
                ("C", "i32"),
                ("window_stride", "i32"),
                ("record_window", "i32"),
                ("epilogue_mode", "i32"),
            ]
        }
        "attn_residual_rmsnorm_bf16_cuda"
        | "attn_residual_rmsnorm_bf16_v2_cuda"
        | ATTN_RESIDUAL_NORM_V3
        | ATTN_RESIDUAL_NORM_VEC4
        | ATTN_RESIDUAL_NORM_SMALLM => &[
            ("blocks_ptr", "*fp32"),
            ("partial_ptr", "*fp32"),
            ("queries_ptr", "*fp32"),
            ("norm_w_ptr", "*bf16"),
            ("out_bf16_ptr", "*bf16"),
            ("M", "i32"),
            ("H", "i32"),
            ("num_blocks", "i32"),
            ("num_queries", "i32"),
            ("normalize_values", "i32"),
            ("eps", "fp32"),
        ],
        "static_sconv4_par_cuda" => &[
            ("x_ptr", "*bf16"),
            ("weight_ptr", "*bf16"),
            ("state_ptr", "*fp32"),
            ("out_ptr", "*bf16"),
            ("slot_ids_ptr", "*i32"),
            ("seq_starts_ptr", "*i32"),
            ("B", "i32"),
            ("C", "i32"),
        ],
        "static_sconv4_epilogue_par_cuda" | SCONV_EPILOGUE_PAR_VEC4 => &[
            ("x_ptr", "*bf16"),
            ("weight_ptr", "*bf16"),
            ("state_ptr", "*fp32"),
            ("residual_in_ptr", "*fp32"),
            ("residual_out_ptr", "*fp32"),
            ("x_bf16_out_ptr", "*bf16"),
            ("slot_ids_ptr", "*i32"),
            ("seq_starts_ptr", "*i32"),
            ("B", "i32"),
            ("C", "i32"),
            ("epilogue_mode", "i32"),
        ],
        "dynamic_sconv4_par_cuda" => &[
            ("x_ptr", "*bf16"),
            ("static_w_ptr", "*bf16"),
            ("dynamic_ptr", "*bf16"),
            ("state_ptr", "*fp32"),
            ("out_ptr", "*bf16"),
            ("slot_ids_ptr", "*i32"),
            ("seq_starts_ptr", "*i32"),
            ("B", "i32"),
            ("C", "i32"),
            ("head_dim", "i32"),
        ],
        "sconv4_advance_state_cuda" => &[
            ("x_ptr", "*bf16"),
            ("state_ptr", "*fp32"),
            ("slot_ids_ptr", "*i32"),
            ("seq_starts_ptr", "*i32"),
            ("B", "i32"),
            ("C", "i32"),
        ],
        "sconv4_commit_batched_cuda" => &[
            ("pool_ptrs_bytes", "*u8"),
            ("pool_channels_ptr", "*i32"),
            ("slot_ids_ptr", "*i32"),
            ("accepted_ptr", "*i32"),
            ("B", "i32"),
            ("num_pools", "i32"),
            ("window_stride", "i32"),
        ],
        "dspark_pack_rnn_in_cuda" => &[
            ("state_ptr", "*bf16"),
            ("markov_w1_ptr", "*bf16"),
            ("prev_tokens_ptr", "*i32"),
            ("final_x_step_ptr", "*bf16"),
            ("rnn_in_aug_ptr", "*bf16"),
            ("B", "i32"),
            ("rank", "i32"),
            ("H", "i32"),
            ("rnn_in_aug_stride", "i32"),
            ("vocab_size", "i32"),
        ],
        "dspark_markov_rnn_step_aug_cuda" => &[
            ("state_in_ptr", "*bf16"),
            ("raw_ptr", "*bf16"),
            ("state_out_ptr", "*bf16"),
            ("latent_aug_out_ptr", "*bf16"),
            ("B", "i32"),
            ("rank", "i32"),
            ("rank_aug_stride", "i32"),
        ],
        "lm_argmax_softcap_f32_split_cuda" => &[
            ("logits_ptr", "*fp32"),
            ("part_keys_ptr", "*u64"),
            ("part_nan_ptr", "*i32"),
            ("V_stride", "i32"),
            ("V_active", "i32"),
            ("cap", "fp32"),
        ],
        "lm_argmax_softcap_f32_merge_cuda" | "lm_argmax_softcap_bf16_merge_cuda" => &[
            ("part_keys_ptr", "*u64"),
            ("part_nan_ptr", "*i32"),
            ("out_argmax_ptr", "*i32"),
            ("map_ptr", "*i32"),
            ("splits", "i32"),
            ("V_active", "i32"),
            ("mapped", "i32"),
        ],
        "dspark_add_bias_softcap_argmax_bf16_split_cuda" => &[
            ("base_ptr", "*bf16"),
            ("bias_ptr", "*bf16"),
            ("part_keys_ptr", "*u64"),
            ("part_nan_ptr", "*i32"),
            ("V_stride", "i32"),
            ("V_active", "i32"),
            ("cap", "fp32"),
        ],
        "dspark_markov_head_argmax_split_cuda" => {
            if spec.constexprs.get("MARKOV_RANK") != Some(&256)
                || spec.constexprs.get("TILE_B") != Some(&4)
            {
                return Err(ExecutorError::Manifest(format!(
                    "{} geometry mismatch",
                    spec.name
                )));
            }
            &[
                ("base_ptr", "*bf16"),
                ("latent_aug_ptr", "*bf16"),
                ("fold_weight_aug_ptr", "*bf16"),
                ("part_keys_ptr", "*u64"),
                ("part_nan_ptr", "*i32"),
                ("B", "i32"),
                ("V_stride", "i32"),
                ("V_active", "i32"),
                ("rank_aug", "i32"),
                ("cap", "fp32"),
            ]
        }
        "dspark_gather_taps_cuda" => &[
            ("src_ptr", "*bf16"),
            ("dst_ptr", "*bf16"),
            ("src_rows_ptr", "*i32"),
            ("dst_rows_ptr", "*i32"),
            ("num_rows", "i32"),
            ("row_elems", "i32"),
            ("src_limit", "i32"),
            ("dst_limit", "i32"),
            ("use_dst_rows", "i32"),
        ],
        "message_gate_up_apply_tc_cuda" => &[
            ("hidden_ptr", "*fp32"),
            ("message_ptr", "*fp32"),
            ("gate_bf16_ptr", "*bf16"),
            ("forget_gain_w_ptr", "*bf16"),
            ("out_ptr", "*fp32"),
            ("M", "i32"),
            ("H", "i32"),
            ("rank", "i32"),
        ],
        "batched_dual_rmsnorm_concat_bf16_cuda" | BATCHED_DUAL_RMSNORM_VEC4 => &[
            ("hidden_ptr", "*fp32"),
            ("message_ptr", "*fp32"),
            ("out_ptr", "*bf16"),
            ("M", "i32"),
            ("H", "i32"),
            ("branches", "i32"),
            ("h_branch_stride", "i32"),
            ("eps", "fp32"),
        ],
        "message_gate_apply_fg_rmsnorm_bf16_cuda" | MGATE_RMSNORM_VEC4 => &[
            ("hidden_ptr", "*fp32"),
            ("message_ptr", "*fp32"),
            ("fg_pre_ptr", "*fp32"),
            ("w_ptr", "*bf16"),
            ("out_ptr", "*bf16"),
            ("M", "i32"),
            ("H", "i32"),
            ("branches", "i32"),
            ("h_branch_stride", "i32"),
            ("w_branch_stride", "i32"),
            ("eps", "fp32"),
        ],
        "static_sconv4_moe_epilogue_cuda" => &MOE_SCONV_ARGS[..14],
        MOE_SCONV_W16 | MOE_SCONV_VEC8 => MOE_SCONV_ARGS,
        MOE_SCONV_TILED => {
            if spec.constexprs.get("TILE_T") != Some(&(MOE_SCONV_TILE_TOKENS as u32)) {
                return Err(ExecutorError::Manifest(format!(
                    "{MOE_SCONV_TILED}: expected TILE_T={MOE_SCONV_TILE_TOKENS}"
                )));
            }
            MOE_SCONV_ARGS
        }
        MOE_SCONV_PAR8 => &[
            ("moe_partial_ptr", "*bf16"),
            ("topk_weights_ptr", "*fp32"),
            ("weight_ptr", "*bf16"),
            ("state_ptr", "*fp32"),
            ("residual_in_ptr", "*fp32"),
            ("residual_out_ptr", "*fp32"),
            ("x_bf16_out_ptr", "*bf16"),
            ("slot_ids_ptr", "*i32"),
            ("seq_starts_ptr", "*i32"),
            ("B", "i32"),
            ("C", "i32"),
            ("apply_weights", "i32"),
            ("epilogue_mode", "i32"),
        ],
        MOE_SCONV_ADVANCE | MOE_SCONV_ADVANCE_VEC8 => &[
            ("moe_partial_ptr", "*bf16"),
            ("topk_weights_ptr", "*fp32"),
            ("state_ptr", "*fp32"),
            ("slot_ids_ptr", "*i32"),
            ("seq_starts_ptr", "*i32"),
            ("B", "i32"),
            ("C", "i32"),
            ("apply_weights", "i32"),
        ],
        ROUTER_GEMM => {
            if spec.constexprs.get("MAX_M") != Some(&16) {
                return Err(ExecutorError::Manifest(format!(
                    "{ROUTER_GEMM}: expected MAX_M=16"
                )));
            }
            &[
                ("x_ptr", "*bf16"),
                ("w_ptr", "*bf16"),
                ("out_ptr", "*bf16"),
                ("M", "i32"),
                ("N", "i32"),
                ("K", "i32"),
            ]
        }
        MOE_REDUCE_VEC8 => &[
            ("partial", "*bf16"),
            ("topk_weights", "*fp32"),
            ("out", "*bf16"),
            ("tokens", "i32"),
            ("hidden", "i32"),
            ("apply_weights", "i32"),
        ],
        "static_kv_sconv4_cuda" | KV_SCONV_STRIDED_VEC8 => &[
            ("k_in_ptr", "*bf16"),
            ("v_in_ptr", "*bf16"),
            ("k_weight_ptr", "*bf16"),
            ("v_weight_ptr", "*bf16"),
            ("k_state_ptr", "*fp32"),
            ("v_state_ptr", "*fp32"),
            ("k_window_ptr", "*fp32"),
            ("v_window_ptr", "*fp32"),
            ("k_out_ptr", "*bf16"),
            ("v_out_ptr", "*bf16"),
            ("slot_ids_ptr", "*i32"),
            ("seq_starts_ptr", "*i32"),
            ("B", "i32"),
            ("C", "i32"),
            ("window_stride", "i32"),
            ("record_window", "i32"),
        ],
        "static_kv_sconv4_par_cuda" | KV_SCONV_STRIDED_PAR => &[
            ("k_in_ptr", "*bf16"),
            ("v_in_ptr", "*bf16"),
            ("k_weight_ptr", "*bf16"),
            ("v_weight_ptr", "*bf16"),
            ("k_state_ptr", "*fp32"),
            ("v_state_ptr", "*fp32"),
            ("k_out_ptr", "*bf16"),
            ("v_out_ptr", "*bf16"),
            ("slot_ids_ptr", "*i32"),
            ("seq_starts_ptr", "*i32"),
            ("B", "i32"),
            ("C", "i32"),
        ],
        "sconv4_advance_state_dual_cuda" | KV_SCONV_ADVANCE_STRIDED => &[
            ("x0_ptr", "*bf16"),
            ("st0_ptr", "*fp32"),
            ("x1_ptr", "*bf16"),
            ("st1_ptr", "*fp32"),
            ("slot_ids_ptr", "*i32"),
            ("seq_starts_ptr", "*i32"),
            ("B", "i32"),
            ("C", "i32"),
        ],
        other => {
            return Err(ExecutorError::Manifest(format!(
                "unknown inkling_ops_cuda kernel {other}"
            )));
        }
    };
    if matches!(
        spec.name.as_str(),
        KV_SCONV_STRIDED_VEC8 | KV_SCONV_STRIDED_PAR | KV_SCONV_ADVANCE_STRIDED
    ) {
        let mut strided_args = expected.to_vec();
        strided_args.push(("kv_in_stride", "i32"));
        check_arguments(spec, &strided_args)
    } else {
        check_arguments(spec, expected)
    }
}
