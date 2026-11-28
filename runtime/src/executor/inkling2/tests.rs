use std::collections::HashSet;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use super::kernels::{
    FAST_MOE_ALIGN64, GLOBAL_BM80, Inkling2KernelDirs, MXFP8_M64_KERNEL_NAMES, SWA_BM20_SPLIT,
    mxfp8_cache_size,
};
use super::*;
use crate::cuda::cublaslt::mock as blas_mock;
use crate::cuda::ffi::mock::{self, Operation};
use crate::execution_package::{ExecutionPackage, sha256};
use crate::executor::marlin_fast::M64_KERNEL_NAMES;

static NEXT_DIR: AtomicUsize = AtomicUsize::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(label: &str) -> Self {
        let seq = NEXT_DIR.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "sm80-inkling2-exec-{label}-{}-{seq}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn mock_context() -> Context {
    mock::reset();
    blas_mock::reset();
    Context::with_driver(mock::driver(), 0).unwrap()
}

fn args_json(args: &[(&str, &str)]) -> String {
    let mut out = String::new();
    for (i, (name, ty)) in args.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        let _ = write!(out, "{{\"name\": \"{name}\", \"type\": \"{ty}\"}}");
    }
    out
}

fn constexprs_json(entries: &[(&str, u32)]) -> String {
    let mut out = String::from("{");
    for (i, (k, v)) in entries.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        let _ = write!(out, "\"{k}\": {v}");
    }
    out.push('}');
    out
}

#[allow(clippy::too_many_arguments)]
fn kernel_json(
    name: &str,
    cubin: &str,
    digest: &str,
    args: &[(&str, &str)],
    warps: u32,
    stages: u32,
    shared: u32,
    grid: &str,
    constexprs: &[(&str, u32)],
) -> String {
    format!(
        "{{\"name\": \"{name}\", \"entry_symbol\": \"{name}\", \"arguments\": [{}], \"hidden_arguments\": [], \"constexprs\": {}, \"num_warps\": {warps}, \"num_stages\": {stages}, \"shared_memory_bytes\": {shared}, \"grid\": \"{grid}\", \"cubin\": \"{cubin}\", \"sha256\": \"{digest}\"}}",
        args_json(args),
        constexprs_json(constexprs),
    )
}

fn write_manifest(dir: &Path, entries: &[String]) {
    let body = format!(
        "{{\n  \"format\": \"sm80-cuda-kernels/v1\",\n  \"target\": {{\"backend\": \"cuda\", \"architecture\": 80, \"warp_size\": 32}},\n  \"kernels\": [\n    {}\n  ]\n}}\n",
        entries.join(",\n    ")
    );
    std::fs::write(dir.join("manifest.json"), body).unwrap();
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

fn write_mock_kernel_packs(root: &Path, include_fast: bool) -> Inkling2KernelDirs {
    // 1. marlin_moe
    let marlin_dir = root.join("marlin_moe");
    std::fs::create_dir_all(&marlin_dir).unwrap();
    let moe_img = b"mock marlin_moe cubin";
    let rep_img = b"mock marlin_repack cubin";
    std::fs::write(marlin_dir.join("marlin_moe.cubin"), moe_img).unwrap();
    std::fs::write(marlin_dir.join("repack.cubin"), rep_img).unwrap();
    let moe_sha = sha256(moe_img).hex();
    let rep_sha = sha256(rep_img).hex();
    let mut entries = vec![
        kernel_json(
            "marlin_nvfp4_m8_k128_n128_t256",
            "marlin_moe.cubin",
            &moe_sha,
            MARLIN_GEMM_ARGS,
            8,
            4,
            57_600,
            "(1, 1, 1)",
            &[
                ("MOE_BLOCK_SIZE", 8),
                ("THREAD_K", 128),
                ("THREAD_N", 128),
                ("THREADS", 256),
                ("STAGES", 4),
                ("GROUP_BLOCKS", 1),
                ("dual_w13_global_scale", 1),
            ],
        ),
        kernel_json(
            "marlin_nvfp4_m8_k64_n128_t128",
            "marlin_moe.cubin",
            &moe_sha,
            MARLIN_GEMM_ARGS,
            4,
            4,
            28_928,
            "(1, 1, 1)",
            &[
                ("MOE_BLOCK_SIZE", 8),
                ("THREAD_K", 64),
                ("THREAD_N", 128),
                ("THREADS", 128),
                ("STAGES", 4),
                ("GROUP_BLOCKS", 1),
                ("dual_w13_global_scale", 1),
            ],
        ),
        kernel_json(
            "marlin_nvfp4_m8_k128_n64_t128",
            "marlin_moe.cubin",
            &moe_sha,
            MARLIN_GEMM_ARGS,
            4,
            4,
            37_120,
            "(1, 1, 1)",
            &[
                ("MOE_BLOCK_SIZE", 8),
                ("THREAD_K", 128),
                ("THREAD_N", 64),
                ("THREADS", 128),
                ("STAGES", 4),
                ("GROUP_BLOCKS", 1),
                ("dual_w13_global_scale", 1),
            ],
        ),
        kernel_json(
            "marlin_repack_nvfp4",
            "repack.cubin",
            &rep_sha,
            &[
                ("input", "*u8"),
                ("output", "*u8"),
                ("size_k", "i32"),
                ("size_n", "i32"),
                ("input_expert_stride", "i32"),
                ("output_expert_stride", "i32"),
            ],
            8,
            4,
            4096,
            "(1, 1, 1)",
            &[],
        ),
        kernel_json(
            "marlin_zero_i32",
            "repack.cubin",
            &rep_sha,
            &[("values", "*i32"), ("count", "i32")],
            4,
            4,
            0,
            "(1, 1, 1)",
            &[],
        ),
        kernel_json(
            "marlin_nvfp4_scale_reduce",
            "repack.cubin",
            &rep_sha,
            &[("scales", "*u8"), ("max_scaled", "*u32"), ("count", "i32")],
            4,
            4,
            0,
            "(1, 1, 1)",
            &[],
        ),
        kernel_json(
            "marlin_nvfp4_process_scales",
            "repack.cubin",
            &rep_sha,
            &[
                ("input", "*u8"),
                ("output", "*u8"),
                ("max_scaled", "*u32"),
                ("groups", "i32"),
                ("size_n", "i32"),
            ],
            4,
            4,
            0,
            "(1, 1, 1)",
            &[],
        ),
        kernel_json(
            "marlin_nvfp4_process_global_scales",
            "repack.cubin",
            &rep_sha,
            &[
                ("input", "*fp32"),
                ("output", "*fp32"),
                ("max_scaled", "*u32"),
                ("experts", "i32"),
                ("input_stride", "i32"),
            ],
            4,
            4,
            0,
            "(1, 1, 1)",
            &[("dual_w13_global_scale", 1)],
        ),
    ];
    write_manifest(&marlin_dir, &entries);

    // 2. optional marlin_moe_fast
    let fast_dir = if include_fast {
        let dir = root.join("marlin_moe_fast");
        crate::executor::marlin_fast::write_mock_pack(&dir);
        Some(dir)
    } else {
        None
    };

    // 3. inkling_moe_cuda
    let imoe_dir = root.join("inkling_moe_cuda");
    std::fs::create_dir_all(&imoe_dir).unwrap();
    let mxfp8_img = b"mock marlin_mxfp8 cubin";
    let mxfp8_rep_img = b"mock repack_mxfp8 cubin";
    let imoe_img = b"mock inkling_moe cubin";
    std::fs::write(imoe_dir.join("marlin_mxfp8.cubin"), mxfp8_img).unwrap();
    std::fs::write(imoe_dir.join("repack_mxfp8.cubin"), mxfp8_rep_img).unwrap();
    std::fs::write(imoe_dir.join("inkling_moe.cubin"), imoe_img).unwrap();
    let mxfp8_sha = sha256(mxfp8_img).hex();
    let mxfp8_rep_sha = sha256(mxfp8_rep_img).hex();
    let imoe_sha = sha256(imoe_img).hex();
    entries = vec![
        kernel_json(
            "marlin_mxfp8_m8_k128_n128_t256",
            "marlin_mxfp8.cubin",
            &mxfp8_sha,
            MARLIN_GEMM_ARGS,
            8,
            4,
            mxfp8_cache_size(128, 128, 4, 8),
            "(1, 1, 1)",
            &[
                ("MOE_BLOCK_SIZE", 8),
                ("THREAD_K", 128),
                ("THREAD_N", 128),
                ("THREADS", 256),
                ("STAGES", 4),
                ("GROUP_BLOCKS", 2),
            ],
        ),
        kernel_json(
            "marlin_mxfp8_m8_k64_n128_t128",
            "marlin_mxfp8.cubin",
            &mxfp8_sha,
            MARLIN_GEMM_ARGS,
            4,
            4,
            mxfp8_cache_size(64, 128, 4, 8),
            "(1, 1, 1)",
            &[
                ("MOE_BLOCK_SIZE", 8),
                ("THREAD_K", 64),
                ("THREAD_N", 128),
                ("THREADS", 128),
                ("STAGES", 4),
                ("GROUP_BLOCKS", 2),
            ],
        ),
        kernel_json(
            "marlin_mxfp8_m8_k128_n64_t128",
            "marlin_mxfp8.cubin",
            &mxfp8_sha,
            MARLIN_GEMM_ARGS,
            4,
            4,
            mxfp8_cache_size(128, 64, 4, 8),
            "(1, 1, 1)",
            &[
                ("MOE_BLOCK_SIZE", 8),
                ("THREAD_K", 128),
                ("THREAD_N", 64),
                ("THREADS", 128),
                ("STAGES", 4),
                ("GROUP_BLOCKS", 2),
            ],
        ),
        kernel_json(
            "marlin_repack_mxfp8",
            "repack_mxfp8.cubin",
            &mxfp8_rep_sha,
            &[
                ("input", "*u8"),
                ("output", "*u8"),
                ("size_k", "i32"),
                ("size_n", "i32"),
                ("input_expert_stride", "i32"),
                ("output_expert_stride", "i32"),
            ],
            8,
            8,
            8192,
            "(1, 1, 1)",
            &[
                ("PACK_FACTOR", 4),
                ("TILE_K", 16),
                ("TILE_N", 64),
                ("STAGES", 8),
            ],
        ),
        kernel_json(
            "marlin_mxfp8_process_scales",
            "repack_mxfp8.cubin",
            &mxfp8_rep_sha,
            &[
                ("input", "*u8"),
                ("output", "*u8"),
                ("groups", "i32"),
                ("size_n", "i32"),
            ],
            8,
            1,
            0,
            "(1, 1, 1)",
            &[("GROUP_SIZE", 32)],
        ),
        kernel_json(
            "marlin_moe_align8_e128_k8",
            "repack_mxfp8.cubin",
            &mxfp8_rep_sha,
            &[
                ("topk_ids", "*i32"),
                ("sorted_token_ids", "*i32"),
                ("expert_ids", "*i32"),
                ("total_tokens_post_pad", "*i32"),
                ("tokens", "i32"),
                ("max_num_tokens_padded", "i32"),
                ("max_num_m_blocks", "i32"),
            ],
            8,
            1,
            0,
            "(1, 1, 1)",
            &[
                ("EXPERTS", 128),
                ("TOPK", 8),
                ("MAX_TOKENS", 256),
                ("MOE_BLOCK_SIZE", 8),
            ],
        ),
        kernel_json(
            "router_sigmoid_top8_bf16_cuda",
            "inkling_moe.cubin",
            &imoe_sha,
            &[
                ("logits", "*bf16"),
                ("bias", "*fp32"),
                ("ids", "*i32"),
                ("weights", "*fp32"),
                ("route_scale", "fp32"),
                ("logits_stride", "i32"),
                ("tokens", "i32"),
            ],
            4,
            1,
            0,
            "(cdiv(M, 4), 1, 1)",
            &[("E", 128), ("TOPK", 8), ("WARPS_PER_CTA", 4)],
        ),
        kernel_json(
            "router_sigmoid_top8_f32_cuda",
            "inkling_moe.cubin",
            &imoe_sha,
            &[
                ("logits", "*fp32"),
                ("bias", "*fp32"),
                ("ids", "*i32"),
                ("weights", "*fp32"),
                ("route_scale", "fp32"),
                ("logits_stride", "i32"),
                ("tokens", "i32"),
            ],
            4,
            1,
            0,
            "(cdiv(M, 4), 1, 1)",
            &[("E", 128), ("TOPK", 8), ("WARPS_PER_CTA", 4)],
        ),
        kernel_json(
            "softcapped_swiglu_interleaved_cuda",
            "inkling_moe.cubin",
            &imoe_sha,
            &[
                ("x", "*bf16"),
                ("out", "*bf16"),
                ("rows", "i32"),
                ("inter", "i32"),
                ("gate_cap", "fp32"),
                ("up_cap", "fp32"),
            ],
            4,
            1,
            0,
            "(M, cdiv(N, 256), 1)",
            &[("BLOCK_PAIRS", 128), ("ELEMS_PER_CTA", 256)],
        ),
        kernel_json(
            "moe_reduce_top8_bf16_cuda",
            "inkling_moe.cubin",
            &imoe_sha,
            &[
                ("partial", "*bf16"),
                ("topk_weights", "*fp32"),
                ("out", "*bf16"),
                ("tokens", "i32"),
                ("hidden", "i32"),
                ("apply_weights", "i32"),
            ],
            4,
            1,
            0,
            "(M, cdiv(N, 256), 1)",
            &[("TOPK", 8), ("BLOCK_PAIRS", 128), ("ELEMS_PER_CTA", 256)],
        ),
    ];
    write_manifest(&imoe_dir, &entries);

    // 4. inkling_attn_cuda
    let attn_dir = root.join("inkling_attn_cuda");
    std::fs::create_dir_all(&attn_dir).unwrap();
    let qkv_img = b"mock inkling_qkv_prep cubin";
    let rel_img = b"mock inkling_rel_attn cubin";
    std::fs::write(attn_dir.join("inkling_qkv_prep.cubin"), qkv_img).unwrap();
    std::fs::write(attn_dir.join("inkling_rel_attn.cubin"), rel_img).unwrap();
    let qkv_sha = sha256(qkv_img).hex();
    let rel_sha = sha256(rel_img).hex();
    entries = vec![
        kernel_json(
            "inkling_qkv_prep_cuda",
            "inkling_qkv_prep.cubin",
            &qkv_sha,
            &[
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
            4,
            1,
            0,
            "(M, 10, 1)",
            &[
                ("HEADS", 24),
                ("KV_HEADS", 8),
                ("D", 128),
                ("D_REL", 16),
                ("SLIDING_WINDOW", 1024),
                ("SWA_RING_USES_SLOT_STRIDE", 1),
            ],
        ),
        kernel_json(
            "inkling_swa_attn_cuda",
            "inkling_rel_attn.cubin",
            &rel_sha,
            &[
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
            4,
            2,
            0,
            "(M, 8, 1)",
            &[
                ("HEADS", 24),
                ("KV_HEADS", 8),
                ("GQA", 3),
                ("D", 128),
                ("SWA_RING_USES_SLOT_STRIDE", 1),
            ],
        ),
        kernel_json(
            "inkling_global_attn_split_cuda",
            "inkling_rel_attn.cubin",
            &rel_sha,
            &[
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
            4,
            2,
            0,
            "(M, N, 8)",
            &[("HEADS", 24), ("KV_HEADS", 8), ("GQA", 3), ("D", 128)],
        ),
        kernel_json(
            "inkling_global_attn_merge_cuda",
            "inkling_rel_attn.cubin",
            &rel_sha,
            &[
                ("partial_o_ptr", "*fp32"),
                ("partial_m_ptr", "*fp32"),
                ("partial_l_ptr", "*fp32"),
                ("gate_attn_ptr", "*bf16"),
                ("out_ptr", "*bf16"),
                ("num_splits", "i32"),
            ],
            4,
            1,
            0,
            "(M, 6, 1)",
            &[("HEADS", 24), ("D", 128)],
        ),
    ];
    write_manifest(&attn_dir, &entries);

    // 5. inkling_ops_cuda
    let ops_dir = root.join("inkling_ops_cuda");
    std::fs::create_dir_all(&ops_dir).unwrap();
    let ops_img = b"mock inkling_ops cubin";
    let topk_img = b"mock lm_topk_softcap cubin";
    std::fs::write(ops_dir.join("inkling_ops.cubin"), ops_img).unwrap();
    std::fs::write(ops_dir.join("lm_topk_softcap.cubin"), topk_img).unwrap();
    let ops_sha = sha256(ops_img).hex();
    let topk_sha = sha256(topk_img).hex();
    entries = vec![
        kernel_json(
            "attn_residual_cuda",
            "inkling_ops.cubin",
            &ops_sha,
            &[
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
            8,
            1,
            0,
            "(M, 1, 1)",
            &[("H", 2304), ("MAX_STATES", 16), ("MAX_QUERIES", 4)],
        ),
        kernel_json(
            "dual_rmsnorm_concat_bf16_cuda",
            "inkling_ops.cubin",
            &ops_sha,
            &[
                ("hidden_ptr", "*fp32"),
                ("message_ptr", "*fp32"),
                ("out_ptr", "*bf16"),
                ("M", "i32"),
                ("H", "i32"),
                ("eps", "fp32"),
            ],
            8,
            1,
            0,
            "(M, 1, 1)",
            &[("H", 2304)],
        ),
        kernel_json(
            "message_gate_apply_cuda",
            "inkling_ops.cubin",
            &ops_sha,
            &[
                ("hidden_ptr", "*fp32"),
                ("message_ptr", "*fp32"),
                ("forget_pre_ptr", "*fp32"),
                ("gain_pre_ptr", "*fp32"),
                ("out_ptr", "*fp32"),
                ("M", "i32"),
                ("H", "i32"),
            ],
            8,
            1,
            0,
            "(M, cdiv(N, 256), 1)",
            &[("H", 2304)],
        ),
        kernel_json(
            "message_gate_fused_cuda",
            "inkling_ops.cubin",
            &ops_sha,
            &[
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
            8,
            1,
            0,
            "(M, 1, 1)",
            &[("H", 2304), ("GATE_RANK", 64)],
        ),
        kernel_json(
            "rmsnorm_f32_to_bf16_cuda",
            "inkling_ops.cubin",
            &ops_sha,
            &[
                ("x_ptr", "*fp32"),
                ("w_ptr", "*bf16"),
                ("out_ptr", "*bf16"),
                ("M", "i32"),
                ("H", "i32"),
                ("eps", "fp32"),
            ],
            8,
            1,
            0,
            "(M, 1, 1)",
            &[("H", 2304)],
        ),
        kernel_json(
            "rmsnorm_bf16_to_bf16_cuda",
            "inkling_ops.cubin",
            &ops_sha,
            &[
                ("x_ptr", "*bf16"),
                ("w_ptr", "*bf16"),
                ("out_ptr", "*bf16"),
                ("M", "i32"),
                ("H", "i32"),
                ("eps", "fp32"),
            ],
            8,
            1,
            0,
            "(M, 1, 1)",
            &[("H", 2304)],
        ),
        kernel_json(
            "bf16_to_f32_cuda",
            "inkling_ops.cubin",
            &ops_sha,
            &[("x_ptr", "*bf16"), ("out_ptr", "*fp32"), ("N", "i32")],
            8,
            1,
            0,
            "(cdiv(N, 256), 1, 1)",
            &[("THREADS", 256)],
        ),
        kernel_json(
            "residual_add_f32_to_bf16_cuda",
            "inkling_ops.cubin",
            &ops_sha,
            &[
                ("a_ptr", "*fp32"),
                ("b_ptr", "*fp32"),
                ("out_ptr", "*bf16"),
                ("N", "i32"),
            ],
            8,
            1,
            0,
            "(cdiv(N, 256), 1, 1)",
            &[("THREADS", 256)],
        ),
        kernel_json(
            "static_sconv4_cuda",
            "inkling_ops.cubin",
            &ops_sha,
            &[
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
            8,
            1,
            0,
            "(B, cdiv(N, 256), 1)",
            &[("SCONV_K", 4), ("H", 2304), ("KV_C", 1024)],
        ),
        kernel_json(
            "dynamic_sconv4_cuda",
            "inkling_ops.cubin",
            &ops_sha,
            &[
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
            8,
            1,
            0,
            "(B, cdiv(N, 256), 1)",
            &[("SCONV_K", 4), ("KV_C", 1024), ("HEAD_DIM", 128)],
        ),
        kernel_json(
            "sconv4_commit_cuda",
            "inkling_ops.cubin",
            &ops_sha,
            &[
                ("window_ptr", "*fp32"),
                ("state_ptr", "*fp32"),
                ("slot_ids_ptr", "*i32"),
                ("accepted_ptr", "*i32"),
                ("B", "i32"),
                ("C", "i32"),
                ("window_stride", "i32"),
            ],
            8,
            1,
            0,
            "(B, cdiv(N, 256), 1)",
            &[("SCONV_K", 4)],
        ),
        kernel_json(
            "lm_topk_softcap_f32_split_cuda",
            "lm_topk_softcap.cubin",
            &topk_sha,
            &[
                ("logits_ptr", "*fp32"),
                ("part_keys_ptr", "*u64"),
                ("part_nan_ptr", "*i32"),
                ("V_stride", "i32"),
                ("V_active", "i32"),
                ("cap", "fp32"),
            ],
            8,
            1,
            0,
            "(64, M, 1)",
            &[
                ("TOPK", 64),
                ("MAX_SPLITS", 64),
                ("VOCAB", 201024),
                ("UNPADDED_VOCAB", 200058),
            ],
        ),
        kernel_json(
            "lm_topk_softcap_f32_merge_cuda",
            "lm_topk_softcap.cubin",
            &topk_sha,
            &[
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
            8,
            1,
            0,
            "(M, 1, 1)",
            &[("TOPK", 64), ("MAX_SPLITS", 64)],
        ),
    ];
    write_manifest(&ops_dir, &entries);

    Inkling2KernelDirs {
        marlin_moe: marlin_dir,
        marlin_moe_fast: fast_dir,
        marlin_moe_fast_config: None,
        inkling_moe_cuda: imoe_dir,
        inkling_attn_cuda: attn_dir,
        inkling_ops_cuda: ops_dir,
    }
}

/// Same as `write_mock_kernel_packs` plus all 10 DSpark kernels added into `inkling_attn_cuda`
/// and `inkling_ops_cuda` so `Inkling2Executor` + `DSparkDrafter` load from the same kernel tree.
pub(crate) fn write_mock_kernel_packs_with_dspark(root: &Path) -> Inkling2KernelDirs {
    let dirs = write_mock_kernel_packs(root, false);

    // Append DSpark attention kernels to inkling_attn_cuda/manifest.json.
    let dspark_attn_img = b"mock dspark_attn cubin";
    std::fs::write(
        dirs.inkling_attn_cuda.join("dspark_attn.cubin"),
        dspark_attn_img,
    )
    .unwrap();
    let dspark_attn_sha = sha256(dspark_attn_img).hex();
    let attn_extra = vec![
        kernel_json(
            "dspark_ctx_kv_rope_cache_cuda",
            "dspark_attn.cubin",
            &dspark_attn_sha,
            &[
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
            4,
            1,
            0,
            "(1, 1, 1)",
            &[],
        ),
        kernel_json(
            "dspark_bidir_block_attn_cuda",
            "dspark_attn.cubin",
            &dspark_attn_sha,
            &[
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
            4,
            1,
            0,
            "(1, 1, 1)",
            &[],
        ),
    ];
    append_manifest_entries(&dirs.inkling_attn_cuda, &attn_extra);

    // Append DSpark ops + BF16 topk kernels to inkling_ops_cuda/manifest.json.
    let ops_sha =
        sha256(&std::fs::read(dirs.inkling_ops_cuda.join("inkling_ops.cubin")).unwrap()).hex();
    let topk_sha =
        sha256(&std::fs::read(dirs.inkling_ops_cuda.join("lm_topk_softcap.cubin")).unwrap()).hex();
    let ops_extra = vec![
        kernel_json(
            "dflare_mix_norm_cuda",
            "inkling_ops.cubin",
            &ops_sha,
            &[
                ("taps_ptr", "*bf16"),
                ("fuse_w_ptr", "*bf16"),
                ("norm_w_ptr", "*bf16"),
                ("out_ptr", "*bf16"),
                ("M", "i32"),
                ("H", "i32"),
                ("row_idx", "i32"),
                ("eps", "fp32"),
            ],
            8,
            1,
            0,
            "(M, 1, 1)",
            &[],
        ),
        kernel_json(
            "fused_add_rmsnorm_bf16_cuda",
            "inkling_ops.cubin",
            &ops_sha,
            &[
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
            8,
            1,
            0,
            "(M, 1, 1)",
            &[],
        ),
        kernel_json(
            "silu_mul_bf16_cuda",
            "inkling_ops.cubin",
            &ops_sha,
            &[
                ("gate_ptr", "*bf16"),
                ("up_ptr", "*bf16"),
                ("out_ptr", "*bf16"),
                ("N", "i32"),
            ],
            8,
            1,
            0,
            "(1, 1, 1)",
            &[],
        ),
        kernel_json(
            "dspark_markov_rnn_step_cuda",
            "inkling_ops.cubin",
            &ops_sha,
            &[
                ("state_in_ptr", "*bf16"),
                ("raw_ptr", "*bf16"),
                ("state_out_ptr", "*bf16"),
                ("latent_out_ptr", "*bf16"),
                ("B", "i32"),
                ("rank", "i32"),
            ],
            8,
            1,
            0,
            "(B, 1, 1)",
            &[],
        ),
        kernel_json(
            "dspark_add_bias_softcap_bf16_cuda",
            "inkling_ops.cubin",
            &ops_sha,
            &[
                ("base_ptr", "*bf16"),
                ("bias_ptr", "*bf16"),
                ("out_ptr", "*bf16"),
                ("B", "i32"),
                ("V_stride", "i32"),
                ("V_active", "i32"),
                ("cap", "fp32"),
            ],
            8,
            1,
            0,
            "(B, 1, 1)",
            &[],
        ),
        kernel_json(
            "lm_topk_softcap_bf16_split_cuda",
            "lm_topk_softcap.cubin",
            &topk_sha,
            &[
                ("logits_ptr", "*bf16"),
                ("part_keys_ptr", "*u64"),
                ("part_nan_ptr", "*i32"),
                ("V_stride", "i32"),
                ("V_active", "i32"),
                ("cap", "fp32"),
            ],
            8,
            1,
            0,
            "(64, M, 1)",
            &[],
        ),
        kernel_json(
            "lm_topk_softcap_bf16_merge_cuda",
            "lm_topk_softcap.cubin",
            &topk_sha,
            &[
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
            8,
            1,
            0,
            "(M, 1, 1)",
            &[],
        ),
    ];
    append_manifest_entries(&dirs.inkling_ops_cuda, &ops_extra);
    dirs
}

fn append_manifest_entries(dir: &Path, extra: &[String]) {
    let manifest_path = dir.join("manifest.json");
    let text = std::fs::read_to_string(&manifest_path).unwrap();
    let idx = text
        .rfind("  ]")
        .expect("manifest kernels array closing bracket");
    let mut updated = String::with_capacity(text.len() + 2048);
    updated.push_str(text[..idx].trim_end());
    updated.push_str(",\n    ");
    updated.push_str(&extra.join(",\n    "));
    updated.push('\n');
    updated.push_str(&text[idx..]);
    std::fs::write(&manifest_path, updated).unwrap();
}

pub(crate) fn build_synthetic_inkling2_package_for_tests(checkpoint_dir: &Path) -> Vec<u8> {
    build_synthetic_inkling2_package(checkpoint_dir)
}

pub(crate) fn build_synthetic_inkling2_package_with_spec_for_tests(
    checkpoint_dir: &Path,
    max_spec: u8,
) -> Vec<u8> {
    build_synthetic_inkling2_package_with_spec(checkpoint_dir, max_spec)
}

/// Builds a synthetic `sm80-exec/v3` `inkling2_loop` by-reference package with ALL 782
/// canonical `model.llm.*` tensors (40 inline NVFP4 `weight_scale_2` + 742 `device_tensor`
/// referencing a tiny 4 KiB checkpoint shard + `zero_tail_bytes`).
fn build_synthetic_inkling2_package(checkpoint_dir: &Path) -> Vec<u8> {
    build_synthetic_inkling2_package_with_spec(checkpoint_dir, 7)
}

fn build_synthetic_inkling2_package_with_spec(checkpoint_dir: &Path, max_spec: u8) -> Vec<u8> {
    build_synthetic_inkling2_package_custom(checkpoint_dir, max_spec, SLIDING_WINDOW)
}

fn build_synthetic_inkling2_package_custom(
    checkpoint_dir: &Path,
    max_spec: u8,
    swa_window: usize,
) -> Vec<u8> {
    const SHARD: &str = "model-00001-of-00001.safetensors";
    let shard_data = vec![0_u8; 4096];
    std::fs::write(checkpoint_dir.join(SHARD), &shard_data).unwrap();
    let range_256_sha = sha256(&shard_data[..256]).hex();
    let range_512_sha = sha256(&shard_data[..512]).hex();

    // (name, dtype_str, shape, layout_str, inline_payload_opt)
    let mut inline_tensors: Vec<(String, &'static str, Vec<u64>, &'static str, Vec<u8>)> =
        Vec::new();
    let mut device_tensors: Vec<(String, &'static str, Vec<u64>, &'static str, u64)> = Vec::new();

    let mut add_dev =
        |name: String, dtype_str: &'static str, shape: Vec<u64>, layout: &'static str| {
            let width: u64 = match dtype_str {
                "u8" | "fp8e4m3" => 1,
                "bf16" => 2,
                "f32" => 4,
                _ => unreachable!(),
            };
            let bytes = shape.iter().product::<u64>() * width;
            device_tensors.push((name, dtype_str, shape, layout, bytes));
        };

    // 54 top-level tensors
    add_dev(
        "model.llm.embed.weight".into(),
        "bf16",
        vec![VOCAB_SIZE as u64, HIDDEN_SIZE as u64],
        "row-major",
    );
    add_dev(
        "model.llm.embed_norm.weight".into(),
        "bf16",
        vec![HIDDEN_SIZE as u64],
        "row-major",
    );
    add_dev(
        "model.llm.norm.weight".into(),
        "bf16",
        vec![HIDDEN_SIZE as u64],
        "row-major",
    );
    add_dev(
        "model.llm.unembed.weight".into(),
        "bf16",
        vec![VOCAB_SIZE as u64, HIDDEN_SIZE as u64],
        "row-major",
    );
    add_dev(
        "model.llm.attn_res.output_query".into(),
        "f32",
        vec![HIDDEN_SIZE as u64],
        "row-major",
    );
    for i in 0..(NUM_LAYERS - 1) {
        let shape = if is_global_layer(i + 1) {
            vec![3, HIDDEN_SIZE as u64]
        } else {
            vec![HIDDEN_SIZE as u64]
        };
        add_dev(
            format!("model.llm.attn_res.attn_queries.{i}"),
            "f32",
            shape,
            "row-major",
        );
    }
    for i in 0..NUM_LAYERS {
        add_dev(
            format!("model.llm.attn_res.mlp_queries.{i}"),
            "f32",
            vec![HIDDEN_SIZE as u64],
            "row-major",
        );
    }
    add_dev(
        "model.llm.middle_cycle_cross_pass_queries".into(),
        "f32",
        vec![(2 * CORE_LEN) as u64, HIDDEN_SIZE as u64],
        "row-major",
    );
    add_dev(
        "model.llm.middle_cycle_cross_pass_kv_queries".into(),
        "f32",
        vec![(2 * CORE_LEN) as u64, HIDDEN_SIZE as u64],
        "row-major",
    );

    // 24 physical layers
    for l in 0..NUM_LAYERS {
        let p = format!("model.llm.layers.{l}");
        add_dev(
            format!("{p}.attn.wq_du.weight"),
            "bf16",
            vec![Q_DIM as u64, HIDDEN_SIZE as u64],
            "row-major",
        );
        add_dev(
            format!("{p}.attn.wk_dv.weight"),
            "bf16",
            vec![KV_DIM as u64, HIDDEN_SIZE as u64],
            "row-major",
        );
        add_dev(
            format!("{p}.attn.wv_dv.weight"),
            "bf16",
            vec![KV_DIM as u64, HIDDEN_SIZE as u64],
            "row-major",
        );
        add_dev(
            format!("{p}.attn.wr_du.weight"),
            "bf16",
            vec![R_DIM as u64, HIDDEN_SIZE as u64],
            "row-major",
        );
        add_dev(
            format!("{p}.attn.wo_ud.weight"),
            "bf16",
            vec![HIDDEN_SIZE as u64, Q_DIM as u64],
            "row-major",
        );
        add_dev(
            format!("{p}.attn.gate_attn.weight"),
            "bf16",
            vec![Q_DIM as u64, HIDDEN_SIZE as u64],
            "row-major",
        );
        add_dev(
            format!("{p}.attn.attn_sink_proj.weight"),
            "bf16",
            vec![HEADS as u64, HIDDEN_SIZE as u64],
            "row-major",
        );
        add_dev(
            format!("{p}.attn.q_l2_clip.scale"),
            "bf16",
            vec![HEADS as u64, HEAD_DIM as u64],
            "row-major",
        );
        add_dev(
            format!("{p}.attn.rel_l2_clip.scale"),
            "bf16",
            vec![HEADS as u64, D_REL as u64],
            "row-major",
        );
        add_dev(
            format!("{p}.attn.rel_logits_proj.proj"),
            "bf16",
            vec![D_REL as u64, REL_EXTENT as u64],
            "row-major",
        );
        add_dev(
            format!("{p}.attn_sconv.weight"),
            "bf16",
            vec![HIDDEN_SIZE as u64, 1, SCONV_K as u64],
            "row-major",
        );
        add_dev(
            format!("{p}.mlp_norm.weight"),
            "bf16",
            vec![HIDDEN_SIZE as u64],
            "row-major",
        );
        add_dev(
            format!("{p}.mlp_sconv.weight"),
            "bf16",
            vec![HIDDEN_SIZE as u64, 1, SCONV_K as u64],
            "row-major",
        );
        add_dev(
            format!("{p}.mlp.gate.weight"),
            "bf16",
            vec![NUM_EXPERTS as u64, HIDDEN_SIZE as u64],
            "row-major",
        );
        add_dev(
            format!("{p}.mlp.gate.bias"),
            "f32",
            vec![NUM_EXPERTS as u64],
            "row-major",
        );

        if is_global_layer(l) {
            add_dev(
                format!("{p}.q_input_norm.weight"),
                "bf16",
                vec![HIDDEN_SIZE as u64],
                "row-major",
            );
            add_dev(
                format!("{p}.k_input_norm.weight"),
                "bf16",
                vec![HIDDEN_SIZE as u64],
                "row-major",
            );
            add_dev(
                format!("{p}.v_input_norm.weight"),
                "bf16",
                vec![HIDDEN_SIZE as u64],
                "row-major",
            );
            add_dev(
                format!("{p}.attn.k_sconv.static_w"),
                "bf16",
                vec![SCONV_K as u64, KV_DIM as u64],
                "row-major",
            );
            add_dev(
                format!("{p}.attn.k_sconv.weight_proj"),
                "bf16",
                vec![(KV_HEADS * SCONV_K) as u64, HIDDEN_SIZE as u64],
                "row-major",
            );
            add_dev(
                format!("{p}.attn.v_sconv.static_w"),
                "bf16",
                vec![SCONV_K as u64, KV_DIM as u64],
                "row-major",
            );
            add_dev(
                format!("{p}.attn.v_sconv.weight_proj"),
                "bf16",
                vec![(KV_HEADS * SCONV_K) as u64, HIDDEN_SIZE as u64],
                "row-major",
            );
        } else {
            add_dev(
                format!("{p}.attn_norm.weight"),
                "bf16",
                vec![HIDDEN_SIZE as u64],
                "row-major",
            );
            add_dev(
                format!("{p}.attn.k_sconv.weight"),
                "bf16",
                vec![KV_DIM as u64, 1, SCONV_K as u64],
                "row-major",
            );
            add_dev(
                format!("{p}.attn.v_sconv.weight"),
                "bf16",
                vec![KV_DIM as u64, 1, SCONV_K as u64],
                "row-major",
            );
        }

        if is_core_layer(l) {
            for branch in ["attn", "k", "v", "mlp"] {
                add_dev(
                    format!("{p}.controllers.{branch}.down_weight"),
                    "bf16",
                    vec![GATE_RANK as u64, (2 * HIDDEN_SIZE) as u64],
                    "row-major",
                );
                add_dev(
                    format!("{p}.controllers.{branch}.forget_weight"),
                    "bf16",
                    vec![HIDDEN_SIZE as u64, GATE_RANK as u64],
                    "row-major",
                );
                add_dev(
                    format!("{p}.controllers.{branch}.gain_weight"),
                    "bf16",
                    vec![HIDDEN_SIZE as u64, GATE_RANK as u64],
                    "row-major",
                );
            }
        }

        if l < NVFP4_LAYER_COUNT {
            add_dev(
                format!("{p}.mlp.experts.w13_weight"),
                "u8",
                vec![NUM_EXPERTS as u64, W13_OUT as u64, (HIDDEN_SIZE / 2) as u64],
                "modelopt-nvfp4-weight-v1",
            );
            add_dev(
                format!("{p}.mlp.experts.w13_weight_scale"),
                "fp8e4m3",
                vec![
                    NUM_EXPERTS as u64,
                    W13_OUT as u64,
                    (HIDDEN_SIZE / 16) as u64,
                ],
                "modelopt-nvfp4-block-scale-v1",
            );
            inline_tensors.push((
                format!("{p}.mlp.experts.w13_weight_scale_2"),
                "f32",
                vec![NUM_EXPERTS as u64],
                "modelopt-nvfp4-global-scale-v1",
                vec![0_u8; NUM_EXPERTS * 4],
            ));
            add_dev(
                format!("{p}.mlp.experts.w2_weight"),
                "u8",
                vec![
                    NUM_EXPERTS as u64,
                    HIDDEN_SIZE as u64,
                    (INTERMEDIATE_SIZE / 2) as u64,
                ],
                "modelopt-nvfp4-weight-v1",
            );
            add_dev(
                format!("{p}.mlp.experts.w2_weight_scale"),
                "fp8e4m3",
                vec![
                    NUM_EXPERTS as u64,
                    HIDDEN_SIZE as u64,
                    (INTERMEDIATE_SIZE / 16) as u64,
                ],
                "modelopt-nvfp4-block-scale-v1",
            );
            inline_tensors.push((
                format!("{p}.mlp.experts.w2_weight_scale_2"),
                "f32",
                vec![NUM_EXPERTS as u64],
                "modelopt-nvfp4-global-scale-v1",
                vec![0_u8; NUM_EXPERTS * 4],
            ));
        } else {
            add_dev(
                format!("{p}.mlp.experts.w13_weight"),
                "fp8e4m3",
                vec![NUM_EXPERTS as u64, W13_OUT as u64, HIDDEN_SIZE as u64],
                "mxfp8-e4m3-weight-v1",
            );
            add_dev(
                format!("{p}.mlp.experts.w13_weight_scale"),
                "u8",
                vec![
                    NUM_EXPERTS as u64,
                    W13_OUT as u64,
                    (HIDDEN_SIZE / 32) as u64,
                ],
                "mxfp8-ue8m0-scale-v1",
            );
            add_dev(
                format!("{p}.mlp.experts.w2_weight"),
                "fp8e4m3",
                vec![
                    NUM_EXPERTS as u64,
                    HIDDEN_SIZE as u64,
                    INTERMEDIATE_SIZE as u64,
                ],
                "mxfp8-e4m3-weight-v1",
            );
            add_dev(
                format!("{p}.mlp.experts.w2_weight_scale"),
                "u8",
                vec![
                    NUM_EXPERTS as u64,
                    HIDDEN_SIZE as u64,
                    (INTERMEDIATE_SIZE / 32) as u64,
                ],
                "mxfp8-ue8m0-scale-v1",
            );
        }
    }

    assert_eq!(inline_tensors.len(), 40);
    assert_eq!(device_tensors.len(), 742);
    assert_eq!(inline_tensors.len() + device_tensors.len(), 782);

    let inline_digests: Vec<String> = inline_tensors
        .iter()
        .map(|(_, _, _, _, payload)| sha256(payload).hex())
        .collect();

    let mut offsets = vec![0_usize; inline_tensors.len()];
    let mut file_bytes = 0_usize;
    let mut header = String::new();
    for _ in 0..8 {
        let mut lines = vec![
            "sm80-exec/v3".to_owned(),
            "model thinkingmachines/Inkling-2-Mini".to_owned(),
            format!("config_sha256 {}", "00".repeat(32)),
            format!("checkpoint {SHARD} {}", sha256(&shard_data).hex()),
            format!("kernel inkling2 synthetic {}", "00".repeat(32)),
            "exporter export_inkling2.py v3".to_owned(),
            format!("shape inkling2_loop 0..23 visits 48 batch 1..32 spec {max_spec}"),
            "alignment 256".to_owned(),
            format!("file_bytes {file_bytes}"),
        ];
        for state_line in [
            format!(
                "state swa_key bf16 {NUM_SWA_VISITS},{swa_window},{KV_HEADS},{HEAD_DIM} row-major"
            ),
            format!(
                "state swa_value bf16 {NUM_SWA_VISITS},{swa_window},{KV_HEADS},{HEAD_DIM} row-major"
            ),
            format!(
                "state global_key bf16 {NUM_GLOBAL_VISITS},{MAX_CONTEXT_LIMIT},{KV_HEADS},{HEAD_DIM} row-major"
            ),
            format!(
                "state global_value bf16 {NUM_GLOBAL_VISITS},{MAX_CONTEXT_LIMIT},{KV_HEADS},{HEAD_DIM} row-major"
            ),
            format!("state sconv_k f32 {NUM_VISITS},{KV_DIM},{SCONV_K} dim-major"),
            format!("state sconv_v f32 {NUM_VISITS},{KV_DIM},{SCONV_K} dim-major"),
            format!("state sconv_attn f32 {NUM_VISITS},{HIDDEN_SIZE},{SCONV_K} dim-major"),
            format!("state sconv_mlp f32 {NUM_VISITS},{HIDDEN_SIZE},{SCONV_K} dim-major"),
            "state position i64 1 row-major".to_owned(),
        ] {
            lines.push(state_line);
        }
        for tol in ["layer_output", "attention", "sconv", "logits"] {
            lines.push(format!("tolerance {tol} 0.02 0.02"));
        }
        lines.push(format!("tensor_count {}", inline_tensors.len()));
        for (idx, (name, dt, shape, layout, payload)) in inline_tensors.iter().enumerate() {
            let s = shape
                .iter()
                .map(u64::to_string)
                .collect::<Vec<_>>()
                .join(",");
            lines.push(format!(
                "tensor {name} {dt} {s} {layout} {} {} {}",
                offsets[idx],
                payload.len(),
                inline_digests[idx]
            ));
        }
        for (name, dt, shape, layout, total_bytes) in &device_tensors {
            let s = shape
                .iter()
                .map(u64::to_string)
                .collect::<Vec<_>>()
                .join(",");
            let (range_len, range_sha) = if *total_bytes == 512 {
                (512_u64, &range_512_sha)
            } else {
                (256_u64, &range_256_sha)
            };
            let zero_tail = total_bytes - range_len;
            lines.push(format!(
                "device_tensor {name} {dt} {s} {layout} 1 {zero_tail}"
            ));
            lines.push(format!(
                "device_range {name} {SHARD} 0 {range_len} {range_sha}"
            ));
        }
        for (name, _, _, _, _) in &inline_tensors {
            lines.push(format!(
                "provenance {name} amax-div-outer-scale-denom synthetic"
            ));
        }
        for (name, _, _, _, _) in &device_tensors {
            lines.push(format!("provenance {name} copy {name}"));
        }
        lines.push("end".to_owned());
        header = lines.join("\n") + "\n";

        let mut cursor = header.len().next_multiple_of(256);
        let mut next_offsets = Vec::with_capacity(inline_tensors.len());
        for (_, _, _, _, payload) in &inline_tensors {
            next_offsets.push(cursor);
            cursor = (cursor + payload.len()).next_multiple_of(256);
        }
        if next_offsets == offsets && cursor == file_bytes {
            break;
        }
        offsets = next_offsets;
        file_bytes = cursor;
    }

    let mut out = vec![0_u8; file_bytes];
    out[..header.len()].copy_from_slice(header.as_bytes());
    for (idx, (_, _, _, _, payload)) in inline_tensors.iter().enumerate() {
        out[offsets[idx]..offsets[idx] + payload.len()].copy_from_slice(payload);
    }
    out
}

fn mock_options(checkpoint_dir: &Path) -> Inkling2ExecutorOptions {
    Inkling2ExecutorOptions {
        max_slots: 4,
        max_context: 2048,
        max_step_tokens: 80,
        cuda_graph: false,
        cublaslt_autotune_startup: false,
        cublaslt_tuning: None,
        capture_dspark_taps: true,
        cublaslt_library: None,
        host_dir: Some(checkpoint_dir.to_path_buf()),
        host_tensors: None,
        use_mock_blas: true,
        ..Inkling2ExecutorOptions::default()
    }
}

fn append_ik3_optional_ops(dirs: &Inkling2KernelDirs) {
    let ops_sha =
        sha256(&std::fs::read(dirs.inkling_ops_cuda.join("inkling_ops.cubin")).unwrap()).hex();
    let extra = vec![
        kernel_json(
            "unpack_qrsg_bf16_cuda",
            "inkling_ops.cubin",
            &ops_sha,
            &[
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
            8,
            1,
            0,
            "(M, cdiv(N, 2048), 1)",
            &[
                ("Q_DIM", 3072),
                ("R_DIM", 384),
                ("S_DIM", 24),
                ("G_DIM", 3072),
            ],
        ),
        kernel_json(
            "unpack_kv_bf16_cuda",
            "inkling_ops.cubin",
            &ops_sha,
            &[
                ("packed_kv_ptr", "*bf16"),
                ("k_out_ptr", "*bf16"),
                ("v_out_ptr", "*bf16"),
                ("M", "i32"),
                ("k_dim", "i32"),
                ("v_dim", "i32"),
            ],
            8,
            1,
            0,
            "(M, cdiv(N, 2048), 1)",
            &[("K_DIM", 1024), ("V_DIM", 1024)],
        ),
        kernel_json(
            "message_gate_apply_fg_cuda",
            "inkling_ops.cubin",
            &ops_sha,
            &[
                ("hidden_ptr", "*fp32"),
                ("message_ptr", "*fp32"),
                ("fg_pre_ptr", "*fp32"),
                ("out_ptr", "*fp32"),
                ("M", "i32"),
                ("H", "i32"),
            ],
            8,
            1,
            0,
            "(M, cdiv(N, 256), 1)",
            &[("H", 2304)],
        ),
        kernel_json(
            "static_sconv4_epilogue_cuda",
            "inkling_ops.cubin",
            &ops_sha,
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
            ],
            8,
            1,
            0,
            "(B, cdiv(N, 256), 1)",
            &[("SCONV_K", 4), ("H", 2304)],
        ),
    ];
    append_manifest_entries(&dirs.inkling_ops_cuda, &extra);
}

fn append_bm5_optional_attn(dirs: &Inkling2KernelDirs) {
    let rel_sha =
        sha256(&std::fs::read(dirs.inkling_attn_cuda.join("inkling_rel_attn.cubin")).unwrap())
            .hex();
    let extra = vec![
        kernel_json(
            "inkling_swa_prefill_bm5_cuda",
            "inkling_rel_attn.cubin",
            &rel_sha,
            &[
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
            4,
            2,
            0,
            "(M, 8, 1)",
            &[
                ("HEADS", 24),
                ("KV_HEADS", 8),
                ("GQA", 3),
                ("D", 128),
                ("BM_Q", 5),
                ("SWA_RING_USES_SLOT_STRIDE", 1),
            ],
        ),
        kernel_json(
            "inkling_global_prefill_bm5_cuda",
            "inkling_rel_attn.cubin",
            &rel_sha,
            &[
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
            4,
            2,
            0,
            "(M, N, 8)",
            &[
                ("HEADS", 24),
                ("KV_HEADS", 8),
                ("GQA", 3),
                ("D", 128),
                ("BM_Q", 5),
            ],
        ),
    ];
    append_manifest_entries(&dirs.inkling_attn_cuda, &extra);
}

pub(crate) const DSPARK_FAST_TEST_ABIS: &[(&str, &[(&str, &str)])] = &[
    (
        "unpack_kv_bf16_cuda",
        &[
            ("packed_kv_ptr", "*bf16"),
            ("k_out_ptr", "*bf16"),
            ("v_out_ptr", "*bf16"),
            ("M", "i32"),
            ("k_dim", "i32"),
            ("v_dim", "i32"),
        ],
    ),
    (
        "dspark_pack_rnn_in_cuda",
        &[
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
    ),
    (
        "dspark_markov_rnn_step_aug_cuda",
        &[
            ("state_in_ptr", "*bf16"),
            ("raw_ptr", "*bf16"),
            ("state_out_ptr", "*bf16"),
            ("latent_aug_out_ptr", "*bf16"),
            ("B", "i32"),
            ("rank", "i32"),
            ("rank_aug_stride", "i32"),
        ],
    ),
];

fn append_wave2_ops(dirs: &Inkling2KernelDirs) {
    let abis: &[(&str, &[(&str, &str)])] = &[
        (
            "attn_residual_fast_cuda",
            &[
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
        ),
        (
            "attn_residual_rmsnorm_bf16_cuda",
            &[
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
        ),
        (
            "static_sconv4_par_cuda",
            &[
                ("x_ptr", "*bf16"),
                ("weight_ptr", "*bf16"),
                ("state_ptr", "*fp32"),
                ("out_ptr", "*bf16"),
                ("slot_ids_ptr", "*i32"),
                ("seq_starts_ptr", "*i32"),
                ("B", "i32"),
                ("C", "i32"),
            ],
        ),
        (
            "static_sconv4_epilogue_par_cuda",
            &[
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
        ),
        (
            "dynamic_sconv4_par_cuda",
            &[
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
        ),
        (
            "sconv4_advance_state_cuda",
            &[
                ("x_ptr", "*bf16"),
                ("state_ptr", "*fp32"),
                ("slot_ids_ptr", "*i32"),
                ("seq_starts_ptr", "*i32"),
                ("B", "i32"),
                ("C", "i32"),
            ],
        ),
        (
            "sconv4_commit_batched_cuda",
            &[
                ("pool_ptrs_bytes", "*u8"),
                ("pool_channels_ptr", "*i32"),
                ("slot_ids_ptr", "*i32"),
                ("accepted_ptr", "*i32"),
                ("B", "i32"),
                ("num_pools", "i32"),
                ("window_stride", "i32"),
            ],
        ),
    ];
    let cubin = "inkling_ops.cubin";
    let digest = sha256(&std::fs::read(dirs.inkling_ops_cuda.join(cubin)).unwrap()).hex();
    let entries: Vec<_> = abis
        .iter()
        .chain(&DSPARK_FAST_TEST_ABIS[1..])
        .map(|(name, args)| kernel_json(name, cubin, &digest, args, 8, 1, 0, "(1, 1, 1)", &[]))
        .collect();
    append_manifest_entries(&dirs.inkling_ops_cuda, &entries);
}

fn append_wave2_moe(dirs: &Inkling2KernelDirs) {
    let dir = &dirs.inkling_moe_cuda;
    let manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("manifest.json")).unwrap()).unwrap();
    let mut align = manifest["kernels"]
        .as_array()
        .unwrap()
        .iter()
        .find(|spec| spec["name"] == "marlin_moe_align8_e128_k8")
        .unwrap()
        .clone();
    align["name"] = "marlin_moe_align16_e128_k8".into();
    align["entry_symbol"] = "marlin_moe_align16_e128_k8".into();
    align["constexprs"]["MOE_BLOCK_SIZE"] = 16.into();
    let cubin = "marlin_mxfp8.cubin";
    let digest = sha256(&std::fs::read(dir.join(cubin)).unwrap()).hex();
    let mut entries = vec![align.to_string()];
    for block in [8, 16] {
        for n in [256, 128] {
            entries.push(kernel_json(
                &format!("marlin_mxfp8_m{block}_k64_n{n}_t128_s3"),
                cubin,
                &digest,
                MARLIN_GEMM_ARGS,
                4,
                3,
                mxfp8_cache_size(64, n, 3, block),
                "(1, 1, 1)",
                &[
                    ("MOE_BLOCK_SIZE", block),
                    ("STAGES", 3),
                    ("THREAD_K", 64),
                    ("THREAD_N", n),
                    ("THREADS", 128),
                    ("GROUP_BLOCKS", 2),
                ],
            ));
        }
    }
    append_manifest_entries(dir, &entries);
}

fn append_bm20_optional_attn(dirs: &Inkling2KernelDirs) {
    let dir = &dirs.inkling_attn_cuda;
    let manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("manifest.json")).unwrap()).unwrap();
    let entries: Vec<_> = manifest["kernels"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|spec| {
            let name = spec["name"].as_str()?;
            if !name.contains("_bm5_") {
                return None;
            }
            let name = name.replace("_bm5_", "_bm20_");
            let mut spec = spec.clone();
            spec["name"] = name.clone().into();
            spec["entry_symbol"] = name.into();
            spec["constexprs"]["BM_Q"] = 20.into();
            Some(spec.to_string())
        })
        .collect();
    assert_eq!(entries.len(), 2);
    append_manifest_entries(dir, &entries);
}

fn append_wave3_moe(dirs: &Inkling2KernelDirs) {
    append_wave2_moe(dirs);
    super::super::marlin_fast::write_mock_swiglu_pack(dirs.marlin_moe_fast.as_ref().unwrap());
    let dir = &dirs.inkling_moe_cuda;
    let manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("manifest.json")).unwrap()).unwrap();
    let mut entries: Vec<_> = [
        "marlin_mxfp8_m8_k64_n128_t128",
        "marlin_mxfp8_m8_k64_n256_t128_s3",
        "marlin_mxfp8_m16_k64_n256_t128_s3",
        "marlin_mxfp8_m16_k64_n128_t128_s3",
    ]
    .into_iter()
    .map(|name| {
        let mut spec = manifest["kernels"]
            .as_array()
            .unwrap()
            .iter()
            .find(|spec| spec["name"] == name)
            .unwrap()
            .clone();
        let fused = format!("{name}_swiglu");
        spec["name"] = fused.clone().into();
        spec["entry_symbol"] = fused.into();
        spec["constexprs"]["FUSE_SWIGLU"] = 1.into();
        spec.to_string()
    })
    .collect();
    let cubin = "inkling_moe.cubin";
    let digest = sha256(&std::fs::read(dir.join(cubin)).unwrap()).hex();
    for (name, block) in [(FUSED_ROUTER_M8, 8), (FUSED_ROUTER_M16, 16)] {
        entries.push(kernel_json(
            name,
            cubin,
            &digest,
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
            ],
            8,
            1,
            0,
            "(1, 1, 1)",
            &[
                ("EXPERTS", 128),
                ("TOPK", 8),
                ("MAX_TOKENS", 16),
                ("MOE_BLOCK_SIZE", block),
            ],
        ));
    }
    append_manifest_entries(dir, &entries);
}

fn append_wave3_attn(dirs: &Inkling2KernelDirs) {
    append_bm5_optional_attn(dirs);
    append_bm20_optional_attn(dirs);
    let dir = &dirs.inkling_attn_cuda;
    let manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("manifest.json")).unwrap()).unwrap();
    let entries: Vec<_> = [
        ("inkling_global_attn_split_cuda", SWA_SPLIT, 12),
        ("inkling_global_prefill_bm5_cuda", SWA_BM5_SPLIT, 14),
    ]
    .into_iter()
    .map(|(source, name, window_arg)| {
        let mut spec = manifest["kernels"]
            .as_array()
            .unwrap()
            .iter()
            .find(|spec| spec["name"] == source)
            .unwrap()
            .clone();
        spec["name"] = name.into();
        spec["entry_symbol"] = name.into();
        spec["constexprs"]["SWA_RING_USES_SLOT_STRIDE"] = 1.into();
        spec["arguments"].as_array_mut().unwrap().insert(
            window_arg,
            serde_json::json!({"name": "sliding_window_size", "type": "i32"}),
        );
        spec.to_string()
    })
    .collect();
    append_manifest_entries(dir, &entries);
}

#[test]
fn attention_packs_load_optional_bm20_and_bm80_variants() {
    let ctx = mock_context();
    let dir = TempDir::new("ik22-attn");
    let dirs = write_mock_kernel_packs_with_dspark(&dir.0);
    append_wave3_attn(&dirs);
    let path = dirs.inkling_attn_cuda.join("manifest.json");
    let mut manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    let specs = manifest["kernels"].as_array_mut().unwrap();
    let clone_spec = |specs: &[serde_json::Value], source: &str, name: &str| {
        let mut spec = specs
            .iter()
            .find(|spec| spec["name"] == source)
            .unwrap()
            .clone();
        spec["name"] = name.into();
        spec["entry_symbol"] = name.into();
        spec
    };
    let mut rel_logits = clone_spec(specs, "inkling_qkv_prep_cuda", "inkling_rel_logits_cuda");
    rel_logits["arguments"] = serde_json::json!([
        {"name": "r_ptr", "type": "*bf16"},
        {"name": "rel_proj_ptr", "type": "*bf16"},
        {"name": "rel_logits_ptr", "type": "*bf16"},
        {"name": "rel_extent", "type": "i32"},
    ]);
    specs.push(rel_logits);
    assert_eq!(specs.len(), 13);
    let mut bm20 = clone_spec(specs, SWA_BM5_SPLIT, SWA_BM20_SPLIT);
    bm20["constexprs"]["BM_Q"] = 20.into();
    let weighted = clone_spec(
        specs,
        "inkling_global_prefill_bm20_cuda",
        GLOBAL_BM20_WEIGHTED,
    );
    let mut bm80 = clone_spec(specs, "inkling_global_prefill_bm20_cuda", GLOBAL_BM80);
    bm80["constexprs"]["BM_Q"] = 80.into();
    bm80["num_warps"] = 8.into();
    bm80["shared_memory_bytes"] = 92_800.into();
    std::fs::write(&path, manifest.to_string()).unwrap();

    let opt_in_calls = || {
        mock::calls()
            .into_iter()
            .filter(|op| *op == Operation::FunctionSetAttribute)
            .count()
    };
    mock::clear_calls();
    let legacy = Inkling2Kernels::load(&ctx, &dirs, &Default::default()).unwrap();
    assert!(legacy.has_prefill_bm20_attn() && legacy.has_swa_splitk_attn());
    assert!(!legacy.has_function(SWA_BM20_SPLIT) && !legacy.has_function(GLOBAL_BM80));
    assert!(!legacy.has_function(GLOBAL_BM20_WEIGHTED));
    let legacy_opt_ins = opt_in_calls();
    drop(legacy);

    manifest["kernels"]
        .as_array_mut()
        .unwrap()
        .extend([bm20, bm80, weighted]);
    std::fs::write(&path, manifest.to_string()).unwrap();
    mock::clear_calls();
    let wave5 = Inkling2Kernels::load(&ctx, &dirs, &Default::default()).unwrap();
    assert!(wave5.supports_swa_slot_stride(SWA_BM20_SPLIT));
    assert!(wave5.has_function(GLOBAL_BM80));
    assert!(wave5.has_function(GLOBAL_BM20_WEIGHTED));
    let config = wave5.config(
        GLOBAL_BM80,
        [4, 16, 8],
        wave5.shared_memory_bytes(GLOBAL_BM80),
    );
    assert_eq!(config.block, [256, 1, 1]);
    assert_eq!(config.shared_memory_bytes, 92_800);
    assert_eq!(wave5.shared_memory_bytes(SWA_BM20_SPLIT), 0);
    assert_eq!(opt_in_calls(), legacy_opt_ins + 1);

    for (name, warps, shared) in [
        (SWA_BM20_SPLIT, 8, 0),
        (SWA_BM20_SPLIT, 4, 1),
        (GLOBAL_BM20_WEIGHTED, 8, 0),
        (GLOBAL_BM80, 4, 92_800),
        (GLOBAL_BM80, 8, 92_799),
        (GLOBAL_BM80, 8, 99 * 1024 + 1),
    ] {
        let mut malformed = manifest.clone();
        let spec = malformed["kernels"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|spec| spec["name"] == name)
            .unwrap();
        spec["num_warps"] = warps.into();
        spec["shared_memory_bytes"] = shared.into();
        std::fs::write(&path, malformed.to_string()).unwrap();
        assert!(matches!(
            Inkling2Kernels::load(&ctx, &dirs, &Default::default()),
            Err(ExecutorError::Manifest(msg)) if msg.contains(name)
        ));
    }
}

#[test]
fn vram_footprint_accounting_is_exact_and_validates_memory_limit() {
    let fp = Inkling2VramFootprint::estimate(16, 8192, 80, 74, true).unwrap();
    assert_eq!(fp.swa_kv_bytes, 40 * 2 * 16 * SLIDING_WINDOW * KV_DIM * 2);
    assert_eq!(fp.global_kv_bytes, 8 * 2 * 16 * 8192 * KV_DIM * 2);
    assert_eq!(
        fp.sconv_state_bytes,
        48 * 16 * 3 * (2 * KV_DIM + 2 * HIDDEN_SIZE) * 4
    );
    assert_eq!(
        fp.sconv_window_bytes,
        48 * 16 * 11 * (2 * KV_DIM + 2 * HIDDEN_SIZE) * 4
    );
    assert_eq!(
        fp.total_bytes,
        fp.weights_bytes
            + fp.swa_kv_bytes
            + fp.global_kv_bytes
            + fp.sconv_state_bytes
            + fp.sconv_window_bytes
            + fp.scratch_bytes
    );
    // Turning off DSpark taps saves exactly `max_step_tokens * 4 * HIDDEN_SIZE * 2` bytes.
    let fp_no_taps = Inkling2VramFootprint::estimate(16, 8192, 80, 74, false).unwrap();
    assert_eq!(
        fp.scratch_bytes - fp_no_taps.scratch_bytes,
        80 * 4 * HIDDEN_SIZE * 2
    );

    // 1M context x 16 slots exceeds 64 GiB mock GPU VRAM and is rejected cleanly before alloc.
    let ctx = mock_context();
    let dir = TempDir::new("oom");
    let kdirs = write_mock_kernel_packs(&dir.0, false);
    let pkg_bytes = build_synthetic_inkling2_package(&dir.0);
    let pkg = ExecutionPackage::parse(&pkg_bytes)
        .unwrap()
        .validate()
        .unwrap();
    let mut opts = mock_options(&dir.0);
    opts.max_slots = 16;
    opts.max_context = MAX_CONTEXT_LIMIT;
    let err = Inkling2Executor::load(&ctx, &pkg, &kdirs, opts)
        .err()
        .unwrap();
    assert!(matches!(err, ExecutorError::DeviceMemory { .. }), "{err}");
}

#[test]
fn forward_48_visits_exact_launch_counts_cache_isolation_and_dspark_taps() {
    let ctx = mock_context();
    let dir = TempDir::new("forward");
    let kdirs = write_mock_kernel_packs(&dir.0, false);
    let pkg_bytes = build_synthetic_inkling2_package(&dir.0);
    let pkg = ExecutionPackage::parse(&pkg_bytes)
        .unwrap()
        .validate()
        .unwrap();

    // Verify startup preprocessing launches: 20 NVFP4 layers x 2 + 4 MXFP8 layers x 2.
    let mut exec = Inkling2Executor::load(&ctx, &pkg, &kdirs, mock_options(&dir.0)).unwrap();
    let init_launches = mock::launches();
    let count_init = |name: &str| init_launches.iter().filter(|l| l.name == name).count();
    assert_eq!(count_init("marlin_repack_nvfp4"), 40);
    assert_eq!(count_init("marlin_nvfp4_scale_reduce"), 40);
    assert_eq!(count_init("marlin_nvfp4_process_scales"), 40);
    assert_eq!(count_init("marlin_nvfp4_process_global_scales"), 40);
    assert_eq!(count_init("marlin_repack_mxfp8"), 8);
    assert_eq!(count_init("marlin_mxfp8_process_scales"), 8);

    // Small-M decode (`M = 1`): uses `message_gate_fused_cuda` on passes 1-2 (24 visits x 4 = 96).
    let req = exec.admit().unwrap();
    mock::clear_launches();
    mock::clear_device_copies();
    let out = exec
        .step(&[Inkling2StepRequest {
            request: req,
            token_ids: vec![42],
        }])
        .unwrap();
    assert_eq!(out.tokens, 1);
    assert_eq!(out.topk_logits.len(), TOPK_CANDIDATES);
    assert_eq!(out.topk_ids.len(), TOPK_CANDIDATES);
    assert_eq!(out.argmax.len(), 1);
    assert!(out.dspark_taps_captured);
    assert!(exec.dspark_taps_device().is_some());
    assert_eq!(exec.committed_position(req).unwrap(), 0);

    let launches = mock::launches();
    let count = |name: &str| launches.iter().filter(|l| l.name == name).count();
    assert_eq!(count("inkling_qkv_prep_cuda"), 48);
    assert_eq!(count("inkling_swa_attn_cuda"), 40);
    assert_eq!(count("inkling_global_attn_split_cuda"), 8);
    assert_eq!(count("inkling_global_attn_merge_cuda"), 8);
    assert_eq!(count("dynamic_sconv4_cuda"), 16); // 8 global visits x (K, V)
    assert_eq!(count("static_sconv4_cuda"), 176); // 40 SWA x (K, V) + 48 x (attn, mlp)
    assert_eq!(count("attn_residual_cuda"), 120); // 24 msg + 39 SWA + 8 Global + 48 MLP + 1 final
    assert_eq!(count("message_gate_fused_cuda"), 0);
    assert_eq!(count("dual_rmsnorm_concat_bf16_cuda"), 96); // 24 core pass 1-2 visits x 4 branches
    // 96 split MessageGate apply launches + 40 non-block-boundary visits (`x + attn_sconv`).
    assert_eq!(count("message_gate_apply_cuda"), 96 + 40);
    assert_eq!(count("router_sigmoid_top8_bf16_cuda"), 48);
    assert_eq!(count("marlin_moe_align8_e128_k8"), 48);
    assert_eq!(count("softcapped_swiglu_interleaved_cuda"), 48);
    assert_eq!(count("moe_reduce_top8_bf16_cuda"), 48);
    // Verify Inkling-2 MoE FP32-weighted reduction parity:
    // - every Marlin Stage 1 (w13) & Stage 2 (w2) GEMM passes `mul_topk_weights == 0` (arg 14)
    //   so NVFP4 keeps full FP32 global_scale rescaling before BF16 conversion;
    // - every `moe_reduce_top8_bf16_cuda` launch passes `apply_weights == 1` (arg 5).
    for launch in launches.iter().filter(|l| {
        l.name.starts_with("marlin_nvfp4_m8_") || l.name.starts_with("marlin_mxfp8_m8_")
    }) {
        assert_eq!(
            launch.arguments.get(14).copied(),
            Some(0),
            "Marlin MoE {} must keep mul_topk_weights=0, got {:?}",
            launch.name,
            launch.arguments.get(14)
        );
    }
    for launch in launches
        .iter()
        .filter(|l| l.name == "moe_reduce_top8_bf16_cuda")
    {
        assert_eq!(
            launch.arguments.get(5).copied(),
            Some(1),
            "moe_reduce_top8_bf16_cuda must pass apply_weights=1, got {:?}",
            launch.arguments.get(5)
        );
    }
    let nvfp4_gemms = launches
        .iter()
        .filter(|l| l.name.starts_with("marlin_nvfp4_"))
        .count();
    let mxfp8_gemms = launches
        .iter()
        .filter(|l| l.name.starts_with("marlin_mxfp8_"))
        .count();
    assert_eq!(nvfp4_gemms, 88); // 44 NVFP4 visits x (w13, w2)
    assert_eq!(mxfp8_gemms, 8); // 4 MXFP8 visits x (w13, w2)
    assert_eq!(count("lm_topk_softcap_f32_split_cuda"), 1);
    assert_eq!(count("lm_topk_softcap_f32_merge_cuda"), 1);

    // Verify 48-visit cache isolation: every visit uses distinct K/V cache pointers and
    // distinct `sconv4` state pointers (40 distinct SWA K + 8 distinct Global K = 48 unique!).
    let swa_k_ptrs: HashSet<u64> = exec.pools.swa_kv.iter().map(|kv| kv.k.address()).collect();
    let global_k_ptrs: HashSet<u64> = exec
        .pools
        .global_kv
        .iter()
        .map(|kv| kv.k.address())
        .collect();
    assert_eq!(swa_k_ptrs.len(), NUM_SWA_VISITS);
    assert_eq!(global_k_ptrs.len(), NUM_GLOBAL_VISITS);
    assert!(swa_k_ptrs.is_disjoint(&global_k_ptrs));
    let sconv_k_ptrs: HashSet<u64> = exec
        .pools
        .sconv
        .iter()
        .map(|s| s.k_state.address())
        .collect();
    assert_eq!(sconv_k_ptrs.len(), NUM_VISITS);

    // Verify DSpark tap captures: 4 strided D2D copies into `dspark_taps_bf16` at tap slots 0..4!
    let taps_buf = exec.dspark_taps_device().unwrap();
    let taps_addr = taps_buf.address();
    let x_bf16_addr = exec.scratch.x_bf16.address();
    let final_normed_addr = exec.scratch.final_normed_bf16.address();
    let copies = mock::device_copies();
    let expected_tap_dests = [
        taps_addr,
        taps_addr + (HIDDEN_SIZE * 2) as u64,
        taps_addr + (2 * HIDDEN_SIZE * 2) as u64,
        taps_addr + (3 * HIDDEN_SIZE * 2) as u64,
    ];
    let tap_copies: Vec<_> = copies
        .iter()
        .filter(|c| expected_tap_dests.contains(&c.destination))
        .copied()
        .collect();
    assert_eq!(tap_copies.len(), 4);
    for (slot_idx, copy) in tap_copies.iter().enumerate() {
        assert_eq!(copy.destination, expected_tap_dests[slot_idx]);
        assert_eq!(copy.bytes, HIDDEN_SIZE * 2);
        let expected_src = if slot_idx < 3 {
            x_bf16_addr
        } else {
            final_normed_addr
        };
        assert_eq!(copy.source, expected_src);
    }

    // Verify `pre_loop` snapshot (visit 6) and reset (visits 18, 30) D2D copies.
    let pre_loop_addr = exec.scratch.pre_loop_x_f32.address();
    let prev_blocks_addr = exec.scratch.prev_blocks_f32.address();
    let prev_partial_addr = exec.scratch.prev_partial_f32.address();
    let x_f32_addr = exec.scratch.x_f32.address();
    assert_eq!(
        copies
            .iter()
            .filter(|c| c.source == x_f32_addr && c.destination == pre_loop_addr)
            .count(),
        1
    );
    assert_eq!(
        copies
            .iter()
            .filter(|c| c.source == pre_loop_addr && c.destination == x_f32_addr)
            .count(),
        2
    );
    assert_eq!(
        copies
            .iter()
            .filter(|c| c.destination == prev_blocks_addr)
            .count(),
        2
    );
    assert_eq!(
        copies
            .iter()
            .filter(|c| c.destination == prev_partial_addr)
            .count(),
        2
    );

    // Large-M prefill (`M = 16 > 8`): switches MessageGate from fused to cuBLASLt split path.
    mock::clear_launches();
    let out_large = exec
        .step(&[Inkling2StepRequest {
            request: req,
            token_ids: vec![7; 16],
        }])
        .unwrap();
    assert_eq!(out_large.tokens, 16);
    assert_eq!(exec.committed_position(req).unwrap(), 16);
    let large_launches = mock::launches();
    let count_large = |name: &str| large_launches.iter().filter(|l| l.name == name).count();
    assert_eq!(count_large("message_gate_fused_cuda"), 0);
    assert_eq!(count_large("dual_rmsnorm_concat_bf16_cuda"), 96);
    assert_eq!(count_large("message_gate_apply_cuda"), 96 + 40);
}

#[test]
fn fork_copies_all_committed_state_and_rejects_pending_verify() {
    let ctx = mock_context();
    let dir = TempDir::new("fork");
    let kdirs = write_mock_kernel_packs(&dir.0, false);
    let pkg_bytes = build_synthetic_inkling2_package(&dir.0);
    let pkg = ExecutionPackage::parse(&pkg_bytes)
        .unwrap()
        .validate()
        .unwrap();
    let mut exec = Inkling2Executor::load(&ctx, &pkg, &kdirs, mock_options(&dir.0)).unwrap();

    let src = exec.admit().unwrap();
    exec.step(&[Inkling2StepRequest {
        request: src,
        token_ids: vec![10, 11, 12],
    }])
    .unwrap();
    assert_eq!(exec.committed_position(src).unwrap(), 2);

    mock::clear_device_copies();
    let forked = exec.fork(src).unwrap();
    assert_ne!(src.slot_index(), forked.slot_index());
    assert_eq!(exec.committed_position(forked).unwrap(), 2);
    // 40 SWA (K+V) + 8 Global (K+V) + 48 x 4 sconv states = 80 + 16 + 192 = 288 D2D copies!
    assert_eq!(mock::device_copies().len(), 40 * 2 + 8 * 2 + 48 * 4);

    // Start a speculative verify on `src`; forking or stepping `src` before commit must fail.
    exec.step_verify(&[Inkling2StepRequest {
        request: src,
        token_ids: vec![13, 14, 15, 16],
    }])
    .unwrap();
    assert!(matches!(exec.fork(src), Err(ExecutorError::StepPending)));
    assert!(matches!(
        exec.step(&[Inkling2StepRequest {
            request: src,
            token_ids: vec![17],
        }]),
        Err(ExecutorError::StepPending)
    ));
}

#[test]
fn speculative_commit_rewinds_position_and_launches_all_192_sconv_commits() {
    let ctx = mock_context();
    let dir = TempDir::new("commit");
    let kdirs = write_mock_kernel_packs(&dir.0, false);
    let pkg_bytes = build_synthetic_inkling2_package(&dir.0);
    let pkg = ExecutionPackage::parse(&pkg_bytes)
        .unwrap()
        .validate()
        .unwrap();
    let mut exec = Inkling2Executor::load(&ctx, &pkg, &kdirs, mock_options(&dir.0)).unwrap();

    let req = exec.admit().unwrap();
    exec.step(&[Inkling2StepRequest {
        request: req,
        token_ids: vec![1, 2],
    }])
    .unwrap();
    assert_eq!(exec.committed_position(req).unwrap(), 1);

    // Test every acceptance value 0..=7 on 8-token verify blocks.
    for accepted in 0..=MAX_SPEC_TOKENS {
        let before = exec.committed_position(req).unwrap();
        exec.step_verify(&[Inkling2StepRequest {
            request: req,
            token_ids: vec![5; MAX_VERIFY_LEN],
        }])
        .unwrap();
        // Committed position does not advance until `commit`.
        assert_eq!(exec.committed_position(req).unwrap(), before);
        // Out-of-range acceptance (> 7) is rejected cleanly.
        assert!(matches!(
            exec.commit(&[(req, MAX_SPEC_TOKENS + 1)]),
            Err(ExecutorError::InvalidAcceptance { maximum: 7 })
        ));

        mock::clear_launches();
        exec.commit(&[(req, accepted)]).unwrap();
        assert_eq!(
            exec.committed_position(req).unwrap(),
            before + (accepted as i64) + 1
        );
        let commit_launches = mock::launches()
            .iter()
            .filter(|l| l.name == "sconv4_commit_cuda")
            .count();
        assert_eq!(commit_launches, NUM_VISITS * 4);
    }

    // Committing when no verify is pending fails with NoStep.
    assert!(matches!(
        exec.commit(&[(req, 0)]),
        Err(ExecutorError::NoStep)
    ));
}

#[test]
fn cuda_graph_capture_and_replay_buckets_t1_t4_t8() {
    let ctx = mock_context();
    let dir = TempDir::new("graphs");
    let kdirs = write_mock_kernel_packs(&dir.0, true);
    let pkg_bytes = build_synthetic_inkling2_package(&dir.0);
    let pkg = ExecutionPackage::parse(&pkg_bytes)
        .unwrap()
        .validate()
        .unwrap();
    let mut opts = mock_options(&dir.0);
    opts.cuda_graph = true;
    opts.max_slots = 8;
    let mut exec = Inkling2Executor::load(&ctx, &pkg, &kdirs, opts).unwrap();

    let mut slots = Vec::new();
    for _ in 0..8 {
        slots.push(exec.admit().unwrap());
    }

    // T = 1: first call captures + launches graph #1; second call replays without recapturing.
    mock::clear_graph_launches();
    mock::clear_calls();
    exec.step(&[Inkling2StepRequest {
        request: slots[0],
        token_ids: vec![1],
    }])
    .unwrap();
    assert_eq!(exec.graph_bucket_count(), 1);
    assert_eq!(mock::graph_launch_count(), 1);
    assert!(mock::calls().contains(&Operation::StreamBeginCapture));

    mock::clear_calls();
    exec.step(&[Inkling2StepRequest {
        request: slots[0],
        token_ids: vec![2],
    }])
    .unwrap();
    assert_eq!(exec.graph_bucket_count(), 1);
    assert_eq!(mock::graph_launch_count(), 2);
    assert!(!mock::calls().contains(&Operation::StreamBeginCapture));

    // T = 4 (4 decode requests x 1 token): captures bucket #2 and replays.
    let batch4: Vec<_> = slots[0..4]
        .iter()
        .map(|&r| Inkling2StepRequest {
            request: r,
            token_ids: vec![3],
        })
        .collect();
    exec.step(&batch4).unwrap();
    assert_eq!(exec.graph_bucket_count(), 2);
    mock::clear_calls();
    exec.step(&batch4).unwrap();
    assert_eq!(exec.graph_bucket_count(), 2);
    assert!(!mock::calls().contains(&Operation::StreamBeginCapture));

    // T = 8 (1 speculative verify request x 8 tokens): captures bucket #3 and replays after commit.
    exec.step_verify(&[Inkling2StepRequest {
        request: slots[4],
        token_ids: vec![9; 8],
    }])
    .unwrap();
    assert_eq!(exec.graph_bucket_count(), 3);
    exec.commit(&[(slots[4], 3)]).unwrap();
    mock::clear_calls();
    exec.step_verify(&[Inkling2StepRequest {
        request: slots[4],
        token_ids: vec![9; 8],
    }])
    .unwrap();
    assert_eq!(exec.graph_bucket_count(), 3);
    assert!(!mock::calls().contains(&Operation::StreamBeginCapture));
    exec.commit(&[(slots[4], 0)]).unwrap();
}

#[test]
fn prefill_chunk_up_to_256_works_and_rejects_above_limit_or_context() {
    let ctx = mock_context();
    let dir = TempDir::new("prefill256");
    let kdirs = write_mock_kernel_packs(&dir.0, false);
    let pkg_bytes = build_synthetic_inkling2_package(&dir.0);
    let pkg = ExecutionPackage::parse(&pkg_bytes)
        .unwrap()
        .validate()
        .unwrap();
    let mut opts = mock_options(&dir.0);
    opts.max_step_tokens = 256;
    opts.max_context = 300;
    let mut exec = Inkling2Executor::load(&ctx, &pkg, &kdirs, opts).unwrap();

    let req = exec.admit().unwrap();
    let out = exec
        .step(&[Inkling2StepRequest {
            request: req,
            token_ids: vec![4; 256],
        }])
        .unwrap();
    assert_eq!(out.tokens, 256);
    assert_eq!(exec.committed_position(req).unwrap(), 255);

    // > 256 tokens in one step is rejected.
    assert!(matches!(
        exec.step(&[Inkling2StepRequest {
            request: req,
            token_ids: vec![4; 257],
        }]),
        Err(ExecutorError::InvalidBatch(_))
    ));
    // Exceeding max_context (256 + 45 = 301 > 300) is rejected.
    assert!(matches!(
        exec.step(&[Inkling2StepRequest {
            request: req,
            token_ids: vec![4; 45],
        }]),
        Err(ExecutorError::InvalidBatch(_))
    ));
    // The stale 256-token aligner is rejected before allocating model buffers.
    let mut bad_opts = mock_options(&dir.0);
    bad_opts.max_step_tokens = 257;
    mock::clear_calls();
    assert!(matches!(
        Inkling2Executor::load(&ctx, &pkg, &kdirs, bad_opts.clone()),
        Err(ExecutorError::Manifest(msg))
            if msg.contains("marlin_moe_align8_e128_k8 MAX_TOKENS=256")
    ));
    assert!(!mock::calls().contains(&Operation::MemoryAllocate));
    bad_opts.max_step_tokens = 1025;
    assert!(matches!(
        Inkling2Executor::load(&ctx, &pkg, &kdirs, bad_opts),
        Err(ExecutorError::InvalidPackage(msg)) if msg.contains("1..=1024")
    ));
}

#[test]
fn manifest_tampering_sha256_missing_kernel_and_wrong_abi_are_rejected() {
    let ctx = mock_context();
    let base_dir = TempDir::new("tamper-base");
    let pkg_bytes = build_synthetic_inkling2_package(&base_dir.0);
    let pkg = ExecutionPackage::parse(&pkg_bytes)
        .unwrap()
        .validate()
        .unwrap();

    // 1. Corrupt cubin SHA-256 rejected BEFORE `cuModuleLoadData`.
    let bad_sha = TempDir::new("tamper-sha");
    let kdirs = write_mock_kernel_packs(&bad_sha.0, false);
    std::fs::write(
        kdirs.inkling_ops_cuda.join("inkling_ops.cubin"),
        b"tampered",
    )
    .unwrap();
    mock::clear_calls();
    let err = Inkling2Executor::load(&ctx, &pkg, &kdirs, mock_options(&base_dir.0))
        .err()
        .unwrap();
    assert!(matches!(err, ExecutorError::KernelHashMismatch(_)), "{err}");

    // 2. Missing required kernel rejected.
    let missing_k = TempDir::new("tamper-missing");
    let kdirs = write_mock_kernel_packs(&missing_k.0, false);
    let manifest_path = kdirs.inkling_attn_cuda.join("manifest.json");
    let text = std::fs::read_to_string(&manifest_path).unwrap();
    std::fs::write(
        &manifest_path,
        text.replace("inkling_swa_attn_cuda", "unknown_missing_kernel"),
    )
    .unwrap();
    let err = Inkling2Executor::load(&ctx, &pkg, &kdirs, mock_options(&base_dir.0))
        .err()
        .unwrap();
    assert!(matches!(err, ExecutorError::Manifest(_)), "{err}");

    // 3. Wrong kernel argument ABI type rejected.
    let bad_abi = TempDir::new("tamper-abi");
    let kdirs = write_mock_kernel_packs(&bad_abi.0, false);
    let manifest_path = kdirs.inkling_moe_cuda.join("manifest.json");
    let text = std::fs::read_to_string(&manifest_path).unwrap();
    std::fs::write(
        &manifest_path,
        text.replacen(
            "\"name\": \"route_scale\", \"type\": \"fp32\"",
            "\"name\": \"route_scale\", \"type\": \"i32\"",
            1,
        ),
    )
    .unwrap();
    let err = Inkling2Executor::load(&ctx, &pkg, &kdirs, mock_options(&base_dir.0))
        .err()
        .unwrap();
    assert!(
        matches!(err, ExecutorError::KernelArgumentMismatch(ref name) if name == "router_sigmoid_top8_bf16_cuda"),
        "{err}"
    );
}

#[test]
fn swa_ring_wrap_speculative_backup_and_restore_past_1024() {
    check_swa_ring_rollback(false);
}

#[test]
fn default_bm1_swa_uses_wide_ring_for_multitoken_steps() {
    let ctx = mock_context();
    let dir = TempDir::new("swa-bm1-stride");
    let dirs = write_mock_kernel_packs(&dir.0, false);
    let bytes = build_synthetic_inkling2_package(&dir.0);
    let pkg = ExecutionPackage::parse(&bytes).unwrap().validate().unwrap();
    let opts = mock_options(&dir.0);
    let stride = SLIDING_WINDOW + opts.max_step_tokens;
    let max_slots = opts.max_slots;
    let mut exec = Inkling2Executor::load(&ctx, &pkg, &dirs, opts).unwrap();
    assert_eq!(exec.swa_ring_stride, stride);
    assert_eq!(exec.pools.swa_kv[0].k.len(), max_slots * stride * KV_DIM);
    assert_eq!(
        exec.vram_footprint().swa_kv_bytes,
        NUM_SWA_VISITS * 2 * max_slots * stride * KV_DIM * size_of::<u16>()
    );
    let req = exec.admit().unwrap();
    exec.slots[req.slot_index()].committed_pos = SLIDING_WINDOW as i64 - 2;
    mock::clear_launches();
    assert_eq!(
        exec.step(&[Inkling2StepRequest {
            request: req,
            token_ids: vec![1, 2],
        }])
        .unwrap()
        .tokens,
        2
    );
    let launches = mock::launches();
    for (name, stride_arg) in [("inkling_qkv_prep_cuda", 12), ("inkling_swa_attn_cuda", 10)] {
        let swa: Vec<_> = launches
            .iter()
            .filter(|l| l.name == name && (stride_arg != 12 || l.arguments[14] == 1))
            .collect();
        assert_eq!(swa.len(), NUM_SWA_VISITS, "{name}");
        assert!(
            swa.iter().all(|l| l.grid[0] == 2
                && l.arguments[stride_arg..stride_arg + 2]
                    == [stride as u64, SLIDING_WINDOW as u64]),
            "{name}"
        );
    }
}

#[test]
fn direct_load_rejects_unreachable_grouped_attention() {
    let ctx = mock_context();
    let dir = TempDir::new("inactive-grouped-attn");
    let dirs = write_mock_kernel_packs(&dir.0, false);
    append_bm5_optional_attn(&dirs);
    append_bm20_optional_attn(&dirs);
    for (
        prefill_bm5_attn,
        prefill_bm20_attn,
        verify_bm5_attn,
        max_step_tokens,
        max_spec,
        message,
    ) in [
        (true, false, false, 1, 7, "max_step_tokens"),
        (false, true, false, 1, 7, "max_step_tokens"),
        (false, false, true, 80, 0, "max_speculative_tokens"),
    ] {
        let bytes = build_synthetic_inkling2_package_with_spec(&dir.0, max_spec);
        let pkg = ExecutionPackage::parse(&bytes).unwrap().validate().unwrap();
        let opts = Inkling2ExecutorOptions {
            prefill_bm5_attn,
            prefill_bm20_attn,
            verify_bm5_attn,
            max_step_tokens,
            ..mock_options(&dir.0)
        };
        assert!(
            matches!(Inkling2Executor::load(&ctx, &pkg, &dirs, opts),
            Err(ExecutorError::Manifest(msg)) if msg.contains(message)),
            "expected {message} error"
        );
    }
}

#[test]
fn grouped_swa_forks_and_rolls_back_at_the_physical_wrap_boundary() {
    check_swa_ring_rollback(true);
}

#[test]
fn legacy_swa_splits_prefill_and_reassembles_logits_and_taps() {
    let ctx = mock_context();
    let dir = TempDir::new("legacy-swa-wrap");
    let dirs = write_mock_kernel_packs(&dir.0, false);
    let path = dirs.inkling_attn_cuda.join("manifest.json");
    let mut manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    for spec in manifest["kernels"].as_array_mut().unwrap() {
        spec["constexprs"]
            .as_object_mut()
            .unwrap()
            .remove("SWA_RING_USES_SLOT_STRIDE");
    }
    std::fs::write(path, manifest.to_string()).unwrap();
    let bytes = build_synthetic_inkling2_package(&dir.0);
    let pkg = ExecutionPackage::parse(&bytes).unwrap().validate().unwrap();
    let tap_row_bytes = (4 * HIDDEN_SIZE * size_of::<u16>()) as u64;

    for (last_only, long_first, keep_token_rows) in [
        (false, false, false),
        (false, true, false),
        (true, false, false),
        (true, true, false),
        (true, true, true),
    ] {
        let opts = Inkling2ExecutorOptions {
            prefill_last_row_logits: last_only,
            max_context: SLIDING_WINDOW + 2,
            max_step_tokens: 6,
            ..mock_options(&dir.0)
        };
        let mut exec = Inkling2Executor::load(&ctx, &pkg, &dirs, opts).unwrap();
        assert_eq!(exec.swa_ring_stride, SLIDING_WINDOW);
        let short = exec.admit().unwrap();
        let long = exec.admit().unwrap();
        let long_committed = SLIDING_WINDOW as i64 - 3;
        exec.slots[long.slot_index()].committed_pos = long_committed;
        let mut batch = [
            Inkling2StepRequest {
                request: short,
                token_ids: vec![11],
            },
            Inkling2StepRequest {
                request: long,
                token_ids: vec![21, 22, 23, 24],
            },
        ];
        if long_first {
            batch.swap(0, 1);
        }
        let long_idx = usize::from(!long_first);

        mock::clear_launches();
        assert!(
            matches!(exec.step_verify(&batch), Err(ExecutorError::Manifest(msg))
            if msg.contains("legacy 1024-row SWA ring cannot run multi-token step_verify past position 1024"))
        );
        let mut invalid = batch.clone();
        invalid[long_idx].token_ids.push(25);
        assert!(
            matches!(exec.step(&invalid), Err(ExecutorError::InvalidBatch(msg))
            if msg.contains("max_context"))
        );
        assert!(
            matches!(exec.step_verify(&invalid), Err(ExecutorError::InvalidBatch(msg))
            if msg.contains("max_context"))
        );
        invalid[long_idx].token_ids.pop();
        invalid[long_idx].token_ids[3] = -1;
        assert!(
            matches!(exec.step(&invalid), Err(ExecutorError::InvalidBatch(msg))
            if msg.contains("negative token id"))
        );
        assert!(mock::launches().is_empty());
        assert_eq!(exec.committed_position(short).unwrap(), -1);
        assert_eq!(exec.committed_position(long).unwrap(), long_committed);
        assert!(exec.slots[long.slot_index()].pending_verify.is_none());

        let initial_ids: &[i32] = match (last_only, long_first) {
            (false, false) => &[11, 21, 22],
            (false, true) => &[21, 22, 11],
            (true, false) => &[11, 22],
            (true, true) => &[22, 11],
        };
        let downloaded: &[&[i32]] = if last_only && keep_token_rows {
            &[&[11], &[24]]
        } else {
            &[initial_ids, &[23], &[24]]
        };
        for &ids in downloaded {
            mock::queue_download_contents(
                exec.scratch.topk_out_logits.address(),
                ids.iter()
                    .flat_map(|&id| {
                        (0..TOPK_CANDIDATES)
                            .flat_map(move |rank| (id as f32 + rank as f32 / 128.0).to_le_bytes())
                    })
                    .collect(),
            );
            mock::queue_download_contents(
                exec.scratch.topk_out_ids.address(),
                ids.iter()
                    .flat_map(|&id| {
                        (0..TOPK_CANDIDATES)
                            .flat_map(move |rank| (id * 100 + rank as i32).to_le_bytes())
                    })
                    .collect(),
            );
            mock::queue_download_contents(
                exec.scratch.argmax_out.address(),
                ids.iter().flat_map(|id| id.to_le_bytes()).collect(),
            );
        }
        mock::clear_device_copies();
        let out = if keep_token_rows {
            exec.step_prefill(&batch)
        } else {
            exec.step(&batch)
        }
        .unwrap();
        let expected: &[i32] = match (last_only, long_first, keep_token_rows) {
            (false, false, _) => &[11, 21, 22, 23, 24],
            (false, true, _) => &[21, 22, 23, 24, 11],
            (true, false, _) => &[11, 24],
            (true, true, false) => &[24, 11],
            (true, true, true) => &[0, 0, 0, 24, 11],
        };
        assert_eq!(out.tokens, expected.len());
        assert_eq!(out.argmax, expected);
        for (row, &id) in expected.iter().enumerate() {
            for rank in 0..TOPK_CANDIDATES {
                let i = row * TOPK_CANDIDATES + rank;
                let expected_logit = if id == 0 {
                    0.0
                } else {
                    id as f32 + rank as f32 / 128.0
                };
                let expected_id = if id == 0 { 0 } else { id * 100 + rank as i32 };
                assert_eq!(out.topk_logits[i], expected_logit);
                assert_eq!(out.topk_ids[i], expected_id);
            }
        }
        assert_eq!(exec.committed_position(short).unwrap(), 0);
        assert_eq!(exec.committed_position(long).unwrap(), long_committed + 4);
        let launches = mock::launches();
        let qkv: Vec<_> = launches
            .iter()
            .filter(|l| l.name == "inkling_qkv_prep_cuda" && l.arguments[14] == 1)
            .collect();
        assert_eq!(qkv.len(), 3 * NUM_SWA_VISITS);
        assert_eq!(
            qkv.iter()
                .step_by(NUM_SWA_VISITS)
                .map(|l| l.grid[0])
                .collect::<Vec<_>>(),
            [3, 1, 1]
        );
        assert!(qkv.iter().all(|l| l.arguments[12] == SLIDING_WINDOW as u64));

        assert!(out.dspark_taps_captured);
        let taps = exec.dspark_taps_device().unwrap().address();
        let copies = mock::device_copies();
        let restored = copies.last().unwrap();
        assert_eq!(restored.destination, taps);
        assert_eq!(restored.bytes as u64, out.tokens as u64 * tap_row_bytes);
        let staged = restored.source;
        let moves: Vec<_> = copies
            .iter()
            .filter(|c| {
                c.source >= taps
                    && c.source < taps + 3 * tap_row_bytes
                    && c.destination >= staged
                    && c.destination < staged + restored.bytes as u64
            })
            .map(|c| {
                (
                    (c.source - taps) / tap_row_bytes,
                    (c.destination - staged) / tap_row_bytes,
                    c.bytes as u64 / tap_row_bytes,
                )
            })
            .collect();
        let expected_moves: &[(u64, u64, u64)] = match (last_only && !keep_token_rows, long_first) {
            (false, false) => &[(0, 0, 1), (1, 1, 2), (0, 3, 1), (0, 4, 1)],
            (false, true) => &[(0, 0, 2), (2, 4, 1), (0, 2, 1), (0, 3, 1)],
            (true, false) => &[(0, 0, 1), (0, 1, 1)],
            (true, true) => &[(2, 1, 1), (0, 0, 1)],
        };
        assert_eq!(moves, expected_moves);
    }
}

fn check_swa_ring_rollback(grouped: bool) {
    let ctx = mock_context();
    let dir = TempDir::new("swa-wrap");
    let kdirs = write_mock_kernel_packs(&dir.0, false);
    if grouped {
        append_bm5_optional_attn(&kdirs);
    }
    let pkg_bytes = build_synthetic_inkling2_package(&dir.0);
    let pkg = ExecutionPackage::parse(&pkg_bytes)
        .unwrap()
        .validate()
        .unwrap();
    let mut opts = mock_options(&dir.0);
    opts.max_slots = 2;
    opts.max_context = 2048;
    opts.max_step_tokens = 256;
    opts.verify_bm5_attn = grouped;
    let stride = SLIDING_WINDOW + opts.max_step_tokens;
    let mut exec = Inkling2Executor::load(&ctx, &pkg, &kdirs, opts).unwrap();

    let req = exec.admit().unwrap();
    let bytes_per_slot = stride * KV_DIM * size_of::<u16>();
    assert_eq!(
        exec.vram_footprint().swa_kv_bytes,
        NUM_SWA_VISITS * 2 * 2 * bytes_per_slot
    );
    let first_k = exec.pools.swa_kv[0].k.address();
    let check_fork = |exec: &mut Inkling2Executor<'_>, rows: usize| {
        mock::clear_device_copies();
        let forked = exec.fork(req).unwrap();
        assert_eq!(
            exec.committed_position(req).unwrap(),
            exec.committed_position(forked).unwrap()
        );
        let copy = mock::device_copies()
            .into_iter()
            .find(|copy| copy.source == first_k)
            .unwrap();
        assert_eq!(copy.destination, first_k + bytes_per_slot as u64);
        assert_eq!(copy.bytes, rows * KV_DIM * size_of::<u16>());
        exec.release(forked).unwrap();
    };
    // Advance to committed_pos = 1020 (next start_pos = 1021), which wraps mid-draft across 1024.
    for _ in 0..3 {
        exec.step(&[Inkling2StepRequest {
            request: req,
            token_ids: vec![1; 256],
        }])
        .unwrap();
    }
    exec.step(&[Inkling2StepRequest {
        request: req,
        token_ids: vec![1; 253],
    }])
    .unwrap();
    assert_eq!(exec.committed_position(req).unwrap(), 1020);

    let bak_ranges: Vec<(u64, u64)> = exec
        .pools
        .swa_rollback_kv
        .iter()
        .flat_map(|kv| {
            [
                (kv.k.address(), kv.k.address() + kv.k.byte_len() as u64),
                (kv.v.address(), kv.v.address() + kv.v.byte_len() as u64),
            ]
        })
        .collect();
    let in_bak = |addr: u64| bak_ranges.iter().any(|&(lo, hi)| addr >= lo && addr < hi);

    mock::clear_device_copies();
    exec.step_verify(&[Inkling2StepRequest {
        request: req,
        token_ids: vec![2; MAX_VERIFY_LEN],
    }])
    .unwrap();
    assert!(!mock::device_copies().iter().any(|c| in_bak(c.destination)));
    assert_eq!(
        mock::launches().iter().any(|launch| {
            launch.name == "inkling_swa_prefill_bm5_cuda"
                && launch.arguments[12..14] == [stride as u64, SLIDING_WINDOW as u64]
        }),
        grouped
    );
    exec.commit(&[(req, 1)]).unwrap();
    exec.step(&[Inkling2StepRequest {
        request: req,
        token_ids: vec![1; 254],
    }])
    .unwrap();
    assert_eq!(exec.committed_position(req).unwrap(), stride as i64 - 4);
    check_fork(&mut exec, stride - 3);

    // Split wrap on padded ring: two draft rows at the end of the ring and five at the start.
    // Because `swa_ring_stride == SLIDING_WINDOW + max_step_tokens`, every historical row
    // overwritten by verify is already outside the live 1,024-token window of both the verify
    // batch and every future query, so zero SWA KV backup/restore copies are needed.
    mock::clear_device_copies();
    mock::clear_launches();
    exec.step_verify(&[Inkling2StepRequest {
        request: req,
        token_ids: vec![2; MAX_VERIFY_LEN],
    }])
    .unwrap();
    let bak_writes = mock::device_copies()
        .iter()
        .filter(|c| in_bak(c.destination))
        .count();
    assert_eq!(bak_writes, 0);

    // Accept one draft. Six rejected rows span both sides of the wrap; `sconv4_commit_cuda`
    // rolls back all 48 x 4 convolution windows with zero redundant SWA KV restores.
    mock::clear_device_copies();
    mock::clear_launches();
    exec.commit(&[(req, 1)]).unwrap();
    assert_eq!(exec.committed_position(req).unwrap(), stride as i64 - 2);
    let restore_reads = mock::device_copies()
        .iter()
        .filter(|c| in_bak(c.source))
        .count();
    assert_eq!(restore_reads, 0);
    assert_eq!(
        mock::launches()
            .iter()
            .filter(|l| l.name == "sconv4_commit_cuda")
            .count(),
        NUM_VISITS * 4
    );

    // The next verify scatters all seven draft rows at the start of the padded ring.
    mock::clear_device_copies();
    exec.step_verify(&[Inkling2StepRequest {
        request: req,
        token_ids: vec![3; MAX_VERIFY_LEN],
    }])
    .unwrap();
    let bak_writes_contig = mock::device_copies()
        .iter()
        .filter(|c| in_bak(c.destination))
        .count();
    assert_eq!(bak_writes_contig, 0);

    // Accept 2 draft tokens (keep = 3, rejected = 5): zero SWA KV restores, full sconv4 commit.
    mock::clear_device_copies();
    mock::clear_launches();
    exec.commit(&[(req, 2)]).unwrap();
    assert_eq!(exec.committed_position(req).unwrap(), stride as i64 + 1);
    let restore_contig = mock::device_copies()
        .iter()
        .filter(|c| in_bak(c.source))
        .count();
    assert_eq!(restore_contig, 0);
    assert_eq!(
        mock::launches()
            .iter()
            .filter(|l| l.name == "sconv4_commit_cuda")
            .count(),
        NUM_VISITS * 4
    );
    check_fork(&mut exec, stride);
}

#[test]
fn load_rejects_unsupported_mini_sliding_window_and_tap_visits() {
    let ctx = mock_context();
    let dir = TempDir::new("mini-settings-guard");
    let kdirs = write_mock_kernel_packs(&dir.0, false);

    // 1. Target manifest declaring a non-1024 SWA state window must be rejected at load.
    let bad_window_pkg = build_synthetic_inkling2_package_custom(&dir.0, 7, 512);
    let pkg = ExecutionPackage::parse(&bad_window_pkg)
        .unwrap()
        .validate()
        .unwrap();
    let err = Inkling2Executor::load(&ctx, &pkg, &kdirs, mock_options(&dir.0))
        .err()
        .expect("non-1024 swa_key state window must be rejected");
    assert!(
        err.to_string().contains("512") && err.to_string().contains("1024"),
        "unexpected error: {err}"
    );

    // 2. Checkpoint config.json declaring sliding_window_size != 1024 must be rejected at load.
    let valid_pkg_bytes = build_synthetic_inkling2_package(&dir.0);
    let valid_pkg = ExecutionPackage::parse(&valid_pkg_bytes)
        .unwrap()
        .validate()
        .unwrap();
    std::fs::write(
        dir.0.join("config.json"),
        r#"{"text_config": {"sliding_window_size": 512}}"#,
    )
    .unwrap();
    let err = Inkling2Executor::load(&ctx, &valid_pkg, &kdirs, mock_options(&dir.0))
        .err()
        .expect("non-1024 config.json sliding_window_size must be rejected");
    assert!(err.to_string().contains("sliding_window_size 512"), "{err}");

    // 3. Checkpoint config.json declaring non-default DSpark tap visits must be rejected at load.
    std::fs::write(
        dir.0.join("config.json"),
        r#"{
            "text_config": {"sliding_window_size": 1024},
            "mtp_config": {
                "sliding_window_size": 1024,
                "local_layer_ids": [0, 2],
                "target_layer_ids": [4, 22, 40, 48]
            }
        }"#,
    )
    .unwrap();
    let mut tap_opts = mock_options(&dir.0);
    tap_opts.capture_dspark_taps = true;
    let err = Inkling2Executor::load(&ctx, &valid_pkg, &kdirs, tap_opts.clone())
        .err()
        .expect("non-default DSpark tap visits must be rejected");
    assert!(err.to_string().contains("target_layer_ids"), "{err}");

    // 4. Canonical Inkling-2-Mini settings load cleanly.
    std::fs::write(
        dir.0.join("config.json"),
        r#"{
            "text_config": {"sliding_window_size": 1024},
            "mtp_config": {
                "sliding_window_size": 1024,
                "local_layer_ids": [0, 2],
                "target_layer_ids": [5, 23, 41, 48]
            }
        }"#,
    )
    .unwrap();
    let _exec = Inkling2Executor::load(&ctx, &valid_pkg, &kdirs, tap_opts).unwrap();
}

#[test]
fn target_executor_recovers_staging_on_event_record_error_and_poisons_when_drain_fails() {
    let ctx = mock_context();
    let dir = TempDir::new("target-error-cleanup");
    let kdirs = write_mock_kernel_packs(&dir.0, false);
    let pkg_bytes = build_synthetic_inkling2_package(&dir.0);
    let pkg = ExecutionPackage::parse(&pkg_bytes)
        .unwrap()
        .validate()
        .unwrap();
    let mut exec = Inkling2Executor::load(&ctx, &pkg, &kdirs, mock_options(&dir.0)).unwrap();
    assert!(exec.is_healthy());

    // Recoverable EventRecord error during step: drains stream so subsequent requests succeed.
    let req0 = exec.admit().unwrap();
    mock::fail_once(Operation::EventRecord);
    let err = exec
        .step(&[Inkling2StepRequest {
            request: req0,
            token_ids: vec![7],
        }])
        .err()
        .expect("injected cuEventRecord failure");
    assert!(err.to_string().contains("cuEventRecord"), "{err}");
    assert!(exec.is_healthy());
    exec.release(req0).unwrap();

    for tok in [11, 12] {
        let req = exec.admit().unwrap();
        let out = exec
            .step(&[Inkling2StepRequest {
                request: req,
                token_ids: vec![tok],
            }])
            .unwrap();
        assert_eq!(out.tokens, 1);
        assert_eq!(exec.committed_position(req).unwrap(), 0);
        exec.release(req).unwrap();
    }

    // Recoverable EventRecord error during commit: drains commit staging cleanly.
    let req_v = exec.admit().unwrap();
    exec.step_verify(&[Inkling2StepRequest {
        request: req_v,
        token_ids: vec![13, 14],
    }])
    .unwrap();
    mock::fail_once(Operation::EventRecord);
    let err = exec.commit(&[(req_v, 0)]).unwrap_err();
    assert!(err.to_string().contains("cuEventRecord"), "{err}");
    assert!(exec.is_healthy());
    exec.commit(&[(req_v, 0)]).unwrap();
    assert_eq!(exec.committed_position(req_v).unwrap(), 0);
    exec.release(req_v).unwrap();

    // Unrecoverable cleanup failure (EventRecord + StreamSynchronize): executor becomes unhealthy.
    let req_bad = exec.admit().unwrap();
    mock::fail_once(Operation::EventRecord);
    mock::fail_once(Operation::StreamSynchronize);
    let err = exec
        .step(&[Inkling2StepRequest {
            request: req_bad,
            token_ids: vec![15],
        }])
        .err()
        .expect("injected cuEventRecord failure");
    assert!(err.to_string().contains("cuEventRecord"), "{err}");
    assert!(!exec.is_healthy());

    mock::clear_calls();
    let err = exec.admit().unwrap_err();
    assert!(err.to_string().contains("unhealthy"), "{err}");
    let err = exec
        .step(&[Inkling2StepRequest {
            request: req_bad,
            token_ids: vec![16],
        }])
        .err()
        .unwrap();
    assert!(err.to_string().contains("unhealthy"), "{err}");
    assert!(mock::calls().is_empty());

    // Releasing an existing slot on an unhealthy executor still succeeds without CUDA calls.
    exec.release(req_bad).unwrap();
    assert_eq!(exec.active_slots(), 0);
    assert!(mock::calls().is_empty());
}

#[test]
fn startup_cublaslt_autotune_export_and_reload_tuning() {
    let ctx = mock_context();
    let dir = TempDir::new("autotune");
    let kdirs = write_mock_kernel_packs(&dir.0, false);
    let pkg_bytes = build_synthetic_inkling2_package(&dir.0);
    let pkg = ExecutionPackage::parse(&pkg_bytes)
        .unwrap()
        .validate()
        .unwrap();

    blas_mock::clear_calls();
    let mut opts = mock_options(&dir.0);
    opts.max_step_tokens = 16;
    opts.cublaslt_autotune_startup = true;
    let exec = Inkling2Executor::load(&ctx, &pkg, &kdirs, opts).unwrap();
    let exported = exec.export_cublaslt_tuning();
    // Covers all 7 BF16 dense shapes + MessageGate down for M in {1,4,8,16}.
    assert_eq!(exported.entries.len(), 8 * 4);
    assert!(exported.entries.iter().any(|e| e.n == Q_DIM as u32));
    assert!(exported.entries.iter().any(|e| e.n == NUM_EXPERTS as u32));
    assert!(exported.entries.iter().any(|e| e.n == GATE_RANK as u32));
    // FP32 unembed (`n = VOCAB_SIZE`) was also autotuned into `plans_f32` with R_32F (0) layout.
    assert!(blas_mock::calls().iter().any(|c| matches!(
        c,
        blas_mock::Call::LayoutCreate {
            data_type: 0,
            rows,
            ..
        } if *rows == VOCAB_SIZE as u64
    )));

    // Reloading with the exported tuning skips autotuning and executes cleanly.
    let mut reload_opts = mock_options(&dir.0);
    reload_opts.max_step_tokens = 16;
    reload_opts.cublaslt_tuning = Some(exported);
    let mut exec2 = Inkling2Executor::load(&ctx, &pkg, &kdirs, reload_opts).unwrap();
    let req = exec2.admit().unwrap();
    let out = exec2
        .step(&[Inkling2StepRequest {
            request: req,
            token_ids: vec![5, 6],
        }])
        .unwrap();
    assert_eq!(out.tokens, 2);
}

#[test]
fn embed_host_row_reads_exact_bf16_and_rejects_invalid_token_id() {
    let ctx = mock_context();
    let dir = TempDir::new("embed-row");
    let kdirs = write_mock_kernel_packs(&dir.0, false);
    let pkg_bytes = build_synthetic_inkling2_package(&dir.0);
    let pkg = ExecutionPackage::parse(&pkg_bytes)
        .unwrap()
        .validate()
        .unwrap();
    let exec = Inkling2Executor::load(&ctx, &pkg, &kdirs, mock_options(&dir.0)).unwrap();

    let mut row = vec![0_u16; HIDDEN_SIZE];
    exec.embed_host_row(0, &mut row).unwrap();
    assert!(row.iter().all(|&v| v == 0));

    // Out-of-range and negative token IDs are rejected cleanly.
    assert!(matches!(
        exec.embed_host_row(-1, &mut row),
        Err(ExecutorError::InvalidBatch(_))
    ));
    assert!(matches!(
        exec.embed_host_row(VOCAB_SIZE as i32, &mut row),
        Err(ExecutorError::InvalidBatch(_))
    ));
    let mut short = vec![0_u16; HIDDEN_SIZE - 1];
    assert!(matches!(
        exec.embed_host_row(0, &mut short),
        Err(ExecutorError::InvalidBatch(_))
    ));
}

#[test]
fn cached_embed_row_spans_checkpoint_ranges_and_zero_tail() {
    let dir = TempDir::new("embed-ranges");
    let path = dir.0.join("embed");
    std::fs::write(&path, [0x99, 0x34, 0x99, 0x12, 0x78, 0x56, 0x99]).unwrap();
    let file = Arc::new(File::open(&path).unwrap());
    let sources = [(1, 1), (3, 3)]
        .into_iter()
        .map(|(offset, byte_length)| EmbedRange {
            file: Arc::clone(&file),
            path: path.clone(),
            offset,
            byte_length,
        })
        .collect();
    let source = EmbedSource::DeviceRanges {
        sources,
        zero_tail_bytes: (VOCAB_SIZE * HIDDEN_SIZE * 2 - 4) as u64,
    };
    let mut row = [u16::MAX; HIDDEN_SIZE];
    source.read_row(0, &mut row).unwrap();
    assert_eq!(row[..2], [0x1234, 0x5678]);
    assert!(row[2..].iter().all(|&word| word == 0));
    source.read_row(VOCAB_SIZE as i32 - 1, &mut row).unwrap();
    assert_eq!(row, [0; HIDDEN_SIZE]);
}

#[test]
fn gemm_bf16_to_f32_uses_fp32_output_layout() {
    let ctx = mock_context();
    let stream = ctx.stream().unwrap();
    let blas = Blas::with_library(&ctx, blas_mock::library()).unwrap();
    let ws = ctx.allocate::<u8>(CUBLAS_WORKSPACE_BYTES).unwrap();
    let x = ctx.allocate::<u16>(4 * 16).unwrap();
    let w = ctx.allocate::<u16>(32 * 16).unwrap();
    let y = ctx.allocate::<f32>(4 * 32).unwrap();

    blas_mock::clear_calls();
    blas.gemm_bf16_to_f32(&stream, &ws, &x, &w, &y, 4, 32, 16)
        .unwrap();
    let calls = blas_mock::calls();
    let layout_types: Vec<i32> = calls
        .iter()
        .filter_map(|c| match c {
            blas_mock::Call::LayoutCreate { data_type, .. } => Some(*data_type),
            _ => None,
        })
        .collect();
    // A (W) = R_16BF (14), B (X) = R_16BF (14), C/D (Y) = R_32F (0).
    assert_eq!(layout_types, vec![14, 14, 0]);
    let matmuls: Vec<_> = calls
        .iter()
        .filter_map(|c| match c {
            blas_mock::Call::Matmul { a, b, d, .. } => Some((*a, *b, *d)),
            _ => None,
        })
        .collect();
    assert_eq!(matmuls, vec![(w.address(), x.address(), y.address())]);
}

#[test]
fn full_graph_buckets_captures_m1_to_64_evicts_oldest_and_expands_autotune() {
    let ctx = mock_context();
    let dir = TempDir::new("full-graphs");
    let kdirs = write_mock_kernel_packs(&dir.0, false);
    let pkg_bytes = build_synthetic_inkling2_package(&dir.0);
    let pkg = ExecutionPackage::parse(&pkg_bytes)
        .unwrap()
        .validate()
        .unwrap();

    // 1. Verify expanded STARTUP_AUTOTUNE_MS_FULL covers M=2,6,56 when full_graph_buckets=true.
    let mut tune_opts = mock_options(&dir.0);
    tune_opts.max_step_tokens = 64;
    tune_opts.full_graph_buckets = true;
    tune_opts.cublaslt_autotune_startup = true;
    let tuned = Inkling2Executor::load(&ctx, &pkg, &kdirs, tune_opts).unwrap();
    let exported = tuned.export_cublaslt_tuning();
    for expected_m in [1_u32, 2, 4, 6, 8, 16, 32, 56, 64] {
        assert!(
            exported.entries.iter().any(|e| e.m == expected_m),
            "expected M={expected_m} in expanded startup autotune table"
        );
    }
    drop(tuned);

    // 2. Verify M=3,5,6,7,16,32,56,64 capture & replay, M=65 skips graph, and >64 buckets evicts oldest.
    let mut opts = mock_options(&dir.0);
    opts.cuda_graph = true;
    opts.full_graph_buckets = true;
    opts.max_slots = 16;
    opts.max_context = 512;
    opts.max_step_tokens = 80;
    let mut exec = Inkling2Executor::load(&ctx, &pkg, &kdirs, opts).unwrap();

    let mut slots = Vec::new();
    for _ in 0..16 {
        slots.push(exec.admit().unwrap());
    }

    // Single-stream verify shapes k=2,4,5,6 -> M=3,5,6,7 (all dropped into eager in baseline!).
    for m in [3_usize, 5, 6, 7] {
        mock::clear_calls();
        exec.step_verify(&[Inkling2StepRequest {
            request: slots[0],
            token_ids: vec![1; m],
        }])
        .unwrap();
        assert!(mock::calls().contains(&Operation::StreamBeginCapture));
        exec.commit(&[(slots[0], 0)]).unwrap();

        mock::clear_calls();
        exec.step_verify(&[Inkling2StepRequest {
            request: slots[0],
            token_ids: vec![1; m],
        }])
        .unwrap();
        assert!(!mock::calls().contains(&Operation::StreamBeginCapture));
        exec.commit(&[(slots[0], 0)]).unwrap();
    }
    assert_eq!(exec.graph_bucket_count(), 4);

    // Batched verify M=16 (4x4), M=32 (8x4), M=56 (14x4), M=64 (16x4) all capture and replay!
    for &(batch_seqs, per_req) in &[(4_usize, 4_usize), (8, 4), (14, 4), (16, 4)] {
        let reqs: Vec<_> = slots[..batch_seqs]
            .iter()
            .map(|&r| Inkling2StepRequest {
                request: r,
                token_ids: vec![2; per_req],
            })
            .collect();
        mock::clear_calls();
        exec.step_verify(&reqs).unwrap();
        assert!(
            mock::calls().contains(&Operation::StreamBeginCapture),
            "expected capture for M={}",
            batch_seqs * per_req
        );
        let commits: Vec<_> = slots[..batch_seqs].iter().map(|&r| (r, 0)).collect();
        exec.commit(&commits).unwrap();

        mock::clear_calls();
        exec.step_verify(&reqs).unwrap();
        assert!(
            !mock::calls().contains(&Operation::StreamBeginCapture),
            "expected replay for M={}",
            batch_seqs * per_req
        );
        exec.commit(&commits).unwrap();
    }
    assert_eq!(exec.graph_bucket_count(), 8);

    // M = 65 (> 64) skips CUDA graph capture.
    mock::clear_calls();
    exec.step(&[Inkling2StepRequest {
        request: slots[15],
        token_ids: vec![3; 65],
    }])
    .unwrap();
    assert!(!mock::calls().contains(&Operation::StreamBeginCapture));
    assert_eq!(exec.graph_bucket_count(), 8);

    // Fill past MAX_GRAPH_BUCKETS (64) using distinct (batch_seqs, m) verify buckets,
    // verify bucket count stays capped at 64, and oldest bucket (b=1, m=3) was evicted!
    let mut added = 0_usize;
    'outer: for batch_seqs in 1..=16 {
        for per_req in 1..=4 {
            let m = batch_seqs * per_req;
            if m > FULL_GRAPH_MAX_M || (batch_seqs == 1 && m == 3) {
                continue;
            }
            let reqs: Vec<_> = slots[..batch_seqs]
                .iter()
                .map(|&r| Inkling2StepRequest {
                    request: r,
                    token_ids: vec![4; per_req],
                })
                .collect();
            exec.step_verify(&reqs).unwrap();
            let commits: Vec<_> = slots[..batch_seqs].iter().map(|&r| (r, 0)).collect();
            exec.commit(&commits).unwrap();
            added += 1;
            if added >= 60 {
                break 'outer;
            }
        }
    }
    assert_eq!(exec.graph_bucket_count(), MAX_GRAPH_BUCKETS);

    // Re-running the oldest bucket (b=1, m=3, verify=true) must recapture because it was evicted.
    mock::clear_calls();
    exec.step_verify(&[Inkling2StepRequest {
        request: slots[0],
        token_ids: vec![1; 3],
    }])
    .unwrap();
    assert!(mock::calls().contains(&Operation::StreamBeginCapture));
    assert_eq!(exec.graph_bucket_count(), MAX_GRAPH_BUCKETS);
    exec.commit(&[(slots[0], 0)]).unwrap();
}

#[test]
fn nvfp4_exact_smem_reclaims_l1_on_stock_marlin_nvfp4() {
    let ctx = mock_context();
    let dir = TempDir::new("nvfp4-smem");
    let kdirs = write_mock_kernel_packs(&dir.0, false);
    let pkg_bytes = build_synthetic_inkling2_package(&dir.0);
    let pkg = ExecutionPackage::parse(&pkg_bytes)
        .unwrap()
        .validate()
        .unwrap();

    // Baseline (`nvfp4_exact_smem = false`): launches with `max_per_cta` > exact cache bytes.
    let mut base_exec = Inkling2Executor::load(&ctx, &pkg, &kdirs, mock_options(&dir.0)).unwrap();
    let req0 = base_exec.admit().unwrap();
    mock::clear_launches();
    base_exec
        .step(&[Inkling2StepRequest {
            request: req0,
            token_ids: vec![1],
        }])
        .unwrap();
    let base_nvfp4: Vec<_> = mock::launches()
        .into_iter()
        .filter(|l| l.name.starts_with("marlin_nvfp4_m8_"))
        .collect();
    assert_eq!(base_nvfp4.len(), 88);
    let base_smem = base_nvfp4[0].shared_memory_bytes;
    assert!(
        base_smem > 28_928,
        "expected baseline max_per_cta > 28928, got {base_smem}"
    );
    drop(base_exec);

    // Opt-in (`nvfp4_exact_smem = true`): launches with exact tile `cache` bytes (28,928 B).
    let mut opts = mock_options(&dir.0);
    opts.nvfp4_exact_smem = true;
    let mut exact_exec = Inkling2Executor::load(&ctx, &pkg, &kdirs, opts).unwrap();
    let req1 = exact_exec.admit().unwrap();
    mock::clear_launches();
    exact_exec
        .step(&[Inkling2StepRequest {
            request: req1,
            token_ids: vec![1],
        }])
        .unwrap();
    let exact_nvfp4: Vec<_> = mock::launches()
        .into_iter()
        .filter(|l| l.name.starts_with("marlin_nvfp4_m8_"))
        .collect();
    assert_eq!(exact_nvfp4.len(), 88);
    for launch in &exact_nvfp4 {
        assert_eq!(
            launch.shared_memory_bytes, 28_928,
            "expected exact cache smem 28928 for {}, got {}",
            launch.name, launch.shared_memory_bytes
        );
        assert!(launch.shared_memory_bytes < base_smem);
    }
}

#[test]
fn fused_projections_reduces_launches_zero_weight_vram_delta_and_graceful_fallback() {
    let ctx = mock_context();
    let dir = TempDir::new("fused-proj");
    let kdirs_old = write_mock_kernel_packs(&dir.0, false);
    let pkg_bytes = build_synthetic_inkling2_package(&dir.0);
    let pkg = ExecutionPackage::parse(&pkg_bytes)
        .unwrap()
        .validate()
        .unwrap();

    // 1. Old kernel pack without optional IK3 kernels falls back cleanly without panicking.
    let mut fallback_opts = mock_options(&dir.0);
    fallback_opts.fused_projections = true;
    let mut fallback_exec = Inkling2Executor::load(&ctx, &pkg, &kdirs_old, fallback_opts).unwrap();
    assert!(!fallback_exec.fused_projections_active);
    let r_fb = fallback_exec.admit().unwrap();
    fallback_exec
        .step(&[Inkling2StepRequest {
            request: r_fb,
            token_ids: vec![1],
        }])
        .unwrap();
    let base_weight_bytes = weight_buffer_bytes(&fallback_exec.weights);
    let base_fp = fallback_exec.vram_footprint();
    drop(fallback_exec);

    // 2. Pack with IK3 optional ops kernels activates fused_projections with 0 B weight delta.
    let dir_new = TempDir::new("fused-proj-new");
    let kdirs = write_mock_kernel_packs(&dir_new.0, false);
    append_ik3_optional_ops(&kdirs);

    let mut opts = mock_options(&dir.0);
    opts.fused_projections = true;
    opts.cublaslt_autotune_startup = true;
    opts.max_step_tokens = 16;
    let mut exec = Inkling2Executor::load(&ctx, &pkg, &kdirs, opts).unwrap();
    assert!(exec.fused_projections_active);
    assert_eq!(weight_buffer_bytes(&exec.weights), base_weight_bytes);
    assert_eq!(exec.vram_footprint().weights_bytes, base_fp.weights_bytes);

    // Startup autotune covered fused QRSG (6552x2304) and KV (2048x2304) shapes.
    let exported = exec.export_cublaslt_tuning();
    assert!(exported.entries.iter().any(|e| e.n == QRSG_DIM as u32));
    assert!(exported.entries.iter().any(|e| e.n == KV_PACKED_DIM as u32));

    let req = exec.admit().unwrap();

    // M = 1 decode: zero-copy QRSG & KV offsets (0 unpack launches!), fused sconv4 epilogues,
    // and packed MessageGate apply_fg.
    mock::clear_launches();
    blas_mock::clear_calls();
    exec.step(&[Inkling2StepRequest {
        request: req,
        token_ids: vec![10],
    }])
    .unwrap();
    let launches_m1 = mock::launches();
    let count_m1 = |name: &str| launches_m1.iter().filter(|l| l.name == name).count();
    assert_eq!(count_m1("unpack_qrsg_bf16_cuda"), 0);
    assert_eq!(count_m1("unpack_kv_bf16_cuda"), 0);
    assert_eq!(count_m1("message_gate_apply_fg_cuda"), 96);
    assert_eq!(count_m1("message_gate_apply_cuda"), 0);
    assert_eq!(count_m1("static_sconv4_epilogue_cuda"), 96); // 48 attn + 48 mlp
    assert_eq!(count_m1("static_sconv4_cuda"), 80); // 40 SWA K+V only
    assert_eq!(count_m1("bf16_to_f32_cuda"), 1); // embed_norm cast only!
    assert_eq!(count_m1("residual_add_f32_to_bf16_cuda"), 0);
    // GEMM count: 48 QRSG + 10 fused KV + 38*2 split KV + 8*2 dyn_w + 48 wo_ud + 48 router
    //             + 96*2 MessageGate (down + fg) + 1 unembed = 439 (vs 689 baseline = -250 GEMMs!).
    let gemm_count = blas_mock::calls()
        .iter()
        .filter(|c| matches!(c, blas_mock::Call::Matmul { .. }))
        .count();
    assert_eq!(gemm_count, 439);

    // M = 8 speculative verify: launches unpack_qrsg (48) + unpack_kv (10), epilogue (96),
    // and commits cleanly with 192 sconv4_commit_cuda launches.
    mock::clear_launches();
    exec.step_verify(&[Inkling2StepRequest {
        request: req,
        token_ids: vec![11; 8],
    }])
    .unwrap();
    let launches_m8 = mock::launches();
    let count_m8 = |name: &str| launches_m8.iter().filter(|l| l.name == name).count();
    assert_eq!(count_m8("unpack_qrsg_bf16_cuda"), 48);
    assert_eq!(count_m8("unpack_kv_bf16_cuda"), 10);
    assert_eq!(count_m8("message_gate_apply_fg_cuda"), 96);
    assert_eq!(count_m8("static_sconv4_epilogue_cuda"), 96);
    mock::clear_launches();
    exec.commit(&[(req, 4)]).unwrap();
    assert_eq!(
        mock::launches()
            .iter()
            .filter(|l| l.name == "sconv4_commit_cuda")
            .count(),
        NUM_VISITS * 4
    );
}

fn weight_buffer_bytes(weights: &ModelWeights<'_>) -> usize {
    let mut total = weights.embed_norm.byte_len()
        + weights.norm.byte_len()
        + weights.unembed.byte_len()
        + weights.output_query.byte_len()
        + weights.message_queries.byte_len();
    for layer in &weights.layers {
        if let Some(q) = &layer.attn_query {
            total += q.byte_len();
        }
        total += layer.mlp_query.byte_len()
            + layer.wo_ud.byte_len()
            + layer.q_scale.byte_len()
            + layer.rel_scale.byte_len()
            + layer.rel_proj.byte_len()
            + layer.attn_sconv.byte_len()
            + layer.mlp_norm.byte_len()
            + layer.mlp_sconv.byte_len()
            + layer.gate_weight.byte_len()
            + layer.gate_bias.byte_len();
        total += match &layer.norm_and_sconv {
            LayerNormAndSconv::Swa {
                attn_norm,
                k_sconv,
                v_sconv,
            } => attn_norm.byte_len() + k_sconv.byte_len() + v_sconv.byte_len(),
            LayerNormAndSconv::Global {
                packed_norm,
                q_norm,
                k_norm,
                v_norm,
                k_static_w,
                k_weight_proj,
                v_static_w,
                v_weight_proj,
            } => {
                packed_norm.as_ref().map_or(0, DeviceBuffer::byte_len)
                    + q_norm.byte_len()
                    + k_norm.byte_len()
                    + v_norm.byte_len()
                    + k_static_w.byte_len()
                    + k_weight_proj.as_ref().map_or(0, DeviceBuffer::byte_len)
                    + v_static_w.byte_len()
                    + v_weight_proj.as_ref().map_or(0, DeviceBuffer::byte_len)
            }
        };
        total += match &layer.qrsg {
            LayerQrsgWeights::Split {
                wq_du,
                wr_du,
                sink_proj,
                gate_attn,
            } => wq_du.byte_len() + wr_du.byte_len() + sink_proj.byte_len() + gate_attn.byte_len(),
            LayerQrsgWeights::Fused { wqrsg } => wqrsg.byte_len(),
        };
        total += match &layer.kv {
            LayerKvWeights::Split { wk_dv, wv_dv } => wk_dv.byte_len() + wv_dv.byte_len(),
            LayerKvWeights::Fused { wkv } => wkv.byte_len(),
            LayerKvWeights::GlobalFused { wk, wv } => wk.byte_len() + wv.byte_len(),
        };
        if let Some(ctrls) = &layer.controllers {
            let controller_bytes = |c: &MessageGateDeviceWeights<'_>| {
                c.down.byte_len()
                    + match &c.up {
                        MessageGateUpWeights::Split { forget, gain } => {
                            forget.byte_len() + gain.byte_len()
                        }
                        MessageGateUpWeights::Fused { forget_gain } => forget_gain.byte_len(),
                    }
            };
            total += match ctrls {
                MessageGateControllers::Separate(branches) => {
                    branches.iter().map(controller_bytes).sum()
                }
                MessageGateControllers::Batched(weights) => {
                    weights.attn_kv_down.byte_len()
                        + weights.attn_kv_fg.byte_len()
                        + controller_bytes(&weights.mlp)
                }
            };
        }
        total += match &layer.experts {
            LayerExperts::Nvfp4 {
                w13_weight,
                w13_scale,
                w13_global,
                w2_weight,
                w2_scale,
                w2_global,
            } => {
                w13_weight.byte_len()
                    + w13_scale.byte_len()
                    + w13_global.byte_len()
                    + w2_weight.byte_len()
                    + w2_scale.byte_len()
                    + w2_global.byte_len()
            }
            LayerExperts::Mxfp8 {
                w13_weight,
                w13_scale,
                w2_weight,
                w2_scale,
            } => {
                w13_weight.byte_len()
                    + w13_scale.byte_len()
                    + w2_weight.byte_len()
                    + w2_scale.byte_len()
            }
        };
    }
    total
}

#[test]
fn prefill_last_row_logits_gathers_only_sequence_finals_and_preserves_verify_and_decode() {
    let ctx = mock_context();
    let dir = TempDir::new("last-row-logits");
    let kdirs = write_mock_kernel_packs(&dir.0, false);
    let pkg_bytes = build_synthetic_inkling2_package(&dir.0);
    let pkg = ExecutionPackage::parse(&pkg_bytes)
        .unwrap()
        .validate()
        .unwrap();

    let mut opts = mock_options(&dir.0);
    opts.prefill_last_row_logits = true;
    opts.cuda_graph = true;
    opts.full_graph_buckets = true;
    let mut exec = Inkling2Executor::load(&ctx, &pkg, &kdirs, opts).unwrap();

    let r0 = exec.admit().unwrap();
    let r1 = exec.admit().unwrap();
    let r2 = exec.admit().unwrap();

    // Multi-sequence prefill: lens [4, 7, 5] -> total_tokens = 16, last_rows = [3, 10, 15].
    // Queue distinct non-zero download payloads for the 3 sequence-final rows so we verify
    // exact scatter into rows [3, 10, 15] and zero-fill of all non-final rows!
    let mut mock_logits_bytes = Vec::with_capacity(3 * TOPK_CANDIDATES * 4);
    let mut mock_ids_bytes = Vec::with_capacity(3 * TOPK_CANDIDATES * 4);
    let mut mock_argmax_bytes = Vec::with_capacity(3 * 4);
    for seq_i in 0..3_i32 {
        for k in 0..TOPK_CANDIDATES as i32 {
            mock_logits_bytes
                .extend_from_slice(&((seq_i + 1) as f32 * 10.0 + k as f32).to_le_bytes());
            mock_ids_bytes.extend_from_slice(&((seq_i + 1) * 1000 + k).to_le_bytes());
        }
        mock_argmax_bytes.extend_from_slice(&((seq_i + 1) * 1000).to_le_bytes());
    }
    mock::queue_download_contents(exec.scratch.topk_out_logits.address(), mock_logits_bytes);
    mock::queue_download_contents(exec.scratch.topk_out_ids.address(), mock_ids_bytes);
    mock::queue_download_contents(exec.scratch.argmax_out.address(), mock_argmax_bytes);

    mock::clear_launches();
    mock::clear_device_copies();
    mock::clear_calls();
    blas_mock::clear_calls();
    let out = exec
        .step(&[
            Inkling2StepRequest {
                request: r0,
                token_ids: vec![1; 4],
            },
            Inkling2StepRequest {
                request: r1,
                token_ids: vec![2; 7],
            },
            Inkling2StepRequest {
                request: r2,
                token_ids: vec![3; 5],
            },
        ])
        .unwrap();
    assert_eq!(out.tokens, 16);
    assert_eq!(out.topk_logits.len(), 16 * TOPK_CANDIDATES);
    assert_eq!(out.topk_ids.len(), 16 * TOPK_CANDIDATES);
    assert_eq!(out.argmax.len(), 16);
    // Verify exact scatter placement at rows [3, 10, 15] and zero-fill on all other rows.
    for row in 0..16 {
        let expected_seq = match row {
            3 => Some(1_i32),
            10 => Some(2_i32),
            15 => Some(3_i32),
            _ => None,
        };
        if let Some(seq_num) = expected_seq {
            assert_eq!(out.argmax[row], seq_num * 1000);
            assert_eq!(out.topk_ids[row * TOPK_CANDIDATES], seq_num * 1000);
            assert_eq!(
                out.topk_logits[row * TOPK_CANDIDATES],
                seq_num as f32 * 10.0
            );
        } else {
            assert_eq!(out.argmax[row], 0);
            assert!(
                out.topk_ids[row * TOPK_CANDIDATES..(row + 1) * TOPK_CANDIDATES]
                    .iter()
                    .all(|&id| id == 0)
            );
            assert!(
                out.topk_logits[row * TOPK_CANDIDATES..(row + 1) * TOPK_CANDIDATES]
                    .iter()
                    .all(|&v| v == 0.0)
            );
        }
    }
    // Multi-sequence prefill with variable last_row offsets must skip graph capture.
    assert!(!mock::calls().contains(&Operation::StreamBeginCapture));

    // Verify topk split/merge grids ran on ONLY b = 3 rows (not 16)!
    let launches = mock::launches();
    let split = launches
        .iter()
        .find(|l| l.name == "lm_topk_softcap_f32_split_cuda")
        .unwrap();
    let merge = launches
        .iter()
        .find(|l| l.name == "lm_topk_softcap_f32_merge_cuda")
        .unwrap();
    assert_eq!(split.grid, [TOPK_SPLITS as u32, 3, 1]);
    assert_eq!(merge.grid, [3, 1, 1]);

    // Verify exact 3 single-row gather D2D copies from final_normed_bf16[last_row] -> o_proj_bf16[req_i].
    let fn_addr = exec.scratch.final_normed_bf16.address();
    let o_addr = exec.scratch.o_proj_bf16.address();
    let row_bytes = (HIDDEN_SIZE * 2) as u64;
    let gathers: Vec<(u64, u64, usize)> = mock::device_copies()
        .into_iter()
        .filter(|c| {
            c.rows == 1
                && c.bytes == HIDDEN_SIZE * 2
                && c.source >= fn_addr
                && c.source < fn_addr + 16 * row_bytes
                && c.destination >= o_addr
                && c.destination < o_addr + 16 * row_bytes
        })
        .map(|c| {
            (
                (c.source - fn_addr) / row_bytes,
                (c.destination - o_addr) / row_bytes,
                c.bytes,
            )
        })
        .collect();
    assert_eq!(
        gathers,
        vec![
            (3, 0, HIDDEN_SIZE * 2),
            (10, 1, HIDDEN_SIZE * 2),
            (15, 2, HIDDEN_SIZE * 2),
        ]
    );

    // Verify unembed matmul used o_proj_bf16 (not final_normed_bf16).
    let unembed_addr = exec.weights.unembed.address();
    let unembed_calls: Vec<_> = blas_mock::calls()
        .into_iter()
        .filter_map(|c| match c {
            blas_mock::Call::Matmul { a, b, .. } if a == unembed_addr => Some(b),
            _ => None,
        })
        .collect();
    assert_eq!(unembed_calls, vec![o_addr]);

    // Verify speculative verify STILL runs unembed + topk on ALL tokens (8 rows, not 2).
    mock::clear_launches();
    exec.step_verify(&[
        Inkling2StepRequest {
            request: r0,
            token_ids: vec![4; 4],
        },
        Inkling2StepRequest {
            request: r1,
            token_ids: vec![5; 4],
        },
    ])
    .unwrap();
    let v_launches = mock::launches();
    let v_merge = v_launches
        .iter()
        .find(|l| l.name == "lm_topk_softcap_f32_merge_cuda")
        .unwrap();
    assert_eq!(v_merge.grid, [8, 1, 1]);
    exec.commit(&[(r0, 1), (r1, 2)]).unwrap();

    // Verify decode (total_tokens == b == 3) runs on all 3 rows directly from final_normed_bf16.
    mock::clear_launches();
    blas_mock::clear_calls();
    exec.step(&[
        Inkling2StepRequest {
            request: r0,
            token_ids: vec![6],
        },
        Inkling2StepRequest {
            request: r1,
            token_ids: vec![7],
        },
        Inkling2StepRequest {
            request: r2,
            token_ids: vec![8],
        },
    ])
    .unwrap();
    let d_merge = mock::launches()
        .into_iter()
        .find(|l| l.name == "lm_topk_softcap_f32_merge_cuda")
        .unwrap();
    assert_eq!(d_merge.grid, [3, 1, 1]);
    assert!(blas_mock::calls().iter().any(|c| matches!(
        c,
        blas_mock::Call::Matmul { a, b, .. } if *a == unembed_addr && *b == fn_addr
    )));
}

#[test]
fn prefill_bm5_attn_partitions_groups_dispatches_on_prefill_and_validates_abi() {
    let ctx = mock_context();
    let dir = TempDir::new("prefill-bm5");
    let kdirs = write_mock_kernel_packs(&dir.0, false);
    append_bm5_optional_attn(&kdirs);
    let pkg_bytes = build_synthetic_inkling2_package(&dir.0);
    let pkg = ExecutionPackage::parse(&pkg_bytes)
        .unwrap()
        .validate()
        .unwrap();

    let mut opts = mock_options(&dir.0);
    opts.prefill_bm5_attn = true;
    let mut exec = Inkling2Executor::load(&ctx, &pkg, &kdirs, opts).unwrap();
    assert!(exec.prefill_bm5_active);

    let r0 = exec.admit().unwrap();
    let r1 = exec.admit().unwrap();

    // Multi-sequence prefill: lens [7, 11] -> total_tokens = 18.
    // Groups of <= 5 per sequence: (0,5), (5,2), (7,5), (12,5), (17,1) => 5 groups!
    mock::clear_launches();
    exec.step(&[
        Inkling2StepRequest {
            request: r0,
            token_ids: vec![1; 7],
        },
        Inkling2StepRequest {
            request: r1,
            token_ids: vec![2; 11],
        },
    ])
    .unwrap();
    assert_eq!(
        &exec
            .scratch
            .group_starts_host
            .as_ref()
            .unwrap()
            .as_slice()
            .unwrap()[..5],
        &[0, 5, 7, 12, 17]
    );
    assert_eq!(
        &exec
            .scratch
            .group_lens_host
            .as_ref()
            .unwrap()
            .as_slice()
            .unwrap()[..5],
        &[5, 2, 5, 5, 1]
    );

    let launches = mock::launches();
    let swa_bm5: Vec<_> = launches
        .iter()
        .filter(|l| l.name == "inkling_swa_prefill_bm5_cuda")
        .collect();
    let glob_bm5: Vec<_> = launches
        .iter()
        .filter(|l| l.name == "inkling_global_prefill_bm5_cuda")
        .collect();
    let glob_merge: Vec<_> = launches
        .iter()
        .filter(|l| l.name == "inkling_global_attn_merge_cuda")
        .collect();
    assert_eq!(swa_bm5.len(), NUM_SWA_VISITS);
    assert_eq!(glob_bm5.len(), NUM_GLOBAL_VISITS);
    assert_eq!(glob_merge.len(), NUM_GLOBAL_VISITS);
    assert_eq!(
        launches
            .iter()
            .filter(|l| l.name == "inkling_swa_attn_cuda")
            .count(),
        0
    );
    assert_eq!(
        launches
            .iter()
            .filter(|l| l.name == "inkling_global_attn_split_cuda")
            .count(),
        0
    );
    let expected_splits = global_attn_splits(5, 10, exec.kernels.sms());
    for l in &swa_bm5 {
        assert_eq!(l.grid, [5, 8, 1]);
    }
    for l in &glob_bm5 {
        assert_eq!(l.grid, [5, expected_splits, 8]);
    }
    for l in &glob_merge {
        assert_eq!(l.grid, [18, 6, 1]);
    }

    // Decode (total_tokens == b) and speculative verify must NOT use BM5 kernels!
    mock::clear_launches();
    exec.step(&[
        Inkling2StepRequest {
            request: r0,
            token_ids: vec![3],
        },
        Inkling2StepRequest {
            request: r1,
            token_ids: vec![4],
        },
    ])
    .unwrap();
    let dec_launches = mock::launches();
    assert_eq!(
        dec_launches
            .iter()
            .filter(|l| l.name == "inkling_swa_prefill_bm5_cuda")
            .count(),
        0
    );
    assert_eq!(
        dec_launches
            .iter()
            .filter(|l| l.name == "inkling_swa_attn_cuda")
            .count(),
        NUM_SWA_VISITS
    );

    mock::clear_launches();
    exec.step_verify(&[Inkling2StepRequest {
        request: r0,
        token_ids: vec![5; 8],
    }])
    .unwrap();
    let ver_launches = mock::launches();
    assert_eq!(
        ver_launches
            .iter()
            .filter(|l| l.name == "inkling_swa_prefill_bm5_cuda")
            .count(),
        0
    );
    assert_eq!(
        ver_launches
            .iter()
            .filter(|l| l.name == "inkling_global_prefill_bm5_cuda")
            .count(),
        0
    );
    exec.commit(&[(r0, 2)]).unwrap();

    // Corrupting a BM5 kernel ABI in manifest.json must be rejected at load time.
    let manifest_path = kdirs.inkling_attn_cuda.join("manifest.json");
    let text = std::fs::read_to_string(&manifest_path).unwrap();
    std::fs::write(
        &manifest_path,
        text.replacen(
            "\"name\": \"group_lens_ptr\", \"type\": \"*i32\"",
            "\"name\": \"group_lens_ptr\", \"type\": \"*fp32\"",
            1,
        ),
    )
    .unwrap();
    let err = Inkling2Executor::load(&ctx, &pkg, &kdirs, mock_options(&dir.0))
        .err()
        .unwrap();
    assert!(
        matches!(err, ExecutorError::KernelArgumentMismatch(ref name) if name == "inkling_swa_prefill_bm5_cuda"),
        "{err}"
    );
}

/// Rewrites every `device_range` in a synthetic `inkling2_loop` package so all 742 device
/// tensors occupy distinct non-overlapping slices in `model-00001-of-00001.safetensors`,
/// grouped into equal-length buckets (`256`, `512`, `768`, `1024` bytes) that exercise
/// multi-batch AVX2 8-way `preverify_device_ranges`. Returns `(pkg_bytes, shard_bytes, range_map)`.
fn build_distinct_range_inkling2_package(
    checkpoint_dir: &Path,
) -> (Vec<u8>, Vec<u8>, HashMap<String, (usize, usize)>) {
    let base_pkg = build_synthetic_inkling2_package(checkpoint_dir);
    let parsed = ExecutionPackage::parse(&base_pkg)
        .unwrap()
        .validate()
        .unwrap();
    let manifest = parsed.manifest();
    let shard_name = "model-00001-of-00001.safetensors";

    let mut range_map: HashMap<String, (usize, usize)> = HashMap::new();
    let mut shard_bytes: Vec<u8> = Vec::new();
    let mut dev_lines: Vec<String> = Vec::new();

    for (idx, desc) in manifest.device_tensors.iter().enumerate() {
        let total_bytes: u64 = desc
            .ranges
            .iter()
            .map(|r| r.byte_length)
            .sum::<u64>()
            .saturating_add(desc.zero_tail_bytes);
        let desired_len: u64 = if desc.name == "model.llm.embed.weight" {
            crate::host_tensors::DEVICE_RANGE_DONTNEED_MIN_BYTES as u64
        } else if desc.name.ends_with(".w13_weight") {
            1024
        } else if desc.name.ends_with(".wq_du.weight") {
            768
        } else if total_bytes >= 512 {
            512
        } else {
            256
        };
        let range_len = desired_len.min(total_bytes) as usize;
        let zero_tail = total_bytes - range_len as u64;
        let offset = shard_bytes.len();
        for b in 0..range_len {
            let v = (((idx + 1).wrapping_mul(131) ^ b.wrapping_mul(17) ^ 0xa3) & 0xff) as u8;
            shard_bytes.push(v);
        }
        let digest = sha256(&shard_bytes[offset..offset + range_len]).hex();
        range_map.insert(desc.name.clone(), (offset, range_len));

        let dt_str = match desc.dtype {
            DType::U8 => "u8",
            DType::Fp8E4m3 => "fp8e4m3",
            DType::Bf16 => "bf16",
            DType::F32 => "f32",
            other => panic!("unexpected dtype {other:?}"),
        };
        let layout_str = match desc.layout {
            Layout::RowMajor => "row-major",
            Layout::ModeloptNvfp4WeightV1 => "modelopt-nvfp4-weight-v1",
            Layout::ModeloptNvfp4BlockScaleV1 => "modelopt-nvfp4-block-scale-v1",
            Layout::Mxfp8E4m3WeightV1 => "mxfp8-e4m3-weight-v1",
            Layout::Mxfp8Ue8m0ScaleV1 => "mxfp8-ue8m0-scale-v1",
            other => panic!("unexpected layout {other:?}"),
        };
        let shape_str = desc
            .shape
            .iter()
            .map(|d| d.get().to_string())
            .collect::<Vec<_>>()
            .join(",");
        dev_lines.push(format!(
            "device_tensor {} {dt_str} {shape_str} {layout_str} 1 {zero_tail}",
            desc.name
        ));
        dev_lines.push(format!(
            "device_range {} {shard_name} {offset} {range_len} {digest}",
            desc.name
        ));
    }
    std::fs::write(checkpoint_dir.join(shard_name), &shard_bytes).unwrap();

    // Rebuild package bytes preserving inline NVFP4 scale_2 payloads and updating header + offsets.
    let inline_payloads: Vec<(&crate::execution_package::TensorDescriptor, Vec<u8>)> = manifest
        .tensors
        .iter()
        .map(|td| {
            let (_, bytes) = parsed.tensor(&td.name).unwrap();
            (td, bytes.to_vec())
        })
        .collect();
    let zero_sha = "0".repeat(64);
    let mut offsets = vec![0usize; inline_payloads.len()];
    let mut file_bytes = 0usize;
    let header_str = loop {
        let mut lines = vec![
            "sm80-exec/v3".to_owned(),
            "model thinkingmachines/Inkling-2-Mini".to_owned(),
            format!("config_sha256 {zero_sha}"),
            format!("checkpoint {shard_name} {zero_sha}"),
            format!("kernel marlin_moe v1 {zero_sha}"),
            format!("kernel inkling_moe_cuda v1 {zero_sha}"),
            format!("kernel inkling_attn_cuda v1 {zero_sha}"),
            format!("kernel inkling_ops_cuda v1 {zero_sha}"),
            "exporter export_inkling2.py v3".to_owned(),
            "shape inkling2_loop 0..23 visits 48 batch 1..32 spec 7".to_owned(),
            "alignment 256".to_owned(),
            format!("file_bytes {file_bytes}"),
        ];
        for state_line in [
            format!(
                "state swa_key bf16 {NUM_SWA_VISITS},{SLIDING_WINDOW},{KV_HEADS},{HEAD_DIM} row-major"
            ),
            format!(
                "state swa_value bf16 {NUM_SWA_VISITS},{SLIDING_WINDOW},{KV_HEADS},{HEAD_DIM} row-major"
            ),
            format!(
                "state global_key bf16 {NUM_GLOBAL_VISITS},{MAX_CONTEXT_LIMIT},{KV_HEADS},{HEAD_DIM} row-major"
            ),
            format!(
                "state global_value bf16 {NUM_GLOBAL_VISITS},{MAX_CONTEXT_LIMIT},{KV_HEADS},{HEAD_DIM} row-major"
            ),
            format!("state sconv_k f32 {NUM_VISITS},{KV_DIM},{SCONV_K} dim-major"),
            format!("state sconv_v f32 {NUM_VISITS},{KV_DIM},{SCONV_K} dim-major"),
            format!("state sconv_attn f32 {NUM_VISITS},{HIDDEN_SIZE},{SCONV_K} dim-major"),
            format!("state sconv_mlp f32 {NUM_VISITS},{HIDDEN_SIZE},{SCONV_K} dim-major"),
            "state position i64 1 row-major".to_owned(),
        ] {
            lines.push(state_line);
        }
        for tol in ["layer_output", "attention", "sconv", "logits"] {
            lines.push(format!("tolerance {tol} 0.02 0.02"));
        }
        lines.push(format!("tensor_count {}", inline_payloads.len()));
        for (idx, (td, payload)) in inline_payloads.iter().enumerate() {
            let s = td
                .shape
                .iter()
                .map(|d| d.get().to_string())
                .collect::<Vec<_>>()
                .join(",");
            lines.push(format!(
                "tensor {} f32 {s} modelopt-nvfp4-global-scale-v1 {} {} {}",
                td.name,
                offsets[idx],
                payload.len(),
                td.sha256.hex()
            ));
        }
        lines.extend(dev_lines.iter().cloned());
        for (td, _) in &inline_payloads {
            lines.push(format!(
                "provenance {} amax-div-outer-scale-denom synthetic",
                td.name
            ));
        }
        for desc in &manifest.device_tensors {
            lines.push(format!("provenance {} copy {}", desc.name, desc.name));
        }
        lines.push("end".to_owned());
        let candidate = lines.join("\n") + "\n";

        let mut cursor = candidate.len().next_multiple_of(256);
        let mut next_offsets = Vec::with_capacity(inline_payloads.len());
        for (_, payload) in &inline_payloads {
            next_offsets.push(cursor);
            cursor = (cursor + payload.len()).next_multiple_of(256);
        }
        if next_offsets == offsets && cursor == file_bytes {
            break candidate;
        }
        offsets = next_offsets;
        file_bytes = cursor;
    };

    let mut out = vec![0u8; file_bytes];
    out[..header_str.len()].copy_from_slice(header_str.as_bytes());
    for (idx, (_, payload)) in inline_payloads.iter().enumerate() {
        out[offsets[idx]..offsets[idx] + payload.len()].copy_from_slice(payload);
    }
    (out, shard_bytes, range_map)
}

#[test]
fn parallel_avx2_preverify_shares_dp2_cache_releases_arcs_and_reports_exact_corrupt_tensor() {
    let ctx = mock_context();
    let dir = TempDir::new("ik6-preverify");
    let kdirs = write_mock_kernel_packs(&dir.0, false);
    let (pkg_bytes, base_shard, range_map) = build_distinct_range_inkling2_package(&dir.0);
    let pkg = ExecutionPackage::parse(&pkg_bytes)
        .unwrap()
        .validate()
        .unwrap();
    let shard_path = dir.0.join("model-00001-of-00001.safetensors");

    // 1. Pre-verify once and share across 2 replicas (`DP=2`), verifying both replicas
    //    release `options.verified_ranges` and `options.host_tensors` after load completes.
    let shared_ht = Arc::new(
        HostTensors::open_with_device(
            &pkg.manifest().host_tensors,
            &pkg.manifest().device_tensors,
            &dir.0,
        )
        .unwrap(),
    );
    let shared_verified = Arc::new(shared_ht.preverify_device_ranges(None).unwrap());
    assert_eq!(shared_verified.len(), pkg.manifest().device_tensors.len());

    let mut opts0 = mock_options(&dir.0);
    opts0.host_tensors = Some(Arc::clone(&shared_ht));
    opts0.verified_ranges = Some(Arc::clone(&shared_verified));
    opts0.defer_page_cache_drop = true;
    let exec0 = Inkling2Executor::load(&ctx, &pkg, &kdirs, opts0).unwrap();

    let mut opts1 = mock_options(&dir.0);
    opts1.host_tensors = Some(Arc::clone(&shared_ht));
    opts1.verified_ranges = Some(Arc::clone(&shared_verified));
    opts1.defer_page_cache_drop = true;
    let exec1 = Inkling2Executor::load(&ctx, &pkg, &kdirs, opts1).unwrap();

    assert!(exec0.options().verified_ranges.is_none());
    assert!(exec1.options().verified_ranges.is_none());
    assert_eq!(
        Arc::strong_count(&shared_verified),
        1,
        "loaded executors must drop verified_ranges Arcs so steady-state retains zero metadata"
    );
    drop(exec0);
    drop(exec1);
    drop(shared_ht);

    // 2. Flipping 1 bit in any tensor across embed, host bf16, host f32, or equal-length
    //    AVX2-batched device projections reports the exact `HashMismatch(tensor_name)`.
    for target_tensor in [
        "model.llm.embed.weight",
        "model.llm.embed_norm.weight",
        "model.llm.middle_cycle_cross_pass_queries",
        "model.llm.layers.13.mlp.experts.w13_weight",
        "model.llm.layers.21.mlp.experts.w13_weight",
    ] {
        let &(off, len) = range_map.get(target_tensor).unwrap();
        let mut mutated = base_shard.clone();
        mutated[off + len / 2] ^= 0x04;
        std::fs::write(&shard_path, &mutated).unwrap();

        let err = Inkling2Executor::load(&ctx, &pkg, &kdirs, mock_options(&dir.0))
            .err()
            .unwrap();
        assert!(
            matches!(
                err,
                ExecutorError::Package(PackageError::HashMismatch(ref name)) if name == target_tensor
            ),
            "expected HashMismatch({target_tensor}), got {err:?}"
        );
    }

    // 3. Corrupting two layers simultaneously still deterministically reports the earlier
    //    tensor in canonical load order (`layers.4` before `layers.19`).
    let mut two_corrupt = base_shard.clone();
    let &(off4, _) = range_map
        .get("model.llm.layers.4.mlp.experts.w13_weight")
        .unwrap();
    let &(off19, _) = range_map
        .get("model.llm.layers.19.mlp.experts.w13_weight")
        .unwrap();
    two_corrupt[off4 + 7] ^= 0x01;
    two_corrupt[off19 + 7] ^= 0x01;
    std::fs::write(&shard_path, &two_corrupt).unwrap();
    let err = Inkling2Executor::load(&ctx, &pkg, &kdirs, mock_options(&dir.0))
        .err()
        .unwrap();
    assert!(
        matches!(
            err,
            ExecutorError::Package(PackageError::HashMismatch(ref name))
                if name == "model.llm.layers.4.mlp.experts.w13_weight"
        ),
        "expected deterministic HashMismatch on layers.4, got {err:?}"
    );
}

/// Builds a synthetic `sm80-exec/v3` `inkling2_dspark` reference package with distinct
/// non-overlapping slices in `mtp.safetensors` so per-tensor corruption is attributable.
fn build_distinct_range_dspark_package(
    checkpoint_dir: &Path,
) -> (Vec<u8>, Vec<u8>, HashMap<String, (usize, usize)>) {
    use crate::executor::dspark::{
        DSPARK_BLOCK_SIZE, DSPARK_HEAD_DIM, DSPARK_HIDDEN_SIZE, DSPARK_INTERMEDIATE_SIZE,
        DSPARK_KV_DIM, DSPARK_MARKOV_RANK, DSPARK_NUM_KV_HEADS, DSPARK_NUM_LAYERS, DSPARK_NUM_TAPS,
        DSPARK_Q_DIM, DSPARK_SLIDING_WINDOW, DSPARK_VOCAB_SIZE,
    };

    const SHARD: &str = "mtp.safetensors";
    let h = DSPARK_HIDDEN_SIZE as u64;
    let q = DSPARK_Q_DIM as u64;
    let kv = DSPARK_KV_DIM as u64;
    let inter = DSPARK_INTERMEDIATE_SIZE as u64;
    let hd = DSPARK_HEAD_DIM as u64;
    let rank = DSPARK_MARKOV_RANK as u64;
    let rnn_out = 3 * rank;
    let rnn_in = 2 * rank + 2 * h;

    let mut tensors: Vec<(String, Vec<u64>)> = Vec::with_capacity(54);
    tensors.push((
        "fuse_weight".to_owned(),
        vec![(DSPARK_NUM_LAYERS + 1) as u64, DSPARK_NUM_TAPS as u64],
    ));
    tensors.push(("mask_embed".to_owned(), vec![h]));
    tensors.push(("norm.weight".to_owned(), vec![h]));
    for l in 0..DSPARK_NUM_LAYERS {
        let p = format!("layers.{l}");
        tensors.push((format!("{p}.dflare_norm.weight"), vec![h]));
        tensors.push((format!("{p}.input_layernorm.weight"), vec![h]));
        tensors.push((format!("{p}.post_attention_layernorm.weight"), vec![h]));
        tensors.push((format!("{p}.self_attn.q_proj.weight"), vec![q, h]));
        tensors.push((format!("{p}.self_attn.k_proj.weight"), vec![kv, h]));
        tensors.push((format!("{p}.self_attn.v_proj.weight"), vec![kv, h]));
        tensors.push((format!("{p}.self_attn.k_proj_ctx.weight"), vec![kv, h]));
        tensors.push((format!("{p}.self_attn.v_proj_ctx.weight"), vec![kv, h]));
        tensors.push((format!("{p}.self_attn.o_proj.weight"), vec![h, q]));
        tensors.push((format!("{p}.self_attn.q_norm.weight"), vec![hd]));
        tensors.push((format!("{p}.self_attn.k_norm.weight"), vec![hd]));
        tensors.push((format!("{p}.self_attn.k_norm_ctx.weight"), vec![hd]));
        tensors.push((format!("{p}.mlp.gate_proj.weight"), vec![inter, h]));
        tensors.push((format!("{p}.mlp.up_proj.weight"), vec![inter, h]));
        tensors.push((format!("{p}.mlp.down_proj.weight"), vec![h, inter]));
    }
    tensors.push(("markov_head.dflare_norm.weight".to_owned(), vec![h]));
    tensors.push((
        "markov_head.markov_w1.weight".to_owned(),
        vec![DSPARK_VOCAB_SIZE as u64, rank],
    ));
    tensors.push((
        "markov_head.rnn_proj.weight".to_owned(),
        vec![rnn_out, rnn_in],
    ));
    tensors.push(("markov_head.rnn_proj.bias".to_owned(), vec![rnn_out]));
    tensors.push(("markov_head.hidden_out.weight".to_owned(), vec![h, rank]));
    tensors.push(("markov_head.hidden_out.bias".to_owned(), vec![h]));

    let mut range_map: HashMap<String, (usize, usize)> = HashMap::new();
    let mut shard_bytes: Vec<u8> = Vec::new();
    let mut dev_lines: Vec<String> = Vec::new();
    for (idx, (name, shape)) in tensors.iter().enumerate() {
        let total_bytes: u64 = shape.iter().product::<u64>() * 2;
        let range_len = total_bytes.min(256) as usize;
        let zero_tail = total_bytes - range_len as u64;
        let offset = shard_bytes.len();
        for b in 0..range_len {
            let v = (((idx + 1).wrapping_mul(97) ^ b.wrapping_mul(23) ^ 0x5c) & 0xff) as u8;
            shard_bytes.push(v);
        }
        let digest = sha256(&shard_bytes[offset..offset + range_len]).hex();
        range_map.insert(name.clone(), (offset, range_len));
        let shape_s = shape
            .iter()
            .map(|d| d.to_string())
            .collect::<Vec<_>>()
            .join(",");
        dev_lines.push(format!(
            "device_tensor {name} bf16 {shape_s} row-major 1 {zero_tail}"
        ));
        dev_lines.push(format!(
            "device_range {name} {SHARD} {offset} {range_len} {digest}"
        ));
    }
    std::fs::write(checkpoint_dir.join(SHARD), &shard_bytes).unwrap();

    let zero_sha = "0".repeat(64);
    let mut total = 0_u64;
    let pkg_bytes = loop {
        let mut lines = vec![
            "sm80-exec/v3".to_owned(),
            "model thinkingmachines/Inkling-2-Mini".to_owned(),
            format!("config_sha256 {zero_sha}"),
            format!("checkpoint {SHARD} {zero_sha}"),
            format!("kernel inkling_attn_cuda v1 {zero_sha}"),
            format!("kernel inkling_ops_cuda v1 {zero_sha}"),
            "exporter export_inkling2.py v3".to_owned(),
            format!(
                "shape inkling2_dspark layers {DSPARK_NUM_LAYERS} block {DSPARK_BLOCK_SIZE} batch 1..32"
            ),
            "alignment 256".to_owned(),
            format!("file_bytes {total}"),
            format!(
                "state dspark_swa_key bf16 2,{DSPARK_SLIDING_WINDOW},{DSPARK_NUM_KV_HEADS},{DSPARK_HEAD_DIM} row-major"
            ),
            format!(
                "state dspark_swa_value bf16 2,{DSPARK_SLIDING_WINDOW},{DSPARK_NUM_KV_HEADS},{DSPARK_HEAD_DIM} row-major"
            ),
            format!(
                "state dspark_global_key bf16 1,8192,{DSPARK_NUM_KV_HEADS},{DSPARK_HEAD_DIM} row-major"
            ),
            format!(
                "state dspark_global_value bf16 1,8192,{DSPARK_NUM_KV_HEADS},{DSPARK_HEAD_DIM} row-major"
            ),
            "state position i64 1 row-major".to_owned(),
            "tolerance layer_output 0.02 0.02".to_owned(),
            "tolerance logits 0.05 0.05".to_owned(),
            "tensor_count 0".to_owned(),
        ];
        lines.extend(dev_lines.iter().cloned());
        for (name, _) in &tensors {
            lines.push(format!("provenance {name} copy {name}"));
        }
        lines.push("end".to_owned());
        let header = lines.join("\n") + "\n";
        let next = (header.len() as u64).next_multiple_of(256);
        if next == total {
            let mut bytes = header.into_bytes();
            bytes.resize(total as usize, 0);
            break bytes;
        }
        total = next;
    };
    (pkg_bytes, shard_bytes, range_map)
}

#[test]
fn verified_ranges_detects_post_preverify_file_replacement_and_in_place_mtime_restored_edits() {
    use crate::executor::DraftVocab;
    use crate::executor::dspark::{DSparkDrafter, DSparkKernelDirs, DSparkOptions, DSparkUnembed};
    use std::os::unix::fs::FileExt;
    use std::time::Duration;

    let ctx = mock_context();
    let dir = TempDir::new("ik6-invalidation");
    let kdirs = write_mock_kernel_packs_with_dspark(&dir.0);
    let (pkg_bytes, base_shard, range_map) = build_distinct_range_inkling2_package(&dir.0);
    let pkg = ExecutionPackage::parse(&pkg_bytes)
        .unwrap()
        .validate()
        .unwrap();
    let shard_path = dir.0.join("model-00001-of-00001.safetensors");

    let ht_initial = Arc::new(
        HostTensors::open_with_device(
            &pkg.manifest().host_tensors,
            &pkg.manifest().device_tensors,
            &dir.0,
        )
        .unwrap(),
    );
    let preverified = Arc::new(ht_initial.preverify_device_ranges(None).unwrap());

    // 1. Atomically replace backing file on disk (new inode) with 1-bit flip in layers.7.wq_du,
    //    then load with `verified_ranges = Some(preverified)`: FileIdentity misses and fallback
    //    re-hash catches the exact corrupted tensor!
    let &(wq_off, _) = range_map
        .get("model.llm.layers.7.attn.wq_du.weight")
        .unwrap();
    let mut replaced = base_shard.clone();
    replaced[wq_off + 19] ^= 0x20;
    let tmp_path = dir.0.join("model.safetensors.tmp");
    std::fs::write(&tmp_path, &replaced).unwrap();
    std::fs::rename(&tmp_path, &shard_path).unwrap();

    let mut opts_replaced = mock_options(&dir.0);
    opts_replaced.verified_ranges = Some(Arc::clone(&preverified));
    let err_replaced = Inkling2Executor::load(&ctx, &pkg, &kdirs, opts_replaced)
        .err()
        .unwrap();
    assert!(
        matches!(
            err_replaced,
            ExecutorError::Package(PackageError::HashMismatch(ref name))
                if name == "model.llm.layers.7.attn.wq_du.weight"
        ),
        "expected HashMismatch after atomic file replace, got {err_replaced:?}"
    );

    // 2. Restore clean file, pre-verify on a live open `HostTensors`, then overwrite BOTH
    //    `model.llm.embed.weight` (standalone `load_embed_source` path) AND a regular uploaded
    //    device tensor (`model.llm.layers.11.attn.wq_du.weight`, `verify_and_read_range` path)
    //    IN PLACE while restoring the exact original `mtime` (`f.set_modified(orig_mtime)`):
    //    `VerifiedDeviceRanges::get_for_source` returns `None` (Unix `ctime`/`ctime_nsec`
    //    changed) and `Inkling2Executor::load` rejects with `PackageError::HashMismatch`.
    for target_tensor in [
        "model.llm.embed.weight",
        "model.llm.layers.11.attn.wq_du.weight",
    ] {
        std::fs::write(&shard_path, &base_shard).unwrap();
        let ht_live = Arc::new(
            HostTensors::open_with_device(
                &pkg.manifest().host_tensors,
                &pkg.manifest().device_tensors,
                &dir.0,
            )
            .unwrap(),
        );
        let verified_live = Arc::new(ht_live.preverify_device_ranges(None).unwrap());
        let (_, sources_before) = ht_live.device(target_tensor).unwrap();
        assert!(verified_live.get_for_source(&sources_before[0]).is_some());

        let &(off, _) = range_map.get(target_tensor).unwrap();
        std::thread::sleep(Duration::from_millis(20));
        {
            let f = std::fs::OpenOptions::new()
                .write(true)
                .open(&shard_path)
                .unwrap();
            let orig_mtime = f.metadata().unwrap().modified().unwrap();
            f.write_all_at(&[base_shard[off + 3] ^ 0x01], (off + 3) as u64)
                .unwrap();
            f.set_modified(orig_mtime).unwrap();
            assert_eq!(
                f.metadata().unwrap().modified().unwrap(),
                orig_mtime,
                "test setup must restore exact original mtime"
            );
        }
        let (_, sources_after) = ht_live.device(target_tensor).unwrap();
        assert_eq!(
            verified_live.get_for_source(&sources_after[0]),
            None,
            "VerifiedDeviceRanges must miss after in-place overwrite + mtime restore for {target_tensor}"
        );

        let mut opts_live = mock_options(&dir.0);
        opts_live.host_tensors = Some(ht_live);
        opts_live.verified_ranges = Some(verified_live);
        let err_live = Inkling2Executor::load(&ctx, &pkg, &kdirs, opts_live)
            .err()
            .unwrap();
        assert!(
            matches!(
                err_live,
                ExecutorError::Package(PackageError::HashMismatch(ref name))
                    if name == target_tensor
            ),
            "expected HashMismatch({target_tensor}) after mtime-restored edit, got {err_live:?}"
        );
    }

    // 3. Same in-place byte overwrite + `orig_mtime` restoration on `mtp.safetensors` for
    //    `DSparkDrafter::load` with live `Arc<HostTensors>` + `Arc<VerifiedDeviceRanges>`:
    //    `get_for_source` returns `None` and `DSparkDrafter::load` catches `HashMismatch`.
    let (dspark_pkg_bytes, dspark_base_shard, dspark_range_map) =
        build_distinct_range_dspark_package(&dir.0);
    let dspark_pkg = ExecutionPackage::parse(&dspark_pkg_bytes)
        .unwrap()
        .validate()
        .unwrap();
    let mtp_path = dir.0.join("mtp.safetensors");
    let dspark_ht = Arc::new(
        HostTensors::open_with_device(
            &dspark_pkg.manifest().host_tensors,
            &dspark_pkg.manifest().device_tensors,
            &dir.0,
        )
        .unwrap(),
    );
    let dspark_verified = Arc::new(dspark_ht.preverify_device_ranges(None).unwrap());
    let dspark_target_tensor = "layers.1.self_attn.q_proj.weight";
    let (_, dspark_src_before) = dspark_ht.device(dspark_target_tensor).unwrap();
    assert!(
        dspark_verified
            .get_for_source(&dspark_src_before[0])
            .is_some()
    );

    let &(d_off, _) = dspark_range_map.get(dspark_target_tensor).unwrap();
    std::thread::sleep(Duration::from_millis(20));
    {
        let f = std::fs::OpenOptions::new()
            .write(true)
            .open(&mtp_path)
            .unwrap();
        let orig_mtime = f.metadata().unwrap().modified().unwrap();
        f.write_all_at(&[dspark_base_shard[d_off + 5] ^ 0x40], (d_off + 5) as u64)
            .unwrap();
        f.set_modified(orig_mtime).unwrap();
        assert_eq!(f.metadata().unwrap().modified().unwrap(), orig_mtime);
    }
    let (_, dspark_src_after) = dspark_ht.device(dspark_target_tensor).unwrap();
    assert_eq!(
        dspark_verified.get_for_source(&dspark_src_after[0]),
        None,
        "DSpark VerifiedDeviceRanges must miss after in-place overwrite + mtime restore"
    );

    let dspark_dirs = DSparkKernelDirs {
        attn_dir: kdirs.inkling_attn_cuda.clone(),
        ops_dir: kdirs.inkling_ops_cuda.clone(),
    };
    let vocab = Arc::new(DraftVocab::new((0..64).collect()).unwrap());
    let unembed_dummy = vec![0u16; VOCAB_SIZE * HIDDEN_SIZE];
    let dspark_err = match DSparkDrafter::load(
        &ctx,
        &dspark_pkg,
        &dspark_dirs,
        DSparkUnembed {
            host_bf16: &unembed_dummy,
            shared_device: None,
        },
        DSparkOptions {
            max_slots: 2,
            max_context: 128,
            max_batch: 2,
            max_drafts: 3,
            draft_vocab: Some(vocab),
            host_tensors: Some(dspark_ht),
            verified_ranges: Some(dspark_verified),
            max_absorb_tokens: 64,
            cublas_workspace_bytes: 1 << 20,
            mock_cublas: true,
            ..DSparkOptions::default()
        },
    ) {
        Ok(_) => panic!("expected DSparkDrafter::load HashMismatch after mtime-restored edit"),
        Err(err) => err,
    };
    assert!(
        matches!(
            dspark_err,
            ExecutorError::Package(PackageError::HashMismatch(ref name))
                if name == dspark_target_tensor
        ),
        "expected HashMismatch({dspark_target_tensor}), got {dspark_err:?}"
    );
}

#[test]
fn inkling2_rejects_forced_m8_with_m16_enabled() {
    let ctx = mock_context();
    let dir = TempDir::new("inkling2-forced-m8");
    let mut dirs = write_mock_kernel_packs(&dir.0, true);
    append_wave2_moe(&dirs);
    dirs.marlin_moe_fast_config = Some("marlin_nvfp4_fast_m8_k64_n128_t128_s3".to_owned());
    let pkg_bytes = build_synthetic_inkling2_package(&dir.0);
    let pkg = ExecutionPackage::parse(&pkg_bytes)
        .unwrap()
        .validate()
        .unwrap();
    let options = Inkling2ExecutorOptions {
        marlin_m16_moe: true,
        ..mock_options(&dir.0)
    };
    assert!(matches!(
        Inkling2Executor::load(&ctx, &pkg, &dirs, options),
        Err(ExecutorError::Manifest(msg)) if msg.contains("forces M8")
    ));
}

#[test]
fn inkling2_rejects_dynamic_shared_memory_on_e128_alignment_kernels() {
    let ctx = mock_context();
    let dir = TempDir::new("inkling2-align-smem");
    let dirs = write_mock_kernel_packs(&dir.0, false);
    append_wave2_moe(&dirs);
    let path = dirs.inkling_moe_cuda.join("manifest.json");
    let valid: serde_json::Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    for name in ["marlin_moe_align8_e128_k8", "marlin_moe_align16_e128_k8"] {
        let mut malformed = valid.clone();
        let kernel = malformed["kernels"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|spec| spec["name"] == name)
            .unwrap();
        kernel["shared_memory_bytes"] = 4.into();
        std::fs::write(&path, malformed.to_string()).unwrap();
        let err = Inkling2Kernels::load(&ctx, &dirs, &Default::default())
            .err()
            .expect("malformed alignment manifest");
        assert!(
            matches!(err, ExecutorError::Manifest(ref msg) if msg.contains(name)),
            "{err}"
        );
    }
}

#[test]
fn wave2_packs_preserve_default_marlin_selection_and_opt_in_to_e128() {
    let ctx = mock_context();
    let dir = TempDir::new("wave2-moe");
    let dirs = write_mock_kernel_packs(&dir.0, true);
    let baseline = Inkling2Kernels::load(&ctx, &dirs, &Default::default()).unwrap();
    assert!(!baseline.has_m16_moe());
    append_wave2_moe(&dirs);
    let wave2 = Inkling2Kernels::load(&ctx, &dirs, &Default::default()).unwrap();
    assert!(wave2.has_m16_moe());
    for (m, n, k, top_k) in [
        (1, 2304, 2304, 8),
        (32, 2304, 2304, 8),
        (256, 2304, 1152, 1),
    ] {
        let a = baseline
            .select_mxfp8(m, n, k, top_k, false, 8, false, false)
            .unwrap();
        let b = wave2
            .select_mxfp8(m, n, k, top_k, false, 8, false, false)
            .unwrap();
        assert_eq!(
            (&a.spec.name, a.grid, a.shared_memory),
            (&b.spec.name, b.grid, b.shared_memory)
        );
        let a = baseline
            .select_nvfp4(m, n, k, top_k, false, false, 8, false)
            .unwrap();
        let b = wave2
            .select_nvfp4(m, n, k, top_k, false, false, 8, false)
            .unwrap();
        assert_eq!(
            (&a.spec.name, a.grid, a.shared_memory),
            (&b.spec.name, b.grid, b.shared_memory)
        );
        for block in [8, 16] {
            let selected = wave2
                .select_mxfp8(m, n, k, top_k, true, block, false, false)
                .unwrap();
            assert_eq!(
                selected.spec.name,
                format!("marlin_mxfp8_m{block}_k64_n256_t128_s3")
            );
            assert_eq!(selected.shared_memory, mxfp8_cache_size(64, 256, 3, block));
            assert!(selected.grid <= (wave2.sms() as u32 * 3).min((m * top_k).min(128) * 9));
        }
    }
}

#[test]
fn wave2_dispatches_fast_ops_grouped_attention_and_m16_at_the_requested_shapes() {
    let ctx = mock_context();
    let dir = TempDir::new("wave2-target");
    let dirs = write_mock_kernel_packs(&dir.0, true);
    let pkg_bytes = build_synthetic_inkling2_package(&dir.0);
    let pkg = ExecutionPackage::parse(&pkg_bytes)
        .unwrap()
        .validate()
        .unwrap();
    for (opts, missing) in [
        (
            Inkling2ExecutorOptions {
                fast_ops: true,
                ..mock_options(&dir.0)
            },
            "--inkling-fast-ops",
        ),
        (
            Inkling2ExecutorOptions {
                prefill_bm20_attn: true,
                ..mock_options(&dir.0)
            },
            "--inkling-prefill-bm20",
        ),
        (
            Inkling2ExecutorOptions {
                verify_bm5_attn: true,
                ..mock_options(&dir.0)
            },
            "--inkling-verify-bm5",
        ),
        (
            Inkling2ExecutorOptions {
                marlin_m16_moe: true,
                ..mock_options(&dir.0)
            },
            "--inkling-moe-m16",
        ),
    ] {
        assert!(matches!(Inkling2Executor::load(&ctx, &pkg, &dirs, opts),
            Err(ExecutorError::Manifest(msg)) if msg.contains(missing)));
    }
    append_ik3_optional_ops(&dirs);
    append_wave2_ops(&dirs);
    append_bm5_optional_attn(&dirs);
    append_bm20_optional_attn(&dirs);
    append_wave2_moe(&dirs);

    let options = Inkling2ExecutorOptions {
        max_step_tokens: 256,
        cuda_graph: true,
        full_graph_buckets: true,
        fused_projections: true,
        fast_ops: true,
        prefill_bm20_attn: true,
        verify_bm5_attn: true,
        marlin_m16_moe: true,
        ..mock_options(&dir.0)
    };
    let attn_manifest = dirs.inkling_attn_cuda.join("manifest.json");
    let rebuilt_manifest = std::fs::read(&attn_manifest).unwrap();
    let mut legacy_manifest: serde_json::Value = serde_json::from_slice(&rebuilt_manifest).unwrap();
    let prep = legacy_manifest["kernels"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|spec| spec["name"] == "inkling_qkv_prep_cuda")
        .unwrap();
    prep["constexprs"]
        .as_object_mut()
        .unwrap()
        .remove("SWA_RING_USES_SLOT_STRIDE");
    std::fs::write(&attn_manifest, legacy_manifest.to_string()).unwrap();
    assert!(matches!(
        Inkling2Executor::load(&ctx, &pkg, &dirs, options.clone()),
        Err(ExecutorError::Manifest(msg)) if msg.contains("rebuild inkling_attn_cuda")
            && msg.contains("inkling_qkv_prep_cuda")
    ));
    let mut control = Inkling2Executor::load(
        &ctx,
        &pkg,
        &dirs,
        Inkling2ExecutorOptions {
            fast_ops: false,
            prefill_bm20_attn: false,
            verify_bm5_attn: false,
            marlin_m16_moe: false,
            ..options.clone()
        },
    )
    .unwrap();
    std::fs::write(&attn_manifest, rebuilt_manifest).unwrap();
    let mut exec = Inkling2Executor::load(&ctx, &pkg, &dirs, options).unwrap();
    assert_eq!(exec.scratch.sorted_token_ids.len(), 4096);
    assert_eq!(exec.scratch.expert_ids.len(), 528);
    assert_eq!(
        weight_buffer_bytes(&exec.weights) - weight_buffer_bytes(&control.weights),
        4 * 3 * HIDDEN_SIZE * 2
    );

    let ctl = control.admit().unwrap();
    let req = exec.admit().unwrap();
    mock::clear_launches();
    blas_mock::clear_calls();
    control
        .step(&[Inkling2StepRequest {
            request: ctl,
            token_ids: vec![1],
        }])
        .unwrap();
    let control_launches = mock::launches();
    let ctl_launches = control_launches.len();
    assert!(control_launches.iter().any(|launch| {
        launch.name == "inkling_swa_attn_cuda" && launch.arguments[10..12] == [1024, 1024]
    }));
    let n_gemms = || {
        blas_mock::calls()
            .iter()
            .filter(|c| matches!(c, blas_mock::Call::Matmul { .. }))
            .count()
    };
    let ctl_gemms = n_gemms();

    mock::clear_launches();
    blas_mock::clear_calls();
    exec.step(&[Inkling2StepRequest {
        request: req,
        token_ids: vec![1],
    }])
    .unwrap();
    let launches = mock::launches();
    assert!(launches.len() < ctl_launches);
    assert!(launches.iter().any(|launch| {
        launch.name == "inkling_qkv_prep_cuda" && launch.arguments[12..15] == [1280, 1024, 1]
    }));
    assert!(launches.iter().any(|launch| {
        launch.name == "inkling_swa_attn_cuda" && launch.arguments[10..12] == [1280, 1024]
    }));
    assert_eq!(ctl_gemms - n_gemms(), 2 * NUM_GLOBAL_VISITS);
    assert!(
        launches
            .iter()
            .any(|l| l.name == "attn_residual_rmsnorm_bf16_cuda")
    );
    assert!(launches.iter().any(|l| l.name == "attn_residual_fast_cuda"));
    assert!(!launches.iter().any(|l| l.name == "attn_residual_cuda"));
    assert!(
        !launches
            .iter()
            .any(|l| l.name == "marlin_moe_align16_e128_k8")
    );

    mock::clear_launches();
    exec.step(&[Inkling2StepRequest {
        request: req,
        token_ids: vec![1; 32],
    }])
    .unwrap();
    let count = |name: &str, grid| {
        mock::launches()
            .iter()
            .filter(|l| l.name == name && l.grid == grid)
            .count()
    };
    assert_eq!(
        count("inkling_swa_prefill_bm20_cuda", [2, 8, 1]),
        NUM_SWA_VISITS
    );
    assert!(mock::launches().iter().any(|launch| {
        launch.name == "inkling_swa_prefill_bm20_cuda" && launch.arguments[12..14] == [1280, 1024]
    }));
    assert_eq!(
        &exec
            .scratch
            .group_lens_host
            .as_ref()
            .unwrap()
            .as_slice()
            .unwrap()[..2],
        &[20, 12]
    );
    assert_eq!(
        count("sconv4_advance_state_cuda", [1, 4, 1]),
        NUM_VISITS * 2
    );
    assert_eq!(
        count("sconv4_advance_state_cuda", [1, 9, 1]),
        NUM_VISITS * 2
    );
    assert_eq!(
        count("static_sconv4_par_cuda", [32, 4, 1]),
        NUM_SWA_VISITS * 2
    );
    assert_eq!(
        count("dynamic_sconv4_par_cuda", [32, 4, 1]),
        NUM_GLOBAL_VISITS * 2
    );
    assert_eq!(
        count("static_sconv4_epilogue_par_cuda", [32, 9, 1]),
        NUM_VISITS * 2
    );
    assert_eq!(count("marlin_moe_align16_e128_k8", [1, 1, 1]), NUM_VISITS);

    mock::clear_launches();
    exec.step_verify(&[Inkling2StepRequest {
        request: req,
        token_ids: vec![1; 8],
    }])
    .unwrap();
    assert_eq!(
        count("inkling_swa_prefill_bm5_cuda", [2, 8, 1]),
        NUM_SWA_VISITS
    );
    assert_eq!(
        &exec
            .scratch
            .group_lens_host
            .as_ref()
            .unwrap()
            .as_slice()
            .unwrap()[..2],
        &[5, 3]
    );
    assert!(
        !mock::launches()
            .iter()
            .any(|l| l.name == "sconv4_advance_state_cuda")
    );

    assert_eq!(exec.graph_bucket_count(), 3);
    for (m, width, groups) in [(1, 0, 0), (8, 5, 2), (32, 20, 2)] {
        assert!(
            exec.graphs
                .keys()
                .any(|key| key.m == m && key.group_width == width && key.num_groups == groups)
        );
    }

    mock::clear_launches();
    exec.commit(&[(req, 2)]).unwrap();
    assert_eq!(count("sconv4_commit_batched_cuda", [1, 9, 192]), 1);
    assert!(
        !mock::launches()
            .iter()
            .any(|l| l.name == "sconv4_commit_cuda")
    );
}

#[test]
fn inkling2_wave3_selects_fused_and_unfused_w13_tiles() {
    let ctx = mock_context();
    let dir = TempDir::new("wave3-selection");
    let dirs = write_mock_kernel_packs(&dir.0, true);
    append_wave3_moe(&dirs);
    let wave3 = Inkling2Kernels::load(&ctx, &dirs, &Default::default()).unwrap();
    assert!(wave3.has_moe_fused_swiglu(false));
    assert!(wave3.has_moe_fused_swiglu(true));
    for m in 1..=256 {
        for block in [8, 16] {
            for e128 in [false, true] {
                for fused in [false, true] {
                    for selected in [
                        wave3.select_nvfp4(m, 2304, 2304, 8, false, e128, block, fused),
                        wave3.select_mxfp8(m, 2304, 2304, 8, e128, block, fused, false),
                    ] {
                        let selected = selected.unwrap();
                        assert_eq!(selected.spec.name.ends_with("_swiglu"), fused);
                        assert_eq!(selected.spec.constexprs["MOE_BLOCK_SIZE"], block);
                        assert!(selected.grid > 0);
                    }
                }
            }
        }
        if m <= 8 {
            // Default `e128_select = false, moe_block_size = 8` preserves Wave-3 4-stage MXFP8
            // selection so greedy MTP ties stay bit-identical; `e128_select = true` selects `s3`.
            let default_sel = wave3
                .select_mxfp8(m, 2304, 2304, 8, false, 8, true, false)
                .unwrap();
            assert_eq!(
                default_sel.spec.name,
                "marlin_mxfp8_m8_k64_n128_t128_swiglu"
            );
            let e128_sel = wave3
                .select_mxfp8(m, 2304, 2304, 8, true, 8, true, false)
                .unwrap();
            assert_eq!(
                e128_sel.spec.name,
                "marlin_mxfp8_m8_k64_n256_t128_s3_swiglu"
            );
        }
    }

    // With `e128_select = true`, removing `m8_n128_s3` still selects `m8_n256_s3` for compatible
    // N=2304 and falls back to 4-stage `m8_n128` when N=128 is not divisible by 256.
    let moe_manifest = dirs.inkling_moe_cuda.join("manifest.json");
    let mut partial: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&moe_manifest).unwrap()).unwrap();
    partial["kernels"]
        .as_array_mut()
        .unwrap()
        .retain(|spec| spec["name"] != "marlin_mxfp8_m8_k64_n128_t128_s3");
    std::fs::write(&moe_manifest, partial.to_string()).unwrap();
    let partial_kernels = Inkling2Kernels::load(&ctx, &dirs, &Default::default()).unwrap();
    assert_eq!(
        partial_kernels
            .select_mxfp8(1, 2304, 2304, 8, true, 8, false, false)
            .unwrap()
            .spec
            .name,
        "marlin_mxfp8_m8_k64_n256_t128_s3"
    );
    assert_eq!(
        partial_kernels
            .select_mxfp8(1, 128, 2304, 8, true, 8, false, false)
            .unwrap()
            .spec
            .name,
        "marlin_mxfp8_m8_k128_n128_t256"
    );
}

#[test]
fn inkling2_wave3_moe_fusions_dispatch_only_on_eligible_gemms_and_rows() {
    use crate::cuda::ffi::mock::LaunchRecord;

    let ctx = mock_context();
    let dir = TempDir::new("wave3-moe");
    let mut dirs = write_mock_kernel_packs(&dir.0, true);
    append_wave3_moe(&dirs);
    let pkg_bytes = build_synthetic_inkling2_package(&dir.0);
    let pkg = ExecutionPackage::parse(&pkg_bytes)
        .unwrap()
        .validate()
        .unwrap();
    let opts = Inkling2ExecutorOptions {
        max_step_tokens: 256,
        marlin_m16_moe: true,
        ..mock_options(&dir.0)
    };
    let step = |exec: &mut Inkling2Executor<'_>, req, m| {
        mock::clear_launches();
        exec.step(&[Inkling2StepRequest {
            request: req,
            token_ids: vec![1; m],
        }])
        .unwrap();
        mock::launches()
    };
    let count =
        |launches: &[LaunchRecord], name: &str| launches.iter().filter(|l| l.name == name).count();

    let mut baseline = Inkling2Executor::load(&ctx, &pkg, &dirs, opts.clone()).unwrap();
    let req = baseline.admit().unwrap();
    assert!(baseline.scratch.moe_swiglu_caps_f32.is_none());
    let baseline_16 = step(&mut baseline, req, 16);
    let baseline_8 = step(&mut baseline, req, 8);
    let baseline_9 = step(&mut baseline, req, 9);
    let baseline_vram = baseline.vram_footprint();
    drop(baseline);

    let mut swiglu = Inkling2Executor::load(
        &ctx,
        &pkg,
        &dirs,
        Inkling2ExecutorOptions {
            moe_fused_swiglu: true,
            ..opts.clone()
        },
    )
    .unwrap();
    assert_eq!(
        swiglu.vram_footprint().scratch_bytes,
        baseline_vram.scratch_bytes + 8
    );
    assert_eq!(
        swiglu.vram_footprint().total_bytes,
        baseline_vram.total_bytes + 8
    );
    let caps = swiglu.scratch.moe_swiglu_caps_f32.as_ref().unwrap();
    assert_eq!(caps.len(), 2);
    let caps_ptr = caps.raw_address();
    assert!(
        mock::uploads()
            .iter()
            .any(|upload| upload.destination == caps_ptr && upload.bytes == 8)
    );
    let act_ptr = swiglu.scratch.moe_act_bf16.raw_address();
    let dummy_ptr = swiglu.scratch.dummy_f32.raw_address();
    let req = swiglu.admit().unwrap();
    let launches = step(&mut swiglu, req, 16);
    assert_eq!(baseline_16.len() - launches.len(), NUM_VISITS);
    assert_eq!(count(&launches, "softcapped_swiglu_interleaved_cuda"), 0);
    let gemms: Vec<_> = launches
        .iter()
        .filter(|l| {
            l.name.starts_with("marlin_nvfp4_fast_") || l.name.starts_with("marlin_mxfp8_m")
        })
        .collect();
    assert_eq!(gemms.len(), 2 * NUM_VISITS);
    assert!(
        gemms
            .iter()
            .any(|l| l.name.starts_with("marlin_nvfp4_fast_"))
    );
    assert!(gemms.iter().any(|l| l.name.starts_with("marlin_mxfp8_m")));
    for visit in gemms.chunks_exact(2) {
        let [w13, w2] = visit else { unreachable!() };
        assert!(w13.name.ends_with("_swiglu"));
        assert_eq!(w13.arguments[2], act_ptr);
        assert_eq!(w13.arguments[5], caps_ptr);
        assert_eq!(w13.arguments[13..18], [8, 0, 16, 2304, 2304]);
        assert!(!w2.name.ends_with("_swiglu"));
        assert_eq!(w2.arguments[0], act_ptr);
        assert_eq!(w2.arguments[5], dummy_ptr);
        assert_eq!(w2.arguments[13..18], [1, 0, 128, 2304, 1152]);
    }
    // At M = 256 (prefill chunk), both NVFP4 and MXFP8 visits stay on fused SwiGLU (`+11.7 ms`
    // faster on 32K A100 prefill than unfused MXFP8 + separate SwiGLU kernel).
    let launches = step(&mut swiglu, req, 256);
    assert_eq!(count(&launches, "softcapped_swiglu_interleaved_cuda"), 0);
    let mut mxfp8_w13 = 0_usize;
    let mut nvfp4_w13 = 0_usize;
    for launch in &launches {
        if launch.name.starts_with("marlin_mxfp8_m") && launch.arguments[13] == 8 {
            mxfp8_w13 += 1;
            assert!(launch.name.ends_with("_swiglu"));
            assert_eq!(launch.arguments[2], act_ptr);
        } else if launch.name.starts_with("marlin_nvfp4_fast_") && launch.arguments[13] == 8 {
            nvfp4_w13 += 1;
            assert!(launch.name.ends_with("_swiglu"));
            assert_eq!(launch.arguments[2], act_ptr);
        }
    }
    assert_eq!((nvfp4_w13, mxfp8_w13), (44, 4));
    drop(swiglu);

    assert_eq!(FUSED_ROUTER_MAX_TOKENS, 8);
    for (forced, fused, align) in [
        (None, FUSED_ROUTER_M8, "marlin_moe_align8_e128_k8"),
        (
            Some("marlin_nvfp4_fast_m16_k64_n128_t128_s3"),
            FUSED_ROUTER_M16,
            "marlin_moe_align16_e128_k8",
        ),
    ] {
        dirs.marlin_moe_fast_config = forced.map(str::to_owned);
        let mut router = Inkling2Executor::load(
            &ctx,
            &pkg,
            &dirs,
            Inkling2ExecutorOptions {
                moe_fused_router: true,
                ..opts.clone()
            },
        )
        .unwrap();
        let req = router.admit().unwrap();
        let launches = step(&mut router, req, 8);
        assert_eq!(baseline_8.len() - launches.len(), NUM_VISITS);
        assert_eq!(count(&launches, align), 0);
        assert_eq!(count(&launches, "router_sigmoid_top8_bf16_cuda"), 0);
        let fused_launches: Vec<_> = launches.iter().filter(|l| l.name == fused).collect();
        assert_eq!(fused_launches.len(), NUM_VISITS);
        for launch in fused_launches {
            assert_eq!(launch.grid, [1, 1, 1]);
            assert_eq!(launch.block, [256, 1, 1]);
            assert_eq!(launch.shared_memory_bytes, 0);
            assert_eq!(
                launch.arguments[0],
                router.scratch.router_logits_bf16.raw_address()
            );
            assert_eq!(
                launch.arguments[2..7],
                [
                    router.scratch.topk_ids.raw_address(),
                    router.scratch.topk_weights.raw_address(),
                    router.scratch.sorted_token_ids.raw_address(),
                    router.scratch.expert_ids.raw_address(),
                    router.scratch.total_tokens_post_pad.raw_address(),
                ]
            );
            assert_eq!(
                launch.arguments[7..12],
                [
                    ROUTE_SCALE.to_bits() as u64,
                    NUM_EXPERTS as u64,
                    8,
                    router.scratch.sorted_token_ids.len() as u64,
                    router.scratch.expert_ids.len() as u64,
                ]
            );
        }
        let launches = step(&mut router, req, 9);
        assert_eq!(launches.len(), baseline_9.len());
        assert_eq!(count(&launches, fused), 0);
        assert_eq!(count(&launches, align), NUM_VISITS);
        assert_eq!(
            count(&launches, "router_sigmoid_top8_bf16_cuda"),
            NUM_VISITS
        );
    }
}

#[test]
fn inkling2_wave3_fused_router_requires_only_the_reachable_symbol() {
    let ctx = mock_context();
    let dir = TempDir::new("wave3-router-symbols");
    let mut dirs = write_mock_kernel_packs(&dir.0, true);
    append_wave3_moe(&dirs);
    let pkg_bytes = build_synthetic_inkling2_package(&dir.0);
    let pkg = ExecutionPackage::parse(&pkg_bytes)
        .unwrap()
        .validate()
        .unwrap();
    let path = dirs.inkling_moe_cuda.join("manifest.json");
    let original: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    for (config, marlin_m16_moe, required, unused) in [
        ("auto", true, FUSED_ROUTER_M8, FUSED_ROUTER_M16),
        (
            "marlin_nvfp4_fast_m16_k64_n128_t128_s3",
            false,
            FUSED_ROUTER_M16,
            FUSED_ROUTER_M8,
        ),
    ] {
        dirs.marlin_moe_fast_config = Some(config.to_owned());
        let options = Inkling2ExecutorOptions {
            marlin_m16_moe,
            moe_fused_router: true,
            ..mock_options(&dir.0)
        };
        let omit = |name: &str| {
            let mut manifest = original.clone();
            manifest["kernels"]
                .as_array_mut()
                .unwrap()
                .retain(|spec| spec["name"] != name);
            std::fs::write(&path, manifest.to_string()).unwrap();
        };

        omit(unused);
        let mut exec = Inkling2Executor::load(&ctx, &pkg, &dirs, options.clone()).unwrap();
        let request = exec.admit().unwrap();
        mock::clear_launches();
        exec.step(&[Inkling2StepRequest {
            request,
            token_ids: vec![1; 8],
        }])
        .unwrap();
        assert_eq!(
            mock::launches()
                .iter()
                .filter(|l| l.name == required)
                .count(),
            NUM_VISITS,
            "{config}"
        );
        drop(exec);

        omit(required);
        assert!(
            matches!(
                Inkling2Executor::load(&ctx, &pkg, &dirs, options),
                Err(ExecutorError::Manifest(msg)) if msg.contains("--inkling-moe-fused-router")
            ),
            "{config} must reject a pack missing {required}"
        );
    }
}

#[test]
fn inkling2_wave3_swa_splitk_ring_stride_matches_step_capacity() {
    let ctx = mock_context();
    let dir = TempDir::new("wave3-swa-stride");
    let dirs = write_mock_kernel_packs(&dir.0, false);
    append_wave3_attn(&dirs);
    let pkg_bytes = build_synthetic_inkling2_package(&dir.0);
    let pkg = ExecutionPackage::parse(&pkg_bytes)
        .unwrap()
        .validate()
        .unwrap();
    let max_slots = 2;
    for (max_step_tokens, stride) in [(1, 1024), (4, 1028)] {
        let options = Inkling2ExecutorOptions {
            max_slots,
            max_step_tokens,
            swa_splitk_attn: true,
            ..mock_options(&dir.0)
        };
        let mut exec = Inkling2Executor::load(&ctx, &pkg, &dirs, options).unwrap();
        assert_eq!(exec.swa_ring_stride, stride);
        assert_eq!(exec.pools.swa_kv[0].k.len(), max_slots * stride * KV_DIM);
        assert_eq!(
            exec.vram_footprint().swa_kv_bytes,
            NUM_SWA_VISITS * 2 * max_slots * stride * KV_DIM * size_of::<u16>()
        );

        let request = exec.admit().unwrap();
        exec.slots[request.slot_index()].committed_pos = SLIDING_WINDOW as i64 - 1;
        mock::clear_launches();
        exec.step(&[Inkling2StepRequest {
            request,
            token_ids: vec![1; max_step_tokens],
        }])
        .unwrap();
        let launches = mock::launches();
        for (name, stride_arg) in [("inkling_qkv_prep_cuda", 12), (SWA_SPLIT, 11)] {
            let swa: Vec<_> = launches
                .iter()
                .filter(|l| {
                    l.name == name && (name != "inkling_qkv_prep_cuda" || l.arguments[14] == 1)
                })
                .collect();
            assert_eq!(swa.len(), NUM_SWA_VISITS, "{name}");
            assert!(
                swa.iter().all(|l| l.arguments[stride_arg..stride_arg + 2]
                    == [stride as u64, SLIDING_WINDOW as u64]),
                "{name} must use stride {stride}"
            );
        }
    }
}

#[test]
fn attention_splits_handle_extreme_inputs() {
    for (tokens, position, sms) in [
        (usize::MAX / 8 + 1, 128, 108),
        (usize::MAX, usize::MAX, i32::MAX),
        (0, 0, 0),
        (1, 0, -1),
        (1, usize::MAX, i32::MIN),
    ] {
        for (name, splits) in [
            (
                "global_bm20_multiwave",
                global_bm20_multiwave_splits(tokens, position, sms),
            ),
            ("global", global_attn_splits(tokens, position, sms)),
            ("swa", swa_attn_splits(tokens, position, usize::MAX, sms)),
            (
                "swa_fast",
                swa_fast_attn_splits(tokens, position, usize::MAX, sms),
            ),
            (
                "swa_bm20",
                swa_bm20_attn_splits(tokens, position, usize::MAX, sms),
            ),
            (
                "swa_bm20_multiwave",
                swa_bm20_multiwave_splits(tokens, position, usize::MAX, sms),
            ),
        ] {
            assert!(
                (1..=GLOBAL_ATTN_MAX_SPLITS as u32).contains(&splits),
                "{name} returned {splits} for ({tokens}, {position}, {sms})"
            );
        }
    }
}

#[test]
fn inkling2_wave3_swa_splitk_dispatch_and_graph_buckets() {
    use crate::cuda::ffi::mock::LaunchRecord;

    assert_eq!(swa_attn_splits(1, 191, 1024, 74), 1);
    assert_eq!(swa_attn_splits(1, 223, 1024, 74), 1);
    assert_eq!(swa_attn_splits(1, 224, 1024, 74), 2);
    assert_eq!(swa_attn_splits(10, 1023, 1024, 74), 1);
    assert_eq!(swa_attn_splits(1, 2048, 1024, 74), 8);
    assert_eq!(swa_attn_splits(1, 2048, 192, 74), 1);
    assert_eq!(swa_attn_splits(120_795_955, 2047, 2048, i32::MAX), 11);
    let ctx = mock_context();
    let dir = TempDir::new("wave3-swa");
    let dirs = write_mock_kernel_packs(&dir.0, false);
    append_wave3_attn(&dirs);
    let pkg_bytes = build_synthetic_inkling2_package(&dir.0);
    let pkg = ExecutionPackage::parse(&pkg_bytes)
        .unwrap()
        .validate()
        .unwrap();
    let options = Inkling2ExecutorOptions {
        max_slots: 10,
        prefill_bm20_attn: true,
        verify_bm5_attn: true,
        cuda_graph: true,
        full_graph_buckets: true,
        ..mock_options(&dir.0)
    };
    let mut baseline = Inkling2Executor::load(&ctx, &pkg, &dirs, options.clone()).unwrap();
    let mut exec = Inkling2Executor::load(
        &ctx,
        &pkg,
        &dirs,
        Inkling2ExecutorOptions {
            swa_splitk_attn: true,
            ..options.clone()
        },
    )
    .unwrap();
    assert_eq!(
        exec.swa_ring_stride,
        SLIDING_WINDOW + options.max_step_tokens
    );
    assert_eq!(
        exec.vram_footprint().total_bytes,
        baseline.vram_footprint().total_bytes
    );
    let base_reqs: Vec<_> = (0..10).map(|_| baseline.admit().unwrap()).collect();
    let reqs: Vec<_> = (0..10).map(|_| exec.admit().unwrap()).collect();
    let step =
        |exec: &mut Inkling2Executor<'_>, requests: &[Inkling2Request], pos: i64, rows, verify| {
            let batch: Vec<_> = requests
                .iter()
                .map(|&request| {
                    exec.slots[usize::from(request.slot)].committed_pos = pos - 1;
                    Inkling2StepRequest {
                        request,
                        token_ids: vec![1; rows],
                    }
                })
                .collect();
            mock::clear_launches();
            if verify {
                exec.step_verify(&batch).unwrap();
            } else {
                exec.step(&batch).unwrap();
            }
            mock::launches()
        };
    let count =
        |launches: &[LaunchRecord], name: &str| launches.iter().filter(|l| l.name == name).count();
    for (batch, rows, pos, verify, groups, swas, expected) in [
        (1, 1, 191, false, 0, 1, "inkling_swa_attn_cuda"),
        (1, 1, 1024, false, 0, 8, SWA_SPLIT),
        (10, 1, 1024, false, 0, 1, "inkling_swa_attn_cuda"),
        (1, 32, 1024, false, 2, 1, "inkling_swa_prefill_bm20_cuda"),
        (1, 8, 1024, true, 2, 8, SWA_BM5_SPLIT),
    ] {
        let control = step(&mut baseline, &base_reqs[..batch], pos, rows, verify);
        let actual = step(&mut exec, &reqs[..batch], pos, rows, verify);
        assert_eq!(count(&actual, expected), NUM_SWA_VISITS);
        let splits = swas > 1;
        let added_launches = if splits { NUM_SWA_VISITS } else { 0 };
        assert_eq!(actual.len(), control.len() + added_launches);
        assert_eq!(
            count(&actual, "inkling_global_attn_merge_cuda"),
            NUM_GLOBAL_VISITS + added_launches
        );
        if splits {
            for pair in actual.windows(2).filter(|pair| pair[0].name == expected) {
                let partial_offset = if groups == 0 { 8 } else { 10 };
                assert_eq!(
                    pair[0].grid,
                    [if groups == 0 { rows as u32 } else { groups }, swas, 8]
                );
                assert_eq!(pair[0].shared_memory_bytes, 0);
                assert_eq!(
                    pair[0].arguments[partial_offset + 3..partial_offset + 7],
                    [
                        exec.swa_ring_stride as u64,
                        SLIDING_WINDOW as u64,
                        REL_EXTENT as u64,
                        swas as u64
                    ]
                );
                assert_eq!(pair[1].name, "inkling_global_attn_merge_cuda");
                assert_eq!(pair[1].grid, [rows as u32, 6, 1]);
                assert_eq!(pair[1].shared_memory_bytes, 0);
                assert_eq!(
                    pair[1].arguments[0..3],
                    pair[0].arguments[partial_offset..partial_offset + 3]
                );
                assert_eq!(
                    pair[1].arguments[4],
                    exec.scratch.attn_out_bf16.raw_address()
                );
                assert_eq!(pair[1].arguments[5], swas as u64);
            }
        }
        assert!(exec.graphs.keys().any(|k| k.m == batch * rows
            && k.batch_seqs == batch
            && k.num_groups == groups as usize
            && k.record_window == verify
            && k.swa_splits == swas));
    }
    assert_eq!(exec.graph_bucket_count(), 5);
    let split_decode = *exec
        .graphs
        .keys()
        .find(|key| key.m == 1 && key.swa_splits == 8)
        .unwrap();
    assert!(!exec.graphs.contains_key(&GraphBucketKey {
        swa_splits: 1,
        ..split_decode
    }));
    exec.commit(&[(reqs[0], 0)]).unwrap();
    let replay = step(&mut exec, &reqs[..1], 1025, 1, false);
    assert!(replay.is_empty());
    assert_eq!(exec.graph_bucket_count(), 5);
}

#[test]
fn inkling2_wave3_rejects_stale_packs_and_forced_swiglu_config_before_allocating() {
    let ctx = mock_context();
    let dir = TempDir::new("wave3-stale");
    let mut dirs = write_mock_kernel_packs(&dir.0, true);
    let pkg_bytes = build_synthetic_inkling2_package(&dir.0);
    let pkg = ExecutionPackage::parse(&pkg_bytes)
        .unwrap()
        .validate()
        .unwrap();
    let opts = mock_options(&dir.0);
    let swiglu = Inkling2ExecutorOptions {
        moe_fused_swiglu: true,
        ..opts.clone()
    };
    let check = |dirs: &Inkling2KernelDirs, options, expected: &str| {
        assert!(
            matches!(
                Inkling2Executor::load(&ctx, &pkg, dirs, options),
                Err(ExecutorError::Manifest(msg)) if msg.contains(expected)
            ),
            "{expected}"
        );
    };
    check(&dirs, swiglu.clone(), "Wave 3 marlin_moe_fast");
    check(
        &dirs,
        Inkling2ExecutorOptions {
            moe_fused_router: true,
            ..opts.clone()
        },
        "fused router kernels",
    );
    check(
        &dirs,
        Inkling2ExecutorOptions {
            swa_splitk_attn: true,
            ..opts
        },
        "split SWA kernels",
    );

    let mut no_fast = dirs.clone();
    no_fast.marlin_moe_fast = None;
    check(&no_fast, swiglu.clone(), "requires --marlin-moe-fast");
    dirs.marlin_moe_fast_config = Some("marlin_nvfp4_fast_m8_k64_n128_t128_s3".to_owned());
    check(&dirs, swiglu, "requires --marlin-moe-fast-config auto");
}

#[test]
fn inkling2_wave3_manifest_checks_optional_abis_shared_memory_and_stride() {
    let ctx = mock_context();
    let dir = TempDir::new("wave3-manifest");
    let dirs = write_mock_kernel_packs(&dir.0, true);
    append_wave3_moe(&dirs);
    append_wave3_attn(&dirs);
    for (pack, names) in [
        (&dirs.inkling_moe_cuda, [FUSED_ROUTER_M8, FUSED_ROUTER_M16]),
        (&dirs.inkling_attn_cuda, [SWA_SPLIT, SWA_BM5_SPLIT]),
    ] {
        let path = pack.join("manifest.json");
        let original = std::fs::read_to_string(&path).unwrap();
        for name in names {
            let mut manifest: serde_json::Value = serde_json::from_str(&original).unwrap();
            let spec = manifest["kernels"]
                .as_array_mut()
                .unwrap()
                .iter_mut()
                .find(|spec| spec["name"] == name)
                .unwrap();
            let valid = spec.clone();
            spec["arguments"].as_array_mut().unwrap().pop();
            std::fs::write(&path, manifest.to_string()).unwrap();
            assert!(matches!(
                Inkling2Kernels::load(&ctx, &dirs, &Default::default()),
                Err(ExecutorError::KernelArgumentMismatch(kernel)) if kernel == name
            ));

            let spec = manifest["kernels"]
                .as_array_mut()
                .unwrap()
                .iter_mut()
                .find(|spec| spec["name"] == name)
                .unwrap();
            *spec = valid;
            spec["shared_memory_bytes"] = 4.into();
            std::fs::write(&path, manifest.to_string()).unwrap();
            assert!(matches!(
                Inkling2Kernels::load(&ctx, &dirs, &Default::default()),
                Err(ExecutorError::Manifest(message)) if message.contains(name)
            ));
        }
        std::fs::write(&path, original).unwrap();
    }

    let path = dirs.inkling_attn_cuda.join("manifest.json");
    let mut manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    let spec = manifest["kernels"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|spec| spec["name"] == SWA_BM5_SPLIT)
        .unwrap();
    spec["constexprs"]["SWA_RING_USES_SLOT_STRIDE"] = 0.into();
    std::fs::write(&path, manifest.to_string()).unwrap();
    assert!(
        !Inkling2Kernels::load(&ctx, &dirs, &Default::default())
            .unwrap()
            .has_swa_splitk_attn()
    );
}

pub(crate) fn append_ik17_optional_ops(ops_dir: &Path) {
    let ops_sha = sha256(&std::fs::read(ops_dir.join("inkling_ops.cubin")).unwrap()).hex();
    let topk_sha = sha256(&std::fs::read(ops_dir.join("lm_topk_softcap.cubin")).unwrap()).hex();
    let ik17_specs = [
        kernel_json(
            "lm_argmax_softcap_f32_split_cuda",
            "lm_topk_softcap.cubin",
            &topk_sha,
            &[
                ("logits_ptr", "*fp32"),
                ("part_keys_ptr", "*u64"),
                ("part_nan_ptr", "*i32"),
                ("V_stride", "i32"),
                ("V_active", "i32"),
                ("cap", "fp32"),
            ],
            8,
            1,
            0,
            "(64, M, 1)",
            &[],
        ),
        kernel_json(
            "lm_argmax_softcap_f32_merge_cuda",
            "lm_topk_softcap.cubin",
            &topk_sha,
            &[
                ("part_keys_ptr", "*u64"),
                ("part_nan_ptr", "*i32"),
                ("out_argmax_ptr", "*i32"),
                ("map_ptr", "*i32"),
                ("splits", "i32"),
                ("V_active", "i32"),
                ("mapped", "i32"),
            ],
            8,
            1,
            0,
            "(M, 1, 1)",
            &[],
        ),
        kernel_json(
            "dspark_add_bias_softcap_argmax_bf16_split_cuda",
            "lm_topk_softcap.cubin",
            &topk_sha,
            &[
                ("base_ptr", "*bf16"),
                ("bias_ptr", "*bf16"),
                ("part_keys_ptr", "*u64"),
                ("part_nan_ptr", "*i32"),
                ("V_stride", "i32"),
                ("V_active", "i32"),
                ("cap", "fp32"),
            ],
            8,
            1,
            0,
            "(64, B, 1)",
            &[],
        ),
        kernel_json(
            "lm_argmax_softcap_bf16_merge_cuda",
            "lm_topk_softcap.cubin",
            &topk_sha,
            &[
                ("part_keys_ptr", "*u64"),
                ("part_nan_ptr", "*i32"),
                ("out_argmax_ptr", "*i32"),
                ("map_ptr", "*i32"),
                ("splits", "i32"),
                ("V_active", "i32"),
                ("mapped", "i32"),
            ],
            8,
            1,
            0,
            "(B, 1, 1)",
            &[],
        ),
        kernel_json(
            "message_gate_up_apply_tc_cuda",
            "inkling_ops.cubin",
            &ops_sha,
            &[
                ("hidden_ptr", "*fp32"),
                ("message_ptr", "*fp32"),
                ("gate_bf16_ptr", "*bf16"),
                ("forget_gain_w_ptr", "*bf16"),
                ("out_ptr", "*fp32"),
                ("M", "i32"),
                ("H", "i32"),
                ("rank", "i32"),
            ],
            8,
            1,
            0,
            "(cdiv(N, 32), cdiv(M, 16), 1)",
            &[],
        ),
    ];

    let path = ops_dir.join("manifest.json");
    let mut manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    manifest["kernels"].as_array_mut().unwrap().extend(
        ik17_specs
            .iter()
            .map(|entry| serde_json::from_str::<serde_json::Value>(entry).unwrap()),
    );
    std::fs::write(path, serde_json::to_vec_pretty(&manifest).unwrap()).unwrap();
}

#[test]
fn inkling2_ik17_ops_manifest_loads_legacy_and_extended_packs() {
    let ctx = mock_context();
    let dir = TempDir::new("ik17-ops-manifest");
    let dirs = write_mock_kernel_packs(&dir.0, true);
    // Legacy pack without IK17 optional symbols still loads cleanly.
    Inkling2Kernels::load(&ctx, &dirs, &Default::default()).unwrap();

    append_ik17_optional_ops(&dirs.inkling_ops_cuda);
    let path = dirs.inkling_ops_cuda.join("manifest.json");
    let extended = std::fs::read_to_string(&path).unwrap();
    Inkling2Kernels::load(&ctx, &dirs, &Default::default()).unwrap();

    for name in [
        "lm_argmax_softcap_f32_split_cuda",
        "lm_argmax_softcap_f32_merge_cuda",
        "dspark_add_bias_softcap_argmax_bf16_split_cuda",
        "lm_argmax_softcap_bf16_merge_cuda",
        "message_gate_up_apply_tc_cuda",
    ] {
        let mut bad: serde_json::Value = serde_json::from_str(&extended).unwrap();
        let spec = bad["kernels"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|spec| spec["name"] == name)
            .unwrap();
        spec["arguments"].as_array_mut().unwrap().pop();
        std::fs::write(&path, bad.to_string()).unwrap();
        assert!(matches!(
            Inkling2Kernels::load(&ctx, &dirs, &Default::default()),
            Err(ExecutorError::KernelArgumentMismatch(kernel)) if kernel == name
        ));

        let mut bad_smem: serde_json::Value = serde_json::from_str(&extended).unwrap();
        let spec = bad_smem["kernels"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|spec| spec["name"] == name)
            .unwrap();
        spec["shared_memory_bytes"] = 8.into();
        std::fs::write(&path, bad_smem.to_string()).unwrap();
        assert!(matches!(
            Inkling2Kernels::load(&ctx, &dirs, &Default::default()),
            Err(ExecutorError::Manifest(msg)) if msg.contains(name)
        ));
    }
}

#[test]
fn inkling2_wave4_rejects_missing_argmax_and_message_gate_before_allocating() {
    let ctx = mock_context();
    let dir = TempDir::new("wave4-stale");
    let dirs = write_mock_kernel_packs_with_dspark(&dir.0);
    append_ik3_optional_ops(&dirs);
    append_wave2_ops(&dirs);
    let manifest = std::fs::read_to_string(dirs.inkling_ops_cuda.join("manifest.json")).unwrap();
    assert_eq!(
        crate::executor::KernelManifest::parse_any(&manifest)
            .unwrap()
            .kernels
            .len(),
        33
    );
    let pkg_bytes = build_synthetic_inkling2_package(&dir.0);
    let pkg = ExecutionPackage::parse(&pkg_bytes)
        .unwrap()
        .validate()
        .unwrap();
    let opts = mock_options(&dir.0);
    let check = |options, flag: &str| {
        mock::clear_calls();
        assert!(matches!(
            Inkling2Executor::load(&ctx, &pkg, &dirs, options),
            Err(ExecutorError::Manifest(message)) if message.contains(flag)
        ));
        assert!(!mock::calls().contains(&Operation::MemoryAllocate));
        assert!(!mock::calls().contains(&Operation::MemoryAllocateHost));
    };
    check(
        Inkling2ExecutorOptions {
            greedy_argmax_fast: true,
            ..opts.clone()
        },
        "--inkling-greedy-argmax",
    );
    check(
        Inkling2ExecutorOptions {
            fused_projections: true,
            fast_message_gate: true,
            ..opts.clone()
        },
        "--inkling-fast-mgate",
    );
    append_ik17_optional_ops(&dirs.inkling_ops_cuda);
    check(
        Inkling2ExecutorOptions {
            fast_message_gate: true,
            ..opts
        },
        "--inkling-fused-proj",
    );
}

#[test]
fn inkling2_wave4_argmax_and_prefill_emission_preserve_taps_and_graph_modes() {
    let ctx = mock_context();
    let dir = TempDir::new("wave4-logits");
    let dirs = write_mock_kernel_packs(&dir.0, false);
    append_ik17_optional_ops(&dirs.inkling_ops_cuda);
    let pkg_bytes = build_synthetic_inkling2_package(&dir.0);
    let pkg = ExecutionPackage::parse(&pkg_bytes)
        .unwrap()
        .validate()
        .unwrap();
    let opts = Inkling2ExecutorOptions {
        greedy_argmax_fast: true,
        prefill_last_row_logits: true,
        cuda_graph: true,
        full_graph_buckets: true,
        ..mock_options(&dir.0)
    };
    let mut exec = Inkling2Executor::load(&ctx, &pkg, &dirs, opts.clone()).unwrap();
    let req = exec.admit().unwrap();
    let req2 = exec.admit().unwrap();
    let inputs = |request, rows| {
        [Inkling2StepRequest {
            request,
            token_ids: vec![1; rows],
        }]
    };
    let unembed = exec.weights.unembed.address();
    let tap3 =
        exec.scratch.dspark_taps_bf16.as_ref().unwrap().address() + (3 * HIDDEN_SIZE * 2) as u64;
    let normed = exec.scratch.final_normed_bf16.address();
    let argmax = exec.scratch.argmax_out.address();

    let assert_launch_mode = |rows, greedy| {
        let launches = mock::launches();
        let (selected, other) = if greedy {
            ("argmax", "topk")
        } else {
            ("topk", "argmax")
        };
        let split = launches
            .iter()
            .find(|l| l.name == format!("lm_{selected}_softcap_f32_split_cuda"))
            .unwrap();
        let merge = launches
            .iter()
            .find(|l| l.name == format!("lm_{selected}_softcap_f32_merge_cuda"))
            .unwrap();
        assert_eq!(split.grid, [TOPK_SPLITS as u32, rows, 1]);
        assert_eq!(merge.grid, [rows, 1, 1]);
        assert!(
            !launches
                .iter()
                .any(|l| l.name.starts_with(&format!("lm_{other}_softcap_f32_")))
        );
        if greedy {
            assert_eq!(
                split.arguments[3..],
                [
                    VOCAB_SIZE as u64,
                    UNPADDED_VOCAB_SIZE as u64,
                    FINAL_LOGIT_SOFTCAP.to_bits() as u64
                ]
            );
            assert_eq!(merge.arguments[2], argmax);
            assert_eq!(
                merge.arguments[4..],
                [TOPK_SPLITS as u64, UNPADDED_VOCAB_SIZE as u64, 0]
            );
        }
    };
    let unembed_calls = || {
        blas_mock::calls()
            .iter()
            .filter(|c| matches!(c, blas_mock::Call::Matmul { a, .. } if *a == unembed))
            .count()
    };

    mock::clear_launches();
    let download_start = mock::downloads().len();
    mock::queue_download_contents(argmax, 11_i32.to_le_bytes().to_vec());
    let decode = exec.step_greedy(&inputs(req, 1)).unwrap();
    assert_eq!(decode.argmax, [11]);
    assert!(decode.topk_ids.is_empty() && decode.topk_logits.is_empty());
    assert_eq!(&mock::downloads()[download_start..], &[4]);
    assert_launch_mode(1, true);

    mock::clear_launches();
    let download_start = mock::downloads().len();
    let decode = exec.step(&inputs(req, 1)).unwrap();
    assert_eq!(decode.topk_ids.len(), TOPK_CANDIDATES);
    assert_eq!(
        &mock::downloads()[download_start..],
        &[TOPK_CANDIDATES * 4, TOPK_CANDIDATES * 4, 4]
    );
    assert_launch_mode(1, false);
    assert_eq!(exec.graph_bucket_count(), 2);
    mock::clear_calls();
    assert_eq!(exec.step_greedy(&inputs(req, 1)).unwrap().argmax.len(), 1);
    assert!(!mock::calls().contains(&Operation::StreamBeginCapture));
    assert!(mock::calls().contains(&Operation::GraphLaunch));

    mock::clear_launches();
    let download_start = mock::downloads().len();
    let verify = exec.step_verify_greedy(&inputs(req, 4)).unwrap();
    assert_eq!(verify.argmax.len(), 4);
    assert_eq!(&mock::downloads()[download_start..], &[4 * 4]);
    assert_launch_mode(4, true);
    exec.commit(&[(req, 0)]).unwrap();

    assert!(matches!(
        exec.step_prefill_with_emit(&inputs(req, 4), &[], true),
        Err(ExecutorError::InvalidBatch(_))
    ));
    let download_start = mock::downloads().len();
    mock::clear_calls();
    mock::clear_launches();
    blas_mock::clear_calls();
    let no_logits = exec
        .step_prefill_with_emit(&inputs(req, 4), &[false], true)
        .unwrap();
    assert_eq!(no_logits.argmax, [0; 4]);
    assert!(no_logits.dspark_taps_captured);
    assert_eq!(mock::downloads().len(), download_start);
    assert_eq!(unembed_calls(), 0);
    assert!(!mock::launches().iter().any(|l| l.name.starts_with("lm_")));
    assert!(mock::calls().contains(&Operation::EventSynchronize));
    assert!(
        mock::captured_copies()
            .iter()
            .any(|copy| copy.source == normed
                && copy.destination == tap3
                && copy.rows == 4
                && copy.destination_pitch == 4 * HIDDEN_SIZE * 2)
    );

    mock::clear_launches();
    blas_mock::clear_calls();
    mock::queue_download_contents(argmax, 12_i32.to_le_bytes().to_vec());
    let last = exec
        .step_prefill_with_emit(&inputs(req, 4), &[true], true)
        .unwrap();
    assert_eq!(last.argmax, [0, 0, 0, 12]);
    assert_eq!(&mock::downloads()[download_start..], &[4]);
    assert_eq!(unembed_calls(), 1);
    assert_launch_mode(1, true);
    assert_eq!(exec.graph_bucket_count(), 5);

    mock::clear_calls();
    mock::clear_launches();
    mock::queue_download_contents(argmax, 13_i32.to_le_bytes().to_vec());
    let mixed = [inputs(req, 3)[0].clone(), inputs(req2, 2)[0].clone()];
    let last = exec
        .step_prefill_with_emit(&mixed, &[true, false], false)
        .unwrap();
    assert_eq!(last.argmax, [0, 0, 13, 0, 0]);
    assert_launch_mode(1, false);
    assert!(!mock::calls().contains(&Operation::GraphLaunch));
    assert!(!mock::calls().contains(&Operation::StreamBeginCapture));

    let download_start = mock::downloads().len();
    let inactive = exec
        .step_prefill_with_emit(&inputs(req, 1), &[false], false)
        .unwrap();
    assert_eq!(inactive.argmax, [0]);
    assert_eq!(mock::downloads().len(), download_start);
    drop(exec);

    let mut exec = Inkling2Executor::load(
        &ctx,
        &pkg,
        &dirs,
        Inkling2ExecutorOptions {
            capture_dspark_taps: false,
            cuda_graph: false,
            ..opts
        },
    )
    .unwrap();
    let req = exec.admit().unwrap();
    mock::clear_device_copies();
    mock::clear_launches();
    let no_taps = exec
        .step_prefill_with_emit(&inputs(req, 4), &[false], false)
        .unwrap();
    let without_final_norm = mock::launches().len();
    assert!(!no_taps.dspark_taps_captured);
    assert!(
        mock::device_copies()
            .iter()
            .all(|copy| copy.source != exec.scratch.final_normed_bf16.address())
    );
    mock::clear_launches();
    exec.step_prefill_with_emit(&inputs(req, 4), &[true], false)
        .unwrap();
    assert_eq!(
        mock::launches().len() - without_final_norm,
        4,
        "final residual, final norm, and two top-k kernels"
    );

    exec.options.prefill_last_row_logits = false;
    mock::clear_launches();
    let legacy = exec
        .step_prefill_with_emit(&inputs(req, 4), &[false], false)
        .unwrap();
    assert_eq!(legacy.topk_ids.len(), 4 * TOPK_CANDIDATES);
    assert_launch_mode(4, false);
}

#[test]
fn inkling2_wave4_message_gate_uses_tensor_cores_through_m32() {
    let ctx = mock_context();
    let dir = TempDir::new("wave4-message-gate");
    let dirs = write_mock_kernel_packs(&dir.0, false);
    append_ik3_optional_ops(&dirs);
    append_ik17_optional_ops(&dirs.inkling_ops_cuda);
    let pkg_bytes = build_synthetic_inkling2_package(&dir.0);
    let pkg = ExecutionPackage::parse(&pkg_bytes)
        .unwrap()
        .validate()
        .unwrap();
    let opts = Inkling2ExecutorOptions {
        fused_projections: true,
        cuda_graph: true,
        full_graph_buckets: true,
        ..mock_options(&dir.0)
    };
    let baseline = Inkling2Executor::load(&ctx, &pkg, &dirs, opts.clone())
        .unwrap()
        .vram_footprint();
    let mut exec = Inkling2Executor::load(
        &ctx,
        &pkg,
        &dirs,
        Inkling2ExecutorOptions {
            fast_message_gate: true,
            ..opts
        },
    )
    .unwrap();
    assert_eq!(exec.vram_footprint(), baseline);
    let req = exec.admit().unwrap();
    for m in [1, 16, 17, 32, 33] {
        mock::clear_launches();
        blas_mock::clear_calls();
        exec.step(&[Inkling2StepRequest {
            request: req,
            token_ids: vec![1; m],
        }])
        .unwrap();
        let launches = mock::launches();
        let tc: Vec<_> = launches
            .iter()
            .filter(|l| l.name == "message_gate_up_apply_tc_cuda")
            .collect();
        let apply_fg = launches
            .iter()
            .filter(|l| l.name == "message_gate_apply_fg_cuda")
            .count();
        let mg_gemm = blas_mock::calls()
            .iter()
            .filter(|c| {
                matches!(c,
                    blas_mock::Call::Matmul { b, .. } if *b == exec.scratch.mg_gate_bf16.address()
                )
            })
            .count();
        if m <= MESSAGE_GATE_TC_MAX_M {
            assert_eq!(tc.len(), 2 * NUM_VISITS);
            assert_eq!(apply_fg, 0);
            assert_eq!(mg_gemm, 0);
            for launch in tc {
                assert_eq!(launch.grid, [72, (m as u32).div_ceil(16), 1]);
                assert_eq!(
                    launch.arguments[5..],
                    [m as u64, HIDDEN_SIZE as u64, GATE_RANK as u64]
                );
            }
        } else {
            assert!(tc.is_empty());
            assert_eq!(apply_fg, 2 * NUM_VISITS);
            assert_eq!(mg_gemm, 2 * NUM_VISITS);
        }
    }
}

pub(crate) fn export_mock_kernel_pack(dir: &Path, module: &str) {
    if module == "inkling_ops_cuda" {
        for cubin in [
            "bf16_gemm_skinny.cubin",
            "attn_residual_smallm.cubin",
            "bf16_gemm_tc_reg.cubin",
            "loop_cd.cubin",
        ] {
            std::fs::write(dir.join(cubin), cubin.as_bytes()).unwrap();
        }
    }
    let export = std::process::Command::new("python3")
        .current_dir(Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap())
        .args([
            "-B",
            "-c",
            r#"
import hashlib, importlib, json, pathlib, sys
exporter = importlib.import_module("tools." + sys.argv[2])
root = pathlib.Path(sys.argv[1])
digests = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in root.glob("*.cubin")}
manifest = (exporter.manifest_for_digest(digests[exporter.CUBIN_NAME])
            if sys.argv[2] == "marlin_moe_fast" else exporter.manifest_for_digests(digests))
(root / "manifest.json").write_text(json.dumps(manifest))
"#,
        ])
        .arg(dir)
        .arg(module)
        .output()
        .unwrap();
    assert!(
        export.status.success(),
        "{}",
        String::from_utf8_lossy(&export.stderr)
    );
}

const WAVE12_MOE: [&str; 2] = [FUSED_ROUTER_M8_M64_FAST, FUSED_ROUTER_M16_M64_FAST];
const WAVE12_ATTN: [&str; 2] = [SWA_BM20_SPLIT_FAST, GLOBAL_BM20_FAST];
const WAVE15_OPS: [&str; 2] = [SKINNY_TC_REG_BF16, SKINNY_TC_REG_F32];
const WAVE13_OPS: [&str; 6] = [
    SKINNY_BF16,
    SKINNY_F32,
    SKINNY_BATCHED_SMALLN,
    SKINNY_BATCHED_K64,
    ATTN_RESIDUAL_SMALLM,
    ATTN_RESIDUAL_NORM_SMALLM,
];

const WAVE11_OPS: [&str; 4] = [
    ATTN_RESIDUAL_VEC4,
    ATTN_RESIDUAL_NORM_VEC4,
    MOE_SCONV_PAR8,
    MOE_SCONV_ADVANCE_VEC8,
];

const WAVE11_MOE: [&str; 5] = [
    FAST_MOE_ALIGN64,
    MXFP8_M64_KERNEL_NAMES[0],
    MXFP8_M64_KERNEL_NAMES[1],
    MXFP8_M64_KERNEL_NAMES[2],
    MXFP8_M64_KERNEL_NAMES[3],
];

const WAVE10_MOE: [&str; 5] = [
    FAST_MOE_ALIGN[0],
    FAST_MOE_ALIGN[1],
    FAST_MOE_ALIGN[2],
    FUSED_ROUTER_M8_M64,
    FUSED_ROUTER_M16_M64,
];

const WAVE8_OPS: [&str; 5] = [
    MOE_SCONV_VEC8,
    MOE_SCONV_TILED,
    MOE_SCONV_ADVANCE,
    ATTN_RESIDUAL_V3,
    ATTN_RESIDUAL_NORM_V3,
];

const WAVE9_OPS: [&str; 3] = [
    DUAL_RMSNORM_VEC4,
    BATCHED_DUAL_RMSNORM_VEC4,
    MGATE_RMSNORM_VEC4,
];

fn without_pack_entries(path: &Path, omitted: &[&str]) -> Vec<u8> {
    let fresh = std::fs::read(path).unwrap();
    let mut manifest: serde_json::Value = serde_json::from_slice(&fresh).unwrap();
    manifest["kernels"]
        .as_array_mut()
        .unwrap()
        .retain(|spec| !omitted.contains(&spec["name"].as_str().unwrap()));
    std::fs::write(path, manifest.to_string()).unwrap();
    fresh
}

#[test]
fn inkling2_executor_loads_legacy_and_current_ops_packs_with_default_flags() {
    let ctx = mock_context();
    let dir = TempDir::new("ik21-ops");
    let dirs = write_mock_kernel_packs_with_dspark(&dir.0);
    append_ik3_optional_ops(&dirs);
    append_wave2_ops(&dirs);
    append_ik17_optional_ops(&dirs.inkling_ops_cuda);
    let pkg_bytes = build_synthetic_inkling2_package(&dir.0);
    let pkg = ExecutionPackage::parse(&pkg_bytes)
        .unwrap()
        .validate()
        .unwrap();
    let path = dirs.inkling_ops_cuda.join("manifest.json");
    let load = |count| {
        let manifest = std::fs::read_to_string(&path).unwrap();
        assert_eq!(
            crate::executor::KernelManifest::parse_any(&manifest)
                .unwrap()
                .kernels
                .len(),
            count
        );
        Inkling2Executor::load(&ctx, &pkg, &dirs, mock_options(&dir.0)).unwrap()
    };
    assert!(!load(38).kernels.has_fast_ops_v2());

    export_mock_kernel_pack(&dirs.inkling_ops_cuda, "inkling_ops_cuda");
    let current = load(79);
    assert!(!current.kernels.has_function(LOOP_CD_STATS));
    assert!(!current.kernels.has_function(LOOP_CD_APPLY));
    drop(current);
    without_pack_entries(&path, &[LOOP_CD_STATS, LOOP_CD_APPLY]);
    let wave15 = load(77);
    for name in WAVE15_OPS {
        assert!(wave15.kernels.has_function(name));
    }
    drop(wave15);
    without_pack_entries(&path, &WAVE15_OPS);
    let wave13 = load(75);
    assert!(!wave13.options().skinny_bf16_gemm && !wave13.options().attnres_smallm);
    for name in WAVE13_OPS {
        assert!(wave13.kernels.has_function(name));
    }
    drop(wave13);
    without_pack_entries(&path, &WAVE13_OPS);
    let wave11 = load(69);
    for name in WAVE13_OPS {
        assert!(!wave11.kernels.has_function(name));
    }
    drop(wave11);
    without_pack_entries(&path, &WAVE11_OPS);
    let wave10 = load(65);
    for name in FAST_SCONV_V3 {
        assert!(wave10.kernels.has_function(name));
    }
    drop(wave10);
    without_pack_entries(&path, &FAST_SCONV_V3);
    let wave9 = load(60);
    for name in WAVE9_OPS {
        assert!(wave9.kernels.has_function(name));
    }
    drop(wave9);
    without_pack_entries(&path, &WAVE9_OPS);
    let wave8 = load(57);
    for name in WAVE8_OPS {
        assert!(wave8.kernels.has_function(name));
    }
    drop(wave8);
    without_pack_entries(&path, &WAVE8_OPS);
    let wave7 = load(52);
    for name in [ROUTER_GEMM, MOE_SCONV_W16, MOE_REDUCE_VEC8] {
        assert!(wave7.kernels.has_function(name));
    }
    drop(wave7);
    let mut manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    manifest["kernels"].as_array_mut().unwrap().retain(|spec| {
        !matches!(
            spec["name"].as_str(),
            Some(ROUTER_GEMM | MOE_SCONV_W16 | MOE_REDUCE_VEC8)
        )
    });
    std::fs::write(&path, manifest.to_string()).unwrap();
    let wave6 = load(49);
    assert!(wave6.kernels.has_fast_ops_v2());
    assert!(
        wave6
            .kernels
            .has_function("dspark_markov_head_argmax_split_cuda")
    );
    assert!(wave6.kernels.has_function("dspark_gather_taps_cuda"));
    drop(wave6);

    let entries = manifest["kernels"].as_array_mut().unwrap();
    entries.retain(|spec| {
        !matches!(
            spec["name"].as_str(),
            Some("dspark_markov_head_argmax_split_cuda" | "dspark_gather_taps_cuda")
        )
    });
    std::fs::write(&path, manifest.to_string()).unwrap();
    assert!(load(47).kernels.has_fast_ops_v2());
    let entries = manifest["kernels"].as_array_mut().unwrap();
    let entry = entries
        .iter_mut()
        .find(|k| k["name"] == "static_kv_sconv4_cuda")
        .unwrap();
    entry["num_warps"] = 8.into();
    std::fs::write(&path, manifest.to_string()).unwrap();
    assert!(
        matches!(Inkling2Kernels::load(&ctx, &dirs, &Default::default()), Err(ExecutorError::Manifest(msg)) if msg.contains("num_warps=2"))
    );
}

#[test]
fn wave5_swa_split_selectors_cover_short_tiles_and_bm20_occupancy() {
    for sms in [74, 108] {
        for (groups, pos, splits) in [
            (1, 31, 1),
            (1, 32, 2),
            (2, 95, 3),
            (3, 95, 1),
            (3, 96, 2),
            (3, 191, 3),
            (3, 192, 1),
            (3, 255, 2),
        ] {
            assert_eq!(swa_fast_attn_splits(groups, pos, 1024, sms), splits);
        }
        assert_eq!(swa_fast_attn_splits(usize::MAX, 95, 1024, sms), 1);
        assert_eq!(swa_fast_attn_splits(1, usize::MAX, 0, sms), 1);
        assert_eq!(swa_bm20_attn_splits(13, 223, 1024, sms), 1);
        assert_eq!(swa_bm20_attn_splits(13, 351, 1024, sms), 1);
        assert_eq!(swa_bm20_attn_splits(13, 383, 1024, sms), 2);
        assert_eq!(
            swa_bm20_attn_splits(13, 575, 1024, sms),
            if sms == 74 { 2 } else { 3 }
        );
        assert_eq!(swa_bm20_attn_splits(41, 1023, 1024, sms), 1);
        assert_eq!(swa_bm20_attn_splits(1, usize::MAX, 4096, sms), 21);
    }
    assert_eq!(swa_bm20_attn_splits(1, 1023, 1024, 0), 1);
}

#[test]
fn wave5_forward_launches_reuse_wave4_memory_and_preplan_before_capture() {
    use crate::cuda::cublaslt::mock::Call;

    let ctx = mock_context();
    let dir = TempDir::new("wave5-forward");
    let dirs = write_mock_kernel_packs_with_dspark(&dir.0);
    export_mock_kernel_pack(&dirs.inkling_ops_cuda, "inkling_ops_cuda");
    export_mock_kernel_pack(&dirs.inkling_attn_cuda, "inkling_attn_cuda");
    let bytes = build_synthetic_inkling2_package(&dir.0);
    let pkg = ExecutionPackage::parse(&bytes).unwrap().validate().unwrap();
    let base = Inkling2ExecutorOptions {
        fused_projections: true,
        fast_ops: true,
        prefill_bm20_attn: true,
        verify_bm5_attn: true,
        swa_splitk_attn: true,
        max_slots: 5,
        max_step_tokens: 256,
        ..mock_options(&dir.0)
    };
    let previous = Inkling2Executor::load(&ctx, &pkg, &dirs, base.clone()).unwrap();
    let footprint = previous.vram_footprint();
    let baseline_allocated = mock::allocated_bytes();
    assert_eq!(
        weight_buffer_bytes(&previous.weights),
        footprint.weights_bytes
    );
    drop(previous);

    let mut exec = Inkling2Executor::load(
        &ctx,
        &pkg,
        &dirs,
        Inkling2ExecutorOptions {
            cuda_graph: true,
            full_graph_buckets: true,
            fast_ops_v2: true,
            prefill_bm80_attn: true,
            prefill_bm20_attn: false,
            swa_splitk_fast: true,
            batched_message_gate: true,
            ..base.clone()
        },
    )
    .unwrap();
    assert_eq!(exec.vram_footprint(), footprint);
    assert_eq!(weight_buffer_bytes(&exec.weights), footprint.weights_bytes);
    assert_eq!(
        mock::allocated_bytes() - baseline_allocated,
        baseline_allocated
    );

    let qkv = exec.scratch.norm_qkv_bf16.as_ref().unwrap().raw_address();
    let logits = exec.scratch.logits_f32.raw_address();
    let gate_up = exec.scratch.moe_gate_up_bf16.raw_address();
    let act = exec.scratch.moe_act_bf16.raw_address();
    let partial = exec.scratch.moe_partial_bf16.raw_address();
    let gs = exec
        .scratch
        .group_starts_dev
        .as_ref()
        .unwrap()
        .raw_address();
    let gl = exec.scratch.group_lens_dev.as_ref().unwrap().raw_address();
    let core_swa = &exec.weights.layers[CORE_START];
    assert!(matches!(core_swa.kv, LayerKvWeights::Split { .. }));
    let Some(MessageGateControllers::Batched(weights)) = &core_swa.controllers else {
        panic!("expected stacked controllers");
    };
    let down = weights.attn_kv_down.raw_address();
    let fg = weights.attn_kv_fg.raw_address();
    assert_eq!(weights.attn_kv_down.len(), 3 * GATE_RANK * 2 * HIDDEN_SIZE);
    assert_eq!(weights.attn_kv_fg.len(), weights.attn_kv_down.len());

    for (m, pos, verify, swa_kernel, groups, splits, parallel) in [
        (1, 256, false, SWA_SPLIT, 0, 2, false),
        (4, 256, true, SWA_BM5_SPLIT, 1, 2, false),
        (40, 1024, false, SWA_BM20_SPLIT, 2, 5, true),
        (80, 1024, false, SWA_BM20_SPLIT, 4, 5, true),
        (256, 1024, false, SWA_BM20_SPLIT, 13, 2, true),
    ] {
        let req = exec.admit().unwrap();
        exec.slots[usize::from(req.slot)].committed_pos = pos - 1;
        let inputs = [Inkling2StepRequest {
            request: req,
            token_ids: vec![1; m],
        }];
        mock::clear_launches();
        mock::clear_calls();
        blas_mock::clear_calls();
        let before_step_allocated = mock::allocated_bytes();
        if verify {
            exec.step_verify(&inputs).unwrap();
        } else {
            exec.step(&inputs).unwrap();
        }
        let launches = mock::launches();
        let by_name = |name: &str| {
            launches
                .iter()
                .filter(move |l| l.name == name)
                .collect::<Vec<_>>()
        };
        let swa = by_name(swa_kernel);
        assert_eq!(swa.len(), NUM_SWA_VISITS);
        let grid_x = if groups == 0 { m as u32 } else { groups };
        assert!(swa.iter().all(|l| l.grid == [grid_x, splits, 8]));
        for pair in launches.windows(2).filter(|p| p[0].name == swa_kernel) {
            assert_eq!(pair[1].name, "inkling_global_attn_merge_cuda");
            let offset = if groups == 0 { 8 } else { 10 };
            assert_eq!(
                pair[1].arguments[..3],
                pair[0].arguments[offset..offset + 3]
            );
        }

        assert!(!by_name("attn_residual_fast_v2_cuda").is_empty());
        assert!(!by_name("attn_residual_rmsnorm_bf16_cuda").is_empty());
        assert!(by_name("attn_residual_rmsnorm_bf16_v2_cuda").is_empty());
        assert!(by_name("attn_residual_fast_cuda").is_empty());
        assert!(by_name("message_gate_apply_fg_cuda").is_empty());
        let batch_norms = by_name("batched_dual_rmsnorm_concat_bf16_cuda");
        assert_eq!(batch_norms.len(), 2 * CORE_LEN);
        for norm in batch_norms {
            assert_eq!(norm.grid, [m as u32, 3, 1]);
            assert_eq!(norm.arguments[2], gate_up);
            assert_eq!(norm.arguments[3..6], [m as u64, HIDDEN_SIZE as u64, 3]);
        }
        let apply = by_name("message_gate_apply_fg_rmsnorm_bf16_cuda");
        let (batched, mlp): (Vec<_>, Vec<_>) = apply.into_iter().partition(|l| l.grid[1] == 3);
        assert_eq!(batched.len(), 2 * CORE_LEN);
        assert_eq!(mlp.len(), 2 * CORE_LEN);
        for (i, l) in batched.iter().enumerate() {
            let global = matches!(CORE_START + i % CORE_LEN, 11 | 17);
            assert_eq!(l.arguments[2], logits);
            assert_eq!(l.arguments[4], qkv);
            assert_eq!(
                l.arguments[5..10],
                [
                    m as u64,
                    HIDDEN_SIZE as u64,
                    3,
                    if global { m as u64 } else { 0 },
                    if global { HIDDEN_SIZE as u64 } else { 0 },
                ]
            );
        }
        for l in mlp {
            assert_eq!(l.grid, [m as u32, 1, 1]);
            assert_eq!(l.arguments[4], exec.scratch.mlp_in_bf16.raw_address());
            assert_eq!(l.arguments[7..10], [1, 0, 0]);
        }

        let blas_calls = blas_mock::calls();
        let batch_count = |layout, count| {
            blas_calls.iter().any(|call| {
                matches!(call, Call::LayoutSetAttribute { layout: id, attribute: 5, value, .. }
                if *id == layout && *value == count)
            })
        };
        let shape = |weight, input, output, count| {
            blas_calls
                .iter()
                .filter(|call| {
                    matches!(call, Call::Matmul { a, b, d, a_layout, .. }
                if *a == weight && *b == input && *d == output && batch_count(*a_layout, count))
                })
                .count()
        };
        // Each core layer uses the same plan across both passes with messages.
        if m <= MAX_VERIFY_LEN {
            for bi in 0..3 {
                assert_eq!(
                    shape(
                        down + (bi * GATE_RANK * 2 * HIDDEN_SIZE * 2) as u64,
                        gate_up + (bi * m * 2 * HIDDEN_SIZE * 2) as u64,
                        act + (bi * m * GATE_RANK * 2) as u64,
                        1,
                    ),
                    2
                );
            }
        } else {
            assert_eq!(shape(down, gate_up, act, 3), 2);
        }
        assert_eq!(shape(fg, act, logits, 3), 2);
        assert_eq!(mock::allocated_bytes(), before_step_allocated);

        if parallel {
            assert!(by_name("static_kv_sconv4_cuda").is_empty());
            assert!(by_name("static_sconv4_moe_epilogue_cuda").is_empty());
            assert_eq!(by_name("moe_reduce_top8_bf16_cuda").len(), NUM_VISITS);
            assert_eq!(
                by_name("static_sconv4_epilogue_par_cuda").len(),
                2 * NUM_VISITS
            );
            assert_eq!(
                by_name("sconv4_advance_state_dual_cuda").len(),
                NUM_SWA_VISITS
            );
            let kv = by_name("static_kv_sconv4_par_cuda");
            assert_eq!(kv.len(), NUM_SWA_VISITS);
            assert!(kv.iter().all(|l| l.grid == [m as u32, 8, 1]));
            for pair in launches
                .windows(2)
                .filter(|p| p[0].name == "static_kv_sconv4_par_cuda")
            {
                assert_eq!(pair[1].name, "sconv4_advance_state_dual_cuda");
                assert_eq!(pair[1].grid, [1, 32, 1]);
                let a = &pair[0].arguments;
                assert_eq!(pair[1].arguments[..4], [a[0], a[4], a[1], a[5]]);
            }
            let global = by_name(GLOBAL_BM80);
            assert_eq!(global.len(), NUM_GLOBAL_VISITS);
            let global_groups = m.div_ceil(80);
            let global_splits = global_attn_splits(global_groups, pos as usize + m - 1, 74);
            for l in global {
                assert_eq!(l.grid, [global_groups as u32, global_splits, 8]);
                assert_eq!(l.shared_memory_bytes, 92_800);
                assert_eq!(
                    l.arguments[8..10],
                    [gs + u64::from(groups) * 4, gl + u64::from(groups) * 4]
                );
            }
            let starts = exec
                .scratch
                .group_starts_host
                .as_ref()
                .unwrap()
                .as_slice()
                .unwrap();
            let lens = exec
                .scratch
                .group_lens_host
                .as_ref()
                .unwrap()
                .as_slice()
                .unwrap();
            for (offset, width) in [(0, 20), (groups as usize, 80)] {
                for i in 0..m.div_ceil(width) {
                    assert_eq!(starts[offset + i], (i * width) as i32);
                    assert_eq!(lens[offset + i], width.min(m - i * width) as i32);
                }
            }
        } else {
            let kv = by_name("static_kv_sconv4_cuda");
            assert_eq!(kv.len(), NUM_SWA_VISITS);
            assert!(kv.iter().all(|l| l.grid == [1, 32, 1]
                && l.block == [64, 1, 1]
                && l.arguments[15] == u64::from(verify)));
            assert!(by_name("static_sconv4_epilogue_64_cuda").is_empty());
            assert!(by_name("static_sconv4_moe_epilogue_cuda").is_empty());
            assert_eq!(by_name("static_sconv4_epilogue_cuda").len(), 2 * NUM_VISITS);
            assert_eq!(by_name("moe_reduce_top8_bf16_cuda").len(), NUM_VISITS);
        }
        if m <= FULL_GRAPH_MAX_M {
            assert!(mock::calls().contains(&Operation::StreamBeginCapture));
            assert_eq!(blas_mock::heuristics_during_capture(), 0);
            assert!(
                exec.graphs
                    .keys()
                    .any(|k| k.m == m && k.record_window == verify && k.swa_splits == splits)
            );
            if m == 1 || m == 40 {
                mock::clear_calls();
                blas_mock::clear_calls();
                exec.step(&inputs).unwrap();
                assert!(mock::calls().contains(&Operation::GraphLaunch));
                assert!(blas_mock::calls().is_empty());
            }
        }
        if verify {
            exec.commit(&[(req, 0)]).unwrap();
        }
        exec.release(req).unwrap();
    }

    // 3-slot 1-token-per-slot decode (`b = 3, m = 3`, `3 * 36 = 108 >= 74` SMs) activates
    // `static_sconv4_moe_epilogue_cuda` and keeps non-split SWA at short `pos < 192`.
    let r0 = exec.admit().unwrap();
    let r1 = exec.admit().unwrap();
    let r2 = exec.admit().unwrap();
    mock::clear_launches();
    exec.step(&[
        Inkling2StepRequest {
            request: r0,
            token_ids: vec![1],
        },
        Inkling2StepRequest {
            request: r1,
            token_ids: vec![2],
        },
        Inkling2StepRequest {
            request: r2,
            token_ids: vec![3],
        },
    ])
    .unwrap();
    let multi_launches = mock::launches();
    assert_eq!(
        multi_launches
            .iter()
            .filter(|l| l.name == "inkling_swa_attn_cuda" && l.grid == [3, 8, 1])
            .count(),
        NUM_SWA_VISITS
    );
    let moe_epi: Vec<_> = multi_launches
        .iter()
        .filter(|l| l.name == "static_sconv4_moe_epilogue_cuda")
        .collect();
    assert_eq!(moe_epi.len(), NUM_VISITS);
    for l in moe_epi {
        assert_eq!(l.grid, [3, 36, 1]);
        assert_eq!(l.arguments[0], partial);
        assert_eq!(l.arguments[1], exec.scratch.topk_weights.raw_address());
        assert_eq!(l.arguments[13], 0);
    }
    assert!(
        !multi_launches
            .iter()
            .any(|l| l.name == "moe_reduce_top8_bf16_cuda")
    );
    for r in [r0, r1, r2] {
        exec.release(r).unwrap();
    }

    // Startup tuning uses a single MLP controller and preplans the stacked shapes.
    blas_mock::clear_calls();
    run_startup_cublaslt_autotune(
        &mut exec.blas,
        &exec.stream,
        &exec.weights,
        &exec.scratch,
        &exec.options,
        true,
        exec.max_verify_len,
    )
    .unwrap();
    assert!(blas_mock::calls().iter().any(|call| matches!(
        call,
        Call::LayoutSetAttribute {
            attribute: 5,
            value: 3,
            ..
        }
    )));

    // Small multislot groups can exhaust the staging array. Use the BM20 groups for Global.
    let mut tiny = Inkling2Executor::load(
        &ctx,
        &pkg,
        &dirs,
        Inkling2ExecutorOptions {
            max_step_tokens: 3,
            prefill_bm80_attn: true,
            fast_ops_v2: true,
            ..base
        },
    )
    .unwrap();
    let a = tiny.admit().unwrap();
    let b = tiny.admit().unwrap();
    mock::clear_launches();
    tiny.step(&[
        Inkling2StepRequest {
            request: a,
            token_ids: vec![1],
        },
        Inkling2StepRequest {
            request: b,
            token_ids: vec![1; 2],
        },
    ])
    .unwrap();
    let launches = mock::launches();
    assert_eq!(
        launches
            .iter()
            .filter(|l| l.name == "inkling_global_prefill_bm20_cuda" && l.grid[0] == 2)
            .count(),
        NUM_GLOBAL_VISITS
    );
    assert!(!launches.iter().any(|l| l.name == GLOBAL_BM80));
    let singles: Vec<_> = launches
        .iter()
        .filter(|l| l.name == "message_gate_apply_fg_rmsnorm_bf16_cuda")
        .collect();
    assert_eq!(singles.len(), 2 * CORE_LEN * 4);
    assert!(
        singles
            .iter()
            .all(|l| l.grid == [3, 1, 1] && l.arguments[7..10] == [1, 0, 0])
    );
}

#[test]
fn wave5_rejects_missing_prerequisites_and_optional_kernels_before_allocating() {
    let ctx = mock_context();
    let dir = TempDir::new("wave5-invalid");
    let dirs = write_mock_kernel_packs_with_dspark(&dir.0);
    export_mock_kernel_pack(&dirs.inkling_ops_cuda, "inkling_ops_cuda");
    export_mock_kernel_pack(&dirs.inkling_attn_cuda, "inkling_attn_cuda");
    let bytes = build_synthetic_inkling2_package(&dir.0);
    let pkg = ExecutionPackage::parse(&bytes).unwrap().validate().unwrap();
    let base = mock_options(&dir.0);
    let expect = |options, message: &str| {
        assert!(
            matches!(Inkling2Executor::load(&ctx, &pkg, &dirs, options),
            Err(ExecutorError::Manifest(msg)) if msg.contains(message)),
            "{message}"
        );
        assert_eq!(mock::allocated_bytes(), 0);
    };
    for (opts, message) in [
        (
            Inkling2ExecutorOptions {
                fast_ops_v2: true,
                ..base.clone()
            },
            "--inkling-fast-ops-v2 requires --inkling-fast-ops",
        ),
        (
            Inkling2ExecutorOptions {
                swa_splitk_fast: true,
                ..base.clone()
            },
            "--inkling-swa-splitk-fast requires --inkling-swa-splitk",
        ),
        (
            Inkling2ExecutorOptions {
                fast_ops: true,
                fast_ops_v2: true,
                batched_message_gate: true,
                ..base.clone()
            },
            "--inkling-batched-mgate requires",
        ),
        (
            Inkling2ExecutorOptions {
                prefill_bm5_attn: true,
                prefill_bm80_attn: true,
                ..base.clone()
            },
            "mutually exclusive",
        ),
        (
            Inkling2ExecutorOptions {
                prefill_bm80_attn: true,
                max_step_tokens: 1,
                ..base.clone()
            },
            "max_step_tokens > 1",
        ),
    ] {
        expect(opts, message);
    }

    for (pack, name, options, flag) in [
        (
            &dirs.inkling_ops_cuda,
            "sconv4_advance_state_dual_cuda",
            Inkling2ExecutorOptions {
                fast_ops: true,
                fast_ops_v2: true,
                ..base.clone()
            },
            "--inkling-fast-ops-v2",
        ),
        (
            &dirs.inkling_ops_cuda,
            "unpack_kv_bf16_cuda",
            Inkling2ExecutorOptions {
                fast_ops: true,
                fast_ops_v2: true,
                fused_projections: true,
                batched_message_gate: true,
                ..base.clone()
            },
            "--inkling-batched-mgate",
        ),
        (
            &dirs.inkling_attn_cuda,
            GLOBAL_BM80,
            Inkling2ExecutorOptions {
                prefill_bm80_attn: true,
                ..base.clone()
            },
            "--inkling-prefill-bm80",
        ),
        (
            &dirs.inkling_attn_cuda,
            "inkling_global_prefill_bm20_cuda",
            Inkling2ExecutorOptions {
                prefill_bm80_attn: true,
                ..base.clone()
            },
            "--inkling-prefill-bm80",
        ),
        (
            &dirs.inkling_attn_cuda,
            SWA_BM20_SPLIT,
            Inkling2ExecutorOptions {
                swa_splitk_attn: true,
                swa_splitk_fast: true,
                ..base.clone()
            },
            "--inkling-swa-splitk-fast",
        ),
    ] {
        let path = pack.join("manifest.json");
        let original = std::fs::read(&path).unwrap();
        let mut manifest: serde_json::Value = serde_json::from_slice(&original).unwrap();
        manifest["kernels"]
            .as_array_mut()
            .unwrap()
            .retain(|spec| spec["name"] != name);
        std::fs::write(&path, manifest.to_string()).unwrap();
        expect(options, flag);
        std::fs::write(&path, original).unwrap();
    }
}

#[test]
fn wave6_mxfp8_m8_s3_takes_precedence_over_e128() {
    let ctx = mock_context();
    let dir = TempDir::new("wave6-mxfp8-s3-e128");
    let dirs = write_mock_kernel_packs(&dir.0, true);
    export_mock_kernel_pack(&dirs.inkling_moe_cuda, "inkling_moe_cuda");
    let kernels = Inkling2Kernels::load(&ctx, &dirs, &Default::default()).unwrap();

    for (fused, name) in [
        (false, "marlin_mxfp8_m8_k64_n128_t128_s3"),
        (true, "marlin_mxfp8_m8_k64_n128_t128_s3_swiglu"),
    ] {
        let selected = kernels
            .select_mxfp8(1, 2304, 2304, 8, true, 8, fused, true)
            .unwrap();
        assert_eq!(selected.spec.name, name);
    }
}

#[test]
fn wave6_moe_packs_preserve_wave5_vram_and_dispatch_m32_and_m8_s3() {
    use crate::executor::marlin_fast::{M32_KERNEL_NAMES, write_mock_m32_pack};

    let ctx = mock_context();
    let dir = TempDir::new("wave6-moe");
    let mut dirs = write_mock_kernel_packs_with_dspark(&dir.0);
    // The DSpark fixture omits the optional fast NVFP4 pack.
    let fast_dir = dir.0.join("marlin_moe_fast");
    dirs.marlin_moe_fast = Some(fast_dir.clone());
    append_wave3_moe(&dirs);
    export_mock_kernel_pack(&dirs.inkling_ops_cuda, "inkling_ops_cuda");
    export_mock_kernel_pack(&dirs.inkling_attn_cuda, "inkling_attn_cuda");
    let bytes = build_synthetic_inkling2_package(&dir.0);
    let pkg = ExecutionPackage::parse(&bytes).unwrap().validate().unwrap();

    let base = mock_options(&dir.0);
    assert!(!base.marlin_m32_moe && !base.mxfp8_s3_moe && !base.serve_graph_buckets);
    let wave5 = Inkling2ExecutorOptions {
        max_step_tokens: 256,
        max_context: 1024,
        marlin_m16_moe: true,
        moe_fused_swiglu: true,
        fused_projections: true,
        fast_ops: true,
        fast_ops_v2: true,
        batched_message_gate: true,
        prefill_bm20_attn: true,
        verify_bm5_attn: true,
        greedy_argmax_fast: true,
        prefill_last_row_logits: true,
        ..base.clone()
    };
    let footprint = |options| {
        let before = mock::allocated_bytes();
        let executor = Inkling2Executor::load(&ctx, &pkg, &dirs, options).unwrap();
        (executor.vram_footprint(), mock::allocated_bytes() - before)
    };
    let before_default = footprint(base.clone());
    let before_wave5 = footprint(wave5.clone());
    assert!(matches!(
        Inkling2Executor::load(&ctx, &pkg, &dirs, Inkling2ExecutorOptions {
            marlin_m32_moe: true, ..wave5.clone()
        }),
        Err(ExecutorError::Manifest(msg)) if msg.contains("--inkling-moe-m32")
    ));
    assert!(matches!(
        Inkling2Executor::load(&ctx, &pkg, &dirs, Inkling2ExecutorOptions {
            mxfp8_s3_moe: true, ..wave5.clone()
        }),
        Err(ExecutorError::Manifest(msg)) if msg.contains("--inkling-mxfp8-s3")
    ));

    export_mock_kernel_pack(&dirs.inkling_moe_cuda, "inkling_moe_cuda");
    write_mock_m32_pack(&fast_dir, false);
    let manifest_path = dirs.inkling_moe_cuda.join("manifest.json");
    without_pack_entries(
        &manifest_path,
        &[WAVE12_MOE.as_slice(), &WAVE11_MOE, &WAVE10_MOE].concat(),
    );
    let mut wave6: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&manifest_path).unwrap()).unwrap();
    let entries = wave6["kernels"].as_array_mut().unwrap();
    entries.retain(|spec| {
        !spec["name"]
            .as_str()
            .unwrap()
            .starts_with("marlin_mxfp8_m32_k64_n256_")
    });
    for spec in entries {
        if let Some(max_tokens) = spec["constexprs"].get_mut("MAX_TOKENS")
            && *max_tokens == 1024
        {
            *max_tokens = 512.into();
        }
    }
    std::fs::write(&manifest_path, wave6.to_string()).unwrap();
    for (path, count) in [(&dirs.inkling_moe_cuda, 25), (&fast_dir, 15)] {
        let manifest = std::fs::read_to_string(path.join("manifest.json")).unwrap();
        assert_eq!(
            crate::executor::KernelManifest::parse_any(&manifest)
                .unwrap()
                .kernels
                .len(),
            count
        );
    }
    assert_eq!(footprint(base), before_default);
    assert_eq!(footprint(wave5.clone()), before_wave5);

    let mut wide = Inkling2ExecutorOptions {
        max_step_tokens: 512,
        marlin_m32_moe: true,
        mxfp8_s3_moe: true,
        prefill_last_row_logits: false,
        ..wave5
    };
    let fresh = std::fs::read_to_string(&manifest_path).unwrap();
    let mut stale: serde_json::Value = serde_json::from_str(&fresh).unwrap();
    stale["kernels"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|spec| spec["name"] == "marlin_moe_align16_e128_k8")
        .unwrap()["constexprs"]["MAX_TOKENS"] = 256.into();
    std::fs::write(&manifest_path, stale.to_string()).unwrap();
    mock::clear_calls();
    assert!(matches!(
        Inkling2Executor::load(&ctx, &pkg, &dirs, wide.clone()),
        Err(ExecutorError::Manifest(msg))
            if msg.contains("marlin_moe_align16_e128_k8 MAX_TOKENS=256")
    ));
    assert!(!mock::calls().contains(&Operation::MemoryAllocate));
    std::fs::write(&manifest_path, fresh).unwrap();

    let full = footprint(wide.clone());
    wide.prefill_last_row_logits = true;
    let before = mock::allocated_bytes();
    let mut exec = Inkling2Executor::load(&ctx, &pkg, &dirs, wide.clone()).unwrap();
    let saved = (512 * VOCAB_SIZE - logits_f32_elements(&wide, exec.max_verify_len)) * 4;
    assert!(saved > 0);
    assert_eq!(
        full.0.total_bytes - exec.vram_footprint().total_bytes,
        saved
    );
    assert_eq!(full.1 - (mock::allocated_bytes() - before), saved);
    assert_eq!(
        exec.scratch.marlin_c_tmp.len(),
        exec.kernels.sms() as usize * 4 * 32 * 256
    );
    assert_eq!(exec.kernels.max_align_tokens(32), 512);
    assert_eq!(moe_block_size_for_m(None, &wide, 31), 8);
    assert_eq!(moe_block_size_for_m(None, &wide, 383), 16);
    assert_eq!(moe_block_size_for_m(None, &wide, 384), 32);

    let request = exec.admit().unwrap();
    mock::clear_launches();
    exec.step_prefill(&[Inkling2StepRequest {
        request,
        token_ids: vec![7; 512],
    }])
    .unwrap();
    let launches = mock::launches();
    let count = |name: &str| launches.iter().filter(|l| l.name == name).count();
    assert_eq!(count("marlin_moe_align32_e128_k8"), NUM_VISITS);
    assert_eq!(count(M32_KERNEL_NAMES[1]), NUM_VISITS - 4);
    assert_eq!(count("marlin_mxfp8_m32_k64_n128_t128_s3_swiglu"), 4);
    assert_eq!(count("marlin_mxfp8_m32_k64_n128_t128_s3"), 4);
    assert!(
        launches
            .iter()
            .filter(|l| l.name == "marlin_moe_align32_e128_k8")
            .all(|l| l.arguments[4] == 512
                && l.arguments[5] == exec.scratch.sorted_token_ids.len() as u64)
    );

    mock::clear_launches();
    exec.step_greedy(&[Inkling2StepRequest {
        request,
        token_ids: vec![8],
    }])
    .unwrap();
    for suffix in ["", "_swiglu"] {
        let name = format!("marlin_mxfp8_m8_k64_n128_t128_s3{suffix}");
        let matches: Vec<_> = mock::launches()
            .into_iter()
            .filter(|l| l.name == name)
            .collect();
        assert_eq!(matches.len(), 4);
        assert!(
            matches
                .iter()
                .all(|l| l.shared_memory_bytes == mxfp8_cache_size(64, 128, 3, 8))
        );
    }
    drop(exec);
    dirs.marlin_moe_fast_config = Some(M32_KERNEL_NAMES[0].to_owned());
    let forced = Inkling2Executor::load(
        &ctx,
        &pkg,
        &dirs,
        Inkling2ExecutorOptions {
            moe_fused_swiglu: false,
            marlin_m32_moe: false,
            ..wide
        },
    )
    .unwrap();
    assert_eq!(forced.kernels.forced_moe_block_size(), Some(32));
}

#[test]
fn wave7_chunk_1024_checks_align_packs_and_keeps_n256_opt_in() {
    use crate::executor::marlin_fast::{
        M32_KERNEL_NAMES, M32_N256_KERNEL_NAMES, write_mock_m32_pack,
    };

    let ctx = mock_context();
    let dir = TempDir::new("wave7-chunk");
    let mut dirs = write_mock_kernel_packs_with_dspark(&dir.0);
    let fast_dir = dir.0.join("marlin_moe_fast");
    dirs.marlin_moe_fast = Some(fast_dir.clone());
    write_mock_m32_pack(&fast_dir, false);
    export_mock_kernel_pack(&dirs.inkling_moe_cuda, "inkling_moe_cuda");
    export_mock_kernel_pack(&dirs.inkling_attn_cuda, "inkling_attn_cuda");
    let bytes = build_synthetic_inkling2_package(&dir.0);
    let pkg = ExecutionPackage::parse(&bytes).unwrap().validate().unwrap();
    let base = Inkling2ExecutorOptions {
        max_slots: 1,
        max_context: 32768,
        max_step_tokens: 1024,
        prefill_bm20_attn: true,
        swa_splitk_attn: true,
        swa_splitk_fast: true,
        marlin_m16_moe: true,
        marlin_m32_moe: true,
        moe_fused_swiglu: true,
        prefill_last_row_logits: true,
        ..mock_options(&dir.0)
    };
    let reject = |options, expected: &str| {
        mock::clear_calls();
        assert!(
            matches!(
                Inkling2Executor::load(&ctx, &pkg, &dirs, options),
                Err(ExecutorError::Manifest(msg)) if msg.contains(expected)
            ),
            "expected {expected}"
        );
        assert!(!mock::calls().contains(&Operation::MemoryAllocate));
    };
    let n256 = Inkling2ExecutorOptions {
        marlin_m32_n256_moe: true,
        bm20_multiwave_attn: true,
        ..base.clone()
    };
    reject(
        Inkling2ExecutorOptions {
            marlin_m32_moe: false,
            ..n256.clone()
        },
        "--inkling-moe-m32-n256 requires --inkling-moe-m32",
    );
    reject(n256.clone(), "requires Wave 7 M32 N256");
    reject(
        Inkling2ExecutorOptions {
            bm20_multiwave_attn: true,
            prefill_bm20_attn: false,
            ..base.clone()
        },
        "--inkling-bm20-multiwave requires --inkling-prefill-bm20",
    );
    let align_manifest = dirs.inkling_moe_cuda.join("manifest.json");
    without_pack_entries(
        &align_manifest,
        &[WAVE12_MOE.as_slice(), &WAVE11_MOE, &WAVE10_MOE].concat(),
    );
    let fresh = std::fs::read(&align_manifest).unwrap();
    let older_options = [
        mock_options(&dir.0),
        Inkling2ExecutorOptions {
            max_step_tokens: 256,
            ..base.clone()
        },
    ];
    let footprint = |options| {
        let before = mock::allocated_bytes();
        let exec = Inkling2Executor::load(&ctx, &pkg, &dirs, options).unwrap();
        (exec.vram_footprint(), mock::allocated_bytes() - before)
    };
    let mut wave6: serde_json::Value = serde_json::from_slice(&fresh).unwrap();
    wave6["kernels"].as_array_mut().unwrap().retain_mut(|spec| {
        if let Some(capacity) = spec["constexprs"].get_mut("MAX_TOKENS")
            && *capacity == 1024
        {
            *capacity = 512.into();
        }
        !spec["name"]
            .as_str()
            .unwrap()
            .starts_with("marlin_mxfp8_m32_k64_n256_")
    });
    std::fs::write(&align_manifest, wave6.to_string()).unwrap();
    let baseline = older_options.clone().map(footprint);
    write_mock_m32_pack(&fast_dir, true);
    for block in [8, 16, 32] {
        let name = moe_align_kernel(block);
        let mut stale: serde_json::Value = serde_json::from_slice(&fresh).unwrap();
        stale["kernels"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|spec| spec["name"] == name)
            .unwrap()["constexprs"]["MAX_TOKENS"] = 512.into();
        std::fs::write(&align_manifest, stale.to_string()).unwrap();
        reject(n256.clone(), &format!("{name} MAX_TOKENS=512"));
    }
    let mut missing: serde_json::Value = serde_json::from_slice(&fresh).unwrap();
    missing["kernels"]
        .as_array_mut()
        .unwrap()
        .retain(|spec| spec["name"] != "marlin_mxfp8_m32_k64_n256_t128_s3_swiglu");
    std::fs::write(&align_manifest, missing.to_string()).unwrap();
    reject(n256.clone(), "requires Wave 7 M32 N256");
    std::fs::write(&align_manifest, fresh).unwrap();
    assert_eq!(older_options.map(footprint), baseline);

    let mut footprints = Vec::new();
    for (options, names, n) in [
        (base.clone(), M32_KERNEL_NAMES, 128),
        (n256, M32_N256_KERNEL_NAMES, 256),
    ] {
        let before = mock::allocated_bytes();
        let mut exec = Inkling2Executor::load(&ctx, &pkg, &dirs, options).unwrap();
        footprints.push((exec.vram_footprint(), mock::allocated_bytes() - before));
        for fused in [false, true] {
            assert_eq!(
                exec.kernels
                    .select_nvfp4(1024, 2304, 2304, 8, true, true, 32, fused)
                    .unwrap()
                    .spec
                    .name,
                names[usize::from(fused)],
            );
            assert_eq!(
                exec.kernels
                    .select_mxfp8(1024, 2304, 2304, 8, true, 32, fused, false)
                    .unwrap()
                    .spec
                    .constexprs["THREAD_N"],
                n,
            );
        }
        assert_eq!(
            exec.scratch.marlin_c_tmp.len(),
            exec.kernels.sms() as usize * 4 * 32 * 256
        );
        assert_eq!(exec.scratch.sorted_token_ids.len(), 12_288);
        assert!(exec.scratch.sorted_token_ids.len() >= 12_160);
        assert_eq!(exec.scratch.expert_ids.len(), 1_552);
        assert!(exec.scratch.expert_ids.len() >= 380);
        assert_eq!(exec.scratch.logits_f32.len(), 6 * 1024 * HIDDEN_SIZE);
        let request = exec.admit().unwrap();
        exec.slots[usize::from(request.slot)].committed_pos = 32768 - 1024 - 1;
        mock::clear_launches();
        let before_step = mock::allocated_bytes();
        exec.step_prefill(&[Inkling2StepRequest {
            request,
            token_ids: vec![7; 1024],
        }])
        .unwrap();
        assert_eq!(mock::allocated_bytes(), before_step);
        let launches = mock::launches();
        let (global_splits, swa_kernel, swa_y, swa_z) = if n == 256 {
            (8, SWA_BM20_SPLIT, 2, 8)
        } else {
            (3, "inkling_swa_prefill_bm20_cuda", 8, 1)
        };
        assert_eq!(
            launches
                .iter()
                .filter(|l| {
                    l.name == "inkling_global_prefill_bm20_cuda" && l.grid == [52, global_splits, 8]
                })
                .count(),
            NUM_GLOBAL_VISITS
        );
        assert_eq!(
            launches
                .iter()
                .filter(|l| { l.name == swa_kernel && l.grid == [52, swa_y, swa_z] })
                .count(),
            NUM_SWA_VISITS
        );
        assert_eq!(
            launches.iter().filter(|l| l.name == names[1]).count(),
            NUM_VISITS - 4
        );
        assert_eq!(
            launches
                .iter()
                .filter(|l| {
                    l.name == moe_align_kernel(32) && l.arguments[4..] == [1024, 12_288, 1_552]
                })
                .count(),
            NUM_VISITS
        );
    }
    assert_eq!(footprints[0], footprints[1]);
    let smaller = Inkling2Executor::load(
        &ctx,
        &pkg,
        &dirs,
        Inkling2ExecutorOptions {
            max_step_tokens: 256,
            ..base.clone()
        },
    )
    .unwrap()
    .vram_footprint();
    let large = footprints[0].0;
    assert!(large.scratch_bytes > smaller.scratch_bytes);
    assert_eq!(large.weights_bytes, smaller.weights_bytes);
    assert_eq!(
        large.total_bytes - smaller.total_bytes,
        large.scratch_bytes - smaller.scratch_bytes + large.swa_kv_bytes - smaller.swa_kv_bytes,
    );

    dirs.marlin_moe_fast_config = Some(M32_N256_KERNEL_NAMES[0].to_owned());
    let forced = Inkling2Executor::load(
        &ctx,
        &pkg,
        &dirs,
        Inkling2ExecutorOptions {
            moe_fused_swiglu: false,
            ..base
        },
    )
    .unwrap();
    assert_eq!(
        forced
            .kernels
            .select_nvfp4(1024, 2304, 2304, 8, true, true, 32, false)
            .unwrap()
            .spec
            .name,
        M32_N256_KERNEL_NAMES[0],
    );
    assert_eq!(
        forced
            .kernels
            .select_mxfp8(1024, 2304, 2304, 8, true, 32, false, false)
            .unwrap()
            .spec
            .constexprs["THREAD_N"],
        256,
    );
}

#[test]
fn wave7_and_wave8_vram_estimates_match_resident_mock_allocations() {
    use crate::executor::marlin_fast::write_mock_m32_pack;

    let ctx = mock_context();
    let dir = TempDir::new("wave7-vram");
    let mut dirs = write_mock_kernel_packs_with_dspark(&dir.0);
    let fast_dir = dir.0.join("marlin_moe_fast");
    write_mock_m32_pack(&fast_dir, true);
    dirs.marlin_moe_fast = Some(fast_dir);
    export_mock_kernel_pack(&dirs.inkling_moe_cuda, "inkling_moe_cuda");
    export_mock_kernel_pack(&dirs.inkling_attn_cuda, "inkling_attn_cuda");
    export_mock_kernel_pack(&dirs.inkling_ops_cuda, "inkling_ops_cuda");
    let bytes = build_synthetic_inkling2_package(&dir.0);
    let pkg = ExecutionPackage::parse(&bytes).unwrap().validate().unwrap();
    let options = Inkling2ExecutorOptions {
        max_slots: 2,
        max_context: 32768,
        max_step_tokens: 1024,
        fused_projections: true,
        fast_ops: true,
        fast_ops_v2: true,
        batched_message_gate: true,
        prefill_bm20_attn: true,
        bm20_multiwave_attn: true,
        swa_splitk_attn: true,
        swa_splitk_fast: true,
        marlin_m16_moe: true,
        marlin_m32_moe: true,
        marlin_m32_n256_moe: true,
        moe_fused_swiglu: true,
        fast_router_gemm: true,
        fused_moe_sconv: true,
        prefill_last_row_logits: true,
        ..mock_options(&dir.0)
    };

    let max_verify_len = validate_package_shape(&pkg, &options).unwrap();
    let footprint =
        Inkling2VramFootprint::estimate_for_options(&options, 74, true, max_verify_len).unwrap();
    assert_eq!(footprint.swa_kv_bytes, 640 << 20);
    assert_eq!(
        Inkling2VramFootprint::estimate(2, 32768, 1024, 74, true)
            .unwrap()
            .swa_kv_bytes,
        320 << 20
    );
    assert_eq!(mock::resident_bytes(), 0);
    let exec = Inkling2Executor::load(&ctx, &pkg, &dirs, options).unwrap();
    assert_eq!(footprint, exec.vram_footprint());
    assert_eq!(footprint.weights_bytes, weight_buffer_bytes(&exec.weights));
    assert_eq!(footprint.total_bytes, mock::resident_bytes());
    let wave8 = Inkling2ExecutorOptions {
        bm20_weighted_attn: true,
        fused_moe_sconv_v2: true,
        attnres_v3: true,
        ..exec.options.clone()
    };
    drop(exec);
    assert_eq!(mock::resident_bytes(), 0);
    let wave8_footprint =
        Inkling2VramFootprint::estimate_for_options(&wave8, 74, true, max_verify_len).unwrap();
    assert_eq!(wave8_footprint, footprint);
    let exec = Inkling2Executor::load(&ctx, &pkg, &dirs, wave8).unwrap();
    assert_eq!(wave8_footprint, exec.vram_footprint());
    assert_eq!(wave8_footprint.total_bytes, mock::resident_bytes());
    drop(exec);
    assert_eq!(mock::resident_bytes(), 0);
}

#[test]
fn wave7_bm20_multiwave_split_counts() {
    for (m, global_splits) in [(256_usize, 12), (512, 6), (1024, 3)] {
        let groups = m.div_ceil(20);
        assert_eq!(swa_bm20_multiwave_splits(groups, 1023, 1024, 108), 3);
        assert_eq!(
            global_bm20_multiwave_splits(groups, 32767, 108),
            global_splits
        );
    }
    assert_eq!(swa_bm20_multiwave_splits(13, 191, 1024, 108), 1);
    assert_eq!(
        global_bm20_multiwave_splits(13, 255, 108),
        global_attn_splits(13, 255, 108)
    );
}

#[test]
fn wave7_ops_dispatch_and_capture_with_serving_graphs() {
    let ctx = mock_context();
    let dir = TempDir::new("wave7-ops");
    let dirs = write_mock_kernel_packs_with_dspark(&dir.0);
    let bytes = build_synthetic_inkling2_package(&dir.0);
    let pkg = ExecutionPackage::parse(&bytes).unwrap().validate().unwrap();
    let base = Inkling2ExecutorOptions {
        cuda_graph: true,
        serve_graph_buckets: true,
        ..mock_options(&dir.0)
    };
    let reject = |options, expected: &str| {
        mock::clear_calls();
        assert!(matches!(
            Inkling2Executor::load(&ctx, &pkg, &dirs, options),
            Err(ExecutorError::Manifest(msg)) if msg.contains(expected)
        ));
        assert!(!mock::calls().contains(&Operation::MemoryAllocate));
    };
    reject(
        Inkling2ExecutorOptions {
            fast_router_gemm: true,
            ..base.clone()
        },
        "--inkling-fast-router-gemm requires",
    );
    reject(
        Inkling2ExecutorOptions {
            fused_moe_sconv: true,
            ..base.clone()
        },
        "--inkling-fused-moe-sconv requires",
    );
    export_mock_kernel_pack(&dirs.inkling_ops_cuda, "inkling_ops_cuda");
    let path = dirs.inkling_ops_cuda.join("manifest.json");
    let fresh = std::fs::read(&path).unwrap();
    for missing in [MOE_SCONV_W16, MOE_REDUCE_VEC8] {
        let mut incomplete: serde_json::Value = serde_json::from_slice(&fresh).unwrap();
        incomplete["kernels"]
            .as_array_mut()
            .unwrap()
            .retain(|spec| spec["name"] != missing);
        std::fs::write(&path, incomplete.to_string()).unwrap();
        reject(
            Inkling2ExecutorOptions {
                fused_moe_sconv: true,
                fused_projections: true,
                ..base.clone()
            },
            "--inkling-fused-moe-sconv requires",
        );
    }
    std::fs::write(&path, fresh).unwrap();

    for fused_projections in [true, false] {
        let mut exec = Inkling2Executor::load(
            &ctx,
            &pkg,
            &dirs,
            Inkling2ExecutorOptions {
                fast_router_gemm: true,
                fused_moe_sconv: true,
                fused_projections,
                ..base.clone()
            },
        )
        .unwrap();
        assert_eq!(exec.fused_projections_active(), fused_projections);
        let requests: Vec<_> = (0..4).map(|_| exec.admit().unwrap()).collect();
        let gate_out = exec.scratch.router_logits_bf16.address();
        let gate_in = exec.scratch.mlp_in_bf16.address();
        let gate_weights: HashSet<_> = exec
            .weights
            .layers
            .iter()
            .map(|layer| layer.gate_weight.address())
            .collect();
        for (b, tokens) in [(1, 1), (4, 4), (4, 5)] {
            let m = b * tokens;
            let verify = tokens > 1;
            let uses_w16 = fused_projections && !verify;
            let inputs: Vec<_> = requests[..b]
                .iter()
                .map(|&request| Inkling2StepRequest {
                    request,
                    token_ids: vec![7; tokens],
                })
                .collect();
            let mut step = || {
                if verify {
                    exec.step_verify(&inputs).unwrap();
                    exec.commit(
                        &requests[..b]
                            .iter()
                            .map(|&request| (request, 0))
                            .collect::<Vec<_>>(),
                    )
                    .unwrap();
                } else {
                    exec.step(&inputs).unwrap();
                }
            };
            mock::clear_calls();
            blas_mock::clear_calls();
            step();
            assert!(mock::calls().contains(&Operation::StreamBeginCapture));
            assert_eq!(blas_mock::heuristics_during_capture(), 0);
            let captured = mock::captured_launches();
            let cu_blas_router = blas_mock::calls()
                .iter()
                .filter(|call| {
                    matches!(call, blas_mock::Call::Matmul { a, b, d, .. }
                    if gate_weights.contains(a) && *b == gate_in && *d == gate_out)
                })
                .count();
            assert_eq!(cu_blas_router, if m > 16 { NUM_VISITS } else { 0 });
            let launches = |name| captured.iter().filter(move |kernel| kernel.name == name);
            let routers: Vec<_> = launches(ROUTER_GEMM).collect();
            assert_eq!(routers.len(), if m <= 16 { NUM_VISITS } else { 0 });
            assert!(routers.iter().all(|k| {
                k.grid == [128, 1, 1]
                    && k.block == [128, 1, 1]
                    && k.shared_memory_bytes == 0
                    && k.arguments[0] == gate_in
                    && gate_weights.contains(&k.arguments[1])
                    && k.arguments[2] == gate_out
                    && k.arguments[3..] == [m as u64, 128, 2304]
            }));
            let wide: Vec<_> = launches(MOE_SCONV_W16).collect();
            assert_eq!(wide.len(), if uses_w16 { NUM_VISITS } else { 0 });
            assert!(wide.iter().all(|k| {
                k.grid == [b as u32, 144, 1]
                    && k.block == [32, 1, 1]
                    && k.shared_memory_bytes == 0
                    && k.arguments[10..] == [b as u64, 2304, SCONV_WINDOW_STRIDE as u64, 0, 1, 3]
            }));
            let vec8: Vec<_> = launches(MOE_REDUCE_VEC8).collect();
            assert_eq!(vec8.len(), if uses_w16 { 0 } else { NUM_VISITS });
            assert!(vec8.iter().all(|k| {
                k.grid == [m as u32, 3, 1]
                    && k.block == [128, 1, 1]
                    && k.shared_memory_bytes == 0
                    && k.arguments[3..] == [m as u64, 2304, 1]
            }));
            assert_eq!(launches("moe_reduce_top8_bf16_cuda").count(), 0);
            assert_eq!(launches("static_sconv4_moe_epilogue_cuda").count(), 0);
            mock::clear_calls();
            step();
            assert!(mock::calls().contains(&Operation::GraphLaunch));
            assert!(!mock::calls().contains(&Operation::StreamBeginCapture));
        }
    }
}

#[test]
fn wave8_flags_reject_missing_pack_entries_before_allocating() {
    let ctx = mock_context();
    let dir = TempDir::new("wave8-stale");
    let dirs = write_mock_kernel_packs_with_dspark(&dir.0);
    export_mock_kernel_pack(&dirs.inkling_attn_cuda, "inkling_attn_cuda");
    export_mock_kernel_pack(&dirs.inkling_ops_cuda, "inkling_ops_cuda");
    let bytes = build_synthetic_inkling2_package(&dir.0);
    let pkg = ExecutionPackage::parse(&bytes).unwrap().validate().unwrap();
    let base = mock_options(&dir.0);
    let weighted = Inkling2ExecutorOptions {
        bm20_weighted_attn: true,
        prefill_bm20_attn: true,
        ..base.clone()
    };
    let moe = Inkling2ExecutorOptions {
        fused_moe_sconv_v2: true,
        ..base.clone()
    };
    let attnres = Inkling2ExecutorOptions {
        fast_ops: true,
        attnres_v3: true,
        ..base
    };
    let reject = |options, expected: &str| {
        mock::clear_calls();
        let result = Inkling2Executor::load(&ctx, &pkg, &dirs, options);
        assert!(
            matches!(&result, Err(ExecutorError::Manifest(msg)) if msg.contains(expected)),
            "expected {expected:?}, got {:?}",
            result.err()
        );
        assert!(!mock::calls().contains(&Operation::MemoryAllocate));
    };
    reject(
        Inkling2ExecutorOptions {
            prefill_bm20_attn: false,
            ..weighted.clone()
        },
        "--inkling-bm20-weighted requires --inkling-prefill-bm20",
    );
    reject(
        Inkling2ExecutorOptions {
            fast_ops: false,
            ..attnres.clone()
        },
        "--inkling-attnres-v3 requires --inkling-fast-ops",
    );

    let attn_path = dirs.inkling_attn_cuda.join("manifest.json");
    without_pack_entries(&attn_path, &[GLOBAL_BM20_WEIGHTED]);
    reject(weighted, "--inkling-bm20-weighted requires");
    let ops_path = dirs.inkling_ops_cuda.join("manifest.json");
    let fresh = without_pack_entries(&ops_path, &WAVE8_OPS);
    reject(moe.clone(), "--inkling-fused-moe-sconv-v2 requires");
    reject(attnres.clone(), "--inkling-attnres-v3 requires");
    std::fs::write(&ops_path, fresh).unwrap();
    for (missing, options, flag) in [
        (MOE_SCONV_VEC8, &moe, "--inkling-fused-moe-sconv-v2"),
        (MOE_SCONV_TILED, &moe, "--inkling-fused-moe-sconv-v2"),
        (MOE_SCONV_ADVANCE, &moe, "--inkling-fused-moe-sconv-v2"),
        (MOE_REDUCE_VEC8, &moe, "--inkling-fused-moe-sconv-v2"),
        (ATTN_RESIDUAL_V3, &attnres, "--inkling-attnres-v3"),
        (ATTN_RESIDUAL_NORM_V3, &attnres, "--inkling-attnres-v3"),
    ] {
        let fresh = without_pack_entries(&ops_path, &[missing]);
        reject(options.clone(), flag);
        std::fs::write(&ops_path, fresh).unwrap();
    }
}

#[test]
fn wave8_attention_dispatch_preserves_the_wave7_trace_by_default() {
    let ctx = mock_context();
    let dir = TempDir::new("wave8-attention");
    let dirs = write_mock_kernel_packs_with_dspark(&dir.0);
    export_mock_kernel_pack(&dirs.inkling_attn_cuda, "inkling_attn_cuda");
    export_mock_kernel_pack(&dirs.inkling_ops_cuda, "inkling_ops_cuda");
    let bytes = build_synthetic_inkling2_package(&dir.0);
    let pkg = ExecutionPackage::parse(&bytes).unwrap().validate().unwrap();
    let options = Inkling2ExecutorOptions {
        fast_ops: true,
        fast_ops_v2: true,
        fused_projections: true,
        fused_moe_sconv: true,
        prefill_bm20_attn: true,
        bm20_multiwave_attn: true,
        ..mock_options(&dir.0)
    };
    assert!(!options.bm20_weighted_attn && !options.attnres_v3 && !options.fused_moe_sconv_v2);
    let trace = |options| {
        let mut exec = Inkling2Executor::load(&ctx, &pkg, &dirs, options).unwrap();
        let request = exec.admit().unwrap();
        exec.slots[usize::from(request.slot)].committed_pos = 1100;
        mock::clear_launches();
        exec.step_prefill(&[Inkling2StepRequest {
            request,
            token_ids: vec![7; 21],
        }])
        .unwrap();
        mock::launches()
    };
    let attn_path = dirs.inkling_attn_cuda.join("manifest.json");
    let ops_path = dirs.inkling_ops_cuda.join("manifest.json");
    let fresh_attn = without_pack_entries(&attn_path, &[GLOBAL_BM20_WEIGHTED]);
    let fresh_ops = without_pack_entries(&ops_path, &WAVE8_OPS);
    let wave7 = trace(options.clone());
    std::fs::write(attn_path, fresh_attn).unwrap();
    std::fs::write(ops_path, fresh_ops).unwrap();
    let default = trace(options.clone());
    let signature = |launch: &mock::LaunchRecord| {
        (
            launch.name.clone(),
            launch.grid,
            launch.block,
            launch.shared_memory_bytes,
        )
    };
    assert!(
        wave7
            .iter()
            .map(signature)
            .eq(default.iter().map(signature))
    );

    let enabled = trace(Inkling2ExecutorOptions {
        bm20_weighted_attn: true,
        attnres_v3: true,
        ..options
    });
    assert_eq!(wave7.len(), enabled.len());
    let mut counts = (0, 0, 0);
    for (before, after) in wave7.iter().zip(&enabled) {
        let (expected, scalar_at) = match before.name.as_str() {
            "inkling_global_prefill_bm20_cuda" => {
                counts.0 += 1;
                assert_eq!(after.grid[0], 2);
                assert_eq!(after.grid[2], KV_HEADS as u32);
                assert!(after.grid[1] > 1);
                (GLOBAL_BM20_WEIGHTED, 13)
            }
            "attn_residual_fast_v2_cuda" => {
                counts.1 += 1;
                (ATTN_RESIDUAL_V3, 4)
            }
            "attn_residual_rmsnorm_bf16_cuda" => {
                counts.2 += 1;
                (ATTN_RESIDUAL_NORM_V3, 5)
            }
            other => (other, before.arguments.len()),
        };
        assert_eq!(after.name, expected);
        assert_eq!(after.grid, before.grid);
        assert_eq!(after.block, before.block);
        assert_eq!(after.shared_memory_bytes, before.shared_memory_bytes);
        assert_eq!(after.arguments[scalar_at..], before.arguments[scalar_at..]);
    }
    assert_eq!(counts.0, NUM_GLOBAL_VISITS);
    let message_visits = CORE_LEN * (NUM_PASSES - 1);
    assert_eq!(counts.1, message_visits * 3);
    assert_eq!(counts.2, (NUM_VISITS - message_visits) * 2);
}

#[test]
fn wave8_moe_sconv_capture_uses_the_sequence_tile_count() {
    let ctx = mock_context();
    let dir = TempDir::new("wave8-moe-sconv");
    let dirs = write_mock_kernel_packs_with_dspark(&dir.0);
    export_mock_kernel_pack(&dirs.inkling_ops_cuda, "inkling_ops_cuda");
    let bytes = build_synthetic_inkling2_package(&dir.0);
    let pkg = ExecutionPackage::parse(&bytes).unwrap().validate().unwrap();
    let options = Inkling2ExecutorOptions {
        cuda_graph: true,
        full_graph_buckets: true,
        fast_ops: true,
        fused_projections: true,
        fused_moe_sconv: true,
        fused_moe_sconv_v2: true,
        ..mock_options(&dir.0)
    };
    let mut exec = Inkling2Executor::load(&ctx, &pkg, &dirs, options.clone()).unwrap();
    let requests = [exec.admit().unwrap(), exec.admit().unwrap()];

    for (lengths, verify, tiles) in [
        (&[1][..], false, 0),
        (&[4][..], true, 0),
        (&[8][..], true, 0),
        (&[4, 4][..], true, 0),
        (&[1, 33][..], false, 3),
        (&[16, 18][..], false, 2),
        (&[1, 63][..], false, 3),
        (&[32, 32][..], false, 2),
    ] {
        let b = lengths.len();
        let m = lengths.iter().sum::<usize>();
        let inputs: Vec<_> = requests
            .iter()
            .zip(lengths)
            .map(|(&request, &len)| Inkling2StepRequest {
                request,
                token_ids: vec![7; len],
            })
            .collect();
        let mut step = || {
            if verify {
                exec.step_verify(&inputs).unwrap();
                let accepted: Vec<_> = requests[..b].iter().map(|&request| (request, 0)).collect();
                exec.commit(&accepted).unwrap();
            } else {
                exec.step(&inputs).unwrap();
            }
        };

        mock::clear_calls();
        step();
        assert!(mock::calls().contains(&Operation::StreamBeginCapture));
        let graph = *mock::graph_launches().last().unwrap();
        let captured = mock::captured_launches();
        assert!(captured.iter().all(|launch| {
            !launch.name.starts_with("moe_reduce_top8") && launch.name != MOE_SCONV_W16
        }));
        let (kernel, grid_x) = if tiles > 0 {
            (MOE_SCONV_TILED, tiles)
        } else {
            (MOE_SCONV_VEC8, b as u32)
        };
        let launches: Vec<_> = captured
            .iter()
            .enumerate()
            .filter(|(_, launch)| launch.name == kernel)
            .collect();
        assert_eq!(launches.len(), NUM_VISITS, "lengths={lengths:?}");
        for (index, launch) in launches {
            assert_eq!(launch.grid, [grid_x, 144, 1]);
            assert_eq!(launch.block, [32, 1, 1]);
            assert_eq!(
                launch.arguments[10..],
                [
                    b as u64,
                    HIDDEN_SIZE as u64,
                    SCONV_WINDOW_STRIDE as u64,
                    u64::from(verify),
                    1,
                    3
                ]
            );
            if tiles > 0 {
                let advance = &captured[index + 1];
                assert_eq!(advance.name, MOE_SCONV_ADVANCE);
                assert_eq!(advance.grid, [b as u32, 144, 1]);
                assert_eq!(advance.block, [32, 1, 1]);
                assert_eq!(
                    advance.arguments,
                    [0, 1, 3, 8, 9, 10, 11, 14].map(|i| launch.arguments[i])
                );
            }
        }
        assert_eq!(
            captured
                .iter()
                .filter(|launch| launch.name == MOE_SCONV_ADVANCE)
                .count(),
            if tiles > 0 { NUM_VISITS } else { 0 }
        );
        mock::clear_calls();
        step();
        assert!(!mock::calls().contains(&Operation::StreamBeginCapture));
        assert_eq!(mock::graph_launches().last(), Some(&graph));
        assert!(exec.graphs.keys().any(|key| {
            key.m == m
                && key.batch_seqs == b
                && key.record_window == verify
                && key.moe_sconv_tiles == tiles
        }));
    }
    for m in [34, 64] {
        let key = *exec
            .graphs
            .keys()
            .find(|key| key.m == m && key.moe_sconv_tiles == 3)
            .unwrap();
        assert!(exec.graphs.contains_key(&GraphBucketKey {
            moe_sconv_tiles: 2,
            ..key
        }));
    }

    let mut fallback = Inkling2Executor::load(
        &ctx,
        &pkg,
        &dirs,
        Inkling2ExecutorOptions {
            cuda_graph: false,
            full_graph_buckets: false,
            fused_projections: false,
            fused_moe_sconv: false,
            ..options.clone()
        },
    )
    .unwrap();
    let request = fallback.admit().unwrap();
    mock::clear_launches();
    fallback
        .step(&[Inkling2StepRequest {
            request,
            token_ids: vec![7],
        }])
        .unwrap();
    let launches = mock::launches();
    assert_eq!(
        launches
            .iter()
            .filter(|launch| launch.name == MOE_REDUCE_VEC8 && launch.grid == [1, 3, 1])
            .count(),
        NUM_VISITS
    );
    assert!(launches.iter().all(|launch| {
        ![
            MOE_SCONV_VEC8,
            MOE_SCONV_TILED,
            MOE_SCONV_ADVANCE,
            "moe_reduce_top8_bf16_cuda",
        ]
        .contains(&launch.name.as_str())
    }));

    // Above FULL_GRAPH_MAX_M (prefill chunks), Wave 8 keeps weighted BM20 while routing MoE sconv
    // and AttnRes through the higher-throughput M > 64 prefill paths.
    export_mock_kernel_pack(&dirs.inkling_attn_cuda, "inkling_attn_cuda");
    let mut prefill_exec = Inkling2Executor::load(
        &ctx,
        &pkg,
        &dirs,
        Inkling2ExecutorOptions {
            cuda_graph: false,
            full_graph_buckets: false,
            fast_ops_v2: true,
            attnres_v3: true,
            prefill_bm20_attn: true,
            bm20_weighted_attn: true,
            ..options
        },
    )
    .unwrap();
    let req = prefill_exec.admit().unwrap();
    mock::clear_launches();
    prefill_exec
        .step_prefill(&[Inkling2StepRequest {
            request: req,
            token_ids: vec![7; 80],
        }])
        .unwrap();
    let prefill_launches = mock::launches();
    assert!(
        prefill_launches
            .iter()
            .any(|l| l.name == GLOBAL_BM20_WEIGHTED)
    );
    assert_eq!(
        prefill_launches
            .iter()
            .filter(|l| l.name == MOE_REDUCE_VEC8)
            .count(),
        NUM_VISITS
    );
    assert!(prefill_launches.iter().all(|l| {
        ![
            MOE_SCONV_TILED,
            MOE_SCONV_ADVANCE,
            ATTN_RESIDUAL_V3,
            ATTN_RESIDUAL_NORM_V3,
        ]
        .contains(&l.name.as_str())
    }));
}

#[test]
fn serving_graphs_warm_uniform_verify_skip_prefill_and_keep_hot_buckets() {
    use crate::cuda::cublaslt::mock::Call;

    let ctx = mock_context();
    let dir = TempDir::new("serve-graphs");
    let dirs = write_mock_kernel_packs(&dir.0, false);
    let bytes = build_synthetic_inkling2_package(&dir.0);
    let pkg = ExecutionPackage::parse(&bytes).unwrap().validate().unwrap();
    let plain = Inkling2ExecutorOptions {
        max_slots: 16,
        max_context: 512,
        cuda_graph: true,
        ..mock_options(&dir.0)
    };
    let baseline = Inkling2Executor::load(&ctx, &pkg, &dirs, plain.clone()).unwrap();
    let before = mock::allocated_bytes();
    let mut executor = Inkling2Executor::load(
        &ctx,
        &pkg,
        &dirs,
        Inkling2ExecutorOptions {
            serve_graph_buckets: true,
            ..plain
        },
    )
    .unwrap();
    assert_eq!(executor.vram_footprint(), baseline.vram_footprint());
    assert_eq!(mock::allocated_bytes() - before, before);
    drop(baseline);

    let slots: Vec<_> = (0..16).map(|_| executor.admit().unwrap()).collect();
    let requests = |batch: usize, width: usize| -> Vec<_> {
        slots[..batch]
            .iter()
            .map(|&request| Inkling2StepRequest {
                request,
                token_ids: vec![1; width],
            })
            .collect()
    };
    let verify = |executor: &mut Inkling2Executor<'_>, reqs: &[Inkling2StepRequest]| {
        executor.step_verify(reqs).unwrap();
        let commits: Vec<_> = reqs.iter().map(|r| (r.request, 0)).collect();
        executor.commit(&commits).unwrap();
    };
    for width in [1, 4] {
        mock::clear_calls();
        executor.step_prefill(&requests(4, width)).unwrap();
        assert!(!mock::calls().contains(&Operation::StreamBeginCapture));
    }
    let mut ragged = requests(4, 4);
    ragged[0].token_ids.pop();
    ragged[1].token_ids.push(1);
    mock::clear_calls();
    verify(&mut executor, &ragged);
    assert_eq!(executor.graph_bucket_count(), 0);
    let decode = requests(4, 1);
    executor.step(&decode).unwrap();
    let hot = *executor.graph_order.back().unwrap();
    for batch in [4, 8, 14] {
        mock::clear_calls();
        blas_mock::clear_calls();
        verify(&mut executor, &requests(batch, 4));
        assert!(mock::calls().contains(&Operation::StreamBeginCapture));
        assert_eq!(blas_mock::heuristics_during_capture(), 0);
        assert!(
            !blas_mock::calls()
                .iter()
                .any(|call| matches!(call, Call::Heuristic { .. }))
        );
    }

    executor.step(&decode).unwrap();
    assert_eq!(executor.graph_order.back(), Some(&hot));
    for batch in 1..=16 {
        for width in 1..=4 {
            if executor.graph_bucket_count() == MAX_GRAPH_BUCKETS {
                break;
            }
            verify(&mut executor, &requests(batch, width));
        }
    }
    assert_eq!(executor.graph_bucket_count(), MAX_GRAPH_BUCKETS);
    assert_eq!(executor.graph_order.front(), Some(&hot));

    // Refresh decode just before the next insertion so its old neighbor is evicted.
    mock::clear_calls();
    executor.step(&decode).unwrap();
    assert!(!mock::calls().contains(&Operation::StreamBeginCapture));
    assert_eq!(executor.graph_order.back(), Some(&hot));
    let cold = *executor.graph_order.front().unwrap();
    verify(&mut executor, &requests(7, 7));
    assert_eq!(executor.graph_bucket_count(), MAX_GRAPH_BUCKETS);
    assert!(executor.graphs.contains_key(&hot));
    assert!(!executor.graphs.contains_key(&cold));
}

#[test]
fn wave9_kernels_are_required_before_device_allocation() {
    let ctx = mock_context();
    let dir = TempDir::new("wave9-stale");
    let dirs = write_mock_kernel_packs_with_dspark(&dir.0);
    export_mock_kernel_pack(&dirs.inkling_attn_cuda, "inkling_attn_cuda");
    export_mock_kernel_pack(&dirs.inkling_ops_cuda, "inkling_ops_cuda");
    let bytes = build_synthetic_inkling2_package(&dir.0);
    let pkg = ExecutionPackage::parse(&bytes).unwrap().validate().unwrap();
    let options = Inkling2ExecutorOptions {
        prefill_bm20_attn: true,
        fast_ops: true,
        swa_bm20_tc: true,
        fast_attn_merge: true,
        mgate_vec4: true,
        ..mock_options(&dir.0)
    };
    for (path, flag, kernels) in [
        (
            &dirs.inkling_attn_cuda,
            "--inkling-swa-bm20-tc",
            &[SWA_BM20_TC, SWA_BM20_TC_SPLIT][..],
        ),
        (
            &dirs.inkling_attn_cuda,
            "--inkling-fast-attn-merge",
            &[FAST_ATTN_MERGE],
        ),
        (&dirs.inkling_ops_cuda, "--inkling-mgate-vec4", &WAVE9_OPS),
    ] {
        let path = path.join("manifest.json");
        for &name in kernels {
            let full = without_pack_entries(&path, &[name]);
            mock::clear_calls();
            let error = Inkling2Executor::load(&ctx, &pkg, &dirs, options.clone())
                .err()
                .expect("missing Wave 9 kernel must be rejected");
            assert!(matches!(error, ExecutorError::Manifest(message) if message.contains(flag)));
            assert!(
                !mock::calls().contains(&Operation::MemoryAllocate),
                "{name}"
            );
            std::fs::write(&path, full).unwrap();
        }
    }
}

#[test]
fn wave9_eager_and_graph_dispatch_preserve_wave8_launch_contracts() {
    let ctx = mock_context();
    let dir = TempDir::new("wave9-dispatch");
    let dirs = write_mock_kernel_packs_with_dspark(&dir.0);
    export_mock_kernel_pack(&dirs.inkling_attn_cuda, "inkling_attn_cuda");
    export_mock_kernel_pack(&dirs.inkling_ops_cuda, "inkling_ops_cuda");
    let bytes = build_synthetic_inkling2_package(&dir.0);
    let pkg = ExecutionPackage::parse(&bytes).unwrap().validate().unwrap();
    let options = Inkling2ExecutorOptions {
        prefill_bm20_attn: true,
        swa_splitk_attn: true,
        swa_splitk_fast: true,
        verify_bm5_attn: true,
        fast_ops: true,
        fast_ops_v2: true,
        fused_projections: true,
        batched_message_gate: true,
        ..mock_options(&dir.0)
    };
    assert!(!options.swa_bm20_tc && !options.fast_attn_merge && !options.mgate_vec4);
    let mut eager = Inkling2Executor::load(&ctx, &pkg, &dirs, options.clone()).unwrap();
    let mut wave9 = Inkling2Executor::load(
        &ctx,
        &pkg,
        &dirs,
        Inkling2ExecutorOptions {
            swa_bm20_tc: true,
            fast_attn_merge: true,
            mgate_vec4: true,
            ..options
        },
    )
    .unwrap();
    assert_eq!(eager.vram_footprint(), wave9.vram_footprint());

    let mut graph = Inkling2Executor::load(
        &ctx,
        &pkg,
        &dirs,
        Inkling2ExecutorOptions {
            cuda_graph: true,
            full_graph_buckets: true,
            ..wave9.options.clone()
        },
    )
    .unwrap();
    let requests = [
        eager.admit().unwrap(),
        wave9.admit().unwrap(),
        graph.admit().unwrap(),
    ];
    let cases = [
        (1, 1100, false, 0, 8),
        (4, 1100, true, 5, 8),
        (21, 16, false, 20, 1),
        (21, 1100, false, 20, 5),
    ];
    let mut bm20_graphs = Vec::new();
    for (m, pos, verify, width, splits) in cases {
        let run = |exec: &mut Inkling2Executor<'_>, request| {
            exec.slots[0].committed_pos = pos;
            let input = [Inkling2StepRequest {
                request,
                token_ids: vec![7; m],
            }];
            if verify {
                exec.step_verify(&input).unwrap();
                exec.commit(&[(request, 0)]).unwrap();
            } else {
                exec.step(&input).unwrap();
            }
        };
        mock::clear_launches();
        run(&mut eager, requests[0]);
        let legacy = mock::launches();
        mock::clear_launches();
        run(&mut wave9, requests[1]);
        let upgraded = mock::launches();
        assert_eq!(legacy.len(), upgraded.len());

        let mut counts = [0; 6];
        for (before, after) in legacy.iter().zip(&upgraded) {
            let upgrade = match before.name.as_str() {
                "inkling_swa_prefill_bm20_cuda" => Some((0, SWA_BM20_TC, 16)),
                SWA_BM20_SPLIT => Some((1, SWA_BM20_TC_SPLIT, 18)),
                "inkling_global_attn_merge_cuda" => Some((2, FAST_ATTN_MERGE, 6)),
                "dual_rmsnorm_concat_bf16_cuda" => Some((3, DUAL_RMSNORM_VEC4, 6)),
                "batched_dual_rmsnorm_concat_bf16_cuda" => Some((4, BATCHED_DUAL_RMSNORM_VEC4, 8)),
                "message_gate_apply_fg_rmsnorm_bf16_cuda" => Some((5, MGATE_RMSNORM_VEC4, 11)),
                _ => None,
            };
            if let Some((index, name, args)) = upgrade {
                counts[index] += 1;
                assert_eq!(after.name, name);
                assert_eq!(after.arguments.len(), args);
                let scalar_offset = [12, 13, 5, 3, 3, 5][index];
                assert_eq!(
                    after.arguments[scalar_offset..],
                    before.arguments[scalar_offset..]
                );
                match index {
                    0 => assert_eq!(after.grid, [2, 8, 1]),
                    1 => assert_eq!(after.grid, [2, splits, 8]),
                    2 => assert_eq!(after.grid, [m as u32, 6, 1]),
                    3 => assert_eq!(after.grid, [m as u32, 1, 1]),
                    4 => assert_eq!(after.grid, [m as u32, 3, 1]),
                    5 => assert_eq!(after.grid, [m as u32, after.arguments[7] as u32, 1]),
                    _ => unreachable!(),
                }
            } else {
                assert_eq!(before.name, after.name);
            }
            assert_eq!(before.grid, after.grid);
            assert_eq!(before.block, after.block);
            assert_eq!(before.shared_memory_bytes, after.shared_memory_bytes);
        }
        let swa_visits = NUM_VISITS - NUM_GLOBAL_VISITS;
        let message_visits = CORE_LEN * (NUM_PASSES - 1);
        assert_eq!(
            counts,
            [
                if width == 20 && splits == 1 {
                    swa_visits
                } else {
                    0
                },
                if width == 20 && splits > 1 {
                    swa_visits
                } else {
                    0
                },
                if splits == 1 {
                    NUM_GLOBAL_VISITS
                } else {
                    NUM_VISITS
                },
                message_visits,
                message_visits,
                2 * message_visits,
            ]
        );

        mock::clear_calls();
        blas_mock::clear_calls();
        run(&mut graph, requests[2]);
        assert!(mock::calls().contains(&Operation::StreamBeginCapture));
        assert_eq!(blas_mock::heuristics_during_capture(), 0);
        let handle = *mock::graph_launches().last().unwrap();
        let captured = mock::captured_launches();
        let is_wave9 = |launch: &&mock::LaunchRecord| {
            [
                SWA_BM20_TC,
                SWA_BM20_TC_SPLIT,
                FAST_ATTN_MERGE,
                DUAL_RMSNORM_VEC4,
                BATCHED_DUAL_RMSNORM_VEC4,
                MGATE_RMSNORM_VEC4,
            ]
            .contains(&launch.name.as_str())
        };
        let signature =
            |k: &mock::LaunchRecord| (k.name.clone(), k.grid, k.block, k.arguments.len());
        assert!(
            captured
                .iter()
                .filter(is_wave9)
                .map(signature)
                .eq(upgraded.iter().filter(is_wave9).map(signature))
        );
        assert!(graph.graphs.keys().any(|key| key.m == m
            && key.group_width == width
            && key.swa_splits == splits
            && key.record_window == verify));
        if width == 20 {
            bm20_graphs.push(handle);
        }

        mock::clear_calls();
        run(&mut graph, requests[2]);
        assert!(!mock::calls().contains(&Operation::StreamBeginCapture));
        assert_eq!(mock::graph_launches().last(), Some(&handle));
    }
    assert_ne!(bm20_graphs[0], bm20_graphs[1]);
}

#[test]
fn wave9_autotunes_loaded_inkling_shapes_without_device_allocations() {
    let ctx = mock_context();
    let dir = TempDir::new("wave9-autotune");
    let dirs = write_mock_kernel_packs_with_dspark(&dir.0);
    export_mock_kernel_pack(&dirs.inkling_moe_cuda, "inkling_moe_cuda");
    export_mock_kernel_pack(&dirs.inkling_ops_cuda, "inkling_ops_cuda");
    let bytes = build_synthetic_inkling2_package(&dir.0);
    let pkg = ExecutionPackage::parse(&bytes).unwrap().validate().unwrap();
    let base = mock_options(&dir.0);
    assert!(!base.autotune_cublaslt);

    let h = HIDDEN_SIZE as u64;
    let rank = GATE_RANK as u64;
    for options in [
        Inkling2ExecutorOptions {
            max_step_tokens: 32,
            ..base.clone()
        },
        Inkling2ExecutorOptions {
            max_slots: 1,
            max_step_tokens: 512,
            prefill_last_row_logits: true,
            fused_projections: true,
            fast_ops: true,
            fast_ops_v2: true,
            batched_message_gate: true,
            fast_router_gemm: true,
            ..base
        },
    ] {
        let max_verify_len = validate_package_shape(&pkg, &options).unwrap();
        let baseline =
            Inkling2VramFootprint::estimate_for_options(&options, 74, true, max_verify_len)
                .unwrap();
        let estimated = Inkling2VramFootprint::estimate_for_options(
            &Inkling2ExecutorOptions {
                autotune_cublaslt: true,
                ..options.clone()
            },
            74,
            true,
            max_verify_len,
        )
        .unwrap();
        assert_eq!(estimated, baseline);
        blas_mock::clear_calls();
        let before = mock::allocated_bytes();
        let exec = Inkling2Executor::load(&ctx, &pkg, &dirs, options).unwrap();
        let allocated_without_tuning = mock::allocated_bytes() - before;
        assert!(blas_mock::startup_autotune_shapes().is_empty());
        assert_eq!(exec.vram_footprint(), baseline);
        assert_eq!(mock::resident_bytes(), baseline.total_bytes);
        let options = Inkling2ExecutorOptions {
            autotune_cublaslt: true,
            ..exec.options.clone()
        };
        drop(exec);
        assert_eq!(mock::resident_bytes(), 0);

        blas_mock::clear_calls();
        mock::clear_calls();
        let before = mock::allocated_bytes();
        let exec = Inkling2Executor::load(&ctx, &pkg, &dirs, options).unwrap();
        assert!(mock::calls().contains(&Operation::EventElapsedTime));
        assert_eq!(mock::resident_bytes(), estimated.total_bytes);
        assert_eq!(mock::allocated_bytes() - before, allocated_without_tuning);
        assert_eq!(exec.vram_footprint(), estimated);
        let actual = blas_mock::startup_autotune_shapes();
        let fused = exec.fused_projections_active();
        let rows = if fused {
            &[1, 4, 8, 16, 32, 56, 512][..]
        } else {
            &[1, 4, 8, 16, 32][..]
        };
        let projections = if fused {
            &[QRSG_DIM, KV_DIM, KV_PACKED_DIM, GLOBAL_KV_PACKED_DIM][..]
        } else {
            &[Q_DIM, R_DIM, HEADS, KV_DIM, DYNAMIC_SCONV_DIM][..]
        };
        let mut expected = HashSet::new();
        for &m in rows {
            expected.extend(projections.iter().map(|&n| (m, n as u64, h, false)));
            expected.insert((m, h, Q_DIM as u64, false));
            if !fused || m > 16 {
                expected.insert((m, NUM_EXPERTS as u64, h, false));
            }
            expected.insert((m, rank, 2 * h, false));
            expected.insert((m, if fused { 2 * h } else { h }, rank, true));
        }
        let unembed_rows = if fused { &[1, 4, 8][..] } else { rows };
        expected.extend(
            unembed_rows
                .iter()
                .map(|&m| (m, VOCAB_SIZE as u64, h, true)),
        );
        assert_eq!(actual.len(), expected.len(), "{actual:?}");
        assert_eq!(actual.into_iter().collect::<HashSet<_>>(), expected);
        assert_eq!(blas_mock::heuristics_during_capture(), 0);
        drop(exec);
        assert_eq!(mock::resident_bytes(), 0);
    }
}

fn wave10_mock_packs(dir: &Path) -> Inkling2KernelDirs {
    let mut dirs = write_mock_kernel_packs_with_dspark(dir);
    let fast = dir.join("marlin_moe_fast");
    crate::executor::marlin_fast::write_mock_m32_pack(&fast, false);
    dirs.marlin_moe_fast = Some(fast);
    for (path, pack, count) in [
        (&dirs.inkling_moe_cuda, "inkling_moe_cuda", 32),
        (&dirs.inkling_attn_cuda, "inkling_attn_cuda", 20),
        (&dirs.inkling_ops_cuda, "inkling_ops_cuda", 65),
    ] {
        export_mock_kernel_pack(path, pack);
        let manifest = path.join("manifest.json");
        match pack {
            "inkling_moe_cuda" => {
                without_pack_entries(&manifest, &[WAVE12_MOE.as_slice(), &WAVE11_MOE].concat());
            }
            "inkling_attn_cuda" => {
                without_pack_entries(&manifest, &WAVE12_ATTN);
            }
            "inkling_ops_cuda" => {
                without_pack_entries(
                    &manifest,
                    &[
                        WAVE11_OPS.as_slice(),
                        &WAVE13_OPS,
                        &WAVE15_OPS,
                        &[LOOP_CD_STATS, LOOP_CD_APPLY],
                    ]
                    .concat(),
                );
            }
            _ => {}
        }
        let text = std::fs::read_to_string(path.join("manifest.json")).unwrap();
        assert_eq!(
            crate::executor::KernelManifest::parse_any(&text)
                .unwrap()
                .kernels
                .len(),
            count,
            "{pack}"
        );
    }
    dirs
}

#[test]
fn wave10_rejects_missing_prerequisites_and_each_missing_kernel_before_allocation() {
    let ctx = mock_context();
    let dir = TempDir::new("wave10-stale");
    let dirs = wave10_mock_packs(&dir.0);
    let bytes = build_synthetic_inkling2_package(&dir.0);
    let pkg = ExecutionPackage::parse(&bytes).unwrap().validate().unwrap();
    let base = Inkling2ExecutorOptions {
        fast_ops: true,
        fast_ops_v2: true,
        fused_projections: true,
        moe_fused_router: true,
        fast_moe_align: true,
        packed_qkv_prep: true,
        fast_sconv_v3: true,
        ..mock_options(&dir.0)
    };
    let reject = |options, expected: &str| {
        mock::clear_calls();
        let error = Inkling2Executor::load(&ctx, &pkg, &dirs, options)
            .err()
            .expect("invalid Wave 10 configuration loaded");
        assert!(
            matches!(&error, ExecutorError::Manifest(msg) if msg.contains(expected)),
            "expected {expected}, got {error}"
        );
        assert!(!mock::calls().contains(&Operation::MemoryAllocate));
    };
    reject(
        Inkling2ExecutorOptions {
            fused_projections: false,
            ..base.clone()
        },
        "--inkling-packed-qkv-prep requires --inkling-fused-proj",
    );
    for (fused_projections, fast_ops_v2) in [(false, true), (true, false)] {
        reject(
            Inkling2ExecutorOptions {
                fused_projections,
                fast_ops_v2,
                packed_qkv_prep: false,
                ..base.clone()
            },
            "--inkling-fast-sconv-v3 requires --inkling-fast-ops-v2 and --inkling-fused-proj",
        );
    }
    for (directory, names) in [
        (&dirs.inkling_moe_cuda, &FAST_MOE_ALIGN[..]),
        (
            &dirs.inkling_moe_cuda,
            &[FUSED_ROUTER_M8_M64, FUSED_ROUTER_M16_M64][..],
        ),
        (&dirs.inkling_attn_cuda, &[PACKED_QKV_PREP][..]),
        (&dirs.inkling_ops_cuda, &FAST_SCONV_V3[..]),
    ] {
        let path = directory.join("manifest.json");
        for &name in names {
            let complete = without_pack_entries(&path, &[name]);
            reject(base.clone(), name);
            std::fs::write(&path, complete).unwrap();
        }
    }

    let path = dirs.inkling_ops_cuda.join("manifest.json");
    let complete = without_pack_entries(&path, &["unpack_qrsg_bf16_cuda"]);
    for (packed_qkv_prep, fast_sconv_v3, flag) in [
        (true, false, "--inkling-packed-qkv-prep"),
        (false, true, "--inkling-fast-sconv-v3"),
    ] {
        reject(
            Inkling2ExecutorOptions {
                packed_qkv_prep,
                fast_sconv_v3,
                ..base.clone()
            },
            &format!("{flag} requires active --inkling-fused-proj"),
        );
    }
    std::fs::write(&path, complete).unwrap();

    let path = dirs.inkling_moe_cuda.join("manifest.json");
    without_pack_entries(&path, &[FUSED_ROUTER_M8_M64, FUSED_ROUTER_M16_M64]);
    let standalone = Inkling2ExecutorOptions {
        moe_fused_router: false,
        ..base
    };
    let mut exec = Inkling2Executor::load(&ctx, &pkg, &dirs, standalone).unwrap();
    let request = exec.admit().unwrap();
    mock::clear_launches();
    exec.step(&[Inkling2StepRequest {
        request,
        token_ids: vec![7],
    }])
    .unwrap();
    let launches = mock::launches();
    assert_eq!(
        launches
            .iter()
            .filter(|l| l.name == FAST_MOE_ALIGN[0])
            .count(),
        NUM_VISITS
    );
    assert_eq!(
        launches
            .iter()
            .filter(|l| l.name == FUSED_ROUTER_M8)
            .count(),
        0
    );
}

#[test]
fn wave10_dispatch_preserves_wave9_defaults_and_reuses_scratch_in_eager_and_graph_steps() {
    let ctx = mock_context();
    let dir = TempDir::new("wave10-dispatch");
    let dirs = wave10_mock_packs(&dir.0);
    let bytes = build_synthetic_inkling2_package(&dir.0);
    let pkg = ExecutionPackage::parse(&bytes).unwrap().validate().unwrap();
    let base = Inkling2ExecutorOptions {
        max_slots: 8,
        max_step_tokens: 1024,
        fused_projections: true,
        fast_ops: true,
        fast_ops_v2: true,
        prefill_bm20_attn: true,
        swa_bm20_tc: true,
        fast_attn_merge: true,
        mgate_vec4: true,
        marlin_m16_moe: true,
        marlin_m32_moe: true,
        moe_fused_router: true,
        prefill_last_row_logits: true,
        ..mock_options(&dir.0)
    };
    assert!(!base.fast_moe_align && !base.packed_qkv_prep && !base.fast_sconv_v3);
    let wave10 = Inkling2ExecutorOptions {
        fast_moe_align: true,
        packed_qkv_prep: true,
        fast_sconv_v3: true,
        ..base.clone()
    };

    let estimate = |options| {
        Inkling2VramFootprint::estimate_for_options(
            options,
            74,
            true,
            validate_package_shape(&pkg, options).unwrap(),
        )
        .unwrap()
    };
    let footprint = estimate(&base);
    assert_eq!(estimate(&wave10), footprint);

    let load = |options| {
        let before = mock::allocated_bytes();
        let exec = Inkling2Executor::load(&ctx, &pkg, &dirs, options).unwrap();
        assert!(exec.fused_projections_active());
        assert_eq!(exec.vram_footprint(), footprint);
        (exec, mock::allocated_bytes() - before)
    };
    let (mut legacy, legacy_allocated) = load(base);
    assert_eq!(mock::resident_bytes(), footprint.total_bytes);
    let request = legacy.admit().unwrap();
    mock::clear_launches();
    legacy
        .step_verify(&[Inkling2StepRequest {
            request,
            token_ids: vec![7; 4],
        }])
        .unwrap();
    let baseline = mock::launches();
    let count_legacy = |name| baseline.iter().filter(|l| l.name == name).count();
    for (name, count) in [
        ("inkling_qkv_prep_cuda", NUM_VISITS),
        ("unpack_qrsg_bf16_cuda", NUM_VISITS),
        ("unpack_kv_bf16_cuda", 10 + 2 * NUM_GLOBAL_VISITS),
        ("static_kv_sconv4_cuda", NUM_SWA_VISITS),
        ("static_sconv4_epilogue_cuda", 2 * NUM_VISITS),
        (FUSED_ROUTER_M8, NUM_VISITS),
    ] {
        assert_eq!(count_legacy(name), count, "{name}");
    }
    for name in FAST_MOE_ALIGN.into_iter().chain(FAST_SCONV_V3).chain([
        PACKED_QKV_PREP,
        FUSED_ROUTER_M8_M64,
        FUSED_ROUTER_M16_M64,
    ]) {
        assert_eq!(count_legacy(name), 0, "{name}");
    }
    drop(legacy);
    assert_eq!(mock::resident_bytes(), 0);

    let global_tuned_rows = || {
        blas_mock::startup_autotune_shapes()
            .into_iter()
            .filter_map(|(m, n, k, f32_output)| {
                (n == GLOBAL_KV_PACKED_DIM as u64 && k == HIDDEN_SIZE as u64 && !f32_output)
                    .then_some(m)
            })
            .collect::<Vec<_>>()
    };
    blas_mock::clear_calls();
    let (startup, _) = load(Inkling2ExecutorOptions {
        cublaslt_autotune_startup: true,
        ..wave10.clone()
    });
    assert_eq!(
        global_tuned_rows(),
        [1, 2, 4, 6, 8, 16, 32, 56, 64, 80, 256, 1024]
    );
    drop(startup);

    blas_mock::clear_calls();
    let first_layout = blas_mock::layouts().len();
    let (mut exec, allocated) = load(Inkling2ExecutorOptions {
        autotune_cublaslt: true,
        ..wave10
    });
    assert_eq!(allocated, legacy_allocated);
    assert_eq!(mock::resident_bytes(), footprint.total_bytes);
    assert_eq!(global_tuned_rows(), [1, 4, 8, 16, 32, 56, 1024]);
    let global_tuned_layouts: HashMap<_, _> = blas_mock::calls()
        .into_iter()
        .filter(|call| matches!(call, blas_mock::Call::LayoutCreate { .. }))
        .zip(blas_mock::layouts().into_iter().skip(first_layout))
        .filter_map(|(call, layout)| match call {
            blas_mock::Call::LayoutCreate { rows, cols, .. }
                if rows == GLOBAL_KV_PACKED_DIM as u64 =>
            {
                Some((cols as usize, layout))
            }
            _ => None,
        })
        .collect();
    assert_eq!(global_tuned_layouts.len(), 7);
    let scratch = &exec.scratch;
    let global_packed = [
        scratch.moe_partial_bf16.address(),
        scratch.moe_act_bf16.address(),
    ];
    let global_dynamic = [scratch.k_dyn_bf16.address(), scratch.v_dyn_bf16.address()];
    let global_projections: Vec<_> = LAYER_SCHEDULE
        .iter()
        .filter_map(|&idx| match &exec.weights.layers[idx].kv {
            LayerKvWeights::GlobalFused { wk, wv } => Some([wk, wv]),
            _ => None,
        })
        .flat_map(|pair| pair.into_iter().zip(global_packed))
        .map(|(w, packed)| (w.address(), packed))
        .collect();
    assert_eq!(global_projections.len(), 2 * NUM_GLOBAL_VISITS);
    let requests: Vec<_> = (0..8).map(|_| exec.admit().unwrap()).collect();
    exec.options.full_graph_buckets = true;
    let k = HIDDEN_SIZE as u32;
    assert!(!exec.blas.has_plan(9, GLOBAL_KV_PACKED_DIM as u32, k));
    exec.preplan_blas_for_step(9, 1).unwrap();
    assert!(exec.blas.has_plan(9, GLOBAL_KV_PACKED_DIM as u32, k));
    assert!(!exec.blas.has_plan(9, DYNAMIC_SCONV_DIM as u32, k));
    let trace = |launches: Vec<mock::LaunchRecord>| {
        launches
            .into_iter()
            .filter(|l| {
                FAST_MOE_ALIGN.contains(&l.name.as_str())
                    || FAST_SCONV_V3.contains(&l.name.as_str())
                    || matches!(
                        l.name.as_str(),
                        FUSED_ROUTER_M8
                            | FUSED_ROUTER_M8_M64
                            | FUSED_ROUTER_M16_M64
                            | PACKED_QKV_PREP
                            | "inkling_qkv_prep_cuda"
                            | "unpack_kv_bf16_cuda"
                            | "sconv4_advance_state_cuda"
                    )
            })
            .collect::<Vec<_>>()
    };

    for (m, b, verify, route, route_threads, route_args) in [
        (1, 1, false, FUSED_ROUTER_M8, 256, 12),
        (4, 1, true, FUSED_ROUTER_M8, 256, 12),
        (9, 1, false, FUSED_ROUTER_M8_M64, 1024, 12),
        (32, 8, true, FUSED_ROUTER_M16_M64, 1024, 12),
        (64, 1, false, FUSED_ROUTER_M16_M64, 1024, 12),
        (65, 1, false, FAST_MOE_ALIGN[1], 1024, 7),
        (512, 1, false, FAST_MOE_ALIGN[2], 1024, 7),
        (1024, 1, false, FAST_MOE_ALIGN[2], 1024, 7),
    ] {
        let input: Vec<_> = requests[..b]
            .iter()
            .map(|&request| Inkling2StepRequest {
                request,
                token_ids: vec![7; m / b],
            })
            .collect();
        let commits: Vec<_> = requests[..b].iter().map(|&request| (request, 0)).collect();
        let run = |exec: &mut Inkling2Executor<'_>| {
            for slot in &mut exec.slots[..b] {
                slot.committed_pos = 0;
            }
            let output = if verify {
                let output = exec.step_verify(&input).unwrap();
                exec.commit(&commits).unwrap();
                output
            } else {
                exec.step(&input).unwrap()
            };
            assert_eq!(output.tokens, m);
        };
        exec.options.cuda_graph = false;
        mock::clear_launches();
        blas_mock::clear_calls();
        run(&mut exec);
        let launches = mock::launches();
        let all = |name| launches.iter().filter(move |l| l.name == name);
        let parallel = !verify && m > b;
        assert_eq!(all("unpack_qrsg_bf16_cuda").count(), 0);
        assert_eq!(
            all("unpack_kv_bf16_cuda").count(),
            if m == 1 {
                0
            } else if parallel {
                2 * NUM_GLOBAL_VISITS
            } else {
                2 * NUM_GLOBAL_VISITS + 10
            },
            "M={m} K/V unpack count"
        );
        let global_gemms: Vec<_> = blas_mock::calls()
            .iter()
            .filter_map(|call| match call {
                blas_mock::Call::Matmul { a, d, d_layout, .. }
                    if global_projections.iter().any(|(weight, _)| weight == a)
                        || global_dynamic.contains(d) =>
                {
                    if let Some(layout) = global_tuned_layouts.get(&m) {
                        assert_eq!(d_layout, layout, "M={m} Global GEMM skipped its tuned plan");
                    }
                    Some((*a, *d))
                }
                _ => None,
            })
            .collect();
        assert_eq!(global_gemms, global_projections, "M={m}");

        let check = |name, count, grid, threads, nargs| {
            let actual: Vec<_> = all(name).collect();
            assert_eq!(actual.len(), count, "M={m} {name}");
            for l in actual {
                assert_eq!(l.grid, grid, "{name}");
                assert_eq!(l.block, [threads, 1, 1], "{name}");
                assert_eq!(l.shared_memory_bytes, 0, "{name}");
                assert_eq!(l.arguments.len(), nargs, "{name}");
            }
        };
        let mu = m as u32;
        let bu = b as u32;
        check(route, NUM_VISITS, [1, 1, 1], route_threads, route_args);
        let standalone = route_args == 7;
        assert_eq!(
            all("router_sigmoid_top8_bf16_cuda").count(),
            if standalone { NUM_VISITS } else { 0 }
        );
        for name in FAST_MOE_ALIGN.into_iter().chain([
            moe_align_kernel(8),
            moe_align_kernel(16),
            moe_align_kernel(32),
        ]) {
            if name != route {
                assert_eq!(all(name).count(), 0, "M={m} {name}");
            }
        }
        for l in all(route) {
            let tail = &l.arguments[route_args - 3..];
            assert_eq!(
                tail,
                [
                    m as u64,
                    exec.scratch.sorted_token_ids.len() as u64,
                    exec.scratch.expert_ids.len() as u64
                ]
            );
        }

        let scratch = &exec.scratch;
        let packed = scratch.moe_gate_up_bf16.address();
        let (prep, groups, args) = if m == 1 {
            ("inkling_qkv_prep_cuda", 10, 21)
        } else {
            (PACKED_QKV_PREP, 13, 23)
        };
        check(prep, NUM_VISITS, [mu, groups, 1], 128, args);
        assert_eq!(
            all(if m == 1 {
                PACKED_QKV_PREP
            } else {
                "inkling_qkv_prep_cuda"
            })
            .count(),
            0
        );
        for (visit, l) in all(prep).enumerate() {
            let (k, v, stride, window, sliding, floor) = match exec.pools.visit_kv_map[visit] {
                VisitKvKind::Swa(idx) => {
                    let cache = &exec.pools.swa_kv[idx];
                    (
                        cache.k.address(),
                        cache.v.address(),
                        exec.swa_ring_stride,
                        SLIDING_WINDOW,
                        1,
                        0,
                    )
                }
                VisitKvKind::Global(idx) => {
                    let cache = &exec.pools.global_kv[idx];
                    (
                        cache.k.address(),
                        cache.v.address(),
                        exec.options.max_context,
                        0,
                        0,
                        LOG_SCALING_N_FLOOR,
                    )
                }
            };
            let scalars = [
                stride as u64,
                window as u64,
                sliding,
                floor as u64,
                LOG_SCALING_ALPHA.to_bits() as u64,
                QK_L2_CLIP_THRESHOLD.to_bits() as u64,
                REL_L2_CLIP_THRESHOLD.to_bits() as u64,
                RMS_NORM_EPS.to_bits() as u64,
                1,
            ];
            assert_eq!(l.arguments[0], packed);
            let cache_start = if m == 1 {
                assert_eq!(l.arguments[1], packed + 2 * Q_DIM as u64);
                10
            } else {
                assert_eq!(
                    l.arguments[1..3],
                    [
                        scratch.k_sconv_bf16.address(),
                        scratch.v_sconv_bf16.address()
                    ]
                );
                assert_eq!(
                    l.arguments[7..11],
                    [
                        scratch.q_ready_bf16.address(),
                        scratch.r_ready_bf16.address(),
                        scratch.sink_bf16.address(),
                        scratch.gate_attn_bf16.address()
                    ]
                );
                assert_eq!(l.arguments[13], m as u64);
                11
            };
            assert_eq!(l.arguments[cache_start..cache_start + 2], [k, v]);
            assert_eq!(l.arguments[args - scalars.len()..], scalars);
        }
        let (sink, gate) = if m == 1 {
            (
                packed + 2 * (Q_DIM + R_DIM) as u64,
                packed + 2 * (Q_DIM + R_DIM + HEADS) as u64,
            )
        } else {
            (
                scratch.sink_bf16.address(),
                scratch.gate_attn_bf16.address(),
            )
        };
        let attn: Vec<_> = launches
            .iter()
            .filter(|l| {
                matches!(
                    l.name.as_str(),
                    "inkling_swa_attn_cuda"
                        | SWA_BM20_TC
                        | "inkling_global_attn_split_cuda"
                        | "inkling_global_prefill_bm20_cuda"
                )
            })
            .collect();
        assert_eq!(attn.len(), NUM_VISITS);
        for launch in attn {
            assert_eq!(launch.arguments[3], sink);
            if matches!(launch.name.as_str(), "inkling_swa_attn_cuda" | SWA_BM20_TC) {
                assert_eq!(launch.arguments[4], gate);
            }
        }
        for merge in all(FAST_ATTN_MERGE) {
            assert_eq!(merge.arguments[3], gate);
        }

        if parallel {
            check(KV_SCONV_STRIDED_PAR, NUM_SWA_VISITS, [mu, 2, 1], 256, 13);
            check(KV_SCONV_ADVANCE_STRIDED, NUM_SWA_VISITS, [bu, 32, 1], 64, 9);
            check(SCONV_EPILOGUE_PAR_VEC4, 2 * NUM_VISITS, [mu, 3, 1], 256, 11);
            let advances: Vec<_> = all("sconv4_advance_state_cuda")
                .filter(|l| l.arguments.last() == Some(&(HIDDEN_SIZE as u64)))
                .collect();
            assert_eq!(advances.len(), 2 * NUM_VISITS);
            for l in advances {
                assert_eq!(l.grid, [bu, 9, 1]);
                assert_eq!(l.block, [256, 1, 1]);
            }
            let packed_kv = scratch.moe_partial_bf16.address();
            let mut fused_visits = 0;
            for l in all(KV_SCONV_STRIDED_PAR) {
                let fused = l.arguments[0] == packed_kv;
                let stride = if fused { KV_PACKED_DIM } else { KV_DIM };
                assert_eq!(l.arguments.last(), Some(&(stride as u64)));
                if fused {
                    fused_visits += 1;
                    assert_eq!(l.arguments[1], packed_kv + 2 * KV_DIM as u64);
                } else {
                    assert_eq!(
                        l.arguments[..2],
                        [scratch.k_proj_bf16.address(), scratch.v_proj_bf16.address()]
                    );
                }
            }
            assert_eq!(fused_visits, 10);
            for (advance, convolve) in all(KV_SCONV_ADVANCE_STRIDED).zip(all(KV_SCONV_STRIDED_PAR))
            {
                assert_eq!(advance.arguments[0], convolve.arguments[0]);
                assert_eq!(advance.arguments[2], convolve.arguments[1]);
                assert_eq!(advance.arguments[8], convolve.arguments[12]);
            }
        } else {
            assert_eq!(all(KV_SCONV_STRIDED_VEC8).count(), 0);
            assert_eq!(all(SCONV_EPILOGUE_VEC8).count(), 0);
            check("static_kv_sconv4_cuda", NUM_SWA_VISITS, [bu, 32, 1], 64, 16);
            check(
                "static_sconv4_epilogue_cuda",
                2 * NUM_VISITS,
                [bu, 9, 1],
                256,
                14,
            );
        }

        exec.options.cuda_graph = true;
        mock::clear_calls();
        mock::clear_graph_launches();
        mock::clear_launches();
        blas_mock::clear_calls();
        run(&mut exec);
        if m <= FULL_GRAPH_MAX_M {
            assert!(
                mock::calls().contains(&Operation::StreamBeginCapture),
                "M={m}"
            );
            assert_eq!(blas_mock::heuristics_during_capture(), 0);
            assert_eq!(trace(mock::captured_launches()), trace(launches));
            let graph = *mock::graph_launches().last().unwrap();
            mock::clear_calls();
            run(&mut exec);
            assert!(!mock::calls().contains(&Operation::StreamBeginCapture));
            assert_eq!(mock::graph_launches(), [graph, graph]);
        } else {
            assert!(
                !mock::calls().contains(&Operation::StreamBeginCapture),
                "M={m}"
            );
            assert!(mock::graph_launches().is_empty());
            assert_eq!(trace(mock::launches()), trace(launches));
        }
    }
    assert_eq!(mock::resident_bytes(), footprint.total_bytes);
}

fn wave11_mock_packs(dir: &Path) -> Inkling2KernelDirs {
    let mut dirs = write_mock_kernel_packs_with_dspark(dir);
    let fast = dir.join("marlin_moe_fast");
    crate::executor::marlin_fast::write_mock_m32_pack(&fast, true);
    for (path, pack) in [
        (&fast, "marlin_moe_fast"),
        (&dirs.inkling_moe_cuda, "inkling_moe_cuda"),
        (&dirs.inkling_attn_cuda, "inkling_attn_cuda"),
        (&dirs.inkling_ops_cuda, "inkling_ops_cuda"),
    ] {
        export_mock_kernel_pack(path, pack);
    }
    dirs.marlin_moe_fast = Some(fast);
    for name in M64_KERNEL_NAMES.into_iter().chain(MXFP8_M64_KERNEL_NAMES) {
        mock::set_function_registers(name, 180);
    }
    dirs
}

fn wave11_options(dir: &Path) -> Inkling2ExecutorOptions {
    Inkling2ExecutorOptions {
        max_slots: 8,
        max_step_tokens: 1024,
        fused_projections: true,
        fast_ops: true,
        fast_ops_v2: true,
        attnres_v3: true,
        marlin_m16_moe: true,
        marlin_m32_moe: true,
        moe_fused_swiglu: true,
        prefill_last_row_logits: true,
        ..mock_options(dir)
    }
}

#[test]
fn wave11_rejects_each_missing_kernel_and_prerequisite_before_allocation() {
    let ctx = mock_context();
    let dir = TempDir::new("wave11-missing");
    let dirs = wave11_mock_packs(&dir.0);
    let bytes = build_synthetic_inkling2_package(&dir.0);
    let pkg = ExecutionPackage::parse(&bytes).unwrap().validate().unwrap();
    let base = Inkling2ExecutorOptions {
        moe_m64: true,
        attnres_vec4: true,
        moe_sconv_par8: true,
        ..wave11_options(&dir.0)
    };
    let reject = |dirs: &Inkling2KernelDirs, options, expected: &str| {
        mock::clear_calls();
        let result = Inkling2Executor::load(&ctx, &pkg, dirs, options);
        assert!(
            matches!(result, Err(ExecutorError::Manifest(ref msg)) if msg.contains(expected)),
            "expected a manifest error containing {expected}"
        );
        let calls = mock::calls();
        for operation in [
            Operation::ModuleLoadData,
            Operation::ModuleGetFunction,
            Operation::MemoryAllocate,
        ] {
            assert!(
                !calls.contains(&operation),
                "{operation:?} called before rejecting {expected}"
            );
        }
    };
    reject(
        &Inkling2KernelDirs {
            marlin_moe_fast: None,
            ..dirs.clone()
        },
        base.clone(),
        "--inkling-moe-m64 requires --marlin-moe-fast",
    );
    reject(
        &dirs,
        Inkling2ExecutorOptions {
            fused_projections: false,
            ..base.clone()
        },
        "--inkling-moe-sconv-par8 requires --inkling-fused-proj",
    );
    reject(
        &dirs,
        Inkling2ExecutorOptions {
            fast_ops: false,
            fast_ops_v2: false,
            attnres_v3: false,
            ..base.clone()
        },
        "--inkling-moe-sconv-par8 requires --inkling-fast-ops",
    );
    mock::fail_once_with(Operation::ModuleLoadData, 2);
    for (directory, names) in [
        (
            dirs.marlin_moe_fast.as_ref().unwrap(),
            M64_KERNEL_NAMES.as_slice(),
        ),
        (&dirs.inkling_moe_cuda, MXFP8_M64_KERNEL_NAMES.as_slice()),
        (&dirs.inkling_moe_cuda, &[FAST_MOE_ALIGN64][..]),
        (&dirs.inkling_ops_cuda, WAVE11_OPS.as_slice()),
        (&dirs.inkling_ops_cuda, &["unpack_qrsg_bf16_cuda"][..]),
        (&dirs.inkling_ops_cuda, &["static_sconv4_par_cuda"][..]),
    ] {
        let manifest = directory.join("manifest.json");
        for &name in names {
            let complete = without_pack_entries(&manifest, &[name]);
            let expected = match name {
                "unpack_qrsg_bf16_cuda" => {
                    "--inkling-moe-sconv-par8 requires active --inkling-fused-proj"
                }
                "static_sconv4_par_cuda" => {
                    "--inkling-moe-sconv-par8 requires active --inkling-fast-ops"
                }
                _ => name,
            };
            reject(&dirs, base.clone(), expected);
            std::fs::write(&manifest, complete).unwrap();
        }
    }

    let ops_manifest = dirs.inkling_ops_cuda.join("manifest.json");
    let complete = std::fs::read(&ops_manifest).unwrap();
    std::fs::write(&ops_manifest, b"{}").unwrap();
    reject(&dirs, base.clone(), "missing format");
    std::fs::remove_file(&ops_manifest).unwrap();
    reject(&dirs, base.clone(), "manifest.json");
    std::fs::write(&ops_manifest, complete).unwrap();

    let nvfp4_manifest = dirs.marlin_moe_fast.as_ref().unwrap().join("manifest.json");
    let mxfp8_manifest = dirs.inkling_moe_cuda.join("manifest.json");
    without_pack_entries(&nvfp4_manifest, &M64_KERNEL_NAMES[2..]);
    without_pack_entries(&mxfp8_manifest, &MXFP8_M64_KERNEL_NAMES[2..]);
    let non_fused = Inkling2ExecutorOptions {
        moe_fused_swiglu: false,
        ..base
    };
    assert!(matches!(
        Inkling2Executor::load(&ctx, &pkg, &dirs, non_fused.clone()),
        Err(ExecutorError::Cuda(crate::cuda::CudaError::Driver {
            operation: "cuModuleLoadData",
            code: 2,
            ..
        }))
    ));
    Inkling2Executor::load(&ctx, &pkg, &dirs, non_fused).unwrap();
}

#[test]
fn wave11_vram_estimate_matches_workspace_allocations_at_each_chunk_size() {
    let ctx = mock_context();
    let dir = TempDir::new("wave11-vram");
    let dirs = wave11_mock_packs(&dir.0);
    let bytes = build_synthetic_inkling2_package(&dir.0);
    let pkg = ExecutionPackage::parse(&bytes).unwrap().validate().unwrap();
    for max_step_tokens in [256, 512, 1024] {
        let mut footprints = Vec::new();
        for enabled in [false, true] {
            let options = Inkling2ExecutorOptions {
                max_step_tokens,
                moe_m64: enabled,
                attnres_vec4: enabled,
                moe_sconv_par8: enabled,
                ..wave11_options(&dir.0)
            };
            let estimated =
                Inkling2VramFootprint::estimate_for_options(&options, 74, true, MAX_VERIFY_LEN)
                    .unwrap();
            let exec = Inkling2Executor::load(&ctx, &pkg, &dirs, options).unwrap();
            assert_eq!(estimated, exec.vram_footprint());
            assert_eq!(estimated.total_bytes, mock::resident_bytes());
            if enabled && max_step_tokens == 1024 {
                let scratch = &exec.scratch;
                assert_eq!(scratch.sorted_token_ids.len(), 16_256);
                assert_eq!(scratch.expert_ids.len(), 879);
                assert_eq!(scratch.marlin_c_tmp.len(), 74 * 4 * 64 * 256);
            }
            footprints.push(estimated.total_bytes);
        }
        let expected_delta = if max_step_tokens == 1024 {
            let sizes_m64 = 16_256 + 879 + 74 * 4 * 64 * 256;
            let sizes_m32 = 12_288 + 1552 + 74 * 4 * 32 * 256;
            (sizes_m64 - sizes_m32) * 4
        } else {
            0
        };
        assert_eq!(footprints[1] - footprints[0], expected_delta);
    }
}

#[test]
fn wave11_eager_prefill_uses_vec4_par8_and_the_requested_marlin_tiles() {
    let ctx = mock_context();
    let dir = TempDir::new("wave11-prefill");
    let dirs = wave11_mock_packs(&dir.0);
    let bytes = build_synthetic_inkling2_package(&dir.0);
    let pkg = ExecutionPackage::parse(&bytes).unwrap().validate().unwrap();
    for n256 in [false, true] {
        let options = Inkling2ExecutorOptions {
            moe_m64: true,
            attnres_vec4: true,
            moe_sconv_par8: true,
            marlin_m32_n256_moe: n256,
            ..wave11_options(&dir.0)
        };
        let mut exec = Inkling2Executor::load(&ctx, &pkg, &dirs, options).unwrap();
        let b = 2;
        let requests: Vec<_> = (0..b).map(|_| exec.admit().unwrap()).collect();
        for m in [512, 1024] {
            let batch: Vec<_> = requests
                .iter()
                .map(|&request| Inkling2StepRequest {
                    request,
                    token_ids: vec![7; m / b],
                })
                .collect();
            mock::clear_launches();
            assert_eq!(exec.step_prefill(&batch).unwrap().tokens, m);
            let launches = mock::launches();
            let all = |name| launches.iter().filter(move |l| l.name == name);
            assert!(
                !launches
                    .iter()
                    .any(|l| l.name.starts_with("moe_reduce_top8_"))
            );
            for (name, nargs, m_index) in
                [(ATTN_RESIDUAL_VEC4, 9, 4), (ATTN_RESIDUAL_NORM_VEC4, 11, 5)]
            {
                let found: Vec<_> = all(name).collect();
                assert!(!found.is_empty(), "M={m} did not launch {name}");
                for l in found {
                    assert_eq!(l.grid, [m as u32, 1, 1]);
                    assert_eq!(l.block, [256, 1, 1]);
                    assert_eq!(l.shared_memory_bytes, 0);
                    assert_eq!(l.arguments.len(), nargs);
                    assert_eq!(
                        l.arguments[m_index..m_index + 2],
                        [m as u64, HIDDEN_SIZE as u64]
                    );
                }
            }
            let scratch = &exec.scratch;
            let par8: Vec<_> = launches
                .windows(2)
                .filter(|pair| pair[0].name == MOE_SCONV_PAR8)
                .collect();
            assert_eq!(par8.len(), NUM_VISITS);
            for (visit, pair) in par8.into_iter().enumerate() {
                let [fir, advance] = pair else { unreachable!() };
                let partial = scratch.moe_partial_bf16.address();
                let weights = scratch.topk_weights.address();
                let state = exec.pools.sconv[visit].mlp_state.address();
                let slots = scratch.req_slot_ids_dev.address();
                let starts = scratch.seq_starts_dev.address();
                let h = HIDDEN_SIZE as u64;
                assert_eq!(fir.grid, [(m as u32).div_ceil(8), 36, 1]);
                assert_eq!(advance.grid, [b as u32, 36, 1]);
                assert_eq!(advance.name, MOE_SCONV_ADVANCE_VEC8);
                for launch in pair {
                    assert_eq!(launch.block, [256, 1, 1]);
                    assert_eq!(launch.shared_memory_bytes, 0);
                }
                assert_eq!(
                    fir.arguments,
                    [
                        partial,
                        weights,
                        exec.weights.layers[LAYER_SCHEDULE[visit]]
                            .mlp_sconv
                            .address(),
                        state,
                        scratch.residual_f32.address(),
                        scratch.x_f32.address(),
                        scratch.x_bf16.address(),
                        slots,
                        starts,
                        b as u64,
                        h,
                        1,
                        3,
                    ]
                );
                assert_eq!(
                    advance.arguments,
                    [partial, weights, state, slots, starts, b as u64, h, 1]
                );
            }
            let gemms: Vec<_> = launches
                .iter()
                .filter(|l| {
                    l.name.starts_with("marlin_nvfp4_fast_m")
                        || l.name.starts_with("marlin_mxfp8_m")
                })
                .collect();
            assert_eq!(gemms.len(), 2 * NUM_VISITS);
            if m == 512 {
                assert_eq!(all(moe_align_kernel(32)).count(), NUM_VISITS);
                assert!(gemms.iter().all(|l| l.name.contains("_m32_")));
            } else {
                let align: Vec<_> = all(FAST_MOE_ALIGN64).collect();
                assert_eq!(align.len(), NUM_VISITS);
                for l in align {
                    assert_eq!(l.grid, [1, 1, 1]);
                    assert_eq!(l.block, [1024, 1, 1]);
                    assert_eq!(l.shared_memory_bytes, 0);
                    assert_eq!(
                        l.arguments,
                        [
                            scratch.topk_ids.address(),
                            scratch.sorted_token_ids.address(),
                            scratch.expert_ids.address(),
                            scratch.total_tokens_post_pad.address(),
                            m as u64,
                            16_256,
                            879,
                        ]
                    );
                }
                let n = usize::from(n256);
                let mxfp8_visits = LAYER_SCHEDULE
                    .iter()
                    .filter(|&&layer| {
                        matches!(
                            exec.weights.layers[layer].experts,
                            LayerExperts::Mxfp8 { .. }
                        )
                    })
                    .count();
                assert!(mxfp8_visits > 0 && mxfp8_visits < NUM_VISITS);
                for (names, count, shared) in [
                    (
                        M64_KERNEL_NAMES,
                        NUM_VISITS - mxfp8_visits,
                        [44_544, 62_464],
                    ),
                    (MXFP8_M64_KERNEL_NAMES, mxfp8_visits, [50_944, 76_288]),
                ] {
                    for name in [names[n], names[n + 2]] {
                        let found: Vec<_> = all(name).collect();
                        assert_eq!(found.len(), count, "{name}");
                        for l in found {
                            assert_eq!(l.grid, [if n256 { 74 } else { 148 }, 1, 1]);
                            assert_eq!(l.block, [if n256 { 256 } else { 128 }, 1, 1]);
                            assert_eq!(l.shared_memory_bytes, shared[n]);
                            assert_eq!(l.arguments[3], scratch.marlin_c_tmp.address());
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn wave11_short_eager_prefill_uses_par8_with_or_without_graphs_enabled() {
    let ctx = mock_context();
    let dir = TempDir::new("wave11-short-prefill");
    let dirs = wave11_mock_packs(&dir.0);
    let bytes = build_synthetic_inkling2_package(&dir.0);
    let pkg = ExecutionPackage::parse(&bytes).unwrap().validate().unwrap();
    for cuda_graph in [false, true] {
        let options = Inkling2ExecutorOptions {
            max_step_tokens: 64,
            cuda_graph,
            serve_graph_buckets: cuda_graph,
            moe_sconv_par8: true,
            ..wave11_options(&dir.0)
        };
        let mut exec = Inkling2Executor::load(&ctx, &pkg, &dirs, options).unwrap();
        let batch = [Inkling2StepRequest {
            request: exec.admit().unwrap(),
            token_ids: vec![7; 64],
        }];
        mock::clear_launches();
        mock::clear_graph_launches();
        assert_eq!(exec.step_prefill(&batch).unwrap().tokens, 64);
        assert!(mock::graph_launches().is_empty());
        let launches = mock::launches();
        for name in [MOE_SCONV_PAR8, MOE_SCONV_ADVANCE_VEC8] {
            assert_eq!(
                launches.iter().filter(|l| l.name == name).count(),
                NUM_VISITS,
                "{name} at M=64, B=1, cuda_graph={cuda_graph}"
            );
        }
        assert!(
            !launches
                .iter()
                .any(|l| l.name.starts_with("moe_reduce_top8_")),
            "separate MoE reduction at M=64, B=1, cuda_graph={cuda_graph}"
        );
    }
}

#[test]
fn wave11_keeps_small_decode_and_verify_graph_launches() {
    let ctx = mock_context();
    let dir = TempDir::new("wave11-graphs");
    let dirs = wave11_mock_packs(&dir.0);
    let bytes = build_synthetic_inkling2_package(&dir.0);
    let pkg = ExecutionPackage::parse(&bytes).unwrap().validate().unwrap();
    let run = |enabled| {
        let options = Inkling2ExecutorOptions {
            max_step_tokens: 256,
            cuda_graph: true,
            full_graph_buckets: true,
            moe_m64: enabled,
            attnres_vec4: enabled,
            moe_sconv_par8: enabled,
            ..wave11_options(&dir.0)
        };
        let mut exec = Inkling2Executor::load(&ctx, &pkg, &dirs, options).unwrap();
        let requests: Vec<_> = (0..8).map(|_| exec.admit().unwrap()).collect();
        let mut traces = Vec::new();
        for (m, b, verify) in [
            (1, 1, false),
            (4, 4, false),
            (8, 1, true),
            (64, 8, true),
            (64, 1, false),
        ] {
            let batch: Vec<_> = requests[..b]
                .iter()
                .map(|&request| Inkling2StepRequest {
                    request,
                    token_ids: vec![7; m / b],
                })
                .collect();
            let run_step = |exec: &mut Inkling2Executor<'_>| {
                let output = if verify {
                    let output = exec.step_verify(&batch).unwrap();
                    exec.commit(&requests[..b].iter().map(|&r| (r, 0)).collect::<Vec<_>>())
                        .unwrap();
                    output
                } else {
                    exec.step(&batch).unwrap()
                };
                assert_eq!(output.tokens, m);
            };
            mock::clear_calls();
            mock::clear_graph_launches();
            run_step(&mut exec);
            assert!(
                mock::calls().contains(&Operation::StreamBeginCapture),
                "no graph capture at M={m}, B={b}, verify={verify}"
            );
            let graph = mock::graph_launches()[0];
            let trace: Vec<_> = mock::captured_launches()
                .into_iter()
                .map(|l| {
                    (
                        l.name,
                        l.grid,
                        l.block,
                        l.shared_memory_bytes,
                        l.arguments.len(),
                    )
                })
                .collect();
            assert!(trace.iter().any(|l| l.0 == ATTN_RESIDUAL_NORM_V3));
            assert!(
                !trace
                    .iter()
                    .any(|l| l.0 == MOE_SCONV_PAR8 || l.0 == MOE_SCONV_ADVANCE_VEC8)
            );
            traces.push(trace);

            mock::clear_calls();
            run_step(&mut exec);
            assert!(!mock::calls().contains(&Operation::StreamBeginCapture));
            assert_eq!(mock::graph_launches(), [graph, graph]);
        }
        traces
    };
    assert_eq!(run(false), run(true));
}

fn wave12_options(dir: &Path) -> Inkling2ExecutorOptions {
    Inkling2ExecutorOptions {
        prefill_bm20_attn: true,
        swa_splitk_attn: true,
        swa_splitk_fast: true,
        bm20_multiwave_attn: true,
        bm20_weighted_attn: true,
        moe_fused_router: true,
        fast_moe_align: true,
        ..wave11_options(dir)
    }
}

fn enable_wave12(options: Inkling2ExecutorOptions) -> Inkling2ExecutorOptions {
    Inkling2ExecutorOptions {
        swa_bm20_split_fast: true,
        global_bm20_fast: true,
        fast_router_m64: true,
        ..options
    }
}

#[test]
fn wave12_rejects_missing_or_invalid_specs_and_prerequisites_before_cuda_load() {
    let ctx = mock_context();
    let dir = TempDir::new("wave12-missing");
    let dirs = wave11_mock_packs(&dir.0);
    let bytes = build_synthetic_inkling2_package(&dir.0);
    let pkg = ExecutionPackage::parse(&bytes).unwrap().validate().unwrap();
    let base = enable_wave12(wave12_options(&dir.0));
    let load_rejected = |dirs: &Inkling2KernelDirs, options, case: &str| {
        mock::clear_calls();
        mock::fail_once_with(Operation::ModuleLoadData, 2);
        let error = Inkling2Executor::load(&ctx, &pkg, dirs, options)
            .err()
            .unwrap_or_else(|| panic!("expected rejection for {case}"));
        let calls = mock::calls();
        for operation in [
            Operation::ModuleLoadData,
            Operation::ModuleGetFunction,
            Operation::MemoryAllocate,
        ] {
            assert!(
                !calls.contains(&operation),
                "{operation:?} called before rejecting {case}: {error:?}"
            );
        }
        error
    };
    let reject = |dirs: &Inkling2KernelDirs, options, expected: &str| {
        let error = load_rejected(dirs, options, expected);
        assert!(
            matches!(
                &error,
                ExecutorError::Manifest(msg) | ExecutorError::KernelArgumentMismatch(msg)
                    if msg.contains(expected)
            ),
            "expected a manifest error containing {expected}, got {error:?}"
        );
    };

    for (options, expected) in [
        (
            Inkling2ExecutorOptions {
                prefill_bm20_attn: false,
                ..base.clone()
            },
            "--inkling-swa-bm20-split-fast requires",
        ),
        (
            Inkling2ExecutorOptions {
                swa_splitk_fast: false,
                ..base.clone()
            },
            "--inkling-swa-bm20-split-fast requires",
        ),
        (
            Inkling2ExecutorOptions {
                bm20_multiwave_attn: false,
                ..base.clone()
            },
            "--inkling-bm20-multiwave",
        ),
        (
            Inkling2ExecutorOptions {
                prefill_bm20_attn: false,
                swa_bm20_split_fast: false,
                ..base.clone()
            },
            "--inkling-global-bm20-fast requires",
        ),
        (
            Inkling2ExecutorOptions {
                bm20_weighted_attn: false,
                ..base.clone()
            },
            "--inkling-global-bm20-fast requires",
        ),
        (
            Inkling2ExecutorOptions {
                prefill_bm80_attn: true,
                ..base.clone()
            },
            "--inkling-global-bm20-fast conflicts with --inkling-prefill-bm80",
        ),
        (
            Inkling2ExecutorOptions {
                moe_fused_router: false,
                ..base.clone()
            },
            "--inkling-fast-router-m64 requires",
        ),
        (
            Inkling2ExecutorOptions {
                fast_moe_align: false,
                ..base.clone()
            },
            "--inkling-fast-router-m64 requires",
        ),
        (
            Inkling2ExecutorOptions {
                swa_bm20_tc: true,
                ..base.clone()
            },
            "--inkling-swa-bm20-split-fast conflicts with --inkling-swa-bm20-tc",
        ),
    ] {
        reject(&dirs, options, expected);
    }

    let mut forced = dirs.clone();
    forced.marlin_moe_fast_config =
        Some(crate::executor::marlin_fast::M32_KERNEL_NAMES[0].to_owned());
    reject(
        &forced,
        Inkling2ExecutorOptions {
            moe_fused_swiglu: false,
            ..base.clone()
        },
        "--inkling-fast-router-m64 conflicts with --marlin-moe-fast-config",
    );

    let attn = dirs.inkling_attn_cuda.join("manifest.json");
    let moe = dirs.inkling_moe_cuda.join("manifest.json");
    for (path, names) in [
        (
            &attn,
            &[
                SWA_BM20_SPLIT_FAST,
                GLOBAL_BM20_FAST,
                SWA_BM20_SPLIT,
                GLOBAL_BM20_WEIGHTED,
                "inkling_swa_prefill_bm20_cuda",
                "inkling_global_prefill_bm20_cuda",
                "inkling_qkv_prep_cuda",
                "inkling_swa_attn_cuda",
                SWA_SPLIT,
                SWA_BM5_SPLIT,
            ][..],
        ),
        (
            &moe,
            &[
                FUSED_ROUTER_M8_M64_FAST,
                FUSED_ROUTER_M16_M64_FAST,
                FUSED_ROUTER_M8_M64,
                FUSED_ROUTER_M16_M64,
                FUSED_ROUTER_M8,
                FAST_MOE_ALIGN[0],
                FAST_MOE_ALIGN[1],
                FAST_MOE_ALIGN[2],
                "router_sigmoid_top8_bf16_cuda",
            ][..],
        ),
    ] {
        for &name in names {
            let complete = without_pack_entries(path, &[name]);
            reject(&dirs, base.clone(), name);
            std::fs::write(path, complete).unwrap();
        }
    }
    for (path, name, key, replacement) in [
        (
            &attn,
            "inkling_qkv_prep_cuda",
            "/constexprs/SWA_RING_USES_SLOT_STRIDE",
            0.into(),
        ),
        (
            &attn,
            "inkling_swa_attn_cuda",
            "/constexprs/SWA_RING_USES_SLOT_STRIDE",
            0.into(),
        ),
        (
            &attn,
            "inkling_swa_prefill_bm20_cuda",
            "/constexprs/SWA_RING_USES_SLOT_STRIDE",
            0.into(),
        ),
        (
            &attn,
            SWA_BM20_SPLIT_FAST,
            "/constexprs/SWA_RING_USES_SLOT_STRIDE",
            0.into(),
        ),
        (
            &attn,
            SWA_BM20_SPLIT,
            "/constexprs/SWA_RING_USES_SLOT_STRIDE",
            0.into(),
        ),
        (&attn, GLOBAL_BM20_FAST, "/shared_memory_bytes", 0.into()),
        (&attn, GLOBAL_BM20_FAST, "/constexprs/BM_Q", 5.into()),
        (&attn, GLOBAL_BM20_FAST, "/sha256", "0".repeat(64).into()),
        (&attn, SWA_BM20_SPLIT_FAST, "/sha256", "0".repeat(64).into()),
        (
            &moe,
            FUSED_ROUTER_M16_M64_FAST,
            "/sha256",
            "0".repeat(64).into(),
        ),
        (&attn, GLOBAL_BM20_FAST, "/cubin", "missing.cubin".into()),
        (&attn, GLOBAL_BM80, "/name", "unexpected_attn_cuda".into()),
        (
            &moe,
            FUSED_ROUTER_M16,
            "/name",
            "unexpected_moe_cuda".into(),
        ),
        (&moe, FUSED_ROUTER_M8_M64_FAST, "/num_warps", 32.into()),
        (
            &moe,
            FUSED_ROUTER_M16_M64_FAST,
            "/constexprs/MAX_TOKENS",
            16.into(),
        ),
        (
            &moe,
            FUSED_ROUTER_M16_M64_FAST,
            "/constexprs/MOE_BLOCK_SIZE",
            8.into(),
        ),
        (
            &moe,
            FUSED_ROUTER_M16_M64_FAST,
            "/arguments/0/type",
            "*fp32".into(),
        ),
    ] {
        let complete = std::fs::read(path).unwrap();
        let mut manifest: serde_json::Value = serde_json::from_slice(&complete).unwrap();
        let spec = manifest["kernels"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|spec| spec["name"] == name)
            .unwrap();
        *spec.pointer_mut(key).unwrap() = replacement;
        std::fs::write(path, manifest.to_string()).unwrap();
        if key == "/sha256" {
            let error = load_rejected(&dirs, base.clone(), name);
            assert!(
                matches!(&error, ExecutorError::KernelHashMismatch(kernel) if kernel == name),
                "expected a hash mismatch for {name}, got {error:?}"
            );
        } else if key == "/cubin" {
            let error = load_rejected(&dirs, base.clone(), name);
            assert!(
                matches!(
                    &error,
                    ExecutorError::Io { path, source }
                        if path == &dirs.inkling_attn_cuda.join("missing.cubin")
                            && source.kind() == std::io::ErrorKind::NotFound
                ),
                "expected a missing CUBIN for {name}, got {error:?}"
            );
        } else if key == "/name" {
            reject(&dirs, base.clone(), "kernel set has unexpected entry");
        } else if matches!(
            name,
            "inkling_qkv_prep_cuda" | "inkling_swa_attn_cuda" | "inkling_swa_prefill_bm20_cuda"
        ) {
            for swa_bm20_split_fast in [true, false] {
                reject(
                    &dirs,
                    Inkling2ExecutorOptions {
                        swa_bm20_split_fast,
                        swa_splitk_attn: false,
                        swa_splitk_fast: swa_bm20_split_fast,
                        bm20_multiwave_attn: swa_bm20_split_fast,
                        bm20_weighted_attn: !swa_bm20_split_fast,
                        global_bm20_fast: !swa_bm20_split_fast,
                        fast_router_m64: false,
                        ..base.clone()
                    },
                    &format!("SWA ring stride support in {name}"),
                );
            }
        } else {
            reject(&dirs, base.clone(), name);
        }
        std::fs::write(path, complete).unwrap();
    }

    mock::set_max_shared_memory_per_block_optin(Some(54_511));
    reject(
        &dirs,
        Inkling2ExecutorOptions {
            fast_router_m64: false,
            swa_bm20_split_fast: false,
            ..base.clone()
        },
        "inkling_global_prefill_bm20_fast_cuda: 54512 B of dynamic shared memory exceeds the device limit of 54511 B",
    );
    mock::set_max_shared_memory_per_block_optin(Some(77_952));
    reject(
        &dirs,
        Inkling2ExecutorOptions {
            swa_bm20_split_fast: false,
            global_bm20_fast: false,
            ..base.clone()
        },
        "wrong MXFP8 Marlin shared-memory size",
    );
    mock::set_max_shared_memory_per_block_optin(None);

    assert!(matches!(
        Inkling2Executor::load(&ctx, &pkg, &dirs, base.clone()),
        Err(ExecutorError::Cuda(crate::cuda::CudaError::Driver {
            operation: "cuModuleLoadData",
            code: 2,
            ..
        }))
    ));
    Inkling2Executor::load(&ctx, &pkg, &dirs, base).unwrap();
}

#[test]
fn wave12_allocates_zero_additional_vram_at_each_chunk_size() {
    let ctx = mock_context();
    let dir = TempDir::new("wave12-vram");
    let dirs = wave11_mock_packs(&dir.0);
    let bytes = build_synthetic_inkling2_package(&dir.0);
    let pkg = ExecutionPackage::parse(&bytes).unwrap().validate().unwrap();
    for max_step_tokens in [256, 512, 1024] {
        let base = Inkling2ExecutorOptions {
            max_step_tokens,
            ..wave12_options(&dir.0)
        };
        let footprint = |options: Inkling2ExecutorOptions| {
            let estimated = Inkling2VramFootprint::estimate_for_options(
                &options,
                74,
                true,
                validate_package_shape(&pkg, &options).unwrap(),
            )
            .unwrap();
            let before = mock::allocated_bytes();
            let exec = Inkling2Executor::load(&ctx, &pkg, &dirs, options).unwrap();
            assert_eq!(estimated, exec.vram_footprint());
            assert_eq!(estimated.total_bytes, mock::resident_bytes());
            (estimated, mock::allocated_bytes() - before)
        };
        assert_eq!(footprint(base.clone()), footprint(enable_wave12(base)));
    }
}

#[test]
fn wave12_prefill_replaces_bm20_kernels_with_identical_grids_and_split_arguments() {
    let ctx = mock_context();
    mock::set_multiprocessor_count(108);
    let dir = TempDir::new("wave12-prefill");
    let dirs = wave11_mock_packs(&dir.0);
    let bytes = build_synthetic_inkling2_package(&dir.0);
    let pkg = ExecutionPackage::parse(&bytes).unwrap().validate().unwrap();
    let options = Inkling2ExecutorOptions {
        max_step_tokens: 1024,
        prefill_bm20_attn: true,
        capture_dspark_taps: false,
        ..mock_options(&dir.0)
    };
    let swa_options = Inkling2ExecutorOptions {
        swa_splitk_fast: true,
        bm20_multiwave_attn: true,
        ..options.clone()
    };
    let global_options = Inkling2ExecutorOptions {
        bm20_weighted_attn: true,
        ..options
    };
    let run = |options, name, count, smem, args: usize| {
        mock::clear_calls();
        let mut exec = Inkling2Executor::load(&ctx, &pkg, &dirs, options).unwrap();
        let optins = mock::calls()
            .iter()
            .filter(|&&op| op == Operation::FunctionSetAttribute)
            .count();
        let request = exec.admit().unwrap();
        mock::clear_launches();
        exec.step_prefill(&[Inkling2StepRequest {
            request,
            token_ids: vec![7; 1024],
        }])
        .unwrap();
        let launches = mock::launches();
        let trace: Vec<_> = launches
            .iter()
            .filter(|l| l.name == name)
            .map(|launch| {
                assert_eq!(launch.block, [128, 1, 1]);
                assert_eq!(launch.shared_memory_bytes, smem);
                assert_eq!(launch.arguments.len(), args);
                assert_eq!(launch.grid[0], 52);
                assert_eq!(launch.grid[2], 8);
                assert_eq!(launch.arguments[args - 2], u64::from(launch.grid[1]));
                assert_eq!(
                    launch.arguments[8],
                    exec.scratch.group_starts_dev.as_ref().unwrap().address()
                );
                assert_eq!(
                    launch.arguments[9],
                    exec.scratch.group_lens_dev.as_ref().unwrap().address()
                );
                (launch.grid, launch.arguments[13..].to_vec())
            })
            .collect();
        assert_eq!(trace.len(), count, "{name}");
        (optins, trace)
    };
    let path = dirs.inkling_attn_cuda.join("manifest.json");
    let complete = without_pack_entries(&path, &WAVE12_ATTN);
    let (_, legacy_swa) = run(
        Inkling2ExecutorOptions {
            swa_splitk_attn: true,
            ..swa_options.clone()
        },
        SWA_BM20_SPLIT,
        NUM_SWA_VISITS,
        0,
        18,
    );
    let (legacy_optins, legacy_global) = run(
        global_options.clone(),
        GLOBAL_BM20_WEIGHTED,
        NUM_GLOBAL_VISITS,
        0,
        17,
    );
    std::fs::write(path, complete).unwrap();
    let (_, fast_swa) = run(
        Inkling2ExecutorOptions {
            swa_bm20_split_fast: true,
            ..swa_options
        },
        SWA_BM20_SPLIT_FAST,
        NUM_SWA_VISITS,
        0,
        18,
    );
    let (fast_optins, fast_global) = run(
        Inkling2ExecutorOptions {
            global_bm20_fast: true,
            ..global_options
        },
        GLOBAL_BM20_FAST,
        NUM_GLOBAL_VISITS,
        54_512,
        17,
    );
    assert_eq!(fast_optins, legacy_optins + 1);
    assert!(fast_swa[0].0[1] > 1);
    assert_eq!(fast_swa, legacy_swa);
    assert_eq!(fast_global, legacy_global);
}

#[test]
fn wave12_router_uses_fast_m64_only_on_eligible_eager_and_serve_graph_steps() {
    for (marlin_m32_moe, moe_m64) in [(true, false), (false, true)] {
        check_wave12_router_dispatch(marlin_m32_moe, moe_m64);
    }
}

fn check_wave12_router_dispatch(marlin_m32_moe: bool, moe_m64: bool) {
    let ctx = mock_context();
    let dir = TempDir::new("wave12-router");
    let dirs = wave11_mock_packs(&dir.0);
    let bytes = build_synthetic_inkling2_package(&dir.0);
    let pkg = ExecutionPackage::parse(&bytes).unwrap().validate().unwrap();
    let mut exec = Inkling2Executor::load(
        &ctx,
        &pkg,
        &dirs,
        Inkling2ExecutorOptions {
            cuda_graph: true,
            serve_graph_buckets: true,
            marlin_m32_moe,
            moe_m64,
            ..enable_wave12(wave12_options(&dir.0))
        },
    )
    .unwrap();
    let slots: Vec<_> = (0..8).map(|_| exec.admit().unwrap()).collect();
    for (m, b, verify, kernel) in [
        (4, 4, false, FUSED_ROUTER_M8),
        (4, 1, true, FUSED_ROUTER_M8),
        (9, 3, true, FUSED_ROUTER_M8_M64_FAST),
        (16, 4, true, FUSED_ROUTER_M8_M64_FAST),
        (32, 8, true, FUSED_ROUTER_M16_M64_FAST),
        (56, 8, true, FUSED_ROUTER_M16_M64_FAST),
        (64, 8, true, FUSED_ROUTER_M16_M64_FAST),
        (65, 1, false, FAST_MOE_ALIGN[1]),
    ] {
        let input: Vec<_> = slots[..b]
            .iter()
            .map(|&request| Inkling2StepRequest {
                request,
                token_ids: vec![7; m / b],
            })
            .collect();
        let commit: Vec<_> = slots[..b].iter().map(|&request| (request, 0)).collect();
        let step = |exec: &mut Inkling2Executor<'_>| {
            let output = if verify {
                let output = exec.step_verify(&input).unwrap();
                exec.commit(&commit).unwrap();
                output
            } else {
                exec.step(&input).unwrap()
            };
            assert_eq!(output.tokens, m);
        };
        let check_trace = |launches: Vec<mock::LaunchRecord>| {
            let matching: Vec<_> = launches.iter().filter(|l| l.name == kernel).collect();
            assert_eq!(matching.len(), NUM_VISITS, "M={m} {kernel}");
            for launch in matching {
                assert_eq!(launch.grid, [1, 1, 1]);
                assert_eq!(launch.shared_memory_bytes, 0);
                if m <= 64 {
                    assert_eq!(launch.block, [256, 1, 1]);
                    assert_eq!(launch.arguments.len(), 12);
                    assert_eq!(launch.arguments[9], m as u64);
                } else {
                    assert_eq!(launch.block, [1024, 1, 1]);
                    assert_eq!(launch.arguments.len(), 7);
                    assert_eq!(launch.arguments[4], m as u64);
                }
            }
            let split = launches
                .iter()
                .filter(|l| l.name == "router_sigmoid_top8_bf16_cuda")
                .count();
            assert_eq!(split, if m > 64 { NUM_VISITS } else { 0 });
        };

        exec.options.cuda_graph = false;
        mock::clear_launches();
        step(&mut exec);
        check_trace(mock::launches());

        if m <= 64 {
            exec.options.cuda_graph = true;
            mock::clear_calls();
            mock::clear_graph_launches();
            step(&mut exec);
            assert!(
                mock::calls().contains(&Operation::StreamBeginCapture),
                "M={m}"
            );
            check_trace(mock::captured_launches());
            let graph = mock::graph_launches()[0];
            mock::clear_calls();
            step(&mut exec);
            assert!(
                !mock::calls().contains(&Operation::StreamBeginCapture),
                "M={m}"
            );
            assert_eq!(mock::graph_launches(), [graph, graph]);
        }
    }
}

#[test]
fn wave13_rejects_each_malformed_kernel_before_cuda_module_load() {
    let ctx = mock_context();
    let dir = TempDir::new("wave13-preflight");
    let dirs = wave11_mock_packs(&dir.0);
    let bytes = build_synthetic_inkling2_package(&dir.0);
    let pkg = ExecutionPackage::parse(&bytes).unwrap().validate().unwrap();
    let path = dirs.inkling_ops_cuda.join("manifest.json");
    let complete = std::fs::read(&path).unwrap();

    for name in WAVE13_OPS {
        let skinny = name.starts_with("bf16_gemm_skinny");
        let options = Inkling2ExecutorOptions {
            skinny_bf16_gemm: skinny,
            attnres_smallm: !skinny,
            ..mock_options(&dir.0)
        };
        for (field, value) in [
            ("missing", serde_json::Value::Null),
            ("unexpected", format!("unexpected_{name}").into()),
            ("/num_warps", if skinny { 18.into() } else { 4.into() }),
            ("/shared_memory_bytes", 128.into()),
            ("/arguments/0/type", "*i32".into()),
            ("/arguments", serde_json::json!([])),
            ("/entry_symbol", "other_kernel".into()),
            ("/sha256", "0".repeat(64).into()),
            ("/cubin", "missing.cubin".into()),
        ] {
            let mut manifest: serde_json::Value = serde_json::from_slice(&complete).unwrap();
            let specs = manifest["kernels"].as_array_mut().unwrap();
            let index = specs.iter().position(|spec| spec["name"] == name).unwrap();
            if field == "missing" {
                specs.remove(index);
            } else if field == "unexpected" {
                let mut unexpected = specs[index].clone();
                unexpected["name"] = value.clone();
                unexpected["entry_symbol"] = value;
                specs.push(unexpected);
            } else {
                *specs[index].pointer_mut(field).unwrap() = value;
            }
            std::fs::write(&path, manifest.to_string()).unwrap();
            mock::clear_calls();
            mock::fail_once_with(Operation::ModuleLoadData, 2);
            let error = Inkling2Executor::load(&ctx, &pkg, &dirs, options.clone())
                .err()
                .unwrap_or_else(|| panic!("accepted {name} with invalid {field}"));
            match field {
                "unexpected" => assert!(
                    matches!(
                        &error,
                        ExecutorError::Manifest(message)
                            if message.contains("kernel set has unexpected entry")
                    ),
                    "{error:?}"
                ),
                "/arguments" | "/arguments/0/type" => assert!(
                    matches!(&error, ExecutorError::KernelArgumentMismatch(kernel) if kernel == name),
                    "{error:?}"
                ),
                "/sha256" => assert!(
                    matches!(&error, ExecutorError::KernelHashMismatch(kernel) if kernel == name),
                    "{error:?}"
                ),
                _ => assert!(
                    matches!(&error, ExecutorError::Manifest(message) if message.contains(name)),
                    "{error:?}"
                ),
            }
            let calls = mock::calls();
            for op in [
                Operation::ModuleLoadData,
                Operation::ModuleGetFunction,
                Operation::MemoryAllocate,
            ] {
                assert!(!calls.contains(&op), "{name} {field}: {op:?}");
            }
            assert_eq!(mock::allocated_bytes(), 0);
        }
    }

    std::fs::write(&path, complete).unwrap();
    let options = Inkling2ExecutorOptions {
        skinny_bf16_gemm: true,
        attnres_smallm: true,
        ..mock_options(&dir.0)
    };
    assert!(matches!(
        Inkling2Executor::load(&ctx, &pkg, &dirs, options.clone()),
        Err(ExecutorError::Cuda(CudaError::Driver {
            operation: "cuModuleLoadData",
            code: 2,
            ..
        }))
    ));
    Inkling2Executor::load(&ctx, &pkg, &dirs, options).unwrap();
}

#[test]
fn wave13_preflight_validates_all_packs_before_the_first_module_load() {
    let ctx = mock_context();
    let dir = TempDir::new("wave13-all-pack-preflight");
    let dirs = wave11_mock_packs(&dir.0);
    let bytes = build_synthetic_inkling2_package(&dir.0);
    let pkg = ExecutionPackage::parse(&bytes).unwrap().validate().unwrap();
    let wave13 = Inkling2ExecutorOptions {
        skinny_bf16_gemm: true,
        attnres_smallm: true,
        ..mock_options(&dir.0)
    };
    let stacked = Inkling2ExecutorOptions {
        skinny_bf16_gemm: true,
        attnres_smallm: true,
        moe_m64: true,
        ..enable_wave12(wave12_options(&dir.0))
    };
    for (pack, name, field, value, options) in [
        (
            &dirs.inkling_attn_cuda,
            "inkling_swa_attn_cuda",
            "/sha256",
            "0".repeat(64).into(),
            &wave13,
        ),
        (
            &dirs.inkling_moe_cuda,
            "marlin_mxfp8_m8_k128_n128_t256",
            "/sha256",
            "0".repeat(64).into(),
            &wave13,
        ),
        (
            &dirs.marlin_moe,
            "marlin_nvfp4_m8_k128_n128_t256",
            "/constexprs/THREAD_K",
            32.into(),
            &stacked,
        ),
        (
            dirs.marlin_moe_fast.as_ref().unwrap(),
            M64_KERNEL_NAMES[3],
            "/sha256",
            "0".repeat(64).into(),
            &stacked,
        ),
    ] {
        let path = pack.join("manifest.json");
        let complete = std::fs::read(&path).unwrap();
        let mut manifest: serde_json::Value = serde_json::from_slice(&complete).unwrap();
        let spec = manifest["kernels"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|spec| spec["name"] == name)
            .unwrap();
        *spec.pointer_mut(field).unwrap() = value;
        std::fs::write(&path, manifest.to_string()).unwrap();
        mock::clear_calls();
        mock::fail_once_with(Operation::ModuleLoadData, 2);
        let error = Inkling2Executor::load(&ctx, &pkg, &dirs, options.clone())
            .err()
            .unwrap();
        if field == "/sha256" {
            assert!(
                matches!(&error, ExecutorError::KernelHashMismatch(kernel) if kernel == name),
                "{error:?}"
            );
        } else {
            assert!(
                matches!(&error, ExecutorError::Manifest(message) if message.contains("invalid NVFP4 Marlin config") && message.contains(name)),
                "{error:?}"
            );
        }
        assert_wave13_preflight_cuda_idle();
        std::fs::write(&path, complete).unwrap();
    }
}

#[test]
fn wave13_preflight_rejects_insufficient_moe_token_capacity() {
    let ctx = mock_context();
    let dir = TempDir::new("wave13-moe-token-capacity");
    let dirs = wave11_mock_packs(&dir.0);
    let bytes = build_synthetic_inkling2_package(&dir.0);
    let pkg = ExecutionPackage::parse(&bytes).unwrap().validate().unwrap();
    let options = Inkling2ExecutorOptions {
        max_step_tokens: 512,
        skinny_bf16_gemm: true,
        ..mock_options(&dir.0)
    };
    let path = dirs.inkling_moe_cuda.join("manifest.json");
    let mut manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    manifest["kernels"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|spec| spec["name"] == "marlin_moe_align8_e128_k8")
        .unwrap()["constexprs"]["MAX_TOKENS"] = 256.into();
    std::fs::write(&path, manifest.to_string()).unwrap();

    mock::clear_calls();
    mock::fail_once_with(Operation::ModuleLoadData, 2);
    let error = Inkling2Executor::load(&ctx, &pkg, &dirs, options)
        .err()
        .unwrap();
    assert!(
        matches!(&error, ExecutorError::Manifest(message) if message == "marlin_moe_align8_e128_k8 MAX_TOKENS=256 cannot support max_step_tokens=512; rebuild inkling_moe_cuda"),
        "{error:?}"
    );
    assert_wave13_preflight_cuda_idle();
}

#[test]
fn wave13_preflight_rejects_native_kernel_variants() {
    let ctx = mock_context();
    let dir = TempDir::new("wave13-native-variants");
    let dirs = wave11_mock_packs(&dir.0);
    let bytes = build_synthetic_inkling2_package(&dir.0);
    let pkg = ExecutionPackage::parse(&bytes).unwrap().validate().unwrap();
    let options = Inkling2ExecutorOptions {
        skinny_bf16_gemm: true,
        ..mock_options(&dir.0)
    };
    for (label, pack) in [
        ("inkling_ops_cuda", &dirs.inkling_ops_cuda),
        ("inkling_attn_cuda", &dirs.inkling_attn_cuda),
        ("inkling_moe_cuda", &dirs.inkling_moe_cuda),
        ("marlin_moe", &dirs.marlin_moe),
        ("marlin_moe_fast", dirs.marlin_moe_fast.as_ref().unwrap()),
    ] {
        let path = pack.join("manifest.json");
        let complete = std::fs::read(&path).unwrap();
        let mut manifest: serde_json::Value = serde_json::from_slice(&complete).unwrap();
        let spec = &mut manifest["kernels"][0];
        let expected = format!(
            "{label} kernel {} does not support variants",
            spec["name"].as_str().unwrap()
        );
        let mut variant = spec.clone();
        variant["name"] = "unexpected-variant".into();
        variant["sha256"] = "0".repeat(64).into();
        variant["shared_memory_bytes"] = 1_000_000.into();
        spec["variants"] = serde_json::json!([variant]);
        std::fs::write(&path, manifest.to_string()).unwrap();

        mock::clear_calls();
        mock::fail_once_with(Operation::ModuleLoadData, 2);
        let error = Inkling2Executor::load(&ctx, &pkg, &dirs, options.clone())
            .err()
            .unwrap();
        assert!(
            matches!(&error, ExecutorError::Manifest(message) if message == &expected),
            "{error:?}"
        );
        assert_wave13_preflight_cuda_idle();
        std::fs::write(&path, complete).unwrap();
    }
}

#[test]
fn wave13_preflight_rejects_wrong_cubin_with_valid_digest() {
    let ctx = mock_context();
    let dir = TempDir::new("wave13-cubin-mapping");
    let dirs = wave11_mock_packs(&dir.0);
    let bytes = build_synthetic_inkling2_package(&dir.0);
    let pkg = ExecutionPackage::parse(&bytes).unwrap().validate().unwrap();
    let options = Inkling2ExecutorOptions {
        skinny_bf16_gemm: true,
        attnres_smallm: true,
        ..mock_options(&dir.0)
    };
    let path = dirs.inkling_ops_cuda.join("manifest.json");
    let complete = std::fs::read(&path).unwrap();
    let stock = "inkling_ops.cubin";
    let digest = sha256(&std::fs::read(dirs.inkling_ops_cuda.join(stock)).unwrap()).hex();
    for (name, expected) in [
        (SKINNY_BF16, "bf16_gemm_skinny.cubin"),
        (ATTN_RESIDUAL_SMALLM, "attn_residual_smallm.cubin"),
    ] {
        let mut manifest: serde_json::Value = serde_json::from_slice(&complete).unwrap();
        let spec = manifest["kernels"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|spec| spec["name"] == name)
            .unwrap();
        spec["cubin"] = stock.into();
        spec["sha256"] = digest.clone().into();
        std::fs::write(&path, manifest.to_string()).unwrap();
        mock::clear_calls();
        mock::fail_once_with(Operation::ModuleLoadData, 2);
        let error = Inkling2Executor::load(&ctx, &pkg, &dirs, options.clone())
            .err()
            .unwrap();
        assert!(
            matches!(&error, ExecutorError::Manifest(message) if message.contains(name) && message.contains(expected)),
            "{error:?}"
        );
        assert_wave13_preflight_cuda_idle();
    }
}

fn assert_wave13_preflight_cuda_idle() {
    let calls = mock::calls();
    for op in [
        Operation::ModuleLoadData,
        Operation::ModuleGetFunction,
        Operation::MemoryAllocate,
    ] {
        assert!(!calls.contains(&op), "{op:?}");
    }
    assert_eq!(mock::allocated_bytes(), 0);
}

#[test]
fn wave13_skinny_shapes_skip_cublaslt_during_startup_and_graph_execution() {
    let ctx = mock_context();
    let dir = TempDir::new("wave13-skinny-planning");
    let dirs = wave11_mock_packs(&dir.0);
    let bytes = build_synthetic_inkling2_package(&dir.0);
    let pkg = ExecutionPackage::parse(&bytes).unwrap().validate().unwrap();
    let h = HIDDEN_SIZE as u64;
    let rank = GATE_RANK as u64;
    let forbidden = [1, 4, 8].into_iter().flat_map(|m| {
        [
            [m, VOCAB_SIZE as u64, h],
            [m, QRSG_DIM as u64, h],
            [m, rank, 2 * h],
            [m, 2 * h, rank],
        ]
    });
    blas_mock::reject_heuristic_shapes(forbidden);
    for (startup, batched) in [(false, false), (false, true), (true, false), (true, true)] {
        blas_mock::clear_calls();
        let options = Inkling2ExecutorOptions {
            max_step_tokens: 16,
            cuda_graph: true,
            full_graph_buckets: true,
            prefill_last_row_logits: false,
            skinny_bf16_gemm: true,
            batched_message_gate: batched,
            autotune_cublaslt: startup && batched,
            cublaslt_autotune_startup: startup && !batched,
            ..wave11_options(&dir.0)
        };
        let mut exec = Inkling2Executor::load(&ctx, &pkg, &dirs, options).unwrap();
        let tuned = blas_mock::startup_autotune_shapes();
        assert_eq!(tuned.contains(&(16, VOCAB_SIZE as u64, h, true)), startup);
        assert!(tuned.iter().all(|&(m, _, _, _)| m > MAX_VERIFY_LEN as u64));
        let request = exec.admit().unwrap();
        for m in [1, 4, 8] {
            blas_mock::clear_calls();
            mock::clear_calls();
            let input = [Inkling2StepRequest {
                request,
                token_ids: vec![7; m],
            }];
            assert_eq!(exec.step(&input).unwrap().tokens, m);
            assert!(mock::calls().contains(&Operation::GraphLaunch));
            assert!(mock::calls().contains(&Operation::StreamBeginCapture));
            assert!(
                !blas_mock::calls()
                    .iter()
                    .any(|c| matches!(c, blas_mock::Call::Heuristic { .. }))
            );
        }
    }
}

#[test]
fn wave13_graph_planning_error_leaves_inputs_ready_for_retry() {
    let ctx = mock_context();
    let dir = TempDir::new("wave13-plan-retry");
    let dirs = wave11_mock_packs(&dir.0);
    let bytes = build_synthetic_inkling2_package(&dir.0);
    let pkg = ExecutionPackage::parse(&bytes).unwrap().validate().unwrap();
    let options = Inkling2ExecutorOptions {
        cuda_graph: true,
        full_graph_buckets: true,
        prefill_last_row_logits: false,
        skinny_bf16_gemm: true,
        ..wave11_options(&dir.0)
    };
    let mut exec = Inkling2Executor::load(&ctx, &pkg, &dirs, options).unwrap();
    let request = exec.admit().unwrap();
    let m = MAX_VERIFY_LEN + 1;
    let input = [Inkling2StepRequest {
        request,
        token_ids: vec![7; m],
    }];
    blas_mock::reject_heuristic_shapes([[m as u64, QRSG_DIM as u64, HIDDEN_SIZE as u64]]);
    mock::clear_calls();
    let error = exec.step(&input).unwrap_err();
    assert!(
        error.to_string().contains("cublasLtMatmulAlgoGetHeuristic"),
        "{error:?}"
    );
    assert!(!mock::calls().contains(&Operation::CopyHostToDevice));

    blas_mock::reject_heuristic_shapes([]);
    mock::clear_calls();
    mock::fail_once_with(Operation::GraphInstantiate, 2);
    let error = exec.step(&input).unwrap_err();
    assert!(
        matches!(
            error,
            ExecutorError::Cuda(CudaError::Driver {
                operation: "cuGraphInstantiateWithFlags",
                ..
            })
        ),
        "{error:?}"
    );
    assert!(!mock::calls().contains(&Operation::CopyHostToDevice));

    assert_eq!(exec.step(&input).unwrap().tokens, m);
    assert!(mock::calls().contains(&Operation::GraphLaunch));
}

#[test]
fn wave13_skinny_bf16_checks_input_offset_and_operand_extents_before_launch() {
    let ctx = mock_context();
    let dir = TempDir::new("wave13-bf16-bounds");
    let dirs = wave11_mock_packs(&dir.0);
    let bytes = build_synthetic_inkling2_package(&dir.0);
    let pkg = ExecutionPackage::parse(&bytes).unwrap().validate().unwrap();
    let options = Inkling2ExecutorOptions {
        skinny_bf16_gemm: true,
        ..mock_options(&dir.0)
    };
    let exec = Inkling2Executor::load(&ctx, &pkg, &dirs, options).unwrap();
    let x = ctx.allocate::<u16>(9 * 256 + 1).unwrap();
    let w = ctx.allocate::<u16>(256 * 256).unwrap();
    let y = ctx.allocate::<u16>(9 * 256).unwrap();
    let short_w = ctx.allocate::<u16>(256 * 256 - 1).unwrap();
    let short_y = ctx.allocate::<u16>(4 * 256 - 1).unwrap();
    mock::clear_launches();
    blas_mock::clear_calls();
    for (x_offset, w, y, what, expected) in [
        (
            x.len() - 4 * 256 + 1,
            &w,
            &y,
            "skinny GEMM input range",
            x.len() + 1,
        ),
        (1, &short_w, &y, "skinny GEMM weight range", w.len()),
        (1, &w, &short_y, "skinny GEMM output range", 4 * 256),
    ] {
        assert!(matches!(
            exec.gemm_bf16_with_input_offset(&x, x_offset, w, y, 4, 256, 256),
            Err(ExecutorError::Cuda(CudaError::InvalidLength {
                what: label,
                expected: count,
                ..
            })) if label == what && count == expected
        ));
    }
    assert!(matches!(
        exec.gemm_bf16_with_input_offset(&x, usize::MAX, &w, &y, 4, 256, 256),
        Err(ExecutorError::Cuda(CudaError::SizeOverflow(
            "skinny GEMM input range"
        )))
    ));
    let short_logits = ctx.allocate::<f32>(4 * 256 - 1).unwrap();
    assert!(matches!(
        exec.gemm_bf16_to_f32(&x, &w, &short_logits, [4, 256, 256]),
        Err(ExecutorError::Cuda(CudaError::InvalidLength {
            what: "skinny GEMM output range",
            expected: 1024,
            actual: 1023,
        }))
    ));
    assert!(mock::launches().is_empty());
    assert!(blas_mock::calls().is_empty());

    for (m, n, k) in [(4, 256, 256), (4, 255, 256), (4, 256, 255), (9, 256, 256)] {
        exec.gemm_bf16_with_input_offset(&x, 1, &w, &y, m, n, k)
            .unwrap();
    }
    let kernels: Vec<_> = mock::launches()
        .into_iter()
        .map(|launch| (launch.name, launch.grid))
        .collect();
    assert_eq!(
        kernels,
        [
            (SKINNY_BF16.to_owned(), [64, 1, 1]),
            (SKINNY_BATCHED_SMALLN.to_owned(), [255, 1, 1]),
        ]
    );
    assert_eq!(
        blas_mock::calls()
            .into_iter()
            .filter(|call| matches!(call, blas_mock::Call::Matmul { .. }))
            .count(),
        2
    );
}

#[test]
fn wave13_dispatches_in_eager_steps_and_serve_graphs_without_device_allocations() {
    let ctx = mock_context();
    mock::set_multiprocessor_count(108);
    let dir = TempDir::new("wave13-steps");
    let dirs = wave11_mock_packs(&dir.0);
    let bytes = build_synthetic_inkling2_package(&dir.0);
    let pkg = ExecutionPackage::parse(&bytes).unwrap().validate().unwrap();

    let mut baseline = Vec::new();
    let mut baseline_footprint = None;
    for enabled in [false, true] {
        let options = Inkling2ExecutorOptions {
            cuda_graph: true,
            serve_graph_buckets: true,
            prefill_last_row_logits: false,
            attnres_vec4: true,
            batched_message_gate: true,
            skinny_bf16_gemm: enabled,
            attnres_smallm: enabled,
            ..enable_wave12(wave12_options(&dir.0))
        };
        let allocated = mock::allocated_bytes();
        let mut exec = Inkling2Executor::load(&ctx, &pkg, &dirs, options).unwrap();
        let allocation = (exec.vram_footprint(), mock::allocated_bytes() - allocated);
        if enabled {
            assert_eq!(baseline_footprint, Some(allocation));
        } else {
            baseline_footprint = Some(allocation);
        }

        let mut cases: Vec<_> = (1..=8).map(|m| (m, m, false)).collect();
        cases.extend([
            (4, 1, true),
            (8, 1, true),
            (9, 3, true),
            (64, 8, true),
            (1024, 1, false),
        ]);
        for (index, (m, b, verify)) in cases.into_iter().enumerate() {
            let slots: Vec<_> = (0..b).map(|_| exec.admit().unwrap()).collect();
            let input: Vec<_> = slots
                .iter()
                .map(|&request| Inkling2StepRequest {
                    request,
                    token_ids: vec![7; m / b],
                })
                .collect();
            let commit: Vec<_> = slots.iter().map(|&request| (request, 0)).collect();
            let step = |exec: &mut Inkling2Executor<'_>| {
                let output = if verify {
                    let output = exec.step_verify(&input).unwrap();
                    exec.commit(&commit).unwrap();
                    output
                } else {
                    exec.step(&input).unwrap()
                };
                assert_eq!(output.tokens, m);
            };
            let vram_before_step = mock::allocated_bytes();
            exec.options.cuda_graph = false;
            mock::clear_launches();
            blas_mock::clear_calls();
            step(&mut exec);
            let eager = mock::launches();
            let count = |name| eager.iter().filter(|launch| launch.name == name).count();
            let gemms: Vec<_> = blas_mock::calls()
                .into_iter()
                .filter_map(|call| match call {
                    blas_mock::Call::Matmul { a, b, d, .. } => Some((a, b, d)),
                    _ => None,
                })
                .collect();
            let small_gemm = enabled && m <= MAX_VERIFY_LEN;
            let lm_heads: Vec<_> = gemms
                .iter()
                .filter(|&&(weight, _, _)| weight == exec.weights.unembed.address())
                .collect();
            assert_eq!(count(SKINNY_F32), usize::from(small_gemm), "M={m}");
            assert_eq!(lm_heads.len(), usize::from(!small_gemm), "M={m}");
            for &&(_, input, output) in &lm_heads {
                assert_eq!(input, exec.scratch.final_normed_bf16.address());
                assert_eq!(output, exec.scratch.logits_f32.address());
            }

            let (residual, residual_norm) = match (m <= FULL_GRAPH_MAX_M, enabled) {
                (true, true) => (ATTN_RESIDUAL_SMALLM, ATTN_RESIDUAL_NORM_SMALLM),
                (true, false) => (ATTN_RESIDUAL_V3, ATTN_RESIDUAL_NORM_V3),
                (false, _) => (ATTN_RESIDUAL_VEC4, ATTN_RESIDUAL_NORM_VEC4),
            };
            let residual_counts = (count(residual), count(residual_norm));
            assert!(residual_counts.0 > 0 && residual_counts.1 > 0);
            assert_eq!(
                count(ATTN_RESIDUAL_SMALLM) + count(ATTN_RESIDUAL_NORM_SMALLM),
                if enabled && m <= FULL_GRAPH_MAX_M {
                    residual_counts.0 + residual_counts.1
                } else {
                    0
                },
                "M={m}"
            );
            if enabled && m <= FULL_GRAPH_MAX_M {
                assert_eq!(count(ATTN_RESIDUAL_V3) + count(ATTN_RESIDUAL_NORM_V3), 0);
                for launch in eager
                    .iter()
                    .filter(|l| l.name == residual || l.name == residual_norm)
                {
                    assert_eq!(launch.grid, [m as u32, 1, 1]);
                    assert_eq!(launch.block, [576, 1, 1]);
                    assert_eq!(launch.shared_memory_bytes, 0);
                }
            }

            let batched_down = eager
                .iter()
                .filter(|l| l.name == SKINNY_BATCHED_SMALLN && l.grid == [64, 3, 1])
                .count();
            let batched_fg = eager
                .iter()
                .filter(|l| l.name == SKINNY_BATCHED_K64 && l.grid == [288, 3, 1])
                .count();
            for actual in [batched_down, batched_fg] {
                assert_eq!(actual, if small_gemm { 2 * CORE_LEN } else { 0 }, "M={m}");
            }

            let skinny_launches = &WAVE13_OPS[..4];
            let skinny_count: usize = skinny_launches.iter().copied().map(count).sum();
            if small_gemm {
                for n in [QRSG_DIM, HIDDEN_SIZE] {
                    assert_eq!(
                        eager
                            .iter()
                            .filter(|l| l.name == SKINNY_BF16
                                && l.grid == [(n as u32).div_ceil(4), 1, 1])
                            .count(),
                        NUM_VISITS
                    );
                }
                let lm_head = eager.iter().find(|l| l.name == SKINNY_F32).unwrap();
                assert_eq!(lm_head.grid, [50_256, 1, 1]);
                for launch in eager
                    .iter()
                    .filter(|l| skinny_launches.contains(&l.name.as_str()))
                {
                    assert_eq!(launch.block, [128, 1, 1]);
                    assert_eq!(launch.shared_memory_bytes, 0);
                }
            } else {
                assert_eq!(skinny_count, 0, "M={m}");
            }
            if m == 1024 {
                assert_eq!(count(SWA_BM20_SPLIT_FAST), NUM_SWA_VISITS);
                assert_eq!(count(GLOBAL_BM20_FAST), NUM_GLOBAL_VISITS);
            }
            if enabled {
                let (legacy_gemms, legacy_residual_counts) = baseline[index];
                assert_eq!(legacy_residual_counts, residual_counts, "M={m}");
                assert_eq!(
                    legacy_gemms,
                    gemms.len() + skinny_count + 2 * batched_down,
                    "M={m}"
                );
            } else {
                baseline.push((gemms.len(), residual_counts));
            }

            exec.options.cuda_graph = true;
            mock::clear_calls();
            mock::clear_graph_launches();
            mock::clear_launches();
            blas_mock::clear_calls();
            step(&mut exec);
            if m <= FULL_GRAPH_MAX_M {
                assert!(
                    mock::calls().contains(&Operation::StreamBeginCapture),
                    "M={m}"
                );
                assert_eq!(blas_mock::heuristics_during_capture(), 0);
                let trace = |launches: Vec<mock::LaunchRecord>| {
                    launches
                        .into_iter()
                        .filter(|l| {
                            l.name == residual
                                || l.name == residual_norm
                                || skinny_launches.contains(&l.name.as_str())
                        })
                        .collect::<Vec<_>>()
                };
                assert_eq!(trace(mock::captured_launches()), trace(eager), "M={m}");
                let graph = mock::graph_launches()[0];
                mock::clear_calls();
                step(&mut exec);
                assert!(
                    !mock::calls().contains(&Operation::StreamBeginCapture),
                    "M={m}"
                );
                assert_eq!(mock::graph_launches(), [graph, graph]);
            } else {
                assert!(!mock::calls().contains(&Operation::StreamBeginCapture));
                assert!(mock::graph_launches().is_empty());
                assert_eq!(
                    mock::launches()
                        .into_iter()
                        .filter(|l| l.name == residual_norm)
                        .count(),
                    residual_counts.1
                );
            }
            assert_eq!(mock::allocated_bytes(), vram_before_step, "M={m}");
            for slot in slots {
                exec.release(slot).unwrap();
            }
        }
    }
}

#[test]
fn wave13_skinny_gemm_replaces_split_and_fused_message_gate_projections() {
    let ctx = mock_context();
    let dir = TempDir::new("wave13-message-gate");
    let dirs = wave11_mock_packs(&dir.0);
    let bytes = build_synthetic_inkling2_package(&dir.0);
    let pkg = ExecutionPackage::parse(&bytes).unwrap().validate().unwrap();

    for (fused_projections, fast_message_gate) in [(false, false), (true, false), (true, true)] {
        let options = Inkling2ExecutorOptions {
            skinny_bf16_gemm: true,
            fused_projections,
            fast_message_gate,
            ..mock_options(&dir.0)
        };
        let exec = Inkling2Executor::load(&ctx, &pkg, &dirs, options).unwrap();
        let layer = &exec.weights.layers[CORE_START];
        let Some(MessageGateControllers::Separate(branches)) = &layer.controllers else {
            panic!("expected separate MessageGate controllers");
        };
        for m in [1, 4, 8, 9] {
            mock::clear_launches();
            blas_mock::clear_calls();
            exec.enqueue_message_gate_rmsnorm(
                m,
                exec.scratch.x_f32.as_arg(),
                exec.scratch.msg_out_f32.as_arg(),
                &branches[3],
                exec.scratch.mlp_hidden_f32.as_arg(),
                &layer.mlp_norm,
                &exec.scratch.mlp_in_bf16,
            )
            .unwrap();
            let mut skinny = vec![];
            let mut tc = 0;
            for launch in mock::launches() {
                match launch.name.as_str() {
                    SKINNY_BATCHED_SMALLN | SKINNY_BATCHED_K64 => {
                        skinny.push((launch.name, launch.grid));
                    }
                    "message_gate_up_apply_tc_cuda" => tc += 1,
                    _ => (),
                }
            }
            let up = if fused_projections { 1 } else { 2 };
            let columns = if fused_projections { 288 } else { 144 };
            let mut expected = vec![];
            if m <= MAX_VERIFY_LEN {
                expected.push((SKINNY_BATCHED_SMALLN.to_owned(), [64, 1, 1]));
                if !fast_message_gate {
                    expected.extend(std::iter::repeat_n(
                        (SKINNY_BATCHED_K64.to_owned(), [columns, 1, 1]),
                        up,
                    ));
                }
            }
            assert_eq!(skinny, expected, "M={m}");
            assert_eq!(tc, usize::from(fast_message_gate), "M={m}");
            assert_eq!(
                blas_mock::calls()
                    .into_iter()
                    .filter(|call| matches!(call, blas_mock::Call::Matmul { .. }))
                    .count(),
                if m <= MAX_VERIFY_LEN {
                    0
                } else if fast_message_gate {
                    1
                } else {
                    1 + up
                },
                "M={m}"
            );
        }
    }
}

#[test]
fn wave13_skinny_lm_head_keys_off_emitting_rows_in_long_prefill() {
    let ctx = mock_context();
    let dir = TempDir::new("wave13-prefill-lm-head");
    let dirs = wave11_mock_packs(&dir.0);
    let bytes = build_synthetic_inkling2_package(&dir.0);
    let pkg = ExecutionPackage::parse(&bytes).unwrap().validate().unwrap();
    let options = Inkling2ExecutorOptions {
        skinny_bf16_gemm: true,
        attnres_smallm: true,
        attnres_vec4: true,
        greedy_argmax_fast: true,
        capture_dspark_taps: false,
        ..wave11_options(&dir.0)
    };
    let mut exec = Inkling2Executor::load(&ctx, &pkg, &dirs, options).unwrap();
    let request = exec.admit().unwrap();
    let input = [Inkling2StepRequest {
        request,
        token_ids: vec![7; 1024],
    }];
    for emit in [true, false] {
        mock::clear_launches();
        mock::clear_device_copies();
        blas_mock::clear_calls();
        let output = exec.step_prefill_with_emit(&input, &[emit], true).unwrap();
        assert_eq!(output.tokens, 1024);
        let launches = mock::launches();
        let skinny: Vec<_> = launches
            .iter()
            .filter(|l| WAVE13_OPS.contains(&l.name.as_str()))
            .map(|l| (l.name.as_str(), l.grid))
            .collect();
        assert_eq!(
            skinny,
            if emit {
                vec![(SKINNY_F32, [50_256, 1, 1])]
            } else {
                vec![]
            }
        );
        assert!(launches.iter().any(|l| l.name == ATTN_RESIDUAL_NORM_VEC4));
        if emit {
            let final_norm = launches
                .iter()
                .rfind(|l| l.name == ATTN_RESIDUAL_NORM_VEC4)
                .unwrap();
            assert_eq!(
                final_norm.arguments[4],
                exec.scratch.final_normed_bf16.address()
            );
            assert!(mock::device_copies().iter().any(|copy| {
                copy.source
                    == exec.scratch.final_normed_bf16.address() + (1023 * HIDDEN_SIZE * 2) as u64
                    && copy.destination == exec.scratch.o_proj_bf16.address()
                    && copy.bytes == HIDDEN_SIZE * 2
            }));
            let argmax = launches
                .iter()
                .find(|l| l.name == "lm_argmax_softcap_f32_split_cuda")
                .unwrap();
            assert_eq!(argmax.arguments[0], exec.scratch.logits_f32.address());
        }
        assert!(!blas_mock::calls().into_iter().any(|call| {
            matches!(call, blas_mock::Call::Matmul { a, .. } if a == exec.weights.unembed.address())
        }));
    }
}

#[test]
fn wave15_tc_reg_pack_preflights_before_any_cuda_load_or_allocation() {
    let ctx = mock_context();
    let dir = TempDir::new("wave15-preflight");
    let dirs = wave11_mock_packs(&dir.0);
    let bytes = build_synthetic_inkling2_package(&dir.0);
    let pkg = ExecutionPackage::parse(&bytes).unwrap().validate().unwrap();
    let options = Inkling2ExecutorOptions {
        skinny_bf16_tc_reg: true,
        ..mock_options(&dir.0)
    };
    let assert_rejected = |expected: &[&str]| {
        mock::clear_calls();
        mock::fail_once_with(Operation::ModuleLoadData, 2);
        mock::fail_once_with(Operation::MemoryAllocate, 2);
        let error = Inkling2Executor::load(&ctx, &pkg, &dirs, options.clone())
            .err()
            .expect("the invalid pack must be rejected");
        for text in expected {
            assert!(error.to_string().contains(text), "{text}: {error:?}");
        }
        assert_wave13_preflight_cuda_idle();
    };

    let path = dirs.inkling_ops_cuda.join("manifest.json");
    let complete = without_pack_entries(&path, &WAVE15_OPS);
    assert_rejected(&[
        "--inkling-skinny-bf16-tc-reg",
        SKINNY_TC_REG_BF16,
        SKINNY_TC_REG_F32,
    ]);
    without_pack_entries(&path, &WAVE13_OPS);
    assert_rejected(&[
        "--inkling-skinny-bf16-tc-reg",
        SKINNY_TC_REG_BF16,
        SKINNY_TC_REG_F32,
    ]);

    for name in WAVE15_OPS {
        let stock = "inkling_ops.cubin";
        let stock_digest = sha256(&std::fs::read(dirs.inkling_ops_cuda.join(stock)).unwrap()).hex();
        for (field, value, message) in [
            ("grid", "(cdiv(N, 4), 1, 1)".into(), "expected grid"),
            ("num_warps", 2.into(), "num_warps=1"),
            ("shared_memory_bytes", 4.into(), "0 dynamic shared memory"),
            ("entry_symbol", SKINNY_BF16.into(), "entry_symbol"),
            ("cubin", stock.into(), "bf16_gemm_tc_reg.cubin"),
            ("sha256", "0".repeat(64).into(), "SHA-256 mismatch"),
            (
                "variants",
                serde_json::Value::Null,
                "does not support variants",
            ),
        ] {
            let mut manifest: serde_json::Value = serde_json::from_slice(&complete).unwrap();
            let spec = manifest["kernels"]
                .as_array_mut()
                .unwrap()
                .iter_mut()
                .find(|spec| spec["name"] == name)
                .unwrap();
            if field == "variants" {
                let mut variant = spec.clone();
                variant["name"] = "unexpected-variant".into();
                spec[field] = serde_json::json!([variant]);
            } else {
                spec[field] = value;
            }
            if field == "cubin" {
                spec["sha256"] = stock_digest.clone().into();
            }
            std::fs::write(&path, manifest.to_string()).unwrap();
            assert_rejected(&[name, message]);
        }
    }
    std::fs::write(&path, complete).unwrap();
    for pack in [
        &dirs.marlin_moe,
        dirs.marlin_moe_fast.as_ref().unwrap(),
        &dirs.inkling_moe_cuda,
        &dirs.inkling_attn_cuda,
        &dirs.inkling_ops_cuda,
    ] {
        let path = pack.join("manifest.json");
        let valid = std::fs::read(&path).unwrap();
        let mut manifest: serde_json::Value = serde_json::from_slice(&valid).unwrap();
        let spec = &mut manifest["kernels"][0];
        let name = spec["name"].as_str().unwrap().to_owned();
        spec["sha256"] = "0".repeat(64).into();
        std::fs::write(&path, manifest.to_string()).unwrap();
        assert_rejected(&[&name, "SHA-256 mismatch"]);
        std::fs::write(&path, valid).unwrap();
    }
}

#[test]
fn wave15_dispatches_dense_lm_head_and_message_gate_in_graphs_without_extra_vram() {
    let ctx = mock_context();
    let dir = TempDir::new("wave15-dispatch");
    let dirs = wave11_mock_packs(&dir.0);
    let bytes = build_synthetic_inkling2_package(&dir.0);
    let pkg = ExecutionPackage::parse(&bytes).unwrap().validate().unwrap();
    let mut wave13_footprint = None;
    let h = HIDDEN_SIZE as u64;
    let r = GATE_RANK as u64;

    for (scalar, m4, tc_reg, tc_reg_m4, scalar_max) in [
        (true, false, false, false, 8),
        (true, true, false, false, 4),
        (true, false, true, false, 4),
        (true, false, true, true, 3),
        (false, false, true, false, 0),
    ] {
        let options = Inkling2ExecutorOptions {
            cuda_graph: true,
            full_graph_buckets: true,
            max_step_tokens: 17,
            prefill_last_row_logits: false,
            batched_message_gate: true,
            skinny_bf16_gemm: scalar,
            skinny_bf16_m4: m4,
            skinny_bf16_tc_reg: tc_reg,
            skinny_bf16_tc_reg_m4: tc_reg_m4,
            ..wave11_options(&dir.0)
        };
        let limit = validate_package_shape(&pkg, &options).unwrap();
        let estimated =
            Inkling2VramFootprint::estimate_for_options(&options, 74, true, limit).unwrap();
        let before = mock::allocated_bytes();
        let mut exec = Inkling2Executor::load(&ctx, &pkg, &dirs, options).unwrap();
        let allocation = (
            estimated,
            exec.vram_footprint(),
            mock::allocated_bytes() - before,
        );
        assert_eq!(allocation, *wave13_footprint.get_or_insert(allocation));

        let request = exec.admit().unwrap();
        for m in 1..=17_u64 {
            let scalar = m <= scalar_max;
            let tc = tc_reg && (scalar_max + 1..=16).contains(&m);
            let mut forbidden = Vec::new();
            if scalar || tc {
                forbidden.extend([[m, QRSG_DIM as u64, h], [m, VOCAB_SIZE as u64, h]]);
            }
            if scalar {
                forbidden.extend([[m, r, 2 * h], [m, 2 * h, r]]);
            }
            blas_mock::reject_heuristic_shapes(forbidden);
            blas_mock::clear_calls();
            mock::clear_launches();
            mock::clear_calls();
            let before_step = mock::allocated_bytes();
            let input = [Inkling2StepRequest {
                request,
                token_ids: vec![7; m as usize],
            }];
            assert_eq!(exec.step(&input).unwrap().tokens, m as usize);
            assert!(
                mock::calls().contains(&Operation::StreamBeginCapture),
                "M={m}"
            );
            assert!(mock::calls().contains(&Operation::GraphLaunch), "M={m}");
            assert_eq!(blas_mock::heuristics_during_capture(), 0);
            assert_eq!(mock::allocated_bytes(), before_step);

            let launches = mock::launches();
            let count = |name: &str, grid: [u32; 3]| {
                launches
                    .iter()
                    .filter(|l| l.name == name && l.grid == grid)
                    .count()
            };
            for (name, grid, expected) in [
                (
                    SKINNY_BF16,
                    [(QRSG_DIM as u32).div_ceil(4), 1, 1],
                    NUM_VISITS * usize::from(scalar),
                ),
                (
                    SKINNY_F32,
                    [(VOCAB_SIZE as u32).div_ceil(4), 1, 1],
                    usize::from(scalar),
                ),
                (
                    SKINNY_TC_REG_BF16,
                    [(QRSG_DIM as u32).div_ceil(8), 1, 1],
                    NUM_VISITS * usize::from(tc),
                ),
                (
                    SKINNY_TC_REG_F32,
                    [(VOCAB_SIZE as u32).div_ceil(8), 1, 1],
                    usize::from(tc),
                ),
                (
                    SKINNY_BATCHED_SMALLN,
                    [GATE_RANK as u32, 3, 1],
                    2 * CORE_LEN * usize::from(scalar),
                ),
                (
                    SKINNY_BATCHED_K64,
                    [(2 * HIDDEN_SIZE as u32).div_ceil(16), 3, 1],
                    2 * CORE_LEN * usize::from(scalar),
                ),
                (
                    SKINNY_BATCHED_SMALLN,
                    [GATE_RANK as u32, 1, 1],
                    2 * CORE_LEN * usize::from(scalar),
                ),
                (
                    SKINNY_BATCHED_K64,
                    [(2 * HIDDEN_SIZE as u32).div_ceil(16), 1, 1],
                    2 * CORE_LEN * usize::from(scalar),
                ),
            ] {
                assert_eq!(count(name, grid), expected, "{name} M={m} {grid:?}");
            }
            for launch in launches
                .iter()
                .filter(|l| WAVE15_OPS.contains(&l.name.as_str()))
            {
                assert_eq!(
                    launch.grid,
                    [(launch.arguments[4] as u32).div_ceil(8), 1, 1]
                );
                assert_eq!(launch.block, [32, 1, 1]);
                assert_eq!(launch.shared_memory_bytes, 0);
                assert_eq!(launch.arguments[3], m);
                assert!(launch.arguments[4] >= 256 && launch.arguments[5] >= 256);
            }
            let LayerQrsgWeights::Fused { wqrsg } = &exec.weights.layers[0].qrsg else {
                unreachable!()
            };
            if tc {
                let dense_args = launches
                    .iter()
                    .find(|l| l.name == SKINNY_TC_REG_BF16 && l.arguments[1] == wqrsg.address())
                    .unwrap();
                assert_eq!(
                    dense_args.arguments,
                    [
                        exec.scratch.norm_q_bf16.address(),
                        wqrsg.address(),
                        exec.scratch.moe_gate_up_bf16.address(),
                        m,
                        QRSG_DIM as u64,
                        h,
                    ]
                );
                let head = launches
                    .iter()
                    .find(|l| l.name == SKINNY_TC_REG_F32)
                    .unwrap();
                assert_eq!(
                    head.arguments,
                    [
                        exec.scratch.final_normed_bf16.address(),
                        exec.weights.unembed.address(),
                        exec.scratch.logits_f32.address(),
                        m,
                        VOCAB_SIZE as u64,
                        h,
                    ]
                );
            }

            let Some(MessageGateControllers::Batched(gate)) =
                &exec.weights.layers[CORE_START].controllers
            else {
                unreachable!()
            };
            let MessageGateUpWeights::Fused { forget_gain } = &gate.mlp.up else {
                unreachable!()
            };
            let matmul_weights: HashSet<_> = blas_mock::calls()
                .into_iter()
                .filter_map(|call| match call {
                    blas_mock::Call::Matmul { a, .. } => Some(a),
                    _ => None,
                })
                .collect();
            for w in [wqrsg, &exec.weights.unembed] {
                assert_eq!(
                    matmul_weights.contains(&w.address()),
                    !scalar && !tc,
                    "M={m}"
                );
            }
            for w in [
                &gate.attn_kv_down,
                &gate.attn_kv_fg,
                &gate.mlp.down,
                forget_gain,
            ] {
                assert_eq!(matmul_weights.contains(&w.address()), !scalar, "M={m}");
            }
        }
    }
}

#[test]
fn wave15_autotune_and_warmup_only_plan_reachable_lm_head_rows() {
    let ctx = mock_context();
    let dir = TempDir::new("wave15-startup-plans");
    let dirs = wave11_mock_packs(&dir.0);
    let bytes = build_synthetic_inkling2_package(&dir.0);
    let pkg = ExecutionPackage::parse(&bytes).unwrap().validate().unwrap();
    let h = HIDDEN_SIZE as u64;
    let v = VOCAB_SIZE as u64;
    let r = GATE_RANK as u64;

    for modern in [false, true] {
        for (slots, drafts, max_step, expected_head) in [
            (1, 0, 80, &[][..]),
            (4, 0, 512, &[][..]),
            (4, 1, 80, if modern { &[8][..] } else { &[6, 8][..] }),
            (4, 3, 5, &[][..]),
        ] {
            // M4-only returns dense and MessageGate GEMMs above M=4 to cuBLASLt.
            let max_head = (slots * (drafts + 1)).min(max_step);
            let forbidden = (1..=max_step as u64).flat_map(|m| {
                let mut shapes = Vec::new();
                if m <= 4 || m > max_head as u64 {
                    shapes.push([m, v, h]);
                }
                if m <= 4 {
                    shapes.extend([[m, QRSG_DIM as u64, h], [m, r, 2 * h], [m, 2 * h, r]]);
                }
                shapes
            });
            blas_mock::reject_heuristic_shapes(forbidden);
            blas_mock::clear_calls();
            let options = Inkling2ExecutorOptions {
                max_slots: slots,
                startup_max_verify_rows: Some(drafts + 1),
                max_step_tokens: max_step,
                cuda_graph: true,
                serve_graph_buckets: true,
                prefill_last_row_logits: true,
                batched_message_gate: true,
                skinny_bf16_gemm: true,
                skinny_bf16_m4: true,
                autotune_cublaslt: modern,
                cublaslt_autotune_startup: !modern,
                ..wave11_options(&dir.0)
            };
            let exec = Inkling2Executor::load(&ctx, &pkg, &dirs, options).unwrap();
            let tuned = blas_mock::startup_autotune_shapes();
            let head_rows: Vec<_> = tuned
                .iter()
                .filter_map(|&(m, n, k, f32)| (n == v && k == h && f32).then_some(m))
                .collect();
            assert_eq!(
                head_rows, expected_head,
                "modern={modern} slots={slots} drafts={drafts}"
            );
            let m = (max_step.min(8)) as u64;
            assert!(tuned.contains(&(m, QRSG_DIM as u64, h, false)));
            assert!(tuned.contains(&(m, r, 2 * h, false)));
            drop(exec);
        }

        // Even when both dense output types use TC-reg, batched and small-N projections still
        // need cuBLASLt plans at these rows.
        blas_mock::reject_heuristic_shapes(
            (1..=16).flat_map(|m| [[m, QRSG_DIM as u64, h], [m, v, h]]),
        );
        blas_mock::clear_calls();
        let options = Inkling2ExecutorOptions {
            max_step_tokens: 16,
            cuda_graph: true,
            serve_graph_buckets: true,
            prefill_last_row_logits: false,
            batched_message_gate: true,
            skinny_bf16_gemm: true,
            skinny_bf16_tc_reg: true,
            skinny_bf16_tc_reg_m4: true,
            autotune_cublaslt: modern,
            cublaslt_autotune_startup: !modern,
            ..wave11_options(&dir.0)
        };
        let exec = Inkling2Executor::load(&ctx, &pkg, &dirs, options).unwrap();
        let tuned = blas_mock::startup_autotune_shapes();
        for m in [4, 8, 16] {
            assert!(tuned.contains(&(m, r, 2 * h, false)));
            assert!(tuned.contains(&(m, 2 * h, r, true)));
        }
        drop(exec);
    }
}

#[test]
fn wave15_fixed_draft_startup_skips_unreachable_lm_head_rows() {
    let ctx = mock_context();
    let dir = TempDir::new("wave15-fixed-draft-startup");
    let dirs = wave11_mock_packs(&dir.0);
    let bytes = build_synthetic_inkling2_package(&dir.0);
    let pkg = ExecutionPackage::parse(&bytes).unwrap().validate().unwrap();
    blas_mock::reject_heuristic_shapes([[8, VOCAB_SIZE as u64, HIDDEN_SIZE as u64]]);

    for (legacy, modern, serve_graphs) in [
        (true, false, false),
        (false, true, false),
        (false, false, true),
    ] {
        let options = Inkling2ExecutorOptions {
            max_slots: 5,
            startup_max_verify_rows: Some(3),
            max_step_tokens: 80,
            cuda_graph: serve_graphs,
            serve_graph_buckets: serve_graphs,
            prefill_last_row_logits: true,
            skinny_bf16_gemm: true,
            skinny_bf16_m4: true,
            autotune_cublaslt: modern,
            cublaslt_autotune_startup: legacy,
            ..wave11_options(&dir.0)
        };
        Inkling2Executor::load(&ctx, &pkg, &dirs, options).unwrap_or_else(|error| {
            panic!("legacy={legacy} modern={modern} serve_graphs={serve_graphs}: {error}")
        });
    }
}

#[test]
fn wave15_startup_rows_allow_shorter_adaptive_and_standalone_verify() {
    let mut options = Inkling2ExecutorOptions {
        max_slots: 5,
        max_step_tokens: 14,
        prefill_last_row_logits: true,
        startup_max_verify_rows: Some(3),
        startup_min_verify_rows: Some(2),
        ..Inkling2ExecutorOptions::default()
    };
    let uniform_rows = [1, 2, 3, 4, 5, 6, 8, 9, 10, 12];
    for serve_graph_only in [false, true] {
        assert_eq!(
            startup_logit_rows(&options, 3, serve_graph_only).collect::<Vec<_>>(),
            uniform_rows,
        );
    }

    options.startup_max_verify_rows = None;
    options.startup_min_verify_rows = None;
    assert!(startup_logit_rows(&options, 3, false).eq(1..=14));
    assert!(startup_logit_rows(&options, 3, true).eq(uniform_rows));
}

#[test]
fn wave15_serve_graph_warmup_skips_eager_only_lm_head_rows() {
    let ctx = mock_context();
    let dir = TempDir::new("wave15-serve-graph-startup");
    let dirs = wave11_mock_packs(&dir.0);
    let bytes = build_synthetic_inkling2_package(&dir.0);
    let pkg = ExecutionPackage::parse(&bytes).unwrap().validate().unwrap();
    blas_mock::reject_heuristic_shapes([[24, VOCAB_SIZE as u64, HIDDEN_SIZE as u64]]);
    let options = Inkling2ExecutorOptions {
        max_slots: 1,
        startup_max_verify_rows: Some(1),
        max_step_tokens: 80,
        cuda_graph: true,
        serve_graph_buckets: true,
        prefill_last_row_logits: false,
        ..wave11_options(&dir.0)
    };
    let mut exec = Inkling2Executor::load(&ctx, &pkg, &dirs, options).unwrap();
    let request = exec.admit().unwrap();
    blas_mock::clear_calls();
    let output = exec
        .step(&[Inkling2StepRequest {
            request,
            token_ids: vec![7],
        }])
        .unwrap();
    assert_eq!(output.tokens, 1);
    assert_eq!(exec.graph_bucket_count(), 1);
    assert!(
        !blas_mock::calls()
            .iter()
            .any(|call| matches!(call, blas_mock::Call::Heuristic { .. }))
    );
}

#[test]
fn wave15_modern_autotune_caches_max_full_row_lm_head() {
    let ctx = mock_context();
    let dir = TempDir::new("wave15-max-lm-head");
    let dirs = wave11_mock_packs(&dir.0);
    let bytes = build_synthetic_inkling2_package(&dir.0);
    let pkg = ExecutionPackage::parse(&bytes).unwrap().validate().unwrap();
    let options = Inkling2ExecutorOptions {
        max_step_tokens: 80,
        prefill_last_row_logits: false,
        skinny_bf16_tc_reg: true,
        autotune_cublaslt: true,
        ..wave11_options(&dir.0)
    };
    let mut exec = Inkling2Executor::load(&ctx, &pkg, &dirs, options).unwrap();
    let tuned = blas_mock::startup_autotune_shapes();
    blas_mock::clear_calls();
    blas_mock::return_no_algorithm();
    let request = exec.admit().unwrap();
    let output = exec
        .step(&[Inkling2StepRequest {
            request,
            token_ids: vec![7; 80],
        }])
        .unwrap();
    assert_eq!(output.tokens, 80);
    assert!(tuned.contains(&(80, VOCAB_SIZE as u64, HIDDEN_SIZE as u64, true)));
    assert!(
        !blas_mock::calls()
            .iter()
            .any(|call| matches!(call, blas_mock::Call::Heuristic { .. }))
    );
}

#[test]
fn wave15_tc_reg_requires_dense_shape_and_preserves_input_offsets() {
    let ctx = mock_context();
    let dir = TempDir::new("wave15-abi");
    let dirs = wave11_mock_packs(&dir.0);
    let bytes = build_synthetic_inkling2_package(&dir.0);
    let pkg = ExecutionPackage::parse(&bytes).unwrap().validate().unwrap();
    let options = Inkling2ExecutorOptions {
        skinny_bf16_tc_reg: true,
        ..mock_options(&dir.0)
    };
    let exec = Inkling2Executor::load(&ctx, &pkg, &dirs, options).unwrap();
    let (m, n, k) = (5, 257, 256);
    let x = ctx.allocate::<u16>(m * k + 3).unwrap();
    let w = ctx.allocate::<u16>(n * k).unwrap();
    let y = ctx.allocate::<u16>(m * n).unwrap();
    let logits = ctx.allocate::<f32>(m * n).unwrap();

    mock::clear_launches();
    blas_mock::clear_calls();
    exec.gemm_bf16_with_input_offset(&x, 3, &w, &y, m, n, k)
        .unwrap();
    exec.gemm_bf16_to_f32(&x, &w, &logits, [m, n, k]).unwrap();
    for (n, k) in [(255, k), (n, 255)] {
        exec.gemm_bf16_with_input_offset(&x, 3, &w, &y, m, n, k)
            .unwrap();
        exec.gemm_bf16_to_f32(&x, &w, &logits, [m, n, k]).unwrap();
    }
    let launches = mock::launches();
    assert_eq!(launches.len(), 2);
    for (launch, name, input, out) in [
        (
            &launches[0],
            SKINNY_TC_REG_BF16,
            x.address() + 6,
            y.address(),
        ),
        (
            &launches[1],
            SKINNY_TC_REG_F32,
            x.address(),
            logits.address(),
        ),
    ] {
        assert_eq!(launch.name, name);
        assert_eq!(
            launch.arguments,
            [input, w.address(), out, m as u64, n as u64, k as u64]
        );
        assert_eq!(launch.grid, [33, 1, 1]);
        assert_eq!(launch.block, [32, 1, 1]);
        assert_eq!(launch.shared_memory_bytes, 0);
    }
    assert_eq!(
        blas_mock::calls()
            .iter()
            .filter(|call| matches!(call, blas_mock::Call::Matmul { .. }))
            .count(),
        4
    );
}

#[test]
fn loop_cd_compiled_sm80_pack_only_loads_its_module_when_enabled() {
    use std::process::Command;

    let nvcc = std::env::var_os("NVCC").unwrap_or_else(|| "nvcc".into());
    if !Command::new(&nvcc)
        .arg("--version")
        .output()
        .is_ok_and(|out| out.status.success())
    {
        eprintln!("skipped compiled LoopCD pack check: nvcc unavailable");
        return;
    }
    let ctx = mock_context();
    let dir = TempDir::new("loop-cd-compiled");
    let mut dirs = write_mock_kernel_packs(&dir.0, false);
    dirs.inkling_ops_cuda = dir.0.join("compiled-ops");
    let output = Command::new("python3")
        .current_dir(Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap())
        .args(["-B", "-m", "tools.inkling_ops_cuda", "--out"])
        .arg(&dirs.inkling_ops_cuda)
        .arg("--nvcc")
        .arg(&nvcc)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    let manifest = dirs.inkling_ops_cuda.join("manifest.json");
    let complete = without_pack_entries(&manifest, &[LOOP_CD_STATS, LOOP_CD_APPLY]);
    assert_eq!(
        crate::executor::KernelManifest::parse_any(std::str::from_utf8(&complete).unwrap())
            .unwrap()
            .kernels
            .len(),
        79
    );
    let opts = mock_options(&dir.0);
    let on = Inkling2ExecutorOptions {
        loop_cd_logits: true,
        ..opts.clone()
    };
    assert!(matches!(
        Inkling2Kernels::load(&ctx, &dirs, &on),
        Err(ExecutorError::Manifest(message)) if message.contains("rebuild inkling_ops_cuda")
    ));
    let trace = |options: &Inkling2ExecutorOptions| {
        mock::clear_calls();
        let kernels = Inkling2Kernels::load(&ctx, &dirs, options).unwrap();
        for name in [LOOP_CD_STATS, LOOP_CD_APPLY] {
            assert_eq!(kernels.has_function(name), options.loop_cd_logits);
        }
        let calls = mock::calls();
        let count = |op| calls.iter().filter(|&&call| call == op).count();
        (
            count(Operation::ModuleLoadData),
            count(Operation::ModuleGetFunction),
        )
    };
    let baseline = trace(&opts);
    std::fs::write(&manifest, &complete).unwrap();
    assert_eq!(trace(&opts), baseline);
    assert_eq!(trace(&on), (baseline.0 + 1, baseline.1 + 2));

    // Even the disabled path verifies the optional CUBIN before any module loads.
    std::fs::write(dirs.inkling_ops_cuda.join("loop_cd.cubin"), b"bad image").unwrap();
    mock::clear_calls();
    assert!(matches!(
        Inkling2Kernels::load(&ctx, &dirs, &opts),
        Err(ExecutorError::KernelHashMismatch(name)) if name == LOOP_CD_STATS || name == LOOP_CD_APPLY
    ));
    assert!(!mock::calls().contains(&Operation::ModuleLoadData));
}

#[test]
fn loop_cd_options_enforce_omega_control_ids_and_padded_ring() {
    let ctx = mock_context();
    let dir = TempDir::new("loop-cd-options");
    let dirs = write_mock_kernel_packs_with_dspark(&dir.0);
    export_mock_kernel_pack(&dirs.inkling_ops_cuda, "inkling_ops_cuda");
    let bytes = build_synthetic_inkling2_package(&dir.0);
    let pkg = ExecutionPackage::parse(&bytes).unwrap().validate().unwrap();
    let mut opts = mock_options(&dir.0);
    let reject = |opts: &Inkling2ExecutorOptions, message: &str| {
        assert!(
            matches!(opts.validate(), Err(ExecutorError::Manifest(detail)) if detail.contains(message))
        );
    };
    opts.loop_cd_omega = 0.5;
    reject(&opts, "requires --inkling-loop-cd-logits");
    opts.loop_cd_logits = true;
    for omega in [f32::NAN, f32::INFINITY, -0.01, 2.01] {
        opts.loop_cd_omega = omega;
        reject(&opts, "finite");
    }
    opts.loop_cd_omega = 2.0;
    for id in [-1, VOCAB_SIZE as i32] {
        opts.loop_cd_control_token_ids = vec![id];
        reject(&opts, "outside the vocabulary");
    }
    opts.loop_cd_control_token_ids = vec![UNPADDED_VOCAB_SIZE as i32, VOCAB_SIZE as i32 - 1];
    assert!(opts.validate().is_ok());
    opts.max_step_tokens = 1;
    mock::clear_calls();
    assert!(matches!(
        Inkling2Executor::load(&ctx, &pkg, &dirs, opts.clone()),
        Err(ExecutorError::Manifest(message)) if message.contains("set max_step_tokens above 1")
    ));
    assert!(!mock::calls().contains(&Operation::MemoryAllocate));

    let path = dirs.inkling_attn_cuda.join("manifest.json");
    let mut manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    for spec in manifest["kernels"].as_array_mut().unwrap() {
        spec["constexprs"]
            .as_object_mut()
            .unwrap()
            .remove("SWA_RING_USES_SLOT_STRIDE");
    }
    std::fs::write(path, manifest.to_string()).unwrap();
    opts.max_step_tokens = 80;
    mock::clear_calls();
    assert!(matches!(
        Inkling2Executor::load(&ctx, &pkg, &dirs, opts),
        Err(ExecutorError::Manifest(message)) if message.contains("rebuild inkling_attn_cuda")
    ));
    assert!(!mock::calls().contains(&Operation::MemoryAllocate));
}

#[test]
fn loop_cd_scratch_footprint_matches_mock_resident_bytes() {
    let ctx = mock_context();
    let dir = TempDir::new("loop-cd-bytes");
    let dirs = write_mock_kernel_packs_with_dspark(&dir.0);
    export_mock_kernel_pack(&dirs.inkling_moe_cuda, "inkling_moe_cuda");
    export_mock_kernel_pack(&dirs.inkling_ops_cuda, "inkling_ops_cuda");
    let bytes = build_synthetic_inkling2_package(&dir.0);
    let pkg = ExecutionPackage::parse(&bytes).unwrap().validate().unwrap();
    let mut opts = mock_options(&dir.0);
    // Last-row prefill capacity differs from max_step_tokens at this size.
    opts.max_step_tokens = 512;
    opts.prefill_last_row_logits = true;
    let baseline = Inkling2Executor::load(&ctx, &pkg, &dirs, opts.clone()).unwrap();
    let off = Inkling2VramFootprint::estimate_for_options(
        &opts,
        baseline.kernels.sms(),
        true,
        baseline.max_verify_len,
    )
    .unwrap();
    assert!(baseline.scratch.loop_cd.is_none());
    assert_eq!(mock::resident_bytes(), off.total_bytes);
    drop(baseline);

    opts.loop_cd_logits = true;
    let mut exec = Inkling2Executor::load(&ctx, &pkg, &dirs, opts.clone()).unwrap();
    let on = Inkling2VramFootprint::estimate_for_options(
        &opts,
        exec.kernels.sms(),
        true,
        exec.max_verify_len,
    )
    .unwrap();
    let lc = exec.scratch.loop_cd.as_ref().unwrap();
    let f32_floats = lc.pass0_block2_f32.len()
        + lc.pass0_x_f32.len()
        + lc.pass2_block2_f32.len()
        + lc.pass2_x_f32.len()
        + lc.logits_ref_f32.len()
        + lc.part_stats_f32.len()
        + lc.coda_sconv_backup
            .iter()
            .map(|b| b.k_state.len() + b.v_state.len() + b.attn_state.len() + b.mlp_state.len())
            .sum::<usize>();
    let scratch_delta = f32_floats * size_of::<f32>()
        + lc.row_active_mask_dev.len()
        + lc.control_mask_bits_dev.len() * size_of::<u32>();
    assert_eq!(on.swa_kv_bytes, off.swa_kv_bytes);
    assert_eq!(on.global_kv_bytes, off.global_kv_bytes);
    assert_eq!(on.scratch_bytes - off.scratch_bytes, scratch_delta);
    assert_eq!(on.total_bytes - off.total_bytes, scratch_delta);
    assert_eq!(mock::resident_bytes(), on.total_bytes);
    assert_eq!(lc.logits_ref_f32.len(), exec.scratch.logits_f32.len());
    assert_eq!(
        lc.part_stats_f32.len(),
        max_logit_rows(&opts, exec.max_verify_len) * TOPK_SPLITS * 4
    );

    mock::clear_uploads();
    mock::enable_upload_contents();
    exec.set_loop_cd_control_token_ids(&[
        0,
        31,
        32,
        UNPADDED_VOCAB_SIZE as i32 - 1,
        UNPADDED_VOCAB_SIZE as i32,
        VOCAB_SIZE as i32 - 1,
    ])
    .unwrap();
    let mut mask = vec![0_u32; LOOP_CD_CONTROL_WORDS];
    mask[0] = 0x8000_0001;
    mask[1] = 1;
    mask[LOOP_CD_CONTROL_WORDS - 1] = 1 << ((UNPADDED_VOCAB_SIZE - 1) % 32);
    assert_eq!(
        mock::upload_contents(),
        [mask
            .into_iter()
            .flat_map(u32::to_ne_bytes)
            .collect::<Vec<_>>()]
    );
}

#[test]
fn loop_cd_graphs_reuse_the_disabled_trace_and_capture_coda_rollback() {
    use mock::CapturedNode::{Copy, Kernel};

    let ctx = mock_context();
    let dir = TempDir::new("loop-cd-graph");
    let dirs = write_mock_kernel_packs_with_dspark(&dir.0);
    export_mock_kernel_pack(&dirs.inkling_ops_cuda, "inkling_ops_cuda");
    let bytes = build_synthetic_inkling2_package(&dir.0);
    let pkg = ExecutionPackage::parse(&bytes).unwrap().validate().unwrap();
    let opts = Inkling2ExecutorOptions {
        cuda_graph: true,
        full_graph_buckets: true,
        greedy_argmax_fast: true,
        skinny_bf16_gemm: true,
        ..mock_options(&dir.0)
    };
    let trace_shape = || {
        mock::captured_nodes()
            .iter()
            .map(|node| match node {
                Kernel { record, .. } => (record.name.clone(), record.grid, record.block, 0, 0),
                Copy(copy) => (String::new(), [0; 3], [0; 3], copy.row_bytes, copy.rows),
            })
            .collect::<Vec<_>>()
    };
    let mut baseline = Inkling2Executor::load(&ctx, &pkg, &dirs, opts.clone()).unwrap();
    let req = baseline.admit().unwrap();
    baseline
        .step(&[Inkling2StepRequest {
            request: req,
            token_ids: vec![42],
        }])
        .unwrap();
    let disabled_trace = trace_shape();
    assert!(!disabled_trace.is_empty());
    drop(baseline);

    for adaptive in [false, true] {
        let mut exec = Inkling2Executor::load(
            &ctx,
            &pkg,
            &dirs,
            Inkling2ExecutorOptions {
                loop_cd_logits: true,
                loop_cd_omega: 0.5,
                loop_cd_adaptive: adaptive,
                loop_cd_preserve_control_tokens: adaptive,
                ..opts.clone()
            },
        )
        .unwrap();
        let req = exec.admit().unwrap();
        let decode = [Inkling2StepRequest {
            request: req,
            token_ids: vec![42],
        }];
        assert!(matches!(
            exec.step_with_loop_cd_mask(&decode, Some(&[]), false),
            Err(ExecutorError::InvalidBatch(message)) if message.contains("row mask")
        ));
        assert_eq!(exec.committed_position(req).unwrap(), -1);
        mock::clear_calls();
        exec.step_with_loop_cd_mask(&decode, Some(&[false]), false)
            .unwrap();
        assert_eq!(trace_shape(), disabled_trace);
        let calls = mock::calls();
        let fast_uploads = calls
            .iter()
            .filter(|&&call| call == Operation::CopyHostToDevice)
            .count();
        assert!(calls.contains(&Operation::GraphLaunch));
        assert!(exec.graphs.keys().any(|key| !key.loop_cd_active));

        mock::clear_calls();
        exec.step_prefill(&decode).unwrap();
        let calls = mock::calls();
        assert!(calls.contains(&Operation::GraphLaunch));
        assert!(!calls.contains(&Operation::StreamBeginCapture));
        assert_eq!(
            calls
                .iter()
                .filter(|&&call| call == Operation::CopyHostToDevice)
                .count(),
            fast_uploads
        );

        for verify in [false, true] {
            let mask: &[bool] = if verify { &[false, true] } else { &[true] };
            mock::clear_calls();
            mock::clear_uploads();
            mock::enable_upload_contents();
            if verify {
                exec.slots[req.slot_index()].committed_pos = exec.swa_ring_stride as i64 - 2;
                let block = [Inkling2StepRequest {
                    request: req,
                    token_ids: vec![42, 43],
                }];
                assert!(matches!(
                    exec.step_verify_with_loop_cd_mask(&block, Some(&[true]), true),
                    Err(ExecutorError::InvalidBatch(message)) if message.contains("row mask")
                ));
                exec.step_verify_with_loop_cd_mask(&block, Some(mask), true)
                    .unwrap();
            } else {
                exec.step_with_loop_cd_mask(&decode, Some(mask), false)
                    .unwrap();
            }
            let uploaded: Vec<u8> = mask.iter().map(|&active| u8::from(active)).collect();
            assert_eq!(mock::upload_contents().last(), Some(&uploaded));
            let calls = mock::calls();
            for operation in [
                Operation::StreamBeginCapture,
                Operation::StreamEndCapture,
                Operation::GraphLaunch,
            ] {
                assert!(calls.contains(&operation), "{operation:?}");
            }
            assert!(
                exec.graphs
                    .keys()
                    .any(|key| key.loop_cd_active && key.record_window == verify)
            );
            let trace = mock::captured_nodes();
            let launches = |name: &str| {
                trace
                    .iter()
                    .enumerate()
                    .filter_map(|(i, node)| match node {
                        Kernel { record, .. } if record.name == name => Some((i, record)),
                        _ => None,
                    })
                    .collect::<Vec<_>>()
            };
            let copies = |src, dst| {
                trace
                    .iter()
                    .enumerate()
                    .filter_map(|(i, node)| match node {
                        Copy(copy) if copy.source == src && copy.destination == dst => {
                            Some((i, copy))
                        }
                        _ => None,
                    })
                    .collect::<Vec<_>>()
            };
            let lc = exec.scratch.loop_cd.as_ref().unwrap();
            let mh = mask.len() * HIDDEN_SIZE;
            let block2 = exec.scratch.blocks_f32.address() + (2 * mh * size_of::<f32>()) as u64;
            let x = exec.scratch.x_f32.address();
            let qkv = launches("inkling_qkv_prep_cuda");
            assert_eq!(qkv.len(), NUM_VISITS + NUM_VISITS - CODA_START);
            for coda in 0..(NUM_VISITS - CODA_START) {
                let args = |i: usize| &qkv[i].1.arguments[6..14];
                assert_eq!(args(CODA_START + coda), args(NUM_VISITS + coda));
            }

            let single_copy = |src, dst, bytes| {
                let both = copies(src, dst);
                assert_eq!(both.len(), 1, "{src:#x} -> {dst:#x}");
                assert_eq!(both[0].1.bytes, bytes);
                both[0].0
            };
            for (state, pass0, pass2) in [
                (block2, &lc.pass0_block2_f32, &lc.pass2_block2_f32),
                (x, &lc.pass0_x_f32, &lc.pass2_x_f32),
            ] {
                let bytes = mh * size_of::<f32>();
                let snap0 = single_copy(state, pass0.address(), bytes);
                let snap2 = single_copy(state, pass2.address(), bytes);
                let load0 = single_copy(pass0.address(), state, bytes);
                let load2 = single_copy(pass2.address(), state, bytes);
                assert!(qkv[17].0 < snap0 && snap0 < qkv[18].0);
                assert!(
                    qkv[CODA_START - 1].0 < snap2 && snap2 < load0 && load0 < qkv[CODA_START].0
                );
                assert!(qkv[NUM_VISITS - 1].0 < load2 && load2 < qkv[NUM_VISITS].0);
            }

            let heads = launches(SKINNY_F32);
            assert_eq!(heads.len(), 2);
            assert_eq!(heads[0].1.arguments[2], lc.logits_ref_f32.address());
            assert_eq!(heads[1].1.arguments[2], exec.scratch.logits_f32.address());
            assert!(qkv[NUM_VISITS - 1].0 < heads[0].0);
            assert!(qkv.last().unwrap().0 < heads[1].0);
            let taps = exec.scratch.dspark_taps_bf16.as_ref().unwrap();
            let tap48 = single_copy(
                exec.scratch.final_normed_bf16.address(),
                taps.address() + (3 * HIDDEN_SIZE * size_of::<u16>()) as u64,
                mh * size_of::<u16>(),
            );
            assert!(qkv.last().unwrap().0 < tap48 && tap48 < heads[1].0);

            for (state, backup) in exec.pools.sconv[CODA_START..]
                .iter()
                .zip(&lc.coda_sconv_backup)
            {
                for (buffer, saved) in [
                    (&state.k_state, &backup.k_state),
                    (&state.v_state, &backup.v_state),
                    (&state.attn_state, &backup.attn_state),
                    (&state.mlp_state, &backup.mlp_state),
                ] {
                    let bytes = buffer.len() * size_of::<f32>();
                    let snap = single_copy(buffer.address(), saved.address(), bytes);
                    let restore = single_copy(saved.address(), buffer.address(), bytes);
                    assert!(qkv[CODA_START - 1].0 < snap && snap < qkv[CODA_START].0);
                    assert!(heads[0].0 < restore && restore < qkv[NUM_VISITS].0);
                    let records: Vec<_> = trace
                        .iter()
                        .filter_map(|node| {
                            let Kernel { record, .. } = node else {
                                return None;
                            };
                            let state_arg = match record.name.as_str() {
                                "static_sconv4_cuda" => 2,
                                "dynamic_sconv4_cuda" => 3,
                                _ => return None,
                            };
                            (record.arguments[state_arg] == buffer.address())
                                .then(|| *record.arguments.last().unwrap())
                        })
                        .collect();
                    assert_eq!(records, [0, u64::from(verify)]);
                }
            }

            let stats = launches(LOOP_CD_STATS);
            assert_eq!(stats.len(), usize::from(adaptive));
            let apply = launches(LOOP_CD_APPLY);
            assert_eq!(apply.len(), 1);
            let (apply_i, apply) = apply[0];
            assert_eq!(apply.grid, [TOPK_SPLITS as u32, mask.len() as u32, 1]);
            assert_eq!(apply.block, [256, 1, 1]);
            assert_eq!(apply.shared_memory_bytes, 0);
            assert_eq!(
                apply.arguments,
                [
                    exec.scratch.logits_f32.address(),
                    lc.logits_ref_f32.address(),
                    if adaptive {
                        lc.control_mask_bits_dev.address()
                    } else {
                        0
                    },
                    lc.row_active_mask_dev.address(),
                    if adaptive {
                        lc.part_stats_f32.address()
                    } else {
                        0
                    },
                    0.5_f32.to_bits() as u64,
                    u64::from(adaptive),
                    FINAL_LOGIT_SOFTCAP.to_bits() as u64,
                    TOPK_SPLITS as u64,
                    mask.len() as u64,
                    VOCAB_SIZE as u64,
                    UNPADDED_VOCAB_SIZE as u64,
                ]
            );
            assert!(heads[1].0 < apply_i);
            if adaptive {
                let (stats_i, stats) = stats[0];
                assert!(heads[1].0 < stats_i && stats_i < apply_i);
                assert_eq!(stats.grid, apply.grid);
                assert_eq!(
                    stats.arguments,
                    [
                        apply.arguments[0],
                        apply.arguments[3],
                        apply.arguments[4],
                        apply.arguments[8],
                        apply.arguments[9],
                        apply.arguments[10],
                        apply.arguments[11],
                        apply.arguments[7],
                    ]
                );
            }
            let split = launches(if verify {
                "lm_argmax_softcap_f32_split_cuda"
            } else {
                "lm_topk_softcap_f32_split_cuda"
            });
            assert_eq!(split.len(), 1);
            assert!(apply_i < split[0].0);
            assert_eq!(split[0].1.arguments[5], 0);

            if verify {
                exec.commit(&[(req, 0)]).unwrap();
            } else {
                // An all-active replay must upload a fresh mask and reuse the active graph.
                mock::clear_calls();
                mock::clear_uploads();
                exec.step_with_loop_cd_mask(&decode, None, false).unwrap();
                assert_eq!(mock::upload_contents().last(), Some(&vec![1]));
                assert!(!mock::calls().contains(&Operation::StreamBeginCapture));
                assert!(mock::calls().contains(&Operation::GraphLaunch));
            }
        }
    }
}
