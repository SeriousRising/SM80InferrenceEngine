//! Opt-in fast SM80 decode, MoE, and verification kernels for native Hy4 execution.
//! Loaded only when `--hy4-fast-decode` is enabled in `MathMode::Native` / `MathMode::Tiled`.

use super::super::manifest::{KernelManifest, KernelSpec, verify_cubins};
use super::attention::visible_tokens;
use super::device::{alloc, err};
use crate::cuda::{Blas, Context, DeviceBuffer, Function, KernelArg, LaunchConfig, Stream};
use std::{collections::HashMap, path::Path};

pub(super) const ABSORB_MAX_ROWS: usize = 16;
pub(super) const BATCH_ABSORB_MAX_ROWS: usize = 64;
const MAX_SPLITS: usize = 8;
const MAX_HEADS: usize = 64;
const LATENT: usize = 512;
const IHC_SCRATCH_WIDTH: usize = 72;

const MARLIN_ABI: &str = "A:*bf16 B:*u8 C:*bf16 C_tmp:*fp32 b_bias:*bf16 a_scales:*fp32 scales:*u8 global_scale:*fp32 zp:*u8 sorted_token_ids:*i32 expert_ids:*i32 num_tokens_past_padded:*i32 topk_weights:*fp32 top_k:i32 mul_topk_weights:i32 prob_m:i32 prob_n:i32 prob_k:i32 locks:*i32 has_bias:i32 use_atomic_add:i32 use_fp32_reduce:i32";

const FP8_IHC_ENTRIES: &[(&str, &str)] = &[
    (
        "hy4_fp8_gemv_fast",
        "x:*bf16 q:*u8 scale_inv:*fp32 y:*bf16 n:i32 k:i32",
    ),
    (
        "hy4_fp8_gemv_m1_fast",
        "x:*bf16 q:*u8 scale_inv:*fp32 y:*bf16 n:i32 k:i32",
    ),
    (
        "hy4_fp8_gemm_m8_fast",
        "x:*bf16 q:*u8 scale_inv:*fp32 y:*bf16 m:i32 n:i32 k:i32",
    ),
    (
        "hy4_fp8_gemm_m8_tc_fast",
        "x:*bf16 q:*u8 scale_inv:*fp32 y:*bf16 m:i32 n:i32 k:i32",
    ),
    (
        "hy4_fp8_gemm_m8_tc_sk4_fast",
        "x:*bf16 q:*u8 scale_inv:*fp32 y:*bf16 m:i32 n:i32 k:i32",
    ),
    (
        "hy4_add_bias_strided_bf16",
        "src:*bf16 bias:*bf16 dst:*bf16 rows:i32 width:i32 dst_stride:i32",
    ),
    (
        "hy4_ihc_pre_dots_fast",
        "streams:*bf16 fn:*fp32 scratch:*fp32",
    ),
    (
        "hy4_ihc_pre_fast",
        "streams:*bf16 base:*fp32 scale:*fp32 scratch:*fp32 post:*fp32 collapsed:*bf16",
    ),
    (
        "hy4_ihc_head_dots_fast",
        "streams:*bf16 fn:*fp32 scratch:*fp32",
    ),
    (
        "hy4_ihc_head_fast",
        "streams:*bf16 base:*fp32 scale:*fp32 scratch:*fp32 collapsed:*bf16",
    ),
    (
        "hy4_ihc_rmsnorm_fast",
        "x:*bf16 weight:*bf16 out:*bf16 width:i32",
    ),
    (
        "hy4_ihc_pre_rmsnorm_fast",
        "streams:*bf16 fn:*fp32 base:*fp32 scale:*fp32 norm_weight:*bf16 post:*fp32 out:*bf16 rows:i32",
    ),
    (
        "hy4_rmsnorm_ihc_post_fast",
        "block:*bf16 norm_weight:*bf16 post:*fp32 streams_in:*bf16 streams_out:*bf16 rows:i32",
    ),
];

const MLA_ENTRIES: &[(&str, &str)] = &[
    (
        "hy4_mla_absorb_q_fast",
        "query:*bf16 kv_b:*bf16 absorbed:*fp32",
    ),
    (
        "hy4_mla_absorb_q_tc_fast",
        "query:*bf16 kv_b:*bf16 absorbed:*fp32 m:i32",
    ),
    (
        "hy4_mla_absorbed_paged_split",
        "query:*bf16 absorbed:*fp32 old:*bf16 pages:*i32 chunk:*bf16 groups:*i32 partial_out:*fp32 partial_max:*fp32 partial_den:*fp32 past:i32 window:i32 budget:i32 page_stride_rows:i32",
    ),
    (
        "hy4_mla_absorbed_split_merge",
        "partial_out:*fp32 partial_max:*fp32 partial_den:*fp32 sinks:*fp32 context:*fp32 splits:i32",
    ),
    (
        "hy4_mla_absorbed_short_fast",
        "query:*bf16 absorbed:*fp32 old:*bf16 pages:*i32 chunk:*bf16 groups:*i32 sinks:*fp32 context:*fp32 past:i32 window:i32 budget:i32 page_stride_rows:i32",
    ),
    (
        "hy4_mla_absorbed_short_warp",
        "query:*bf16 absorbed:*fp32 old:*bf16 pages:*i32 chunk:*bf16 groups:*i32 sinks:*fp32 context:*fp32 past:i32 window:i32 budget:i32 page_stride_rows:i32",
    ),
    (
        "hy4_mla_project_v_gated_fast",
        "context:*fp32 kv_b:*bf16 gate:*bf16 output:*bf16",
    ),
    (
        "hy4_mla_project_v_gated_tc_fast",
        "context:*fp32 kv_b:*bf16 gate:*bf16 output:*bf16 m:i32",
    ),
    (
        "hy4_index_pool_fast",
        "keys:*bf16 w_value:*fp32 w_gate:*fp32 ape:*fp32 norm:*fp32 group_cos:*fp32 group_sin:*fp32 pooled:*bf16 eps:fp32",
    ),
    (
        "hy4_index_scores_paged_fast",
        "query:*bf16 head_weights:*bf16 pooled:*bf16 pages:*i32 newly_pooled:*bf16 scores:*fp32 past:i32 n_groups:i32 page_stride_groups:i32 query_offset:i32",
    ),
    (
        "hy4_index_select_fast",
        "scores:*fp32 selected:*i32 past:i32 n_groups:i32 budget:i32",
    ),
];

const MOE_ENTRIES: &[(&str, &str)] = &[
    ("hy4_marlin_m8_s3", MARLIN_ABI),
    ("hy4_marlin_m8_n64_dp", MARLIN_ABI),
    ("hy4_marlin_m8_n128_dp", MARLIN_ABI),
    ("hy4_marlin_m16_n128_s3", MARLIN_ABI),
    ("hy4_marlin_m16_n256_s3", MARLIN_ABI),
    ("hy4_marlin_m32_n256_s3", MARLIN_ABI),
    (
        "hy4_align_m_blocks",
        "ids:*i32 sorted:*i32 blocks:*i32 total:*i32 rows:i32 block_size:i32",
    ),
    (
        "hy4_w8a16_head_gemv_f32",
        "x:*bf16 q:*i8 scale:*fp32 logits:*fp32 m:i32 v:i32 k:i32",
    ),
    (
        "hy4_w8a16_head_gemv_m6_f32",
        "x:*bf16 q:*i8 scale:*fp32 logits:*fp32 m:i32 v:i32 k:i32",
    ),
    (
        "hy4_swiglu_fast",
        "gate:*bf16 up:*bf16 out:*bf16 count:i32 capped:i32",
    ),
    (
        "hy4_reduce_fast",
        "down:*bf16 weights:*fp32 out:*bf16 rows:i32",
    ),
    (
        "hy4_add_output_norm_fast",
        "a:*bf16 b:*bf16 gain:*bf16 out:*bf16 rows:i32",
    ),
];

const PREFILL_ENTRIES: &[(&str, &str)] = &[
    (
        "hy4_prefill_mla_absorbed_tc",
        "q_absorbed:*bf16 q_full:*bf16 old:*bf16 pages:*i32 chunk:*bf16 groups:*i32 sinks:*fp32 context:*bf16 rows:i32 past:i32 window:i32 budget:i32 page_stride_rows:i32",
    ),
    (
        "hy4_apply_gate_bf16",
        "x:*bf16 gate:*bf16 out:*bf16 count:i32",
    ),
    (
        "hy4_qhd_to_hqd_bf16",
        "src:*bf16 dst:*bf16 rows:i32 heads:i32 src_dim:i32 dst_dim:i32",
    ),
    (
        "hy4_hqd_to_qhd_gated_bf16",
        "src:*bf16 gate:*bf16 dst:*bf16 rows:i32 heads:i32 dim:i32",
    ),
    (
        "hy4_prefill_index_scores_tc",
        "query:*bf16 head_weights:*bf16 pooled:*bf16 pages:*i32 newly_pooled:*bf16 scores:*fp32 past:i32 n_groups:i32 page_stride_groups:i32 query_offset:i32",
    ),
    (
        "hy4_prefill_index_scores_tiled_tc",
        "query:*bf16 head_weights:*bf16 pooled:*bf16 pages:*i32 newly_pooled:*bf16 scores:*fp32 past:i32 n_groups:i32 page_stride_groups:i32 query_offset:i32 rows:i32",
    ),
];

const GEMV_ENTRIES: &[(&str, &str)] = &[
    (
        "hy4_bf16_gemv_fast",
        "x:*bf16 w:*bf16 y:*bf16 n:i32 k:i32",
    ),
    (
        "hy4_bf16_gemv_f32_fast",
        "x:*bf16 w:*bf16 y:*fp32 n:i32 k:i32",
    ),
    (
        "hy4_bf16_gemm_m8_f32_fast",
        "x:*bf16 w:*bf16 y:*fp32 m:i32 n:i32 k:i32",
    ),
    (
        "hy4_bf16_gemm_m8_tc_f32_fast",
        "x:*bf16 w:*bf16 y:*fp32 m:i32 n:i32 k:i32",
    ),
    (
        "hy4_bf16_gemv_bias_strided_fast",
        "x:*bf16 w:*bf16 bias:*bf16 y:*bf16 m:i32 n:i32 k:i32 y_stride:i32",
    ),
    (
        "hy4_moe_input_gemv_fast",
        "x:*bf16 w_pre:*bf16 w_sg:*bf16 w_su:*bf16 w_router:*bf16 pre:*bf16 sg:*bf16 su:*bf16 logits:*fp32 m:i32",
    ),
    (
        "hy4_moe_input_tc_fast",
        "x:*bf16 w_pre:*bf16 w_sg:*bf16 w_su:*bf16 w_router:*bf16 pre:*bf16 sg:*bf16 su:*bf16 logits:*fp32 m:i32",
    ),
    (
        "hy4_moe_output_add_gemv_fast",
        "routed:*bf16 shared:*bf16 w_post:*bf16 w_sdown:*bf16 joined:*bf16 m:i32",
    ),
    (
        "hy4_moe_output_add_tc_fast",
        "routed:*bf16 shared:*bf16 w_post:*bf16 w_sdown:*bf16 joined:*bf16 m:i32",
    ),
    (
        "hy4_fp8_gemv_v2_fast",
        "x:*bf16 q:*u8 scale_inv:*fp32 y:*bf16 n:i32 k:i32",
    ),
    (
        "hy4_ihc_post_fast",
        "post:*fp32 block:*bf16 streams_in:*bf16 streams_out:*bf16 rows:i32",
    ),
    (
        "hy4_argmax_f32_stage1",
        "logits:*fp32 partial_val:*fp32 partial_idx:*i32 partial_finite:*i32 rows:i32 vocab:i32 tiles:i32",
    ),
    (
        "hy4_argmax_f32_stage2",
        "partial_val:*fp32 partial_idx:*i32 partial_finite:*i32 out_ids:*i32 out_finite:*i32 rows:i32 tiles:i32",
    ),
];

const NVFP4_GEMV_ENTRIES: &[(&str, &str)] = &[
    (
        "hy4_nvfp4_moe_gemv_fast",
        "a:*bf16 w:*u8 scales:*u8 global_scale:*fp32 ids:*i32 out:*bf16 pairs:i32 top_k:i32",
    ),
    (
        "hy4_nvfp4_moe_gate_up_swiglu_fast",
        "a:*bf16 w_gate:*u8 s_gate:*u8 g_gate:*fp32 w_up:*u8 s_up:*u8 g_up:*fp32 ids:*i32 out:*bf16 pairs:i32",
    ),
    (
        "hy4_nvfp4_group_experts_fast",
        "ids:*i32 unique_experts:*i32 group_offsets:*i32 group_pairs:*i32 num_unique:*i32 pairs:i32",
    ),
    (
        "hy4_nvfp4_moe_grouped_gate_up_swiglu_fast",
        "a:*bf16 w_gate:*u8 s_gate:*u8 g_gate:*fp32 w_up:*u8 s_up:*u8 g_up:*fp32 unique_experts:*i32 group_offsets:*i32 group_pairs:*i32 num_unique:*i32 out:*bf16",
    ),
    (
        "hy4_nvfp4_moe_grouped_gemv_fast",
        "a:*bf16 w:*u8 scales:*u8 global_scale:*fp32 unique_experts:*i32 group_offsets:*i32 group_pairs:*i32 num_unique:*i32 out:*bf16",
    ),
];

struct LoadedKernel<'c> {
    function: Function<'c>,
    args: usize,
    threads: u32,
    shared_bytes: u32,
}

fn check_entry(spec: &KernelSpec, name: &str, args: &str) -> Result<(), String> {
    let expected = args
        .split_ascii_whitespace()
        .map(|field| field.split_once(':').unwrap());
    let actual = spec
        .arguments
        .iter()
        .map(|a| (a.name.as_str(), a.argument_type.as_str()));
    if spec.entry_symbol != name
        || spec.num_warps == 0
        || spec.num_warps > 8
        || !spec.variants.is_empty()
        || !actual.eq(expected)
    {
        return Err(format!("incompatible Hy4 fast-decode kernel ABI for {name}"));
    }
    Ok(())
}

fn load_pack<'c>(
    ctx: &'c Context,
    root: &Path,
    pack: &str,
    entries: &[(&'static str, &str)],
    out: &mut HashMap<&'static str, LoadedKernel<'c>>,
) -> Result<(), String> {
    let dir = root.join(pack);
    let manifest = KernelManifest::read_native(&dir, pack).map_err(err)?;
    let required: Vec<&KernelSpec> = entries
        .iter()
        .map(|&(name, abi)| {
            let spec = manifest
                .kernels
                .iter()
                .find(|k| k.name == name)
                .ok_or_else(|| format!("missing fast-decode kernel {name} in {}", dir.display()))?;
            check_entry(spec, name, abi)?;
            Ok(spec)
        })
        .collect::<Result<_, String>>()?;
    let images = verify_cubins(&dir, required.iter().copied()).map_err(err)?;
    let mut modules = HashMap::new();
    for (&(name, _), spec) in entries.iter().zip(required) {
        let module = match modules.entry(spec.cubin.as_str()) {
            std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
            std::collections::hash_map::Entry::Vacant(e) => {
                e.insert(ctx.load_module(&images[&spec.cubin].0).map_err(err)?)
            }
        };
        let func = module.get_function(name).map_err(err)?;
        if spec.shared_memory_bytes > 0 {
            func.set_max_dynamic_shared_memory(spec.shared_memory_bytes)
                .map_err(err)?;
        }
        out.insert(
            name,
            LoadedKernel {
                function: func,
                args: spec.arguments.len(),
                threads: spec.num_warps * 32,
                shared_bytes: spec.shared_memory_bytes,
            },
        );
    }
    Ok(())
}

pub(crate) fn validate_packs(root: &Path) -> Result<(), String> {
    for (pack, entries, optional) in [
        ("fast_fp8_ihc", FP8_IHC_ENTRIES, false),
        ("fast_mla", MLA_ENTRIES, false),
        ("fast_moe", MOE_ENTRIES, true),
        ("fast_prefill", PREFILL_ENTRIES, true),
        ("fast_gemv", GEMV_ENTRIES, true),
        ("fast_nvfp4_gemv", NVFP4_GEMV_ENTRIES, true),
    ] {
        let dir = root.join(pack);
        if optional && !dir.join("manifest.json").is_file() {
            continue;
        }
        let manifest = KernelManifest::read_native(&dir, pack).map_err(err)?;
        let specs: Vec<&KernelSpec> = entries
            .iter()
            .map(|&(name, abi)| {
                let spec = manifest
                    .kernels
                    .iter()
                    .find(|k| k.name == name)
                    .ok_or_else(|| format!("missing fast-decode kernel {name} in {}", dir.display()))?;
                check_entry(spec, name, abi)?;
                Ok(spec)
            })
            .collect::<Result<_, String>>()?;
        verify_cubins(&dir, specs).map_err(err)?;
    }
    Ok(())
}

pub(super) struct FastDecode<'c> {
    functions: HashMap<&'static str, LoadedKernel<'c>>,
    has_fast_moe: bool,
    has_fast_prefill: bool,
    has_fast_gemv: bool,
    has_fast_nvfp4_gemv: bool,
    sms: u32,
    ihc_scratch: DeviceBuffer<'c, f32>,
    ihc_max_rows: usize,
    absorbed: DeviceBuffer<'c, f32>,
    partial_out: DeviceBuffer<'c, f32>,
    partial_max: DeviceBuffer<'c, f32>,
    partial_den: DeviceBuffer<'c, f32>,
    context: DeviceBuffer<'c, f32>,
}

impl<'c> FastDecode<'c> {
    pub(super) fn workspace_bytes(max_rows: usize) -> usize {
        let ihc = max_rows * IHC_SCRATCH_WIDTH * size_of::<f32>();
        let absorbed = BATCH_ABSORB_MAX_ROWS * MAX_HEADS * LATENT * size_of::<f32>();
        let partial_out = ABSORB_MAX_ROWS * MAX_HEADS * MAX_SPLITS * LATENT * size_of::<f32>();
        let partial_meta = 2 * ABSORB_MAX_ROWS * MAX_HEADS * MAX_SPLITS * size_of::<f32>();
        let context = BATCH_ABSORB_MAX_ROWS * MAX_HEADS * LATENT * size_of::<f32>();
        ihc + absorbed + partial_out + partial_meta + context
    }

    pub(super) fn load(ctx: &'c Context, root: &Path, max_rows: usize) -> Result<Self, String> {
        let mut functions = HashMap::new();
        load_pack(ctx, root, "fast_fp8_ihc", FP8_IHC_ENTRIES, &mut functions)?;
        load_pack(ctx, root, "fast_mla", MLA_ENTRIES, &mut functions)?;
        let has_fast_moe = root.join("fast_moe").join("manifest.json").is_file();
        if has_fast_moe {
            load_pack(ctx, root, "fast_moe", MOE_ENTRIES, &mut functions)?;
        }
        let has_fast_prefill = root.join("fast_prefill").join("manifest.json").is_file();
        if has_fast_prefill {
            load_pack(ctx, root, "fast_prefill", PREFILL_ENTRIES, &mut functions)?;
        }
        let has_fast_gemv = root.join("fast_gemv").join("manifest.json").is_file();
        if has_fast_gemv {
            load_pack(ctx, root, "fast_gemv", GEMV_ENTRIES, &mut functions)?;
        }
        let has_fast_nvfp4_gemv = root.join("fast_nvfp4_gemv").join("manifest.json").is_file();
        if has_fast_nvfp4_gemv {
            load_pack(ctx, root, "fast_nvfp4_gemv", NVFP4_GEMV_ENTRIES, &mut functions)?;
        }
        let sms = u32::try_from(ctx.multi_processor_count().map_err(err)?).map_err(err)?;
        Ok(Self {
            functions,
            has_fast_moe,
            has_fast_prefill,
            has_fast_gemv,
            has_fast_nvfp4_gemv,
            sms,
            ihc_scratch: alloc(ctx, max_rows, IHC_SCRATCH_WIDTH)?,
            ihc_max_rows: max_rows,
            absorbed: alloc(ctx, BATCH_ABSORB_MAX_ROWS * MAX_HEADS, LATENT)?,
            partial_out: alloc(ctx, ABSORB_MAX_ROWS * MAX_HEADS * MAX_SPLITS, LATENT)?,
            partial_max: alloc(ctx, ABSORB_MAX_ROWS * MAX_HEADS, MAX_SPLITS)?,
            partial_den: alloc(ctx, ABSORB_MAX_ROWS * MAX_HEADS, MAX_SPLITS)?,
            context: alloc(ctx, BATCH_ABSORB_MAX_ROWS * MAX_HEADS, LATENT)?,
        })
    }

    pub(super) fn has_fast_moe(&self) -> bool {
        self.has_fast_moe
    }

    pub(super) fn has_fast_prefill(&self) -> bool {
        self.has_fast_prefill
    }

    pub(super) fn has_fast_gemv(&self) -> bool {
        self.has_fast_gemv
    }

    pub(super) fn has_fast_nvfp4_gemv(&self) -> bool {
        self.has_fast_nvfp4_gemv
    }

    fn launch(
        &self,
        stream: &Stream<'c>,
        name: &str,
        grid: [u32; 3],
        args: &[KernelArg<'c, '_>],
    ) -> Result<(), String> {
        let k = self
            .functions
            .get(name)
            .ok_or_else(|| format!("missing fast-decode kernel {name}"))?;
        if args.len() != k.args {
            return Err(format!("{name} expects {} arguments, got {}", k.args, args.len()));
        }
        stream
            .launch(
                &k.function,
                LaunchConfig::new(grid, [k.threads, 1, 1], k.shared_bytes),
                args,
            )
            .map_err(|e| format!("{name}: {e}"))
    }

    pub(super) fn marlin_moe(
        &self,
        stream: &Stream<'c>,
        args: &[KernelArg<'c, '_>],
        pairs: usize,
        block_size: usize,
    ) -> Result<(), String> {
        if block_size == 32 {
            return self.launch(stream, "hy4_marlin_m32_n256_s3", [self.sms * 2, 1, 1], args);
        }
        if block_size == 16 {
            return self.launch(stream, "hy4_marlin_m16_n256_s3", [self.sms * 2, 1, 1], args);
        }
        if pairs <= 128 {
            // Zero-lock DP m8 N=64 tile (64 threads, 10 KiB smem, 6 CTAs/SM).
            // N=1536 -> 24 N-tiles per expert block.
            let max_tiles = u32::try_from(pairs.saturating_mul(24)).unwrap_or(u32::MAX);
            let grid = (self.sms.saturating_mul(6)).min(max_tiles).max(1);
            self.launch(stream, "hy4_marlin_m8_n64_dp", [grid, 1, 1], args)
        } else {
            // 3-stage L1-preserving Stream-K m8 N=128 tile (matches ws.locks/tmp = 2 * sms).
            self.launch(stream, "hy4_marlin_m8_s3", [self.sms * 2, 1, 1], args)
        }
    }

    pub(super) fn align_m_blocks(
        &self,
        stream: &Stream<'c>,
        ids: &DeviceBuffer<'c, i32>,
        sorted: &DeviceBuffer<'c, i32>,
        blocks: &DeviceBuffer<'c, i32>,
        total: &DeviceBuffer<'c, i32>,
        rows: usize,
        block_size: usize,
    ) -> Result<(), String> {
        self.launch(
            stream,
            "hy4_align_m_blocks",
            [1, 1, 1],
            &[
                ids.as_arg(),
                sorted.as_arg(),
                blocks.as_arg(),
                total.as_arg(),
                (rows as i32).into(),
                (block_size as i32).into(),
            ],
        )
    }

    pub(super) fn swiglu_fast(
        &self,
        stream: &Stream<'c>,
        gate: &DeviceBuffer<'c, u16>,
        up: &DeviceBuffer<'c, u16>,
        out: &DeviceBuffer<'c, u16>,
        count: usize,
        capped: bool,
    ) -> Result<(), String> {
        self.launch(
            stream,
            "hy4_swiglu_fast",
            [count.div_ceil(2048) as u32, 1, 1],
            &[
                gate.as_arg(),
                up.as_arg(),
                out.as_arg(),
                (count as i32).into(),
                i32::from(capped).into(),
            ],
        )
    }

    pub(super) fn reduce_fast(
        &self,
        stream: &Stream<'c>,
        down: &DeviceBuffer<'c, u16>,
        weights: &DeviceBuffer<'c, f32>,
        out: &DeviceBuffer<'c, u16>,
        rows: usize,
    ) -> Result<(), String> {
        self.launch(
            stream,
            "hy4_reduce_fast",
            [6, rows as u32, 1],
            &[
                down.as_arg(),
                weights.as_arg(),
                out.as_arg(),
                (rows as i32).into(),
            ],
        )
    }

    pub(super) fn add_output_norm_fast(
        &self,
        stream: &Stream<'c>,
        a: KernelArg<'c, '_>,
        b: KernelArg<'c, '_>,
        gain: &DeviceBuffer<'c, u16>,
        out: KernelArg<'c, '_>,
        rows: usize,
    ) -> Result<(), String> {
        self.launch(
            stream,
            "hy4_add_output_norm_fast",
            [rows as u32, 1, 1],
            &[a, b, gain.as_arg(), out, (rows as i32).into()],
        )
    }

    pub(super) fn try_fp8_linear(
        &self,
        stream: &Stream<'c>,
        x: &DeviceBuffer<'c, u16>,
        codes: &DeviceBuffer<'c, u8>,
        scales: &DeviceBuffer<'c, f32>,
        out: &DeviceBuffer<'c, u16>,
        rows: usize,
        n: usize,
        k: usize,
    ) -> Option<Result<(), String>> {
        if rows == 0 || rows > 32 || n % 128 != 0 || k % 128 != 0 {
            return None;
        }
        if rows == 1 {
            Some(self.launch(
                stream,
                "hy4_fp8_gemv_m1_fast",
                [n.div_ceil(4) as u32, 1, 1],
                &[
                    x.as_arg(),
                    codes.as_arg(),
                    scales.as_arg(),
                    out.as_arg(),
                    (n as i32).into(),
                    (k as i32).into(),
                ],
            ))
        } else if n < 8192 && k >= 2048 {
            Some(self.launch(
                stream,
                "hy4_fp8_gemm_m8_tc_sk4_fast",
                [n.div_ceil(16) as u32, rows.div_ceil(8) as u32, 1],
                &[
                    x.as_arg(),
                    codes.as_arg(),
                    scales.as_arg(),
                    out.as_arg(),
                    (rows as i32).into(),
                    (n as i32).into(),
                    (k as i32).into(),
                ],
            ))
        } else {
            Some(self.launch(
                stream,
                "hy4_fp8_gemm_m8_tc_fast",
                [n.div_ceil(64) as u32, rows.div_ceil(8) as u32, 1],
                &[
                    x.as_arg(),
                    codes.as_arg(),
                    scales.as_arg(),
                    out.as_arg(),
                    (rows as i32).into(),
                    (n as i32).into(),
                    (k as i32).into(),
                ],
            ))
        }
    }

    pub(super) fn add_bias_strided_bf16(
        &self,
        stream: &Stream<'c>,
        src: &DeviceBuffer<'c, u16>,
        bias: &DeviceBuffer<'c, u16>,
        dst: KernelArg<'c, '_>,
        rows: usize,
        width: usize,
        dst_stride: usize,
    ) -> Result<(), String> {
        self.launch(
            stream,
            "hy4_add_bias_strided_bf16",
            [width.div_ceil(1024) as u32, rows as u32, 1],
            &[
                src.as_arg(),
                bias.as_arg(),
                dst,
                (rows as i32).into(),
                (width as i32).into(),
                (dst_stride as i32).into(),
            ],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_ihc_pre(
        &self,
        stream: &Stream<'c>,
        streams: &DeviceBuffer<'c, u16>,
        weight: &DeviceBuffer<'c, f32>,
        base: &DeviceBuffer<'c, f32>,
        scale: &DeviceBuffer<'c, f32>,
        post: &DeviceBuffer<'c, f32>,
        hidden: &DeviceBuffer<'c, u16>,
        rows: usize,
    ) -> Option<Result<(), String>> {
        if rows == 0 || rows > self.ihc_max_rows {
            return None;
        }
        let step1 = self.launch(
            stream,
            "hy4_ihc_pre_dots_fast",
            [rows as u32, 64, 1],
            &[streams.as_arg(), weight.as_arg(), self.ihc_scratch.as_arg()],
        );
        if let Err(e) = step1 {
            return Some(Err(e));
        }
        Some(self.launch(
            stream,
            "hy4_ihc_pre_fast",
            [rows as u32, 12, 1],
            &[
                streams.as_arg(),
                base.as_arg(),
                scale.as_arg(),
                self.ihc_scratch.as_arg(),
                post.as_arg(),
                hidden.as_arg(),
            ],
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_ihc_head(
        &self,
        stream: &Stream<'c>,
        streams: &DeviceBuffer<'c, u16>,
        weight: &DeviceBuffer<'c, f32>,
        base: &DeviceBuffer<'c, f32>,
        scale: &DeviceBuffer<'c, f32>,
        hidden: &DeviceBuffer<'c, u16>,
        rows: usize,
    ) -> Option<Result<(), String>> {
        if rows == 0 || rows > self.ihc_max_rows {
            return None;
        }
        let step1 = self.launch(
            stream,
            "hy4_ihc_head_dots_fast",
            [rows as u32, 32, 1],
            &[streams.as_arg(), weight.as_arg(), self.ihc_scratch.as_arg()],
        );
        if let Err(e) = step1 {
            return Some(Err(e));
        }
        Some(self.launch(
            stream,
            "hy4_ihc_head_fast",
            [rows as u32, 12, 1],
            &[
                streams.as_arg(),
                base.as_arg(),
                scale.as_arg(),
                self.ihc_scratch.as_arg(),
                hidden.as_arg(),
            ],
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_ihc_pre_rmsnorm(
        &self,
        stream: &Stream<'c>,
        streams: &DeviceBuffer<'c, u16>,
        weight: &DeviceBuffer<'c, f32>,
        base: &DeviceBuffer<'c, f32>,
        scale: &DeviceBuffer<'c, f32>,
        norm_weight: &DeviceBuffer<'c, u16>,
        post: &DeviceBuffer<'c, f32>,
        out: &DeviceBuffer<'c, u16>,
        rows: usize,
    ) -> Option<Result<(), String>> {
        // 1 CTA/row saturates the 74 SMs for large prefill/batch chunks; for small
        // rows (< 32), the 64-CTA-per-row split dots path achieves full SM occupancy.
        if rows < 32 {
            return None;
        }
        Some(self.launch(
            stream,
            "hy4_ihc_pre_rmsnorm_fast",
            [rows as u32, 1, 1],
            &[
                streams.as_arg(),
                weight.as_arg(),
                base.as_arg(),
                scale.as_arg(),
                norm_weight.as_arg(),
                post.as_arg(),
                out.as_arg(),
                (rows as i32).into(),
            ],
        ))
    }

    pub(super) fn try_rmsnorm_ihc_post(
        &self,
        stream: &Stream<'c>,
        block: &DeviceBuffer<'c, u16>,
        norm_weight: &DeviceBuffer<'c, u16>,
        post: &DeviceBuffer<'c, f32>,
        streams: &DeviceBuffer<'c, u16>,
        rows: usize,
    ) -> Option<Result<(), String>> {
        if rows == 0 {
            return None;
        }
        Some(self.launch(
            stream,
            "hy4_rmsnorm_ihc_post_fast",
            [rows as u32, 1, 1],
            &[
                block.as_arg(),
                norm_weight.as_arg(),
                post.as_arg(),
                streams.as_arg(),
                streams.as_arg(),
                (rows as i32).into(),
            ],
        ))
    }

    pub(super) fn try_rmsnorm(
        &self,
        stream: &Stream<'c>,
        x: &DeviceBuffer<'c, u16>,
        weight: &DeviceBuffer<'c, u16>,
        out: &DeviceBuffer<'c, u16>,
        rows: usize,
        width: usize,
    ) -> Option<Result<(), String>> {
        if rows == 0 || width == 0 || width % 128 != 0 {
            return None;
        }
        Some(self.launch(
            stream,
            "hy4_ihc_rmsnorm_fast",
            [rows as u32, 1, 1],
            &[x.as_arg(), weight.as_arg(), out.as_arg(), (width as i32).into()],
        ))
    }

    pub(super) fn absorb_q(
        &self,
        stream: &Stream<'c>,
        query: &DeviceBuffer<'c, u16>,
        kv_b: &DeviceBuffer<'c, u16>,
        rows: usize,
        heads: usize,
    ) -> Result<(), String> {
        if rows == 0 || rows > BATCH_ABSORB_MAX_ROWS || heads > MAX_HEADS {
            return Err("absorb_q shape exceeds fast-decode workspace".into());
        }
        if rows == 1 {
            self.launch(
                stream,
                "hy4_mla_absorb_q_fast",
                [1, heads as u32, 16],
                &[query.as_arg(), kv_b.as_arg(), self.absorbed.as_arg()],
            )
        } else {
            self.launch(
                stream,
                "hy4_mla_absorb_q_tc_fast",
                [rows.div_ceil(16) as u32, heads as u32, 8],
                &[
                    query.as_arg(),
                    kv_b.as_arg(),
                    self.absorbed.as_arg(),
                    (rows as i32).into(),
                ],
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn absorbed_mla_core_at(
        &self,
        stream: &Stream<'c>,
        query: &DeviceBuffer<'c, u16>,
        row_offset: usize,
        old: KernelArg<'c, '_>,
        pages: KernelArg<'c, '_>,
        chunk: KernelArg<'c, '_>,
        groups: KernelArg<'c, '_>,
        sinks: &DeviceBuffer<'c, f32>,
        rows: usize,
        heads: usize,
        past: usize,
        window: usize,
        budget: usize,
        page_stride_rows: i32,
    ) -> Result<(), String> {
        if rows == 0
            || rows > ABSORB_MAX_ROWS
            || row_offset + rows > BATCH_ABSORB_MAX_ROWS
            || heads > MAX_HEADS
        {
            return Err("absorbed MLA core shape exceeds fast-decode workspace".into());
        }
        let indexed = window == 0;
        let vis = visible_tokens(indexed, past + rows - 1);
        let splits: usize = if rows * heads <= 64 {
            if vis >= 1024 {
                8
            } else if vis >= 256 {
                4
            } else if vis >= 64 {
                2
            } else {
                1
            }
        } else if rows * heads <= 128 && vis >= 512 {
            2
        } else {
            1
        };
        let splits = splits.min(MAX_SPLITS).max(1);
        let elem_offset = row_offset * heads * LATENT;
        let absorbed_arg = self.absorbed.as_arg_at(elem_offset).map_err(err)?;
        let context_arg = self.context.as_arg_at(elem_offset).map_err(err)?;

        if vis <= 256 {
            self.launch(
                stream,
                "hy4_mla_absorbed_short_fast",
                [rows as u32, heads as u32, 1],
                &[
                    query.as_arg(),
                    absorbed_arg,
                    old,
                    pages,
                    chunk,
                    groups,
                    sinks.as_arg(),
                    context_arg,
                    (past as i32).into(),
                    (window as i32).into(),
                    (budget as i32).into(),
                    page_stride_rows.into(),
                ],
            )
        } else {
            self.launch(
                stream,
                "hy4_mla_absorbed_paged_split",
                [rows as u32, heads as u32, splits as u32],
                &[
                    query.as_arg(),
                    absorbed_arg,
                    old,
                    pages,
                    chunk,
                    groups,
                    self.partial_out.as_arg(),
                    self.partial_max.as_arg(),
                    self.partial_den.as_arg(),
                    (past as i32).into(),
                    (window as i32).into(),
                    (budget as i32).into(),
                    page_stride_rows.into(),
                ],
            )?;
            self.launch(
                stream,
                "hy4_mla_absorbed_split_merge",
                [rows as u32, heads as u32, 1],
                &[
                    self.partial_out.as_arg(),
                    self.partial_max.as_arg(),
                    self.partial_den.as_arg(),
                    sinks.as_arg(),
                    context_arg,
                    (splits as i32).into(),
                ],
            )
        }
    }

    pub(super) fn project_v_gated(
        &self,
        stream: &Stream<'c>,
        kv_b: &DeviceBuffer<'c, u16>,
        gate: &DeviceBuffer<'c, u16>,
        output: &DeviceBuffer<'c, u16>,
        rows: usize,
        heads: usize,
    ) -> Result<(), String> {
        if rows == 0 || rows > BATCH_ABSORB_MAX_ROWS || heads > MAX_HEADS {
            return Err("project_v_gated shape exceeds fast-decode workspace".into());
        }
        if rows == 1 {
            self.launch(
                stream,
                "hy4_mla_project_v_gated_fast",
                [1, heads as u32, 16],
                &[
                    self.context.as_arg(),
                    kv_b.as_arg(),
                    gate.as_arg(),
                    output.as_arg(),
                ],
            )
        } else {
            self.launch(
                stream,
                "hy4_mla_project_v_gated_tc_fast",
                [rows.div_ceil(16) as u32, heads as u32, 4],
                &[
                    self.context.as_arg(),
                    kv_b.as_arg(),
                    gate.as_arg(),
                    output.as_arg(),
                    (rows as i32).into(),
                ],
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn index_pool_fast(
        &self,
        stream: &Stream<'c>,
        keys: KernelArg<'c, '_>,
        w_value: KernelArg<'c, '_>,
        w_gate: KernelArg<'c, '_>,
        ape: KernelArg<'c, '_>,
        norm: KernelArg<'c, '_>,
        group_cos: KernelArg<'c, '_>,
        group_sin: KernelArg<'c, '_>,
        pooled: KernelArg<'c, '_>,
        complete_groups: usize,
        eps: f32,
    ) -> Result<(), String> {
        self.launch(
            stream,
            "hy4_index_pool_fast",
            [complete_groups as u32, 1, 1],
            &[
                keys,
                w_value,
                w_gate,
                ape,
                norm,
                group_cos,
                group_sin,
                pooled,
                eps.into(),
            ],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn absorbed_mla(
        &self,
        stream: &Stream<'c>,
        query: &DeviceBuffer<'c, u16>,
        kv_b: &DeviceBuffer<'c, u16>,
        old: KernelArg<'c, '_>,
        pages: KernelArg<'c, '_>,
        chunk: KernelArg<'c, '_>,
        groups: KernelArg<'c, '_>,
        sinks: &DeviceBuffer<'c, f32>,
        gate: &DeviceBuffer<'c, u16>,
        output: &DeviceBuffer<'c, u16>,
        rows: usize,
        heads: usize,
        past: usize,
        window: usize,
        budget: usize,
        page_stride_rows: i32,
    ) -> Result<(), String> {
        self.absorb_q(stream, query, kv_b, rows, heads)?;
        self.absorbed_mla_core_at(
            stream,
            query,
            0,
            old,
            pages,
            chunk,
            groups,
            sinks,
            rows,
            heads,
            past,
            window,
            budget,
            page_stride_rows,
        )?;
        self.project_v_gated(stream, kv_b, gate, output, rows, heads)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn index_scores_paged(
        &self,
        stream: &Stream<'c>,
        query: KernelArg<'c, '_>,
        head_weights: KernelArg<'c, '_>,
        pooled: KernelArg<'c, '_>,
        page_ids: KernelArg<'c, '_>,
        fresh: KernelArg<'c, '_>,
        destination: KernelArg<'c, '_>,
        past: usize,
        total_groups: usize,
        stride: i32,
        start: usize,
        count: usize,
    ) -> Result<(), String> {
        self.launch(
            stream,
            "hy4_index_scores_paged_fast",
            [total_groups.div_ceil(16) as u32, count as u32, 1],
            &[
                query,
                head_weights,
                pooled,
                page_ids,
                fresh,
                destination,
                (past as i32).into(),
                (total_groups as i32).into(),
                stride.into(),
                (start as i32).into(),
            ],
        )
    }

    pub(super) fn index_select(
        &self,
        stream: &Stream<'c>,
        scores: KernelArg<'c, '_>,
        selected: KernelArg<'c, '_>,
        past: usize,
        total_groups: usize,
        budget: usize,
        rows: usize,
    ) -> Result<(), String> {
        self.launch(
            stream,
            "hy4_index_select_fast",
            [rows as u32, 1, 1],
            &[
                scores,
                selected,
                (past as i32).into(),
                (total_groups as i32).into(),
                (budget as i32).into(),
            ],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn prefill_index_scores_tc(
        &self,
        stream: &Stream<'c>,
        query: KernelArg<'c, '_>,
        head_weights: KernelArg<'c, '_>,
        pooled: KernelArg<'c, '_>,
        page_ids: KernelArg<'c, '_>,
        fresh: KernelArg<'c, '_>,
        destination: KernelArg<'c, '_>,
        past: usize,
        total_groups: usize,
        stride: i32,
        start: usize,
        rows: usize,
    ) -> Result<(), String> {
        self.launch(
            stream,
            "hy4_prefill_index_scores_tiled_tc",
            [total_groups.div_ceil(64) as u32, rows.div_ceil(8) as u32, 1],
            &[
                query,
                head_weights,
                pooled,
                page_ids,
                fresh,
                destination,
                (past as i32).into(),
                (total_groups as i32).into(),
                stride.into(),
                (start as i32).into(),
                (rows as i32).into(),
            ],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn prefill_mla_tc(
        &self,
        stream: &Stream<'c>,
        blas: &Blas<'c>,
        blas_ws: &DeviceBuffer<'c, u8>,
        scratch_bf16: &DeviceBuffer<'c, u16>,
        q: &DeviceBuffer<'c, u16>,
        kv_b: &DeviceBuffer<'c, u16>,
        old: KernelArg<'c, '_>,
        pages: KernelArg<'c, '_>,
        chunk: KernelArg<'c, '_>,
        groups: KernelArg<'c, '_>,
        sinks: &DeviceBuffer<'c, f32>,
        gate: &DeviceBuffer<'c, u16>,
        output: &DeviceBuffer<'c, u16>,
        rows: usize,
        heads: usize,
        past: usize,
        window: usize,
        budget: usize,
        page_stride_rows: i32,
    ) -> Result<(), String> {
        let half = heads * rows * LATENT;
        if 2 * half > scratch_bf16.len() {
            return Err("prefill_mla_tc scratch overflow".into());
        }
        let q_abs = scratch_bf16.view(0, half).map_err(err)?;
        let q_nope = scratch_bf16.view(half, heads * rows * 192).map_err(err)?;
        let context = scratch_bf16.view(half, half).map_err(err)?;
        let o_hqd = scratch_bf16.view(0, heads * rows * 256).map_err(err)?;
        // Stage 1: [Q, H, 256] -> [H, Q, 192]
        self.launch(
            stream,
            "hy4_qhd_to_hqd_bf16",
            [rows.div_ceil(4) as u32, heads as u32, 1],
            &[
                q.as_arg(),
                q_nope.as_arg(),
                (rows as i32).into(),
                (heads as i32).into(),
                256i32.into(),
                192i32.into(),
            ],
        )?;
        // Stage 2: Q_abs [H, Q, 512] = Q_nope [H, Q, 192] @ W_UK [H, 192, 512]
        blas.gemm_bf16_nn_strided_batched(
            stream,
            blas_ws,
            &q_nope,
            kv_b,
            &q_abs,
            0,
            0,
            0,
            rows as u32,
            LATENT as u32,
            192,
            heads as u32,
            (448 * LATENT) as i64,
            (rows * 192) as i64,
            (rows * LATENT) as i64,
        )
        .map_err(err)?;
        // Stage 3: SM80 TC Absorbed FlashMLA -> context [H, Q, 512]
        self.launch(
            stream,
            "hy4_prefill_mla_absorbed_tc",
            [rows.div_ceil(16) as u32, heads as u32, 1],
            &[
                q_abs.as_arg(),
                q.as_arg(),
                old,
                pages,
                chunk,
                groups,
                sinks.as_arg(),
                context.as_arg(),
                (rows as i32).into(),
                (past as i32).into(),
                (window as i32).into(),
                (budget as i32).into(),
                page_stride_rows.into(),
            ],
        )?;
        // Stage 4: O_hqd [H, Q, 256] = context [H, Q, 512] @ W_UV [H, 256, 512]^T
        blas.gemm_bf16_strided_batched(
            stream,
            blas_ws,
            &context,
            kv_b,
            &o_hqd,
            0,
            192 * LATENT,
            0,
            rows as u32,
            256,
            LATENT as u32,
            heads as u32,
            (448 * LATENT) as i64,
            (rows * LATENT) as i64,
            (rows * 256) as i64,
        )
        .map_err(err)?;
        // Stage 5: [H, Q, 256] -> [Q, H, 256] with fused exact sigmoid(gate)
        self.launch(
            stream,
            "hy4_hqd_to_qhd_gated_bf16",
            [rows.div_ceil(4) as u32, heads as u32, 1],
            &[
                o_hqd.as_arg(),
                gate.as_arg(),
                output.as_arg(),
                (rows as i32).into(),
                (heads as i32).into(),
                256i32.into(),
            ],
        )
    }

    pub(super) fn try_bf16_gemv(
        &self,
        stream: &Stream<'c>,
        x: &DeviceBuffer<'c, u16>,
        w: &DeviceBuffer<'c, u16>,
        y: &DeviceBuffer<'c, u16>,
        n: usize,
        k: usize,
    ) -> Option<Result<(), String>> {
        if !self.has_fast_gemv || n == 0 || k == 0 || !n.is_multiple_of(4) || !k.is_multiple_of(8) {
            return None;
        }
        Some(self.launch(
            stream,
            "hy4_bf16_gemv_fast",
            [(n / 4) as u32, 1, 1],
            &[
                x.as_arg(),
                w.as_arg(),
                y.as_arg(),
                (n as i32).into(),
                (k as i32).into(),
            ],
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_bf16_gemv_f32(
        &self,
        stream: &Stream<'c>,
        x: &DeviceBuffer<'c, u16>,
        w: &DeviceBuffer<'c, u16>,
        y: &DeviceBuffer<'c, f32>,
        rows: usize,
        n: usize,
        k: usize,
    ) -> Option<Result<(), String>> {
        if !self.has_fast_gemv
            || rows == 0
            || rows > 32
            || n == 0
            || k == 0
            || !n.is_multiple_of(4)
            || !k.is_multiple_of(8)
        {
            return None;
        }
        if rows == 1 {
            Some(self.launch(
                stream,
                "hy4_bf16_gemv_f32_fast",
                [(n / 4) as u32, 1, 1],
                &[
                    x.as_arg(),
                    w.as_arg(),
                    y.as_arg(),
                    (n as i32).into(),
                    (k as i32).into(),
                ],
            ))
        } else if k.is_multiple_of(32) {
            Some(self.launch(
                stream,
                "hy4_bf16_gemm_m8_tc_f32_fast",
                [n.div_ceil(64) as u32, rows.div_ceil(16) as u32, 1],
                &[
                    x.as_arg(),
                    w.as_arg(),
                    y.as_arg(),
                    (rows as i32).into(),
                    (n as i32).into(),
                    (k as i32).into(),
                ],
            ))
        } else if rows <= 8 {
            Some(self.launch(
                stream,
                "hy4_bf16_gemm_m8_f32_fast",
                [(n / 4) as u32, rows.div_ceil(8) as u32, 1],
                &[
                    x.as_arg(),
                    w.as_arg(),
                    y.as_arg(),
                    (rows as i32).into(),
                    (n as i32).into(),
                    (k as i32).into(),
                ],
            ))
        } else {
            None
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_engram_project(
        &self,
        stream: &Stream<'c>,
        x: KernelArg<'c, '_>,
        w: &DeviceBuffer<'c, u16>,
        bias: &DeviceBuffer<'c, u16>,
        y: KernelArg<'c, '_>,
        rows: usize,
        n: usize,
        k: usize,
        y_stride: usize,
    ) -> Option<Result<(), String>> {
        if !self.has_fast_gemv
            || rows == 0
            || rows > 8
            || !n.is_multiple_of(4)
            || !k.is_multiple_of(8)
        {
            return None;
        }
        Some(self.launch(
            stream,
            "hy4_bf16_gemv_bias_strided_fast",
            [(n / 4) as u32, rows.div_ceil(8) as u32, 1],
            &[
                x,
                w.as_arg(),
                bias.as_arg(),
                y,
                (rows as i32).into(),
                (n as i32).into(),
                (k as i32).into(),
                (y_stride as i32).into(),
            ],
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn moe_input_gemv(
        &self,
        stream: &Stream<'c>,
        x: KernelArg<'c, '_>,
        w_pre: &DeviceBuffer<'c, u16>,
        w_sg: &DeviceBuffer<'c, u16>,
        w_su: &DeviceBuffer<'c, u16>,
        w_router: &DeviceBuffer<'c, u16>,
        pre: &DeviceBuffer<'c, u16>,
        sg: &DeviceBuffer<'c, u16>,
        su: &DeviceBuffer<'c, u16>,
        logits: &DeviceBuffer<'c, f32>,
        rows: usize,
    ) -> Result<(), String> {
        let (kernel, grid) = if rows == 1 {
            ("hy4_moe_input_gemv_fast", [1280, 1, 1])
        } else {
            ("hy4_moe_input_tc_fast", [160, rows.div_ceil(16) as u32, 1])
        };
        self.launch(
            stream,
            kernel,
            grid,
            &[
                x,
                w_pre.as_arg(),
                w_sg.as_arg(),
                w_su.as_arg(),
                w_router.as_arg(),
                pre.as_arg(),
                sg.as_arg(),
                su.as_arg(),
                logits.as_arg(),
                (rows as i32).into(),
            ],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn moe_output_add_gemv(
        &self,
        stream: &Stream<'c>,
        routed: &DeviceBuffer<'c, u16>,
        shared: &DeviceBuffer<'c, u16>,
        w_post: &DeviceBuffer<'c, u16>,
        w_sdown: &DeviceBuffer<'c, u16>,
        joined: KernelArg<'c, '_>,
        rows: usize,
    ) -> Result<(), String> {
        let (kernel, grid) = if rows == 1 {
            ("hy4_moe_output_add_gemv_fast", [768, 1, 1])
        } else {
            (
                "hy4_moe_output_add_tc_fast",
                [96, rows.div_ceil(16) as u32, 1],
            )
        };
        self.launch(
            stream,
            kernel,
            grid,
            &[
                routed.as_arg(),
                shared.as_arg(),
                w_post.as_arg(),
                w_sdown.as_arg(),
                joined,
                (rows as i32).into(),
            ],
        )
    }

    pub(super) fn try_ihc_post(
        &self,
        stream: &Stream<'c>,
        post: &DeviceBuffer<'c, f32>,
        block: &DeviceBuffer<'c, u16>,
        streams: &DeviceBuffer<'c, u16>,
        rows: usize,
    ) -> Option<Result<(), String>> {
        if !self.has_fast_gemv || rows == 0 {
            return None;
        }
        Some(self.launch(
            stream,
            "hy4_ihc_post_fast",
            [3, rows as u32, 1],
            &[
                post.as_arg(),
                block.as_arg(),
                streams.as_arg(),
                streams.as_arg(),
                (rows as i32).into(),
            ],
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn nvfp4_moe_gate_up_swiglu(
        &self,
        stream: &Stream<'c>,
        a: &DeviceBuffer<'c, u16>,
        w_gate: &DeviceBuffer<'c, u8>,
        s_gate: &DeviceBuffer<'c, u8>,
        g_gate: &DeviceBuffer<'c, f32>,
        w_up: &DeviceBuffer<'c, u8>,
        s_up: &DeviceBuffer<'c, u8>,
        g_up: &DeviceBuffer<'c, f32>,
        ids: &DeviceBuffer<'c, i32>,
        out: &DeviceBuffer<'c, u16>,
        pairs: usize,
    ) -> Result<(), String> {
        self.launch(
            stream,
            "hy4_nvfp4_moe_gate_up_swiglu_fast",
            [24, pairs as u32, 1],
            &[
                a.as_arg(),
                w_gate.as_arg(),
                s_gate.as_arg(),
                g_gate.as_arg(),
                w_up.as_arg(),
                s_up.as_arg(),
                g_up.as_arg(),
                ids.as_arg(),
                out.as_arg(),
                (pairs as i32).into(),
            ],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn nvfp4_moe_gemv(
        &self,
        stream: &Stream<'c>,
        a: &DeviceBuffer<'c, u16>,
        w: &DeviceBuffer<'c, u8>,
        scales: &DeviceBuffer<'c, u8>,
        global_scale: &DeviceBuffer<'c, f32>,
        ids: &DeviceBuffer<'c, i32>,
        out: &DeviceBuffer<'c, u16>,
        pairs: usize,
        top_k: usize,
    ) -> Result<(), String> {
        self.launch(
            stream,
            "hy4_nvfp4_moe_gemv_fast",
            [24, pairs as u32, 1],
            &[
                a.as_arg(),
                w.as_arg(),
                scales.as_arg(),
                global_scale.as_arg(),
                ids.as_arg(),
                out.as_arg(),
                (pairs as i32).into(),
                (top_k as i32).into(),
            ],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn argmax_f32(
        &self,
        stream: &Stream<'c>,
        logits: &DeviceBuffer<'c, f32>,
        partial_val: &DeviceBuffer<'c, f32>,
        partial_idx: &DeviceBuffer<'c, i32>,
        partial_finite: &DeviceBuffer<'c, i32>,
        out_ids: &DeviceBuffer<'c, i32>,
        out_finite: &DeviceBuffer<'c, i32>,
        rows: usize,
        vocab: usize,
        tiles: usize,
    ) -> Result<(), String> {
        self.launch(
            stream,
            "hy4_argmax_f32_stage1",
            [tiles as u32, rows as u32, 1],
            &[
                logits.as_arg(),
                partial_val.as_arg(),
                partial_idx.as_arg(),
                partial_finite.as_arg(),
                (rows as i32).into(),
                (vocab as i32).into(),
                (tiles as i32).into(),
            ],
        )?;
        self.launch(
            stream,
            "hy4_argmax_f32_stage2",
            [rows as u32, 1, 1],
            &[
                partial_val.as_arg(),
                partial_idx.as_arg(),
                partial_finite.as_arg(),
                out_ids.as_arg(),
                out_finite.as_arg(),
                (rows as i32).into(),
                (tiles as i32).into(),
            ],
        )
    }
}
