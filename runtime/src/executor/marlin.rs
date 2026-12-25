use std::collections::HashMap;
use std::path::Path;

use crate::cuda::{Context, DeviceBuffer, Function, KernelArg, LaunchConfig, Stream};

use super::cuda_pack::{
    has_arguments, launch_with, load_function, load_functions, read_manifest, require_kernels,
};
use super::manifest::{KernelManifest, KernelSpec, verify_cubins};
use super::marlin_fast::{
    MarlinFastBackend, PROCESS_SCALES_INTERLEAVED_KERNEL, REPACK_INTERLEAVED_KERNEL,
};
use super::{ExecutorError, MoeAlign, QwenModelSpec, TensorBuffer};

pub(crate) const MAX_PAIRS: usize = 800;
pub(crate) const ALIGN_CHUNK256_KERNEL: &str = "marlin_moe_align8_chunk256";
pub(crate) use super::manifest::DUAL_W13_GLOBAL_SCALE_KEY;

/// Suffix of the repacked tensor names in hybrid mode, where the bare
/// package names keep the ModelOpt originals for the Triton path.
pub(crate) const HYBRID_SUFFIX: &str = ".marlin";
const STAGES: u32 = 4;
const GROUP_SIZE: u32 = 16;

const GEMM_NAMES: [&str; 3] = [
    "marlin_nvfp4_m8_k128_n128_t256",
    "marlin_nvfp4_m8_k64_n128_t128",
    "marlin_nvfp4_m8_k128_n64_t128",
];
const PREPROCESS_NAMES: [&str; 6] = [
    "marlin_repack_nvfp4",
    "marlin_zero_i32",
    "marlin_nvfp4_scale_reduce",
    "marlin_nvfp4_process_scales",
    "marlin_nvfp4_process_global_scales",
    "marlin_moe_align8",
];

/// Arguments of every NVFP4 MoE GEMM: the engine passes the same list to a [`MarlinLaunch`]
/// of this backend and of `marlin_fast`.
pub(super) const GEMM_ARGS: &[(&str, &str)] = &[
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
/// `marlin_fast` has an interleaved version of the next two kernels with the same arguments.
pub(super) const REPACK_ARGS: &[(&str, &str)] = &[
    ("input", "*u8"),
    ("output", "*u8"),
    ("size_k", "i32"),
    ("size_n", "i32"),
    ("input_expert_stride", "i32"),
    ("output_expert_stride", "i32"),
];
pub(super) const PROCESS_SCALES_ARGS: &[(&str, &str)] = &[
    ("input", "*u8"),
    ("output", "*u8"),
    ("max_scaled", "*u32"),
    ("groups", "i32"),
    ("size_n", "i32"),
];

struct GemmConfig {
    spec: KernelSpec,
    registers: i32,
}

pub(crate) struct MarlinBackend<'ctx> {
    model: QwenModelSpec,
    gemms: Vec<GemmConfig>,
    max_shared: i32,
    max_flat_rows: usize,
    repacker: MarlinNvfp4Repacker<'ctx>,
    gate_up: Option<DeviceBuffer<'ctx, u16>>,
}

pub(crate) struct MarlinLaunch<'a, 'ctx> {
    pub spec: &'a KernelSpec,
    pub function: &'a Function<'ctx>,
    pub grid: u32,
    pub shared_memory: u32,
}

impl<'a, 'ctx> MarlinLaunch<'a, 'ctx> {
    /// Launches with exactly the shared memory `spec` was validated for, which leaves the rest of
    /// the SM to L1 cache and to further resident CTAs.
    pub(super) fn exact(
        functions: &'a HashMap<String, Function<'ctx>>,
        spec: &'a KernelSpec,
        grid: u32,
    ) -> Self {
        Self {
            spec,
            function: &functions[&spec.name],
            grid,
            shared_memory: spec.shared_memory_bytes,
        }
    }
}

impl<'ctx> MarlinBackend<'ctx> {
    pub fn device_bytes_for_model(
        model: QwenModelSpec,
        sms: i32,
        max_flat_rows: usize,
        max_block_size: u32,
        fused_swiglu: bool,
    ) -> usize {
        let locks = sms as usize * 4 * 4;
        let c_tmp = c_tmp_elements(
            model,
            sms,
            model.marlin_max_tokens_padded(max_flat_rows, max_block_size as usize),
            max_block_size,
        ) * 4;
        let gate_up = if fused_swiglu {
            0
        } else {
            model.marlin_max_pairs(max_flat_rows) * model.moe_gate_up_n() * 2
        };
        locks + c_tmp + 4 + gate_up
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load_with_spec(
        ctx: &'ctx Context,
        stream: &Stream<'ctx>,
        directory: &Path,
        align: MoeAlign,
        max_flat_rows: usize,
        max_block_size: u32,
        fused_swiglu: bool,
        model: QwenModelSpec,
    ) -> Result<Self, ExecutorError> {
        let manifest = read_manifest(ctx, directory)?;
        let mut specs = HashMap::new();
        for spec in manifest.kernels {
            validate_abi(&spec, &model)?;
            specs.insert(spec.name.clone(), spec);
        }
        require_kernels(&specs, "Marlin", &GEMM_NAMES)?;
        require_kernels(&specs, "Marlin", &PREPROCESS_NAMES)?;
        if align == MoeAlign::Warp && !specs.contains_key(align.kernel()) {
            return Err(ExecutorError::Manifest(
                "--moe-align warp needs a rebuilt marlin_moe kernel set".to_owned(),
            ));
        }
        let dual_w13_global_scale =
            specs["marlin_nvfp4_process_global_scales"].dual_w13_global_scale()?;
        for name in GEMM_NAMES {
            if specs[name].dual_w13_global_scale()? != dual_w13_global_scale {
                return Err(ExecutorError::Manifest(format!(
                    "Marlin kernel {name} disagrees with marlin_nvfp4_process_global_scales on {DUAL_W13_GLOBAL_SCALE_KEY}"
                )));
            }
        }

        let sms = ctx.multi_processor_count()?;
        let max_shared = ctx.max_shared_memory_per_block_optin()?;
        if sms <= 0 || max_shared <= 0 {
            return Err(ExecutorError::Manifest(
                "invalid SM/shared-memory device attributes".to_owned(),
            ));
        }
        let mut functions = HashMap::new();
        let images = verify_cubins(directory, specs.values())?;
        let mut modules = HashMap::new();
        for spec in specs.values() {
            let function = load_function(ctx, &images, &mut modules, spec)?;
            if GEMM_NAMES.contains(&spec.name.as_str()) {
                function.set_max_dynamic_shared_memory(max_shared as u32)?;
            }
            functions.insert(spec.name.clone(), function);
        }

        let mut gemms = Vec::new();
        for name in GEMM_NAMES {
            let spec = specs[name].clone();
            let registers = functions[name].num_registers()?;
            validate_gemm_config(&spec, max_shared - 512)?;
            gemms.push(GemmConfig { spec, registers });
        }
        let preprocess_specs = specs
            .into_iter()
            .filter(|(name, _)| {
                PREPROCESS_NAMES.contains(&name.as_str())
                    || name == "marlin_moe_align8_warp"
                    || name == ALIGN_CHUNK256_KERNEL
            })
            .collect();
        let backend = Self {
            model,
            gemms,
            max_shared,
            max_flat_rows,
            repacker: MarlinNvfp4Repacker {
                context: ctx,
                preprocess_specs,
                functions,
                sms,
                dual_w13_global_scale,
                locks: ctx.allocate(sms as usize * 4)?,
                c_tmp: ctx.allocate(c_tmp_elements(
                    model,
                    sms,
                    model.marlin_max_tokens_padded(max_flat_rows, max_block_size as usize),
                    max_block_size,
                ))?,
                scale_max: ctx.allocate(1)?,
            },
            gate_up: if fused_swiglu {
                None
            } else {
                Some(ctx.allocate(model.marlin_max_pairs(max_flat_rows) * model.moe_gate_up_n())?)
            },
        };
        let repacker = &backend.repacker;
        repacker.launch_zero(stream, &repacker.locks)?;
        repacker.launch_zero(stream, &repacker.scale_max)?;
        stream.synchronize()?;
        Ok(backend)
    }

    pub fn select(
        &self,
        prob_m: u32,
        prob_n: u32,
        prob_k: u32,
        top_k: u32,
    ) -> Result<MarlinLaunch<'_, 'ctx>, ExecutorError> {
        let sms = self.repacker.sms as u32;
        let mut best: Option<MarlinLaunch<'_, 'ctx>> = None;
        let mut best_count = 0;
        for config in &self.gemms {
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
            if work < sms * allow {
                allow = (work / sms).max(1);
            }
            if allow > best_count {
                let shared = if allow > 1 {
                    (self.max_shared as u32 / allow).saturating_sub(1024)
                } else {
                    self.max_shared as u32
                };
                if cache > shared {
                    continue;
                }
                best_count = allow;
                best = Some(MarlinLaunch {
                    spec: &config.spec,
                    function: &self.repacker.functions[&config.spec.name],
                    grid: sms * allow,
                    shared_memory: shared,
                });
            }
        }
        best.ok_or_else(|| {
            ExecutorError::Manifest(format!(
                "no Marlin config supports M={prob_m} N={prob_n} K={prob_k}"
            ))
        })
    }

    pub fn max_tokens_padded(&self) -> usize {
        self.model.marlin_max_tokens_padded(self.max_flat_rows, 8)
    }

    pub fn max_m_blocks(&self) -> usize {
        self.model.marlin_max_m_blocks(self.max_flat_rows, 8)
    }

    pub fn has_align_chunk256(&self) -> bool {
        self.repacker
            .preprocess_specs
            .contains_key(ALIGN_CHUNK256_KERNEL)
    }

    pub fn has_dual_w13_global_scale(&self) -> bool {
        self.repacker.dual_w13_global_scale
    }

    pub fn peek_dual_w13_global_scale(directory: &Path) -> bool {
        let Ok(text) = std::fs::read_to_string(directory.join("manifest.json")) else {
            return false;
        };
        let Ok(manifest) = KernelManifest::parse_any(&text) else {
            return false;
        };
        manifest
            .kernels
            .iter()
            .find(|spec| spec.name == "marlin_nvfp4_process_global_scales")
            .and_then(|spec| spec.dual_w13_global_scale().ok())
            .unwrap_or(false)
    }

    pub fn launch_align(
        &self,
        stream: &Stream<'ctx>,
        align: MoeAlign,
        arguments: &[KernelArg<'ctx, '_>],
    ) -> Result<(), ExecutorError> {
        const _: () = assert!(
            super::MAX_STEP_TOKENS * 10 <= MAX_PAIRS
                && super::MAX_FLAT_ROWS * 10 <= MAX_PAIRS
                && MAX_PAIRS <= 800
        );
        self.repacker.launch_preprocess(
            stream,
            align.kernel(),
            LaunchConfig::one_dimensional(1, 256),
            arguments,
        )
    }

    pub fn launch_align_chunk256(
        &self,
        stream: &Stream<'ctx>,
        arguments: &[KernelArg<'ctx, '_>],
    ) -> Result<(), ExecutorError> {
        if !self.has_align_chunk256() {
            return Err(ExecutorError::Manifest(format!(
                "Marlin kernel set is missing {ALIGN_CHUNK256_KERNEL}; rebuild marlin_moe or router_cuda for max_step_tokens > 80"
            )));
        }
        self.repacker.launch_preprocess(
            stream,
            ALIGN_CHUNK256_KERNEL,
            LaunchConfig::one_dimensional(1, 256),
            arguments,
        )
    }

    pub fn gate_up_buffer(&self) -> Option<&DeviceBuffer<'ctx, u16>> {
        self.gate_up.as_ref()
    }

    pub fn c_tmp_buffer(&self) -> &DeviceBuffer<'ctx, f32> {
        &self.repacker.c_tmp
    }

    pub fn locks_buffer(&self) -> &DeviceBuffer<'ctx, i32> {
        &self.repacker.locks
    }

    /// Repacks one layer's expert projections. With `keep_original` the
    /// repacked tensors land under `HYBRID_SUFFIX` names and the package
    /// tensors stay untouched (hybrid backend); otherwise they replace
    /// the originals, which are released after the stream fence.
    /// When `interleaved_w13` is `Some`, `w13_weight` and `w13_weight_scale`
    /// are repacked in half-interleaved `[g0, u0, g1, u1, ...]` column order
    /// for `--qwen-moe-fused-swiglu`, while `w2` always uses standard repack.
    pub fn preprocess_layer(
        &self,
        stream: &Stream<'ctx>,
        tensors: &mut HashMap<String, TensorBuffer<'ctx>>,
        layer: u32,
        keep_original: bool,
        interleaved_w13: Option<&MarlinFastBackend<'ctx>>,
    ) -> Result<(), ExecutorError> {
        for projection in [Projection::GateUp, Projection::Down] {
            let prefix = format!("layers.{layer}.mlp.experts.{}", projection.name());
            let weight_name = format!("{prefix}_weight");
            let scale_name = format!("{prefix}_weight_scale");
            let global_name = format!("{prefix}_weight_scale_2");
            let weight = share_u8(tensors, &weight_name)?;
            let scales = share_u8(tensors, &scale_name)?;
            let globals = share_f32(tensors, &global_name)?;
            let (size_n, size_k) = projection.shape(self.model);
            let context = self.repacker.context;
            let weight_out = context.allocate(weight.len())?;
            let scales_out = context.allocate(scales.len())?;
            let experts = self.model.experts;
            let globals_out = context.allocate(experts * self.repacker.globals_per_expert())?;
            let interleaved = match projection {
                Projection::GateUp => interleaved_w13,
                Projection::Down => None,
            };

            self.repacker.repack(
                stream,
                interleaved,
                experts,
                (size_n, size_k),
                (&weight, &weight_out),
                (&scales, &scales_out),
                (&globals, &globals_out),
                projection.global_stride(),
            )?;
            let stored = |name: String| {
                if keep_original {
                    format!("{name}{HYBRID_SUFFIX}")
                } else {
                    name
                }
            };
            tensors.insert(stored(weight_name), TensorBuffer::U8(weight_out));
            tensors.insert(stored(scale_name), TensorBuffer::U8(scales_out));
            tensors.insert(stored(global_name), TensorBuffer::F32(globals_out));
        }
        Ok(())
    }
}

const NVFP4_REPACK_PREPROCESS_NAMES: [&str; 5] = [
    "marlin_repack_nvfp4",
    "marlin_zero_i32",
    "marlin_nvfp4_scale_reduce",
    "marlin_nvfp4_process_scales",
    "marlin_nvfp4_process_global_scales",
];

/// The NVFP4 repack kernels of a `marlin_moe` pack with the Stream-K workspace (`locks`, `c_tmp`).
/// [`MarlinBackend`] uses it for its expert layers, and [`Self::load`] serves dense 1-expert
/// NVFP4 MLPs (`Qwen3.8-27B`).
pub(crate) struct MarlinNvfp4Repacker<'ctx> {
    context: &'ctx Context,
    preprocess_specs: HashMap<String, KernelSpec>,
    functions: HashMap<String, Function<'ctx>>,
    sms: i32,
    dual_w13_global_scale: bool,
    locks: DeviceBuffer<'ctx, i32>,
    c_tmp: DeviceBuffer<'ctx, f32>,
    scale_max: DeviceBuffer<'ctx, u32>,
}

impl<'ctx> MarlinNvfp4Repacker<'ctx> {
    /// Ignores MoE alignment kernels (`marlin_moe_align8*`) so it works identically with any
    /// `marlin_moe` pack regardless of whether it was compiled for 256 or 512 experts.
    /// The workspace is sized for `m8` calls.
    pub fn load(
        ctx: &'ctx Context,
        stream: &Stream<'ctx>,
        directory: &Path,
    ) -> Result<Self, ExecutorError> {
        let manifest = read_manifest(ctx, directory)?;

        let mut preprocess_specs = HashMap::new();
        for spec in manifest.kernels {
            if !NVFP4_REPACK_PREPROCESS_NAMES.contains(&spec.name.as_str()) {
                continue;
            }
            validate_abi(&spec, &QwenModelSpec::QWEN38_FLASH_NEXT)?;
            preprocess_specs.insert(spec.name.clone(), spec);
        }
        require_kernels(
            &preprocess_specs,
            "Marlin NVFP4 repack",
            &NVFP4_REPACK_PREPROCESS_NAMES,
        )?;
        let dual_w13_global_scale =
            preprocess_specs["marlin_nvfp4_process_global_scales"].dual_w13_global_scale()?;

        let sms = ctx.multi_processor_count()?;
        if sms <= 0 {
            return Err(ExecutorError::Manifest(
                "invalid SM device attribute for Marlin NVFP4 repacker".to_owned(),
            ));
        }

        let images = verify_cubins(directory, preprocess_specs.values())?;
        let functions = load_functions(ctx, &images, preprocess_specs.values())?;

        // `m8` Stream-K workspace: up to `sms * 4` CTAs, each needing `16 * 256` FP32 partials.
        let lock_slots = sms as usize * 4;
        let repacker = Self {
            context: ctx,
            preprocess_specs,
            functions,
            sms,
            dual_w13_global_scale,
            locks: ctx.allocate(lock_slots)?,
            c_tmp: ctx.allocate(lock_slots * 16 * 256)?,
            scale_max: ctx.allocate(1)?,
        };
        repacker.launch_zero(stream, &repacker.locks)?;
        repacker.launch_zero(stream, &repacker.scale_max)?;
        stream.synchronize()?;
        Ok(repacker)
    }

    pub fn has_dual_w13_global_scale(&self) -> bool {
        self.dual_w13_global_scale
    }

    pub fn locks_buffer(&self) -> &DeviceBuffer<'ctx, i32> {
        &self.locks
    }

    pub fn c_tmp_buffer(&self) -> &DeviceBuffer<'ctx, f32> {
        &self.c_tmp
    }

    /// Repacks one `[size_n, size_k]` NVFP4 weight matrix (`[N, K/2]` packed u8, `[N, K/16]` FP8
    /// scales, scalar `dequant_global_scale`) into Marlin's 1-expert layout.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn repack_single(
        &self,
        stream: &Stream<'ctx>,
        weight: &DeviceBuffer<'ctx, u8>,
        scales: &DeviceBuffer<'ctx, u8>,
        dequant_global_scale: f32,
        size_n: usize,
        size_k: usize,
    ) -> Result<(DeviceBuffer<'ctx, u8>, DeviceBuffer<'ctx, u8>, DeviceBuffer<'ctx, f32>), ExecutorError>
    {
        if size_n == 0
            || size_k == 0
            || !size_n.is_multiple_of(64)
            || !size_k.is_multiple_of(16)
            || weight.len() != size_n * (size_k / 2)
            || scales.len() != size_n * (size_k / 16)
        {
            return Err(ExecutorError::InvalidPackage(format!(
                "invalid NVFP4 repack shape [{size_n}, {size_k}] (w={} s={})",
                weight.len(),
                scales.len()
            )));
        }
        self.repack_matrix(
            stream,
            None,
            weight,
            scales,
            &[dequant_global_scale],
            (size_n, size_k),
        )
    }

    /// Concatenates `gate_proj` and `up_proj` (`[inter, hidden]` each) and repacks them into
    /// half-interleaved `[g0, u0, g1, u1, ...]` Marlin NVFP4 layout for fused `SwiGLU` GEMM.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn repack_gate_up_interleaved(
        &self,
        stream: &Stream<'ctx>,
        fast: &MarlinFastBackend<'ctx>,
        gate_w: &DeviceBuffer<'ctx, u8>,
        gate_s: &DeviceBuffer<'ctx, u8>,
        gate_gs: f32,
        up_w: &DeviceBuffer<'ctx, u8>,
        up_s: &DeviceBuffer<'ctx, u8>,
        up_gs: f32,
        inter: usize,
        hidden: usize,
    ) -> Result<(DeviceBuffer<'ctx, u8>, DeviceBuffer<'ctx, u8>, DeviceBuffer<'ctx, f32>), ExecutorError>
    {
        let size_n = inter.saturating_mul(2);
        let w_half = inter * (hidden / 2);
        let s_half = inter * (hidden / 16);
        if inter == 0
            || hidden == 0
            || !size_n.is_multiple_of(64)
            || !hidden.is_multiple_of(16)
            || gate_w.len() != w_half
            || up_w.len() != w_half
            || gate_s.len() != s_half
            || up_s.len() != s_half
        {
            return Err(ExecutorError::InvalidPackage(format!(
                "invalid NVFP4 gate+up repack shape inter={inter} hidden={hidden}"
            )));
        }
        if !self.dual_w13_global_scale && (gate_gs - up_gs).abs() > 1e-12 {
            return Err(ExecutorError::InvalidPackage(format!(
                "fused NVFP4 W13 requires dual_w13_global_scale=1 when gate_gs ({gate_gs}) != up_gs ({up_gs})"
            )));
        }

        let w13_in = self.context.allocate::<u8>(2 * w_half)?;
        stream.copy_device_range(gate_w, 0, &w13_in, 0, w_half)?;
        stream.copy_device_range(up_w, 0, &w13_in, w_half, w_half)?;

        let s13_in = self.context.allocate::<u8>(2 * s_half)?;
        stream.copy_device_range(gate_s, 0, &s13_in, 0, s_half)?;
        stream.copy_device_range(up_s, 0, &s13_in, s_half, s_half)?;

        self.repack_matrix(
            stream,
            Some(fast),
            &w13_in,
            &s13_in,
            &[gate_gs, up_gs],
            (size_n, hidden),
        )
    }

    /// Repacks one matrix with the global scales `globals` into new buffers.
    #[allow(clippy::type_complexity)]
    fn repack_matrix(
        &self,
        stream: &Stream<'ctx>,
        interleaved: Option<&MarlinFastBackend<'ctx>>,
        weight: &DeviceBuffer<'ctx, u8>,
        scales: &DeviceBuffer<'ctx, u8>,
        globals: &[f32],
        size: (usize, usize),
    ) -> Result<
        (
            DeviceBuffer<'ctx, u8>,
            DeviceBuffer<'ctx, u8>,
            DeviceBuffer<'ctx, f32>,
        ),
        ExecutorError,
    > {
        let weight_out = self.context.allocate::<u8>(weight.len())?;
        let scales_out = self.context.allocate::<u8>(scales.len())?;
        let globals_in = self.context.allocate::<f32>(globals.len())?;
        stream.copy_from_host_slice_at_async(globals, &globals_in, 0)?;
        let globals_out = self.context.allocate::<f32>(self.globals_per_expert())?;
        self.repack(
            stream,
            interleaved,
            1,
            size,
            (weight, &weight_out),
            (scales, &scales_out),
            (&globals_in, &globals_out),
            // Without dual scales the pack reads one scale, which gate and up then share.
            if self.dual_w13_global_scale {
                globals.len()
            } else {
                1
            },
        )?;
        Ok((weight_out, scales_out, globals_out))
    }

    fn globals_per_expert(&self) -> usize {
        if self.dual_w13_global_scale { 2 } else { 1 }
    }

    /// Repacks `experts` matrices of `(size_n, size_k)` from the first buffer of each pair into
    /// the second and waits for the result. `interleaved` writes the half-interleaved column
    /// order; `global_stride` counts the input global scales per expert.
    #[allow(clippy::too_many_arguments)]
    fn repack(
        &self,
        stream: &Stream<'ctx>,
        interleaved: Option<&MarlinFastBackend<'ctx>>,
        experts: usize,
        (size_n, size_k): (usize, usize),
        (weight, weight_out): (&DeviceBuffer<'ctx, u8>, &DeviceBuffer<'ctx, u8>),
        (scales, scales_out): (&DeviceBuffer<'ctx, u8>, &DeviceBuffer<'ctx, u8>),
        (globals, globals_out): (&DeviceBuffer<'ctx, f32>, &DeviceBuffer<'ctx, f32>),
        global_stride: usize,
    ) -> Result<(), ExecutorError> {
        let groups = size_k / 16;
        let weight_words = size_n * size_k / 8;
        let config = LaunchConfig::new([self.sms as u32, experts as u32, 1], [256, 1, 1], 4096);
        let arguments = [
            weight.as_arg(),
            weight_out.as_arg(),
            (size_k as i32).into(),
            (size_n as i32).into(),
            (weight_words as i32).into(),
            (weight_words as i32).into(),
        ];
        if let Some(fast) = interleaved {
            fast.launch_repack(stream, REPACK_INTERLEAVED_KERNEL, config, &arguments)?;
        } else {
            self.launch_preprocess(stream, "marlin_repack_nvfp4", config, &arguments)?;
        }
        self.launch_zero(stream, &self.scale_max)?;
        self.launch_preprocess(
            stream,
            "marlin_nvfp4_scale_reduce",
            LaunchConfig::one_dimensional(scales.len().div_ceil(256) as u32, 256),
            &[
                scales.as_arg(),
                self.scale_max.as_arg(),
                (scales.len() as i32).into(),
            ],
        )?;
        let config = LaunchConfig::new(
            [(groups * size_n).div_ceil(256) as u32, experts as u32, 1],
            [256, 1, 1],
            0,
        );
        let arguments = [
            scales.as_arg(),
            scales_out.as_arg(),
            self.scale_max.as_arg(),
            (groups as i32).into(),
            (size_n as i32).into(),
        ];
        if let Some(fast) = interleaved {
            fast.launch_repack(
                stream,
                PROCESS_SCALES_INTERLEAVED_KERNEL,
                config,
                &arguments,
            )?;
        } else {
            self.launch_preprocess(stream, "marlin_nvfp4_process_scales", config, &arguments)?;
        }
        self.launch_preprocess(
            stream,
            "marlin_nvfp4_process_global_scales",
            LaunchConfig::one_dimensional(experts.div_ceil(256) as u32, 256),
            &[
                globals.as_arg(),
                globals_out.as_arg(),
                self.scale_max.as_arg(),
                (experts as i32).into(),
                (global_stride as i32).into(),
            ],
        )?;
        stream.synchronize()?;
        Ok(())
    }

    fn launch_zero<T: crate::cuda::Element>(
        &self,
        stream: &Stream<'ctx>,
        buffer: &DeviceBuffer<'ctx, T>,
    ) -> Result<(), ExecutorError> {
        self.launch_preprocess(
            stream,
            "marlin_zero_i32",
            LaunchConfig::one_dimensional(buffer.len().div_ceil(256) as u32, 256),
            &[buffer.as_arg(), (buffer.len() as i32).into()],
        )
    }

    fn launch_preprocess(
        &self,
        stream: &Stream<'ctx>,
        name: &str,
        config: LaunchConfig,
        arguments: &[KernelArg<'ctx, '_>],
    ) -> Result<(), ExecutorError> {
        let spec = &self.preprocess_specs[name];
        launch_with(stream, spec, &self.functions[name], config, arguments)
    }
}

#[derive(Clone, Copy)]
enum Projection {
    GateUp,
    Down,
}

impl Projection {
    fn name(self) -> &'static str {
        match self {
            Self::GateUp => "w13",
            Self::Down => "w2",
        }
    }

    fn shape(self, model: QwenModelSpec) -> (usize, usize) {
        match self {
            Self::GateUp => (model.moe_gate_up_n(), model.hidden_size),
            Self::Down => (model.hidden_size, model.moe_intermediate),
        }
    }

    fn global_stride(self) -> usize {
        match self {
            Self::GateUp => 2,
            Self::Down => 1,
        }
    }
}

fn c_tmp_elements(
    model: QwenModelSpec,
    sms: i32,
    max_tokens_padded: usize,
    max_block_size: u32,
) -> usize {
    let lock_slots = sms.max(1) as usize * 4;
    if max_block_size >= 32 {
        return lock_slots * max_block_size as usize * 256;
    }
    (model.hidden_size * max_tokens_padded).min(lock_slots * 8 * 256 * 2)
}

fn share_u8<'ctx>(
    tensors: &HashMap<String, TensorBuffer<'ctx>>,
    name: &str,
) -> Result<DeviceBuffer<'ctx, u8>, ExecutorError> {
    match tensors.get(name) {
        Some(TensorBuffer::U8(buffer)) => Ok(buffer.share()),
        _ => Err(ExecutorError::MissingTensor(name.to_owned())),
    }
}

pub(super) fn share_f32<'ctx>(
    tensors: &HashMap<String, TensorBuffer<'ctx>>,
    name: &str,
) -> Result<DeviceBuffer<'ctx, f32>, ExecutorError> {
    match tensors.get(name) {
        Some(TensorBuffer::F32(buffer)) => Ok(buffer.share()),
        _ => Err(ExecutorError::MissingTensor(name.to_owned())),
    }
}

fn validate_gemm_config(spec: &KernelSpec, max_shared: i32) -> Result<(), ExecutorError> {
    let thread_k = spec.constexprs["THREAD_K"];
    let thread_n = spec.constexprs["THREAD_N"];
    let threads = spec.constexprs["THREADS"];
    if spec.constexprs["MOE_BLOCK_SIZE"] != 8
        || spec.constexprs["STAGES"] != STAGES
        || spec.constexprs["GROUP_BLOCKS"] != 1
        || spec.num_warps * 32 != threads
        || thread_k < 64
        || !(64..=256).contains(&thread_n)
        || threads < 128
    {
        return Err(ExecutorError::Manifest(format!(
            "invalid Marlin config for {}",
            spec.name
        )));
    }
    let cache = kernel_cache_size(thread_k, thread_n);
    if cache != spec.shared_memory_bytes || cache as i32 > max_shared {
        return Err(ExecutorError::Manifest(format!(
            "wrong Marlin shared-memory size for {}",
            spec.name
        )));
    }
    Ok(())
}

fn kernel_cache_size(thread_k: u32, thread_n: u32) -> u32 {
    let tb_groups = thread_k.div_ceil(GROUP_SIZE);
    let sh_b = STAGES * (thread_k * thread_n / 8) * 4;
    let sh_a = STAGES * 16 * thread_k * 2;
    let sh_red = 16 * (thread_n + 8) * 2;
    let sh_bias = thread_n * 2;
    let tmp = sh_b.max(sh_red).max(sh_b.min(sh_red) + sh_bias);
    let sh_s = tb_groups * thread_n * 2 * STAGES;
    let block_meta = 16 * 16;
    tmp + sh_a + sh_s + block_meta
}

fn validate_abi(spec: &KernelSpec, model: &QwenModelSpec) -> Result<(), ExecutorError> {
    let expected: &[(&str, &str)] = if GEMM_NAMES.contains(&spec.name.as_str()) {
        GEMM_ARGS
    } else {
        match spec.name.as_str() {
            "marlin_repack_nvfp4" => REPACK_ARGS,
            "marlin_zero_i32" => &[("values", "*i32"), ("count", "i32")],
            "marlin_nvfp4_scale_reduce" => {
                &[("scales", "*u8"), ("max_scaled", "*u32"), ("count", "i32")]
            }
            "marlin_nvfp4_process_scales" => PROCESS_SCALES_ARGS,
            "marlin_nvfp4_process_global_scales" => &[
                ("input", "*fp32"),
                ("output", "*fp32"),
                ("max_scaled", "*u32"),
                ("experts", "i32"),
                ("input_stride", "i32"),
            ],
            "marlin_moe_align8" | "marlin_moe_align8_warp" | ALIGN_CHUNK256_KERNEL => &[
                ("topk_ids", "*i32"),
                ("sorted_token_ids", "*i32"),
                ("expert_ids", "*i32"),
                ("total_tokens_post_pad", "*i32"),
                ("tokens", "i32"),
                ("max_num_tokens_padded", "i32"),
                ("max_num_m_blocks", "i32"),
            ],
            _ => {
                return Err(ExecutorError::Manifest(format!(
                    "unknown Marlin kernel {}",
                    spec.name
                )));
            }
        }
    };
    if !has_arguments(spec, expected) {
        return Err(ExecutorError::KernelArgumentMismatch(spec.name.clone()));
    }
    if matches!(
        spec.name.as_str(),
        "marlin_moe_align8" | "marlin_moe_align8_warp" | ALIGN_CHUNK256_KERNEL
    ) {
        if let Some(&e) = spec.constexprs.get("EXPERTS")
            && e != model.experts as u32
        {
            return Err(ExecutorError::Manifest(format!(
                "{}: expected EXPERTS={}, got {e}",
                spec.name, model.experts
            )));
        }
        if let Some(&k) = spec.constexprs.get("TOPK")
            && k != model.top_k as u32
        {
            return Err(ExecutorError::Manifest(format!(
                "{}: expected TOPK={}, got {k}",
                spec.name, model.top_k
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const MODEL: QwenModelSpec = QwenModelSpec::QWEN38_FLASH_NEXT;

    fn device_bytes(max_flat_rows: usize, max_block_size: u32, fused_swiglu: bool) -> usize {
        MarlinBackend::device_bytes_for_model(
            MODEL,
            74,
            max_flat_rows,
            max_block_size,
            fused_swiglu,
        )
    }

    #[test]
    fn cache_sizes_match_vllm_formula() {
        assert_eq!(kernel_cache_size(128, 128), 57_600);
        assert_eq!(kernel_cache_size(64, 128), 28_928);
        assert_eq!(kernel_cache_size(128, 64), 37_120);
    }

    #[test]
    fn maximum_workspace_shapes_cover_all_80_rows() {
        assert_eq!(MODEL.marlin_max_tokens_padded(80, 8), 4_384);
        assert_eq!(MODEL.marlin_max_m_blocks(80, 8), 548);
        assert_eq!(c_tmp_elements(MODEL, 74, 4_384, 8), 1_212_416);
        assert_eq!(c_tmp_elements(MODEL, 74, 4_384, 16), 1_212_416);
        assert_eq!(c_tmp_elements(MODEL, 74, 4_384, 32), 74 * 4 * 32 * 256);
        assert_eq!(c_tmp_elements(MODEL, 74, 4_384, 64), 74 * 4 * 64 * 256);
    }

    #[test]
    fn workspace_scales_for_large_prefill_chunks_with_zero_default_delta() {
        assert_eq!(MODEL.marlin_max_pairs(80), 800);
        assert_eq!(MODEL.marlin_max_pairs(160), 1_600);
        assert_eq!(MODEL.marlin_max_pairs(256), 2_560);
        assert_eq!(MODEL.marlin_max_pairs(2048), 20_480);
        assert_eq!(MODEL.marlin_max_pairs(3072), 30_720);
        assert_eq!(MODEL.marlin_max_pairs(4096), 40_960);
        assert_eq!(MODEL.marlin_max_tokens_padded(160, 8), 5_184);
        assert_eq!(MODEL.marlin_max_m_blocks(160, 8), 648);
        assert_eq!(MODEL.marlin_max_tokens_padded(256, 8), 6_144);
        assert_eq!(MODEL.marlin_max_m_blocks(256, 8), 768);
        assert_eq!(MODEL.marlin_max_tokens_padded(512, 16), 5_120 + 512 * 15);
        assert_eq!(MODEL.marlin_max_tokens_padded(1024, 32), 10_240 + 512 * 31);
        assert_eq!(MODEL.marlin_max_tokens_padded(2048, 64), 20_480 + 512 * 63);
        assert_eq!(
            MODEL.marlin_max_m_blocks(2048, 64),
            (20_480 + 512 * 63) / 64
        );
        assert_eq!(MODEL.marlin_max_tokens_padded(3072, 32), 30_720 + 512 * 31);
        assert_eq!(
            MODEL.marlin_max_m_blocks(3072, 32),
            (30_720 + 512 * 31) / 32
        );
        assert_eq!(MODEL.marlin_max_tokens_padded(4096, 64), 40_960 + 512 * 63);
        assert_eq!(
            MODEL.marlin_max_m_blocks(4096, 64),
            (40_960 + 512 * 63) / 64
        );
        let default_bytes = device_bytes(80, 8, false);
        let expected_default = 74 * 4 * 4 + 1_212_416 * 4 + 4 + 800 * 1280 * 2;
        assert_eq!(default_bytes, expected_default);
        assert_eq!(
            device_bytes(2048, 64, false),
            74 * 4 * 4 + (74 * 4 * 64 * 256) * 4 + 4 + 20_480 * 1280 * 2
        );
        assert_eq!(
            device_bytes(3072, 32, false),
            74 * 4 * 4 + (74 * 4 * 32 * 256) * 4 + 4 + 30_720 * 1280 * 2
        );
        assert_eq!(
            device_bytes(4096, 64, false),
            74 * 4 * 4 + (74 * 4 * 64 * 256) * 4 + 4 + 40_960 * 1280 * 2
        );
        assert_eq!(
            device_bytes(160, 8, false) - default_bytes,
            (1_600 - 800) * 1280 * 2
        );
        assert_eq!(
            device_bytes(256, 8, false) - default_bytes,
            (2_560 - 800) * 1280 * 2
        );
        // Wave Q13: fused SwiGLU omits gate_up buffer (0 B delta when OFF; exact 50 MiB at 2048, 100 MiB at 4096).
        assert_eq!(
            device_bytes(2048, 64, false) - device_bytes(2048, 64, true),
            20_480 * 1280 * 2
        );
        assert_eq!(20_480 * 1280 * 2, 50 * 1024 * 1024);
        assert_eq!(
            device_bytes(4096, 64, false) - device_bytes(4096, 64, true),
            40_960 * 1280 * 2
        );
        assert_eq!(40_960 * 1280 * 2, 100 * 1024 * 1024);
    }

    #[test]
    fn hybrid_extra_bytes_accounts_for_dual_global_scales() {
        let single = MODEL.marlin_hybrid_layer_extra_bytes(false);
        assert_eq!(single, 1_415_577_600 + 2 * 512 * 4);
        assert_eq!(
            MODEL.marlin_hybrid_layer_extra_bytes(true) - single,
            2 * 512 * 4
        );
    }

    #[test]
    fn sm86_max_shared_memory_validates_all_marlin_moe_gemms() {
        const SM86_MAX_SHARED: i32 = 101_376;
        for (name, tk, tn, threads, shared) in [
            ("marlin_nvfp4_m8_k128_n128_t256", 128, 128, 256, 57_600),
            ("marlin_nvfp4_m8_k64_n128_t128", 64, 128, 128, 28_928),
            ("marlin_nvfp4_m8_k128_n64_t128", 128, 64, 128, 37_120),
        ] {
            let mut constexprs = std::collections::BTreeMap::new();
            constexprs.insert("MOE_BLOCK_SIZE".to_owned(), 8);
            constexprs.insert("THREAD_K".to_owned(), tk);
            constexprs.insert("THREAD_N".to_owned(), tn);
            constexprs.insert("THREADS".to_owned(), threads);
            constexprs.insert("STAGES".to_owned(), 4);
            constexprs.insert("GROUP_BLOCKS".to_owned(), 1);
            let spec = KernelSpec {
                name: name.to_owned(),
                entry_symbol: name.to_owned(),
                arguments: Vec::new(),
                grid: super::super::grid::Grid::parse("(1, 1, 1)").unwrap(),
                cubin: "marlin_moe.cubin".to_owned(),
                sha256: [0; 32],
                num_warps: threads / 32,
                shared_memory_bytes: shared,
                variants: Vec::new(),
                constexprs,
            };
            validate_gemm_config(&spec, SM86_MAX_SHARED - 512).unwrap();
        }
    }

    #[test]
    fn dense_nvfp4_repacker_loads_independently_of_moe_expert_count() {
        use crate::cuda::ffi::mock;
        use crate::executor::cuda_pack_test::{TempDir, entry, write_pack};
        use serde_json::json;

        mock::reset();
        let dir = TempDir::new("marlin_dense_repacker");
        let kernel = |name, arguments| entry(name, arguments, "(1, 1, 1)", 8, json!({}));
        let mut repack = kernel("marlin_repack_nvfp4", REPACK_ARGS);
        repack["shared_memory_bytes"] = json!(4096);
        let mut global_scales = kernel(
            "marlin_nvfp4_process_global_scales",
            &[
                ("input", "*fp32"),
                ("output", "*fp32"),
                ("max_scaled", "*u32"),
                ("experts", "i32"),
                ("input_stride", "i32"),
            ],
        );
        global_scales["constexprs"][DUAL_W13_GLOBAL_SCALE_KEY] = json!(1);
        let mut align = kernel(
            "marlin_moe_align8",
            &[
                ("topk_ids", "*i32"),
                ("sorted_token_ids", "*i32"),
                ("expert_ids", "*i32"),
                ("total_tokens_post_pad", "*i32"),
                ("tokens", "i32"),
                ("max_num_tokens_padded", "i32"),
                ("max_num_m_blocks", "i32"),
            ],
        );
        align["constexprs"] = json!({"EXPERTS": 256, "TOPK": 8});
        write_pack(
            &dir.0,
            "repack.cubin",
            [
                repack,
                kernel("marlin_zero_i32", &[("values", "*i32"), ("count", "i32")]),
                kernel(
                    "marlin_nvfp4_scale_reduce",
                    &[("scales", "*u8"), ("max_scaled", "*u32"), ("count", "i32")],
                ),
                kernel("marlin_nvfp4_process_scales", PROCESS_SCALES_ARGS),
                global_scales,
                align,
            ],
        );

        let ctx = Context::with_driver(mock::driver(), 0).unwrap();
        let stream = ctx.stream().unwrap();
        let repacker = MarlinNvfp4Repacker::load(&ctx, &stream, &dir.0).unwrap();
        assert!(repacker.has_dual_w13_global_scale());

        let w = ctx.allocate::<u8>(128 * (64 / 2)).unwrap();
        let s = ctx.allocate::<u8>(128 * (64 / 16)).unwrap();
        let (wo, so, gso) = repacker.repack_single(&stream, &w, &s, 0.01, 128, 64).unwrap();
        assert_eq!(wo.len(), w.len());
        assert_eq!(so.len(), s.len());
        assert_eq!(gso.len(), 2);
    }
}
