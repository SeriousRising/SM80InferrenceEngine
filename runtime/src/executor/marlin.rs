use std::collections::HashMap;
use std::path::Path;

use crate::cuda::{Context, DeviceBuffer, Function, KernelArg, LaunchConfig, Stream};

use super::manifest::{KernelManifest, KernelSpec};
use super::{ExecutorError, MoeAlign, QwenModelSpec, TensorBuffer};

#[cfg(test)]
pub(crate) const EXPERTS: usize = 512;
pub(crate) const MAX_PAIRS: usize = 800;
#[cfg(test)]
pub(crate) const MAX_TOKENS_PADDED: usize = MAX_PAIRS + EXPERTS * 7;
#[cfg(test)]
pub(crate) const MAX_M_BLOCKS: usize = MAX_TOKENS_PADDED / 8;
pub(crate) const ALIGN_CHUNK256_KERNEL: &str = "marlin_moe_align8_chunk256";
pub(crate) use super::manifest::DUAL_W13_GLOBAL_SCALE_KEY;
#[cfg(test)]
pub(crate) const REPACK_PEAK_BYTES: usize = 1_415_577_600;

#[cfg(test)]
pub(crate) const fn max_pairs_for(max_flat_rows: usize) -> usize {
    max_flat_rows * 10
}

#[cfg(test)]
pub(crate) const fn max_tokens_padded_for_block(max_flat_rows: usize, block_size: usize) -> usize {
    max_pairs_for(max_flat_rows) + EXPERTS * (block_size - 1)
}

#[cfg(test)]
pub(crate) const fn max_m_blocks_for_block(max_flat_rows: usize, block_size: usize) -> usize {
    max_tokens_padded_for_block(max_flat_rows, block_size) / block_size
}

#[cfg(test)]
pub(crate) const fn max_tokens_padded_for(max_flat_rows: usize) -> usize {
    max_tokens_padded_for_block(max_flat_rows, 8)
}

#[cfg(test)]
pub(crate) const fn max_m_blocks_for(max_flat_rows: usize) -> usize {
    max_m_blocks_for_block(max_flat_rows, 8)
}
/// Extra resident bytes per layer when the hybrid backend keeps the
/// ModelOpt originals next to the repacked copies: repacked weights and
/// scales are byte-identical in size to the originals (together
/// `REPACK_PEAK_BYTES`), plus one FP32 global-scale vector per projection
/// (`2 * EXPERTS * 4` on legacy single-scale packs, `4 * EXPERTS * 4` on
/// dual-scale `[E, 2]` packs).
#[cfg(test)]
pub(crate) const HYBRID_LAYER_EXTRA_BYTES: usize = REPACK_PEAK_BYTES + 2 * EXPERTS * 4;

#[cfg(test)]
pub(crate) const fn hybrid_layer_extra_bytes(dual_w13_global_scale: bool) -> usize {
    HYBRID_LAYER_EXTRA_BYTES
        + if dual_w13_global_scale {
            2 * EXPERTS * 4
        } else {
            0
        }
}

pub(crate) fn parse_dual_w13_global_scale(spec: &KernelSpec) -> Result<bool, ExecutorError> {
    spec.dual_w13_global_scale()
}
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

struct GemmConfig {
    spec: KernelSpec,
    registers: i32,
}

pub(crate) struct MarlinBackend<'ctx> {
    model: QwenModelSpec,
    context: &'ctx Context,
    gemms: Vec<GemmConfig>,
    preprocess_specs: HashMap<String, KernelSpec>,
    functions: HashMap<String, Function<'ctx>>,
    sms: i32,
    max_shared: i32,
    max_flat_rows: usize,
    dual_w13_global_scale: bool,
    locks: DeviceBuffer<'ctx, i32>,
    c_tmp: DeviceBuffer<'ctx, f32>,
    scale_max: DeviceBuffer<'ctx, u32>,
    gate_up: Option<DeviceBuffer<'ctx, u16>>,
}

pub(crate) struct MarlinLaunch<'a, 'ctx> {
    pub spec: &'a KernelSpec,
    pub function: &'a Function<'ctx>,
    pub grid: u32,
    pub shared_memory: u32,
}

impl<'ctx> MarlinBackend<'ctx> {
    #[cfg(test)]
    pub fn device_bytes(sms: i32, max_flat_rows: usize, max_block_size: u32) -> usize {
        Self::device_bytes_for(sms, max_flat_rows, max_block_size, false)
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub fn device_bytes_for(
        sms: i32,
        max_flat_rows: usize,
        max_block_size: u32,
        fused_swiglu: bool,
    ) -> usize {
        Self::device_bytes_for_model(
            QwenModelSpec::QWEN38_FLASH_NEXT,
            sms,
            max_flat_rows,
            max_block_size,
            fused_swiglu,
        )
    }

    pub fn device_bytes_for_model(
        model: QwenModelSpec,
        sms: i32,
        max_flat_rows: usize,
        max_block_size: u32,
        fused_swiglu: bool,
    ) -> usize {
        let locks = sms as usize * 4 * 4;
        let c_tmp = c_tmp_elements_for(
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
        let path = directory.join("manifest.json");
        let text = std::fs::read_to_string(&path).map_err(|source| ExecutorError::Io {
            path: path.clone(),
            source,
        })?;
        let manifest = KernelManifest::parse_any(&text)?;
        manifest.validate_device(&ctx.device_info())?;
        let mut specs = HashMap::new();
        for spec in manifest.kernels {
            validate_abi(&spec, &model)?;
            specs.insert(spec.name.clone(), spec);
        }
        for name in GEMM_NAMES.iter().chain(&PREPROCESS_NAMES) {
            if !specs.contains_key(*name) {
                return Err(ExecutorError::Manifest(format!(
                    "Marlin kernel set is missing {name}"
                )));
            }
        }
        if align == MoeAlign::Warp && !specs.contains_key(align.kernel()) {
            return Err(ExecutorError::Manifest(
                "--moe-align warp needs a rebuilt marlin_moe kernel set".to_owned(),
            ));
        }
        let optional = usize::from(specs.contains_key("marlin_moe_align8_warp"))
            + usize::from(specs.contains_key(ALIGN_CHUNK256_KERNEL));
        if specs.len() != GEMM_NAMES.len() + PREPROCESS_NAMES.len() + optional {
            return Err(ExecutorError::Manifest(
                "Marlin kernel set has unexpected entries".to_owned(),
            ));
        }
        let dual_w13_global_scale =
            parse_dual_w13_global_scale(&specs["marlin_nvfp4_process_global_scales"])?;
        for name in GEMM_NAMES {
            if parse_dual_w13_global_scale(&specs[name])? != dual_w13_global_scale {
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
        let images = super::manifest::verify_cubins(directory, specs.values())?;
        let mut modules = HashMap::new();
        for spec in specs.values() {
            if !modules.contains_key(&spec.cubin) {
                modules.insert(spec.cubin.clone(), ctx.load_module(&images[&spec.cubin].0)?);
            }
            let function = modules[&spec.cubin].get_function(&spec.entry_symbol)?;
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
            context: ctx,
            gemms,
            preprocess_specs,
            functions,
            sms,
            max_shared,
            max_flat_rows,
            dual_w13_global_scale,
            locks: ctx.allocate(sms as usize * 4)?,
            c_tmp: ctx.allocate(c_tmp_elements_for(
                model,
                sms,
                model.marlin_max_tokens_padded(max_flat_rows, max_block_size as usize),
                max_block_size,
            ))?,
            scale_max: ctx.allocate(1)?,
            gate_up: if fused_swiglu {
                None
            } else {
                Some(ctx.allocate(model.marlin_max_pairs(max_flat_rows) * model.moe_gate_up_n())?)
            },
        };
        backend.launch_zero(stream, &backend.locks)?;
        backend.launch_zero(stream, &backend.scale_max)?;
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
            if work < self.sms as u32 * allow {
                allow = (work / self.sms as u32).max(1);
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
                    function: &self.functions[&config.spec.name],
                    grid: self.sms as u32 * allow,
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
        self.preprocess_specs.contains_key(ALIGN_CHUNK256_KERNEL)
    }

    pub fn has_dual_w13_global_scale(&self) -> bool {
        self.dual_w13_global_scale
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
            .and_then(|spec| parse_dual_w13_global_scale(spec).ok())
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
        self.launch_preprocess(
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
        self.launch_preprocess(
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
        &self.c_tmp
    }

    pub fn locks_buffer(&self) -> &DeviceBuffer<'ctx, i32> {
        &self.locks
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
        interleaved_w13: Option<&super::marlin_fast::MarlinFastBackend<'ctx>>,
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
            let groups = size_k / 16;
            let weight_out = self.context.allocate(weight.len())?;
            let scales_out = self.context.allocate(scales.len())?;
            let experts = self.model.experts;
            let global_elements = if self.dual_w13_global_scale {
                2 * experts
            } else {
                experts
            };
            let globals_out = self.context.allocate(global_elements)?;
            let weight_words = size_n * size_k / 8;
            let fast_interleaved = match projection {
                Projection::GateUp => interleaved_w13,
                Projection::Down => None,
            };

            if let Some(fast) = fast_interleaved {
                fast.launch_repack_nvfp4_interleaved(
                    stream,
                    self.sms,
                    experts,
                    &weight,
                    &weight_out,
                    size_k,
                    size_n,
                    weight_words,
                )?;
            } else {
                self.launch_preprocess(
                    stream,
                    "marlin_repack_nvfp4",
                    LaunchConfig::new([self.sms as u32, experts as u32, 1], [256, 1, 1], 4096),
                    &[
                        weight.as_arg(),
                        weight_out.as_arg(),
                        (size_k as i32).into(),
                        (size_n as i32).into(),
                        (weight_words as i32).into(),
                        (weight_words as i32).into(),
                    ],
                )?;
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
            if let Some(fast) = fast_interleaved {
                fast.launch_process_scales_interleaved(
                    stream,
                    experts,
                    &scales,
                    &scales_out,
                    &self.scale_max,
                    groups,
                    size_n,
                )?;
            } else {
                self.launch_preprocess(
                    stream,
                    "marlin_nvfp4_process_scales",
                    LaunchConfig::new(
                        [(groups * size_n).div_ceil(256) as u32, experts as u32, 1],
                        [256, 1, 1],
                        0,
                    ),
                    &[
                        scales.as_arg(),
                        scales_out.as_arg(),
                        self.scale_max.as_arg(),
                        (groups as i32).into(),
                        (size_n as i32).into(),
                    ],
                )?;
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
                    (projection.global_stride() as i32).into(),
                ],
            )?;
            stream.synchronize()?;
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
        if arguments.len() != spec.arguments.len() {
            return Err(ExecutorError::KernelArgumentMismatch(name.to_owned()));
        }
        stream.launch(&self.functions[name], config, arguments)?;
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

/// Lightweight model-agnostic NVFP4 repacker + `m8` Stream-K workspace (`locks`, `c_tmp`)
/// loaded from a `marlin_moe` kernel pack for dense 1-expert NVFP4 MLPs (`Qwen3.8-27B`).
///
/// Ignores MoE alignment kernels (`marlin_moe_align8*`) so it works identically with any
/// `marlin_moe` pack regardless of whether it was compiled for 256 or 512 experts.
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
    pub fn load(
        ctx: &'ctx Context,
        stream: &Stream<'ctx>,
        directory: &Path,
    ) -> Result<Self, ExecutorError> {
        let path = directory.join("manifest.json");
        let text = std::fs::read_to_string(&path).map_err(|source| ExecutorError::Io {
            path: path.clone(),
            source,
        })?;
        let manifest = KernelManifest::parse_any(&text)?;
        manifest.validate_device(&ctx.device_info())?;

        let mut preprocess_specs = HashMap::new();
        for spec in manifest.kernels {
            if !NVFP4_REPACK_PREPROCESS_NAMES.contains(&spec.name.as_str()) {
                continue;
            }
            validate_abi(&spec, &QwenModelSpec::QWEN38_FLASH_NEXT)?;
            if preprocess_specs.insert(spec.name.clone(), spec).is_some() {
                return Err(ExecutorError::Manifest(
                    "Marlin NVFP4 repack kernel set has duplicate entries".to_owned(),
                ));
            }
        }
        for name in NVFP4_REPACK_PREPROCESS_NAMES {
            if !preprocess_specs.contains_key(name) {
                return Err(ExecutorError::Manifest(format!(
                    "Marlin NVFP4 repack kernel set is missing {name}"
                )));
            }
        }
        let dual_w13_global_scale =
            parse_dual_w13_global_scale(&preprocess_specs["marlin_nvfp4_process_global_scales"])?;

        let sms = ctx.multi_processor_count()?;
        if sms <= 0 {
            return Err(ExecutorError::Manifest(
                "invalid SM device attribute for Marlin NVFP4 repacker".to_owned(),
            ));
        }

        let images = super::manifest::verify_cubins(directory, preprocess_specs.values())?;
        let mut modules = HashMap::new();
        let mut functions = HashMap::new();
        for spec in preprocess_specs.values() {
            if !modules.contains_key(&spec.cubin) {
                modules.insert(spec.cubin.clone(), ctx.load_module(&images[&spec.cubin].0)?);
            }
            let function = modules[&spec.cubin].get_function(&spec.entry_symbol)?;
            functions.insert(spec.name.clone(), function);
        }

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
        let groups = size_k / 16;
        let weight_words = size_n * size_k / 8;
        let weight_out = self.context.allocate::<u8>(weight.len())?;
        let scales_out = self.context.allocate::<u8>(scales.len())?;
        let globals_in = self.context.allocate::<f32>(1)?;
        stream.copy_from_host_slice_at_async(&[dequant_global_scale], &globals_in, 0)?;
        let global_elems = if self.dual_w13_global_scale { 2 } else { 1 };
        let globals_out = self.context.allocate::<f32>(global_elems)?;

        self.launch_preprocess(
            stream,
            "marlin_repack_nvfp4",
            LaunchConfig::new([self.sms as u32, 1, 1], [256, 1, 1], 4096),
            &[
                weight.as_arg(),
                weight_out.as_arg(),
                (size_k as i32).into(),
                (size_n as i32).into(),
                (weight_words as i32).into(),
                (weight_words as i32).into(),
            ],
        )?;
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
        self.launch_preprocess(
            stream,
            "marlin_nvfp4_process_scales",
            LaunchConfig::new([(groups * size_n).div_ceil(256) as u32, 1, 1], [256, 1, 1], 0),
            &[
                scales.as_arg(),
                scales_out.as_arg(),
                self.scale_max.as_arg(),
                (groups as i32).into(),
                (size_n as i32).into(),
            ],
        )?;
        self.launch_preprocess(
            stream,
            "marlin_nvfp4_process_global_scales",
            LaunchConfig::one_dimensional(1, 256),
            &[
                globals_in.as_arg(),
                globals_out.as_arg(),
                self.scale_max.as_arg(),
                1i32.into(),
                1i32.into(),
            ],
        )?;
        stream.synchronize()?;
        Ok((weight_out, scales_out, globals_out))
    }

    /// Concatenates `gate_proj` and `up_proj` (`[inter, hidden]` each) and repacks them into
    /// half-interleaved `[g0, u0, g1, u1, ...]` Marlin NVFP4 layout for fused `SwiGLU` GEMM.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn repack_gate_up_interleaved(
        &self,
        stream: &Stream<'ctx>,
        fast: &super::marlin_fast::MarlinFastBackend<'ctx>,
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
        let groups = hidden / 16;
        let weight_words = size_n * hidden / 8;

        let w13_in = self.context.allocate::<u8>(2 * w_half)?;
        stream.copy_device_range(gate_w, 0, &w13_in, 0, w_half)?;
        stream.copy_device_range(up_w, 0, &w13_in, w_half, w_half)?;

        let s13_in = self.context.allocate::<u8>(2 * s_half)?;
        stream.copy_device_range(gate_s, 0, &s13_in, 0, s_half)?;
        stream.copy_device_range(up_s, 0, &s13_in, s_half, s_half)?;

        let weight_out = self.context.allocate::<u8>(2 * w_half)?;
        let scales_out = self.context.allocate::<u8>(2 * s_half)?;
        let globals_in = self.context.allocate::<f32>(2)?;
        stream.copy_from_host_slice_at_async(&[gate_gs, up_gs], &globals_in, 0)?;
        let global_elems = if self.dual_w13_global_scale { 2 } else { 1 };
        let globals_out = self.context.allocate::<f32>(global_elems)?;

        fast.launch_repack_nvfp4_interleaved(
            stream,
            self.sms,
            1,
            &w13_in,
            &weight_out,
            hidden,
            size_n,
            weight_words,
        )?;
        self.launch_zero(stream, &self.scale_max)?;
        self.launch_preprocess(
            stream,
            "marlin_nvfp4_scale_reduce",
            LaunchConfig::one_dimensional(s13_in.len().div_ceil(256) as u32, 256),
            &[
                s13_in.as_arg(),
                self.scale_max.as_arg(),
                (s13_in.len() as i32).into(),
            ],
        )?;
        fast.launch_process_scales_interleaved(
            stream,
            1,
            &s13_in,
            &scales_out,
            &self.scale_max,
            groups,
            size_n,
        )?;
        let input_stride = if self.dual_w13_global_scale { 2i32 } else { 1i32 };
        self.launch_preprocess(
            stream,
            "marlin_nvfp4_process_global_scales",
            LaunchConfig::one_dimensional(1, 256),
            &[
                globals_in.as_arg(),
                globals_out.as_arg(),
                self.scale_max.as_arg(),
                1i32.into(),
                input_stride.into(),
            ],
        )?;
        stream.synchronize()?;
        Ok((weight_out, scales_out, globals_out))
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
        if arguments.len() != spec.arguments.len() {
            return Err(ExecutorError::KernelArgumentMismatch(name.to_owned()));
        }
        stream.launch(&self.functions[name], config, arguments)?;
        Ok(())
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

#[cfg(test)]
fn c_tmp_elements(sms: i32, max_tokens_padded: usize, max_block_size: u32) -> usize {
    c_tmp_elements_for(
        QwenModelSpec::QWEN38_FLASH_NEXT,
        sms,
        max_tokens_padded,
        max_block_size,
    )
}

fn c_tmp_elements_for(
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

fn share_f32<'ctx>(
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
    let cache = kernel_cache_size(thread_k, thread_n, threads);
    if cache != spec.shared_memory_bytes || cache as i32 > max_shared {
        return Err(ExecutorError::Manifest(format!(
            "wrong Marlin shared-memory size for {}",
            spec.name
        )));
    }
    Ok(())
}

fn kernel_cache_size(thread_k: u32, thread_n: u32, _threads: u32) -> u32 {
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
        &[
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
        ]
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
    let actual: Vec<_> = spec
        .arguments
        .iter()
        .map(|argument| (argument.name.as_str(), argument.argument_type.as_str()))
        .collect();
    if actual != expected {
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

    #[test]
    fn cache_sizes_match_vllm_formula() {
        assert_eq!(kernel_cache_size(128, 128, 256), 57_600);
        assert_eq!(kernel_cache_size(64, 128, 128), 28_928);
        assert_eq!(kernel_cache_size(128, 64, 128), 37_120);
    }

    #[test]
    fn maximum_workspace_shapes_cover_all_80_rows() {
        assert_eq!(MAX_TOKENS_PADDED, 4_384);
        assert_eq!(MAX_M_BLOCKS, 548);
        assert_eq!(max_tokens_padded_for(80), MAX_TOKENS_PADDED);
        assert_eq!(max_m_blocks_for(80), MAX_M_BLOCKS);
        assert_eq!(c_tmp_elements(74, MAX_TOKENS_PADDED, 8), 1_212_416);
        assert_eq!(c_tmp_elements(74, MAX_TOKENS_PADDED, 16), 1_212_416);
        assert_eq!(c_tmp_elements(74, MAX_TOKENS_PADDED, 32), 74 * 4 * 32 * 256);
        assert_eq!(c_tmp_elements(74, MAX_TOKENS_PADDED, 64), 74 * 4 * 64 * 256);
        assert_eq!(REPACK_PEAK_BYTES, 1_415_577_600);
    }

    #[test]
    fn workspace_scales_for_large_prefill_chunks_with_zero_default_delta() {
        assert_eq!(max_pairs_for(80), 800);
        assert_eq!(max_pairs_for(160), 1_600);
        assert_eq!(max_pairs_for(256), 2_560);
        assert_eq!(max_pairs_for(2048), 20_480);
        assert_eq!(max_pairs_for(3072), 30_720);
        assert_eq!(max_pairs_for(4096), 40_960);
        assert_eq!(max_tokens_padded_for(160), 5_184);
        assert_eq!(max_m_blocks_for(160), 648);
        assert_eq!(max_tokens_padded_for(256), 6_144);
        assert_eq!(max_m_blocks_for(256), 768);
        assert_eq!(max_tokens_padded_for_block(512, 16), 5_120 + 512 * 15);
        assert_eq!(max_tokens_padded_for_block(1024, 32), 10_240 + 512 * 31);
        assert_eq!(max_tokens_padded_for_block(2048, 64), 20_480 + 512 * 63);
        assert_eq!(max_m_blocks_for_block(2048, 64), (20_480 + 512 * 63) / 64);
        assert_eq!(max_tokens_padded_for_block(3072, 32), 30_720 + 512 * 31);
        assert_eq!(max_m_blocks_for_block(3072, 32), (30_720 + 512 * 31) / 32);
        assert_eq!(max_tokens_padded_for_block(4096, 64), 40_960 + 512 * 63);
        assert_eq!(max_m_blocks_for_block(4096, 64), (40_960 + 512 * 63) / 64);
        let default_bytes = MarlinBackend::device_bytes(74, 80, 8);
        let expected_default = 74 * 4 * 4 + 1_212_416 * 4 + 4 + 800 * 1280 * 2;
        assert_eq!(default_bytes, expected_default);
        assert_eq!(
            MarlinBackend::device_bytes(74, 2048, 64),
            74 * 4 * 4 + (74 * 4 * 64 * 256) * 4 + 4 + 20_480 * 1280 * 2
        );
        assert_eq!(
            MarlinBackend::device_bytes(74, 3072, 32),
            74 * 4 * 4 + (74 * 4 * 32 * 256) * 4 + 4 + 30_720 * 1280 * 2
        );
        assert_eq!(
            MarlinBackend::device_bytes(74, 4096, 64),
            74 * 4 * 4 + (74 * 4 * 64 * 256) * 4 + 4 + 40_960 * 1280 * 2
        );
        assert_eq!(
            MarlinBackend::device_bytes(74, 160, 8) - default_bytes,
            (1_600 - 800) * 1280 * 2
        );
        assert_eq!(
            MarlinBackend::device_bytes(74, 256, 8) - default_bytes,
            (2_560 - 800) * 1280 * 2
        );
        // Wave Q13: fused SwiGLU omits gate_up buffer (0 B delta when OFF; exact 50 MiB at 2048, 100 MiB at 4096).
        assert_eq!(
            MarlinBackend::device_bytes_for(74, 80, 8, false),
            default_bytes
        );
        assert_eq!(
            MarlinBackend::device_bytes(74, 2048, 64)
                - MarlinBackend::device_bytes_for(74, 2048, 64, true),
            20_480 * 1280 * 2
        );
        assert_eq!(20_480 * 1280 * 2, 50 * 1024 * 1024);
        assert_eq!(
            MarlinBackend::device_bytes(74, 4096, 64)
                - MarlinBackend::device_bytes_for(74, 4096, 64, true),
            40_960 * 1280 * 2
        );
        assert_eq!(40_960 * 1280 * 2, 100 * 1024 * 1024);
    }

    #[test]
    fn hybrid_extra_bytes_accounts_for_dual_global_scales() {
        assert_eq!(hybrid_layer_extra_bytes(false), HYBRID_LAYER_EXTRA_BYTES);
        assert_eq!(
            hybrid_layer_extra_bytes(true) - hybrid_layer_extra_bytes(false),
            2 * EXPERTS * 4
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
        use crate::execution_package::sha256;

        mock::reset();
        let dir = crate::executor::cuda_pack_test::TempDir::new("marlin_dense_repacker");
        let cubin = b"mock repack cubin";
        std::fs::write(dir.0.join("repack.cubin"), cubin).unwrap();
        let digest = sha256(cubin).hex();
        let manifest = format!(
            r#"{{
  "format": "sm80-cuda-kernels/v1",
  "target": {{"backend": "cuda", "architecture": 80, "warp_size": 32}},
  "kernels": [
    {{"name": "marlin_repack_nvfp4", "entry_symbol": "marlin_repack_nvfp4", "arguments": [{{"name": "input", "type": "*u8"}}, {{"name": "output", "type": "*u8"}}, {{"name": "size_k", "type": "i32"}}, {{"name": "size_n", "type": "i32"}}, {{"name": "input_expert_stride", "type": "i32"}}, {{"name": "output_expert_stride", "type": "i32"}}], "hidden_arguments": [], "constexprs": {{}}, "num_warps": 8, "num_stages": 4, "shared_memory_bytes": 4096, "grid": "(1, 1, 1)", "cubin": "repack.cubin", "sha256": "{digest}"}},
    {{"name": "marlin_zero_i32", "entry_symbol": "marlin_zero_i32", "arguments": [{{"name": "values", "type": "*i32"}}, {{"name": "count", "type": "i32"}}], "hidden_arguments": [], "constexprs": {{}}, "num_warps": 8, "num_stages": 1, "shared_memory_bytes": 0, "grid": "(1, 1, 1)", "cubin": "repack.cubin", "sha256": "{digest}"}},
    {{"name": "marlin_nvfp4_scale_reduce", "entry_symbol": "marlin_nvfp4_scale_reduce", "arguments": [{{"name": "scales", "type": "*u8"}}, {{"name": "max_scaled", "type": "*u32"}}, {{"name": "count", "type": "i32"}}], "hidden_arguments": [], "constexprs": {{}}, "num_warps": 8, "num_stages": 1, "shared_memory_bytes": 0, "grid": "(1, 1, 1)", "cubin": "repack.cubin", "sha256": "{digest}"}},
    {{"name": "marlin_nvfp4_process_scales", "entry_symbol": "marlin_nvfp4_process_scales", "arguments": [{{"name": "input", "type": "*u8"}}, {{"name": "output", "type": "*u8"}}, {{"name": "max_scaled", "type": "*u32"}}, {{"name": "groups", "type": "i32"}}, {{"name": "size_n", "type": "i32"}}], "hidden_arguments": [], "constexprs": {{}}, "num_warps": 8, "num_stages": 1, "shared_memory_bytes": 0, "grid": "(1, 1, 1)", "cubin": "repack.cubin", "sha256": "{digest}"}},
    {{"name": "marlin_nvfp4_process_global_scales", "entry_symbol": "marlin_nvfp4_process_global_scales", "arguments": [{{"name": "input", "type": "*fp32"}}, {{"name": "output", "type": "*fp32"}}, {{"name": "max_scaled", "type": "*u32"}}, {{"name": "experts", "type": "i32"}}, {{"name": "input_stride", "type": "i32"}}], "hidden_arguments": [], "constexprs": {{"dual_w13_global_scale": 1}}, "num_warps": 8, "num_stages": 1, "shared_memory_bytes": 0, "grid": "(1, 1, 1)", "cubin": "repack.cubin", "sha256": "{digest}"}},
    {{"name": "marlin_moe_align8", "entry_symbol": "marlin_moe_align8", "arguments": [{{"name": "topk_ids", "type": "*i32"}}, {{"name": "sorted_token_ids", "type": "*i32"}}, {{"name": "expert_ids", "type": "*i32"}}, {{"name": "total_tokens_post_pad", "type": "*i32"}}, {{"name": "tokens", "type": "i32"}}, {{"name": "max_num_tokens_padded", "type": "i32"}}, {{"name": "max_num_m_blocks", "type": "i32"}}], "hidden_arguments": [], "constexprs": {{"EXPERTS": 256, "TOPK": 8}}, "num_warps": 8, "num_stages": 1, "shared_memory_bytes": 0, "grid": "(1, 1, 1)", "cubin": "repack.cubin", "sha256": "{digest}"}}
  ]
}}"#
        );
        std::fs::write(dir.0.join("manifest.json"), manifest).unwrap();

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
