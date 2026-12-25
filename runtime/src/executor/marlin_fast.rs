//! Opt-in SM80 Marlin NVFP4 MoE fast kernel backend (Unit P11).
//!
//! Built with `tools/build_kernels.py --set marlin_moe_fast` from
//! `kernels/marlin_moe_fast/marlin_moe_fast.cu` (`sm80-cuda-kernels/v1` manifest).
//! Shares `MarlinBackend`'s repacked weights, scales, global scales, `locks`,
//! `c_tmp`, `gate_up`, and alignment kernels — zero extra VRAM and zero extra
//! repack cost.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use crate::cuda::{Context, DeviceBuffer, Function, LaunchConfig, Stream};

use super::grid::Grid;
use super::manifest::{KernelManifest, KernelSpec, VerifiedCubins, verify_cubins};
use super::marlin::{DUAL_W13_GLOBAL_SCALE_KEY, MarlinLaunch, parse_dual_w13_global_scale};
use super::{ExecutorError, QwenModelSpec};

const GROUP_SIZE: u32 = 16;

const LEGACY_KERNEL_COUNT: usize = 7;
pub(crate) const KERNEL_NAMES: [&str; 9] = [
    "marlin_nvfp4_fast_m8_k64_n128_t128_s3",
    "marlin_nvfp4_fast_m8_k128_n128_t256_s3",
    "marlin_nvfp4_fast_m8_k128_n64_t128_s3",
    "marlin_nvfp4_fast_m8_k64_n256_t256_s3",
    "marlin_nvfp4_fast_m8_k64_n256_t128_s3",
    "marlin_nvfp4_fast_m8_k64_n128_t128_s4",
    "marlin_nvfp4_fast_m8_k128_n128_t256_s4",
    "marlin_nvfp4_fast_m16_k64_n256_t128_s3",
    "marlin_nvfp4_fast_m16_k64_n128_t128_s3",
];
pub(crate) const SWIGLU_KERNEL_NAMES: [&str; 4] = [
    "marlin_nvfp4_fast_m8_k64_n128_t128_s3_swiglu",
    "marlin_nvfp4_fast_m8_k64_n256_t128_s3_swiglu",
    "marlin_nvfp4_fast_m16_k64_n256_t128_s3_swiglu",
    "marlin_nvfp4_fast_m16_k64_n128_t128_s3_swiglu",
];

pub(crate) const M32_KERNEL_NAMES: [&str; 2] = [
    "marlin_nvfp4_fast_m32_k64_n128_t128_s3",
    "marlin_nvfp4_fast_m32_k64_n128_t128_s3_swiglu",
];
pub(crate) const M32_N256_KERNEL_NAMES: [&str; 2] = [
    "marlin_nvfp4_fast_m32_k64_n256_t128_s3",
    "marlin_nvfp4_fast_m32_k64_n256_t128_s3_swiglu",
];

pub(crate) const M64_KERNEL_NAMES: [&str; 4] = [
    "marlin_nvfp4_fast_m64_k64_n128_t128_s3",
    "marlin_nvfp4_fast_m64_k64_n256_t256_s3",
    "marlin_nvfp4_fast_m64_k64_n128_t128_s3_swiglu",
    "marlin_nvfp4_fast_m64_k64_n256_t256_s3_swiglu",
];

pub(crate) const M8_DP_KERNEL_NAMES: [&str; 4] = [
    "marlin_nvfp4_fast_m8_k64_n128_t64_s3",
    "marlin_nvfp4_fast_m8_k64_n128_t64_s3_swiglu",
    "marlin_nvfp4_fast_m8_k64_n64_t32_s3",
    "marlin_nvfp4_fast_m8_k64_n64_t32_s3_swiglu",
];

pub(crate) const M8_DP_V2_KERNEL_NAME: &str = "marlin_nvfp4_fast_m8_k128_n128_t128_s3_dp_swiglu";

fn is_dp_kernel_name(name: &str) -> bool {
    M8_DP_KERNEL_NAMES.contains(&name) || name == M8_DP_V2_KERNEL_NAME
}

pub(crate) const REPACK_INTERLEAVED_KERNEL: &str = "marlin_repack_nvfp4_interleaved";
pub(crate) const PROCESS_SCALES_INTERLEAVED_KERNEL: &str =
    "marlin_nvfp4_process_scales_interleaved";
pub(crate) const INTERLEAVED_REPACK_KERNEL_NAMES: [&str; 2] =
    [REPACK_INTERLEAVED_KERNEL, PROCESS_SCALES_INTERLEAVED_KERNEL];

pub(super) fn m64_ctas_per_sm(registers: i32, threads: u32) -> u32 {
    // SM80 allocates registers in units of 256 per warp.
    let registers_per_thread = (registers.max(1) as u32).next_multiple_of(8);
    let register_limit = 65_536 / (registers_per_thread * threads);
    // Keep the M64 Split-K launch to two N128 CTAs or one N256 CTA per SM.
    register_limit.min(256 / threads)
}

struct FastGemmConfig {
    spec: KernelSpec,
    registers: i32,
}

pub(super) struct PreparedMarlinFast {
    specs: Vec<KernelSpec>,
    repack_specs: Vec<KernelSpec>,
    images: VerifiedCubins,
    max_shared: i32,
    forced_config: Option<String>,
    dual_w13_global_scale: bool,
}

pub(crate) struct MarlinFastBackend<'ctx> {
    model: QwenModelSpec,
    gemms: Vec<FastGemmConfig>,
    repack_specs: HashMap<String, KernelSpec>,
    functions: HashMap<String, Function<'ctx>>,
    sms: i32,
    max_shared: i32,
    forced_config: Option<String>,
    dual_w13_global_scale: bool,
    pub(crate) prefer_m32_n256: bool,
    pub(crate) m8_grid4: bool,
    pub(crate) m32_grid3: bool,
    pub(crate) m8_dp: bool,
    pub(crate) w2_dp: bool,
    pub(crate) w2_dp_batch: bool,
    pub(crate) dp_v2: bool,
}

impl<'ctx> MarlinFastBackend<'ctx> {
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn load(
        ctx: &'ctx Context,
        directory: &Path,
        config_override: Option<&str>,
    ) -> Result<Self, ExecutorError> {
        Self::load_with_spec(
            ctx,
            directory,
            config_override,
            QwenModelSpec::QWEN38_FLASH_NEXT,
        )
    }

    pub fn load_with_spec(
        ctx: &'ctx Context,
        directory: &Path,
        config_override: Option<&str>,
        model: QwenModelSpec,
    ) -> Result<Self, ExecutorError> {
        let manifest = KernelManifest::read_native(directory, "marlin_moe_fast")?;
        manifest.validate_device(&ctx.device_info())?;
        let sms = ctx.multi_processor_count()?;
        let max_shared = ctx.max_shared_memory_per_block_optin()?;
        if sms <= 0 || max_shared <= 0 {
            return Err(ExecutorError::Manifest(
                "invalid SM/shared-memory device attributes".to_owned(),
            ));
        }
        let prepared = Self::prepare(directory, config_override, manifest, max_shared)?;
        Self::load_prepared_with_spec(ctx, prepared, sms, model)
    }

    pub(super) fn prepare(
        directory: &Path,
        config_override: Option<&str>,
        manifest: KernelManifest,
        max_shared: i32,
    ) -> Result<PreparedMarlinFast, ExecutorError> {
        let forced_config = match config_override {
            None | Some("auto") => None,
            Some(name) => {
                if !KERNEL_NAMES.contains(&name)
                    && name != M32_KERNEL_NAMES[0]
                    && name != M32_N256_KERNEL_NAMES[0]
                {
                    return Err(ExecutorError::Manifest(format!(
                        "unknown --marlin-moe-fast-config {name}; expected auto or one of {}",
                        [
                            KERNEL_NAMES.as_slice(),
                            &M32_KERNEL_NAMES[..1],
                            &M32_N256_KERNEL_NAMES[..1]
                        ]
                        .concat()
                        .join(", ")
                    )));
                }
                Some(name.to_owned())
            }
        };

        let mut specs = HashMap::new();
        for spec in manifest.kernels {
            validate_abi(&spec)?;
            if specs.insert(spec.name.clone(), spec).is_some() {
                return Err(ExecutorError::Manifest(
                    "marlin_moe_fast kernel set has duplicate entries".to_owned(),
                ));
            }
        }
        let all_names = [
            KERNEL_NAMES.as_slice(),
            SWIGLU_KERNEL_NAMES.as_slice(),
            M32_KERNEL_NAMES.as_slice(),
            M32_N256_KERNEL_NAMES.as_slice(),
        ]
        .concat();
        let repack_names: Vec<_> = INTERLEAVED_REPACK_KERNEL_NAMES
            .into_iter()
            .filter(|name| specs.contains_key(*name))
            .collect();
        if !repack_names.is_empty() && repack_names.len() != INTERLEAVED_REPACK_KERNEL_NAMES.len() {
            return Err(ExecutorError::Manifest(
                "marlin_moe_fast kernel set must include both or neither interleaved repack kernels"
                    .to_owned(),
            ));
        }
        let m64_names: Vec<_> = M64_KERNEL_NAMES
            .into_iter()
            .filter(|name| specs.contains_key(*name))
            .collect();
        let m8_dp_names: Vec<_> = M8_DP_KERNEL_NAMES
            .into_iter()
            .filter(|name| specs.contains_key(*name))
            .collect();
        if !m8_dp_names.is_empty() && m8_dp_names.len() != M8_DP_KERNEL_NAMES.len() {
            return Err(ExecutorError::Manifest(
                "marlin_moe_fast kernel set must include all 4 or none of the m8 zero-lock DP kernels"
                    .to_owned(),
            ));
        }
        let m8_dp_v2_name: Option<&str> = specs
            .contains_key(M8_DP_V2_KERNEL_NAME)
            .then_some(M8_DP_V2_KERNEL_NAME);
        let legacy_names = match specs.len()
            - m64_names.len()
            - repack_names.len()
            - m8_dp_names.len()
            - usize::from(m8_dp_v2_name.is_some())
        {
            LEGACY_KERNEL_COUNT => &KERNEL_NAMES[..LEGACY_KERNEL_COUNT],
            count if count == KERNEL_NAMES.len() => KERNEL_NAMES.as_slice(),
            13 => &all_names[..13],
            15 => &all_names[..15],
            17 => &all_names,
            count => {
                return Err(ExecutorError::Manifest(format!(
                    "marlin_moe_fast kernel set has {count} pre-M64 entries; expected 7, 9, 13, 15, or 17"
                )));
            }
        };
        for &name in legacy_names {
            if !specs.contains_key(name) {
                return Err(ExecutorError::Manifest(format!(
                    "marlin_moe_fast kernel set is missing {name}"
                )));
            }
        }
        if let Some(name) = &forced_config
            && !specs.contains_key(name)
        {
            return Err(ExecutorError::Manifest(format!(
                "marlin_moe_fast config {name} not loaded"
            )));
        }

        let gemm_specs: Vec<_> = legacy_names
            .iter()
            .copied()
            .chain(m64_names)
            .chain(m8_dp_names)
            .chain(m8_dp_v2_name)
            .map(|name| {
                specs
                    .remove(name)
                    .expect("validated fast Marlin kernel set")
            })
            .collect();
        let repack_specs: Vec<_> = repack_names
            .into_iter()
            .map(|name| {
                specs
                    .remove(name)
                    .expect("validated fast Marlin interleaved repack kernel")
            })
            .collect();
        for spec in &gemm_specs {
            validate_gemm_config(spec, max_shared - 512)?;
        }
        let dual_w13_global_scale = parse_dual_w13_global_scale(&gemm_specs[0])?;
        for spec in &gemm_specs[1..] {
            if parse_dual_w13_global_scale(spec)? != dual_w13_global_scale {
                return Err(ExecutorError::Manifest(format!(
                    "marlin_moe_fast kernel {} disagrees on {DUAL_W13_GLOBAL_SCALE_KEY}",
                    spec.name
                )));
            }
        }
        let all_specs: Vec<_> = gemm_specs
            .iter()
            .chain(repack_specs.iter())
            .cloned()
            .collect();
        let images = verify_cubins(directory, &all_specs)?;
        Ok(PreparedMarlinFast {
            specs: gemm_specs,
            repack_specs,
            images,
            max_shared,
            forced_config,
            dual_w13_global_scale,
        })
    }

    pub(super) fn load_prepared_with_spec(
        ctx: &'ctx Context,
        prepared: PreparedMarlinFast,
        sms: i32,
        model: QwenModelSpec,
    ) -> Result<Self, ExecutorError> {
        let PreparedMarlinFast {
            specs,
            repack_specs: repack_list,
            images,
            max_shared,
            forced_config,
            dual_w13_global_scale,
        } = prepared;
        let mut modules = HashMap::new();
        let mut functions = HashMap::new();
        let mut gemms = Vec::with_capacity(specs.len());
        for spec in specs {
            if !modules.contains_key(&spec.cubin) {
                modules.insert(spec.cubin.clone(), ctx.load_module(&images[&spec.cubin].0)?);
            }
            let function = modules[&spec.cubin].get_function(&spec.entry_symbol)?;
            if M64_KERNEL_NAMES.contains(&spec.name.as_str()) {
                if spec.shared_memory_bytes > 48 * 1024 {
                    function.set_max_dynamic_shared_memory(spec.shared_memory_bytes)?;
                }
            } else {
                function.set_max_dynamic_shared_memory(max_shared as u32)?;
            }
            let registers = function.num_registers()?;
            functions.insert(spec.name.clone(), function);
            gemms.push(FastGemmConfig { spec, registers });
        }
        let mut repack_specs = HashMap::with_capacity(repack_list.len());
        for spec in repack_list {
            if !modules.contains_key(&spec.cubin) {
                modules.insert(spec.cubin.clone(), ctx.load_module(&images[&spec.cubin].0)?);
            }
            let function = modules[&spec.cubin].get_function(&spec.entry_symbol)?;
            functions.insert(spec.name.clone(), function);
            repack_specs.insert(spec.name.clone(), spec);
        }

        Ok(Self {
            model,
            gemms,
            repack_specs,
            functions,
            sms,
            max_shared,
            forced_config,
            dual_w13_global_scale,
            prefer_m32_n256: false,
            m8_grid4: false,
            m32_grid3: false,
            m8_dp: false,
            w2_dp: false,
            w2_dp_batch: false,
            dp_v2: false,
        })
    }

    pub fn has_dp_v2(&self) -> bool {
        self.functions.contains_key(M8_DP_V2_KERNEL_NAME)
    }

    pub fn has_dual_w13_global_scale(&self) -> bool {
        self.dual_w13_global_scale
    }

    #[cfg(test)]
    pub fn select(
        &self,
        prob_m: u32,
        prob_n: u32,
        prob_k: u32,
        top_k: u32,
    ) -> Result<MarlinLaunch<'_, 'ctx>, ExecutorError> {
        self.select_with_swiglu(prob_m, prob_n, prob_k, top_k, false)
    }

    pub fn select_with_swiglu(
        &self,
        prob_m: u32,
        prob_n: u32,
        prob_k: u32,
        top_k: u32,
        fuse_swiglu: bool,
    ) -> Result<MarlinLaunch<'_, 'ctx>, ExecutorError> {
        self.select_impl(prob_m, prob_n, prob_k, top_k, None, 8, fuse_swiglu)
    }

    pub fn has_swiglu_kernels(&self) -> bool {
        SWIGLU_KERNEL_NAMES
            .iter()
            .all(|name| self.functions.contains_key(*name))
    }

    pub fn has_m16_kernels(&self) -> bool {
        self.gemms
            .iter()
            .any(|cfg| cfg.spec.constexprs["MOE_BLOCK_SIZE"] == 16)
    }

    pub fn has_m32_kernels(&self) -> bool {
        self.functions.contains_key(M32_KERNEL_NAMES[0])
    }

    pub fn has_m32_swiglu_kernel(&self) -> bool {
        self.has_m32_kernels() && self.functions.contains_key(M32_KERNEL_NAMES[1])
    }

    pub fn has_m32_n256_kernels(&self, fuse_swiglu: bool) -> bool {
        self.functions.contains_key(M32_N256_KERNEL_NAMES[0])
            && (!fuse_swiglu || self.functions.contains_key(M32_N256_KERNEL_NAMES[1]))
    }

    pub fn has_m64_kernels(&self) -> bool {
        self.functions.contains_key(M64_KERNEL_NAMES[0])
    }

    pub fn has_m64_swiglu_kernel(&self) -> bool {
        self.has_m64_kernels() && self.functions.contains_key(M64_KERNEL_NAMES[2])
    }

    pub fn has_m64_n256_kernels(&self, fuse_swiglu: bool) -> bool {
        self.functions.contains_key(M64_KERNEL_NAMES[1])
            && (!fuse_swiglu || self.functions.contains_key(M64_KERNEL_NAMES[3]))
    }

    pub fn has_m8_dp_kernels(&self) -> bool {
        M8_DP_KERNEL_NAMES
            .iter()
            .all(|name| self.functions.contains_key(*name))
    }

    pub fn has_interleaved_repack_kernels(&self) -> bool {
        INTERLEAVED_REPACK_KERNEL_NAMES
            .iter()
            .all(|name| self.repack_specs.contains_key(*name) && self.functions.contains_key(*name))
    }

    /// Returns `true` when the pack contains both load-time half-interleaved W13 repack
    /// kernels and all `_swiglu` GEMM tiles needed across Qwen block sizes (`m8`, `m16`,
    /// `m32`, `m64`, including `n256`).
    pub fn has_qwen_fused_swiglu(&self) -> bool {
        self.has_interleaved_repack_kernels()
            && self.has_swiglu_kernels()
            && self.has_m32_swiglu_kernel()
            && self.has_m32_n256_kernels(true)
            && self.has_m64_swiglu_kernel()
            && self.has_m64_n256_kernels(true)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_repack_nvfp4_interleaved(
        &self,
        stream: &Stream<'ctx>,
        sms: i32,
        experts: usize,
        weight: &DeviceBuffer<'ctx, u8>,
        weight_out: &DeviceBuffer<'ctx, u8>,
        size_k: usize,
        size_n: usize,
        weight_words: usize,
    ) -> Result<(), ExecutorError> {
        let name = REPACK_INTERLEAVED_KERNEL;
        let spec = self.repack_specs.get(name).ok_or_else(|| {
            ExecutorError::Manifest(format!("marlin_moe_fast kernel set is missing {name}"))
        })?;
        let arguments = [
            weight.as_arg(),
            weight_out.as_arg(),
            (size_k as i32).into(),
            (size_n as i32).into(),
            (weight_words as i32).into(),
            (weight_words as i32).into(),
        ];
        if arguments.len() != spec.arguments.len() {
            return Err(ExecutorError::KernelArgumentMismatch(name.to_owned()));
        }
        stream.launch(
            &self.functions[name],
            LaunchConfig::new([sms as u32, experts as u32, 1], [256, 1, 1], 4096),
            &arguments,
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_process_scales_interleaved(
        &self,
        stream: &Stream<'ctx>,
        experts: usize,
        scales: &DeviceBuffer<'ctx, u8>,
        scales_out: &DeviceBuffer<'ctx, u8>,
        scale_max: &DeviceBuffer<'ctx, u32>,
        groups: usize,
        size_n: usize,
    ) -> Result<(), ExecutorError> {
        let name = PROCESS_SCALES_INTERLEAVED_KERNEL;
        let spec = self.repack_specs.get(name).ok_or_else(|| {
            ExecutorError::Manifest(format!("marlin_moe_fast kernel set is missing {name}"))
        })?;
        let arguments = [
            scales.as_arg(),
            scales_out.as_arg(),
            scale_max.as_arg(),
            (groups as i32).into(),
            (size_n as i32).into(),
        ];
        if arguments.len() != spec.arguments.len() {
            return Err(ExecutorError::KernelArgumentMismatch(name.to_owned()));
        }
        stream.launch(
            &self.functions[name],
            LaunchConfig::new(
                [(groups * size_n).div_ceil(256) as u32, experts as u32, 1],
                [256, 1, 1],
                0,
            ),
            &arguments,
        )?;
        Ok(())
    }

    pub fn m32_n256_enabled(&self) -> bool {
        self.prefer_m32_n256 || self.forced_config.as_deref() == Some(M32_N256_KERNEL_NAMES[0])
    }

    #[cfg(test)]
    fn forced_moe_block_size(&self) -> Option<u32> {
        let name = self.forced_config.as_ref()?;
        self.gemms
            .iter()
            .find(|cfg| &cfg.spec.name == name)
            .map(|cfg| cfg.spec.constexprs["MOE_BLOCK_SIZE"])
    }

    #[cfg(test)]
    fn select_for_experts(
        &self,
        prob_m: u32,
        prob_n: u32,
        prob_k: u32,
        top_k: u32,
        num_experts: u32,
        moe_block_size: u32,
    ) -> Result<MarlinLaunch<'_, 'ctx>, ExecutorError> {
        self.select_for_experts_with_swiglu(
            prob_m,
            prob_n,
            prob_k,
            top_k,
            num_experts,
            moe_block_size,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn select_for_experts_with_swiglu(
        &self,
        prob_m: u32,
        prob_n: u32,
        prob_k: u32,
        top_k: u32,
        num_experts: u32,
        moe_block_size: u32,
        fuse_swiglu: bool,
    ) -> Result<MarlinLaunch<'_, 'ctx>, ExecutorError> {
        if num_experts == 0 || prob_m == 0 || prob_n == 0 || prob_k == 0 || top_k == 0 {
            return Err(ExecutorError::Manifest(
                "empty marlin_moe_fast launch shape".to_owned(),
            ));
        }
        self.select_impl(
            prob_m,
            prob_n,
            prob_k,
            top_k,
            Some(num_experts),
            moe_block_size,
            fuse_swiglu,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn select_impl(
        &self,
        prob_m: u32,
        prob_n: u32,
        prob_k: u32,
        top_k: u32,
        num_experts: Option<u32>,
        moe_block_size: u32,
        fuse_swiglu: bool,
    ) -> Result<MarlinLaunch<'_, 'ctx>, ExecutorError> {
        let mut best = None;
        let m32_n256_enabled = self.m32_n256_enabled();
        let pairs = prob_m.saturating_mul(top_k);
        let est_active = pairs.min(num_experts.unwrap_or(self.model.experts as u32));
        let model_h = self.model.hidden_size as u32;
        let model_inter = self.model.moe_intermediate as u32;
        let model_topk = self.model.top_k as u32;
        let m8_pairs_cap = model_topk * 8;
        let w2_dp_max_pairs = if self.w2_dp_batch {
            model_topk * 64
        } else {
            m8_pairs_cap
        };
        let dp_target_name = if self.forced_config.is_none() && moe_block_size == 8 {
            if self.dp_v2
                && fuse_swiglu
                && prob_k >= model_h
                && pairs > model_topk
                && pairs <= m8_pairs_cap
                && self.has_dp_v2()
            {
                Some(M8_DP_V2_KERNEL_NAME)
            } else if self.w2_dp
                && pairs <= w2_dp_max_pairs
                && (prob_k <= model_inter || pairs <= model_topk)
            {
                Some(if fuse_swiglu {
                    M8_DP_KERNEL_NAMES[3]
                } else {
                    M8_DP_KERNEL_NAMES[2]
                })
            } else if self.m8_dp && pairs <= m8_pairs_cap {
                Some(match (pairs <= model_topk, fuse_swiglu) {
                    (true, false) => M8_DP_KERNEL_NAMES[2],
                    (true, true) => M8_DP_KERNEL_NAMES[3],
                    (false, false) => M8_DP_KERNEL_NAMES[0],
                    (false, true) => M8_DP_KERNEL_NAMES[1],
                })
            } else {
                None
            }
        } else {
            None
        };
        for config in &self.gemms {
            let is_dp = config.spec.constexprs.get("ZERO_LOCK_DP") == Some(&1);
            if let Some(target) = dp_target_name {
                if config.spec.name != target {
                    continue;
                }
            } else if is_dp {
                continue;
            }
            if config.spec.constexprs["MOE_BLOCK_SIZE"] != moe_block_size
                || (config.spec.constexprs.get("FUSE_SWIGLU") == Some(&1)) != fuse_swiglu
                || moe_block_size != 64
                    && self
                        .forced_config
                        .as_ref()
                        .is_some_and(|forced| *forced != config.spec.name)
            {
                continue;
            }
            let thread_k = config.spec.constexprs["THREAD_K"];
            let thread_n = config.spec.constexprs["THREAD_N"];
            let m32_n256 = moe_block_size == 32 && thread_n == 256;
            if (m32_n256 && !m32_n256_enabled)
                || (moe_block_size == 64 && thread_n == 256 && !self.prefer_m32_n256)
            {
                continue;
            }
            let threads = config.spec.constexprs["THREADS"];
            let stages = config.spec.constexprs["STAGES"];
            let est_mn_tiles = est_active.saturating_mul(prob_n / thread_n);
            let tile_limit = num_experts.map(|_| est_mn_tiles);
            let Some(launch) = self.build_launch(config, prob_m, prob_n, prob_k, top_k, tile_limit)
            else {
                continue;
            };
            let allow = launch.grid / self.sms as u32;
            let enough_tiles = est_mn_tiles >= launch.grid;
            let active_threads = allow * threads;
            // Single-K-warp configs have red_off == threads / thread_n == 0 (no thread_block_reduce).
            // Measured on SM80: m8_k64_n256_t128_s3 wins at M < 192, while at M >= 192 with m16
            // (pairs >= 1536), m16_k64_n128_t128_s3 sustains higher SM warp occupancy (387 us vs
            // 439 us on w13 and 216 us vs 235 us on w2 on A100 SM80).
            let no_tb_reduce = threads < thread_n;
            let dense_prefill = moe_block_size >= 16 && prob_m.saturating_mul(top_k) >= 1536;
            // On high-SM GPUs (> 80 SMs, e.g. 108/122/126-SM A100s), do not force n256
            // when est_mn_tiles < sms (e.g. M=1 w2 = 64/100 tiles leaving 22-62 SMs idle);
            // fall through to n128/n64 so all SMs stay active.
            let fills_gpu = est_mn_tiles >= self.sms as u32;
            let prefer_n256 = !dense_prefill && no_tb_reduce && (self.sms <= 80 || fills_gpu);
            let n_rank = if dense_prefill {
                u32::MAX - thread_n
            } else {
                thread_n
            };
            let key = (
                m32_n256 || (moe_block_size == 64 && thread_n == 256),
                stages == 3,
                prefer_n256,
                enough_tiles,
                active_threads,
                n_rank,
                thread_k,
            );
            if best.as_ref().is_none_or(|(best_key, _)| key > *best_key) {
                best = Some((key, launch));
            }
        }
        best.map(|(_, launch)| launch).ok_or_else(|| {
            ExecutorError::Manifest(format!(
                "no marlin_moe_fast config supports M={prob_m} N={prob_n} K={prob_k} MOE_BLOCK_SIZE={moe_block_size} FUSE_SWIGLU={} (override {:?})", u32::from(fuse_swiglu), self.forced_config
            ))
        })
    }

    fn build_launch<'a>(
        &'a self,
        config: &'a FastGemmConfig,
        prob_m: u32,
        prob_n: u32,
        prob_k: u32,
        top_k: u32,
        tile_limit: Option<u32>,
    ) -> Option<MarlinLaunch<'a, 'ctx>> {
        let thread_k = config.spec.constexprs["THREAD_K"];
        let thread_n = config.spec.constexprs["THREAD_N"];
        let threads = config.spec.constexprs["THREADS"];
        if !prob_k.is_multiple_of(thread_k) || !prob_n.is_multiple_of(thread_n) {
            return None;
        }
        let cache = config.spec.shared_memory_bytes;
        let pairs = prob_m.saturating_mul(top_k);
        if config.spec.constexprs.get("ZERO_LOCK_DP") == Some(&1) {
            // Persistent zero-lock DP kernels never touch locks or C_tmp, so they
            // are not bounded by MarlinBackend's sms * 4 lock/C_tmp slot count.
            // Grid stays fixed for CUDA graph capture and is clamped to max_tiles
            // (worst-case active expert blocks * n_tiles) to avoid launching idle CTAs.
            // Wave D10a: t32_n64 fits 12 warps/SM cleanly in 166,912 B SM80 smem
            // (12 * 10,112 B = 121,344 B) and 65,536 regs at 96 regs/thread.
            let dp_max_ctas = if threads == 32 {
                12
            } else if threads == 64 {
                6
            } else {
                4
            };
            let registers_per_thread = (config.registers.max(1) as u32).next_multiple_of(8);
            let register_limit = 65_536 / (registers_per_thread * threads);
            let smem_limit = self.max_shared as u32 / (cache + 1536);
            let mut allow = register_limit.min(smem_limit).clamp(1, dp_max_ctas);
            while allow > 1 && cache > (self.max_shared as u32 / allow).saturating_sub(1024) {
                allow -= 1;
            }
            if cache > self.max_shared as u32 {
                return None;
            }
            let max_tiles = tile_limit.unwrap_or_else(|| pairs.saturating_mul(prob_n / thread_n));
            let grid = (self.sms as u32 * allow).min(max_tiles).max(1);
            return Some(MarlinLaunch {
                spec: &config.spec,
                function: &self.functions[&config.spec.name],
                grid,
                shared_memory: cache,
            });
        }
        let registers_per_thread = (config.registers.max(1) as u32).next_multiple_of(8);
        // Clamp to <= 4 CTAs/SM so grid <= sms * 4, matching MarlinBackend's
        // shared locks and c_tmp scratch slots.
        let single_k_warp = thread_n == 256 && threads == 128;
        let model_h = self.model.hidden_size as u32;
        let large_prefill = if tile_limit.is_some() {
            prob_k >= model_h.saturating_sub(256) && pairs >= 512
        } else {
            prob_k >= model_h && prob_m >= 64
        };
        let max_ctas_per_sm = match (single_k_warp, large_prefill) {
            (true, true) if self.m32_grid3 && config.spec.constexprs["MOE_BLOCK_SIZE"] == 32 => 3,
            (true, true) => 2,
            // Wave Q23a (`--qwen-moe-m8-grid4`): silicon-proven on SM80 CMP 170HX,
            // `marlin_nvfp4_fast_m8_k64_n256_t128_s3[_swiglu]` fits 4 CTAs/SM (`grid = sms * 4`),
            // accelerating W13 (`prob_k >= H`), while W2 (`prob_k = inter`) stays faster at 3.
            (true, false)
                if self.m8_grid4
                    && config.spec.constexprs["MOE_BLOCK_SIZE"] == 8
                    && prob_k >= model_h =>
            {
                4
            }
            (true, false) => 3,
            (false, _) => 4,
        };
        let register_limit = if config.spec.constexprs["MOE_BLOCK_SIZE"] == 64 {
            m64_ctas_per_sm(config.registers, threads)
        } else {
            65_536 / (registers_per_thread * threads)
        };
        let mut allow = register_limit
            .min(self.max_shared as u32 / (cache + 1536))
            .clamp(1, max_ctas_per_sm);
        let work = (prob_n / thread_n).saturating_mul(pairs).saturating_mul(4);
        if work < self.sms as u32 * allow {
            allow = (work / self.sms as u32).max(1);
        }
        let max_per_cta = if allow > 1 {
            (self.max_shared as u32 / allow).saturating_sub(1024)
        } else {
            self.max_shared as u32
        };
        if cache > max_per_cta {
            return None;
        }
        let mut grid = self.sms as u32 * allow;
        if single_k_warp && let Some(tiles) = tile_limit {
            // A short decode can have fewer N-tiles than SMs. Permit a partial
            // wave instead of splitting those tiles across excess Stream-K CTAs.
            grid = grid.min(tiles);
        }
        Some(MarlinLaunch {
            spec: &config.spec,
            function: &self.functions[&config.spec.name],
            grid,
            // Launch with exact validated cache bytes to preserve maximum SM80 L1 cache
            // alongside resident CTAs for A-row reuse across contiguous N-tiles.
            shared_memory: cache,
        })
    }

    /// Selects the optimal `m8` Stream-K NVFP4 kernel for a dense 1-expert MLP (`num_experts=1`,
    /// `top_k=1`, `prob_m <= 8`), sizing CTAs/SM from `(prob_n / thread_n) * (prob_k / thread_k)`
    /// and avoiding high Stream-K lock contention on narrow-N / deep-K matrices (`down_proj`).
    pub fn select_for_dense(
        &self,
        prob_m: u32,
        prob_n: u32,
        prob_k: u32,
        fuse_swiglu: bool,
    ) -> Result<MarlinLaunch<'_, 'ctx>, ExecutorError> {
        if prob_m == 0 || prob_m > 16 || prob_n == 0 || prob_k == 0 {
            return Err(ExecutorError::Manifest(format!(
                "invalid dense marlin_moe_fast shape M={prob_m} N={prob_n} K={prob_k}"
            )));
        }
        let target_moe_block: u32 = if prob_m <= 8 { 8 } else { 16 };
        let sms_u32 = self.sms as u32;
        if target_moe_block == 8
            && self.forced_config.is_none()
            && self.dp_v2
            && fuse_swiglu
            && self.has_dp_v2()
            && prob_n.is_multiple_of(128)
            && prob_k.is_multiple_of(128)
            && prob_n / 128 >= sms_u32.saturating_mul(2)
            && let Some(config) = self
                .gemms
                .iter()
                .find(|cfg| cfg.spec.name == M8_DP_V2_KERNEL_NAME)
        {
            let threads = config.spec.constexprs["THREADS"];
            let cache = config.spec.shared_memory_bytes;
            if cache <= self.max_shared as u32 {
                let registers_per_thread = (config.registers.max(1) as u32).next_multiple_of(8);
                let register_limit = 65_536 / (registers_per_thread * threads);
                let smem_limit = self.max_shared as u32 / (cache + 1536);
                let mut allow = register_limit.min(smem_limit).clamp(1, 4);
                while allow > 1
                    && cache > (self.max_shared as u32 / allow).saturating_sub(1024)
                {
                    allow -= 1;
                }
                let n_tiles = prob_n / 128;
                let grid = (sms_u32 * allow).min(n_tiles).max(1);
                return Ok(MarlinLaunch {
                    spec: &config.spec,
                    function: &self.functions[&config.spec.name],
                    grid,
                    shared_memory: cache,
                });
            }
        }
        let mut best = None;
        for config in &self.gemms {
            if config.spec.constexprs["MOE_BLOCK_SIZE"] != target_moe_block
                || config.spec.constexprs.get("ZERO_LOCK_DP") == Some(&1)
                || (config.spec.constexprs.get("FUSE_SWIGLU") == Some(&1)) != fuse_swiglu
                || self
                    .forced_config
                    .as_ref()
                    .is_some_and(|forced| *forced != config.spec.name)
            {
                continue;
            }
            let thread_k = config.spec.constexprs["THREAD_K"];
            let thread_n = config.spec.constexprs["THREAD_N"];
            let threads = config.spec.constexprs["THREADS"];
            let stages = config.spec.constexprs["STAGES"];
            if !prob_k.is_multiple_of(thread_k) || !prob_n.is_multiple_of(thread_n) {
                continue;
            }
            let cache = config.spec.shared_memory_bytes;
            let single_k_warp = thread_n == 256 && threads == 128;
            let max_ctas_per_sm = if single_k_warp {
                if self.m8_grid4 { 4 } else { 3 }
            } else {
                4
            };
            let registers_per_thread = (config.registers.max(1) as u32).next_multiple_of(8);
            let register_limit = 65_536 / (registers_per_thread * threads);
            let smem_limit = self.max_shared as u32 / (cache + 1536);
            let mut allow = register_limit.min(smem_limit).clamp(1, max_ctas_per_sm);
            let n_tiles = prob_n / thread_n;
            let total_tiles = n_tiles.saturating_mul(prob_k / thread_k);
            let work_allow = (total_tiles / (4 * sms_u32)).max(1);
            allow = allow.min(work_allow).max(1);
            while allow > 1 && cache > (self.max_shared as u32 / allow).saturating_sub(1024) {
                allow -= 1;
            }
            if cache > self.max_shared as u32 {
                continue;
            }
            let grid = sms_u32 * allow;
            let max_split = grid.div_ceil(n_tiles);
            let no_tb_reduce = threads < thread_n;
            let active_threads = allow * threads;
            let key = (
                stages == 3,
                u32::MAX - max_split.max(7),
                no_tb_reduce,
                allow,
                u32::MAX - max_split,
                active_threads,
                thread_n,
                thread_k,
            );
            let launch = MarlinLaunch {
                spec: &config.spec,
                function: &self.functions[&config.spec.name],
                grid,
                shared_memory: cache,
            };
            if best.as_ref().is_none_or(|(best_key, _)| key > *best_key) {
                best = Some((key, launch));
            }
        }
        best.map(|(_, launch)| launch).ok_or_else(|| {
            ExecutorError::Manifest(format!(
                "no dense marlin_moe_fast config supports M={prob_m} N={prob_n} K={prob_k} FUSE_SWIGLU={}",
                u32::from(fuse_swiglu)
            ))
        })
    }

    /// Selects a specific loaded `marlin_moe_fast` kernel by exact symbol name and grid size.
    pub fn select_exact_dense(
        &self,
        name: &str,
        grid: u32,
    ) -> Result<MarlinLaunch<'_, 'ctx>, ExecutorError> {
        let config = self
            .gemms
            .iter()
            .find(|cfg| cfg.spec.name == name)
            .ok_or_else(|| ExecutorError::Manifest(format!("marlin_moe_fast missing `{name}`")))?;
        let cache = config.spec.shared_memory_bytes;
        if cache > self.max_shared as u32 {
            return Err(ExecutorError::Manifest(format!(
                "marlin_moe_fast `{name}` smem {cache} exceeds device max {}",
                self.max_shared
            )));
        }
        Ok(MarlinLaunch {
            spec: &config.spec,
            function: &self.functions[&config.spec.name],
            grid: grid.max(1),
            shared_memory: cache,
        })
    }

    pub fn sms(&self) -> u32 {
        self.sms as u32
    }
}

#[cfg(test)]
pub(crate) fn kernel_cache_size(
    thread_k: u32,
    thread_n: u32,
    stages: u32,
    moe_block_size: u32,
) -> u32 {
    kernel_cache_size_dp(thread_k, thread_n, stages, moe_block_size, false)
}

pub(crate) fn kernel_cache_size_dp(
    thread_k: u32,
    thread_n: u32,
    stages: u32,
    moe_block_size: u32,
    zero_lock_dp: bool,
) -> u32 {
    let tb_groups = thread_k.div_ceil(GROUP_SIZE);
    let sh_b = stages * (thread_k * thread_n / 8) * 4;
    let trimmed_dp_m8 = zero_lock_dp && moe_block_size == 8;
    let m_rows = if trimmed_dp_m8 {
        moe_block_size
    } else {
        moe_block_size.max(16)
    };
    let sh_a = stages * m_rows * thread_k * 2;
    let sh_red = moe_block_size.max(16) * (thread_n + 8) * 2;
    let sh_bias = thread_n * 2;
    let tmp = sh_b.max(sh_red).max(sh_b.min(sh_red) + sh_bias);
    // Match the conservative byte count of legacy m8 manifests and their occupancy.
    // ZERO_LOCK_DP m8 kernels trim A staging to moe_block_size = 8 rows and use 1-byte FP8 scales.
    let scale_bytes = if moe_block_size == 8 && !trimmed_dp_m8 {
        2
    } else {
        1
    };
    let sh_s = tb_groups * thread_n * scale_bytes * stages;
    let block_meta = m_rows * 16;
    tmp + sh_a + sh_s + block_meta
}

fn expected_config(name: &str) -> Option<(u32, u32, u32, u32, u32)> {
    // Returns (thread_k, thread_n, threads, stages, moe_block_size).
    let name = name.strip_suffix("_swiglu").unwrap_or(name);
    match name {
        "marlin_nvfp4_fast_m8_k64_n128_t128_s3" => Some((64, 128, 128, 3, 8)),
        "marlin_nvfp4_fast_m8_k128_n128_t256_s3" => Some((128, 128, 256, 3, 8)),
        "marlin_nvfp4_fast_m8_k128_n64_t128_s3" => Some((128, 64, 128, 3, 8)),
        "marlin_nvfp4_fast_m8_k64_n256_t256_s3" => Some((64, 256, 256, 3, 8)),
        "marlin_nvfp4_fast_m8_k64_n256_t128_s3" => Some((64, 256, 128, 3, 8)),
        "marlin_nvfp4_fast_m8_k64_n128_t128_s4" => Some((64, 128, 128, 4, 8)),
        "marlin_nvfp4_fast_m8_k128_n128_t256_s4" => Some((128, 128, 256, 4, 8)),
        "marlin_nvfp4_fast_m16_k64_n256_t128_s3" => Some((64, 256, 128, 3, 16)),
        "marlin_nvfp4_fast_m16_k64_n128_t128_s3" => Some((64, 128, 128, 3, 16)),
        "marlin_nvfp4_fast_m32_k64_n128_t128_s3" => Some((64, 128, 128, 3, 32)),
        "marlin_nvfp4_fast_m32_k64_n256_t128_s3" => Some((64, 256, 128, 3, 32)),
        "marlin_nvfp4_fast_m8_k64_n128_t64_s3" => Some((64, 128, 64, 3, 8)),
        "marlin_nvfp4_fast_m8_k64_n64_t32_s3" => Some((64, 64, 32, 3, 8)),
        "marlin_nvfp4_fast_m8_k128_n128_t128_s3_dp" => Some((128, 128, 128, 3, 8)),
        "marlin_nvfp4_fast_m64_k64_n128_t128_s3" => Some((64, 128, 128, 3, 64)),
        "marlin_nvfp4_fast_m64_k64_n256_t256_s3" => Some((64, 256, 256, 3, 64)),
        _ => None,
    }
}

fn validate_gemm_config(spec: &KernelSpec, max_shared: i32) -> Result<(), ExecutorError> {
    let Some((expected_k, expected_n, expected_threads, expected_stages, block_size)) =
        expected_config(&spec.name)
    else {
        return Err(ExecutorError::Manifest(format!(
            "unknown marlin_moe_fast kernel {}",
            spec.name
        )));
    };
    let mut expected_constexprs: BTreeMap<String, u32> = [
        ("GROUP_BLOCKS", 1),
        ("MOE_BLOCK_SIZE", block_size),
        ("STAGES", expected_stages),
        ("THREADS", expected_threads),
        ("THREAD_K", expected_k),
        ("THREAD_N", expected_n),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_owned(), v))
    .collect();
    if spec.name.ends_with("_swiglu") {
        expected_constexprs.insert("FUSE_SWIGLU".to_owned(), 1);
    } else if spec.constexprs.get("FUSE_SWIGLU") == Some(&0) {
        expected_constexprs.insert("FUSE_SWIGLU".to_owned(), 0);
    }
    if is_dp_kernel_name(spec.name.as_str()) {
        expected_constexprs.insert("ZERO_LOCK_DP".to_owned(), 1);
    } else if spec.constexprs.get("ZERO_LOCK_DP") == Some(&0) {
        expected_constexprs.insert("ZERO_LOCK_DP".to_owned(), 0);
    }
    if let Some(&val) = spec.constexprs.get(DUAL_W13_GLOBAL_SCALE_KEY) {
        if val > 1 {
            return Err(ExecutorError::Manifest(format!(
                "invalid {DUAL_W13_GLOBAL_SCALE_KEY}={val} for {}",
                spec.name
            )));
        }
        expected_constexprs.insert(DUAL_W13_GLOBAL_SCALE_KEY.to_owned(), val);
    }
    if spec.constexprs != expected_constexprs || spec.num_warps * 32 != expected_threads {
        return Err(ExecutorError::Manifest(format!(
            "invalid marlin_moe_fast config for {}",
            spec.name
        )));
    }
    let is_dp = is_dp_kernel_name(spec.name.as_str());
    let cache = kernel_cache_size_dp(expected_k, expected_n, expected_stages, block_size, is_dp);
    // Allow legacy Wave D1 DP SMEM sizes (14,080 B for t32_n64, 21,760 B for t64_n128)
    // alongside exact Wave D10a DP sizes (10,112 B / 17,024 B) so pre-existing packs load
    // cleanly when `--qwen-moe-w2-dp` is off.
    let legacy_dp_cache = is_dp
        .then(|| kernel_cache_size_dp(expected_k, expected_n, expected_stages, block_size, false));
    let smem_ok = spec.shared_memory_bytes == cache
        || legacy_dp_cache.is_some_and(|legacy| spec.shared_memory_bytes == legacy);
    if !smem_ok || spec.shared_memory_bytes as i32 > max_shared {
        let expected = match legacy_dp_cache {
            Some(legacy) => format!("{cache} or legacy {legacy}"),
            None => format!("{cache}"),
        };
        return Err(ExecutorError::Manifest(format!(
            "wrong marlin_moe_fast shared-memory size for {} (expected {expected}, got {})",
            spec.name, spec.shared_memory_bytes
        )));
    }
    Ok(())
}

fn validate_abi(spec: &KernelSpec) -> Result<(), ExecutorError> {
    if spec.entry_symbol != spec.name {
        return Err(ExecutorError::Manifest(format!(
            "unknown marlin_moe_fast kernel {}",
            spec.name
        )));
    }
    let expected_grid = Grid::parse("(1, 1, 1)")?;
    if spec.grid != expected_grid {
        return Err(ExecutorError::Manifest(format!(
            "invalid marlin_moe_fast grid for {}: expected (1, 1, 1)",
            spec.name
        )));
    }
    let expected_args: &[(&str, &str)] = match spec.name.as_str() {
        REPACK_INTERLEAVED_KERNEL => {
            if !spec.constexprs.is_empty()
                || spec.num_warps != 8
                || spec.shared_memory_bytes != 4096
            {
                return Err(ExecutorError::Manifest(format!(
                    "invalid marlin_moe_fast repack config for {}",
                    spec.name
                )));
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
        PROCESS_SCALES_INTERLEAVED_KERNEL => {
            if !spec.constexprs.is_empty() || spec.num_warps != 4 || spec.shared_memory_bytes != 0 {
                return Err(ExecutorError::Manifest(format!(
                    "invalid marlin_moe_fast repack config for {}",
                    spec.name
                )));
            }
            &[
                ("input", "*u8"),
                ("output", "*u8"),
                ("max_scaled", "*u32"),
                ("groups", "i32"),
                ("size_n", "i32"),
            ]
        }
        name if KERNEL_NAMES.contains(&name)
            || SWIGLU_KERNEL_NAMES.contains(&name)
            || M32_KERNEL_NAMES.contains(&name)
            || M32_N256_KERNEL_NAMES.contains(&name)
            || M64_KERNEL_NAMES.contains(&name)
            || is_dp_kernel_name(name) =>
        {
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
        }
        _ => {
            return Err(ExecutorError::Manifest(format!(
                "unknown marlin_moe_fast kernel {}",
                spec.name
            )));
        }
    };
    let actual: Vec<_> = spec
        .arguments
        .iter()
        .map(|arg| (arg.name.as_str(), arg.argument_type.as_str()))
        .collect();
    if actual != expected_args {
        return Err(ExecutorError::KernelArgumentMismatch(spec.name.clone()));
    }
    Ok(())
}

#[cfg(test)]
pub(crate) fn write_mock_pack(directory: &Path) {
    write_mock_pack_with_names_and_dual(directory, &KERNEL_NAMES, true);
}

#[cfg(test)]
pub(crate) fn write_mock_pack_with_dual_scale(directory: &Path, dual_w13_global_scale: bool) {
    write_mock_pack_with_names_and_dual(directory, &KERNEL_NAMES, dual_w13_global_scale);
}

#[cfg(test)]
pub(crate) fn write_mock_swiglu_pack(directory: &Path) {
    write_mock_pack_with_names(
        directory,
        &[KERNEL_NAMES.as_slice(), SWIGLU_KERNEL_NAMES.as_slice()].concat(),
    );
}

#[cfg(test)]
pub(crate) fn write_mock_m64_pack(directory: &Path) {
    let names = [
        KERNEL_NAMES.as_slice(),
        SWIGLU_KERNEL_NAMES.as_slice(),
        M32_KERNEL_NAMES.as_slice(),
        M32_N256_KERNEL_NAMES.as_slice(),
        M64_KERNEL_NAMES.as_slice(),
    ]
    .concat();
    write_mock_pack_with_names(directory, &names);
}

#[cfg(test)]
pub(crate) fn write_mock_qwen_swiglu_pack(directory: &Path) {
    let names = [
        KERNEL_NAMES.as_slice(),
        SWIGLU_KERNEL_NAMES.as_slice(),
        M32_KERNEL_NAMES.as_slice(),
        M32_N256_KERNEL_NAMES.as_slice(),
        M64_KERNEL_NAMES.as_slice(),
        INTERLEAVED_REPACK_KERNEL_NAMES.as_slice(),
    ]
    .concat();
    write_mock_pack_with_names(directory, &names);
}

#[cfg(test)]
pub(crate) fn write_mock_m8_dp_pack(directory: &Path) {
    let names = [
        KERNEL_NAMES.as_slice(),
        SWIGLU_KERNEL_NAMES.as_slice(),
        M32_KERNEL_NAMES.as_slice(),
        M32_N256_KERNEL_NAMES.as_slice(),
        M64_KERNEL_NAMES.as_slice(),
        M8_DP_KERNEL_NAMES.as_slice(),
        INTERLEAVED_REPACK_KERNEL_NAMES.as_slice(),
    ]
    .concat();
    write_mock_pack_with_names(directory, &names);
}

#[cfg(test)]
fn write_mock_pack_with_names(directory: &Path, names: &[&str]) {
    write_mock_pack_with_names_and_dual(directory, names, true);
}

#[cfg(test)]
fn write_mock_pack_with_names_and_dual(
    directory: &Path,
    names: &[&str],
    dual_w13_global_scale: bool,
) {
    use crate::execution_package::sha256;
    use std::fmt::Write as _;

    std::fs::create_dir_all(directory).unwrap();
    let image = b"mock marlin_moe_fast cubin";
    std::fs::write(directory.join("marlin_moe_fast.cubin"), image).unwrap();
    let digest = sha256(image).hex();

    let format_args = |pairs: &[(&str, &str)]| {
        let mut out = String::new();
        for (idx, (a_name, a_ty)) in pairs.iter().enumerate() {
            if idx > 0 {
                out.push_str(", ");
            }
            let _ = write!(out, "{{\"name\": \"{a_name}\", \"type\": \"{a_ty}\"}}");
        }
        out
    };
    let args_json = format_args(&[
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
    ]);
    let repack_args_json = format_args(&[
        ("input", "*u8"),
        ("output", "*u8"),
        ("size_k", "i32"),
        ("size_n", "i32"),
        ("input_expert_stride", "i32"),
        ("output_expert_stride", "i32"),
    ]);
    let scale_args_json = format_args(&[
        ("input", "*u8"),
        ("output", "*u8"),
        ("max_scaled", "*u32"),
        ("groups", "i32"),
        ("size_n", "i32"),
    ]);

    let mut json = String::from(
        "{\n  \"format\": \"sm80-cuda-kernels/v1\",\n  \"target\": {\"backend\": \"cuda\", \"architecture\": 80, \"warp_size\": 32},\n  \"kernels\": [\n",
    );
    for (idx, name) in names.iter().enumerate() {
        if idx > 0 {
            json.push_str(",\n");
        }
        if *name == REPACK_INTERLEAVED_KERNEL {
            let _ = write!(
                json,
                "    {{\"name\": \"{name}\", \"entry_symbol\": \"{name}\", \"arguments\": [{repack_args_json}], \"hidden_arguments\": [], \"constexprs\": {{}}, \"num_warps\": 8, \"num_stages\": 4, \"shared_memory_bytes\": 4096, \"grid\": \"(1, 1, 1)\", \"cubin\": \"marlin_moe_fast.cubin\", \"sha256\": \"{digest}\"}}"
            );
            continue;
        }
        if *name == PROCESS_SCALES_INTERLEAVED_KERNEL {
            let _ = write!(
                json,
                "    {{\"name\": \"{name}\", \"entry_symbol\": \"{name}\", \"arguments\": [{scale_args_json}], \"hidden_arguments\": [], \"constexprs\": {{}}, \"num_warps\": 4, \"num_stages\": 4, \"shared_memory_bytes\": 0, \"grid\": \"(1, 1, 1)\", \"cubin\": \"marlin_moe_fast.cubin\", \"sha256\": \"{digest}\"}}"
            );
            continue;
        }
        let (tk, tn, threads, stages, block_size) = expected_config(name).unwrap();
        let shared = kernel_cache_size_dp(tk, tn, stages, block_size, is_dp_kernel_name(name));
        let fuse_constexpr = if name.ends_with("_swiglu") {
            ", \"FUSE_SWIGLU\": 1"
        } else {
            ""
        };
        let dp_constexpr = if is_dp_kernel_name(name) {
            ", \"ZERO_LOCK_DP\": 1"
        } else {
            ""
        };
        let dual_constexpr = if dual_w13_global_scale {
            ", \"dual_w13_global_scale\": 1"
        } else {
            ""
        };
        let _ = write!(
            json,
            "    {{\"name\": \"{name}\", \"entry_symbol\": \"{name}\", \"arguments\": [{args_json}], \"hidden_arguments\": [], \"constexprs\": {{\"MOE_BLOCK_SIZE\": {block_size}, \"THREAD_K\": {tk}, \"THREAD_N\": {tn}, \"THREADS\": {threads}, \"STAGES\": {stages}, \"GROUP_BLOCKS\": 1{fuse_constexpr}{dp_constexpr}{dual_constexpr}}}, \"num_warps\": {}, \"num_stages\": {stages}, \"shared_memory_bytes\": {shared}, \"grid\": \"(1, 1, 1)\", \"cubin\": \"marlin_moe_fast.cubin\", \"sha256\": \"{digest}\"}}",
            threads / 32
        );
    }
    json.push_str("\n  ]\n}\n");
    std::fs::write(directory.join("manifest.json"), json).unwrap();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda::ffi::mock;
    use crate::executor::cuda_pack_test::TempDir;

    #[test]
    fn cache_sizes_match_formula_for_stages_3_and_4() {
        assert_eq!(kernel_cache_size(128, 128, 4, 8), 57_600);
        assert_eq!(kernel_cache_size(64, 128, 4, 8), 28_928);
        assert_eq!(kernel_cache_size(128, 64, 4, 8), 37_120);
        assert_eq!(kernel_cache_size(128, 128, 3, 8), 43_264);
        assert_eq!(kernel_cache_size(64, 128, 3, 8), 21_760);
        assert_eq!(kernel_cache_size(128, 64, 3, 8), 27_904);
        assert_eq!(kernel_cache_size(64, 256, 3, 8), 37_120);
        assert_eq!(kernel_cache_size(64, 256, 3, 16), 34_048);
        assert_eq!(kernel_cache_size(64, 128, 3, 16), 20_224);
    }

    #[test]
    fn m64_tiles_use_exact_smem_and_cap_the_split_k_grid() {
        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();
        let dir = TempDir::new("m64");
        let names: Vec<_> = KERNEL_NAMES.into_iter().chain(M64_KERNEL_NAMES).collect();
        write_mock_pack_with_names(&dir.0, &names);
        for (name, regs) in M64_KERNEL_NAMES.into_iter().zip([174, 176, 168, 168]) {
            mock::set_function_registers(name, regs);
        }
        mock::clear_calls();
        let mut backend = MarlinFastBackend::load(&ctx, &dir.0, None).unwrap();
        let opt_ins = mock::calls()
            .into_iter()
            .filter(|op| *op == mock::Operation::FunctionSetAttribute)
            .count();
        assert_eq!(opt_ins, KERNEL_NAMES.len() + 2);

        for (prefer_n256, sms_grid, smem) in [(false, 148, 44_544), (true, 74, 62_464)] {
            backend.prefer_m32_n256 = prefer_n256;
            for fused in [false, true] {
                let launch = backend
                    .select_for_experts_with_swiglu(1024, 2304, 2304, 8, 128, 64, fused)
                    .unwrap();
                let name_idx = usize::from(prefer_n256) + 2 * usize::from(fused);
                assert_eq!(launch.spec.name, M64_KERNEL_NAMES[name_idx]);
                assert_eq!(launch.grid, sms_grid);
                assert_eq!(launch.shared_memory, smem);
            }
        }
    }

    #[test]
    fn expert_aware_tiles_respect_routing_and_the_prefill_grid_cap() {
        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();
        let valid = TempDir::new("expert-tiles");
        write_mock_pack(&valid.0);
        let mut backend = MarlinFastBackend::load(&ctx, &valid.0, None).unwrap();
        assert!(backend.has_m16_kernels());
        assert_eq!(backend.forced_moe_block_size(), None);
        for sms in [74, 108] {
            backend.sms = sms;
            for (m, grid) in [
                (1, 72),
                (4, 288.min(3 * sms)),
                (16, 3 * sms),
                (64, 2 * sms),
                (256, 2 * sms),
            ] {
                for block in [8, 16] {
                    let launch = backend
                        .select_for_experts(m, 2304, 2304, 8, 128, block)
                        .unwrap();
                    let down = backend
                        .select_for_experts(m * 8, 2304, 1152, 1, 128, block)
                        .unwrap();
                    if block == 16 && m == 256 {
                        assert_eq!(launch.spec.name, "marlin_nvfp4_fast_m16_k64_n128_t128_s3");
                        assert_eq!(launch.grid, 4 * sms as u32);
                        assert_eq!(down.spec.name, "marlin_nvfp4_fast_m16_k64_n128_t128_s3");
                        assert_eq!(down.grid, 4 * sms as u32);
                    } else {
                        assert_eq!(
                            launch.spec.name,
                            format!("marlin_nvfp4_fast_m{block}_k64_n256_t128_s3")
                        );
                        assert_eq!(launch.grid, grid as u32);
                        assert_eq!(down.grid, (9 * (m * 8).min(128)).min(3 * sms as u32));
                    }
                }
            }
            assert_eq!(
                backend
                    .select_for_experts(64, 2304, 2304, 8, 4, 16)
                    .unwrap()
                    .grid,
                36
            );
        }
        let name = KERNEL_NAMES[LEGACY_KERNEL_COUNT];
        let forced = MarlinFastBackend::load(&ctx, &valid.0, Some(name)).unwrap();
        assert_eq!(forced.forced_moe_block_size(), Some(16));
        assert!(forced.select(64, 2304, 2304, 8).is_err());
        assert!(
            forced
                .select_for_experts(64, 2304, 2304, 8, 128, 8)
                .is_err()
        );
        assert_eq!(
            forced
                .select_for_experts(64, 2304, 2304, 8, 128, 16)
                .unwrap()
                .spec
                .name,
            name
        );

        write_mock_pack_with_names(&valid.0, &KERNEL_NAMES[..LEGACY_KERNEL_COUNT]);
        let legacy = MarlinFastBackend::load(&ctx, &valid.0, None).unwrap();
        assert!(!legacy.has_m16_kernels());
        assert!(legacy.select(64, 2304, 2304, 8).is_ok());
        assert!(
            legacy
                .select_for_experts(64, 2304, 2304, 8, 128, 16)
                .is_err()
        );
        assert!(MarlinFastBackend::load(&ctx, &valid.0, Some(name)).is_err());
        write_mock_pack_with_names(&valid.0, &KERNEL_NAMES[..LEGACY_KERNEL_COUNT + 1]);
        assert!(MarlinFastBackend::load(&ctx, &valid.0, None).is_err());
    }

    #[test]
    fn wave3_pack_keeps_fused_tiles_out_of_default_and_forced_selection() {
        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();
        let dir = TempDir::new("wave3");
        write_mock_swiglu_pack(&dir.0);
        let backend = MarlinFastBackend::load(&ctx, &dir.0, Some("auto")).unwrap();
        assert!(backend.has_swiglu_kernels());
        for m in 1..=256 {
            let plain = backend.select(m, 2304, 2304, 8).unwrap();
            let fused = backend.select_with_swiglu(m, 2304, 2304, 8, true).unwrap();
            assert_eq!(plain.spec.name, KERNEL_NAMES[4]);
            assert_eq!(fused.spec.name, SWIGLU_KERNEL_NAMES[1]);
            for block in [8, 16] {
                let plain = backend
                    .select_for_experts(m, 2304, 2304, 8, 128, block)
                    .unwrap();
                let fused = backend
                    .select_for_experts_with_swiglu(m, 2304, 2304, 8, 128, block, true)
                    .unwrap();
                assert!(!plain.spec.name.ends_with("_swiglu"));
                let expected = match (block, m >= 192) {
                    (8, _) => SWIGLU_KERNEL_NAMES[1],
                    (16, false) => SWIGLU_KERNEL_NAMES[2],
                    (16, true) => SWIGLU_KERNEL_NAMES[3],
                    _ => unreachable!(),
                };
                assert_eq!(fused.spec.name, expected);
            }
        }
        assert!(MarlinFastBackend::load(&ctx, &dir.0, Some(SWIGLU_KERNEL_NAMES[0])).is_err());
        let manifest = dir.0.join("manifest.json");
        let original = std::fs::read_to_string(&manifest).unwrap();
        let mut json: serde_json::Value = serde_json::from_str(&original).unwrap();
        json["kernels"][0]["constexprs"]["FUSE_SWIGLU"] = 0.into();
        std::fs::write(&manifest, json.to_string()).unwrap();
        assert!(MarlinFastBackend::load(&ctx, &dir.0, None).is_ok());
        json["kernels"][0]["constexprs"]["FUSE_SWIGLU"] = 1.into();
        std::fs::write(&manifest, json.to_string()).unwrap();
        assert!(MarlinFastBackend::load(&ctx, &dir.0, None).is_err());
        json["kernels"][0]["constexprs"]["FUSE_SWIGLU"] = 0.into();
        json["kernels"][KERNEL_NAMES.len()]["constexprs"]["FUSE_SWIGLU"] = 0.into();
        std::fs::write(&manifest, json.to_string()).unwrap();
        assert!(MarlinFastBackend::load(&ctx, &dir.0, None).is_err());
        let unknown = original.replace(SWIGLU_KERNEL_NAMES[0], "unknown_swiglu");
        std::fs::write(&manifest, unknown).unwrap();
        assert!(MarlinFastBackend::load(&ctx, &dir.0, None).is_err());
    }

    #[test]
    fn load_validates_sha256_abi_constexprs_smem_and_forced_config() {
        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();

        // Missing directory fails with Io.
        let missing = TempDir::new("missing");
        let err = MarlinFastBackend::load(&ctx, &missing.0, None)
            .err()
            .unwrap();
        assert!(matches!(err, ExecutorError::Io { .. }), "{err}");

        // Valid pack loads in auto mode and supports all Qwen MoE shapes.
        let valid = TempDir::new("valid");
        write_mock_pack(&valid.0);
        let backend = MarlinFastBackend::load(&ctx, &valid.0, Some("auto")).unwrap();
        for (prob_m, prob_n, prob_k, top_k, expected_grid) in [
            (1, 1280, 2560, 10, 74 * 2),
            (5, 1280, 2560, 10, 74 * 3),
            (40, 1280, 2560, 10, 74 * 3),
            (80, 1280, 2560, 10, 74 * 2),
            (10, 2560, 640, 1, 74 * 3),
            (50, 2560, 640, 1, 74 * 3),
            (400, 2560, 640, 1, 74 * 3),
            (800, 2560, 640, 1, 74 * 3),
        ] {
            let selected = backend.select(prob_m, prob_n, prob_k, top_k).unwrap();
            assert_eq!(selected.spec.name, "marlin_nvfp4_fast_m8_k64_n256_t128_s3");
            assert_eq!(selected.spec.constexprs["STAGES"], 3);
            assert_eq!(selected.grid, expected_grid);
            assert_eq!(selected.shared_memory, selected.spec.shared_memory_bytes);
        }

        // Every explicit variant override selects that exact kernel.
        for &name in &KERNEL_NAMES[..LEGACY_KERNEL_COUNT] {
            let forced = MarlinFastBackend::load(&ctx, &valid.0, Some(name)).unwrap();
            let sel_w13 = forced.select(40, 1280, 2560, 10).unwrap();
            let sel_w2 = forced.select(400, 2560, 640, 1).unwrap();
            assert_eq!(sel_w13.spec.name, name);
            assert_eq!(sel_w2.spec.name, name);
        }

        // Unknown config override is rejected cleanly.
        let err = MarlinFastBackend::load(&ctx, &valid.0, Some("not_a_kernel"))
            .err()
            .unwrap();
        assert!(
            matches!(err, ExecutorError::Manifest(ref msg) if msg.contains("unknown --marlin-moe-fast-config")),
            "{err}"
        );

        // Corrupt cubin fails with KernelHashMismatch.
        let corrupt = TempDir::new("corrupt");
        write_mock_pack(&corrupt.0);
        std::fs::write(corrupt.0.join("marlin_moe_fast.cubin"), b"corrupt").unwrap();
        let err = MarlinFastBackend::load(&ctx, &corrupt.0, None)
            .err()
            .unwrap();
        assert!(matches!(err, ExecutorError::KernelHashMismatch(_)), "{err}");

        // Wrong ABI type fails with KernelArgumentMismatch.
        let bad_abi = TempDir::new("badabi");
        write_mock_pack(&bad_abi.0);
        let text = std::fs::read_to_string(bad_abi.0.join("manifest.json")).unwrap();
        std::fs::write(
            bad_abi.0.join("manifest.json"),
            text.replacen(
                "\"use_fp32_reduce\", \"type\": \"i32\"",
                "\"use_fp32_reduce\", \"type\": \"i64\"",
                1,
            ),
        )
        .unwrap();
        let err = MarlinFastBackend::load(&ctx, &bad_abi.0, None)
            .err()
            .unwrap();
        assert!(
            matches!(err, ExecutorError::KernelArgumentMismatch(_)),
            "{err}"
        );

        // Wrong shared_memory_bytes fails with Manifest error.
        let bad_smem = TempDir::new("badsmem");
        write_mock_pack(&bad_smem.0);
        let text = std::fs::read_to_string(bad_smem.0.join("manifest.json")).unwrap();
        std::fs::write(
            bad_smem.0.join("manifest.json"),
            text.replacen(
                "\"shared_memory_bytes\": 21760",
                "\"shared_memory_bytes\": 21761",
                1,
            ),
        )
        .unwrap();
        let err = MarlinFastBackend::load(&ctx, &bad_smem.0, None)
            .err()
            .unwrap();
        assert!(
            matches!(err, ExecutorError::Manifest(ref msg) if msg.contains("shared-memory")),
            "{err}"
        );
    }

    #[test]
    fn qwen_fused_swiglu_pack_loads_repack_kernels_and_selects_all_blocks_and_m() {
        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();

        // Legacy 21-entry pack (without interleaved repack) loads cleanly and reports false.
        let legacy21 = TempDir::new("q13-legacy21");
        write_mock_m64_pack(&legacy21.0);
        let legacy_backend = MarlinFastBackend::load(&ctx, &legacy21.0, None).unwrap();
        assert!(!legacy_backend.has_interleaved_repack_kernels());
        assert!(!legacy_backend.has_qwen_fused_swiglu());

        // Partial (1-of-2) interleaved repack pack is rejected.
        let partial = TempDir::new("q13-partial");
        let partial_names = [
            KERNEL_NAMES.as_slice(),
            SWIGLU_KERNEL_NAMES.as_slice(),
            M32_KERNEL_NAMES.as_slice(),
            M32_N256_KERNEL_NAMES.as_slice(),
            M64_KERNEL_NAMES.as_slice(),
            &[REPACK_INTERLEAVED_KERNEL],
        ]
        .concat();
        write_mock_pack_with_names(&partial.0, &partial_names);
        assert!(MarlinFastBackend::load(&ctx, &partial.0, None).is_err());

        // Full 23-entry pack loads cleanly and reports has_qwen_fused_swiglu() == true.
        let full23 = TempDir::new("q13-full23");
        write_mock_qwen_swiglu_pack(&full23.0);
        for (name, regs) in M64_KERNEL_NAMES.into_iter().zip([174, 176, 168, 168]) {
            mock::set_function_registers(name, regs);
        }
        let mut backend = MarlinFastBackend::load(&ctx, &full23.0, Some("auto")).unwrap();
        assert!(backend.has_interleaved_repack_kernels());
        assert!(backend.has_qwen_fused_swiglu());

        // Verify Qwen W13 (N=1280, K=2560, top_k=10, E=512) selection for every
        // block_size in {8, 16, 32, 64}, prefer_m32_n256 in {false, true}, and M in 1..=4096.
        for prefer_n256 in [false, true] {
            backend.prefer_m32_n256 = prefer_n256;
            for prob_m in 1..=4096 {
                let m8_plain = backend
                    .select_with_swiglu(prob_m, 1280, 2560, 10, true)
                    .unwrap();
                assert_eq!(
                    m8_plain.spec.name,
                    "marlin_nvfp4_fast_m8_k64_n256_t128_s3_swiglu"
                );
                assert!(m8_plain.grid >= 1);

                for block_size in [8, 16, 32, 64] {
                    let launch = backend
                        .select_for_experts_with_swiglu(
                            prob_m, 1280, 2560, 10, 512, block_size, true,
                        )
                        .unwrap();
                    let expected = match (block_size, prefer_n256, prob_m * 10 >= 1536) {
                        (8, _, _) => "marlin_nvfp4_fast_m8_k64_n256_t128_s3_swiglu",
                        (16, _, false) => "marlin_nvfp4_fast_m16_k64_n256_t128_s3_swiglu",
                        (16, _, true) => "marlin_nvfp4_fast_m16_k64_n128_t128_s3_swiglu",
                        (32, false, _) => "marlin_nvfp4_fast_m32_k64_n128_t128_s3_swiglu",
                        (32, true, _) => "marlin_nvfp4_fast_m32_k64_n256_t128_s3_swiglu",
                        (64, false, _) => "marlin_nvfp4_fast_m64_k64_n128_t128_s3_swiglu",
                        (64, true, _) => "marlin_nvfp4_fast_m64_k64_n256_t256_s3_swiglu",
                        _ => unreachable!(),
                    };
                    assert_eq!(
                        launch.spec.name, expected,
                        "M={prob_m} block_size={block_size} prefer_n256={prefer_n256}"
                    );
                    assert!(launch.grid >= 1);
                }
            }
        }
    }

    #[test]
    fn qwen_moe_m8_grid4_uses_four_ctas_per_sm_for_w13_only() {
        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();
        let dir = TempDir::new("q23a-m8-grid4");
        write_mock_qwen_swiglu_pack(&dir.0);
        // Match silicon register count (123 regs) for m8_k64_n256_t128_s3[_swiglu].
        mock::set_function_registers("marlin_nvfp4_fast_m8_k64_n256_t128_s3", 123);
        mock::set_function_registers("marlin_nvfp4_fast_m8_k64_n256_t128_s3_swiglu", 123);
        let mut backend = MarlinFastBackend::load(&ctx, &dir.0, Some("auto")).unwrap();
        let sms = backend.sms as u32;
        assert!(!backend.m8_grid4);

        // Default (`m8_grid4 == false`): both W13 (N=1280, K=2560) and W2 (N=2560, K=640)
        // stay at 3 CTAs/SM across decode M=5.
        for fused in [false, true] {
            let w13_off = backend
                .select_with_swiglu(5, 1280, 2560, 10, fused)
                .unwrap();
            assert_eq!(w13_off.grid, sms * 3);
        }
        let w2_off = backend.select_with_swiglu(50, 2560, 640, 1, false).unwrap();
        assert_eq!(w2_off.grid, sms * 3);

        // Enabled (`m8_grid4 == true`): W13 decode (M=5, K=2560) lifts to 4 CTAs/SM,
        // while W2 (K=640), large prefill (M=80, K=2560), and M16 tiles keep their existing caps.
        backend.m8_grid4 = true;
        for fused in [false, true] {
            let w13_on = backend
                .select_with_swiglu(5, 1280, 2560, 10, fused)
                .unwrap();
            assert_eq!(w13_on.grid, sms * 4);
            let w13_large = backend
                .select_with_swiglu(80, 1280, 2560, 10, fused)
                .unwrap();
            assert_eq!(w13_large.grid, sms * 2);
            let m16_w13 = backend
                .select_for_experts_with_swiglu(5, 1280, 2560, 10, 512, 16, fused)
                .unwrap();
            assert_eq!(m16_w13.grid, sms * 3);
        }
        let w2_on = backend.select_with_swiglu(50, 2560, 640, 1, false).unwrap();
        assert_eq!(w2_on.grid, sms * 3);
    }

    #[test]
    fn dual_w13_global_scale_flag_validates_dual_legacy_and_rejects_mixed() {
        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();

        let dual_dir = TempDir::new("q33-dual");
        write_mock_pack_with_dual_scale(&dual_dir.0, true);
        let dual = MarlinFastBackend::load(&ctx, &dual_dir.0, None).unwrap();
        assert!(dual.has_dual_w13_global_scale());

        let legacy_dir = TempDir::new("q33-legacy");
        write_mock_pack_with_dual_scale(&legacy_dir.0, false);
        let legacy = MarlinFastBackend::load(&ctx, &legacy_dir.0, None).unwrap();
        assert!(!legacy.has_dual_w13_global_scale());

        // Mixed dual/legacy entries inside one pack must be rejected.
        let manifest_path = dual_dir.0.join("manifest.json");
        let original = std::fs::read_to_string(&manifest_path).unwrap();
        let mut json: serde_json::Value = serde_json::from_str(&original).unwrap();
        json["kernels"][0]["constexprs"]["dual_w13_global_scale"] = 0.into();
        std::fs::write(&manifest_path, json.to_string()).unwrap();
        assert!(MarlinFastBackend::load(&ctx, &dual_dir.0, None).is_err());

        // Invalid dual_w13_global_scale value (> 1) must be rejected.
        let mut bad: serde_json::Value = serde_json::from_str(&original).unwrap();
        bad["kernels"][0]["constexprs"]["dual_w13_global_scale"] = 2.into();
        std::fs::write(&manifest_path, bad.to_string()).unwrap();
        assert!(MarlinFastBackend::load(&ctx, &dual_dir.0, None).is_err());
    }

    #[test]
    fn m8_dp_optional_loading_selection_and_non_regression() {
        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();

        // Legacy 23-entry pack without M8 DP kernels loads cleanly with has_m8_dp_kernels() == false.
        let legacy23 = TempDir::new("d1-legacy23");
        write_mock_qwen_swiglu_pack(&legacy23.0);
        let legacy = MarlinFastBackend::load(&ctx, &legacy23.0, Some("auto")).unwrap();
        assert!(!legacy.has_m8_dp_kernels());
        assert!(!legacy.m8_dp);

        // Partial (2-of-4) M8 DP pack is rejected.
        let partial = TempDir::new("d1-partial");
        let partial_names = [
            KERNEL_NAMES.as_slice(),
            SWIGLU_KERNEL_NAMES.as_slice(),
            M32_KERNEL_NAMES.as_slice(),
            M32_N256_KERNEL_NAMES.as_slice(),
            M64_KERNEL_NAMES.as_slice(),
            &M8_DP_KERNEL_NAMES[..2],
            INTERLEAVED_REPACK_KERNEL_NAMES.as_slice(),
        ]
        .concat();
        write_mock_pack_with_names(&partial.0, &partial_names);
        assert!(MarlinFastBackend::load(&ctx, &partial.0, None).is_err());

        // Full 27-entry pack loads cleanly with has_m8_dp_kernels() == true.
        let full27 = TempDir::new("d1-full27");
        write_mock_m8_dp_pack(&full27.0);
        for name in M8_DP_KERNEL_NAMES {
            mock::set_function_registers(name, 118);
        }
        let mut backend = MarlinFastBackend::load(&ctx, &full27.0, Some("auto")).unwrap();
        let sms = backend.sms as u32;
        assert!(backend.has_m8_dp_kernels());
        assert!(!backend.m8_dp);
        assert_eq!(kernel_cache_size(64, 64, 3, 8), 14_080);
        assert_eq!(kernel_cache_size_dp(64, 64, 3, 8, true), 10_112);
        assert_eq!(kernel_cache_size_dp(64, 128, 3, 8, true), 17_024);

        // When m8_dp is OFF (default), DP kernels are never selected.
        for fused in [false, true] {
            let m1 = backend
                .select_with_swiglu(1, 1280, 2560, 10, fused)
                .unwrap();
            let m7 = backend
                .select_with_swiglu(7, 1280, 2560, 10, fused)
                .unwrap();
            let expected = if fused {
                "marlin_nvfp4_fast_m8_k64_n256_t128_s3_swiglu"
            } else {
                "marlin_nvfp4_fast_m8_k64_n256_t128_s3"
            };
            assert_eq!(m1.spec.name, expected);
            assert_eq!(m7.spec.name, expected);
        }

        // Enable m8_dp:
        backend.m8_dp = true;

        // M == 1 (MTP Layer 48): t32_n64 with fixed max_possible_tiles grid (200 W13, 400 W2).
        for fused in [false, true] {
            let w13_m1 = backend
                .select_with_swiglu(1, 1280, 2560, 10, fused)
                .unwrap();
            assert_eq!(
                w13_m1.spec.name,
                if fused {
                    "marlin_nvfp4_fast_m8_k64_n64_t32_s3_swiglu"
                } else {
                    "marlin_nvfp4_fast_m8_k64_n64_t32_s3"
                }
            );
            assert_eq!(w13_m1.grid, 200);
            assert_eq!(w13_m1.shared_memory, 10_112);
        }
        let w2_m1 = backend.select_with_swiglu(10, 2560, 640, 1, false).unwrap();
        assert_eq!(w2_m1.spec.name, "marlin_nvfp4_fast_m8_k64_n64_t32_s3");
        assert_eq!(w2_m1.grid, 400);
        assert_eq!(w2_m1.shared_memory, 10_112);

        // 2 <= M <= 8 (e.g., M=7 c1 target verify & M=8): t64_n128 with fixed grid <= sms * 6 = 444.
        for m in 2..=8 {
            for fused in [false, true] {
                let w13 = backend
                    .select_with_swiglu(m, 1280, 2560, 10, fused)
                    .unwrap();
                assert_eq!(
                    w13.spec.name,
                    if fused {
                        "marlin_nvfp4_fast_m8_k64_n128_t64_s3_swiglu"
                    } else {
                        "marlin_nvfp4_fast_m8_k64_n128_t64_s3"
                    }
                );
                assert_eq!(w13.grid, (sms * 6).min(m * 10 * 10));
                assert_eq!(w13.shared_memory, 17_024);
            }
            let w2 = backend
                .select_with_swiglu(m * 10, 2560, 640, 1, false)
                .unwrap();
            assert_eq!(w2.spec.name, "marlin_nvfp4_fast_m8_k64_n128_t64_s3");
            assert_eq!(w2.grid, (sms * 6).min(m * 10 * 20));
            assert_eq!(w2.shared_memory, 17_024);
        }

        // M > 8 (M=9, 16, 40, 80) and m16/m32/m64 remain 100% untouched.
        for m in [9, 16, 40, 80] {
            for fused in [false, true] {
                let w13 = backend
                    .select_with_swiglu(m, 1280, 2560, 10, fused)
                    .unwrap();
                assert_eq!(
                    w13.spec.name,
                    if fused {
                        "marlin_nvfp4_fast_m8_k64_n256_t128_s3_swiglu"
                    } else {
                        "marlin_nvfp4_fast_m8_k64_n256_t128_s3"
                    }
                );
            }
            let w2 = backend
                .select_with_swiglu(m * 10, 2560, 640, 1, false)
                .unwrap();
            assert_eq!(w2.spec.name, "marlin_nvfp4_fast_m8_k64_n256_t128_s3");
        }
        for block in [16, 32, 64] {
            let launch = backend
                .select_for_experts_with_swiglu(7, 1280, 2560, 10, 512, block, true)
                .unwrap();
            assert!(!M8_DP_KERNEL_NAMES.contains(&launch.spec.name.as_str()));
        }

        // Missing ZERO_LOCK_DP=1 on a DP entry is rejected.
        let manifest_path = full27.0.join("manifest.json");
        let original = std::fs::read_to_string(&manifest_path).unwrap();
        let mut bad: serde_json::Value = serde_json::from_str(&original).unwrap();
        for k in bad["kernels"].as_array_mut().unwrap() {
            if k["name"] == M8_DP_KERNEL_NAMES[0] {
                k["constexprs"]
                    .as_object_mut()
                    .unwrap()
                    .remove("ZERO_LOCK_DP");
            }
        }
        std::fs::write(&manifest_path, bad.to_string()).unwrap();
        assert!(MarlinFastBackend::load(&ctx, &full27.0, None).is_err());
    }

    #[test]
    fn wave_d10a_w2_dp_exact_smem_ctas12_and_w13_non_regression() {
        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();
        let full27 = TempDir::new("d10a-w2-dp");
        write_mock_m8_dp_pack(&full27.0);
        for name in M8_DP_KERNEL_NAMES {
            mock::set_function_registers(name, 96);
        }
        mock::set_function_registers("marlin_nvfp4_fast_m8_k64_n256_t128_s3", 123);
        mock::set_function_registers("marlin_nvfp4_fast_m8_k64_n256_t128_s3_swiglu", 123);
        let mut backend = MarlinFastBackend::load(&ctx, &full27.0, Some("auto")).unwrap();
        let sms = backend.sms as u32;
        assert!(!backend.w2_dp);
        assert!(!backend.m8_dp);

        // Enable only w2_dp (and m8_grid4 as in production Q50 stack).
        backend.w2_dp = true;
        backend.m8_grid4 = true;

        // M == 1 (Layer 48): BOTH W13 and W2 use t32_n64[_swiglu] with exact 10,112 B smem.
        for fused in [false, true] {
            let w13_m1 = backend
                .select_with_swiglu(1, 1280, 2560, 10, fused)
                .unwrap();
            assert_eq!(
                w13_m1.spec.name,
                if fused {
                    "marlin_nvfp4_fast_m8_k64_n64_t32_s3_swiglu"
                } else {
                    "marlin_nvfp4_fast_m8_k64_n64_t32_s3"
                }
            );
            assert_eq!(w13_m1.grid, 200);
            assert_eq!(w13_m1.shared_memory, 10_112);
        }
        let w2_m1 = backend.select_with_swiglu(10, 2560, 640, 1, false).unwrap();
        assert_eq!(w2_m1.spec.name, "marlin_nvfp4_fast_m8_k64_n64_t32_s3");
        assert_eq!(w2_m1.grid, 400);
        assert_eq!(w2_m1.shared_memory, 10_112);

        // M = 2..=8: W2 uses t32_n64 at up to 12 CTAs/SM (exact 10,112 B smem),
        // while W13 (prob_k = 2560) stays 100% untouched on n256_t128_s3[_swiglu] at 4 CTAs/SM!
        for m in 2..=8 {
            let w2 = backend
                .select_with_swiglu(m * 10, 2560, 640, 1, false)
                .unwrap();
            assert_eq!(w2.spec.name, "marlin_nvfp4_fast_m8_k64_n64_t32_s3");
            assert_eq!(w2.grid, (sms * 12).min(m * 10 * 40));
            assert_eq!(w2.shared_memory, 10_112);

            for fused in [false, true] {
                let w13 = backend
                    .select_with_swiglu(m, 1280, 2560, 10, fused)
                    .unwrap();
                assert_eq!(
                    w13.spec.name,
                    if fused {
                        "marlin_nvfp4_fast_m8_k64_n256_t128_s3_swiglu"
                    } else {
                        "marlin_nvfp4_fast_m8_k64_n256_t128_s3"
                    }
                );
                assert_eq!(w13.grid, sms * 4);
            }
        }

        // M > 8 (pairs > 80) stays 100% untouched on Stream-K n256_t128_s3.
        let w2_m9 = backend.select_with_swiglu(90, 2560, 640, 1, false).unwrap();
        assert_eq!(w2_m9.spec.name, "marlin_nvfp4_fast_m8_k64_n256_t128_s3");
    }

    #[test]
    fn wave_d10a_accepts_legacy_d1_dp_smem_and_exact_dp_smem() {
        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();
        let legacy_pack = TempDir::new("d10a-legacy-d1-dp-smem");
        write_mock_m8_dp_pack(&legacy_pack.0);
        let manifest_path = legacy_pack.0.join("manifest.json");
        let mut parsed: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&manifest_path).unwrap()).unwrap();
        for k in parsed["kernels"].as_array_mut().unwrap() {
            match k["name"].as_str() {
                Some(
                    "marlin_nvfp4_fast_m8_k64_n64_t32_s3"
                    | "marlin_nvfp4_fast_m8_k64_n64_t32_s3_swiglu",
                ) => {
                    k["shared_memory_bytes"] = serde_json::json!(14_080);
                }
                Some(
                    "marlin_nvfp4_fast_m8_k64_n128_t64_s3"
                    | "marlin_nvfp4_fast_m8_k64_n128_t64_s3_swiglu",
                ) => {
                    k["shared_memory_bytes"] = serde_json::json!(21_760);
                }
                _ => {}
            }
        }
        std::fs::write(&manifest_path, parsed.to_string()).unwrap();

        // Legacy Wave D1 pack loads cleanly when --qwen-moe-w2-dp is off.
        let backend = MarlinFastBackend::load(&ctx, &legacy_pack.0, Some("auto")).unwrap();
        assert!(!backend.w2_dp);
        assert!(backend.has_m8_dp_kernels());

        // Bogus DP SMEM size is still rejected.
        for k in parsed["kernels"].as_array_mut().unwrap() {
            if k["name"] == "marlin_nvfp4_fast_m8_k64_n64_t32_s3" {
                k["shared_memory_bytes"] = serde_json::json!(12_000);
            }
        }
        std::fs::write(&manifest_path, parsed.to_string()).unwrap();
        assert!(MarlinFastBackend::load(&ctx, &legacy_pack.0, Some("auto")).is_err());
    }

    #[test]
    fn wave_p3_w2_dp_batch_lifts_pairs_cap_to_640_for_w2_only() {
        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();
        let sms = ctx.multi_processor_count().unwrap() as u32;
        let pack = TempDir::new("p3-w2-dp-batch");
        write_mock_m8_dp_pack(&pack.0);
        let mut backend = MarlinFastBackend::load(&ctx, &pack.0, Some("auto")).unwrap();
        backend.m8_grid4 = true;
        backend.w2_dp = true;
        assert!(!backend.w2_dp_batch);

        // Default w2_dp_batch=false: M=20 (pairs=200) on W2 stays on non-DP n256_t128_s3.
        let w2_off = backend
            .select_with_swiglu(200, 2560, 640, 1, false)
            .unwrap();
        assert_eq!(w2_off.spec.name, "marlin_nvfp4_fast_m8_k64_n256_t128_s3");

        // Enable w2_dp_batch=true: W2 (K<=640) at pairs=200, 400, 640 (M=20, 40, 64) selects
        // m8_k64_n64_t32_s3 zero-lock DP with fixed graph-safe grid = sms * 12.
        backend.w2_dp_batch = true;
        for m in [20u32, 40, 64] {
            let w2 = backend
                .select_with_swiglu(m * 10, 2560, 640, 1, false)
                .unwrap();
            assert_eq!(w2.spec.name, "marlin_nvfp4_fast_m8_k64_n64_t32_s3");
            assert_eq!(w2.grid, sms * 12);

            // W13 (K=2560) at M>=2 stays 100% untouched on n256_t128_s3[_swiglu].
            for fused in [false, true] {
                let w13 = backend
                    .select_with_swiglu(m, 1280, 2560, 10, fused)
                    .unwrap();
                assert_eq!(
                    w13.spec.name,
                    if fused {
                        "marlin_nvfp4_fast_m8_k64_n256_t128_s3_swiglu"
                    } else {
                        "marlin_nvfp4_fast_m8_k64_n256_t128_s3"
                    }
                );
            }
        }

        // Above pairs > 640 (M=65 -> pairs=650), W2 falls back cleanly to Stream-K n256_t128_s3.
        let w2_m65 = backend
            .select_with_swiglu(650, 2560, 640, 1, false)
            .unwrap();
        assert_eq!(w2_m65.spec.name, "marlin_nvfp4_fast_m8_k64_n256_t128_s3");
    }

    #[test]
    fn sm80_register_limit_allows_4_ctas_per_sm_at_128_regs_128_threads() {
        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();
        let sms = ctx.multi_processor_count().unwrap() as u32;
        let pack = TempDir::new("m8-grid4-128reg");
        write_mock_m8_dp_pack(&pack.0);
        let mut backend = MarlinFastBackend::load(&ctx, &pack.0, Some("auto")).unwrap();
        backend.m8_grid4 = true;
        // Force registers = 128 on m8_k64_n256_t128_s3_swiglu: SM80 holds 65,536 / (128 * 128) = 4 CTAs/SM.
        for cfg in &mut backend.gemms {
            if cfg.spec.name == "marlin_nvfp4_fast_m8_k64_n256_t128_s3_swiglu" {
                cfg.registers = 128;
            }
        }
        let launch = backend.select_with_swiglu(8, 1280, 2560, 10, true).unwrap();
        assert_eq!(
            launch.spec.name,
            "marlin_nvfp4_fast_m8_k64_n256_t128_s3_swiglu"
        );
        assert_eq!(launch.grid, sms * 4);
    }

    #[test]
    fn qwen_moe_m32_grid3_lifts_large_prefill_to_three_ctas_per_sm() {
        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();
        let sms = ctx.multi_processor_count().unwrap() as u32;
        let pack = TempDir::new("m32-grid3");
        write_mock_qwen_swiglu_pack(&pack.0);
        let mut backend = MarlinFastBackend::load(&ctx, &pack.0, Some("auto")).unwrap();
        backend.prefer_m32_n256 = true;
        // Ensure M32 n256_t128_s3 fits 3 CTAs/SM in registers (<= 160) & smem.
        for cfg in &mut backend.gemms {
            if cfg.spec.constexprs.get("MOE_BLOCK_SIZE") == Some(&32) {
                cfg.registers = 152;
            }
        }
        let off = backend
            .select_for_experts_with_swiglu(256, 1280, 2560, 10, 512, 32, true)
            .unwrap();
        assert_eq!(off.grid, sms * 2);

        backend.m32_grid3 = true;
        let on = backend
            .select_for_experts_with_swiglu(256, 1280, 2560, 10, 512, 32, true)
            .unwrap();
        assert_eq!(on.grid, sms * 3);
    }

    #[test]
    fn sm86_max_shared_memory_validates_and_selects_all_fast_marlin_tiles() {
        const SM86_MAX_SHARED: i32 = 101_376;
        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();
        let pack = TempDir::new("sm86-marlin-fast");
        let all_names: Vec<_> = KERNEL_NAMES
            .into_iter()
            .chain(SWIGLU_KERNEL_NAMES)
            .chain(M32_KERNEL_NAMES)
            .chain(M32_N256_KERNEL_NAMES)
            .chain(M64_KERNEL_NAMES)
            .chain(M8_DP_KERNEL_NAMES)
            .chain([M8_DP_V2_KERNEL_NAME])
            .collect();
        write_mock_pack_with_names(&pack.0, &all_names);

        let manifest = KernelManifest::read_native(&pack.0, "marlin_moe_fast").unwrap();
        let prepared = MarlinFastBackend::prepare(&pack.0, None, manifest, SM86_MAX_SHARED)
            .expect("all marlin_moe_fast tiles must fit SM86 99 KiB opt-in smem");
        assert_eq!(prepared.max_shared, SM86_MAX_SHARED);

        let mut backend = MarlinFastBackend::load_prepared_with_spec(
            &ctx,
            prepared,
            84,
            QwenModelSpec::QWEN4_35B_A3B,
        )
        .unwrap();
        for (block_size, m, n, k, fused) in [
            (8, 1, 1024, 2048, true),
            (8, 8, 2048, 512, false),
            (16, 64, 1024, 2048, true),
            (32, 256, 1024, 2048, true),
            (64, 1024, 1024, 2048, true),
        ] {
            let launch = backend
                .select_for_experts_with_swiglu(m, n, k, 8, 64, block_size, fused)
                .unwrap();
            assert!(launch.grid > 0);
            assert!(launch.shared_memory <= (SM86_MAX_SHARED - 512) as u32);
        }
        // Also exercise zero-lock DP selection path at SM86 max_shared (no integer underflow).
        backend.m8_dp = true;
        backend.w2_dp = true;
        let dp_w13 = backend
            .select_for_experts_with_swiglu(1, 1024, 2048, 8, 8, 8, true)
            .unwrap();
        assert!(dp_w13.grid > 0 && dp_w13.shared_memory <= (SM86_MAX_SHARED - 512) as u32);

        // Verify loading an sm_86 manifest on the mock SM80 device is rejected by validate_device.
        let sm86_text = std::fs::read_to_string(pack.0.join("manifest.json"))
            .unwrap()
            .replace("\"architecture\": 80", "\"architecture\": 86");
        std::fs::write(pack.0.join("manifest.json"), sm86_text).unwrap();
        let err = MarlinFastBackend::load(&ctx, &pack.0, None)
            .err()
            .expect("sm_86 pack must be rejected on SM80 device");
        assert!(err.to_string().contains("sm_86"), "{err}");
    }

    #[test]
    fn select_for_dense_qwen38_27b_avoids_down_proj_lock_contention() {
        mock::reset();
        let pack = TempDir::new("marlin_fast_dense_27b");
        write_mock_m8_dp_pack(&pack.0);
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();

        for sms in [74i32, 108i32] {
            let manifest = KernelManifest::read_native(&pack.0, "marlin_moe_fast").unwrap();
            let prepared = MarlinFastBackend::prepare(&pack.0, None, manifest, 166_912).unwrap();
            let mut backend = MarlinFastBackend::load_prepared_with_spec(
                &ctx,
                prepared,
                sms,
                QwenModelSpec::QWEN38_FLASH_NEXT,
            )
            .unwrap();
            backend.m8_grid4 = true;

            for m in [1u32, 8u32] {
                // Fused W13 [34816, 5120] -> single-K-warp n256_t128_s3_swiglu at full multi-CTA grid
                let w13 = backend.select_for_dense(m, 34_816, 5_120, true).unwrap();
                assert_eq!(w13.spec.name, "marlin_nvfp4_fast_m8_k64_n256_t128_s3_swiglu");
                assert!(w13.grid >= sms as u32 * 3, "sms={sms} w13 grid={}", w13.grid);
                assert!(w13.grid <= sms as u32 * 4);

                // Separate gate/up [17408, 5120] -> single-K-warp n256_t128_s3
                let gu = backend.select_for_dense(m, 17_408, 5_120, false).unwrap();
                assert_eq!(gu.spec.name, "marlin_nvfp4_fast_m8_k64_n256_t128_s3");
                assert!(gu.grid >= sms as u32 * 3);

                // Narrow-N deep-K down_proj [5120, 17408] -> avoids 15-way n256 lock contention
                let down = backend.select_for_dense(m, 5_120, 17_408, false).unwrap();
                let down_tn = down.spec.constexprs["THREAD_N"];
                let down_n_tiles = 5_120 / down_tn;
                assert!(
                    down.grid.div_ceil(down_n_tiles) <= 6,
                    "sms={sms} down_proj {} had high lock contention (grid={} n_tiles={})",
                    down.spec.name,
                    down.grid,
                    down_n_tiles
                );
                assert_eq!(
                    down.spec.name,
                    "marlin_nvfp4_fast_m8_k128_n64_t128_s3",
                    "expected 4-CTA/SM 80-N-tile k128_n64_t128_s3 for down_proj, got {}",
                    down.spec.name
                );
                assert_eq!(down.grid, sms as u32 * 4);
            }
        }
    }

    #[test]
    fn select_for_dense_qwen38_27b_uses_dp_v2_for_fused_w13_when_enabled() {
        mock::reset();
        let pack = TempDir::new("marlin_fast_dense_27b_dp_v2");
        let names = [
            KERNEL_NAMES.as_slice(),
            SWIGLU_KERNEL_NAMES.as_slice(),
            M32_KERNEL_NAMES.as_slice(),
            M32_N256_KERNEL_NAMES.as_slice(),
            M64_KERNEL_NAMES.as_slice(),
            M8_DP_KERNEL_NAMES.as_slice(),
            &[M8_DP_V2_KERNEL_NAME],
            INTERLEAVED_REPACK_KERNEL_NAMES.as_slice(),
        ]
        .concat();
        write_mock_pack_with_names(&pack.0, &names);
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();

        let manifest = KernelManifest::read_native(&pack.0, "marlin_moe_fast").unwrap();
        let prepared = MarlinFastBackend::prepare(&pack.0, None, manifest, 166_912).unwrap();
        let mut backend = MarlinFastBackend::load_prepared_with_spec(
            &ctx,
            prepared,
            74,
            QwenModelSpec::QWEN38_FLASH_NEXT,
        )
        .unwrap();
        backend.m8_grid4 = true;
        backend.dp_v2 = true;

        for m in [1u32, 8u32] {
            let w13 = backend.select_for_dense(m, 34_816, 5_120, true).unwrap();
            assert_eq!(w13.spec.name, M8_DP_V2_KERNEL_NAME);
            assert_eq!(w13.grid, 272);

            let down = backend.select_for_dense(m, 5_120, 17_408, false).unwrap();
            assert_eq!(down.spec.name, "marlin_nvfp4_fast_m8_k128_n64_t128_s3");
            assert_eq!(down.grid, 74 * 4);
        }
    }

    #[test]
    fn m1_w2_avoids_n256_underfill_on_122_and_126_sms() {
        mock::reset();
        let pack = TempDir::new("marlin_fast_a100_w2_scaling");
        let names = [
            KERNEL_NAMES.as_slice(),
            SWIGLU_KERNEL_NAMES.as_slice(),
            M32_KERNEL_NAMES.as_slice(),
            M32_N256_KERNEL_NAMES.as_slice(),
            M64_KERNEL_NAMES.as_slice(),
            M8_DP_KERNEL_NAMES.as_slice(),
        ]
        .concat();
        write_mock_pack_with_names(&pack.0, &names);
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();
        let manifest = KernelManifest::read_native(&pack.0, "marlin_moe_fast").unwrap();

        // Qwen4-35B M=1 W2 (N=2048, top_k=8 -> 64 n256 tiles vs 128 n128 / 256 n64 tiles):
        // On 122/126 SMs, n256 leaves 58-62 SMs idle, so select_impl picks a finer tile filling the GPU.
        for sms in [108, 122, 126] {
            let prepared =
                MarlinFastBackend::prepare(&pack.0, None, manifest.clone(), 166_912).unwrap();
            let backend = MarlinFastBackend::load_prepared_with_spec(
                &ctx,
                prepared,
                sms,
                QwenModelSpec::QWEN4_35B_A3B,
            )
            .unwrap();
            let w2 = backend.select(1, 2_048, 512, 8).unwrap();
            assert_ne!(
                w2.spec.name,
                "marlin_nvfp4_fast_m8_k64_n256_t128_s3",
                "sms={sms} must not pick single-K-warp n256_t128 clamped to 64 CTAs"
            );
            assert!(
                w2.grid >= sms as u32,
                "sms={sms} expected grid >= sms (zero idle SMs), got {} ({})",
                w2.grid,
                w2.spec.name
            );
        }
    }
}
