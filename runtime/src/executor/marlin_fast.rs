//! Opt-in SM80 Marlin NVFP4 MoE fast kernel backend (Unit P11).
//!
//! Built with `tools/build_kernels.py --set marlin_moe_fast` from
//! `kernels/marlin_moe_fast/marlin_moe_fast.cu` (`sm80-cuda-kernels/v1` manifest).
//! Shares `MarlinBackend`'s repacked weights, scales, global scales, `locks`,
//! `c_tmp`, `gate_up`, and alignment kernels — zero extra VRAM and zero extra
//! repack cost.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use crate::cuda::{Context, Function};

use super::ExecutorError;
use super::grid::Grid;
use super::manifest::{KernelManifest, KernelSpec, VerifiedCubins, verify_cubins};
use super::marlin::{EXPERTS, MarlinLaunch};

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
    images: VerifiedCubins,
    max_shared: i32,
    forced_config: Option<String>,
}

pub(crate) struct MarlinFastBackend<'ctx> {
    gemms: Vec<FastGemmConfig>,
    functions: HashMap<String, Function<'ctx>>,
    sms: i32,
    max_shared: i32,
    forced_config: Option<String>,
    pub(crate) prefer_m32_n256: bool,
}

impl<'ctx> MarlinFastBackend<'ctx> {
    pub fn load(
        ctx: &'ctx Context,
        directory: &Path,
        config_override: Option<&str>,
    ) -> Result<Self, ExecutorError> {
        let manifest = KernelManifest::read_native(directory, "marlin_moe_fast")?;
        let sms = ctx.multi_processor_count()?;
        let max_shared = ctx.max_shared_memory_per_block_optin()?;
        if sms <= 0 || max_shared <= 0 {
            return Err(ExecutorError::Manifest(
                "invalid SM/shared-memory device attributes".to_owned(),
            ));
        }
        let prepared = Self::prepare(directory, config_override, manifest, max_shared)?;
        Self::load_prepared(ctx, prepared, sms)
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
        let m64_names: Vec<_> = M64_KERNEL_NAMES
            .into_iter()
            .filter(|name| specs.contains_key(*name))
            .collect();
        let legacy_names = match specs.len() - m64_names.len() {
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

        let specs: Vec<_> = legacy_names
            .iter()
            .copied()
            .chain(m64_names)
            .map(|name| {
                specs
                    .remove(name)
                    .expect("validated fast Marlin kernel set")
            })
            .collect();
        for spec in &specs {
            validate_gemm_config(spec, max_shared - 512)?;
        }
        let images = verify_cubins(directory, &specs)?;
        Ok(PreparedMarlinFast {
            specs,
            images,
            max_shared,
            forced_config,
        })
    }

    pub(super) fn load_prepared(
        ctx: &'ctx Context,
        prepared: PreparedMarlinFast,
        sms: i32,
    ) -> Result<Self, ExecutorError> {
        let PreparedMarlinFast {
            specs,
            images,
            max_shared,
            forced_config,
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

        Ok(Self {
            gemms,
            functions,
            sms,
            max_shared,
            forced_config,
            prefer_m32_n256: false,
        })
    }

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

    pub fn has_m64_n256_kernels(&self, fuse_swiglu: bool) -> bool {
        self.functions.contains_key(M64_KERNEL_NAMES[1])
            && (!fuse_swiglu || self.functions.contains_key(M64_KERNEL_NAMES[3]))
    }

    pub fn m32_n256_enabled(&self) -> bool {
        self.prefer_m32_n256 || self.forced_config.as_deref() == Some(M32_N256_KERNEL_NAMES[0])
    }

    pub fn forced_moe_block_size(&self) -> Option<u32> {
        let name = self.forced_config.as_ref()?;
        self.gemms
            .iter()
            .find(|cfg| &cfg.spec.name == name)
            .map(|cfg| cfg.spec.constexprs["MOE_BLOCK_SIZE"])
    }

    pub fn select_for_experts(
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
        let est_active = prob_m
            .saturating_mul(top_k)
            .min(num_experts.unwrap_or(EXPERTS as u32));
        for config in &self.gemms {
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
            let prefer_n256 = !dense_prefill && no_tb_reduce;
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
        let reg_size = config.registers.max(1) as u32 * threads * 4;
        // Clamp to <= 4 CTAs/SM so grid <= sms * 4, matching MarlinBackend's
        // shared locks and c_tmp scratch slots.
        let single_k_warp = thread_n == 256 && threads == 128;
        let pairs = prob_m.saturating_mul(top_k);
        let large_prefill = if tile_limit.is_some() {
            prob_k >= 2304 && pairs >= 512
        } else {
            prob_k >= 2560 && prob_m >= 64
        };
        let max_ctas_per_sm = match (single_k_warp, large_prefill) {
            (true, true) => 2,
            (true, false) => 3,
            (false, _) => 4,
        };
        let register_limit = if config.spec.constexprs["MOE_BLOCK_SIZE"] == 64 {
            m64_ctas_per_sm(config.registers, threads)
        } else {
            255 * 1024 / reg_size
        };
        let mut allow = register_limit
            .min(self.max_shared as u32 / (cache + 1536))
            .clamp(1, max_ctas_per_sm);
        let work = (prob_n / thread_n).saturating_mul(pairs).saturating_mul(4);
        if work < self.sms as u32 * allow {
            allow = (work / self.sms as u32).max(1);
        }
        let max_per_cta = if allow > 1 {
            self.max_shared as u32 / allow - 1024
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
}

pub(crate) fn kernel_cache_size(
    thread_k: u32,
    thread_n: u32,
    stages: u32,
    moe_block_size: u32,
) -> u32 {
    let tb_groups = thread_k.div_ceil(GROUP_SIZE);
    let sh_b = stages * (thread_k * thread_n / 8) * 4;
    let m_rows = moe_block_size.max(16);
    let sh_a = stages * m_rows * thread_k * 2;
    let sh_red = m_rows * (thread_n + 8) * 2;
    let sh_bias = thread_n * 2;
    let tmp = sh_b.max(sh_red).max(sh_b.min(sh_red) + sh_bias);
    // Match the conservative byte count of legacy m8 manifests and their occupancy.
    let scale_bytes = if moe_block_size == 8 { 2 } else { 1 };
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
    if spec.constexprs != expected_constexprs || spec.num_warps * 32 != expected_threads {
        return Err(ExecutorError::Manifest(format!(
            "invalid marlin_moe_fast config for {}",
            spec.name
        )));
    }
    let cache = kernel_cache_size(expected_k, expected_n, expected_stages, block_size);
    if cache != spec.shared_memory_bytes || cache as i32 > max_shared {
        return Err(ExecutorError::Manifest(format!(
            "wrong marlin_moe_fast shared-memory size for {} (expected {cache}, got {})",
            spec.name, spec.shared_memory_bytes
        )));
    }
    Ok(())
}

fn validate_abi(spec: &KernelSpec) -> Result<(), ExecutorError> {
    if spec.entry_symbol != spec.name
        || !(KERNEL_NAMES.contains(&spec.name.as_str())
            || SWIGLU_KERNEL_NAMES.contains(&spec.name.as_str())
            || M32_KERNEL_NAMES.contains(&spec.name.as_str())
            || M32_N256_KERNEL_NAMES.contains(&spec.name.as_str())
            || M64_KERNEL_NAMES.contains(&spec.name.as_str()))
    {
        return Err(ExecutorError::Manifest(format!(
            "unknown marlin_moe_fast kernel {}",
            spec.name
        )));
    }
    const EXPECTED_ARGS: &[(&str, &str)] = &[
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
    let actual: Vec<_> = spec
        .arguments
        .iter()
        .map(|arg| (arg.name.as_str(), arg.argument_type.as_str()))
        .collect();
    if actual != EXPECTED_ARGS {
        return Err(ExecutorError::KernelArgumentMismatch(spec.name.clone()));
    }
    let expected_grid = Grid::parse("(1, 1, 1)")?;
    if spec.grid != expected_grid {
        return Err(ExecutorError::Manifest(format!(
            "invalid marlin_moe_fast grid for {}: expected (1, 1, 1)",
            spec.name
        )));
    }
    Ok(())
}

#[cfg(test)]
pub(crate) fn write_mock_pack(directory: &Path) {
    write_mock_pack_with_names(directory, &KERNEL_NAMES);
}

#[cfg(test)]
pub(crate) fn write_mock_swiglu_pack(directory: &Path) {
    write_mock_pack_with_names(
        directory,
        &[KERNEL_NAMES.as_slice(), SWIGLU_KERNEL_NAMES.as_slice()].concat(),
    );
}

#[cfg(test)]
pub(crate) fn write_mock_m32_pack(directory: &Path, include_n256: bool) {
    let names = [
        KERNEL_NAMES.as_slice(),
        SWIGLU_KERNEL_NAMES.as_slice(),
        M32_KERNEL_NAMES.as_slice(),
        if include_n256 {
            &M32_N256_KERNEL_NAMES
        } else {
            &[]
        },
    ]
    .concat();
    write_mock_pack_with_names(directory, &names);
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
fn write_mock_pack_with_names(directory: &Path, names: &[&str]) {
    use crate::execution_package::sha256;
    use std::fmt::Write as _;

    std::fs::create_dir_all(directory).unwrap();
    let image = b"mock marlin_moe_fast cubin";
    std::fs::write(directory.join("marlin_moe_fast.cubin"), image).unwrap();
    let digest = sha256(image).hex();

    let args = [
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
    let mut args_json = String::new();
    for (idx, (a_name, a_ty)) in args.iter().enumerate() {
        if idx > 0 {
            args_json.push_str(", ");
        }
        let _ = write!(
            args_json,
            "{{\"name\": \"{a_name}\", \"type\": \"{a_ty}\"}}"
        );
    }

    let mut json = String::from(
        "{\n  \"format\": \"sm80-cuda-kernels/v1\",\n  \"target\": {\"backend\": \"cuda\", \"architecture\": 80, \"warp_size\": 32},\n  \"kernels\": [\n",
    );
    for (idx, name) in names.iter().enumerate() {
        let (tk, tn, threads, stages, block_size) = expected_config(name).unwrap();
        let shared = kernel_cache_size(tk, tn, stages, block_size);
        let fuse_constexpr = if name.ends_with("_swiglu") {
            ", \"FUSE_SWIGLU\": 1"
        } else {
            ""
        };
        if idx > 0 {
            json.push_str(",\n");
        }
        let _ = write!(
            json,
            "    {{\"name\": \"{name}\", \"entry_symbol\": \"{name}\", \"arguments\": [{args_json}], \"hidden_arguments\": [], \"constexprs\": {{\"MOE_BLOCK_SIZE\": {block_size}, \"THREAD_K\": {tk}, \"THREAD_N\": {tn}, \"THREADS\": {threads}, \"STAGES\": {stages}, \"GROUP_BLOCKS\": 1{fuse_constexpr}}}, \"num_warps\": {}, \"num_stages\": {stages}, \"shared_memory_bytes\": {shared}, \"grid\": \"(1, 1, 1)\", \"cubin\": \"marlin_moe_fast.cubin\", \"sha256\": \"{digest}\"}}",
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
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static COUNTER: AtomicUsize = AtomicUsize::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(label: &str) -> Self {
            let id = COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "sm80-marlin-fast-{label}-{}-{id}",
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
        let valid = TempDir::new("inkling");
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
                        assert_eq!(launch.grid, 3 * sms as u32);
                        assert_eq!(down.spec.name, "marlin_nvfp4_fast_m16_k64_n128_t128_s3");
                        assert_eq!(down.grid, 3 * sms as u32);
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
}
