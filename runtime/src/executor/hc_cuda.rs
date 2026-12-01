//! Raw SM80 CUDA Hyper-Connections backend (Wave Q5d v3 Tensor-Core + Wave Q26-up).
//!
//! Sources live in `kernels/hc_cuda/hc_cuda.cu` and compile with
//! `tools/build_kernels.py --set hc_cuda` (`sm80-cuda-kernels/v1`).
//! Replaces the 3 Triton elementwise kernels + 2 cuBLASLt GEMMs in
//! `launch_mix_fused` with 3 lean high-bandwidth SM80 Tensor-Core CUDA launches and
//! **86,184 B** (`84 KiB` FP32 split-K partials + `168 B` self-cleaning `u32` counters,
//! allocated only when `--qwen-hc-cuda` is enabled):
//! - `hc_combine_norm_cuda` (arbitrary `tokens >= 1`, grid `(M, 4, 1)`, block `256`)
//! - `hc_down_{bf16,w8a16}_fused_cuda` (`1 <= M <= qwen_hc_cuda_max_m <= 16`,
//!   `N` in `{320, 336}`, `K = 10240`, grid `(cdiv(N, 8), 4, 1)`, block `256`)
//! - `hc_up_gated_mix_{bf16,w8a16}_cuda` (`1 <= M <= qwen_hc_cuda_max_m <= 16`,
//!   grid `(cdiv(2560, 8), 1, 1)` = `(320, 1, 1)`, block `128`)
//!
//! Two additional Wave Q26-up entry points are loaded when present (and required when
//! `--qwen-hc-up-repacked` is enabled, keeping legacy 5-entry packs backward compatible
//! when `--qwen-hc-up-repacked` is off):
//! - `hc_up_repack_w8a16_cuda`: one-time load-time bijection repack of row-major
//!   `int8` `W_up_q[10240, 320]` into MMA-ready layout (`0 B` extra steady-state VRAM)
//! - `hc_up_gated_mix_w8a16_repacked_cuda`: skips per-step `permute_s8x16_for_mma`
//!   warp shuffles (0.00000 bit-exact with `hc_up_gated_mix_w8a16_cuda`).

use std::collections::HashMap;
use std::path::Path;
#[cfg(test)]
use std::path::PathBuf;

use crate::cuda::{Context, DeviceBuffer, Function, KernelArg, LaunchConfig, Stream};
#[cfg(test)]
use crate::execution_package::sha256;

use super::ExecutorError;
use super::grid::Grid;
use super::manifest::{KernelManifest, KernelSpec};

pub(crate) const COMBINE_NORM_KERNEL: &str = "hc_combine_norm_cuda";
pub(crate) const DOWN_BF16_FUSED_KERNEL: &str = "hc_down_bf16_fused_cuda";
pub(crate) const DOWN_W8A16_FUSED_KERNEL: &str = "hc_down_w8a16_fused_cuda";
pub(crate) const UP_GATED_MIX_BF16_KERNEL: &str = "hc_up_gated_mix_bf16_cuda";
pub(crate) const UP_GATED_MIX_W8A16_KERNEL: &str = "hc_up_gated_mix_w8a16_cuda";
pub(crate) const UP_REPACK_W8A16_KERNEL: &str = "hc_up_repack_w8a16_cuda";
pub(crate) const UP_GATED_MIX_W8A16_REPACKED_KERNEL: &str = "hc_up_gated_mix_w8a16_repacked_cuda";
pub(crate) const REPACK_DOWN_W8A16_KERNEL: &str = "hc_repack_down_w8a16_cuda";
pub(crate) const COMBINE_NORM_DOWN_W8A16_REPACKED_M8_KERNEL: &str =
    "hc_combine_norm_down_w8a16_repacked_m8_cuda";
pub(crate) const DOWN_W8A16_REPACKED_FUSED_KERNEL: &str = "hc_down_w8a16_repacked_fused_cuda";
pub(crate) const UP_GATED_MIX_W8A16_REPACKED_M8_KERNEL: &str =
    "hc_up_gated_mix_w8a16_repacked_m8_cuda";
pub(crate) const DOWN_W8A16_REPACKED_FUSED_M64_KERNEL: &str =
    "hc_down_w8a16_repacked_fused_m64_cuda";
pub(crate) const UP_GATED_MIX_W8A16_REPACKED_M64_KERNEL: &str =
    "hc_up_gated_mix_w8a16_repacked_m64_cuda";
pub(crate) const GATED_MIX_CHUNKS_KERNEL: &str = "hc_gated_mix_chunks_cuda";
pub(crate) const UP_GATED_MIX_BF16_LARGE_M_KERNEL: &str = "hc_up_gated_mix_bf16_large_m_cuda";
pub(crate) const DOWN_W8A16_REPACKED_N24_SK5_KERNEL: &str = "hc_down_w8a16_repacked_n24_sk5_cuda";
pub(crate) const DOWN_EPILOGUE_KERNEL: &str = "hc_down_epilogue_cuda";
pub(crate) const COMBINE_NORM_160_KERNEL: &str = "hc_combine_norm_160_cuda";
pub(crate) const HC_CUDA_GATED_MIX_CHUNKS: u32 = 5;
pub(crate) const HC_CUDA_UP_LARGE_M_BM: u32 = 32;
pub(crate) const HC_CUDA_UP_LARGE_M_N_TILES: u32 = 40;
pub(crate) const HC_CUDA_DOWN_SK5: u32 = 5;
pub(crate) const HC_CUDA_DOWN_SK5_K_ALIGN: u32 = 320;

pub const HC_CUDA_DEFAULT_MAX_M: usize = 16;
pub(crate) const HC_CUDA_M16_MAX_M: u32 = 16;
pub const HC_CUDA_MAX_M: u32 = 64;
pub(crate) const HC_CUDA_V5_MAX_M: u32 = 8;
/// Wave D11a optimal dispatch cutoff for stream-fused `hc_combine_norm_down_w8a16_repacked_m8_cuda`
/// (`N_TILE=24`, 56 CTAs): beats `v4` at `M <= 5` (`1.413x` at `M=1`, `1.089x` at `M=5`), while
/// `M = 6..=8` wins on `hc_combine_norm_cuda` + `hc_down_w8a16_repacked_fused_cuda` (`N_TILE=8`,
/// 168 CTAs) paired with `hc_up_gated_mix_w8a16_repacked_m8_cuda` (`hc_up_v2`, wins every `M <= 8`).
pub(crate) const HC_V5_STREAM_FUSED_MAX_M: u32 = 5;
pub(crate) const HC_CUDA_MAX_DOWN_N: usize = 336;
pub(crate) const HC_CUDA_DOWN_N_TILE: u32 = 8;
pub(crate) const HC_CUDA_DOWN_V5_N_TILE: u32 = 24;
pub(crate) const HC_CUDA_DOWN_SPLIT_K: u32 = 4;
pub(crate) const HC_CUDA_DOWN_SPLIT_COUNTERS_U32: usize =
    HC_CUDA_MAX_DOWN_N.div_ceil(HC_CUDA_DOWN_N_TILE as usize);

pub(crate) const fn partials_floats_for_max_m(max_m: usize) -> usize {
    let alloc_m = if max_m > HC_CUDA_DEFAULT_MAX_M {
        max_m
    } else {
        HC_CUDA_DEFAULT_MAX_M
    };
    HC_CUDA_DOWN_SPLIT_K as usize * alloc_m * HC_CUDA_MAX_DOWN_N
}
/// Offset (in FP32 elements) inside `partials` used to stage the `<= 8 * 4` BF16
/// `pending_injection` outputs of `hc_combine_norm_down_w8a16_repacked_m8_cuda`
/// (the active `M <= 8` partials only occupy `0..10_752`; `10_752 * 4 = 43_008 B`
/// is 16-byte aligned and leaves `43_008 B` free -> 0 B extra VRAM).
pub(crate) const HC_CUDA_V5_INJECTION_STAGE_OFFSET_F32: usize =
    HC_CUDA_DOWN_SPLIT_K as usize * HC_CUDA_V5_MAX_M as usize * HC_CUDA_MAX_DOWN_N;
pub(crate) const HC_CUDA_UP_N_TILE: u32 = 8;
pub(crate) const HC_CUDA_UP_V5_N_TILE: u32 = 16;
/// Exact element count / byte size of `W_up_q[10240, 320]` int8 (`3,276,800 B`).
pub(crate) const HC_CUDA_UP_REPACK_ELEMENTS: usize = 10_240 * 320;

const CORE_KERNEL_NAMES: [&str; 5] = [
    COMBINE_NORM_KERNEL,
    DOWN_BF16_FUSED_KERNEL,
    DOWN_W8A16_FUSED_KERNEL,
    UP_GATED_MIX_BF16_KERNEL,
    UP_GATED_MIX_W8A16_KERNEL,
];

const UP_REPACKED_KERNEL_NAMES: [&str; 2] =
    [UP_REPACK_W8A16_KERNEL, UP_GATED_MIX_W8A16_REPACKED_KERNEL];

const V5_KERNEL_NAMES: [&str; 4] = [
    REPACK_DOWN_W8A16_KERNEL,
    COMBINE_NORM_DOWN_W8A16_REPACKED_M8_KERNEL,
    DOWN_W8A16_REPACKED_FUSED_KERNEL,
    UP_GATED_MIX_W8A16_REPACKED_M8_KERNEL,
];

const V6_M64_KERNEL_NAMES: [&str; 2] = [
    DOWN_W8A16_REPACKED_FUSED_M64_KERNEL,
    UP_GATED_MIX_W8A16_REPACKED_M64_KERNEL,
];

/// Opt-in SM80 CUDA Hyper-Connections mode (`--qwen-hc-cuda`).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum QwenHcCudaMode {
    /// Disabled (default): keep existing Triton `hc_combine_norm` + cuBLASLt HC path.
    #[default]
    Off,
    /// Lossless BF16 SM80 CUDA Hyper-Connections (`hc_combine_norm_cuda` for all M,
    /// `hc_down_bf16_fused_cuda` + `hc_up_gated_mix_bf16_cuda` for `M <= qwen_hc_cuda_max_m`).
    Bf16,
    /// Opt-in W8A16 SM80 CUDA Hyper-Connections (`hc_combine_norm_cuda` for all M,
    /// row-major int8 `W_down` / `W_up` quantized on GPU at load time for
    /// `M <= qwen_hc_cuda_max_m`, falling back to BF16 cuBLASLt for larger M).
    W8a16,
}

impl QwenHcCudaMode {
    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "off" => Ok(Self::Off),
            "bf16" => Ok(Self::Bf16),
            "w8a16" => Ok(Self::W8a16),
            _ => Err("--qwen-hc-cuda must be off, bf16, or w8a16".to_owned()),
        }
    }

    pub const fn is_enabled(self) -> bool {
        !matches!(self, Self::Off)
    }

    pub const fn uses_w8a16(self) -> bool {
        matches!(self, Self::W8a16)
    }
}

pub(crate) struct HcCudaBackend<'ctx> {
    mode: QwenHcCudaMode,
    specs: HashMap<String, KernelSpec>,
    functions: HashMap<String, Function<'ctx>>,
    partials: DeviceBuffer<'ctx, f32>,
    partials_max_m: u32,
    split_counters: DeviceBuffer<'ctx, u32>,
}

impl<'ctx> HcCudaBackend<'ctx> {
    /// Self-cleaning split-K=4 workspace sized for `max_m.max(16)`:
    /// `86,184 B` at default `max_m <= 16` (`4 * 16 * 336` FP32 partials + `42` `u32` counters),
    /// scaling to `344,232 B` (`+0.25 MiB`) only when `--qwen-hc-cuda-max-m 64` is enabled.
    pub const fn device_bytes_for_max_m(max_m: usize) -> usize {
        partials_floats_for_max_m(max_m) * size_of::<f32>()
            + HC_CUDA_DOWN_SPLIT_COUNTERS_U32 * size_of::<u32>()
    }

    /// Default Wave Q5d self-cleaning split-K=4 workspace (`86,184 B` at `max_m = 16`).
    #[cfg(test)]
    pub const fn device_bytes() -> usize {
        Self::device_bytes_for_max_m(HC_CUDA_DEFAULT_MAX_M)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load(
        ctx: &'ctx Context,
        stream: &Stream<'ctx>,
        directory: &Path,
        mode: QwenHcCudaMode,
        require_up_repacked: bool,
        require_v5: bool,
        require_gated_mix_chunks: bool,
        down_epilogue_enabled: bool,
        max_m: usize,
    ) -> Result<Self, ExecutorError> {
        if !mode.is_enabled() {
            return Err(ExecutorError::Manifest(
                "HcCudaBackend::load called with mode=Off".to_owned(),
            ));
        }
        if !(1..=HC_CUDA_MAX_M as usize).contains(&max_m) {
            return Err(ExecutorError::Manifest(format!(
                "--qwen-hc-cuda-max-m must be in 1..={HC_CUDA_MAX_M}, got {max_m}"
            )));
        }
        let require_v6 = max_m > HC_CUDA_DEFAULT_MAX_M;
        if require_v6 && (!mode.uses_w8a16() || !require_v5) {
            return Err(ExecutorError::Manifest(format!(
                "--qwen-hc-cuda-max-m > {HC_CUDA_DEFAULT_MAX_M} requires --qwen-hc-cuda w8a16 and --qwen-hc-cuda-v5"
            )));
        }
        if require_v5 && !mode.uses_w8a16() {
            return Err(ExecutorError::Manifest(
                "--qwen-hc-cuda-v5 requires --qwen-hc-cuda w8a16".to_owned(),
            ));
        }
        if require_up_repacked && !mode.uses_w8a16() {
            return Err(ExecutorError::Manifest(
                "--qwen-hc-up-repacked requires --qwen-hc-cuda w8a16".to_owned(),
            ));
        }
        let path = directory.join("manifest.json");
        let text = std::fs::read_to_string(&path).map_err(|source| ExecutorError::Io {
            path: path.clone(),
            source,
        })?;
        let manifest = KernelManifest::parse_any(&text)?;
        if !manifest.is_native_cuda() {
            return Err(ExecutorError::Manifest(
                "hc_cuda kernel set must use format sm80-cuda-kernels/v1".to_owned(),
            ));
        }
        let mut specs = HashMap::new();
        for spec in manifest.kernels {
            validate_spec(&spec)?;
            if specs.insert(spec.name.clone(), spec).is_some() {
                return Err(ExecutorError::Manifest(
                    "hc_cuda manifest has duplicate kernel entry".to_owned(),
                ));
            }
        }
        for name in CORE_KERNEL_NAMES {
            if !specs.contains_key(name) {
                return Err(ExecutorError::Manifest(format!(
                    "hc_cuda kernel set is missing {name}"
                )));
            }
        }
        let repacked_present = UP_REPACKED_KERNEL_NAMES
            .iter()
            .filter(|name| specs.contains_key(**name))
            .count();
        if require_up_repacked || require_v5 {
            let flag = if require_v5 && !require_up_repacked {
                "--qwen-hc-cuda-v5"
            } else {
                "--qwen-hc-up-repacked"
            };
            for name in UP_REPACKED_KERNEL_NAMES {
                if !specs.contains_key(name) {
                    return Err(ExecutorError::Manifest(format!(
                        "{flag} requires {name} in hc_cuda kernel set \
                         (rebuild with tools/build_kernels.py --set hc_cuda)"
                    )));
                }
            }
        } else if repacked_present != 0 && repacked_present != UP_REPACKED_KERNEL_NAMES.len() {
            return Err(ExecutorError::Manifest(
                "hc_cuda kernel set has incomplete Wave Q26-up repacked entries".to_owned(),
            ));
        }
        let v5_present = V5_KERNEL_NAMES
            .iter()
            .filter(|name| specs.contains_key(**name))
            .count();
        if require_v5 {
            for name in V5_KERNEL_NAMES {
                if !specs.contains_key(name) {
                    return Err(ExecutorError::Manifest(format!(
                        "--qwen-hc-cuda-v5 requires {name} in hc_cuda kernel set \
                         (rebuild with tools/build_kernels.py --set hc_cuda)"
                    )));
                }
            }
        } else if v5_present != 0 && v5_present != V5_KERNEL_NAMES.len() {
            return Err(ExecutorError::Manifest(
                "hc_cuda kernel set has incomplete Wave D6 v5 entries".to_owned(),
            ));
        }
        let v6_present = V6_M64_KERNEL_NAMES
            .iter()
            .filter(|name| specs.contains_key(**name))
            .count();
        if require_v6 {
            for name in V6_M64_KERNEL_NAMES {
                if !specs.contains_key(name) {
                    return Err(ExecutorError::Manifest(format!(
                        "--qwen-hc-cuda-max-m > {HC_CUDA_DEFAULT_MAX_M} requires {name} in hc_cuda kernel set \
                         (rebuild with tools/build_kernels.py --set hc_cuda)"
                    )));
                }
            }
        } else if v6_present != 0 && v6_present != V6_M64_KERNEL_NAMES.len() {
            return Err(ExecutorError::Manifest(
                "hc_cuda kernel set has incomplete Wave P3 v6 m64 entries".to_owned(),
            ));
        }
        if require_gated_mix_chunks && !specs.contains_key(GATED_MIX_CHUNKS_KERNEL) {
            return Err(ExecutorError::Manifest(format!(
                "--qwen-hc-gated-mix-cuda requires {GATED_MIX_CHUNKS_KERNEL} in hc_cuda kernel set \
                 (rebuild with tools/build_kernels.py --set hc_cuda)"
            )));
        }

        let mut functions = HashMap::new();
        let images = super::manifest::verify_cubins(directory, specs.values())?;
        let mut modules = HashMap::new();
        for spec in specs.values() {
            if spec.name == DOWN_EPILOGUE_KERNEL && !down_epilogue_enabled {
                continue;
            }
            if !modules.contains_key(&spec.cubin) {
                modules.insert(spec.cubin.clone(), ctx.load_module(&images[&spec.cubin].0)?);
            }
            let function = modules[&spec.cubin].get_function(&spec.entry_symbol)?;
            functions.insert(spec.name.clone(), function);
        }

        let partials_max_m = max_m.max(HC_CUDA_DEFAULT_MAX_M) as u32;
        let partials = ctx.allocate::<f32>(partials_floats_for_max_m(max_m))?;
        let split_counters = ctx.allocate::<u32>(HC_CUDA_DOWN_SPLIT_COUNTERS_U32)?;
        // Zero-initialize arrival counters once at load time; each 4th split-K CTA
        // self-resets its counter to 0 via `atomicExch` so CUDA Graph replay needs no memset.
        let zeros = ctx.allocate_pinned::<u32>(HC_CUDA_DOWN_SPLIT_COUNTERS_U32)?;
        stream.copy_from_host(&zeros, &split_counters)?;

        Ok(Self {
            mode,
            specs,
            functions,
            partials,
            partials_max_m,
            split_counters,
        })
    }

    pub const fn mode(&self) -> QwenHcCudaMode {
        self.mode
    }

    #[cfg(test)]
    pub fn has_up_repacked(&self) -> bool {
        UP_REPACKED_KERNEL_NAMES
            .iter()
            .all(|name| self.functions.contains_key(*name))
    }

    #[cfg(test)]
    pub fn has_v5(&self) -> bool {
        self.has_up_repacked()
            && V5_KERNEL_NAMES
                .iter()
                .all(|name| self.functions.contains_key(*name))
    }

    #[cfg(test)]
    pub fn has_v6_m64(&self) -> bool {
        self.has_v5()
            && V6_M64_KERNEL_NAMES
                .iter()
                .all(|name| self.functions.contains_key(*name))
    }

    pub fn has_gated_mix_chunks(&self) -> bool {
        self.functions.contains_key(GATED_MIX_CHUNKS_KERNEL)
    }

    pub fn launch_gated_mix_chunks(
        &self,
        stream: &Stream<'ctx>,
        normed: &DeviceBuffer<'ctx, u16>,
        gates: &DeviceBuffer<'ctx, u16>,
        out: &DeviceBuffer<'ctx, u16>,
        tokens: u32,
    ) -> Result<(), ExecutorError> {
        if tokens == 0 {
            return Ok(());
        }
        let spec = self.specs.get(GATED_MIX_CHUNKS_KERNEL).ok_or_else(|| {
            ExecutorError::Manifest(format!(
                "hc_cuda kernel set is missing {GATED_MIX_CHUNKS_KERNEL}"
            ))
        })?;
        let function = self.functions.get(GATED_MIX_CHUNKS_KERNEL).ok_or_else(|| {
            ExecutorError::Manifest(format!(
                "hc_cuda kernel set is missing {GATED_MIX_CHUNKS_KERNEL}"
            ))
        })?;
        let config = LaunchConfig::new(
            [tokens, HC_CUDA_GATED_MIX_CHUNKS, 1],
            [spec.num_warps * 32, 1, 1],
            spec.shared_memory_bytes,
        );
        stream.launch(
            function,
            config,
            &[
                normed.as_arg(),
                gates.as_arg(),
                out.as_arg(),
                (tokens as i32).into(),
            ],
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_combine_norm(
        &self,
        stream: &Stream<'ctx>,
        streams: KernelArg<'ctx, '_>,
        block: KernelArg<'ctx, '_>,
        injection: KernelArg<'ctx, '_>,
        has_pending: KernelArg<'ctx, '_>,
        weight: KernelArg<'ctx, '_>,
        combined_out: KernelArg<'ctx, '_>,
        normed_out: KernelArg<'ctx, '_>,
        combine: bool,
        eps: f32,
        tokens: u32,
    ) -> Result<(), ExecutorError> {
        if tokens == 0 {
            return Ok(());
        }
        let spec = &self.specs[COMBINE_NORM_KERNEL];
        let config = LaunchConfig::new(
            [tokens, 4, 1],
            [spec.num_warps * 32, 1, 1],
            spec.shared_memory_bytes,
        );
        stream.launch(
            &self.functions[COMBINE_NORM_KERNEL],
            config,
            &[
                streams,
                block,
                injection,
                has_pending,
                weight,
                combined_out,
                normed_out,
                i32::from(combine).into(),
                eps.into(),
                (tokens as i32).into(),
            ],
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_down_bf16_fused(
        &self,
        stream: &Stream<'ctx>,
        x: &DeviceBuffer<'ctx, u16>,
        w: &DeviceBuffer<'ctx, u16>,
        lowrank_out: &DeviceBuffer<'ctx, u16>,
        injection_out: &DeviceBuffer<'ctx, u16>,
        m: u32,
        n: u32,
        k: u32,
    ) -> Result<(), ExecutorError> {
        check_down_dims(m, n, k)?;
        let spec = &self.specs[DOWN_BF16_FUSED_KERNEL];
        let config = LaunchConfig::new(
            [n.div_ceil(HC_CUDA_DOWN_N_TILE), HC_CUDA_DOWN_SPLIT_K, 1],
            [spec.num_warps * 32, 1, 1],
            spec.shared_memory_bytes,
        );
        stream.launch(
            &self.functions[DOWN_BF16_FUSED_KERNEL],
            config,
            &[
                x.as_arg(),
                w.as_arg(),
                lowrank_out.as_arg(),
                injection_out.as_arg(),
                self.partials.as_arg(),
                self.split_counters.as_arg(),
                (m as i32).into(),
                (n as i32).into(),
                (k as i32).into(),
            ],
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_down_w8a16_fused(
        &self,
        stream: &Stream<'ctx>,
        x: &DeviceBuffer<'ctx, u16>,
        w_q: &DeviceBuffer<'ctx, i8>,
        w_scales: &DeviceBuffer<'ctx, f32>,
        lowrank_out: &DeviceBuffer<'ctx, u16>,
        injection_out: &DeviceBuffer<'ctx, u16>,
        m: u32,
        n: u32,
        k: u32,
    ) -> Result<(), ExecutorError> {
        check_down_dims(m, n, k)?;
        let spec = &self.specs[DOWN_W8A16_FUSED_KERNEL];
        let config = LaunchConfig::new(
            [n.div_ceil(HC_CUDA_DOWN_N_TILE), HC_CUDA_DOWN_SPLIT_K, 1],
            [spec.num_warps * 32, 1, 1],
            spec.shared_memory_bytes,
        );
        stream.launch(
            &self.functions[DOWN_W8A16_FUSED_KERNEL],
            config,
            &[
                x.as_arg(),
                w_q.as_arg(),
                w_scales.as_arg(),
                lowrank_out.as_arg(),
                injection_out.as_arg(),
                self.partials.as_arg(),
                self.split_counters.as_arg(),
                (m as i32).into(),
                (n as i32).into(),
                (k as i32).into(),
            ],
        )?;
        Ok(())
    }

    pub fn launch_up_gated_mix_bf16(
        &self,
        stream: &Stream<'ctx>,
        lowrank: &DeviceBuffer<'ctx, u16>,
        w_up: &DeviceBuffer<'ctx, u16>,
        normed: &DeviceBuffer<'ctx, u16>,
        out: &DeviceBuffer<'ctx, u16>,
        m: u32,
    ) -> Result<(), ExecutorError> {
        if m == 0 || m > HC_CUDA_M16_MAX_M {
            return Err(ExecutorError::InvalidBatch(format!(
                "hc_up_gated_mix_bf16_cuda supports m in 1..={HC_CUDA_M16_MAX_M}, got {m}"
            )));
        }
        let spec = &self.specs[UP_GATED_MIX_BF16_KERNEL];
        let config = LaunchConfig::new(
            [2560_u32.div_ceil(HC_CUDA_UP_N_TILE), 1, 1],
            [spec.num_warps * 32, 1, 1],
            spec.shared_memory_bytes,
        );
        stream.launch(
            &self.functions[UP_GATED_MIX_BF16_KERNEL],
            config,
            &[
                lowrank.as_arg(),
                w_up.as_arg(),
                normed.as_arg(),
                out.as_arg(),
                (m as i32).into(),
            ],
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_up_gated_mix_w8a16(
        &self,
        stream: &Stream<'ctx>,
        lowrank: &DeviceBuffer<'ctx, u16>,
        w_up_q: &DeviceBuffer<'ctx, i8>,
        w_up_scales: &DeviceBuffer<'ctx, f32>,
        normed: &DeviceBuffer<'ctx, u16>,
        out: &DeviceBuffer<'ctx, u16>,
        m: u32,
    ) -> Result<(), ExecutorError> {
        if m == 0 || m > HC_CUDA_M16_MAX_M {
            return Err(ExecutorError::InvalidBatch(format!(
                "hc_up_gated_mix_w8a16_cuda supports m in 1..={HC_CUDA_M16_MAX_M}, got {m}"
            )));
        }
        let spec = &self.specs[UP_GATED_MIX_W8A16_KERNEL];
        let config = LaunchConfig::new(
            [2560_u32.div_ceil(HC_CUDA_UP_N_TILE), 1, 1],
            [spec.num_warps * 32, 1, 1],
            spec.shared_memory_bytes,
        );
        stream.launch(
            &self.functions[UP_GATED_MIX_W8A16_KERNEL],
            config,
            &[
                lowrank.as_arg(),
                w_up_q.as_arg(),
                w_up_scales.as_arg(),
                normed.as_arg(),
                out.as_arg(),
                (m as i32).into(),
            ],
        )?;
        Ok(())
    }

    pub fn launch_up_repack_w8a16(
        &self,
        stream: &Stream<'ctx>,
        w_up_q: &DeviceBuffer<'ctx, i8>,
        w_up_q_repacked: &DeviceBuffer<'ctx, i8>,
    ) -> Result<(), ExecutorError> {
        if w_up_q.len() != HC_CUDA_UP_REPACK_ELEMENTS
            || w_up_q_repacked.len() != HC_CUDA_UP_REPACK_ELEMENTS
        {
            return Err(ExecutorError::InvalidBatch(format!(
                "hc_up_repack_w8a16_cuda expects {HC_CUDA_UP_REPACK_ELEMENTS} i8 elements, \
                 got src={} dst={}",
                w_up_q.len(),
                w_up_q_repacked.len()
            )));
        }
        if w_up_q.raw_address() == w_up_q_repacked.raw_address() {
            return Err(ExecutorError::InvalidBatch(
                "hc_up_repack_w8a16_cuda requires non-aliasing src and dst buffers".to_owned(),
            ));
        }
        let spec = self.specs.get(UP_REPACK_W8A16_KERNEL).ok_or_else(|| {
            ExecutorError::Manifest(format!(
                "hc_cuda kernel set is missing {UP_REPACK_W8A16_KERNEL}"
            ))
        })?;
        let function = self.functions.get(UP_REPACK_W8A16_KERNEL).ok_or_else(|| {
            ExecutorError::Manifest(format!(
                "hc_cuda kernel set is missing {UP_REPACK_W8A16_KERNEL}"
            ))
        })?;
        let config = LaunchConfig::new(
            [2560_u32.div_ceil(HC_CUDA_UP_N_TILE), 1, 1],
            [spec.num_warps * 32, 1, 1],
            spec.shared_memory_bytes,
        );
        stream.launch(
            function,
            config,
            &[w_up_q.as_arg(), w_up_q_repacked.as_arg()],
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_up_gated_mix_w8a16_repacked(
        &self,
        stream: &Stream<'ctx>,
        lowrank: &DeviceBuffer<'ctx, u16>,
        w_up_q_repacked: &DeviceBuffer<'ctx, i8>,
        w_up_scales: &DeviceBuffer<'ctx, f32>,
        normed: &DeviceBuffer<'ctx, u16>,
        out: &DeviceBuffer<'ctx, u16>,
        m: u32,
    ) -> Result<(), ExecutorError> {
        if m == 0 || m > HC_CUDA_M16_MAX_M {
            return Err(ExecutorError::InvalidBatch(format!(
                "hc_up_gated_mix_w8a16_repacked_cuda supports m in 1..={HC_CUDA_M16_MAX_M}, got {m}"
            )));
        }
        let spec = self
            .specs
            .get(UP_GATED_MIX_W8A16_REPACKED_KERNEL)
            .ok_or_else(|| {
                ExecutorError::Manifest(format!(
                    "hc_cuda kernel set is missing {UP_GATED_MIX_W8A16_REPACKED_KERNEL}"
                ))
            })?;
        let function = self
            .functions
            .get(UP_GATED_MIX_W8A16_REPACKED_KERNEL)
            .ok_or_else(|| {
                ExecutorError::Manifest(format!(
                    "hc_cuda kernel set is missing {UP_GATED_MIX_W8A16_REPACKED_KERNEL}"
                ))
            })?;
        let config = LaunchConfig::new(
            [2560_u32.div_ceil(HC_CUDA_UP_N_TILE), 1, 1],
            [spec.num_warps * 32, 1, 1],
            spec.shared_memory_bytes,
        );
        stream.launch(
            function,
            config,
            &[
                lowrank.as_arg(),
                w_up_q_repacked.as_arg(),
                w_up_scales.as_arg(),
                normed.as_arg(),
                out.as_arg(),
                (m as i32).into(),
            ],
        )?;
        Ok(())
    }

    pub fn launch_repack_down_w8a16(
        &self,
        stream: &Stream<'ctx>,
        w_down_q: &DeviceBuffer<'ctx, i8>,
        n: u32,
        k: u32,
    ) -> Result<(), ExecutorError> {
        if n == 0 || n as usize > HC_CUDA_MAX_DOWN_N || k == 0 || !k.is_multiple_of(64) {
            return Err(ExecutorError::InvalidBatch(format!(
                "hc_repack_down_w8a16_cuda invalid dims n={n} k={k}"
            )));
        }
        let expected_len = n as usize * k as usize;
        if w_down_q.len() != expected_len {
            return Err(ExecutorError::InvalidBatch(format!(
                "hc_repack_down_w8a16_cuda expects {expected_len} i8 elements, got {}",
                w_down_q.len()
            )));
        }
        let spec = self.specs.get(REPACK_DOWN_W8A16_KERNEL).ok_or_else(|| {
            ExecutorError::Manifest(format!(
                "hc_cuda kernel set is missing {REPACK_DOWN_W8A16_KERNEL}"
            ))
        })?;
        let function = self
            .functions
            .get(REPACK_DOWN_W8A16_KERNEL)
            .ok_or_else(|| {
                ExecutorError::Manifest(format!(
                    "hc_cuda kernel set is missing {REPACK_DOWN_W8A16_KERNEL}"
                ))
            })?;
        let config = LaunchConfig::new(
            [n.div_ceil(HC_CUDA_DOWN_N_TILE), 1, 1],
            [spec.num_warps * 32, 1, 1],
            spec.shared_memory_bytes,
        );
        stream.launch(
            function,
            config,
            &[w_down_q.as_arg(), (n as i32).into(), (k as i32).into()],
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_combine_norm_down_w8a16_repacked_m8(
        &self,
        stream: &Stream<'ctx>,
        streams: KernelArg<'ctx, '_>,
        block: KernelArg<'ctx, '_>,
        injection: KernelArg<'ctx, '_>,
        has_pending: KernelArg<'ctx, '_>,
        norm_weight: KernelArg<'ctx, '_>,
        combined_out: KernelArg<'ctx, '_>,
        normed_out: &DeviceBuffer<'ctx, u16>,
        w_down_q_repacked: &DeviceBuffer<'ctx, i8>,
        w_down_scales: &DeviceBuffer<'ctx, f32>,
        lowrank_out: &DeviceBuffer<'ctx, u16>,
        write_injection: bool,
        combine: bool,
        eps: f32,
        m: u32,
        n: u32,
    ) -> Result<(), ExecutorError> {
        if m == 0 || m > HC_CUDA_V5_MAX_M || n == 0 || n as usize > HC_CUDA_MAX_DOWN_N {
            return Err(ExecutorError::InvalidBatch(format!(
                "hc_combine_norm_down_w8a16_repacked_m8_cuda invalid dims m={m} n={n}"
            )));
        }
        let spec = self
            .specs
            .get(COMBINE_NORM_DOWN_W8A16_REPACKED_M8_KERNEL)
            .ok_or_else(|| {
                ExecutorError::Manifest(format!(
                    "hc_cuda kernel set is missing {COMBINE_NORM_DOWN_W8A16_REPACKED_M8_KERNEL}"
                ))
            })?;
        let function = self
            .functions
            .get(COMBINE_NORM_DOWN_W8A16_REPACKED_M8_KERNEL)
            .ok_or_else(|| {
                ExecutorError::Manifest(format!(
                    "hc_cuda kernel set is missing {COMBINE_NORM_DOWN_W8A16_REPACKED_M8_KERNEL}"
                ))
            })?;
        let injection_out_arg = if write_injection {
            self.partials
                .as_arg_at(HC_CUDA_V5_INJECTION_STAGE_OFFSET_F32)?
        } else {
            KernelArg::from(0u64)
        };
        let config = LaunchConfig::new(
            [n.div_ceil(HC_CUDA_DOWN_V5_N_TILE), HC_CUDA_DOWN_SPLIT_K, 1],
            [spec.num_warps * 32, 1, 1],
            spec.shared_memory_bytes,
        );
        stream.launch(
            function,
            config,
            &[
                streams,
                block,
                injection,
                has_pending,
                norm_weight,
                combined_out,
                normed_out.as_arg(),
                w_down_q_repacked.as_arg(),
                w_down_scales.as_arg(),
                lowrank_out.as_arg(),
                injection_out_arg,
                self.partials.as_arg(),
                self.split_counters.as_arg(),
                i32::from(combine).into(),
                eps.into(),
                (m as i32).into(),
                (n as i32).into(),
            ],
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_down_w8a16_repacked_fused(
        &self,
        stream: &Stream<'ctx>,
        x: &DeviceBuffer<'ctx, u16>,
        w_q_repacked: &DeviceBuffer<'ctx, i8>,
        w_scales: &DeviceBuffer<'ctx, f32>,
        lowrank_out: &DeviceBuffer<'ctx, u16>,
        injection_out: &DeviceBuffer<'ctx, u16>,
        m: u32,
        n: u32,
        k: u32,
    ) -> Result<(), ExecutorError> {
        check_down_dims(m, n, k)?;
        if !k.is_multiple_of(256) {
            return Err(ExecutorError::InvalidBatch(format!(
                "hc_down_w8a16_repacked_fused_cuda requires k % 256 == 0, got k={k}"
            )));
        }
        let spec = self
            .specs
            .get(DOWN_W8A16_REPACKED_FUSED_KERNEL)
            .ok_or_else(|| {
                ExecutorError::Manifest(format!(
                    "hc_cuda kernel set is missing {DOWN_W8A16_REPACKED_FUSED_KERNEL}"
                ))
            })?;
        let function = self
            .functions
            .get(DOWN_W8A16_REPACKED_FUSED_KERNEL)
            .ok_or_else(|| {
                ExecutorError::Manifest(format!(
                    "hc_cuda kernel set is missing {DOWN_W8A16_REPACKED_FUSED_KERNEL}"
                ))
            })?;
        let config = LaunchConfig::new(
            [n.div_ceil(HC_CUDA_DOWN_N_TILE), HC_CUDA_DOWN_SPLIT_K, 1],
            [spec.num_warps * 32, 1, 1],
            spec.shared_memory_bytes,
        );
        stream.launch(
            function,
            config,
            &[
                x.as_arg(),
                w_q_repacked.as_arg(),
                w_scales.as_arg(),
                lowrank_out.as_arg(),
                injection_out.as_arg(),
                self.partials.as_arg(),
                self.split_counters.as_arg(),
                (m as i32).into(),
                (n as i32).into(),
                (k as i32).into(),
            ],
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_up_gated_mix_w8a16_repacked_m8(
        &self,
        stream: &Stream<'ctx>,
        lowrank: &DeviceBuffer<'ctx, u16>,
        w_up_q_repacked: &DeviceBuffer<'ctx, i8>,
        w_up_scales: &DeviceBuffer<'ctx, f32>,
        normed: &DeviceBuffer<'ctx, u16>,
        out: &DeviceBuffer<'ctx, u16>,
        injection_out: Option<&DeviceBuffer<'ctx, u16>>,
        m: u32,
    ) -> Result<(), ExecutorError> {
        if m == 0 || m > HC_CUDA_V5_MAX_M {
            return Err(ExecutorError::InvalidBatch(format!(
                "hc_up_gated_mix_w8a16_repacked_m8_cuda supports m in 1..={HC_CUDA_V5_MAX_M}, got {m}"
            )));
        }
        let spec = self
            .specs
            .get(UP_GATED_MIX_W8A16_REPACKED_M8_KERNEL)
            .ok_or_else(|| {
                ExecutorError::Manifest(format!(
                    "hc_cuda kernel set is missing {UP_GATED_MIX_W8A16_REPACKED_M8_KERNEL}"
                ))
            })?;
        let function = self
            .functions
            .get(UP_GATED_MIX_W8A16_REPACKED_M8_KERNEL)
            .ok_or_else(|| {
                ExecutorError::Manifest(format!(
                    "hc_cuda kernel set is missing {UP_GATED_MIX_W8A16_REPACKED_M8_KERNEL}"
                ))
            })?;
        let (staged_arg, inj_out_arg) = match injection_out {
            Some(buf) => (
                self.partials
                    .as_arg_at(HC_CUDA_V5_INJECTION_STAGE_OFFSET_F32)?,
                buf.as_arg(),
            ),
            None => (KernelArg::from(0u64), KernelArg::from(0u64)),
        };
        let config = LaunchConfig::new(
            [2560_u32.div_ceil(HC_CUDA_UP_V5_N_TILE), 1, 1],
            [spec.num_warps * 32, 1, 1],
            spec.shared_memory_bytes,
        );
        stream.launch(
            function,
            config,
            &[
                lowrank.as_arg(),
                w_up_q_repacked.as_arg(),
                w_up_scales.as_arg(),
                normed.as_arg(),
                out.as_arg(),
                staged_arg,
                inj_out_arg,
                (m as i32).into(),
            ],
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_down_w8a16_repacked_fused_m64(
        &self,
        stream: &Stream<'ctx>,
        x: &DeviceBuffer<'ctx, u16>,
        w_q_repacked: &DeviceBuffer<'ctx, i8>,
        w_scales: &DeviceBuffer<'ctx, f32>,
        lowrank_out: &DeviceBuffer<'ctx, u16>,
        injection_out: &DeviceBuffer<'ctx, u16>,
        m: u32,
        n: u32,
        k: u32,
    ) -> Result<(), ExecutorError> {
        if m == 0
            || m > self.partials_max_m
            || n == 0
            || n as usize > HC_CUDA_MAX_DOWN_N
            || k == 0
            || !k.is_multiple_of(256)
        {
            return Err(ExecutorError::InvalidBatch(format!(
                "hc_down_w8a16_repacked_fused_m64_cuda invalid dims m={m} (max={}) n={n} k={k}",
                self.partials_max_m
            )));
        }
        let spec = self
            .specs
            .get(DOWN_W8A16_REPACKED_FUSED_M64_KERNEL)
            .ok_or_else(|| {
                ExecutorError::Manifest(format!(
                    "hc_cuda kernel set is missing {DOWN_W8A16_REPACKED_FUSED_M64_KERNEL}"
                ))
            })?;
        let function = self
            .functions
            .get(DOWN_W8A16_REPACKED_FUSED_M64_KERNEL)
            .ok_or_else(|| {
                ExecutorError::Manifest(format!(
                    "hc_cuda kernel set is missing {DOWN_W8A16_REPACKED_FUSED_M64_KERNEL}"
                ))
            })?;
        let config = LaunchConfig::new(
            [n.div_ceil(HC_CUDA_DOWN_N_TILE), HC_CUDA_DOWN_SPLIT_K, 1],
            [spec.num_warps * 32, 1, 1],
            spec.shared_memory_bytes,
        );
        stream.launch(
            function,
            config,
            &[
                x.as_arg(),
                w_q_repacked.as_arg(),
                w_scales.as_arg(),
                lowrank_out.as_arg(),
                injection_out.as_arg(),
                self.partials.as_arg(),
                self.split_counters.as_arg(),
                (m as i32).into(),
                (n as i32).into(),
                (k as i32).into(),
            ],
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_up_gated_mix_w8a16_repacked_m64(
        &self,
        stream: &Stream<'ctx>,
        lowrank: &DeviceBuffer<'ctx, u16>,
        w_up_q_repacked: &DeviceBuffer<'ctx, i8>,
        w_up_scales: &DeviceBuffer<'ctx, f32>,
        normed: &DeviceBuffer<'ctx, u16>,
        out: &DeviceBuffer<'ctx, u16>,
        m: u32,
    ) -> Result<(), ExecutorError> {
        if m == 0 || m > HC_CUDA_MAX_M {
            return Err(ExecutorError::InvalidBatch(format!(
                "hc_up_gated_mix_w8a16_repacked_m64_cuda supports m in 1..={HC_CUDA_MAX_M}, got {m}"
            )));
        }
        let spec = self
            .specs
            .get(UP_GATED_MIX_W8A16_REPACKED_M64_KERNEL)
            .ok_or_else(|| {
                ExecutorError::Manifest(format!(
                    "hc_cuda kernel set is missing {UP_GATED_MIX_W8A16_REPACKED_M64_KERNEL}"
                ))
            })?;
        let function = self
            .functions
            .get(UP_GATED_MIX_W8A16_REPACKED_M64_KERNEL)
            .ok_or_else(|| {
                ExecutorError::Manifest(format!(
                    "hc_cuda kernel set is missing {UP_GATED_MIX_W8A16_REPACKED_M64_KERNEL}"
                ))
            })?;
        let config = LaunchConfig::new(
            [2560_u32.div_ceil(HC_CUDA_UP_N_TILE), 1, 1],
            [spec.num_warps * 32, 1, 1],
            spec.shared_memory_bytes,
        );
        stream.launch(
            function,
            config,
            &[
                lowrank.as_arg(),
                w_up_q_repacked.as_arg(),
                w_up_scales.as_arg(),
                normed.as_arg(),
                out.as_arg(),
                (m as i32).into(),
            ],
        )?;
        Ok(())
    }

    pub fn has_up_bf16_large_m(&self) -> bool {
        self.functions
            .contains_key(UP_GATED_MIX_BF16_LARGE_M_KERNEL)
    }

    pub fn has_down_n24_sk5(&self) -> bool {
        self.functions
            .contains_key(DOWN_W8A16_REPACKED_N24_SK5_KERNEL)
    }

    pub fn has_down_epilogue(&self) -> bool {
        self.functions.contains_key(DOWN_EPILOGUE_KERNEL)
    }

    pub fn launch_down_epilogue(
        &self,
        stream: &Stream<'ctx>,
        tokens: u32,
        args: &[KernelArg<'ctx, '_>],
    ) -> Result<(), ExecutorError> {
        let spec = &self.specs[DOWN_EPILOGUE_KERNEL];
        Ok(stream.launch(
            &self.functions[DOWN_EPILOGUE_KERNEL],
            LaunchConfig::new([tokens, 1, 1], [spec.num_warps * 32, 1, 1], 0),
            args,
        )?)
    }

    pub fn has_combine_norm_160(&self) -> bool {
        self.functions.contains_key(COMBINE_NORM_160_KERNEL)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_combine_norm_160(
        &self,
        stream: &Stream<'ctx>,
        streams: KernelArg<'ctx, '_>,
        block: KernelArg<'ctx, '_>,
        injection: KernelArg<'ctx, '_>,
        has_pending: KernelArg<'ctx, '_>,
        weight: KernelArg<'ctx, '_>,
        combined_out: KernelArg<'ctx, '_>,
        normed_out: KernelArg<'ctx, '_>,
        combine: bool,
        eps: f32,
        tokens: u32,
    ) -> Result<(), ExecutorError> {
        if tokens == 0 {
            return Ok(());
        }
        let spec = self.specs.get(COMBINE_NORM_160_KERNEL).ok_or_else(|| {
            ExecutorError::Manifest(format!(
                "hc_cuda kernel set is missing {COMBINE_NORM_160_KERNEL}"
            ))
        })?;
        let function = self.functions.get(COMBINE_NORM_160_KERNEL).ok_or_else(|| {
            ExecutorError::Manifest(format!(
                "hc_cuda kernel set is missing {COMBINE_NORM_160_KERNEL}"
            ))
        })?;
        let config = LaunchConfig::new(
            [tokens, 4, 1],
            [spec.num_warps * 32, 1, 1],
            spec.shared_memory_bytes,
        );
        stream.launch(
            function,
            config,
            &[
                streams,
                block,
                injection,
                has_pending,
                weight,
                combined_out,
                normed_out,
                i32::from(combine).into(),
                eps.into(),
                (tokens as i32).into(),
            ],
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_down_w8a16_repacked_n24_sk5(
        &self,
        stream: &Stream<'ctx>,
        x: &DeviceBuffer<'ctx, u16>,
        w_q_repacked: &DeviceBuffer<'ctx, i8>,
        w_scales: &DeviceBuffer<'ctx, f32>,
        lowrank_out: &DeviceBuffer<'ctx, u16>,
        injection_out: &DeviceBuffer<'ctx, u16>,
        m: u32,
        n: u32,
        k: u32,
    ) -> Result<(), ExecutorError> {
        if m == 0
            || m > HC_CUDA_V5_MAX_M
            || n == 0
            || n as usize > HC_CUDA_MAX_DOWN_N
            || k == 0
            || !k.is_multiple_of(HC_CUDA_DOWN_SK5_K_ALIGN)
        {
            return Err(ExecutorError::InvalidBatch(format!(
                "hc_down_w8a16_repacked_n24_sk5_cuda invalid dims m={m} n={n} k={k}"
            )));
        }
        let spec = self
            .specs
            .get(DOWN_W8A16_REPACKED_N24_SK5_KERNEL)
            .ok_or_else(|| {
                ExecutorError::Manifest(format!(
                    "hc_cuda kernel set is missing {DOWN_W8A16_REPACKED_N24_SK5_KERNEL}"
                ))
            })?;
        let function = self
            .functions
            .get(DOWN_W8A16_REPACKED_N24_SK5_KERNEL)
            .ok_or_else(|| {
                ExecutorError::Manifest(format!(
                    "hc_cuda kernel set is missing {DOWN_W8A16_REPACKED_N24_SK5_KERNEL}"
                ))
            })?;
        let config = LaunchConfig::new(
            [n.div_ceil(HC_CUDA_DOWN_V5_N_TILE), HC_CUDA_DOWN_SK5, 1],
            [spec.num_warps * 32, 1, 1],
            spec.shared_memory_bytes,
        );
        stream.launch(
            function,
            config,
            &[
                x.as_arg(),
                w_q_repacked.as_arg(),
                w_scales.as_arg(),
                lowrank_out.as_arg(),
                injection_out.as_arg(),
                self.partials.as_arg(),
                self.split_counters.as_arg(),
                (m as i32).into(),
                (n as i32).into(),
                (k as i32).into(),
            ],
        )?;
        Ok(())
    }

    pub fn launch_up_gated_mix_bf16_large_m(
        &self,
        stream: &Stream<'ctx>,
        lowrank: &DeviceBuffer<'ctx, u16>,
        w_up: KernelArg<'ctx, '_>,
        normed: &DeviceBuffer<'ctx, u16>,
        out: &DeviceBuffer<'ctx, u16>,
        m: u32,
    ) -> Result<(), ExecutorError> {
        if m == 0 {
            return Err(ExecutorError::InvalidBatch(
                "hc_up_gated_mix_bf16_large_m_cuda requires m > 0".to_owned(),
            ));
        }
        let spec = self
            .specs
            .get(UP_GATED_MIX_BF16_LARGE_M_KERNEL)
            .ok_or_else(|| {
                ExecutorError::Manifest(format!(
                    "hc_cuda kernel set is missing {UP_GATED_MIX_BF16_LARGE_M_KERNEL}"
                ))
            })?;
        let function = self
            .functions
            .get(UP_GATED_MIX_BF16_LARGE_M_KERNEL)
            .ok_or_else(|| {
                ExecutorError::Manifest(format!(
                    "hc_cuda kernel set is missing {UP_GATED_MIX_BF16_LARGE_M_KERNEL}"
                ))
            })?;
        let config = LaunchConfig::new(
            [
                m.div_ceil(HC_CUDA_UP_LARGE_M_BM),
                HC_CUDA_UP_LARGE_M_N_TILES,
                1,
            ],
            [spec.num_warps * 32, 1, 1],
            spec.shared_memory_bytes,
        );
        stream.launch(
            function,
            config,
            &[
                lowrank.as_arg(),
                w_up,
                normed.as_arg(),
                out.as_arg(),
                (m as i32).into(),
            ],
        )?;
        Ok(())
    }
}

fn check_down_dims(m: u32, n: u32, k: u32) -> Result<(), ExecutorError> {
    if m == 0
        || m > HC_CUDA_M16_MAX_M
        || n == 0
        || n as usize > HC_CUDA_MAX_DOWN_N
        || k == 0
        || !k.is_multiple_of(64)
    {
        return Err(ExecutorError::InvalidBatch(format!(
            "hc_down_fused_cuda invalid dims m={m} n={n} k={k}"
        )));
    }
    Ok(())
}

fn validate_spec(spec: &KernelSpec) -> Result<(), ExecutorError> {
    let (expected_args, expected_warps, expected_grid): (&[(&str, &str)], u32, &str) =
        match spec.name.as_str() {
            COMBINE_NORM_KERNEL => (
                &[
                    ("streams", "*bf16"),
                    ("block", "*bf16"),
                    ("injection", "*bf16"),
                    ("has_pending", "*i32"),
                    ("weight", "*bf16"),
                    ("combined_out", "*bf16"),
                    ("normed_out", "*bf16"),
                    ("combine", "i32"),
                    ("eps", "fp32"),
                    ("tokens", "i32"),
                ],
                8,
                "(M, 4, 1)",
            ),
            DOWN_BF16_FUSED_KERNEL => (
                &[
                    ("x", "*bf16"),
                    ("w", "*bf16"),
                    ("lowrank_out", "*bf16"),
                    ("injection_out", "*bf16"),
                    ("partials", "*fp32"),
                    ("split_counters", "*u32"),
                    ("m", "i32"),
                    ("n", "i32"),
                    ("k", "i32"),
                ],
                8,
                "(cdiv(N, 8), 4, 1)",
            ),
            DOWN_W8A16_FUSED_KERNEL => (
                &[
                    ("x", "*bf16"),
                    ("w_q", "*i8"),
                    ("w_scales", "*fp32"),
                    ("lowrank_out", "*bf16"),
                    ("injection_out", "*bf16"),
                    ("partials", "*fp32"),
                    ("split_counters", "*u32"),
                    ("m", "i32"),
                    ("n", "i32"),
                    ("k", "i32"),
                ],
                8,
                "(cdiv(N, 8), 4, 1)",
            ),
            UP_GATED_MIX_BF16_KERNEL => (
                &[
                    ("lowrank", "*bf16"),
                    ("w_up", "*bf16"),
                    ("normed", "*bf16"),
                    ("out", "*bf16"),
                    ("m", "i32"),
                ],
                4,
                "(cdiv(2560, 8), 1, 1)",
            ),
            UP_GATED_MIX_W8A16_KERNEL => (
                &[
                    ("lowrank", "*bf16"),
                    ("w_up_q", "*i8"),
                    ("w_up_scales", "*fp32"),
                    ("normed", "*bf16"),
                    ("out", "*bf16"),
                    ("m", "i32"),
                ],
                4,
                "(cdiv(2560, 8), 1, 1)",
            ),
            UP_REPACK_W8A16_KERNEL => (
                &[("w_up_q", "*i8"), ("w_up_q_repacked", "*i8")],
                4,
                "(cdiv(2560, 8), 1, 1)",
            ),
            UP_GATED_MIX_W8A16_REPACKED_KERNEL => (
                &[
                    ("lowrank", "*bf16"),
                    ("w_up_q_repacked", "*i8"),
                    ("w_up_scales", "*fp32"),
                    ("normed", "*bf16"),
                    ("out", "*bf16"),
                    ("m", "i32"),
                ],
                4,
                "(cdiv(2560, 8), 1, 1)",
            ),
            REPACK_DOWN_W8A16_KERNEL => (
                &[("w_down_q", "*i8"), ("n", "i32"), ("k", "i32")],
                8,
                "(cdiv(N, 8), 1, 1)",
            ),
            COMBINE_NORM_DOWN_W8A16_REPACKED_M8_KERNEL => (
                &[
                    ("streams", "*bf16"),
                    ("block", "*bf16"),
                    ("injection", "*bf16"),
                    ("has_pending", "*i32"),
                    ("norm_weight", "*bf16"),
                    ("combined_out", "*bf16"),
                    ("normed_out", "*bf16"),
                    ("w_down_q_repacked", "*i8"),
                    ("w_down_scales", "*fp32"),
                    ("lowrank_out", "*bf16"),
                    ("injection_out", "*bf16"),
                    ("partials", "*fp32"),
                    ("split_counters", "*u32"),
                    ("combine", "i32"),
                    ("eps", "fp32"),
                    ("m", "i32"),
                    ("n", "i32"),
                ],
                8,
                "(cdiv(N, 24), 4, 1)",
            ),
            DOWN_W8A16_REPACKED_FUSED_KERNEL => (
                &[
                    ("x", "*bf16"),
                    ("w_q_repacked", "*i8"),
                    ("w_scales", "*fp32"),
                    ("lowrank_out", "*bf16"),
                    ("injection_out", "*bf16"),
                    ("partials", "*fp32"),
                    ("split_counters", "*u32"),
                    ("m", "i32"),
                    ("n", "i32"),
                    ("k", "i32"),
                ],
                8,
                "(cdiv(N, 8), 4, 1)",
            ),
            UP_GATED_MIX_W8A16_REPACKED_M8_KERNEL => (
                &[
                    ("lowrank", "*bf16"),
                    ("w_up_q_repacked", "*i8"),
                    ("w_up_scales", "*fp32"),
                    ("normed", "*bf16"),
                    ("out", "*bf16"),
                    ("staged_injection", "*bf16"),
                    ("injection_out", "*bf16"),
                    ("m", "i32"),
                ],
                4,
                "(cdiv(2560, 16), 1, 1)",
            ),
            DOWN_W8A16_REPACKED_FUSED_M64_KERNEL => (
                &[
                    ("x", "*bf16"),
                    ("w_q_repacked", "*i8"),
                    ("w_scales", "*fp32"),
                    ("lowrank_out", "*bf16"),
                    ("injection_out", "*bf16"),
                    ("partials", "*fp32"),
                    ("split_counters", "*u32"),
                    ("m", "i32"),
                    ("n", "i32"),
                    ("k", "i32"),
                ],
                8,
                "(cdiv(N, 8), 4, 1)",
            ),
            UP_GATED_MIX_W8A16_REPACKED_M64_KERNEL => (
                &[
                    ("lowrank", "*bf16"),
                    ("w_up_q_repacked", "*i8"),
                    ("w_up_scales", "*fp32"),
                    ("normed", "*bf16"),
                    ("out", "*bf16"),
                    ("m", "i32"),
                ],
                4,
                "(cdiv(2560, 8), 1, 1)",
            ),
            GATED_MIX_CHUNKS_KERNEL => (
                &[
                    ("normed", "*bf16"),
                    ("gates", "*bf16"),
                    ("out", "*bf16"),
                    ("tokens", "i32"),
                ],
                2,
                "(M, 5, 1)",
            ),
            UP_GATED_MIX_BF16_LARGE_M_KERNEL => (
                &[
                    ("lowrank", "*bf16"),
                    ("w_up", "*bf16"),
                    ("normed", "*bf16"),
                    ("out", "*bf16"),
                    ("m", "i32"),
                ],
                4,
                "(cdiv(M, 32), 40, 1)",
            ),
            DOWN_W8A16_REPACKED_N24_SK5_KERNEL => (
                &[
                    ("x", "*bf16"),
                    ("w_q_repacked", "*i8"),
                    ("w_scales", "*fp32"),
                    ("lowrank_out", "*bf16"),
                    ("injection_out", "*bf16"),
                    ("partials", "*fp32"),
                    ("split_counters", "*u32"),
                    ("m", "i32"),
                    ("n", "i32"),
                    ("k", "i32"),
                ],
                8,
                "(cdiv(N, 24), 5, 1)",
            ),
            DOWN_EPILOGUE_KERNEL => (
                &[
                    ("x_ptr", "*bf16"),
                    ("lowrank_out_ptr", "*bf16"),
                    ("injection_out_ptr", "*bf16"),
                    ("down_n", "i32"),
                ],
                3,
                "(M, 1, 1)",
            ),
            COMBINE_NORM_160_KERNEL => (
                &[
                    ("streams", "*bf16"),
                    ("block", "*bf16"),
                    ("injection", "*bf16"),
                    ("has_pending", "*i32"),
                    ("weight", "*bf16"),
                    ("combined_out", "*bf16"),
                    ("normed_out", "*bf16"),
                    ("combine", "i32"),
                    ("eps", "fp32"),
                    ("tokens", "i32"),
                ],
                5,
                "(M, 4, 1)",
            ),
            _ => {
                return Err(ExecutorError::Manifest(format!(
                    "unexpected hc_cuda kernel {}",
                    spec.name
                )));
            }
        };
    let actual: Vec<(&str, &str)> = spec
        .arguments
        .iter()
        .map(|arg| (arg.name.as_str(), arg.argument_type.as_str()))
        .collect();
    if actual != expected_args {
        return Err(ExecutorError::Manifest(format!(
            "wrong hc_cuda ABI for {}",
            spec.name
        )));
    }
    if spec.num_warps != expected_warps || spec.shared_memory_bytes != 0 {
        return Err(ExecutorError::Manifest(format!(
            "wrong hc_cuda launch config for {}",
            spec.name
        )));
    }
    if spec.grid != Grid::parse(expected_grid)? {
        return Err(ExecutorError::Manifest(format!(
            "wrong hc_cuda grid for {} (expected {expected_grid})",
            spec.name
        )));
    }
    if spec.entry_symbol != spec.name {
        return Err(ExecutorError::Manifest(format!(
            "hc_cuda entry symbol {} does not match name {}",
            spec.entry_symbol, spec.name
        )));
    }
    Ok(())
}

#[cfg(test)]
pub(crate) fn write_mock_pack(directory: &Path) {
    write_mock_pack_entries(directory, true, true, true, true);
}

#[cfg(test)]
pub(crate) fn write_mock_pack_v6(directory: &Path) {
    write_mock_pack_entries(directory, true, true, true, false);
}

#[cfg(test)]
pub(crate) fn write_mock_pack_v5(directory: &Path) {
    write_mock_pack_entries(directory, true, true, false, false);
}

#[cfg(test)]
pub(crate) fn write_mock_pack_legacy7(directory: &Path) {
    write_mock_pack_entries(directory, true, false, false, false);
}

#[cfg(test)]
pub(crate) fn write_mock_pack_legacy5(directory: &Path) {
    write_mock_pack_entries(directory, false, false, false, false);
}

#[cfg(test)]
fn write_mock_pack_entries(
    directory: &Path,
    include_up_repacked: bool,
    include_v5: bool,
    include_v6_m64: bool,
    include_gated_mix_chunks: bool,
) {
    use std::fmt::Write as _;

    std::fs::create_dir_all(directory).unwrap();
    let image = b"mock hc_cuda v3 cubin";
    std::fs::write(directory.join("hc_cuda.cubin"), image).unwrap();
    let digest = sha256(image).hex();

    let mut entries: Vec<(&str, &[(&str, &str)], &str, u32)> = vec![
        (
            COMBINE_NORM_KERNEL,
            &[
                ("streams", "*bf16"),
                ("block", "*bf16"),
                ("injection", "*bf16"),
                ("has_pending", "*i32"),
                ("weight", "*bf16"),
                ("combined_out", "*bf16"),
                ("normed_out", "*bf16"),
                ("combine", "i32"),
                ("eps", "fp32"),
                ("tokens", "i32"),
            ],
            "(M, 4, 1)",
            8,
        ),
        (
            DOWN_BF16_FUSED_KERNEL,
            &[
                ("x", "*bf16"),
                ("w", "*bf16"),
                ("lowrank_out", "*bf16"),
                ("injection_out", "*bf16"),
                ("partials", "*fp32"),
                ("split_counters", "*u32"),
                ("m", "i32"),
                ("n", "i32"),
                ("k", "i32"),
            ],
            "(cdiv(N, 8), 4, 1)",
            8,
        ),
        (
            DOWN_W8A16_FUSED_KERNEL,
            &[
                ("x", "*bf16"),
                ("w_q", "*i8"),
                ("w_scales", "*fp32"),
                ("lowrank_out", "*bf16"),
                ("injection_out", "*bf16"),
                ("partials", "*fp32"),
                ("split_counters", "*u32"),
                ("m", "i32"),
                ("n", "i32"),
                ("k", "i32"),
            ],
            "(cdiv(N, 8), 4, 1)",
            8,
        ),
        (
            UP_GATED_MIX_BF16_KERNEL,
            &[
                ("lowrank", "*bf16"),
                ("w_up", "*bf16"),
                ("normed", "*bf16"),
                ("out", "*bf16"),
                ("m", "i32"),
            ],
            "(cdiv(2560, 8), 1, 1)",
            4,
        ),
        (
            UP_GATED_MIX_W8A16_KERNEL,
            &[
                ("lowrank", "*bf16"),
                ("w_up_q", "*i8"),
                ("w_up_scales", "*fp32"),
                ("normed", "*bf16"),
                ("out", "*bf16"),
                ("m", "i32"),
            ],
            "(cdiv(2560, 8), 1, 1)",
            4,
        ),
    ];
    if include_up_repacked {
        entries.push((
            UP_REPACK_W8A16_KERNEL,
            &[("w_up_q", "*i8"), ("w_up_q_repacked", "*i8")],
            "(cdiv(2560, 8), 1, 1)",
            4,
        ));
        entries.push((
            UP_GATED_MIX_W8A16_REPACKED_KERNEL,
            &[
                ("lowrank", "*bf16"),
                ("w_up_q_repacked", "*i8"),
                ("w_up_scales", "*fp32"),
                ("normed", "*bf16"),
                ("out", "*bf16"),
                ("m", "i32"),
            ],
            "(cdiv(2560, 8), 1, 1)",
            4,
        ));
    }
    if include_v5 {
        entries.push((
            REPACK_DOWN_W8A16_KERNEL,
            &[("w_down_q", "*i8"), ("n", "i32"), ("k", "i32")],
            "(cdiv(N, 8), 1, 1)",
            8,
        ));
        entries.push((
            COMBINE_NORM_DOWN_W8A16_REPACKED_M8_KERNEL,
            &[
                ("streams", "*bf16"),
                ("block", "*bf16"),
                ("injection", "*bf16"),
                ("has_pending", "*i32"),
                ("norm_weight", "*bf16"),
                ("combined_out", "*bf16"),
                ("normed_out", "*bf16"),
                ("w_down_q_repacked", "*i8"),
                ("w_down_scales", "*fp32"),
                ("lowrank_out", "*bf16"),
                ("injection_out", "*bf16"),
                ("partials", "*fp32"),
                ("split_counters", "*u32"),
                ("combine", "i32"),
                ("eps", "fp32"),
                ("m", "i32"),
                ("n", "i32"),
            ],
            "(cdiv(N, 24), 4, 1)",
            8,
        ));
        entries.push((
            DOWN_W8A16_REPACKED_FUSED_KERNEL,
            &[
                ("x", "*bf16"),
                ("w_q_repacked", "*i8"),
                ("w_scales", "*fp32"),
                ("lowrank_out", "*bf16"),
                ("injection_out", "*bf16"),
                ("partials", "*fp32"),
                ("split_counters", "*u32"),
                ("m", "i32"),
                ("n", "i32"),
                ("k", "i32"),
            ],
            "(cdiv(N, 8), 4, 1)",
            8,
        ));
        entries.push((
            UP_GATED_MIX_W8A16_REPACKED_M8_KERNEL,
            &[
                ("lowrank", "*bf16"),
                ("w_up_q_repacked", "*i8"),
                ("w_up_scales", "*fp32"),
                ("normed", "*bf16"),
                ("out", "*bf16"),
                ("staged_injection", "*bf16"),
                ("injection_out", "*bf16"),
                ("m", "i32"),
            ],
            "(cdiv(2560, 16), 1, 1)",
            4,
        ));
    }
    if include_v6_m64 {
        entries.push((
            DOWN_W8A16_REPACKED_FUSED_M64_KERNEL,
            &[
                ("x", "*bf16"),
                ("w_q_repacked", "*i8"),
                ("w_scales", "*fp32"),
                ("lowrank_out", "*bf16"),
                ("injection_out", "*bf16"),
                ("partials", "*fp32"),
                ("split_counters", "*u32"),
                ("m", "i32"),
                ("n", "i32"),
                ("k", "i32"),
            ],
            "(cdiv(N, 8), 4, 1)",
            8,
        ));
        entries.push((
            UP_GATED_MIX_W8A16_REPACKED_M64_KERNEL,
            &[
                ("lowrank", "*bf16"),
                ("w_up_q_repacked", "*i8"),
                ("w_up_scales", "*fp32"),
                ("normed", "*bf16"),
                ("out", "*bf16"),
                ("m", "i32"),
            ],
            "(cdiv(2560, 8), 1, 1)",
            4,
        ));
    }
    if include_gated_mix_chunks {
        entries.push((
            GATED_MIX_CHUNKS_KERNEL,
            &[
                ("normed", "*bf16"),
                ("gates", "*bf16"),
                ("out", "*bf16"),
                ("tokens", "i32"),
            ],
            "(M, 5, 1)",
            2,
        ));
        entries.push((
            UP_GATED_MIX_BF16_LARGE_M_KERNEL,
            &[
                ("lowrank", "*bf16"),
                ("w_up", "*bf16"),
                ("normed", "*bf16"),
                ("out", "*bf16"),
                ("m", "i32"),
            ],
            "(cdiv(M, 32), 40, 1)",
            4,
        ));
        entries.push((
            DOWN_W8A16_REPACKED_N24_SK5_KERNEL,
            &[
                ("x", "*bf16"),
                ("w_q_repacked", "*i8"),
                ("w_scales", "*fp32"),
                ("lowrank_out", "*bf16"),
                ("injection_out", "*bf16"),
                ("partials", "*fp32"),
                ("split_counters", "*u32"),
                ("m", "i32"),
                ("n", "i32"),
                ("k", "i32"),
            ],
            "(cdiv(N, 24), 5, 1)",
            8,
        ));
        entries.push((
            COMBINE_NORM_160_KERNEL,
            &[
                ("streams", "*bf16"),
                ("block", "*bf16"),
                ("injection", "*bf16"),
                ("has_pending", "*i32"),
                ("weight", "*bf16"),
                ("combined_out", "*bf16"),
                ("normed_out", "*bf16"),
                ("combine", "i32"),
                ("eps", "fp32"),
                ("tokens", "i32"),
            ],
            "(M, 4, 1)",
            5,
        ));
    }

    let mut json = String::from(
        "{\n  \"format\": \"sm80-cuda-kernels/v1\",\n  \"target\": {\"backend\": \"cuda\", \"architecture\": 80, \"warp_size\": 32},\n  \"kernels\": [\n",
    );
    for (idx, (name, args, grid, num_warps)) in entries.iter().enumerate() {
        if idx > 0 {
            json.push_str(",\n");
        }
        let mut args_json = String::new();
        for (a_idx, (a_name, a_ty)) in args.iter().enumerate() {
            if a_idx > 0 {
                args_json.push_str(", ");
            }
            let _ = write!(
                args_json,
                "{{\"name\": \"{a_name}\", \"type\": \"{a_ty}\"}}"
            );
        }
        let _ = write!(
            json,
            "    {{\"name\": \"{name}\", \"entry_symbol\": \"{name}\", \"arguments\": [{args_json}], \"hidden_arguments\": [], \"constexprs\": {{}}, \"num_warps\": {num_warps}, \"num_stages\": 1, \"shared_memory_bytes\": 0, \"grid\": \"{grid}\", \"cubin\": \"hc_cuda.cubin\", \"sha256\": \"{digest}\"}}"
        );
    }
    json.push_str("\n  ]\n}\n");
    std::fs::write(directory.join("manifest.json"), json).unwrap();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda::ffi::mock;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static COUNTER: AtomicUsize = AtomicUsize::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(label: &str) -> Self {
            let id = COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir()
                .join(format!("sm80-hc-cuda-{label}-{}-{id}", std::process::id()));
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
    fn mode_parse_and_helpers() {
        assert_eq!(QwenHcCudaMode::parse("off").unwrap(), QwenHcCudaMode::Off);
        assert_eq!(QwenHcCudaMode::parse("bf16").unwrap(), QwenHcCudaMode::Bf16);
        assert_eq!(
            QwenHcCudaMode::parse("w8a16").unwrap(),
            QwenHcCudaMode::W8a16
        );
        assert!(QwenHcCudaMode::parse("fp8").is_err());
        assert!(!QwenHcCudaMode::Off.is_enabled());
        assert!(QwenHcCudaMode::Bf16.is_enabled());
        assert!(!QwenHcCudaMode::Bf16.uses_w8a16());
        assert!(QwenHcCudaMode::W8a16.is_enabled());
        assert!(QwenHcCudaMode::W8a16.uses_w8a16());
        assert_eq!(HcCudaBackend::device_bytes(), 86_184);
        assert_eq!(HcCudaBackend::device_bytes_for_max_m(16), 86_184);
        assert_eq!(HcCudaBackend::device_bytes_for_max_m(64), 344_232);
        assert_eq!(HC_CUDA_DEFAULT_MAX_M, 16);
        assert_eq!(HC_CUDA_M16_MAX_M, 16);
        assert_eq!(HC_CUDA_MAX_M, 64);
    }

    #[test]
    fn down_epilogue_resolution_is_opt_in() {
        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();
        let stream = ctx.stream().unwrap();
        let pack = TempDir::new("down-epilogue");
        write_mock_pack(&pack.0);
        let path = pack.0.join("manifest.json");
        let mut manifest: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        let mut entry = manifest["kernels"][0].clone();
        entry["name"] = DOWN_EPILOGUE_KERNEL.into();
        entry["entry_symbol"] = DOWN_EPILOGUE_KERNEL.into();
        entry["arguments"] = serde_json::json!([
            {"name": "x_ptr", "type": "*bf16"},
            {"name": "lowrank_out_ptr", "type": "*bf16"},
            {"name": "injection_out_ptr", "type": "*bf16"},
            {"name": "down_n", "type": "i32"},
        ]);
        entry["grid"] = "(M, 1, 1)".into();
        entry["num_warps"] = 3.into();
        let kernels = manifest["kernels"].as_array_mut().unwrap();
        let baseline_lookups = kernels.len();
        kernels.push(entry);
        std::fs::write(path, manifest.to_string()).unwrap();

        for enabled in [false, true] {
            mock::clear_calls();
            let backend = HcCudaBackend::load(
                &ctx,
                &stream,
                &pack.0,
                QwenHcCudaMode::Bf16,
                false,
                false,
                false,
                enabled,
                HC_CUDA_DEFAULT_MAX_M,
            )
            .unwrap();
            assert_eq!(backend.has_down_epilogue(), enabled);
            assert_eq!(
                mock::calls()
                    .into_iter()
                    .filter(|op| *op == mock::Operation::ModuleGetFunction)
                    .count(),
                baseline_lookups + usize::from(enabled),
            );
        }
    }

    #[test]
    fn load_validates_manifest_sha_abi_grid_and_launches_all_five_kernels() {
        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();
        let stream = ctx.stream().unwrap();

        // Off mode rejected.
        let valid = TempDir::new("valid");
        write_mock_pack(&valid.0);
        let err = HcCudaBackend::load(
            &ctx,
            &stream,
            &valid.0,
            QwenHcCudaMode::Off,
            false,
            false,
            false,
            false,
            HC_CUDA_DEFAULT_MAX_M,
        )
        .err()
        .unwrap();
        assert!(matches!(err, ExecutorError::Manifest(_)), "{err}");

        // require_up_repacked or require_v5 with Bf16 mode rejected; max_m > 16 requires w8a16 + v5.
        let err = HcCudaBackend::load(
            &ctx,
            &stream,
            &valid.0,
            QwenHcCudaMode::Bf16,
            true,
            false,
            false,
            false,
            HC_CUDA_DEFAULT_MAX_M,
        )
        .err()
        .unwrap();
        assert!(
            matches!(err, ExecutorError::Manifest(ref msg) if msg.contains("--qwen-hc-cuda w8a16")),
            "{err}"
        );
        let err = HcCudaBackend::load(
            &ctx,
            &stream,
            &valid.0,
            QwenHcCudaMode::Bf16,
            false,
            true,
            false,
            false,
            HC_CUDA_DEFAULT_MAX_M,
        )
        .err()
        .unwrap();
        assert!(
            matches!(err, ExecutorError::Manifest(ref msg) if msg.contains("--qwen-hc-cuda w8a16")),
            "{err}"
        );
        let err = HcCudaBackend::load(
            &ctx,
            &stream,
            &valid.0,
            QwenHcCudaMode::Bf16,
            false,
            false,
            false,
            false,
            64,
        )
        .err()
        .unwrap();
        assert!(
            matches!(err, ExecutorError::Manifest(ref msg) if msg.contains("--qwen-hc-cuda-max-m > 16")),
            "{err}"
        );
        let err = HcCudaBackend::load(
            &ctx,
            &stream,
            &valid.0,
            QwenHcCudaMode::W8a16,
            true,
            false,
            false,
            false,
            64,
        )
        .err()
        .unwrap();
        assert!(
            matches!(err, ExecutorError::Manifest(ref msg) if msg.contains("--qwen-hc-cuda-v5")),
            "{err}"
        );

        // Legacy 5-entry pack: loads with flags off, rejected with up_repacked or v5.
        let legacy5 = TempDir::new("legacy5");
        write_mock_pack_legacy5(&legacy5.0);
        let legacy_backend = HcCudaBackend::load(
            &ctx,
            &stream,
            &legacy5.0,
            QwenHcCudaMode::W8a16,
            false,
            false,
            false,
            false,
            HC_CUDA_DEFAULT_MAX_M,
        )
        .unwrap();
        assert!(!legacy_backend.has_up_repacked());
        assert!(!legacy_backend.has_v5());
        assert!(!legacy_backend.has_v6_m64());
        assert!(!legacy_backend.has_gated_mix_chunks());
        let err = HcCudaBackend::load(
            &ctx,
            &stream,
            &legacy5.0,
            QwenHcCudaMode::W8a16,
            true,
            false,
            false,
            false,
            HC_CUDA_DEFAULT_MAX_M,
        )
        .err()
        .unwrap();
        assert!(
            matches!(err, ExecutorError::Manifest(ref msg) if msg.contains(UP_REPACK_W8A16_KERNEL)),
            "{err}"
        );

        // Legacy 7-entry v4 pack: loads with v5=false, rejected cleanly with v5=true.
        let legacy7 = TempDir::new("legacy7");
        write_mock_pack_legacy7(&legacy7.0);
        let legacy7_backend = HcCudaBackend::load(
            &ctx,
            &stream,
            &legacy7.0,
            QwenHcCudaMode::W8a16,
            true,
            false,
            false,
            false,
            HC_CUDA_DEFAULT_MAX_M,
        )
        .unwrap();
        assert!(legacy7_backend.has_up_repacked());
        assert!(!legacy7_backend.has_v5());
        assert!(!legacy7_backend.has_v6_m64());
        assert!(!legacy7_backend.has_gated_mix_chunks());
        let err = HcCudaBackend::load(
            &ctx,
            &stream,
            &legacy7.0,
            QwenHcCudaMode::W8a16,
            true,
            true,
            false,
            false,
            HC_CUDA_DEFAULT_MAX_M,
        )
        .err()
        .unwrap();
        assert!(
            matches!(err, ExecutorError::Manifest(ref msg) if msg.contains(REPACK_DOWN_W8A16_KERNEL)),
            "{err}"
        );

        // Legacy 11-entry v5 pack: loads cleanly with max_m=16, rejected cleanly with max_m=64.
        let legacy11 = TempDir::new("legacy11_v5");
        write_mock_pack_v5(&legacy11.0);
        let legacy11_backend = HcCudaBackend::load(
            &ctx,
            &stream,
            &legacy11.0,
            QwenHcCudaMode::W8a16,
            true,
            true,
            false,
            false,
            HC_CUDA_DEFAULT_MAX_M,
        )
        .unwrap();
        assert!(legacy11_backend.has_v5());
        assert!(!legacy11_backend.has_v6_m64());
        assert!(!legacy11_backend.has_gated_mix_chunks());
        let err = HcCudaBackend::load(
            &ctx,
            &stream,
            &legacy11.0,
            QwenHcCudaMode::W8a16,
            true,
            true,
            false,
            false,
            64,
        )
        .err()
        .unwrap();
        assert!(
            matches!(err, ExecutorError::Manifest(ref msg) if msg.contains(DOWN_W8A16_REPACKED_FUSED_M64_KERNEL)),
            "{err}"
        );

        // Legacy 13-entry v6 pack: loads cleanly with gated_mix_chunks=false, rejected cleanly when true.
        let legacy13 = TempDir::new("legacy13_v6");
        write_mock_pack_v6(&legacy13.0);
        let legacy13_backend = HcCudaBackend::load(
            &ctx,
            &stream,
            &legacy13.0,
            QwenHcCudaMode::W8a16,
            true,
            true,
            false,
            false,
            64,
        )
        .unwrap();
        assert!(legacy13_backend.has_v6_m64());
        assert!(!legacy13_backend.has_gated_mix_chunks());
        let err = HcCudaBackend::load(
            &ctx,
            &stream,
            &legacy13.0,
            QwenHcCudaMode::W8a16,
            true,
            true,
            true,
            false,
            64,
        )
        .err()
        .unwrap();
        assert!(
            matches!(err, ExecutorError::Manifest(ref msg) if msg.contains(GATED_MIX_CHUNKS_KERNEL)),
            "{err}"
        );

        // Corrupt cubin -> KernelHashMismatch.
        let corrupt = TempDir::new("corrupt");
        write_mock_pack(&corrupt.0);
        std::fs::write(corrupt.0.join("hc_cuda.cubin"), b"corrupt").unwrap();
        let err = HcCudaBackend::load(
            &ctx,
            &stream,
            &corrupt.0,
            QwenHcCudaMode::Bf16,
            false,
            false,
            false,
            false,
            HC_CUDA_DEFAULT_MAX_M,
        )
        .err()
        .unwrap();
        assert!(matches!(err, ExecutorError::KernelHashMismatch(_)), "{err}");

        // Wrong ABI -> Manifest error.
        let bad_abi = TempDir::new("badabi");
        write_mock_pack(&bad_abi.0);
        let manifest = std::fs::read_to_string(bad_abi.0.join("manifest.json")).unwrap();
        std::fs::write(
            bad_abi.0.join("manifest.json"),
            manifest.replace("\"eps\", \"type\": \"fp32\"", "\"eps\", \"type\": \"fp64\""),
        )
        .unwrap();
        let err = HcCudaBackend::load(
            &ctx,
            &stream,
            &bad_abi.0,
            QwenHcCudaMode::Bf16,
            false,
            false,
            false,
            false,
            HC_CUDA_DEFAULT_MAX_M,
        )
        .err()
        .unwrap();
        assert!(
            matches!(err, ExecutorError::Manifest(ref msg) if msg.contains("wrong hc_cuda ABI")),
            "{err}"
        );

        // Wrong warps -> Manifest error.
        let bad_warps = TempDir::new("badwarps");
        write_mock_pack(&bad_warps.0);
        let manifest = std::fs::read_to_string(bad_warps.0.join("manifest.json")).unwrap();
        std::fs::write(
            bad_warps.0.join("manifest.json"),
            manifest.replacen("\"num_warps\": 8", "\"num_warps\": 4", 1),
        )
        .unwrap();
        let err = HcCudaBackend::load(
            &ctx,
            &stream,
            &bad_warps.0,
            QwenHcCudaMode::Bf16,
            false,
            false,
            false,
            false,
            HC_CUDA_DEFAULT_MAX_M,
        )
        .err()
        .unwrap();
        assert!(
            matches!(err, ExecutorError::Manifest(ref msg) if msg.contains("wrong hc_cuda launch config")),
            "{err}"
        );

        // Legacy v2 down grid (N, 1, 1) -> Manifest error.
        let bad_down_grid = TempDir::new("baddowngrid");
        write_mock_pack(&bad_down_grid.0);
        let manifest = std::fs::read_to_string(bad_down_grid.0.join("manifest.json")).unwrap();
        std::fs::write(
            bad_down_grid.0.join("manifest.json"),
            manifest.replacen("(cdiv(N, 8), 4, 1)", "(N, 1, 1)", 1),
        )
        .unwrap();
        let err = HcCudaBackend::load(
            &ctx,
            &stream,
            &bad_down_grid.0,
            QwenHcCudaMode::Bf16,
            false,
            false,
            false,
            false,
            HC_CUDA_DEFAULT_MAX_M,
        )
        .err()
        .unwrap();
        assert!(
            matches!(err, ExecutorError::Manifest(ref msg) if msg.contains("wrong hc_cuda grid")),
            "{err}"
        );

        // Legacy v1 up_gated_mix grid (cdiv(2560, 32)) -> Manifest error.
        let bad_grid = TempDir::new("badgrid");
        write_mock_pack(&bad_grid.0);
        let manifest = std::fs::read_to_string(bad_grid.0.join("manifest.json")).unwrap();
        std::fs::write(
            bad_grid.0.join("manifest.json"),
            manifest.replacen("cdiv(2560, 8)", "cdiv(2560, 32)", 1),
        )
        .unwrap();
        let err = HcCudaBackend::load(
            &ctx,
            &stream,
            &bad_grid.0,
            QwenHcCudaMode::Bf16,
            false,
            false,
            false,
            false,
            HC_CUDA_DEFAULT_MAX_M,
        )
        .err()
        .unwrap();
        assert!(
            matches!(err, ExecutorError::Manifest(ref msg) if msg.contains("wrong hc_cuda grid")),
            "{err}"
        );

        // Valid 14-entry v7 pack at default max_m=16 allocates exact 86,184 B (0 B delta).
        let before_allocs = mock::allocated_bytes();
        mock::clear_calls();
        let backend = HcCudaBackend::load(
            &ctx,
            &stream,
            &valid.0,
            QwenHcCudaMode::W8a16,
            true,
            true,
            true,
            false,
            HC_CUDA_DEFAULT_MAX_M,
        )
        .unwrap();
        assert!(backend.has_up_repacked());
        assert!(backend.has_v5());
        assert!(backend.has_v6_m64());
        assert!(backend.has_gated_mix_chunks());
        assert_eq!(
            mock::allocated_bytes() - before_allocs,
            HcCudaBackend::device_bytes()
        );
        assert!(
            mock::calls().contains(&mock::Operation::CopyHostToDevice),
            "HcCudaBackend::load must zero-initialize split_counters once via H2D copy"
        );
        assert_eq!(backend.mode(), QwenHcCudaMode::W8a16);

        // Valid 14-entry v7 pack at max_m=64 allocates exact 344,232 B (+0.25 MiB).
        let before_m64_allocs = mock::allocated_bytes();
        let backend_m64 = HcCudaBackend::load(
            &ctx,
            &stream,
            &valid.0,
            QwenHcCudaMode::W8a16,
            true,
            true,
            true,
            false,
            64,
        )
        .unwrap();
        assert_eq!(
            mock::allocated_bytes() - before_m64_allocs,
            HcCudaBackend::device_bytes_for_max_m(64)
        );
        assert_eq!(
            HcCudaBackend::device_bytes_for_max_m(64) - HcCudaBackend::device_bytes(),
            258_048
        );
        let bf16 = ctx.allocate::<u16>(16 * 10240).unwrap();
        let i32_buf = ctx.allocate::<i32>(16).unwrap();
        let i8_buf = ctx.allocate::<i8>(336 * 10240).unwrap();
        let up_i8_src = ctx.allocate::<i8>(HC_CUDA_UP_REPACK_ELEMENTS).unwrap();
        let up_i8_dst = ctx.allocate::<i8>(HC_CUDA_UP_REPACK_ELEMENTS).unwrap();
        let f32_buf = ctx.allocate::<f32>(10240).unwrap();

        mock::clear_launches();
        backend
            .launch_combine_norm(
                &stream,
                bf16.as_arg(),
                bf16.as_arg(),
                bf16.as_arg(),
                i32_buf.as_arg(),
                bf16.as_arg(),
                bf16.as_arg(),
                bf16.as_arg(),
                true,
                1e-6f32,
                5,
            )
            .unwrap();
        backend
            .launch_down_bf16_fused(&stream, &bf16, &bf16, &bf16, &bf16, 5, 336, 10240)
            .unwrap();
        backend
            .launch_down_w8a16_fused(
                &stream, &bf16, &i8_buf, &f32_buf, &bf16, &bf16, 5, 320, 10240,
            )
            .unwrap();
        backend
            .launch_up_gated_mix_bf16(&stream, &bf16, &bf16, &bf16, &bf16, 5)
            .unwrap();
        backend
            .launch_up_gated_mix_w8a16(&stream, &bf16, &up_i8_src, &f32_buf, &bf16, &bf16, 5)
            .unwrap();
        backend
            .launch_up_repack_w8a16(&stream, &up_i8_src, &up_i8_dst)
            .unwrap();
        backend
            .launch_up_gated_mix_w8a16_repacked(
                &stream, &bf16, &up_i8_dst, &f32_buf, &bf16, &bf16, 5,
            )
            .unwrap();
        backend
            .launch_repack_down_w8a16(&stream, &i8_buf, 336, 10240)
            .unwrap();
        backend
            .launch_combine_norm_down_w8a16_repacked_m8(
                &stream,
                bf16.as_arg(),
                bf16.as_arg(),
                bf16.as_arg(),
                i32_buf.as_arg(),
                bf16.as_arg(),
                bf16.as_arg(),
                &bf16,
                &i8_buf,
                &f32_buf,
                &bf16,
                true,
                true,
                1e-6f32,
                7,
                336,
            )
            .unwrap();
        backend
            .launch_down_w8a16_repacked_fused(
                &stream, &bf16, &i8_buf, &f32_buf, &bf16, &bf16, 12, 336, 10240,
            )
            .unwrap();
        backend
            .launch_up_gated_mix_w8a16_repacked_m8(
                &stream,
                &bf16,
                &up_i8_dst,
                &f32_buf,
                &bf16,
                &bf16,
                Some(&bf16),
                7,
            )
            .unwrap();

        let launches = mock::launches();
        assert_eq!(launches.len(), 11);
        assert_eq!(launches[0].name, COMBINE_NORM_KERNEL);
        assert_eq!(launches[0].grid, [5, 4, 1]);
        assert_eq!(launches[0].block, [256, 1, 1]);
        assert_eq!(launches[0].arguments[7], 1);
        assert_eq!(launches[0].arguments[8], 1e-6f32.to_bits() as u64);
        assert_eq!(launches[0].arguments[9], 5);

        assert_eq!(launches[1].name, DOWN_BF16_FUSED_KERNEL);
        assert_eq!(launches[1].grid, [42, 4, 1]);
        assert_eq!(launches[1].block, [256, 1, 1]);
        assert_eq!(launches[1].arguments[4], backend.partials.address());
        assert_eq!(launches[1].arguments[5], backend.split_counters.address());
        assert_eq!(&launches[1].arguments[6..], &[5, 336, 10240]);

        assert_eq!(launches[2].name, DOWN_W8A16_FUSED_KERNEL);
        assert_eq!(launches[2].grid, [40, 4, 1]);
        assert_eq!(launches[2].block, [256, 1, 1]);
        assert_eq!(launches[2].arguments[5], backend.partials.address());
        assert_eq!(launches[2].arguments[6], backend.split_counters.address());
        assert_eq!(&launches[2].arguments[7..], &[5, 320, 10240]);

        assert_eq!(launches[3].name, UP_GATED_MIX_BF16_KERNEL);
        assert_eq!(launches[3].grid, [320, 1, 1]);
        assert_eq!(launches[3].block, [128, 1, 1]);
        assert_eq!(launches[3].arguments[4], 5);

        assert_eq!(launches[4].name, UP_GATED_MIX_W8A16_KERNEL);
        assert_eq!(launches[4].grid, [320, 1, 1]);
        assert_eq!(launches[4].block, [128, 1, 1]);
        assert_eq!(launches[4].arguments[5], 5);

        assert_eq!(launches[5].name, UP_REPACK_W8A16_KERNEL);
        assert_eq!(launches[5].grid, [320, 1, 1]);
        assert_eq!(launches[5].block, [128, 1, 1]);
        assert_eq!(launches[5].arguments[0], up_i8_src.address());
        assert_eq!(launches[5].arguments[1], up_i8_dst.address());

        assert_eq!(launches[6].name, UP_GATED_MIX_W8A16_REPACKED_KERNEL);
        assert_eq!(launches[6].grid, [320, 1, 1]);
        assert_eq!(launches[6].block, [128, 1, 1]);
        assert_eq!(launches[6].arguments[1], up_i8_dst.address());
        assert_eq!(launches[6].arguments[5], 5);

        assert_eq!(launches[7].name, REPACK_DOWN_W8A16_KERNEL);
        assert_eq!(launches[7].grid, [42, 1, 1]);
        assert_eq!(launches[7].block, [256, 1, 1]);
        assert_eq!(launches[7].arguments[0], i8_buf.address());
        assert_eq!(&launches[7].arguments[1..], &[336, 10240]);

        let expected_stage_addr =
            backend.partials.address() + (HC_CUDA_V5_INJECTION_STAGE_OFFSET_F32 * 4) as u64;
        assert_eq!(launches[8].name, COMBINE_NORM_DOWN_W8A16_REPACKED_M8_KERNEL);
        assert_eq!(launches[8].grid, [14, 4, 1]);
        assert_eq!(launches[8].block, [256, 1, 1]);
        assert_eq!(launches[8].arguments[10], expected_stage_addr);
        assert_eq!(launches[8].arguments[11], backend.partials.address());
        assert_eq!(launches[8].arguments[12], backend.split_counters.address());
        assert_eq!(launches[8].arguments[13], 1);
        assert_eq!(launches[8].arguments[14], 1e-6f32.to_bits() as u64);
        assert_eq!(&launches[8].arguments[15..], &[7, 336]);

        assert_eq!(launches[9].name, DOWN_W8A16_REPACKED_FUSED_KERNEL);
        assert_eq!(launches[9].grid, [42, 4, 1]);
        assert_eq!(launches[9].block, [256, 1, 1]);
        assert_eq!(&launches[9].arguments[7..], &[12, 336, 10240]);

        assert_eq!(launches[10].name, UP_GATED_MIX_W8A16_REPACKED_M8_KERNEL);
        assert_eq!(launches[10].grid, [160, 1, 1]);
        assert_eq!(launches[10].block, [128, 1, 1]);
        assert_eq!(launches[10].arguments[5], expected_stage_addr);
        assert_eq!(launches[10].arguments[6], bf16.address());
        assert_eq!(launches[10].arguments[7], 7);

        // Bounds errors for M > 16, unaligned K, aliasing repack, or wrong repack size.
        assert!(
            backend
                .launch_down_bf16_fused(&stream, &bf16, &bf16, &bf16, &bf16, 17, 336, 10240)
                .is_err()
        );
        assert!(
            backend
                .launch_down_w8a16_fused(
                    &stream, &bf16, &i8_buf, &f32_buf, &bf16, &bf16, 5, 336, 100
                )
                .is_err()
        );
        assert!(
            backend
                .launch_up_gated_mix_bf16(&stream, &bf16, &bf16, &bf16, &bf16, 17)
                .is_err()
        );
        assert!(
            backend
                .launch_up_gated_mix_w8a16(&stream, &bf16, &up_i8_src, &f32_buf, &bf16, &bf16, 0)
                .is_err()
        );
        assert!(
            backend
                .launch_up_repack_w8a16(&stream, &up_i8_src, &up_i8_src)
                .is_err()
        );
        assert!(
            backend
                .launch_up_repack_w8a16(&stream, &i8_buf, &up_i8_dst)
                .is_err()
        );
        assert!(
            backend
                .launch_up_gated_mix_w8a16_repacked(
                    &stream, &bf16, &up_i8_dst, &f32_buf, &bf16, &bf16, 17
                )
                .is_err()
        );
        assert!(
            legacy_backend
                .launch_up_repack_w8a16(&stream, &up_i8_src, &up_i8_dst)
                .is_err()
        );
        assert!(
            legacy_backend
                .launch_up_gated_mix_w8a16_repacked(
                    &stream, &bf16, &up_i8_dst, &f32_buf, &bf16, &bf16, 5
                )
                .is_err()
        );
        assert!(
            backend
                .launch_repack_down_w8a16(&stream, &i8_buf, 320, 10240)
                .is_err()
        );
        assert!(
            backend
                .launch_combine_norm_down_w8a16_repacked_m8(
                    &stream,
                    bf16.as_arg(),
                    bf16.as_arg(),
                    bf16.as_arg(),
                    i32_buf.as_arg(),
                    bf16.as_arg(),
                    bf16.as_arg(),
                    &bf16,
                    &i8_buf,
                    &f32_buf,
                    &bf16,
                    true,
                    true,
                    1e-6f32,
                    9,
                    336,
                )
                .is_err()
        );
        assert!(
            backend
                .launch_down_w8a16_repacked_fused(
                    &stream, &bf16, &i8_buf, &f32_buf, &bf16, &bf16, 5, 336, 64
                )
                .is_err()
        );
        assert!(
            backend
                .launch_up_gated_mix_w8a16_repacked_m8(
                    &stream, &bf16, &up_i8_dst, &f32_buf, &bf16, &bf16, None, 9,
                )
                .is_err()
        );
        assert!(
            legacy7_backend
                .launch_repack_down_w8a16(&stream, &i8_buf, 336, 10240)
                .is_err()
        );

        // Wave P3 (hc_cuda_v6) m64 launches and bounds checks.
        mock::clear_launches();
        backend_m64
            .launch_down_w8a16_repacked_fused_m64(
                &stream, &bf16, &i8_buf, &f32_buf, &bf16, &bf16, 40, 336, 10240,
            )
            .unwrap();
        backend_m64
            .launch_up_gated_mix_w8a16_repacked_m64(
                &stream, &bf16, &up_i8_dst, &f32_buf, &bf16, &bf16, 40,
            )
            .unwrap();
        let m64_launches = mock::launches();
        assert_eq!(m64_launches.len(), 2);
        assert_eq!(m64_launches[0].name, DOWN_W8A16_REPACKED_FUSED_M64_KERNEL);
        assert_eq!(m64_launches[0].grid, [42, 4, 1]);
        assert_eq!(m64_launches[0].block, [256, 1, 1]);
        assert_eq!(m64_launches[0].arguments[5], backend_m64.partials.address());
        assert_eq!(
            m64_launches[0].arguments[6],
            backend_m64.split_counters.address()
        );
        assert_eq!(&m64_launches[0].arguments[7..], &[40, 336, 10240]);
        assert_eq!(m64_launches[1].name, UP_GATED_MIX_W8A16_REPACKED_M64_KERNEL);
        assert_eq!(m64_launches[1].grid, [320, 1, 1]);
        assert_eq!(m64_launches[1].block, [128, 1, 1]);
        assert_eq!(m64_launches[1].arguments[5], 40);

        // m64 bounds checks: backend loaded at max_m=16 rejects M=20; backend_m64 rejects M=65 or k=64.
        assert!(
            backend
                .launch_down_w8a16_repacked_fused_m64(
                    &stream, &bf16, &i8_buf, &f32_buf, &bf16, &bf16, 20, 336, 10240
                )
                .is_err()
        );
        assert!(
            backend_m64
                .launch_down_w8a16_repacked_fused_m64(
                    &stream, &bf16, &i8_buf, &f32_buf, &bf16, &bf16, 65, 336, 10240
                )
                .is_err()
        );
        assert!(
            backend_m64
                .launch_down_w8a16_repacked_fused_m64(
                    &stream, &bf16, &i8_buf, &f32_buf, &bf16, &bf16, 20, 336, 64
                )
                .is_err()
        );
        assert!(
            backend_m64
                .launch_up_gated_mix_w8a16_repacked_m64(
                    &stream, &bf16, &up_i8_dst, &f32_buf, &bf16, &bf16, 65
                )
                .is_err()
        );
        assert!(
            legacy11_backend
                .launch_up_gated_mix_w8a16_repacked_m64(
                    &stream, &bf16, &up_i8_dst, &f32_buf, &bf16, &bf16, 20
                )
                .is_err()
        );

        // Wave P5b (hc_cuda_v7): hc_gated_mix_chunks_cuda launches at M=3072, no-ops at M=0,
        // and errors cleanly on legacy v6 packs.
        mock::clear_launches();
        backend
            .launch_gated_mix_chunks(&stream, &bf16, &bf16, &bf16, 0)
            .unwrap();
        assert!(mock::launches().is_empty());
        backend
            .launch_gated_mix_chunks(&stream, &bf16, &bf16, &bf16, 3072)
            .unwrap();
        let mix_launches = mock::launches();
        assert_eq!(mix_launches.len(), 1);
        assert_eq!(mix_launches[0].name, GATED_MIX_CHUNKS_KERNEL);
        assert_eq!(mix_launches[0].grid, [3072, 5, 1]);
        assert_eq!(mix_launches[0].block, [64, 1, 1]);
        assert_eq!(mix_launches[0].shared_memory_bytes, 0);
        assert_eq!(mix_launches[0].arguments.len(), 4);
        assert_eq!(mix_launches[0].arguments[3], 3072);
        assert!(
            legacy13_backend
                .launch_gated_mix_chunks(&stream, &bf16, &bf16, &bf16, 3072)
                .is_err()
        );

        // Wave V2A: hc_combine_norm_160_cuda (Block=160) and hc_down_w8a16_repacked_n24_sk5_cuda
        // (Grid=(14, 5, 1)=70 CTAs, Block=256) launch cleanly and reject legacy packs / bad dims.
        assert!(backend.has_combine_norm_160());
        assert!(backend.has_down_n24_sk5());
        assert!(!legacy13_backend.has_combine_norm_160());
        assert!(!legacy13_backend.has_down_n24_sk5());
        mock::clear_launches();
        backend
            .launch_combine_norm_160(
                &stream,
                bf16.as_arg(),
                bf16.as_arg(),
                bf16.as_arg(),
                i32_buf.as_arg(),
                bf16.as_arg(),
                bf16.as_arg(),
                bf16.as_arg(),
                true,
                1e-6,
                5,
            )
            .unwrap();
        backend
            .launch_down_w8a16_repacked_n24_sk5(
                &stream, &bf16, &i8_buf, &f32_buf, &bf16, &bf16, 5, 336, 10240,
            )
            .unwrap();
        let v2a_launches = mock::launches();
        assert_eq!(v2a_launches.len(), 2);
        assert_eq!(v2a_launches[0].name, COMBINE_NORM_160_KERNEL);
        assert_eq!(v2a_launches[0].grid, [5, 4, 1]);
        assert_eq!(v2a_launches[0].block, [160, 1, 1]);
        assert_eq!(v2a_launches[1].name, DOWN_W8A16_REPACKED_N24_SK5_KERNEL);
        assert_eq!(v2a_launches[1].grid, [14, 5, 1]);
        assert_eq!(v2a_launches[1].block, [256, 1, 1]);
        assert!(
            backend
                .launch_down_w8a16_repacked_n24_sk5(
                    &stream, &bf16, &i8_buf, &f32_buf, &bf16, &bf16, 9, 336, 10240
                )
                .is_err()
        );
        assert!(
            backend
                .launch_down_w8a16_repacked_n24_sk5(
                    &stream, &bf16, &i8_buf, &f32_buf, &bf16, &bf16, 5, 336, 256
                )
                .is_err()
        );
    }
}
