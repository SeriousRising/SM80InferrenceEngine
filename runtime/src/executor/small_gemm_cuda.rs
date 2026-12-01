//! Dedicated zero-global-split-K SM80 Tensor-Core BF16 small GEMM backend
//! (Wave D7 / Q47 `--qwen-fused-mlp-tc` + Wave V2A `--qwen-fused-shared-down`,
//! `--small-gemm-prepack-b`).
//!
//! Sources live in `kernels/small_gemm_cuda/bf16_gemm_tc_m8.cu` and compile
//! with `tools/build_kernels.py --set small_gemm_cuda` into an
//! `sm80-cuda-kernels/v1` pack containing:
//! - `bf16_gemm_tc_m8_n8_cuda`: `N_TILE = 8`, 4 K-warps (128 threads/CTA),
//!   grid `(cdiv(N, 8), 1, 1)` (225 CTAs for `FUSED_MLP_N = 1800` = 3.04 CTAs/SM
//!   on CMP 170HX 74 SMs, 100% aligned, 4-deep `LDG.E.128` weight ring pipeline,
//!   padded `s_reduce[4][8][9]`).
//! - `bf16_gemm_tc_m8_n16_cuda`: `N_TILE = 16`, 4 K-warps (128 threads/CTA),
//!   grid `(cdiv(N, 16), 1, 1)` (113 CTAs for `N = 1800` with tail guard,
//!   transposed `mma.m16n8k16`, 3-deep `LDG.E.128` dual-row weight ring pipeline).
//! - `bf16_silu_mul_gemm_tc_m8_{n8,n16}_cuda` (Wave V2A, `--qwen-fused-shared-down`):
//!   fused `silu(gate) * up` (exact BF16 rounding matching `silu_and_mul_strided_bf16`)
//!   + `shared_down` GEMM (`1 <= M <= 8`, `lda = 1800` or `1280`, `0 B` extra smem).
//! - `bf16_repack_b_tc_m8_cuda`, `bf16_gemm_tc_m8_n8_prepacked_cuda`,
//!   `bf16_silu_mul_gemm_tc_m8_n8_prepacked_cuda` (Wave V2A, `--small-gemm-prepack-b`):
//!   dedicated tile-major MMA-ready prepacked copy of `B` (never mutating row-major
//!   `B` used by `M > 8` cuBLASLt fallback) for zero B-side warp shuffles and
//!   100% coalesced 512 B/warp weight reads.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;
#[cfg(test)]
use std::path::PathBuf;

use crate::cuda::{Context, CudaError, DeviceBuffer, Function, KernelArg, LaunchConfig, Stream};
#[cfg(test)]
use crate::execution_package::sha256;

use super::ExecutorError;
use super::grid::{Grid, GridVariables};
use super::manifest::{KernelManifest, KernelSpec};

pub(crate) const TC_M8_N8_KERNEL: &str = "bf16_gemm_tc_m8_n8_cuda";
pub(crate) const TC_M8_N16_KERNEL: &str = "bf16_gemm_tc_m8_n16_cuda";
pub(crate) const TC_M8_SILU_MUL_N8_KERNEL: &str = "bf16_silu_mul_gemm_tc_m8_n8_cuda";
pub(crate) const TC_M8_SILU_MUL_N16_KERNEL: &str = "bf16_silu_mul_gemm_tc_m8_n16_cuda";
pub(crate) const TC_M8_REPACK_B_KERNEL: &str = "bf16_repack_b_tc_m8_cuda";
pub(crate) const TC_M8_N8_PREPACKED_KERNEL: &str = "bf16_gemm_tc_m8_n8_prepacked_cuda";
pub(crate) const TC_M8_SILU_MUL_N8_PREPACKED_KERNEL: &str =
    "bf16_silu_mul_gemm_tc_m8_n8_prepacked_cuda";
pub(crate) const TC_M8_SILU_MUL_N16_PREPACKED_KERNEL: &str =
    "bf16_silu_mul_gemm_tc_m8_n16_prepacked_cuda";
pub(crate) const SMALL_N_KERNEL: &str = "bf16_gemm_tc_small_n_sk_cuda";
pub(crate) const SMALL_N_MAX_M: u32 = 64;
const SMALL_N_WARPS: u32 = 8;
pub(crate) const TC_M8_SMALL_N_SK_KERNEL: &str = "bf16_gemm_tc_m8_small_n_sk_cuda";
const CUBIN_NAME: &str = "small_gemm_cuda.cubin";

pub(crate) const TC_M8_MAX_M: u32 = 8;
pub(crate) const TC_M8_K_WARPS: u32 = 4;
pub(crate) const TC_M8_K_ALIGN: u32 = 64;
pub(crate) const TC_M8_N_ALIGN: u32 = 8;
pub(crate) const TC_M8_N8_TILE: u32 = 8;
pub(crate) const TC_M8_N16_TILE: u32 = 16;
pub(crate) const TC_M8_SMALL_N_MAX_N: u32 = 512;
pub(crate) const TC_M8_SMALL_N_MAX_SPLIT_K: u32 = 8;
pub(crate) const TC_M8_SMALL_N_MAX_N_TILES: usize = (TC_M8_SMALL_N_MAX_N / TC_M8_N8_TILE) as usize;
pub(crate) const TC_M8_SMALL_N_PARTIALS_FLOATS: usize =
    TC_M8_SMALL_N_MAX_N_TILES * (TC_M8_SMALL_N_MAX_SPLIT_K as usize) * 64;

const GEMM_ARGS: &[(&str, &str)] = &[
    ("a_ptr", "*bf16"),
    ("b_ptr", "*bf16"),
    ("c_ptr", "*bf16"),
    ("m", "i32"),
    ("n", "i32"),
    ("k", "i32"),
    ("ldc", "i32"),
];

const SMALL_N_SK_GEMM_ARGS: &[(&str, &str)] = &[
    ("a_ptr", "*bf16"),
    ("b_ptr", "*bf16"),
    ("c_ptr", "*bf16"),
    ("partials_ptr", "*fp32"),
    ("locks_ptr", "*u32"),
    ("m", "i32"),
    ("n", "i32"),
    ("k", "i32"),
    ("ldc", "i32"),
    ("split_k", "i32"),
];

const SILU_MUL_GEMM_ARGS: &[(&str, &str)] = &[
    ("gate_up_ptr", "*bf16"),
    ("b_ptr", "*bf16"),
    ("c_ptr", "*bf16"),
    ("m", "i32"),
    ("n", "i32"),
    ("k", "i32"),
    ("lda", "i32"),
    ("ldc", "i32"),
];

const REPACK_B_ARGS: &[(&str, &str)] = &[
    ("b_in_ptr", "*bf16"),
    ("b_out_ptr", "*bf16"),
    ("n", "i32"),
    ("k", "i32"),
];

/// Tile selector between the two compiled SM80 `bf16_gemm_tc_m8` variants.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum SmallGemmTile {
    /// `N_TILE = 8`, 4 K-warps (128 threads), 225 CTAs at `N = 1800` (100% aligned).
    N8,
    /// `N_TILE = 16`, 4 K-warps (128 threads), 113 CTAs at `N = 1800` (transposed MMA).
    #[allow(dead_code)]
    N16,
}

impl SmallGemmTile {
    pub const fn kernel_name(self) -> &'static str {
        match self {
            Self::N8 => TC_M8_N8_KERNEL,
            Self::N16 => TC_M8_N16_KERNEL,
        }
    }
}

pub(crate) struct SmallGemmCudaBackend<'ctx> {
    specs: HashMap<String, KernelSpec>,
    functions: HashMap<String, Function<'ctx>>,
}

impl<'ctx> SmallGemmCudaBackend<'ctx> {
    pub fn load(ctx: &'ctx Context, directory: &Path) -> Result<Self, ExecutorError> {
        let path = directory.join("manifest.json");
        let text = std::fs::read_to_string(&path).map_err(|source| ExecutorError::Io {
            path: path.clone(),
            source,
        })?;
        let manifest = KernelManifest::parse_any(&text)?;
        if !manifest.is_native_cuda() {
            return Err(ExecutorError::Manifest(
                "small_gemm_cuda kernel set must use format sm80-cuda-kernels/v1".to_owned(),
            ));
        }

        let mut specs = HashMap::new();
        for spec in manifest.kernels {
            validate_abi(&spec)?;
            if specs.insert(spec.name.clone(), spec).is_some() {
                return Err(ExecutorError::Manifest(
                    "small_gemm_cuda manifest contains duplicate kernel entry".to_owned(),
                ));
            }
        }
        for required in [TC_M8_N8_KERNEL, TC_M8_N16_KERNEL] {
            if !specs.contains_key(required) {
                return Err(ExecutorError::Manifest(format!(
                    "small_gemm_cuda kernel set is missing {required}"
                )));
            }
        }

        let images = super::manifest::verify_cubins(directory, specs.values())?;

        let mut modules = HashMap::new();
        let mut functions = HashMap::new();
        for spec in specs.values() {
            if !modules.contains_key(&spec.cubin) {
                modules.insert(spec.cubin.clone(), ctx.load_module(&images[&spec.cubin].0)?);
            }
            let function = modules[&spec.cubin].get_function(&spec.entry_symbol)?;
            functions.insert(spec.name.clone(), function);
        }

        Ok(Self { specs, functions })
    }

    pub fn has_fused_shared_down(&self) -> bool {
        self.functions.contains_key(TC_M8_SILU_MUL_N8_KERNEL)
    }

    pub fn has_fused_shared_down_n16(&self) -> bool {
        self.functions.contains_key(TC_M8_SILU_MUL_N16_KERNEL)
    }

    pub fn has_fused_shared_down_n16_prepacked(&self) -> bool {
        self.functions.contains_key(TC_M8_REPACK_B_KERNEL)
            && self
                .functions
                .contains_key(TC_M8_SILU_MUL_N16_PREPACKED_KERNEL)
    }

    pub fn has_main_stream_small_n(&self) -> bool {
        self.functions.contains_key(SMALL_N_KERNEL)
    }

    pub fn has_small_n_sk(&self) -> bool {
        self.functions.contains_key(TC_M8_SMALL_N_SK_KERNEL)
    }

    pub fn has_prepack_b(&self) -> bool {
        self.functions.contains_key(TC_M8_REPACK_B_KERNEL)
            && self.functions.contains_key(TC_M8_N8_PREPACKED_KERNEL)
            && self
                .functions
                .contains_key(TC_M8_SILU_MUL_N8_PREPACKED_KERNEL)
    }

    /// Selects the Split-K factor for small-N BF16 GEMMs (`1 <= M <= 8`,
    /// `8 <= N <= 512`, `N % 8 == 0`, `K >= 64`, `K % 64 == 0`), or `None`
    /// when the shape should stay on the existing GEMM path.
    pub fn select_small_n_split_k(&self, m: u32, n: u32, k: u32) -> Option<u32> {
        if !(1..=TC_M8_MAX_M).contains(&m)
            || n < TC_M8_N_ALIGN
            || n > TC_M8_SMALL_N_MAX_N
            || !n.is_multiple_of(TC_M8_N_ALIGN)
            || k < TC_M8_K_ALIGN
            || !k.is_multiple_of(TC_M8_K_ALIGN)
            || !self.has_small_n_sk()
        {
            return None;
        }
        let target = if n <= 128 {
            8
        } else if n <= 256 {
            4
        } else {
            2
        };
        let max_by_k = (k / TC_M8_K_ALIGN).max(1);
        Some(target.min(max_by_k).min(TC_M8_SMALL_N_MAX_SPLIT_K))
    }

    /// Selects the default SM80 tile for `(m, n, k)`, or `None` when the shape
    /// should remain on cuBLASLt (`m == 0`, `m > 8`, unaligned `n`/`k`).
    ///
    /// Wave D13a: defaults to `N8` across all aligned `1 <= m <= 8` shapes. On
    /// CMP 170HX (74 SMs) inside CUDA graphs, `N8` launches `cdiv(1800, 8) = 225`
    /// CTAs (`3.04` full waves, `99%` SM balance) whereas `N16` launches `113`
    /// CTAs (`1.53` waves with a 39-CTA wave-2 tail, regressing graphed verify
    /// by `+0.20 ms`). `SmallGemmTile::N16` remains loaded and launchable.
    pub fn select(&self, m: u32, n: u32, k: u32) -> Option<SmallGemmTile> {
        if !(1..=TC_M8_MAX_M).contains(&m)
            || n < TC_M8_N_ALIGN
            || !n.is_multiple_of(TC_M8_N_ALIGN)
            || k < TC_M8_K_ALIGN
            || !k.is_multiple_of(TC_M8_K_ALIGN)
        {
            return None;
        }
        Some(SmallGemmTile::N8)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch(
        &self,
        stream: &Stream<'ctx>,
        tile: SmallGemmTile,
        input: &DeviceBuffer<'ctx, u16>,
        weight: &DeviceBuffer<'ctx, u16>,
        output: &DeviceBuffer<'ctx, u16>,
        m: u32,
        n: u32,
        k: u32,
        ldc: u32,
    ) -> Result<(), ExecutorError> {
        self.launch_gemm_named(
            stream,
            tile.kernel_name(),
            input,
            weight,
            output,
            m,
            n,
            k,
            ldc,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_prepacked(
        &self,
        stream: &Stream<'ctx>,
        input: &DeviceBuffer<'ctx, u16>,
        weight_prepacked: &DeviceBuffer<'ctx, u16>,
        output: &DeviceBuffer<'ctx, u16>,
        m: u32,
        n: u32,
        k: u32,
        ldc: u32,
    ) -> Result<(), ExecutorError> {
        self.launch_gemm_named(
            stream,
            TC_M8_N8_PREPACKED_KERNEL,
            input,
            weight_prepacked,
            output,
            m,
            n,
            k,
            ldc,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_gemm_named(
        &self,
        stream: &Stream<'ctx>,
        name: &str,
        input: &DeviceBuffer<'ctx, u16>,
        weight: &DeviceBuffer<'ctx, u16>,
        output: &DeviceBuffer<'ctx, u16>,
        m: u32,
        n: u32,
        k: u32,
        ldc: u32,
    ) -> Result<(), ExecutorError> {
        let max_m = if name == SMALL_N_KERNEL {
            SMALL_N_MAX_M
        } else {
            TC_M8_MAX_M
        };
        if !(1..=max_m).contains(&m)
            || [n, k, ldc].into_iter().any(|dim| dim > i32::MAX as u32)
            || n < TC_M8_N_ALIGN
            || !n.is_multiple_of(TC_M8_N_ALIGN)
            || k < TC_M8_K_ALIGN
            || !k.is_multiple_of(TC_M8_K_ALIGN)
            || ldc < n
        {
            return Err(CudaError::InvalidLaunch(
                "small_gemm_cuda requires supported M, N%8==0, K%64==0, ldc>=N and i32 dimensions",
            )
            .into());
        }
        for (what, actual, rows, cols) in [
            ("small_gemm_cuda input", input.len(), m, k),
            ("small_gemm_cuda weight", weight.len(), n, k),
            ("small_gemm_cuda output", output.len(), m, ldc),
        ] {
            let needed = (rows as usize)
                .checked_mul(cols as usize)
                .ok_or(CudaError::SizeOverflow(what))?;
            if actual < needed {
                return Err(CudaError::InvalidLength {
                    what,
                    expected: needed,
                    actual,
                }
                .into());
            }
        }
        let spec = self.specs.get(name).ok_or_else(|| {
            ExecutorError::Manifest(format!("small_gemm_cuda kernel set is missing {name}"))
        })?;
        let function = self.functions.get(name).ok_or_else(|| {
            ExecutorError::Manifest(format!("small_gemm_cuda kernel set is missing {name}"))
        })?;
        let grid = spec.grid.evaluate(GridVariables { m, b: m, n })?;
        let args = [
            input.as_arg(),
            weight.as_arg(),
            output.as_arg(),
            (m as i32).into(),
            (n as i32).into(),
            (k as i32).into(),
            (ldc as i32).into(),
        ];
        stream.launch(
            function,
            LaunchConfig::new(grid, [spec.num_warps * 32, 1, 1], spec.shared_memory_bytes),
            &args,
        )?;
        Ok(())
    }

    pub fn launch_repack_b(
        &self,
        stream: &Stream<'ctx>,
        b_in: &DeviceBuffer<'ctx, u16>,
        b_out: &DeviceBuffer<'ctx, u16>,
        n: u32,
        k: u32,
    ) -> Result<(), ExecutorError> {
        if n < TC_M8_N_ALIGN
            || !n.is_multiple_of(TC_M8_N_ALIGN)
            || k < TC_M8_K_ALIGN
            || !k.is_multiple_of(TC_M8_K_ALIGN)
        {
            return Err(CudaError::InvalidLaunch(
                "bf16_repack_b_tc_m8_cuda requires N>=8, N%8==0, K>=64, K%64==0",
            )
            .into());
        }
        if b_in.raw_address() == b_out.raw_address() {
            return Err(CudaError::InvalidLaunch(
                "bf16_repack_b_tc_m8_cuda requires non-aliasing b_in and b_out",
            )
            .into());
        }
        let needed = (n as usize)
            .checked_mul(k as usize)
            .ok_or(CudaError::SizeOverflow("small_gemm_cuda repack_b"))?;
        for (what, actual) in [
            ("small_gemm_cuda repack_b input", b_in.len()),
            ("small_gemm_cuda repack_b output", b_out.len()),
        ] {
            if actual < needed {
                return Err(CudaError::InvalidLength {
                    what,
                    expected: needed,
                    actual,
                }
                .into());
            }
        }
        let spec = self.specs.get(TC_M8_REPACK_B_KERNEL).ok_or_else(|| {
            ExecutorError::Manifest(format!(
                "small_gemm_cuda kernel set is missing {TC_M8_REPACK_B_KERNEL}"
            ))
        })?;
        let function = self.functions.get(TC_M8_REPACK_B_KERNEL).ok_or_else(|| {
            ExecutorError::Manifest(format!(
                "small_gemm_cuda kernel set is missing {TC_M8_REPACK_B_KERNEL}"
            ))
        })?;
        let grid = spec.grid.evaluate(GridVariables { m: 1, b: 1, n })?;
        let args = [
            b_in.as_arg(),
            b_out.as_arg(),
            (n as i32).into(),
            (k as i32).into(),
        ];
        stream.launch(
            function,
            LaunchConfig::new(grid, [spec.num_warps * 32, 1, 1], spec.shared_memory_bytes),
            &args,
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_small_n_sk(
        &self,
        stream: &Stream<'ctx>,
        input: &DeviceBuffer<'ctx, u16>,
        weight: &DeviceBuffer<'ctx, u16>,
        output: &DeviceBuffer<'ctx, u16>,
        partials: &DeviceBuffer<'ctx, f32>,
        locks: &DeviceBuffer<'ctx, u32>,
        m: u32,
        n: u32,
        k: u32,
        ldc: u32,
        split_k: u32,
    ) -> Result<(), ExecutorError> {
        if !(1..=TC_M8_MAX_M).contains(&m)
            || n < TC_M8_N_ALIGN
            || n > TC_M8_SMALL_N_MAX_N
            || !n.is_multiple_of(TC_M8_N_ALIGN)
            || k < TC_M8_K_ALIGN
            || !k.is_multiple_of(TC_M8_K_ALIGN)
            || ldc < n
            || !(1..=TC_M8_SMALL_N_MAX_SPLIT_K).contains(&split_k)
        {
            return Err(CudaError::InvalidLaunch(
                "bf16_gemm_tc_m8_small_n_sk_cuda requires 1<=M<=8, 8<=N<=512, N%8==0, K%64==0, ldc>=N, 1<=split_k<=8",
            )
            .into());
        }
        for (what, actual, rows, cols) in [
            ("small_gemm_cuda small_n_sk input", input.len(), m, k),
            ("small_gemm_cuda small_n_sk weight", weight.len(), n, k),
            ("small_gemm_cuda small_n_sk output", output.len(), m, ldc),
        ] {
            let needed = (rows as usize)
                .checked_mul(cols as usize)
                .ok_or(CudaError::SizeOverflow(what))?;
            if actual < needed {
                return Err(CudaError::InvalidLength {
                    what,
                    expected: needed,
                    actual,
                }
                .into());
            }
        }
        let n_tiles = (n / TC_M8_N8_TILE) as usize;
        if split_k > 1 {
            let needed_partials = n_tiles
                .checked_mul(split_k as usize)
                .and_then(|v| v.checked_mul(64))
                .ok_or(CudaError::SizeOverflow(
                    "small_gemm_cuda small_n_sk partials",
                ))?;
            if partials.len() < needed_partials {
                return Err(CudaError::InvalidLength {
                    what: "small_gemm_cuda small_n_sk partials",
                    expected: needed_partials,
                    actual: partials.len(),
                }
                .into());
            }
            if locks.len() < n_tiles {
                return Err(CudaError::InvalidLength {
                    what: "small_gemm_cuda small_n_sk locks",
                    expected: n_tiles,
                    actual: locks.len(),
                }
                .into());
            }
        }
        let spec = self.specs.get(TC_M8_SMALL_N_SK_KERNEL).ok_or_else(|| {
            ExecutorError::Manifest(format!(
                "small_gemm_cuda kernel set is missing {TC_M8_SMALL_N_SK_KERNEL}"
            ))
        })?;
        let function = self.functions.get(TC_M8_SMALL_N_SK_KERNEL).ok_or_else(|| {
            ExecutorError::Manifest(format!(
                "small_gemm_cuda kernel set is missing {TC_M8_SMALL_N_SK_KERNEL}"
            ))
        })?;
        let grid = spec.grid.evaluate(GridVariables { m, b: split_k, n })?;
        let args = [
            input.as_arg(),
            weight.as_arg(),
            output.as_arg(),
            partials.as_arg(),
            locks.as_arg(),
            (m as i32).into(),
            (n as i32).into(),
            (k as i32).into(),
            (ldc as i32).into(),
            (split_k as i32).into(),
        ];
        stream.launch(
            function,
            LaunchConfig::new(grid, [spec.num_warps * 32, 1, 1], spec.shared_memory_bytes),
            &args,
        )?;
        Ok(())
    }

    #[allow(dead_code, clippy::too_many_arguments)]
    pub fn launch_silu_mul(
        &self,
        stream: &Stream<'ctx>,
        prepacked: bool,
        gate_up: KernelArg<'ctx, '_>,
        gate_up_len: usize,
        weight: &DeviceBuffer<'ctx, u16>,
        output: &DeviceBuffer<'ctx, u16>,
        m: u32,
        n: u32,
        k: u32,
        lda: u32,
        ldc: u32,
    ) -> Result<(), ExecutorError> {
        self.launch_silu_mul_tiled(
            stream,
            SmallGemmTile::N8,
            prepacked,
            gate_up,
            gate_up_len,
            weight,
            output,
            m,
            n,
            k,
            lda,
            ldc,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_silu_mul_tiled(
        &self,
        stream: &Stream<'ctx>,
        tile: SmallGemmTile,
        prepacked: bool,
        gate_up: KernelArg<'ctx, '_>,
        gate_up_len: usize,
        weight: &DeviceBuffer<'ctx, u16>,
        output: &DeviceBuffer<'ctx, u16>,
        m: u32,
        n: u32,
        k: u32,
        lda: u32,
        ldc: u32,
    ) -> Result<(), ExecutorError> {
        let name = match (tile, prepacked) {
            (SmallGemmTile::N8, false) => TC_M8_SILU_MUL_N8_KERNEL,
            (SmallGemmTile::N8, true) => TC_M8_SILU_MUL_N8_PREPACKED_KERNEL,
            (SmallGemmTile::N16, false) => TC_M8_SILU_MUL_N16_KERNEL,
            (SmallGemmTile::N16, true) => TC_M8_SILU_MUL_N16_PREPACKED_KERNEL,
        };
        if !(1..=TC_M8_MAX_M).contains(&m)
            || n < TC_M8_N_ALIGN
            || !n.is_multiple_of(TC_M8_N_ALIGN)
            || k < TC_M8_K_ALIGN
            || !k.is_multiple_of(TC_M8_K_ALIGN)
            || lda < 2 * k
            || !lda.is_multiple_of(8)
            || ldc < n
        {
            return Err(CudaError::InvalidLaunch(
                "small_gemm_cuda silu_mul requires 1<=M<=8, N%8==0, K%64==0, lda>=2K, lda%8==0, ldc>=N",
            )
            .into());
        }
        let needed_gate_up = ((m as usize - 1)
            .checked_mul(lda as usize)
            .and_then(|v| v.checked_add(2 * k as usize)))
        .ok_or(CudaError::SizeOverflow("small_gemm_cuda silu_mul gate_up"))?;
        if gate_up_len < needed_gate_up {
            return Err(CudaError::InvalidLength {
                what: "small_gemm_cuda silu_mul gate_up",
                expected: needed_gate_up,
                actual: gate_up_len,
            }
            .into());
        }
        for (what, actual, rows, cols) in [
            ("small_gemm_cuda silu_mul weight", weight.len(), n, k),
            ("small_gemm_cuda silu_mul output", output.len(), m, ldc),
        ] {
            let needed = (rows as usize)
                .checked_mul(cols as usize)
                .ok_or(CudaError::SizeOverflow(what))?;
            if actual < needed {
                return Err(CudaError::InvalidLength {
                    what,
                    expected: needed,
                    actual,
                }
                .into());
            }
        }
        let spec = self.specs.get(name).ok_or_else(|| {
            ExecutorError::Manifest(format!("small_gemm_cuda kernel set is missing {name}"))
        })?;
        let function = self.functions.get(name).ok_or_else(|| {
            ExecutorError::Manifest(format!("small_gemm_cuda kernel set is missing {name}"))
        })?;
        let grid = spec.grid.evaluate(GridVariables { m, b: m, n })?;
        let args = [
            gate_up,
            weight.as_arg(),
            output.as_arg(),
            (m as i32).into(),
            (n as i32).into(),
            (k as i32).into(),
            (lda as i32).into(),
            (ldc as i32).into(),
        ];
        stream.launch(
            function,
            LaunchConfig::new(grid, [spec.num_warps * 32, 1, 1], spec.shared_memory_bytes),
            &args,
        )?;
        Ok(())
    }
}

fn expected_constexprs(n_tile: u32, main_stream_small_n: bool) -> BTreeMap<String, u32> {
    let (max_m, warps) = if main_stream_small_n {
        (SMALL_N_MAX_M, SMALL_N_WARPS)
    } else {
        (TC_M8_MAX_M, TC_M8_K_WARPS)
    };
    [
        ("MAX_M", max_m),
        ("N_TILE", n_tile),
        ("K_WARPS", warps),
        ("K_ALIGN", TC_M8_K_ALIGN),
        ("N_ALIGN", TC_M8_N_ALIGN),
        ("THREADS", warps * 32),
    ]
    .into_iter()
    .map(|(name, value)| (name.to_owned(), value))
    .collect()
}

fn validate_abi(spec: &KernelSpec) -> Result<(), ExecutorError> {
    let (n_tile, expected_grid_str, expected_args) = match spec.name.as_str() {
        TC_M8_N8_KERNEL | TC_M8_N8_PREPACKED_KERNEL => {
            (TC_M8_N8_TILE, "(cdiv(N, 8), 1, 1)", GEMM_ARGS)
        }
        TC_M8_N16_KERNEL => (TC_M8_N16_TILE, "(cdiv(N, 16), 1, 1)", GEMM_ARGS),
        TC_M8_SILU_MUL_N8_KERNEL | TC_M8_SILU_MUL_N8_PREPACKED_KERNEL => {
            (TC_M8_N8_TILE, "(cdiv(N, 8), 1, 1)", SILU_MUL_GEMM_ARGS)
        }
        TC_M8_SILU_MUL_N16_KERNEL | TC_M8_SILU_MUL_N16_PREPACKED_KERNEL => {
            (TC_M8_N16_TILE, "(cdiv(N, 16), 1, 1)", SILU_MUL_GEMM_ARGS)
        }
        SMALL_N_KERNEL => (TC_M8_N8_TILE, "(cdiv(N, 8), cdiv(M, 16), 1)", GEMM_ARGS),
        TC_M8_SMALL_N_SK_KERNEL => (TC_M8_N8_TILE, "(cdiv(N, 8), B, 1)", SMALL_N_SK_GEMM_ARGS),
        TC_M8_REPACK_B_KERNEL => (TC_M8_N8_TILE, "(cdiv(N, 8), 1, 1)", REPACK_B_ARGS),
        _ => {
            return Err(ExecutorError::Manifest(format!(
                "unknown small_gemm_cuda kernel {}",
                spec.name
            )));
        }
    };
    if spec.entry_symbol != spec.name {
        return Err(ExecutorError::Manifest(format!(
            "{}: entry_symbol must match kernel name",
            spec.name
        )));
    }
    if spec.cubin != CUBIN_NAME {
        return Err(ExecutorError::Manifest(format!(
            "{}: expected cubin {CUBIN_NAME}, got {}",
            spec.name, spec.cubin
        )));
    }
    if !spec.variants.is_empty() {
        return Err(ExecutorError::Manifest(format!(
            "{} does not support variants",
            spec.name
        )));
    }
    let actual: Vec<_> = spec
        .arguments
        .iter()
        .map(|arg| (arg.name.as_str(), arg.argument_type.as_str()))
        .collect();
    if actual != expected_args {
        return Err(ExecutorError::KernelArgumentMismatch(spec.name.clone()));
    }
    let warps = if spec.name == SMALL_N_KERNEL {
        SMALL_N_WARPS
    } else {
        TC_M8_K_WARPS
    };
    if spec.num_warps != warps || spec.shared_memory_bytes != 0 {
        return Err(ExecutorError::Manifest(format!(
            "invalid small_gemm_cuda launch config for {} (warps={}, shared={})",
            spec.name, spec.num_warps, spec.shared_memory_bytes
        )));
    }
    let expected_grid = Grid::parse(expected_grid_str)?;
    if spec.grid != expected_grid {
        return Err(ExecutorError::Manifest(format!(
            "invalid small_gemm_cuda grid for {}: expected {expected_grid_str}",
            spec.name
        )));
    }
    let expected_consts = expected_constexprs(n_tile, spec.name == SMALL_N_KERNEL);
    if spec.constexprs != expected_consts {
        return Err(ExecutorError::Manifest(format!(
            "invalid small_gemm_cuda constexprs for {}: expected {expected_consts:?}, got {:?}",
            spec.name, spec.constexprs
        )));
    }
    Ok(())
}

#[cfg(test)]
pub(crate) fn write_mock_pack(directory: &Path) {
    write_mock_pack_entries(directory, true);
}

#[cfg(test)]
pub(crate) fn write_legacy_mock_pack(directory: &Path) {
    write_mock_pack_entries(directory, false);
}

#[cfg(test)]
fn write_mock_pack_entries(directory: &Path, include_v2a: bool) {
    use std::fmt::Write as _;

    std::fs::create_dir_all(directory).unwrap();
    let image = b"mock small_gemm_cuda cubin";
    std::fs::write(directory.join(CUBIN_NAME), image).unwrap();
    let digest = sha256(image).hex();

    let mut entries: Vec<(&str, u32, &str, u32, &[(&str, &str)], u32)> = vec![
        (
            TC_M8_N8_KERNEL,
            TC_M8_N8_TILE,
            "(cdiv(N, 8), 1, 1)",
            4u32,
            GEMM_ARGS,
            1152,
        ),
        (
            TC_M8_N16_KERNEL,
            TC_M8_N16_TILE,
            "(cdiv(N, 16), 1, 1)",
            3u32,
            GEMM_ARGS,
            2560,
        ),
    ];
    if include_v2a {
        entries.extend([
            (
                TC_M8_SILU_MUL_N8_KERNEL,
                TC_M8_N8_TILE,
                "(cdiv(N, 8), 1, 1)",
                4u32,
                SILU_MUL_GEMM_ARGS,
                1152,
            ),
            (
                TC_M8_SILU_MUL_N16_KERNEL,
                TC_M8_N16_TILE,
                "(cdiv(N, 16), 1, 1)",
                3u32,
                SILU_MUL_GEMM_ARGS,
                2560,
            ),
            (
                TC_M8_REPACK_B_KERNEL,
                TC_M8_N8_TILE,
                "(cdiv(N, 8), 1, 1)",
                1u32,
                REPACK_B_ARGS,
                0,
            ),
            (
                TC_M8_N8_PREPACKED_KERNEL,
                TC_M8_N8_TILE,
                "(cdiv(N, 8), 1, 1)",
                4u32,
                GEMM_ARGS,
                1152,
            ),
            (
                TC_M8_SILU_MUL_N8_PREPACKED_KERNEL,
                TC_M8_N8_TILE,
                "(cdiv(N, 8), 1, 1)",
                4u32,
                SILU_MUL_GEMM_ARGS,
                1152,
            ),
            (
                TC_M8_SILU_MUL_N16_PREPACKED_KERNEL,
                TC_M8_N16_TILE,
                "(cdiv(N, 16), 1, 1)",
                3u32,
                SILU_MUL_GEMM_ARGS,
                2560,
            ),
            (
                TC_M8_SMALL_N_SK_KERNEL,
                TC_M8_N8_TILE,
                "(cdiv(N, 8), B, 1)",
                4u32,
                SMALL_N_SK_GEMM_ARGS,
                1156,
            ),
            (
                SMALL_N_KERNEL,
                TC_M8_N8_TILE,
                "(cdiv(N, 8), cdiv(M, 16), 1)",
                1,
                GEMM_ARGS,
                4096,
            ),
        ]);
    }
    let mut json = String::from(
        "{\n  \"format\": \"sm80-cuda-kernels/v1\",\n  \"target\": {\"backend\": \"cuda\", \"architecture\": 80, \"warp_size\": 32},\n  \"kernels\": [\n",
    );
    for (idx, (name, n_tile, grid, stages, arg_list, smem)) in entries.iter().enumerate() {
        if idx > 0 {
            json.push_str(",\n");
        }
        let mut args_json = String::new();
        for (a_idx, (a_name, a_ty)) in arg_list.iter().enumerate() {
            if a_idx > 0 {
                args_json.push_str(", ");
            }
            let _ = write!(
                args_json,
                "{{\"name\": \"{a_name}\", \"type\": \"{a_ty}\"}}"
            );
        }
        let main_stream_small_n = *name == SMALL_N_KERNEL;
        let warps = if main_stream_small_n {
            SMALL_N_WARPS
        } else {
            TC_M8_K_WARPS
        };
        let consts = expected_constexprs(*n_tile, main_stream_small_n);
        let mut consts_json = String::new();
        for (c_idx, (c_name, c_val)) in consts.iter().enumerate() {
            if c_idx > 0 {
                consts_json.push_str(", ");
            }
            let _ = write!(consts_json, "\"{c_name}\": {c_val}");
        }
        let _ = write!(
            json,
            "    {{\"name\": \"{name}\", \"entry_symbol\": \"{name}\", \"arguments\": [{args_json}], \"hidden_arguments\": [], \"constexprs\": {{{consts_json}}}, \"num_warps\": {warps}, \"num_stages\": {stages}, \"shared_memory_bytes\": 0, \"grid\": \"{grid}\", \"cubin\": \"{CUBIN_NAME}\", \"sha256\": \"{digest}\", \"ptxas\": {{\"registers\": 48, \"smem_bytes\": {smem}, \"stack_frame_bytes\": 0, \"spill_stores_bytes\": 0, \"spill_loads_bytes\": 0}}}}"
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
            let path = std::env::temp_dir().join(format!(
                "sm80-small-gemm-cuda-{label}-{}-{id}",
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
    fn load_validates_manifest_sha256_abi_and_dispatches_n8_and_n16() {
        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();

        let missing = TempDir::new("missing");
        let err = SmallGemmCudaBackend::load(&ctx, &missing.0).err().unwrap();
        assert!(matches!(err, ExecutorError::Io { .. }), "{err}");

        let legacy = TempDir::new("legacy");
        write_legacy_mock_pack(&legacy.0);
        let legacy_backend = SmallGemmCudaBackend::load(&ctx, &legacy.0).unwrap();
        assert!(!legacy_backend.has_fused_shared_down());
        assert!(!legacy_backend.has_prepack_b());

        let valid = TempDir::new("valid");
        write_mock_pack(&valid.0);
        let backend = SmallGemmCudaBackend::load(&ctx, &valid.0).unwrap();
        assert!(backend.has_fused_shared_down());
        assert!(backend.has_prepack_b());

        // Selection rules: 1..=8, N >= 8 && N % 8 == 0, K >= 64 && K % 64 == 0;
        // Wave D13a restores wave-balanced N8 as default across all aligned shapes.
        assert_eq!(backend.select(1, 1800, 2560), Some(SmallGemmTile::N8));
        assert_eq!(backend.select(5, 1800, 2560), Some(SmallGemmTile::N8));
        assert_eq!(backend.select(7, 1800, 2560), Some(SmallGemmTile::N8));
        assert_eq!(backend.select(8, 1800, 2560), Some(SmallGemmTile::N8));
        assert_eq!(backend.select(1, 1600, 2560), Some(SmallGemmTile::N8));
        assert_eq!(backend.select(1, 1592, 2560), Some(SmallGemmTile::N8));
        assert_eq!(backend.select(1, 1280, 2560), Some(SmallGemmTile::N8));
        assert_eq!(backend.select(5, 1280, 2560), Some(SmallGemmTile::N8));
        assert_eq!(backend.select(8, 1280, 2560), Some(SmallGemmTile::N8));
        assert_eq!(backend.select(0, 1800, 2560), None);
        assert_eq!(backend.select(9, 1800, 2560), None);
        assert_eq!(backend.select(16, 1800, 2560), None);
        assert_eq!(backend.select(5, 1796, 2560), None);
        assert_eq!(backend.select(5, 1800, 32), None);

        let stream = ctx.stream().unwrap();
        let input = ctx.allocate::<u16>(8 * 2560).unwrap();
        let weight = ctx.allocate::<u16>(1800 * 2560).unwrap();
        let weight_pre = ctx.allocate::<u16>(1800 * 2560).unwrap();
        let output = ctx.allocate::<u16>(8 * 1808).unwrap();
        let fused_buf = ctx.allocate::<u16>(8 * 1800).unwrap();
        let down_w = ctx.allocate::<u16>(2560 * 640).unwrap();
        let down_out = ctx.allocate::<u16>(8 * 2560).unwrap();

        mock::clear_launches();
        backend
            .launch(
                &stream,
                SmallGemmTile::N8,
                &input,
                &weight,
                &output,
                7,
                1800,
                2560,
                1800,
            )
            .unwrap();
        backend
            .launch(
                &stream,
                SmallGemmTile::N16,
                &input,
                &weight,
                &output,
                7,
                1800,
                2560,
                1808,
            )
            .unwrap();
        backend
            .launch_repack_b(&stream, &weight, &weight_pre, 1800, 2560)
            .unwrap();
        backend
            .launch_prepacked(&stream, &input, &weight_pre, &output, 5, 1800, 2560, 1800)
            .unwrap();
        backend
            .launch_silu_mul(
                &stream,
                false,
                fused_buf.as_arg_at(512).unwrap(),
                fused_buf.len() - 512,
                &down_w,
                &down_out,
                8,
                2560,
                640,
                1800,
                2560,
            )
            .unwrap();
        backend
            .launch_silu_mul(
                &stream,
                true,
                fused_buf.as_arg_at(512).unwrap(),
                fused_buf.len() - 512,
                &down_w,
                &down_out,
                5,
                2560,
                640,
                1800,
                2560,
            )
            .unwrap();

        let launches = mock::launches();
        assert_eq!(launches.len(), 6);
        assert_eq!(launches[0].name, TC_M8_N8_KERNEL);
        assert_eq!(launches[0].grid, [225, 1, 1]);
        assert_eq!(launches[0].block, [128, 1, 1]);
        assert_eq!(launches[0].shared_memory_bytes, 0);
        assert_eq!(launches[0].arguments[3..], [7, 1800, 2560, 1800]);

        assert_eq!(launches[1].name, TC_M8_N16_KERNEL);
        assert_eq!(launches[1].grid, [113, 1, 1]);
        assert_eq!(launches[1].block, [128, 1, 1]);
        assert_eq!(launches[1].shared_memory_bytes, 0);
        assert_eq!(launches[1].arguments[3..], [7, 1800, 2560, 1808]);

        assert_eq!(launches[2].name, TC_M8_REPACK_B_KERNEL);
        assert_eq!(launches[2].grid, [225, 1, 1]);
        assert_eq!(launches[2].arguments[2..], [1800, 2560]);

        assert_eq!(launches[3].name, TC_M8_N8_PREPACKED_KERNEL);
        assert_eq!(launches[3].grid, [225, 1, 1]);
        assert_eq!(launches[3].arguments[3..], [5, 1800, 2560, 1800]);

        assert_eq!(launches[4].name, TC_M8_SILU_MUL_N8_KERNEL);
        assert_eq!(launches[4].grid, [320, 1, 1]);
        assert_eq!(launches[4].arguments[3..], [8, 2560, 640, 1800, 2560]);

        assert_eq!(launches[5].name, TC_M8_SILU_MUL_N8_PREPACKED_KERNEL);
        assert_eq!(launches[5].grid, [320, 1, 1]);
        assert_eq!(launches[5].arguments[3..], [5, 2560, 640, 1800, 2560]);

        // Aliasing repack rejected cleanly.
        let err = backend
            .launch_repack_b(&stream, &weight, &weight, 1800, 2560)
            .err()
            .unwrap();
        assert!(
            matches!(err, ExecutorError::Cuda(CudaError::InvalidLaunch(_))),
            "{err}"
        );

        // Undersized output buffer and invalid ldc rejected cleanly.
        let small_out = ctx.allocate::<u16>(4 * 1800).unwrap();
        let err = backend
            .launch(
                &stream,
                SmallGemmTile::N8,
                &input,
                &weight,
                &small_out,
                5,
                1800,
                2560,
                1800,
            )
            .err()
            .unwrap();
        assert!(
            matches!(err, ExecutorError::Cuda(CudaError::InvalidLength { .. })),
            "{err}"
        );
        let err = backend
            .launch(
                &stream,
                SmallGemmTile::N8,
                &input,
                &weight,
                &output,
                5,
                1800,
                2560,
                1799,
            )
            .err()
            .unwrap();
        assert!(
            matches!(err, ExecutorError::Cuda(CudaError::InvalidLaunch(_))),
            "{err}"
        );
    }

    #[test]
    fn load_rejects_tampered_sha_missing_entry_and_wrong_format() {
        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();

        // Tampered cubin hash.
        let bad_sha = TempDir::new("bad-sha");
        write_mock_pack(&bad_sha.0);
        std::fs::write(bad_sha.0.join(CUBIN_NAME), b"corrupted").unwrap();
        let err = SmallGemmCudaBackend::load(&ctx, &bad_sha.0).err().unwrap();
        assert!(matches!(err, ExecutorError::KernelHashMismatch(_)), "{err}");

        // Wrong format (triton instead of native cuda).
        let bad_fmt = TempDir::new("bad-fmt");
        write_mock_pack(&bad_fmt.0);
        let text = std::fs::read_to_string(bad_fmt.0.join("manifest.json")).unwrap();
        std::fs::write(
            bad_fmt.0.join("manifest.json"),
            text.replace("sm80-cuda-kernels/v1", "sm80-triton-kernels/v1"),
        )
        .unwrap();
        let err = SmallGemmCudaBackend::load(&ctx, &bad_fmt.0).err().unwrap();
        assert!(matches!(err, ExecutorError::Manifest(_)), "{err}");

        // Wrong grid expression.
        let bad_grid = TempDir::new("bad-grid");
        write_mock_pack(&bad_grid.0);
        let text = std::fs::read_to_string(bad_grid.0.join("manifest.json")).unwrap();
        std::fs::write(
            bad_grid.0.join("manifest.json"),
            text.replace("(cdiv(N, 8), 1, 1)", "(cdiv(N, 4), 1, 1)"),
        )
        .unwrap();
        let err = SmallGemmCudaBackend::load(&ctx, &bad_grid.0).err().unwrap();
        assert!(matches!(err, ExecutorError::Manifest(_)), "{err}");
    }

    #[test]
    fn wave_v5b_small_n_sk_and_n16_prepacked_dispatch_and_validate() {
        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();
        let stream = ctx.stream().unwrap();

        let dir = TempDir::new("wave-v5b");
        write_mock_pack(&dir.0);
        let backend = SmallGemmCudaBackend::load(&ctx, &dir.0).unwrap();
        assert!(backend.has_fused_shared_down_n16());
        assert!(backend.has_fused_shared_down_n16_prepacked());
        assert!(backend.has_small_n_sk());

        // Split-K selection across small-N shapes.
        assert_eq!(backend.select_small_n_split_k(1, 96, 2560), Some(8));
        assert_eq!(backend.select_small_n_split_k(8, 256, 2560), Some(4));
        assert_eq!(backend.select_small_n_split_k(5, 512, 2560), Some(2));
        assert_eq!(backend.select_small_n_split_k(1, 8, 64), Some(1));
        assert_eq!(backend.select_small_n_split_k(0, 96, 2560), None);
        assert_eq!(backend.select_small_n_split_k(9, 96, 2560), None);
        assert_eq!(backend.select_small_n_split_k(5, 520, 2560), None);
        assert_eq!(backend.select_small_n_split_k(5, 96, 32), None);

        let a = ctx.allocate::<u16>(8 * 2560).unwrap();
        let b_ba = ctx.allocate::<u16>(96 * 2560).unwrap();
        let c_ba = ctx.allocate::<u16>(8 * 96).unwrap();
        let partials = ctx.allocate::<f32>(TC_M8_SMALL_N_PARTIALS_FLOATS).unwrap();
        let locks = ctx.allocate::<u32>(TC_M8_SMALL_N_MAX_N_TILES).unwrap();
        let fused_buf = ctx.allocate::<u16>(8 * 1800).unwrap();
        let down_w = ctx.allocate::<u16>(2560 * 640).unwrap();
        let down_out = ctx.allocate::<u16>(8 * 2560).unwrap();

        mock::clear_launches();
        backend
            .launch_small_n_sk(
                &stream, &a, &b_ba, &c_ba, &partials, &locks, 5, 96, 2560, 96, 8,
            )
            .unwrap();
        backend
            .launch_silu_mul_tiled(
                &stream,
                SmallGemmTile::N16,
                false,
                fused_buf.as_arg_at(512).unwrap(),
                fused_buf.len() - 512,
                &down_w,
                &down_out,
                8,
                2560,
                640,
                1800,
                2560,
            )
            .unwrap();
        backend
            .launch_silu_mul_tiled(
                &stream,
                SmallGemmTile::N16,
                true,
                fused_buf.as_arg_at(512).unwrap(),
                fused_buf.len() - 512,
                &down_w,
                &down_out,
                5,
                2560,
                640,
                1800,
                2560,
            )
            .unwrap();

        let launches = mock::launches();
        assert_eq!(launches.len(), 3);
        assert_eq!(launches[0].name, TC_M8_SMALL_N_SK_KERNEL);
        assert_eq!(launches[0].grid, [12, 8, 1]);
        assert_eq!(launches[0].block, [128, 1, 1]);
        assert_eq!(launches[0].arguments[5..], [5, 96, 2560, 96, 8]);
        assert_eq!(launches[1].name, TC_M8_SILU_MUL_N16_KERNEL);
        assert_eq!(launches[1].grid, [160, 1, 1]);
        assert_eq!(launches[2].name, TC_M8_SILU_MUL_N16_PREPACKED_KERNEL);
        assert_eq!(launches[2].grid, [160, 1, 1]);
    }
}
