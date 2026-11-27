//! Opt-in SM80 skinny-M BF16 GEMM backend for Qwen 3.8 Flash Next (Wave Q2a).
//!
//! Reuses the verified zero-shared-memory, zero-split-K-reduce kernels already
//! built in `inkling_ops_cuda` (`tools/build_kernels.py --set inkling_ops_cuda`):
//! - `bf16_gemm_skinny_bf16_cuda` (`M <= 8`, 4 warps/CTA, 4 N-cols/CTA):
//!   saturates narrow-N shapes like `hc_down` (`N=336`), `in_proj_ba` (`N=96`),
//!   and `router` (`N=512`).
//! - `bf16_gemm_tc_reg_bf16_cuda` (`M <= 16`, 1 warp/CTA, 8 N-cols/CTA,
//!   register-only `mma.sync.aligned.m16n8k16` Tensor Core): saturates wide-N
//!   shapes like `gdn_out` (`N=2560`), `qsa_qkv_idx` (`N=13952`), `qsa_o`
//!   (`N=2560`), `hc_up` (`N=10240`), `shared` (`N=1280/2560`), and `lm_head`
//!   (`N=248320`) with zero shared memory and zero `splitKreduce`.
//!
//! Only the required cubin(s) (`bf16_gemm_skinny.cubin` and/or
//! `bf16_gemm_tc_reg.cubin`) are loaded into the GPU context (`0 B` extra VRAM
//! workspace, bit-compatible BF16->FP32->BF16 accumulation).

use std::collections::HashMap;
use std::path::Path;

use crate::cuda::{Context, DeviceBuffer, Function, LaunchConfig, Stream};

use super::ExecutorError;
use super::grid::Grid;
use super::manifest::{KernelManifest, KernelSpec, verify_cubins};

pub(crate) const SKINNY_SCALAR_KERNEL: &str = "bf16_gemm_skinny_bf16_cuda";
pub(crate) const SKINNY_TC_REG_KERNEL: &str = "bf16_gemm_tc_reg_bf16_cuda";
const SKINNY_SCALAR_CUBIN: &str = "bf16_gemm_skinny.cubin";
const SKINNY_TC_REG_CUBIN: &str = "bf16_gemm_tc_reg.cubin";

const SKINNY_ARGS: &[(&str, &str)] = &[
    ("x_ptr", "*bf16"),
    ("w_ptr", "*bf16"),
    ("out_ptr", "*bf16"),
    ("M", "i32"),
    ("N", "i32"),
    ("K", "i32"),
];

/// Opt-in skinny-M BF16 GEMM routing policy (`--qwen-skinny-bf16`).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum SkinnyBf16Mode {
    /// Disabled (default): keep existing cuBLASLt / Triton routing unchanged.
    #[default]
    Off,
    /// Use `bf16_gemm_skinny_bf16_cuda` (scalar FP32 FMA) for eligible `M <= 8`.
    Scalar,
    /// Use `bf16_gemm_tc_reg_bf16_cuda` (register-only Tensor Core) for eligible `M <= 16`.
    TcReg,
    /// A100-calibrated hybrid: `tc_reg` for short-K wide-N (`K <= 640`, `N >= 1280`,
    /// `M <= 16`), scalar for `M <= 5` (and `M <= 8` on medium-K `shared_gate_up`),
    /// `tc_reg` for medium-K `M = 6..16` (`K <= 2560`, `N >= 1280`), and cuBLASLt
    /// for `N > 32768` (`lm_head`), `K > 2560` at `M >= 6`, or `M > 16`.
    Auto,
}

impl SkinnyBf16Mode {
    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "off" => Ok(Self::Off),
            "scalar" => Ok(Self::Scalar),
            "tc-reg" => Ok(Self::TcReg),
            "auto" => Ok(Self::Auto),
            _ => Err("--qwen-skinny-bf16 must be off, scalar, tc-reg or auto".to_owned()),
        }
    }

    pub const fn is_enabled(self) -> bool {
        !matches!(self, Self::Off)
    }

    pub const fn needs_scalar(self) -> bool {
        matches!(self, Self::Scalar | Self::Auto)
    }

    pub const fn needs_tc_reg(self) -> bool {
        matches!(self, Self::TcReg | Self::Auto)
    }
}

/// Selected skinny BF16 kernel for one `(M, N, K)` GEMM call.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum SkinnyKernelChoice {
    Scalar,
    TcReg,
}

impl SkinnyKernelChoice {
    pub const fn kernel_name(self) -> &'static str {
        match self {
            Self::Scalar => SKINNY_SCALAR_KERNEL,
            Self::TcReg => SKINNY_TC_REG_KERNEL,
        }
    }
}

pub(crate) struct SkinnyGemmBackend<'ctx> {
    mode: SkinnyBf16Mode,
    scalar: Option<Function<'ctx>>,
    tc_reg: Option<Function<'ctx>>,
}

impl<'ctx> SkinnyGemmBackend<'ctx> {
    pub fn load(
        ctx: &'ctx Context,
        directory: &Path,
        mode: SkinnyBf16Mode,
    ) -> Result<Self, ExecutorError> {
        if !mode.is_enabled() {
            return Err(ExecutorError::Manifest(
                "SkinnyGemmBackend::load called with mode=Off".to_owned(),
            ));
        }
        let manifest = KernelManifest::read_native(directory, "inkling_ops_cuda")?;
        let mut by_name: HashMap<String, KernelSpec> = HashMap::new();
        for spec in manifest.kernels {
            if spec.name == SKINNY_SCALAR_KERNEL || spec.name == SKINNY_TC_REG_KERNEL {
                if by_name.insert(spec.name.clone(), spec).is_some() {
                    return Err(ExecutorError::Manifest(
                        "inkling_ops_cuda manifest has duplicate skinny BF16 GEMM entry".to_owned(),
                    ));
                }
            }
        }

        let mut required = Vec::new();
        if mode.needs_scalar() {
            let spec = by_name.get(SKINNY_SCALAR_KERNEL).ok_or_else(|| {
                ExecutorError::Manifest(format!(
                    "inkling_ops_cuda kernel set is missing {SKINNY_SCALAR_KERNEL}; rebuild inkling_ops_cuda"
                ))
            })?;
            validate_spec(spec, SKINNY_SCALAR_CUBIN, 4, "(cdiv(N, 4), 1, 1)")?;
            required.push(spec);
        }
        if mode.needs_tc_reg() {
            let spec = by_name.get(SKINNY_TC_REG_KERNEL).ok_or_else(|| {
                ExecutorError::Manifest(format!(
                    "inkling_ops_cuda kernel set is missing {SKINNY_TC_REG_KERNEL}; rebuild inkling_ops_cuda"
                ))
            })?;
            validate_spec(spec, SKINNY_TC_REG_CUBIN, 1, "(cdiv(N, 8), 1, 1)")?;
            required.push(spec);
        }

        let images = verify_cubins(directory, required.iter().copied())?;
        let mut modules = HashMap::new();
        for spec in &required {
            if !modules.contains_key(&spec.cubin) {
                modules.insert(spec.cubin.clone(), ctx.load_module(&images[&spec.cubin].0)?);
            }
        }

        let scalar = if mode.needs_scalar() {
            let spec = &by_name[SKINNY_SCALAR_KERNEL];
            Some(modules[&spec.cubin].get_function(&spec.entry_symbol)?)
        } else {
            None
        };
        let tc_reg = if mode.needs_tc_reg() {
            let spec = &by_name[SKINNY_TC_REG_KERNEL];
            Some(modules[&spec.cubin].get_function(&spec.entry_symbol)?)
        } else {
            None
        };

        Ok(Self {
            mode,
            scalar,
            tc_reg,
        })
    }

    #[cfg(test)]
    pub const fn mode(&self) -> SkinnyBf16Mode {
        self.mode
    }

    /// Returns the skinny kernel to launch for `(m, n, k)`, or `None` if the
    /// shape should stay on cuBLASLt.
    ///
    /// `Auto` thresholds are calibrated against the live SM80 A100 eager sweep
    /// (`.local/hillclimb-qwen38/results/a100-sweep`), where skinny kernels beat
    /// eager PyTorch `matmul`. On VM131 CMP 170HX (74 SMs, 175 W) inside CUDA
    /// Graphs, cuBLASLt Tensor Cores beat both `scalar` and `tc-reg` (`8.53 ms`
    /// vs `9.67 ms` `auto`, `10.07 ms` `scalar`, `15.02 ms` `tc-reg`), so
    /// `--qwen-skinny-bf16` stays `off` by default and is NOT recommended for
    /// graphed CMP 170HX serving.
    /// - `N > 32768` (`lm_head` 248320): stay on cuBLASLt (already ~100% HBM BW).
    /// - `K <= 640`, `N >= 1280` (`hc_up`, `shared_down`): `tc_reg` wins 1.30x-1.48x for M=1..16.
    /// - `M <= 5` (all body projections including `hc_down`, `gdn_out`, `qsa_o`, `qsa_qkv_idx`,
    ///   `shared_gate_up`): scalar 4-warp split-K wins 1.10x-1.97x.
    /// - `M = 6..8` with `K <= 2560`, `N <= 2560` (`shared_gate_up`): scalar wins 1.43x.
    /// - `M = 6..16` with `K <= 2560`, `N >= 1280` (`shared_gate_up`, `qsa_qkv_idx`): `tc_reg`
    ///   wins 1.00x-1.18x.
    /// - `K > 2560` at `M >= 6` (`hc_down`, `gdn_out`, `qsa_o`): stay on cuBLASLt (`tc_reg` has
    ///   no split-K and regresses ~2x on K=6144/10240).
    pub fn select(&self, m: u32, n: u32, k: u32) -> Option<SkinnyKernelChoice> {
        if m == 0 || n < 64 || k < 64 {
            // Skip N=1 shared_expert_gate or tiny shapes where cuBLAS/launch
            // overhead dominates or alignment doesn't benefit.
            return None;
        }
        match self.mode {
            SkinnyBf16Mode::Off => None,
            SkinnyBf16Mode::Scalar => {
                (m <= 8 && k.is_multiple_of(8)).then_some(SkinnyKernelChoice::Scalar)
            }
            SkinnyBf16Mode::TcReg => {
                (m <= 16 && k.is_multiple_of(16)).then_some(SkinnyKernelChoice::TcReg)
            }
            SkinnyBf16Mode::Auto => {
                if n > 32_768 {
                    None
                } else if m <= 16 && k <= 640 && n >= 1280 && k.is_multiple_of(16) {
                    Some(SkinnyKernelChoice::TcReg)
                } else if m <= 5 && k.is_multiple_of(8) {
                    Some(SkinnyKernelChoice::Scalar)
                } else if m <= 8 && k <= 2560 && n <= 2560 && k.is_multiple_of(8) {
                    Some(SkinnyKernelChoice::Scalar)
                } else if m <= 16 && k <= 2560 && n >= 1280 && k.is_multiple_of(16) {
                    Some(SkinnyKernelChoice::TcReg)
                } else {
                    None
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch(
        &self,
        stream: &Stream<'ctx>,
        choice: SkinnyKernelChoice,
        input: &DeviceBuffer<'ctx, u16>,
        input_offset: usize,
        weight: &DeviceBuffer<'ctx, u16>,
        output: &DeviceBuffer<'ctx, u16>,
        m: u32,
        n: u32,
        k: u32,
    ) -> Result<(), ExecutorError> {
        let (function, config) = match choice {
            SkinnyKernelChoice::Scalar => (
                self.scalar
                    .as_ref()
                    .expect("scalar skinny BF16 function loaded"),
                LaunchConfig::one_dimensional(n.div_ceil(4), 128),
            ),
            SkinnyKernelChoice::TcReg => (
                self.tc_reg
                    .as_ref()
                    .expect("tc-reg skinny BF16 function loaded"),
                LaunchConfig::one_dimensional(n.div_ceil(8), 32),
            ),
        };
        let args = [
            input.as_arg_at(input_offset)?,
            weight.as_arg(),
            output.as_arg(),
            (m as i32).into(),
            (n as i32).into(),
            (k as i32).into(),
        ];
        Ok(stream.launch(function, config, &args)?)
    }
}

fn validate_spec(
    spec: &KernelSpec,
    expected_cubin: &str,
    expected_warps: u32,
    expected_grid: &str,
) -> Result<(), ExecutorError> {
    if spec.entry_symbol != spec.name {
        return Err(ExecutorError::Manifest(format!(
            "{}: entry_symbol must match kernel name",
            spec.name
        )));
    }
    if spec.cubin != expected_cubin {
        return Err(ExecutorError::Manifest(format!(
            "{}: expected cubin {expected_cubin}, got {}",
            spec.name, spec.cubin
        )));
    }
    if !spec.variants.is_empty() {
        return Err(ExecutorError::Manifest(format!(
            "{} does not support variants",
            spec.name
        )));
    }
    if spec.num_warps != expected_warps || spec.shared_memory_bytes != 0 {
        return Err(ExecutorError::Manifest(format!(
            "{}: expected num_warps={expected_warps} and 0 dynamic shared memory, got warps={} smem={}",
            spec.name, spec.num_warps, spec.shared_memory_bytes
        )));
    }
    if !spec.constexprs.is_empty() {
        return Err(ExecutorError::Manifest(format!(
            "{}: unexpected constexprs {:?}",
            spec.name, spec.constexprs
        )));
    }
    let expected_grid = Grid::parse(expected_grid)?;
    if spec.grid != expected_grid {
        return Err(ExecutorError::Manifest(format!(
            "{}: expected grid {:?}",
            spec.name, expected_grid
        )));
    }
    let matches_args = spec.arguments.len() == SKINNY_ARGS.len()
        && spec
            .arguments
            .iter()
            .zip(SKINNY_ARGS)
            .all(|(got, (name, kind))| got.name == *name && got.argument_type == *kind);
    if !matches_args {
        return Err(ExecutorError::Manifest(format!(
            "{}: unexpected argument list",
            spec.name
        )));
    }
    Ok(())
}

#[cfg(test)]
pub(crate) fn write_mock_pack(dir: &Path) {
    tests::write_test_pack(dir, true, true);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda::ffi::mock;
    use crate::execution_package::sha256;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_DIR_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        let id = TEST_DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "sm80-skinny-gemm-{tag}-{}-{id}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    pub(super) fn write_test_pack(dir: &Path, include_scalar: bool, include_tc_reg: bool) {
        let mut kernels = Vec::new();
        if include_scalar {
            let bytes = b"fake-scalar-cubin";
            std::fs::write(dir.join(SKINNY_SCALAR_CUBIN), bytes).unwrap();
            let digest = sha256(bytes).hex();
            kernels.push(format!(
                r#"{{
                  "name": "{SKINNY_SCALAR_KERNEL}",
                  "entry_symbol": "{SKINNY_SCALAR_KERNEL}",
                  "arguments": [
                    {{"name": "x_ptr", "type": "*bf16"}},
                    {{"name": "w_ptr", "type": "*bf16"}},
                    {{"name": "out_ptr", "type": "*bf16"}},
                    {{"name": "M", "type": "i32"}},
                    {{"name": "N", "type": "i32"}},
                    {{"name": "K", "type": "i32"}}
                  ],
                  "hidden_arguments": [],
                  "constexprs": {{}},
                  "num_warps": 4,
                  "num_stages": 1,
                  "shared_memory_bytes": 0,
                  "grid": "(cdiv(N, 4), 1, 1)",
                  "cubin": "{SKINNY_SCALAR_CUBIN}",
                  "sha256": "{digest}"
                }}"#
            ));
        }
        if include_tc_reg {
            let bytes = b"fake-tc-reg-cubin";
            std::fs::write(dir.join(SKINNY_TC_REG_CUBIN), bytes).unwrap();
            let digest = sha256(bytes).hex();
            kernels.push(format!(
                r#"{{
                  "name": "{SKINNY_TC_REG_KERNEL}",
                  "entry_symbol": "{SKINNY_TC_REG_KERNEL}",
                  "arguments": [
                    {{"name": "x_ptr", "type": "*bf16"}},
                    {{"name": "w_ptr", "type": "*bf16"}},
                    {{"name": "out_ptr", "type": "*bf16"}},
                    {{"name": "M", "type": "i32"}},
                    {{"name": "N", "type": "i32"}},
                    {{"name": "K", "type": "i32"}}
                  ],
                  "hidden_arguments": [],
                  "constexprs": {{}},
                  "num_warps": 1,
                  "num_stages": 1,
                  "shared_memory_bytes": 0,
                  "grid": "(cdiv(N, 8), 1, 1)",
                  "cubin": "{SKINNY_TC_REG_CUBIN}",
                  "sha256": "{digest}"
                }}"#
            ));
        }
        let manifest = format!(
            r#"{{
              "format": "sm80-cuda-kernels/v1",
              "target": {{"backend": "cuda", "architecture": 80, "warp_size": 32}},
              "kernels": [{}]
            }}"#,
            kernels.join(",")
        );
        std::fs::write(dir.join("manifest.json"), manifest).unwrap();
    }

    #[test]
    fn mode_parse_and_shape_selection_match_qwen_geometry() {
        assert_eq!(SkinnyBf16Mode::parse("off").unwrap(), SkinnyBf16Mode::Off);
        assert_eq!(
            SkinnyBf16Mode::parse("scalar").unwrap(),
            SkinnyBf16Mode::Scalar
        );
        assert_eq!(
            SkinnyBf16Mode::parse("tc-reg").unwrap(),
            SkinnyBf16Mode::TcReg
        );
        assert_eq!(SkinnyBf16Mode::parse("auto").unwrap(), SkinnyBf16Mode::Auto);
        assert!(SkinnyBf16Mode::parse("invalid").is_err());

        let dir = temp_dir("auto");
        write_test_pack(&dir, true, true);
        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();
        let backend = SkinnyGemmBackend::load(&ctx, &dir, SkinnyBf16Mode::Auto).unwrap();
        assert_eq!(backend.mode(), SkinnyBf16Mode::Auto);

        // Narrow N / large K (hc_down 336x10240, in_proj_ba 96x2560, gdn_out 2560x6144):
        // Scalar at M<=5, cuBLASLt above M=5 (tc_reg has no split-K and regresses on large K).
        assert_eq!(
            backend.select(5, 336, 10240),
            Some(SkinnyKernelChoice::Scalar)
        );
        assert_eq!(
            backend.select(5, 96, 2560),
            Some(SkinnyKernelChoice::Scalar)
        );
        assert_eq!(
            backend.select(5, 2560, 6144),
            Some(SkinnyKernelChoice::Scalar)
        );
        assert_eq!(backend.select(8, 336, 10240), None);
        assert_eq!(backend.select(8, 2560, 6144), None);
        assert_eq!(backend.select(12, 336, 10240), None);

        // Short K, wide N (hc_up 10240x320, shared_down 2560x640) -> TcReg for all M<=16.
        assert_eq!(
            backend.select(5, 10240, 320),
            Some(SkinnyKernelChoice::TcReg)
        );
        assert_eq!(
            backend.select(16, 2560, 640),
            Some(SkinnyKernelChoice::TcReg)
        );

        // Medium K (shared_gate_up 1280x2560, qsa_qkv 13952x2560): Scalar at M<=5/8, TcReg up to 16.
        assert_eq!(
            backend.select(5, 13952, 2560),
            Some(SkinnyKernelChoice::Scalar)
        );
        assert_eq!(
            backend.select(16, 13952, 2560),
            Some(SkinnyKernelChoice::TcReg)
        );
        assert_eq!(
            backend.select(8, 1280, 2560),
            Some(SkinnyKernelChoice::Scalar)
        );
        assert_eq!(
            backend.select(16, 1280, 2560),
            Some(SkinnyKernelChoice::TcReg)
        );

        // lm_head (N=248320 > 32768), M > 16, or N == 1 stay on cuBLASLt.
        assert_eq!(backend.select(5, 248320, 2560), None);
        assert_eq!(backend.select(20, 2560, 6144), None);
        assert_eq!(backend.select(5, 1, 2560), None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn rejects_missing_required_kernel() {
        let dir = temp_dir("missing");
        write_test_pack(&dir, true, false);
        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();
        assert!(SkinnyGemmBackend::load(&ctx, &dir, SkinnyBf16Mode::Scalar).is_ok());
        assert!(SkinnyGemmBackend::load(&ctx, &dir, SkinnyBf16Mode::TcReg).is_err());
        assert!(SkinnyGemmBackend::load(&ctx, &dir, SkinnyBf16Mode::Auto).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
