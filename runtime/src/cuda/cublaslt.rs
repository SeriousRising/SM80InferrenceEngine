use std::collections::HashSet;
use std::ffi::{CStr, c_char, c_int, c_void};
use std::path::Path;
use std::ptr;
use std::rc::Rc;

use super::ffi::{DevicePointer, DynamicLibrary, StreamHandle};
use super::{CudaError, Result};

pub(crate) type Handle = *mut c_void;
type Status = c_int;
type MatmulDesc = *mut c_void;
type MatrixLayout = *mut c_void;
type Preference = *mut c_void;

// Values from cublas_api.h, cublasLt.h and library_types.h (CUDA 12.8 and 13.x agree).
pub(crate) const COMPUTE_32F: c_int = 68;
pub(crate) const COMPUTE_32I: c_int = 72;
pub(crate) const R_32F: c_int = 0;
pub(crate) const R_8I: c_int = 3;
pub(crate) const R_32I: c_int = 10;
pub(crate) const R_16BF: c_int = 14;
pub(crate) const OP_N: i32 = 0;
pub(crate) const OP_T: i32 = 1;
pub(crate) const DESC_TRANSA: c_int = 3;
pub(crate) const DESC_TRANSB: c_int = 4;
pub(crate) const LAYOUT_BATCH_COUNT: c_int = 5;
pub(crate) const LAYOUT_STRIDED_BATCH_OFFSET: c_int = 6;
pub(crate) const PREF_MAX_WORKSPACE_BYTES: c_int = 1;
pub(crate) const PREF_REDUCTION_SCHEME_MASK: c_int = 3;
pub(crate) const PREF_MIN_ALIGNMENT_A_BYTES: c_int = 5;
pub(crate) const PREF_MIN_ALIGNMENT_B_BYTES: c_int = 6;
pub(crate) const PREF_MIN_ALIGNMENT_C_BYTES: c_int = 7;
pub(crate) const PREF_MIN_ALIGNMENT_D_BYTES: c_int = 8;
pub(crate) const STRIDED_BATCH_ALIGNMENT_BYTES: u32 = 16;
pub(crate) const INT8_MIN_ALIGNMENT_BYTES: u32 = 4;
pub(crate) const INT8_PREF_ALIGNMENT_BYTES: u32 = 16;
pub(crate) const ALGO_CONFIG_SPLITK_NUM: c_int = 2;
pub(crate) const ALGO_CONFIG_REDUCTION_SCHEME: c_int = 3;
#[allow(dead_code)]
pub(crate) const REDUCTION_SCHEME_INPLACE: u32 = 1;
pub(crate) const REDUCTION_SCHEME_COMPUTE_TYPE: u32 = 2;
const STATUS_NOT_SUPPORTED: Status = 15;

/// Default names searched through the dynamic loader (LD_LIBRARY_PATH, ld.so.cache).
pub(crate) const DEFAULT_LIBRARIES: [&str; 3] =
    ["libcublasLt.so.13", "libcublasLt.so.12", "libcublasLt.so"];

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(crate) struct Algorithm {
    pub(crate) data: [u64; 8],
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct Candidate {
    pub(crate) algorithm: Algorithm,
    pub(crate) workspace_bytes: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct HeuristicResult {
    algorithm: Algorithm,
    workspace_bytes: usize,
    state: Status,
    waves_count: f32,
    reserved: [c_int; 4],
}

impl Default for HeuristicResult {
    fn default() -> Self {
        Self {
            algorithm: Algorithm::default(),
            workspace_bytes: 0,
            state: 0,
            waves_count: 0.0,
            reserved: [0; 4],
        }
    }
}

// cublasLtMatmulHeuristicResult_t is 96 bytes; a mismatch would corrupt the heuristic's output.
const _: () = assert!(size_of::<HeuristicResult>() == 96);

type Create = unsafe extern "C" fn(*mut Handle) -> Status;
type Destroy = unsafe extern "C" fn(Handle) -> Status;
type StatusText = unsafe extern "C" fn(Status) -> *const c_char;
type GetVersion = unsafe extern "C" fn() -> usize;
type DescCreate = unsafe extern "C" fn(*mut MatmulDesc, c_int, c_int) -> Status;
type DescDestroy = unsafe extern "C" fn(MatmulDesc) -> Status;
type SetAttribute = unsafe extern "C" fn(*mut c_void, c_int, *const c_void, usize) -> Status;
type LayoutCreate = unsafe extern "C" fn(*mut MatrixLayout, c_int, u64, u64, i64) -> Status;
type LayoutDestroy = unsafe extern "C" fn(MatrixLayout) -> Status;
type PreferenceCreate = unsafe extern "C" fn(*mut Preference) -> Status;
type PreferenceDestroy = unsafe extern "C" fn(Preference) -> Status;
type Heuristic = unsafe extern "C" fn(
    Handle,
    MatmulDesc,
    MatrixLayout,
    MatrixLayout,
    MatrixLayout,
    MatrixLayout,
    Preference,
    c_int,
    *mut HeuristicResult,
    *mut c_int,
) -> Status;
type AlgoConfigSetAttribute =
    unsafe extern "C" fn(*mut Algorithm, c_int, *const c_void, usize) -> Status;
type AlgoCheck = unsafe extern "C" fn(
    Handle,
    MatmulDesc,
    MatrixLayout,
    MatrixLayout,
    MatrixLayout,
    MatrixLayout,
    *const Algorithm,
    *mut HeuristicResult,
) -> Status;
type Matmul = unsafe extern "C" fn(
    Handle,
    MatmulDesc,
    *const c_void,
    *const c_void,
    MatrixLayout,
    *const c_void,
    MatrixLayout,
    *const c_void,
    *const c_void,
    MatrixLayout,
    *mut c_void,
    MatrixLayout,
    *const Algorithm,
    *mut c_void,
    usize,
    StreamHandle,
) -> Status;

#[derive(Clone, Copy)]
pub(crate) struct CublasLtApi {
    create: Create,
    destroy: Destroy,
    status_name: StatusText,
    status_string: StatusText,
    get_version: Option<GetVersion>,
    desc_create: DescCreate,
    desc_destroy: DescDestroy,
    desc_set_attribute: SetAttribute,
    layout_create: LayoutCreate,
    layout_destroy: LayoutDestroy,
    layout_set_attribute: Option<SetAttribute>,
    preference_create: PreferenceCreate,
    preference_destroy: PreferenceDestroy,
    preference_set_attribute: SetAttribute,
    heuristic: Heuristic,
    matmul: Matmul,
    algo_config_set_attribute: Option<AlgoConfigSetAttribute>,
    algo_check: Option<AlgoCheck>,
}

pub(crate) struct CublasLt {
    api: CublasLtApi,
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) struct BatchedShape {
    pub(crate) m: u32,
    pub(crate) n: u32,
    pub(crate) k: u32,
    pub(crate) output_ld: u32,
    pub(crate) batch_count: u32,
    pub(crate) stride_w: i64,
    pub(crate) stride_x: i64,
    pub(crate) stride_y: i64,
}

impl BatchedShape {
    pub(crate) fn validate(self, out_elem_bytes: usize) -> Result<i32> {
        if self.m == 0 || self.n == 0 || self.k == 0 || self.batch_count == 0 {
            return Err(CudaError::InvalidLaunch(
                "batched GEMM dimensions and batch count must be nonzero",
            ));
        }
        let count = i32::try_from(self.batch_count)
            .map_err(|_| CudaError::InvalidLaunch("batched GEMM batch count exceeds int32"))?;
        if self.stride_w < 0 || self.stride_x < 0 || self.stride_y < 0 {
            return Err(CudaError::InvalidLaunch(
                "batched GEMM strides must be non-negative",
            ));
        }
        if self.output_ld < self.n {
            return Err(CudaError::InvalidLaunch(
                "GEMM output row stride is smaller than N",
            ));
        }
        let output_span = u64::from(self.m - 1) * u64::from(self.output_ld) + u64::from(self.n);
        if count > 1 && (self.stride_y as u64) < output_span {
            return Err(CudaError::InvalidLaunch(
                "batched GEMM output batches overlap",
            ));
        }
        let alignment = STRIDED_BATCH_ALIGNMENT_BYTES as usize;
        if count > 1
            && [
                (self.stride_w, size_of::<u16>()),
                (self.stride_x, size_of::<u16>()),
                (self.stride_y, out_elem_bytes),
            ]
            .into_iter()
            .any(|(stride, elem_bytes)| stride % (alignment / elem_bytes) as i64 != 0)
        {
            return Err(CudaError::InvalidLaunch(
                "strided-batched GEMM byte strides must be 16-byte aligned",
            ));
        }
        Ok(count)
    }
}

/// Descriptors and the selected algorithm for one row-major `Y[M,N] = X[M,K] W[N,K]^T` shape.
pub(crate) struct Plan {
    desc: MatmulDesc,
    weight: MatrixLayout,
    input: MatrixLayout,
    output: MatrixLayout,
    algorithm: Algorithm,
    pub workspace_bytes: usize,
}

impl Plan {
    const EMPTY: Self = Self {
        desc: ptr::null_mut(),
        weight: ptr::null_mut(),
        input: ptr::null_mut(),
        output: ptr::null_mut(),
        algorithm: Algorithm { data: [0; 8] },
        workspace_bytes: 0,
    };

    pub(crate) fn algorithm(&self) -> Algorithm {
        self.algorithm
    }

    pub(crate) fn set_candidate(&mut self, candidate: Candidate) {
        self.algorithm = candidate.algorithm;
        self.workspace_bytes = candidate.workspace_bytes;
    }
}

/// Descriptors and the selected algorithm for one row-major SM80 INT8 Tensor Core
/// `acc_i32[M,N] = Xq_i8[M,K] * Wq_i8[N,K]^T` shape (`COMPUTE_32I`, scale `R_32I`,
/// `COL` order, `A = Wq` `K x N` `op = T`, `B = Xq` `K x M` `op = N`, `C = D = acc` `N x M`).
/// Strictly typed separately from BF16/FP32 [`Plan`] so `i32` alpha/beta cannot mix with `f32`.
pub(crate) struct Int8GemmPlan {
    desc: MatmulDesc,
    weight: MatrixLayout,
    input: MatrixLayout,
    output: MatrixLayout,
    algorithm: Algorithm,
    pub workspace_bytes: usize,
}

impl Int8GemmPlan {
    const EMPTY: Self = Self {
        desc: ptr::null_mut(),
        weight: ptr::null_mut(),
        input: ptr::null_mut(),
        output: ptr::null_mut(),
        algorithm: Algorithm { data: [0; 8] },
        workspace_bytes: 0,
    };
}

impl CublasLt {
    /// Opens `library` if given, otherwise the first of DEFAULT_LIBRARIES the loader finds.
    pub(crate) fn load(library: Option<&Path>) -> Result<Rc<Self>> {
        let library = match library {
            Some(path) => {
                DynamicLibrary::open(path.to_str().ok_or_else(|| CudaError::LibraryLoad {
                    library: path.display().to_string(),
                    message: "path is not UTF-8".to_owned(),
                })?)?
            }
            None => {
                let mut failures = Vec::new();
                let mut found = None;
                for name in DEFAULT_LIBRARIES {
                    match DynamicLibrary::open(name) {
                        Ok(library) => {
                            found = Some(library);
                            break;
                        }
                        Err(error) => failures.push(error.to_string()),
                    }
                }
                found.ok_or_else(|| CudaError::LibraryLoad {
                    library: DEFAULT_LIBRARIES.join(", "),
                    message: failures.join("; "),
                })?
            }
        };
        let api = CublasLtApi {
            create: library.symbol("cublasLtCreate", "cublasLtCreate")?,
            destroy: library.symbol("cublasLtDestroy", "cublasLtDestroy")?,
            status_name: library.symbol("cublasLtGetStatusName", "cublasLtGetStatusName")?,
            status_string: library.symbol("cublasLtGetStatusString", "cublasLtGetStatusString")?,
            get_version: library
                .symbol("cublasLtGetVersion", "cublasLtGetVersion")
                .ok(),
            desc_create: library.symbol("cublasLtMatmulDescCreate", "cublasLtMatmulDescCreate")?,
            desc_destroy: library
                .symbol("cublasLtMatmulDescDestroy", "cublasLtMatmulDescDestroy")?,
            desc_set_attribute: library.symbol(
                "cublasLtMatmulDescSetAttribute",
                "cublasLtMatmulDescSetAttribute",
            )?,
            layout_create: library
                .symbol("cublasLtMatrixLayoutCreate", "cublasLtMatrixLayoutCreate")?,
            layout_destroy: library
                .symbol("cublasLtMatrixLayoutDestroy", "cublasLtMatrixLayoutDestroy")?,
            layout_set_attribute: library
                .symbol(
                    "cublasLtMatrixLayoutSetAttribute",
                    "cublasLtMatrixLayoutSetAttribute",
                )
                .ok(),
            preference_create: library.symbol(
                "cublasLtMatmulPreferenceCreate",
                "cublasLtMatmulPreferenceCreate",
            )?,
            preference_destroy: library.symbol(
                "cublasLtMatmulPreferenceDestroy",
                "cublasLtMatmulPreferenceDestroy",
            )?,
            preference_set_attribute: library.symbol(
                "cublasLtMatmulPreferenceSetAttribute",
                "cublasLtMatmulPreferenceSetAttribute",
            )?,
            heuristic: library.symbol(
                "cublasLtMatmulAlgoGetHeuristic",
                "cublasLtMatmulAlgoGetHeuristic",
            )?,
            matmul: library.symbol("cublasLtMatmul", "cublasLtMatmul")?,
            algo_config_set_attribute: library
                .symbol(
                    "cublasLtMatmulAlgoConfigSetAttribute",
                    "cublasLtMatmulAlgoConfigSetAttribute",
                )
                .ok(),
            algo_check: library
                .symbol("cublasLtMatmulAlgoCheck", "cublasLtMatmulAlgoCheck")
                .ok(),
        };
        Ok(Rc::new(Self { api }))
    }

    #[cfg(test)]
    pub(crate) fn from_api(api: CublasLtApi) -> Rc<Self> {
        Rc::new(Self { api })
    }

    /// Queries `cublasLtGetVersion()`, returning 0 if the optional symbol is absent.
    pub(crate) fn version(&self) -> u64 {
        match self.api.get_version {
            Some(get_version) => {
                // SAFETY: cublasLtGetVersion takes no arguments and returns size_t.
                unsafe { get_version() as u64 }
            }
            None => 0,
        }
    }

    fn check(&self, status: Status, operation: &'static str) -> Result<()> {
        if status == 0 {
            return Ok(());
        }
        Err(CudaError::Blas {
            operation,
            code: status,
            name: self.text(self.api.status_name, status, "CUBLAS_STATUS"),
            description: self.text(self.api.status_string, status, "cuBLASLt error"),
        })
    }

    fn text(&self, function: StatusText, status: Status, fallback: &str) -> String {
        // SAFETY: the function takes a status by value and returns null or a static string.
        let text = unsafe { function(status) };
        if text.is_null() {
            return fallback.to_owned();
        }
        // SAFETY: cuBLASLt status strings are static and NUL terminated.
        unsafe { CStr::from_ptr(text) }
            .to_string_lossy()
            .into_owned()
    }

    pub(crate) fn create(&self) -> Result<Handle> {
        let mut handle = ptr::null_mut();
        // SAFETY: handle is a valid output pointer; a CUDA context is current on this thread.
        self.check(unsafe { (self.api.create)(&mut handle) }, "cublasLtCreate")?;
        Ok(handle)
    }

    pub(crate) fn destroy(&self, handle: Handle) -> Result<()> {
        // SAFETY: the owning Blas destroys its handle exactly once.
        self.check(unsafe { (self.api.destroy)(handle) }, "cublasLtDestroy")
    }

    /// Row-major Y[M,N] = X[M,K] W[N,K]^T is column-major Y^T[N,M] = op_T(W^T[K,N]) X^T[K,M], so
    /// A = W (K x N, ld K, transposed), B = X (K x M, ld K) and C = D = Y (N x M, ld N).
    pub(crate) fn plan(
        &self,
        handle: Handle,
        m: u32,
        n: u32,
        k: u32,
        workspace_limit: usize,
    ) -> Result<Plan> {
        self.plan_with_output_type(handle, m, n, k, R_16BF, workspace_limit)
    }

    /// Mixed-precision BF16 x BF16 -> FP32 plan (`A, B = R_16BF`, `C = D = R_32F`, `COMPUTE_32F`).
    pub(crate) fn plan_f32(
        &self,
        handle: Handle,
        m: u32,
        n: u32,
        k: u32,
        workspace_limit: usize,
    ) -> Result<Plan> {
        self.plan_with_output_type(handle, m, n, k, R_32F, workspace_limit)
    }

    /// SM80 INT8 Tensor Core plan (`COMPUTE_32I`, scale `R_32I`, `A = Wq` `R_8I` `K x N` `op = T`,
    /// `B = Xq` `R_8I` `K x M` `op = N`, `C = D = acc` `R_32I` `N x M`, default `COL` order and
    /// default epilogue) backing row-major `acc[M, N] = Xq[M, K] * Wq[N, K]^T`.
    pub(crate) fn plan_s8_s32(
        &self,
        handle: Handle,
        m: u32,
        n: u32,
        k: u32,
        min_align: u32,
        workspace_limit: usize,
    ) -> Result<Int8GemmPlan> {
        if m == 0 || n == 0 || k == 0 {
            return Err(CudaError::InvalidLaunch(
                "INT8 GEMM dimensions must be nonzero",
            ));
        }
        if !k.is_multiple_of(4) || !n.is_multiple_of(4) {
            return Err(CudaError::InvalidLaunch(
                "INT8 GEMM requires K and N to be multiples of 4",
            ));
        }
        if !matches!(
            min_align,
            INT8_MIN_ALIGNMENT_BYTES | INT8_PREF_ALIGNMENT_BYTES
        ) {
            return Err(CudaError::InvalidLaunch(
                "INT8 GEMM minimum alignment must be 4 or 16 bytes",
            ));
        }
        let mut plan = Int8GemmPlan::EMPTY;
        let result = (|| {
            let (m64, n64, k64) = (u64::from(m), u64::from(n), u64::from(k));
            // SAFETY: output pointer is valid; enum values match cublas_api.h / library_types.h.
            self.check(
                unsafe { (self.api.desc_create)(&mut plan.desc, COMPUTE_32I, R_32I) },
                "cublasLtMatmulDescCreate",
            )?;
            for (attribute, value) in [(DESC_TRANSA, OP_T), (DESC_TRANSB, OP_N)] {
                // SAFETY: desc is live; value is an int32 cublasOperation_t of the declared size.
                self.check(
                    unsafe {
                        (self.api.desc_set_attribute)(
                            plan.desc,
                            attribute,
                            (&value as *const i32).cast(),
                            size_of::<i32>(),
                        )
                    },
                    "cublasLtMatmulDescSetAttribute",
                )?;
            }
            for (layout, data_type, rows, cols, ld) in [
                (&mut plan.weight, R_8I, k64, n64, k64),
                (&mut plan.input, R_8I, k64, m64, k64),
                (&mut plan.output, R_32I, n64, m64, n64),
            ] {
                // SAFETY: output pointer is valid; dimensions are nonzero and ld >= rows.
                self.check(
                    unsafe { (self.api.layout_create)(layout, data_type, rows, cols, ld as i64) },
                    "cublasLtMatrixLayoutCreate",
                )?;
            }
            let mut preference = ptr::null_mut();
            // SAFETY: output pointer is valid.
            self.check(
                unsafe { (self.api.preference_create)(&mut preference) },
                "cublasLtMatmulPreferenceCreate",
            )?;
            let selected = (|| {
                let limit_u64 = workspace_limit as u64;
                // SAFETY: preference is live; PREF_MAX_WORKSPACE_BYTES takes a uint64_t.
                self.check(
                    unsafe {
                        (self.api.preference_set_attribute)(
                            preference,
                            PREF_MAX_WORKSPACE_BYTES,
                            (&limit_u64 as *const u64).cast(),
                            size_of::<u64>(),
                        )
                    },
                    "cublasLtMatmulPreferenceSetAttribute",
                )?;
                for attribute in [
                    PREF_MIN_ALIGNMENT_A_BYTES,
                    PREF_MIN_ALIGNMENT_B_BYTES,
                    PREF_MIN_ALIGNMENT_C_BYTES,
                    PREF_MIN_ALIGNMENT_D_BYTES,
                ] {
                    // SAFETY: preference is live and each alignment attribute takes a uint32_t.
                    self.check(
                        unsafe {
                            (self.api.preference_set_attribute)(
                                preference,
                                attribute,
                                (&min_align as *const u32).cast(),
                                size_of::<u32>(),
                            )
                        },
                        "cublasLtMatmulPreferenceSetAttribute",
                    )?;
                }
                let mut heuristic_result = HeuristicResult::default();
                let mut count = 0;
                // SAFETY: all descriptors are live; heuristic_result has room for 1 algorithm.
                self.check(
                    unsafe {
                        (self.api.heuristic)(
                            handle,
                            plan.desc,
                            plan.weight,
                            plan.input,
                            plan.output,
                            plan.output,
                            preference,
                            1,
                            &mut heuristic_result,
                            &mut count,
                        )
                    },
                    "cublasLtMatmulAlgoGetHeuristic",
                )?;
                let status = if count < 1 {
                    STATUS_NOT_SUPPORTED
                } else {
                    heuristic_result.state
                };
                self.check(status, "cublasLtMatmulAlgoGetHeuristic")?;
                if heuristic_result.workspace_bytes > workspace_limit {
                    return Err(CudaError::InvalidLength {
                        what: "cuBLASLt workspace",
                        expected: heuristic_result.workspace_bytes,
                        actual: workspace_limit,
                    });
                }
                plan.algorithm = heuristic_result.algorithm;
                plan.workspace_bytes = heuristic_result.workspace_bytes;
                Ok(())
            })();
            // SAFETY: preference was created above and is not used after this call.
            let destroyed = self.check(
                unsafe { (self.api.preference_destroy)(preference) },
                "cublasLtMatmulPreferenceDestroy",
            );
            selected.and(destroyed)
        })();
        if let Err(error) = result {
            let _ = self.destroy_int8_plan(&plan);
            return Err(error);
        }
        Ok(plan)
    }

    pub(crate) fn supports_strided_batch(&self) -> bool {
        self.api.layout_set_attribute.is_some()
    }

    pub(crate) fn plan_strided_batched(
        &self,
        handle: Handle,
        shape: BatchedShape,
        workspace_limit: usize,
    ) -> Result<Plan> {
        self.plan_batched_with_output_type(handle, shape, R_16BF, workspace_limit)
    }

    pub(crate) fn plan_f32_strided_batched(
        &self,
        handle: Handle,
        shape: BatchedShape,
        workspace_limit: usize,
    ) -> Result<Plan> {
        self.plan_batched_with_output_type(handle, shape, R_32F, workspace_limit)
    }

    fn plan_batched_with_output_type(
        &self,
        handle: Handle,
        shape: BatchedShape,
        output_type: c_int,
        workspace_limit: usize,
    ) -> Result<Plan> {
        let set_attribute = self
            .api
            .layout_set_attribute
            .ok_or(CudaError::InvalidLaunch(
                "strided-batched GEMM requires cublasLtMatrixLayoutSetAttribute",
            ))?;
        let out_elem_bytes = if output_type == R_32F {
            size_of::<f32>()
        } else {
            size_of::<u16>()
        };
        let count = shape.validate(out_elem_bytes)?;
        let mut plan = Plan::EMPTY;
        let result = (|| {
            self.init_descriptors_with_output_type(
                &mut plan,
                shape.m,
                shape.n,
                shape.k,
                shape.output_ld,
                output_type,
            )?;
            for (layout, stride) in [
                (plan.weight, shape.stride_w),
                (plan.input, shape.stride_x),
                (plan.output, shape.stride_y),
            ] {
                for (attribute, value, bytes) in [
                    (
                        LAYOUT_BATCH_COUNT,
                        (&count as *const i32).cast(),
                        size_of::<i32>(),
                    ),
                    (
                        LAYOUT_STRIDED_BATCH_OFFSET,
                        (&stride as *const i64).cast(),
                        size_of::<i64>(),
                    ),
                ] {
                    // SAFETY: the layout is live and each value has the ABI type for its attribute.
                    self.check(
                        unsafe { set_attribute(layout, attribute, value, bytes) },
                        "cublasLtMatrixLayoutSetAttribute",
                    )?;
                }
            }
            self.select_plan(&mut plan, handle, workspace_limit, true)?;
            if plan.workspace_bytes > workspace_limit {
                return Err(CudaError::InvalidLength {
                    what: "cuBLASLt workspace",
                    expected: plan.workspace_bytes,
                    actual: workspace_limit,
                });
            }
            Ok(())
        })();
        if let Err(error) = result {
            let _ = self.destroy_plan(&plan);
            return Err(error);
        }
        Ok(plan)
    }

    fn plan_with_output_type(
        &self,
        handle: Handle,
        m: u32,
        n: u32,
        k: u32,
        output_type: c_int,
        workspace_limit: usize,
    ) -> Result<Plan> {
        let mut plan = Plan::EMPTY;
        let result = self
            .init_descriptors_with_output_type(&mut plan, m, n, k, n, output_type)
            .and_then(|()| self.select_plan(&mut plan, handle, workspace_limit, false));
        if let Err(error) = result {
            let _ = self.destroy_plan(&plan);
            return Err(error);
        }
        Ok(plan)
    }

    /// Creates descriptors for `[m, n, k]` and validates an externally supplied `algorithm` via
    /// `cublasLtMatmulAlgoCheck` against `workspace_limit`. Returns `Ok(None)` (freeing
    /// descriptors) if the check symbol is unavailable or rejects the algorithm.
    pub(crate) fn plan_with_algorithm(
        &self,
        handle: Handle,
        m: u32,
        n: u32,
        k: u32,
        algorithm: Algorithm,
        workspace_limit: usize,
    ) -> Result<Option<Plan>> {
        let Some(algo_check) = self.api.algo_check else {
            return Ok(None);
        };
        let mut plan = Plan::EMPTY;
        if let Err(error) = self.init_descriptors(&mut plan, m, n, k) {
            let _ = self.destroy_plan(&plan);
            return Err(error);
        }
        let mut checked = HeuristicResult::default();
        // SAFETY: all descriptors, algorithm, and checked are live.
        let status = unsafe {
            algo_check(
                handle,
                plan.desc,
                plan.weight,
                plan.input,
                plan.output,
                plan.output,
                &algorithm,
                &mut checked,
            )
        };
        if status != 0 || checked.state != 0 || checked.workspace_bytes > workspace_limit {
            let _ = self.destroy_plan(&plan);
            return Ok(None);
        }
        // Preserve the caller's opaque `algorithm` (real cuBLASLt leaves `checked.algorithm` zeroed).
        plan.set_candidate(Candidate {
            algorithm,
            workspace_bytes: checked.workspace_bytes,
        });
        Ok(Some(plan))
    }

    /// Creates descriptors for one `[m, n, k]` shape and enumerates valid cuBLASLt algorithm
    /// candidates (heuristic results plus optional FP32-accumulated split-K `[2, 4]` variants when
    /// `m <= 16 && k >= 1024 && n < 65_536`), filtered to `state == 0 && workspace_bytes <=
    /// workspace_limit`, deduplicated by `Algorithm.data`, preserving `heuristic[0]` at index `0`
    /// and bounding the returned list to `max_candidates`.
    pub(crate) fn plan_candidates(
        &self,
        handle: Handle,
        m: u32,
        n: u32,
        k: u32,
        workspace_limit: usize,
        max_candidates: usize,
    ) -> Result<(Plan, Vec<Candidate>)> {
        let mut plan = Plan::EMPTY;
        let result =
            self.fill_plan_candidates(&mut plan, handle, m, n, k, workspace_limit, max_candidates);
        match result {
            Ok(candidates) => Ok((plan, candidates)),
            Err(error) => {
                let _ = self.destroy_plan(&plan);
                Err(error)
            }
        }
    }

    pub(crate) fn plan_candidates_f32(
        &self,
        handle: Handle,
        m: u32,
        n: u32,
        k: u32,
        workspace_limit: usize,
        max_candidates: usize,
    ) -> Result<(Plan, Vec<Candidate>)> {
        let mut plan = Plan::EMPTY;
        let result = self.fill_plan_candidates_with_output_type(
            &mut plan,
            handle,
            m,
            n,
            k,
            R_32F,
            workspace_limit,
            max_candidates,
        );
        match result {
            Ok(candidates) => Ok((plan, candidates)),
            Err(error) => {
                let _ = self.destroy_plan(&plan);
                Err(error)
            }
        }
    }

    fn init_descriptors(&self, plan: &mut Plan, m: u32, n: u32, k: u32) -> Result<()> {
        self.init_descriptors_with_output_type(plan, m, n, k, n, R_16BF)
    }

    fn init_descriptors_with_output_type(
        &self,
        plan: &mut Plan,
        m: u32,
        n: u32,
        k: u32,
        output_ld: u32,
        output_type: c_int,
    ) -> Result<()> {
        let (m, n, k) = (u64::from(m), u64::from(n), u64::from(k));
        // SAFETY: output pointer is valid; enum values match cublasLt.h.
        self.check(
            unsafe { (self.api.desc_create)(&mut plan.desc, COMPUTE_32F, R_32F) },
            "cublasLtMatmulDescCreate",
        )?;
        for (attribute, value) in [(DESC_TRANSA, OP_T), (DESC_TRANSB, OP_N)] {
            // SAFETY: desc is live; value is an int32 cublasOperation_t of the declared size.
            self.check(
                unsafe {
                    (self.api.desc_set_attribute)(
                        plan.desc,
                        attribute,
                        (&value as *const i32).cast(),
                        size_of::<i32>(),
                    )
                },
                "cublasLtMatmulDescSetAttribute",
            )?;
        }
        for (layout, data_type, rows, cols, ld) in [
            (&mut plan.weight, R_16BF, k, n, k),
            (&mut plan.input, R_16BF, k, m, k),
            (&mut plan.output, output_type, n, m, u64::from(output_ld)),
        ] {
            // SAFETY: output pointer is valid; dimensions are nonzero and ld >= rows.
            self.check(
                unsafe { (self.api.layout_create)(layout, data_type, rows, cols, ld as i64) },
                "cublasLtMatrixLayoutCreate",
            )?;
        }
        Ok(())
    }

    fn select_plan(
        &self,
        plan: &mut Plan,
        handle: Handle,
        workspace_limit: usize,
        strided_batch: bool,
    ) -> Result<()> {
        let mut preference = ptr::null_mut();
        // SAFETY: output pointer is valid.
        self.check(
            unsafe { (self.api.preference_create)(&mut preference) },
            "cublasLtMatmulPreferenceCreate",
        )?;
        let selected = self.select(
            plan,
            handle,
            preference,
            workspace_limit as u64,
            strided_batch,
        );
        // SAFETY: the preference was created above and is not used after this call.
        let destroyed = self.check(
            unsafe { (self.api.preference_destroy)(preference) },
            "cublasLtMatmulPreferenceDestroy",
        );
        selected.and(destroyed)
    }

    #[allow(clippy::too_many_arguments)]
    fn fill_plan_candidates(
        &self,
        plan: &mut Plan,
        handle: Handle,
        m: u32,
        n: u32,
        k: u32,
        workspace_limit: usize,
        max_candidates: usize,
    ) -> Result<Vec<Candidate>> {
        self.fill_plan_candidates_with_output_type(
            plan,
            handle,
            m,
            n,
            k,
            R_16BF,
            workspace_limit,
            max_candidates,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn fill_plan_candidates_with_output_type(
        &self,
        plan: &mut Plan,
        handle: Handle,
        m: u32,
        n: u32,
        k: u32,
        output_type: c_int,
        workspace_limit: usize,
        max_candidates: usize,
    ) -> Result<Vec<Candidate>> {
        self.init_descriptors_with_output_type(plan, m, n, k, n, output_type)?;
        let mut preference = ptr::null_mut();
        // SAFETY: output pointer is valid.
        self.check(
            unsafe { (self.api.preference_create)(&mut preference) },
            "cublasLtMatmulPreferenceCreate",
        )?;
        let selected = self.select_candidates(
            plan,
            handle,
            preference,
            m,
            n,
            k,
            workspace_limit,
            max_candidates,
        );
        // SAFETY: the preference was created above and is not used after this call.
        let destroyed = self.check(
            unsafe { (self.api.preference_destroy)(preference) },
            "cublasLtMatmulPreferenceDestroy",
        );
        match (selected, destroyed) {
            (Ok(candidates), Ok(())) => Ok(candidates),
            (Err(error), _) => Err(error),
            (Ok(_), Err(error)) => Err(error),
        }
    }

    fn select(
        &self,
        plan: &mut Plan,
        handle: Handle,
        preference: Preference,
        workspace_limit: u64,
        strided_batch: bool,
    ) -> Result<()> {
        // SAFETY: preference is live; the attribute is a uint64_t of the declared size.
        self.check(
            unsafe {
                (self.api.preference_set_attribute)(
                    preference,
                    PREF_MAX_WORKSPACE_BYTES,
                    (&workspace_limit as *const u64).cast(),
                    size_of::<u64>(),
                )
            },
            "cublasLtMatmulPreferenceSetAttribute",
        )?;
        if strided_batch {
            let alignment = STRIDED_BATCH_ALIGNMENT_BYTES;
            for attribute in [
                PREF_MIN_ALIGNMENT_A_BYTES,
                PREF_MIN_ALIGNMENT_B_BYTES,
                PREF_MIN_ALIGNMENT_C_BYTES,
                PREF_MIN_ALIGNMENT_D_BYTES,
            ] {
                // SAFETY: preference is live and each alignment attribute takes a uint32_t.
                self.check(
                    unsafe {
                        (self.api.preference_set_attribute)(
                            preference,
                            attribute,
                            (&alignment as *const u32).cast(),
                            size_of::<u32>(),
                        )
                    },
                    "cublasLtMatmulPreferenceSetAttribute",
                )?;
            }
        }
        let mut result = HeuristicResult::default();
        let mut count = 0;
        // SAFETY: all descriptors are live; result has room for the one requested algorithm.
        self.check(
            unsafe {
                (self.api.heuristic)(
                    handle,
                    plan.desc,
                    plan.weight,
                    plan.input,
                    plan.output,
                    plan.output,
                    preference,
                    1,
                    &mut result,
                    &mut count,
                )
            },
            "cublasLtMatmulAlgoGetHeuristic",
        )?;
        let status = if count < 1 {
            STATUS_NOT_SUPPORTED
        } else {
            result.state
        };
        self.check(status, "cublasLtMatmulAlgoGetHeuristic")?;
        plan.algorithm = result.algorithm;
        plan.workspace_bytes = result.workspace_bytes;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn select_candidates(
        &self,
        plan: &mut Plan,
        handle: Handle,
        preference: Preference,
        m: u32,
        n: u32,
        k: u32,
        workspace_limit: usize,
        max_candidates: usize,
    ) -> Result<Vec<Candidate>> {
        let workspace_limit_u64 = workspace_limit as u64;
        // SAFETY: preference is live; the attribute is a uint64_t of the declared size.
        self.check(
            unsafe {
                (self.api.preference_set_attribute)(
                    preference,
                    PREF_MAX_WORKSPACE_BYTES,
                    (&workspace_limit_u64 as *const u64).cast(),
                    size_of::<u64>(),
                )
            },
            "cublasLtMatmulPreferenceSetAttribute",
        )?;
        // Restrict heuristic search to NONE (0) and FP32 COMPUTE_TYPE (2) reductions only,
        // excluding BF16/non-deterministic INPLACE (1) and OUTPUT_TYPE (4) split-K reductions.
        let reduction_mask = REDUCTION_SCHEME_COMPUTE_TYPE;
        // SAFETY: preference is live; PREF_REDUCTION_SCHEME_MASK takes a uint32_t bitmask.
        self.check(
            unsafe {
                (self.api.preference_set_attribute)(
                    preference,
                    PREF_REDUCTION_SCHEME_MASK,
                    (&reduction_mask as *const u32).cast(),
                    size_of::<u32>(),
                )
            },
            "cublasLtMatmulPreferenceSetAttribute",
        )?;
        let cap = max_candidates.max(1);
        let requested = cap.min(c_int::MAX as usize) as c_int;
        let mut results = vec![HeuristicResult::default(); requested as usize];
        let mut count = 0;
        // SAFETY: all descriptors are live; results has room for `requested` algorithms.
        self.check(
            unsafe {
                (self.api.heuristic)(
                    handle,
                    plan.desc,
                    plan.weight,
                    plan.input,
                    plan.output,
                    plan.output,
                    preference,
                    requested,
                    results.as_mut_ptr(),
                    &mut count,
                )
            },
            "cublasLtMatmulAlgoGetHeuristic",
        )?;
        let returned = usize::try_from(count).unwrap_or(0).min(results.len());
        if returned == 0 {
            self.check(STATUS_NOT_SUPPORTED, "cublasLtMatmulAlgoGetHeuristic")?;
        }
        let mut seen: HashSet<[u64; 8]> = HashSet::new();
        let mut heuristics: Vec<Candidate> = Vec::new();
        let mut min_oversized_workspace: Option<usize> = None;
        for result in &results[..returned] {
            if result.state != 0 {
                continue;
            }
            if result.workspace_bytes > workspace_limit {
                min_oversized_workspace = Some(
                    min_oversized_workspace.map_or(result.workspace_bytes, |prev| {
                        prev.min(result.workspace_bytes)
                    }),
                );
                continue;
            }
            if seen.insert(result.algorithm.data) {
                heuristics.push(Candidate {
                    algorithm: result.algorithm,
                    workspace_bytes: result.workspace_bytes,
                });
            }
        }
        if heuristics.is_empty() {
            if let Some(expected) = min_oversized_workspace {
                return Err(CudaError::InvalidLength {
                    what: "cuBLASLt workspace",
                    expected,
                    actual: workspace_limit,
                });
            }
            let status = if results[0].state != 0 {
                results[0].state
            } else {
                STATUS_NOT_SUPPORTED
            };
            self.check(status, "cublasLtMatmulAlgoGetHeuristic")?;
        }

        // Generate explicit FP32-accumulated split-K `[2, 4]` variants from the top-4 heuristic
        // algorithms for thin/deep decode shapes (`m <= 16 && k >= 1024 && n < 65_536`) when the
        // optional config/check symbols exist. Uses COMPUTE_TYPE (FP32) reduction rather than
        // INPLACE (BF16) to preserve full FP32 accumulation precision.
        let mut splitk_candidates: Vec<Candidate> = Vec::new();
        if m <= 16
            && k >= 1024
            && n < 65_536
            && let (Some(set_attribute), Some(algo_check)) =
                (self.api.algo_config_set_attribute, self.api.algo_check)
        {
            let base_algorithms: Vec<Algorithm> = heuristics
                .iter()
                .take(4)
                .map(|candidate| candidate.algorithm)
                .collect();
            for base in base_algorithms {
                for splitk in [2_i32, 4] {
                    let reduction = REDUCTION_SCHEME_COMPUTE_TYPE;
                    let mut algo = base;
                    // SAFETY: algo is live; SPLITK_NUM takes an int32_t of 4 bytes.
                    let split_status = unsafe {
                        set_attribute(
                            &mut algo,
                            ALGO_CONFIG_SPLITK_NUM,
                            (&splitk as *const i32).cast(),
                            size_of::<i32>(),
                        )
                    };
                    if split_status != 0 {
                        continue;
                    }
                    // SAFETY: algo is live; REDUCTION_SCHEME takes a uint32_t of 4 bytes.
                    let red_status = unsafe {
                        set_attribute(
                            &mut algo,
                            ALGO_CONFIG_REDUCTION_SCHEME,
                            (&reduction as *const u32).cast(),
                            size_of::<u32>(),
                        )
                    };
                    if red_status != 0 || seen.contains(&algo.data) {
                        continue;
                    }
                    let mut checked = HeuristicResult::default();
                    // SAFETY: all descriptors, algo, and checked are live.
                    let check_status = unsafe {
                        algo_check(
                            handle,
                            plan.desc,
                            plan.weight,
                            plan.input,
                            plan.output,
                            plan.output,
                            &algo,
                            &mut checked,
                        )
                    };
                    if check_status == 0
                        && checked.state == 0
                        && checked.workspace_bytes <= workspace_limit
                        && seen.insert(algo.data)
                    {
                        splitk_candidates.push(Candidate {
                            algorithm: algo,
                            workspace_bytes: checked.workspace_bytes,
                        });
                    }
                }
            }
        }

        // Keep `heuristic[0]` at index 0, retain valid split-K candidates within the total budget
        // `cap`, and fill any remaining slots with the top heuristic results.
        let splitk_budget = splitk_candidates.len().min(cap.saturating_sub(1));
        let heuristic_budget = cap.saturating_sub(splitk_budget).max(1);
        let mut candidates = heuristics;
        candidates.truncate(heuristic_budget);
        candidates.extend(splitk_candidates.into_iter().take(splitk_budget));
        candidates.truncate(cap);

        // Seed plan with heuristic[0] so it is always valid even before benchmarking.
        plan.set_candidate(candidates[0]);
        Ok(candidates)
    }

    pub(crate) fn destroy_plan(&self, plan: &Plan) -> Result<()> {
        self.destroy_handles(plan.desc, [plan.weight, plan.input, plan.output])
    }

    pub(crate) fn destroy_int8_plan(&self, plan: &Int8GemmPlan) -> Result<()> {
        self.destroy_handles(plan.desc, [plan.weight, plan.input, plan.output])
    }

    fn destroy_handles(&self, desc: MatmulDesc, layouts: [MatrixLayout; 3]) -> Result<()> {
        let mut first = Ok(());
        for layout in layouts {
            if !layout.is_null() {
                // SAFETY: each layout was created once by plan initialization and is destroyed once here.
                let result = self.check(
                    unsafe { (self.api.layout_destroy)(layout) },
                    "cublasLtMatrixLayoutDestroy",
                );
                first = first.and(result);
            }
        }
        if !desc.is_null() {
            // SAFETY: the descriptor was created once by plan initialization and is destroyed once here.
            let result = self.check(
                unsafe { (self.api.desc_destroy)(desc) },
                "cublasLtMatmulDescDestroy",
            );
            first = first.and(result);
        }
        first
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn matmul(
        &self,
        handle: Handle,
        plan: &Plan,
        weight: DevicePointer,
        input: DevicePointer,
        output: DevicePointer,
        workspace: DevicePointer,
        workspace_bytes: usize,
        stream: StreamHandle,
    ) -> Result<()> {
        self.matmul_algorithm(
            handle,
            plan,
            &plan.algorithm,
            weight,
            input,
            output,
            workspace,
            workspace_bytes,
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn matmul_algorithm(
        &self,
        handle: Handle,
        plan: &Plan,
        algorithm: &Algorithm,
        weight: DevicePointer,
        input: DevicePointer,
        output: DevicePointer,
        workspace: DevicePointer,
        workspace_bytes: usize,
        stream: StreamHandle,
    ) -> Result<()> {
        let (alpha, beta) = (1.0_f32, 0.0_f32);
        // SAFETY: Blas validated every buffer against the plan's shape and keeps the allocations
        // alive until the stream event recorded after this call completes; alpha/beta are host FP32.
        self.check(
            unsafe {
                (self.api.matmul)(
                    handle,
                    plan.desc,
                    (&alpha as *const f32).cast(),
                    weight as *const c_void,
                    plan.weight,
                    input as *const c_void,
                    plan.input,
                    (&beta as *const f32).cast(),
                    output as *const c_void,
                    plan.output,
                    output as *mut c_void,
                    plan.output,
                    algorithm,
                    workspace as *mut c_void,
                    workspace_bytes,
                    stream,
                )
            },
            "cublasLtMatmul",
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn matmul_s8_s32(
        &self,
        handle: Handle,
        plan: &Int8GemmPlan,
        weight: DevicePointer,
        input: DevicePointer,
        output: DevicePointer,
        workspace: DevicePointer,
        workspace_bytes: usize,
        stream: StreamHandle,
    ) -> Result<()> {
        let (alpha, beta) = (1_i32, 0_i32);
        // SAFETY: Blas validated every buffer, alignment, and workspace against the plan's shape
        // and keeps the allocations alive until the stream completes; alpha/beta are host INT32
        // matching scale type `CUDA_R_32I`.
        self.check(
            unsafe {
                (self.api.matmul)(
                    handle,
                    plan.desc,
                    (&alpha as *const i32).cast(),
                    weight as *const c_void,
                    plan.weight,
                    input as *const c_void,
                    plan.input,
                    (&beta as *const i32).cast(),
                    output as *const c_void,
                    plan.output,
                    output as *mut c_void,
                    plan.output,
                    &plan.algorithm,
                    workspace as *mut c_void,
                    workspace_bytes,
                    stream,
                )
            },
            "cublasLtMatmul",
        )
    }
}

#[cfg(test)]
pub(crate) mod mock {
    use super::*;
    use std::cell::RefCell;
    use std::collections::{HashMap, HashSet};

    #[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
    pub(crate) enum Operation {
        Create,
        Destroy,
        DescCreate,
        DescDestroy,
        DescSetAttribute,
        LayoutCreate,
        LayoutDestroy,
        LayoutSetAttribute,
        PreferenceCreate,
        PreferenceDestroy,
        PreferenceSetAttribute,
        Heuristic,
        AlgoConfigSetAttribute,
        AlgoCheck,
        Matmul,
    }

    #[derive(Clone, Debug, PartialEq)]
    pub(crate) enum Call {
        Create,
        Destroy,
        DescCreate {
            compute: i32,
            scale: i32,
        },
        DescDestroy,
        DescSetAttribute {
            attribute: i32,
            value: i32,
        },
        LayoutCreate {
            data_type: i32,
            rows: u64,
            cols: u64,
            ld: i64,
        },
        LayoutSetAttribute {
            layout: usize,
            attribute: i32,
            value: i64,
            bytes: usize,
        },
        LayoutDestroy,
        PreferenceCreate,
        PreferenceDestroy,
        PreferenceSetAttribute {
            attribute: i32,
            value: u64,
        },
        Heuristic {
            requested: i32,
        },
        AlgoConfigSetAttribute {
            attribute: i32,
            value: u32,
        },
        AlgoCheck {
            algorithm: [u64; 8],
        },
        Matmul {
            a: u64,
            b: u64,
            c: u64,
            d: u64,
            a_layout: usize,
            b_layout: usize,
            d_layout: usize,
            alpha: f32,
            beta: f32,
            algorithm: u64,
            workspace: u64,
            workspace_bytes: usize,
            stream: usize,
        },
        MatmulInt8 {
            a: u64,
            b: u64,
            c: u64,
            d: u64,
            a_layout: usize,
            b_layout: usize,
            d_layout: usize,
            alpha: i32,
            beta: i32,
            algorithm: u64,
            workspace: u64,
            workspace_bytes: usize,
            stream: usize,
        },
    }

    impl Call {
        fn operation(&self) -> Operation {
            match self {
                Self::Create => Operation::Create,
                Self::Destroy => Operation::Destroy,
                Self::DescCreate { .. } => Operation::DescCreate,
                Self::DescDestroy => Operation::DescDestroy,
                Self::DescSetAttribute { .. } => Operation::DescSetAttribute,
                Self::LayoutCreate { .. } => Operation::LayoutCreate,
                Self::LayoutDestroy => Operation::LayoutDestroy,
                Self::LayoutSetAttribute { .. } => Operation::LayoutSetAttribute,
                Self::PreferenceCreate => Operation::PreferenceCreate,
                Self::PreferenceDestroy => Operation::PreferenceDestroy,
                Self::PreferenceSetAttribute { .. } => Operation::PreferenceSetAttribute,
                Self::Heuristic { .. } => Operation::Heuristic,
                Self::AlgoConfigSetAttribute { .. } => Operation::AlgoConfigSetAttribute,
                Self::AlgoCheck { .. } => Operation::AlgoCheck,
                Self::Matmul { .. } | Self::MatmulInt8 { .. } => Operation::Matmul,
            }
        }
    }

    #[derive(Clone, Copy, Debug)]
    pub(crate) struct MockHeuristicResult {
        pub algorithm: [u64; 8],
        pub workspace_bytes: usize,
        pub state: Status,
    }

    impl MockHeuristicResult {
        pub(crate) fn valid(id: u64, workspace_bytes: usize) -> Self {
            Self {
                algorithm: [id, 0, 0, 0, 0, 0, 0, 0],
                workspace_bytes,
                state: 0,
            }
        }
    }

    pub(crate) const ALGORITHM: u64 = 0xA160;
    pub(crate) const HEURISTIC_WORKSPACE: usize = 4096;
    pub(crate) const MOCK_VERSION: usize = 120_804;

    struct State {
        calls: Vec<Call>,
        failures: HashMap<Operation, Status>,
        rejected_heuristic_shapes: HashSet<[u64; 3]>,
        no_algorithm: bool,
        version: usize,
        heuristic_results: Option<Vec<MockHeuristicResult>>,
        algo_check_workspace: usize,
        reject_splitk: HashSet<i32>,
        reject_algorithms: HashSet<[u64; 8]>,
        fail_matmul_algorithms: HashSet<[u64; 8]>,
        matmul_algorithms: Vec<[u64; 8]>,
        heuristics_during_capture: usize,
        next_handle: usize,
        descs: HashMap<usize, (c_int, c_int)>,
        layouts: Vec<(usize, u64, u64)>,
    }

    impl Default for State {
        fn default() -> Self {
            Self {
                calls: Vec::new(),
                failures: HashMap::new(),
                rejected_heuristic_shapes: HashSet::new(),
                no_algorithm: false,
                version: MOCK_VERSION,
                heuristic_results: None,
                algo_check_workspace: 0,
                reject_splitk: HashSet::new(),
                reject_algorithms: HashSet::new(),
                fail_matmul_algorithms: HashSet::new(),
                matmul_algorithms: Vec::new(),
                heuristics_during_capture: 0,
                next_handle: 0,
                descs: HashMap::new(),
                layouts: Vec::new(),
            }
        }
    }

    thread_local! {
        static STATE: RefCell<State> = RefCell::new(State::default());
    }

    pub(crate) fn reset() {
        STATE.with(|state| *state.borrow_mut() = State::default());
    }

    pub(crate) fn calls() -> Vec<Call> {
        STATE.with(|state| state.borrow().calls.clone())
    }

    pub(crate) fn clear_calls() {
        STATE.with(|state| {
            let mut state = state.borrow_mut();
            state.calls.clear();
            state.matmul_algorithms.clear();
            state.heuristics_during_capture = 0;
        });
    }

    /// Read the startup plan shapes from the mock descriptors and check each benchmark's buffers.
    pub(crate) fn startup_autotune_shapes() -> Vec<(u64, u64, u64, bool)> {
        let allocations = crate::cuda::ffi::mock::allocations();
        let mut layouts = Vec::new();
        let mut shapes = Vec::new();
        let mut shape = None;
        for call in calls() {
            match call {
                Call::DescCreate { .. } => {
                    layouts.clear();
                    shape = None;
                }
                Call::LayoutCreate {
                    data_type,
                    rows,
                    cols,
                    ..
                } => {
                    layouts.push((data_type, rows, cols));
                }
                Call::Heuristic { requested } if requested > 1 => {
                    let &[
                        (R_16BF, k, n),
                        (R_16BF, input_k, m),
                        (output, output_n, output_m),
                    ] = layouts.as_slice()
                    else {
                        panic!("unexpected autotune layouts: {layouts:?}");
                    };
                    assert_eq!((k, n, m), (input_k, output_n, output_m));
                    assert!(matches!(output, R_16BF | R_32F));
                    let current = (m, n, k, output == R_32F);
                    shapes.push(current);
                    shape = Some(current);
                }
                Call::Matmul {
                    a,
                    b,
                    c,
                    d,
                    workspace,
                    workspace_bytes,
                    ..
                } => {
                    let (m, n, k, f32_output) = shape.expect("matmul without an autotune plan");
                    assert_eq!(c, d);
                    let mut ranges = [
                        (a, 2 * n * k),
                        (b, 2 * m * k),
                        (d, if f32_output { 4 } else { 2 } * m * n),
                        (workspace, workspace_bytes as u64),
                    ];
                    ranges.sort_unstable();
                    for (address, bytes) in ranges {
                        assert!(
                            allocations.iter().any(|&(base, len)| {
                                base <= address && address + bytes <= base + len as u64
                            }),
                            "{address:#x} + {bytes} exceeds its allocation for {shape:?}"
                        );
                    }
                    assert!(ranges.windows(2).all(|p| p[0].0 + p[0].1 <= p[1].0));
                }
                _ => {}
            }
        }
        shapes
    }

    pub(crate) fn heuristics_during_capture() -> usize {
        STATE.with(|state| state.borrow().heuristics_during_capture)
    }

    pub(crate) fn matmul_algorithms() -> Vec<[u64; 8]> {
        STATE.with(|state| state.borrow().matmul_algorithms.clone())
    }

    /// Layout handles in creation order, to identify which descriptor each matmul operand used.
    pub(crate) fn layouts() -> Vec<usize> {
        STATE.with(|state| {
            state
                .borrow()
                .layouts
                .iter()
                .map(|&(id, _, _)| id)
                .collect()
        })
    }

    pub(crate) fn reject_heuristic_shapes(shapes: impl IntoIterator<Item = [u64; 3]>) {
        STATE.with(|state| {
            state.borrow_mut().rejected_heuristic_shapes = shapes.into_iter().collect()
        });
    }

    pub(crate) fn fail_once(operation: Operation) {
        STATE.with(|state| {
            state.borrow_mut().failures.insert(operation, 7);
        });
    }

    pub(crate) fn return_no_algorithm() {
        STATE.with(|state| state.borrow_mut().no_algorithm = true);
    }

    pub(crate) fn set_version(version: usize) {
        STATE.with(|state| state.borrow_mut().version = version);
    }

    pub(crate) fn set_heuristic_results(results: Vec<MockHeuristicResult>) {
        STATE.with(|state| state.borrow_mut().heuristic_results = Some(results));
    }

    pub(crate) fn set_algo_check_workspace(bytes: usize) {
        STATE.with(|state| state.borrow_mut().algo_check_workspace = bytes);
    }

    pub(crate) fn reject_splitk_values(values: impl IntoIterator<Item = i32>) {
        STATE.with(|state| state.borrow_mut().reject_splitk.extend(values));
    }

    pub(crate) fn reject_algorithms(algorithms: impl IntoIterator<Item = [u64; 8]>) {
        STATE.with(|state| state.borrow_mut().reject_algorithms.extend(algorithms));
    }

    pub(crate) fn fail_matmul_for(algorithm: [u64; 8]) {
        STATE.with(|state| {
            state.borrow_mut().fail_matmul_algorithms.insert(algorithm);
        });
    }

    fn record(call: Call) -> Status {
        STATE.with(|state| {
            let mut state = state.borrow_mut();
            let operation = call.operation();
            state.calls.push(call);
            state.failures.remove(&operation).unwrap_or(0)
        })
    }

    fn handle() -> *mut c_void {
        STATE.with(|state| {
            let mut state = state.borrow_mut();
            state.next_handle += 1;
            (0x9000 + state.next_handle * 0x10) as *mut c_void
        })
    }

    unsafe extern "C" fn create(output: *mut Handle) -> Status {
        let status = record(Call::Create);
        if status == 0 {
            // SAFETY: mock receives the same valid output pointer as the real library.
            unsafe { *output = handle() };
        }
        status
    }

    unsafe extern "C" fn destroy(_: Handle) -> Status {
        record(Call::Destroy)
    }

    unsafe extern "C" fn status_name(_: Status) -> *const c_char {
        c"CUBLAS_STATUS_MOCK".as_ptr()
    }

    unsafe extern "C" fn status_string(_: Status) -> *const c_char {
        c"mock cuBLASLt failure".as_ptr()
    }

    unsafe extern "C" fn get_version() -> usize {
        STATE.with(|state| state.borrow().version)
    }

    unsafe extern "C" fn desc_create(
        output: *mut MatmulDesc,
        compute: c_int,
        scale: c_int,
    ) -> Status {
        let status = record(Call::DescCreate { compute, scale });
        if status == 0 {
            let desc = handle();
            STATE.with(|state| {
                state
                    .borrow_mut()
                    .descs
                    .insert(desc as usize, (compute, scale));
            });
            // SAFETY: mock receives the same valid output pointer as the real library.
            unsafe { *output = desc };
        }
        status
    }

    unsafe extern "C" fn desc_destroy(_: MatmulDesc) -> Status {
        record(Call::DescDestroy)
    }

    unsafe extern "C" fn desc_set_attribute(
        _: *mut c_void,
        attribute: c_int,
        value: *const c_void,
        bytes: usize,
    ) -> Status {
        if bytes != size_of::<i32>() {
            return 7;
        }
        // SAFETY: the caller passes a live buffer of the size checked above.
        let value = unsafe { *value.cast::<i32>() };
        record(Call::DescSetAttribute { attribute, value })
    }

    unsafe extern "C" fn layout_create(
        output: *mut MatrixLayout,
        data_type: c_int,
        rows: u64,
        cols: u64,
        ld: i64,
    ) -> Status {
        let status = record(Call::LayoutCreate {
            data_type,
            rows,
            cols,
            ld,
        });
        if status == 0 {
            let layout = handle();
            STATE.with(|state| {
                state
                    .borrow_mut()
                    .layouts
                    .push((layout as usize, rows, cols))
            });
            // SAFETY: mock receives the same valid output pointer as the real library.
            unsafe { *output = layout };
        }
        status
    }

    unsafe extern "C" fn layout_destroy(_: MatrixLayout) -> Status {
        record(Call::LayoutDestroy)
    }

    unsafe extern "C" fn layout_set_attribute(
        layout: MatrixLayout,
        attribute: c_int,
        value: *const c_void,
        bytes: usize,
    ) -> Status {
        if !layouts().contains(&(layout as usize)) || value.is_null() {
            return 7;
        }
        // SAFETY: the caller provides a live value with the size and type checked here.
        let value = match (attribute, bytes) {
            (LAYOUT_BATCH_COUNT, 4) => i64::from(unsafe { *value.cast::<i32>() }),
            (LAYOUT_STRIDED_BATCH_OFFSET, 8) => unsafe { *value.cast::<i64>() },
            _ => return 7,
        };
        if value < 0 || (attribute == LAYOUT_BATCH_COUNT && value == 0) {
            return 7;
        }
        record(Call::LayoutSetAttribute {
            layout: layout as usize,
            attribute,
            value,
            bytes,
        })
    }

    unsafe extern "C" fn preference_create(output: *mut Preference) -> Status {
        let status = record(Call::PreferenceCreate);
        if status == 0 {
            // SAFETY: mock receives the same valid output pointer as the real library.
            unsafe { *output = handle() };
        }
        status
    }

    unsafe extern "C" fn preference_destroy(_: Preference) -> Status {
        record(Call::PreferenceDestroy)
    }

    unsafe extern "C" fn preference_set_attribute(
        _: *mut c_void,
        attribute: c_int,
        value: *const c_void,
        bytes: usize,
    ) -> Status {
        let value = match attribute {
            PREF_MAX_WORKSPACE_BYTES => {
                if bytes != size_of::<u64>() {
                    return 7;
                }
                // SAFETY: the caller passes a live u64 buffer of the size checked above.
                unsafe { *value.cast::<u64>() }
            }
            PREF_REDUCTION_SCHEME_MASK
            | PREF_MIN_ALIGNMENT_A_BYTES
            | PREF_MIN_ALIGNMENT_B_BYTES
            | PREF_MIN_ALIGNMENT_C_BYTES
            | PREF_MIN_ALIGNMENT_D_BYTES => {
                if bytes != size_of::<u32>() {
                    return 7;
                }
                // SAFETY: the caller passes a live u32 buffer of the size checked above.
                u64::from(unsafe { *value.cast::<u32>() })
            }
            _ => return 7,
        };
        record(Call::PreferenceSetAttribute { attribute, value })
    }

    #[allow(clippy::too_many_arguments)]
    unsafe extern "C" fn heuristic(
        _: Handle,
        _: MatmulDesc,
        a: MatrixLayout,
        b: MatrixLayout,
        _: MatrixLayout,
        _: MatrixLayout,
        _: Preference,
        requested: c_int,
        results: *mut HeuristicResult,
        count: *mut c_int,
    ) -> Status {
        if super::super::ffi::mock::is_capturing() {
            STATE.with(|state| state.borrow_mut().heuristics_during_capture += 1);
        }
        let status = record(Call::Heuristic { requested });
        let rejected = STATE.with(|state| {
            let state = state.borrow();
            if state.rejected_heuristic_shapes.is_empty() {
                return false;
            }
            let &(_, k, n) = state
                .layouts
                .iter()
                .rev()
                .find(|&&(id, _, _)| id == a as usize)
                .unwrap();
            let &(_, _, m) = state
                .layouts
                .iter()
                .rev()
                .find(|&&(id, _, _)| id == b as usize)
                .unwrap();
            state.rejected_heuristic_shapes.contains(&[m, n, k])
        });
        if rejected {
            return 7;
        }
        if status == 0 {
            let (none, custom) = STATE.with(|state| {
                let state = state.borrow();
                (state.no_algorithm, state.heuristic_results.clone())
            });
            if none {
                // SAFETY: mock receives the same valid output pointers as the real library.
                unsafe { *count = 0 };
            } else if let Some(list) = custom {
                let capacity = usize::try_from(requested).unwrap_or(0);
                let n = list.len().min(capacity);
                // SAFETY: caller allocated `results` for `requested` entries.
                unsafe {
                    *count = n as c_int;
                    for (index, item) in list.into_iter().take(n).enumerate() {
                        let slot = &mut *results.add(index);
                        slot.algorithm = Algorithm {
                            data: item.algorithm,
                        };
                        slot.workspace_bytes = item.workspace_bytes;
                        slot.state = item.state;
                    }
                }
            } else {
                // SAFETY: mock receives the same valid output pointers as the real library.
                unsafe {
                    *count = 1;
                    (*results).algorithm.data[0] = ALGORITHM;
                    (*results).workspace_bytes = HEURISTIC_WORKSPACE;
                    (*results).state = 0;
                }
            }
        }
        status
    }

    unsafe extern "C" fn algo_config_set_attribute(
        algo: *mut Algorithm,
        attribute: c_int,
        value: *const c_void,
        bytes: usize,
    ) -> Status {
        if bytes != size_of::<u32>() {
            return 7;
        }
        // SAFETY: the caller passes a live 4-byte scalar and Algorithm pointer.
        let raw = unsafe { *value.cast::<u32>() };
        let status = record(Call::AlgoConfigSetAttribute {
            attribute,
            value: raw,
        });
        if status == 0 {
            // SAFETY: algo is live and uniquely borrowed by the caller.
            unsafe {
                match attribute {
                    ALGO_CONFIG_SPLITK_NUM => (*algo).data[1] = u64::from(raw),
                    ALGO_CONFIG_REDUCTION_SCHEME => (*algo).data[2] = u64::from(raw),
                    _ => return 7,
                }
            }
        }
        status
    }

    #[allow(clippy::too_many_arguments)]
    unsafe extern "C" fn algo_check(
        _: Handle,
        _: MatmulDesc,
        _: MatrixLayout,
        _: MatrixLayout,
        _: MatrixLayout,
        _: MatrixLayout,
        algo: *const Algorithm,
        result: *mut HeuristicResult,
    ) -> Status {
        // SAFETY: algo and result are live pointers supplied by caller.
        let data = unsafe { (*algo).data };
        let status = record(Call::AlgoCheck { algorithm: data });
        if status != 0 {
            return status;
        }
        let (rejected, ws) = STATE.with(|state| {
            let state = state.borrow();
            (
                state.reject_splitk.contains(&(data[1] as i32))
                    || state.reject_algorithms.contains(&data),
                state.algo_check_workspace,
            )
        });
        // SAFETY: result is a valid output pointer; leave result.algorithm zeroed like real cuBLASLt.
        unsafe {
            *result = HeuristicResult::default();
            if rejected {
                (*result).state = STATUS_NOT_SUPPORTED;
                return STATUS_NOT_SUPPORTED;
            }
            (*result).state = 0;
            (*result).workspace_bytes = ws;
        }
        0
    }

    #[allow(clippy::too_many_arguments)]
    unsafe extern "C" fn matmul(
        _: Handle,
        desc: MatmulDesc,
        alpha: *const c_void,
        a: *const c_void,
        a_layout: MatrixLayout,
        b: *const c_void,
        b_layout: MatrixLayout,
        beta: *const c_void,
        c: *const c_void,
        _: MatrixLayout,
        d: *mut c_void,
        d_layout: MatrixLayout,
        algorithm: *const Algorithm,
        workspace: *mut c_void,
        workspace_bytes: usize,
        stream: StreamHandle,
    ) -> Status {
        let is_int8 = STATE.with(|state| {
            state
                .borrow()
                .descs
                .get(&(desc as usize))
                .is_some_and(|&(_, scale)| scale == R_32I)
        });
        // SAFETY: mock receives the same live host scalars and algorithm as the real library.
        let algo_data = unsafe { (*algorithm).data };
        let call = if is_int8 {
            // SAFETY: INT8 descriptors pass host `i32` alpha/beta matching `CUDA_R_32I`.
            let (alpha_i32, beta_i32) = unsafe { (*alpha.cast::<i32>(), *beta.cast::<i32>()) };
            Call::MatmulInt8 {
                a: a as u64,
                b: b as u64,
                c: c as u64,
                d: d as u64,
                a_layout: a_layout as usize,
                b_layout: b_layout as usize,
                d_layout: d_layout as usize,
                alpha: alpha_i32,
                beta: beta_i32,
                algorithm: algo_data[0],
                workspace: workspace as u64,
                workspace_bytes,
                stream: stream as usize,
            }
        } else {
            // SAFETY: BF16/FP32 descriptors pass host `f32` alpha/beta matching `CUDA_R_32F`.
            let (alpha_f32, beta_f32) = unsafe { (*alpha.cast::<f32>(), *beta.cast::<f32>()) };
            Call::Matmul {
                a: a as u64,
                b: b as u64,
                c: c as u64,
                d: d as u64,
                a_layout: a_layout as usize,
                b_layout: b_layout as usize,
                d_layout: d_layout as usize,
                alpha: alpha_f32,
                beta: beta_f32,
                algorithm: algo_data[0],
                workspace: workspace as u64,
                workspace_bytes,
                stream: stream as usize,
            }
        };
        let status = record(call);
        STATE.with(|state| {
            let mut state = state.borrow_mut();
            state.matmul_algorithms.push(algo_data);
            if status != 0 {
                status
            } else if state.fail_matmul_algorithms.contains(&algo_data) {
                7
            } else {
                0
            }
        })
    }

    pub(crate) fn library() -> Rc<CublasLt> {
        library_with_layout_api(Some(layout_set_attribute))
    }

    pub(crate) fn library_without_layout_api() -> Rc<CublasLt> {
        library_with_layout_api(None)
    }

    fn library_with_layout_api(layout_set_attribute: Option<SetAttribute>) -> Rc<CublasLt> {
        CublasLt::from_api(CublasLtApi {
            create,
            destroy,
            status_name,
            status_string,
            get_version: Some(get_version),
            desc_create,
            desc_destroy,
            desc_set_attribute,
            layout_create,
            layout_destroy,
            layout_set_attribute,
            preference_create,
            preference_destroy,
            preference_set_attribute,
            heuristic,
            matmul,
            algo_config_set_attribute: Some(algo_config_set_attribute),
            algo_check: Some(algo_check),
        })
    }

    pub(crate) fn library_without_splitk_api() -> Rc<CublasLt> {
        CublasLt::from_api(CublasLtApi {
            create,
            destroy,
            status_name,
            status_string,
            get_version: Some(get_version),
            desc_create,
            desc_destroy,
            desc_set_attribute,
            layout_create,
            layout_destroy,
            layout_set_attribute: Some(layout_set_attribute),
            preference_create,
            preference_destroy,
            preference_set_attribute,
            heuristic,
            matmul,
            algo_config_set_attribute: None,
            algo_check: None,
        })
    }

    pub(crate) fn library_without_version_api() -> Rc<CublasLt> {
        CublasLt::from_api(CublasLtApi {
            create,
            destroy,
            status_name,
            status_string,
            get_version: None,
            desc_create,
            desc_destroy,
            desc_set_attribute,
            layout_create,
            layout_destroy,
            layout_set_attribute: Some(layout_set_attribute),
            preference_create,
            preference_destroy,
            preference_set_attribute,
            heuristic,
            matmul,
            algo_config_set_attribute: Some(algo_config_set_attribute),
            algo_check: Some(algo_check),
        })
    }
}
