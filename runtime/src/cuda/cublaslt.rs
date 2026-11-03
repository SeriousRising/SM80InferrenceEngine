use std::ffi::{CStr, c_char, c_int, c_void};
use std::path::Path;
use std::ptr;
use std::rc::Rc;

use super::ffi::{DevicePointer, DynamicLibrary, StreamHandle};
use super::tuning::{CublasAlgorithm, REDUCTION_COMPUTE_TYPE, REDUCTION_NONE};
use super::{CudaError, Result};

pub(crate) type Handle = *mut c_void;
type Status = c_int;
type MatmulDesc = *mut c_void;
type MatrixLayout = *mut c_void;
type Preference = *mut c_void;

// Values from cublas_api.h, cublasLt.h and library_types.h (CUDA 12.8 and 13.x agree).
pub(crate) const COMPUTE_32F: c_int = 68;
pub(crate) const R_32F: c_int = 0;
pub(crate) const R_16BF: c_int = 14;
pub(crate) const OP_N: i32 = 0;
pub(crate) const OP_T: i32 = 1;
pub(crate) const DESC_TRANSA: c_int = 3;
pub(crate) const DESC_TRANSB: c_int = 4;
pub(crate) const PREF_MAX_WORKSPACE_BYTES: c_int = 1;
const PREF_REDUCTION_SCHEME_MASK: c_int = 3;
const ALGO_CONFIG_ID: c_int = 0;
const ALGO_CONFIG_TILE_ID: c_int = 1;
const ALGO_CONFIG_SPLITK_NUM: c_int = 2;
const ALGO_CONFIG_REDUCTION_SCHEME: c_int = 3;
const ALGO_CONFIG_STAGES_ID: c_int = 6;
const STATUS_NOT_SUPPORTED: Status = 15;

/// Default names searched through the dynamic loader (LD_LIBRARY_PATH, ld.so.cache).
pub(crate) const DEFAULT_LIBRARIES: [&str; 3] =
    ["libcublasLt.so.13", "libcublasLt.so.12", "libcublasLt.so"];

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct Algorithm {
    data: [u64; 8],
}

impl Algorithm {
    fn from_bytes(bytes: &[u8; 64]) -> Self {
        let mut data = [0; 8];
        for (word, chunk) in data.iter_mut().zip(bytes.as_chunks::<8>().0) {
            *word = u64::from_ne_bytes(*chunk);
        }
        Self { data }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct HeuristicResult {
    algorithm: Algorithm,
    workspace_bytes: usize,
    state: Status,
    waves_count: f32,
    reserved: [c_int; 4],
}

// cublasLtMatmulHeuristicResult_t is 96 bytes; a mismatch would corrupt the heuristic's output.
const _: () = assert!(size_of::<HeuristicResult>() == 96);

type Create = unsafe extern "C" fn(*mut Handle) -> Status;
type Destroy = unsafe extern "C" fn(Handle) -> Status;
type StatusText = unsafe extern "C" fn(Status) -> *const c_char;
type GetVersion = unsafe extern "C" fn(*mut usize) -> Status;
type DescCreate = unsafe extern "C" fn(*mut MatmulDesc, c_int, c_int) -> Status;
type DescDestroy = unsafe extern "C" fn(MatmulDesc) -> Status;
type SetAttribute = unsafe extern "C" fn(*mut c_void, c_int, *const c_void, usize) -> Status;
type LayoutCreate = unsafe extern "C" fn(*mut MatrixLayout, c_int, u64, u64, i64) -> Status;
type LayoutDestroy = unsafe extern "C" fn(MatrixLayout) -> Status;
type PreferenceCreate = unsafe extern "C" fn(*mut Preference) -> Status;
type PreferenceDestroy = unsafe extern "C" fn(Preference) -> Status;
type AlgoConfigGetAttribute =
    unsafe extern "C" fn(*const Algorithm, c_int, *mut c_void, usize, *mut usize) -> Status;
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
    get_version: GetVersion,
    desc_create: DescCreate,
    desc_destroy: DescDestroy,
    desc_set_attribute: SetAttribute,
    layout_create: LayoutCreate,
    layout_destroy: LayoutDestroy,
    preference_create: PreferenceCreate,
    preference_destroy: PreferenceDestroy,
    preference_set_attribute: SetAttribute,
    algo_config_get_attribute: AlgoConfigGetAttribute,
    algo_check: AlgoCheck,
    heuristic: Heuristic,
    matmul: Matmul,
}

pub(crate) struct CublasLt {
    api: CublasLtApi,
}

/// Descriptors and the heuristic's algorithm for one row-major `Y[M,N] = X[M,K] W[N,K]^T` shape.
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

    pub(crate) fn use_candidate(&mut self, candidate: &CublasAlgorithm) {
        self.algorithm = Algorithm::from_bytes(&candidate.bytes);
        self.workspace_bytes = candidate.workspace_bytes;
    }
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
        macro_rules! symbols {
            ($($field:ident = $name:literal),+ $(,)?) => {
                CublasLtApi { $($field: library.symbol($name, $name)?),+ }
            };
        }
        let api = symbols! {
            create = "cublasLtCreate",
            destroy = "cublasLtDestroy",
            status_name = "cublasLtGetStatusName",
            status_string = "cublasLtGetStatusString",
            get_version = "cublasLtGetVersion",
            desc_create = "cublasLtMatmulDescCreate",
            desc_destroy = "cublasLtMatmulDescDestroy",
            desc_set_attribute = "cublasLtMatmulDescSetAttribute",
            layout_create = "cublasLtMatrixLayoutCreate",
            layout_destroy = "cublasLtMatrixLayoutDestroy",
            preference_create = "cublasLtMatmulPreferenceCreate",
            preference_destroy = "cublasLtMatmulPreferenceDestroy",
            preference_set_attribute = "cublasLtMatmulPreferenceSetAttribute",
            algo_config_get_attribute = "cublasLtMatmulAlgoConfigGetAttribute",
            algo_check = "cublasLtMatmulAlgoCheck",
            heuristic = "cublasLtMatmulAlgoGetHeuristic",
            matmul = "cublasLtMatmul",
        };
        Ok(Rc::new(Self { api }))
    }

    #[cfg(test)]
    pub(crate) fn from_api(api: CublasLtApi) -> Rc<Self> {
        Rc::new(Self { api })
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

    pub(crate) fn version(&self) -> Result<u64> {
        let mut version = 0;
        self.check(
            unsafe { (self.api.get_version)(&mut version) },
            "cublasLtGetVersion",
        )?;
        u64::try_from(version)
            .map_err(|_| CudaError::Tuning("cuBLASLt version overflow".to_owned()))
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
        let mut plan = self.descriptors(m, n, k)?;
        let result = self.fill_plan(&mut plan, handle, workspace_limit);
        if let Err(error) = result {
            let _ = self.destroy_plan(&plan);
            return Err(error);
        }
        Ok(plan)
    }

    pub(crate) fn plan_tuned(
        &self,
        handle: Handle,
        m: u32,
        n: u32,
        k: u32,
        tuned: &CublasAlgorithm,
        workspace_limit: usize,
    ) -> Result<Plan> {
        let mut plan = self.descriptors(m, n, k)?;
        let workspace_bytes = match self.validate_tuned(handle, &plan, tuned, workspace_limit) {
            Ok(workspace_bytes) => workspace_bytes,
            Err(error) => {
                let _ = self.destroy_plan(&plan);
                return Err(error);
            }
        };
        plan.algorithm = Algorithm::from_bytes(&tuned.bytes);
        plan.workspace_bytes = workspace_bytes;
        Ok(plan)
    }

    pub(crate) fn candidates(
        &self,
        handle: Handle,
        m: u32,
        n: u32,
        k: u32,
        workspace_limit: usize,
    ) -> Result<(Plan, Vec<CublasAlgorithm>)> {
        let plan = self.descriptors(m, n, k)?;
        let result = self.query_candidates(handle, &plan, workspace_limit);
        match result {
            Ok(candidates) => Ok((plan, candidates)),
            Err(error) => {
                let _ = self.destroy_plan(&plan);
                Err(error)
            }
        }
    }

    fn descriptors(&self, m: u32, n: u32, k: u32) -> Result<Plan> {
        let mut plan = Plan::EMPTY;
        let result = self.fill_descriptors(&mut plan, m, n, k);
        if let Err(error) = result {
            let _ = self.destroy_plan(&plan);
            return Err(error);
        }
        Ok(plan)
    }

    fn fill_descriptors(&self, plan: &mut Plan, m: u32, n: u32, k: u32) -> Result<()> {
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
        for (layout, rows, cols, ld) in [
            (&mut plan.weight, k, n, k),
            (&mut plan.input, k, m, k),
            (&mut plan.output, n, m, n),
        ] {
            // SAFETY: output pointer is valid; dimensions are nonzero and ld >= rows.
            self.check(
                unsafe { (self.api.layout_create)(layout, R_16BF, rows, cols, ld as i64) },
                "cublasLtMatrixLayoutCreate",
            )?;
        }
        Ok(())
    }

    fn fill_plan(&self, plan: &mut Plan, handle: Handle, workspace_limit: usize) -> Result<()> {
        let mut preference = ptr::null_mut();
        // SAFETY: output pointer is valid.
        self.check(
            unsafe { (self.api.preference_create)(&mut preference) },
            "cublasLtMatmulPreferenceCreate",
        )?;
        let selected = self.select(plan, handle, preference, workspace_limit as u64);
        // SAFETY: the preference was created above and is not used after this call.
        let destroyed = self.check(
            unsafe { (self.api.preference_destroy)(preference) },
            "cublasLtMatmulPreferenceDestroy",
        );
        selected.and(destroyed)
    }

    fn query_candidates(
        &self,
        handle: Handle,
        plan: &Plan,
        workspace_limit: usize,
    ) -> Result<Vec<CublasAlgorithm>> {
        let mut preference = ptr::null_mut();
        self.check(
            unsafe { (self.api.preference_create)(&mut preference) },
            "cublasLtMatmulPreferenceCreate",
        )?;
        let result = (|| {
            let workspace_limit_u64 = workspace_limit as u64;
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
            let reduction_mask = REDUCTION_COMPUTE_TYPE;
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
            let mut results = vec![HeuristicResult::default(); 32];
            let mut count = 0;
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
                        results.len() as c_int,
                        results.as_mut_ptr(),
                        &mut count,
                    )
                },
                "cublasLtMatmulAlgoGetHeuristic",
            )?;
            if count < 1 {
                self.check(STATUS_NOT_SUPPORTED, "cublasLtMatmulAlgoGetHeuristic")?;
            }
            let mut candidates = Vec::new();
            for (heuristic_index, result) in results.iter().take(count as usize).enumerate() {
                if result.state != 0 || result.workspace_bytes > workspace_limit {
                    continue;
                }
                let candidate = self.algorithm_metadata(result, heuristic_index as u32)?;
                if matches!(
                    candidate.reduction_scheme,
                    REDUCTION_NONE | REDUCTION_COMPUTE_TYPE
                ) {
                    candidates.push(candidate);
                }
            }
            if candidates.is_empty() {
                self.check(STATUS_NOT_SUPPORTED, "cublasLtMatmulAlgoGetHeuristic")?;
            }
            Ok(candidates)
        })();
        let destroyed = self.check(
            unsafe { (self.api.preference_destroy)(preference) },
            "cublasLtMatmulPreferenceDestroy",
        );
        let candidates = result?;
        destroyed?;
        Ok(candidates)
    }

    fn algorithm_metadata(
        &self,
        result: &HeuristicResult,
        heuristic_index: u32,
    ) -> Result<CublasAlgorithm> {
        let bytes = result
            .algorithm
            .data
            .iter()
            .flat_map(|word| word.to_ne_bytes())
            .collect::<Vec<_>>()
            .try_into()
            .expect("eight u64 words are 64 bytes");
        Ok(CublasAlgorithm {
            bytes,
            heuristic_index,
            id: self.algorithm_config(&result.algorithm, ALGO_CONFIG_ID)?,
            tile_id: self.algorithm_config(&result.algorithm, ALGO_CONFIG_TILE_ID)?,
            stages_id: self.algorithm_config(&result.algorithm, ALGO_CONFIG_STAGES_ID)?,
            split_k: self.algorithm_config(&result.algorithm, ALGO_CONFIG_SPLITK_NUM)?,
            reduction_scheme: self
                .algorithm_config(&result.algorithm, ALGO_CONFIG_REDUCTION_SCHEME)?,
            workspace_bytes: result.workspace_bytes,
        })
    }

    fn algorithm_config<T: Copy + Default>(
        &self,
        algorithm: &Algorithm,
        attribute: c_int,
    ) -> Result<T> {
        let mut value = T::default();
        let mut written = 0;
        self.check(
            unsafe {
                (self.api.algo_config_get_attribute)(
                    algorithm,
                    attribute,
                    (&mut value as *mut T).cast(),
                    size_of::<T>(),
                    &mut written,
                )
            },
            "cublasLtMatmulAlgoConfigGetAttribute",
        )?;
        if written != size_of::<T>() {
            return Err(CudaError::Tuning(format!(
                "cuBLASLt returned {written} bytes for algorithm attribute {attribute}, expected {}",
                size_of::<T>()
            )));
        }
        Ok(value)
    }

    fn validate_tuned(
        &self,
        handle: Handle,
        plan: &Plan,
        tuned: &CublasAlgorithm,
        workspace_limit: usize,
    ) -> Result<usize> {
        let algorithm = Algorithm::from_bytes(&tuned.bytes);
        let mut result = HeuristicResult {
            algorithm,
            ..HeuristicResult::default()
        };
        self.check(
            unsafe {
                (self.api.algo_check)(
                    handle,
                    plan.desc,
                    plan.weight,
                    plan.input,
                    plan.output,
                    plan.output,
                    &algorithm,
                    &mut result,
                )
            },
            "cublasLtMatmulAlgoCheck",
        )?;
        self.check(result.state, "cublasLtMatmulAlgoCheck")?;
        if result.workspace_bytes > workspace_limit {
            return Err(CudaError::InvalidLength {
                what: "cuBLASLt workspace",
                expected: result.workspace_bytes,
                actual: workspace_limit,
            });
        }
        let actual = self.algorithm_metadata(&result, tuned.heuristic_index)?;
        let mut expected = tuned.clone();
        expected.workspace_bytes = actual.workspace_bytes;
        if actual != expected {
            return Err(CudaError::Tuning(format!(
                "algorithm metadata changed since it was measured (expected {tuned:?}, got {actual:?})"
            )));
        }
        Ok(actual.workspace_bytes)
    }

    fn select(
        &self,
        plan: &mut Plan,
        handle: Handle,
        preference: Preference,
        workspace_limit: u64,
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
        let mut result = HeuristicResult {
            algorithm: Algorithm::default(),
            workspace_bytes: 0,
            state: 0,
            waves_count: 0.0,
            reserved: [0; 4],
        };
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

    pub(crate) fn destroy_plan(&self, plan: &Plan) -> Result<()> {
        let mut first = Ok(());
        for layout in [plan.weight, plan.input, plan.output] {
            if !layout.is_null() {
                // SAFETY: each layout was created once by fill_plan and is destroyed once here.
                let result = self.check(
                    unsafe { (self.api.layout_destroy)(layout) },
                    "cublasLtMatrixLayoutDestroy",
                );
                first = first.and(result);
            }
        }
        if !plan.desc.is_null() {
            // SAFETY: the descriptor was created once by fill_plan and is destroyed once here.
            let result = self.check(
                unsafe { (self.api.desc_destroy)(plan.desc) },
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
    use std::collections::HashMap;

    #[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
    pub(crate) enum Operation {
        Create,
        Destroy,
        DescCreate,
        DescDestroy,
        DescSetAttribute,
        LayoutCreate,
        LayoutDestroy,
        PreferenceCreate,
        PreferenceDestroy,
        PreferenceSetAttribute,
        AlgoConfigGetAttribute,
        AlgoCheck,
        Heuristic,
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
        LayoutDestroy,
        PreferenceCreate,
        PreferenceDestroy,
        PreferenceSetAttribute {
            attribute: i32,
            value: u64,
        },
        AlgoConfigGetAttribute {
            attribute: i32,
            value: u32,
        },
        AlgoCheck {
            algorithm: u64,
        },
        Heuristic {
            requested: i32,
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
                Self::PreferenceCreate => Operation::PreferenceCreate,
                Self::PreferenceDestroy => Operation::PreferenceDestroy,
                Self::PreferenceSetAttribute { .. } => Operation::PreferenceSetAttribute,
                Self::AlgoConfigGetAttribute { .. } => Operation::AlgoConfigGetAttribute,
                Self::AlgoCheck { .. } => Operation::AlgoCheck,
                Self::Heuristic { .. } => Operation::Heuristic,
                Self::Matmul { .. } => Operation::Matmul,
            }
        }
    }

    pub(crate) const ALGORITHM: u64 = 0xA160;
    pub(crate) const HEURISTIC_WORKSPACE: usize = 4096;
    pub(crate) const VERSION: u64 = 130800;

    #[derive(Default)]
    struct State {
        calls: Vec<Call>,
        failures: HashMap<Operation, Status>,
        no_algorithm: bool,
        algo_check_workspace: Option<usize>,
        next_handle: usize,
        layouts: Vec<usize>,
        matmul_event_records: Vec<usize>,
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
        STATE.with(|state| state.borrow_mut().calls.clear());
    }

    /// Layout handles in creation order, to identify which descriptor each matmul operand used.
    pub(crate) fn layouts() -> Vec<usize> {
        STATE.with(|state| state.borrow().layouts.clone())
    }

    pub(crate) fn matmul_event_records() -> Vec<usize> {
        STATE.with(|state| state.borrow().matmul_event_records.clone())
    }

    pub(crate) fn fail_once(operation: Operation) {
        STATE.with(|state| {
            state.borrow_mut().failures.insert(operation, 7);
        });
    }

    pub(crate) fn return_no_algorithm() {
        STATE.with(|state| state.borrow_mut().no_algorithm = true);
    }

    pub(crate) fn set_algo_check_workspace(bytes: usize) {
        STATE.with(|state| state.borrow_mut().algo_check_workspace = Some(bytes));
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

    unsafe extern "C" fn get_version(version: *mut usize) -> Status {
        // SAFETY: the caller supplies a live version output pointer.
        unsafe { *version = VERSION as usize };
        0
    }

    unsafe extern "C" fn desc_create(
        output: *mut MatmulDesc,
        compute: c_int,
        scale: c_int,
    ) -> Status {
        let status = record(Call::DescCreate { compute, scale });
        if status == 0 {
            // SAFETY: mock receives the same valid output pointer as the real library.
            unsafe { *output = handle() };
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
            STATE.with(|state| state.borrow_mut().layouts.push(layout as usize));
            // SAFETY: mock receives the same valid output pointer as the real library.
            unsafe { *output = layout };
        }
        status
    }

    unsafe extern "C" fn layout_destroy(_: MatrixLayout) -> Status {
        record(Call::LayoutDestroy)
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
        // SAFETY: the caller passes a live buffer of the size checked here.
        let value = unsafe {
            match bytes {
                4 => u64::from(*value.cast::<u32>()),
                8 => *value.cast::<u64>(),
                _ => return 7,
            }
        };
        record(Call::PreferenceSetAttribute { attribute, value })
    }

    unsafe extern "C" fn algo_config_get_attribute(
        algorithm: *const Algorithm,
        attribute: c_int,
        output: *mut c_void,
        bytes: usize,
        written: *mut usize,
    ) -> Status {
        if bytes != size_of::<u32>() {
            return 7;
        }
        // SAFETY: the caller passes a live algorithm and 32-bit output buffer.
        let index = unsafe { (*algorithm).data[0] - ALGORITHM };
        let value = match attribute {
            ALGO_CONFIG_ID => ALGORITHM as u32 + index as u32,
            ALGO_CONFIG_TILE_ID => 0x10 + index as u32,
            ALGO_CONFIG_STAGES_ID => 0x20 + index as u32,
            ALGO_CONFIG_SPLITK_NUM => {
                if index == 1 {
                    4
                } else {
                    1
                }
            }
            ALGO_CONFIG_REDUCTION_SCHEME => match index {
                1 => REDUCTION_COMPUTE_TYPE,
                2 => 1,
                _ => REDUCTION_NONE,
            },
            _ => return 7,
        };
        // SAFETY: output and written have the sizes required by the real API.
        unsafe {
            *output.cast::<u32>() = value;
            *written = size_of::<u32>();
        }
        record(Call::AlgoConfigGetAttribute { attribute, value })
    }

    #[allow(clippy::too_many_arguments)]
    unsafe extern "C" fn algo_check(
        _: Handle,
        _: MatmulDesc,
        _: MatrixLayout,
        _: MatrixLayout,
        _: MatrixLayout,
        _: MatrixLayout,
        algorithm: *const Algorithm,
        result: *mut HeuristicResult,
    ) -> Status {
        // SAFETY: the caller passes a live algorithm and result buffer.
        let algorithm_value = unsafe { (*algorithm).data[0] };
        let status = record(Call::AlgoCheck {
            algorithm: algorithm_value,
        });
        if status == 0 {
            let workspace = STATE.with(|state| {
                state
                    .borrow()
                    .algo_check_workspace
                    .unwrap_or(HEURISTIC_WORKSPACE)
            });
            // SAFETY: result is a valid output pointer and its algo field is left unchanged.
            unsafe {
                (*result).workspace_bytes = workspace;
                (*result).state = 0;
            }
        }
        status
    }

    #[allow(clippy::too_many_arguments)]
    unsafe extern "C" fn heuristic(
        _: Handle,
        _: MatmulDesc,
        _: MatrixLayout,
        _: MatrixLayout,
        _: MatrixLayout,
        _: MatrixLayout,
        _: Preference,
        requested: c_int,
        results: *mut HeuristicResult,
        count: *mut c_int,
    ) -> Status {
        let status = record(Call::Heuristic { requested });
        if status == 0 {
            let none = STATE.with(|state| state.borrow().no_algorithm);
            // SAFETY: mock receives the same valid output pointers as the real library.
            unsafe {
                let returned = if none { 0 } else { requested.min(3) };
                *count = returned;
                for index in 0..returned as usize {
                    let result = &mut *results.add(index);
                    result.algorithm.data[0] = ALGORITHM + index as u64;
                    result.workspace_bytes = HEURISTIC_WORKSPACE;
                    result.state = 0;
                }
            }
        }
        status
    }

    #[allow(clippy::too_many_arguments)]
    unsafe extern "C" fn matmul(
        _: Handle,
        _: MatmulDesc,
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
        // SAFETY: mock receives the same live host scalars and algorithm as the real library.
        let (alpha, beta, algorithm) = unsafe {
            (
                *alpha.cast::<f32>(),
                *beta.cast::<f32>(),
                (*algorithm).data[0],
            )
        };
        let event_records = crate::cuda::ffi::mock::calls()
            .iter()
            .filter(|operation| **operation == crate::cuda::ffi::mock::Operation::EventRecord)
            .count();
        STATE.with(|state| {
            state.borrow_mut().matmul_event_records.push(event_records);
        });
        record(Call::Matmul {
            a: a as u64,
            b: b as u64,
            c: c as u64,
            d: d as u64,
            a_layout: a_layout as usize,
            b_layout: b_layout as usize,
            d_layout: d_layout as usize,
            alpha,
            beta,
            algorithm,
            workspace: workspace as u64,
            workspace_bytes,
            stream: stream as usize,
        })
    }

    pub(crate) fn library() -> Rc<CublasLt> {
        CublasLt::from_api(CublasLtApi {
            create,
            destroy,
            status_name,
            status_string,
            get_version,
            desc_create,
            desc_destroy,
            desc_set_attribute,
            layout_create,
            layout_destroy,
            preference_create,
            preference_destroy,
            preference_set_attribute,
            algo_config_get_attribute,
            algo_check,
            heuristic,
            matmul,
        })
    }
}
