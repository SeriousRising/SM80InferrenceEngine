use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::io::Write;
use std::marker::PhantomData;
use std::path::Path;
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::{Value, json};

use super::cublaslt::{
    Algorithm, BatchedShape, Candidate, CublasLt, Handle, INT8_MIN_ALIGNMENT_BYTES,
    INT8_PREF_ALIGNMENT_BYTES, Int8GemmPlan, Plan, STRIDED_BATCH_ALIGNMENT_BYTES,
};
use super::{CaptureStatus, Context, CudaError, DeviceBuffer, Resource, Result, Stream};

static ATOMIC_WRITE_COUNTER: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy, Debug)]
pub(super) struct StridedBytes {
    pub(super) base: u64,
    pub(super) stride: u64,
    pub(super) len: u64,
    pub(super) count: u64,
}

impl StridedBytes {
    fn end(self) -> u128 {
        u128::from(self.base)
            + u128::from(self.count - 1) * u128::from(self.stride)
            + u128::from(self.len)
    }
}

pub(super) fn strided_intervals_overlap(mut a: StridedBytes, mut b: StridedBytes) -> bool {
    if a.count == 0 || b.count == 0 {
        return false;
    }
    if a.stride == 0 {
        a.count = 1;
    }
    if b.stride == 0 {
        b.count = 1;
    }
    let a_end = a.end();
    let b_end = b.end();
    if u128::from(a.base) >= b_end || u128::from(b.base) >= a_end {
        return false;
    }
    if a.count == 1 {
        return b.count == 1 || single_interval_overlap(a, b);
    }
    if b.count == 1 {
        return single_interval_overlap(b, a);
    }
    if a.stride == b.stride {
        let stride = i128::from(a.stride);
        let delta = i128::from(a.base) - i128::from(b.base);
        let closest = (-delta).div_euclid(stride);
        let min_index = 1 - i128::from(b.count);
        let max_index = i128::from(a.count) - 1;
        return [closest, closest + 1].into_iter().any(|index| {
            let distance = delta + index.clamp(min_index, max_index) * stride;
            -i128::from(a.len) < distance && distance < i128::from(b.len)
        });
    }

    // Count b starts before a ends, then exclude b intervals that end before or at a starts.
    count_start_pairs(a, a.len - 1, b, 0) > count_start_pairs(a, 0, b, b.len)
}

fn single_interval_overlap(single: StridedBytes, series: StridedBytes) -> bool {
    let base = u128::from(series.base);
    let stride = u128::from(series.stride);
    let first_end = base + u128::from(series.len);
    let start = u128::from(single.base);
    let index = if start < first_end {
        0
    } else {
        (start - first_end) / stride + 1
    };
    index < u128::from(series.count) && base + index * stride < single.end()
}

// Count pairs of shifted starts with b_start <= a_start.
fn count_start_pairs(a: StridedBytes, a_shift: u64, b: StridedBytes, b_shift: u64) -> u128 {
    let a_base = u128::from(a.base) + u128::from(a_shift);
    let b_base = u128::from(b.base) + u128::from(b_shift);
    let a_stride = u128::from(a.stride);
    let b_stride = u128::from(b.stride);
    let a_count = u128::from(a.count);
    let b_count = u128::from(b.count);
    let first_a_at_or_after = |address: u128| {
        address
            .saturating_sub(a_base)
            .div_ceil(a_stride)
            .min(a_count)
    };
    let first = first_a_at_or_after(b_base);
    let full = first_a_at_or_after(b_base + (b_count - 1) * b_stride);
    let middle_count = full - first;
    let full_pairs = (a_count - full) * b_count;
    if middle_count == 0 {
        return full_pairs;
    }

    let offset = a_base + first * a_stride - b_base;
    full_pairs + middle_count + floor_sum(middle_count, b_stride, a_stride, offset)
}

// Sum floor((slope * i + offset) / divisor) for 0 <= i < count by Euclidean reduction.
fn floor_sum(mut count: u128, mut divisor: u128, mut slope: u128, mut offset: u128) -> u128 {
    let mut sum = 0;
    loop {
        sum += count * (count - 1) / 2 * (slope / divisor);
        sum += count * (offset / divisor);
        slope %= divisor;
        offset %= divisor;
        let top = slope * count + offset;
        if top < divisor {
            return sum;
        }
        count = top / divisor;
        offset = top % divisor;
        std::mem::swap(&mut slope, &mut divisor);
    }
}

/// Static cuBLASLt tuning table format identifier (`--cublaslt-tuning` / `--save-cublaslt-tuning`).
pub const CUBLASLT_TUNING_FORMAT: &str = "sm80-cublaslt-tuning/v1";
/// Fixed matmul descriptor configuration encoded by [`Blas::gemm_bf16`]:
/// `COMPUTE_32F`, `R_32F` scale, `R_16BF` operands, `OP_T`/`OP_N`.
pub const CUBLASLT_COMPUTE_MODE: &str = "bf16_f32acc_tn";

/// Startup autotuning bounds (Unit P23): fast, bounded search executed ONCE before `/health`.
const STARTUP_AUTOTUNE_MAX_CANDIDATES: usize = 16;
const STARTUP_AUTOTUNE_WARMUP: usize = 2;
const STARTUP_AUTOTUNE_ITERS: usize = 5;
/// Huge shapes (e.g. `lm_head`, `n >= 65536`) trim candidates and iters further.
const STARTUP_AUTOTUNE_HUGE_N: u32 = 65_536;
const STARTUP_AUTOTUNE_HUGE_MAX_CANDIDATES: usize = 8;
const STARTUP_AUTOTUNE_HUGE_WARMUP: usize = 1;
const STARTUP_AUTOTUNE_HUGE_ITERS: usize = 3;

/// Timing and algorithm summary returned by [`Blas::autotune_shape`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AutotuneRecord {
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub algorithm: [u64; 8],
    pub workspace_bytes: usize,
    pub tested_candidates: usize,
    pub heuristic_us: f64,
    pub best_us: f64,
    pub best_index: usize,
    pub speedup: f64,
}

/// One serialized cuBLASLt algorithm entry with compatibility metadata.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CublasLtAlgoEntry {
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub compute_mode: String,
    pub cublaslt_version: u64,
    pub sm_major: i32,
    pub sm_minor: i32,
    /// Streaming multiprocessor count of the GPU where this algorithm was tuned.
    /// `None` denotes legacy pre-A100 CMP 170HX (74-SM) tuning tables.
    pub sm_count: Option<u32>,
    pub algo_data: [u64; 8],
    pub workspace_bytes: usize,
}

/// Static JSON table of pre-tuned cuBLASLt BF16 GEMM algorithms (`--cublaslt-tuning`).
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct CublasLtTuning {
    pub entries: Vec<CublasLtAlgoEntry>,
}

/// Outcome of loading a [`CublasLtTuning`] table into [`Blas`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct CublasLtLoadReport {
    pub loaded: usize,
    pub skipped_metadata: usize,
    pub skipped_check: usize,
}

impl CublasLtTuning {
    pub fn parse(text: &str) -> std::result::Result<Self, String> {
        let root: Value = serde_json::from_str(text).map_err(|source| source.to_string())?;
        if root.get("format").and_then(Value::as_str) != Some(CUBLASLT_TUNING_FORMAT) {
            return Err(format!(
                "unsupported cuBLASLt tuning table format (expected {CUBLASLT_TUNING_FORMAT:?})"
            ));
        }
        let raw_entries = root
            .get("entries")
            .and_then(Value::as_array)
            .ok_or_else(|| "entries must be an array".to_owned())?;
        let mut entries = Vec::with_capacity(raw_entries.len());
        for (idx, entry) in raw_entries.iter().enumerate() {
            let positive_u32 = |key: &str| {
                entry
                    .get(key)
                    .and_then(Value::as_u64)
                    .and_then(|value| u32::try_from(value).ok())
                    .filter(|value| *value > 0)
                    .ok_or_else(|| format!("entry[{idx}].{key} must be a positive u32"))
            };
            let i32_field = |key: &str| {
                entry
                    .get(key)
                    .and_then(Value::as_i64)
                    .and_then(|value| i32::try_from(value).ok())
                    .ok_or_else(|| format!("entry[{idx}].{key} must be an i32"))
            };
            let m = positive_u32("m")?;
            let n = positive_u32("n")?;
            let k = positive_u32("k")?;
            let compute_mode = entry
                .get("compute_mode")
                .and_then(Value::as_str)
                .filter(|value| !value.is_empty())
                .ok_or_else(|| format!("entry[{idx}].compute_mode must be a nonempty string"))?
                .to_owned();
            let cublaslt_version = entry
                .get("cublaslt_version")
                .and_then(Value::as_u64)
                .ok_or_else(|| format!("entry[{idx}].cublaslt_version must be a u64"))?;
            let sm_major = i32_field("sm_major")?;
            let sm_minor = i32_field("sm_minor")?;
            let sm_count = match entry.get("sm_count") {
                Some(Value::Null) | None => None,
                Some(value) => Some(
                    value
                        .as_u64()
                        .and_then(|v| u32::try_from(v).ok())
                        .filter(|v| *v > 0)
                        .ok_or_else(|| format!("entry[{idx}].sm_count must be a positive u32"))?,
                ),
            };
            let raw_algo = entry
                .get("algo_data")
                .and_then(Value::as_array)
                .filter(|arr| arr.len() == 8)
                .ok_or_else(|| format!("entry[{idx}].algo_data must be an array of 8 u64s"))?;
            let mut algo_data = [0_u64; 8];
            for (word_idx, word) in raw_algo.iter().enumerate() {
                algo_data[word_idx] = word.as_u64().ok_or_else(|| {
                    format!("entry[{idx}].algo_data[{word_idx}] must be an unsigned 64-bit integer")
                })?;
            }
            let workspace_bytes = match entry.get("workspace_bytes") {
                Some(value) => value
                    .as_u64()
                    .and_then(|v| usize::try_from(v).ok())
                    .ok_or_else(|| format!("entry[{idx}].workspace_bytes must be a usize"))?,
                None => 0,
            };
            entries.push(CublasLtAlgoEntry {
                m,
                n,
                k,
                compute_mode,
                cublaslt_version,
                sm_major,
                sm_minor,
                sm_count,
                algo_data,
                workspace_bytes,
            });
        }
        Ok(Self { entries })
    }

    pub fn to_json(&self) -> String {
        let value = json!({
            "format": CUBLASLT_TUNING_FORMAT,
            "entries": self.entries.iter().map(|entry| {
                let mut obj = json!({
                    "m": entry.m,
                    "n": entry.n,
                    "k": entry.k,
                    "compute_mode": entry.compute_mode,
                    "cublaslt_version": entry.cublaslt_version,
                    "sm_major": entry.sm_major,
                    "sm_minor": entry.sm_minor,
                    "algo_data": entry.algo_data,
                    "workspace_bytes": entry.workspace_bytes,
                });
                if let Some(sc) = entry.sm_count {
                    obj["sm_count"] = json!(sc);
                }
                obj
            }).collect::<Vec<_>>(),
        });
        serde_json::to_string_pretty(&value).expect("JSON values serialize") + "\n"
    }

    /// Atomically writes the serialized tuning table to `path` via a sibling temporary file and
    /// rename, cleaning up the temporary file if any step fails.
    pub fn write_atomic(&self, path: &Path) -> std::io::Result<()> {
        let parent = path
            .parent()
            .filter(|dir| !dir.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let seq = ATOMIC_WRITE_COUNTER.fetch_add(1, Ordering::Relaxed);
        let tmp_path = parent.join(format!(".cublaslt-tuning.{}.{seq}.tmp", std::process::id()));
        let json_text = self.to_json();
        let result = (|| -> std::io::Result<()> {
            let mut file = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&tmp_path)?;
            file.write_all(json_text.as_bytes())?;
            file.sync_all()?;
            drop(file);
            std::fs::rename(&tmp_path, path)?;
            Ok(())
        })();
        if result.is_err() {
            let _ = std::fs::remove_file(&tmp_path);
        }
        result
    }

    /// Merges entries from `other`, deduplicating by `(m, n, k)` (keeping later entries) and
    /// sorting deterministically by `(m, n, k)`.
    pub fn merge(&mut self, other: Self) {
        let mut by_shape: BTreeMap<[u32; 3], CublasLtAlgoEntry> = BTreeMap::new();
        for entry in self.entries.drain(..).chain(other.entries) {
            by_shape.insert([entry.m, entry.n, entry.k], entry);
        }
        self.entries = by_shape.into_values().collect();
    }
}

type BatchedPlanKey = BatchedShape;
/// Cache key for SM80 INT8 Tensor Core plans: `([m, n, k], min_align_bytes)`.
/// Strictly separate from BF16 `plans` and BF16 `CublasLtTuning` JSON.
type Int8PlanKey = ([u32; 3], u32);

/// cuBLASLt BF16/FP32 and INT8 Tensor Core GEMMs, loaded at runtime like the driver.
pub struct Blas<'ctx> {
    context: &'ctx Context,
    library: Rc<CublasLt>,
    handle: Handle,
    plans: RefCell<HashMap<[u32; 3], Plan>>,
    plans_f32: RefCell<HashMap<[u32; 3], Plan>>,
    plans_s8_s32: RefCell<HashMap<Int8PlanKey, Int8GemmPlan>>,
    batched_plans: RefCell<HashMap<BatchedPlanKey, Plan>>,
    batched_plans_f32: RefCell<HashMap<BatchedPlanKey, Plan>>,
    brand: PhantomData<fn(&'ctx Context) -> &'ctx Context>,
}

impl<'ctx> Blas<'ctx> {
    /// Loads libcublasLt from `library`, or through the dynamic loader (LD_LIBRARY_PATH) when None.
    pub fn new(ctx: &'ctx Context, library: Option<&Path>) -> Result<Self> {
        Self::with_library(ctx, CublasLt::load(library)?)
    }

    pub(crate) fn with_library(ctx: &'ctx Context, library: Rc<CublasLt>) -> Result<Self> {
        ctx.make_current()?;
        let handle = library.create()?;
        Ok(Self {
            context: ctx,
            library,
            handle,
            plans: RefCell::new(HashMap::new()),
            plans_f32: RefCell::new(HashMap::new()),
            plans_s8_s32: RefCell::new(HashMap::new()),
            batched_plans: RefCell::default(),
            batched_plans_f32: RefCell::default(),
            brand: PhantomData,
        })
    }

    /// Reports the runtime `cublasLtGetVersion()` value (or 0 if the symbol is absent).
    pub fn cublaslt_version(&self) -> u64 {
        self.library.version()
    }

    /// Whether a BF16 plan for `(m, n, k)` is already cached (from static JSON or startup tuning).
    pub fn has_plan(&self, m: u32, n: u32, k: u32) -> bool {
        self.plans.borrow().contains_key(&[m, n, k])
    }

    /// Number of cached BF16 `(m, n, k)` plans currently held by this instance.
    pub fn cached_plan_count(&self) -> usize {
        self.plans.borrow().len()
    }

    /// Whether an INT8 Tensor Core plan for `(m, n, k, min_align)` is already cached.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn has_s8_s32_plan(&self, m: u32, n: u32, k: u32, min_align: u32) -> bool {
        self.plans_s8_s32
            .borrow()
            .contains_key(&([m, n, k], min_align))
    }

    /// Number of cached INT8 Tensor Core plans currently held by this instance.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn cached_s8_s32_plan_count(&self) -> usize {
        self.plans_s8_s32.borrow().len()
    }

    fn validate_buffers<Y: super::Element>(
        x: &DeviceBuffer<'ctx, u16>,
        w: &DeviceBuffer<'ctx, u16>,
        y: &DeviceBuffer<'ctx, Y>,
        m: u32,
        n: u32,
        k: u32,
    ) -> Result<()> {
        if m == 0 || n == 0 || k == 0 {
            return Err(CudaError::InvalidLaunch("GEMM dimensions must be nonzero"));
        }
        let check = |what: &'static str, len: usize, rows: u32, cols: u32| -> Result<()> {
            let needed = (rows as usize)
                .checked_mul(cols as usize)
                .ok_or(CudaError::SizeOverflow(what))?;
            if len < needed {
                return Err(CudaError::InvalidLength {
                    what,
                    expected: needed,
                    actual: len,
                });
            }
            Ok(())
        };
        check("GEMM input", x.len(), m, k)?;
        check("GEMM weight", w.len(), n, k)?;
        check("GEMM output", y.len(), m, n)?;
        Ok(())
    }

    fn validate_autotune_buffers<Y: super::Element>(
        workspace: &DeviceBuffer<'ctx, u8>,
        x: &DeviceBuffer<'ctx, u16>,
        w: &DeviceBuffer<'ctx, u16>,
        y: &DeviceBuffer<'ctx, Y>,
        m: u32,
        n: u32,
        k: u32,
    ) -> Result<()> {
        Self::validate_buffers(x, w, y, m, n, k)?;
        let mut ranges = [
            (workspace.raw_address(), workspace.byte_len()),
            (x.raw_address(), x.byte_len()),
            (w.raw_address(), w.byte_len()),
            (y.raw_address(), y.byte_len()),
        ];
        ranges.sort_unstable();
        for pair in ranges.windows(2) {
            let (start, len) = pair[0];
            let end = start
                .checked_add(len as u64)
                .ok_or(CudaError::SizeOverflow("cuBLASLt startup autotune buffer"))?;
            if end > pair[1].0 {
                return Err(CudaError::InvalidLaunch(
                    "cuBLASLt startup autotuning requires disjoint input, weight, output and workspace buffers",
                ));
            }
        }
        Ok(())
    }

    /// Pre-populates the cached BF16-output plan for `(m, n, k)` outside stream capture.
    pub fn preplan_bf16(&self, workspace_limit: usize, m: u32, n: u32, k: u32) -> Result<()> {
        self.context.make_current()?;
        if m == 0 || n == 0 || k == 0 {
            return Err(CudaError::InvalidLaunch("GEMM dimensions must be nonzero"));
        }
        let key = [m, n, k];
        if !self.plans.borrow().contains_key(&key) {
            let plan = self.library.plan(self.handle, m, n, k, workspace_limit)?;
            self.plans.borrow_mut().insert(key, plan);
        }
        Ok(())
    }

    /// Pre-populates the cached FP32-output plan for `(m, n, k)` outside stream capture.
    pub fn preplan_bf16_to_f32(
        &self,
        workspace_limit: usize,
        m: u32,
        n: u32,
        k: u32,
    ) -> Result<()> {
        self.context.make_current()?;
        if m == 0 || n == 0 || k == 0 {
            return Err(CudaError::InvalidLaunch("GEMM dimensions must be nonzero"));
        }
        let key = [m, n, k];
        if !self.plans_f32.borrow().contains_key(&key) {
            let plan = self
                .library
                .plan_f32(self.handle, m, n, k, workspace_limit)?;
            self.plans_f32.borrow_mut().insert(key, plan);
        }
        Ok(())
    }

    /// Enqueues row-major mixed-precision `y_f32[m,n] = x_bf16[m,k] * w_bf16[n,k]^T` on `stream`.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_bf16_to_f32(
        &self,
        stream: &Stream<'ctx>,
        workspace: &DeviceBuffer<'ctx, u8>,
        x: &DeviceBuffer<'ctx, u16>,
        w: &DeviceBuffer<'ctx, u16>,
        y: &DeviceBuffer<'ctx, f32>,
        m: u32,
        n: u32,
        k: u32,
    ) -> Result<()> {
        self.context.make_current()?;
        Self::validate_buffers(x, w, y, m, n, k)?;
        let key = [m, n, k];
        if !self.plans_f32.borrow().contains_key(&key) {
            if self.context.is_capturing() {
                return Err(CudaError::InvalidLaunch(
                    "cuBLASLt FP32 GEMM cannot plan during stream capture",
                ));
            }
            let plan = self
                .library
                .plan_f32(self.handle, m, n, k, workspace.byte_len())?;
            self.plans_f32.borrow_mut().insert(key, plan);
        }
        let plans = self.plans_f32.borrow();
        let plan = &plans[&key];
        if plan.workspace_bytes > workspace.byte_len() {
            return Err(CudaError::InvalidLength {
                what: "cuBLASLt workspace",
                expected: plan.workspace_bytes,
                actual: workspace.byte_len(),
            });
        }
        self.library.matmul(
            self.handle,
            plan,
            w.raw_address(),
            x.raw_address(),
            y.raw_address(),
            workspace.raw_address(),
            workspace.byte_len(),
            stream.inner.handle.get(),
        )?;
        stream.inner.submit([
            Resource::Device(Rc::clone(&x.allocation)),
            Resource::Device(Rc::clone(&w.allocation)),
            Resource::Device(Rc::clone(&y.allocation)),
            Resource::Device(Rc::clone(&workspace.allocation)),
        ]);
        Ok(())
    }

    pub fn supports_strided_batch(&self) -> bool {
        self.library.supports_strided_batch()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn preplan_bf16_strided_batched(
        &self,
        workspace_limit: usize,
        m: u32,
        n: u32,
        k: u32,
        batch_count: u32,
        stride_w: i64,
        stride_x: i64,
        stride_y: i64,
    ) -> Result<()> {
        self.preplan_strided_batched(
            workspace_limit,
            BatchedShape {
                m,
                n,
                k,
                output_ld: n,
                batch_count,
                stride_w,
                stride_x,
                stride_y,
                transpose_w: true,
            },
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemm_bf16_strided_batched(
        &self,
        stream: &Stream<'ctx>,
        workspace: &DeviceBuffer<'ctx, u8>,
        x: &DeviceBuffer<'ctx, u16>,
        w: &DeviceBuffer<'ctx, u16>,
        y: &DeviceBuffer<'ctx, u16>,
        x_offset: usize,
        w_offset: usize,
        y_offset: usize,
        m: u32,
        n: u32,
        k: u32,
        batch_count: u32,
        stride_w: i64,
        stride_x: i64,
        stride_y: i64,
    ) -> Result<()> {
        self.gemm_strided_batched(
            stream,
            workspace,
            x,
            w,
            y,
            [x_offset, w_offset, y_offset],
            BatchedShape {
                m,
                n,
                k,
                output_ld: n,
                batch_count,
                stride_w,
                stride_x,
                stride_y,
                transpose_w: true,
            },
            false,
        )
    }

    /// Row-major `Y[b, m, n] = X[b, m, k] @ W[b, k, n]` (non-transposed weight).
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_bf16_nn_strided_batched(
        &self,
        stream: &Stream<'ctx>,
        workspace: &DeviceBuffer<'ctx, u8>,
        x: &DeviceBuffer<'ctx, u16>,
        w: &DeviceBuffer<'ctx, u16>,
        y: &DeviceBuffer<'ctx, u16>,
        x_offset: usize,
        w_offset: usize,
        y_offset: usize,
        m: u32,
        n: u32,
        k: u32,
        batch_count: u32,
        stride_w: i64,
        stride_x: i64,
        stride_y: i64,
    ) -> Result<()> {
        self.gemm_strided_batched(
            stream,
            workspace,
            x,
            w,
            y,
            [x_offset, w_offset, y_offset],
            BatchedShape {
                m,
                n,
                k,
                output_ld: n,
                batch_count,
                stride_w,
                stride_x,
                stride_y,
                transpose_w: false,
            },
            false,
        )
    }

    /// Compute a contiguous weight panel into columns of a larger row-major output.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gemm_bf16_output_panel(
        &self,
        stream: &Stream<'ctx>,
        workspace: &DeviceBuffer<'ctx, u8>,
        x: &DeviceBuffer<'ctx, u16>,
        w: &DeviceBuffer<'ctx, u16>,
        y: &DeviceBuffer<'ctx, u16>,
        x_offset: usize,
        first_col: u32,
        m: u32,
        panel_n: u32,
        k: u32,
        output_n: u32,
    ) -> Result<()> {
        if first_col
            .checked_add(panel_n)
            .is_none_or(|end| end > output_n)
        {
            return Err(CudaError::InvalidLaunch(
                "GEMM panel exceeds output row width",
            ));
        }
        self.gemm_strided_batched(
            stream,
            workspace,
            x,
            w,
            y,
            [x_offset, 0, first_col as usize],
            BatchedShape {
                m,
                n: panel_n,
                k,
                output_ld: output_n,
                batch_count: 1,
                stride_w: 0,
                stride_x: 0,
                stride_y: 0,
                transpose_w: true,
            },
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn preplan_bf16_to_f32_strided_batched(
        &self,
        workspace_limit: usize,
        m: u32,
        n: u32,
        k: u32,
        batch_count: u32,
        stride_w: i64,
        stride_x: i64,
        stride_y: i64,
    ) -> Result<()> {
        self.preplan_strided_batched(
            workspace_limit,
            BatchedShape {
                m,
                n,
                k,
                output_ld: n,
                batch_count,
                stride_w,
                stride_x,
                stride_y,
                transpose_w: true,
            },
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemm_bf16_to_f32_strided_batched(
        &self,
        stream: &Stream<'ctx>,
        workspace: &DeviceBuffer<'ctx, u8>,
        x: &DeviceBuffer<'ctx, u16>,
        w: &DeviceBuffer<'ctx, u16>,
        y: &DeviceBuffer<'ctx, f32>,
        x_offset: usize,
        w_offset: usize,
        y_offset: usize,
        m: u32,
        n: u32,
        k: u32,
        batch_count: u32,
        stride_w: i64,
        stride_x: i64,
        stride_y: i64,
    ) -> Result<()> {
        self.gemm_strided_batched(
            stream,
            workspace,
            x,
            w,
            y,
            [x_offset, w_offset, y_offset],
            BatchedShape {
                m,
                n,
                k,
                output_ld: n,
                batch_count,
                stride_w,
                stride_x,
                stride_y,
                transpose_w: true,
            },
            true,
        )
    }

    fn batched_plans(&self, f32_output: bool) -> &RefCell<HashMap<BatchedPlanKey, Plan>> {
        if f32_output {
            &self.batched_plans_f32
        } else {
            &self.batched_plans
        }
    }

    fn preplan_strided_batched(
        &self,
        workspace_limit: usize,
        shape: BatchedShape,
        f32_output: bool,
    ) -> Result<()> {
        let out_elem_bytes = if f32_output {
            size_of::<f32>()
        } else {
            size_of::<u16>()
        };
        shape.validate(out_elem_bytes)?;
        let plans = self.batched_plans(f32_output);
        if plans
            .borrow()
            .get(&shape)
            .is_some_and(|plan| plan.workspace_bytes <= workspace_limit)
        {
            return Ok(());
        }
        if self.context.is_capturing() {
            return Err(CudaError::InvalidLaunch(
                "strided-batched GEMM cannot plan or replan during stream capture",
            ));
        }
        self.context.make_current()?;
        let plan = if f32_output {
            self.library
                .plan_f32_strided_batched(self.handle, shape, workspace_limit)?
        } else {
            self.library
                .plan_strided_batched(self.handle, shape, workspace_limit)?
        };
        if let Some(old_plan) = plans.borrow_mut().insert(shape, plan) {
            self.library.destroy_plan(&old_plan)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm_strided_batched<Y: super::Element>(
        &self,
        stream: &Stream<'ctx>,
        workspace: &DeviceBuffer<'ctx, u8>,
        x: &DeviceBuffer<'ctx, u16>,
        w: &DeviceBuffer<'ctx, u16>,
        y: &DeviceBuffer<'ctx, Y>,
        [x_offset, w_offset, y_offset]: [usize; 3],
        shape: BatchedShape,
        f32_output: bool,
    ) -> Result<()> {
        self.context.make_current()?;
        let count = shape.validate(size_of::<Y>())? as usize;
        let strided_bytes =
            |what, len, base: u64, offset, stride, rows: u32, cols, row_stride, elem_bytes| {
                let matrix_elems = ((rows - 1) as usize)
                    .checked_mul(row_stride as usize)
                    .and_then(|tail| tail.checked_add(cols as usize))
                    .ok_or(CudaError::SizeOverflow(what))?;
                let stride = if count == 1 {
                    0
                } else {
                    usize::try_from(stride).map_err(|_| CudaError::SizeOverflow(what))?
                };
                let needed = (count - 1)
                    .checked_mul(stride)
                    .and_then(|tail| tail.checked_add(offset))
                    .and_then(|start| start.checked_add(matrix_elems))
                    .ok_or(CudaError::SizeOverflow(what))?;
                if needed > len {
                    return Err(CudaError::InvalidLength {
                        what,
                        expected: needed,
                        actual: len,
                    });
                }
                needed
                    .checked_mul(elem_bytes)
                    .and_then(|bytes| base.checked_add(bytes as u64))
                    .ok_or(CudaError::SizeOverflow(what))?;
                Ok(StridedBytes {
                    base: base + (offset * elem_bytes) as u64,
                    stride: (stride * elem_bytes) as u64,
                    len: (matrix_elems * elem_bytes) as u64,
                    count: count as u64,
                })
            };
        let x_bytes = strided_bytes(
            "batched GEMM input",
            x.len(),
            x.raw_address(),
            x_offset,
            shape.stride_x,
            shape.m,
            shape.k,
            shape.k,
            size_of::<u16>(),
        )?;
        let (w_rows, w_cols, w_ld) = if shape.transpose_w {
            (shape.n, shape.k, shape.k)
        } else {
            (shape.k, shape.n, shape.n)
        };
        let w_bytes = strided_bytes(
            "batched GEMM weight",
            w.len(),
            w.raw_address(),
            w_offset,
            shape.stride_w,
            w_rows,
            w_cols,
            w_ld,
            size_of::<u16>(),
        )?;
        let y_bytes = strided_bytes(
            "batched GEMM output",
            y.len(),
            y.raw_address(),
            y_offset,
            shape.stride_y,
            shape.m,
            shape.n,
            shape.output_ld,
            size_of::<Y>(),
        )?;
        if strided_intervals_overlap(y_bytes, x_bytes)
            || strided_intervals_overlap(y_bytes, w_bytes)
        {
            return Err(CudaError::InvalidLaunch(
                "strided-batched GEMM output overlaps input or weight buffer",
            ));
        }
        if [x_bytes, w_bytes, y_bytes]
            .iter()
            .any(|region| region.base % u64::from(STRIDED_BATCH_ALIGNMENT_BYTES) != 0)
        {
            return Err(CudaError::InvalidLaunch(
                "strided-batched GEMM device addresses must be 16-byte aligned",
            ));
        }
        let workspace_capacity = workspace.byte_len();
        let plans = self.batched_plans(f32_output);
        let needs_plan = plans
            .borrow()
            .get(&shape)
            .is_none_or(|plan| plan.workspace_bytes > workspace_capacity);
        if needs_plan {
            if stream.capture_status()? != CaptureStatus::None {
                return Err(CudaError::InvalidLaunch(
                    "strided-batched GEMM needs a preplanned shape during stream capture",
                ));
            }
            self.preplan_strided_batched(workspace_capacity, shape, f32_output)?;
        }
        let plans = plans.borrow();
        let plan = &plans[&shape];
        if plan.workspace_bytes > workspace_capacity {
            return Err(CudaError::InvalidLength {
                what: "cuBLASLt workspace",
                expected: plan.workspace_bytes,
                actual: workspace_capacity,
            });
        }
        let active_ws_bytes = plan.workspace_bytes;
        let workspace_addr = if active_ws_bytes == 0 {
            0
        } else {
            let address = workspace.raw_address();
            if address % 256 != 0 {
                return Err(CudaError::InvalidLaunch(
                    "strided-batched GEMM workspace address must be 256-byte aligned",
                ));
            }
            address
                .checked_add(active_ws_bytes as u64)
                .ok_or(CudaError::SizeOverflow("cuBLASLt workspace"))?;
            let workspace_region = StridedBytes {
                base: address,
                stride: 0,
                len: active_ws_bytes as u64,
                count: 1,
            };
            if [x_bytes, w_bytes, y_bytes]
                .into_iter()
                .any(|region| strided_intervals_overlap(workspace_region, region))
            {
                return Err(CudaError::InvalidLaunch(
                    "strided-batched GEMM workspace overlaps a matrix buffer",
                ));
            }
            address
        };
        self.library.matmul(
            self.handle,
            plan,
            w_bytes.base,
            x_bytes.base,
            y_bytes.base,
            workspace_addr,
            active_ws_bytes,
            stream.inner.handle.get(),
        )?;
        stream.inner.submit([
            Resource::Device(Rc::clone(&x.allocation)),
            Resource::Device(Rc::clone(&w.allocation)),
            Resource::Device(Rc::clone(&y.allocation)),
            Resource::Device(Rc::clone(&workspace.allocation)),
        ]);
        Ok(())
    }

    /// Startup-only per-shape autotuning for BF16xBF16 -> FP32 GEMMs.
    #[allow(clippy::too_many_arguments)]
    pub fn autotune_shape_f32(
        &mut self,
        stream: &Stream<'ctx>,
        workspace: &DeviceBuffer<'ctx, u8>,
        x: &DeviceBuffer<'ctx, u16>,
        w: &DeviceBuffer<'ctx, u16>,
        y: &DeviceBuffer<'ctx, f32>,
        m: u32,
        n: u32,
        k: u32,
    ) -> Result<AutotuneRecord> {
        self.context.make_current()?;
        Self::validate_autotune_buffers(workspace, x, w, y, m, n, k)?;
        if stream.capture_status()? != CaptureStatus::None {
            return Err(CudaError::InvalidLaunch(
                "cuBLASLt startup autotuning cannot run during CUDA stream capture",
            ));
        }

        let huge = n >= STARTUP_AUTOTUNE_HUGE_N;
        let (max_candidates, warmup, iters) = if huge {
            (
                STARTUP_AUTOTUNE_HUGE_MAX_CANDIDATES,
                STARTUP_AUTOTUNE_HUGE_WARMUP,
                STARTUP_AUTOTUNE_HUGE_ITERS,
            )
        } else {
            (
                STARTUP_AUTOTUNE_MAX_CANDIDATES,
                STARTUP_AUTOTUNE_WARMUP,
                STARTUP_AUTOTUNE_ITERS,
            )
        };
        let (mut plan, candidates) = self.library.plan_candidates_f32(
            self.handle,
            m,
            n,
            k,
            workspace.byte_len(),
            max_candidates,
        )?;
        let benchmarked = self.benchmark_candidates(
            stream,
            &plan,
            &candidates,
            workspace,
            x,
            w,
            y,
            m,
            n,
            k,
            warmup,
            iters,
        );
        match benchmarked {
            Ok((winner, record)) => {
                plan.set_candidate(winner);
                if let Some(previous) = self.plans_f32.get_mut().insert([m, n, k], plan) {
                    let _ = self.library.destroy_plan(&previous);
                }
                Ok(record)
            }
            Err(error) => {
                let _ = self.library.destroy_plan(&plan);
                Err(error)
            }
        }
    }

    /// Enqueues row-major `y[m,n] = x[m,k] * w[n,k]^T` on `stream`. Descriptors and the selected
    /// algorithm are cached per shape.
    ///
    /// **Unit P23 startup-only invariant:** `gemm_bf16` NEVER runs candidate benchmarking or
    /// timing events during serving. Any pre-populated plan (from [`Self::load_tuning`] or
    /// [`Self::autotune_shape`]) is an `O(1)` HashMap hit; any cache miss falls back immediately
    /// to `heuristic[0]` via `cublasLtMatmulAlgoGetHeuristic(..., 1, ...)`.
    ///
    /// Capture safety: that first call (descriptor creation plus heuristic query) is illegal
    /// during stream capture, so a shape must be pre-populated or run eagerly once before it is
    /// captured; with a cached plan and the caller's fixed workspace the matmul enqueue itself is
    /// capturable.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_bf16(
        &self,
        stream: &Stream<'ctx>,
        workspace: &DeviceBuffer<'ctx, u8>,
        x: &DeviceBuffer<'ctx, u16>,
        w: &DeviceBuffer<'ctx, u16>,
        y: &DeviceBuffer<'ctx, u16>,
        m: u32,
        n: u32,
        k: u32,
    ) -> Result<()> {
        self.gemm_bf16_with_offsets(stream, workspace, x, w, y, [0, 0], m, n, k)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gemm_bf16_with_offsets(
        &self,
        stream: &Stream<'ctx>,
        workspace: &DeviceBuffer<'ctx, u8>,
        x: &DeviceBuffer<'ctx, u16>,
        w: &DeviceBuffer<'ctx, u16>,
        y: &DeviceBuffer<'ctx, u16>,
        [x_offset, w_offset]: [usize; 2],
        m: u32,
        n: u32,
        k: u32,
    ) -> Result<()> {
        self.context.make_current()?;
        Self::validate_buffers(x, w, y, m, n, k)?;
        let address = |buffer: &DeviceBuffer<'ctx, u16>, offset, rows: u32, what| {
            let end = (rows as usize * k as usize)
                .checked_add(offset)
                .ok_or(CudaError::SizeOverflow(what))?;
            if end > buffer.len() {
                return Err(CudaError::InvalidLength {
                    what,
                    expected: end,
                    actual: buffer.len(),
                });
            }
            Ok(buffer.raw_address() + (offset * size_of::<u16>()) as u64)
        };
        let x_addr = address(x, x_offset, m, "cuBLASLt input range")?;
        let w_addr = address(w, w_offset, n, "cuBLASLt weight range")?;
        let key = [m, n, k];
        if !self.plans.borrow().contains_key(&key) {
            if self.context.is_capturing() {
                return Err(CudaError::InvalidLaunch(
                    "cuBLASLt GEMM cannot plan during stream capture",
                ));
            }
            let plan = self
                .library
                .plan(self.handle, m, n, k, workspace.byte_len())?;
            self.plans.borrow_mut().insert(key, plan);
        }
        let plans = self.plans.borrow();
        let plan = &plans[&key];
        if plan.workspace_bytes > workspace.byte_len() {
            return Err(CudaError::InvalidLength {
                what: "cuBLASLt workspace",
                expected: plan.workspace_bytes,
                actual: workspace.byte_len(),
            });
        }
        self.library.matmul(
            self.handle,
            plan,
            w_addr,
            x_addr,
            y.raw_address(),
            workspace.raw_address(),
            workspace.byte_len(),
            stream.inner.handle.get(),
        )?;
        stream.inner.submit([
            Resource::Device(Rc::clone(&x.allocation)),
            Resource::Device(Rc::clone(&w.allocation)),
            Resource::Device(Rc::clone(&y.allocation)),
            Resource::Device(Rc::clone(&workspace.allocation)),
        ]);
        Ok(())
    }

    /// Pre-populates a cached SM80 INT8 Tensor Core plan (`COMPUTE_32I`, scale `R_32I`) outside
    /// stream capture. `k` and `n` must be multiples of 4; `min_align` must be 4 or 16.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn preplan_s8_s32(
        &self,
        workspace_limit: usize,
        m: u32,
        n: u32,
        k: u32,
        min_align: u32,
    ) -> Result<()> {
        self.context.make_current()?;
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
        let key = ([m, n, k], min_align);
        if self
            .plans_s8_s32
            .borrow()
            .get(&key)
            .is_some_and(|plan| plan.workspace_bytes <= workspace_limit)
        {
            return Ok(());
        }
        if self.context.is_capturing() {
            return Err(CudaError::InvalidLaunch(
                "cuBLASLt INT8 GEMM cannot plan during stream capture",
            ));
        }
        let plan = self
            .library
            .plan_s8_s32(self.handle, m, n, k, min_align, workspace_limit)?;
        if let Some(old_plan) = self.plans_s8_s32.borrow_mut().insert(key, plan) {
            let _ = self.library.destroy_int8_plan(&old_plan);
        }
        Ok(())
    }

    /// Enqueues row-major SM80 INT8 Tensor Core `y_i32[m, n] = x_i8[m, k] * w_i8[n, k]^T`
    /// (`CUBLAS_COMPUTE_32I`, scale `CUDA_R_32I`, `alpha = 1_i32`, `beta = 0_i32`, default epilogue)
    /// on `stream`. Requires `k % 4 == 0`, `n % 4 == 0`, `>= 4`-byte pointer alignment (prefers
    /// `16`-byte), and a `256`-byte aligned workspace matching the selected heuristic.
    /// Keeps its plan cache strictly separate from BF16 plans and BF16 tuning JSON.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_s8_s32(
        &self,
        stream: &Stream<'ctx>,
        workspace: &DeviceBuffer<'ctx, u8>,
        x: &DeviceBuffer<'ctx, i8>,
        w: &DeviceBuffer<'ctx, i8>,
        y: &DeviceBuffer<'ctx, i32>,
        m: u32,
        n: u32,
        k: u32,
    ) -> Result<()> {
        self.gemm_s8_s32_with_offsets(stream, workspace, x, w, y, [0, 0, 0], m, n, k)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gemm_s8_s32_with_offsets(
        &self,
        stream: &Stream<'ctx>,
        workspace: &DeviceBuffer<'ctx, u8>,
        x: &DeviceBuffer<'ctx, i8>,
        w: &DeviceBuffer<'ctx, i8>,
        y: &DeviceBuffer<'ctx, i32>,
        [x_offset, w_offset, y_offset]: [usize; 3],
        m: u32,
        n: u32,
        k: u32,
    ) -> Result<()> {
        self.context.make_current()?;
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
        let region = |what: &'static str,
                      len: usize,
                      base: u64,
                      offset: usize,
                      rows: u32,
                      cols: u32,
                      elem_bytes: usize|
         -> Result<StridedBytes> {
            let elems = (rows as usize)
                .checked_mul(cols as usize)
                .ok_or(CudaError::SizeOverflow(what))?;
            let end = offset
                .checked_add(elems)
                .ok_or(CudaError::SizeOverflow(what))?;
            if end > len {
                return Err(CudaError::InvalidLength {
                    what,
                    expected: end,
                    actual: len,
                });
            }
            let byte_offset = offset
                .checked_mul(elem_bytes)
                .ok_or(CudaError::SizeOverflow(what))?;
            let byte_len = elems
                .checked_mul(elem_bytes)
                .ok_or(CudaError::SizeOverflow(what))?;
            let start = base
                .checked_add(byte_offset as u64)
                .ok_or(CudaError::SizeOverflow(what))?;
            start
                .checked_add(byte_len as u64)
                .ok_or(CudaError::SizeOverflow(what))?;
            Ok(StridedBytes {
                base: start,
                stride: 0,
                len: byte_len as u64,
                count: 1,
            })
        };
        let x_bytes = region(
            "INT8 GEMM input",
            x.len(),
            x.raw_address(),
            x_offset,
            m,
            k,
            size_of::<i8>(),
        )?;
        let w_bytes = region(
            "INT8 GEMM weight",
            w.len(),
            w.raw_address(),
            w_offset,
            n,
            k,
            size_of::<i8>(),
        )?;
        let y_bytes = region(
            "INT8 GEMM output",
            y.len(),
            y.raw_address(),
            y_offset,
            m,
            n,
            size_of::<i32>(),
        )?;
        if strided_intervals_overlap(y_bytes, x_bytes)
            || strided_intervals_overlap(y_bytes, w_bytes)
        {
            return Err(CudaError::InvalidLaunch(
                "INT8 GEMM output overlaps input or weight buffer",
            ));
        }
        let addrs = [x_bytes.base, w_bytes.base, y_bytes.base];
        if addrs
            .iter()
            .any(|addr| addr % u64::from(INT8_MIN_ALIGNMENT_BYTES) != 0)
        {
            return Err(CudaError::InvalidLaunch(
                "INT8 GEMM device addresses must be at least 4-byte aligned",
            ));
        }
        let min_align = if addrs
            .iter()
            .all(|addr| addr % u64::from(INT8_PREF_ALIGNMENT_BYTES) == 0)
        {
            INT8_PREF_ALIGNMENT_BYTES
        } else {
            INT8_MIN_ALIGNMENT_BYTES
        };
        let workspace_capacity = workspace.byte_len();
        let key = ([m, n, k], min_align);
        let needs_plan = self
            .plans_s8_s32
            .borrow()
            .get(&key)
            .is_none_or(|plan| plan.workspace_bytes > workspace_capacity);
        if needs_plan {
            if self.context.is_capturing() || stream.capture_status()? != CaptureStatus::None {
                return Err(CudaError::InvalidLaunch(
                    "cuBLASLt INT8 GEMM cannot plan during stream capture",
                ));
            }
            let plan =
                self.library
                    .plan_s8_s32(self.handle, m, n, k, min_align, workspace_capacity)?;
            if let Some(old_plan) = self.plans_s8_s32.borrow_mut().insert(key, plan) {
                let _ = self.library.destroy_int8_plan(&old_plan);
            }
        }
        let plans = self.plans_s8_s32.borrow();
        let plan = &plans[&key];
        if plan.workspace_bytes > workspace_capacity {
            return Err(CudaError::InvalidLength {
                what: "cuBLASLt workspace",
                expected: plan.workspace_bytes,
                actual: workspace_capacity,
            });
        }
        let active_ws_bytes = plan.workspace_bytes;
        let workspace_addr = if active_ws_bytes == 0 {
            0
        } else {
            let address = workspace.raw_address();
            if address % 256 != 0 {
                return Err(CudaError::InvalidLaunch(
                    "INT8 GEMM workspace address must be 256-byte aligned",
                ));
            }
            address
                .checked_add(active_ws_bytes as u64)
                .ok_or(CudaError::SizeOverflow("cuBLASLt workspace"))?;
            let workspace_region = StridedBytes {
                base: address,
                stride: 0,
                len: active_ws_bytes as u64,
                count: 1,
            };
            if [x_bytes, w_bytes, y_bytes]
                .into_iter()
                .any(|region| strided_intervals_overlap(workspace_region, region))
            {
                return Err(CudaError::InvalidLaunch(
                    "INT8 GEMM workspace overlaps a matrix buffer",
                ));
            }
            address
        };
        self.library.matmul_s8_s32(
            self.handle,
            plan,
            w_bytes.base,
            x_bytes.base,
            y_bytes.base,
            workspace_addr,
            active_ws_bytes,
            stream.inner.handle.get(),
        )?;
        stream.inner.submit([
            Resource::Device(Rc::clone(&x.allocation)),
            Resource::Device(Rc::clone(&w.allocation)),
            Resource::Device(Rc::clone(&y.allocation)),
            Resource::Device(Rc::clone(&workspace.allocation)),
        ]);
        Ok(())
    }

    /// Startup-only per-shape autotuning (Unit P23): enumerates up to 16 candidates (8 for
    /// `n >= 65536`), including FP32-accumulated split-K `[2, 4]` variants for thin/deep decode
    /// shapes, benchmarks them on `stream`, caches the winning plan for `(m, n, k)`, and returns
    /// its [`AutotuneRecord`]. Called ONLY at executor startup, never during serving.
    #[allow(clippy::too_many_arguments)]
    pub fn autotune_shape(
        &mut self,
        stream: &Stream<'ctx>,
        workspace: &DeviceBuffer<'ctx, u8>,
        x: &DeviceBuffer<'ctx, u16>,
        w: &DeviceBuffer<'ctx, u16>,
        y: &DeviceBuffer<'ctx, u16>,
        m: u32,
        n: u32,
        k: u32,
    ) -> Result<AutotuneRecord> {
        self.context.make_current()?;
        Self::validate_autotune_buffers(workspace, x, w, y, m, n, k)?;
        if stream.capture_status()? != CaptureStatus::None {
            return Err(CudaError::InvalidLaunch(
                "cuBLASLt startup autotuning cannot run during CUDA stream capture",
            ));
        }

        let huge = n >= STARTUP_AUTOTUNE_HUGE_N;
        let (max_candidates, warmup, iters) = if huge {
            (
                STARTUP_AUTOTUNE_HUGE_MAX_CANDIDATES,
                STARTUP_AUTOTUNE_HUGE_WARMUP,
                STARTUP_AUTOTUNE_HUGE_ITERS,
            )
        } else {
            (
                STARTUP_AUTOTUNE_MAX_CANDIDATES,
                STARTUP_AUTOTUNE_WARMUP,
                STARTUP_AUTOTUNE_ITERS,
            )
        };
        let (mut plan, candidates) = self.library.plan_candidates(
            self.handle,
            m,
            n,
            k,
            workspace.byte_len(),
            max_candidates,
        )?;
        let benchmarked = self.benchmark_candidates(
            stream,
            &plan,
            &candidates,
            workspace,
            x,
            w,
            y,
            m,
            n,
            k,
            warmup,
            iters,
        );
        match benchmarked {
            Ok((winner, record)) => {
                plan.set_candidate(winner);
                if let Some(previous) = self.plans.get_mut().insert([m, n, k], plan) {
                    let _ = self.library.destroy_plan(&previous);
                }
                Ok(record)
            }
            Err(error) => {
                let _ = self.library.destroy_plan(&plan);
                Err(error)
            }
        }
    }

    /// Loads and validates static JSON tuning entries into the plan cache. Entries whose metadata
    /// (`compute_mode`, `cublaslt_version`, `sm_major`, `sm_minor`) disagrees with this runtime or
    /// that fail `cublasLtMatmulAlgoCheck` / `workspace_limit` are skipped gracefully with a
    /// diagnostic log message.
    pub fn load_tuning(
        &mut self,
        tuning: &CublasLtTuning,
        workspace_limit: usize,
    ) -> Result<CublasLtLoadReport> {
        self.context.make_current()?;
        let info = self.context.device_info();
        let live_sm_count = self.context.sm_count();
        let runtime_version = self.library.version();
        let mut report = CublasLtLoadReport::default();

        for entry in &tuning.entries {
            if entry.m == 0 || entry.n == 0 || entry.k == 0 {
                eprintln!(
                    "cublaslt-tuning: skipping shape=[{},{},{}]: dimensions must be nonzero",
                    entry.m, entry.n, entry.k
                );
                report.skipped_metadata += 1;
                continue;
            }
            if entry.compute_mode != CUBLASLT_COMPUTE_MODE {
                eprintln!(
                    "cublaslt-tuning: skipping shape=[{},{},{}]: compute_mode mismatch (file={}, runtime={})",
                    entry.m, entry.n, entry.k, entry.compute_mode, CUBLASLT_COMPUTE_MODE
                );
                report.skipped_metadata += 1;
                continue;
            }
            if entry.sm_major != info.compute_capability_major
                || entry.sm_minor != info.compute_capability_minor
            {
                eprintln!(
                    "cublaslt-tuning: skipping shape=[{},{},{}]: SM mismatch (file=sm_{}{}, runtime=sm_{}{})",
                    entry.m,
                    entry.n,
                    entry.k,
                    entry.sm_major,
                    entry.sm_minor,
                    info.compute_capability_major,
                    info.compute_capability_minor
                );
                report.skipped_metadata += 1;
                continue;
            }
            match entry.sm_count {
                Some(entry_sms) if entry_sms != live_sm_count => {
                    eprintln!(
                        "cublaslt-tuning: skipping shape=[{},{},{}]: SM count mismatch (file={} SMs, runtime={} SMs)",
                        entry.m, entry.n, entry.k, entry_sms, live_sm_count
                    );
                    report.skipped_metadata += 1;
                    continue;
                }
                None if live_sm_count != 74 => {
                    eprintln!(
                        "cublaslt-tuning: skipping shape=[{},{},{}]: legacy 74-SM table missing sm_count on {}-SM GPU (re-tune required)",
                        entry.m, entry.n, entry.k, live_sm_count
                    );
                    report.skipped_metadata += 1;
                    continue;
                }
                _ => {}
            }
            if runtime_version == 0 || entry.cublaslt_version != runtime_version {
                eprintln!(
                    "cublaslt-tuning: skipping shape=[{},{},{}]: cuBLASLt version mismatch (file={}, runtime={})",
                    entry.m, entry.n, entry.k, entry.cublaslt_version, runtime_version
                );
                report.skipped_metadata += 1;
                continue;
            }
            let algorithm = Algorithm {
                data: entry.algo_data,
            };
            match self.library.plan_with_algorithm(
                self.handle,
                entry.m,
                entry.n,
                entry.k,
                algorithm,
                workspace_limit,
            )? {
                Some(plan) => {
                    if let Some(previous) = self
                        .plans
                        .get_mut()
                        .insert([entry.m, entry.n, entry.k], plan)
                    {
                        let _ = self.library.destroy_plan(&previous);
                    }
                    report.loaded += 1;
                }
                None => {
                    eprintln!(
                        "cublaslt-tuning: skipping shape=[{},{},{}]: cublasLtMatmulAlgoCheck rejected algorithm or workspace exceeded {}B",
                        entry.m, entry.n, entry.k, workspace_limit
                    );
                    report.skipped_check += 1;
                }
            }
        }
        Ok(report)
    }

    /// Exports all cached plans in deterministic `(m, n, k)` order with runtime metadata.
    pub fn export_tuning(&self) -> CublasLtTuning {
        let info = self.context.device_info();
        let sm_count = Some(self.context.sm_count());
        let cublaslt_version = self.library.version();
        let plans = self.plans.borrow();
        let mut keys: Vec<[u32; 3]> = plans.keys().copied().collect();
        keys.sort_unstable();
        let entries = keys
            .into_iter()
            .map(|key| {
                let plan = &plans[&key];
                CublasLtAlgoEntry {
                    m: key[0],
                    n: key[1],
                    k: key[2],
                    compute_mode: CUBLASLT_COMPUTE_MODE.to_owned(),
                    cublaslt_version,
                    sm_major: info.compute_capability_major,
                    sm_minor: info.compute_capability_minor,
                    sm_count,
                    algo_data: plan.algorithm().data,
                    workspace_bytes: plan.workspace_bytes,
                }
            })
            .collect();
        CublasLtTuning { entries }
    }

    #[allow(clippy::too_many_arguments)]
    fn benchmark_candidates<Y: super::Element>(
        &self,
        stream: &Stream<'ctx>,
        plan: &Plan,
        candidates: &[Candidate],
        workspace: &DeviceBuffer<'ctx, u8>,
        x: &DeviceBuffer<'ctx, u16>,
        w: &DeviceBuffer<'ctx, u16>,
        y: &DeviceBuffer<'ctx, Y>,
        m: u32,
        n: u32,
        k: u32,
        warmup: usize,
        iters: usize,
    ) -> Result<(Candidate, AutotuneRecord)> {
        let x_ptr = x.raw_address();
        let w_ptr = w.raw_address();
        let y_ptr = y.raw_address();
        let ws_ptr = workspace.raw_address();
        let ws_bytes = workspace.byte_len();
        let stream_handle = stream.inner.handle.get();
        let retain_buffers = || {
            stream.inner.submit([
                Resource::Device(Rc::clone(&x.allocation)),
                Resource::Device(Rc::clone(&w.allocation)),
                Resource::Device(Rc::clone(&y.allocation)),
                Resource::Device(Rc::clone(&workspace.allocation)),
            ]);
        };
        let mut tested = 0usize;
        let mut h0_us: Option<f64> = None;
        let mut best: Option<(usize, f64)> = None;
        let mut needs_sync = false;

        let loop_result = (|| -> Result<()> {
            for (index, candidate) in candidates.iter().enumerate() {
                let mut ok = true;
                let mut retained_warmup = false;
                for _ in 0..warmup {
                    if self
                        .library
                        .matmul_algorithm(
                            self.handle,
                            plan,
                            &candidate.algorithm,
                            w_ptr,
                            x_ptr,
                            y_ptr,
                            ws_ptr,
                            ws_bytes,
                            stream_handle,
                        )
                        .is_err()
                    {
                        ok = false;
                        break;
                    }
                    if !retained_warmup {
                        retain_buffers();
                        retained_warmup = true;
                        needs_sync = true;
                    }
                }
                if !ok {
                    continue;
                }
                let start = stream.record_event()?;
                let mut retained_iters = false;
                for _ in 0..iters {
                    if self
                        .library
                        .matmul_algorithm(
                            self.handle,
                            plan,
                            &candidate.algorithm,
                            w_ptr,
                            x_ptr,
                            y_ptr,
                            ws_ptr,
                            ws_bytes,
                            stream_handle,
                        )
                        .is_err()
                    {
                        ok = false;
                        break;
                    }
                    if !retained_iters {
                        retain_buffers();
                        retained_iters = true;
                        needs_sync = true;
                    }
                }
                if !ok {
                    continue;
                }
                let end = stream.record_event()?;
                end.synchronize()?;
                needs_sync = false;
                let elapsed_ms = start.elapsed_time(&end)?;
                let avg_us = f64::from(elapsed_ms) * 1000.0 / (iters as f64);
                tested += 1;
                if avg_us.is_finite() && avg_us > 0.0 {
                    if index == 0 {
                        h0_us = Some(avg_us);
                    }
                    // Strict `<` breaks ties in favor of lower index / heuristic[0].
                    if best.is_none_or(|(_, best_us)| avg_us < best_us) {
                        best = Some((index, avg_us));
                    }
                }
            }
            Ok(())
        })();

        if let Err(error) = loop_result {
            if needs_sync {
                let _ = stream.synchronize();
            }
            return Err(error);
        }

        if needs_sync {
            stream.synchronize()?;
        }

        let best_index = best.map_or(0, |(index, _)| index);
        let best_us = best.map_or(0.0, |(_, us)| us);
        let heuristic_us = h0_us.unwrap_or(best_us);
        let speedup = if best_us > 0.0 && heuristic_us > 0.0 {
            heuristic_us / best_us
        } else {
            1.0
        };
        let winner = candidates[best_index];
        if std::env::var_os("SM80_CUBLASLT_AUTOTUNE_VERBOSE").is_some() {
            eprintln!(
                "cublaslt-autotune: shape=[{m},{n},{k}] tested={tested} h0={heuristic_us:.1}us best=#{best_index}={best_us:.1}us ({speedup:.2}x, ws={}B)",
                winner.workspace_bytes
            );
        }
        let record = AutotuneRecord {
            m,
            n,
            k,
            algorithm: winner.algorithm.data,
            workspace_bytes: winner.workspace_bytes,
            tested_candidates: tested,
            heuristic_us,
            best_us,
            best_index,
            speedup,
        };
        Ok((winner, record))
    }
}

impl Drop for Blas<'_> {
    fn drop(&mut self) {
        if self.context.make_current().is_err() {
            return;
        }
        for plan in self.plans.get_mut().values() {
            let _ = self.library.destroy_plan(plan);
        }
        for plan in self.plans_f32.get_mut().values() {
            let _ = self.library.destroy_plan(plan);
        }
        for plan in self.plans_s8_s32.get_mut().values() {
            let _ = self.library.destroy_int8_plan(plan);
        }
        for plan in self
            .batched_plans
            .get_mut()
            .values()
            .chain(self.batched_plans_f32.get_mut().values())
        {
            let _ = self.library.destroy_plan(plan);
        }
        let _ = self.library.destroy(self.handle);
    }
}
