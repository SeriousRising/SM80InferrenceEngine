use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::io::Write;
use std::marker::PhantomData;
use std::ops::Range;
use std::path::Path;
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::{Value, json};

use super::cublaslt::{
    Algorithm, Candidate, CublasLt, Handle, Plan, R_16BF, R_32F, STRIDED_BATCH_ALIGNMENT_BYTES,
};
use super::{
    CaptureStatus, Context, CudaError, DeviceBuffer, Result, Stream, check_len, check_matrix,
};

static ATOMIC_WRITE_COUNTER: AtomicU64 = AtomicU64::new(0);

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

/// cuBLASLt BF16/FP32 GEMMs, loaded at runtime like the driver.
pub struct Blas<'ctx> {
    context: &'ctx Context,
    library: Rc<CublasLt>,
    handle: Handle,
    plans: RefCell<HashMap<[u32; 3], Plan>>,
    plans_f32: RefCell<HashMap<[u32; 3], Plan>>,
    panel_plans: RefCell<HashMap<[u32; 4], Plan>>,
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
            panel_plans: RefCell::default(),
            brand: PhantomData,
        })
    }

    /// Whether a BF16 plan for `(m, n, k)` is already cached (from static JSON or startup tuning).
    pub fn has_plan(&self, m: u32, n: u32, k: u32) -> bool {
        self.plans.borrow().contains_key(&[m, n, k])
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
        check_matrix("GEMM input", x.len(), m, k)?;
        check_matrix("GEMM weight", w.len(), n, k)?;
        check_matrix("GEMM output", y.len(), m, n)
    }

    fn validate_autotune_buffers(
        workspace: &DeviceBuffer<'ctx, u8>,
        x: &DeviceBuffer<'ctx, u16>,
        w: &DeviceBuffer<'ctx, u16>,
        y: &DeviceBuffer<'ctx, u16>,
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
            let plan = self
                .library
                .plan(self.handle, m, n, k, R_16BF, workspace_limit)?;
            self.plans.borrow_mut().insert(key, plan);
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
                .plan(self.handle, m, n, k, R_32F, workspace.byte_len())?;
            self.plans_f32.borrow_mut().insert(key, plan);
        }
        let plans = self.plans_f32.borrow();
        let plan = &plans[&key];
        check_len(
            "cuBLASLt workspace",
            workspace.byte_len(),
            plan.workspace_bytes,
        )?;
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
            x.resource(),
            w.resource(),
            y.resource(),
            workspace.resource(),
        ]);
        Ok(())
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
        self.context.make_current()?;
        if m == 0 || panel_n == 0 || k == 0 {
            return Err(CudaError::InvalidLaunch(
                "batched GEMM dimensions and batch count must be nonzero",
            ));
        }
        let range =
            |what, buffer: &DeviceBuffer<'ctx, u16>, start: usize, [rows, cols, ld]: [u32; 3]| {
                let end = ((rows - 1) as usize * ld as usize)
                    .checked_add(cols as usize)
                    .and_then(|values| values.checked_add(start))
                    .ok_or(CudaError::SizeOverflow(what))?;
                check_len(what, buffer.len(), end)?;
                let address = |index| buffer.raw_address() + (index * size_of::<u16>()) as u64;
                Ok(address(start)..address(end))
            };
        let x_range = range("batched GEMM input", x, x_offset, [m, k, k])?;
        let w_range = range("batched GEMM weight", w, 0, [panel_n, k, k])?;
        let y_range = range(
            "batched GEMM output",
            y,
            first_col as usize,
            [m, panel_n, output_n],
        )?;
        let overlap = |a: &Range<u64>, b: &Range<u64>| a.start < b.end && b.start < a.end;
        if overlap(&y_range, &x_range) || overlap(&y_range, &w_range) {
            return Err(CudaError::InvalidLaunch(
                "strided-batched GEMM output overlaps input or weight buffer",
            ));
        }
        let operands = [&x_range, &w_range, &y_range];
        if operands
            .iter()
            .any(|range| range.start % u64::from(STRIDED_BATCH_ALIGNMENT_BYTES) != 0)
        {
            return Err(CudaError::InvalidLaunch(
                "strided-batched GEMM device addresses must be 16-byte aligned",
            ));
        }
        let key = [m, panel_n, k, output_n];
        let needs_plan = self
            .panel_plans
            .borrow()
            .get(&key)
            .is_none_or(|plan| plan.workspace_bytes > workspace.byte_len());
        if needs_plan {
            if stream.capture_status()? != CaptureStatus::None {
                return Err(CudaError::InvalidLaunch(
                    "strided-batched GEMM needs a preplanned shape during stream capture",
                ));
            }
            if self.context.is_capturing() {
                return Err(CudaError::InvalidLaunch(
                    "strided-batched GEMM cannot plan or replan during stream capture",
                ));
            }
            let plan = self
                .library
                .plan_output_panel(self.handle, key, workspace.byte_len())?;
            if let Some(old_plan) = self.panel_plans.borrow_mut().insert(key, plan) {
                self.library.destroy_plan(&old_plan)?;
            }
        }
        let plans = self.panel_plans.borrow();
        let plan = &plans[&key];
        let workspace_address = if plan.workspace_bytes == 0 {
            0
        } else {
            let start = workspace.raw_address();
            if start % 256 != 0 {
                return Err(CudaError::InvalidLaunch(
                    "strided-batched GEMM workspace address must be 256-byte aligned",
                ));
            }
            let used = start..start + plan.workspace_bytes as u64;
            if operands.iter().any(|range| overlap(&used, range)) {
                return Err(CudaError::InvalidLaunch(
                    "strided-batched GEMM workspace overlaps a matrix buffer",
                ));
            }
            start
        };
        self.library.matmul(
            self.handle,
            plan,
            w_range.start,
            x_range.start,
            y_range.start,
            workspace_address,
            plan.workspace_bytes,
            stream.inner.handle.get(),
        )?;
        stream.inner.submit([
            x.resource(),
            w.resource(),
            y.resource(),
            workspace.resource(),
        ]);
        Ok(())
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
            check_len(what, buffer.len(), end)?;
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
                .plan(self.handle, m, n, k, R_16BF, workspace.byte_len())?;
            self.plans.borrow_mut().insert(key, plan);
        }
        let plans = self.plans.borrow();
        let plan = &plans[&key];
        check_len(
            "cuBLASLt workspace",
            workspace.byte_len(),
            plan.workspace_bytes,
        )?;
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
            x.resource(),
            w.resource(),
            y.resource(),
            workspace.resource(),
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
    fn benchmark_candidates(
        &self,
        stream: &Stream<'ctx>,
        plan: &Plan,
        candidates: &[Candidate],
        workspace: &DeviceBuffer<'ctx, u8>,
        x: &DeviceBuffer<'ctx, u16>,
        w: &DeviceBuffer<'ctx, u16>,
        y: &DeviceBuffer<'ctx, u16>,
        m: u32,
        n: u32,
        k: u32,
        warmup: usize,
        iters: usize,
    ) -> Result<(Candidate, AutotuneRecord)> {
        // Launches `candidate` `count` times and keeps the buffers alive until they are done.
        // False as soon as one launch fails.
        let run = |candidate: &Candidate, count: usize, needs_sync: &mut bool| {
            for launched in 0..count {
                let result = self.library.matmul_algorithm(
                    self.handle,
                    plan,
                    &candidate.algorithm,
                    w.raw_address(),
                    x.raw_address(),
                    y.raw_address(),
                    workspace.raw_address(),
                    workspace.byte_len(),
                    stream.inner.handle.get(),
                );
                if result.is_err() {
                    return false;
                }
                if launched == 0 {
                    stream.inner.submit([
                        x.resource(),
                        w.resource(),
                        y.resource(),
                        workspace.resource(),
                    ]);
                    *needs_sync = true;
                }
            }
            true
        };
        let mut tested = 0usize;
        let mut h0_us: Option<f64> = None;
        let mut best: Option<(usize, f64)> = None;
        let mut needs_sync = false;

        let loop_result = (|| -> Result<()> {
            for (index, candidate) in candidates.iter().enumerate() {
                if !run(candidate, warmup, &mut needs_sync) {
                    continue;
                }
                let start = stream.record_event()?;
                if !run(candidate, iters, &mut needs_sync) {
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
        for plan in self.panel_plans.get_mut().values() {
            let _ = self.library.destroy_plan(plan);
        }
        let _ = self.library.destroy(self.handle);
    }
}
