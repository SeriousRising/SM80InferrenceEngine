use std::cell::RefCell;
use std::collections::HashMap;
use std::marker::PhantomData;
use std::path::Path;
use std::rc::Rc;

use super::cublaslt::{CublasLt, Handle, Plan};
use super::tuning::{CublasMeasurement, CublasShape, CublasTuning, CublasTuningMetadata};
use super::{Context, CudaError, DeviceBuffer, Resource, Result, Stream};

/// Matmuls per timed sample. One: the 64 MiB L2-flush memset queued before the start event
/// keeps the GPU busy while the host enqueues the matmul, so launch latency stays out of the
/// interval and every sample reads cold weights (a batch would re-read L2-warm weights).
pub(crate) const TUNING_BATCH_REPETITIONS: usize = 1;
pub(crate) const TUNING_L2_SCRATCH_BYTES: usize = 64 * 1024 * 1024;

/// cuBLASLt BF16 GEMMs with FP32 accumulation, loaded at runtime like the driver.
pub struct Blas<'ctx> {
    context: &'ctx Context,
    library: Rc<CublasLt>,
    handle: Handle,
    metadata: CublasTuningMetadata,
    plans: RefCell<HashMap<[u32; 3], Plan>>,
    brand: PhantomData<fn(&'ctx Context) -> &'ctx Context>,
}

impl<'ctx> Blas<'ctx> {
    /// Loads libcublasLt from `library`, or through the dynamic loader (LD_LIBRARY_PATH) when None.
    pub fn new(ctx: &'ctx Context, library: Option<&Path>) -> Result<Self> {
        Self::with_library_tuned(ctx, CublasLt::load(library)?, None, 0)
    }

    pub fn new_tuned(
        ctx: &'ctx Context,
        library: Option<&Path>,
        tuning: &CublasTuning,
        workspace_bytes: usize,
    ) -> Result<Self> {
        Self::with_library_tuned(ctx, CublasLt::load(library)?, Some(tuning), workspace_bytes)
    }

    #[cfg(test)]
    pub(crate) fn with_library(ctx: &'ctx Context, library: Rc<CublasLt>) -> Result<Self> {
        Self::with_library_tuned(ctx, library, None, 0)
    }

    pub(crate) fn with_library_tuned(
        ctx: &'ctx Context,
        library: Rc<CublasLt>,
        tuning: Option<&CublasTuning>,
        workspace_bytes: usize,
    ) -> Result<Self> {
        ctx.make_current()?;
        let handle = library.create()?;
        let info = ctx.device_info();
        let metadata = CublasTuningMetadata {
            cublaslt_version: library.version()?,
            compute_capability_major: u32::try_from(info.compute_capability_major)
                .map_err(|_| CudaError::Tuning("negative compute capability major".to_owned()))?,
            compute_capability_minor: u32::try_from(info.compute_capability_minor)
                .map_err(|_| CudaError::Tuning("negative compute capability minor".to_owned()))?,
            device_name: info.name,
        };
        let blas = Self {
            context: ctx,
            library,
            handle,
            metadata,
            plans: RefCell::new(HashMap::new()),
            brand: PhantomData,
        };
        if let Some(tuning) = tuning {
            tuning.validate_metadata(&blas.metadata)?;
            for entry in &tuning.entries {
                let shape = entry.shape;
                let plan = blas.library.plan_tuned(
                    blas.handle,
                    shape.m,
                    shape.n,
                    shape.k,
                    &entry.algorithm,
                    workspace_bytes,
                )?;
                blas.plans
                    .borrow_mut()
                    .insert([shape.m, shape.n, shape.k], plan);
            }
        }
        Ok(blas)
    }

    pub fn tuning_metadata(&self) -> &CublasTuningMetadata {
        &self.metadata
    }

    pub fn validate_tuned(
        &self,
        shape: CublasShape,
        algorithm: &super::CublasAlgorithm,
        workspace_bytes: usize,
    ) -> Result<()> {
        let plan = self.library.plan_tuned(
            self.handle,
            shape.m,
            shape.n,
            shape.k,
            algorithm,
            workspace_bytes,
        )?;
        self.library.destroy_plan(&plan)
    }

    #[allow(clippy::too_many_arguments)]
    fn validate_gemm(
        x: &DeviceBuffer<'ctx, u16>,
        w: &DeviceBuffer<'ctx, u16>,
        y: &DeviceBuffer<'ctx, u16>,
        m: u32,
        n: u32,
        k: u32,
    ) -> Result<()> {
        if m == 0 || n == 0 || k == 0 {
            return Err(CudaError::InvalidLaunch("GEMM dimensions must be nonzero"));
        }
        for (what, buffer, rows, cols) in [
            ("GEMM input", x, m, k),
            ("GEMM weight", w, n, k),
            ("GEMM output", y, m, n),
        ] {
            let needed = (rows as usize)
                .checked_mul(cols as usize)
                .ok_or(CudaError::SizeOverflow(what))?;
            if buffer.len() < needed {
                return Err(CudaError::InvalidLength {
                    what,
                    expected: needed,
                    actual: buffer.len(),
                });
            }
        }
        Ok(())
    }

    /// Enqueues row-major `y[m,n] = x[m,k] * w[n,k]^T` on `stream`. Descriptors and the selected
    /// algorithm are cached per shape. Tuned plans are validated when `Blas` is constructed;
    /// unmatched shapes retain the original one-result heuristic fallback.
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
        self.context.make_current()?;
        Self::validate_gemm(x, w, y, m, n, k)?;
        let key = [m, n, k];
        if !self.plans.borrow().contains_key(&key) {
            let plan = self
                .library
                .plan(self.handle, m, n, k, workspace.byte_len())?;
            self.plans.borrow_mut().insert(key, plan);
        }
        let plans = self.plans.borrow();
        let plan = &plans[&key];
        self.matmul(stream, workspace, x, w, y, plan)
    }

    fn matmul(
        &self,
        stream: &Stream<'ctx>,
        workspace: &DeviceBuffer<'ctx, u8>,
        x: &DeviceBuffer<'ctx, u16>,
        w: &DeviceBuffer<'ctx, u16>,
        y: &DeviceBuffer<'ctx, u16>,
        plan: &Plan,
    ) -> Result<()> {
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
            w.allocation.pointer.get(),
            x.allocation.pointer.get(),
            y.allocation.pointer.get(),
            workspace.allocation.pointer.get(),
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

    #[allow(clippy::too_many_arguments)]
    pub fn tune_bf16(
        &self,
        stream: &Stream<'ctx>,
        workspace: &DeviceBuffer<'ctx, u8>,
        x: &DeviceBuffer<'ctx, u16>,
        w: &DeviceBuffer<'ctx, u16>,
        y: &DeviceBuffer<'ctx, u16>,
        shape: CublasShape,
        repetitions: usize,
    ) -> Result<Vec<CublasMeasurement>> {
        self.context.make_current()?;
        if repetitions == 0 {
            return Err(CudaError::InvalidLaunch(
                "cuBLASLt tuning needs repetitions",
            ));
        }
        Self::validate_gemm(x, w, y, shape.m, shape.n, shape.k)?;
        let (mut plan, candidates) = self.library.candidates(
            self.handle,
            shape.m,
            shape.n,
            shape.k,
            workspace.byte_len(),
        )?;
        let l2_scratch = self.context.allocate::<u8>(TUNING_L2_SCRATCH_BYTES)?;
        let measured = (|| {
            let mut measurements = Vec::with_capacity(candidates.len());
            for candidate in candidates {
                plan.use_candidate(&candidate);
                for _ in 0..3 {
                    self.matmul(stream, workspace, x, w, y, &plan)?;
                }
                let mut samples = Vec::with_capacity(repetitions);
                for _ in 0..repetitions {
                    stream.memset(&l2_scratch, 0)?;
                    let start = stream.record_event()?;
                    for _ in 0..TUNING_BATCH_REPETITIONS {
                        self.matmul(stream, workspace, x, w, y, &plan)?;
                    }
                    let end = stream.record_event()?;
                    end.synchronize()?;
                    samples.push(
                        f64::from(start.elapsed_time(&end)?)
                            / 1000.0
                            / TUNING_BATCH_REPETITIONS as f64,
                    );
                }
                samples.sort_by(f64::total_cmp);
                measurements.push(CublasMeasurement {
                    shape,
                    algorithm: candidate,
                    median_seconds: samples[samples.len() / 2],
                });
            }
            Ok(measurements)
        })();
        let destroyed = self.library.destroy_plan(&plan);
        let measurements = measured?;
        destroyed?;
        Ok(measurements)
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
        let _ = self.library.destroy(self.handle);
    }
}
