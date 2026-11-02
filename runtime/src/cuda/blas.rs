use std::cell::RefCell;
use std::collections::HashMap;
use std::marker::PhantomData;
use std::path::Path;
use std::rc::Rc;

use super::cublaslt::{CublasLt, Handle, Plan};
use super::{Context, CudaError, DeviceBuffer, Resource, Result, Stream};

/// cuBLASLt BF16 GEMMs with FP32 accumulation, loaded at runtime like the driver.
pub struct Blas<'ctx> {
    context: &'ctx Context,
    library: Rc<CublasLt>,
    handle: Handle,
    plans: RefCell<HashMap<[u32; 3], Plan>>,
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
            brand: PhantomData,
        })
    }

    /// Enqueues row-major `y[m,n] = x[m,k] * w[n,k]^T` on `stream`. Descriptors and the heuristic's
    /// algorithm are cached per shape, so only the first call for a shape queries the heuristic.
    /// Capture safety: that first call (descriptor creation plus heuristic query) is illegal
    /// during stream capture, so a shape must run eagerly once before it is captured; with a
    /// cached plan and the caller's fixed workspace the matmul enqueue itself is capturable.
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
        let key = [m, n, k];
        if !self.plans.borrow().contains_key(&key) {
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
