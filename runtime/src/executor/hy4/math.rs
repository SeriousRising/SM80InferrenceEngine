//! The short-prefix CUDA path streams BF16 matrix tiles into cuBLASLt. Keeping
//! the checkpoint mmap in its original precision bounds VRAM even for the LM head.
//! The ordered control uses portable reductions measured on the pinned one- and
//! three-token CPU fixtures. The CUDA driver can JIT the embedded SM80 PTX.
use super::ordered::{HeadKernels, Product, enqueue};
use super::weights::Matrix;
use crate::cuda::{Blas, Context, DeviceBuffer, Element, Function, Stream};
use crate::executor::e1::f32_to_bf16;
use crate::reference::decode_bf16;
use std::path::Path;

pub const TILE_ELEMENTS: usize = 4 * 1024 * 1024;
pub const WORKSPACE_BYTES: usize = 8 << 20;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Arithmetic {
    Fp32,
    Bf16,
}
impl Arithmetic {
    pub fn name(self) -> &'static str {
        match self {
            Self::Fp32 => "fp32",
            Self::Bf16 => "bf16",
        }
    }
    #[inline]
    pub(super) fn cast(self, x: f32) -> f32 {
        match self {
            Self::Fp32 => x,
            Self::Bf16 => decode_bf16(f32_to_bf16(x)),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Backend {
    Cuda,
    CudaOrdered,
    CpuF32,
    CpuBf16,
}

impl Backend {
    pub fn uses_cuda(self) -> bool {
        matches!(self, Self::Cuda | Self::CudaOrdered)
    }
    pub fn arithmetic(self) -> Arithmetic {
        match self {
            Self::CpuF32 => Arithmetic::Fp32,
            _ => Arithmetic::Bf16,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::Cuda => "cuda-bf16-f32acc",
            Self::CudaOrdered => "cuda-ordered-bf16-f32acc",
            Self::CpuF32 => "cpu-f32",
            Self::CpuBf16 => "cpu-bf16",
        }
    }
}

pub(super) enum Math<'a> {
    Cuda(CudaMath<'a>),
    CpuF32,
    CpuBf16,
}

pub(super) struct CudaMath<'a> {
    context: &'a Context,
    stream: Stream<'a>,
    projection: Projection<'a>,
}

enum Projection<'a> {
    Blas(Blas<'a>, DeviceBuffer<'a, u8>),
    Ordered(Function<'a>),
}

impl<'a> Math<'a> {
    pub fn new(ctx: Option<&'a Context>, library: Option<&Path>) -> Result<Self, String> {
        Self::for_backend(
            if ctx.is_some() {
                Backend::Cuda
            } else {
                Backend::CpuF32
            },
            ctx,
            library,
        )
    }

    pub fn for_backend(
        backend: Backend,
        ctx: Option<&'a Context>,
        library: Option<&Path>,
    ) -> Result<Self, String> {
        if backend == Backend::CpuF32 {
            return Ok(Self::CpuF32);
        }
        if backend == Backend::CpuBf16 {
            return Ok(Self::CpuBf16);
        }
        let ctx = ctx.ok_or("missing Hy4 CUDA context")?;
        let info = ctx.device_info();
        if (info.compute_capability_major, info.compute_capability_minor) != (8, 0) {
            return Err(format!(
                "Hy4 CUDA requires SM80, device {} is sm{}{}",
                info.ordinal, info.compute_capability_major, info.compute_capability_minor
            ));
        }
        let setup = || -> crate::cuda::Result<_> {
            let projection = if backend == Backend::CudaOrdered {
                Projection::Ordered(
                    ctx.load_module(include_bytes!("ordered_bf16.ptx"))?
                        .get_function("hy4_ordered_bf16")?,
                )
            } else {
                Projection::Blas(Blas::new(ctx, library)?, ctx.allocate(WORKSPACE_BYTES)?)
            };
            Ok(CudaMath {
                context: ctx,
                stream: ctx.stream()?,
                projection,
            })
        };
        setup().map(Self::Cuda).map_err(|e| e.to_string())
    }

    pub fn arithmetic(&self) -> Arithmetic {
        match self {
            Self::CpuF32 => Arithmetic::Fp32,
            _ => Arithmetic::Bf16,
        }
    }

    pub fn project(&self, x: &[f32], w: Matrix<'_>) -> Result<Vec<f32>, String> {
        let mut out = self.project_f32(x, w)?;
        let a = self.arithmetic();
        if a == Arithmetic::Bf16 {
            for v in &mut out {
                *v = a.cast(*v);
            }
        }
        Ok(out)
    }

    pub fn project_f32(&self, x: &[f32], w: Matrix<'_>) -> Result<Vec<f32>, String> {
        self.multiply(x, w, false)
    }

    /// Shared language-model head explicitly projects FP32 activations onto
    /// widened checkpoint BF16 weights, even for a BF16 backbone.
    pub fn project_head(&self, x: &[f32], w: Matrix<'_>) -> Result<Vec<f32>, String> {
        if !matches!(w.data, super::weights::MatrixData::Bf16(_)) {
            return Err("Hy4 shared LM head requires native BF16 weights".into());
        }
        self.multiply(x, w, true)
    }

    fn multiply(&self, x: &[f32], w: Matrix<'_>, head: bool) -> Result<Vec<f32>, String> {
        if x.is_empty() || !x.len().is_multiple_of(w.k) {
            return Err(format!(
                "matrix input has {} elements for width {}",
                x.len(),
                w.k
            ));
        }
        let m = x.len() / w.k;
        let mut out = vec![0.; m * w.n];
        let tile_rows = (TILE_ELEMENTS / w.k).max(1);
        match self {
            Self::CpuF32 | Self::CpuBf16 => {
                let a = if head {
                    Arithmetic::Fp32
                } else {
                    self.arithmetic()
                };
                let rounded;
                let x = if a == Arithmetic::Bf16 {
                    rounded = x.iter().map(|&v| a.cast(v)).collect::<Vec<_>>();
                    &rounded[..]
                } else {
                    x
                };
                // The pinned [512,3072] FP32 router changes from dot4 to
                // 192-column panels at four logical rows, as does the LM head.
                let router = w.n == super::EXPERTS && w.k == super::HIDDEN;
                let panels = (m >= 4 && (head || router))
                    || (matches!(m, 6 | 7) && w.n >= 512)
                    || (m >= 6 && w.n == 14336 && w.k == 512);
                for start in (0..w.n).step_by(tile_rows) {
                    let end = (start + tile_rows).min(w.n);
                    let wt = w.tile(start..end, |v| a.cast(v));
                    for (input, row) in x.chunks_exact(w.k).zip(out.chunks_exact_mut(w.n)) {
                        for (dest, weight) in row[start..end].iter_mut().zip(wt.chunks_exact(w.k)) {
                            *dest = if a == Arithmetic::Bf16 {
                                dot_bf16(input, weight, m)
                            } else if panels {
                                dot_fma_panels(input, weight)
                            } else {
                                dot4(input, weight, m == 1)
                            };
                        }
                    }
                }
            }
            Self::Cuda(gpu) => {
                gpu.gemm(x, &w, tile_rows, &mut out, head)
                    .map_err(|e| e.to_string())?;
            }
        }
        Ok(out)
    }
}

impl<'a> CudaMath<'a> {
    fn upload<T: Element>(&self, src: &[T]) -> crate::cuda::Result<DeviceBuffer<'a, T>> {
        let mut staging = self.context.allocate_pinned(src.len())?;
        staging.as_mut_slice()?.copy_from_slice(src);
        let dst = self.context.allocate(src.len())?;
        self.stream.copy_from_host(&staging, &dst)?;
        Ok(dst)
    }

    fn gemm(
        &self,
        x: &[f32],
        w: &Matrix<'_>,
        tile_rows: usize,
        out: &mut [f32],
        head: bool,
    ) -> crate::cuda::Result<()> {
        let m = x.len() / w.k;
        enum Input<'a> {
            Head(DeviceBuffer<'a, f32>, HeadKernels<'a>),
            Backbone(DeviceBuffer<'a, u16>),
        }
        let input = if head {
            Input::Head(self.upload(x)?, HeadKernels::load(self.context)?)
        } else {
            Input::Backbone(self.upload(&x.iter().copied().map(f32_to_bf16).collect::<Vec<_>>())?)
        };
        for first in (0..w.n).step_by(tile_rows) {
            let end = (first + tile_rows).min(w.n);
            let n = end - first;
            let weight = self.upload(&w.tile(first..end, f32_to_bf16))?;
            let result = self.context.allocate::<f32>(m * n)?;
            match (&input, &self.projection) {
                (Input::Head(input, kernels), _) => {
                    kernels.run(&self.stream, input, &weight, &result, m, n, w.k, m)?
                }
                (Input::Backbone(input), Projection::Blas(blas, workspace)) => blas
                    .gemm_bf16_to_f32(
                        &self.stream,
                        workspace,
                        input,
                        &weight,
                        &result,
                        m as u32,
                        n as u32,
                        w.k as u32,
                    )?,
                (Input::Backbone(input), Projection::Ordered(kernel)) => enqueue(
                    &self.stream,
                    kernel,
                    input,
                    &weight,
                    &result,
                    m,
                    n,
                    w.k,
                    Product::Bf16 { narrow: false },
                )?,
            }
            let host = self.context.allocate_pinned(m * n)?;
            self.stream.copy_to_host(&result, &host)?;
            for (to, from) in out
                .chunks_exact_mut(w.n)
                .zip(host.as_slice()?.chunks_exact(n))
            {
                to[first..end].copy_from_slice(from);
            }
        }
        Ok(())
    }
}

// The pinned vocabulary head (four or more rows) and measured wide DFly
// matrices use K panels with independent FP32 fused accumulation in each.
fn dot_fma_panels(x: &[f32], weight: &[f32]) -> f32 {
    x.chunks(192)
        .zip(weight.chunks(192))
        .map(|(x, w)| {
            x.iter()
                .zip(w)
                .fold(0f32, |sum, (&x, &w)| x.mul_add(w, sum))
        })
        .sum()
}

pub(super) fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut lanes = [0.; 8];
    for (av, bv) in a.chunks_exact(8).zip(b.chunks_exact(8)) {
        for i in 0..8 {
            lanes[i] += av[i] * bv[i];
        }
    }
    let end = a.len() / 8 * 8;
    lanes.into_iter().sum::<f32>()
        + a[end..]
            .iter()
            .zip(&b[end..])
            .map(|(u, v)| u * v)
            .sum::<f32>()
}

// Small FP32 projections in the pinned CPU reference reduce four independent
// product lanes. The order matters at the four-stream residual's BF16 rounding.
pub(super) fn dot4(a: &[f32], b: &[f32], single: bool) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut sums = [0f32; 4];
    let start = if single { a.len().min(4) } else { 0 };
    for i in 0..start {
        sums[0] += a[i] * b[i];
    }
    let (a, b) = (&a[start..], &b[start..]);
    for (x, w) in a.chunks_exact(4).zip(b.chunks_exact(4)) {
        for i in 0..4 {
            sums[i] += x[i] * w[i];
        }
    }
    let tail = a.len() / 4 * 4;
    ((sums[0] + sums[2]) + (sums[1] + sums[3])) + dot(&a[tail..], &b[tail..])
}

// The pinned CPU BF16 oracle uses 16 FP32 lanes of paired BF16 products.
// Its dot instruction accumulates the high member before the low one, then
// horizontally reduces the lanes. BF16 products are exact in FP32 here.
pub(super) fn dot_bf16(a: &[f32], b: &[f32], rows: usize) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    if rows > 1 {
        // The batched primitive vectorizes across outputs instead of K.
        let block = bf16_k_block(a.len());
        let mut result = 0.;
        for (x, w) in a.chunks(block).zip(b.chunks(block)) {
            let mut sum = 0.;
            for (u, v) in x.chunks_exact(2).zip(w.chunks_exact(2)) {
                sum += u[1] * v[1];
                sum += u[0] * v[0];
            }
            if x.len() % 2 == 1 {
                sum += x[x.len() - 1] * w[w.len() - 1];
            }
            result += sum;
        }
        return result;
    }
    let mut sums = [0f32; 16];
    for (x, y) in a.chunks_exact(32).zip(b.chunks_exact(32)) {
        for (i, sum) in sums.iter_mut().enumerate() {
            let lo = 2 * i;
            *sum += x[lo + 1] * y[lo + 1];
            *sum += x[lo] * y[lo];
        }
    }
    for i in 0..8 {
        sums[i] += sums[i + 8];
    }
    for i in 0..4 {
        sums[i] += sums[i + 4];
    }
    let partial = (sums[0] + sums[1]) + (sums[2] + sums[3]);
    let tail = a.len() / 32 * 32;
    partial + dot(&a[tail..], &b[tail..])
}

pub(super) fn bf16_k_block(k: usize) -> usize {
    if k <= 1024 { 512 } else { 1024 }
}

pub(super) fn inv_rms(row: &[f32], eps: f32) -> f32 {
    (ordered_sum(row, |v| v * v) / row.len() as f32 + eps)
        .sqrt()
        .recip()
}

// ATen's contiguous FP32 sum uses four vectors of eight values, accumulated
// in groups of sixteen. The largest norm in this checkpoint is 12,288 wide.
pub(super) fn ordered_sum(row: &[f32], value: impl Fn(f32) -> f32) -> f32 {
    let mut levels = [[0f32; 32]; 3];
    let mut vectors = row.chunks_exact(32);
    for (block, values) in vectors.by_ref().enumerate() {
        for (sum, &v) in levels[0].iter_mut().zip(values) {
            *sum += value(v);
        }
        if (block + 1) % 16 == 0 {
            let current = std::mem::replace(&mut levels[0], [0.; 32]);
            for (to, value) in levels[1].iter_mut().zip(current) {
                *to += value;
            }
            if (block + 1) % 256 == 0 {
                let current = std::mem::replace(&mut levels[1], [0.; 32]);
                for (to, value) in levels[2].iter_mut().zip(current) {
                    *to += value;
                }
            }
        }
    }
    let mut partial =
        std::array::from_fn::<_, 32, _>(|i| (levels[0][i] + levels[1][i]) + levels[2][i]);
    let mut rest = vectors.remainder().chunks_exact(8);
    for values in rest.by_ref() {
        for (to, &v) in partial.iter_mut().zip(values) {
            *to += value(v);
        }
    }
    let mut sum = rest.remainder().iter().map(|&v| value(v)).sum::<f32>();
    for i in 0..8 {
        sum += ((partial[i] + partial[8 + i]) + partial[16 + i]) + partial[24 + i];
    }
    sum
}

pub(super) fn rms(x: &mut [f32], gain: &[f32], eps: f32, a: Arithmetic) {
    for row in x.chunks_exact_mut(gain.len()) {
        let inv = inv_rms(row, eps);
        for (v, w) in row.iter_mut().zip(gain) {
            *v = a.cast(a.cast(*v * inv) * w);
        }
    }
}

/// torch.nn.RMSNorm and compiled AngelSpec keep the affine multiply in FP32.
pub(super) fn rms_affine(x: &mut [f32], gain: &[f32], eps: f32, a: Arithmetic) {
    for row in x.chunks_exact_mut(gain.len()) {
        let inv = inv_rms(row, eps);
        for (v, w) in row.iter_mut().zip(gain) {
            *v = a.cast(*v * inv * w);
        }
    }
}

pub(super) fn sigmoid(v: f32) -> f32 {
    1. / (1. + (-v).exp())
}

pub(super) fn vector_exp(x: f32, arithmetic: Arithmetic) -> f32 {
    match arithmetic {
        Arithmetic::Fp32 => super::aten_exp::exp(x),
        Arithmetic::Bf16 => x.exp(),
    }
}

pub(super) fn vector_sigmoid(x: f32, arithmetic: Arithmetic) -> f32 {
    1. / (1. + vector_exp(-x, arithmetic))
}

pub(super) fn silu(x: f32, arithmetic: Arithmetic) -> f32 {
    x / (1. + vector_exp(-x, arithmetic))
}
