//! SM80 fidelity operators over resident, contiguous device buffers. These
//! enqueue on the caller's stream and neither allocate nor synchronize.
use super::math::bf16_k_block;
use super::{HIDDEN, ORDERED_HEAD_PTX, STREAM_WIDTH, STREAMS};
use crate::cuda::{
    self, Context, CudaError, DeviceBuffer, Element, Function, LaunchConfig, Stream,
};

pub(crate) const ORDERED_HC_PTX: &[u8] = include_bytes!("ordered_hc.ptx");

pub(crate) fn load_ordered_norm(ctx: &Context) -> cuda::Result<Function<'_>> {
    ctx.load_module(ORDERED_HC_PTX)?.get_function("hy4_ordered_norm")
}

pub(crate) struct OrderedDevice<'ctx> {
    product: Function<'ctx>,
    logits: HeadKernels<'ctx>,
    hc: Function<'ctx>,
    rms: Function<'ctx>,
    widen_bf16: Function<'ctx>,
}

fn capacity(len: usize, rows: usize, width: usize, label: &str) -> Result<(), String> {
    if rows == 0 || width == 0 || rows.checked_mul(width).is_none_or(|count| count > len) {
        return Err(format!(
            "Hy4 ordered {label} needs {rows}x{width} elements, buffer has {len}"
        ));
    }
    Ok(())
}

fn grid_x(value: usize) -> Result<u32, String> {
    if !(1..=i32::MAX as usize).contains(&value) {
        return Err(format!("Hy4 ordered grid X is out of range: {value}"));
    }
    Ok(value as u32)
}

// The reference uses a distinct FP32 projection for its shared vocabulary head.
// Retain the logical batch size when the resident consumer requests row tiles.
pub(super) struct HeadKernels<'ctx> {
    single: Function<'ctx>,
    batched: Function<'ctx>,
}

impl<'ctx> HeadKernels<'ctx> {
    pub(super) fn load(ctx: &'ctx Context) -> cuda::Result<Self> {
        let module = ctx.load_module(ORDERED_HEAD_PTX)?;
        Ok(Self {
            single: module.get_function("hy4_ordered_fp32_head")?,
            batched: module.get_function("hy4_ordered_fp32_batched_head")?,
        })
    }

    pub(super) fn run(
        &self,
        stream: &Stream<'ctx>,
        x: &DeviceBuffer<'ctx, f32>,
        weight: &DeviceBuffer<'ctx, u16>,
        out: &DeviceBuffer<'ctx, f32>,
        m: usize,
        n: usize,
        k: usize,
        logical_rows: usize,
    ) -> cuda::Result<()> {
        if logical_rows < m {
            return Err(CudaError::InvalidLaunch(
                "Hy4 head tile exceeds its logical batch",
            ));
        }
        let (kernel, mode) = if logical_rows == 1 {
            (&self.single, Product::HeadSingle)
        } else {
            (
                &self.batched,
                Product::HeadBatch(if logical_rows < 4 { 0 } else { 192 }),
            )
        };
        enqueue(stream, kernel, x, weight, out, m, n, k, mode)
    }
}

pub(super) enum Product {
    Bf16 { narrow: bool },
    HeadSingle,
    HeadBatch(u32),
}

pub(super) fn enqueue<'ctx, X: Element, Y: Element>(
    stream: &Stream<'ctx>,
    kernel: &Function<'ctx>,
    x: &DeviceBuffer<'ctx, X>,
    weight: &DeviceBuffer<'ctx, u16>,
    out: &DeviceBuffer<'ctx, Y>,
    m: usize,
    n: usize,
    k: usize,
    mode: Product,
) -> cuda::Result<()> {
    for (rows, width, actual, what) in [
        (m, k, x.len(), "Hy4 projection input"),
        (n, k, weight.len(), "Hy4 projection weight"),
        (m, n, out.len(), "Hy4 projection output"),
    ] {
        let expected = rows
            .checked_mul(width)
            .ok_or(CudaError::SizeOverflow(what))?;
        if expected == 0 || actual < expected {
            return Err(CudaError::InvalidLength {
                what,
                expected,
                actual,
            });
        }
    }
    let (threads, alignment) = match mode {
        Product::Bf16 { .. } => (16, 32),
        Product::HeadSingle => (4, 4),
        Product::HeadBatch(_) => (1, 4),
    };
    if !k.is_multiple_of(alignment)
        || n * k > u32::MAX as usize
        || k > i32::MAX as usize
        || n > i32::MAX as usize
    {
        return Err(CudaError::InvalidLaunch(
            "invalid Hy4 ordered projection K alignment or matrix index extent",
        ));
    }
    let limit = 65535.min(u32::MAX as usize / n.max(k));
    if limit < 3 && m > limit {
        return Err(CudaError::InvalidLaunch(
            "Hy4 ordered projection row indexing exceeds 32 bits",
        ));
    }
    let mut start = 0;
    while start < m {
        let count = projection_chunk(m - start, limit);
        let mut args = vec![
            x.as_arg_at(start * k)?,
            weight.as_arg(),
            out.as_arg_at(start * n)?,
            (k as u32).into(),
        ];
        match mode {
            Product::Bf16 { narrow } => {
                args.extend([(bf16_k_block(k) as u32).into(), u32::from(narrow).into()])
            }
            Product::HeadSingle => (),
            Product::HeadBatch(width) => args.push(width.into()),
        }
        stream.launch(
            kernel,
            LaunchConfig::new([n as u32, count as u32, 1], [threads, 1, 1], 0),
            &args,
        )?;
        start += count;
    }
    Ok(())
}

impl<'ctx> OrderedDevice<'ctx> {
    pub(crate) fn new(ctx: &'ctx Context) -> Result<Self, String> {
        let info = ctx.device_info();
        if (info.compute_capability_major, info.compute_capability_minor) != (8, 0) {
            return Err(format!(
                "Hy4 ordered kernels require SM80; device {} is sm{}{}",
                info.ordinal, info.compute_capability_major, info.compute_capability_minor
            ));
        }
        let load = || -> crate::cuda::Result<Self> {
            let hc = ctx.load_module(ORDERED_HC_PTX)?;
            Ok(Self {
                product: ctx
                    .load_module(include_bytes!("ordered_bf16.ptx"))?
                    .get_function("hy4_ordered_bf16")?,
                logits: HeadKernels::load(ctx)?,
                hc: hc.get_function("hy4_ordered_hc")?,
                rms: hc.get_function("hy4_ordered_norm")?,
                widen_bf16: hc.get_function("hy4_widen_bf16")?,
            })
        };
        load().map_err(|e| e.to_string())
    }

    /// BF16 [M,K] x BF16 [N,K] with one round-to-nearest-even output cast.
    pub(crate) fn run(
        &self,
        stream: &Stream<'ctx>,
        x: &DeviceBuffer<'ctx, u16>,
        weight: &DeviceBuffer<'ctx, u16>,
        out: &DeviceBuffer<'ctx, u16>,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<(), String> {
        enqueue(
            stream,
            &self.product,
            x,
            weight,
            out,
            m,
            n,
            k,
            Product::Bf16 { narrow: true },
        )
        .map_err(|e| e.to_string())
    }

    /// Preserve the reduction of a complete logical head when reading a row tile.
    pub(crate) fn head_rows(
        &self,
        stream: &Stream<'ctx>,
        x: &DeviceBuffer<'ctx, f32>,
        weight: &DeviceBuffer<'ctx, u16>,
        out: &DeviceBuffer<'ctx, f32>,
        m: usize,
        n: usize,
        k: usize,
        logical_rows: usize,
    ) -> Result<(), String> {
        self.logits
            .run(stream, x, weight, out, m, n, k, logical_rows)
            .map_err(|e| e.to_string())
    }

    pub(crate) fn widen(
        &self,
        stream: &Stream<'ctx>,
        x: &DeviceBuffer<'ctx, u16>,
        out: &DeviceBuffer<'ctx, f32>,
        count: usize,
    ) -> Result<(), String> {
        capacity(x.len(), 1, count, "widen input")?;
        capacity(out.len(), 1, count, "widen output")?;
        stream
            .launch(
                &self.widen_bf16,
                LaunchConfig::one_dimensional(grid_x(count.div_ceil(128))?, 128),
                &[x.as_arg(), out.as_arg(), (count as u64).into()],
            )
            .map_err(|e| e.to_string())
    }

    /// Target sandwich RMSNorm rounds to BF16 before multiplying the learned gain.
    pub(crate) fn norm(
        &self,
        stream: &Stream<'ctx>,
        x: &DeviceBuffer<'ctx, u16>,
        gain: &DeviceBuffer<'ctx, u16>,
        out: &DeviceBuffer<'ctx, u16>,
        rows: usize,
        width: usize,
    ) -> Result<(), String> {
        if !width.is_multiple_of(32) || width > STREAM_WIDTH {
            return Err(format!("unsupported Hy4 ordered RMSNorm width {width}"));
        }
        capacity(x.len(), rows, width, "RMSNorm input")?;
        capacity(gain.len(), 1, width, "RMSNorm gain")?;
        capacity(out.len(), rows, width, "RMSNorm output")?;
        stream
            .launch(
                &self.rms,
                LaunchConfig::one_dimensional(grid_x(rows)?, 32),
                &[
                    x.as_arg(),
                    gain.as_arg(),
                    out.as_arg(),
                    (width as i32).into(),
                ],
            )
            .map_err(|e| e.to_string())
    }

    pub(crate) fn hc_pre(
        &self,
        stream: &Stream<'ctx>,
        x: &DeviceBuffer<'ctx, u16>,
        weight: &DeviceBuffer<'ctx, f32>,
        base: &DeviceBuffer<'ctx, f32>,
        scale: &DeviceBuffer<'ctx, f32>,
        post: &DeviceBuffer<'ctx, f32>,
        collapsed: &DeviceBuffer<'ctx, u16>,
        rows: usize,
    ) -> Result<(), String> {
        self.mix(stream, x, weight, base, scale, Some(post), collapsed, rows)
    }

    pub(crate) fn hc_head(
        &self,
        stream: &Stream<'ctx>,
        x: &DeviceBuffer<'ctx, u16>,
        weight: &DeviceBuffer<'ctx, f32>,
        base: &DeviceBuffer<'ctx, f32>,
        scale: &DeviceBuffer<'ctx, f32>,
        collapsed: &DeviceBuffer<'ctx, u16>,
        rows: usize,
    ) -> Result<(), String> {
        self.mix(stream, x, weight, base, scale, None, collapsed, rows)
    }

    fn mix(
        &self,
        stream: &Stream<'ctx>,
        x: &DeviceBuffer<'ctx, u16>,
        weight: &DeviceBuffer<'ctx, f32>,
        base: &DeviceBuffer<'ctx, f32>,
        scale: &DeviceBuffer<'ctx, f32>,
        post: Option<&DeviceBuffer<'ctx, f32>>,
        collapsed: &DeviceBuffer<'ctx, u16>,
        rows: usize,
    ) -> Result<(), String> {
        let groups = if post.is_some() { 2 } else { 1 };
        let gates = groups * STREAMS;
        capacity(x.len(), rows, STREAM_WIDTH, "iHC input")?;
        capacity(weight.len(), gates, STREAM_WIDTH, "iHC weights")?;
        capacity(base.len(), 1, gates, "iHC base")?;
        capacity(scale.len(), 1, groups, "iHC scale")?;
        capacity(collapsed.len(), rows, HIDDEN, "iHC collapsed")?;
        if let Some(post) = post {
            capacity(post.len(), rows, STREAMS, "iHC post gates")?;
        }
        stream
            .launch(
                &self.hc,
                LaunchConfig::one_dimensional(grid_x(rows)?, 32),
                &[
                    x.as_arg(),
                    weight.as_arg(),
                    base.as_arg(),
                    scale.as_arg(),
                    post.map_or_else(|| 0u64.into(), |p| p.as_arg()),
                    collapsed.as_arg(),
                    (gates as i32).into(),
                ],
            )
            .map_err(|e| e.to_string())
    }
}

// The pinned GEMV and GEMM use different reduction orders. Keep every chunk of
// a batched call batched, including a final pair across the CUDA grid-Y limit.
fn projection_chunk(remaining: usize, limit: usize) -> usize {
    if remaining == limit + 1 {
        limit - 1
    } else {
        remaining.min(limit)
    }
}
