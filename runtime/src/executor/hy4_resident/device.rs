//! Device resources shared by the layer, Engram and attention operators.
use super::super::TensorBuffer;
use super::dequant_cache;
use super::kernels::Kernels;
use super::index_scores::{IndexScores, IndexScoresSource, ScoreDispatches};
use super::ordered_ihc::OrderedIhc;
use super::ordered_projection_prefill::{ProjectionPrefill, ProjectionQ1};
use super::q1_expand::Q1Expand;
use crate::cuda::{Blas, Context, DeviceBuffer, Element, Function, KernelArg, Stream};
use crate::execution_package::{DType, hy4::ReferencePackage};
use crate::executor::hy4::OrderedDevice;
use crate::host_tensors::{DeviceRangeSource, drop_device_range_page_cache};
use crate::hy4_cache::{CacheLayout, Span, TargetPlan};
use crate::hy4_startup as startup;
use sha2::{Digest, Sha256};
use std::{cell::Cell, collections::HashMap};
use std::os::unix::fs::FileExt;
use std::path::Path;

pub(super) const BLAS_BYTES: usize = 8 << 20;
#[cfg(test)]
#[path = "../../hy4_startup/device_tests.rs"]
mod startup_tests;
#[cfg(test)]
#[path = "dequant_cache_tests.rs"]
mod dequant_cache_tests;
// Largest native FP8 projection is the sliding layer gate or output projection.
pub(super) const DEQUANT_ELEMENTS: usize = 64 * 256 * 3072;

pub(super) fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}

pub(super) fn read_pinned(dir: &Path, name: &str, expected: &str, label: &str) -> Result<Vec<u8>, String> {
    let path = dir.join(name);
    let bytes = std::fs::read(&path).map_err(|e| format!("{label} {}: {e}", path.display()))?;
    let actual: String = Sha256::digest(&bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    if actual != expected {
        return Err(format!("{label} {name} must match {expected}"));
    }
    Ok(bytes)
}

pub(super) fn alloc<'c, T: Element>(
    ctx: &'c Context,
    rows: usize,
    width: usize,
) -> Result<DeviceBuffer<'c, T>, String> {
    let len = rows
        .checked_mul(width)
        .ok_or("Hy4 allocation length overflow")?;
    ctx.allocate(len).map_err(err)
}

fn upload<'c, T: Element>(
    ctx: &'c Context,
    stream: &Stream<'c>,
    range: &DeviceRangeSource<'_>,
    expected: &[u8; 32],
    name: &str,
) -> Result<DeviceBuffer<'c, T>, String> {
    let width = size_of::<T>();
    let bytes = range.byte_length;
    if bytes == 0 || !bytes.is_multiple_of(width) {
        return Err(format!("invalid byte count for native tensor {name}"));
    }
    let buffer = ctx.allocate::<T>(bytes / width).map_err(err)?;
    let mut staging = ctx
        .allocate_pinned::<T>(buffer.len().min((4 << 20) / width))
        .map_err(err)?;
    let chunk_bytes = staging.byte_len();
    let mut sha = Sha256::new();
    for start in (0..bytes).step_by(chunk_bytes) {
        let len = chunk_bytes.min(bytes - start);
        let chunk = &mut staging.as_mut_bytes().map_err(err)?[..len];
        let offset = range
            .offset
            .checked_add(start as u64)
            .ok_or("tensor range offset overflow")?;
        startup::timed("device_upload_read_sha", || {
            range.file.read_exact_at(chunk, offset)?;
            sha.update(chunk);
            std::io::Result::Ok(())
        })
        .map_err(|e| format!("{name}: {e}"))?;
        startup::h2d("h2d_enqueue", len, || {
            stream.copy_from_host_subrange_async(&staging, 0, &buffer, start / width, len / width)
        })
        .map_err(err)?;
        startup::timed("existing_stream_sync", || stream.synchronize()).map_err(err)?;
    }
    if &<[u8; 32]>::from(sha.finalize()) != expected {
        return Err(format!(
            "checkpoint SHA-256 mismatch during upload of {name}"
        ));
    }
    startup::verified("device_upload_pread_sha", range.path, bytes as u64);
    drop_device_range_page_cache(range);
    Ok(buffer)
}

pub(super) fn routed_parameter(name: &str) -> bool {
    name.strip_prefix("model.layers.")
        .and_then(|s| s.split_once('.'))
        .is_some_and(|(layer, suffix)| layer != "0" && suffix.starts_with("mlp."))
}

struct Weight<'c> {
    shape: Vec<usize>,
    data: TensorBuffer<'c>,
    prefill_bf16: Option<DeviceBuffer<'c, u16>>,
}

pub(super) struct Weights<'c>(HashMap<String, Weight<'c>>);

impl<'c> Weights<'c> {
    pub(super) fn load(
        ctx: &'c Context,
        stream: &Stream<'c>,
        source: &ReferencePackage<'_>,
        span: &std::ops::Range<usize>,
    ) -> Result<Self, String> {
        let mut weights = HashMap::new();
        for desc in &source.manifest().device_tensors {
            // Full ranks own every layer in this span. A checked one-layer replay maps
            // only that layer's authenticated sources from the same complete manifest.
            let layer = desc
                .name
                .strip_prefix("model.layers.")
                .and_then(|s| s.split_once('.'))
                .and_then(|(index, _)| index.parse::<usize>().ok());
            let final_weight = desc.name == "lm_head.weight" || desc.name == "model.norm.weight"
                || desc.name.starts_with("model.hc_head.");
            if layer.is_some_and(|i| !span.contains(&i)) || routed_parameter(&desc.name)
                || (final_weight && span.end != super::LAYERS) {
                continue;
            }
            let (_, ranges) = source
                .host_tensors()
                .device(&desc.name)
                .ok_or_else(|| format!("missing verified tensor {}", desc.name))?;
            let [range] = ranges.as_slice() else {
                return Err(format!(
                    "expected one native checkpoint range for {}",
                    desc.name
                ));
            };
            let expected = desc.ranges[0].sha256.as_bytes();
            let shape = desc
                .shape
                .iter()
                .map(|v| usize::try_from(v.get()).map_err(err))
                .collect::<Result<Vec<_>, _>>()?;
            let data = match desc.dtype {
                DType::Bf16 => {
                    TensorBuffer::Bf16(upload(ctx, stream, range, expected, &desc.name)?)
                }
                DType::F32 => TensorBuffer::F32(upload(ctx, stream, range, expected, &desc.name)?),
                DType::Fp8E4m3 => {
                    TensorBuffer::U8(upload(ctx, stream, range, expected, &desc.name)?)
                }
                dtype => {
                    return Err(format!(
                        "unexpected native dtype {dtype:?} for {}",
                        desc.name
                    ));
                }
            };
            weights.insert(
                desc.name.clone(),
                Weight { shape, data, prefill_bf16: None },
            );
        }
        Ok(Self(weights))
    }

    fn get(&self, name: &str, shape: &[usize]) -> Result<&TensorBuffer<'c>, String> {
        Ok(&self.weight(name, shape)?.data)
    }

    fn weight(&self, name: &str, shape: &[usize]) -> Result<&Weight<'c>, String> {
        let weight = self
            .0
            .get(name)
            .ok_or_else(|| format!("missing resident Hy4 weight {name}"))?;
        if weight.shape != shape {
            return Err(format!(
                "{name}: resident shape {:?}, expected {shape:?}",
                weight.shape
            ));
        }
        Ok(weight)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ProjectionScope {
    Other,
    MultirowPrefill,
    SingletonTarget,
}

pub(super) struct RankDevice<'ctx> {
    pub(super) ctx: &'ctx Context,
    pub(super) stream: Stream<'ctx>,
    pub(super) blas: Blas<'ctx>,
    pub(super) ordered: Option<OrderedDevice<'ctx>>,
    pub(super) ordered_ihc: Option<OrderedIhc<'ctx>>,
    pub(super) projection_prefill: Option<ProjectionPrefill<'ctx>>,
    pub(super) projection_q1: Option<ProjectionQ1<'ctx>>,
    pub(super) q1_expand: Option<Q1Expand<'ctx>>,
    pub(super) cyclic32: Option<Function<'ctx>>,
    pub(super) reuse_dispatches: Cell<super::ReuseDispatches>,
    pub(super) packed_consumer: Option<super::reuse_prefill::PackedConsumer<'ctx>>,
    pub(super) index_scores: Option<IndexScores<'ctx>>,
    pub(super) score_dispatches: Cell<ScoreDispatches>,
    // Set by the checked single-ticket verification scope on this CUDA thread.
    pub(super) independent_q1: bool,
    pub(super) workspace: DeviceBuffer<'ctx, u8>,
    pub(super) cache: DeviceBuffer<'ctx, u8>,
    pub(super) rank: usize,
    pub(super) layout: CacheLayout,
    dequant: DeviceBuffer<'ctx, u16>,
    weights: Weights<'ctx>,
    kernels: Kernels<'ctx>,
}

impl<'c> RankDevice<'c> {
    pub(super) fn independent_q1(&self) -> bool {
        self.independent_q1
    }
    pub(super) fn strict_q1(&self) -> bool {
        self.kernels.mode.strict_q1()
    }
    pub(super) fn reuse_kv_prefill(&self) -> bool {
        self.kernels.mode.reuse_kv_prefill()
    }

    pub(super) fn tiled_rows(&self, rows: usize) -> bool {
        self.kernels.mode.tiled_rows(rows)
    }

    pub(super) fn fidelity(&self) -> bool {
        self.ordered.is_some()
    }
    pub(super) fn new(
        ctx: &'c Context,
        stream: Stream<'c>,
        rank: usize,
        layout: &CacheLayout,
        weights: Weights<'c>,
        kernels: Kernels<'c>,
        blas: Blas<'c>,
    ) -> Result<Self, String> {
        let workspace = ctx.allocate(BLAS_BYTES).map_err(err)?;
        let cache_bytes = usize::try_from(layout.device_bytes()[rank]).map_err(err)?;
        let available = ctx.memory_info().map_err(err)?.0;
        if cache_bytes > available {
            return Err(format!(
                "Hy4 rank {rank} cache needs {cache_bytes} bytes, {available} free after weight load"
            ));
        }
        let cache = ctx.allocate(cache_bytes).map_err(err)?;
        let ordered = if kernels.mode.ordered() {
            Some(OrderedDevice::new(ctx)?)
        } else {
            None
        };
        Ok(Self {
            ctx,
            stream,
            blas,
            ordered,
            ordered_ihc: None,
            projection_prefill: None,
            projection_q1: None,
            q1_expand: None,
            cyclic32: None,
            reuse_dispatches: Cell::default(),
            packed_consumer: None,
            index_scores: None,
            score_dispatches: Cell::default(),
            independent_q1: false,
            workspace,
            cache,
            rank,
            layout: layout.clone(),
            dequant: ctx.allocate(DEQUANT_ELEMENTS).map_err(err)?,
            weights,
            kernels,
        })
    }

    pub(super) fn install_index_scores(&mut self, source: &IndexScoresSource) -> Result<(), String> {
        if !self.kernels.score_controls_pinned {
            return Err(format!("Hy4 tiled index scores requires pinned W8 score, pool and selector on rank {}", self.rank));
        }
        self.index_scores = Some(source.load(self.ctx)?);
        Ok(())
    }

    pub(super) fn bf16(
        &self,
        name: &str,
        shape: &[usize],
    ) -> Result<&DeviceBuffer<'c, u16>, String> {
        match self.weights.get(name, shape)? {
            TensorBuffer::Bf16(b) => Ok(b),
            _ => Err(format!("{name}: expected BF16")),
        }
    }

    pub(super) fn f32(
        &self,
        name: &str,
        shape: &[usize],
    ) -> Result<&DeviceBuffer<'c, f32>, String> {
        match self.weights.get(name, shape)? {
            TensorBuffer::F32(b) => Ok(b),
            _ => Err(format!("{name}: expected FP32")),
        }
    }

    pub(super) fn launch(
        &self,
        name: &str,
        grid: [u32; 3],
        args: &[KernelArg<'c, '_>],
    ) -> Result<(), String> {
        self.kernels.launch(&self.stream, name, grid, args)
    }

    pub(super) fn cache_range(&self, span: Span) -> Result<std::ops::Range<usize>, String> {
        let start = usize::try_from(span.offset).map_err(err)?;
        let bytes = usize::try_from(span.bytes).map_err(err)?;
        let end = start.checked_add(bytes).ok_or("cache span overflow")?;
        if span.rank != self.rank || bytes == 0 || end > self.cache.len() {
            return Err(format!("invalid cache span {span:?} on rank {}", self.rank));
        }
        Ok(start..end)
    }

    pub(super) fn cache_arg(&self, span: Span) -> Result<KernelArg<'c, '_>, String> {
        self.cache
            .as_arg_at(self.cache_range(span)?.start)
            .map_err(err)
    }

    pub(super) fn norm(
        &self,
        name: &str,
        x: &DeviceBuffer<'c, u16>,
        out: &DeviceBuffer<'c, u16>,
        rows: usize,
        width: usize,
    ) -> Result<(), String> {
        require_matrix(x, rows, width)?;
        require_matrix(out, rows, width)?;
        let weight = self.bf16(name, &[width])?;
        if let Some(ordered) = &self.ordered {
            return ordered.norm(&self.stream, x, weight, out, rows, width);
        }
        self.launch(
            "hy4_ihc_rmsnorm",
            [rows as u32, 1, 1],
            &[
                x.as_arg(),
                weight.as_arg(),
                out.as_arg(),
                (width as i32).into(),
            ],
        )
    }

    #[cfg(test)]
    pub(super) fn linear(
        &self,
        base: &str,
        x: &DeviceBuffer<'c, u16>,
        out: &DeviceBuffer<'c, u16>,
        rows: usize,
        n: usize,
        k: usize,
    ) -> Result<(), String> {
        self.linear_with_policy(base, x, out, rows, n, k, ProjectionScope::Other)
    }

    pub(super) fn backbone_linear(
        &self,
        plan: &TargetPlan<'_>,
        base: &str,
        x: &DeviceBuffer<'c, u16>,
        out: &DeviceBuffer<'c, u16>,
        n: usize,
        k: usize,
    ) -> Result<(), String> {
        let rows = plan.rows().len();
        let scope = match (plan.is_verification(), rows, self.independent_q1()) {
            (false, 2.., false) => ProjectionScope::MultirowPrefill,
            (true, 1, false) => ProjectionScope::SingletonTarget,
            _ => ProjectionScope::Other,
        };
        self.linear_with_policy(base, x, out, rows, n, k, scope)
    }

    pub(super) fn install_prefill_dequant_cache(
        &mut self,
        plan: &dequant_cache::Plan<'_>,
    ) -> Result<u64, String> {
        if plan.entries.is_empty() {
            return Ok(0);
        }
        let mut buffers = Vec::with_capacity(plan.entries.len());
        for entry in &plan.entries {
            let name = format!("{}.weight", entry.base);
            let expanded = alloc(self.ctx, entry.n, entry.k)
                .map_err(|e| format!("{name}: allocating Hy4 prefill dequant cache: {e}"))?;
            buffers.push((entry, name, expanded));
        }
        let result = buffers.iter().try_for_each(|(entry, name, expanded)| {
            let TensorBuffer::U8(codes) = self.weights.get(name, &[entry.n, entry.k])? else {
                return Err(format!("{name}: expected FP8 codes for prefill dequant cache"));
            };
            self.dequantize(entry.base, codes, expanded, entry.n, entry.k)
        });
        // Publish only after all expanded buffers are complete. Also drain work
        // already queued if a later submission failed.
        let completed = self.stream.synchronize().map_err(err);
        result.and(completed)?;
        let mut bytes = 0;
        for (_, name, expanded) in buffers {
            bytes += expanded.byte_len() as u64;
            self.weights
                .0
                .get_mut(&name)
                .expect("validated resident weight")
                .prefill_bf16 = Some(expanded);
        }
        Ok(bytes)
    }

    fn dequantize(
        &self,
        base: &str,
        codes: &DeviceBuffer<'c, u8>,
        expanded: &DeviceBuffer<'c, u16>,
        n: usize,
        k: usize,
    ) -> Result<(), String> {
        require_matrix(expanded, n, k)?;
        let scales = self.f32(
            &format!("{base}.weight_scale_inv"),
            &[n.div_ceil(128), k.div_ceil(128)],
        )?;
        self.launch(
            "hy4_fp8_dequant_bf16",
            [k.div_ceil(128) as u32, n.div_ceil(32) as u32, 1],
            &[
                codes.as_arg(),
                scales.as_arg(),
                expanded.as_arg(),
                (n as i32).into(),
                (k as i32).into(),
            ],
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn linear_with_policy(
        &self,
        base: &str,
        x: &DeviceBuffer<'c, u16>,
        out: &DeviceBuffer<'c, u16>,
        rows: usize,
        n: usize,
        k: usize,
        scope: ProjectionScope,
    ) -> Result<(), String> {
        require_matrix(x, rows, k)?;
        require_matrix(out, rows, n)?;
        let name = format!("{base}.weight");
        let resident = self.weights.weight(&name, &[n, k])?;
        let multirow_prefill = scope == ProjectionScope::MultirowPrefill;
        let weight = match &resident.data {
            TensorBuffer::Bf16(weight) => weight,
            TensorBuffer::U8(codes) => {
                match resident.prefill_bf16.as_ref().filter(|_| multirow_prefill) {
                    Some(expanded) => expanded,
                    None => {
                        self.dequantize(base, codes, &self.dequant, n, k)?;
                        &self.dequant
                    }
                }
            }
            _ => return Err(format!("{base}: unsupported resident projection dtype")),
        };
        if let Some(ordered) = &self.ordered {
            let fp8 = matches!(resident.data, TensorBuffer::U8(_));
            if scope == ProjectionScope::SingletonTarget
                && let Some(projection) = &self.projection_q1
                && projection.try_launch(&self.stream, x, weight, out, n, k, fp8)?
            {
                return Ok(());
            }
            if multirow_prefill
                && let Some(projection) = &self.projection_prefill
                && projection.try_launch(
                    &self.stream, x, weight, out, rows, n, k,
                    fp8,
                )?
            {
                return Ok(());
            }
            if self.independent_q1() && rows > 1 {
                // The dequantized weight above is shared by all GEMVs on this stream.
                for row in 0..rows {
                    ordered.run(
                        &self.stream,
                        &x.view(row * k, k).map_err(err)?,
                        weight,
                        &out.view(row * n, n).map_err(err)?,
                        1,
                        n,
                        k,
                    )?;
                }
                return Ok(());
            }
            return ordered.run(&self.stream, x, weight, out, rows, n, k);
        }
        self.blas
            .gemm_bf16(
                &self.stream,
                &self.workspace,
                x,
                weight,
                out,
                rows as u32,
                n as u32,
                k as u32,
            )
            .map_err(err)
    }
}

pub(super) fn require_matrix<T: Element>(
    b: &DeviceBuffer<'_, T>,
    rows: usize,
    width: usize,
) -> Result<(), String> {
    if rows == 0
        || width == 0
        || rows > i32::MAX as usize
        || width > i32::MAX as usize
        || rows.checked_mul(width).is_none_or(|v| v > b.len())
    {
        return Err(format!(
            "invalid {rows} by {width} matrix for buffer with {} elements",
            b.len()
        ));
    }
    Ok(())
}
