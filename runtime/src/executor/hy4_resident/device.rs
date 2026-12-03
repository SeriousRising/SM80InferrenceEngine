//! Device resources shared by the layer, Engram and attention operators.
use super::super::TensorBuffer;
use super::dequant_cache;
use super::kernels::Kernels;
use super::index_scores::{IndexScores, IndexScoresSource, ScoreDispatches};
use super::ordered_ihc::OrderedIhc;
use super::ordered_projection_prefill::{ProjectionPrefill, ProjectionQ1};
use super::q1_expand::Q1Expand;
use crate::cuda::{
    Blas, Context, CublasLtLoadReport, CublasLtTuning, DeviceBuffer, Element, Event, Function,
    KernelArg, PinnedBuffer, Stream,
};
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

/// Exact Hy4 BF16 GEMM batch/prefill M dimensions for standalone `--save-cublaslt-tuning`.
pub(super) const HY4_CUBLASLT_AUTOTUNE_M: [u32; 4] = [6, 8, 1024, 2048];

/// Exact Hy4 BF16 GEMM `(N, K)` weight shapes for standalone `--save-cublaslt-tuning`.
pub(super) const HY4_CUBLASLT_AUTOTUNE_NK: [(u32, u32); 12] = [
    (2048, 3072),
    (576, 3072),
    (16384, 2048),
    (8192, 2048),
    (3072, 16384),
    (3072, 8192),
    (16384, 3072),
    (8192, 3072),
    (1536, 3072),
    (3072, 1536),
    (128, 3072),
    (512, 3072),
];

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

struct UploadStaging<'c> {
    bufs: [PinnedBuffer<'c, u8>; 2],
    events: [Option<Event<'c>>; 2],
    slot: usize,
}

impl<'c> UploadStaging<'c> {
    fn new(ctx: &'c Context) -> Result<Self, String> {
        let chunk = 4 << 20;
        Ok(Self {
            bufs: [
                ctx.allocate_pinned(chunk).map_err(err)?,
                ctx.allocate_pinned(chunk).map_err(err)?,
            ],
            events: [None, None],
            slot: 0,
        })
    }

    fn wait(&mut self, slot: usize) -> Result<(), String> {
        if let Some(ev) = self.events[slot].take() {
            startup::timed("existing_stream_sync", || ev.synchronize()).map_err(err)?;
        }
        Ok(())
    }

    fn finish(mut self) -> Result<(), String> {
        self.wait(0)?;
        self.wait(1)?;
        Ok(())
    }

    fn upload<T: Element>(
        &mut self,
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
        let chunk_bytes = (self.bufs[0].len() / width) * width;
        let mut sha = crate::fast_sha256::FastSha256::new();
        for start in (0..bytes).step_by(chunk_bytes) {
            let len = chunk_bytes.min(bytes - start);
            let slot = self.slot;
            self.wait(slot)?;
            let chunk = &mut self.bufs[slot].as_mut_bytes().map_err(err)?[..len];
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
            let dst_view = buffer.view(start / width, len / width).map_err(err)?;
            startup::h2d("h2d_enqueue", len, || {
                stream.copy_from_host_bytes_async(&self.bufs[slot], 0, &dst_view)
            })
            .map_err(err)?;
            self.events[slot] = Some(stream.record_event().map_err(err)?);
            self.slot = 1 - slot;
        }
        if &sha.finalize() != expected {
            return Err(format!(
                "checkpoint SHA-256 mismatch during upload of {name}"
            ));
        }
        startup::verified("device_upload_pread_sha", range.path, bytes as u64);
        drop_device_range_page_cache(range);
        Ok(buffer)
    }

    fn upload_verified<T: Element>(
        &mut self,
        ctx: &'c Context,
        stream: &Stream<'c>,
        bytes: &[u8],
        name: &str,
    ) -> Result<DeviceBuffer<'c, T>, String> {
        let width = size_of::<T>();
        if bytes.is_empty() || !bytes.len().is_multiple_of(width) {
            return Err(format!("invalid byte count for native tensor {name}"));
        }
        let buffer = ctx.allocate::<T>(bytes.len() / width).map_err(err)?;
        let chunk_bytes = (self.bufs[0].len() / width) * width;
        for start in (0..bytes.len()).step_by(chunk_bytes) {
            let len = chunk_bytes.min(bytes.len() - start);
            let slot = self.slot;
            self.wait(slot)?;
            let chunk = &mut self.bufs[slot].as_mut_bytes().map_err(err)?[..len];
            chunk.copy_from_slice(&bytes[start..start + len]);
            let dst_view = buffer.view(start / width, len / width).map_err(err)?;
            startup::h2d("h2d_enqueue", len, || {
                stream.copy_from_host_bytes_async(&self.bufs[slot], 0, &dst_view)
            })
            .map_err(err)?;
            self.events[slot] = Some(stream.record_event().map_err(err)?);
            self.slot = 1 - slot;
        }
        Ok(buffer)
    }
}

#[cfg(test)]
fn upload<'c, T: Element>(
    ctx: &'c Context,
    stream: &Stream<'c>,
    range: &DeviceRangeSource<'_>,
    expected: &[u8; 32],
    name: &str,
) -> Result<DeviceBuffer<'c, T>, String> {
    let mut staging = UploadStaging::new(ctx)?;
    let buf = staging.upload(ctx, stream, range, expected, name)?;
    staging.finish()?;
    Ok(buf)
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
        let mut staging = UploadStaging::new(ctx)?;
        struct Pending<'a> {
            name: &'a str,
            dtype: DType,
            shape: Vec<usize>,
            range: DeviceRangeSource<'a>,
            expected: &'a [u8; 32],
        }
        let mut small = Vec::new();
        let mut large = Vec::new();
        const PARALLEL_MAX_BYTES: usize = 64 << 20;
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
            if !matches!(desc.dtype, DType::Bf16 | DType::F32 | DType::Fp8E4m3) {
                return Err(format!(
                    "unexpected native dtype {:?} for {}",
                    desc.dtype, desc.name
                ));
            }
            let item = Pending {
                name: desc.name.as_str(),
                dtype: desc.dtype,
                shape,
                range: DeviceRangeSource {
                    file: range.file,
                    path: range.path,
                    offset: range.offset,
                    byte_length: range.byte_length,
                    is_device_only_file: range.is_device_only_file,
                },
                expected,
            };
            if item.range.byte_length <= PARALLEL_MAX_BYTES {
                small.push(item);
            } else {
                large.push(item);
            }
        }
        if small.len() >= 16 {
            use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
            use std::sync::mpsc::sync_channel;
            let next = AtomicUsize::new(0);
            let cancel = AtomicBool::new(false);
            let (tx, rx) = sync_channel::<Result<(usize, Vec<u8>), String>>(8);
            let workers = 4usize.min(small.len());
            let small_ref = &small;
            let upload_res = std::thread::scope(|scope| {
                for _ in 0..workers {
                    let tx = tx.clone();
                    let next = &next;
                    let cancel = &cancel;
                    scope.spawn(move || {
                        while !cancel.load(Ordering::Relaxed) {
                            let idx = next.fetch_add(1, Ordering::Relaxed);
                            let Some(item) = small_ref.get(idx) else {
                                break;
                            };
                            let read_res = (|| -> Result<Vec<u8>, String> {
                                let mut buf = vec![0u8; item.range.byte_length];
                                startup::timed("device_upload_read_sha", || {
                                    item.range.file.read_exact_at(&mut buf, item.range.offset)?;
                                    let mut sha = crate::fast_sha256::FastSha256::new();
                                    sha.update(&buf);
                                    let digest = sha.finalize();
                                    if &digest != item.expected {
                                        return Err(std::io::Error::other(format!(
                                            "checkpoint SHA-256 mismatch during upload of {}",
                                            item.name
                                        )));
                                    }
                                    Ok(())
                                })
                                .map_err(|e| format!("{}: {e}", item.name))?;
                                startup::verified(
                                    "device_upload_pread_sha",
                                    item.range.path,
                                    item.range.byte_length as u64,
                                );
                                drop_device_range_page_cache(&item.range);
                                Ok(buf)
                            })();
                            let is_err = read_res.is_err();
                            if tx.send(read_res.map(|buf| (idx, buf))).is_err() || is_err {
                                cancel.store(true, Ordering::Relaxed);
                                break;
                            }
                        }
                    });
                }
                drop(tx);
                for msg in rx {
                    let (idx, buf) = match msg {
                        Ok(v) => v,
                        Err(e) => {
                            cancel.store(true, Ordering::Relaxed);
                            return Err(e);
                        }
                    };
                    let item = &small_ref[idx];
                    let data = match item.dtype {
                        DType::Bf16 => TensorBuffer::Bf16(
                            staging.upload_verified(ctx, stream, &buf, item.name)?,
                        ),
                        DType::F32 => TensorBuffer::F32(
                            staging.upload_verified(ctx, stream, &buf, item.name)?,
                        ),
                        DType::Fp8E4m3 => TensorBuffer::U8(
                            staging.upload_verified(ctx, stream, &buf, item.name)?,
                        ),
                        _ => unreachable!(),
                    };
                    weights.insert(
                        item.name.to_owned(),
                        Weight {
                            shape: item.shape.clone(),
                            data,
                            prefill_bf16: None,
                        },
                    );
                }
                Ok::<_, String>(())
            });
            upload_res?;
        } else {
            for item in small {
                let data = match item.dtype {
                    DType::Bf16 => TensorBuffer::Bf16(
                        staging.upload(ctx, stream, &item.range, item.expected, item.name)?,
                    ),
                    DType::F32 => TensorBuffer::F32(
                        staging.upload(ctx, stream, &item.range, item.expected, item.name)?,
                    ),
                    DType::Fp8E4m3 => TensorBuffer::U8(
                        staging.upload(ctx, stream, &item.range, item.expected, item.name)?,
                    ),
                    _ => unreachable!(),
                };
                weights.insert(
                    item.name.to_owned(),
                    Weight {
                        shape: item.shape,
                        data,
                        prefill_bf16: None,
                    },
                );
            }
        }
        for item in large {
            let data = match item.dtype {
                DType::Bf16 => TensorBuffer::Bf16(
                    staging.upload(ctx, stream, &item.range, item.expected, item.name)?,
                ),
                DType::F32 => TensorBuffer::F32(
                    staging.upload(ctx, stream, &item.range, item.expected, item.name)?,
                ),
                DType::Fp8E4m3 => TensorBuffer::U8(
                    staging.upload(ctx, stream, &item.range, item.expected, item.name)?,
                ),
                _ => unreachable!(),
            };
            weights.insert(
                item.name.to_owned(),
                Weight {
                    shape: item.shape,
                    data,
                    prefill_bf16: None,
                },
            );
        }
        staging.finish()?;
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
    pub(super) fast_decode: Option<super::fast_decode::FastDecode<'ctx>>,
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
            fast_decode: None,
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

    pub(super) fn try_bf16(
        &self,
        name: &str,
        shape: &[usize],
    ) -> Option<&DeviceBuffer<'c, u16>> {
        match self.weights.get(name, shape).ok()? {
            TensorBuffer::Bf16(b) => Some(b),
            _ => None,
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

    #[allow(dead_code)]
    pub(super) fn cache_addr(&self, span: Span) -> Result<u64, String> {
        let start = self.cache_range(span)?.start as u64;
        self.cache
            .raw_address()
            .checked_add(start)
            .ok_or_else(|| "cache span address overflow".to_string())
    }

    pub(super) fn norm(
        &self,
        name: &str,
        x: &DeviceBuffer<'c, u16>,
        out: &DeviceBuffer<'c, u16>,
        rows: usize,
        width: usize,
    ) -> Result<(), String> {
        let weight = self.bf16(name, &[width])?;
        self.norm_buf(weight, x, out, rows, width)
    }

    pub(super) fn norm_buf(
        &self,
        weight: &DeviceBuffer<'c, u16>,
        x: &DeviceBuffer<'c, u16>,
        out: &DeviceBuffer<'c, u16>,
        rows: usize,
        width: usize,
    ) -> Result<(), String> {
        require_matrix(x, rows, width)?;
        require_matrix(out, rows, width)?;
        if weight.len() != width {
            return Err(format!(
                "invalid RMSNorm weight length {}, expected {width}",
                weight.len()
            ));
        }
        if let Some(ordered) = &self.ordered {
            return ordered.norm(&self.stream, x, weight, out, rows, width);
        }
        if let Some(fast) = &self.fast_decode
            && let Some(res) = fast.try_rmsnorm(&self.stream, x, weight, out, rows, width)
        {
            return res;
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

    pub(super) fn dequant_scratch(&self, elements: usize) -> Result<DeviceBuffer<'c, u16>, String> {
        self.dequant.view(0, elements).map_err(err)
    }

    /// Pre-populates cuBLASLt plans for every resident 2D weight shape at `rows`
    /// using the pre-allocated [`BLAS_BYTES`] workspace so all BF16 and head GEMMs
    /// are 100% CUDA-Graph capturable with zero first-use planning inside capture.
    #[allow(dead_code)]
    pub(super) fn preplan_decode_gemms(&self, rows: usize) -> Result<(), String> {
        let m = u32::try_from(rows)
            .ok()
            .filter(|&v| v > 0)
            .ok_or("invalid decode rows for cuBLASLt preplan")?;
        let ws = self.workspace.byte_len();
        let mut seen = std::collections::HashSet::<(u32, u32)>::new();
        for (name, weight) in &self.weights.0 {
            if weight.shape.len() != 2 {
                continue;
            }
            if !matches!(weight.data, TensorBuffer::Bf16(_) | TensorBuffer::U8(_)) {
                continue;
            }
            let Ok(n) = u32::try_from(weight.shape[0]) else {
                continue;
            };
            let Ok(k) = u32::try_from(weight.shape[1]) else {
                continue;
            };
            if n == 0 || k == 0 {
                continue;
            }
            if name == "lm_head.weight" {
                self.blas.preplan_bf16_to_f32(ws, m, n, k).map_err(err)?;
            } else if seen.insert((n, k)) {
                self.blas.preplan_bf16(ws, m, n, k).map_err(err)?;
            }
        }
        // Routed MoE layers are owned by `MoeLayer` rather than `self.weights`; preplan their
        // cuBLASLt fallback shapes too so multi-row batch graph capture never plans mid-capture.
        for (n, k) in [(1536u32, 3072u32), (3072, 1536)] {
            if seen.insert((n, k)) {
                self.blas.preplan_bf16(ws, m, n, k).map_err(err)?;
            }
        }
        self.blas.preplan_bf16_to_f32(ws, m, 512, 3072).map_err(err)?;
        Ok(())
    }

    /// Loads and validates a static [`CublasLtTuning`] JSON table into this rank's cuBLASLt cache.
    pub(super) fn load_cublaslt_tuning(
        &mut self,
        table: &CublasLtTuning,
    ) -> Result<CublasLtLoadReport, String> {
        self.blas
            .load_tuning(table, self.workspace.byte_len())
            .map_err(err)
    }

    /// Standalone startup autotuning for the exact Hy4 BF16 GEMM shapes at
    /// [`HY4_CUBLASLT_AUTOTUNE_M`] x [`HY4_CUBLASLT_AUTOTUNE_NK`].
    pub(super) fn autotune_hy4_cublaslt_shapes(&mut self) -> Result<(usize, f64), String> {
        let mut todo = Vec::with_capacity(HY4_CUBLASLT_AUTOTUNE_M.len() * HY4_CUBLASLT_AUTOTUNE_NK.len());
        for &(n, k) in &HY4_CUBLASLT_AUTOTUNE_NK {
            for &m in &HY4_CUBLASLT_AUTOTUNE_M {
                if !self.blas.has_plan(m, n, k) {
                    todo.push((m, n, k));
                }
            }
        }
        if todo.is_empty() {
            return Ok((0, 1.0));
        }
        let max_x = todo
            .iter()
            .map(|&(m, _, k)| (m as usize) * (k as usize))
            .max()
            .unwrap_or(1);
        let max_w = todo
            .iter()
            .map(|&(_, n, k)| (n as usize) * (k as usize))
            .max()
            .unwrap_or(1);
        let max_y = todo
            .iter()
            .map(|&(m, n, _)| (m as usize) * (n as usize))
            .max()
            .unwrap_or(1);
        let tmp_x = self.ctx.allocate::<u16>(max_x).map_err(err)?;
        let tmp_w = self.ctx.allocate::<u16>(max_w).map_err(err)?;
        let tmp_y = self.ctx.allocate::<u16>(max_y).map_err(err)?;
        let mut tuned = 0usize;
        let mut speedup_sum = 0.0f64;
        let tune_result = (|| -> Result<(), String> {
            for &(m, n, k) in &todo {
                let record = self
                    .blas
                    .autotune_shape(
                        &self.stream,
                        &self.workspace,
                        &tmp_x,
                        &tmp_w,
                        &tmp_y,
                        m,
                        n,
                        k,
                    )
                    .map_err(err)?;
                tuned += 1;
                speedup_sum += record.speedup;
            }
            Ok(())
        })();
        let sync = self.stream.synchronize().map_err(err);
        drop((tmp_x, tmp_w, tmp_y));
        tune_result?;
        sync?;
        let mean_speedup = if tuned > 0 {
            speedup_sum / (tuned as f64)
        } else {
            1.0
        };
        Ok((tuned, mean_speedup))
    }

    pub(super) fn linear_rows(
        &self,
        base: &str,
        x: &DeviceBuffer<'c, u16>,
        out: &DeviceBuffer<'c, u16>,
        rows: usize,
        n: usize,
        k: usize,
    ) -> Result<(), String> {
        let scope = if rows > 32 {
            ProjectionScope::MultirowPrefill
        } else {
            ProjectionScope::Other
        };
        self.linear_with_policy(base, x, out, rows, n, k, scope)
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
                        if self.ordered.is_none()
                            && let Some(fast) = &self.fast_decode
                            && (1..=32).contains(&rows)
                            && n % 128 == 0
                            && k % 128 == 0
                        {
                            let scales = self.f32(
                                &format!("{base}.weight_scale_inv"),
                                &[n.div_ceil(128), k.div_ceil(128)],
                            )?;
                            if let Some(res) = fast.try_fp8_linear(
                                &self.stream, x, codes, scales, out, rows, n, k,
                            ) {
                                return res;
                            }
                        }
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
        if rows == 1
            && let Some(fast) = &self.fast_decode
            && let Some(res) = fast.try_bf16_gemv(&self.stream, x, weight, out, n, k)
        {
            return res;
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
