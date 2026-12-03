use super::device::{alloc, err};
use super::ordered_ihc::OrderedIhc;
use super::{Attention, HIDDEN, LAYERS, MoeKernels, MoeLayer, MoeWorkspace, RankDevice, STREAMS};
use crate::cuda::{Context, DeviceBuffer, PinnedBuffer};
use crate::host_tensors::HostTensors;
use crate::hy4_cache::{Buffer, TargetPlan};
use crate::hy4_engram::{EngramHost, HEAD_DIM, HEADS, Ngram, WIDTH};
use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::Arc;

pub(super) const STREAM_WIDTH: usize = HIDDEN * STREAMS;
const DENSE_WIDTH: usize = 13824;
const ENGRAM_LAYERS: [usize; 4] = [1, 11, 21, 31];

/// Consecutive gains are required by the Engram kernels. Copy native BF16 values
/// in checkpoint head order. Keeping them here also fixes their lifetime across launches.
struct Engram<'c> {
    host: EngramHost,
    gains: DeviceBuffer<'c, u16>,
    key_norm: DeviceBuffer<'c, u16>,
    query_norm: DeviceBuffer<'c, u16>,
    branch_scale: DeviceBuffer<'c, u16>,
    codes: PinnedBuffer<'c, u8>,
    scales: PinnedBuffer<'c, f32>,
    mask: PinnedBuffer<'c, u8>,
}

struct EngramScratch<'c> {
    codes: DeviceBuffer<'c, u8>,
    scales: DeviceBuffer<'c, f32>,
    keys: DeviceBuffer<'c, u16>,
    gates: DeviceBuffer<'c, u16>,
}

impl<'c> Engram<'c> {
    fn new(
        dev: &RankDevice<'c>,
        host: Arc<HostTensors>,
        layer: usize,
        rows: usize,
    ) -> Result<Self, String> {
        let base = format!("model.layers.{layer}.engram_layer");
        let gather = |field: &str,
                      suffix: &str,
                      count: usize,
                      width: usize|
         -> Result<DeviceBuffer<'c, u16>, String> {
            let joined = alloc(dev.ctx, count, width)?;
            for h in 0..count {
                let src = dev.bf16(&format!("{base}.{field}.{h}{suffix}"), &[width])?;
                dev.stream
                    .copy_device_range(src, 0, &joined, h * width, width)
                    .map_err(err)?;
            }
            Ok(joined)
        };
        Ok(Self {
            host: EngramHost::from_host(host, layer)?,
            gains: gather("lookup_per_head_norms", ".weight", HEADS, HEAD_DIM)?,
            key_norm: gather("norm_key", ".weight", STREAMS, HIDDEN)?,
            query_norm: gather("norm_query", ".weight", STREAMS, HIDDEN)?,
            branch_scale: gather("unified_per_hc_scales", "", STREAMS, HIDDEN)?,
            codes: dev.ctx.allocate_pinned(rows * WIDTH).map_err(err)?,
            scales: dev.ctx.allocate_pinned(rows * HEADS).map_err(err)?,
            mask: dev.ctx.allocate_pinned(rows).map_err(err)?,
        })
    }

    #[cfg(test)]
    fn prepare_host(&mut self, grams: &[Ngram]) -> Result<(), String> {
        let rows = grams.len();
        self.host.gather_raw_into(
            grams,
            &mut self.codes.as_mut_slice().map_err(err)?[..rows * WIDTH],
            &mut self.scales.as_mut_slice().map_err(err)?[..rows * HEADS],
        )?;
        for (m, g) in self.mask.as_mut_slice().map_err(err)?.iter_mut().zip(grams) {
            *m = u8::from(g.active());
        }
        Ok(())
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    fn apply(
        &mut self,
        dev: &RankDevice<'c>,
        scratch: &EngramScratch<'c>,
        base: &str,
        streams: &DeviceBuffer<'c, u16>,
        value: &DeviceBuffer<'c, u16>,
        grams: &[Ngram],
        slot: usize,
    ) -> Result<(), String> {
        self.prepare_host(grams)?;
        self.apply_staged(dev, scratch, base, streams, value, grams.len(), slot)
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_staged(
        &self,
        dev: &RankDevice<'c>,
        scratch: &EngramScratch<'c>,
        base: &str,
        streams: &DeviceBuffer<'c, u16>,
        value: &DeviceBuffer<'c, u16>,
        rows: usize,
        slot: usize,
    ) -> Result<(), String> {
        let embedding = dev
            .layout
            .span(dev.rank, Buffer::EngramRows, slot, 0, 0, rows)
            .ok_or("Engram row staging exceeds cache layout")?;
        let mask = dev
            .layout
            .span(dev.rank, Buffer::EngramMask, slot, 0, 0, rows)
            .ok_or("Engram mask exceeds cache layout")?;
        dev.stream
            .copy_from_host_prefix_async(&self.codes, &scratch.codes, rows * WIDTH)
            .map_err(err)?;
        dev.stream
            .copy_from_host_prefix_async(&self.scales, &scratch.scales, rows * HEADS)
            .map_err(err)?;
        dev.stream
            .copy_from_host_subrange_async(
                &self.mask,
                0,
                &dev.cache,
                dev.cache_range(mask)?.start,
                rows,
            )
            .map_err(err)?;
        let grid = |y: usize| [rows as u32, y as u32, 1];
        dev.launch(
            "hy4_engram_lookup",
            grid(HEADS),
            &[
                scratch.codes.as_arg(),
                scratch.scales.as_arg(),
                self.gains.as_arg(),
                dev.cache_arg(embedding)?,
            ],
        )?;
        let emb_range = dev.cache_range(embedding)?;
        let use_fast_engram_gemm =
            !dev.fidelity() && !dev.independent_q1() && rows >= 8 && dev.fast_decode.is_some();
        let emb_bf16 = if use_fast_engram_gemm {
            let buf = dev.dequant_scratch(rows * WIDTH)?;
            dev.stream
                .copy_device_bytes(&dev.cache, emb_range.start, &buf, 0, rows * WIDTH * 2)
                .map_err(err)?;
            Some(buf)
        } else {
            None
        };
        let gemm_tmp = if use_fast_engram_gemm {
            Some(
                dev.dequant_scratch(rows * (WIDTH + HIDDEN))?
                    .view(rows * WIDTH, rows * HIDDEN)
                    .map_err(err)?,
            )
        } else {
            None
        };
        let project = |name: &str,
                       out: &DeviceBuffer<'c, u16>,
                       offset: usize,
                       stride: usize|
         -> Result<(), String> {
            let weight = dev.bf16(&format!("{base}.{name}.weight"), &[HIDDEN, WIDTH])?;
            let bias = dev.bf16(&format!("{base}.{name}.bias"), &[HIDDEN])?;
            let width = if dev.fidelity() || dev.fast_decode.is_some() {
                HIDDEN / 64
            } else {
                HIDDEN / 4
            };
            // The fidelity projection uses grid.x to choose GEMV vs GEMM arithmetic.
            // Gather/authenticate the Engram rows once and project each row in place.
            let chunk = if dev.independent_q1() { 1 } else { rows };
            let embeddings = dev.cache.view(emb_range.start, emb_range.len()).map_err(err)?;
            if !dev.fidelity()
                && !dev.independent_q1()
                && let Some(fast) = &dev.fast_decode
            {
                if let (Some(emb), Some(tmp)) = (emb_bf16.as_ref(), gemm_tmp.as_ref()) {
                    dev.blas
                        .gemm_bf16(
                            &dev.stream,
                            &dev.workspace,
                            emb,
                            weight,
                            tmp,
                            rows as u32,
                            HIDDEN as u32,
                            WIDTH as u32,
                        )
                        .map_err(err)?;
                    return fast.add_bias_strided_bf16(
                        &dev.stream,
                        tmp,
                        bias,
                        out.as_arg_at(offset).map_err(err)?,
                        rows,
                        HIDDEN,
                        stride,
                    );
                }
                if let Some(res) = fast.try_engram_project(
                    &dev.stream,
                    embeddings.as_arg(),
                    weight,
                    bias,
                    out.as_arg_at(offset).map_err(err)?,
                    rows,
                    HIDDEN,
                    WIDTH,
                    stride,
                ) {
                    return res;
                }
            }
            for row in (0..rows).step_by(chunk) {
                dev.launch(
                    "hy4_engram_project",
                    [chunk as u32, width as u32, 1],
                    &[
                        embeddings.as_arg_at(row * WIDTH * 2).map_err(err)?,
                        weight.as_arg(),
                        bias.as_arg(),
                        out.as_arg_at(offset + row * stride).map_err(err)?,
                        (stride as i32).into(),
                    ],
                )?;
            }
            Ok(())
        };
        project("value_proj", value, 0, HIDDEN)?;
        for h in 0..STREAMS {
            project(
                &format!("key_projs.{h}"),
                &scratch.keys,
                h * HIDDEN,
                STREAM_WIDTH,
            )?;
        }
        dev.launch(
            "hy4_engram_gates",
            grid(STREAMS),
            &[
                scratch.keys.as_arg(),
                streams.as_arg(),
                self.key_norm.as_arg(),
                self.query_norm.as_arg(),
                scratch.gates.as_arg(),
            ],
        )?;
        let gamma = dev.bf16(&format!("{base}.unified_pre_gamma"), &[HIDDEN])?;
        dev.launch(
            "hy4_engram_apply",
            grid(1),
            &[
                value.as_arg(),
                gamma.as_arg(),
                self.branch_scale.as_arg(),
                scratch.gates.as_arg(),
                dev.cache_arg(mask)?,
                streams.as_arg(),
                streams.as_arg(),
            ],
        )
    }
}

pub(super) struct LayerScratch<'c> {
    pub(super) streams: DeviceBuffer<'c, u16>,
    pub(super) hidden: DeviceBuffer<'c, u16>,
    block: DeviceBuffer<'c, u16>,
    post: DeviceBuffer<'c, f32>,
    engram: EngramScratch<'c>,
    dense: Option<[DeviceBuffer<'c, u16>; 2]>,
}

impl<'c> LayerScratch<'c> {
    pub(super) fn new(ctx: &'c Context, rank: usize, rows: usize) -> Result<Self, String> {
        Ok(Self {
            streams: alloc(ctx, rows, STREAM_WIDTH)?,
            hidden: alloc(ctx, rows, HIDDEN)?,
            block: alloc(ctx, rows, HIDDEN)?,
            post: alloc(ctx, rows, STREAMS)?,
            engram: EngramScratch {
                codes: alloc(ctx, rows, WIDTH)?,
                scales: alloc(ctx, rows, HEADS)?,
                keys: alloc(ctx, rows, STREAM_WIDTH)?,
                gates: alloc(ctx, rows, STREAMS)?,
            },
            dense: if rank == 0 {
                Some([
                    alloc(ctx, rows, DENSE_WIDTH)?,
                    alloc(ctx, rows, DENSE_WIDTH)?,
                ])
            } else {
                None
            },
        })
    }
    pub(super) fn bytes(rank: usize, rows: usize) -> usize {
        let base = 2 * (STREAM_WIDTH + 2 * HIDDEN)
            + 4 * STREAMS
            + WIDTH
            + 4 * HEADS
            + 2 * (STREAM_WIDTH + STREAMS);
        rows * (base + if rank == 0 { 4 * DENSE_WIDTH } else { 0 })
    }

    fn collapse(
        &self,
        dev: &RankDevice<'c>,
        layer: &str,
        which: &str,
        rows: usize,
        ordered_ihc: Option<&OrderedIhc<'c>>,
    ) -> Result<(), String> {
        let key = format!("{layer}.hc_{which}_layer.hc_pre.hc");
        let gates = 2 * STREAMS;
        let weight = dev.f32(&format!("{key}_fn"), &[gates, STREAM_WIDTH])?;
        let base = dev.f32(&format!("{key}_base"), &[gates])?;
        let scale = dev.f32(&format!("{key}_scale"), &[2])?;
        if let Some(ihc) = ordered_ihc {
            ihc.mix(
                &dev.stream, &self.streams, weight, base, scale, Some(&self.post), &self.hidden,
            )?;
        } else if dev.fidelity() {
            dev.ordered_hc(
                &self.streams,
                weight,
                base,
                scale,
                Some(&self.post),
                &self.hidden,
                rows,
            )?;
        } else if let Some(fast) = &dev.fast_decode
            && let Some(res) = fast.try_ihc_pre(
                &dev.stream,
                &self.streams,
                weight,
                base,
                scale,
                &self.post,
                &self.hidden,
                rows,
            )
        {
            res?;
        } else {
            dev.launch(
                "hy4_ihc_pre",
                [rows as u32, 1, 1],
                &[
                    self.streams.as_arg(),
                    weight.as_arg(),
                    base.as_arg(),
                    scale.as_arg(),
                    self.post.as_arg(),
                    self.hidden.as_arg(),
                ],
            )?;
        }
        Ok(())
    }

    fn pre(
        &self,
        dev: &RankDevice<'c>,
        layer: &str,
        which: &str,
        norm: &str,
        rows: usize,
        ordered_ihc: Option<&OrderedIhc<'c>>,
    ) -> Result<(), String> {
        if ordered_ihc.is_none()
            && !dev.fidelity()
            && let Some(fast) = &dev.fast_decode
        {
            let key = format!("{layer}.hc_{which}_layer.hc_pre.hc");
            let gates = 2 * STREAMS;
            let weight = dev.f32(&format!("{key}_fn"), &[gates, STREAM_WIDTH])?;
            let base = dev.f32(&format!("{key}_base"), &[gates])?;
            let scale = dev.f32(&format!("{key}_scale"), &[2])?;
            let norm_weight = dev.bf16(&format!("{layer}.{norm}.weight"), &[HIDDEN])?;
            if let Some(res) = fast.try_ihc_pre_rmsnorm(
                &dev.stream,
                &self.streams,
                weight,
                base,
                scale,
                norm_weight,
                &self.post,
                &self.hidden,
                rows,
            ) {
                return res;
            }
        }
        self.collapse(dev, layer, which, rows, ordered_ihc)?;
        dev.ordered_ihc_norm_in_place(
            ordered_ihc.filter(|_| which == "attn"),
            &format!("{layer}.{norm}.weight"),
            &self.hidden,
            rows,
        )
    }

    fn norm_inject(&self, dev: &RankDevice<'c>, norm_name: &str, rows: usize) -> Result<(), String> {
        let norm_weight = dev.bf16(norm_name, &[HIDDEN])?;
        self.norm_inject_buf(dev, norm_weight, rows)
    }

    fn norm_inject_buf(
        &self,
        dev: &RankDevice<'c>,
        norm_weight: &DeviceBuffer<'c, u16>,
        rows: usize,
    ) -> Result<(), String> {
        if !dev.fidelity()
            && let Some(fast) = &dev.fast_decode
            && let Some(res) = fast.try_rmsnorm_ihc_post(
                &dev.stream,
                &self.block,
                norm_weight,
                &self.post,
                &self.streams,
                rows,
            )
        {
            return res;
        }
        dev.norm_buf(norm_weight, &self.block, &self.block, rows, HIDDEN)?;
        self.inject(dev, rows)
    }

    fn inject(&self, dev: &RankDevice<'c>, rows: usize) -> Result<(), String> {
        if !dev.fidelity()
            && let Some(fast) = &dev.fast_decode
            && let Some(res) = fast.try_ihc_post(&dev.stream, &self.post, &self.block, &self.streams, rows)
        {
            return res;
        }
        dev.launch(
            "hy4_ihc_post",
            [rows as u32, STREAMS as u32, 1],
            &[
                self.post.as_arg(),
                self.block.as_arg(),
                self.streams.as_arg(),
                self.streams.as_arg(),
            ],
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn norm_inject_then_pre(
        &self,
        dev: &RankDevice<'c>,
        post_norm_name: &str,
        next_layer: &str,
        next_which: &str,
        next_norm: &str,
        rows: usize,
        ordered_ihc: Option<&OrderedIhc<'c>>,
    ) -> Result<(), String> {
        let post_norm_weight = dev.bf16(post_norm_name, &[HIDDEN])?;
        self.norm_inject_then_pre_buf(
            dev,
            post_norm_weight,
            next_layer,
            next_which,
            next_norm,
            rows,
            ordered_ihc,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn norm_inject_then_pre_buf(
        &self,
        dev: &RankDevice<'c>,
        post_norm_weight: &DeviceBuffer<'c, u16>,
        next_layer: &str,
        next_which: &str,
        next_norm: &str,
        rows: usize,
        ordered_ihc: Option<&OrderedIhc<'c>>,
    ) -> Result<(), String> {
        if ordered_ihc.is_none()
            && !dev.fidelity()
            && let Some(fast) = &dev.fast_decode
        {
            let key = format!("{next_layer}.hc_{next_which}_layer.hc_pre.hc");
            let gates = 2 * STREAMS;
            let next_weight = dev.f32(&format!("{key}_fn"), &[gates, STREAM_WIDTH])?;
            let next_base = dev.f32(&format!("{key}_base"), &[gates])?;
            let next_scale = dev.f32(&format!("{key}_scale"), &[2])?;
            let next_norm_weight = dev.bf16(&format!("{next_layer}.{next_norm}.weight"), &[HIDDEN])?;
            if let Some(res) = fast.try_rmsnorm_ihc_post_pre_rmsnorm(
                &dev.stream,
                &self.block,
                post_norm_weight,
                &self.post,
                &self.streams,
                next_weight,
                next_base,
                next_scale,
                next_norm_weight,
                &self.post,
                &self.hidden,
                rows,
            ) {
                return res;
            }
        }
        self.norm_inject_buf(dev, post_norm_weight, rows)?;
        self.pre(dev, next_layer, next_which, next_norm, rows, ordered_ihc)
    }

    #[allow(clippy::too_many_arguments)]
    fn inject_then_pre(
        &self,
        dev: &RankDevice<'c>,
        next_layer: &str,
        next_which: &str,
        next_norm: &str,
        rows: usize,
        ordered_ihc: Option<&OrderedIhc<'c>>,
    ) -> Result<(), String> {
        if ordered_ihc.is_none()
            && !dev.fidelity()
            && let Some(fast) = &dev.fast_decode
        {
            let key = format!("{next_layer}.hc_{next_which}_layer.hc_pre.hc");
            let gates = 2 * STREAMS;
            let next_weight = dev.f32(&format!("{key}_fn"), &[gates, STREAM_WIDTH])?;
            let next_base = dev.f32(&format!("{key}_base"), &[gates])?;
            let next_scale = dev.f32(&format!("{key}_scale"), &[2])?;
            let next_norm_weight = dev.bf16(&format!("{next_layer}.{next_norm}.weight"), &[HIDDEN])?;
            if let Some(res) = fast.try_ihc_post_pre_rmsnorm(
                &dev.stream,
                &self.block,
                &self.post,
                &self.streams,
                next_weight,
                next_base,
                next_scale,
                next_norm_weight,
                &self.post,
                &self.hidden,
                rows,
            ) {
                return res;
            }
        }
        self.inject(dev, rows)?;
        self.pre(dev, next_layer, next_which, next_norm, rows, ordered_ihc)
    }
}

pub(super) struct Graph<'c> {
    span: Range<usize>,
    engrams: BTreeMap<usize, Engram<'c>>,
    prepared_engrams: Option<Vec<Ngram>>,
    pub(super) attention: Attention<'c>,
    routed: BTreeMap<usize, MoeLayer<'c>>,
    pub(super) moe: MoeKernels<'c>,
    moe_workspace: MoeWorkspace<'c>,
    pub(super) ordered_expert_prefill: Option<super::ordered_expert_prefill::OrderedExpertPrefill<'c>>,
    pub(super) ordered_expert_dispatches: usize,
    pub(super) pack32_expert: Option<crate::cuda::Function<'c>>,
    pub(super) pack32_expert_dispatches: usize,
    pub(super) scratch: LayerScratch<'c>,
}

impl<'c> Graph<'c> {
    pub(super) fn new(
        dev: &RankDevice<'c>,
        span: Range<usize>,
        routed: BTreeMap<usize, MoeLayer<'c>>,
        moe: MoeKernels<'c>,
        host: Arc<HostTensors>,
        rows: usize,
        fast_decode: bool,
    ) -> Result<Self, String> {
        let mut engrams = BTreeMap::new();
        for layer in ENGRAM_LAYERS.into_iter().filter(|i| span.contains(i)) {
            engrams.insert(layer, Engram::new(dev, host.clone(), layer, rows)?);
        }
        let graph = Self {
            span,
            engrams,
            prepared_engrams: None,
            attention: Attention::new_for(dev, rows, fast_decode)?,
            routed,
            moe,
            moe_workspace: MoeWorkspace::new_for(dev.ctx, rows, fast_decode)?,
            ordered_expert_prefill: None,
            ordered_expert_dispatches: 0,
            pack32_expert: None,
            pack32_expert_dispatches: 0,
            scratch: LayerScratch::new(dev.ctx, dev.rank, rows)?,
        };
        crate::hy4_startup::timed("existing_graph_stream_sync", || dev.stream.synchronize())
            .map_err(err)?;
        Ok(graph)
    }

    pub(super) fn clear_prepared_engrams(&mut self) {
        self.prepared_engrams = None;
    }

    /// Hoists and parallelizes all Engram host lookups on this rank into their
    /// pinned `(codes, scales, mask)` staging buffers before layer execution.
    pub(super) fn prepare_engrams(&mut self, grams: &[Ngram]) -> Result<(), String> {
        self.prepared_engrams = None;
        if self.engrams.is_empty() || grams.is_empty() {
            return Ok(());
        }
        self.prepare_engrams_inner(grams)?;
        self.prepared_engrams = Some(grams.to_vec());
        Ok(())
    }

    fn prepare_engrams_inner(&mut self, grams: &[Ngram]) -> Result<(), String> {
        let rows = grams.len();
        if self.engrams.is_empty() || rows == 0 {
            return Ok(());
        }
        let mut work = Vec::with_capacity(self.engrams.len());
        for engram in self.engrams.values_mut() {
            let codes = engram
                .codes
                .as_mut_slice()
                .map_err(err)?
                .get_mut(..rows * WIDTH)
                .ok_or("Engram code staging exceeds pinned buffer")?;
            let scales = engram
                .scales
                .as_mut_slice()
                .map_err(err)?
                .get_mut(..rows * HEADS)
                .ok_or("Engram scale staging exceeds pinned buffer")?;
            let mask = engram
                .mask
                .as_mut_slice()
                .map_err(err)?
                .get_mut(..rows)
                .ok_or("Engram mask staging exceeds pinned buffer")?;
            work.push((&engram.host, codes, scales, mask));
        }
        let fill = |(host, codes, scales, mask): (
            &EngramHost,
            &mut [u8],
            &mut [f32],
            &mut [u8],
        )|
         -> Result<(), String> {
            host.gather_raw_into(grams, codes, scales)?;
            for (m, g) in mask.iter_mut().zip(grams) {
                *m = u8::from(g.active());
            }
            Ok(())
        };
        if work.len() > 1 && rows >= 4 {
            std::thread::scope(|scope| {
                let mut iter = work.into_iter();
                let first = iter.next().expect("non-empty Engram work");
                let handles: Vec<_> = iter.map(|item| scope.spawn(move || fill(item))).collect();
                let mut result = fill(first);
                for handle in handles {
                    let joined = handle
                        .join()
                        .map_err(|_| "Engram host lookup worker panicked".to_owned())?;
                    if result.is_ok() {
                        result = joined;
                    }
                }
                result
            })?;
        } else {
            for item in work {
                fill(item)?;
            }
        }
        Ok(())
    }

    pub(super) fn joined_engram_bytes(span: Range<usize>) -> usize {
        ENGRAM_LAYERS.iter().filter(|i| span.contains(i)).count() * 2 * (WIDTH + 3 * STREAM_WIDTH)
    }

    pub(super) fn engram_staging_bytes(span: Range<usize>, rows: usize) -> usize {
        ENGRAM_LAYERS.iter().filter(|i| span.contains(i)).count() * rows * (WIDTH + 4 * HEADS + 1)
    }

    #[cfg(test)]
    pub(super) fn forward(
        &mut self,
        dev: &RankDevice<'c>,
        plan: &TargetPlan<'_>,
        routing: Option<&mut Vec<Vec<u16>>>,
    ) -> Result<(), String> {
        self.forward_observed(dev, plan, routing, |_, _| Ok(()))
    }

    pub(super) fn span(&self) -> Range<usize> {
        self.span.clone()
    }

    /// Observe the residual after each complete global layer when replaying a checkpoint capture.
    pub(super) fn forward_observed(
        &mut self,
        dev: &RankDevice<'c>,
        plan: &TargetPlan<'_>,
        routing: Option<&mut Vec<Vec<u16>>>,
        after_layer: impl FnMut(usize, &DeviceBuffer<'c, u16>) -> Result<(), String>,
    ) -> Result<(), String> {
        self.forward_observed_meta(dev, plan, routing, None, after_layer)
    }

    pub(super) fn forward_observed_meta(
        &mut self,
        dev: &RankDevice<'c>,
        plan: &TargetPlan<'_>,
        mut routing: Option<&mut Vec<Vec<u16>>>,
        decode_meta: Option<&super::cuda_graph::DeviceStepMeta<'c>>,
        mut after_layer: impl FnMut(usize, &DeviceBuffer<'c, u16>) -> Result<(), String>,
    ) -> Result<(), String> {
        self.ordered_expert_dispatches = 0;
        self.pack32_expert_dispatches = 0;
        dev.score_dispatches.set(Default::default());
        dev.reuse_dispatches.set(Default::default());
        self.moe_workspace.set_routing_trace(routing.is_some());
        let grams: Vec<_> = plan.rows().iter().map(|row| row.ngram).collect();
        let rows = grams.len();
        if self.prepared_engrams.take().as_deref() != Some(grams.as_slice()) {
            self.prepare_engrams_inner(&grams)?;
        }
        let independent_q1 = dev.independent_q1();
        let ordered_ihc = dev.ordered_ihc(plan);
        // Select from the logical ticket before the MoE code can split it into microchunks.
        let ordered_expert = self.ordered_expert_prefill.as_ref().and_then(|selector| {
            selector.for_ticket(rows, plan.is_verification(), independent_q1)
        });
        use super::ordered_expert_prefill::{ExpertProjection, PACK32_TILE, pack32_eligible};
        let pack32 = self.pack32_expert.as_ref()
            .filter(|_| pack32_eligible(rows, plan.is_verification(), independent_q1))
            .map(|function| ExpertProjection { function, tile: PACK32_TILE });
        let s = &self.scratch;
        let mut dsa_idx = 0usize;
        let mut attn_pre_done = false;
        for i in self.span.clone() {
            let layer = format!("model.layers.{i}");
            let is_dsa = plan.layout().indexed_pages(i).is_some();
            if let Some(engram) = self.engrams.get(&i) {
                engram.apply_staged(
                    dev,
                    &s.engram,
                    &format!("{layer}.engram_layer"),
                    &s.streams,
                    &s.block,
                    rows,
                    plan.slot_index(),
                )?;
            }
            if !attn_pre_done {
                s.pre(dev, &layer, "attn", "input_layernorm", rows, ordered_ihc)?;
            }
            attn_pre_done = false;
            self.attention
                .forward_with_meta(
                    dev,
                    i,
                    plan,
                    &s.hidden,
                    &s.block,
                    decode_meta.map(|m| (m, dsa_idx)),
                )
                .map_err(|e| format!("{layer} attention: {e}"))?;
            if is_dsa {
                dsa_idx += 1;
            }
            s.norm_inject_then_pre(
                dev,
                &format!("{layer}.self_attn.post_proj_norm.weight"),
                &layer,
                "mlp",
                "post_attention_layernorm",
                rows,
                ordered_ihc,
            )?;
            if i == 0 {
                let [gate, up] = s.dense.as_ref().ok_or("missing layer zero workspace")?;
                dev.backbone_linear(
                    plan,
                    "model.layers.0.mlp.gate_proj",
                    &s.hidden,
                    gate,
                    DENSE_WIDTH,
                    HIDDEN,
                )?;
                dev.backbone_linear(
                    plan,
                    "model.layers.0.mlp.up_proj",
                    &s.hidden,
                    up,
                    DENSE_WIDTH,
                    HIDDEN,
                )?;
                if let Some(fast) = dev.fast_decode.as_ref().filter(|f| f.has_fast_moe()) {
                    fast.swiglu_fast(&dev.stream, gate, up, gate, rows * DENSE_WIDTH, false)?;
                } else {
                    self.moe
                        .swiglu(&dev.stream, gate, up, gate, rows * DENSE_WIDTH, false)?;
                }
                dev.backbone_linear(
                    plan,
                    "model.layers.0.mlp.down_proj",
                    gate,
                    &s.block,
                    HIDDEN,
                    DENSE_WIDTH,
                )?;
                s.norm_inject(dev, "model.layers.0.mlp.post_fc2_norm.weight", rows)?;
            } else {
                let routed = self
                    .routed
                    .get(&i)
                    .ok_or_else(|| format!("missing routed layer {i}"))?;
                let fast_moe = dev
                    .fast_decode
                    .as_ref()
                    .filter(|f| !dev.fidelity() && f.has_fast_moe())
                    .map(|f| (&dev.blas, &dev.workspace, f));
                let defer_norm = !dev.fidelity()
                    && ordered_ihc.is_none()
                    && !independent_q1
                    && rows <= 24
                    && fast_moe.is_some();
                let (dispatches, output_norm_deferred) = if independent_q1 {
                    routed
                        .forward_independent_q1(
                            &dev.stream,
                            &self.moe,
                            &mut self.moe_workspace,
                            &s.hidden,
                            &s.block,
                            rows,
                        )
                        .map(|()| (0, false))
                } else {
                    routed.forward_with_expert_defer_norm(
                        &dev.stream,
                        &self.moe,
                        &mut self.moe_workspace,
                        &s.hidden,
                        &s.block,
                        rows,
                        pack32.or(ordered_expert),
                        fast_moe,
                        defer_norm,
                    )
                }
                .map_err(|e| format!("{layer} routed FFN: {e}"))?;
                if pack32.is_some() {
                    self.pack32_expert_dispatches += dispatches;
                } else {
                    self.ordered_expert_dispatches += dispatches;
                }
                if let Some(report) = routing.as_deref_mut() {
                    report.push(self.moe_workspace.take_routing_union());
                }
                if i + 1 < self.span.end && !self.engrams.contains_key(&(i + 1)) {
                    let next_layer = format!("model.layers.{}", i + 1);
                    if output_norm_deferred {
                        s.norm_inject_then_pre_buf(
                            dev,
                            routed.output_norm(),
                            &next_layer,
                            "attn",
                            "input_layernorm",
                            rows,
                            ordered_ihc,
                        )?;
                    } else {
                        s.inject_then_pre(
                            dev,
                            &next_layer,
                            "attn",
                            "input_layernorm",
                            rows,
                            ordered_ihc,
                        )?;
                    }
                    attn_pre_done = true;
                } else if output_norm_deferred {
                    s.norm_inject_buf(dev, routed.output_norm(), rows)?;
                } else {
                    s.inject(dev, rows)?;
                }
            }
            after_layer(i, &s.streams)?;
        }
        if self.span.end == LAYERS {
            let weight = dev.f32("model.hc_head.hc_head_fn", &[STREAMS, STREAM_WIDTH])?;
            let base = dev.f32("model.hc_head.hc_head_base", &[STREAMS])?;
            let scale = dev.f32("model.hc_head.hc_head_scale", &[1])?;
            if let Some(ihc) = ordered_ihc {
                ihc.mix(&dev.stream, &s.streams, weight, base, scale, None, &s.hidden)?;
            } else if dev.fidelity() {
                dev.ordered_hc(&s.streams, weight, base, scale, None, &s.hidden, rows)?;
            } else if let Some(fast) = &dev.fast_decode
                && let Some(res) = fast.try_ihc_head(
                    &dev.stream,
                    &s.streams,
                    weight,
                    base,
                    scale,
                    &s.hidden,
                    rows,
                )
            {
                res?;
            } else {
                dev.launch(
                    "hy4_ihc_head",
                    [rows as u32, 1, 1],
                    &[
                        s.streams.as_arg(),
                        weight.as_arg(),
                        base.as_arg(),
                        scale.as_arg(),
                        s.hidden.as_arg(),
                    ],
                )?;
            }
            dev.ordered_ihc_norm_in_place(ordered_ihc, "model.norm.weight", &s.hidden, rows)?;
            let span = dev.cache_range(plan.write_hidden())?;
            if span.len() != rows * HIDDEN * 2 {
                return Err("invalid final hidden cache span".into());
            }
            dev.stream
                .copy_device_bytes(&s.hidden, 0, &dev.cache, span.start, span.len())
                .map_err(err)?;
        }
        Ok(())
    }

    /// Fused multi-request forward pass across `plans`: shares all linear, iHC, Engram,
    /// dense MLP, and MoE weight reads once across `total_rows = sum(p.rows().len())`.
    /// When `preuploaded_batch_meta` is `true`, caller has already synced page IDs and
    /// uploaded `BatchMlaMeta` for `self.span` (required for CUDA Graph capture).
    pub(super) fn forward_batch(
        &mut self,
        dev: &RankDevice<'c>,
        plans: &[&TargetPlan<'_>],
        preuploaded_batch_meta: bool,
    ) -> Result<(), String> {
        if plans.is_empty() || dev.fidelity() || dev.fast_decode.is_none() {
            return Err("batched Hy4 forward requires non-empty fast-decode plans".into());
        }
        self.moe_workspace.set_routing_trace(false);
        let grams: Vec<_> = plans
            .iter()
            .flat_map(|p| p.rows().iter().map(|row| row.ngram))
            .collect();
        let rows = grams.len();
        if self.prepared_engrams.take().as_deref() != Some(grams.as_slice()) {
            self.prepare_engrams_inner(&grams)?;
        }
        let meta_span_start = if preuploaded_batch_meta {
            Some(self.span.start)
        } else if self.attention.prepare_batch_meta(dev, self.span.clone(), plans)? {
            Some(self.span.start)
        } else {
            None
        };
        let s = &self.scratch;
        let mut attn_pre_done = false;
        for i in self.span.clone() {
            let layer = format!("model.layers.{i}");
            if let Some(engram) = self.engrams.get(&i) {
                engram.apply_staged(
                    dev,
                    &s.engram,
                    &format!("{layer}.engram_layer"),
                    &s.streams,
                    &s.block,
                    rows,
                    plans[0].slot_index(),
                )?;
            }
            if !attn_pre_done {
                s.pre(dev, &layer, "attn", "input_layernorm", rows, None)?;
            }
            attn_pre_done = false;
            self.attention
                .forward_batch(dev, i, plans, &s.hidden, &s.block, meta_span_start)
                .map_err(|e| format!("{layer} batched attention: {e}"))?;
            s.norm_inject_then_pre(
                dev,
                &format!("{layer}.self_attn.post_proj_norm.weight"),
                &layer,
                "mlp",
                "post_attention_layernorm",
                rows,
                None,
            )?;
            if i == 0 {
                let [gate, up] = s.dense.as_ref().ok_or("missing layer zero workspace")?;
                dev.linear_rows(
                    "model.layers.0.mlp.gate_proj",
                    &s.hidden,
                    gate,
                    rows,
                    DENSE_WIDTH,
                    HIDDEN,
                )?;
                dev.linear_rows(
                    "model.layers.0.mlp.up_proj",
                    &s.hidden,
                    up,
                    rows,
                    DENSE_WIDTH,
                    HIDDEN,
                )?;
                if let Some(fast) = dev.fast_decode.as_ref().filter(|f| f.has_fast_moe()) {
                    fast.swiglu_fast(&dev.stream, gate, up, gate, rows * DENSE_WIDTH, false)?;
                } else {
                    self.moe
                        .swiglu(&dev.stream, gate, up, gate, rows * DENSE_WIDTH, false)?;
                }
                dev.linear_rows(
                    "model.layers.0.mlp.down_proj",
                    gate,
                    &s.block,
                    rows,
                    HIDDEN,
                    DENSE_WIDTH,
                )?;
                s.norm_inject(dev, "model.layers.0.mlp.post_fc2_norm.weight", rows)?;
            } else {
                let routed = self
                    .routed
                    .get(&i)
                    .ok_or_else(|| format!("missing routed layer {i}"))?;
                let fast_moe = dev
                    .fast_decode
                    .as_ref()
                    .filter(|f| f.has_fast_moe())
                    .map(|f| (&dev.blas, &dev.workspace, f));
                let defer_norm = rows <= 24 && fast_moe.is_some();
                let (_, output_norm_deferred) = routed
                    .forward_with_expert_defer_norm(
                        &dev.stream,
                        &self.moe,
                        &mut self.moe_workspace,
                        &s.hidden,
                        &s.block,
                        rows,
                        None,
                        fast_moe,
                        defer_norm,
                    )
                    .map_err(|e| format!("{layer} batched routed FFN: {e}"))?;
                if i + 1 < self.span.end && !self.engrams.contains_key(&(i + 1)) {
                    let next_layer = format!("model.layers.{}", i + 1);
                    if output_norm_deferred {
                        s.norm_inject_then_pre_buf(
                            dev,
                            routed.output_norm(),
                            &next_layer,
                            "attn",
                            "input_layernorm",
                            rows,
                            None,
                        )?;
                    } else {
                        s.inject_then_pre(dev, &next_layer, "attn", "input_layernorm", rows, None)?;
                    }
                    attn_pre_done = true;
                } else if output_norm_deferred {
                    s.norm_inject_buf(dev, routed.output_norm(), rows)?;
                } else {
                    s.inject(dev, rows)?;
                }
            }
        }
        if self.span.end == LAYERS {
            let weight = dev.f32("model.hc_head.hc_head_fn", &[STREAMS, STREAM_WIDTH])?;
            let base = dev.f32("model.hc_head.hc_head_base", &[STREAMS])?;
            let scale = dev.f32("model.hc_head.hc_head_scale", &[1])?;
            if let Some(fast) = &dev.fast_decode
                && let Some(res) = fast.try_ihc_head(
                    &dev.stream,
                    &s.streams,
                    weight,
                    base,
                    scale,
                    &s.hidden,
                    rows,
                )
            {
                res?;
            } else {
                dev.launch(
                    "hy4_ihc_head",
                    [rows as u32, 1, 1],
                    &[
                        s.streams.as_arg(),
                        weight.as_arg(),
                        base.as_arg(),
                        scale.as_arg(),
                        s.hidden.as_arg(),
                    ],
                )?;
            }
            dev.ordered_ihc_norm_in_place(None, "model.norm.weight", &s.hidden, rows)?;
            let mut off = 0usize;
            for plan in plans {
                let r = plan.rows().len();
                let span = dev.cache_range(plan.write_hidden())?;
                if span.len() != r * HIDDEN * 2 {
                    return Err("invalid final hidden cache span".into());
                }
                dev.stream
                    .copy_device_bytes(&s.hidden, off * HIDDEN * 2, &dev.cache, span.start, span.len())
                    .map_err(err)?;
                off += r;
            }
        }
        Ok(())
    }
}
#[cfg(test)]
#[path = "engram_checkpoint_gate.rs"]
mod checkpoint_gate;

#[cfg(test)]
#[path = "checkpoint_stage_gate.rs"]
mod stage_gate;
