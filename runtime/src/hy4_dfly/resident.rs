//! SM80 proposal against committed rank-1 KV. Embeddings, all five heads,
//! conditional draws and predecessor IDs stay on device through the block.
use super::super::capture::Array;
use super::backbone::Trace;
use super::proposal_head::{Projection, ProposalHeadSource};
use super::{
    BLOCK, DflyKernelPack, DflyModel, DraftBlock, HIDDEN, HeadCandidates, KV_RANK, MASK_TOKEN,
    MAX_POSITIONS, MAX_SELECTED, ROPE, SLOTS, TARGET_LAYERS, VOCAB,
};
use crate::cuda::{
    Blas, CaptureMode, CaptureStatus, Context, DeviceBuffer, Element, Function, GraphExec,
    KernelArg, LaunchConfig, Stream, profile::coarse,
};
use crate::execution_package::DType;
use crate::executor::e1::f32_to_bf16;
use crate::executor::hy4::Backend;
use crate::executor::hy4_resident::ResidentTarget;
use crate::executor::sample::{Sampling, TOP_K_MAX};
use crate::hy4_cache::{Committed, PAGE, Span};
use crate::reference::decode_bf16;
use std::collections::BTreeMap;
use std::path::Path;

const HEADS: usize = 32;
const QK: usize = 256;
const EXPANDED: usize = 448;
const INNER: usize = 9216;
pub(crate) const CORRECTION_GRAPH_NODES: usize = 11;
pub(super) fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}

enum Parameter<'c> {
    Bf16(DeviceBuffer<'c, u16>),
    Codes(DeviceBuffer<'c, u8>),
    Scales(DeviceBuffer<'c, f32>),
    Global(f32),
}

fn upload<'c, T: Element>(
    ctx: &'c Context,
    stream: &Stream<'c>,
    raw: &[u8],
) -> Result<DeviceBuffer<'c, T>, String> {
    let width = size_of::<T>();
    if raw.is_empty() || !raw.len().is_multiple_of(width) {
        return Err("invalid DFly upload extent".into());
    }
    let n = raw.len() / width;
    let buf = ctx.allocate(n).map_err(err)?;
    let mut pinned = ctx
        .allocate_pinned::<T>(n.min((4 << 20) / width))
        .map_err(err)?;
    for (i, chunk) in raw.chunks(pinned.byte_len()).enumerate() {
        pinned.as_mut_bytes().map_err(err)?[..chunk.len()].copy_from_slice(chunk);
        crate::hy4_startup::h2d("h2d_enqueue", chunk.len(), || {
            stream.copy_from_host_subrange_async(
                &pinned,
                0,
                &buf,
                i * pinned.len(),
                chunk.len() / width,
            )
        })
        .map_err(err)?;
        crate::hy4_startup::timed("existing_stream_sync", || stream.synchronize()).map_err(err)?;
    }
    Ok(buf)
}

const KV_ROWS: usize = MAX_SELECTED + BLOCK;
// Narrow records retain the physically qualified (count, [id,q_bits] * 64)
// format. Wide records contain five draws, five argmax IDs, five cumulative
// support sizes, then only the actual (id,q_bits) pairs in proposal order.
const DIST_WORDS: usize = 1 + 2 * TOP_K_MAX;
const NARROW_WORDS: usize = SLOTS * (2 + DIST_WORDS);
const WIDE_HEADER: usize = 3 * SLOTS;
const PROPOSAL_WORDS: usize = WIDE_HEADER + 2 * SLOTS * VOCAB;
pub const EMBEDDING_BYTES: u64 = (VOCAB * HIDDEN * size_of::<u16>()) as u64;

macro_rules! scratch_buffers {
    ($($field:ident : $ty:ty = $count:expr),+ $(,)?) => {
        struct Scratch<'c> {
            $( $field: DeviceBuffer<'c, $ty>, )+
            shortlist: [DeviceBuffer<'c,u64>; 2],
            pages_host: std::cell::RefCell<crate::cuda::PinnedBuffer<'c, u32>>,
            record_host: std::cell::RefCell<crate::cuda::PinnedBuffer<'c, u64>>,
        }
        impl<'c> Scratch<'c> {
            const BYTES: u64 = (2 * VOCAB * size_of::<u64>() $( + $count * size_of::<$ty>() )+) as u64;
            fn new(ctx: &'c Context) -> Result<Self,String> {
                Ok(Self {
                    $( $field: ctx.allocate::<$ty>($count).map_err(err)?, )+
                    shortlist: [ctx.allocate(VOCAB).map_err(err)?,ctx.allocate(VOCAB).map_err(err)?],
                    pages_host: std::cell::RefCell::new(ctx.allocate_pinned::<u32>(MAX_POSITIONS / PAGE).map_err(err)?),
                    record_host: std::cell::RefCell::new(ctx.allocate_pinned::<u64>(NARROW_WORDS).map_err(err)?),
                })
            }
        }
    };
}

scratch_buffers! {
    hidden:u16=BLOCK*HIDDEN, norm:u16=BLOCK*HIDDEN, delta:u16=BLOCK*HIDDEN,
    features:u16=2*HIDDEN, token:u16=HIDDEN, qa:u16=BLOCK*1024,
    q:u16=BLOCK*HEADS*QK, raw:u16=BLOCK*(KV_RANK+ROPE), block_kv:u16=BLOCK*(KV_RANK+ROPE),
    latent:u16=KV_ROWS*KV_RANK, rotary:u16=KV_ROWS*ROPE, expanded:u16=KV_ROWS*HEADS*EXPANDED,
    gate:u16=BLOCK*INNER, up:u16=BLOCK*INNER, dequant:u16=INNER*HIDDEN,
    cosine:f32=BLOCK*ROPE/2, sine:f32=BLOCK*ROPE/2, pages:u32=MAX_POSITIONS/PAGE,
    selected:i32=MAX_SELECTED, selected_count:i32=1, confidence:f32=SLOTS,
    head_input:f32=HIDDEN, logits:f32=VOCAB, proposal:u64=PROPOSAL_WORDS, weights:f64=VOCAB+1,
}

/// Exact rank-1 DFly allocations at load, excluding the target-owned head/cache,
/// CUDA driver and cuBLAS overhead. Scalar checkpoint parameters are launch arguments.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DflyMemoryPlan {
    pub native_weights_bytes: u64,
    pub embedding_bytes: u64,
    pub workspace_bytes: u64,
    pub device_bytes: u64,
}

impl DflyModel {
    pub fn memory_plan(
        package: &crate::execution_package::ValidatedPackage<'_>,
    ) -> Result<DflyMemoryPlan, String> {
        use crate::execution_package::{ExecutionShape, hy4::Part};
        let m = package.manifest();
        if !matches!(m.shape, ExecutionShape::Hy4Flash(s) if s.part == Part::Dfly2) {
            return Err("expected validated DFly2 package".into());
        }
        let mut native = 0u64;
        for tensor in &m.device_tensors {
            if tensor.dtype == DType::F32 && tensor.shape.is_empty() {
                continue;
            }
            let [r] = tensor.ranges.as_slice() else {
                return Err("split DFly tensor".into());
            };
            native = native
                .checked_add(r.byte_length)
                .ok_or("DFly memory extent overflow")?;
        }
        DflyMemoryPlan::for_embeddings(native, None)
    }

    fn resident_memory(&self, compact_rows: Option<usize>) -> Result<DflyMemoryPlan, String> {
        let native = self
            .weights
            .tensors()
            .filter(|(_, ty, shape, _)| *ty != DType::F32 || !shape.is_empty())
            .try_fold(0u64, |n, (_, _, _, b)| {
                n.checked_add(b.len() as u64)
                    .ok_or("DFly weight extent overflow")
            })?;
        DflyMemoryPlan::for_embeddings(native, compact_rows)
    }
}

impl DflyMemoryPlan {
    fn for_embeddings(native: u64, compact_rows: Option<usize>) -> Result<Self, String> {
        let embedding_bytes = match compact_rows {
            Some(n) if (1..=VOCAB).contains(&n) => {
                ((n * HIDDEN * size_of::<u16>()) + VOCAB * size_of::<i32>()) as u64
            }
            Some(_) => return Err("invalid compact DFly embedding count".into()),
            None => EMBEDDING_BYTES,
        };
        let workspace = Scratch::BYTES + (ROPE / 2 * size_of::<f32>()) as u64;
        let device_bytes = native
            .checked_add(embedding_bytes)
            .and_then(|n| n.checked_add(workspace))
            .ok_or("DFly device allocation extent overflow")?;
        Ok(DflyMemoryPlan {
            native_weights_bytes: native,
            embedding_bytes,
            workspace_bytes: workspace,
            device_bytes,
        })
    }

    fn require_available(self, free: u64, additional: u64) -> Result<(), String> {
        let required = self
            .device_bytes
            .checked_add(additional)
            .ok_or("DFly allocation extent overflow")?;
        if required > free {
            return Err(format!(
                "resident DFly GPU1 requires {required} free bytes, found {free}"
            ));
        }
        Ok(())
    }
}

struct Embeddings<'c> {
    weights: DeviceBuffer<'c, u16>,
    // Only compact diagnostic fixtures use a vocabulary-to-captured-row map.
    lookup: Option<DeviceBuffer<'c, i32>>,
    mask_row: usize,
}

struct Kernels<'c>(BTreeMap<&'static str, (Function<'c>, usize)>);

impl<'c> Kernels<'c> {
    fn bind(pack: &DflyKernelPack, ctx: &'c Context) -> Result<Self, String> {
        let module = ctx.load_module(&pack.image).map_err(err)?;
        let kernels = pack
            .entries()
            .map(|(name, argc)| Ok((name, (module.get_function(name).map_err(err)?, argc))))
            .collect::<Result<_, String>>()?;
        Ok(Self(kernels))
    }

    fn launch(
        &self,
        stream: &Stream<'c>,
        name: &str,
        grid: [u32; 3],
        args: &[KernelArg<'c, '_>],
    ) -> Result<(), String> {
        let (function, count) = self
            .0
            .get(name)
            .ok_or_else(|| format!("undeclared DFly kernel {name}"))?;
        if args.len() != *count {
            return Err(format!(
                "{name} expects {count} arguments, got {}",
                args.len()
            ));
        }
        stream
            .launch(function, LaunchConfig::new(grid, [128, 1, 1], 0), args)
            .map_err(|e| format!("{name}: {e}"))
    }
}

struct DeviceSampler<'a, 'c> {
    stream: &'a Stream<'c>,
    kernels: &'a Kernels<'c>,
    logits: &'a DeviceBuffer<'c, f32>,
    shortlist: &'a [DeviceBuffer<'c, u64>; 2],
    proposal: &'a DeviceBuffer<'c, u64>,
    weights: &'a DeviceBuffer<'c, f64>,
}

impl<'c> DeviceSampler<'_, 'c> {
    fn shortlist(&self) -> Result<&DeviceBuffer<'c, u64>, String> {
        let mut tiles = VOCAB.div_ceil(512);
        self.kernels.launch(
            self.stream,
            "dfly_top_first",
            [tiles as u32, 1, 1],
            &[
                self.logits.as_arg(),
                self.shortlist[0].as_arg(),
                (VOCAB as i32).into(),
            ],
        )?;
        let mut index = 0;
        while tiles > 1 {
            let count = tiles * TOP_K_MAX;
            tiles = count.div_ceil(512);
            self.kernels.launch(
                self.stream,
                "dfly_top_merge",
                [tiles as u32, 1, 1],
                &[
                    self.shortlist[index].as_arg(),
                    self.shortlist[1 - index].as_arg(),
                    (count as i32).into(),
                ],
            )?;
            index = 1 - index;
        }
        Ok(&self.shortlist[index])
    }

    fn choose_wide(
        &self,
        slot: usize,
        position: u64,
        sampling: &Sampling,
        fast_wide_choose: Option<&Function<'c>>,
    ) -> Result<(), String> {
        let n = VOCAB as i32;
        let k = sampling.top_k as i32;
        let launch = |name, blocks: usize, args: &[KernelArg<'c, '_>]| {
            self.kernels
                .launch(self.stream, name, [blocks as u32, 1, 1], args)
        };
        launch(
            "dfly_sort_tiles",
            VOCAB.div_ceil(512),
            &[self.logits.as_arg(), self.shortlist[0].as_arg(), n.into()],
        )?;
        let mut source = 0;
        let mut run = 512;
        while run < VOCAB {
            launch(
                "dfly_merge_runs",
                VOCAB.div_ceil(128),
                &[
                    self.shortlist[source].as_arg(),
                    self.shortlist[1 - source].as_arg(),
                    (run as i32).into(),
                    n.into(),
                ],
            )?;
            source = 1 - source;
            run *= 2;
        }
        let sorted = &self.shortlist[source];
        let blocks = (k as usize).div_ceil(128);
        launch(
            "dfly_wide_weights",
            blocks,
            &[
                sorted.as_arg(),
                self.logits.as_arg(),
                self.weights.as_arg(),
                sampling.temperature.into(),
                k.into(),
            ],
        )?;
        if let Some(fast_choose) = fast_wide_choose {
            self.stream
                .launch(
                    fast_choose,
                    LaunchConfig::new([1, 1, 1], [512, 1, 1], 0),
                    &[
                        sorted.as_arg(),
                        self.logits.as_arg(),
                        self.weights.as_arg(),
                        self.proposal.as_arg(),
                        (slot as i32).into(),
                        n.into(),
                        k.into(),
                        sampling.top_p.into(),
                        sampling.seed.into(),
                        position.into(),
                    ],
                )
                .map_err(|e| format!("hy4_dfly_wide_choose_fast: {e}"))?;
        } else {
            launch(
                "dfly_wide_choose",
                1,
                &[
                    sorted.as_arg(),
                    self.logits.as_arg(),
                    self.weights.as_arg(),
                    self.proposal.as_arg(),
                    (slot as i32).into(),
                    n.into(),
                    k.into(),
                    sampling.top_p.into(),
                    sampling.seed.into(),
                    position.into(),
                ],
            )?;
        }
        launch(
            "dfly_wide_pack",
            blocks,
            &[
                sorted.as_arg(),
                self.weights.as_arg(),
                self.proposal.as_arg(),
                (slot as i32).into(),
                n.into(),
            ],
        )
    }

    #[cfg(test)]
    fn choose(&self, i: usize, position: u64, sampling: &Sampling) -> Result<(), String> {
        self.choose_with_fast(i, position, sampling, None)
    }

    fn choose_with_fast(
        &self,
        i: usize,
        position: u64,
        sampling: &Sampling,
        fast_wide_choose: Option<&Function<'c>>,
    ) -> Result<(), String> {
        if !sampling.is_greedy() && sampling.top_k as usize > TOP_K_MAX {
            return self.choose_wide(i, position, sampling, fast_wide_choose);
        }
        let top = self.shortlist()?;
        self.kernels.launch(
            self.stream,
            "dfly_choose",
            [1, 1, 1],
            &[
                top.as_arg(),
                self.logits.as_arg(),
                self.proposal.as_arg(),
                (i as i32).into(),
                sampling.temperature.into(),
                (sampling.top_k as i32).into(),
                sampling.top_p.into(),
                sampling.seed.into(),
                position.into(),
            ],
        )
    }
}

struct FastDflyHead<'c> {
    q: DeviceBuffer<'c, u8>,
    scale: DeviceBuffer<'c, f32>,
    gemv: Function<'c>,
}

struct FastDfly<'c> {
    absorb_q: Function<'c>,
    absorbed_split: Function<'c>,
    split_merge: Function<'c>,
    project_v_gated: Function<'c>,
    wide_choose: Option<Function<'c>>,
    nvfp4_gemv: Option<Function<'c>>,
    fp8_gemv_m1: Option<Function<'c>>,
    fp8_gemm_m8_tc: Option<Function<'c>>,
    fp8_gemm_m8_tc_sk4: Option<Function<'c>>,
    absorbed: DeviceBuffer<'c, f32>,
    partial_out: DeviceBuffer<'c, f32>,
    partial_max: DeviceBuffer<'c, f32>,
    partial_den: DeviceBuffer<'c, f32>,
    context: DeviceBuffer<'c, f32>,
    w8_head: Option<FastDflyHead<'c>>,
}

impl<'c> FastDfly<'c> {
    const MAX_SPLITS: usize = 8;

    fn load(
        ctx: &'c Context,
        stream: &Stream<'c>,
        packs: &Path,
        w8_head_bytes: Option<(&[u8], &[u8])>,
    ) -> Result<Option<Self>, String> {
        let dir = packs.join("fast_dfly");
        if !dir.join("manifest.json").is_file() {
            return Ok(None);
        }
        use crate::executor::manifest::{KernelManifest, verify_cubins};
        let manifest = KernelManifest::read_native(&dir, "fast_dfly").map_err(err)?;
        let required = [
            "hy4_dfly_absorb_q_fast",
            "hy4_dfly_mla_absorbed_split",
            "hy4_dfly_mla_split_merge",
            "hy4_dfly_project_v_gated_fast",
        ];
        let specs: Vec<_> = required
            .iter()
            .map(|&name| {
                manifest
                    .kernels
                    .iter()
                    .find(|k| k.name == name)
                    .ok_or_else(|| format!("missing fast_dfly kernel {name}"))
            })
            .collect::<Result<_, _>>()?;
        let images = verify_cubins(&dir, specs.iter().copied()).map_err(err)?;
        let module = ctx.load_module(&images[&specs[0].cubin].0).map_err(err)?;
        let absorb_q = module.get_function(required[0]).map_err(err)?;
        let absorbed_split = module.get_function(required[1]).map_err(err)?;
        let split_merge = module.get_function(required[2]).map_err(err)?;
        let project_v_gated = module.get_function(required[3]).map_err(err)?;
        let wide_choose = manifest
            .kernels
            .iter()
            .any(|k| k.name == "hy4_dfly_wide_choose_fast")
            .then(|| module.get_function("hy4_dfly_wide_choose_fast").map_err(err))
            .transpose()?;
        let nvfp4_gemv = manifest
            .kernels
            .iter()
            .any(|k| k.name == "hy4_dfly_nvfp4_gemv_fast")
            .then(|| module.get_function("hy4_dfly_nvfp4_gemv_fast").map_err(err))
            .transpose()?;

        let w8_head = if let Some((q_bytes, scale_bytes)) = w8_head_bytes
            && q_bytes.len() == VOCAB * HIDDEN
            && scale_bytes.len() == VOCAB * size_of::<f32>()
            && packs.join("fast_moe").join("manifest.json").is_file()
        {
            let moe_dir = packs.join("fast_moe");
            let moe_manifest = KernelManifest::read_native(&moe_dir, "fast_moe").map_err(err)?;
            let head_spec = moe_manifest
                .kernels
                .iter()
                .find(|k| k.name == "hy4_w8a16_head_gemv_f32")
                .ok_or("missing hy4_w8a16_head_gemv_f32 in fast_moe")?;
            let moe_images = verify_cubins(&moe_dir, [head_spec]).map_err(err)?;
            let head_mod = ctx.load_module(&moe_images[&head_spec.cubin].0).map_err(err)?;
            let gemv = head_mod
                .get_function("hy4_w8a16_head_gemv_f32")
                .map_err(err)?;
            let q = upload::<u8>(ctx, stream, q_bytes)?;
            let scale = upload::<f32>(ctx, stream, scale_bytes)?;
            Some(FastDflyHead { q, scale, gemv })
        } else {
            None
        };

        let (fp8_gemv_m1, fp8_gemm_m8_tc, fp8_gemm_m8_tc_sk4) =
            if packs.join("fast_fp8_ihc").join("manifest.json").is_file() {
                let fp8_dir = packs.join("fast_fp8_ihc");
                let fp8_manifest =
                    KernelManifest::read_native(&fp8_dir, "fast_fp8_ihc").map_err(err)?;
                let m1_spec = fp8_manifest
                    .kernels
                    .iter()
                    .find(|k| k.name == "hy4_fp8_gemv_m1_fast");
                let tc_spec = fp8_manifest
                    .kernels
                    .iter()
                    .find(|k| k.name == "hy4_fp8_gemm_m8_tc_fast");
                let sk4_spec = fp8_manifest
                    .kernels
                    .iter()
                    .find(|k| k.name == "hy4_fp8_gemm_m8_tc_sk4_fast");
                let mut specs_to_verify = Vec::new();
                if let Some(s) = m1_spec {
                    specs_to_verify.push(s);
                }
                if let Some(s) = tc_spec {
                    specs_to_verify.push(s);
                }
                if let Some(s) = sk4_spec {
                    specs_to_verify.push(s);
                }
                if !specs_to_verify.is_empty() {
                    let fp8_images = verify_cubins(&fp8_dir, specs_to_verify).map_err(err)?;
                    let m1 = m1_spec
                        .map(|s| {
                            ctx.load_module(&fp8_images[&s.cubin].0)
                                .map_err(err)?
                                .get_function("hy4_fp8_gemv_m1_fast")
                                .map_err(err)
                        })
                        .transpose()?;
                    let tc = tc_spec
                        .map(|s| {
                            ctx.load_module(&fp8_images[&s.cubin].0)
                                .map_err(err)?
                                .get_function("hy4_fp8_gemm_m8_tc_fast")
                                .map_err(err)
                        })
                        .transpose()?;
                    let sk4 = sk4_spec
                        .map(|s| {
                            ctx.load_module(&fp8_images[&s.cubin].0)
                                .map_err(err)?
                                .get_function("hy4_fp8_gemm_m8_tc_sk4_fast")
                                .map_err(err)
                        })
                        .transpose()?;
                    (m1, tc, sk4)
                } else {
                    (None, None, None)
                }
            } else {
                (None, None, None)
            };

        Ok(Some(Self {
            absorb_q,
            absorbed_split,
            split_merge,
            project_v_gated,
            wide_choose,
            nvfp4_gemv,
            fp8_gemv_m1,
            fp8_gemm_m8_tc,
            fp8_gemm_m8_tc_sk4,
            absorbed: ctx.allocate(BLOCK * HEADS * KV_RANK).map_err(err)?,
            partial_out: ctx
                .allocate(BLOCK * HEADS * Self::MAX_SPLITS * KV_RANK)
                .map_err(err)?,
            partial_max: ctx.allocate(BLOCK * HEADS * Self::MAX_SPLITS).map_err(err)?,
            partial_den: ctx.allocate(BLOCK * HEADS * Self::MAX_SPLITS).map_err(err)?,
            context: ctx.allocate(BLOCK * HEADS * KV_RANK).map_err(err)?,
            w8_head,
        }))
    }
}

pub struct ResidentDfly<'ctx> {
    // The graph only references allocations and kernels owned by this model.
    correction_graph: Option<GraphExec<'ctx>>,
    ctx: &'ctx Context,
    params: BTreeMap<String, Parameter<'ctx>>,
    kernels: Kernels<'ctx>,
    ordered_head: Projection<'ctx>,
    backend: Backend,
    scratch: Scratch<'ctx>,
    embeddings: Embeddings<'ctx>,
    inverse: DeviceBuffer<'ctx, f32>,
    kv_projection: Option<kv_projection::Candidate<'ctx>>,
    fast_dfly: Option<FastDfly<'ctx>>,
}

impl<'c> ResidentDfly<'c> {
    /// Upload checkpoint-native codes/scales to GPU1 once. The target owns
    /// the BF16 vocabulary head. This model owns its own authenticated GPU1 embedding.
    pub fn load(
        model: &DflyModel,
        ctx: &'c Context,
        stream: &Stream<'c>,
        pack: &DflyKernelPack,
    ) -> Result<Self, String> {
        Self::load_with_backend(model, ctx, stream, pack, Backend::CudaOrdered)
    }

    /// CudaOrdered matches the pinned reduction order. Cuda selects the tensor-core candidate.
    pub fn load_with_backend(
        model: &DflyModel,
        ctx: &'c Context,
        stream: &Stream<'c>,
        pack: &DflyKernelPack,
        backend: Backend,
    ) -> Result<Self, String> {
        Self::load_with_projections(model, ctx, stream, pack, backend, None, None)
    }

    pub(crate) fn load_with_projections(
        model: &DflyModel,
        ctx: &'c Context,
        stream: &Stream<'c>,
        pack: &DflyKernelPack,
        backend: Backend,
        head: Option<&ProposalHeadSource>,
        kv_projection: Option<&KvProjectionSource>,
    ) -> Result<Self, String> {
        if kv_projection.is_some() && backend != Backend::CudaOrdered {
            return Err("DFly KV projection requires ordered projections".into());
        }
        let candidate = kv_projection.map(|source| source.bind(ctx)).transpose()?;
        let mut resident = Self::load_embeddings(
            model, ctx, stream, pack, backend, None, 0, head.map(ProposalHeadSource::image),
        )?;
        resident.kv_projection = candidate;
        Ok(resident)
    }

    #[allow(clippy::too_many_arguments)]
    fn load_embeddings(
        model: &DflyModel,
        ctx: &'c Context,
        stream: &Stream<'c>,
        pack: &DflyKernelPack,
        backend: Backend,
        rows: Option<&[(i32, &[u8])]>,
        additional_device_bytes: u64,
        head: Option<&crate::executor::hy4_resident::OrderedHeadSingletonSource>,
    ) -> Result<Self, String> {
        if !backend.uses_cuda() {
            return Err("resident DFly requires a CUDA projection backend".into());
        }
        let device = ctx.device_info();
        if (
            device.compute_capability_major,
            device.compute_capability_minor,
        ) != (8, 0)
        {
            return Err("resident DFly requires SM80".into());
        }
        let footprint = model.resident_memory(rows.map(|r| r.len()))?;
        let kernels = Kernels::bind(pack, ctx)?;
        let ordered_head = Projection::load(ctx, head)?;
        // Modules are loaded first so the actual free byte count reflects their driver allocations.
        // A standalone capture also owns a target head, compact KV arena and optional BLAS workspace.
        let (free, _) = ctx.memory_info().map_err(err)?;
        footprint.require_available(free as u64, additional_device_bytes)?;
        let mut params = BTreeMap::new();
        for (key, dtype, shape, data) in model.weights.tensors() {
            let parameter = match dtype {
                DType::Bf16 => Parameter::Bf16(upload(ctx, stream, data)?),
                DType::Fp8E4m3 | DType::U8 => Parameter::Codes(upload(ctx, stream, data)?),
                DType::F32 if shape.is_empty() => {
                    Parameter::Global(f32::from_le_bytes(data.try_into().unwrap()))
                }
                DType::F32 => Parameter::Scales(upload(ctx, stream, data)?),
                other => return Err(format!("invalid resident DFly dtype {other:?} for {key}")),
            };
            params.insert(key.to_owned(), parameter);
        }
        let embeddings = if let Some(rows) = rows {
            let mut lookup = vec![-1i32; VOCAB];
            let mut bytes = Vec::with_capacity(rows.len() * HIDDEN * 2);
            for (i, &(id, row)) in rows.iter().enumerate() {
                if model.weights.embedding_row(id)? != row || lookup[id as usize] != -1 {
                    return Err("unmatched or duplicate captured DFly embedding row".into());
                }
                lookup[id as usize] = i as i32;
                bytes.extend_from_slice(row);
            }
            let mask_row = usize::try_from(lookup[MASK_TOKEN as usize])
                .map_err(|_| "missing captured DFly mask embedding")?;
            let offsets = lookup
                .into_iter()
                .flat_map(i32::to_le_bytes)
                .collect::<Vec<_>>();
            Embeddings {
                weights: upload(ctx, stream, &bytes)?,
                lookup: Some(upload(ctx, stream, &offsets)?),
                mask_row,
            }
        } else {
            Embeddings {
                weights: upload(ctx, stream, model.weights.embedding_bytes())?,
                lookup: None,
                mask_row: MASK_TOKEN as usize,
            }
        };
        let inverse = crate::executor::hy4_resident::indexed_inverse_frequencies()
            .iter()
            .flat_map(|u| u.to_le_bytes())
            .collect::<Vec<_>>();
        Ok(Self {
            correction_graph: None,
            ctx,
            params,
            kernels,
            ordered_head,
            backend,
            scratch: Scratch::new(ctx)?,
            embeddings,
            inverse: upload(ctx, stream, &inverse)?,
            kv_projection: None,
            fast_dfly: None,
        })
    }

    /// Opt-in fast absorbed MLA + lossless W8A16 draft head for `Backend::Cuda` (`--hy4-fast-decode`).
    pub(crate) fn install_fast_dfly(
        &mut self,
        stream: &Stream<'c>,
        packs: &Path,
        w8_head_bytes: Option<(&[u8], &[u8])>,
    ) -> Result<bool, String> {
        if self.backend != Backend::Cuda {
            return Ok(false);
        }
        self.fast_dfly = FastDfly::load(self.ctx, stream, packs, w8_head_bytes)?;
        Ok(self.fast_dfly.is_some())
    }

    pub(crate) fn prepare_correction_graph(&mut self, stream: &Stream<'c>) -> Result<bool, String> {
        if self.correction_graph.is_some() {
            return Ok(true);
        }
        if self.backend != Backend::CudaOrdered {
            return Err("DFly correction graph requires ordered projections".into());
        }
        let run = DeviceRun {
            model: self,
            stream,
            blas: None,
        };
        let captured = (|| {
            stream.begin_capture(CaptureMode::ThreadLocal).map_err(err)?;
            let submitted = run.correct_eager();
            let graph = stream.end_capture().map_err(err);
            let graph = submitted.and(graph)?;
            if graph.node_count().map_err(err)? != CORRECTION_GRAPH_NODES {
                return Err("unexpected DFly correction graph node count".into());
            }
            graph.instantiate().map_err(err)
        })();
        match captured {
            Ok(exec) => {
                self.correction_graph = Some(exec);
                Ok(true)
            }
            Err(error) if matches!(stream.capture_status(), Ok(CaptureStatus::None)) => {
                eprintln!("DFly correction graph unavailable; using eager correction: {error}");
                Ok(false)
            }
            Err(error) => Err(format!(
                "DFly correction capture left rank 1 stream unusable: {error}"
            )),
        }
    }

    pub(crate) fn correction_graph_active(&self) -> bool {
        self.correction_graph.is_some()
    }

    pub(crate) fn kv_projection_active(&self) -> bool {
        self.kv_projection.is_some()
    }

    /// `past` is the immutable view leased by CacheStore::begin_draft. Drain
    /// errors must retire the worker before its cache allocation is reused.
    pub fn propose(
        &self,
        target: &ResidentTarget<'c>,
        past: &Committed<'_>,
        anchor: i32,
        sampling: Sampling,
    ) -> Result<DraftBlock, String> {
        super::verify::check_sampling(&sampling)?;
        target.check_draft(past)?;
        if past.pending_anchor().is_some_and(|a| a != anchor as u32) {
            return Err("invalid committed DFly prefix or pending anchor".into());
        }
        let (ctx, stream, blas, workspace, cache) = target.rank1_device();
        if !std::ptr::eq(self.ctx, ctx) {
            return Err("DFly rank-1 CUDA context does not match the target".into());
        }
        let device = DeviceRun {
            model: self,
            stream,
            blas: Some((blas, workspace)),
        };
        let prefix = DevicePrefix::committed(past)?;
        let inputs = Inputs {
            cache,
            prefix: &prefix,
            head: target.rank1_head(),
        };
        let result = device.propose(&inputs, anchor, sampling, None, None);
        let _fence = coarse::host("dfly_drain");
        stream
            .synchronize()
            .map_err(|e| format!("failed to drain DFly rank-1 stream: {e}"))?;
        result
    }

    #[cfg(test)]
    pub(crate) fn mock_proposal_ids(&self, tokens: [u64; SLOTS]) {
        crate::cuda::ffi::mock::queue_download_contents(
            self.scratch.proposal.raw_address(),
            tokens.into_iter().flat_map(u64::to_le_bytes).collect(),
        );
    }

    fn bf(&self, key: &str) -> Result<&DeviceBuffer<'c, u16>, String> {
        match self.params.get(key) {
            Some(Parameter::Bf16(b)) => Ok(b),
            _ => Err(format!("missing BF16 DFly parameter {key}")),
        }
    }
}

#[derive(Clone, Copy)]
struct PairedLayer {
    selection: Span,
    // A capture can contain explicit individual positions. The resident store
    // always supplies signed, padded groups; both forms address the same KV.
    explicit_tokens: Option<usize>,
    kv: Span,
    page_stride: u64,
}

struct DevicePrefix {
    len: usize,
    position: usize,
    hidden: Span,
    layers: [PairedLayer; SLOTS],
    pages: Vec<u32>,
}

impl DevicePrefix {
    fn committed(past: &Committed<'_>) -> Result<Self, String> {
        let position = (past.origin() as usize)
            .checked_add(past.len())
            .ok_or("committed DFly position overflow")?;
        let mut pages = vec![0; past.len().div_ceil(PAGE)];
        past.page_ids(0, &mut pages).map_err(err)?;
        let mut layers = Vec::with_capacity(SLOTS);
        for (i, &target_layer) in TARGET_LAYERS.iter().enumerate() {
            let indices = past
                .draft_selection(i)
                .ok_or("missing committed DFly indices")?;
            let layout = past
                .layout()
                .indexed_pages(target_layer)
                .ok_or("missing paired DFly KV")?;
            layers.push(PairedLayer {
                selection: indices,
                explicit_tokens: None,
                kv: layout.kv,
                page_stride: layout.kv_stride,
            });
        }
        Ok(Self {
            len: past.len(),
            position,
            hidden: past.hidden().ok_or("missing committed target hidden")?,
            layers: layers.try_into().map_err(|_| "missing DFly layers")?,
            pages,
        })
    }
}

#[cfg_attr(test, derive(Clone, Copy))]
struct Inputs<'a, 'c> {
    prefix: &'a DevicePrefix,
    cache: &'a DeviceBuffer<'c, u8>,
    head: &'a DeviceBuffer<'c, u16>,
}

struct DeviceRun<'a, 'c> {
    model: &'a ResidentDfly<'c>,
    stream: &'a Stream<'c>,
    blas: Option<(&'a Blas<'c>, &'a DeviceBuffer<'c, u8>)>,
}

impl<'c> DeviceRun<'_, 'c> {
    fn launch(&self, name: &str, grid: [u32; 3], args: &[KernelArg<'c, '_>]) -> Result<(), String> {
        self.model.kernels.launch(self.stream, name, grid, args)
    }

    fn norm(
        &self,
        kernel: &str,
        name: &str,
        x: KernelArg<'c, '_>,
        out: KernelArg<'c, '_>,
        rows: usize,
        width: usize,
    ) -> Result<(), String> {
        let gain = self.model.bf(&format!("{name}.weight"))?;
        self.launch(
            kernel,
            [rows as u32, 1, 1],
            &[x, gain.as_arg(), out, (width as i32).into()],
        )
    }

    fn mul(
        &self,
        key: &str,
        x: &DeviceBuffer<'c, u16>,
        out: &DeviceBuffer<'c, u16>,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<(), String> {
        let name = format!("{key}.weight");
        let weights = &self.model.params;
        let w = match weights.get(&name) {
            Some(Parameter::Bf16(w)) => w,
            Some(Parameter::Codes(codes)) => {
                let dst = &self.model.scratch.dequant;
                if dst.len() < n * k {
                    return Err("DFly dequant scratch too small".into());
                }
                if let Some(Parameter::Scales(scales)) = weights.get(&format!("{name}_scale_inv")) {
                    if self.model.backend == Backend::Cuda {
                        if m == 1
                            && n % 128 == 0
                            && k % 128 == 0
                            && let Some(fp8_m1) = self
                                .model
                                .fast_dfly
                                .as_ref()
                                .and_then(|f| f.fp8_gemv_m1.as_ref())
                        {
                            return self
                                .stream
                                .launch(
                                    fp8_m1,
                                    LaunchConfig::new([n.div_ceil(4) as u32, 1, 1], [256, 1, 1], 0),
                                    &[
                                        x.as_arg(),
                                        codes.as_arg(),
                                        scales.as_arg(),
                                        out.as_arg(),
                                        (n as i32).into(),
                                        (k as i32).into(),
                                    ],
                                )
                                .map_err(|e| format!("hy4_fp8_gemv_m1_fast: {e}"));
                        }
                        if (2..=32).contains(&m)
                            && n % 128 == 0
                            && k % 128 == 0
                            && n < 8192
                            && k >= 2048
                            && let Some(fp8_sk4) = self
                                .model
                                .fast_dfly
                                .as_ref()
                                .and_then(|f| f.fp8_gemm_m8_tc_sk4.as_ref())
                        {
                            return self
                                .stream
                                .launch(
                                    fp8_sk4,
                                    LaunchConfig::new(
                                        [n.div_ceil(16) as u32, m.div_ceil(8) as u32, 1],
                                        [128, 1, 1],
                                        0,
                                    ),
                                    &[
                                        x.as_arg(),
                                        codes.as_arg(),
                                        scales.as_arg(),
                                        out.as_arg(),
                                        (m as i32).into(),
                                        (n as i32).into(),
                                        (k as i32).into(),
                                    ],
                                )
                                .map_err(|e| format!("hy4_fp8_gemm_m8_tc_sk4_fast: {e}"));
                        }
                        if (2..=32).contains(&m)
                            && n % 128 == 0
                            && k % 128 == 0
                            && let Some(fp8_tc) = self
                                .model
                                .fast_dfly
                                .as_ref()
                                .and_then(|f| f.fp8_gemm_m8_tc.as_ref())
                        {
                            return self
                                .stream
                                .launch(
                                    fp8_tc,
                                    LaunchConfig::new(
                                        [n.div_ceil(64) as u32, m.div_ceil(8) as u32, 1],
                                        [128, 1, 1],
                                        0,
                                    ),
                                    &[
                                        x.as_arg(),
                                        codes.as_arg(),
                                        scales.as_arg(),
                                        out.as_arg(),
                                        (m as i32).into(),
                                        (n as i32).into(),
                                        (k as i32).into(),
                                    ],
                                )
                                .map_err(|e| format!("hy4_fp8_gemm_m8_tc_fast: {e}"));
                        }
                        return self.launch(
                            "hy4_fp8_gemm",
                            [n.div_ceil(32) as u32, m.div_ceil(16) as u32, 1],
                            &[
                                x.as_arg(),
                                codes.as_arg(),
                                scales.as_arg(),
                                out.as_arg(),
                                (m as i32).into(),
                                (n as i32).into(),
                                (k as i32).into(),
                            ],
                        );
                    }
                    self.launch(
                        "dfly_expand_fp8",
                        [(n * k).div_ceil(128) as u32, 1, 1],
                        &[
                            codes.as_arg(),
                            scales.as_arg(),
                            dst.as_arg(),
                            (n as i32).into(),
                            (k as i32).into(),
                        ],
                    )?;
                } else {
                    let (Some(Parameter::Codes(scales)), Some(Parameter::Global(g))) = (
                        weights.get(&format!("{name}_scale")),
                        weights.get(&format!("{name}_scale_2")),
                    ) else {
                        return Err(format!("missing NVFP4 scales for {key}"));
                    };
                    if self.model.backend == Backend::Cuda
                        && k % 16 == 0
                        && let Some(nvfp4_gemv) = self
                            .model
                            .fast_dfly
                            .as_ref()
                            .and_then(|f| f.nvfp4_gemv.as_ref())
                    {
                        return self
                            .stream
                            .launch(
                                nvfp4_gemv,
                                LaunchConfig::new(
                                    [n.div_ceil(4) as u32, m.div_ceil(6) as u32, 1],
                                    [128, 1, 1],
                                    0,
                                ),
                                &[
                                    x.as_arg(),
                                    codes.as_arg(),
                                    scales.as_arg(),
                                    (*g).into(),
                                    out.as_arg(),
                                    (m as i32).into(),
                                    (n as i32).into(),
                                    (k as i32).into(),
                                ],
                            )
                            .map_err(|e| format!("hy4_dfly_nvfp4_gemv_fast: {e}"));
                    }
                    self.launch(
                        "dfly_nvfp4",
                        [((n * k / 2).div_ceil(128)) as u32, 1, 1],
                        &[
                            codes.as_arg(),
                            scales.as_arg(),
                            (*g).into(),
                            dst.as_arg(),
                            ((n * k) as i32).into(),
                        ],
                    )?;
                }
                dst
            }
            _ => return Err(format!("missing resident draft matrix {name}")),
        };
        if self.model.backend == Backend::CudaOrdered {
            let threads = if m == 1 { 16 * n } else { n };
            return self.launch(
                "dfly_ordered_matmul",
                [threads.div_ceil(128) as u32, m as u32, 1],
                &[
                    x.as_arg(),
                    w.as_arg(),
                    out.as_arg(),
                    (m as i32).into(),
                    (n as i32).into(),
                    (k as i32).into(),
                ],
            );
        }
        let (blas, workspace) = self
            .blas
            .ok_or("missing cuBLAS for DFly tensor-core projections")?;
        blas.gemm_bf16(
            self.stream,
            workspace,
            x,
            w,
            out,
            m as u32,
            n as u32,
            k as u32,
        )
        .map_err(err)
    }

    fn add(
        &self,
        x: &DeviceBuffer<'c, u16>,
        delta: &DeviceBuffer<'c, u16>,
        scale: Option<&DeviceBuffer<'c, u16>>,
        n: usize,
    ) -> Result<(), String> {
        self.launch(
            "dfly_residual",
            [n.div_ceil(128) as u32, 1, 1],
            &[
                x.as_arg(),
                delta.as_arg(),
                scale.map_or_else(|| 0u64.into(), DeviceBuffer::as_arg),
                (n as i32).into(),
            ],
        )
    }

    fn mlp(
        &self,
        key: &str,
        x: &DeviceBuffer<'c, u16>,
        m: usize,
        k: usize,
        inner: usize,
    ) -> Result<(), String> {
        let s = &self.model.scratch;
        self.mul(&format!("{key}.gate_proj"), x, &s.gate, m, inner, k)?;
        self.mul(&format!("{key}.up_proj"), x, &s.up, m, inner, k)?;
        self.launch(
            "dfly_swiglu",
            [(m * inner).div_ceil(128) as u32, 1, 1],
            &[s.gate.as_arg(), s.up.as_arg(), ((m * inner) as i32).into()],
        )?;
        self.mul(
            &format!("{key}.down_proj"),
            &s.gate,
            &s.delta,
            m,
            HIDDEN,
            inner,
        )
    }

    fn embedding(
        &self,
        explicit: Option<i32>,
        proposal_slot: usize,
        sampling_slot: usize,
    ) -> Result<(), String> {
        let e = &self.model.embeddings;
        let s = &self.model.scratch;
        self.launch(
            "dfly_embedding",
            [(HIDDEN / 128) as u32, 1, 1],
            &[
                e.weights.as_arg(),
                e.lookup
                    .as_ref()
                    .map_or_else(|| 0u64.into(), DeviceBuffer::as_arg),
                s.proposal.as_arg(),
                s.token.as_arg(),
                explicit.unwrap_or(-1).into(),
                (proposal_slot as i32).into(),
                (sampling_slot as i32).into(),
            ],
        )
    }

    fn attention(
        &self,
        layer: usize,
        input: &Inputs<'_, 'c>,
        sampling: Sampling,
        mut trace: Option<&mut Trace>,
    ) -> Result<bool, String> {
        let s = &self.model.scratch;
        let key = format!("{layer}.self_attn");
        self.norm(
            "dfly_eager_norm",
            &format!("{layer}.input_layernorm"),
            s.hidden.as_arg(),
            s.norm.as_arg(),
            BLOCK,
            HIDDEN,
        )?;
        self.mul(
            &format!("{key}.q_a_proj"),
            &s.norm,
            &s.qa,
            BLOCK,
            1024,
            HIDDEN,
        )?;
        self.norm(
            "dfly_mla_norm",
            &format!("{key}.q_a_layernorm"),
            s.qa.as_arg(),
            s.qa.as_arg(),
            BLOCK,
            1024,
        )?;
        self.mul(
            &format!("{key}.q_b_proj"),
            &s.qa,
            &s.q,
            BLOCK,
            HEADS * QK,
            1024,
        )?;
        if let Some(tr) = trace.as_deref_mut() {
            self.trace_projection(tr, layer, "q_b_proj", (&s.qa, 1024), (&s.q, HEADS * QK))?;
        }
        self.launch(
            "hy4_apply_rope",
            [BLOCK as u32, HEADS as u32, 1],
            &[
                s.q.as_arg(),
                s.cosine.as_arg(),
                s.sine.as_arg(),
                s.q.as_arg(),
                (QK as i32).into(),
            ],
        )?;
        self.mul(
            &format!("{key}.kv_a_proj_with_mqa"),
            &s.norm,
            &s.raw,
            BLOCK,
            KV_RANK + ROPE,
            HIDDEN,
        )?;
        self.launch(
            "dfly_prepare_kv",
            [BLOCK as u32, 1, 1],
            &[
                s.raw.as_arg(),
                self.model
                    .bf(&format!("{key}.kv_a_layernorm.weight"))?
                    .as_arg(),
                s.cosine.as_arg(),
                s.sine.as_arg(),
                s.block_kv.as_arg(),
            ],
        )?;
        let pair = &input.prefix.layers[layer];
        let index_bytes = pair.explicit_tokens.map_or(512, |k| k.max(1)) * 4;
        self.launch(
            "dfly_selection",
            [1, 1, 1],
            &[
                cache_arg(input.cache, pair.selection, index_bytes)?,
                s.selected.as_arg(),
                s.selected_count.as_arg(),
                (input.prefix.len as i32).into(),
                pair.explicit_tokens.map_or(-1, |n| n as i32).into(),
            ],
        )?;
        let upper = input.prefix.len.min(MAX_SELECTED);
        let rows = upper + BLOCK;
        self.launch(
            "dfly_gather",
            [rows as u32, 1, 1],
            &[
                cache_arg(input.cache, pair.kv, PAGE * (KV_RANK + ROPE) * 2)?,
                s.pages.as_arg(),
                s.selected.as_arg(),
                s.selected_count.as_arg(),
                s.block_kv.as_arg(),
                s.latent.as_arg(),
                s.rotary.as_arg(),
                pair.page_stride.into(),
                (upper as i32).into(),
            ],
        )?;
        if self.model.backend == Backend::Cuda
            && trace.is_none()
            && let Some(fast) = &self.model.fast_dfly
        {
            self.mul(
                &format!("{key}.linear_gate"),
                &s.norm,
                &s.gate,
                BLOCK,
                HEADS * QK,
                HIDDEN,
            )?;
            let kv_b = self.model.bf(&format!("{key}.kv_b_proj.weight"))?;
            self.stream
                .launch(
                    &fast.absorb_q,
                    LaunchConfig::new([BLOCK as u32, HEADS as u32, 8], [128, 1, 1], 0),
                    &[s.q.as_arg(), kv_b.as_arg(), fast.absorbed.as_arg()],
                )
                .map_err(err)?;
            let splits = (upper + BLOCK).div_ceil(256).clamp(1, FastDfly::MAX_SPLITS);
            self.stream
                .launch(
                    &fast.absorbed_split,
                    LaunchConfig::new([BLOCK as u32, HEADS as u32, splits as u32], [128, 1, 1], 0),
                    &[
                        s.q.as_arg(),
                        fast.absorbed.as_arg(),
                        s.latent.as_arg(),
                        s.rotary.as_arg(),
                        s.selected_count.as_arg(),
                        fast.partial_out.as_arg(),
                        fast.partial_max.as_arg(),
                        fast.partial_den.as_arg(),
                        (upper as i32).into(),
                    ],
                )
                .map_err(err)?;
            self.stream
                .launch(
                    &fast.split_merge,
                    LaunchConfig::new([BLOCK as u32, HEADS as u32, 1], [128, 1, 1], 0),
                    &[
                        fast.partial_out.as_arg(),
                        fast.partial_max.as_arg(),
                        fast.partial_den.as_arg(),
                        self.model
                            .bf(&format!("{key}.learnable_sink_param"))?
                            .as_arg(),
                        fast.context.as_arg(),
                        (splits as i32).into(),
                    ],
                )
                .map_err(err)?;
            self.stream
                .launch(
                    &fast.project_v_gated,
                    LaunchConfig::new([BLOCK as u32, HEADS as u32, 8], [128, 1, 1], 0),
                    &[
                        fast.context.as_arg(),
                        kv_b.as_arg(),
                        s.gate.as_arg(),
                        s.up.as_arg(),
                    ],
                )
                .map_err(err)?;
            self.mul(
                &format!("{key}.o_proj"),
                &s.up,
                &s.delta,
                BLOCK,
                HIDDEN,
                HEADS * QK,
            )?;
            self.norm(
                "dfly_mla_norm",
                &format!("{key}.post_proj_norm"),
                s.delta.as_arg(),
                s.delta.as_arg(),
                BLOCK,
                HIDDEN,
            )?;
            self.add(&s.hidden, &s.delta, None, BLOCK * HIDDEN)?;
            return Ok(false);
        }
        let projected = if let Some(candidate) = &self.model.kv_projection
            && self.model.backend == Backend::CudaOrdered
            && input.prefix.position == input.prefix.len
            && kv_projection::eligible([rows, HEADS * EXPANDED, KV_RANK])
            && kv_projection::qualified_sampler(sampling)
        {
            candidate.project(
                self,
                #[cfg(test)]
                layer,
                &s.latent,
                self.model.bf(&format!("{key}.kv_b_proj.weight"))?,
                &s.expanded,
                rows,
            )?;
            true
        } else {
            self.mul(
                &format!("{key}.kv_b_proj"),
                &s.latent,
                &s.expanded,
                rows,
                HEADS * EXPANDED,
                KV_RANK,
            )?;
            false
        };
        self.mul(
            &format!("{key}.linear_gate"),
            &s.norm,
            &s.gate,
            BLOCK,
            HEADS * QK,
            HIDDEN,
        )?;
        if let Some(tr) = trace.as_deref_mut() {
            self.trace_projection(
                tr,
                layer,
                "linear_gate",
                (&s.norm, HIDDEN),
                (&s.gate, HEADS * QK),
            )?;
        }
        self.launch(
            "dfly_attention",
            [BLOCK as u32, HEADS as u32, 1],
            &[
                s.q.as_arg(),
                s.expanded.as_arg(),
                s.rotary.as_arg(),
                self.model
                    .bf(&format!("{key}.learnable_sink_param"))?
                    .as_arg(),
                s.gate.as_arg(),
                s.selected_count.as_arg(),
                s.up.as_arg(),
                (upper as i32).into(),
                i32::from(self.model.backend == Backend::CudaOrdered).into(),
            ],
        )?;
        self.mul(
            &format!("{key}.o_proj"),
            &s.up,
            &s.delta,
            BLOCK,
            HIDDEN,
            HEADS * QK,
        )?;
        if let Some(tr) = trace {
            self.trace_projection(tr, layer, "o_proj", (&s.up, HEADS * QK), (&s.delta, HIDDEN))?;
        }
        self.norm(
            "dfly_mla_norm",
            &format!("{key}.post_proj_norm"),
            s.delta.as_arg(),
            s.delta.as_arg(),
            BLOCK,
            HIDDEN,
        )?;
        self.add(&s.hidden, &s.delta, None, BLOCK * HIDDEN)?;
        Ok(projected)
    }

    fn trace_projection(
        &self,
        trace: &mut Trace,
        layer: usize,
        name: &str,
        input: (&DeviceBuffer<'c, u16>, usize),
        output: (&DeviceBuffer<'c, u16>, usize),
    ) -> Result<(), String> {
        for (kind, (buf, w)) in [("input", input), ("output", output)] {
            trace.insert(
                format!("dfly.layer.{layer}.{name}.last_{kind}"),
                self.activation(buf, (BLOCK - 1) * w, 1, w)?,
            );
        }
        Ok(())
    }

    fn activation(
        &self,
        x: &DeviceBuffer<'c, u16>,
        offset: usize,
        rows: usize,
        width: usize,
    ) -> Result<Array, String> {
        let h = self
            .model
            .ctx
            .allocate_pinned::<u16>(rows * width)
            .map_err(err)?;
        self.stream.copy_to_host_range(x, offset, &h).map_err(err)?;
        let values = h
            .as_slice()
            .map_err(err)?
            .iter()
            .copied()
            .map(decode_bf16)
            .collect();
        Ok(Array::F32(vec![1, rows, width], values))
    }

    fn correct_eager(&self) -> Result<(), String> {
        let s = &self.model.scratch;
        self.norm(
            "dfly_eager_norm",
            "hidden_correction.hidden_norm",
            s.norm.as_arg(),
            s.features.as_arg(),
            1,
            HIDDEN,
        )?;
        self.norm(
            "dfly_eager_norm",
            "hidden_correction.embed_norm",
            s.token.as_arg(),
            s.features.as_arg_at(HIDDEN).map_err(err)?,
            1,
            HIDDEN,
        )?;
        self.mlp("hidden_correction", &s.features, 1, 2 * HIDDEN, HIDDEN)?;
        self.add(&s.norm, &s.delta, None, HIDDEN)?;
        self.launch(
            "dfly_widen",
            [(HIDDEN / 128) as u32, 1, 1],
            &[s.norm.as_arg(), s.head_input.as_arg(), (HIDDEN as i32).into()],
        )
    }

    fn correct(&self, row: usize) -> Result<(), String> {
        let s = &self.model.scratch;
        self.stream
            .copy_device_range(&s.hidden, row * HIDDEN, &s.norm, 0, HIDDEN)
            .map_err(err)?;
        // Current hidden and predecessor rows have been written on this stream.
        self.dispatch_correction()
    }

    fn dispatch_correction(&self) -> Result<(), String> {
        match &self.model.correction_graph {
            Some(exec) => self.stream.launch_graph(exec).map_err(err),
            None => self.correct_eager(),
        }
    }

    fn propose(
        &self,
        input: &Inputs<'_, 'c>,
        anchor: i32,
        sampling: Sampling,
        teacher: Option<&[i32; SLOTS - 1]>,
        mut trace: Option<&mut Trace>,
    ) -> Result<DraftBlock, String> {
        let s = &self.model.scratch;
        let at = input.prefix.position;
        if input.prefix.len == 0
            || at < input.prefix.len
            || at > MAX_POSITIONS - BLOCK
            || !(0..VOCAB as i32).contains(&anchor)
        {
            return Err("invalid committed DFly prefix or pending anchor".into());
        }
        let n_pages = input.prefix.pages.len();
        let mut pages = s.pages_host.borrow_mut();
        if n_pages > pages.len() {
            return Err("DFly prefix page table exceeds pinned scratch".into());
        }
        pages
            .as_mut_slice()
            .map_err(err)?[..n_pages]
            .copy_from_slice(&input.prefix.pages);
        let block = coarse::device(self.stream, "dfly_block", None);
        let backbone = coarse::device(self.stream, "dfly_backbone", None);
        self.stream
            .copy_from_host_prefix_async(&pages, &s.pages, n_pages)
            .map_err(err)?;
        drop(pages);
        self.embedding(Some(anchor), 0, 0)?;
        self.stream
            .copy_device_range(&s.token, 0, &s.hidden, 0, HIDDEN)
            .map_err(err)?;
        for i in 1..BLOCK {
            self.stream
                .copy_device_range(
                    &self.model.embeddings.weights,
                    self.model.embeddings.mask_row * HIDDEN,
                    &s.hidden,
                    i * HIDDEN,
                    HIDDEN,
                )
                .map_err(err)?;
        }
        self.norm(
            "dfly_eager_norm",
            "mtp_fusion.enorm",
            s.token.as_arg(),
            s.features.as_arg(),
            1,
            HIDDEN,
        )?;
        self.norm(
            "dfly_eager_norm",
            "mtp_fusion.hnorm",
            cache_arg(input.cache, input.prefix.hidden, HIDDEN * 2)?,
            s.features.as_arg_at(HIDDEN).map_err(err)?,
            1,
            HIDDEN,
        )?;
        self.mul(
            "mtp_fusion.eh_proj",
            &s.features,
            &s.delta,
            1,
            HIDDEN,
            2 * HIDDEN,
        )?;
        self.add(
            &s.hidden,
            &s.delta,
            Some(self.model.bf("mtp_fusion.gate")?),
            HIDDEN,
        )?;
        self.launch(
            "hy4_text_frequencies",
            [BLOCK as u32, 1, 1],
            &[
                self.model.inverse.as_arg(),
                s.cosine.as_arg(),
                s.sine.as_arg(),
                (at as i32).into(),
                1i32.into(),
            ],
        )?;
        let mut kv_launches = 0;
        for layer in 0..SLOTS {
            kv_launches += usize::from(self.attention(layer, input, sampling, trace.as_deref_mut())?);
            self.norm(
                "dfly_eager_norm",
                &format!("{layer}.post_attention_layernorm"),
                s.hidden.as_arg(),
                s.norm.as_arg(),
                BLOCK,
                HIDDEN,
            )?;
            self.mlp(&format!("{layer}.mlp"), &s.norm, BLOCK, HIDDEN, INNER)?;
            self.add(&s.hidden, &s.delta, None, BLOCK * HIDDEN)?;
            if let Some(tr) = trace.as_deref_mut() {
                tr.insert(
                    format!("dfly.layer.{layer}.hidden"),
                    self.activation(&s.hidden, 0, BLOCK, HIDDEN)?,
                );
            }
        }
        self.norm(
            "dfly_eager_norm",
            "final_norm",
            s.hidden.as_arg(),
            s.hidden.as_arg(),
            BLOCK,
            HIDDEN,
        )?;
        if let Some(tr) = trace.as_deref_mut() {
            tr.insert(
                "dfly.hidden".into(),
                self.activation(&s.hidden, 0, BLOCK, HIDDEN)?,
            );
        }
        drop(backbone);
        let mut corrected = Vec::new();
        let mut logits = Vec::new();

        for i in 0..SLOTS {
            let correction = coarse::device(self.stream, "dfly_correction", Some(i));
            if i != 0 {
                self.embedding(teacher.map(|tokens| tokens[i - 1]), i - 1, i)?;
            }
            self.correct(i + 1)?;
            drop(correction);
            {
                let _head = coarse::device(self.stream, "dfly_head", Some(i));
                if self.model.backend == Backend::Cuda
                    && let Some(w8) = self
                        .model
                        .fast_dfly
                        .as_ref()
                        .and_then(|f| f.w8_head.as_ref())
                {
                    self.stream
                        .launch(
                            &w8.gemv,
                            LaunchConfig::new([(VOCAB / 4) as u32, 1, 1], [128, 1, 1], 0),
                            &[
                                s.norm.as_arg(),
                                w8.q.as_arg(),
                                w8.scale.as_arg(),
                                s.logits.as_arg(),
                                1i32.into(),
                                (VOCAB as i32).into(),
                                (HIDDEN as i32).into(),
                            ],
                        )
                        .map_err(err)?;
                } else if self.model.backend == Backend::Cuda
                    && let Some((blas, workspace)) = self.blas
                {
                    blas.gemm_bf16_to_f32(
                        self.stream,
                        workspace,
                        &s.norm,
                        input.head,
                        &s.logits,
                        1,
                        VOCAB as u32,
                        HIDDEN as u32,
                    )
                    .map_err(err)?;
                } else {
                    self.model
                        .ordered_head
                        .launch(self.stream, &s.head_input, input.head, &s.logits)?;
                }
            }
            let draw = coarse::device(self.stream, "dfly_draw", Some(i));
            DeviceSampler {
                stream: self.stream,
                kernels: &self.model.kernels,
                logits: &s.logits,
                shortlist: &s.shortlist,
                proposal: &s.proposal,
                weights: &s.weights,
            }
            .choose_with_fast(
                i,
                (at + i + 1) as u64,
                &sampling,
                self.model
                    .fast_dfly
                    .as_ref()
                    .and_then(|f| f.wide_choose.as_ref()),
            )?;
            drop(draw);
            if trace.is_some() {
                self.launch(
                    "dfly_confidence",
                    [1, 1, 1],
                    &[
                        s.norm.as_arg(),
                        self.model.bf("confidence_head.proj.weight")?.as_arg(),
                        self.model.bf("confidence_head.proj.bias")?.as_arg(),
                        s.confidence.as_arg(),
                        (i as i32).into(),
                    ],
                )?;
                let h = self.model.ctx.allocate_pinned::<u16>(HIDDEN).map_err(err)?;
                self.stream
                    .copy_to_host_range(&s.norm, 0, &h)
                    .map_err(err)?;
                corrected.extend(h.as_slice().map_err(err)?.iter().copied().map(decode_bf16));
                let l = self.model.ctx.allocate_pinned::<f32>(VOCAB).map_err(err)?;
                self.stream.copy_to_host(&s.logits, &l).map_err(err)?;
                logits.extend_from_slice(l.as_slice().map_err(err)?);
            }
        }
        let packed = read_record(
            self.model.ctx,
            self.stream,
            &s.proposal,
            &s.record_host.borrow(),
            &sampling,
            || drop(block),
        )?;
        let proposals = unpack(&packed, at, &sampling)?;
        if let Some(tr) = trace {
            let greedy_ids = (0..SLOTS)
                .map(|i| {
                    if sampling.is_greedy() {
                        proposals[i].token as i64
                    } else {
                        packed[SLOTS + i] as i64
                    }
                })
                .collect();
            let previous_ids = std::iter::once(i64::from(anchor))
                .chain(
                    (0..SLOTS - 1).map(|i| i64::from(teacher.map_or(proposals[i].token, |v| v[i]))),
                )
                .collect();
            let mut ids = vec![i64::from(MASK_TOKEN); BLOCK];
            ids[0] = i64::from(anchor);
            tr.insert("dfly.block_ids".into(), Array::I64(vec![1, BLOCK], ids));
            tr.insert(
                "dfly.previous_ids".into(),
                Array::I64(vec![1, SLOTS], previous_ids),
            );
            tr.insert(
                "dfly.greedy_ids".into(),
                Array::I64(vec![1, SLOTS], greedy_ids),
            );
            tr.insert(
                "dfly.corrected".into(),
                Array::F32(vec![1, SLOTS, HIDDEN], corrected),
            );
            tr.insert(
                "dfly.logits".into(),
                Array::F32(vec![1, SLOTS, VOCAB], logits),
            );
            let conf = self.model.ctx.allocate_pinned::<f32>(SLOTS).map_err(err)?;
            self.stream
                .copy_to_host(&s.confidence, &conf)
                .map_err(err)?;
            tr.insert(
                "dfly.confidence_logits".into(),
                Array::F32(vec![1, SLOTS], conf.as_slice().map_err(err)?.to_vec()),
            );
        }
        Ok(DraftBlock {
            anchor,
            anchor_position: at,
            sampling,
            proposals,
            kv_projection_launches: self.model.kv_projection.as_ref().map(|_| {
                [input.prefix.len.min(MAX_SELECTED) + BLOCK, kv_launches]
            }),
        })
    }
}

#[path = "kv_projection.rs"]
mod kv_projection;
pub(crate) use kv_projection::KvProjectionSource;

fn wide_ends(header: &[u64], k: usize) -> Result<[usize; SLOTS], String> {
    let mut ends = [0usize; SLOTS];
    let mut prev = 0;
    for (i, end) in ends.iter_mut().enumerate() {
        *end = header
            .get(2 * SLOTS + i)
            .and_then(|v| usize::try_from(*v).ok())
            .ok_or("invalid DFly support offset")?;
        if end.checked_sub(prev).is_none_or(|n| n == 0 || n > k) {
            return Err("invalid DFly proposal support extent".into());
        }
        prev = *end;
    }
    Ok(ends)
}

fn read_record<'c>(
    ctx: &'c Context,
    stream: &Stream<'c>,
    source: &DeviceBuffer<'c, u64>,
    header: &crate::cuda::PinnedBuffer<'c, u64>,
    s: &Sampling,
    before_fence: impl FnOnce(),
) -> Result<Vec<u64>, String> {
    let wide = !s.is_greedy() && s.top_k as usize > TOP_K_MAX;
    let n = if s.is_greedy() {
        SLOTS
    } else if wide {
        WIDE_HEADER
    } else {
        NARROW_WORDS
    };
    {
        let _timing = coarse::device(stream, "dfly_record_d2h", Some(0));
        stream.copy_to_host_range_len_async(source, 0, header, n).map_err(err)?;
    }
    before_fence();
    {
        let _fence = coarse::host("dfly_record_fence");
        stream.record_event().map_err(err)?.synchronize().map_err(err)?;
    }
    let mut words = header.as_slice().map_err(err)?[..n].to_vec();
    if wide {
        let ends = wide_ends(&words, s.top_k as usize)?;
        let payload = ctx
            .allocate_pinned::<u64>(2 * ends[SLOTS - 1])
            .map_err(err)?;
        stream
            .copy_to_host_range(source, WIDE_HEADER, &payload)
            .map_err(err)?;
        words.extend_from_slice(payload.as_slice().map_err(err)?);
    }
    Ok(words)
}

fn unpack(
    words: &[u64],
    at: usize,
    s: &Sampling,
) -> Result<[crate::executor::sample::Proposal; SLOTS], String> {
    use crate::executor::sample::Proposal;
    let id = |word: u64| {
        i32::try_from(word)
            .ok()
            .filter(|&id| id < VOCAB as i32)
            .ok_or("invalid device DFly draw or missing captured embedding")
    };
    let wide = !s.is_greedy() && s.top_k as usize > TOP_K_MAX;
    let ends = if wide {
        wide_ends(words, s.top_k as usize)?
    } else {
        [0; SLOTS]
    };
    let expected = if s.is_greedy() {
        SLOTS
    } else if wide {
        WIDE_HEADER + 2 * ends[SLOTS - 1]
    } else {
        NARROW_WORDS
    };
    if words.len() != expected {
        return Err("invalid device DFly proposal record length".into());
    }
    let mut proposals = Vec::with_capacity(SLOTS);
    let mut seen = vec![0u8; if s.is_greedy() { 0 } else { VOCAB }];
    for i in 0..SLOTS {
        let token = id(words[i])?;
        let q = if s.is_greedy() {
            vec![(token, 1.)]
        } else {
            id(words[SLOTS + i])?;
            let pairs = if wide {
                let start = if i == 0 { 0 } else { ends[i - 1] };
                &words[WIDE_HEADER + 2 * start..WIDE_HEADER + 2 * ends[i]]
            } else {
                let row = &words[2 * SLOTS + i * DIST_WORDS..][..DIST_WORDS];
                let n = usize::try_from(row[0])
                    .ok()
                    .filter(|n| (1..=TOP_K_MAX.min(s.top_k as usize)).contains(n))
                    .ok_or("invalid device DFly nucleus size")?;
                &row[1..1 + 2 * n]
            };
            let mut result = Vec::with_capacity(pairs.len() / 2);
            for pair in pairs.as_chunks::<2>().0 {
                let t = id(pair[0])?;
                let p = f64::from_bits(pair[1]);
                if !(0.0..=1.0).contains(&p) || seen[t as usize] == i as u8 + 1 {
                    return Err("invalid device DFly probability".into());
                }
                seen[t as usize] = i as u8 + 1;
                result.push((t, p));
            }
            if !result.iter().any(|&(t, p)| t == token && p > 0.)
                || (result.iter().map(|&(_, p)| p).sum::<f64>() - 1.).abs()
                    > (2. * result.len() as f64 * f64::EPSILON).max(1e-12)
            {
                return Err("device DFly draw outside reported distribution".into());
            }
            result
        };
        proposals.push(Proposal {
            position: (at + i + 1) as u64,
            token,
            q,
        });
    }
    proposals
        .try_into()
        .map_err(|_| "incomplete device DFly proposal record".into())
}

fn cache_arg<'c, 'a>(
    cache: &'a DeviceBuffer<'c, u8>,
    span: Span,
    bytes: usize,
) -> Result<KernelArg<'c, 'a>, String> {
    if span.rank != 1
        || span.bytes != bytes as u64
        || span
            .offset
            .checked_add(span.bytes)
            .is_none_or(|end| end > cache.byte_len() as u64)
    {
        return Err("invalid rank-1 committed DFly cache span".into());
    }
    cache.as_arg_at(span.offset as usize).map_err(err)
}

#[path = "resident_capture.rs"]
mod capture;
pub use capture::ResidentCapture;

#[cfg(test)]
#[path = "sampler_device_test.rs"]
mod sampler_test;

#[cfg(test)]
mod memory_tests {
    use super::*;

    #[test]
    fn preflight_sizes_full_replica_compact_rows_and_fixture_allocations() {
        let full = DflyMemoryPlan::for_embeddings(719_545_666, None).unwrap();
        assert_eq!(full.embedding_bytes, 742_391_808);
        assert_eq!(full.workspace_bytes, 131_493_912);
        assert_eq!(full.device_bytes, 1_593_431_386);
        let compact = DflyMemoryPlan::for_embeddings(full.native_weights_bytes, Some(3)).unwrap();
        assert_eq!(compact.embedding_bytes, (3 * HIDDEN * 2 + VOCAB * 4) as u64);
        let extra = EMBEDDING_BYTES + 1_000_000;
        let required = compact.device_bytes + extra;
        compact.require_available(required, extra).unwrap();
        assert!(compact.require_available(required - 1, extra).is_err());
        assert!(full.require_available(u64::MAX, u64::MAX).is_err());
        assert!(DflyMemoryPlan::for_embeddings(0, Some(VOCAB + 1)).is_err());
    }
}
