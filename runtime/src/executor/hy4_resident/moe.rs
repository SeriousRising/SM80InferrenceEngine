//! Resident Hy4 latent MoE. Each projection keeps the checkpoint's own FP32 global scales.
//! The serving ABI matches the standalone SM80 full-codebook and ordered-BF16-ULP gate.
#[cfg(test)]
#[path = "moe_checkpoint_gate.rs"]
mod checkpoint_device_gate;

use super::fast_decode::FastDecode;
use crate::cuda::{
    Blas, Context, DeviceBuffer, Element, Event, Function, KernelArg, LaunchConfig, PinnedBuffer,
    Stream, SyncEvent,
};
use crate::execution_package::{
    DType, Layout,
    hy4::{ReferencePackage, RoutedUpload},
};
use crate::executor::hy4::load_ordered_norm;
use crate::executor::manifest::{KernelManifest, KernelSpec, verify_cubins};
use crate::host_tensors::{DeviceRangeSource, drop_device_range_page_cache};
use crate::hy4_startup as startup;
use crate::fast_sha256::FastSha256;
#[cfg(test)]
use sha2::{Digest, Sha256};
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::{
    borrow::Cow, collections::HashMap, error::Error, fs::File, os::fd::AsRawFd, os::unix::fs::FileExt,
    path::Path,
};

const H: usize = 3072;
const L: usize = 1536;
const E: usize = 512;
const TOP: usize = 16;
const MAX_CHUNK: usize = 96;
const FAST_MAX_CHUNK: usize = 2048;
const LOAD_EXPERTS: usize = 8;
const CODE_BYTES: usize = L * L / 2;
const SCALE_BYTES: usize = L * L / 16;
const PROJECTIONS: [&str; 3] = ["gate_proj", "up_proj", "down_proj"];
const STAGING_BYTES: usize = LOAD_EXPERTS * (CODE_BYTES + SCALE_BYTES);
const READER_STACK_BYTES: usize = 256 * 1024;
const MARLIN_SHARED: u32 = 48 * 1024;
const MARLIN_TMP: usize = 16 * 128;
const FAST_MARLIN_TMP: usize = 32 * 256;
const FAST_MARLIN_TMP_M64: usize = 64 * 256;
type Checked<T> = Result<T, Box<dyn Error>>;

#[derive(Clone, Copy)]
enum Op {
    Input,
    Route,
    Align,
    Gemm,
    Gate,
    Reduce,
    Output,
    Norm,
    Pack,
    Scale,
    FidelityInput,
    FidelityCounts,
    FidelityExpert,
    FidelityOutput,
    FidelityRoute,
}

impl Op {
    const ALL: [Self; 15] = [
        Self::Input,
        Self::Route,
        Self::Align,
        Self::Gemm,
        Self::Gate,
        Self::Reduce,
        Self::Output,
        Self::Norm,
        Self::Pack,
        Self::Scale,
        Self::FidelityInput,
        Self::FidelityCounts,
        Self::FidelityExpert,
        Self::FidelityOutput,
        Self::FidelityRoute,
    ];
    fn abi(self) -> (&'static str, u32, u32, &'static str) {
        match self {
            Self::FidelityInput => (
                "hy4_fidelity_input",
                128,
                0,
                "x:*bf16 pre:*bf16 shared_gate:*bf16 shared_up:*bf16 router:*bf16 latent_x:*bf16 gate:*bf16 up:*bf16 logits:*fp32 logical_rows:i32 router_only:i32",
            ),
            Self::FidelityRoute => (
                "hy4_fidelity_route",
                128,
                0,
                "logits:*fp32 bias:*fp32 ids:*i32 weights:*fp32",
            ),
            Self::FidelityCounts => (
                "hy4_fidelity_counts",
                128,
                0,
                "ids:*i32 counts:*i32 pairs:i32 append:i32",
            ),
            Self::FidelityExpert => (
                "hy4_fidelity_expert",
                128,
                0,
                "x:*bf16 w:*u8 scales:*u8 global:*fp32 ids:*i32 counts:*i32 out:*bf16 top:i32",
            ),
            Self::FidelityOutput => (
                "hy4_fidelity_output",
                128,
                0,
                "routed:*bf16 shared:*bf16 post:*bf16 shared_down:*bf16 joined:*bf16 single:i32",
            ),
            Self::Input => (
                "hy4_input_projections",
                32,
                0,
                "x:*bf16 pre:*bf16 shared_gate:*bf16 shared_up:*bf16 router:*bf16 latent_x:*bf16 gate:*bf16 up:*bf16 logits:*fp32 rows:i32",
            ),
            Self::Route => (
                "hy4_router_top16",
                128,
                0,
                "logits:*fp32 bias:*fp32 ids:*i32 weights:*fp32",
            ),
            Self::Align => (
                "hy4_align8",
                256,
                24576,
                "ids:*i32 sorted:*i32 blocks:*i32 total:*i32 rows:i32",
            ),
            Self::Gemm => (
                "hy4_marlin",
                128,
                MARLIN_SHARED,
                "A:*bf16 B:*u8 C:*bf16 C_tmp:*fp32 b_bias:*bf16 a_scales:*fp32 scales:*u8 global_scale:*fp32 zp:*u8 sorted_token_ids:*i32 expert_ids:*i32 num_tokens_past_padded:*i32 topk_weights:*fp32 top_k:i32 mul_topk_weights:i32 prob_m:i32 prob_n:i32 prob_k:i32 locks:*i32 has_bias:i32 use_atomic_add:i32 use_fp32_reduce:i32",
            ),
            Self::Gate => (
                "hy4_swiglu",
                256,
                0,
                "gate:*bf16 up:*bf16 out:*bf16 count:i32 capped:i32",
            ),
            Self::Reduce => (
                "hy4_reduce",
                256,
                0,
                "down:*bf16 weights:*fp32 out:*bf16 rows:i32",
            ),
            Self::Output => (
                "hy4_output_projections",
                32,
                0,
                "routed:*bf16 shared:*bf16 post:*bf16 shared_down:*bf16 joined:*bf16 rows:i32",
            ),
            Self::Norm => (
                "hy4_output_norm",
                256,
                0,
                "joined:*bf16 gain:*bf16 out:*bf16",
            ),
            Self::Pack => (
                "marlin_repack_nvfp4",
                256,
                4096,
                "input:*u8 output:*u8 size_k:i32 size_n:i32 input_expert_stride:i32 output_expert_stride:i32",
            ),
            Self::Scale => (
                "hy4_repack_scales",
                256,
                0,
                "raw:*u8 packed:*u8 n:i32 groups:i32",
            ),
        }
    }

    fn validate(self, spec: &KernelSpec, legacy_pack: bool) -> Result<(), String> {
        let (name, threads, smem, args) = self.abi();
        let actual = spec
            .arguments
            .iter()
            .map(|a| (a.name.as_str(), a.argument_type.as_str()));
        let expected = args
            .split_ascii_whitespace()
            .map(|a| a.split_once(':').unwrap())
            .map(|(name, ty)| {
                if legacy_pack && matches!(self, Self::FidelityInput) && name == "logical_rows" {
                    ("single", ty)
                } else {
                    (name, ty)
                }
            });
        if spec.name != name
            || spec.entry_symbol != name
            || spec.num_warps != threads / 32
            || spec.shared_memory_bytes != smem
            || !spec.variants.is_empty()
            || !actual.eq(expected)
        {
            return Err(format!("incompatible Hy4 MoE kernel ABI for {name}"));
        }
        if matches!(self, Self::Gemm) {
            for (key, value) in [
                ("THREADS", 128),
                ("THREAD_K", 64),
                ("THREAD_N", 128),
                ("MOE_BLOCK_SIZE", 8),
                ("GROUP_BLOCKS", 1),
            ] {
                if spec.constexprs.get(key) != Some(&value) {
                    return Err(format!("unexpected {key} for {name}"));
                }
            }
        }
        Ok(())
    }
}

pub(super) struct MoeKernels<'ctx> {
    funcs: Vec<Function<'ctx>>,
    ordered_norm: Option<Function<'ctx>>,
    sms: u32,
    grid: u32,
    fidelity: bool,
    pub(super) pack32_compatible: bool,
}

impl<'ctx> MoeKernels<'ctx> {
    pub(super) fn load(ctx: &'ctx Context, path: &Path) -> Result<Self, String> {
        Self::load_for_math(ctx, path, false)
    }

    pub(super) fn load_for_math(
        ctx: &'ctx Context,
        path: &Path,
        fidelity: bool,
    ) -> Result<Self, String> {
        Self::load_inner(ctx, path, fidelity).map_err(|e| e.to_string())
    }

    fn load_inner(ctx: &'ctx Context, path: &Path, fidelity: bool) -> Checked<Self> {
        let device = ctx.device_info();
        if (
            device.compute_capability_major,
            device.compute_capability_minor,
        ) != (8, 0)
        {
            return Err("Hy4 MoE requires SM80".into());
        }
        let manifest = KernelManifest::read_native(path, "hy4_moe_cuda")?;
        let specs: HashMap<_, _> = manifest
            .kernels
            .iter()
            .map(|s| (s.name.as_str(), s))
            .collect();
        let fast_count = Op::FidelityInput as usize;
        // Fast dispatch can use the original ten-entry and pre-correction fourteen-entry
        // packs. Fidelity dispatch requires the corrected FP32 router and its input ABI.
        let legacy_pack = specs.len() == Op::FidelityRoute as usize && !fidelity;
        let entries = if legacy_pack {
            &Op::ALL[..Op::FidelityRoute as usize]
        } else if specs.len() == fast_count && !fidelity {
            &Op::ALL[..fast_count]
        } else {
            &Op::ALL[..]
        };
        if specs.len() != entries.len() {
            return Err(format!(
                "expected {} Hy4 MoE kernels for the selected math",
                entries.len()
            )
            .into());
        }
        let images = verify_cubins(path, manifest.kernels.iter())?;
        let pack32_compatible = fidelity && specs.get(Op::FidelityExpert.abi().0).is_some_and(|spec| {
            spec.sha256.iter().map(|byte| format!("{byte:02x}")).collect::<String>()
                == super::ordered_expert_prefill::PACK32_CONTROL
        });
        let mut modules = HashMap::new();
        let mut funcs = Vec::with_capacity(Op::ALL.len());
        for &op in entries {
            let name = op.abi().0;
            let spec = *specs.get(name).ok_or_else(|| format!("missing {name}"))?;
            op.validate(spec, legacy_pack)?;
            if !fidelity && op as usize >= fast_count {
                continue;
            }
            if !modules.contains_key(&spec.cubin) {
                modules.insert(spec.cubin.clone(), ctx.load_module(&images[&spec.cubin].0)?);
            }
            funcs.push(modules[&spec.cubin].get_function(name)?);
        }
        let sms: u32 = ctx.multi_processor_count()?.try_into()?;
        let max_shared: u32 = ctx.max_shared_memory_per_block_optin()?.try_into()?;
        if sms == 0 || max_shared < MARLIN_SHARED {
            return Err("insufficient SM80 launch resources".into());
        }
        funcs[Op::Gemm as usize].set_max_dynamic_shared_memory(MARLIN_SHARED)?;
        // SM80 has 65,536 registers/SM. Allocate registers in 256-register warp units.
        // The per-block opt-in shared limit is a conservative bound on shared bytes/SM.
        let regs = u32::try_from(funcs[Op::Gemm as usize].num_registers()?)?;
        let regs_per_cta = (regs * 32).div_ceil(256) * 256 * 4;
        let two_fit =
            regs_per_cta > 0 && regs_per_cta <= 32768 && max_shared >= 2 * (MARLIN_SHARED + 1024);
        Ok(Self {
            funcs,
            ordered_norm: fidelity.then(|| load_ordered_norm(ctx)).transpose()?,
            sms,
            grid: sms * if two_fit { 2 } else { 1 },
            fidelity,
            pack32_compatible,
        })
    }

    fn route_op(&self) -> Op {
        if self.fidelity {
            Op::FidelityRoute
        } else {
            Op::Route
        }
    }

    fn normalize(
        &self,
        stream: &Stream<'ctx>,
        output: &DeviceBuffer<'ctx, u16>,
        gain: &DeviceBuffer<'ctx, u16>,
        offset: usize,
        rows: usize,
    ) -> Checked<()> {
        // The fast warp tree can cross BF16 rounding boundaries at the MoE residual.
        if self.fidelity {
            stream.launch(
                self.ordered_norm.as_ref().ok_or("missing ordered Hy4 MoE RMSNorm")?,
                LaunchConfig::one_dimensional(rows as u32, 32),
                &[
                    output.as_arg_at(offset)?,
                    gain.as_arg(),
                    output.as_arg_at(offset)?,
                    (H as i32).into(),
                ],
            )?;
        } else {
            self.launch(
                stream,
                Op::Norm,
                [rows as u32, 1, 1],
                &[output.as_arg_at(offset)?, gain.as_arg(), output.as_arg_at(offset)?],
            )?;
        }
        Ok(())
    }

    fn launch(
        &self,
        stream: &Stream<'ctx>,
        op: Op,
        grid: [u32; 3],
        args: &[KernelArg<'ctx, '_>],
    ) -> Checked<()> {
        let (_, threads, shared, _) = op.abi();
        stream.launch(
            &self.funcs[op as usize],
            LaunchConfig::new(grid, [threads, 1, 1], shared),
            args,
        )?;
        Ok(())
    }

    pub(super) fn swiglu(
        &self,
        stream: &Stream<'ctx>,
        gate: &DeviceBuffer<'ctx, u16>,
        up: &DeviceBuffer<'ctx, u16>,
        out: &DeviceBuffer<'ctx, u16>,
        elements: usize,
        capped: bool,
    ) -> Result<(), String> {
        if elements == 0
            || elements > i32::MAX as usize
            || [gate, up, out].iter().any(|b| b.len() < elements)
        {
            return Err("invalid Hy4 SwiGLU buffer or element count".into());
        }
        self.launch(
            stream,
            Op::Gate,
            [(elements as u32).div_ceil(256), 1, 1],
            &[
                gate.as_arg(),
                up.as_arg(),
                out.as_arg(),
                (elements as i32).into(),
                i32::from(capped).into(),
            ],
        )
        .map_err(|e| e.to_string())
    }
}

struct Plane<'a> {
    source: DeviceRangeSource<'a>,
    digest: [u8; 32],
}

impl<'a> Plane<'a> {
    fn open(
        package: &'a ReferencePackage<'_>,
        name: &str,
        dtype: DType,
        layout: Layout,
        shape: &[usize],
    ) -> Checked<Self> {
        let (desc, mut ranges) = package
            .host_tensors()
            .device(name)
            .ok_or_else(|| format!("missing {name}"))?;
        let bytes = shape.iter().product::<usize>() * dtype.byte_width() as usize;
        if desc.dtype != dtype
            || desc.layout != layout
            || !desc
                .shape
                .iter()
                .map(|n| n.get() as usize)
                .eq(shape.iter().copied())
            || ranges.len() != 1
            || desc.zero_tail_bytes != 0
            || ranges[0].byte_length != bytes
        {
            return Err(format!("invalid source layout for {name}").into());
        }
        Ok(Self {
            source: ranges.pop().unwrap(),
            digest: *desc.ranges[0].sha256.as_bytes(),
        })
    }

    fn read(&self, file: &File, offset: usize, dst: &mut [u8], hash: &mut FastSha256) -> std::io::Result<()> {
        let _time = startup::span("moe_plane_read_sha");
        startup::timed("moe_plane_pread", || {
            file.read_exact_at(dst, self.source.offset + offset as u64)
        })?;
        startup::timed("moe_plane_sha", || hash.update(dst));
        Ok(())
    }
}

struct RoutedPlanes<'a> {
    weights: Plane<'a>,
    scales: Plane<'a>,
}

impl RoutedPlanes<'_> {
    fn read(&self, first: usize, dst: &mut [u8], hashes: &mut [FastSha256; 2]) -> std::io::Result<()> {
        let (raw_w, raw_s) = dst.split_at_mut(LOAD_EXPERTS * CODE_BYTES);
        self.weights
            .read(self.weights.source.file, first * CODE_BYTES, raw_w, &mut hashes[0])?;
        self.scales
            .read(self.scales.source.file, first * SCALE_BYTES, raw_s, &mut hashes[1])
    }

    fn verify(&self, hashes: [FastSha256; 2], prefix: &str) -> Result<(), String> {
        let [weight_hash, scale_hash] = hashes;
        if weight_hash.finalize() != self.weights.digest
            || scale_hash.finalize() != self.scales.digest
        {
            return Err(format!(
                "Hy4 expert weight or scale SHA-256 mismatch for {prefix}"
            ));
        }
        Ok(())
    }

    fn verified(&self) {
        for p in [&self.weights, &self.scales] {
            startup::verified(
                "moe_plane_pread_sha",
                p.source.path,
                p.source.byte_length as u64,
            );
            drop_device_range_page_cache(&p.source);
        }
    }
}

enum RoutedReader<'a, 'p> {
    Projection(&'a RoutedPlanes<'p>),
    Plane {
        plane: &'a Plane<'p>,
        file: File,
        expert_bytes: usize,
    },
}

type Batch = Box<[u8]>;
type BatchQueue = (Receiver<Batch>, SyncSender<Batch>);

impl<'a, 'p> RoutedReader<'a, 'p> {
    fn plane(plane: &'a Plane<'p>, expert_bytes: usize, name: &str) -> Checked<Self> {
        // A dup would share readahead state, and reopening the path could select another inode.
        let fd = plane.source.file.as_raw_fd();
        let file = File::open(format!("/proc/self/fd/{fd}"))
            .map_err(|e| format!("opening Hy4 routed plane reader for {name}: {e}"))?;
        Ok(Self::Plane { plane, file, expert_bytes })
    }

    fn produce(
        self,
        name: &str,
        publish: SyncSender<Batch>,
        recycle: Receiver<Batch>,
    ) -> Result<(), String> {
        let batch_bytes = match self {
            Self::Projection(_) => STAGING_BYTES,
            Self::Plane { expert_bytes, .. } => LOAD_EXPERTS * expert_bytes,
        };
        let mut batch = vec![0; batch_bytes].into_boxed_slice();
        let mut hashes = [FastSha256::new(), FastSha256::new()];
        for first in (0..E).step_by(LOAD_EXPERTS) {
            match &self {
                Self::Projection(planes) => planes.read(first, &mut batch, &mut hashes),
                Self::Plane { plane, file, expert_bytes } => plane.read(
                    file, first * expert_bytes, &mut batch, &mut hashes[0],
                ),
            }
            .map_err(|e| format!("reading Hy4 expert planes for {name}: {e}"))?;
            let last = first + LOAD_EXPERTS == E;
            if last {
                match self {
                    Self::Projection(planes) => planes.verify(hashes, name)?,
                    Self::Plane { plane, .. } => {
                        let [hash, _] = hashes;
                        if hash.finalize() != plane.digest {
                            return Err(format!("Hy4 expert plane SHA-256 mismatch for {name}"));
                        }
                    }
                }
                let _ = startup::timed("parallel_routed_publish", || publish.send(batch));
                return Ok(());
            }
            if startup::timed("parallel_routed_publish", || publish.send(batch)).is_err() {
                return Ok(());
            }
            match startup::timed("parallel_routed_recycle_wait", || recycle.recv()) {
                Ok(returned) => batch = returned,
                Err(_) => return Ok(()),
            }
        }
        unreachable!("nonempty routed plane")
    }
}

fn copy_routed_batch((ready, recycle): &BatchQueue, dst: &mut [u8], more: bool) -> Checked<()> {
    let batch = startup::timed("parallel_routed_batch_wait", || ready.recv())?;
    startup::timed("parallel_routed_staging_copy", || dst.copy_from_slice(&batch));
    if more {
        recycle.send(batch)
            .map_err(|_| "Hy4 routed reader stopped before recycling its batch")?;
    }
    Ok(())
}

fn checked_bytes<'p>(
    source: &'p ReferencePackage<'_>,
    name: &str,
    dtype: DType,
    layout: Layout,
    shape: &[usize],
) -> Checked<Cow<'p, [u8]>> {
    let (ty, dims, storage, bytes) = startup::timed("moe_tensor_read_sha", || source.tensor(name))?
        .ok_or_else(|| format!("missing {name}"))?;
    if ty != dtype
        || storage != layout
        || !dims
            .iter()
            .map(|n| n.get() as usize)
            .eq(shape.iter().copied())
    {
        return Err(format!("invalid shape or encoding for {name}").into());
    }
    if startup::enabled()
        && let Some((_, ranges)) = source.host_tensors().device(name)
    {
        for range in ranges {
            startup::verified("moe_tensor_pread_sha", range.path, range.byte_length as u64);
        }
    }
    Ok(bytes)
}

pub(super) struct MoeLoader<'a, 'ctx> {
    ctx: &'ctx Context,
    stream: &'a Stream<'ctx>,
    kernels: &'a MoeKernels<'ctx>,
    staging: [PinnedBuffer<'ctx, u8>; 2],
    raw: [DeviceBuffer<'ctx, u8>; 2],
    events: [Option<Event<'ctx>>; 2],
    slot: usize,
}

impl<'a, 'ctx> MoeLoader<'a, 'ctx> {
    pub(super) fn new(
        ctx: &'ctx Context,
        stream: &'a Stream<'ctx>,
        kernels: &'a MoeKernels<'ctx>,
    ) -> Result<Self, String> {
        let init = || -> Checked<Self> {
            Ok(Self {
                ctx,
                stream,
                kernels,
                staging: [
                    ctx.allocate_pinned(MoeLayer::PREPACK_EXTRA_DEVICE_BYTES)?,
                    ctx.allocate_pinned(MoeLayer::PREPACK_EXTRA_DEVICE_BYTES)?,
                ],
                raw: [
                    ctx.allocate(MoeLayer::PREPACK_EXTRA_DEVICE_BYTES)?,
                    ctx.allocate(MoeLayer::PREPACK_EXTRA_DEVICE_BYTES)?,
                ],
                events: [None, None],
                slot: 0,
            })
        };
        init().map_err(|e| format!("allocating Hy4 MoE loader staging: {e}"))
    }

    fn wait_slot(&mut self, slot: usize) -> Checked<()> {
        if let Some(ev) = self.events[slot].take() {
            startup::timed("existing_repack_stream_sync", || ev.synchronize())?;
        }
        Ok(())
    }

    pub(super) fn finish(mut self) -> Result<(), String> {
        for slot in 0..2 {
            self.wait_slot(slot).map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    fn native<T: Element>(
        &mut self,
        source: &ReferencePackage<'_>,
        name: &str,
        dtype: DType,
        shape: &[usize],
    ) -> Checked<DeviceBuffer<'ctx, T>> {
        let bytes = checked_bytes(source, name, dtype, Layout::RowMajor, shape)?;
        let buf = self.ctx.allocate::<T>(shape.iter().product())?;
        let slot = self.slot;
        if buf.byte_len() != bytes.len() || bytes.len() > self.staging[slot].len() {
            return Err(format!("invalid width for {name}").into());
        }
        self.wait_slot(slot)?;
        self.staging[slot].as_mut_slice()?[..bytes.len()].copy_from_slice(&bytes);
        startup::h2d("h2d_enqueue", buf.byte_len(), || {
            self.stream
                .copy_from_host_bytes_async(&self.staging[slot], 0, &buf)
        })?;
        self.events[slot] = Some(self.stream.record_event()?);
        self.slot = 1 - slot;
        Ok(buf)
    }

    fn projection<'p>(
        &mut self,
        source: &'p ReferencePackage<'_>,
        prefix: &str,
    ) -> Checked<(Projection<'ctx>, RoutedPlanes<'p>)> {
        let weights = Plane::open(
            source,
            &format!("{prefix}.weight"),
            DType::U8,
            Layout::ModeloptNvfp4WeightV1,
            &[E, L, L / 2],
        )?;
        let scales = Plane::open(
            source,
            &format!("{prefix}.weight_scale"),
            DType::Fp8E4m3,
            Layout::ModeloptNvfp4BlockScaleV1,
            &[E, L, L / 16],
        )?;
        let global = checked_bytes(
            source,
            &format!("{prefix}.weight_scale_2"),
            DType::F32,
            Layout::ModeloptNvfp4GlobalScaleV1,
            &[E],
        )?;
        let w = self.ctx.allocate::<u8>(E * CODE_BYTES)?;
        let s = self.ctx.allocate::<u8>(E * SCALE_BYTES)?;
        let g = self.ctx.allocate::<f32>(E * 2)?;
        let slot = self.slot;
        self.wait_slot(slot)?;
        for (dst, src) in self.staging[slot].as_mut_slice()?[..g.byte_len()]
            .chunks_exact_mut(8)
            .zip(global.chunks_exact(4))
        {
            dst[..4].copy_from_slice(src);
            dst[4..].copy_from_slice(src);
        }
        startup::h2d("h2d_enqueue", g.byte_len(), || {
            self.stream
                .copy_from_host_bytes_async(&self.staging[slot], 0, &g)
        })?;
        self.events[slot] = Some(self.stream.record_event()?);
        self.slot = 1 - slot;
        Ok((Projection { w, s, g }, RoutedPlanes { weights, scales }))
    }

    fn repack(&mut self, projection: &Projection<'ctx>, first: usize, slot: usize) -> Checked<()> {
        let codes_len = LOAD_EXPERTS * CODE_BYTES;
        let words = (L * L / 8) as i32;
        startup::h2d("h2d_enqueue", self.raw[slot].byte_len(), || {
            self.stream
                .copy_from_host_async(&self.staging[slot], &self.raw[slot])
        })?;
        let repack = startup::span("moe_pack_and_scale_enqueue");
        self.kernels.launch(
            self.stream,
            Op::Pack,
            [self.kernels.sms, LOAD_EXPERTS as u32, 1],
            &[
                self.raw[slot].as_arg(),
                projection.w.as_arg_at(first * CODE_BYTES)?,
                (L as i32).into(),
                (L as i32).into(),
                words.into(),
                words.into(),
            ],
        )?;
        self.kernels.launch(
            self.stream,
            Op::Scale,
            [(SCALE_BYTES as u32).div_ceil(256), LOAD_EXPERTS as u32, 1],
            &[
                self.raw[slot].as_arg_at(codes_len)?,
                projection.s.as_arg_at(first * SCALE_BYTES)?,
                (L as i32).into(),
                ((L / 16) as i32).into(),
            ],
        )?;
        drop(repack);
        startup::repack_submitted(codes_len, self.raw[slot].byte_len() - codes_len);
        self.events[slot] = Some(self.stream.record_event()?);
        self.slot = 1 - slot;
        Ok(())
    }

    fn packed(&mut self, source: &ReferencePackage<'_>, prefix: &str) -> Checked<Projection<'ctx>> {
        let (projection, planes) = self.projection(source, prefix)?;
        let mut hashes = [FastSha256::new(), FastSha256::new()];
        for first in (0..E).step_by(LOAD_EXPERTS) {
            let slot = self.slot;
            self.wait_slot(slot)?;
            planes.read(first, self.staging[slot].as_mut_slice()?, &mut hashes)?;
            self.repack(&projection, first, slot)?;
        }
        planes.verify(hashes, prefix)?;
        planes.verified();
        Ok(projection)
    }

    fn packed_layer(
        &mut self,
        source: &ReferencePackage<'_>,
        prefix: &str,
    ) -> Checked<[Projection<'ctx>; 3]> {
        let names = PROJECTIONS.map(|part| format!("{prefix}.experts.{part}"));
        let [gate, up, down] = &names;
        let mode = source.routed_upload();
        if !mode.parallel() {
            return Ok([
                self.packed(source, gate)?,
                self.packed(source, up)?,
                self.packed(source, down)?,
            ]);
        }
        let [(gate, wg), (up, wu), (down, wd)] = [
            self.projection(source, gate)?,
            self.projection(source, up)?,
            self.projection(source, down)?,
        ];
        let planes = [wg, wu, wd];
        let projections = [gate, up, down];
        let split = mode == RoutedUpload::OffsetReaders;
        let mut inputs = Vec::with_capacity(PROJECTIONS.len() * if split { 2 } else { 1 });
        for (planes, name) in planes.iter().zip(&names) {
            if split {
                inputs.push((RoutedReader::plane(&planes.weights, CODE_BYTES, name)?, name.as_str()));
                inputs.push((RoutedReader::plane(&planes.scales, SCALE_BYTES, name)?, name.as_str()));
            } else {
                inputs.push((RoutedReader::Projection(planes), name.as_str()));
            }
        }
        let _stage = startup::span("parallel_routed_repack");
        std::thread::scope(|scope| -> Checked<()> {
            let mut channels = Vec::with_capacity(inputs.len());
            let mut readers = Vec::with_capacity(inputs.len());
            for (reader, name) in inputs {
                let (send, ready) = sync_channel(1);
                let (recycle, reuse) = sync_channel(1);
                let enter = startup::inherit_scope();
                readers.push(
                    std::thread::Builder::new()
                        .stack_size(READER_STACK_BYTES)
                        .spawn_scoped(scope, move || {
                            let _scope = enter();
                            reader.produce(name, send, reuse)
                        })?,
                );
                channels.push((ready, recycle));
            }
            let repacked = (|| -> Checked<()> {
                for first in (0..E).step_by(LOAD_EXPERTS) {
                    let more = first + LOAD_EXPERTS < E;
                    for (index, projection) in projections.iter().enumerate() {
                        let slot = self.slot;
                        self.wait_slot(slot)?;
                        let staging = self.staging[slot].as_mut_slice()?;
                        if split {
                            let (codes, scales) = staging.split_at_mut(LOAD_EXPERTS * CODE_BYTES);
                            copy_routed_batch(&channels[2 * index], codes, more)?;
                            copy_routed_batch(&channels[2 * index + 1], scales, more)?;
                        } else {
                            copy_routed_batch(&channels[index], staging, more)?;
                        }
                        self.repack(projection, first, slot)?;
                    }
                }
                Ok(())
            })();
            // Disconnect before joining, including after a failed CUDA upload or stream wait.
            drop(channels);
            for reader in readers {
                reader.join().map_err(|_| "Hy4 routed reader panicked")??;
            }
            repacked
        })?;
        for p in &planes {
            p.verified();
        }
        Ok(projections)
    }

    /// Load multiple routed layers with grouped multi-layer parallel pread + SHA-256
    /// (up to 3 layers = 9 concurrent weight planes) to saturate NVMe bandwidth while
    /// keeping temporary host batch memory bounded (~95 MiB).
    pub(super) fn load_layers_pipelined(
        &mut self,
        source: &ReferencePackage<'_>,
        layers: &[usize],
    ) -> Result<Vec<(usize, MoeLayer<'ctx>)>, String> {
        if !source.routed_upload().parallel() || layers.len() <= 1 {
            return layers
                .iter()
                .map(|&layer| Ok((layer, self.load_layer(source, layer)?)))
                .collect();
        }
        const GROUP_LAYERS: usize = 3;
        let split = source.routed_upload() == RoutedUpload::OffsetReaders;
        let mut out = Vec::with_capacity(layers.len());
        for group in layers.chunks(GROUP_LAYERS) {
            let mut load_group = || -> Checked<Vec<(usize, MoeLayer<'ctx>)>> {
                struct PendingLayer<'ctx, 'p> {
                    layer: usize,
                    pre: DeviceBuffer<'ctx, u16>,
                    router: DeviceBuffer<'ctx, u16>,
                    bias: DeviceBuffer<'ctx, f32>,
                    shared_gate: DeviceBuffer<'ctx, u16>,
                    shared_up: DeviceBuffer<'ctx, u16>,
                    post: DeviceBuffer<'ctx, u16>,
                    shared_down: DeviceBuffer<'ctx, u16>,
                    norm: DeviceBuffer<'ctx, u16>,
                    projections: [Projection<'ctx>; 3],
                    planes: [RoutedPlanes<'p>; 3],
                    names: [String; 3],
                }
                let mut pending = Vec::with_capacity(group.len());
                for &layer in group {
                    if !(1..=41).contains(&layer) {
                        return Err(format!("layer {layer} has no Hy4 routed experts").into());
                    }
                    let prefix = format!("model.layers.{layer}.mlp");
                    let name = |suffix: &str| format!("{prefix}.{suffix}");
                    let pre = self.native(
                        source,
                        &name("routed_expert_down_proj.weight"),
                        DType::Bf16,
                        &[L, H],
                    )?;
                    let router =
                        self.native(source, &name("gate.weight"), DType::Bf16, &[E, H])?;
                    let bias = self.native(
                        source,
                        &name("gate.e_score_correction_bias"),
                        DType::F32,
                        &[E],
                    )?;
                    let shared_gate = self.native(
                        source,
                        &name("shared_experts.gate_proj.weight"),
                        DType::Bf16,
                        &[L, H],
                    )?;
                    let shared_up = self.native(
                        source,
                        &name("shared_experts.up_proj.weight"),
                        DType::Bf16,
                        &[L, H],
                    )?;
                    let post = self.native(
                        source,
                        &name("routed_expert_up_proj.weight"),
                        DType::Bf16,
                        &[H, L],
                    )?;
                    let shared_down = self.native(
                        source,
                        &name("shared_experts.down_proj.weight"),
                        DType::Bf16,
                        &[H, L],
                    )?;
                    let norm = self.native(
                        source,
                        &name("combine_output_norm.weight"),
                        DType::Bf16,
                        &[H],
                    )?;
                    let names = PROJECTIONS.map(|part| format!("{prefix}.experts.{part}"));
                    let [g_name, u_name, d_name] = &names;
                    let [(gate, wg), (up, wu), (down, wd)] = [
                        self.projection(source, g_name)?,
                        self.projection(source, u_name)?,
                        self.projection(source, d_name)?,
                    ];
                    pending.push(PendingLayer {
                        layer,
                        pre,
                        router,
                        bias,
                        shared_gate,
                        shared_up,
                        post,
                        shared_down,
                        norm,
                        projections: [gate, up, down],
                        planes: [wg, wu, wd],
                        names,
                    });
                }
                let mut inputs =
                    Vec::with_capacity(pending.len() * PROJECTIONS.len() * if split { 2 } else { 1 });
                for item in &pending {
                    for (planes, name) in item.planes.iter().zip(&item.names) {
                        if split {
                            inputs.push((
                                RoutedReader::plane(&planes.weights, CODE_BYTES, name)?,
                                name.as_str(),
                            ));
                            inputs.push((
                                RoutedReader::plane(&planes.scales, SCALE_BYTES, name)?,
                                name.as_str(),
                            ));
                        } else {
                            inputs.push((RoutedReader::Projection(planes), name.as_str()));
                        }
                    }
                }
                let _stage = startup::span("parallel_routed_repack");
                std::thread::scope(|scope| -> Checked<()> {
                    let mut channels = Vec::with_capacity(inputs.len());
                    let mut readers = Vec::with_capacity(inputs.len());
                    for (reader, name) in inputs {
                        let (send, ready) = sync_channel(1);
                        let (recycle, reuse) = sync_channel(1);
                        let enter = startup::inherit_scope();
                        readers.push(
                            std::thread::Builder::new()
                                .stack_size(READER_STACK_BYTES)
                                .spawn_scoped(scope, move || {
                                    let _scope = enter();
                                    reader.produce(name, send, reuse)
                                })?,
                        );
                        channels.push((ready, recycle));
                    }
                    let repacked = (|| -> Checked<()> {
                        for first in (0..E).step_by(LOAD_EXPERTS) {
                            let more = first + LOAD_EXPERTS < E;
                            let mut proj_idx = 0usize;
                            for item in &pending {
                                for projection in &item.projections {
                                    let slot = self.slot;
                                    self.wait_slot(slot)?;
                                    let staging = self.staging[slot].as_mut_slice()?;
                                    if split {
                                        let (codes, scales) =
                                            staging.split_at_mut(LOAD_EXPERTS * CODE_BYTES);
                                        copy_routed_batch(&channels[2 * proj_idx], codes, more)?;
                                        copy_routed_batch(
                                            &channels[2 * proj_idx + 1],
                                            scales,
                                            more,
                                        )?;
                                    } else {
                                        copy_routed_batch(&channels[proj_idx], staging, more)?;
                                    }
                                    self.repack(projection, first, slot)?;
                                    proj_idx += 1;
                                }
                            }
                        }
                        Ok(())
                    })();
                    drop(channels);
                    for reader in readers {
                        reader.join().map_err(|_| "Hy4 routed reader panicked")??;
                    }
                    repacked
                })?;
                let mut done = Vec::with_capacity(pending.len());
                for item in pending {
                    for p in &item.planes {
                        p.verified();
                    }
                    let [gate, up, down] = item.projections;
                    done.push((
                        item.layer,
                        MoeLayer {
                            pre: item.pre,
                            router: item.router,
                            bias: item.bias,
                            shared_gate: item.shared_gate,
                            shared_up: item.shared_up,
                            post: item.post,
                            shared_down: item.shared_down,
                            norm: item.norm,
                            gate,
                            up,
                            down,
                        },
                    ));
                }
                Ok(done)
            };
            let built = load_group().map_err(|e| {
                let _ = self.stream.synchronize();
                format!("loading Hy4 MoE layers {group:?}: {e}")
            })?;
            out.extend(built);
        }
        Ok(out)
    }

    pub(super) fn load_layer(
        &mut self,
        source: &ReferencePackage<'_>,
        layer: usize,
    ) -> Result<MoeLayer<'ctx>, String> {
        if !(1..=41).contains(&layer) {
            return Err(format!("layer {layer} has no Hy4 routed experts"));
        }
        let mut load = || -> Checked<MoeLayer<'ctx>> {
            let prefix = format!("model.layers.{layer}.mlp");
            let name = |suffix: &str| format!("{prefix}.{suffix}");
            let pre = self.native(
                source,
                &name("routed_expert_down_proj.weight"),
                DType::Bf16,
                &[L, H],
            )?;
            let router = self.native(source, &name("gate.weight"), DType::Bf16, &[E, H])?;
            let bias = self.native(
                source,
                &name("gate.e_score_correction_bias"),
                DType::F32,
                &[E],
            )?;
            let shared_gate = self.native(
                source,
                &name("shared_experts.gate_proj.weight"),
                DType::Bf16,
                &[L, H],
            )?;
            let shared_up = self.native(
                source,
                &name("shared_experts.up_proj.weight"),
                DType::Bf16,
                &[L, H],
            )?;
            let post = self.native(
                source,
                &name("routed_expert_up_proj.weight"),
                DType::Bf16,
                &[H, L],
            )?;
            let shared_down = self.native(
                source,
                &name("shared_experts.down_proj.weight"),
                DType::Bf16,
                &[H, L],
            )?;
            let norm = self.native(
                source,
                &name("combine_output_norm.weight"),
                DType::Bf16,
                &[H],
            )?;
            let [gate, up, down] = self.packed_layer(source, &prefix)?;
            Ok(MoeLayer {
                pre,
                router,
                bias,
                shared_gate,
                shared_up,
                post,
                shared_down,
                norm,
                gate,
                up,
                down,
            })
        };
        load().map_err(|e| {
            let _ = self.stream.synchronize();
            format!("loading Hy4 MoE layer {layer}: {e}")
        })
    }
}

struct Projection<'ctx> {
    w: DeviceBuffer<'ctx, u8>,
    s: DeviceBuffer<'ctx, u8>,
    g: DeviceBuffer<'ctx, f32>,
}

pub(super) struct MoeLayer<'ctx> {
    pre: DeviceBuffer<'ctx, u16>,
    router: DeviceBuffer<'ctx, u16>,
    bias: DeviceBuffer<'ctx, f32>,
    shared_gate: DeviceBuffer<'ctx, u16>,
    shared_up: DeviceBuffer<'ctx, u16>,
    post: DeviceBuffer<'ctx, u16>,
    shared_down: DeviceBuffer<'ctx, u16>,
    norm: DeviceBuffer<'ctx, u16>,
    gate: Projection<'ctx>,
    up: Projection<'ctx>,
    down: Projection<'ctx>,
}

impl<'ctx> MoeLayer<'ctx> {
    pub(super) const DEVICE_BYTES: usize =
        3 * E * (CODE_BYTES + SCALE_BYTES + 8) + 2 * (5 * H * L + E * H + H) + 4 * E;
    pub(super) const PREPACK_EXTRA_DEVICE_BYTES: usize = STAGING_BYTES;
    pub(crate) const PARALLEL_ROUTED_EXTRA_HOST_BYTES: usize =
        PROJECTIONS.len() * (STAGING_BYTES + READER_STACK_BYTES);
    pub(crate) const OFFSET_ROUTED_EXTRA_STACK_BYTES: usize =
        PROJECTIONS.len() * READER_STACK_BYTES;

    #[cfg(test)]
    pub(super) fn load(
        ctx: &'ctx Context,
        stream: &Stream<'ctx>,
        kernels: &MoeKernels<'ctx>,
        source: &ReferencePackage<'_>,
        layer: usize,
    ) -> Result<Self, String> {
        let mut loader = MoeLoader::new(ctx, stream, kernels)?;
        let out = loader.load_layer(source, layer)?;
        loader.finish()?;
        Ok(out)
    }
}

pub(super) struct MoeWorkspace<'ctx> {
    max_rows: usize,
    max_chunk: usize,
    supports_b32: bool,
    pre: DeviceBuffer<'ctx, u16>,
    shared_gate: DeviceBuffer<'ctx, u16>,
    shared_up: DeviceBuffer<'ctx, u16>,
    logits: DeviceBuffer<'ctx, f32>,
    ids: DeviceBuffer<'ctx, i32>,
    weights: DeviceBuffer<'ctx, f32>,
    sorted: DeviceBuffer<'ctx, i32>,
    blocks: DeviceBuffer<'ctx, i32>,
    total: DeviceBuffer<'ctx, i32>,
    gate: DeviceBuffer<'ctx, u16>,
    up: DeviceBuffer<'ctx, u16>,
    tmp: DeviceBuffer<'ctx, f32>,
    down_f32: DeviceBuffer<'ctx, f32>,
    #[allow(dead_code)]
    pub(super) down_partial: DeviceBuffer<'ctx, f32>,
    locks: DeviceBuffer<'ctx, i32>,
    complete: SyncEvent<'ctx>,
    routing_union: Option<Box<[bool; E]>>,
    route_host: Option<PinnedBuffer<'ctx, i32>>,
}

const GROUPED_NVFP4_MAX_ROWS: usize = 64;

fn align_capacity(pairs: usize, block_size: usize) -> usize {
    pairs + (block_size - 1) * E.min(pairs)
}

/// Sizes fast MoE workspace strictly for `max_rows.min(FAST_MAX_CHUNK)` so
/// `--prefill-chunk 512` and `1024` use `block_size=32` (`FAST_MARLIN_TMP`)
/// while `chunk=2048` fits `block_size=64` (`FAST_MARLIN_TMP_M64`).
fn moe_workspace_sizing(max_rows: usize, fast: bool) -> (usize, usize, usize, usize) {
    let cap = if fast { FAST_MAX_CHUNK } else { MAX_CHUNK };
    let m = max_rows.min(cap);
    let align_bs = if fast {
        if m >= 2048 { 64 } else { 32 }
    } else {
        8
    };
    let tmp_per_cta = if fast {
        if m >= 2048 { FAST_MARLIN_TMP_M64 } else { FAST_MARLIN_TMP }
    } else {
        MARLIN_TMP
    };
    (cap, m, align_bs, tmp_per_cta)
}

fn select_fast_block_size(m: usize, supports_b32: bool, has_m64: bool) -> usize {
    if !supports_b32 {
        return 8;
    }
    if m >= 2048 {
        if has_m64 { 64 } else { 32 }
    } else if m >= 512 {
        32
    } else if m >= 128 {
        16
    } else {
        8
    }
}

fn grouped_nvfp4_max_groups(pairs: usize) -> usize {
    (E + pairs / 8).min(pairs)
}

fn use_grouped_nvfp4_gemv(
    m: usize,
    pairs: usize,
    has_grouped: bool,
    sorted_len: usize,
    blocks_len: usize,
) -> bool {
    let max_groups = grouped_nvfp4_max_groups(pairs);
    (2..=GROUPED_NVFP4_MAX_ROWS).contains(&m)
        && has_grouped
        && sorted_len >= max_groups + pairs
        && blocks_len >= max_groups + 1
}

impl<'ctx> MoeWorkspace<'ctx> {
    /// Per-row top-16 IDs (ascending), corresponding FP32 weights and all router logits.
    /// Only the final microchunk's active rows are defined after a successful dispatch.
    #[cfg(test)]
    pub(super) fn last_routes(
        &self,
    ) -> (
        &DeviceBuffer<'ctx, i32>,
        &DeviceBuffer<'ctx, f32>,
        &DeviceBuffer<'ctx, f32>,
    ) {
        (&self.ids, &self.weights, &self.logits)
    }

    #[cfg(test)]
    pub(super) fn device_bytes(max_rows: usize, sms: usize) -> usize {
        Self::device_bytes_for(max_rows, sms, false)
    }

    pub(super) fn device_bytes_for(max_rows: usize, sms: usize, fast: bool) -> usize {
        let (_, m, align_bs, tmp_per_cta) = moe_workspace_sizing(max_rows, fast);
        let pairs = m * TOP;
        let padded = align_capacity(pairs, align_bs);
        2 * (3 * m * L + 2 * pairs * L)
            + 4 * (m * E
                + 2 * pairs
                + padded
                + padded.div_ceil(8)
                + 1
                + L
                + 2 * TOP * L
                + sms * 2 * (1 + tmp_per_cta))
    }

    #[cfg(test)]
    pub(super) fn new(ctx: &'ctx Context, max_rows: usize) -> Result<Self, String> {
        Self::new_for(ctx, max_rows, false)
    }

    pub(super) fn new_for(ctx: &'ctx Context, max_rows: usize, fast: bool) -> Result<Self, String> {
        let alloc = || -> Checked<Self> {
            if max_rows == 0 {
                return Err("Hy4 MoE needs at least one row".into());
            }
            let (cap, m, align_bs, tmp_per_cta) = moe_workspace_sizing(max_rows, fast);
            let pairs = m * TOP;
            let padded = align_capacity(pairs, align_bs);
            let ctas = 2 * usize::try_from(ctx.multi_processor_count()?)?;
            let locks = ctx.allocate(ctas)?;
            // CUDA allocations have unspecified initial contents. Split-K barriers start at zero.
            let zero = ctx.allocate_pinned::<i32>(ctas)?;
            startup::h2d("h2d_existing_sync", locks.byte_len(), || {
                ctx.stream()?.copy_from_host(&zero, &locks)
            })?;
            let down_f32 = ctx.allocate::<f32>(L)?;
            let zero_f32 = ctx.allocate_pinned::<f32>(L)?;
            startup::h2d("h2d_existing_sync", down_f32.byte_len(), || {
                ctx.stream()?.copy_from_host(&zero_f32, &down_f32)
            })?;
            Ok(Self {
                max_rows,
                max_chunk: cap,
                supports_b32: fast,
                pre: ctx.allocate(m * L)?,
                shared_gate: ctx.allocate(m * L)?,
                shared_up: ctx.allocate(m * L)?,
                logits: ctx.allocate(m * E)?,
                ids: ctx.allocate(pairs)?,
                weights: ctx.allocate(pairs)?,
                sorted: ctx.allocate(padded)?,
                blocks: ctx.allocate(padded.div_ceil(8))?,
                total: ctx.allocate(1)?,
                gate: ctx.allocate(pairs * L)?,
                up: ctx.allocate(pairs * L)?,
                tmp: ctx.allocate(ctas * tmp_per_cta)?,
                down_f32,
                down_partial: ctx.allocate(2 * TOP * L)?,
                locks,
                complete: ctx.sync_event()?,
                routing_union: None,
                route_host: None,
            })
        };
        alloc().map_err(|e| e.to_string())
    }

    pub(super) fn set_routing_trace(&mut self, enabled: bool) {
        if enabled {
            self.routing_union
                .get_or_insert_with(|| Box::new([false; E]));
        } else {
            self.routing_union = None;
            self.route_host = None;
        }
    }

    pub(super) fn take_routing_union(&mut self) -> Vec<u16> {
        let Some(seen) = &mut self.routing_union else {
            return Vec::new();
        };
        seen.iter_mut()
            .enumerate()
            .filter_map(|(i, hit)| std::mem::take(hit).then_some(i as u16))
            .collect()
    }

    fn clear_routing_union(&mut self) {
        if let Some(seen) = &mut self.routing_union {
            seen.fill(false)
        }
    }

    // In fidelity mode the first 512 i32 words in the otherwise idle split-K
    // scratch retain each expert's hit count, saturated at two.
    fn count_routes(
        &self,
        stream: &Stream<'ctx>,
        kernels: &MoeKernels<'ctx>,
        pairs: usize,
        append: bool,
    ) -> Checked<()> {
        kernels.launch(
            stream,
            Op::FidelityCounts,
            [1, 1, 1],
            &[
                self.ids.as_arg(),
                self.tmp.as_arg(),
                (pairs as i32).into(),
                i32::from(append).into(),
            ],
        )
    }

    fn collect_routes(&mut self, stream: &Stream<'ctx>, pairs: usize) -> Checked<()> {
        let Some(seen) = &mut self.routing_union else {
            return Ok(());
        };
        if self.route_host.is_none() {
            self.route_host = Some(stream.allocate_pinned(self.ids.len())?);
        }
        let host = self.route_host.as_ref().unwrap();
        stream.copy_to_host_range_len(&self.ids, 0, host, pairs)?;
        for &id in &host.as_slice()?[..pairs] {
            let hit = seen
                .get_mut(id as usize)
                .ok_or_else(|| format!("invalid Hy4 routed expert id {id}"))?;
            *hit = true;
        }
        Ok(())
    }
}

impl<'ctx> Projection<'ctx> {
    #[allow(clippy::too_many_arguments)]
    fn run(
        &self,
        stream: &Stream<'ctx>,
        kernels: &MoeKernels<'ctx>,
        ws: &MoeWorkspace<'ctx>,
        a: &DeviceBuffer<'ctx, u16>,
        c: &DeviceBuffer<'ctx, u16>,
        m: usize,
        top: usize,
        pairs: usize,
        block_size: usize,
        ordered_expert: Option<super::ordered_expert_prefill::ExpertProjection<'_, 'ctx>>,
        fast: Option<&FastDecode<'ctx>>,
    ) -> Checked<()> {
        if kernels.fidelity {
            let args = [
                a.as_arg(),
                self.w.as_arg(),
                self.s.as_arg(),
                self.g.as_arg(),
                ws.ids.as_arg(),
                ws.tmp.as_arg(),
                c.as_arg(),
                (top as i32).into(),
            ];
            let pairs = (m * top) as u32;
            if let Some(expert) = ordered_expert {
                use super::ordered_expert_prefill::THREADS;
                stream.launch(
                    expert.function,
                    LaunchConfig::new([(L / expert.tile) as u32, pairs, 1], [THREADS, 1, 1], 0),
                    &args,
                )?;
                return Ok(());
            }
            return kernels.launch(stream, Op::FidelityExpert, [(L / 32) as u32, pairs, 1], &args);
        }
        let args = [
            a.as_arg(),
            self.w.as_arg(),
            c.as_arg(),
            ws.tmp.as_arg(),
            0u64.into(),
            0u64.into(),
            self.s.as_arg(),
            self.g.as_arg(),
            0u64.into(),
            ws.sorted.as_arg(),
            ws.blocks.as_arg(),
            ws.total.as_arg(),
            0u64.into(),
            (top as i32).into(),
            0i32.into(),
            (m as i32).into(),
            (L as i32).into(),
            (L as i32).into(),
            ws.locks.as_arg(),
            0i32.into(),
            0i32.into(),
            1i32.into(),
        ];
        if let Some(fast) = fast {
            return fast
                .marlin_moe(stream, &args, pairs, block_size)
                .map_err(|e| e.into());
        }
        kernels.launch(stream, Op::Gemm, [kernels.grid, 1, 1], &args)
    }
}

pub(super) type FastMoeCtx<'a, 'ctx> = (&'a Blas<'ctx>, &'a DeviceBuffer<'ctx, u8>, &'a FastDecode<'ctx>);

impl<'ctx> MoeLayer<'ctx> {
    #[allow(clippy::too_many_arguments)]
    fn project_and_route(
        &self,
        stream: &Stream<'ctx>,
        kernels: &MoeKernels<'ctx>,
        ws: &MoeWorkspace<'ctx>,
        x: &DeviceBuffer<'ctx, u16>,
        first: usize,
        m: usize,
        logical_rows: usize,
        router_only: bool,
        fast_ctx: Option<FastMoeCtx<'_, 'ctx>>,
    ) -> Checked<bool> {
        let r = m as u32;
        let mut shared_swiglu_fused = false;
        if !kernels.fidelity
            && !router_only
            && let Some((blas, blas_ws, fast)) = fast_ctx
        {
            if m <= 24 && fast.has_fast_gemv() {
                shared_swiglu_fused = fast.moe_input_gemv(
                    stream,
                    x.as_arg_at(first * H)?,
                    &self.pre,
                    &self.shared_gate,
                    &self.shared_up,
                    &self.router,
                    &ws.pre,
                    &ws.shared_gate,
                    &ws.shared_up,
                    &ws.logits,
                    m,
                )?;
            } else {
                let x_view = x.view(first * H, m * H)?;
                blas.gemm_bf16(stream, blas_ws, &x_view, &self.pre, &ws.pre, r, L as u32, H as u32)?;
                blas.gemm_bf16(
                    stream,
                    blas_ws,
                    &x_view,
                    &self.shared_gate,
                    &ws.shared_gate,
                    r,
                    L as u32,
                    H as u32,
                )?;
                blas.gemm_bf16(
                    stream,
                    blas_ws,
                    &x_view,
                    &self.shared_up,
                    &ws.shared_up,
                    r,
                    L as u32,
                    H as u32,
                )?;
                blas.gemm_bf16_to_f32(
                    stream,
                    blas_ws,
                    &x_view,
                    &self.router,
                    &ws.logits,
                    r,
                    E as u32,
                    H as u32,
                )?;
            }
        } else {
            let (op, grid, mode) = if kernels.fidelity {
                let columns = if router_only { E } else { 3 * L + E };
                (
                    Op::FidelityInput,
                    [(columns / 32) as u32, r, 1],
                    i32::try_from(logical_rows)?,
                )
            } else {
                (Op::Input, [320, r.div_ceil(16), 1], m as i32)
            };
            let args = [
                x.as_arg_at(first * H)?,
                self.pre.as_arg(),
                self.shared_gate.as_arg(),
                self.shared_up.as_arg(),
                self.router.as_arg(),
                ws.pre.as_arg(),
                ws.shared_gate.as_arg(),
                ws.shared_up.as_arg(),
                ws.logits.as_arg(),
                mode.into(),
                i32::from(router_only).into(),
            ];
            kernels.launch(
                stream,
                op,
                grid,
                if kernels.fidelity { &args } else { &args[..10] },
            )?;
        }
        if !kernels.fidelity
            && let Some((_, _, fast)) = fast_ctx
            && let Some(res) = fast.try_router_top16(
                stream,
                &ws.logits,
                &self.bias,
                &ws.ids,
                &ws.weights,
                m,
            )
        {
            res?;
            return Ok(shared_swiglu_fused);
        }
        kernels.launch(
            stream,
            kernels.route_op(),
            [r, 1, 1],
            &[
                ws.logits.as_arg(),
                self.bias.as_arg(),
                ws.ids.as_arg(),
                ws.weights.as_arg(),
            ],
        )?;
        Ok(shared_swiglu_fused)
    }

    #[allow(clippy::too_many_arguments)]
    fn output_projections(
        &self,
        stream: &Stream<'ctx>,
        kernels: &MoeKernels<'ctx>,
        routed: &DeviceBuffer<'ctx, u16>,
        shared: &DeviceBuffer<'ctx, u16>,
        out: &DeviceBuffer<'ctx, u16>,
        offset: usize,
        m: usize,
        single: bool,
    ) -> Checked<()> {
        let (op, grid, mode) = if kernels.fidelity {
            (
                Op::FidelityOutput,
                [(H / 32) as u32, m as u32, 1],
                i32::from(single),
            )
        } else {
            (
                Op::Output,
                [(H / 16) as u32, (m as u32).div_ceil(16), 1],
                m as i32,
            )
        };
        kernels.launch(
            stream,
            op,
            grid,
            &[
                routed.as_arg(),
                shared.as_arg(),
                self.post.as_arg(),
                self.shared_down.as_arg(),
                out.as_arg_at(offset)?,
                mode.into(),
            ],
        )
    }

    #[cfg(test)]
    pub(super) fn forward(
        &self,
        stream: &Stream<'ctx>,
        kernels: &MoeKernels<'ctx>,
        workspace: &mut MoeWorkspace<'ctx>,
        x: &DeviceBuffer<'ctx, u16>,
        out: &DeviceBuffer<'ctx, u16>,
        rows: usize,
    ) -> Result<(), String> {
        self.forward_with_expert(stream, kernels, workspace, x, out, rows, None, None)
            .map(|_| ())
    }

    pub(super) fn output_norm(&self) -> &DeviceBuffer<'ctx, u16> {
        &self.norm
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_with_expert(
        &self,
        stream: &Stream<'ctx>,
        kernels: &MoeKernels<'ctx>,
        workspace: &mut MoeWorkspace<'ctx>,
        x: &DeviceBuffer<'ctx, u16>,
        out: &DeviceBuffer<'ctx, u16>,
        rows: usize,
        ordered_expert: Option<super::ordered_expert_prefill::ExpertProjection<'_, 'ctx>>,
        fast_ctx: Option<FastMoeCtx<'_, 'ctx>>,
    ) -> Result<usize, String> {
        self.forward_observed::<false>(
            stream,
            kernels,
            workspace,
            x,
            out,
            rows,
            ordered_expert,
            fast_ctx,
            false,
            |_, _, _, _| Ok(()),
        )
        .map(|(dispatches, _)| dispatches)
    }

    /// Runs the routed+shared FFN and, when `defer_output_norm` is `true` and the fast
    /// `m <= 24` single-chunk output path executes, skips the trailing `output_norm` launch
    /// and returns `(expert_dispatches, true)` so the caller can fuse `self.output_norm()`
    /// directly into the subsequent iHC post (+ next pre) kernel.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_with_expert_defer_norm(
        &self,
        stream: &Stream<'ctx>,
        kernels: &MoeKernels<'ctx>,
        workspace: &mut MoeWorkspace<'ctx>,
        x: &DeviceBuffer<'ctx, u16>,
        out: &DeviceBuffer<'ctx, u16>,
        rows: usize,
        ordered_expert: Option<super::ordered_expert_prefill::ExpertProjection<'_, 'ctx>>,
        fast_ctx: Option<FastMoeCtx<'_, 'ctx>>,
        defer_output_norm: bool,
    ) -> Result<(usize, bool), String> {
        self.forward_observed::<false>(
            stream,
            kernels,
            workspace,
            x,
            out,
            rows,
            ordered_expert,
            fast_ctx,
            defer_output_norm,
            |_, _, _, _| Ok(()),
        )
    }

    // Each verification row has its own one-token router and expert cohort. The ticket
    // still owns a single workspace event and, if requested, the union of all row routes.
    pub(super) fn forward_independent_q1(
        &self,
        stream: &Stream<'ctx>,
        kernels: &MoeKernels<'ctx>,
        workspace: &mut MoeWorkspace<'ctx>,
        x: &DeviceBuffer<'ctx, u16>,
        out: &DeviceBuffer<'ctx, u16>,
        rows: usize,
    ) -> Result<(), String> {
        self.forward_observed::<true>(
            stream,
            kernels,
            workspace,
            x,
            out,
            rows,
            None,
            None,
            false,
            |_, _, _, _| Ok(()),
        )
        .map(|_| ())
    }

    // The normal path monomorphizes the empty observer away. The real checkpoint gate reads
    // operands here, before the next projection reuses their device allocation.
    #[allow(clippy::too_many_arguments)]
    fn forward_observed<const INDEPENDENT_Q1: bool>(
        &self,
        stream: &Stream<'ctx>,
        kernels: &MoeKernels<'ctx>,
        workspace: &mut MoeWorkspace<'ctx>,
        x: &DeviceBuffer<'ctx, u16>,
        out: &DeviceBuffer<'ctx, u16>,
        rows: usize,
        ordered_expert: Option<super::ordered_expert_prefill::ExpertProjection<'_, 'ctx>>,
        fast_ctx: Option<FastMoeCtx<'_, 'ctx>>,
        defer_output_norm: bool,
        mut observe: impl FnMut(&'static str, &DeviceBuffer<'ctx, u16>, usize, usize) -> Checked<()>,
    ) -> Result<(usize, bool), String> {
        workspace.clear_routing_union();
        if rows == 0 || rows > workspace.max_rows || rows > x.len() / H || rows > out.len() / H {
            return Err("Hy4 MoE input/output rows exceed buffer or workspace capacity".into());
        }
        let fast_ctx = fast_ctx.filter(|(_, _, f)| !kernels.fidelity && f.has_fast_moe());
        let fast = fast_ctx.map(|(_, _, f)| f);
        let mut forward = || -> Checked<(usize, bool)> {
            let mut expert_dispatches = 0;
            let mut output_norm_deferred = false;
            if fast.is_none() {
                stream.wait_sync_event(&workspace.complete)?;
            }
            let logical_rows = if INDEPENDENT_Q1 { 1 } else { rows };
            let chunk_limit = if fast.is_some() { workspace.max_chunk } else { MAX_CHUNK };
            let chunk_rows = logical_rows.min(chunk_limit);
            let single = logical_rows == 1;
            let can_defer_norm = defer_output_norm
                && !INDEPENDENT_Q1
                && !kernels.fidelity
                && rows <= 24
                && rows <= chunk_rows;
            let pre_count = kernels.fidelity && logical_rows > MAX_CHUNK;
            if pre_count {
                // Microchunk boundaries must not turn a multi-hit expert into a singleton.
                // Count the whole batch using only router logits/IDs before reusing scratch.
                for offset in (0..rows).step_by(MAX_CHUNK) {
                    let m = (rows - offset).min(MAX_CHUNK);
                    self.project_and_route(
                        stream, kernels, workspace, x, offset, m, rows, true, None,
                    )?;
                    workspace.count_routes(stream, kernels, m * TOP, offset != 0)?;
                }
            }
            for offset in (0..rows).step_by(chunk_rows) {
                let m = (rows - offset).min(chunk_rows);
                let pairs = m * TOP;
                let width = m * L;
                let block_size = if let Some(fast) = fast {
                    select_fast_block_size(m, workspace.supports_b32, fast.has_marlin_m64())
                } else {
                    8
                };
                let views = if INDEPENDENT_Q1 {
                    Some((x.view(offset * H, H)?, out.view(offset * H, H)?))
                } else {
                    None
                };
                let (input, output, first) = match &views {
                    Some((input, output)) => (input, output, 0),
                    None => (x, out, offset),
                };
                let idx = first * H;
                let shared_swiglu_fused = self.project_and_route(
                    stream,
                    kernels,
                    workspace,
                    input,
                    first,
                    m,
                    logical_rows,
                    false,
                    fast_ctx,
                )?;
                workspace.collect_routes(stream, pairs)?;
                let ws = &*workspace;
                observe("pre", &ws.pre, 0, width)?;
                observe("shared_gate", &ws.shared_gate, 0, width)?;
                observe("shared_up", &ws.shared_up, 0, width)?;
                let mut already_reduced = false;
                let fused_down_reduce = false;
                let use_grouped_gemv = fast.is_some_and(|f| {
                    f.has_fast_nvfp4_gemv()
                        && use_grouped_nvfp4_gemv(
                            m,
                            pairs,
                            f.has_grouped_nvfp4(),
                            ws.sorted.len(),
                            ws.blocks.len(),
                        )
                });
                if let Some(fast) =
                    fast.filter(|f| f.has_fast_nvfp4_gemv() && (m <= 8 || use_grouped_gemv))
                {
                    if use_grouped_gemv {
                        let max_groups = grouped_nvfp4_max_groups(pairs);
                        let unique_arg = ws.sorted.as_arg();
                        let group_pairs_arg = ws
                            .sorted
                            .as_arg_at(max_groups)
                            .map_err(|e| format!("moe group_pairs view: {e}"))?;
                        fast.nvfp4_group_experts(
                            stream,
                            &ws.ids,
                            unique_arg.clone(),
                            &ws.blocks,
                            group_pairs_arg.clone(),
                            &ws.total,
                            pairs,
                        )?;
                        fast.nvfp4_moe_grouped_gate_up_swiglu(
                            stream,
                            &ws.pre,
                            &self.gate.w,
                            &self.gate.s,
                            &self.gate.g,
                            &self.up.w,
                            &self.up.s,
                            &self.up.g,
                            unique_arg.clone(),
                            &ws.blocks,
                            group_pairs_arg.clone(),
                            &ws.total,
                            &ws.gate,
                            max_groups,
                        )?;
                        observe("routed_act", &ws.gate, 0, pairs * L)?;
                        fast.nvfp4_moe_grouped_gemv(
                            stream,
                            &ws.gate,
                            &self.down.w,
                            &self.down.s,
                            &self.down.g,
                            unique_arg,
                            &ws.blocks,
                            group_pairs_arg,
                            &ws.total,
                            &ws.up,
                            max_groups,
                        )?;
                        observe("routed_down", &ws.up, 0, pairs * L)?;
                    } else {
                        fast.nvfp4_moe_gate_up_swiglu(
                            stream,
                            &ws.pre,
                            &self.gate.w,
                            &self.gate.s,
                            &self.gate.g,
                            &self.up.w,
                            &self.up.s,
                            &self.up.g,
                            &ws.ids,
                            &ws.gate,
                            pairs,
                        )?;
                        observe("routed_act", &ws.gate, 0, pairs * L)?;
                        if m == 1 && fast.has_down_ksplit2_det() {
                            // Wave N14 profile: separate down_ksplit2_reduce (5.9 us) +
                            // moe_output_add_gemv (17.6 us) = 23.5 us beats fused 768-CTA
                            // moe_output_add_reduce_gemv (36.3 us, 147 MB L2 traffic).
                            fast.nvfp4_moe_down_ksplit2_det(
                                stream,
                                &ws.gate,
                                &self.down.w,
                                &self.down.s,
                                &self.down.g,
                                &ws.ids,
                                &ws.down_partial,
                                &ws.weights,
                                &ws.pre,
                                pairs,
                                m,
                            )?;
                            already_reduced = true;
                        } else if m == 1 && fast.has_down_ksplit2() {
                            fast.nvfp4_moe_down_ksplit2(
                                stream,
                                &ws.gate,
                                &self.down.w,
                                &self.down.s,
                                &self.down.g,
                                &ws.ids,
                                &ws.weights,
                                &ws.down_f32,
                                &ws.pre,
                                pairs,
                                width,
                            )?;
                            already_reduced = true;
                        } else {
                            fast.nvfp4_moe_gemv(
                                stream,
                                &ws.gate,
                                &self.down.w,
                                &self.down.s,
                                &self.down.g,
                                &ws.ids,
                                &ws.up,
                                pairs,
                                1,
                            )?;
                            observe("routed_down", &ws.up, 0, pairs * L)?;
                        }
                    }
                } else {
                    if kernels.fidelity {
                        if !pre_count {
                            ws.count_routes(stream, kernels, pairs, false)?;
                        }
                    } else if let Some(fast) = fast {
                        fast.align_m_blocks(
                            stream, &ws.ids, &ws.sorted, &ws.blocks, &ws.total, m, block_size,
                        )?;
                    } else {
                        stream.launch(
                            &kernels.funcs[Op::Align as usize],
                            LaunchConfig::new(
                                [1, 1, 1],
                                [256, 1, 1],
                                (pairs as u32).div_ceil(32) * E as u32,
                            ),
                            &[
                                ws.ids.as_arg(),
                                ws.sorted.as_arg(),
                                ws.blocks.as_arg(),
                                ws.total.as_arg(),
                                (m as i32).into(),
                            ],
                        )?;
                    }
                    // Wave N13 profile: 2x m32_n256_dp_s3 + swiglu (2,471 us) beats fused
                    // gate_up_swiglu_dp_s3 (2,558 us) due to N_TILE=128 A-read duplication.
                    let use_fused_marlin = false;
                    if use_fused_marlin {
                        let fast = fast.unwrap();
                        fast.marlin_moe_gate_up_swiglu(
                            stream,
                            block_size,
                            &ws.pre,
                            &self.gate.w,
                            &self.gate.s,
                            &self.gate.g,
                            &self.up.w,
                            &self.up.s,
                            &self.up.g,
                            &ws.gate,
                            &ws.sorted,
                            &ws.blocks,
                            &ws.total,
                            TOP,
                            m,
                            L,
                            L,
                            true,
                        )?;
                    } else {
                        self.gate.run(
                            stream, kernels, ws, &ws.pre, &ws.gate, m, TOP, pairs, block_size,
                            ordered_expert, fast,
                        )?;
                        self.up.run(
                            stream, kernels, ws, &ws.pre, &ws.up, m, TOP, pairs, block_size,
                            ordered_expert, fast,
                        )?;
                        observe("routed_gate", &ws.gate, 0, pairs * L)?;
                        observe("routed_up", &ws.up, 0, pairs * L)?;
                        if let Some(fast) = fast {
                            fast.swiglu_fast(stream, &ws.gate, &ws.up, &ws.gate, pairs * L, true)?;
                        } else {
                            kernels.swiglu(stream, &ws.gate, &ws.up, &ws.gate, pairs * L, true)?;
                        }
                    }
                    observe("routed_act", &ws.gate, 0, pairs * L)?;
                    self.down.run(
                        stream, kernels, ws, &ws.gate, &ws.up, pairs, 1, pairs, block_size,
                        ordered_expert, fast,
                    )?;
                    expert_dispatches += 3 * usize::from(ordered_expert.is_some());
                    observe("routed_down", &ws.up, 0, pairs * L)?;
                }
                if !already_reduced {
                    if let Some(fast) = fast {
                        fast.reduce_fast(stream, &ws.up, &ws.weights, &ws.pre, m)?;
                    } else {
                        kernels.launch(
                            stream,
                            Op::Reduce,
                            [(width as u32).div_ceil(256), 1, 1],
                            &[
                                ws.up.as_arg(),
                                ws.weights.as_arg(),
                                ws.pre.as_arg(),
                                (m as i32).into(),
                            ],
                        )?;
                    }
                }
                observe("weighted_reduce", &ws.pre, 0, width)?;
                if !shared_swiglu_fused {
                    if let Some(fast) = fast {
                        fast.swiglu_fast(
                            stream,
                            &ws.shared_gate,
                            &ws.shared_up,
                            &ws.shared_gate,
                            width,
                            false,
                        )?;
                    } else {
                        kernels.swiglu(
                            stream,
                            &ws.shared_gate,
                            &ws.shared_up,
                            &ws.shared_gate,
                            width,
                            false,
                        )?;
                    }
                }
                observe("shared_act", &ws.shared_gate, 0, width)?;
                if let Some((blas, blas_ws, fast)) = fast_ctx {
                    if fused_down_reduce {
                        fast.moe_output_add_reduce_gemv(
                            stream,
                            &ws.down_partial,
                            &ws.weights,
                            &ws.shared_gate,
                            &self.post,
                            &self.shared_down,
                            output.as_arg_at(idx)?,
                            m,
                        )?;
                        let out_view = output.view(idx, m * H)?;
                        observe("output_projections", &out_view, 0, m * H)?;
                        if can_defer_norm {
                            output_norm_deferred = true;
                        } else if let Some(res) =
                            fast.try_rmsnorm(stream, &out_view, &self.norm, &out_view, m, H)
                        {
                            res?;
                        } else {
                            kernels.normalize(stream, output, &self.norm, idx, m)?;
                        }
                    } else if m <= 24 && fast.has_fast_gemv() {
                        fast.moe_output_add_gemv(
                            stream,
                            &ws.pre,
                            &ws.shared_gate,
                            &self.post,
                            &self.shared_down,
                            output.as_arg_at(idx)?,
                            m,
                        )?;
                        let out_view = output.view(idx, m * H)?;
                        if can_defer_norm {
                            output_norm_deferred = true;
                        } else if let Some(res) =
                            fast.try_rmsnorm(stream, &out_view, &self.norm, &out_view, m, H)
                        {
                            res?;
                        } else {
                            kernels.normalize(stream, output, &self.norm, idx, m)?;
                        }
                    } else {
                        // ws.up and ws.gate (each pairs*L = 8*m*H >= m*H) are dead after down+reduce.
                        blas.gemm_bf16(
                            stream,
                            blas_ws,
                            &ws.pre,
                            &self.post,
                            &ws.up,
                            m as u32,
                            H as u32,
                            L as u32,
                        )?;
                        blas.gemm_bf16(
                            stream,
                            blas_ws,
                            &ws.shared_gate,
                            &self.shared_down,
                            &ws.gate,
                            m as u32,
                            H as u32,
                            L as u32,
                        )?;
                        fast.add_output_norm_fast(
                            stream,
                            ws.up.as_arg(),
                            ws.gate.as_arg(),
                            &self.norm,
                            output.as_arg_at(idx)?,
                            m,
                        )?;
                    }
                } else {
                    self.output_projections(
                        stream,
                        kernels,
                        &ws.pre,
                        &ws.shared_gate,
                        output,
                        idx,
                        m,
                        single,
                    )?;
                    observe("joined", output, idx, m * H)?;
                    kernels.normalize(stream, output, &self.norm, idx, m)?;
                }
                observe("output", output, idx, m * H)?;
            }
            if fast.is_none() {
                stream.record_sync_event(&workspace.complete)?;
            }
            Ok((expert_dispatches, output_norm_deferred))
        };
        forward().map_err(|e| {
            workspace.clear_routing_union();
            let _ = stream.synchronize();
            format!("Hy4 resident MoE dispatch failed: {e}")
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda::{CaptureMode, ffi::mock};

    #[cfg(target_os = "linux")]
    #[test]
    fn offset_reader_authenticates_before_publishing_its_last_batch() {
        use crate::executor::cuda_pack_test::TempDir;

        let dir = TempDir::new("hy4-offset-reader");
        let path = dir.0.join("plane");
        let mut data = vec![0xab; 13];
        let payload: Vec<u8> = (0..E).map(|i| (i ^ (i >> 8)) as u8).collect();
        data.extend(&payload);
        for (label, length, digest) in [
            ("good", data.len(), Sha256::digest(&payload).into()),
            ("bad digest", data.len(), [0; 32]),
            ("short pread", data.len() - 1, Sha256::digest(&payload).into()),
        ] {
            std::fs::write(&path, &data[..length]).unwrap();
            let file = File::open(&path).unwrap();
            let plane = Plane {
                source: DeviceRangeSource {
                    file: &file,
                    path: &path,
                    offset: 13,
                    byte_length: E,
                    is_device_only_file: true,
                },
                digest,
            };
            let input = RoutedReader::plane(&plane, 1, label).unwrap();
            std::thread::scope(|scope| {
                let (send, ready) = sync_channel(1);
                let (recycle, reuse) = sync_channel(1);
                let reader = scope.spawn(move || input.produce(label, send, reuse));
                let queue = (ready, recycle);
                let mut batch = [0; LOAD_EXPERTS];
                for (i, expected) in payload.chunks_exact(LOAD_EXPERTS).enumerate() {
                    let more = i + 1 < E / LOAD_EXPERTS;
                    let read = copy_routed_batch(&queue, &mut batch, more);
                    if more || label == "good" {
                        read.unwrap();
                        assert_eq!(batch, expected, "{label} batch {i}");
                    } else {
                        assert!(read.is_err(), "{label} published the last batch");
                    }
                }
                drop(queue);
                let result = reader.join().unwrap();
                match label {
                    "good" => result.unwrap(),
                    "bad digest" => assert!(result.unwrap_err().contains("SHA-256 mismatch")),
                    _ => assert!(result.unwrap_err().contains("reading Hy4 expert planes")),
                }
            });
        }
    }

    #[test]
    #[ignore = "set HY4_MOE_PACK to the offline-built pack directory"]
    fn loads_the_compiled_pack_with_the_cuda_mock() {
        use crate::executor::cuda_pack_test::TempDir;
        use std::fs;

        mock::reset();
        mock::set_function_registers("hy4_marlin", 94);
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();
        let pack = std::env::var_os("HY4_MOE_PACK").expect("expected HY4_MOE_PACK");
        let root = Path::new(&pack);
        let kernels = MoeKernels::load(&ctx, root).unwrap();
        assert_eq!(kernels.funcs.len(), 10);
        assert_eq!((kernels.sms, kernels.grid), (74, 148));
        let fidelity = MoeKernels::load_for_math(&ctx, root, true).unwrap();
        assert!(fidelity.fidelity);
        assert_eq!(fidelity.funcs.len(), Op::ALL.len());
        if let Some(control) = std::env::var_os("HY4_MOE_CONTROL_PACK") {
            let control = Path::new(&control);
            assert_eq!(MoeKernels::load(&ctx, control).unwrap().funcs.len(), 10);
            assert!(MoeKernels::load_for_math(&ctx, control, true).is_err());
        }

        let legacy = TempDir::new("hy4-moe-marlin-pack");
        let mut manifest: serde_json::Value =
            serde_json::from_slice(&fs::read(root.join("manifest.json")).unwrap()).unwrap();
        let entries = manifest["kernels"].as_array_mut().unwrap();
        entries.retain(|entry| !entry["name"].as_str().unwrap().starts_with("hy4_fidelity_"));
        for entry in entries {
            let cubin = entry["cubin"].as_str().unwrap();
            fs::copy(root.join(cubin), legacy.0.join(cubin)).unwrap();
        }
        fs::write(
            legacy.0.join("manifest.json"),
            serde_json::to_vec(&manifest).unwrap(),
        )
        .unwrap();
        assert_eq!(MoeKernels::load(&ctx, &legacy.0).unwrap().funcs.len(), 10);
        assert!(MoeKernels::load_for_math(&ctx, &legacy.0, true).is_err());
    }

    fn mock_layer(ctx: &Context) -> MoeLayer<'_> {
        let projection = || Projection {
            w: ctx.allocate(1).unwrap(),
            s: ctx.allocate(1).unwrap(),
            g: ctx.allocate(2).unwrap(),
        };
        MoeLayer {
            pre: ctx.allocate(1).unwrap(),
            router: ctx.allocate(1).unwrap(),
            bias: ctx.allocate(1).unwrap(),
            shared_gate: ctx.allocate(1).unwrap(),
            shared_up: ctx.allocate(1).unwrap(),
            post: ctx.allocate(1).unwrap(),
            shared_down: ctx.allocate(1).unwrap(),
            norm: ctx.allocate(1).unwrap(),
            gate: projection(),
            up: projection(),
            down: projection(),
        }
    }

    fn mock_kernels(ctx: &Context) -> MoeKernels<'_> {
        let module = ctx.load_module(b"mock Hy4 cubin").unwrap();
        MoeKernels {
            funcs: Op::ALL
                .iter()
                .map(|op| module.get_function(op.abi().0).unwrap())
                .collect(),
            ordered_norm: Some(load_ordered_norm(ctx).unwrap()),
            sms: 74,
            grid: 148,
            fidelity: false,
            pack32_compatible: false,
        }
    }

    #[test]
    fn independent_q1_uses_singleton_rows_and_traces_one_ticket_union() {
        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();
        let stream = ctx.stream().unwrap();
        let layer = mock_layer(&ctx);
        let mut kernels = mock_kernels(&ctx);
        kernels.fidelity = true;
        let mut ws = MoeWorkspace::new(&ctx, 97).unwrap();
        let x = ctx.allocate(97 * H).unwrap();
        let out = ctx.allocate(97 * H).unwrap();
        for rows in [1, 2, 3, 97] {
            mock::clear_launches();
            layer
                .forward_independent_q1(&stream, &kernels, &mut ws, &x, &out, rows)
                .unwrap();
            let records = mock::launches();
            for (name, arg, base) in [
                ("hy4_fidelity_input", 0, x.raw_address()),
                ("hy4_fidelity_output", 4, out.raw_address()),
            ] {
                let launches: Vec<_> = records.iter().filter(|r| r.name == name).collect();
                assert_eq!(launches.len(), rows);
                for (row, launch) in launches.iter().enumerate() {
                    assert_eq!(launch.grid[1], 1);
                    assert_eq!(launch.arguments[arg], base + (row * H * 2) as u64);
                    assert_eq!(launch.arguments[if arg == 0 { 9 } else { 5 }], 1);
                }
            }
            let counts: Vec<_> = records
                .iter()
                .filter(|r| r.name == "hy4_fidelity_counts")
                .collect();
            assert_eq!(counts.len(), rows);
            assert!(counts.iter().all(|r| r.arguments[2..] == [TOP as u64, 0]));
            assert_eq!(
                records
                    .iter()
                    .filter(|r| r.name == "hy4_fidelity_route")
                    .count(),
                rows
            );
        }
        assert!(mock::downloads().is_empty());
        ws.set_routing_trace(true);
        let ptr = ws.ids.raw_address();
        let queue = |id: i32| {
            mock::queue_download_contents(
                ptr,
                [id; TOP].into_iter().flat_map(i32::to_ne_bytes).collect(),
            );
        };
        for id in [430, 17, 430] {
            queue(id);
        }
        layer
            .forward_independent_q1(&stream, &kernels, &mut ws, &x, &out, 3)
            .unwrap();
        assert_eq!(mock::downloads(), [TOP * 4; 3]);
        assert_eq!(ws.take_routing_union(), [17, 430]);
        queue(37);
        queue(512);
        assert!(
            layer
                .forward_independent_q1(&stream, &kernels, &mut ws, &x, &out, 2)
                .is_err()
        );
        assert!(ws.take_routing_union().is_empty());
        queue(8);
        layer
            .forward_independent_q1(&stream, &kernels, &mut ws, &x, &out, 1)
            .unwrap();
        assert_eq!(ws.take_routing_union(), [8]);
        assert!(
            layer
                .forward_independent_q1(&stream, &kernels, &mut ws, &x, &out, 98)
                .is_err()
        );
        assert!(ws.take_routing_union().is_empty());
    }

    #[test]
    fn fidelity_counts_the_logical_batch_before_microchunked_expert_dispatch() {
        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();
        let stream = ctx.stream().unwrap();
        let layer = mock_layer(&ctx);
        let mut kernels = mock_kernels(&ctx);
        kernels.fidelity = true;
        let mut ws = MoeWorkspace::new(&ctx, 97).unwrap();
        let x = ctx.allocate(97 * H).unwrap();
        let out = ctx.allocate(97 * H).unwrap();
        for rows in [1, 2, 3, 4, 6, 96, 97] {
            mock::clear_launches();
            layer
                .forward(&stream, &kernels, &mut ws, &x, &out, rows)
                .unwrap();
            let records = mock::launches();
            let grids = |name: &str| {
                records
                    .iter()
                    .filter(|launch| launch.name == name)
                    .map(|launch| launch.grid)
                    .collect::<Vec<_>>()
            };
            let chunks: Vec<_> = (0..rows)
                .step_by(MAX_CHUNK)
                .map(|first| (rows - first).min(MAX_CHUNK) as u32)
                .collect();
            let mut inputs = Vec::new();
            if rows > MAX_CHUNK {
                inputs.extend(chunks.iter().map(|&m| [(E / 32) as u32, m, 1]));
                let names: Vec<_> = records[..6]
                    .iter()
                    .map(|launch| launch.name.as_str())
                    .collect();
                assert_eq!(
                    names,
                    [
                        "hy4_fidelity_input",
                        "hy4_fidelity_route",
                        "hy4_fidelity_counts"
                    ]
                    .repeat(2)
                );
            }
            inputs.extend(chunks.iter().map(|&m| [((3 * L + E) / 32) as u32, m, 1]));
            assert_eq!(grids("hy4_fidelity_input"), inputs);
            for launch in records.iter().filter(|l| l.name == "hy4_fidelity_input") {
                assert_eq!(launch.arguments[9] as u32, rows as u32);
            }
            assert_eq!(grids("hy4_fidelity_counts"), vec![[1, 1, 1]; chunks.len()]);
            let expert_grids: Vec<_> = chunks
                .iter()
                .flat_map(|&m| [[(L / 32) as u32, m * TOP as u32, 1]; 3])
                .collect();
            assert_eq!(grids("hy4_fidelity_expert"), expert_grids);
            assert_eq!(
                grids("hy4_ordered_norm"),
                chunks.iter().map(|&m| [m, 1, 1]).collect::<Vec<_>>()
            );
            assert!(grids("hy4_output_norm").is_empty());
            assert!(grids("hy4_marlin").is_empty());
            assert!(grids("hy4_align8").is_empty());
            assert!(mock::downloads().is_empty());
        }
    }

    #[test]
    fn captures_the_routed_and_shared_chain_across_the_microbatch_boundary() {
        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();
        let stream = ctx.stream().unwrap();
        let kernels = mock_kernels(&ctx);
        let layer = mock_layer(&ctx);
        let before = mock::allocated_bytes();
        let mut ws = MoeWorkspace::new(&ctx, 97).unwrap();
        assert_eq!(
            mock::allocated_bytes() - before,
            MoeWorkspace::device_bytes(96, 74)
        );
        let x = ctx.allocate(97 * H).unwrap();
        let out = ctx.allocate(97 * H).unwrap();
        let short = ctx.allocate(96 * H).unwrap();
        for (input, output, rows) in [
            (&x, &out, 0),
            (&x, &out, 98),
            (&short, &out, 97),
            (&x, &short, 97),
        ] {
            assert!(
                layer
                    .forward(&stream, &kernels, &mut ws, input, output, rows)
                    .is_err()
            );
        }
        assert!(mock::launches().is_empty());
        stream.begin_capture(CaptureMode::ThreadLocal).unwrap();
        layer
            .forward(&stream, &kernels, &mut ws, &x, &out, 97)
            .unwrap();
        let _graph = stream.end_capture().unwrap();
        let launches = mock::captured_launches();
        let chain = [
            Op::Input,
            Op::Route,
            Op::Align,
            Op::Gemm,
            Op::Gemm,
            Op::Gate,
            Op::Gemm,
            Op::Reduce,
            Op::Gate,
            Op::Output,
            Op::Norm,
        ];
        assert_eq!(launches.len(), 2 * chain.len());
        for (records, m) in launches.chunks_exact(chain.len()).zip([96u32, 1]) {
            let tiled = m.div_ceil(16);
            let latent_blocks = m * L as u32 / 256;
            let grids = [
                [320, tiled, 1],
                [m, 1, 1],
                [1, 1, 1],
                [148, 1, 1],
                [148, 1, 1],
                [latent_blocks * 16, 1, 1],
                [148, 1, 1],
                [latent_blocks, 1, 1],
                [latent_blocks, 1, 1],
                [192, tiled, 1],
                [m, 1, 1],
            ];
            for ((record, op), grid) in records.iter().zip(chain).zip(grids) {
                let (name, threads, max_shared, _) = op.abi();
                let shared = if matches!(op, Op::Align) {
                    (m * TOP as u32).div_ceil(32) * E as u32
                } else {
                    max_shared
                };
                assert_eq!(record.name, name);
                assert_eq!(record.grid, grid, "{name}");
                assert_eq!(record.block, [threads, 1, 1], "{name}");
                assert_eq!(record.shared_memory_bytes, shared, "{name}");
            }
        }
        assert!(mock::captured_copies().is_empty());
        assert!(mock::downloads().is_empty());
        assert!(ws.route_host.is_none());
    }

    #[test]
    fn routing_trace_unions_microbatches_and_clears_failed_or_unclaimed_results() {
        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();
        let stream = ctx.stream().unwrap();
        let layer = mock_layer(&ctx);
        let kernels = mock_kernels(&ctx);
        let mut ws = MoeWorkspace::new(&ctx, 97).unwrap();
        let x = ctx.allocate(97 * H).unwrap();
        let out = ctx.allocate(97 * H).unwrap();
        let ptr = ws.ids.raw_address();
        let queue = |rows: usize, first: i32, second: i32| {
            let ids = [first, second]
                .into_iter()
                .cycle()
                .take(rows * TOP)
                .flat_map(i32::to_ne_bytes)
                .collect();
            mock::queue_download_contents(ptr, ids);
        };
        ws.set_routing_trace(true);
        queue(96, 400, 0);
        queue(1, 511, 400);
        layer
            .forward(&stream, &kernels, &mut ws, &x, &out, 97)
            .unwrap();
        assert_eq!(mock::downloads(), [96 * TOP * 4, TOP * 4]);
        assert_eq!(ws.take_routing_union(), [0, 400, 511]);
        assert!(ws.take_routing_union().is_empty());

        for bad in [-1, 512] {
            queue(96, 5, 6);
            queue(1, 10, bad);
            let error = layer
                .forward(&stream, &kernels, &mut ws, &x, &out, 97)
                .unwrap_err();
            assert!(error.contains(&format!("invalid Hy4 routed expert id {bad}")));
            assert!(ws.take_routing_union().is_empty());
        }
        queue(1, 2, 3);
        layer
            .forward(&stream, &kernels, &mut ws, &x, &out, 1)
            .unwrap();
        queue(1, 9, 11);
        layer
            .forward(&stream, &kernels, &mut ws, &x, &out, 1)
            .unwrap();
        assert_eq!(ws.take_routing_union(), [9, 11]);

        queue(1, 20, 23);
        layer
            .forward(&stream, &kernels, &mut ws, &x, &out, 1)
            .unwrap();
        assert!(
            layer
                .forward(&stream, &kernels, &mut ws, &x, &out, 0)
                .is_err()
        );
        assert!(ws.take_routing_union().is_empty());
        ws.set_routing_trace(false);
        let traced_copies = mock::downloads().len();
        layer
            .forward(&stream, &kernels, &mut ws, &x, &out, 97)
            .unwrap();
        assert_eq!(mock::downloads().len(), traced_copies);
        assert!(ws.route_host.is_none());
    }

    #[test]
    fn fast_moe_sizing_and_block_size_tiering() {
        assert_eq!(FAST_MAX_CHUNK, 2048);
        // chunk=512 and chunk=1024 both use align_bs=32 and FAST_MARLIN_TMP;
        // only m>=2048 steps up to block_size=64 and FAST_MARLIN_TMP_M64.
        assert_eq!(moe_workspace_sizing(512, true), (2048, 512, 32, FAST_MARLIN_TMP));
        assert_eq!(moe_workspace_sizing(1024, true), (2048, 1024, 32, FAST_MARLIN_TMP));
        assert_eq!(moe_workspace_sizing(2047, true), (2048, 2047, 32, FAST_MARLIN_TMP));
        assert_eq!(moe_workspace_sizing(2048, true), (2048, 2048, 64, FAST_MARLIN_TMP_M64));
        assert_eq!(moe_workspace_sizing(4096, true), (2048, 2048, 64, FAST_MARLIN_TMP_M64));
        assert_eq!(moe_workspace_sizing(512, false), (MAX_CHUNK, MAX_CHUNK, 8, MARLIN_TMP));

        for (m, expected_no_m64, expected_m64) in [
            (1, 8, 8),
            (8, 8, 8),
            (9, 8, 8),
            (16, 8, 8),
            (127, 8, 8),
            (128, 16, 16),
            (511, 16, 16),
            (512, 32, 32),
            (1023, 32, 32),
            (1024, 32, 32),
            (2047, 32, 32),
            (2048, 32, 64),
        ] {
            assert_eq!(select_fast_block_size(m, true, false), expected_no_m64, "m={m}");
            assert_eq!(select_fast_block_size(m, true, true), expected_m64, "m={m}");
            assert_eq!(select_fast_block_size(m, false, true), 8, "m={m}");
        }
    }

    #[test]
    fn grouped_nvfp4_gemv_threshold_and_down_partial_workspace() {
        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();
        for max_rows in [2usize, 6, 16, 512, 1024, 2048] {
            let before = mock::allocated_bytes();
            let ws = MoeWorkspace::new_for(&ctx, max_rows, true).unwrap();
            assert_eq!(
                mock::allocated_bytes() - before,
                MoeWorkspace::device_bytes_for(max_rows, 74, true),
                "max_rows={max_rows}"
            );
            assert_eq!(ws.down_partial.len(), 2 * TOP * L);
            assert_eq!(ws.down_partial.byte_len(), 192 * 1024);
            assert_eq!(ws.total.len(), 1);
            let max_m = max_rows.min(GROUPED_NVFP4_MAX_ROWS);
            let max_g = grouped_nvfp4_max_groups(max_m * TOP);
            assert!(ws.sorted.len() >= max_g + max_m * TOP);
            assert!(ws.blocks.len() >= max_g + 1);
            for m in 2..=max_m {
                assert!(
                    use_grouped_nvfp4_gemv(m, m * TOP, true, ws.sorted.len(), ws.blocks.len()),
                    "max_rows={max_rows}, m={m}"
                );
            }
            assert!(!use_grouped_nvfp4_gemv(1, TOP, true, ws.sorted.len(), ws.blocks.len()));
            assert!(!use_grouped_nvfp4_gemv(65, 65 * TOP, true, ws.sorted.len(), ws.blocks.len()));
            assert!(!use_grouped_nvfp4_gemv(
                max_m,
                max_m * TOP,
                false,
                ws.sorted.len(),
                ws.blocks.len()
            ));
            assert!(!use_grouped_nvfp4_gemv(
                max_m,
                max_m * TOP,
                true,
                max_g + max_m * TOP - 1,
                ws.blocks.len()
            ));
            assert!(!use_grouped_nvfp4_gemv(
                max_m,
                max_m * TOP,
                true,
                ws.sorted.len(),
                max_g
            ));
        }
    }
}
