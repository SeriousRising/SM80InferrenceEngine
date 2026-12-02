//! Resident Hy4 latent MoE. Each projection keeps the checkpoint's own FP32 global scales.
//! The serving ABI matches the standalone SM80 full-codebook and ordered-BF16-ULP gate.
#[cfg(test)]
#[path = "moe_checkpoint_gate.rs"]
mod checkpoint_device_gate;

use crate::cuda::{
    Context, DeviceBuffer, Element, Function, KernelArg, LaunchConfig, PinnedBuffer, Stream,
    SyncEvent,
};
use crate::execution_package::{
    DType, Layout,
    hy4::{ReferencePackage, RoutedUpload},
};
use crate::executor::hy4::load_ordered_norm;
use crate::executor::manifest::{KernelManifest, KernelSpec, verify_cubins};
use crate::host_tensors::{DeviceRangeSource, drop_device_range_page_cache};
use crate::hy4_startup as startup;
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
const LOAD_EXPERTS: usize = 8;
const CODE_BYTES: usize = L * L / 2;
const SCALE_BYTES: usize = L * L / 16;
const PROJECTIONS: [&str; 3] = ["gate_proj", "up_proj", "down_proj"];
const STAGING_BYTES: usize = LOAD_EXPERTS * (CODE_BYTES + SCALE_BYTES);
const READER_STACK_BYTES: usize = 256 * 1024;
const MARLIN_SHARED: u32 = 48 * 1024;
const MARLIN_TMP: usize = 16 * 128;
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

    fn read(&self, file: &File, offset: usize, dst: &mut [u8], hash: &mut Sha256) -> std::io::Result<()> {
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
    fn read(&self, first: usize, dst: &mut [u8], hashes: &mut [Sha256; 2]) -> std::io::Result<()> {
        let (raw_w, raw_s) = dst.split_at_mut(LOAD_EXPERTS * CODE_BYTES);
        self.weights
            .read(self.weights.source.file, first * CODE_BYTES, raw_w, &mut hashes[0])?;
        self.scales
            .read(self.scales.source.file, first * SCALE_BYTES, raw_s, &mut hashes[1])
    }

    fn verify(&self, hashes: [Sha256; 2], prefix: &str) -> Result<(), String> {
        let [weight_hash, scale_hash] = hashes;
        if weight_hash.finalize()[..] != self.weights.digest
            || scale_hash.finalize()[..] != self.scales.digest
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
        let mut hashes = [Sha256::new(), Sha256::new()];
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
                        if hash.finalize()[..] != plane.digest {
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

struct Loader<'a, 'ctx> {
    ctx: &'ctx Context,
    stream: &'a Stream<'ctx>,
    kernels: &'a MoeKernels<'ctx>,
    staging: PinnedBuffer<'ctx, u8>,
    raw: DeviceBuffer<'ctx, u8>,
}

impl<'ctx> Loader<'_, 'ctx> {
    fn native<T: Element>(
        &mut self,
        source: &ReferencePackage<'_>,
        name: &str,
        dtype: DType,
        shape: &[usize],
    ) -> Checked<DeviceBuffer<'ctx, T>> {
        let bytes = checked_bytes(source, name, dtype, Layout::RowMajor, shape)?;
        let buf = self.ctx.allocate::<T>(shape.iter().product())?;
        if buf.byte_len() != bytes.len() || bytes.len() > self.staging.len() {
            return Err(format!("invalid width for {name}").into());
        }
        self.staging.as_mut_slice()?[..bytes.len()].copy_from_slice(&bytes);
        startup::h2d("h2d_enqueue", buf.byte_len(), || {
            self.stream
                .copy_from_host_bytes_async(&self.staging, 0, &buf)
        })?;
        startup::timed("existing_stream_sync", || self.stream.synchronize())?;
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
        for (dst, src) in self.staging.as_mut_slice()?[..g.byte_len()]
            .chunks_exact_mut(8)
            .zip(global.chunks_exact(4))
        {
            dst[..4].copy_from_slice(src);
            dst[4..].copy_from_slice(src);
        }
        startup::h2d("h2d_enqueue", g.byte_len(), || {
            self.stream.copy_from_host_bytes_async(&self.staging, 0, &g)
        })?;
        startup::timed("existing_stream_sync", || self.stream.synchronize())?;
        Ok((Projection { w, s, g }, RoutedPlanes { weights, scales }))
    }

    fn repack(&self, projection: &Projection<'ctx>, first: usize) -> Checked<()> {
        let codes_len = LOAD_EXPERTS * CODE_BYTES;
        let words = (L * L / 8) as i32;
        startup::h2d("h2d_enqueue", self.raw.byte_len(), || {
            self.stream.copy_from_host_async(&self.staging, &self.raw)
        })?;
        let repack = startup::span("moe_pack_and_scale_enqueue");
        self.kernels.launch(
            self.stream,
            Op::Pack,
            [self.kernels.sms, LOAD_EXPERTS as u32, 1],
            &[
                self.raw.as_arg(),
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
                self.raw.as_arg_at(codes_len)?,
                projection.s.as_arg_at(first * SCALE_BYTES)?,
                (L as i32).into(),
                ((L / 16) as i32).into(),
            ],
        )?;
        drop(repack);
        startup::repack_submitted(codes_len, self.raw.byte_len() - codes_len);
        startup::timed("existing_repack_stream_sync", || self.stream.synchronize())?;
        Ok(())
    }

    fn packed(&mut self, source: &ReferencePackage<'_>, prefix: &str) -> Checked<Projection<'ctx>> {
        let (projection, planes) = self.projection(source, prefix)?;
        let mut hashes = [Sha256::new(), Sha256::new()];
        for first in (0..E).step_by(LOAD_EXPERTS) {
            planes.read(first, self.staging.as_mut_slice()?, &mut hashes)?;
            self.repack(&projection, first)?;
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
                        let staging = self.staging.as_mut_slice()?;
                        if split {
                            let (codes, scales) = staging.split_at_mut(LOAD_EXPERTS * CODE_BYTES);
                            copy_routed_batch(&channels[2 * index], codes, more)?;
                            copy_routed_batch(&channels[2 * index + 1], scales, more)?;
                        } else {
                            copy_routed_batch(&channels[index], staging, more)?;
                        }
                        self.repack(projection, first)?;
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

    pub(super) fn load(
        ctx: &'ctx Context,
        stream: &Stream<'ctx>,
        kernels: &MoeKernels<'ctx>,
        source: &ReferencePackage<'_>,
        layer: usize,
    ) -> Result<Self, String> {
        if !(1..=41).contains(&layer) {
            return Err(format!("layer {layer} has no Hy4 routed experts"));
        }
        let load = || -> Checked<Self> {
            let mut loader = Loader {
                ctx,
                stream,
                kernels,
                staging: ctx.allocate_pinned(Self::PREPACK_EXTRA_DEVICE_BYTES)?,
                raw: ctx.allocate(Self::PREPACK_EXTRA_DEVICE_BYTES)?,
            };
            let prefix = format!("model.layers.{layer}.mlp");
            let name = |suffix: &str| format!("{prefix}.{suffix}");
            let pre = loader.native(
                source,
                &name("routed_expert_down_proj.weight"),
                DType::Bf16,
                &[L, H],
            )?;
            let router = loader.native(source, &name("gate.weight"), DType::Bf16, &[E, H])?;
            let bias = loader.native(
                source,
                &name("gate.e_score_correction_bias"),
                DType::F32,
                &[E],
            )?;
            let shared_gate = loader.native(
                source,
                &name("shared_experts.gate_proj.weight"),
                DType::Bf16,
                &[L, H],
            )?;
            let shared_up = loader.native(
                source,
                &name("shared_experts.up_proj.weight"),
                DType::Bf16,
                &[L, H],
            )?;
            let post = loader.native(
                source,
                &name("routed_expert_up_proj.weight"),
                DType::Bf16,
                &[H, L],
            )?;
            let shared_down = loader.native(
                source,
                &name("shared_experts.down_proj.weight"),
                DType::Bf16,
                &[H, L],
            )?;
            let norm = loader.native(
                source,
                &name("combine_output_norm.weight"),
                DType::Bf16,
                &[H],
            )?;
            let [gate, up, down] = loader.packed_layer(source, &prefix)?;
            Ok(Self {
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
            let _ = stream.synchronize();
            format!("loading Hy4 MoE layer {layer}: {e}")
        })
    }
}

pub(super) struct MoeWorkspace<'ctx> {
    max_rows: usize,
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
    locks: DeviceBuffer<'ctx, i32>,
    complete: SyncEvent<'ctx>,
    routing_union: Option<Box<[bool; E]>>,
    route_host: Option<PinnedBuffer<'ctx, i32>>,
}

fn align_capacity(pairs: usize) -> usize {
    pairs + 7 * E.min(pairs)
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

    pub(super) fn device_bytes(max_rows: usize, sms: usize) -> usize {
        let m = max_rows.min(MAX_CHUNK);
        let pairs = m * TOP;
        let padded = align_capacity(pairs);
        2 * (3 * m * L + 2 * pairs * L)
            + 4 * (m * E + 2 * pairs + padded + padded.div_ceil(8) + 1 + sms * 2 * (1 + MARLIN_TMP))
    }

    pub(super) fn new(ctx: &'ctx Context, max_rows: usize) -> Result<Self, String> {
        let alloc = || -> Checked<Self> {
            if max_rows == 0 {
                return Err("Hy4 MoE needs at least one row".into());
            }
            let m = max_rows.min(MAX_CHUNK);
            let pairs = m * TOP;
            let padded = align_capacity(pairs);
            let ctas = 2 * usize::try_from(ctx.multi_processor_count()?)?;
            let locks = ctx.allocate(ctas)?;
            // CUDA allocations have unspecified initial contents. Split-K barriers start at zero.
            let zero = ctx.allocate_pinned::<i32>(ctas)?;
            startup::h2d("h2d_existing_sync", locks.byte_len(), || {
                ctx.stream()?.copy_from_host(&zero, &locks)
            })?;
            Ok(Self {
                max_rows,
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
                tmp: ctx.allocate(ctas * MARLIN_TMP)?,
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
    fn run(
        &self,
        stream: &Stream<'ctx>,
        kernels: &MoeKernels<'ctx>,
        ws: &MoeWorkspace<'ctx>,
        a: &DeviceBuffer<'ctx, u16>,
        c: &DeviceBuffer<'ctx, u16>,
        m: usize,
        top: usize,
        ordered_expert: Option<super::ordered_expert_prefill::ExpertProjection<'_, 'ctx>>,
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
        kernels.launch(
            stream,
            Op::Gemm,
            [kernels.grid, 1, 1],
            &[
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
            ],
        )
    }
}

impl<'ctx> MoeLayer<'ctx> {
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
    ) -> Checked<()> {
        let r = m as u32;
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
        )
    }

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
        self.forward_with_expert(stream, kernels, workspace, x, out, rows, None).map(|_| ())
    }

    pub(super) fn forward_with_expert(
        &self,
        stream: &Stream<'ctx>,
        kernels: &MoeKernels<'ctx>,
        workspace: &mut MoeWorkspace<'ctx>,
        x: &DeviceBuffer<'ctx, u16>,
        out: &DeviceBuffer<'ctx, u16>,
        rows: usize,
        ordered_expert: Option<super::ordered_expert_prefill::ExpertProjection<'_, 'ctx>>,
    ) -> Result<usize, String> {
        self.forward_observed::<false>(
            stream, kernels, workspace, x, out, rows, ordered_expert, |_, _, _, _| Ok(()),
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
            |_, _, _, _| Ok(()),
        ).map(|_| ())
    }

    // The normal path monomorphizes the empty observer away. The real checkpoint gate reads
    // operands here, before the next projection reuses their device allocation.
    fn forward_observed<const INDEPENDENT_Q1: bool>(
        &self,
        stream: &Stream<'ctx>,
        kernels: &MoeKernels<'ctx>,
        workspace: &mut MoeWorkspace<'ctx>,
        x: &DeviceBuffer<'ctx, u16>,
        out: &DeviceBuffer<'ctx, u16>,
        rows: usize,
        ordered_expert: Option<super::ordered_expert_prefill::ExpertProjection<'_, 'ctx>>,
        mut observe: impl FnMut(&'static str, &DeviceBuffer<'ctx, u16>, usize, usize) -> Checked<()>,
    ) -> Result<usize, String> {
        workspace.clear_routing_union();
        if rows == 0 || rows > workspace.max_rows || rows > x.len() / H || rows > out.len() / H {
            return Err("Hy4 MoE input/output rows exceed buffer or workspace capacity".into());
        }
        let mut forward = || -> Checked<usize> {
            let mut expert_dispatches = 0;
            stream.wait_sync_event(&workspace.complete)?;
            let logical_rows = if INDEPENDENT_Q1 { 1 } else { rows };
            let chunk_rows = logical_rows.min(MAX_CHUNK);
            let single = logical_rows == 1;
            let pre_count = kernels.fidelity && logical_rows > MAX_CHUNK;
            if pre_count {
                // Microchunk boundaries must not turn a multi-hit expert into a singleton.
                // Count the whole batch using only router logits/IDs before reusing scratch.
                for offset in (0..rows).step_by(MAX_CHUNK) {
                    let m = (rows - offset).min(MAX_CHUNK);
                    self.project_and_route(stream, kernels, workspace, x, offset, m, rows, true)?;
                    workspace.count_routes(stream, kernels, m * TOP, offset != 0)?;
                }
            }
            for offset in (0..rows).step_by(chunk_rows) {
                let m = (rows - offset).min(chunk_rows);
                let pairs = m * TOP;
                let width = m * L;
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
                self.project_and_route(
                    stream,
                    kernels,
                    workspace,
                    input,
                    first,
                    m,
                    logical_rows,
                    false,
                )?;
                workspace.collect_routes(stream, pairs)?;
                let ws = &*workspace;
                observe("pre", &ws.pre, 0, width)?;
                observe("shared_gate", &ws.shared_gate, 0, width)?;
                observe("shared_up", &ws.shared_up, 0, width)?;
                if kernels.fidelity {
                    if !pre_count {
                        ws.count_routes(stream, kernels, pairs, false)?;
                    }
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
                self.gate
                    .run(stream, kernels, ws, &ws.pre, &ws.gate, m, TOP, ordered_expert)?;
                self.up.run(stream, kernels, ws, &ws.pre, &ws.up, m, TOP, ordered_expert)?;
                observe("routed_gate", &ws.gate, 0, pairs * L)?;
                observe("routed_up", &ws.up, 0, pairs * L)?;
                kernels.swiglu(stream, &ws.gate, &ws.up, &ws.gate, pairs * L, true)?;
                observe("routed_act", &ws.gate, 0, pairs * L)?;
                self.down
                    .run(stream, kernels, ws, &ws.gate, &ws.up, pairs, 1, ordered_expert)?;
                expert_dispatches += 3 * usize::from(ordered_expert.is_some());
                observe("routed_down", &ws.up, 0, pairs * L)?;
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
                observe("weighted_reduce", &ws.pre, 0, width)?;
                kernels.swiglu(
                    stream,
                    &ws.shared_gate,
                    &ws.shared_up,
                    &ws.shared_gate,
                    width,
                    false,
                )?;
                observe("shared_act", &ws.shared_gate, 0, width)?;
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
                observe("output", output, idx, m * H)?;
            }
            stream.record_sync_event(&workspace.complete)?;
            Ok(expert_dispatches)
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
}
