use super::{HIDDEN, RankDevice, STREAMS, TargetPlan, err};
use crate::cuda::{Context, DeviceBuffer, Function, LaunchConfig, Stream};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::path::Path;

const SCRATCH_WORDS: usize = 9;
pub(crate) const SCRATCH_BYTES: u64 = (SCRATCH_WORDS * size_of::<f32>()) as u64;

pub(crate) struct OrderedIhcSource {
    image: Vec<u8>,
    identity: Value,
}

impl OrderedIhcSource {
    pub(crate) fn open(directory: &Path) -> Result<Self, String> {
        let identity: Value =
            serde_json::from_str(include_str!("../../package/hy4_ordered_ihc_v1.json"))
                .expect("built-in Hy4 ordered iHC identity");
        let authenticate = |bytes: &[u8], field: &str, label: &str| -> Result<(), String> {
            let expected = identity[field].as_str().expect("built-in iHC digest");
            let actual: String = Sha256::digest(bytes)
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect();
            if actual != expected {
                return Err(format!("Hy4 ordered iHC {label} must match {expected}"));
            }
            Ok(())
        };
        let read = |name: &str| {
            let path = directory.join(name);
            std::fs::read(&path).map_err(|e| format!("Hy4 ordered iHC {}: {e}", path.display()))
        };
        authenticate(
            crate::executor::hy4::ORDERED_HC_PTX,
            "baseline_ptx_sha256",
            "incumbent PTX",
        )?;
        authenticate(&read("manifest.json")?, "manifest_sha256", "manifest")?;
        let image = read("candidate.cubin")?;
        authenticate(&image, "cubin_sha256", "image")?;
        Ok(Self { image, identity })
    }

    pub(crate) fn identity(&self) -> Value {
        self.identity.clone()
    }

    pub(super) fn load<'c>(&self, ctx: &'c Context) -> Result<OrderedIhc<'c>, String> {
        let info = ctx.device_info();
        if (info.compute_capability_major, info.compute_capability_minor) != (8, 0) {
            return Err("Hy4 ordered iHC requires SM80".into());
        }
        let module = ctx.load_module(&self.image).map_err(err)?;
        let function = |name, threads, registers, shared| {
            let f = module.get_function(name).map_err(err)?;
            let (sm, max_threads, static_shared, local, regs) =
                f.launch_attributes().map_err(err)?;
            if max_threads < threads
                || (sm, static_shared, local, regs) != (80, shared, 0, registers)
            {
                return Err(format!(
                    "Hy4 ordered iHC {name} has unexpected SM80 launch attributes"
                ));
            }
            Ok(f)
        };
        Ok(OrderedIhc {
            terms: function("hy4_ihc_terms", 128, 48, 49152)?,
            finish: function("hy4_ihc_finish", 256, 23, 16)?,
            norm: function("hy4_ihc_norm", 128, 29, 768)?,
            scratch: ctx.allocate(SCRATCH_WORDS).map_err(err)?,
        })
    }
}

pub(super) struct OrderedIhc<'c> {
    terms: Function<'c>,
    finish: Function<'c>,
    norm: Function<'c>,
    // Each rank submits both stages on its own stream, including during a pipeline pair.
    scratch: DeviceBuffer<'c, f32>,
}

impl<'c> OrderedIhc<'c> {
    pub(super) fn mix(
        &self,
        stream: &Stream<'c>,
        x: &DeviceBuffer<'c, u16>,
        weight: &DeviceBuffer<'c, f32>,
        base: &DeviceBuffer<'c, f32>,
        scale: &DeviceBuffer<'c, f32>,
        post: Option<&DeviceBuffer<'c, f32>>,
        out: &DeviceBuffer<'c, u16>,
    ) -> Result<(), String> {
        let groups = if post.is_some() { 2 } else { 1 };
        let gates = groups * STREAMS;
        let width = HIDDEN * STREAMS;
        if x.len() < width
            || weight.len() < gates * width
            || base.len() < gates
            || scale.len() < groups
            || out.len() < HIDDEN
            || post.is_some_and(|p| p.len() < STREAMS)
            || self.scratch.len() != SCRATCH_WORDS
        {
            return Err("Hy4 ordered iHC singleton buffers have invalid extents".into());
        }
        stream
            .launch(
                &self.terms,
                LaunchConfig::new([1, gates as u32 + 1, 1], [128, 1, 1], 0),
                &[
                    x.as_arg(),
                    weight.as_arg(),
                    self.scratch.as_arg(),
                    (gates as i32).into(),
                ],
            )
            .map_err(err)?;
        stream
            .launch(
                &self.finish,
                LaunchConfig::new([1, (HIDDEN / 256) as u32, 1], [256, 1, 1], 0),
                &[
                    x.as_arg(),
                    base.as_arg(),
                    scale.as_arg(),
                    self.scratch.as_arg(),
                    post.map_or_else(|| 0u64.into(), |p| p.as_arg()),
                    out.as_arg(),
                    (gates as i32).into(),
                ],
            )
            .map_err(err)
    }
}

impl<'c> RankDevice<'c> {
    pub(super) fn ordered_ihc(&self, plan: &TargetPlan<'_>) -> Option<&OrderedIhc<'c>> {
        if plan.is_verification() && plan.rows().len() == 1 {
            self.ordered_ihc.as_ref()
        } else {
            None
        }
    }

    /// Only the physically qualified in-place target calls enter here.
    pub(super) fn ordered_ihc_norm_in_place(
        &self,
        ihc: Option<&OrderedIhc<'c>>,
        name: &str,
        x: &DeviceBuffer<'c, u16>,
        rows: usize,
    ) -> Result<(), String> {
        let Some(ihc) = ihc else {
            return self.norm(name, x, x, rows, HIDDEN);
        };
        if rows != 1 || x.len() < HIDDEN {
            return Err("Hy4 ordered iHC norm has an invalid singleton extent".into());
        }
        let gain = self.bf16(name, &[HIDDEN])?;
        self.stream
            .launch(
                &ihc.norm,
                LaunchConfig::one_dimensional(1, 128),
                &[
                    x.as_arg(),
                    gain.as_arg(),
                    x.as_arg(),
                    (HIDDEN as i32).into(),
                ],
            )
            .map_err(err)
    }
}
