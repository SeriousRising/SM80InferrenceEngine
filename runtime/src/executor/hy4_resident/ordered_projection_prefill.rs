use crate::cuda::{Context, DeviceBuffer, Function, LaunchConfig, Stream};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::path::Path;

const ABI: &str = "hy4-ordered-projection-prefill/v1";
const Q1_ABI: &str = "hy4-ordered-projection-q1/v1";
const Q1_ENTRY: (&str, u32, i32, i32) = ("hy4_ordered_bf16_m1_v1", 128, 31, 0);

// Each row is [N, K, FP8 weight flag]. The W20 component gate qualified these
// shapes on both cards, including dequantization when the weight is FP8.
const Q1_SHAPES: &[[usize; 3]] = &include!("../../package/hy4_ordered_q1_shapes.json");
const Q1_SELECTION: &[u8] = include_bytes!("../../package/hy4_ordered_q1_shapes.json");
const MANIFEST_SHA256: &str = "b8362e1362b62d17bc3387b1e5c751e02493b65e776bcc008bb6fa27305599b4";
const CUBIN_SHA256: &str = "8cd86a0f21d96290b4fe8ee91b74c2ac788d61f6c1fc6f99063f5aee7d84f1bf";
const SOURCE_SHA256: &str = "88a663bbd8f171e4b1f25d35061ecabcd3fdbc89c10f62159bec9100df710835";

const ENTRIES: [(&str, u32, i32, i32); 4] = [
    ("hy4_ordered_bf16_m2_v1", 128, 64, 18432),
    ("hy4_ordered_bf16_m3_v1", 128, 64, 19456),
    ("hy4_ordered_bf16_m4_v1", 128, 72, 20480),
    ("hy4_ordered_bf16_small_v1", 32, 36, 0),
];

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
struct Shape {
    m: usize,
    n: usize,
    k: usize,
    fp8: bool,
}

impl Shape {
    fn valid(self) -> bool {
        let backbone = match (self.n, self.k, self.fp8) {
            (1024 | 576 | 128 | 16 | 13824, 3072, false)
            | (2048, 1024, false)
            | (8192, 1024 | 3072, false)
            | (3072, 8192, false)
            | (3072, 13824, false)
            | (8192 | 16384, 1024 | 3072, true)
            | (3072, 8192 | 16384, true) => true,
            _ => false,
        };
        backbone
            && (2..=65535).contains(&self.m)
            && self.m <= u32::MAX as usize / self.n.max(self.k)
    }

    fn entry(self) -> (usize, [u32; 3]) {
        if self.n <= 128 {
            (3, [self.n as u32, self.m.div_ceil(4) as u32, 1])
        } else {
            let tile = self.m.min(4);
            (
                tile - 2,
                [self.n.div_ceil(32) as u32, self.m.div_ceil(tile) as u32, 1],
            )
        }
    }
}

pub(crate) struct ProjectionPrefillSource {
    image: Vec<u8>,
    shapes: BTreeSet<Shape>,
    allowlist_sha256: String,
}

fn read(path: &Path) -> Result<Vec<u8>, String> {
    std::fs::read(path).map_err(|e| format!("W18 ordered projection {}: {e}", path.display()))
}

fn sha256(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

impl ProjectionPrefillSource {
    pub(crate) fn open(
        bundle: &Path,
        allowlist: &Path,
        prefill_chunk: usize,
    ) -> Result<Self, String> {
        let image = authenticated_image(bundle)?;
        let bytes = read(allowlist)?;
        let mut list: Value = serde_json::from_slice(&bytes).map_err(|e| {
            format!(
                "W18 ordered projection allowlist {}: {e}",
                allowlist.display()
            )
        })?;
        if list.as_object().is_none_or(|fields| fields.len() != 3)
            || list["schema"] != ABI
            || list["manifest_sha256"] != MANIFEST_SHA256
        {
            return Err(
                "W18 ordered projection allowlist schema or manifest does not match".into(),
            );
        }
        let entries: Vec<(usize, usize, usize, bool)> =
            serde_json::from_value(list["shapes"].take())
                .map_err(|e| format!("W18 ordered projection allowlist shapes: {e}"))?;
        let mut shapes = BTreeSet::new();
        for (m, n, k, fp8) in entries {
            let shape = Shape { m, n, k, fp8 };
            if !shape.valid() || !shapes.insert(shape) {
                return Err(format!(
                    "W18 ordered projection invalid or duplicate shape {shape:?}"
                ));
            }
        }
        if !shapes.iter().any(|shape| shape.m <= prefill_chunk) {
            return Err(
                "W18 ordered projection allowlist has no shape for the configured prefill chunk"
                    .into(),
            );
        }
        Ok(Self {
            image,
            shapes,
            allowlist_sha256: sha256(&bytes),
        })
    }

    pub(crate) fn identity(&self) -> Value {
        let shapes: Vec<_> = self
            .shapes
            .iter()
            .map(|s| json!({"m": s.m, "n": s.n, "k": s.k, "fp8": s.fp8}))
            .collect();
        json!({
            "abi": ABI, "architecture": "sm_80", "scope": "multirow_prefill",
            "manifest_sha256": MANIFEST_SHA256, "cubin_sha256": CUBIN_SHA256,
            "source_sha256": SOURCE_SHA256, "allowlist_sha256": self.allowlist_sha256,
            "shapes": shapes, "extra_tensor_workspace_bytes_per_rank": [0, 0],
        })
    }

    // The same authenticated bytes survive the CPU preflight and travel to both rank contexts.
    pub(super) fn load<'c>(&self, ctx: &'c Context) -> Result<ProjectionPrefill<'c>, String> {
        let load = || -> crate::cuda::Result<_> {
            let module = sm80_module(ctx, &self.image)?;
            let mut kernels = Vec::with_capacity(ENTRIES.len());
            for entry in ENTRIES {
                kernels.push(checked_function(&module, entry)?);
            }
            Ok(kernels)
        };
        Ok(ProjectionPrefill {
            kernels: load().map_err(|e| {
                format!(
                    "W18 ordered projection on device {}: {e}",
                    ctx.device_info().ordinal
                )
            })?,
            shapes: self.shapes.clone(),
        })
    }
}

pub(super) struct ProjectionPrefill<'c> {
    kernels: Vec<Function<'c>>,
    shapes: BTreeSet<Shape>,
}

impl<'c> ProjectionPrefill<'c> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_launch(
        &self,
        stream: &Stream<'c>,
        x: &DeviceBuffer<'c, u16>,
        weight: &DeviceBuffer<'c, u16>,
        out: &DeviceBuffer<'c, u16>,
        m: usize,
        n: usize,
        k: usize,
        fp8: bool,
    ) -> Result<bool, String> {
        let shape = Shape { m, n, k, fp8 };
        if !self.shapes.contains(&shape)
            || !x.raw_address().is_multiple_of(16)
            || !weight.raw_address().is_multiple_of(16)
            || !out.raw_address().is_multiple_of(2)
        {
            return Ok(false);
        }
        let (entry, grid) = shape.entry();
        stream
            .launch(
                &self.kernels[entry],
                LaunchConfig::new(grid, [ENTRIES[entry].1, 1, 1], 0),
                &[
                    x.as_arg(),
                    weight.as_arg(),
                    out.as_arg(),
                    (m as u32).into(),
                    (n as u32).into(),
                    (k as u32).into(),
                    (if k <= 1024 { 512u32 } else { 1024u32 }).into(),
                    1u32.into(),
                ],
            )
            .map_err(|e| e.to_string())?;
        Ok(true)
    }
}

fn authenticated_image(bundle: &Path) -> Result<Vec<u8>, String> {
    if sha256(&read(&bundle.join("manifest.json"))?) != MANIFEST_SHA256 {
        return Err(format!(
            "W18 ordered projection manifest must match {MANIFEST_SHA256}"
        ));
    }
    let image = read(&bundle.join("projection.cubin"))?;
    if sha256(&image) != CUBIN_SHA256 {
        return Err(format!(
            "W18 ordered projection image must match {CUBIN_SHA256}"
        ));
    }
    Ok(image)
}

fn sm80_module<'c>(ctx: &'c Context, image: &[u8]) -> crate::cuda::Result<crate::cuda::Module<'c>> {
    let info = ctx.device_info();
    if (info.compute_capability_major, info.compute_capability_minor) != (8, 0) {
        return Err(crate::cuda::CudaError::InvalidLaunch(
            "W18 ordered projection requires SM80",
        ));
    }
    ctx.load_module(image)
}

fn checked_function<'c>(
    module: &crate::cuda::Module<'c>,
    (name, threads, registers, shared): (&str, u32, i32, i32),
) -> crate::cuda::Result<Function<'c>> {
    let function = module.get_function(name)?;
    let (sm, max_threads, static_shared, local, regs) = function.launch_attributes()?;
    if max_threads < threads as i32
        || (sm, static_shared, local, regs) != (80, shared, 0, registers)
    {
        return Err(crate::cuda::CudaError::InvalidLaunch(
            "W18 ordered projection attributes differ from the sealed SM80 image",
        ));
    }
    Ok(function)
}

pub(crate) struct ProjectionQ1Source {
    image: Vec<u8>,
}

impl ProjectionQ1Source {
    pub(crate) fn open(bundle: &Path) -> Result<Self, String> {
        Ok(Self {
            image: authenticated_image(bundle)?,
        })
    }

    pub(crate) fn identity(&self) -> Value {
        let shapes: Vec<_> = Q1_SHAPES
            .iter()
            .map(|&[n, k, fp8]| json!({"m": 1, "n": n, "k": k, "fp8": fp8 == 1}))
            .collect();
        json!({
            "abi": Q1_ABI, "architecture": "sm_80", "scope": "singleton_target_verify",
            "manifest_sha256": MANIFEST_SHA256, "cubin_sha256": CUBIN_SHA256,
            "source_sha256": SOURCE_SHA256, "symbol": Q1_ENTRY.0, "selection_sha256": sha256(Q1_SELECTION),
            "shapes": shapes, "extra_tensor_workspace_bytes_per_rank": [0, 0],
        })
    }

    pub(super) fn load<'c>(&self, ctx: &'c Context) -> Result<ProjectionQ1<'c>, String> {
        let load = || checked_function(&sm80_module(ctx, &self.image)?, Q1_ENTRY);
        load().map(ProjectionQ1).map_err(|e| {
            format!(
                "W18 ordered projection Q1 on device {}: {e}",
                ctx.device_info().ordinal
            )
        })
    }
}

pub(super) struct ProjectionQ1<'c>(Function<'c>);

impl<'c> ProjectionQ1<'c> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_launch(
        &self,
        stream: &Stream<'c>,
        x: &DeviceBuffer<'c, u16>,
        weight: &DeviceBuffer<'c, u16>,
        out: &DeviceBuffer<'c, u16>,
        n: usize,
        k: usize,
        fp8: bool,
    ) -> Result<bool, String> {
        if !Q1_SHAPES.contains(&[n, k, usize::from(fp8)])
            || !x.raw_address().is_multiple_of(16)
            || !weight.raw_address().is_multiple_of(16)
            || !out.raw_address().is_multiple_of(2)
        {
            return Ok(false);
        }
        stream
            .launch(
                &self.0,
                LaunchConfig::new([n.div_ceil(8) as u32, 1, 1], [Q1_ENTRY.1, 1, 1], 0),
                &[
                    x.as_arg(),
                    weight.as_arg(),
                    out.as_arg(),
                    (n as u32).into(),
                    (k as u32).into(),
                    1u32.into(),
                ],
            )
            .map_err(|e| e.to_string())?;
        Ok(true)
    }
}
