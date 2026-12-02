use super::{HIDDEN, VOCAB};
use crate::cuda::{Context, DeviceBuffer, Function, LaunchConfig, Stream};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::path::Path;

const ABI: &str = "hy4-fp32-head-singleton/v1";
pub(super) const ENTRY: &str = "hy4_ordered_fp32_head_singleton_v1";
const MANIFEST: &str = "5774eb4018a1478e952c5f46560cad10f1e548ed91d6d2f0788748746d1f4be9";
const CUBIN: &str = "aa74be9aa079701374a146515c029b20ed06601b379f5de4988ad8aff327e839";
const SOURCE: &str = "c2c86968dfb41157974edb9f6f6513d68d0ed0dc119372c0148bc341f96a1195";
const BASELINE_PTX: &str = "4e90f5196bc6e309a850ce153f1db191c1808d793a2bae9aac44a22f57729256";
const THREADS: u32 = 128;
const ROWS_PER_BLOCK: usize = 32;
const _: () = assert!(HIDDEN == 3072 && VOCAB == 120832);

fn sha256(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

pub(crate) struct OrderedHeadSingletonSource {
    image: Vec<u8>,
}

impl OrderedHeadSingletonSource {
    pub(crate) fn open(dir: &Path) -> Result<Self, String> {
        if sha256(crate::executor::hy4::ORDERED_HEAD_PTX) != BASELINE_PTX {
            return Err("Hy4 ordered singleton head requires the qualified baseline PTX".into());
        }
        let read = |file: &str, expected: &str| {
            let path = dir.join(file);
            let bytes = std::fs::read(&path)
                .map_err(|e| format!("Hy4 ordered singleton head {}: {e}", path.display()))?;
            let actual = sha256(&bytes);
            if actual != expected {
                return Err(format!(
                    "Hy4 ordered singleton head {} SHA-256 {actual}, expected {expected}",
                    path.display()
                ));
            }
            Ok(bytes)
        };
        read("manifest.json", MANIFEST)?;
        Ok(Self {
            image: read("head.cubin", CUBIN)?,
        })
    }

    pub(crate) fn identity(&self) -> Value {
        json!({
            "abi": ABI, "architecture": "sm_80", "scope": "target_singleton",
            "entry": ENTRY, "rank": 1, "logical_mnk": [1, VOCAB, HIDDEN],
            "manifest_sha256": MANIFEST, "cubin_sha256": CUBIN, "source_sha256": SOURCE,
            "baseline_ptx_sha256": BASELINE_PTX, "extra_tensor_workspace_bytes_per_rank": [0, 0],
        })
    }

    pub(crate) fn load<'c>(&self, ctx: &'c Context) -> Result<OrderedHeadSingleton<'c>, String> {
        let info = ctx.device_info();
        if (info.compute_capability_major, info.compute_capability_minor) != (8, 0) {
            return Err("Hy4 ordered singleton head requires SM80".into());
        }
        let err = |e| format!("Hy4 ordered singleton head on device {}: {e}", info.ordinal);
        let kernel = ctx
            .load_module(&self.image)
            .map_err(err)?
            .get_function(ENTRY)
            .map_err(err)?;
        let (sm, threads, shared, local, regs) = kernel.launch_attributes().map_err(err)?;
        if threads < THREADS as i32 || (sm, shared, local, regs) != (80, 0, 0, 30) {
            return Err(format!(
                "Hy4 ordered singleton head attributes differ on device {}",
                info.ordinal
            ));
        }
        Ok(OrderedHeadSingleton(kernel))
    }
}

pub(crate) struct OrderedHeadSingleton<'c>(Function<'c>);

impl<'c> OrderedHeadSingleton<'c> {
    pub(crate) fn launch(
        &self,
        stream: &Stream<'c>,
        x: &DeviceBuffer<'c, f32>,
        weight: &DeviceBuffer<'c, u16>,
        out: &DeviceBuffer<'c, f32>,
    ) -> Result<(), String> {
        if x.len() < HIDDEN
            || out.len() < VOCAB
            || weight.len() != VOCAB * HIDDEN
            || !weight.raw_address().is_multiple_of(16)
        {
            return Err("invalid Hy4 ordered singleton head buffers".into());
        }
        stream
            .launch(
                &self.0,
                LaunchConfig::one_dimensional(VOCAB.div_ceil(ROWS_PER_BLOCK) as u32, THREADS),
                &[
                    x.as_arg(),
                    weight.as_arg(),
                    out.as_arg(),
                    (VOCAB as u32).into(),
                ],
            )
            .map_err(super::err)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reference_ptx_matches_the_physically_qualified_control() {
        assert_eq!(sha256(crate::executor::hy4::ORDERED_HEAD_PTX), BASELINE_PTX,);
    }
}
