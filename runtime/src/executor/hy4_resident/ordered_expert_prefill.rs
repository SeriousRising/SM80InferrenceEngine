use crate::cuda::{Context, Function};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::path::Path;

const ABI: &str = "hy4-ordered-expert-prefill/v1";
pub(super) const ENTRY: &str = "hy4_ordered_expert_n64_v1";
const MANIFEST: &str = "44665c44c8edf5fca324e757a5fa89dee31be8c5fe84eaab3838e93a5f28126b";
const CUBIN: &str = "8088834fdfe5233a461653810816edea274a58f1613c802fccf416f1c6e9bfa6";
const SOURCE: &str = "c849e4331af7649c8406d6f8c150f264552d4f3c00d734c90e1536320095ac34";
const ROWS: [usize; 3] = [36, 45, 64];
pub(super) const TILE: usize = 64;
pub(super) const THREADS: u32 = 128;

pub(super) fn eligible(rows: usize, verification: bool, independent_q1: bool) -> bool {
    !verification && !independent_q1 && ROWS.contains(&rows)
}

pub(crate) struct OrderedExpertPrefillSource {
    image: Vec<u8>,
}

impl OrderedExpertPrefillSource {
    pub(crate) fn open(dir: &Path) -> Result<Self, String> {
        let read_pinned = |name: &str, expected: &str| {
            let path = dir.join(name);
            let bytes = std::fs::read(&path)
                .map_err(|e| format!("Hy4 ordered expert prefill {}: {e}", path.display()))?;
            let actual: String = Sha256::digest(&bytes)
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect();
            if actual != expected {
                return Err(format!(
                    "Hy4 ordered expert prefill {name} must match {expected}"
                ));
            }
            Ok(bytes)
        };
        read_pinned("manifest.json", MANIFEST)?;
        Ok(Self {
            image: read_pinned("ordered.cubin", CUBIN)?,
        })
    }

    pub(crate) fn identity(&self) -> Value {
        json!({
            "abi": ABI, "architecture": "sm_80", "scope": "multirow_prefill", "entry": ENTRY,
            "manifest_sha256": MANIFEST, "cubin_sha256": CUBIN, "source_sha256": SOURCE,
            "qualified_rows": ROWS, "latent_width": 1536, "top_k": 16,
            "extra_tensor_workspace_bytes_per_rank": [0, 0],
        })
    }

    pub(super) fn load<'c>(&self, ctx: &'c Context) -> Result<Function<'c>, String> {
        let info = ctx.device_info();
        if (info.compute_capability_major, info.compute_capability_minor) != (8, 0) {
            return Err(format!(
                "Hy4 ordered expert prefill requires SM80 on device {}",
                info.ordinal
            ));
        }
        let err = |e| format!("Hy4 ordered expert prefill on device {}: {e}", info.ordinal);
        let function = ctx
            .load_module(&self.image)
            .map_err(err)?
            .get_function(ENTRY)
            .map_err(err)?;
        let (sm, threads, shared, local, regs) = function.launch_attributes().map_err(err)?;
        if threads < THREADS as i32 || (sm, shared, local, regs) != (80, 256, 0, 32) {
            return Err(format!(
                "Hy4 ordered expert prefill attributes differ on device {}",
                info.ordinal
            ));
        }
        Ok(function)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_physically_qualified_logical_prefill_widths_are_eligible() {
        for rows in 0..=160 {
            let wanted = matches!(rows, 36 | 45 | 64);
            assert_eq!(eligible(rows, false, false), wanted);
            assert!(!eligible(rows, true, false));
            assert!(!eligible(rows, false, true));
        }
    }
}
