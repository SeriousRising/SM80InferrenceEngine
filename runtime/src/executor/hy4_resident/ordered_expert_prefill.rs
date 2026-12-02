use crate::cuda::{Context, Function};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::path::Path;

pub(super) const ENTRY: &str = "hy4_ordered_expert_n64_v1";
const MANIFEST: &str = "44665c44c8edf5fca324e757a5fa89dee31be8c5fe84eaab3838e93a5f28126b";
const CUBIN: &str = "8088834fdfe5233a461653810816edea274a58f1613c802fccf416f1c6e9bfa6";
const SOURCE: &str = "c849e4331af7649c8406d6f8c150f264552d4f3c00d734c90e1536320095ac34";
pub(super) const TILE: usize = 64;
pub(super) const THREADS: u32 = 128;

pub(super) const PACK32_ENTRY: &str = "hy4_singleton_expert_pack32_v1";
const PACK32_MANIFEST: &str = "fdefbd4cb62ef351b6fa2dc4b043731304d2020b76c6bbcd596a4ef12f0cc411";
const PACK32_CUBIN: &str = "a6e1ed12ceef87a797006d1c4d5b992ce346f9ab4743099a960a7617b3e36a14";
const PACK32_SOURCE: &str = "900abe404158b8995d69b742ddd479c0dd47609c";
pub(super) const PACK32_TILE: usize = 32;
pub(super) const PACK32_CONTROL: &str = "dbce8f8abfb6ead37538328f5390380493734b2578d18d59ee4b2cbc2276811c";

#[derive(Clone, Copy)]
pub(super) struct ExpertProjection<'a, 'c> {
    pub function: &'a Function<'c>,
    pub tile: usize,
}

fn read_pinned(dir: &Path, name: &str, expected: &str, label: &str) -> Result<Vec<u8>, String> {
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

fn load_pinned<'c>(
    ctx: &'c Context, image: &[u8], entry: &str, shared_bytes: i32, label: &str,
) -> Result<Function<'c>, String> {
    let info = ctx.device_info();
    if (info.compute_capability_major, info.compute_capability_minor) != (8, 0) {
        return Err(format!("{label} requires SM80 on device {}", info.ordinal));
    }
    let err = |e| format!("{label} on device {}: {e}", info.ordinal);
    let function = ctx.load_module(image).map_err(err)?.get_function(entry).map_err(err)?;
    let (sm, threads, shared, local, regs) = function.launch_attributes().map_err(err)?;
    if threads < THREADS as i32 || (sm, shared, local, regs) != (80, shared_bytes, 0, 32) {
        return Err(format!("{label} attributes differ on device {}", info.ordinal));
    }
    Ok(function)
}

pub(crate) struct Pack32ExpertSource(Vec<u8>);

impl Pack32ExpertSource {
    const LABEL: &str = "Hy4 ordered Pack32 singleton expert";

    pub(crate) fn open(dir: &Path) -> Result<Self, String> {
        read_pinned(dir, "manifest.json", PACK32_MANIFEST, Self::LABEL)?;
        Ok(Self(read_pinned(dir, "ordered.cubin", PACK32_CUBIN, Self::LABEL)?))
    }

    pub(crate) fn identity(&self) -> Value {
        json!({
            "abi": "hy4-ordered-expert-pack32/v1", "architecture": "sm_80",
            "scope": "singleton_target_verify", "entry": PACK32_ENTRY,
            "manifest_sha256": PACK32_MANIFEST, "cubin_sha256": PACK32_CUBIN,
            "w9_fidelity_cubin_sha256": PACK32_CONTROL,
            "source_commit": PACK32_SOURCE, "qualified_rows": [1],
            "latent_width": 1536, "top_k": 16, "extra_tensor_workspace_bytes_per_rank": [0, 0],
        })
    }

    pub(super) fn load<'c>(&self, ctx: &'c Context) -> Result<Function<'c>, String> {
        load_pinned(ctx, &self.0, PACK32_ENTRY, 0, Self::LABEL)
    }
}

pub(super) fn pack32_eligible(rows: usize, verification: bool, independent_q1: bool) -> bool {
    rows == 1 && verification && !independent_q1
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum OrderedExpertWidths {
    W20,
    W22,
}

impl OrderedExpertWidths {
    fn rows(self) -> &'static [usize] {
        match self {
            Self::W20 => &[36, 45, 64],
            Self::W22 => &[32, 36, 45, 48, 64],
        }
    }

    fn abi(self) -> &'static str {
        match self {
            Self::W20 => "hy4-ordered-expert-prefill/v1",
            Self::W22 => "hy4-ordered-expert-prefill/v2",
        }
    }

    fn eligible(self, rows: usize, verification: bool, independent_q1: bool) -> bool {
        !verification && !independent_q1 && self.rows().contains(&rows)
    }
}

pub(super) struct OrderedExpertPrefill<'c> {
    function: Function<'c>,
    widths: OrderedExpertWidths,
}

impl<'c> OrderedExpertPrefill<'c> {
    pub(super) fn for_ticket(
        &self,
        rows: usize,
        verification: bool,
        independent_q1: bool,
    ) -> Option<ExpertProjection<'_, 'c>> {
        self.widths
            .eligible(rows, verification, independent_q1)
            .then_some(ExpertProjection { function: &self.function, tile: TILE })
    }
}

pub(crate) struct OrderedExpertPrefillSource {
    image: Vec<u8>,
    widths: OrderedExpertWidths,
}

impl OrderedExpertPrefillSource {
    const LABEL: &str = "Hy4 ordered expert prefill";

    pub(crate) fn open(dir: &Path, widths: OrderedExpertWidths) -> Result<Self, String> {
        read_pinned(dir, "manifest.json", MANIFEST, Self::LABEL)?;
        Ok(Self {
            image: read_pinned(dir, "ordered.cubin", CUBIN, Self::LABEL)?,
            widths,
        })
    }

    pub(crate) fn identity(&self) -> Value {
        json!({
            "abi": self.widths.abi(), "architecture": "sm_80", "scope": "multirow_prefill", "entry": ENTRY,
            "manifest_sha256": MANIFEST, "cubin_sha256": CUBIN, "source_sha256": SOURCE,
            "qualified_rows": self.widths.rows(), "latent_width": 1536, "top_k": 16,
            "extra_tensor_workspace_bytes_per_rank": [0, 0],
        })
    }

    pub(super) fn load<'c>(&self, ctx: &'c Context) -> Result<OrderedExpertPrefill<'c>, String> {
        Ok(OrderedExpertPrefill {
            function: load_pinned(ctx, &self.image, ENTRY, 256, Self::LABEL)?,
            widths: self.widths,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack32_only_accepts_a_singleton_target_verification_ticket() {
        for rows in 0..=160 {
            assert_eq!(pack32_eligible(rows, true, false), rows == 1);
            assert!(!pack32_eligible(rows, false, false));
            assert!(!pack32_eligible(rows, true, true));
        }
    }

    #[test]
    fn only_physically_qualified_logical_prefill_widths_are_eligible() {
        for rows in 0..=160 {
            for widths in [OrderedExpertWidths::W20, OrderedExpertWidths::W22] {
                let wanted = matches!(rows, 36 | 45 | 64)
                    || (widths == OrderedExpertWidths::W22 && matches!(rows, 32 | 48));
                assert_eq!(widths.eligible(rows, false, false), wanted);
                assert!(!widths.eligible(rows, true, false));
                assert!(!widths.eligible(rows, false, true));
            }
        }
    }
}
