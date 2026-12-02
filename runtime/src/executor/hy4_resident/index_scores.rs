use super::device::err;
use crate::cuda::{Context, Function, KernelArg, LaunchConfig, Stream};
use crate::hy4_cache::{GROUP, INDEX_BYTES, PAGE};
use serde::Serialize;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{path::Path, sync::LazyLock};

pub(super) const ENTRY: &str = "hy4_index_scores_v1";
pub(super) const W8: &str = "hy4_prefill_index_scores";
pub(super) const POOL: &str = "hy4_fidelity_index_pool";
pub(super) const SELECT: &str = "hy4_index_select";
const THREADS: u32 = 128;
const _: () = assert!(GROUP == 4 && PAGE == 64 && INDEX_BYTES == 256);

static RELEASE: LazyLock<Value> = LazyLock::new(|| {
    serde_json::from_str(include_str!("../../package/hy4_index_scores_v1.json"))
        .expect("built-in Hy4 index score release")
});

pub(super) fn matches_control(name: &str, digest: &[u8]) -> bool {
    let field = match name {
        W8 => "baseline_score_cubin_sha256",
        SELECT => "baseline_select_cubin_sha256",
        POOL => "baseline_pool_cubin_sha256",
        _ => return false,
    };
    hex(digest) == RELEASE[field].as_str().expect("built-in score digest")
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

pub(crate) struct IndexScoresSource(Vec<u8>);

impl IndexScoresSource {
    pub(crate) fn open(dir: &Path) -> Result<Self, String> {
        let read = |name, field| {
            let path = dir.join(name);
            let bytes = std::fs::read(&path)
                .map_err(|e| format!("Hy4 tiled index scores {}: {e}", path.display()))?;
            let expected = RELEASE[field].as_str().expect("built-in score digest");
            if hex(&Sha256::digest(&bytes)) != expected {
                return Err(format!(
                    "Hy4 tiled index scores {} must match SHA-256 {expected}",
                    path.display()
                ));
            }
            Ok(bytes)
        };
        read("manifest.json", "manifest_sha256")?;
        Ok(Self(read("candidate.cubin", "cubin_sha256")?))
    }

    pub(crate) fn identity(&self) -> Value {
        RELEASE.clone()
    }

    pub(super) fn load<'c>(&self, ctx: &'c Context) -> Result<IndexScores<'c>, String> {
        let info = ctx.device_info();
        if (info.compute_capability_major, info.compute_capability_minor) != (8, 0) {
            return Err("Hy4 tiled index scores requires SM80".into());
        }
        let function = ctx
            .load_module(&self.0)
            .map_err(err)?
            .get_function(ENTRY)
            .map_err(err)?;
        let (sm, threads, shared, local, regs) = function.launch_attributes().map_err(err)?;
        if threads < THREADS as i32 || (sm, shared, local, regs) != (80, 49152, 0, 63) {
            return Err(format!(
                "Hy4 tiled index scores attributes differ on device {}",
                info.ordinal
            ));
        }
        Ok(IndexScores(function))
    }
}

pub(super) struct IndexScores<'c>(Function<'c>);

impl<'c> IndexScores<'c> {
    pub(super) fn launch(
        &self,
        stream: &Stream<'c>,
        rows: usize,
        groups: usize,
        args: &[KernelArg<'c, '_>; 10],
    ) -> Result<(), String> {
        stream
            .launch(
                &self.0,
                LaunchConfig::new(
                    [rows.div_ceil(4) as u32, groups.div_ceil(32) as u32, 1],
                    [THREADS, 1, 1],
                    0,
                ),
                args,
            )
            .map_err(err)
    }
}

pub(super) fn eligible(rank: usize, past: usize, rows: usize, groups: usize, stride: i32) -> bool {
    past.is_multiple_of(PAGE)
        && groups == (past + rows) / GROUP
        && [112, 80].get(rank) == Some(&stride)
        && match rows {
            // R4 measures P64 at 3504, 61008 and 262144 groups. 3488 is the final
            // full P64 chunk in the frozen 14K request. The serving triplets qualify
            // this interpolated range and keep their unqualified tails on W8.
            64 => (3488..=262144).contains(&groups),
            48 => groups == 3500,
            32 => groups == 61000,
            28 => groups == 262135,
            _ => false,
        }
}

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq, Serialize)]
pub(crate) struct ScoreDispatches {
    pub w8: usize,
    pub candidate: usize,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dispatch_matches_the_declared_geometry() {
        for (rank, stride) in [(0, 112), (1, 80)] {
            for end in [13952, 14016, 40000, 80960, 244032, 1048576] {
                assert!(eligible(rank, end - 64, 64, end / 4, stride));
            }
            for (end, rows) in [(14000, 48), (244000, 32), (1048540, 28)] {
                assert!(eligible(rank, end - rows, rows, end / 4, stride));
            }
            for (end, rows) in [
                (13888, 64),
                (81000, 40),
                (14001, 48),
                (14016, 1),
                (14016, 512),
            ] {
                assert!(!eligible(rank, end - rows, rows, end / 4, stride));
            }
            assert!(!eligible(rank, 13952, 64, 3504, 96));
            assert!(!eligible(rank, 13952, 64, 3503, stride));
        }
        assert_eq!(
            RELEASE["p64_group_range"],
            serde_json::json!([3488, 262144])
        );
        assert_eq!(
            RELEASE["tail_rows_groups"],
            serde_json::json!([[48, 3500], [32, 61000], [28, 262135]])
        );
        assert_eq!(
            RELEASE["pooled_page_strides_by_rank"],
            serde_json::json!([112, 80])
        );
    }
}
