//! Launch ABIs for the native Hy4 pack entries consumed by the resident target.
use super::super::manifest::{KernelManifest, KernelSpec, verify_cubins};
use super::MathMode;
use super::device::err;
use super::index_scores;
use crate::cuda::{Context, Function, KernelArg, LaunchConfig, Stream};
use std::{collections::HashMap, path::Path};

const FP8: &[(&str, &str)] = &[(
    "hy4_fp8_dequant_bf16",
    "q:*u8 scale_inv:*fp32 out:*bf16 n:i32 k:i32",
)];

const ENGRAM: &[(&str, &str)] = &[
    (
        "hy4_engram_lookup",
        "codes:*u8 row_scales:*fp32 head_weights:*bf16 out:*bf16",
    ),
    (
        "hy4_engram_project",
        "embeddings:*bf16 weight:*bf16 bias:*bf16 out:*bf16 row_stride:i32",
    ),
    (
        "hy4_engram_gates",
        "keys:*bf16 streams:*bf16 key_weights:*bf16 query_weights:*bf16 gates:*bf16",
    ),
    (
        "hy4_engram_apply",
        "value:*bf16 pre_gamma:*bf16 branch_scales:*bf16 gates:*bf16 mask:*u8 streams:*bf16 out:*bf16",
    ),
];
const IHC: &[(&str, &str)] = &[
    (
        "hy4_ihc_pre",
        "streams:*bf16 fn:*fp32 base:*fp32 scale:*fp32 post:*fp32 collapsed:*bf16",
    ),
    (
        "hy4_ihc_head",
        "streams:*bf16 fn:*fp32 base:*fp32 scale:*fp32 collapsed:*bf16",
    ),
    (
        "hy4_ihc_rmsnorm",
        "x:*bf16 weight:*bf16 out:*bf16 width:i32",
    ),
    (
        "hy4_ihc_post",
        "post:*fp32 block_out:*bf16 residual:*bf16 out:*bf16",
    ),
];

const MLA: &[(&str, &str)] = &[
    (
        "hy4_text_frequencies",
        "inv_freq:*fp32 cosine:*fp32 sine:*fp32 absolute:i32 step:i32",
    ),
    (
        "hy4_apply_rope",
        "input:*bf16 cosine:*fp32 sine:*fp32 output:*bf16 dim:i32",
    ),
    (
        "hy4_mla_prepare_kv",
        "raw:*bf16 norm:*bf16 cosine:*fp32 sine:*fp32 chunk:*bf16 eps:fp32",
    ),
    (
        "hy4_mla_gather",
        "old:*bf16 pages:*i32 chunk:*bf16 groups:*i32 gathered:*bf16 past:i32 query_row:i32 window:i32 page_stride_rows:i32",
    ),
    (
        "hy4_mla_expand_kv",
        "cache:*bf16 chunk:*bf16 kv_b:*bf16 expanded_kv:*bf16 past:i32 capacity:i32 first:i32",
    ),
    (
        "hy4_mla_eager_attention",
        "query:*bf16 cache:*bf16 chunk:*bf16 expanded_kv:*bf16 groups:*i32 sinks:*fp32 gate:*bf16 output:*bf16 past:i32 capacity:i32 first:i32 window:i32 budget:i32",
    ),
    (
        "hy4_index_norm_keys",
        "projected:*bf16 norm:*bf16 keys:*bf16 eps:fp32",
    ),
    (
        "hy4_index_pool",
        "keys:*bf16 w_value:*fp32 w_gate:*fp32 ape:*fp32 norm:*fp32 group_cos:*fp32 group_sin:*fp32 pooled:*bf16 eps:fp32",
    ),
    (
        "hy4_index_scores_paged",
        "query:*bf16 head_weights:*bf16 pooled:*bf16 pages:*i32 newly_pooled:*bf16 scores:*fp32 past:i32 n_groups:i32 page_stride_groups:i32 query_offset:i32",
    ),
    (
        "hy4_index_select",
        "scores:*fp32 selected:*i32 past:i32 n_groups:i32 budget:i32",
    ),
];

fn check(spec: &KernelSpec, name: &str, args: &str) -> Result<(), String> {
    let expected = args
        .split_ascii_whitespace()
        .map(|field| field.split_once(':').unwrap());
    let actual = spec
        .arguments
        .iter()
        .map(|a| (a.name.as_str(), a.argument_type.as_str()));
    if spec.entry_symbol != name
        || spec.num_warps != 4
        || spec.shared_memory_bytes != 0
        || !spec.variants.is_empty()
        || !actual.eq(expected)
    {
        return Err(format!("incompatible resident Hy4 kernel ABI for {name}"));
    }
    Ok(())
}

fn required_entries<'a>(
    manifest: &'a KernelManifest, dir: &Path, entries: &[(&str, &str)],
) -> Result<Vec<&'a KernelSpec>, String> {
    entries.iter().map(|&(name, abi)| {
        let spec = manifest.kernels.iter().find(|k| k.name == name)
            .ok_or_else(|| format!("missing resident kernel {name} in {}", dir.display()))?;
        check(spec, name, abi)?;
        Ok(spec)
    }).collect()
}

/// Authenticate the W8 scorer/control and the KV-reuse release without opening a CUDA context.
pub fn validate_reuse_prefill_packs(root: &Path) -> Result<(), String> {
    for (pack, digest, entries) in [
        (super::prefill::ORDERED_PACK, super::ORDERED_PREFILL_MANIFEST_SHA256, super::prefill::ABI),
        (super::reuse_prefill::PACK, super::REUSE_PREFILL_MANIFEST_SHA256, super::reuse_prefill::ABI),
    ] {
        let dir = root.join(pack);
        let manifest = super::prefill::pinned_manifest(&dir, digest)?;
        verify_cubins(&dir, required_entries(&manifest, &dir, entries)?).map_err(err)?;
    }
    Ok(())
}

pub(crate) fn validate_index_score_controls(root: &Path) -> Result<(), String> {
    for (pack, manifest_pin, entries, name) in [
        (super::prefill::ORDERED_PACK, super::ORDERED_PREFILL_MANIFEST_SHA256,
            super::prefill::ABI, index_scores::W8),
        ("mla", "50d33d0f8ec2473e409812723c2b56de83c7be2ed5508f424200ba170dd97648",
            MLA, index_scores::SELECT),
        ("mla_fidelity", "a03c65ac3a07b09ed49fedde339af8afc7eecc34906a7cc16907483cc730199a",
            super::attention::FIDELITY_ABI, index_scores::POOL),
    ] {
        let dir = root.join(pack);
        let manifest = super::prefill::pinned_manifest(&dir, manifest_pin)?;
        let specs = required_entries(&manifest, &dir, entries)?;
        let control = specs.into_iter().find(|spec| spec.name == name).expect("control ABI");
        if !index_scores::matches_control(name, &control.sha256) {
            return Err(format!("Hy4 tiled index scores control differs for {name}"));
        }
        verify_cubins(&dir, [control]).map_err(err)?;
    }
    Ok(())
}

pub(super) struct Kernels<'c> {
    functions: HashMap<&'static str, (Function<'c>, usize)>,
    pub(super) mode: MathMode,
    pub(super) score_controls_pinned: bool,
}

impl<'c> Kernels<'c> {
    #[cfg(test)]
    pub(super) fn mock_dequant(ctx: &'c Context, mode: MathMode) -> Self {
        let name = "hy4_fp8_dequant_bf16";
        let module = ctx.load_module(b"mock dequant image").unwrap();
        let function = module.get_function(name).unwrap();
        Self {
            functions: HashMap::from([(name, (function, 5))]),
            mode,
            score_controls_pinned: false,
        }
    }

    pub(super) fn load(ctx: &'c Context, root: &Path, mode: MathMode) -> Result<Self, String> {
        let mut functions = HashMap::new();
        let mut score_controls = 0;
        let engram = if mode.ordered() {
            "engram_fidelity"
        } else {
            "engram_ihc"
        };
        let packs = [
            ("fp8", FP8),
            ("engram_ihc", IHC),
            (engram, ENGRAM),
            ("mla", MLA),
        ];
        let prefill = match mode {
            MathMode::Tiled => Some(("prefill", super::prefill::ABI)),
            MathMode::OrderedPrefill | MathMode::OrderedPrefillStrictQ1 | MathMode::ReuseKvPrefill | MathMode::ReuseKvPrefillStrictQ1 => Some((super::prefill::ORDERED_PACK, super::prefill::ABI)),
            _ => None,
        };
        let ordered = mode
            .ordered()
            .then_some(("mla_fidelity", super::attention::FIDELITY_ABI));
        let direct = mode.strict_q1().then_some((super::direct_q1::PACK, super::direct_q1::ABI));
        let reuse = mode.reuse_kv_prefill().then_some((super::reuse_prefill::PACK, super::reuse_prefill::ABI));
        for (pack, entries) in packs.into_iter().chain(ordered).chain(prefill).chain(direct).chain(reuse) {
            let dir = root.join(pack);
            let manifest = match pack {
                super::prefill::ORDERED_PACK => super::prefill::pinned_manifest(&dir, super::ORDERED_PREFILL_MANIFEST_SHA256)?,
                super::direct_q1::PACK => super::prefill::pinned_manifest(&dir, super::DIRECT_Q1_MANIFEST_SHA256)?,
                super::reuse_prefill::PACK => super::prefill::pinned_manifest(&dir, super::REUSE_PREFILL_MANIFEST_SHA256)?,
                _ => KernelManifest::read_native(&dir, pack).map_err(err)?,
            };
            let required = required_entries(&manifest, &dir, entries)?;
            let images = verify_cubins(&dir, required.iter().copied()).map_err(err)?;
            let mut modules = HashMap::new();
            for (&(name, _), spec) in entries.iter().zip(required) {
                let module = match modules.entry(spec.cubin.as_str()) {
                    std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
                    std::collections::hash_map::Entry::Vacant(e) => {
                        e.insert(ctx.load_module(&images[&spec.cubin].0).map_err(err)?)
                    }
                };
                score_controls += usize::from(index_scores::matches_control(name, &spec.sha256));
                functions.insert(
                    name,
                    (
                        module.get_function(name).map_err(err)?,
                        spec.arguments.len(),
                    ),
                );
            }
        }
        Ok(Self { functions, mode, score_controls_pinned: score_controls == 3 })
    }

    pub(super) fn launch(
        &self,
        stream: &Stream<'c>,
        name: &str,
        grid: [u32; 3],
        args: &[KernelArg<'c, '_>],
    ) -> Result<(), String> {
        let (function, count) = self
            .functions
            .get(name)
            .ok_or_else(|| format!("missing resident kernel {name}"))?;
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda::ffi::mock;
    use crate::executor::cuda_pack_test::{TempDir, edit_manifest, entry, write_pack};
    use serde_json::json;

    fn write(dir: &Path, kernels: &[(&str, &str)]) {
        write_pack(
            dir,
            "test.cubin",
            kernels.iter().map(|&(name, abi)| {
                let args: Vec<_> = abi
                    .split_ascii_whitespace()
                    .map(|f| f.split_once(':').unwrap())
                    .collect();
                entry(name, &args, "(M,B,N)", 4, json!({}))
            }),
        );
    }

    #[test]
    fn tiled_prefill_loads_only_when_requested_and_requires_verified_abi_and_cubin() {
        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();
        let temp = TempDir::new("hy4-resident-packs");
        write(&temp.0.join("fp8"), FP8);
        write(&temp.0.join("engram_ihc"), &[ENGRAM, IHC].concat());
        write(&temp.0.join("mla"), MLA);
        let baseline = Kernels::load(&ctx, &temp.0, MathMode::Native).unwrap();
        assert_eq!(baseline.mode, MathMode::Native);
        assert!(
            super::super::prefill::ABI
                .iter()
                .all(|(name, _)| !baseline.functions.contains_key(name))
        );
        assert!(Kernels::load(&ctx, &temp.0, MathMode::Tiled).is_err());
        let dir = temp.0.join("prefill");
        write(&dir, super::super::prefill::ABI);
        let enabled = Kernels::load(&ctx, &temp.0, MathMode::Tiled).unwrap();
        assert_eq!(enabled.mode, MathMode::Tiled);
        assert!(
            super::super::prefill::ABI
                .iter()
                .all(|(name, _)| enabled.functions.contains_key(name))
        );
        assert!(Kernels::load(&ctx, &temp.0, MathMode::Fidelity).is_err());
        write(&temp.0.join("engram_fidelity"), ENGRAM);
        write(
            &temp.0.join("mla_fidelity"),
            super::super::attention::FIDELITY_ABI,
        );
        let fidelity = Kernels::load(&ctx, &temp.0, MathMode::Fidelity).unwrap();
        assert_eq!(fidelity.mode, MathMode::Fidelity);
        let direct_entries = super::super::direct_q1::ABI;
        assert!(direct_entries.iter().all(|(name, _)| !fidelity.functions.contains_key(name)));
        assert!(Kernels::load(&ctx, &temp.0, MathMode::StrictQ1).is_err());
        write(&temp.0.join(super::super::direct_q1::PACK), direct_entries);
        let direct_error = Kernels::load(&ctx, &temp.0, MathMode::StrictQ1).err().unwrap();
        assert!(direct_error.contains(super::super::DIRECT_Q1_MANIFEST_SHA256));
        assert!(Kernels::load(&ctx, &temp.0, MathMode::Fidelity).is_ok());
        assert!(
            super::super::prefill::ABI
                .iter()
                .all(|(name, _)| !fidelity.functions.contains_key(name))
        );
        assert!(Kernels::load(&ctx, &temp.0, MathMode::OrderedPrefill).is_err());
        let ordered_dir = temp.0.join(super::super::prefill::ORDERED_PACK);
        write(&ordered_dir, super::super::prefill::ABI);
        let error = Kernels::load(&ctx, &temp.0, MathMode::OrderedPrefill)
            .err()
            .unwrap();
        assert!(error.contains(super::super::prefill::ORDERED_PREFILL_MANIFEST_SHA256));
        assert!(Kernels::load(&ctx, &temp.0, MathMode::Fidelity).is_ok());
        std::fs::write(dir.join("test.cubin"), b"changed").unwrap();
        assert!(Kernels::load(&ctx, &temp.0, MathMode::Tiled).is_err());
        write(&dir, super::super::prefill::ABI);
        edit_manifest(&dir, |m| {
            m["kernels"][0]["arguments"][0]["type"] = json!("*fp32");
        });
        assert!(Kernels::load(&ctx, &temp.0, MathMode::Tiled).is_err());
        assert!(Kernels::load(&ctx, &temp.0, MathMode::Native).is_ok());
    }
}
