use super::{HIDDEN, SLOTS, VOCAB};
use crate::cuda::{Context, DeviceBuffer, Function, LaunchConfig, Stream};
use crate::executor::hy4_resident::{
    OrderedHeadSingletonSource, ordered_head_singleton::OrderedHeadSingleton,
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::path::Path;

pub(crate) const DRAFT_MANIFEST: &str =
    "5fee9a53ddb395a0cf070d6a9c3b6733c42ef0971883c976547653ea29812def";
pub(crate) const DRAFT_CUBIN: &str =
    "be85d3dda8664f2990dc6d6807f9f6d43669da7bf18d574f757d4c04cbdc6ad0";
const QUALIFICATION_SCHEMA: &str = "hy4-dfly-proposal-head-qualification/v1";

pub(crate) struct ProposalHeadSource {
    image: OrderedHeadSingletonSource,
    qualification_sha256: String,
}

impl ProposalHeadSource {
    pub(crate) fn open(dir: &Path, qualification_sha256: &str) -> Result<Self, String> {
        let file = dir.join("proposal-qualification.json");
        let bytes = std::fs::read(&file)
            .map_err(|e| format!("DFly proposal head qualification {}: {e}", file.display()))?;
        let digest: String = Sha256::digest(&bytes)
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect();
        if !digest.eq_ignore_ascii_case(qualification_sha256) {
            return Err("DFly proposal head qualification SHA-256 differs".into());
        }
        let proof: Value = serde_json::from_slice(&bytes).map_err(super::resident::err)?;
        let image = OrderedHeadSingletonSource::open(dir)?;
        verify_qualification(&proof, &image.identity())?;
        Ok(Self {
            image,
            qualification_sha256: digest,
        })
    }

    pub(crate) fn identity(&self) -> Value {
        let mut identity = self.image.identity();
        identity["scope"] = "dfly2_proposal".into();
        identity["phase"] = "next_proposal".into();
        identity["projections_per_block"] = SLOTS.into();
        identity["dfly_manifest_sha256"] = DRAFT_MANIFEST.into();
        identity["dfly_cubin_sha256"] = DRAFT_CUBIN.into();
        identity["qualification_sha256"] = self.qualification_sha256.clone().into();
        identity
    }

    pub(super) fn image(&self) -> &OrderedHeadSingletonSource {
        &self.image
    }
}

fn verify_qualification(proof: &Value, image: &Value) -> Result<(), String> {
    let distinct_cards = proof["card_uuids"].as_array().is_some_and(|cards| {
        matches!(cards.as_slice(), [a, b] if crate::cuda::distinct_gpu_uuids(a.as_str(), b.as_str()))
    });
    if proof["schema"] != QUALIFICATION_SCHEMA
        || proof["physical_component_passed"] != true
        || proof["candidate_cubin_sha256"] != image["cubin_sha256"]
        || proof["baseline_ptx_sha256"] != image["baseline_ptx_sha256"]
        || proof["dfly_manifest_sha256"] != DRAFT_MANIFEST
        || proof["dfly_cubin_sha256"] != DRAFT_CUBIN
        || proof["raw_words_per_card"] != SLOTS * VOCAB * 3
        || proof["sampler_modes"] != json!(["greedy", "seeded_shortlist", "seeded_wide"])
        || !distinct_cards
    {
        return Err("DFly proposal head requires its own dual-SM80 qualification".into());
    }
    Ok(())
}

pub(super) enum Projection<'c> {
    Original(Function<'c>),
    Candidate(OrderedHeadSingleton<'c>),
}

impl<'c> Projection<'c> {
    pub(super) fn load(
        ctx: &'c Context,
        candidate: Option<&OrderedHeadSingletonSource>,
    ) -> Result<Self, String> {
        if let Some(image) = candidate {
            return image.load(ctx).map(Self::Candidate);
        }
        ctx.load_module(crate::executor::hy4::ORDERED_HEAD_PTX)
            .and_then(|m| m.get_function("hy4_ordered_fp32_head"))
            .map(Self::Original)
            .map_err(super::resident::err)
    }

    pub(super) fn launch(
        &self,
        stream: &Stream<'c>,
        activation: &DeviceBuffer<'c, f32>,
        head: &DeviceBuffer<'c, u16>,
        logits: &DeviceBuffer<'c, f32>,
    ) -> Result<(), String> {
        match self {
            Self::Original(kernel) => stream
                .launch(
                    kernel,
                    LaunchConfig::new([VOCAB as u32, 1, 1], [4, 1, 1], 0),
                    &[
                        activation.as_arg(),
                        head.as_arg(),
                        logits.as_arg(),
                        (HIDDEN as i32).into(),
                    ],
                )
                .map_err(super::resident::err),
            Self::Candidate(kernel) => kernel.launch(stream, activation, head, logits),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn target_and_desktop_only_receipts_cannot_authorize_a_proposal_head() {
        let image = json!({"cubin_sha256": "candidate", "baseline_ptx_sha256": "original"});
        let left = "GPU-aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa";
        let right = "GPU-bbbbbbbb-BBBB-bbbb-bbbb-bbbbbbbbbbbb";
        let mut proof = json!({
            "schema": QUALIFICATION_SCHEMA, "physical_component_passed": true,
            "candidate_cubin_sha256": "candidate", "baseline_ptx_sha256": "original",
            "dfly_manifest_sha256": DRAFT_MANIFEST, "dfly_cubin_sha256": DRAFT_CUBIN,
            "raw_words_per_card": SLOTS * VOCAB * 3,
            "sampler_modes": ["greedy", "seeded_shortlist", "seeded_wide"],
            "card_uuids": [left, right],
        });
        assert!(verify_qualification(&proof, &image).is_ok());
        for invalid in [
            left.to_ascii_uppercase(),
            left.replace('-', "x"),
            format!("GPU-{}", "g".repeat(36)),
        ] {
            let mut invalid_proof = proof.clone();
            invalid_proof["card_uuids"] = json!([left, invalid]);
            assert!(verify_qualification(&invalid_proof, &image).is_err());
        }
        assert!(verify_qualification(&image, &image).is_err());
        proof["physical_component_passed"] = false.into();
        assert!(verify_qualification(&proof, &image).is_err());
    }
}
