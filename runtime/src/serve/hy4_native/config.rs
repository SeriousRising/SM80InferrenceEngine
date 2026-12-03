use super::super::{ReplyFormat, ServeConfig};
use crate::executor::hy4::{DEFAULT_SPLIT, ResidentSplit, RopePhaseSource};
use crate::executor::hy4_resident::{RankSource, ResidentConfig};
use crate::executor::sample::Sampling;
use crate::serve::openai::{HY4_MODEL_CARD, hy4_top_k};
use std::net::SocketAddr;
use std::num::NonZeroU32;
use std::path::PathBuf;

pub(super) const USAGE: &str = r#"sm80-serve hy4 [--profile A|1M|B] [OPTIONS]

The default prints a checked allocation plan without opening CUDA or a socket.
--profile A|1M|B              A: 262144 context, 5 slots, batch 3 (default)
                              1M: 1048576 context, 1 slot, batch 1
                              B: 16384 context, 16 slots, batch 16
--max-context N --slots N --max-batch N   select or check a profile by its geometry
--pp-split 21|22|23            first layer on rank 1 (default 22)
--pp-pipeline                 overlap rank 0 of request B with rank 1 of A during decode/verify
                              (default for A and B); --no-pp-pipeline dispatches each slot serially
--pp-overlap-prefill          overlap prefill chunks from adjacent requests on distinct slots (default off)
--hy4-pp-prefill-lossless FILE  use the qualified SM80 residual cubin for prefill handoffs (default off)
--prefill-chunk N             maximum input rows per prefill step (default 64)
--prefill-dequant-cache-mib N retain up to N MiB per rank of expanded FP8 attention weights
                              for multirow prefill (default 0, requires both rank manifests)
--hy4-tiled-prefill           use the experimental SM80 prefill pack (default off)
--hy4-fast-decode             use opt-in fast SM80 native decode/verify kernels (fused FP8, absorbed MLA, multi-CTA iHC; default off)
--hy4-strict-q1               use experimental direct-Q1 scoring and attention on the ordered backbone (default off)
--hy4-q1-expand-kv DIR        use the sealed SM80 expansion for selected strict Q1 visible counts (default off)
--hy4-ordered-prefill         use the W8-pinned multirow scorer and attention with ordered target arithmetic (default off)
--hy4-index-scores-v1 DIR     use the sealed tiled scorer for eligible ordered prefill chunks (default off)
--hy4-ordered-projection-prefill DIR  use the W18 SM80 BF16 image for allowlisted multirow prefill
--hy4-ordered-projection-allowlist FILE  exact (M,N,K,FP8) shapes from W18 qualification
--hy4-ordered-ihc-v1 DIR                 use the sealed SM80 iHC image for singleton ordered target decode (default off)
--hy4-ordered-projection-q1-v1 DIR       use the sealed W18 M1 image for qualified ordered decode and serial Q1
--hy4-ordered-head-singleton-v1 DIR      use the sealed SM80 FP32 singleton image for the ordered target head
--hy4-dfly-proposal-head-v1 DIR          use the qualified SM80 FP32 image for ordered k5 proposals (default off)
--hy4-dfly-correction-graph             capture the fixed SM80 correction stage for ordered k5 (default off)
--hy4-dfly-proposal-head-qualification-sha256 HEX
--hy4-dfly-kv-v1 DIR                    use the qualified BF16 rank-1 DFly2 KV projection (default off)
--hy4-ordered-expert-prefill DIR  use the W20 SM80 image for qualified ordered multirow routed projections
--hy4-ordered-expert-prefill-w22 DIR  use the W20 image with the additional W22-qualified widths (32 and 48)
--hy4-ordered-expert-pack32-v1 DIR     use the qualified SM80 Pack32 image for ordered singleton target decode (default off)
--hy4-reuse-consume-packed DIR       trial the SM80 packed consumer on witnessed W12 prefill shapes (default off)
--hy4-reuse-consume-packed-qualification-sha256 SHA256  authenticate DIR/qualification.json for additional 14K shapes
--hy4-reuse-project-cyclic32 DIR      trial the SM80 cyclic32 projection on the bounded 14K indexed prefill geometry (default off)
--hy4-reuse-kv-prefill        use experimental KV reuse for multirow ordered prefill (default off)
                              requires both pinned prefill packs under --packs, including for dry runs
--hy4-fidelity                use ordered target arithmetic (default off, incompatible with tiled prefill)
--hy4-rope-cache FILE --hy4-rope-cache-sha256 HEX
                              use pinned full-domain text RoPE phases with ordered target arithmetic
--prefix-cache N              retain up to N prompt cuts (default 0)
--rank0-package FILE --rank0-manifest-sha256 HEX
--rank1-package FILE --rank1-manifest-sha256 HEX
                              both pinned target manifests; optional for geometry-only plans
--checkpoint-dir DIR          immutable checkpoint referenced by the rank packages
--packs DIR                   root of the resident SM80 kernel packs
--dfly2-package FILE --dfly2-manifest-sha256 HEX --dfly2-cubin FILE
--dfly2-cubin-sha256 HEX      trusted digest of the SM80 cubin with its sibling ABI manifest
                              enable the five-token rank-1 DFly2 proposer and target verification
--dfly2-arithmetic ordered|tensor-core    DFly2 uses ordered arithmetic by default;
                              tensor-core selects the experimental proposal backend
--hy4-draft-vocab-limit N     lossless pruned DFly2 W8A16 draft head size (0 = full 120832 vocab;
                              when > 0 must be 128-aligned, e.g. 16384 or 32768; requires --hy4-fast-decode
                              and --dfly2-arithmetic tensor-core)
--hy4-draft-vocab-file FILE   optional JSON token ID list for --hy4-draft-vocab-limit (flat array or {"ids":[...]})
--device0 N --device1 N       distinct CUDA ordinals (defaults 0 and 1)
--cublaslt FILE               optional cuBLASLt library
--cublaslt-tuning FILE        load and validate pre-tuned cuBLASLt BF16 GEMM algorithms from a static JSON table
--save-cublaslt-tuning FILE   autotune Hy4 BF16 GEMM shapes on rank 0 at startup and save the tuning JSON atomically
--tokenizer-dir DIR           pinned tokenizer.json, tokenizer_config.json and chat_template.jinja
--dfly-k 0|5                  target-only or five draft tokens (defaults from the supplied artifacts)
--hy4-verify MODE             k5 verification: batch (default) uses one multirow target call;
                              serial-q1 issues up to six one-row calls against committed cache;
                              independent-q1 uses one experimental ordered multirow ticket
--round-trace FILE            create a request-linked JSONL trace at a new path
--startup-trace FILE          create a JSONL receipt for startup host timings and authenticated file passes
--hy4-parallel-routed-upload  verify and stage routed NVFP4 planes in parallel (default off)
--hy4-offset-routed-readers   use an independent ascending pread stream for each routed plane
                              (Linux, requires --hy4-parallel-routed-upload, default off)
--hy4-overlap-rank-host-verify  authenticate rank 1 host files during rank 0 loading (default off)
--hy4-nvtx                    emit per-request CUDA launch ranges for Nsight (requires libnvToolsExt.so.1)
--hy4-coarse-phases FILE      capture native C1 phases with --round-trace and --no-pp-pipeline
--hy4-cuda-profile FILE       create a native CUDA event profile at a new path (default off)
--hy4-cuda-profile-every N    select about one in N dispatches for event timing (default 16)
--trace-experts               record actual MoE routing during verification (requires --round-trace)
--instance-id ID              override the Linux boot ID/PID/start-time instance key
--validate-request FILE       parse and tokenize a chat-completions JSON body during a dry run
--listen ADDR                 bind on execution (default 127.0.0.1:18431)
--thinking high|no_think      default reasoning mode (default high)
--model-card-sampling         Hy4 defaults for either reply mode: temperature 0.9, top_p 1, full vocabulary
--temperature F --top-p F --top-k N   set request defaults (0, 1, 120832); -1 or 0 selects all tokens
--default-max-tokens N        completion budget when absent from the request (default 256)
--max-queued N                queue depth above the profile's live slots (default 16)
--model ID                    model name in API responses (default Hy4-flash-NVFP4)
--execute                     load the resident target and start the HTTP worker
--dry-run                     explicitly select the default planning mode"#;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) struct Profile {
    pub name: &'static str,
    pub context: usize,
    pub slots: usize,
    pub batch: usize,
}

const PROFILES: [Profile; 3] = [
    Profile {
        name: "A",
        context: 262_144,
        slots: 5,
        batch: 3,
    },
    Profile {
        name: "1M",
        context: 1_048_576,
        slots: 1,
        batch: 1,
    },
    Profile {
        name: "B",
        context: 16_384,
        slots: 16,
        batch: 16,
    },
];

#[derive(Default)]
struct Package {
    path: Option<PathBuf>,
    digest: Option<String>,
}

fn is_sha256(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|c| c.is_ascii_hexdigit())
}

fn temperature(raw: &str) -> Result<f32, String> {
    let number: f64 = raw.parse().map_err(|_| "invalid --temperature")?;
    // An underflowed positive literal must not switch a request to greedy.
    let mantissa = raw.split(['e', 'E']).next().unwrap_or(raw);
    let actual_zero = number == 0. && !mantissa.bytes().any(|c| matches!(c, b'1'..=b'9'));
    if actual_zero || (1e-6..=100.).contains(&number) {
        Ok(number as f32)
    } else {
        Err("--temperature must be 0 or between 1e-6 and 100".into())
    }
}

impl Package {
    fn source(self, rank: usize) -> Result<Option<RankSource>, String> {
        match (self.path, self.digest) {
            (None, None) => Ok(None),
            (Some(package), Some(manifest_sha256)) if is_sha256(&manifest_sha256) => {
                Ok(Some(RankSource {
                    package,
                    manifest_sha256,
                }))
            }
            _ => Err(format!(
                "rank {rank} needs a package and a trusted 64-digit SHA-256 digest"
            )),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum VerificationPolicy {
    PlainQ1,
    Batch,
    SerialQ1,
    IndependentQ1,
}

impl VerificationPolicy {
    pub fn name(self) -> &'static str {
        match self {
            Self::PlainQ1 => "plain-q1",
            Self::Batch => "batch",
            Self::SerialQ1 => "serial-q1",
            Self::IndependentQ1 => "independent-q1",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum OrderedPrefill {
    Off,
    Faithful,
    ReuseKv,
}

impl OrderedPrefill {
    pub fn enabled(self) -> bool {
        self != Self::Off
    }

    pub fn record(self, fields: &mut serde_json::Value) {
        use crate::executor::hy4_resident::{
            ORDERED_PREFILL_CUBIN_SHA256, ORDERED_PREFILL_MANIFEST_SHA256,
            REUSE_PREFILL_CUBIN_SHA256, REUSE_PREFILL_MANIFEST_SHA256,
        };
        let pack = |name: &str, manifest: &str, image: &str| {
            serde_json::json!({"pack":name, "manifest_sha256":manifest, "cubin_sha256":image})
        };
        fields["ordered_prefill"] = self.enabled().into();
        fields["ordered_prefill_pack"] = self.enabled()
            .then(|| pack("prefill_faithful", ORDERED_PREFILL_MANIFEST_SHA256, ORDERED_PREFILL_CUBIN_SHA256))
            .into();
        let reuse = self == Self::ReuseKv;
        fields["reuse_kv_prefill"] = reuse.into();
        fields["reuse_kv_prefill_pack"] = reuse
            .then(|| pack("prefill_reuse_kv", REUSE_PREFILL_MANIFEST_SHA256, REUSE_PREFILL_CUBIN_SHA256))
            .into();
    }
}

pub(super) struct Options {
    pub profile: Profile,
    pub split: ResidentSplit,
    pub prefill_chunk: usize,
    pub tiled_prefill: bool,
    pub ordered_prefill: OrderedPrefill,
    pub projection_prefill: Option<crate::executor::hy4_resident::ProjectionPrefillSource>,
    pub projection_q1: Option<crate::executor::hy4_resident::ProjectionQ1Source>,
    pub ordered_head: Option<crate::executor::hy4_resident::OrderedHeadSingletonSource>,
    pub index_scores: Option<crate::executor::hy4_resident::IndexScoresSource>,
    pub pp_prefill: Option<crate::executor::hy4_resident::PpPrefillSource>,
    pub ordered_ihc: Option<crate::executor::hy4_resident::ordered_ihc::OrderedIhcSource>,
    pub q1_expand: Option<crate::executor::hy4_resident::Q1ExpandSource>,
    pub ordered_expert_prefill: Option<crate::executor::hy4_resident::OrderedExpertPrefillSource>,
    pub pack32_expert: Option<crate::executor::hy4_resident::Pack32ExpertSource>,
    pub cyclic32: Option<crate::executor::hy4_resident::Cyclic32Source>,
    pub packed_consumer: Option<crate::executor::hy4_resident::PackedConsumerSource>,
    pub strict_q1: bool,
    pub fidelity: bool,
    pub fast_decode: bool,
    pub prefixes: usize,
    pub pipeline: bool,
    pub overlap_prefill: bool,
    pub devices: [i32; 2],
    pub resident: Option<ResidentConfig>,
    pub cublaslt_tuning: Option<PathBuf>,
    pub save_cublaslt_tuning: Option<PathBuf>,
    pub packs: Option<PathBuf>,
    pub draft: Option<DraftConfig>,
    pub verification: VerificationPolicy,
    pub tokenizer: Option<PathBuf>,
    pub request: Option<PathBuf>,
    pub listen: SocketAddr,
    pub serve: ServeConfig,
    pub execute: bool,
    pub trace: Option<PathBuf>,
    pub startup_trace: Option<PathBuf>,
    pub parallel_routed_upload: bool,
    pub offset_routed_readers: bool,
    pub overlap_rank_host_verify: bool,
    pub nvtx: bool,
    pub cuda_profile: Option<(PathBuf, NonZeroU32)>,
    pub coarse_phases: Option<PathBuf>,
    pub experts: bool,
}

pub(super) struct DraftConfig {
    pub source: RankSource,
    pub cubin: PathBuf,
    pub cubin_sha256: String,
    pub proposal_head: Option<crate::hy4_dfly::proposal_head::ProposalHeadSource>,
    pub kv_projection: Option<crate::hy4_dfly::KvProjectionSource>,
    pub correction_graph: bool,
    pub vocab_ids: Option<Vec<i32>>,
    tensor_core: bool,
}

fn load_draft_vocab_ids(limit: usize, file: Option<&std::path::Path>) -> Result<Option<Vec<i32>>, String> {
    use crate::executor::hy4::VOCAB;
    if limit == 0 && file.is_none() {
        return Ok(None);
    }
    if limit != 0 && (limit > VOCAB || !limit.is_multiple_of(128)) {
        return Err(format!(
            "--hy4-draft-vocab-limit must be 0 or a 128-aligned value in 128..={VOCAB}"
        ));
    }
    let ids: Vec<i32> = if let Some(path) = file {
        let raw = std::fs::read_to_string(path)
            .map_err(|e| format!("reading --hy4-draft-vocab-file {}: {e}", path.display()))?;
        let parsed: serde_json::Value = serde_json::from_str(&raw)
            .map_err(|e| format!("parsing --hy4-draft-vocab-file {}: {e}", path.display()))?;
        let arr = parsed
            .as_array()
            .or_else(|| parsed.get("ids").and_then(|v| v.as_array()))
            .or_else(|| parsed.get("token_ids").and_then(|v| v.as_array()))
            .ok_or("--hy4-draft-vocab-file must be a JSON array of token IDs or {\"ids\": [...]}")?;
        let mut ids = Vec::with_capacity(if limit > 0 { limit } else { arr.len() });
        let take = if limit > 0 {
            if arr.len() < limit {
                return Err(format!(
                    "--hy4-draft-vocab-file has {} IDs, fewer than --hy4-draft-vocab-limit {limit}",
                    arr.len()
                ));
            }
            limit
        } else {
            arr.len()
        };
        for item in &arr[..take] {
            let v = item
                .as_i64()
                .and_then(|n| i32::try_from(n).ok())
                .filter(|&n| (0..VOCAB as i32).contains(&n))
                .ok_or_else(|| format!("invalid token id {item} in --hy4-draft-vocab-file"))?;
            ids.push(v);
        }
        if ids.is_empty() || ids.len() > VOCAB || !ids.len().is_multiple_of(128) {
            return Err(format!(
                "--hy4-draft-vocab-file length {} must be a 128-aligned value in 128..={VOCAB}",
                ids.len()
            ));
        }
        let mut seen = vec![false; VOCAB];
        for &id in &ids {
            if std::mem::replace(&mut seen[id as usize], true) {
                return Err(format!("duplicate token id {id} in --hy4-draft-vocab-file"));
            }
        }
        ids
    } else {
        (0..limit as i32).collect()
    };
    Ok(Some(ids))
}

impl DraftConfig {
    fn pinned_ordered(&self) -> bool {
        use crate::hy4_dfly::proposal_head::{DRAFT_CUBIN, DRAFT_MANIFEST};
        !self.tensor_core && self.cubin_sha256 == DRAFT_CUBIN
            && self.source.manifest_sha256.eq_ignore_ascii_case(DRAFT_MANIFEST)
    }

    pub fn correction_graph_identity(&self) -> Option<serde_json::Value> {
        self.correction_graph.then(|| serde_json::json!({
            "scope": "dfly2_hidden_correction",
            "rank": 1,
            "kernel_nodes": crate::hy4_dfly::CORRECTION_GRAPH_NODES,
            "dfly_manifest_sha256": self.source.manifest_sha256.to_ascii_lowercase(),
            "dfly_cubin_sha256": self.cubin_sha256,
        }))
    }

    pub fn arithmetic(&self) -> &'static str {
        if self.tensor_core {
            "tensor-core"
        } else {
            "ordered"
        }
    }
    pub fn backend(&self) -> crate::executor::hy4::Backend {
        if self.tensor_core {
            crate::executor::hy4::Backend::Cuda
        } else {
            crate::executor::hy4::Backend::CudaOrdered
        }
    }
}

pub(super) fn direct_q1_pins(enabled: bool) -> Option<serde_json::Value> {
    use crate::executor::hy4_resident::{DIRECT_Q1_CUBIN_SHA256, DIRECT_Q1_MANIFEST_SHA256};
    enabled.then(|| serde_json::json!({"pack":"direct_q1",
        "manifest_sha256":DIRECT_Q1_MANIFEST_SHA256,"cubin_sha256":DIRECT_Q1_CUBIN_SHA256}))
}

impl Options {
    pub fn arithmetic(&self) -> &'static str {
        if self.fidelity {
            "ordered-fidelity"
        } else {
            "native"
        }
    }

    pub fn parse(args: Vec<String>) -> Result<Self, String> {
        let mut profile = None;
        let mut trace = None;
        let mut startup_trace = None;
        let mut parallel_routed_upload = false;
        let mut offset_routed_readers = false;
        let mut overlap_rank_host_verify = false;
        let mut nvtx = false;
        let mut coarse_phases = None;
        let (mut cuda_profile, mut cuda_profile_every) = (None, None);
        let mut experts = false;
        let (mut context, mut slots, mut batch) = (None, None, None);
        let mut split = None;
        let mut prefill_chunk = 64;
        let mut prefill_dequant_cache_mib: u64 = 0;
        let mut tiled_prefill = false;
        let mut ordered_prefill = false;
        let mut projection_prefill = None;
        let mut projection_allowlist = None;
        let mut projection_q1 = None;
        let mut ordered_head = None;
        let mut proposal_head = None;
        let mut proposal_head_digest = None;
        let mut dfly_kv_projection = None;
        let mut correction_graph = false;
        let mut ordered_ihc = None;
        let mut index_scores = None;
        let mut pp_prefill = None;
        let mut reuse_kv_prefill = false;
        let mut cyclic32 = None;
        let mut packed_consumer = None;
        let mut packed_qualification = None;
        let mut strict_q1 = false;
        let mut q1_expand = None;
        let mut ordered_expert_prefill = None;
        let mut pack32_expert = None;
        let mut fidelity = false;
        let mut fast_decode = false;
        let mut prefixes = 0;
        let mut pipeline = None;
        let mut overlap_prefill = false;
        let mut devices = [0, 1];
        let mut sources: [Package; 2] = Default::default();
        let (mut draft, mut draft_cubin, mut draft_count) = (Package::default(), None, None);
        let mut draft_cubin_sha256 = None;
        let mut draft_tensor_core = None;
        let mut draft_vocab_limit: usize = 0;
        let mut draft_vocab_file: Option<PathBuf> = None;
        let mut verification = None;
        let (mut checkpoint, mut packs, mut cublaslt) = (None, None, None);
        let (mut cublaslt_tuning, mut save_cublaslt_tuning) = (None, None);
        let (mut rope_path, mut rope_digest) = (None, None);
        let (mut tokenizer, mut request) = (None, None);
        let mut listen = SocketAddr::from(([127, 0, 0, 1], 18431));
        let mut serve = ServeConfig {
            model: "Hy4-flash-NVFP4".into(),
            thinking: true,
            reply_format: ReplyFormat::Hy4,
            single_slot_sampling: true,
            sampling: Sampling {
                temperature: 0.0,
                ..HY4_MODEL_CARD
            },
            ..ServeConfig::default()
        };
        let mut sampling_flag = None;
        let (mut execute, mut dry_run) = (false, false);
        let mut args = args.into_iter();
        while let Some(flag) = args.next() {
            let mut value = || {
                args.next()
                    .ok_or_else(|| format!("missing value for {flag}"))
            };
            let number = |s: String| s.parse::<usize>().map_err(|_| format!("invalid {flag}"));
            match flag.as_str() {
                "--hy4-tiled-prefill" => tiled_prefill = true,
                "--hy4-fast-decode" => fast_decode = true,
                "--hy4-ordered-prefill" => ordered_prefill = true,
                "--hy4-pp-prefill-lossless" => {
                    if pp_prefill.replace(PathBuf::from(value()?)).is_some() {
                        return Err("supply --hy4-pp-prefill-lossless at most once".into());
                    }
                }
                "--hy4-index-scores-v1" => {
                    if index_scores.replace(PathBuf::from(value()?)).is_some() {
                        return Err("supply --hy4-index-scores-v1 at most once".into());
                    }
                }
                "--hy4-ordered-expert-prefill" | "--hy4-ordered-expert-prefill-w22" => {
                    use crate::executor::hy4_resident::OrderedExpertWidths;
                    let widths = if flag.ends_with("-w22") { OrderedExpertWidths::W22 } else { OrderedExpertWidths::W20 };
                    let dir = PathBuf::from(value()?);
                    if let Some((previous, _, _)) = ordered_expert_prefill {
                        return Err(if previous == widths {
                            format!("supply {flag} at most once")
                        } else {
                            "choose one Hy4 ordered expert prefill selector".into()
                        });
                    }
                    ordered_expert_prefill = Some((widths, dir, flag));
                }
                "--hy4-ordered-expert-pack32-v1" => {
                    if pack32_expert.replace(PathBuf::from(value()?)).is_some() {
                        return Err(format!("supply {flag} at most once"));
                    }
                }
                "--hy4-ordered-projection-prefill" => {
                    if projection_prefill.replace(PathBuf::from(value()?)).is_some() {
                        return Err("supply --hy4-ordered-projection-prefill at most once".into());
                    }
                }
                "--hy4-ordered-projection-allowlist" => {
                    if projection_allowlist.replace(PathBuf::from(value()?)).is_some() {
                        return Err("supply --hy4-ordered-projection-allowlist at most once".into());
                    }
                }
                "--hy4-ordered-ihc-v1" => {
                    if ordered_ihc.replace(PathBuf::from(value()?)).is_some() {
                        return Err("supply --hy4-ordered-ihc-v1 at most once".into());
                    }
                }
                "--hy4-ordered-projection-q1-v1" => {
                    if projection_q1.replace(PathBuf::from(value()?)).is_some() {
                        return Err("supply --hy4-ordered-projection-q1-v1 at most once".into());
                    }
                }
                "--hy4-ordered-head-singleton-v1" => {
                    if ordered_head.replace(PathBuf::from(value()?)).is_some() {
                        return Err("supply --hy4-ordered-head-singleton-v1 at most once".into());
                    }
                }
                "--hy4-dfly-proposal-head-v1" => {
                    if proposal_head.replace(PathBuf::from(value()?)).is_some() {
                        return Err("supply --hy4-dfly-proposal-head-v1 at most once".into());
                    }
                }
                "--hy4-dfly-proposal-head-qualification-sha256" => {
                    if proposal_head_digest.replace(value()?).is_some() {
                        return Err("supply --hy4-dfly-proposal-head-qualification-sha256 at most once".into());
                    }
                }
                "--hy4-dfly-correction-graph" => correction_graph = true,
                "--hy4-dfly-kv-v1" => {
                    if dfly_kv_projection.replace(PathBuf::from(value()?)).is_some() {
                        return Err("supply --hy4-dfly-kv-v1 at most once".into());
                    }
                }
                "--hy4-reuse-kv-prefill" => reuse_kv_prefill = true,
                "--hy4-reuse-consume-packed" => {
                    if packed_consumer.replace(PathBuf::from(value()?)).is_some() {
                        return Err("supply --hy4-reuse-consume-packed at most once".into());
                    }
                }
                "--hy4-reuse-consume-packed-qualification-sha256" => {
                    if packed_qualification.replace(value()?).is_some() {
                        return Err("supply the packed consumer qualification SHA-256 at most once".into());
                    }
                }
                "--hy4-reuse-project-cyclic32" => {
                    if cyclic32.replace(PathBuf::from(value()?)).is_some() {
                        return Err("supply --hy4-reuse-project-cyclic32 at most once".into());
                    }
                }
                "--hy4-strict-q1" => strict_q1 = true,
                "--hy4-q1-expand-kv" => {
                    if q1_expand.replace(PathBuf::from(value()?)).is_some() {
                        return Err("supply --hy4-q1-expand-kv at most once".into());
                    }
                }
                "--hy4-fidelity" => fidelity = true,
                "--hy4-rope-cache" => rope_path = Some(value()?.into()),
                "--hy4-rope-cache-sha256" => rope_digest = Some(value()?),
                "--profile" => {
                    let name = value()?;
                    profile = Some(
                        *PROFILES
                            .iter()
                            .find(|p| name.eq_ignore_ascii_case(p.name))
                            .ok_or_else(|| {
                                format!("unknown Hy4 profile {name}; choose A, 1M or B")
                            })?,
                    );
                }
                "--max-context" => context = Some(number(value()?)?),
                "--slots" => slots = Some(number(value()?)?),
                "--max-batch" => batch = Some(number(value()?)?),
                "--pp-split" => {
                    if split.replace(number(value()?)?).is_some() {
                        return Err("supply --pp-split at most once".into());
                    }
                }
                "--prefill-chunk" => prefill_chunk = number(value()?)?,
                "--prefill-dequant-cache-mib" => {
                    prefill_dequant_cache_mib = value()?.parse()
                        .map_err(|_| "invalid --prefill-dequant-cache-mib")?;
                    if prefill_dequant_cache_mib > (u64::MAX >> 20) {
                        return Err("--prefill-dequant-cache-mib exceeds the byte range".into());
                    }
                }
                "--prefix-cache" => prefixes = number(value()?)?,
                "--device0" | "--device1" => {
                    let rank = usize::from(flag == "--device1");
                    devices[rank] = value()?
                        .parse::<i32>()
                        .map_err(|_| format!("invalid {flag}"))?;
                }
                "--rank0-package" => sources[0].path = Some(value()?.into()),
                "--rank1-package" => sources[1].path = Some(value()?.into()),
                "--rank0-manifest-sha256" => sources[0].digest = Some(value()?),
                "--rank1-manifest-sha256" => sources[1].digest = Some(value()?),
                "--dfly2-package" => draft.path = Some(value()?.into()),
                "--dfly2-manifest-sha256" => draft.digest = Some(value()?),
                "--dfly2-cubin" => draft_cubin = Some(PathBuf::from(value()?)),
                "--dfly2-cubin-sha256" => draft_cubin_sha256 = Some(value()?),
                "--dfly2-arithmetic" => {
                    draft_tensor_core = Some(match value()?.as_str() {
                        "ordered" => false,
                        "tensor-core" => true,
                        _ => {
                            return Err("--dfly2-arithmetic requires ordered or tensor-core".into());
                        }
                    });
                }
                "--hy4-draft-vocab-limit" => draft_vocab_limit = number(value()?)?,
                "--hy4-draft-vocab-file" => {
                    if draft_vocab_file.replace(PathBuf::from(value()?)).is_some() {
                        return Err("supply --hy4-draft-vocab-file at most once".into());
                    }
                }
                "--round-trace" => trace = Some(PathBuf::from(value()?)),
                "--startup-trace" => startup_trace = Some(PathBuf::from(value()?)),
                "--hy4-parallel-routed-upload" => parallel_routed_upload = true,
                "--hy4-offset-routed-readers" => offset_routed_readers = true,
                "--hy4-overlap-rank-host-verify" => overlap_rank_host_verify = true,
                "--hy4-nvtx" => nvtx = true,
                "--hy4-coarse-phases" => coarse_phases = Some(PathBuf::from(value()?)),
                "--hy4-cuda-profile" => cuda_profile = Some(PathBuf::from(value()?)),
                "--hy4-cuda-profile-every" => {
                    cuda_profile_every = Some(
                        value()?
                            .parse::<NonZeroU32>()
                            .map_err(|_| "--hy4-cuda-profile-every requires a positive integer")?,
                    );
                }
                "--trace-experts" => experts = true,
                "--instance-id" => {
                    let id = value()?;
                    if id.trim().is_empty() || id.len() > 256 {
                        return Err("invalid --instance-id".into());
                    }
                    serve.hy4_instance_id = Some(id);
                }
                "--dfly-k" | "--mtp" => draft_count = Some(number(value()?)?),
                "--hy4-verify" => {
                    verification = Some(match value()?.as_str() {
                        "batch" => VerificationPolicy::Batch,
                        "serial-q1" => VerificationPolicy::SerialQ1,
                        "independent-q1" => VerificationPolicy::IndependentQ1,
                        _ => return Err("--hy4-verify requires batch, serial-q1 or independent-q1".into()),
                    });
                }
                "--checkpoint-dir" => checkpoint = Some(PathBuf::from(value()?)),
                "--packs" | "--kernels" => packs = Some(PathBuf::from(value()?)),
                "--cublaslt" => cublaslt = Some(PathBuf::from(value()?)),
                "--cublaslt-tuning" => {
                    let path = PathBuf::from(value()?);
                    if path.as_os_str().is_empty() {
                        return Err("--cublaslt-tuning requires a nonempty file path".into());
                    }
                    if cublaslt_tuning.replace(path).is_some() {
                        return Err("supply --cublaslt-tuning at most once".into());
                    }
                }
                "--save-cublaslt-tuning" => {
                    let path = PathBuf::from(value()?);
                    if path.as_os_str().is_empty() {
                        return Err("--save-cublaslt-tuning requires a nonempty file path".into());
                    }
                    if save_cublaslt_tuning.replace(path).is_some() {
                        return Err("supply --save-cublaslt-tuning at most once".into());
                    }
                }
                "--tokenizer-dir" => tokenizer = Some(PathBuf::from(value()?)),
                "--validate-request" => request = Some(PathBuf::from(value()?)),
                "--listen" => listen = value()?.parse().map_err(|_| "invalid --listen IP:port")?,
                "--model" => serve.model = value()?,
                "--model-card-sampling" => serve.model_card_sampling = true,
                "--temperature" | "--top-p" | "--top-k" => {
                    let raw = value()?;
                    match flag.as_str() {
                        "--temperature" => serve.sampling.temperature = temperature(&raw)?,
                        "--top-p" => {
                            let p: f64 = raw.parse().map_err(|_| "invalid --top-p")?;
                            if !(0. < p as f32 && p <= 1.) {
                                return Err("--top-p must be above 0 and at most 1".into());
                            }
                            serve.sampling.top_p = p as f32;
                        }
                        _ => {
                            serve.sampling.top_k =
                                hy4_top_k(raw.parse().map_err(|_| "invalid --top-k")?)?
                        }
                    }
                    sampling_flag = Some(flag);
                }
                "--default-max-tokens" => serve.default_max_tokens = number(value()?)?,
                "--max-queued" => serve.max_queued = number(value()?)?,
                "--thinking" => {
                    serve.thinking = match value()?.as_str() {
                        "high" | "on" => true,
                        "no_think" | "off" => false,
                        _ => return Err("use --thinking high or no_think".into()),
                    }
                }
                "--execute" => execute = true,
                "--dry-run" => dry_run = true,
                "--pp-pipeline" | "--pp-pipeline-decode" | "--pp-pipeline-mtp" => {
                    pipeline = Some(true)
                }
                "--no-pp-pipeline" => pipeline = Some(false),
                "--pp-overlap-prefill" => overlap_prefill = true,
                _ => return Err(format!("unknown Hy4 option {flag}; use --help")),
            }
        }
        if serve.model_card_sampling
            && let Some(flag) = sampling_flag
        {
            return Err(format!("--model-card-sampling conflicts with {flag}"));
        }
        let profile = PROFILES.iter().copied().find(|p| {
            profile.is_none_or(|given| given == *p)
                && context.is_none_or(|n| n == p.context)
                && slots.is_none_or(|n| n == p.slots)
                && batch.is_none_or(|n| n == p.batch)
        }).ok_or("Hy4 geometry must match profile A (262144x5, batch 3), 1M (1048576x1, batch 1), or B (16384x16, batch 16)")?;
        let split = ResidentSplit::new(split.unwrap_or(DEFAULT_SPLIT))?;
        let pipeline = pipeline.unwrap_or(profile.batch > 1);
        if reuse_kv_prefill && tiled_prefill {
            return Err("--hy4-reuse-kv-prefill conflicts with --hy4-tiled-prefill".into());
        }
        if ordered_prefill && tiled_prefill {
            return Err("--hy4-ordered-prefill conflicts with --hy4-tiled-prefill".into());
        }
        if strict_q1 && tiled_prefill { return Err("--hy4-strict-q1 conflicts with --hy4-tiled-prefill".into()); }
        let ordered_prefill = if reuse_kv_prefill {
            OrderedPrefill::ReuseKv
        } else if ordered_prefill {
            OrderedPrefill::Faithful
        } else {
            OrderedPrefill::Off
        };
        fidelity |= ordered_prefill.enabled() || strict_q1;
        let rope_phase_cache = match (rope_path, rope_digest) {
            (Some(path), Some(digest)) if fidelity => Some(RopePhaseSource::new(path, digest)?),
            (None, None) => None,
            _ => return Err("Hy4 RoPE cache requires a file, trusted SHA-256 and ordered target arithmetic".into()),
        };
        if fidelity && tiled_prefill {
            return Err(
                "--hy4-fidelity and --hy4-tiled-prefill select incompatible target arithmetic"
                    .into(),
            );
        }
        if fidelity && fast_decode {
            return Err("--hy4-fast-decode requires native (non-fidelity) target arithmetic".into());
        }
        if pipeline && profile.batch == 1 {
            return Err("paired rank dispatch requires two active request slots".into());
        }
        if devices[0] < 0 || devices[1] < 0 || devices[0] == devices[1] {
            return Err("Hy4 requires two distinct, nonnegative device ordinals".into());
        }
        if prefill_chunk == 0
            || prefill_chunk > profile.context
            || serve.default_max_tokens == 0
            || serve.model.trim().is_empty()
            || serve.max_queued.checked_add(profile.slots).is_none()
        {
            return Err(
                "invalid Hy4 prefill chunk, completion budget, model name or queue size".into(),
            );
        }
        if execute && (dry_run || request.is_some()) {
            return Err("--execute conflicts with --dry-run and --validate-request".into());
        }
        if prefill_dequant_cache_mib != 0 && prefill_chunk < 2 {
            return Err("--prefill-dequant-cache-mib requires multirow --prefill-chunk".into());
        }
        let projection_prefill = match (projection_prefill, projection_allowlist) {
            (None, None) => None,
            (Some(bundle), Some(allowlist)) if fidelity && prefill_chunk > 1 => Some(
                crate::executor::hy4_resident::ProjectionPrefillSource::open(
                    &bundle, &allowlist, prefill_chunk,
                )?,
            ),
            _ => return Err("W18 ordered projection requires --hy4-ordered-projection-prefill, --hy4-ordered-projection-allowlist, ordered target arithmetic and multirow prefill".into()),
        };
        let ordered_expert_prefill = match ordered_expert_prefill {
            None => None,
            Some((widths, dir, _)) if fidelity && prefill_chunk > 1 => Some(
                crate::executor::hy4_resident::OrderedExpertPrefillSource::open(&dir, widths)?,
            ),
            Some((_, _, flag)) => return Err(format!("{flag} requires ordered target arithmetic and multirow prefill")),
        };
        let q1_expand = match q1_expand {
            None => None,
            Some(dir) if strict_q1 => Some(crate::executor::hy4_resident::Q1ExpandSource::open(&dir)?),
            Some(_) => return Err("--hy4-q1-expand-kv requires --hy4-strict-q1".into()),
        };
        let packed_consumer = match packed_consumer {
            None if packed_qualification.is_none() => None,
            None => return Err("packed consumer qualification requires --hy4-reuse-consume-packed".into()),
            Some(_) if packed_qualification.is_some() && split.layer() != 22 => {
                return Err("packed consumer qualification requires the observed rank split 22".into());
            }
            Some(dir) if reuse_kv_prefill && prefill_chunk == 64 => {
                Some(crate::executor::hy4_resident::PackedConsumerSource::open(&dir, packed_qualification.as_deref())?)
            }
            Some(_) => return Err("--hy4-reuse-consume-packed requires --hy4-reuse-kv-prefill and a 64-row prefill chunk".into()),
        };
        let cyclic32 = match cyclic32 {
            None => None,
            Some(dir) if reuse_kv_prefill && prefill_chunk == 64 => {
                Some(crate::executor::hy4_resident::Cyclic32Source::open(&dir)?)
            }
            Some(_) => return Err("--hy4-reuse-project-cyclic32 requires --hy4-reuse-kv-prefill and a 64-row prefill chunk".into()),
        };
        if (execute || request.is_some()) && tokenizer.is_none() {
            return Err("supply --tokenizer-dir for serving or request validation".into());
        }
        if execute && (checkpoint.is_none() || packs.is_none()) {
            return Err("serving requires --checkpoint-dir and --packs".into());
        }
        if offset_routed_readers && (!parallel_routed_upload || !cfg!(target_os = "linux")) {
            return Err("--hy4-offset-routed-readers requires Linux and --hy4-parallel-routed-upload".into());
        }
        if experts && trace.is_none() {
            return Err("--trace-experts requires --round-trace".into());
        }
        if startup_trace.is_some() && startup_trace == trace {
            return Err("--startup-trace and --round-trace need separate output files".into());
        }
        if cuda_profile_every.is_some() && cuda_profile.is_none() {
            return Err("--hy4-cuda-profile-every requires --hy4-cuda-profile FILE".into());
        }
        if cuda_profile.as_ref().is_some_and(|p| {
            p.as_os_str().is_empty() || trace.as_ref() == Some(p) || startup_trace.as_ref() == Some(p)
        }) {
            return Err("--hy4-cuda-profile requires a separate, nonempty output path".into());
        }
        let cuda_profile = cuda_profile.map(|p| {
            (p, cuda_profile_every.unwrap_or(crate::cuda::profile::DEFAULT_EVERY))
        });
        let [left, right] = sources;
        let mut draft = match (draft.path, draft.digest, draft_cubin, draft_cubin_sha256) {
            (None, None, None, None) if draft_count.is_none_or(|n| n == 0) && draft_tensor_core.is_none() => None,
            (Some(package), Some(manifest_sha256), Some(cubin), Some(cubin_sha256))
                if draft_count.is_none_or(|n| n == crate::hy4_dfly::SLOTS)
                    && is_sha256(&manifest_sha256) && is_sha256(&cubin_sha256) =>
                Some(DraftConfig { source: RankSource { package, manifest_sha256 }, cubin, cubin_sha256: cubin_sha256.to_ascii_lowercase(), tensor_core: draft_tensor_core.unwrap_or(false), proposal_head: None, kv_projection: None, correction_graph, vocab_ids: None }),
            _ => return Err("DFly2 requires its package, --dfly2-manifest-sha256, SM80 cubin and --dfly2-cubin-sha256, with --dfly-k 5 if specified".into()),
        };
        if draft_vocab_limit != 0 || draft_vocab_file.is_some() {
            let Some(draft_cfg) = draft.as_mut().filter(|d| d.tensor_core && fast_decode) else {
                return Err(
                    "--hy4-draft-vocab-limit/--hy4-draft-vocab-file requires DFly2 with --hy4-fast-decode and --dfly2-arithmetic tensor-core"
                        .into(),
                );
            };
            draft_cfg.vocab_ids =
                load_draft_vocab_ids(draft_vocab_limit, draft_vocab_file.as_deref())?;
        }
        let verification = match (draft.is_some(), verification) {
            (true, policy) => policy.unwrap_or(VerificationPolicy::Batch),
            (false, None) => VerificationPolicy::PlainQ1,
            (false, Some(_)) => return Err("--hy4-verify requires the k5 DFly2 proposer".into()),
        };
        if correction_graph
            && (!strict_q1 || verification != VerificationPolicy::SerialQ1
                || !draft.as_ref().is_some_and(DraftConfig::pinned_ordered))
        {
            return Err("--hy4-dfly-correction-graph requires the pinned ordered k5 package and cubin with strict serial-q1 verification".into());
        }
        if let Some(dir) = dfly_kv_projection {
            let Some(draft) = draft.as_mut().filter(|d| d.pinned_ordered()) else {
                return Err("--hy4-dfly-kv-v1 requires the qualified ordered k5 package and cubin".into());
            };
            if !strict_q1 || !fidelity || verification != VerificationPolicy::SerialQ1
                || overlap_prefill || prefixes != 0
            {
                return Err("--hy4-dfly-kv-v1 requires cold ordered strict serial-q1 serving without prefill overlap".into());
            }
            draft.kv_projection = Some(crate::hy4_dfly::KvProjectionSource::open(&dir)?);
        }
        if let Some(path) = &coarse_phases {
            if path.as_os_str().is_empty() || trace.as_ref() == Some(path)
                || startup_trace.as_ref() == Some(path) || trace.is_none()
                || cuda_profile.is_some() || nvtx || experts
            {
                return Err("--hy4-coarse-phases needs a separate output file and --round-trace, without dispatch, NVTX or route capture".into());
            }
            if pipeline || overlap_prefill || prefixes != 0
                || !matches!(verification, VerificationPolicy::PlainQ1 | VerificationPolicy::SerialQ1)
            {
                return Err("--hy4-coarse-phases requires serial submissions, cold prefixes and plain-k0 or serial-k5".into());
            }
        }
        match (proposal_head, proposal_head_digest) {
            (None, None) => {}
            (Some(dir), Some(sha)) if is_sha256(&sha) => {
                use crate::hy4_dfly::proposal_head::ProposalHeadSource;
                let Some(draft) = draft.as_mut().filter(|d| d.pinned_ordered()) else {
                    return Err("--hy4-dfly-proposal-head-v1 requires ordinary ordered k5 and the qualified DFly2 package and cubin".into());
                };
                if !strict_q1 || !fidelity || verification != VerificationPolicy::SerialQ1 {
                    return Err("--hy4-dfly-proposal-head-v1 requires ordinary ordered k5 with strict serial-q1 verification".into());
                }
                draft.proposal_head = Some(ProposalHeadSource::open(&dir, &sha)?);
            }
            _ => return Err("supply both --hy4-dfly-proposal-head-v1 and a valid --hy4-dfly-proposal-head-qualification-sha256".into()),
        }
        if verification == VerificationPolicy::IndependentQ1 && !fidelity {
            return Err("independent-q1 requires ordered target arithmetic (--hy4-fidelity or --hy4-ordered-prefill)".into());
        }
        let pack32_expert = match pack32_expert {
            None => None,
            Some(dir) if fidelity && matches!(verification, VerificationPolicy::PlainQ1 | VerificationPolicy::SerialQ1) => {
                Some(crate::executor::hy4_resident::Pack32ExpertSource::open(&dir)?)
            }
            Some(_) => return Err("--hy4-ordered-expert-pack32-v1 requires ordered target arithmetic and ordinary or serial-q1 decode".into()),
        };
        let projection_q1 = match projection_q1 {
            None => None,
            Some(dir) if fidelity && matches!(verification, VerificationPolicy::PlainQ1 | VerificationPolicy::SerialQ1) => {
                Some(crate::executor::hy4_resident::ProjectionQ1Source::open(&dir)?)
            }
            Some(_) => return Err("--hy4-ordered-projection-q1-v1 requires ordered target arithmetic and ordinary or serial-q1 decode".into()),
        };
        let ordered_head = match ordered_head {
            None => None,
            Some(dir) if fidelity && matches!(verification, VerificationPolicy::PlainQ1 | VerificationPolicy::SerialQ1) => {
                Some(crate::executor::hy4_resident::OrderedHeadSingletonSource::open(&dir)?)
            }
            Some(_) => return Err("--hy4-ordered-head-singleton-v1 requires ordered target arithmetic and ordinary or serial-q1 decode".into()),
        };
        let ordered_ihc = match ordered_ihc {
            None => None,
            Some(dir) if fidelity => Some(crate::executor::hy4_resident::ordered_ihc::OrderedIhcSource::open(&dir)?),
            Some(_) => return Err("--hy4-ordered-ihc-v1 requires ordered target arithmetic".into()),
        };
        let index_scores = match index_scores {
            None => None,
            Some(dir) if ordered_prefill.enabled() => {
                Some(crate::executor::hy4_resident::IndexScoresSource::open(&dir)?)
            }
            Some(_) => return Err("--hy4-index-scores-v1 requires --hy4-ordered-prefill or --hy4-reuse-kv-prefill".into()),
        };
        let resident = match (left.source(0)?, right.source(1)?) {
            (Some(left), Some(right)) => Some(ResidentConfig {
                ranks: [left, right],
                split,
                checkpoint: checkpoint.unwrap_or_default(),
                packs: packs.clone().unwrap_or_default(),
                cublaslt,
                parallel_routed_upload,
                offset_routed_readers,
                overlap_rank_host_verify,
                experimental_prefill: tiled_prefill,
                experimental_ordered_prefill: ordered_prefill.enabled(),
                reuse_kv_prefill,
                prefill_dequant_cache_mib,
                rope_phase_cache,
                strict_q1,
                fidelity,
                fast_decode,
            }),
            (None, None) if !execute && rope_phase_cache.is_none() && prefill_dequant_cache_mib == 0 => None,
            _ => {
                return Err(
                    "supply both Hy4 rank packages and their trusted manifest digests".into(),
                );
            }
        };
        let pp_prefill = pp_prefill
            .map(|path| crate::executor::hy4_resident::PpPrefillSource::open(&path))
            .transpose()?;
        serve.max_batch = profile.batch;
        serve.resident_slots = Some(profile.slots);
        serve.max_context = profile.context;
        Ok(Self {
            profile,
            split,
            prefill_chunk,
            tiled_prefill,
            ordered_prefill,
            projection_prefill,
            projection_q1,
            ordered_head,
            ordered_ihc,
            index_scores,
            pp_prefill,
            q1_expand,
            ordered_expert_prefill,
            pack32_expert,
            cyclic32,
            packed_consumer,
            strict_q1,
            fidelity,
            fast_decode,
            prefixes,
            pipeline,
            overlap_prefill,
            devices,
            resident,
            cublaslt_tuning,
            save_cublaslt_tuning,
            packs,
            draft,
            verification,
            tokenizer,
            request,
            listen,
            serve,
            execute,
            trace,
            startup_trace,
            parallel_routed_upload,
            offset_routed_readers,
            overlap_rank_host_verify,
            nvtx,
            cuda_profile,
            coarse_phases,
            experts,
        })
    }
}

#[cfg(test)]
mod dfly_proposal_head_tests {
    use super::Options;

    #[test]
    fn correction_graph_requires_pinned_ordered_strict_serial_k5() {
        use crate::hy4_dfly::proposal_head::{DRAFT_CUBIN, DRAFT_MANIFEST};
        let parse = |args: &[&str]| Options::parse(args.iter().map(|s| (*s).into()).collect());
        let base = [
            "--dfly2-package", "dfly2.ref.qep", "--dfly2-manifest-sha256", DRAFT_MANIFEST,
            "--dfly2-cubin", "dfly-serving-v1.cubin", "--dfly2-cubin-sha256", DRAFT_CUBIN,
            "--hy4-strict-q1", "--hy4-verify", "serial-q1",
        ];
        let graph = "--hy4-dfly-correction-graph";
        let args = |extra: &[&str]| base.into_iter().chain(extra.iter().copied()).map(str::to_owned).collect();
        let off = parse(&base).unwrap();
        assert!(!off.execute);
        assert!(off.draft.unwrap().correction_graph_identity().is_none());
        let on = Options::parse(args(&[graph])).unwrap();
        assert!(!on.execute);
        assert_eq!(on.draft.as_ref().unwrap().correction_graph_identity().unwrap()["kernel_nodes"], 11);
        for extra in [&[graph, "--dfly2-arithmetic", "tensor-core"][..],
            &[graph, "--dfly2-cubin-sha256", &"a".repeat(64)],
            &[graph, "--hy4-verify", "batch"],
        ] {
            assert!(Options::parse(args(extra)).is_err());
        }
        assert!(parse(&[graph]).is_err());
    }

    #[test]
    fn proposal_head_selector_requires_its_own_qualification_and_k5() {
        let parse = |argv: &[&str]| {
            Options::parse(argv.iter().map(|arg| (*arg).into()).collect())
                .err()
                .expect("unqualified proposal-head selection must fail")
        };
        assert!(
            parse(&["--hy4-dfly-proposal-head-v1", "/missing"])
                .contains("--hy4-dfly-proposal-head-qualification-sha256")
        );
        assert!(
            parse(&[
                "--hy4-dfly-proposal-head-v1",
                "/missing",
                "--hy4-dfly-proposal-head-qualification-sha256",
                &"a".repeat(64),
            ])
            .contains("requires ordinary ordered k5")
        );
    }

    #[test]
    fn draft_vocab_limit_and_file_validation() {
        use crate::hy4_dfly::proposal_head::{DRAFT_CUBIN, DRAFT_MANIFEST};
        let parse = |args: &[&str]| Options::parse(args.iter().map(|s| (*s).into()).collect());
        let base = [
            "--dfly2-package",
            "dfly2.ref.qep",
            "--dfly2-manifest-sha256",
            DRAFT_MANIFEST,
            "--dfly2-cubin",
            "dfly-serving-v1.cubin",
            "--dfly2-cubin-sha256",
            DRAFT_CUBIN,
            "--dfly2-arithmetic",
            "tensor-core",
            "--hy4-fast-decode",
        ];
        // Default: None (full vocab)
        let default_opt = parse(&base).unwrap();
        assert!(default_opt.draft.unwrap().vocab_ids.is_none());

        // Valid 128-aligned prefix limit
        let mut args: Vec<&str> = base.to_vec();
        args.extend(["--hy4-draft-vocab-limit", "16384"]);
        let pruned = parse(&args).unwrap();
        let ids = pruned.draft.unwrap().vocab_ids.unwrap();
        assert_eq!(ids.len(), 16384);
        assert_eq!(ids[0], 0);
        assert_eq!(ids[16383], 16383);

        // Unaligned limit rejected
        let mut bad = base.to_vec();
        bad.extend(["--hy4-draft-vocab-limit", "1000"]);
        assert!(parse(&bad).is_err());

        // Missing --hy4-fast-decode rejected
        assert!(parse(&["--hy4-draft-vocab-limit", "16384"]).is_err());

        // JSON file support (flat array)
        let file = std::env::temp_dir().join(format!(
            "hy4-draft-vocab-cfg-{}.json",
            std::process::id()
        ));
        let payload: Vec<i32> = (0..256).map(|i| 10 + i * 2).collect();
        std::fs::write(&file, serde_json::to_string(&payload).unwrap()).unwrap();
        let file_s = file.to_string_lossy().into_owned();
        let mut with_file: Vec<&str> = base.to_vec();
        with_file.extend(["--hy4-draft-vocab-file", &file_s, "--hy4-draft-vocab-limit", "128"]);
        let parsed = parse(&with_file);
        let _ = std::fs::remove_file(&file);
        let ids = parsed.unwrap().draft.unwrap().vocab_ids.unwrap();
        assert_eq!(ids.len(), 128);
        assert_eq!(ids[0], 10);
        assert_eq!(ids[127], 10 + 127 * 2);
    }

    #[test]
    fn cublaslt_tuning_and_save_flags_parse_and_validate() {
        let parse = |args: &[&str]| Options::parse(args.iter().map(|s| (*s).into()).collect());

        // Default: both off (zero startup autotune overhead).
        let default_opt = parse(&[]).unwrap();
        assert!(default_opt.cublaslt_tuning.is_none());
        assert!(default_opt.save_cublaslt_tuning.is_none());

        // Static tuning load flag.
        let loaded = parse(&["--cublaslt-tuning", "/tmp/hy4-tuning.json"]).unwrap();
        assert_eq!(
            loaded.cublaslt_tuning.as_deref(),
            Some(std::path::Path::new("/tmp/hy4-tuning.json"))
        );
        assert!(loaded.save_cublaslt_tuning.is_none());

        // Standalone startup autotune + save flag.
        let saved = parse(&["--save-cublaslt-tuning", "/tmp/hy4-out.json"]).unwrap();
        assert!(saved.cublaslt_tuning.is_none());
        assert_eq!(
            saved.save_cublaslt_tuning.as_deref(),
            Some(std::path::Path::new("/tmp/hy4-out.json"))
        );

        // Both flags together (incremental autotune on top of existing static table).
        let both = parse(&[
            "--cublaslt-tuning",
            "/tmp/hy4-in.json",
            "--save-cublaslt-tuning",
            "/tmp/hy4-out.json",
        ])
        .unwrap();
        assert_eq!(
            both.cublaslt_tuning.as_deref(),
            Some(std::path::Path::new("/tmp/hy4-in.json"))
        );
        assert_eq!(
            both.save_cublaslt_tuning.as_deref(),
            Some(std::path::Path::new("/tmp/hy4-out.json"))
        );

        // Duplicates, empty paths, and missing values rejected.
        for bad in [
            &["--cublaslt-tuning"][..],
            &["--save-cublaslt-tuning"],
            &["--cublaslt-tuning", ""],
            &["--save-cublaslt-tuning", ""],
            &["--cublaslt-tuning", "a.json", "--cublaslt-tuning", "b.json"],
            &[
                "--save-cublaslt-tuning",
                "a.json",
                "--save-cublaslt-tuning",
                "b.json",
            ],
        ] {
            assert!(parse(bad).is_err(), "{bad:?}");
        }
    }
}
