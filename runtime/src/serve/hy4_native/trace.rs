use super::config::{OrderedPrefill, VerificationPolicy};
use crate::executor::hy4::ResidentSplit;
use crate::executor::hy4::ROPE_PHASE_CACHE_VERSION;
use crate::executor::hy4_resident::MATH_VERSION;
use crate::executor::sample::Sampling;
use crate::hy4_dfly::sampling_widths;
use crate::serve::engine::MtpRoundOutcome;
use serde::Serialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io::{BufWriter, Write},
    path::Path,
    time::Instant,
};

pub(super) fn process_id() -> Result<String, String> {
    let boot = fs::read_to_string("/proc/sys/kernel/random/boot_id").map_err(|e| e.to_string())?;
    let stat = fs::read_to_string("/proc/self/stat").map_err(|e| e.to_string())?;
    let start = stat
        .rsplit_once(')')
        .and_then(|(_, fields)| fields.split_whitespace().nth(19))
        .ok_or("cannot read process start ticks")?;
    Ok(format!("{}/{}/{start}", boot.trim(), std::process::id()))
}

pub(super) fn prompt_ids_sha256(prompt: &[i64]) -> String {
    let mut hasher = Sha256::new();
    for &token in prompt {
        hasher.update((token as u32).to_le_bytes());
    }
    hasher.finalize().iter().map(|byte| format!("{byte:02x}")).collect()
}

pub(in crate::serve) fn response_id(instance: &str, worker_id: u64) -> String {
    let digest = Sha256::digest(instance.as_bytes());
    let prefix: String = digest[..12].iter().map(|b| format!("{b:02x}")).collect();
    format!("chatcmpl-{prefix}-{worker_id}")
}

pub(super) fn group_id(instance: &str, group: u64) -> String {
    format!("{instance}/{group}")
}

pub(super) fn rope_phase_identity(digest: Option<&str>) -> Value {
    digest.map_or(Value::Null, |sha256| {
        json!({"sha256":sha256,"version":ROPE_PHASE_CACHE_VERSION})
    })
}

pub(super) fn sampling_parameters(sampling: &Sampling, with_draft: bool) -> Value {
    let (target_width, draft_width) = sampling_widths(sampling);
    json!({
        "temperature":sampling.temperature, "top_p":sampling.top_p, "top_k_resolved":sampling.top_k,
        "target_top_k_effective":target_width, "draft_top_k_effective":with_draft.then_some(draft_width),
        "repetition_penalty":sampling.repetition_penalty, "presence_penalty":sampling.presence_penalty,
        "frequency_penalty":sampling.frequency_penalty, "seed":sampling.seed,
        "target_penalty_order":"before_top_k", "draft_uses_reply_penalties":with_draft.then_some(false)
    })
}

pub(super) struct Trace {
    file: BufWriter<File>,
    pub instance: String,
    pub experts: bool,
    tiled_prefill: bool,
    ordered_prefill: OrderedPrefill,
    projection_prefill: Option<serde_json::Value>,
    projection_q1: Option<serde_json::Value>,
    ordered_head: Option<serde_json::Value>,
    dfly_proposal_head: Option<serde_json::Value>,
    draft_kv_projection: Option<Value>,
    correction_graph: Option<(Value, bool)>,
    ordered_ihc: Option<serde_json::Value>,
    index_scores: Option<serde_json::Value>,
    q1_expand: Option<serde_json::Value>,
    ordered_expert: Option<serde_json::Value>,
    pack32_expert: Option<Value>,
    cyclic32: Option<Value>,
    packed_consumer: Option<Value>,
    strict_q1: bool,
    arithmetic: &'static str,
    draft_arithmetic: Option<&'static str>,
    rope_phase_sha256: Option<String>,
    split: ResidentSplit,
    start: Instant,
}

pub(super) struct RequestTrace {
    pub response_id: String,
    prompt_hash: String,
    prompt_tokens: usize,
    slot: usize,
    sampling: Sampling,
    pub proposed: bool,
    prefill: Option<(i32, u64)>,
    prefill_step_rows: Vec<usize>,
    prefill_forwards: Vec<PrefillForward>,
    ordered_expert_dispatches: std::collections::BTreeMap<usize, [usize; 2]>,
    pack32_expert_dispatches: Option<[usize; 2]>,
    pub prefill_proposal_count: usize,
    pub draft_kv_launches: Vec<[usize; 2]>,
    rounds: Vec<Value>,
    outputs: Vec<i32>,
}

#[derive(Serialize)]
pub(super) struct PrefillForward {
    pub ticket: u64,
    pub past: usize,
    pub rows: usize,
    pub head: &'static str,
    pub start_ns: u64,
    pub elapsed_ns: u64,
    pub launches_by_rank: [usize; 2],
    pub index_scores_by_rank: [crate::executor::hy4_resident::ScoreDispatches; 2],
    pub cyclic32_launches_by_rank: [usize; 2],
    pub packed_consumer_launches_by_rank: [usize; 2],
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pair: Option<PrefillPair>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub handoff: Option<crate::executor::hy4_resident::PrefillHandoff>,
}

#[derive(Clone, Serialize)]
pub(super) struct PrefillPair {
    pub group_id: String,
    pub lane: usize,
    pub dispatch_start_ns: u64,
    pub dispatch_end_ns: u64,
    pub first_rank_submission_ns_by_lane: [[u64; 2]; 2],
}

// Serialize the growing per-request arrays directly to the file.
#[derive(Serialize)]
struct CompletedTrace {
    #[serde(flatten)]
    fields: Value,
    prefill_step_rows: Vec<usize>,
    prefill_forwards: Vec<PrefillForward>,
    output_ids: Vec<i32>,
    rounds: Vec<Value>,
}

pub(super) enum RoundTiming {
    Single(f64),
    Paired(Value),
}

pub(super) struct ForwardTrace {
    pub rows: usize,
    pub experts: Option<Vec<Vec<u16>>>,
    pub pack32_launches: [usize; 2],
}

impl Trace {
    #[allow(clippy::too_many_arguments)]
    pub fn open(
        path: &Path,
        instance: String,
        experts: bool,
        tiled_prefill: bool,
        ordered_prefill: OrderedPrefill,
        strict_q1: bool,
        arithmetic: &'static str,
        draft_arithmetic: Option<&'static str>,
        rope_phase_sha256: Option<String>,
        split: ResidentSplit,
    ) -> Result<Self, String> {
        let file = File::create_new(path)
            .map_err(|e| format!("cannot create new trace {}: {e}", path.display()))?;
        Ok(Self {
            file: BufWriter::new(file),
            instance,
            experts,
            tiled_prefill,
            ordered_prefill,
            projection_prefill: None,
            projection_q1: None,
            ordered_head: None,
            dfly_proposal_head: None,
            draft_kv_projection: None,
            correction_graph: None,
            ordered_ihc: None,
            index_scores: None,
            q1_expand: None,
            ordered_expert: None,
            pack32_expert: None,
            cyclic32: None,
            packed_consumer: None,
            strict_q1,
            arithmetic,
            draft_arithmetic,
            rope_phase_sha256,
            split,
            start: Instant::now(),
        })
    }

    pub fn nanos(&self) -> u64 {
        self.start.elapsed().as_nanos() as u64
    }

    pub fn with_experiment_packs(
        mut self,
        projection: Option<serde_json::Value>,
        projection_q1: Option<serde_json::Value>,
        expansion: Option<serde_json::Value>,
        expert: Option<serde_json::Value>,
        ordered_head: Option<serde_json::Value>,
        ordered_ihc: Option<serde_json::Value>,
    ) -> Self {
        self.projection_prefill = projection;
        self.projection_q1 = projection_q1;
        self.q1_expand = expansion;
        self.ordered_expert = expert;
        self.ordered_head = ordered_head;
        self.ordered_ihc = ordered_ihc;
        self
    }

    pub fn with_dfly_proposal_head(mut self, identity: Option<Value>) -> Self {
        self.dfly_proposal_head = identity;
        self
    }

    pub fn with_draft_kv_projection(mut self, identity: Option<Value>) -> Self {
        self.draft_kv_projection = identity;
        self
    }

    pub fn with_index_scores(mut self, identity: Option<Value>) -> Self {
        self.index_scores = identity;
        self
    }

    pub fn with_pack32_expert(mut self, identity: Option<Value>) -> Self {
        self.pack32_expert = identity;
        self
    }

    pub fn with_reuse_selection(mut self, cyclic32: Option<Value>, packed_consumer: Option<Value>) -> Self {
        self.cyclic32 = cyclic32;
        self.packed_consumer = packed_consumer;
        self
    }

    pub fn with_correction_graph(mut self, state: Option<(Value, bool)>) -> Self {
        self.correction_graph = state;
        self
    }

    pub fn begin(&self, id: u64, slot: usize, prompt: &[i64], sampling: Sampling) -> RequestTrace {
        RequestTrace {
            response_id: response_id(&self.instance, id),
            prompt_hash: prompt_ids_sha256(prompt),
            prompt_tokens: prompt.len(),
            slot,
            sampling,
            proposed: false,
            prefill: None,
            prefill_step_rows: vec![],
            prefill_forwards: vec![],
            ordered_expert_dispatches: Default::default(),
            pack32_expert_dispatches: self.pack32_expert.as_ref().map(|_| [0; 2]),
            prefill_proposal_count: 0,
            draft_kv_launches: vec![],
            rounds: vec![],
            outputs: vec![],
        }
    }

    pub fn finish(
        &mut self,
        request: RequestTrace,
        k: usize,
        verification: VerificationPolicy,
        nvtx_enabled: bool,
    ) -> Result<(), String> {
        let (first, start_ns) = request.prefill.ok_or("missing trace prefill boundary")?;
        let mut record = json!({"schema":"hy4-rounds-v1","instance_id":self.instance,"response_id":request.response_id,
            "pp_split":self.split.layer(),
            "target_math":MATH_VERSION,"checkpoint_revision":"f9eac06cf022cfd3dc2e8ed423922466b2adcd87",
            "seed":request.sampling.seed, "sampling":sampling_parameters(&request.sampling,request.proposed),
            "prompt_ids_sha256":request.prompt_hash,"k":k,"tiled_prefill":self.tiled_prefill,
            "strict_q1":self.strict_q1,"direct_q1_pack":super::config::direct_q1_pins(self.strict_q1),
            "arithmetic":self.arithmetic,"dfly2_arithmetic":self.draft_arithmetic,
            "rope_phase_cache":rope_phase_identity(self.rope_phase_sha256.as_deref()),
            "verification_policy":verification.name(),
            "prefill_timing_scope":"wall from ticket preparation through successful commit",
            "prefill_clock":"monotonic_ns_since_trace_open",
            "prefill_pair_timing_scope":"host dispatch and rank submission timestamps, with dispatch end after both rank fences",
            "prefill_output_ids":[first],"prefill_proposal_count":request.prefill_proposal_count,
            "expert_scope":"request",
            "routing_capture_in_timing":self.experts,"timing_scope":"wall from prepare through commit and next proposal, including enabled capture",
            "nvtx_enabled":nvtx_enabled,"nvtx_clock":nvtx_enabled.then_some("profiler_capture"),
            "residency":{"clock":"monotonic_ns_since_trace_open","slot":request.slot,"prompt_tokens":request.prompt_tokens,"start_ns":start_ns,"end_ns":self.nanos()}});
        self.ordered_prefill.record(&mut record);
        if let Some(identity) = &self.index_scores {
            record["index_scores_v1"] = identity.clone();
        }
        if let Some(identity) = &self.ordered_ihc {
            record["ordered_ihc"] = identity.clone();
        }
        if let Some(identity) = &self.projection_prefill {
            record["ordered_projection_prefill"] = identity.clone();
        }
        if let Some(identity) = &self.projection_q1 {
            record["ordered_projection_q1"] = identity.clone();
        }
        if let Some(identity) = &self.ordered_head {
            record["ordered_head_singleton"] = identity.clone();
        }
        if let Some(identity) = &self.dfly_proposal_head {
            record["dfly_proposal_head"] = identity.clone();
        }
        if let Some(identity) = &self.draft_kv_projection {
            record["dfly_kv_projection"] = identity.clone();
            record["dfly_kv_launches"] = json!(request.draft_kv_launches);
        }
        if let Some((identity, active)) = &self.correction_graph {
            record["dfly_correction_graph"] = identity.clone();
            record["dfly_correction_graph_active"] = json!(active);
        }
        if let Some(identity) = &self.q1_expand {
            record["q1_expand_kv"] = identity.clone();
        }
        if let Some(identity) = &self.ordered_expert {
            record["ordered_expert_prefill"] = identity.clone();
        }
        if let Some(identity) = &self.pack32_expert {
            record["ordered_expert_pack32"] = identity.clone();
            record["ordered_expert_pack32_dispatches"] = json!(request.pack32_expert_dispatches);
        }
        if let Some(identity) = &self.packed_consumer {
            record["reuse_consume_packed"] = identity.clone();
        }
        if let Some(identity) = &self.cyclic32 {
            record["reuse_project_cyclic32"] = identity.clone();
        }
        record["ordered_expert_prefill_dispatches"] = json!(request.ordered_expert_dispatches
            .into_iter().map(|(rows, counts)| json!({"rows": rows, "launches_by_rank": counts}))
            .collect::<Vec<_>>());
        let completed = CompletedTrace {
            fields: record,
            prefill_step_rows: request.prefill_step_rows,
            prefill_forwards: request.prefill_forwards,
            output_ids: request.outputs,
            rounds: request.rounds,
        };
        serde_json::to_writer(&mut self.file, &completed).map_err(|e| e.to_string())?;
        self.file
            .write_all(b"\n")
            .and_then(|()| self.file.flush())
            .map_err(|e| e.to_string())
    }
}

impl RequestTrace {
    pub fn record_ordered_expert_dispatches(&mut self, rows: usize, counts: [usize; 2]) {
        if counts != [0, 0] {
            let totals = self.ordered_expert_dispatches.entry(rows).or_default();
            for (total, count) in totals.iter_mut().zip(counts) {
                *total += count;
            }
        }
    }

    pub fn prefill_step(&mut self, rows: usize) {
        self.prefill_step_rows.push(rows);
    }

    pub fn prefill_forward(&mut self, forward: PrefillForward) {
        self.record_ordered_expert_dispatches(forward.rows, forward.launches_by_rank);
        self.prefill_forwards.push(forward);
    }

    pub fn prefilled(&mut self, token: i32, ns: u64) {
        self.prefill = Some((token, ns));
        self.outputs.push(token);
    }

    pub fn round(
        &mut self,
        policy: VerificationPolicy,
        forwards: &[ForwardTrace],
        drafts: &[i32],
        accepted: usize,
        outcome: &MtpRoundOutcome,
        timing: &RoundTiming,
        capture_experts: bool,
    ) {
        let index = self.rounds.len();
        let (ms, group) = match timing {
            RoundTiming::Single(elapsed) => (Some(elapsed), None),
            RoundTiming::Paired(group) => (None, Some(group)),
        };
        let widths: Vec<_> = forwards.iter().map(|f| f.rows).collect();
        let mut round = json!({"index":index,"round_id":format!("{}/{}",self.response_id,index),
            "verification_policy":policy.name(),"target_forward_count":widths.len(),"target_forward_rows":widths,
            "verify_rows":widths.iter().sum::<usize>(),"proposed_ids":drafts,"accepted":accepted,"emitted_ids":outcome.emitted,
            "next_proposal_count":outcome.next_drafts.len(),
            "elapsed_ms":ms,"group_timing":group});
        if let Some(totals) = &mut self.pack32_expert_dispatches {
            round["target_forward_pack32_launches_by_rank"] =
                json!(forwards.iter().map(|f| f.pack32_launches).collect::<Vec<_>>());
            for forward in forwards {
                for (total, count) in totals.iter_mut().zip(forward.pack32_launches) {
                    *total += count;
                }
            }
        }
        if capture_experts {
            let steps: Vec<_> = forwards.iter().map(|f| f.experts.as_ref()).collect();
            round["target_forward_expert_ids_by_layer"] = json!(steps);
            // The existing round field is the union over this request's actual forwards.
            if let Some(layers) = steps.first().and_then(|v| *v)
                && steps
                    .iter()
                    .all(|step| step.is_some_and(|v| v.len() == layers.len()))
            {
                let union: Vec<_> = (0..layers.len())
                    .map(|i| {
                        let mut ids: Vec<_> = steps
                            .iter()
                            .flatten()
                            .flat_map(|step| step[i].iter().copied())
                            .collect();
                        ids.sort_unstable();
                        ids.dedup();
                        ids
                    })
                    .collect();
                round["expert_ids_by_layer"] = json!(union);
            }
        }
        self.rounds.push(round);
        self.outputs.extend_from_slice(&outcome.emitted);
    }
}
