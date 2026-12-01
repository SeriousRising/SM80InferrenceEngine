use crate::executor::hy4_resident::MATH_VERSION;
use crate::executor::sample::Sampling;
use crate::hy4_dfly::sampling_widths;
use crate::serve::engine::MtpRoundOutcome;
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

pub(in crate::serve) fn response_id(instance: &str, worker_id: u64) -> String {
    let digest = Sha256::digest(instance.as_bytes());
    let prefix: String = digest[..12].iter().map(|b| format!("{b:02x}")).collect();
    format!("chatcmpl-{prefix}-{worker_id}")
}

pub(super) fn group_id(instance: &str, group: u64) -> String {
    format!("{instance}/{group}")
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
    arithmetic: &'static str,
    draft_arithmetic: Option<&'static str>,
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
    pub prefill_proposal_count: usize,
    rounds: Vec<Value>,
    outputs: Vec<i32>,
}

pub(super) enum RoundTiming {
    Single(f64),
    Paired(Value),
}

impl Trace {
    pub fn open(
        path: &Path,
        instance: String,
        experts: bool,
        tiled_prefill: bool,
        arithmetic: &'static str,
        draft_arithmetic: Option<&'static str>,
    ) -> Result<Self, String> {
        let file = File::create_new(path)
            .map_err(|e| format!("cannot create new trace {}: {e}", path.display()))?;
        Ok(Self {
            file: BufWriter::new(file),
            instance,
            experts,
            tiled_prefill,
            arithmetic,
            draft_arithmetic,
            start: Instant::now(),
        })
    }

    pub fn nanos(&self) -> u64 {
        self.start.elapsed().as_nanos() as u64
    }

    pub fn begin(&self, id: u64, slot: usize, prompt: &[i64], sampling: Sampling) -> RequestTrace {
        let mut hasher = Sha256::new();
        for &token in prompt {
            hasher.update((token as u32).to_le_bytes());
        }
        let prompt_hash = hasher
            .finalize()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        RequestTrace {
            response_id: response_id(&self.instance, id),
            prompt_hash,
            prompt_tokens: prompt.len(),
            slot,
            sampling,
            proposed: false,
            prefill: None,
            prefill_proposal_count: 0,
            rounds: vec![],
            outputs: vec![],
        }
    }

    pub fn finish(
        &mut self,
        request: RequestTrace,
        k: usize,
        nvtx_enabled: bool,
    ) -> Result<(), String> {
        let (first, start_ns) = request.prefill.ok_or("missing trace prefill boundary")?;
        let record = json!({"schema":"hy4-rounds-v1","instance_id":self.instance,"response_id":request.response_id,
            "target_math":MATH_VERSION,"checkpoint_revision":"f9eac06cf022cfd3dc2e8ed423922466b2adcd87",
            "seed":request.sampling.seed, "sampling":sampling_parameters(&request.sampling,request.proposed),
            "prompt_ids_sha256":request.prompt_hash,"k":k,"tiled_prefill":self.tiled_prefill,
            "arithmetic":self.arithmetic,"dfly2_arithmetic":self.draft_arithmetic,
            "prefill_output_ids":[first],"prefill_proposal_count":request.prefill_proposal_count,
            "output_ids":request.outputs,"expert_scope":"request","rounds":request.rounds,
            "routing_capture_in_timing":self.experts,"timing_scope":"wall from prepare through commit and next proposal, including enabled capture",
            "nvtx_enabled":nvtx_enabled,"nvtx_clock":nvtx_enabled.then_some("profiler_capture"),
            "residency":{"clock":"monotonic_ns_since_trace_open","slot":request.slot,"prompt_tokens":request.prompt_tokens,"start_ns":start_ns,"end_ns":self.nanos()}});
        serde_json::to_writer(&mut self.file, &record).map_err(|e| e.to_string())?;
        self.file
            .write_all(b"\n")
            .and_then(|()| self.file.flush())
            .map_err(|e| e.to_string())
    }
}

impl RequestTrace {
    pub fn prefilled(&mut self, token: i32, ns: u64) {
        self.prefill = Some((token, ns));
        self.outputs.push(token);
    }

    pub fn round(
        &mut self,
        width: usize,
        drafts: &[i32],
        accepted: usize,
        outcome: &MtpRoundOutcome,
        timing: &RoundTiming,
        experts: Option<Vec<Vec<u16>>>,
    ) {
        let index = self.rounds.len();
        let (ms, group) = match timing {
            RoundTiming::Single(elapsed) => (Some(elapsed), None),
            RoundTiming::Paired(group) => (None, Some(group)),
        };
        let mut round = json!({"index":index,"round_id":format!("{}/{}",self.response_id,index),
            "verify_rows":width,"proposed_ids":drafts,"accepted":accepted,"emitted_ids":outcome.emitted,
            "next_proposal_count":outcome.next_drafts.len(),
            "elapsed_ms":ms,"group_timing":group});
        if let Some(experts) = experts {
            round["expert_ids_by_layer"] = json!(experts);
        }
        self.rounds.push(round);
        self.outputs.extend_from_slice(&outcome.emitted);
    }
}
