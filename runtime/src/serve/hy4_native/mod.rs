//! Checked admission and OpenAI serving for the pinned two-rank Hy4 resident target.
mod backend;
mod config;
#[cfg(test)]
mod coarse_tests;
mod nvtx;
mod trace;
pub(super) use trace::response_id;
#[cfg(test)]
mod tests;

use super::engine::{BatchedEngine, BatchedScheduler, check_context, mtp_context_reserve};
use super::http::{
    MAX_BODY_BYTES, WorkerHandle, fit_max_tokens, spawn_worker_batched_with_contexts,
};
use super::openai::parse_chat_request_with_format;
use super::{Hy4Tokenizer, Server, Tokenizer};
use crate::execution_package::hy4::ReferencePackage;
use crate::executor::hy4::{EOS, RopePhaseCache};
use crate::executor::hy4_resident::{HeadRows, PairedForward, PrefillHandoff, ResidentTarget};
use crate::executor::sample::Sampling;
use crate::host_tensors::MappedFile;
use crate::hy4_cache::{CacheIo, CacheLayout, CacheStore, Committed, CopyOp, TargetPlan, Ticket};
use crate::hy4_dfly::{DflyKernelPack, DflyModel, DraftBlock, ResidentDfly, SLOTS};
use crate::hy4_startup::{self as startup, Observer, Receipt};
use backend::{Backend, Target, validate_ids};
use config::Options;
use serde_json::{Value, json};
use std::io::Read;

const PROFILE_DEVICE_BYTES: u64 = 64 << 30;
const PROFILE_HOST_BYTES: u64 = 104 << 30;

fn check_host_budget(required: u64, available: u64) -> Result<(), String> {
    if required > available {
        return Err(format!("Hy4 needs {required} host bytes, {available} available"));
    }
    Ok(())
}

fn available_host_bytes() -> Result<u64, String> {
    std::fs::read_to_string("/proc/meminfo")
        .map_err(|e| format!("cannot read Hy4 host memory availability: {e}"))?
        .lines()
        .find_map(|line| line.strip_prefix("MemAvailable:"))
        .and_then(|line| line.split_whitespace().next()?.parse::<u64>().ok())
        .and_then(|kib| kib.checked_mul(1024))
        .ok_or_else(|| "cannot determine Hy4 host memory availability".into())
}
use std::path::Path;

struct Device<'ctx> {
    draft: Option<ResidentDfly<'ctx>>,
    target: ResidentTarget<'ctx>,
}

impl CacheIo for Device<'_> {
    fn copy(&mut self, operations: &[CopyOp]) -> Result<(), String> {
        self.target.copy(operations)
    }
}

impl Target for Device<'_> {
    fn forward<G>(
        &mut self,
        plan: &TargetPlan<'_>,
        head: HeadRows,
        independent_q1: bool,
        enter: impl FnMut(Ticket, usize) -> G,
    ) -> Result<Vec<f32>, String> {
        if independent_q1 {
            return self.target.forward_independent_q1_scoped(plan, head, enter);
        }
        self.target.forward_scoped(plan, head, enter)
    }
    fn forward_argmax<G>(
        &mut self,
        plan: &TargetPlan<'_>,
        head: HeadRows,
        enter: impl FnMut(Ticket, usize) -> G,
    ) -> Result<Option<Vec<i32>>, String> {
        self.target.forward_argmax_scoped(plan, head, enter)
    }
    fn supports_fast_batch(&self) -> bool {
        self.target.supports_fast_batch()
    }
    fn forward_batch(
        &mut self,
        plans: &[&TargetPlan<'_>],
        greedy_argmax: bool,
    ) -> Result<crate::executor::hy4_resident::BatchHeadOut, String> {
        self.target.forward_batch_out(plans, greedy_argmax)
    }
    fn forward_batch_pair(
        &mut self,
        group_a: &[&TargetPlan<'_>],
        group_b: &[&TargetPlan<'_>],
        greedy_a: bool,
        greedy_b: bool,
    ) -> Result<[crate::executor::hy4_resident::BatchHeadOut; 2], String> {
        self.target
            .forward_batch_pair_out(group_a, group_b, greedy_a, greedy_b)
    }
    fn forward_batch_pair_begin(
        &mut self,
        group_a: &[&TargetPlan<'_>],
        group_b: &[&TargetPlan<'_>],
        greedy_a: bool,
        _greedy_b: bool,
    ) -> Result<backend::BatchPairBegin, String> {
        Ok(backend::BatchPairBegin::GroupBInflight(
            self.target
                .forward_batch_pair_begin(group_a, group_b, greedy_a)?,
        ))
    }
    fn forward_batch_pair_finish(
        &mut self,
        group_b_rows: &[usize],
        greedy_b: bool,
    ) -> Result<crate::executor::hy4_resident::BatchHeadOut, String> {
        self.target
            .forward_batch_pair_finish(group_b_rows, greedy_b)
    }
    fn supports_decode_pipeline(&self) -> bool {
        self.target.supports_fast_batch()
    }
    fn forward_batch_rank0_async(&mut self, plans: &[&TargetPlan<'_>]) -> Result<(), String> {
        self.target.forward_batch_rank0_async(plans)
    }
    fn forward_batch_handoff_and_rank1_async(
        &mut self,
        plans: &[&TargetPlan<'_>],
    ) -> Result<(), String> {
        self.target.forward_batch_handoff_and_rank1_async(plans)
    }
    fn forward_batch_rank1_head(
        &mut self,
        row_counts: &[usize],
        greedy: bool,
    ) -> Result<crate::executor::hy4_resident::BatchHeadOut, String> {
        self.target.forward_batch_rank1_head(row_counts, greedy)
    }
    fn supports_batched_prefill(&self) -> bool {
        self.target.supports_fast_batch() && !disable_w15_prefill()
    }
    fn forward_batch_rank1_last_head(
        &mut self,
        row_counts: &[usize],
        want_head: &[bool],
        greedy: bool,
    ) -> Result<crate::executor::hy4_resident::BatchHeadOut, String> {
        self.target
            .forward_batch_rank1_last_head(row_counts, want_head, greedy)
    }
    fn supports_single_terminal_prefill(&self) -> bool {
        self.target.supports_fast_batch()
    }
    fn prefill_single_terminal(
        &mut self,
        plan: &TargetPlan<'_>,
        greedy: bool,
    ) -> Result<Result<i32, Vec<f32>>, String> {
        self.target.forward_prefill_single_terminal(plan, greedy)
    }
    fn prefill_rank0_async(&mut self, plan: &TargetPlan<'_>) -> Result<(), String> {
        self.target.prefill_rank0_async(plan)
    }
    fn prefill_handoff_async(&mut self, rows: usize) -> Result<(), String> {
        self.target.prefill_handoff_async(rows)
    }
    fn prefill_prepare_rank1_engrams(&mut self, plan: &TargetPlan<'_>) -> Result<(), String> {
        self.target.prepare_rank1_engrams_for_plan(plan)
    }
    fn prefill_handoff_finish(&mut self, rows: usize) -> Result<(), String> {
        self.target.prefill_handoff_finish(rows)
    }
    fn prefill_rank1_async(&mut self, plan: &TargetPlan<'_>) -> Result<(), String> {
        self.target.prefill_rank1_async(plan)
    }
    fn prefill_rank1_drain(
        &mut self,
        plan: &TargetPlan<'_>,
        head: HeadRows,
    ) -> Result<Vec<f32>, String> {
        self.target.prefill_rank1_drain(plan, head)
    }
    fn drain_streams(&mut self) -> Result<(), String> {
        self.target.drain_streams()
    }
    fn forward_prefill<G>(
        &mut self,
        plan: &TargetPlan<'_>,
        head: HeadRows,
        enter: impl FnMut(Ticket, usize) -> G,
    ) -> Result<(Vec<f32>, Option<PrefillHandoff>), String> {
        self.target.forward_prefill_scoped(plan, head, enter)
    }
    fn forward_pair<G>(
        &mut self,
        a: &TargetPlan<'_>,
        b: &TargetPlan<'_>,
        head: HeadRows,
        independent_q1: bool,
        enter: impl FnMut(Ticket, usize) -> G,
    ) -> Result<([Vec<f32>; 2], [[usize; 2]; 2]), String> {
        if independent_q1 {
            return self.target.forward_independent_q1_pair_scoped(a, b, head, enter)
                .map(|logits| (logits, [[0; 2]; 2]));
        }
        self.target.forward_verify_pair_scoped(a, b, head, enter)
    }
    fn forward_prefill_pair<G>(
        &mut self,
        a: &TargetPlan<'_>,
        b: &TargetPlan<'_>,
        heads: [HeadRows; 2],
        enter: impl FnMut(Ticket, usize) -> G,
    ) -> Result<PairedForward, String> {
        self.target.forward_prefill_pair_scoped(a, b, heads, enter)
    }
    fn copy_scoped<G>(
        &mut self,
        ops: &[CopyOp],
        enter: impl FnMut(usize) -> G,
    ) -> Result<(), String> {
        self.target.copy_scoped(ops, enter)
    }
    fn restored_head(&mut self, past: &Committed<'_>) -> Result<Vec<f32>, String> {
        self.target.head_from_committed(past)
    }
    fn set_routing_trace(&mut self, enabled: bool) {
        self.target.set_routing_trace(enabled);
    }
    fn take_routing_trace(&mut self, ticket: crate::hy4_cache::Ticket) -> Option<Vec<Vec<u16>>> {
        self.target.take_routing_trace(ticket)
    }
    fn last_score_dispatches(&self) -> [crate::executor::hy4_resident::ScoreDispatches; 2] {
        self.target.last_score_dispatches()
    }
    fn last_reuse_dispatches(&self) -> [crate::executor::hy4_resident::ReuseDispatches; 2] {
        self.target.last_reuse_dispatches()
    }

    fn last_ordered_expert_dispatches(&self) -> [usize; 2] {
        self.target.last_ordered_expert_dispatches()
    }
    fn last_pack32_expert_dispatches(&self) -> [usize; 2] {
        self.target.last_pack32_expert_dispatches()
    }
    fn has_drafter(&self) -> bool {
        self.draft.is_some()
    }
    fn propose(
        &mut self,
        past: &Committed<'_>,
        anchor: i32,
        sampling: Sampling,
    ) -> Result<DraftBlock, String> {
        let draft = self.draft.as_ref().ok_or("DFly2 is disabled")?;
        match draft.propose(&self.target, past, anchor, sampling) {
            Err(error) if draft.correction_graph_active() || draft.kv_projection_active() => {
                // Use the target's retirement path before the cache draft lease is released.
                let drained = self.target.drain();
                Err(match drained {
                    Ok(()) => error,
                    Err(fault) => format!("{error}; {fault}"),
                })
            }
            result => result,
        }
    }
}

fn disable_w15_prefill() -> bool {
    std::env::var("HY4_DISABLE_W15_PREFILL")
        .is_ok_and(|v| !v.is_empty() && v != "0" && !v.eq_ignore_ascii_case("false"))
}

fn scheduler<'ctx, P: nvtx::Profiling + 'ctx>(
    backend: Backend<Device<'ctx>, P>,
    profile: config::Profile,
    chunk: usize,
) -> Box<dyn BatchedEngine + 'ctx> {
    Box::new(
        BatchedScheduler::new(backend, profile.batch, chunk, profile.context, vec![EOS])
            .with_resident_slots(profile.slots),
    )
}

fn validate_request(
    options: &Options,
    tokenizer: &mut Hy4Tokenizer,
    path: &Path,
) -> Result<Value, String> {
    let mut body = Vec::new();
    std::fs::File::open(path)
        .and_then(|f| f.take((MAX_BODY_BYTES + 1) as u64).read_to_end(&mut body))
        .map_err(|e| format!("{}: {e}", path.display()))?;
    if body.len() > MAX_BODY_BYTES {
        return Err(format!("chat request exceeds {MAX_BODY_BYTES} bytes"));
    }
    let serve = &options.serve;
    let req = parse_chat_request_with_format(
        &body,
        &serve.model,
        serve.default_max_tokens,
        serve.max_context,
        serve.sampling_policy(),
        serve.thinking,
        serve.reply_format,
    )
    .map_err(|e| e.to_string())?;
    if req
        .start_group
        .as_ref()
        .is_some_and(|g| g.count > serve.admission_slots())
    {
        return Err(format!(
            "start group exceeds the profile's {} live slots",
            serve.admission_slots()
        ));
    }
    let ids = tokenizer
        .encode_chat(&req.messages, &req.tools, req.chat_template_kwargs.as_ref())
        .map_err(|e| e.to_string())?;
    validate_ids(&ids).map_err(|e| e.to_string())?;
    let drafts = if options.draft.is_some() { SLOTS } else { 0 };
    let budget = fit_max_tokens(req.max_tokens, |n| {
        check_context(
            ids.len(),
            n,
            mtp_context_reserve(n, drafts),
            serve.max_context,
        )
    })
    .map_err(|e| e.to_string())?;
    Ok(
        json!({"prompt_tokens":ids.len(),"prompt_ids_sha256":trace::prompt_ids_sha256(&ids),"max_tokens":budget,"stream":req.stream,
        "reasoning":req.thinking,"sampling":if req.sampling.is_greedy() {"greedy"} else {"sampled"},
        "sampling_parameters":trace::sampling_parameters(&req.sampling, drafts > 0 && budget > 1),
        "declared_tools":req.tools.len(),"generation_executed":false}),
    )
}

pub async fn run(args: Vec<String>) -> Result<(), String> {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        println!("{}", config::USAGE);
        return Ok(());
    }
    let options = Options::parse(args)?;
    let receipt = options.startup_trace.as_deref().map(|path| {
        let epoch = trace::process_id()?;
        let source = |s: &crate::executor::hy4_resident::RankSource| {
            json!({"path":s.package, "manifest_sha256":s.manifest_sha256})
        };
        let mut identity = json!({
            "entry_point":"sm80-serve hy4", "execute":options.execute,
            "checkpoint_revision":"f9eac06cf022cfd3dc2e8ed423922466b2adcd87",
            "tokenizer_revision":"d88c9dfd96ba4f2e6b92adba0b8e8f1c8696f959",
            "process_epoch":epoch, "instance_id":options.serve.hy4_instance_id.as_ref().unwrap_or(&epoch),
            "profile":options.profile.name, "max_context":options.profile.context,
            "slots":options.profile.slots, "max_batch":options.profile.batch, "devices":options.devices,
            "pp_split":options.split.layer(),
            "arithmetic":options.arithmetic(), "prefill_chunk":options.prefill_chunk,
            "verification_policy":options.verification.name(), "tiled_prefill":options.tiled_prefill,
            "parallel_routed_upload":options.parallel_routed_upload,
            "offset_routed_readers":options.offset_routed_readers,
            "overlap_rank_host_verify":options.overlap_rank_host_verify,
            "nvtx":options.nvtx, "round_trace":options.trace.is_some(), "trace_experts":options.experts,
            "strict_q1":options.strict_q1, "direct_q1_pack":config::direct_q1_pins(options.strict_q1),
            "prefix_cache_entries":options.prefixes, "pipeline":options.pipeline,
            "pp_overlap_prefill":options.overlap_prefill,
            "checkpoint_dir":options.resident.as_ref().map(|c| &c.checkpoint),
            "rope_phase_cache":trace::rope_phase_identity(
                options.resident.as_ref().and_then(|c| c.rope_phase_cache.as_ref()).map(|source| source.sha256.as_str())),
            "packs":options.resident.as_ref().map(|c| &c.packs),
            "rank_packages":options.resident.as_ref().map(|c| c.ranks.each_ref().map(source)),
            "dfly2":options.draft.as_ref().map(|d| json!({"rank":1,"package":source(&d.source),
                "cubin":d.cubin,"cubin_sha256":d.cubin_sha256,"arithmetic":d.arithmetic()})),
            "tokenizer_dir":options.tokenizer,
        });
        if options.coarse_phases.is_some() {
            identity["coarse_phases"] = true.into();
        }
        if let Some((_, every)) = &options.cuda_profile {
            identity["cuda_profile_every"] = every.get().into();
        }
        if let Some(config) = &options.resident
            && config.prefill_dequant_cache_mib != 0
        {
            identity["prefill_dequant_cache_mib"] = config.prefill_dequant_cache_mib.into();
        }
        if let Some(path) = &options.cublaslt_tuning {
            identity["cublaslt_tuning"] = json!(path);
        }
        if let Some(path) = &options.save_cublaslt_tuning {
            identity["save_cublaslt_tuning"] = json!(path);
        }
        options.ordered_prefill.record(&mut identity);
        if let Some(source) = &options.pp_prefill {
            identity["pp_prefill_lossless"] = source.identity(options.prefill_chunk);
        }
        if let Some(source) = &options.index_scores {
            identity["index_scores_v1"] = source.identity();
        }
        if let Some(source) = &options.ordered_ihc {
            identity["ordered_ihc"] = source.identity();
        }
        if let Some(source) = &options.projection_prefill {
            identity["ordered_projection_prefill"] = source.identity();
        }
        if let Some(source) = &options.projection_q1 {
            identity["ordered_projection_q1"] = source.identity();
        }
        if let Some(source) = &options.ordered_head {
            identity["ordered_head_singleton"] = source.identity();
        }
        if let Some(source) = options.draft.as_ref().and_then(|d| d.proposal_head.as_ref()) {
            identity["dfly_proposal_head"] = source.identity();
        }
        if let Some(source) = options.draft.as_ref().and_then(|d| d.kv_projection.as_ref()) {
            identity["dfly_kv_projection"] = source.identity();
        }
        if let Some(graph) = options.draft.as_ref().and_then(config::DraftConfig::correction_graph_identity) {
            identity["dfly_correction_graph"] = graph;
        }
        if let Some(source) = &options.ordered_expert_prefill {
            identity["ordered_expert_prefill"] = source.identity();
        }
        if let Some(source) = &options.pack32_expert {
            identity["ordered_expert_pack32"] = source.identity();
        }
        if let Some(source) = &options.packed_consumer {
            identity["reuse_consume_packed"] = source.identity();
        }
        if let Some(source) = &options.cyclic32 {
            identity["reuse_project_cyclic32"] = source.identity();
        }
        if let Some(source) = &options.q1_expand {
            identity["q1_expand_kv"] = source.identity();
        }
        if options.ordered_prefill == config::OrderedPrefill::ReuseKv {
            identity["packs"] = json!(options.packs);
        }
        Receipt::create(path, identity)
    }).transpose()?;
    let result = start(options, receipt.as_ref().map(|r| r.observer.clone()));
    if let Some(receipt) = receipt {
        let (outcome, detail) = match &result {
            Ok(Some((server, _))) => (
                "listener_ready",
                json!({"address":server.address.to_string()}),
            ),
            Ok(None) => ("dry_run", Value::Null),
            Err(e) => ("failed", json!({"error":e})),
        };
        if let Err(e) = receipt.finish(outcome, detail) {
            if let Err(startup_error) = &result {
                return Err(format!("{startup_error} (writing startup receipt: {e})"));
            }
            return Err(e);
        }
    }
    let Some(_running) = result? else {
        return Ok(());
    };
    std::future::pending::<()>().await;
    Ok(())
}

fn start(
    mut options: Options,
    observer: Option<Observer>,
) -> Result<Option<(Server, WorkerHandle)>, String> {
    let _scope = observer.as_ref().map(|o| o.enter("service"));
    let reuse_kv_prefill = options.ordered_prefill == config::OrderedPrefill::ReuseKv;
    if reuse_kv_prefill {
        let root = options
            .packs
            .as_deref()
            .ok_or("--hy4-reuse-kv-prefill requires --packs DIR")?;
        startup::timed("reuse_prefill_pack_validation", || {
            crate::executor::hy4_resident::validate_reuse_prefill_packs(root)
        })?;
    }
    if options.index_scores.is_some() {
        let root = options.packs.as_deref().ok_or("--hy4-index-scores-v1 requires --packs DIR")?;
        startup::timed("index_score_controls_validation", || {
            crate::executor::hy4_resident::validate_index_score_controls(root)
        })?;
    }
    let nvtx = options.nvtx.then(nvtx::Nvtx::load).transpose()?;
    let arithmetic = options.arithmetic();
    let draft_arithmetic = options.draft.as_ref().map(config::DraftConfig::arithmetic);
    let p = options.profile;
    let layout = CacheLayout::with_split(
        p.context, p.slots, options.prefixes, options.prefill_chunk, options.split,
    )
        .map_err(|e| e.to_string())?;
    let rope_phase_source = options.resident.as_ref().and_then(|config| {
        config.rope_phase_cache.as_ref().map(|source| (config, source))
    });
    if !options.execute && let Some((config, source)) = rope_phase_source {
        startup::timed("rope_phase_cache_authenticate", || {
            RopePhaseCache::open(source, &config.checkpoint)
        })?;
    }
    // The dry run sizes target workspaces for the two 74-SM CMP 170HX cards on VM131.
    let memory = options
        .resident
        .as_ref()
        .map(|config| config.memory_plan_with_prefill_transport(
            &layout, [74, 74], options.ordered_ihc.is_some(), options.pp_prefill.is_some(),
        ))
        .transpose()?;
    let (draft_memory, draft_pack) = if let Some(draft) = &options.draft {
        let _scope = startup::scope("dfly2");
        let _time = startup::span("dfly_preflight");
        let source = &draft.source;
        let mapped = MappedFile::open(&source.package).map_err(|e| e.to_string())?;
        let checked = ReferencePackage::validate_package(mapped.bytes(), &source.manifest_sha256)
            .map_err(|e| e.to_string())?;
        let footprint = DflyModel::memory_plan(&checked)?;
        let pack = DflyKernelPack::open(&draft.cubin, &draft.cubin_sha256)?;
        (Some(footprint), Some(pack))
    } else {
        (None, None)
    };
    let draft_bytes = draft_memory.map_or(0, |d| d.device_bytes);
    let combined_memory = memory
        .map(|[r0, r1]| -> Result<_, String> {
            let (steady0, peak0) = r0.with_draft(0)?;
            let (steady1, peak1) = r1.with_draft(draft_bytes)?;
            for (rank, required) in [peak0, peak1].into_iter().enumerate() {
                if required > PROFILE_DEVICE_BYTES {
                    return Err(format!(
                        "Hy4 rank {rank} needs {required} device bytes, profile budget is {PROFILE_DEVICE_BYTES}"
                    ));
                }
            }
            Ok(json!({"steady_bytes_per_rank":[steady0,steady1],"startup_peak_bytes_per_rank":[peak0,peak1],
                "device_budget_bytes_per_rank":( [PROFILE_DEVICE_BYTES, PROFILE_DEVICE_BYTES] ),
                "excludes":["driver_and_blas_internal_allocations"]}))
        })
        .transpose()?;
    let host_memory = memory.map(|ranks| -> Result<_, String> {
        use crate::executor::hy4_resident::{
            OFFSET_ROUTED_EXTRA_STACK_BYTES, PARALLEL_ROUTED_EXTRA_HOST_BYTES, RANK_HOST_OVERLAP_STACK_BYTES,
        };
        let mapped = ranks.map(|r| r.host_weights);
        let pinned = ranks.map(|r| r.host_pinned);
        let staging = crate::host_tensors::DEVICE_PREVERIFY_MAX_INFLIGHT_BYTES
            + usize::from(options.parallel_routed_upload) * PARALLEL_ROUTED_EXTRA_HOST_BYTES
            + usize::from(options.offset_routed_readers) * OFFSET_ROUTED_EXTRA_STACK_BYTES
            + usize::from(options.overlap_rank_host_verify) * RANK_HOST_OVERLAP_STACK_BYTES;
        let planned = mapped.into_iter().sum::<u64>() + pinned.into_iter().sum::<u64>()
            + staging as u64;
        check_host_budget(planned, PROFILE_HOST_BYTES)?;
        let available = options.execute.then(available_host_bytes).transpose()?;
        if let Some(bytes) = available {
            check_host_budget(planned, bytes)?;
        }
        Ok(json!({
            "mapped_checkpoint_tensor_bytes_per_rank":mapped,
            "pinned_target_rows_and_handoff_bytes_per_rank":pinned,
            "startup_source_staging_bytes":staging, "accounted_bytes":planned,
            "budget_bytes":PROFILE_HOST_BYTES, "observed_available_bytes":available,
            "excludes":["reclaimable_device_weight_file_cache","driver_and_blas",
                "process_and_request_metadata","tokenizer","draft_transients"]
        }))
    }).transpose()?;
    let mut tokenizer = options
        .tokenizer
        .as_deref()
        .map(|dir| {
            let _scope = startup::scope("tokenizer");
            startup::timed("tokenizer_load", || Hy4Tokenizer::load(dir))
        })
        .transpose()?;
    let request = match (&options.request, &mut tokenizer) {
        (Some(path), Some(tok)) => Some(validate_request(&options, tok, path)?),
        _ => None,
    };
    let rank_layer_spans = [0, 1].map(|rank| {
        let span = options.split.span(rank);
        [span.start, span.end]
    });
    if options.fast_decode
        && let Some(packs) = options.packs.as_deref()
    {
        crate::executor::hy4_resident::validate_fast_decode_packs(packs)?;
    }
    let mut plan = json!({
        "mode":if options.execute {"execute"} else {"dry_run"}, "target":"hy4_resident",
        "profile":p.name, "max_context":p.context,"slots":p.slots,"max_batch":p.batch,
        "pp_split":options.split.layer(),"devices":options.devices,"prefill_chunk":options.prefill_chunk,
        "experimental_tiled_prefill":options.tiled_prefill,"arithmetic":arithmetic,
        "strict_q1":options.strict_q1,"direct_q1_pack":config::direct_q1_pins(options.strict_q1),
        "experimental_ordered_prefill":options.ordered_prefill.enabled(),
        "reuse_kv_prefill_packs_checked":reuse_kv_prefill,
        "dfly2_arithmetic":draft_arithmetic,
        "verification_policy":options.verification.name(),
        "max_target_forwards_per_verify_round":if options.verification == config::VerificationPolicy::SerialQ1 { SLOTS+1 } else { 1 },
        "max_rows_per_verify_forward":if matches!(options.verification, config::VerificationPolicy::Batch | config::VerificationPolicy::IndependentQ1) { SLOTS+1 } else { 1 },
        "target_math":crate::executor::hy4_resident::MATH_VERSION,
        "rope_phase_cache":rope_phase_source.map(|(_, source)|
            json!({"sha256":source.sha256,"version":crate::executor::hy4::ROPE_PHASE_CACHE_VERSION,
                "device_bytes_per_rank":crate::executor::hy4::RopePhaseSource::device_bytes(p.context),
                "positions_per_rank":p.context})),
        "prefix_cache_entries":options.prefixes,"cache_arena_bytes_per_rank":layout.device_bytes(),
        "target_manifests_checked":memory.is_some(),
        "target_allocation_plan":memory.map(|ranks| json!({
            "assumed_sms":[74,74], "packed_weight_bytes":ranks.map(|r| r.weights),
            "workspace_bytes":ranks.map(|r| r.workspaces), "peak_bytes":ranks.map(|r| r.peak),
            "excludes":["driver_and_blas_internal_allocations","dfly2_weights_embedding_and_workspaces"]
        })),
        "dfly2_allocation_plan":draft_memory.map(|m| json!({
            "rank":1,"native_weights_bytes":m.native_weights_bytes,"embedding_replica_bytes":m.embedding_bytes,
            "workspace_bytes":m.workspace_bytes,"device_bytes":m.device_bytes
        })),
        "resident_allocation_plan":combined_memory,
        "tokenizer_checked":tokenizer.is_some(),"dfly2_requested":options.draft.is_some(),
        "dfly2_manifest_checked":draft_memory.is_some(),"dfly2_cubin_header_checked":draft_pack.is_some(),
        "dfly2_cubin_abi_checked":draft_pack.is_some(),
        "dfly2_cubin_sha256":draft_pack.as_ref().map(DflyKernelPack::sha256),
        "dfly2_cubin_entries":draft_pack.as_ref().map(DflyKernelPack::entry_count),
        "round_trace_requested":options.trace.is_some(),"expert_capture_requested":options.experts,
        "nvtx_requested":options.nvtx, "nvtx_library_checked":nvtx.is_some(),
        "paired_decode_dispatch":options.pipeline,"fused_multi_request_batch":options.fast_decode,"hardware_qualification":"unverified"
    });
    plan["pp_overlap_prefill"] = json!(options.overlap_prefill);
    plan["fast_decode"] = json!(options.fast_decode);
    plan["paired_prefill_dispatch"] = json!(options.overlap_prefill && p.batch > 1);
    plan["rank_layer_spans"] = json!(rank_layer_spans);
    plan["host_allocation_plan"] = json!(host_memory);
    if options.parallel_routed_upload {
        let extra_stacks = usize::from(options.offset_routed_readers)
            * crate::executor::hy4_resident::OFFSET_ROUTED_EXTRA_STACK_BYTES;
        plan["parallel_routed_upload"] = json!({
            "extra_host_batch_and_stack_bytes":crate::executor::hy4_resident::PARALLEL_ROUTED_EXTRA_HOST_BYTES + extra_stacks,
            "extra_pinned_bytes":0, "extra_device_peak_bytes":0
        });
    }
    plan["offset_routed_readers"] = json!(options.offset_routed_readers);
    if options.overlap_rank_host_verify {
        plan["overlap_rank_host_verify"] = json!({
            "coordinator_stack_bytes":crate::executor::hy4_resident::RANK_HOST_OVERLAP_STACK_BYTES,
            "extra_host_payload_copy_bytes":0,
            "extra_pinned_bytes":0, "extra_device_peak_bytes":0
        });
    }
    if options.coarse_phases.is_some() {
        plan["coarse_phases_requested"] = true.into();
    }
    if let Some((_, every)) = &options.cuda_profile {
        plan["cuda_profile_every"] = every.get().into();
    }
    if let Some(path) = &options.cublaslt_tuning {
        plan["cublaslt_tuning"] = json!(path);
    }
    if let Some(path) = &options.save_cublaslt_tuning {
        plan["save_cublaslt_tuning"] = json!(path);
    }
    if let (Some(config), Some(ranks)) = (&options.resident, memory)
        && config.prefill_dequant_cache_mib != 0
    {
        plan["prefill_dequant_cache"] = json!({
            "capacity_mib_per_rank":config.prefill_dequant_cache_mib,
            "device_bytes_per_rank":ranks.map(|r| r.prefill_dequant_cache_bytes),
            "matrices_per_rank":ranks.map(|r| r.prefill_dequant_cache_matrices),
            "scope":"multirow_prefill",
        });
    }
    options.ordered_prefill.record(&mut plan);
    let pp_prefill_identity = options.pp_prefill.as_ref()
        .map(|source| source.identity(layout.max_stage_rows()));
    if let Some(identity) = &pp_prefill_identity {
        plan["pp_prefill_lossless"] = identity.clone();
    }
    let index_scores_identity = options.index_scores.as_ref().map(|s| s.identity());
    if let Some(identity) = &index_scores_identity {
        plan["index_scores_v1"] = identity.clone();
    }
    let ihc_identity = options.ordered_ihc.as_ref().map(|s| s.identity());
    if let Some(identity) = &ihc_identity {
        plan["ordered_ihc"] = identity.clone();
    }
    let projection_identity = options.projection_prefill.as_ref().map(|s| s.identity());
    let projection_q1_identity = options.projection_q1.as_ref().map(|s| s.identity());
    let head_identity = options.ordered_head.as_ref().map(|s| s.identity());
    let proposal_head_identity = options.draft.as_ref()
        .and_then(|d| d.proposal_head.as_ref()).map(|s| s.identity());
    let draft_kv_identity = options.draft.as_ref()
        .and_then(|d| d.kv_projection.as_ref()).map(|s| s.identity());
    let graph_identity = options.draft.as_ref().and_then(config::DraftConfig::correction_graph_identity);
    let expansion_identity = options.q1_expand.as_ref().map(|s| s.identity());
    let expert_identity = options.ordered_expert_prefill.as_ref().map(|s| s.identity());
    let pack32_identity = options.pack32_expert.as_ref().map(|s| s.identity());
    let cyclic32_identity = options.cyclic32.as_ref().map(|s| s.identity());
    let packed_identity = options.packed_consumer.as_ref().map(|s| s.identity());
    if let Some(identity) = &projection_identity {
        plan["ordered_projection_prefill"] = identity.clone();
    }
    if let Some(identity) = &projection_q1_identity {
        plan["ordered_projection_q1"] = identity.clone();
    }
    if let Some(identity) = &head_identity {
        plan["ordered_head_singleton"] = identity.clone();
    }
    if let Some(identity) = &proposal_head_identity {
        plan["dfly_proposal_head"] = identity.clone();
    }
    if let Some(identity) = &draft_kv_identity {
        plan["dfly_kv_projection"] = identity.clone();
    }
    if let Some(graph) = &graph_identity {
        plan["dfly_correction_graph"] = graph.clone();
    }
    if let Some(identity) = &expert_identity {
        plan["ordered_expert_prefill"] = identity.clone();
    }
    if let Some(identity) = &pack32_identity {
        plan["ordered_expert_pack32"] = identity.clone();
    }
    if let Some(identity) = &packed_identity {
        plan["reuse_consume_packed"] = identity.clone();
    }
    if let Some(identity) = &cyclic32_identity {
        plan["reuse_project_cyclic32"] = identity.clone();
    }
    if let Some(identity) = &expansion_identity {
        plan["q1_expand_kv"] = identity.clone();
    }
    if let Some(request) = request {
        plan["request"] = request;
    }
    println!("{plan}");
    if !options.execute {
        return Ok(None);
    }
    let instance = match options.serve.hy4_instance_id.take() {
        Some(id) => id,
        None => trace::process_id()?,
    };
    options.serve.hy4_instance_id = Some(instance.clone());
    let config = options.resident.ok_or("missing target packages")?;
    let tokenizer = tokenizer.ok_or("missing pinned tokenizer")?;
    let handshake = startup::span("worker_start_through_ready_handshake");
    let worker = spawn_worker_batched_with_contexts(false, move |contexts| {
        let _worker = observer.as_ref().map(|o| o.enter("worker"));
        let embed_sha256: Option<crate::execution_package::Sha256> =
            if options.draft.is_some() {
                let mapped0 = crate::host_tensors::MappedFile::open(&config.ranks[0].package)
                    .map_err(|e| e.to_string())?;
                let val0 = crate::execution_package::hy4::ReferencePackage::validate_manifest_only(
                    mapped0.bytes(),
                    &config.ranks[0].manifest_sha256,
                )
                .map_err(|e| e.to_string())?;
                let sha = val0
                    .manifest()
                    .host_tensors
                    .iter()
                    .find(|t| t.name == "model.embed_tokens.weight")
                    .ok_or("missing model.embed_tokens.weight in rank0 manifest")?
                    .sha256;
                Some(sha)
            } else {
                None
            };
        let can_parallel_ranks = options.cuda_profile.is_none()
            && options.coarse_phases.is_none()
            && options.projection_prefill.is_none()
            && options.projection_q1.is_none()
            && options.q1_expand.is_none()
            && options.ordered_expert_prefill.is_none()
            && options.ordered_head.is_none()
            && options.ordered_ihc.is_none()
            && options.index_scores.is_none()
            && options.pp_prefill.is_none()
            && options.pack32_expert.is_none()
            && options.cyclic32.is_none()
            && options.packed_consumer.is_none()
            && config.parallel_routed_upload
            && config.overlap_rank_host_verify
            && options.devices[0] != options.devices[1];

        let (cuda_profile, mut target, preloaded_draft_model) = if can_parallel_ranks {
            let [slot0, slot1] = contexts.slots_mut();
            let (target, preloaded_draft_model) = std::thread::scope(|scope| {
                let dfly_worker = options.draft.as_ref().map(|draft| {
                    let observer = startup::observer();
                    let source = &draft.source;
                    let checkpoint = &config.checkpoint;
                    let embed_sha = embed_sha256.expect("embed_sha256 parsed for draft");
                    scope.spawn(move || {
                        let _scope = observer.as_ref().map(|o| o.enter("dfly2"));
                        startup::timed("dfly_model_open", || {
                            DflyModel::load_ranges_verified(
                                &source.package,
                                &source.manifest_sha256,
                                checkpoint,
                                &embed_sha,
                                None,
                            )
                        })
                    })
                });
                let target_res = startup::timed("resident_target_load", || {
                    ResidentTarget::load_resident_parallel(
                        slot0,
                        slot1,
                        options.devices,
                        &config,
                        &layout,
                        draft_bytes,
                    )
                });
                let draft_res = dfly_worker.map(|h| {
                    h.join()
                        .map_err(|_| "DFly2 model authentication worker panicked".to_owned())?
                });
                let (_ctx, target) = target_res?;
                let model = draft_res.transpose()?;
                Ok::<_, String>((target, model))
            })?;
            (None, target, preloaded_draft_model)
        } else {
            let ctx = startup::timed("cuda_context_pair", || contexts.sm80_pair(options.devices))?;
            let cuda_profile = options
                .cuda_profile
                .as_ref()
                .map(|(path, every)| (path, Some(*every)))
                .or_else(|| options.coarse_phases.as_ref().map(|path| (path, None)))
                .map(|(path, every)| {
                    crate::cuda::profile::Session::prepare(
                        path, every, &instance, ctx,
                        &[
                            ("ordered_projection_prefill", projection_identity.as_ref()),
                            ("ordered_projection_q1", projection_q1_identity.as_ref()),
                            ("q1_expand_kv", expansion_identity.as_ref()),
                            ("ordered_head_singleton", head_identity.as_ref()),
                            ("dfly_proposal_head", proposal_head_identity.as_ref()),
                            ("dfly_kv_projection", draft_kv_identity.as_ref()),
                            ("dfly_correction_graph", graph_identity.as_ref()),
                            ("ordered_ihc", ihc_identity.as_ref()),
                            ("index_scores_v1", index_scores_identity.as_ref()),
                            ("pp_prefill_lossless", pp_prefill_identity.as_ref()),
                        ],
                    )
                })
                .transpose()?;
            let (target, preloaded_draft_model) = std::thread::scope(|scope| {
                let dfly_worker = options.draft.as_ref().map(|draft| {
                    let observer = startup::observer();
                    let source = &draft.source;
                    let checkpoint = &config.checkpoint;
                    let embed_sha = embed_sha256;
                    scope.spawn(move || {
                        let _scope = observer.as_ref().map(|o| o.enter("dfly2"));
                        startup::timed("dfly_model_open", || {
                            if let Some(ref embed_sha) = embed_sha {
                                DflyModel::load_ranges_verified(
                                    &source.package,
                                    &source.manifest_sha256,
                                    checkpoint,
                                    embed_sha,
                                    None,
                                )
                            } else {
                                DflyModel::load(
                                    &source.package,
                                    &source.manifest_sha256,
                                    checkpoint,
                                )
                            }
                        })
                    })
                });
                let target_res = startup::timed("resident_target_load", || {
                    ResidentTarget::load_with_experiments(
                        ctx, &config, &layout, draft_bytes, options.projection_prefill.as_ref(),
                        options.projection_q1.as_ref(), options.q1_expand.as_ref(),
                        options.ordered_expert_prefill.as_ref(),
                        options.ordered_head.as_ref(),
                        options.ordered_ihc.as_ref(),
                        options.index_scores.as_ref(),
                        options.pp_prefill.as_ref(),
                        options.pack32_expert.as_ref(),
                        options.cyclic32.as_ref(),
                        options.packed_consumer.as_ref(),
                    )
                });
                // Always join the background DFly2 loader before leaving the scope.
                let draft_res = dfly_worker.map(|h| {
                    h.join()
                        .map_err(|_| "DFly2 model authentication worker panicked".to_owned())?
                });
                let target = target_res?;
                let model = draft_res.transpose()?;
                Ok::<_, String>((target, model))
            })?;
            (cuda_profile, target, preloaded_draft_model)
        };
        if let Some(path) = options.cublaslt_tuning.as_deref() {
            startup::timed("cublaslt_tuning_load", || {
                target.load_cublaslt_tuning(path)
            })?;
        }
        if let Some(path) = options.save_cublaslt_tuning.as_deref() {
            startup::timed("cublaslt_autotune_save", || {
                target.autotune_and_save_cublaslt_tuning(path)
            })?;
        }
        let draft = if let Some(draft) = options.draft {
            let _scope = startup::scope("dfly2");
            let _time = startup::span("dfly_load");
            let model = preloaded_draft_model
                .ok_or_else(|| "missing preloaded DFly2 model".to_owned())?;
            let (ctx1, stream, _, _, _) = target.rank1_device();
            let mut resident = startup::timed("dfly_resident_load", || {
                ResidentDfly::load_with_projections(
                    &model,
                    ctx1,
                    stream,
                    draft_pack
                        .as_ref()
                        .ok_or("missing verified DFly2 kernel pack")?,
                    draft.backend(),
                    draft.proposal_head.as_ref(),
                    draft.kv_projection.as_ref(),
                )
            })?;
            if config.fast_decode
                && draft.backend() == crate::executor::hy4::Backend::Cuda
            {
                let mapped_r1 = crate::host_tensors::MappedFile::open(&config.ranks[1].package)
                    .map_err(|e| e.to_string())?;
                let validated_r1 = crate::execution_package::hy4::ReferencePackage::validate_package(
                    mapped_r1.bytes(),
                    &config.ranks[1].manifest_sha256,
                )
                .map_err(|e| e.to_string())?;
                let w8_head = validated_r1
                    .tensor("lm_head.sm80_w8a16_q")
                    .zip(validated_r1.tensor("lm_head.sm80_w8a16_scale"))
                    .map(|((_, q), (_, s))| (q, s));
                let active = startup::timed("dfly_fast_load", || {
                    resident.install_fast_dfly(
                        stream,
                        &config.packs,
                        w8_head,
                        draft.vocab_ids.as_deref(),
                    )
                })?;
                eprintln!(
                    "Hy4 DFly fast absorbed MLA active={active} w8_head={} draft_vocab={}",
                    w8_head.is_some(),
                    resident.draft_vocab_size(),
                );
            }
            if draft.correction_graph {
                let active = startup::timed("dfly_correction_graph_prepare", || {
                    resident.prepare_correction_graph(stream)
                })?;
                eprintln!("Hy4 DFly correction graph active={active}");
            }
            Some(resident)
        } else {
            None
        };
        let available = target.cache_bytes();
        let cache = CacheStore::new(layout, available).map_err(|e| e.to_string())?;
        let graph_state = graph_identity.map(|id| {
            (id, draft.as_ref().is_some_and(|model| model.correction_graph_active()))
        });
        let trace = options
            .trace
            .as_deref()
            .map(|p| {
                trace::Trace::open(
                    p,
                    instance.clone(),
                    options.experts,
                    options.tiled_prefill,
                    options.ordered_prefill,
                    options.strict_q1,
                    arithmetic,
                    draft_arithmetic,
                    config.rope_phase_cache.as_ref().map(|source| source.sha256.clone()),
                    options.split,
                ).map(|trace| trace.with_experiment_packs(
                    projection_identity, projection_q1_identity, expansion_identity, expert_identity,
                    head_identity, ihc_identity,
                ).with_dfly_proposal_head(proposal_head_identity).with_draft_kv_projection(draft_kv_identity)
                    .with_correction_graph(graph_state)
                    .with_index_scores(index_scores_identity).with_pack32_expert(pack32_identity)
                    .with_reuse_selection(cyclic32_identity, packed_identity))
            })
            .transpose()?;
        if config.parallel_routed_upload || config.overlap_rank_host_verify {
            startup::timed("rank_file_identity_recheck", || {
                target.verify_startup_sources()
            })?;
        }
        let cuda_profile = cuda_profile
            .map(crate::cuda::profile::Session::activate)
            .transpose()?;
        let device = Device { target, draft };
        let engine = if nvtx.is_some() || cuda_profile.is_some() {
            let ranges = nvtx::RequestRanges::new(
                nvtx,
                instance,
                options.devices,
                p.slots,
                options.ordered_prefill,
            )
            .with_cuda(cuda_profile);
            let backend = Backend::new(
                device,
                cache,
                options.prefixes,
                options.pipeline,
                options.verification,
                trace,
                ranges,
            ).with_overlap_prefill(options.overlap_prefill);
            scheduler(backend, p, options.prefill_chunk)
        } else {
            let backend = Backend::new(
                device,
                cache,
                options.prefixes,
                options.pipeline,
                options.verification,
                trace,
                (),
            ).with_overlap_prefill(options.overlap_prefill);
            scheduler(backend, p, options.prefill_chunk)
        };
        Ok((engine, Box::new(tokenizer.clone()), Box::new(tokenizer)))
    })?;
    drop(handshake);
    let server = startup::timed("listener_bind_and_spawn", || {
        Server::start(options.listen, options.serve, &worker)
    })
    .map_err(|e| e.to_string())?;
    println!("Hy4 resident worker listening on http://{}", server.address);
    Ok(Some((server, worker)))
}
