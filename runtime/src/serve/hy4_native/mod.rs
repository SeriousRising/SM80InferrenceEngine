//! Checked admission and OpenAI serving for the pinned two-rank Hy4 resident target.
mod backend;
mod config;
mod nvtx;
mod trace;
pub(super) use trace::response_id;
#[cfg(test)]
mod tests;

use super::engine::{BatchedEngine, BatchedScheduler, check_context, mtp_context_reserve};
use super::http::{MAX_BODY_BYTES, fit_max_tokens, spawn_worker_batched_with_contexts};
use super::openai::parse_chat_request_with_format;
use super::{Hy4Tokenizer, Server, Tokenizer};
use crate::execution_package::ExecutionPackage;
use crate::executor::hy4::{DEFAULT_SPLIT, EOS};
use crate::executor::hy4_resident::{HeadRows, ResidentTarget};
use crate::executor::sample::Sampling;
use crate::host_tensors::MappedFile;
use crate::hy4_cache::{CacheIo, CacheLayout, CacheStore, Committed, CopyOp, TargetPlan, Ticket};
use crate::hy4_dfly::{DflyKernelPack, DflyModel, DraftBlock, ResidentDfly, SLOTS};
use backend::{Backend, Target, validate_ids};
use config::Options;
use serde_json::{Value, json};
use std::io::Read;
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
        enter: impl FnMut(Ticket, usize) -> G,
    ) -> Result<Vec<f32>, String> {
        self.target.forward_scoped(plan, head, enter)
    }
    fn forward_pair<G>(
        &mut self,
        a: &TargetPlan<'_>,
        b: &TargetPlan<'_>,
        head: HeadRows,
        enter: impl FnMut(Ticket, usize) -> G,
    ) -> Result<[Vec<f32>; 2], String> {
        self.target.forward_pair_scoped(a, b, head, enter)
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
    fn has_drafter(&self) -> bool {
        self.draft.is_some()
    }
    fn propose(
        &mut self,
        past: &Committed<'_>,
        anchor: i32,
        sampling: Sampling,
    ) -> Result<DraftBlock, String> {
        self.draft.as_ref().ok_or("DFly2 is disabled")?.propose(
            &self.target,
            past,
            anchor,
            sampling,
        )
    }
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
        json!({"prompt_tokens":ids.len(),"max_tokens":budget,"stream":req.stream,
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
    let mut options = Options::parse(args)?;
    let nvtx = options.nvtx.then(nvtx::Nvtx::load).transpose()?;
    let arithmetic = options.arithmetic();
    let draft_arithmetic = options.draft.as_ref().map(config::DraftConfig::arithmetic);
    let p = options.profile;
    let layout = CacheLayout::new(p.context, p.slots, options.prefixes, options.prefill_chunk)
        .map_err(|e| e.to_string())?;
    // The dry run sizes target workspaces for the two 74-SM CMP 170HX cards on VM131.
    let memory = options
        .resident
        .as_ref()
        .map(|config| config.memory_plan(&layout, [74, 74]))
        .transpose()?;
    let (draft_memory, draft_pack) = if let Some(draft) = &options.draft {
        let source = &draft.source;
        let mapped = MappedFile::open(&source.package).map_err(|e| e.to_string())?;
        let checked =
            ExecutionPackage::parse_with_manifest_sha256(mapped.bytes(), &source.manifest_sha256)
                .and_then(ExecutionPackage::validate)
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
            Ok(json!({"steady_bytes_per_rank":[steady0,steady1],"startup_peak_bytes_per_rank":[peak0,peak1],
                "excludes":["driver_and_blas_internal_allocations"]}))
        })
        .transpose()?;
    let mut tokenizer = options
        .tokenizer
        .as_deref()
        .map(Hy4Tokenizer::load)
        .transpose()?;
    let request = match (&options.request, &mut tokenizer) {
        (Some(path), Some(tok)) => Some(validate_request(&options, tok, path)?),
        _ => None,
    };
    let mut plan = json!({
        "mode":if options.execute {"execute"} else {"dry_run"}, "target":"hy4_resident",
        "profile":p.name, "max_context":p.context,"slots":p.slots,"max_batch":p.batch,
        "pp_split":DEFAULT_SPLIT,"devices":options.devices,"prefill_chunk":options.prefill_chunk,
        "experimental_tiled_prefill":options.tiled_prefill,"arithmetic":arithmetic,
        "dfly2_arithmetic":draft_arithmetic,
        "target_math":crate::executor::hy4_resident::MATH_VERSION,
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
        "paired_decode_dispatch":options.pipeline,"fused_multi_request_batch":false,"hardware_qualification":"unverified"
    });
    if let Some(request) = request {
        plan["request"] = request;
    }
    println!("{plan}");
    if !options.execute {
        return Ok(());
    }
    let instance = match options.serve.hy4_instance_id.take() {
        Some(id) => id,
        None => trace::process_id()?,
    };
    options.serve.hy4_instance_id = Some(instance.clone());
    let config = options.resident.ok_or("missing target packages")?;
    let tokenizer = tokenizer.ok_or("missing pinned tokenizer")?;
    let worker = spawn_worker_batched_with_contexts(false, move |contexts| {
        let ctx = contexts.sm80_pair(options.devices)?;
        let target = ResidentTarget::load_with_draft(ctx, &config, &layout, draft_bytes)?;
        let draft = if let Some(draft) = options.draft {
            let source = &draft.source;
            let model =
                DflyModel::load(&source.package, &source.manifest_sha256, &config.checkpoint)?;
            let (ctx1, stream, _, _, _) = target.rank1_device();
            Some(ResidentDfly::load_with_backend(
                &model,
                ctx1,
                stream,
                draft_pack
                    .as_ref()
                    .ok_or("missing verified DFly2 kernel pack")?,
                draft.backend(),
            )?)
        } else {
            None
        };
        let available = target.cache_bytes();
        let cache = CacheStore::new(layout, available).map_err(|e| e.to_string())?;
        let trace = options
            .trace
            .as_deref()
            .map(|p| {
                trace::Trace::open(
                    p,
                    instance.clone(),
                    options.experts,
                    options.tiled_prefill,
                    arithmetic,
                    draft_arithmetic,
                )
            })
            .transpose()?;
        let device = Device { target, draft };
        let engine = if let Some(api) = nvtx {
            let ranges = nvtx::RequestRanges::new(api, instance, options.devices, p.slots);
            let backend = Backend::new(
                device,
                cache,
                options.prefixes,
                options.pipeline,
                trace,
                ranges,
            );
            scheduler(backend, p, options.prefill_chunk)
        } else {
            let backend =
                Backend::new(device, cache, options.prefixes, options.pipeline, trace, ());
            scheduler(backend, p, options.prefill_chunk)
        };
        Ok((engine, Box::new(tokenizer.clone()), Box::new(tokenizer)))
    })?;
    let server =
        Server::start(options.listen, options.serve, &worker).map_err(|e| e.to_string())?;
    println!("Hy4 resident worker listening on http://{}", server.address);
    std::future::pending::<()>().await;
    Ok(())
}
