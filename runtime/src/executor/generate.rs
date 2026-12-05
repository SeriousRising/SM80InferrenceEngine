use crate::ple::advance_ngram_context_2;
use std::sync::mpsc::{Receiver, Sender};
use std::time::Instant;

use crate::ple::{PlePrefetcher, PrefetchRequest};

use super::mtp::{
    Accepted, BatchedMtpDrafter, DraftBatchInput, DraftNextInput, ForcedRows, MtpDrafter,
    PreparedMtpEmbeds, PreparedSingleMtpEmbed, TargetMulti, forced_accept, forced_rows_of,
    greedy_accept,
};
use super::{
    DecodeRequest, ExecutorError, Layer0Executor, OverlapPeerCopy, PeerPayloadHandle,
    QwenModelSpec, Request, StepTiming,
};

/// `cuDeviceCanAccessPeer` result for the two PP devices, both directions.
/// Directions are independent on asymmetric PCIe topologies; the peer
/// payload path requires both (the destination context must map the
/// source allocation, and enabling is done in both directions at setup).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PeerAccess {
    pub rank0_to_rank1: bool,
    pub rank1_to_rank0: bool,
}

impl PeerAccess {
    pub fn both(self) -> bool {
        self.rank0_to_rank1 && self.rank1_to_rank0
    }
}

/// How the `[T,10240]` PP payload moves from rank 0 to rank 1 each step.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum PpPayloadMode {
    /// Rank-0 payload D2H into pinned host memory, rank-1 staging H2D.
    #[default]
    Host,
    /// `cuMemcpyPeerAsync` straight into rank 1's input buffer; identical
    /// bytes, no host staging or payload download.
    Peer,
}

impl PpPayloadMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Host => "host",
            Self::Peer => "peer",
        }
    }
}

/// Operator request for the peer payload path (`--pp-peer`).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum PpPeerRequest {
    /// Peer when the probe and enable succeed, pinned host otherwise.
    #[default]
    Auto,
    /// Peer or fail: a false probe or a failed enable is an error.
    On,
    /// Always pinned host (the A/B baseline).
    Off,
}

impl PpPeerRequest {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::On => "on",
            Self::Off => "off",
        }
    }
}

/// Setup-time payload-mode selection. `Ok(Host)` with `Auto` is the
/// fallback the caller logs; only an explicit `On` request fails.
pub fn select_payload_mode(
    request: PpPeerRequest,
    probe: Option<PeerAccess>,
) -> Result<PpPayloadMode, ExecutorError> {
    match request {
        PpPeerRequest::Off => Ok(PpPayloadMode::Host),
        PpPeerRequest::Auto => Ok(if probe.is_some_and(PeerAccess::both) {
            PpPayloadMode::Peer
        } else {
            PpPayloadMode::Host
        }),
        PpPeerRequest::On => match probe {
            Some(access) if access.both() => Ok(PpPayloadMode::Peer),
            Some(access) => Err(ExecutorError::InvalidBatch(format!(
                "--pp-peer on but cuDeviceCanAccessPeer is rank0->rank1={} rank1->rank0={}",
                access.rank0_to_rank1, access.rank1_to_rank0
            ))),
            None => Err(ExecutorError::InvalidBatch(
                "--pp-peer on but the peer-access probe failed".to_owned(),
            )),
        },
    }
}

#[derive(Clone, Debug)]
pub struct TwoRankStep {
    pub next_token: i32,
    /// Rank-1 argmax after every input token; empty unless rank 1 ran with
    /// `head_multi` (MTP verification, docs/mtp.md).
    pub argmax: Vec<i32>,
    /// Rank-1 pre-mixer multi rows `[tokens, 10240]`; empty like `argmax`.
    pub multi_bf16: Vec<u16>,
    /// Rank-1 top-2 margin per input token; empty unless `head_margins`.
    pub margins: Vec<super::TokenMargin>,
    pub rank0: StepTiming,
    pub rank1: StepTiming,
    pub rank0_wall_seconds: f64,
    pub rank1_wall_seconds: f64,
    /// How this step's payload crossed between the ranks.
    pub payload_mode: PpPayloadMode,
    /// Phase fields below are filled only with phase timing on
    /// (`TwoRankGenerator::set_phase_timing`); they add no synchronization.
    pub phases_timed: bool,
    /// Peer mode: host wall time to enqueue the peer copy.
    pub peer_enqueue_seconds: f64,
    /// Peer mode with phase timing: GPU time of the peer copy (event pair
    /// read after rank 1's already-synchronized step).
    pub peer_copy_gpu_seconds: Option<f64>,
    /// Host greedy-accept time (`verify_round`; 0 for plain chunks).
    pub accept_seconds: f64,
    /// Host wall time of `commit` on each rank for this step.
    pub commit_rank0_seconds: f64,
    pub commit_rank1_seconds: f64,
}

impl TwoRankStep {
    /// Payload movement time under the active mode's definition. Host:
    /// sequential rank-0 payload D2H plus rank-1 input/payload staging.
    /// Peer: the copy's GPU time when phase timing recorded it, else its
    /// host enqueue time (the copy itself then waits inside rank 1's
    /// rank-1 staging uploads, counted in rank-1 stage time).
    pub fn transfer_seconds(&self) -> f64 {
        match self.payload_mode {
            PpPayloadMode::Host => {
                self.rank0.output_download_seconds + self.rank1.stage_inputs_seconds
            }
            PpPayloadMode::Peer => self
                .peer_copy_gpu_seconds
                .unwrap_or(self.peer_enqueue_seconds),
        }
    }

    pub fn rank0_seconds(&self) -> f64 {
        self.rank0_wall_seconds - self.rank0.output_download_seconds
    }

    pub fn rank1_seconds(&self) -> f64 {
        self.rank1_wall_seconds - self.rank1.stage_inputs_seconds
    }

    pub fn has_graph_warmup(&self) -> bool {
        self.rank0.graph.instantiate_seconds.is_some()
            || self.rank1.graph.instantiate_seconds.is_some()
    }
}

#[derive(Clone, Debug)]
pub struct PrefillChunk {
    pub step: TwoRankStep,
    /// Rank work and commits, excluding drafter absorb; matches the old
    /// metric's scope without summing overlapping wall-clock intervals.
    pub work_seconds: f64,
    pub absorb_seconds: f64,
}

pub struct PrefillOutput {
    pub chunks: Vec<PrefillChunk>,
    pub drafts: Vec<i32>,
}

enum Rank0Payload {
    Host(Vec<u16>),
    Peer(PeerPayloadHandle),
}

struct Rank1Job {
    token_ids: Vec<i64>,
    next_first: Option<i64>,
    is_last: bool,
    payload: Rank0Payload,
    timing0: StepTiming,
    rank0_wall_seconds: f64,
    commit_rank0_seconds: f64,
}

/// Rank 0 -> Rank 1 handoff message enqueuing the next chunk's P2P DMA copy onto
/// GPU 1's dedicated `peer_dma.stream` while GPU 1 computes the current chunk (Wave P2).
struct NextPeerDma {
    r0_ready_event: usize,
    rows: Vec<(PeerPayloadHandle, usize)>,
    ack_tx: Sender<()>,
}

/// Holds a Rank-0 CUDA event alive until GPU 1 acknowledges `cuStreamWaitEvent`
/// (or exits/errors, dropping `ack_tx`), preventing `cuEventDestroy` before `Wait`.
struct EventAck<'ctx> {
    event: Option<crate::cuda::Event<'ctx>>,
    ack: Option<Receiver<()>>,
}

impl Drop for EventAck<'_> {
    fn drop(&mut self) {
        if self.event.is_some()
            && let Some(ack) = self.ack.take()
        {
            let _ = ack.recv();
        }
    }
}

struct OverlapRank1Worker<'a, 'ctx> {
    rank1: &'a mut Layer0Executor<'ctx>,
    request1: Request,
    drafter: Option<&'a mut MtpDrafter<'ctx>>,
    draft_count: usize,
    draft_after: bool,
    retain_multi: bool,
    payload_mode: PpPayloadMode,
    phase_timing: bool,
    jobs: Receiver<Rank1Job>,
    copy_done: Sender<usize>,
    copy_ack: Receiver<()>,
    next_dma_rx: Option<Receiver<NextPeerDma>>,
}

// SAFETY: the scoped pipeline gives this worker exclusive access to rank 1
// and its drafter until it is joined; rank 0 stays on the parent thread. No
// `Rc`/`Cell` owner is shared with the parent (peer copies carry only raw
// CUDA handles), and every executor entry point makes its context current.
unsafe impl Send for OverlapRank1Worker<'_, '_> {}

// The blanket impl above hides these from the compiler; keep them checked.
const _: () = {
    const fn assert_send<T: Send>() {}
    assert_send::<Rank1Job>();
    assert_send::<Sender<usize>>();
    assert_send::<NextPeerDma>();
};

impl OverlapRank1Worker<'_, '_> {
    fn run(mut self) -> Result<PrefillOutput, ExecutorError> {
        self.rank1.context.make_current()?;
        let mut chunks = Vec::new();
        let mut drafts = Vec::new();
        let async_dma = self.payload_mode == PpPayloadMode::Peer
            && self.rank1.has_peer_async_dma()
            && !self.rank1.has_peer_lossless_unpack();
        while let Ok(job) = self.jobs.recv() {
            let tokens = job.token_ids.len();
            let peer = self.payload_mode == PpPayloadMode::Peer;
            let enqueue_started = Instant::now();
            let mut active_slot = 0usize;
            let (payload, copy) = match job.payload {
                Rank0Payload::Host(payload) => (
                    payload,
                    PeerCopyAck {
                        copy: None,
                        ack: None,
                    },
                ),
                Rank0Payload::Peer(payload) => {
                    let copy = if async_dma {
                        let rows = [(payload, tokens)];
                        let (slot, copy) = match self.rank1.take_preloaded_peer_payload(&rows)? {
                            Some(preloaded) => preloaded,
                            None => (
                                0,
                                self.rank1.copy_peer_payload_handles_into_slot_async(
                                    None,
                                    0,
                                    &rows,
                                    self.phase_timing,
                                )?,
                            ),
                        };
                        active_slot = slot;
                        self.rank1.wait_peer_copy_on_compute_stream(&copy)?;
                        copy
                    } else {
                        self.rank1.copy_peer_payload_handle_into_inputs(
                            payload,
                            tokens,
                            self.phase_timing,
                        )?
                    };
                    let mut copy = PeerCopyAck {
                        copy: Some(copy),
                        ack: None,
                    };
                    if !job.is_last {
                        if self.copy_done.send(copy.raw_completion()).is_err() {
                            return Ok(PrefillOutput { chunks, drafts });
                        }
                        // Hold the copy event alive until rank 0 acknowledges its wait
                        // (or exits/errors, dropping the ack sender).
                        copy.ack = Some(&self.copy_ack);
                    }
                    (Vec::new(), copy)
                }
            };
            let peer_enqueue_seconds = peer.then(|| enqueue_started.elapsed().as_secs_f64());
            let input1 = DecodeRequest {
                request: self.request1,
                tokens_bf16: payload,
                token_ids: job.token_ids.clone(),
                entry_pending: None,
                layer_inputs: Vec::new(),
                mtp_glue: None,
                device_inputs: peer,
            };
            let rank1_started = Instant::now();
            let download_multi = self.retain_multi || self.drafter.is_some();
            let use_mtp_async_dma = self.drafter.as_deref().is_some_and(|drafter| {
                drafter.has_mtp_embed_async_dma() && drafter.shares_context_with(self.rank1)
            });
            let need_post_launch =
                self.drafter.is_some() || (async_dma && !job.is_last && self.next_dma_rx.is_some());
            let mut prepared_host_embed: Option<Result<Vec<u16>, ExecutorError>> = None;
            let mut prepared_device_rows: Option<Result<usize, ExecutorError>> = None;
            let next_slot = 1 - active_slot;
            self.rank1.set_active_device_input_slot(active_slot);
            let stepped = if need_post_launch {
                let drafter_ref = self.drafter.as_deref();
                let next_dma_rx = self.next_dma_rx.as_ref();
                let job_tokens = &job.token_ids;
                let job_next_first = job.next_first;
                let job_is_last = job.is_last;
                let phase_timing = self.phase_timing;
                let mut hook = |exec: &Layer0Executor<'_>| {
                    if let Some(drafter) = drafter_ref {
                        if use_mtp_async_dma {
                            prepared_device_rows =
                                Some(drafter.prepare_and_upload_prefill_embed_async(
                                    job_tokens,
                                    job_next_first,
                                ));
                        } else {
                            prepared_host_embed = Some(
                                drafter.prepare_prefill_embed_prefix(job_tokens, job_next_first),
                            );
                        }
                    }
                    if async_dma
                        && !job_is_last
                        && let Some(rx) = next_dma_rx
                        && let Ok(next_msg) = rx.recv()
                    {
                        let preload_res = exec.preload_peer_payload_async(
                            Some(next_msg.r0_ready_event),
                            next_slot,
                            &next_msg.rows,
                            phase_timing,
                        );
                        let _ = next_msg.ack_tx.send(());
                        preload_res?;
                    }
                    Ok(())
                };
                self.rank1.step_generation_prompt_with_post_launch(
                    &[input1],
                    true,
                    download_multi,
                    None,
                    &mut hook,
                )
            } else {
                self.rank1
                    .step_generation_prompt(&[input1], true, download_multi)
            };
            let (mut output1, timing1) = match stepped {
                Ok(stepped) => stepped,
                Err(error) => {
                    if use_mtp_async_dma && let Some(drafter) = self.drafter.as_deref() {
                        let _ = drafter.drain_mtp_embed_async_dma();
                    }
                    // Keep the step error; a resolve failure is secondary.
                    let _ = self.rank1.resolve_failed_generation_step(self.request1);
                    return Err(error);
                }
            };
            let rank1_wall_seconds = rank1_started.elapsed().as_secs_f64();
            let completed = (|| {
                if async_dma && let Some(inner) = copy.copy.as_ref() {
                    inner.synchronize_completion()?;
                }
                let peer_copy_gpu_seconds = copy.gpu_seconds()?;
                let next_token = output1.requests[0].next_token.ok_or_else(|| {
                    ExecutorError::InvalidBatch("rank 1 returned no greedy token".to_owned())
                })?;
                Ok((next_token, peer_copy_gpu_seconds))
            })();
            let (next_token, peer_copy_gpu_seconds) = match completed {
                Ok(completed) => completed,
                Err(error) => {
                    if use_mtp_async_dma && let Some(drafter) = self.drafter.as_deref() {
                        let _ = drafter.drain_mtp_embed_async_dma();
                    }
                    let _ = self.rank1.commit(self.request1, tokens - 1);
                    return Err(error);
                }
            };
            let commit_started = Instant::now();
            if let Err(error) = self.rank1.commit(self.request1, tokens - 1) {
                if use_mtp_async_dma && let Some(drafter) = self.drafter.as_deref() {
                    let _ = drafter.drain_mtp_embed_async_dma();
                }
                return Err(error);
            }
            let commit_rank1_seconds = commit_started.elapsed().as_secs_f64();
            let mut step = TwoRankStep {
                next_token,
                argmax: std::mem::take(&mut output1.requests[0].argmax),
                multi_bf16: std::mem::take(&mut output1.requests[0].multi_bf16),
                margins: std::mem::take(&mut output1.requests[0].margins),
                rank0: job.timing0,
                rank1: timing1,
                rank0_wall_seconds: job.rank0_wall_seconds,
                rank1_wall_seconds,
                payload_mode: self.payload_mode,
                phases_timed: self.phase_timing,
                peer_enqueue_seconds: peer_enqueue_seconds.unwrap_or(0.0),
                peer_copy_gpu_seconds,
                accept_seconds: 0.0,
                commit_rank0_seconds: if self.phase_timing {
                    job.commit_rank0_seconds
                } else {
                    0.0
                },
                commit_rank1_seconds: if self.phase_timing {
                    commit_rank1_seconds
                } else {
                    0.0
                },
            };
            let absorb_started = Instant::now();
            if let Some(drafter) = self.drafter.as_deref_mut() {
                let mut next_ids: Vec<i64> = job.token_ids[1..].to_vec();
                next_ids.push(job.next_first.unwrap_or(i64::from(step.next_token)));
                let prepared = if use_mtp_async_dma {
                    let total_rows = match prepared_device_rows
                        .expect("post_launch prepared device MTP embeds")
                    {
                        Ok(rows) => rows,
                        Err(error) => {
                            let _ = drafter.drain_mtp_embed_async_dma();
                            return Err(error);
                        }
                    };
                    if let Err(error) = drafter.finalize_prefill_embed_device_async(
                        total_rows,
                        job.next_first.is_none().then_some(step.next_token),
                    ) {
                        let _ = drafter.drain_mtp_embed_async_dma();
                        return Err(error);
                    }
                    PreparedSingleMtpEmbed::DevicePreuploaded { rows: total_rows }
                } else {
                    let mut embed =
                        prepared_host_embed.expect("post_launch prepared host MTP embeds")?;
                    if job.next_first.is_none() {
                        drafter.finish_prefill_embed_host(&mut embed, step.next_token)?;
                    }
                    PreparedSingleMtpEmbed::Host(embed)
                };
                let absorb_res = if job.is_last && self.draft_after {
                    drafter
                        .draft_after_prompt_prepared(
                            &next_ids,
                            &step.multi_bf16,
                            self.draft_count,
                            prepared,
                        )
                        .map(|round| {
                            drafts = round.drafts;
                        })
                } else {
                    drafter
                        .absorb_prepared(&next_ids, &step.multi_bf16, prepared)
                        .map(|_| ())
                };
                if use_mtp_async_dma {
                    if absorb_res.is_ok() {
                        drafter.reclaim_mtp_embed_async_dma()?;
                    } else {
                        let _ = drafter.drain_mtp_embed_async_dma();
                    }
                }
                absorb_res?;
            }
            if !self.retain_multi {
                // Release consumed prompt hidden vectors immediately (both length and backing
                // heap allocation) so long-prompt serving does not retain 640 MiB–5 GiB.
                step.multi_bf16 = Vec::new();
            }
            let absorb_seconds = absorb_started.elapsed().as_secs_f64();
            let work_seconds = step.rank0_wall_seconds
                + step.peer_enqueue_seconds
                + step.rank1_wall_seconds
                + job.commit_rank0_seconds
                + commit_rank1_seconds;
            chunks.push(PrefillChunk {
                step,
                work_seconds,
                absorb_seconds,
            });
        }
        Ok(PrefillOutput { chunks, drafts })
    }
}

impl Drop for OverlapRank1Worker<'_, '_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            let _ = self.rank1.drain_peer_async_dma();
            if let Some(drafter) = self.drafter.as_deref() {
                let _ = drafter.drain_mtp_embed_async_dma();
            }
        }
    }
}

struct DecodeRank1Job {
    offset: usize,
    inputs: Vec<(BatchedRequest, i64)>,
    payload: Rank0Payload,
    publish_copy_done: bool,
}

struct DecodeRank1Worker<'a, 'ctx> {
    rank1: &'a mut Layer0Executor<'ctx>,
    payload_mode: PpPayloadMode,
    phase_timing: bool,
    jobs: Receiver<DecodeRank1Job>,
    copy_done: Sender<usize>,
    copy_ack: Receiver<()>,
}

// SAFETY: the scoped decode pipeline gives this worker exclusive access to
// rank 1 until it is joined. Jobs contain only slot ids, host payload and raw
// peer handles; rank 0 remains exclusively with the parent thread.
unsafe impl Send for DecodeRank1Worker<'_, '_> {}

const _: () = {
    const fn assert_send<T: Send>() {}
    assert_send::<DecodeRank1Job>();
};

impl DecodeRank1Worker<'_, '_> {
    fn run(self) -> Result<Vec<(usize, Vec<i32>)>, ExecutorError> {
        self.rank1.context.make_current()?;
        let mut outputs = Vec::new();
        let mut commits = Vec::new();
        while let Ok(job) = self.jobs.recv() {
            let rows = job.inputs.len();
            let peer = self.payload_mode == PpPayloadMode::Peer;
            let (payload, copy) = match job.payload {
                Rank0Payload::Host(payload) => (
                    payload,
                    PeerCopyAck {
                        copy: None,
                        ack: None,
                    },
                ),
                Rank0Payload::Peer(payload) => {
                    let copy = self.rank1.copy_peer_payload_handle_into_inputs(
                        payload,
                        rows,
                        self.phase_timing,
                    )?;
                    let mut copy = PeerCopyAck {
                        copy: Some(copy),
                        ack: None,
                    };
                    if job.publish_copy_done {
                        if self.copy_done.send(copy.raw_completion()).is_err() {
                            return Err(ExecutorError::InvalidBatch(
                                "rank 0 exited before receiving the decode payload event".into(),
                            ));
                        }
                        // Hold the event alive until the parent acknowledges waiting on it,
                        // even if `step_generation_timed` below returns an error.
                        copy.ack = Some(&self.copy_ack);
                    }
                    (Vec::new(), copy)
                }
            };
            let hc_w = self.rank1.model_spec().hc_width();
            let batch1: Vec<DecodeRequest> = job
                .inputs
                .iter()
                .enumerate()
                .map(|(index, (request, token))| DecodeRequest {
                    request: request.rank1,
                    tokens_bf16: if peer {
                        Vec::new()
                    } else {
                        payload[index * hc_w..(index + 1) * hc_w].to_vec()
                    },
                    token_ids: vec![*token],
                    entry_pending: None,
                    layer_inputs: Vec::new(),
                    mtp_glue: None,
                    device_inputs: peer,
                })
                .collect();
            let (output1, _) = self.rank1.step_generation_timed(&batch1)?;
            let _ = copy.gpu_seconds()?;
            let mut next_tokens = Vec::with_capacity(rows);
            for output in &output1.requests {
                next_tokens.push(output.next_token.ok_or_else(|| {
                    ExecutorError::InvalidBatch("rank 1 returned no greedy token".to_owned())
                })?);
            }
            commits.extend(job.inputs.iter().map(|(request, _)| (request.rank1, 0)));
            outputs.push((job.offset, next_tokens));
        }
        self.rank1.commit_many(&commits)?;
        Ok(outputs)
    }
}

/// Per-request completion stop criteria passed into batched MTP round
/// completion so finishing requests skip the next draft chain (and never
/// touch speculative positions past `max_tokens` or an EOS token).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MtpDraftStop {
    /// Remaining output token budget per request in the verify batch
    /// (`max_tokens - generated`). When empty, every request drafts.
    pub remaining: Vec<usize>,
    /// Stop / EOS token IDs; any match within the first `remaining` emitted
    /// tokens completes the request without running the next draft chain.
    pub eos_ids: Vec<i64>,
    /// When `true`, `--mtp-tree` must collapse any pending branching tree to
    /// its primary linear chain for verify and emit linear drafts for the next
    /// round (e.g., within `MAX_TREE_NODES` of a `--thinking-budget` cap or
    /// while `<tool_call>` is in the `--tool-call-header-newline` window/drafts).
    pub forbid_tree_verify: bool,
}

impl MtpDraftStop {
    /// Returns `true` when the request at `index` will finish after
    /// `emitted` is applied (reached its remaining cap or hit an EOS token
    /// within that cap), so no further draft chain is needed.
    pub fn finishes(&self, index: usize, emitted: &[i32]) -> bool {
        let Some(&remaining) = self.remaining.get(index) else {
            return false;
        };
        emitted.len() >= remaining
            || emitted
                .iter()
                .take(remaining)
                .any(|&token| self.eos_ids.contains(&i64::from(token)))
    }
}

struct MtpRank1Job {
    pending: PendingVerify,
    drafter_slots: Vec<Request>,
    draft_count: usize,
    draft_stop: MtpDraftStop,
    payload_mode: PpPayloadMode,
    phase_timing: bool,
    ple_prefetcher: Option<PlePrefetcher>,
}

/// Exact 2-token PLE n-gram context immediately preceding the newest draft token in
/// `drafts_so_far` (returns `next_context` if `drafts_so_far` is empty).
#[inline]
pub(crate) fn draft_token_context_2(
    next_context: [i64; 2],
    bonus: i64,
    drafts_so_far: &[i32],
) -> [i64; 2] {
    match drafts_so_far.len() {
        0 => next_context,
        1 => [next_context[1], bonus],
        2 => [bonus, i64::from(drafts_so_far[0])],
        m => [
            i64::from(drafts_so_far[m - 3]),
            i64::from(drafts_so_far[m - 2]),
        ],
    }
}

/// Runs batched MTP drafting while streaming each draft step's newly generated token
/// (with its exact 2-token PLE n-gram context) to `prefetcher` in a single non-blocking
/// batch per draft step. Integrates cleanly with `--adaptive-mtp` early-exit and
/// `--fast-draft-sampling`.
pub(crate) fn draft_with_async_prefetch(
    drafter: &mut BatchedMtpDrafter<'_>,
    next_inputs: &[DraftNextInput<'_>],
    draft_count: usize,
    prefetcher: &PlePrefetcher,
    slot_contexts: &[(Request, [i64; 2], i64)],
) -> Result<Vec<Vec<i32>>, ExecutorError> {
    draft_with_async_prefetch_and_post_launch(
        drafter,
        next_inputs,
        draft_count,
        prefetcher,
        slot_contexts,
        &mut || Ok(()),
    )
}

/// [`draft_with_async_prefetch`] also invoking `on_post_launch` right after GPU 1
/// enqueues its draft graph/absorb and before GPU 1 synchronizes (Wave D4 rank-0 commit overlap).
pub(crate) fn draft_with_async_prefetch_and_post_launch(
    drafter: &mut BatchedMtpDrafter<'_>,
    next_inputs: &[DraftNextInput<'_>],
    draft_count: usize,
    prefetcher: &PlePrefetcher,
    slot_contexts: &[(Request, [i64; 2], i64)],
    on_post_launch: &mut dyn FnMut() -> Result<(), ExecutorError>,
) -> Result<Vec<Vec<i32>>, ExecutorError> {
    let mut by_slot: [Option<([i64; 2], i64)>; super::MAX_REQUESTS] = [None; super::MAX_REQUESTS];
    for &(slot, ctx, bonus) in slot_contexts {
        by_slot[slot.slot_index()] = Some((ctx, bonus));
    }
    let group_len = next_inputs.len();
    let mut step_batch: Vec<PrefetchRequest> = Vec::with_capacity(group_len);
    let drafts = drafter.draft_next_round_with_hooks(
        next_inputs,
        draft_count,
        &mut |slot, drafts_so_far| {
            let Some(&last_draft) = drafts_so_far.last() else {
                return;
            };
            if let Some((next_ctx, bonus)) = by_slot[slot.slot_index()] {
                let ctx = draft_token_context_2(next_ctx, bonus, drafts_so_far);
                step_batch.push(PrefetchRequest {
                    context: ctx.to_vec(),
                    tokens: vec![i64::from(last_draft)],
                });
                if step_batch.len() == group_len {
                    let batch = std::mem::replace(&mut step_batch, Vec::with_capacity(group_len));
                    prefetcher.prefetch_async(batch);
                }
            }
        },
        on_post_launch,
    )?;
    if !step_batch.is_empty() {
        prefetcher.prefetch_async(step_batch);
    }
    Ok(drafts)
}

/// Holds a peer copy until the parent acknowledges it has enqueued
/// `cuStreamWaitEvent` on the copy's completion event. `Drop` runs
/// before the fields drop, so the ack wait happens on every exit
/// path — success and error alike — and only then is the event
/// destroyed or recycled into its stream's spare pool. If the
/// parent errored before waiting, its ack sender is dropped and
/// the `recv` returns `Err`, also releasing the copy. The ack is
/// armed only after the raw handle was sent successfully.
struct PeerCopyAck<'a, 'ctx> {
    copy: Option<OverlapPeerCopy<'ctx>>,
    ack: Option<&'a Receiver<()>>,
}

impl PeerCopyAck<'_, '_> {
    fn raw_completion(&self) -> usize {
        self.copy
            .as_ref()
            .expect("peer copy present")
            .raw_completion()
    }

    fn gpu_seconds(&self) -> Result<Option<f64>, ExecutorError> {
        match &self.copy {
            Some(copy) => copy.gpu_seconds(),
            None => Ok(None),
        }
    }
}

impl Drop for PeerCopyAck<'_, '_> {
    fn drop(&mut self) {
        if self.copy.is_some()
            && let Some(ack) = self.ack
        {
            let _ = ack.recv();
        }
    }
}

/// Runs one pipelined group's device-1 half: the peer payload copy
/// (publishing its completion event through `copy_done` when given, so
/// rank 0 can wait before reusing the shared payload rows), the rank-1
/// verify step, greedy acceptance, the rank-1 commit, and the batched
/// drafter round — exactly the device-1 sequence of an unpipelined
/// round for these slots. Rank 0's commit is the caller's (it owns
/// rank 0). On error every rank-1 pending step of the group is
/// resolved before returning; the drafter resolves its own.
fn mtp_rank1_finish(
    rank1: &mut Layer0Executor<'_>,
    drafter: &mut BatchedMtpDrafter<'_>,
    job: MtpRank1Job,
    copy_done: Option<&Sender<usize>>,
    copy_ack: Option<&Receiver<()>>,
    commits0_tx: Option<&Sender<Vec<(Request, usize)>>>,
) -> Result<MtpPipelineFinish, ExecutorError> {
    let started = Instant::now();
    let pending = job.pending;
    let rows = pending.rows;
    let total_rows = rows * pending.requests.len();
    let peer = job.payload_mode == PpPayloadMode::Peer;
    let resolve_rank1 = |rank1: &mut Layer0Executor<'_>| {
        for request in &pending.requests {
            let _ = rank1.resolve_failed_generation_step(request.rank1);
        }
    };
    let mut peer_copy_seconds = 0.0;
    let (payload, copy) = match pending.payload {
        Rank0Payload::Host(payload) => (
            payload,
            PeerCopyAck {
                copy: None,
                ack: None,
            },
        ),
        Rank0Payload::Peer(handle) => {
            let copy_started = Instant::now();
            let copy =
                rank1.copy_peer_payload_handle_into_inputs(handle, total_rows, job.phase_timing)?;
            peer_copy_seconds = copy_started.elapsed().as_secs_f64();
            let mut copy = PeerCopyAck {
                copy: Some(copy),
                ack: None,
            };
            if let Some(done) = copy_done
                && done.send(copy.raw_completion()).is_err()
            {
                return Err(ExecutorError::InvalidBatch(
                    "rank 0 exited before receiving the MTP payload event".into(),
                ));
            }
            // The handle is with the parent now; hold the event
            // until it acks its wait (see `PeerCopyAck`).
            copy.ack = copy_ack;
            (Vec::new(), copy)
        }
    };
    let verify_drafts = rows - 1;
    for (request, slot) in pending.requests.iter().zip(&job.drafter_slots) {
        let mut proposals = drafter.take_proposals(*slot);
        proposals.truncate(verify_drafts);
        rank1.set_draft_proposals(request.rank1, proposals)?;
    }
    let hc_w = rank1.model_spec().hc_width();
    let batch1: Vec<DecodeRequest> = pending
        .requests
        .iter()
        .zip(&pending.token_ids)
        .enumerate()
        .map(|(index, (request, ids))| DecodeRequest {
            request: request.rank1,
            tokens_bf16: if peer {
                Vec::new()
            } else {
                payload[index * rows * hc_w..(index + 1) * rows * hc_w].to_vec()
            },
            token_ids: ids.clone(),
            entry_pending: None,
            layer_inputs: Vec::new(),
            mtp_glue: None,
            device_inputs: peer,
        })
        .collect();
    let (output1, timing1) = match rank1.step_generation_keep_multi(&batch1, false) {
        Ok(stepped) => stepped,
        Err(error) => {
            resolve_rank1(rank1);
            return Err(error);
        }
    };
    if let Err(error) = copy.gpu_seconds().map(|_| ()) {
        resolve_rank1(rank1);
        return Err(error);
    }
    let accept_started = Instant::now();
    let mut outcomes = Vec::with_capacity(pending.requests.len());
    let mut commits0 = Vec::with_capacity(pending.requests.len());
    let mut commits1 = Vec::with_capacity(pending.requests.len());
    for (index, ((request, drafts), output)) in pending
        .requests
        .iter()
        .zip(&pending.drafts)
        .zip(output1.requests)
        .enumerate()
    {
        let Some(multi) = verify_multi_rows(rank1, request.rank1, rows) else {
            resolve_rank1(rank1);
            return Err(no_verify_multi_rows());
        };
        let forced = forced_rows_of(&pending.forced, index);
        let (accepted, replaced) = match forced_accept(drafts, &output.argmax, forced) {
            Ok(settled) => settled,
            Err(error) => {
                resolve_rank1(rank1);
                return Err(error);
            }
        };
        commits0.push((request.rank0, accepted.count));
        commits1.push((request.rank1, accepted.count));
        outcomes.push(BatchedVerifyOutcome {
            accepted,
            multi,
            replaced,
        });
    }
    let accept_seconds = accept_started.elapsed().as_secs_f64();
    if let Some(tx) = commits0_tx {
        // Publish rank-0 commits before drafting so GPU 0 commits concurrently
        // while GPU 1 commits and runs the drafter.
        let _ = tx.send(commits0);
    }
    let needs_draft: Vec<bool> = outcomes
        .iter()
        .enumerate()
        .map(|(index, outcome)| !job.draft_stop.finishes(index, &outcome.accepted.emitted))
        .collect();
    // Stream speculative async prefetch for the next round's bonus tokens
    // immediately after acceptance (7-22 ms before rank 0 stages this group again).
    let prefetch_slot_contexts = if let Some(prefetcher) = &job.ple_prefetcher {
        let mut slot_contexts = Vec::with_capacity(outcomes.len());
        let mut bonus_items = Vec::with_capacity(outcomes.len());
        for (index, outcome) in outcomes.iter().enumerate() {
            if !needs_draft[index] {
                continue;
            }
            let pre_ctx = pending.ngram_contexts[index];
            let committed = &pending.token_ids[index][..=outcome.accepted.count];
            let next_ctx = advance_ngram_context_2(pre_ctx, committed);
            let bonus = i64::from(outcome.accepted.bonus);
            slot_contexts.push((job.drafter_slots[index], next_ctx, bonus));
            bonus_items.push(PrefetchRequest {
                context: next_ctx.to_vec(),
                tokens: vec![bonus],
            });
        }
        if !bonus_items.is_empty() {
            prefetcher.prefetch_async(bonus_items);
        }
        Some(slot_contexts)
    } else {
        None
    };
    let commit_started = Instant::now();
    if let Err(error) = rank1.commit_many(&commits1) {
        resolve_rank1(rank1);
        return Err(error);
    }
    let commit_rank1_seconds = commit_started.elapsed().as_secs_f64();
    let draft_started = Instant::now();
    let mut active_indices = Vec::with_capacity(outcomes.len());
    let mut next_inputs = Vec::with_capacity(outcomes.len());
    for (index, ((slot, outcome), drafts)) in job
        .drafter_slots
        .iter()
        .zip(&outcomes)
        .zip(&pending.drafts)
        .enumerate()
    {
        if !needs_draft[index] {
            continue;
        }
        active_indices.push(index);
        next_inputs.push(DraftNextInput {
            request: *slot,
            accepted: &outcome.accepted,
            drafts,
            verify_multi: outcome.multi,
        });
    }
    let mut next_drafts = vec![Vec::new(); outcomes.len()];
    if !next_inputs.is_empty() {
        let active_drafts = if let (Some(prefetcher), Some(slot_contexts)) =
            (&job.ple_prefetcher, prefetch_slot_contexts.as_deref())
        {
            draft_with_async_prefetch(
                drafter,
                &next_inputs,
                job.draft_count,
                prefetcher,
                slot_contexts,
            )?
        } else {
            drafter.draft_next_round(&next_inputs, job.draft_count)?
        };
        for (index, drafts) in active_indices.into_iter().zip(active_drafts) {
            next_drafts[index] = drafts;
        }
    }
    let draft_wall_seconds = draft_started.elapsed().as_secs_f64();
    let device1_wall_seconds = started.elapsed().as_secs_f64();
    Ok(MtpPipelineFinish {
        outcomes,
        next_drafts,
        verified_drafts: verify_drafts,
        timing: BatchedVerifyTiming {
            rank0: pending.timing0,
            rank1: timing1,
            peer_copy_seconds,
            accept_seconds,
            commit_rank0_seconds: 0.0,
            commit_rank1_seconds,
        },
        verify_wall_seconds: device1_wall_seconds - draft_wall_seconds,
        draft_wall_seconds,
        device1_wall_seconds,
        rank0_wall_seconds: pending.rank0_wall_seconds,
    })
}

/// A verified request's `rows` multi rows, left on rank 1's device by the
/// verify step, or None when rank 1 produced none (no `head_multi`).
fn verify_multi_rows(
    rank1: &Layer0Executor<'_>,
    request: Request,
    rows: usize,
) -> Option<super::DeviceMultiRows> {
    rank1
        .device_multi_rows(request)
        .ok()
        .filter(|multi| multi.rows() == rows)
}

fn no_verify_multi_rows() -> ExecutorError {
    ExecutorError::InvalidBatch(
        "rank 1 returned no per-token multi rows for the drafter absorb \
         (a head_multi rank 1 is required)"
            .to_owned(),
    )
}

struct MtpPipelineRank1Worker<'a, 'ctx, 'dctx> {
    rank1: &'a mut Layer0Executor<'ctx>,
    drafter: &'a mut BatchedMtpDrafter<'dctx>,
    job: MtpRank1Job,
    copy_done: Sender<usize>,
    copy_ack: Receiver<()>,
    commits0_tx: Option<Sender<Vec<(Request, usize)>>>,
}

// SAFETY: the scoped pipeline step gives this worker exclusive access
// to rank 1 and the batched drafter (both device 1) until it is
// joined; rank 0 stays on the parent thread. The job carries only
// slot ids, host payload bytes and raw peer handles.
unsafe impl Send for MtpPipelineRank1Worker<'_, '_, '_> {}

const _: () = {
    const fn assert_send<T: Send>() {}
    assert_send::<MtpRank1Job>();
};

impl MtpPipelineRank1Worker<'_, '_, '_> {
    fn run(self) -> Result<MtpPipelineFinish, ExecutorError> {
        self.rank1.context.make_current()?;
        // The peer-copy completion event is held by `PeerCopyAck`
        // inside `mtp_rank1_finish` until the parent acks (or drops)
        // its wait on the raw handle, on every exit path.
        mtp_rank1_finish(
            self.rank1,
            self.drafter,
            self.job,
            Some(&self.copy_done),
            Some(&self.copy_ack),
            self.commits0_tx.as_ref(),
        )
    }
}

/// Persistent OS worker thread for device-1 pipeline jobs (`--fast-pipeline-stage`).
/// Avoids per-step OS thread creation and CUDA TLS churn while preserving the
/// exact lifetime/panic soundness of `std::thread::scope` via a mandatory wait
/// guard on every call.
struct Device1Worker {
    tx: Option<Sender<Box<dyn FnOnce() + Send>>>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl Device1Worker {
    fn spawn() -> Self {
        let (tx, rx) = std::sync::mpsc::channel::<Box<dyn FnOnce() + Send>>();
        let handle = std::thread::Builder::new()
            .name("device1-pipeline".to_owned())
            .spawn(move || {
                while let Ok(job) = rx.recv() {
                    job();
                }
            })
            .expect("spawn device1 pipeline worker");
        Self {
            tx: Some(tx),
            handle: Some(handle),
        }
    }

    fn run_scoped<'a, R, F, P, Q>(&mut self, worker_fn: F, parent_fn: P) -> (Q, Result<R, String>)
    where
        F: FnOnce() -> R + Send + 'a,
        R: Send + 'a,
        P: FnOnce() -> Q,
    {
        let (done_tx, done_rx) = std::sync::mpsc::channel::<Result<R, String>>();
        let closure: Box<dyn FnOnce() + Send + 'a> = Box::new(move || {
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(worker_fn))
                .map_err(|_| "device-1 pipeline worker panicked".to_owned());
            let _ = done_tx.send(outcome);
        });
        // SAFETY: `WaitOnDrop` unconditionally blocks on `done_rx.recv()` before
        // `run_scoped` returns or unwinds, so every borrow captured by `closure`
        // for `'a` remains strictly alive until after `closure` finishes.
        let erased: Box<dyn FnOnce() + Send + 'static> = unsafe { std::mem::transmute(closure) };

        struct WaitOnDrop<'r, R> {
            rx: &'r Receiver<Result<R, String>>,
            collected: bool,
        }
        impl<R> Drop for WaitOnDrop<'_, R> {
            fn drop(&mut self) {
                if !self.collected {
                    let _ = self.rx.recv();
                }
            }
        }

        if let Err(err) = self.tx.as_ref().expect("device1 worker live").send(erased) {
            // Worker thread died unexpectedly; respawn once and retry cleanly.
            *self = Self::spawn();
            if self
                .tx
                .as_ref()
                .expect("device1 worker live")
                .send(err.0)
                .is_err()
            {
                let parent_out = parent_fn();
                return (
                    parent_out,
                    Err("device-1 pipeline worker channel closed".to_owned()),
                );
            }
        }
        let mut guard = WaitOnDrop {
            rx: &done_rx,
            collected: false,
        };
        let parent_out = parent_fn();
        let worker_out = match done_rx.recv() {
            Ok(outcome) => outcome,
            Err(_) => Err("device-1 pipeline worker panicked".to_owned()),
        };
        guard.collected = true;
        (parent_out, worker_out)
    }
}

impl Drop for Device1Worker {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

fn build_verify_rank0_batch(
    inputs: &[(BatchedRequest, i64, &[i32])],
) -> (usize, Vec<Vec<i64>>, Vec<DecodeRequest>) {
    let rows = inputs[0].2.len() + 1;
    let token_ids: Vec<Vec<i64>> = inputs
        .iter()
        .map(|(_, current, drafts)| {
            let mut ids = Vec::with_capacity(rows);
            ids.push(*current);
            ids.extend(drafts.iter().map(|id| i64::from(*id)));
            ids
        })
        .collect();
    let batch0: Vec<DecodeRequest> = inputs
        .iter()
        .zip(&token_ids)
        .map(|((request, _, _), ids)| DecodeRequest {
            request: request.rank0,
            tokens_bf16: Vec::new(),
            token_ids: ids.clone(),
            entry_pending: None,
            layer_inputs: Vec::new(),
            mtp_glue: None,
            device_inputs: false,
        })
        .collect();
    (rows, token_ids, batch0)
}

/// Rank 0's half of a pipelined verify: steps the group as its own
/// flattened batch and extracts the payload (host bytes, or a peer
/// handle to the compact rows in `streams_a`). The caller resolves
/// pending steps on error.
fn verify_rank0_stage_on(
    rank0: &mut Layer0Executor<'_>,
    peer: bool,
    inputs: &[(BatchedRequest, i64, &[i32])],
    forced: &[ForcedRows],
) -> Result<PendingVerify, ExecutorError> {
    let (rows, token_ids, batch0) = build_verify_rank0_batch(inputs);
    verify_rank0_stage_with(rank0, peer, inputs, forced, rows, token_ids, &batch0, None)
}

#[allow(clippy::too_many_arguments)]
fn verify_rank0_stage_with(
    rank0: &mut Layer0Executor<'_>,
    peer: bool,
    inputs: &[(BatchedRequest, i64, &[i32])],
    forced: &[ForcedRows],
    rows: usize,
    token_ids: Vec<Vec<i64>>,
    batch0: &[DecodeRequest],
    prepared: Option<super::PreparedHostStaging>,
) -> Result<PendingVerify, ExecutorError> {
    let started = Instant::now();
    let (mut output0, timing0) = match (peer, prepared) {
        (true, Some(prepared)) => rank0.step_generation_prepared_keep_payload(batch0, prepared)?,
        (true, None) => rank0.step_generation_timed_keep_payload(batch0)?,
        (false, _) => rank0.step_generation_timed(batch0)?,
    };
    let rank0_wall_seconds = started.elapsed().as_secs_f64();
    let payload = if peer {
        Rank0Payload::Peer(rank0.peer_payload_handle(inputs[0].0.rank0, rows * inputs.len())?)
    } else {
        let hc_w = rank0.model_spec().hc_width();
        let mut payload = Vec::with_capacity(rows * inputs.len() * hc_w);
        for output in &mut output0.requests {
            let rows_payload = std::mem::take(&mut output.payload_bf16);
            if rows_payload.len() != rows * hc_w {
                return Err(ExecutorError::InvalidBatch(format!(
                    "rank 0 returned {} payload values for {rows} verify rows, expected {}",
                    rows_payload.len(),
                    rows * hc_w
                )));
            }
            payload.extend_from_slice(&rows_payload);
        }
        Rank0Payload::Host(payload)
    };
    let ngram_contexts = inputs
        .iter()
        .map(|(request, _, _)| rank0.ngram_context(request.rank0))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(PendingVerify {
        requests: inputs.iter().map(|(request, _, _)| *request).collect(),
        token_ids,
        drafts: inputs
            .iter()
            .map(|(_, _, drafts)| drafts.to_vec())
            .collect(),
        ngram_contexts,
        forced: forced.to_vec(),
        payload,
        rows,
        timing0,
        rank0_wall_seconds,
    })
}

/// What the drafter needs to absorb one request's prefill chunk under
/// batched MTP: its slot, the next chunk's first prompt token (`None` on
/// the prompt's last chunk, where the chunk's own greedy token follows
/// the last row) and whether that last chunk drafts the first round.
#[derive(Clone, Copy, Debug)]
pub struct PrefillAbsorb {
    pub drafter: Request,
    pub next_first: Option<i64>,
    pub want_drafts: bool,
}

/// The drafter half of one batched-MTP prefill step, shared by the serial
/// and the overlapped path: every chunk's multi rows are absorbed with
/// the token after each row, and a prompt's last chunk drafts the first
/// round when asked. `flattened` is the multi-request step
/// (`prefill_chunks`); otherwise there is one chunk, absorbed the way
/// `prefill_chunk_mtp` callers always have. Drafts come back per chunk,
/// empty unless drafted.
pub fn absorb_prefill(
    drafter: &mut BatchedMtpDrafter<'_>,
    flattened: bool,
    absorbs: &[(PrefillAbsorb, &[i64])],
    chunks: &[BatchedPrefillChunk],
    draft_count: usize,
) -> Result<Vec<Vec<i32>>, ExecutorError> {
    let next_tokens: Vec<i32> = chunks.iter().map(|chunk| chunk.next_token).collect();
    let targets: Vec<TargetMulti<'_>> = chunks
        .iter()
        .map(|chunk| TargetMulti::Host(&chunk.multi_bf16))
        .collect();
    absorb_prefill_targets(
        drafter,
        flattened,
        absorbs,
        &next_tokens,
        &targets,
        draft_count,
    )
}

fn absorb_prefill_targets(
    drafter: &mut BatchedMtpDrafter<'_>,
    flattened: bool,
    absorbs: &[(PrefillAbsorb, &[i64])],
    next_tokens: &[i32],
    targets: &[TargetMulti<'_>],
    draft_count: usize,
) -> Result<Vec<Vec<i32>>, ExecutorError> {
    absorb_prefill_targets_prepared(
        drafter,
        flattened,
        absorbs,
        next_tokens,
        targets,
        draft_count,
        None,
    )
}

fn absorb_prefill_targets_prepared(
    drafter: &mut BatchedMtpDrafter<'_>,
    flattened: bool,
    absorbs: &[(PrefillAbsorb, &[i64])],
    next_tokens: &[i32],
    targets: &[TargetMulti<'_>],
    draft_count: usize,
    prepared_embeds: Option<PreparedMtpEmbeds>,
) -> Result<Vec<Vec<i32>>, ExecutorError> {
    if absorbs.len() != next_tokens.len()
        || absorbs.len() != targets.len()
        || if flattened {
            absorbs.is_empty()
        } else {
            absorbs.len() != 1
        }
    {
        return Err(ExecutorError::InvalidBatch(
            "a prefill absorb needs one drafter input per stepped chunk".to_owned(),
        ));
    }
    let next_ids: Vec<Vec<i64>> = absorbs
        .iter()
        .zip(next_tokens)
        .map(|((absorb, token_ids), &next_token)| {
            let mut ids = token_ids[1..].to_vec();
            ids.push(absorb.next_first.unwrap_or(i64::from(next_token)));
            ids
        })
        .collect();
    let drafts_first_round =
        |absorb: &PrefillAbsorb| absorb.next_first.is_none() && absorb.want_drafts;
    if !flattened {
        let absorb = &absorbs[0].0;
        return Ok(vec![if drafts_first_round(absorb) {
            match prepared_embeds {
                Some(prepared) => drafter.draft_after_target_multi_prepared(
                    absorb.drafter,
                    &next_ids[0],
                    targets[0],
                    draft_count,
                    prepared,
                )?,
                None => drafter.draft_after_target_multi(
                    absorb.drafter,
                    &next_ids[0],
                    targets[0],
                    draft_count,
                )?,
            }
        } else {
            match prepared_embeds {
                Some(prepared) => drafter.absorb_target_prepared_with(
                    absorb.drafter,
                    &next_ids[0],
                    targets[0],
                    prepared,
                )?,
                None => drafter.absorb_target(absorb.drafter, &next_ids[0], targets[0])?,
            };
            Vec::new()
        }]);
    }
    let inputs: Vec<DraftBatchInput<'_>> = absorbs
        .iter()
        .zip(targets)
        .zip(&next_ids)
        .map(|(((absorb, _), &target_multi), ids)| DraftBatchInput {
            request: absorb.drafter,
            next_token_ids: ids,
            target_multi,
        })
        .collect();
    let any_want_drafts = absorbs.iter().any(|(absorb, _)| drafts_first_round(absorb));
    let absorbed = match (any_want_drafts, prepared_embeds) {
        (true, Some(prepared)) => drafter.absorb_prefill_batched_prepared(&inputs, prepared)?,
        (true, None) => drafter.absorb_prefill_batched(&inputs)?,
        (false, Some(prepared)) => {
            drafter.absorb_prefill_batched_no_drafts_prepared_with(&inputs, prepared)?
        }
        (false, None) => drafter.absorb_prefill_batched_no_drafts(&inputs)?,
    };
    let chaining: Vec<_> = absorbs
        .iter()
        .zip(absorbed)
        .filter(|((absorb, _), _)| drafts_first_round(absorb))
        .map(|((absorb, _), step)| (absorb.drafter, step))
        .collect();
    let mut chained = if chaining.is_empty() {
        Vec::new()
    } else {
        drafter.draft_chains_batched(chaining, draft_count)?
    }
    .into_iter();
    Ok(absorbs
        .iter()
        .map(|(absorb, _)| {
            if drafts_first_round(absorb) {
                chained.next().expect("one draft chain per requesting slot")
            } else {
                Vec::new()
            }
        })
        .collect())
}

/// One request's chunk of an overlapped prefill step
/// ([`BatchedGenerator::prefill_overlapped`]). `absorb` is set for every
/// chunk exactly when the caller passes a drafter.
pub struct PrefillStepInput<'a> {
    pub request: BatchedRequest,
    pub token_ids: &'a [i64],
    pub absorb: Option<PrefillAbsorb>,
    /// True when the caller already has the next prompt token and will discard
    /// this chunk's next-token logits (`--qwen-prefill-last-logits`).
    pub skip_lm_head: bool,
}

/// A staged step's PP payload, one entry per request in step order: the
/// downloaded rows, or raw handles into rank 0's `streams_a`, which the
/// next rank-0 step must not overwrite before rank 1's copy completes.
enum PrefillPayload {
    Host(Vec<Vec<u16>>),
    Peer(Vec<PeerPayloadHandle>),
    PeerPacked {
        handle: PeerPayloadHandle,
        total_rows: usize,
    },
}

/// One prefill step between its rank-0 half and its device-1 half
/// (`--pp-overlap-prefill` in the batched path). Rank 0 has stepped and
/// committed every listed chunk; rank 1 and the drafter have not seen
/// it, so no executor holds a pending step and this is plain data owned
/// by the generator. The staged requests' rank-1 and drafter state is
/// one chunk behind rank 0 until the step finishes.
struct PendingPrefill {
    requests: Vec<BatchedRequest>,
    token_ids: Vec<Vec<i64>>,
    absorbs: Option<Vec<PrefillAbsorb>>,
    payload: PrefillPayload,
    flattened: bool,
    skip_lm_head: bool,
}

/// Overlapped batched prefill: at most one prefill step is staged.
#[derive(Default)]
enum PrefillOverlap {
    #[default]
    Disabled,
    Ready,
    Staged(Box<PendingPrefill>),
}

impl PrefillOverlap {
    fn enabled(&self) -> bool {
        !matches!(self, Self::Disabled)
    }

    fn staged(&self) -> Option<&PendingPrefill> {
        match self {
            Self::Staged(pending) => Some(pending),
            Self::Disabled | Self::Ready => None,
        }
    }

    fn take(&mut self) -> Option<PendingPrefill> {
        match std::mem::take(self) {
            Self::Staged(pending) => {
                *self = Self::Ready;
                Some(*pending)
            }
            state => {
                *self = state;
                None
            }
        }
    }

    fn stage(&mut self, pending: PendingPrefill) -> Result<(), ExecutorError> {
        match self {
            Self::Ready => {
                *self = Self::Staged(Box::new(pending));
                Ok(())
            }
            Self::Disabled => Err(ExecutorError::InvalidBatch(
                "cannot stage a prefill step while overlapped prefill is disabled".to_owned(),
            )),
            Self::Staged(_) => Err(ExecutorError::InvalidBatch(
                "cannot stage a second prefill step before the first finishes".to_owned(),
            )),
        }
    }

    fn set_enabled(&mut self, enabled: bool) -> Result<(), ExecutorError> {
        match (enabled, &*self) {
            (true, Self::Disabled) => *self = Self::Ready,
            (false, Self::Ready) => *self = Self::Disabled,
            (false, Self::Staged(_)) => {
                return Err(ExecutorError::InvalidBatch(
                    "cannot disable overlapped prefill with a staged step".to_owned(),
                ));
            }
            (true, Self::Ready | Self::Staged(_)) | (false, Self::Disabled) => {}
        }
        Ok(())
    }
}

struct PrefillRank1Job {
    pending: PendingPrefill,
    draft_count: usize,
    phase_timing: bool,
}

fn build_prefill_rank0_batch(inputs: &[PrefillStepInput<'_>]) -> Vec<DecodeRequest> {
    inputs
        .iter()
        .map(|input| DecodeRequest {
            request: input.request.rank0,
            tokens_bf16: Vec::new(),
            token_ids: input.token_ids.to_vec(),
            entry_pending: None,
            layer_inputs: Vec::new(),
            mtp_glue: None,
            device_inputs: false,
        })
        .collect()
}

fn prefill_rank0_stage_with(
    rank0: &mut Layer0Executor<'_>,
    peer: bool,
    inputs: &[PrefillStepInput<'_>],
    flattened: bool,
    batch0: &[DecodeRequest],
    prepared: Option<super::PreparedHostStaging>,
) -> Result<PendingPrefill, ExecutorError> {
    prefill_rank0_stage_with_peer_wait(rank0, peer, inputs, flattened, batch0, prepared, None)
}

fn prefill_rank0_stage_with_peer_wait(
    rank0: &mut Layer0Executor<'_>,
    peer: bool,
    inputs: &[PrefillStepInput<'_>],
    flattened: bool,
    batch0: &[DecodeRequest],
    prepared: Option<super::PreparedHostStaging>,
    peer_wait: Option<&mut dyn FnMut(&Layer0Executor<'_>) -> Result<(), ExecutorError>>,
) -> Result<PendingPrefill, ExecutorError> {
    prefill_rank0_stage_with_hooks(
        rank0, peer, inputs, flattened, batch0, prepared, peer_wait, None,
    )
}

#[allow(clippy::too_many_arguments)]
fn prefill_rank0_stage_with_hooks(
    rank0: &mut Layer0Executor<'_>,
    peer: bool,
    inputs: &[PrefillStepInput<'_>],
    flattened: bool,
    batch0: &[DecodeRequest],
    prepared: Option<super::PreparedHostStaging>,
    mut peer_wait: Option<&mut dyn FnMut(&Layer0Executor<'_>) -> Result<(), ExecutorError>>,
    mut post_launch: Option<&mut dyn FnMut(&Layer0Executor<'_>) -> Result<(), ExecutorError>>,
) -> Result<PendingPrefill, ExecutorError> {
    let double_buffer = peer && rank0.has_peer_staging();
    let lossless_pack = peer && rank0.has_peer_lossless_pack();
    let kind = if flattened {
        super::StepKind::GenerationPrefill
    } else {
        super::StepKind::GenerationPrompt
    };
    let (mut output0, _) = if double_buffer {
        let rows: Vec<(Request, usize)> = inputs
            .iter()
            .map(|input| (input.request.rank0, input.token_ids.len()))
            .collect();
        // Wave Q14 + Q16 ordering: enqueue `wait_prev_copy` + `copy_streams_a_to_peer_staging`
        // FIRST (~0.05 ms on CPU, keeping GPU 0's D2D copy queued right behind layer 25),
        // then run pure-CPU `post_launch` (next-chunk lookahead staging) while GPU 0 executes.
        rank0.step_generation_with_peer_staging_and_post_launch(
            batch0,
            kind,
            prepared,
            &rows,
            |exec| {
                if let Some(wait) = peer_wait.as_deref_mut() {
                    wait(exec)?;
                }
                Ok(())
            },
            |exec| {
                if let Some(hook) = post_launch.as_deref_mut() {
                    hook(exec)?;
                }
                Ok(())
            },
        )?
    } else if lossless_pack {
        let rows: Vec<(Request, usize)> = inputs
            .iter()
            .map(|input| (input.request.rank0, input.token_ids.len()))
            .collect();
        rank0.step_generation_with_peer_pack_and_post_launch(
            batch0,
            kind,
            prepared,
            &rows,
            |exec| {
                if let Some(hook) = post_launch.as_deref_mut() {
                    hook(exec)?;
                }
                Ok(())
            },
        )?
    } else if let Some(hook) = post_launch {
        if flattened {
            rank0.step_generation_prefill_with_post_launch(batch0, !peer, prepared, hook)?
        } else {
            rank0.step_generation_prompt_with_post_launch(batch0, !peer, true, prepared, hook)?
        }
    } else {
        match (flattened, peer, prepared) {
            (false, _, Some(prepared)) => {
                rank0.step_generation_prompt_prepared(batch0, !peer, true, prepared)?
            }
            (false, _, None) => rank0.step_generation_prompt(batch0, !peer, true)?,
            (true, false, Some(prepared)) => {
                rank0.step_generation_prefill_prepared(batch0, prepared)?
            }
            (true, false, None) => rank0.step_generation_prefill_timed(batch0)?,
            (true, true, Some(prepared)) => {
                rank0.step_generation_prefill_prepared_keep_payload(batch0, prepared)?
            }
            (true, true, None) => rank0.step_generation_prefill_timed_keep_payload(batch0)?,
        }
    };
    let payload = if peer {
        let raw_handles = if double_buffer {
            let mut offset = 0usize;
            let mut handles = Vec::with_capacity(inputs.len());
            for input in inputs {
                let tokens = input.token_ids.len();
                handles.push(rank0.peer_staging_handle(offset, tokens)?);
                offset += tokens;
            }
            handles
        } else {
            inputs
                .iter()
                .map(|input| rank0.peer_payload_handle(input.request.rank0, input.token_ids.len()))
                .collect::<Result<Vec<_>, _>>()?
        };
        if lossless_pack && !raw_handles.is_empty() {
            let total_rows: usize = inputs.iter().map(|input| input.token_ids.len()).sum();
            let packed = rank0.peer_packed_payload_handle(total_rows, raw_handles[0])?;
            if packed.packed_bytes.is_some() {
                PrefillPayload::PeerPacked {
                    handle: packed,
                    total_rows,
                }
            } else {
                PrefillPayload::Peer(raw_handles)
            }
        } else {
            PrefillPayload::Peer(raw_handles)
        }
    } else {
        let hc_w = rank0.model_spec().hc_width();
        let mut rows = Vec::with_capacity(inputs.len());
        for (input, output) in inputs.iter().zip(&mut output0.requests) {
            let payload = std::mem::take(&mut output.payload_bf16);
            if payload.len() != input.token_ids.len() * hc_w {
                return Err(ExecutorError::InvalidBatch(
                    "rank 0 returned the wrong prefill payload row count".to_owned(),
                ));
            }
            rows.push(payload);
        }
        PrefillPayload::Host(rows)
    };
    let commits0: Vec<_> = inputs
        .iter()
        .map(|input| (input.request.rank0, input.token_ids.len() - 1))
        .collect();
    rank0.commit_many(&commits0)?;
    Ok(PendingPrefill {
        requests: inputs.iter().map(|input| input.request).collect(),
        token_ids: inputs
            .iter()
            .map(|input| input.token_ids.to_vec())
            .collect(),
        absorbs: inputs.iter().map(|input| input.absorb).collect(),
        payload,
        flattened,
        skip_lm_head: !inputs.is_empty() && inputs.iter().all(|input| input.skip_lm_head),
    })
}

/// The device-1 half of a staged prefill step: the peer payload copy
/// (publishing its completion event through `copy_done` when given, so
/// rank 0 can wait before reusing the payload rows), the rank-1 step and
/// commit, and the drafter absorb: the serial path's device-1 sequence
/// for these chunks. Returns each chunk's greedy next token and drafts.
/// On error every rank-1 pending step of the job is resolved before
/// returning; the drafter resolves its own.
fn prefill_rank1_finish(
    rank1: &mut Layer0Executor<'_>,
    drafter: Option<&mut BatchedMtpDrafter<'_>>,
    job: PrefillRank1Job,
    copy_done: Option<&Sender<usize>>,
    copy_ack: Option<&Receiver<()>>,
    next_dma_rx: Option<&Receiver<NextPeerDma>>,
) -> Result<Vec<(i32, Vec<i32>)>, ExecutorError> {
    let pending = job.pending;
    let resolve_rank1 = |rank1: &mut Layer0Executor<'_>| {
        for request in &pending.requests {
            let _ = rank1.resolve_failed_generation_step(request.rank1);
        }
    };
    let peer = matches!(
        pending.payload,
        PrefillPayload::Peer(_) | PrefillPayload::PeerPacked { .. }
    );
    let async_dma =
        peer && rank1.has_peer_async_dma() && matches!(pending.payload, PrefillPayload::Peer(_));
    let mut active_slot = 0usize;
    let (mut payloads, copy) = match pending.payload {
        PrefillPayload::Host(rows) => (
            rows,
            PeerCopyAck {
                copy: None,
                ack: None,
            },
        ),
        PrefillPayload::PeerPacked { handle, total_rows } => {
            let copy =
                rank1.copy_peer_payload_handle_into_inputs(handle, total_rows, job.phase_timing)?;
            let mut copy = PeerCopyAck {
                copy: Some(copy),
                ack: None,
            };
            if let Some(done) = copy_done
                && done.send(copy.raw_completion()).is_err()
            {
                return Err(ExecutorError::InvalidBatch(
                    "rank 0 exited before receiving the prefill payload event".into(),
                ));
            }
            copy.ack = copy_ack;
            (Vec::new(), copy)
        }
        PrefillPayload::Peer(handles) => {
            let rows: Vec<_> = handles
                .into_iter()
                .zip(&pending.token_ids)
                .map(|(handle, ids)| (handle, ids.len()))
                .collect();
            let copy = if async_dma {
                let (slot, copy) = match rank1.take_preloaded_peer_payload(&rows)? {
                    Some(preloaded) => preloaded,
                    None => (
                        0,
                        rank1.copy_peer_payload_handles_into_slot_async(
                            None,
                            0,
                            &rows,
                            job.phase_timing,
                        )?,
                    ),
                };
                active_slot = slot;
                rank1.wait_peer_copy_on_compute_stream(&copy)?;
                copy
            } else {
                rank1.copy_peer_payload_handles_into_inputs(&rows, job.phase_timing)?
            };
            let mut copy = PeerCopyAck {
                copy: Some(copy),
                ack: None,
            };
            if let Some(done) = copy_done
                && done.send(copy.raw_completion()).is_err()
            {
                return Err(ExecutorError::InvalidBatch(
                    "rank 0 exited before receiving the prefill payload event".into(),
                ));
            }
            // The handle is with the parent now; hold the event
            // until it acks its wait (see `PeerCopyAck`).
            copy.ack = copy_ack;
            (Vec::new(), copy)
        }
    };
    let batch1: Vec<DecodeRequest> = pending
        .requests
        .iter()
        .zip(&pending.token_ids)
        .enumerate()
        .map(|(index, (request, ids))| DecodeRequest {
            request: request.rank1,
            tokens_bf16: if peer {
                Vec::new()
            } else {
                std::mem::take(&mut payloads[index])
            },
            token_ids: ids.clone(),
            entry_pending: None,
            layer_inputs: Vec::new(),
            mtp_glue: None,
            device_inputs: peer,
        })
        .collect();
    let use_device_multi = drafter
        .as_deref()
        .is_some_and(|drafter| pending.absorbs.is_some() && drafter.shares_context_with(rank1));
    // Wave Q16 + Wave P2 (Part 2 & Part 3): overlap CPU `MtpGlue::normed_embed` (and async
    // H2D upload onto `mtp_embed_dma.stream` under `--pp-prefill-async-dma`) inside Rank 1's
    // `post_launch` hook for EVERY chunk — both mid-prompt chunks (`next_first.is_some()`)
    // and final chunks (`next_first.is_none()`, precomputing `chunk[1..]` and patching only
    // the single final row once Rank 1 returns `next_token`).
    let embed_plan: Option<Vec<(&[i64], Option<i64>)>> = if use_device_multi
        && let Some(absorbs) = pending.absorbs.as_deref()
        && !absorbs.is_empty()
        && absorbs.len() == pending.token_ids.len()
        && pending.token_ids.iter().all(|ids| !ids.is_empty())
    {
        Some(
            pending
                .token_ids
                .iter()
                .zip(absorbs)
                .map(|(ids, absorb)| (ids.as_slice(), absorb.next_first))
                .collect(),
        )
    } else {
        None
    };
    let use_mtp_async_dma = embed_plan.is_some()
        && drafter
            .as_deref()
            .is_some_and(BatchedMtpDrafter::has_mtp_embed_async_dma);
    let mut prepared_host_embeds: Option<Result<Vec<Vec<u16>>, ExecutorError>> = None;
    let mut prepared_device_rows: Option<Result<usize, ExecutorError>> = None;
    let need_post_launch = embed_plan.is_some() || (async_dma && next_dma_rx.is_some());
    let next_slot = 1 - active_slot;
    rank1.set_active_device_input_slot(active_slot);
    rank1.set_skip_prefill_lm_head(pending.skip_lm_head);
    let stepped = if need_post_launch {
        let drafter_ref = drafter.as_deref();
        let plan_ref = embed_plan.as_deref();
        let phase_timing = job.phase_timing;
        let mut prepare_hook = |exec: &Layer0Executor<'_>| {
            if let (Some(drafter_ref), Some(plan)) = (drafter_ref, plan_ref) {
                if use_mtp_async_dma {
                    prepared_device_rows =
                        Some(drafter_ref.prepare_and_upload_prefill_embeds_async(plan));
                } else {
                    prepared_host_embeds = Some(drafter_ref.prepare_prefill_embed_prefixes(plan));
                }
            }
            if async_dma
                && let Some(rx) = next_dma_rx
                && let Ok(next_msg) = rx.recv()
            {
                let preload_res = exec.preload_peer_payload_async(
                    Some(next_msg.r0_ready_event),
                    next_slot,
                    &next_msg.rows,
                    phase_timing,
                );
                let _ = next_msg.ack_tx.send(());
                preload_res?;
            }
            Ok(())
        };
        match (pending.flattened, use_device_multi) {
            (true, true) => {
                rank1.step_generation_keep_multi_with_post_launch(&batch1, true, &mut prepare_hook)
            }
            (true, false) => rank1.step_generation_prefill_with_post_launch(
                &batch1,
                true,
                None,
                &mut prepare_hook,
            ),
            (false, true) => rank1.step_generation_prompt_with_post_launch(
                &batch1,
                true,
                false,
                None,
                &mut prepare_hook,
            ),
            (false, false) => rank1.step_generation_prompt_with_post_launch(
                &batch1,
                true,
                true,
                None,
                &mut prepare_hook,
            ),
        }
    } else {
        match (pending.flattened, use_device_multi) {
            (true, true) => rank1.step_generation_keep_multi(&batch1, true),
            (true, false) => rank1.step_generation_prefill_timed(&batch1),
            (false, true) => rank1.step_generation_prompt(&batch1, true, false),
            (false, false) => rank1.step_generation_prompt(&batch1, true, true),
        }
    };
    let stepped = stepped.and_then(|(output1, _)| {
        if async_dma && let Some(inner) = copy.copy.as_ref() {
            inner.synchronize_completion()?;
        }
        copy.gpu_seconds()?;
        let mut chunks = Vec::with_capacity(pending.requests.len());
        for output in output1.requests {
            chunks.push(BatchedPrefillChunk {
                next_token: output.next_token.ok_or_else(|| {
                    ExecutorError::InvalidBatch("rank 1 returned no greedy token".to_owned())
                })?,
                multi_bf16: output.multi_bf16,
            });
        }
        let commits1: Vec<_> = pending
            .requests
            .iter()
            .zip(&pending.token_ids)
            .map(|(request, ids)| (request.rank1, ids.len() - 1))
            .collect();
        rank1.commit_many(&commits1)?;
        Ok(chunks)
    });
    let chunks = match stepped {
        Ok(chunks) => chunks,
        Err(error) => {
            if use_mtp_async_dma && let Some(drafter) = drafter.as_deref() {
                let _ = drafter.drain_mtp_embed_async_dma();
            }
            resolve_rank1(rank1);
            return Err(error);
        }
    };
    let (drafter, absorbs) = match (drafter, &pending.absorbs) {
        (Some(drafter), Some(absorbs)) => (drafter, absorbs),
        (None, None) => {
            return Ok(chunks
                .into_iter()
                .map(|chunk| (chunk.next_token, Vec::new()))
                .collect());
        }
        _ => {
            return Err(ExecutorError::InvalidBatch(
                "a staged prefill step finishes with a drafter exactly when it carries \
                 absorb inputs"
                    .to_owned(),
            ));
        }
    };
    let absorbs: Vec<(PrefillAbsorb, &[i64])> = absorbs
        .iter()
        .zip(&pending.token_ids)
        .map(|(absorb, ids)| (*absorb, ids.as_slice()))
        .collect();
    let drafts = if use_device_multi {
        let mut targets = Vec::with_capacity(pending.requests.len());
        for (request, ids) in pending.requests.iter().zip(&pending.token_ids) {
            let Some(multi) = verify_multi_rows(rank1, request.rank1, ids.len()) else {
                if use_mtp_async_dma {
                    let _ = drafter.drain_mtp_embed_async_dma();
                }
                return Err(no_verify_multi_rows());
            };
            targets.push(TargetMulti::Device(multi));
        }
        let next_tokens: Vec<i32> = chunks.iter().map(|chunk| chunk.next_token).collect();
        if use_mtp_async_dma {
            let plan = embed_plan.as_deref().expect("checked embed_plan");
            let total_rows = match prepared_device_rows.expect("post_launch ran") {
                Ok(rows) => rows,
                Err(error) => {
                    let _ = drafter.drain_mtp_embed_async_dma();
                    return Err(error);
                }
            };
            if let Err(error) = drafter.finalize_prefill_embeds_device_async(plan, &next_tokens) {
                let _ = drafter.drain_mtp_embed_async_dma();
                return Err(error);
            }
            let absorb_res = absorb_prefill_targets_prepared(
                drafter,
                pending.flattened,
                &absorbs,
                &next_tokens,
                &targets,
                job.draft_count,
                Some(PreparedMtpEmbeds::DevicePreuploaded { total_rows }),
            );
            if absorb_res.is_ok() {
                drafter.reclaim_mtp_embed_async_dma()?;
            } else {
                let _ = drafter.drain_mtp_embed_async_dma();
            }
            absorb_res?
        } else if let (Some(plan), Some(embeds_result)) =
            (embed_plan.as_deref(), prepared_host_embeds)
        {
            let mut prepared = embeds_result?;
            drafter.finish_prefill_embeds_host(&mut prepared, plan, &next_tokens)?;
            absorb_prefill_targets_prepared(
                drafter,
                pending.flattened,
                &absorbs,
                &next_tokens,
                &targets,
                job.draft_count,
                Some(PreparedMtpEmbeds::Host(prepared)),
            )?
        } else {
            absorb_prefill_targets(
                drafter,
                pending.flattened,
                &absorbs,
                &next_tokens,
                &targets,
                job.draft_count,
            )?
        }
    } else {
        let hc_w = rank1.model_spec().hc_width();
        if chunks
            .iter()
            .zip(&pending.token_ids)
            .any(|(chunk, ids)| chunk.multi_bf16.len() != ids.len() * hc_w)
        {
            return Err(no_verify_multi_rows());
        }
        absorb_prefill(
            drafter,
            pending.flattened,
            &absorbs,
            &chunks,
            job.draft_count,
        )?
    };
    Ok(chunks
        .into_iter()
        .map(|chunk| chunk.next_token)
        .zip(drafts)
        .collect())
}

struct PrefillRank1Worker<'a, 'ctx, 'dctx> {
    rank1: &'a mut Layer0Executor<'ctx>,
    drafter: Option<&'a mut BatchedMtpDrafter<'dctx>>,
    job: PrefillRank1Job,
    copy_done: Sender<usize>,
    copy_ack: Receiver<()>,
    next_dma_rx: Option<Receiver<NextPeerDma>>,
}

// SAFETY: the scoped overlap step gives this worker exclusive access to
// rank 1 and the batched drafter (both device 1) until it is joined;
// rank 0 stays on the parent thread. The job carries only slot ids,
// host payload bytes and raw peer handles.
unsafe impl Send for PrefillRank1Worker<'_, '_, '_> {}

const _: () = {
    const fn assert_send<T: Send>() {}
    assert_send::<PrefillRank1Job>();
};

impl PrefillRank1Worker<'_, '_, '_> {
    fn run(self) -> Result<Vec<(i32, Vec<i32>)>, ExecutorError> {
        self.rank1.context.make_current()?;
        prefill_rank1_finish(
            self.rank1,
            self.drafter,
            self.job,
            Some(&self.copy_done),
            Some(&self.copy_ack),
            self.next_dma_rx.as_ref(),
        )
    }
}

pub struct TwoRankGenerator<'ctx0, 'ctx1> {
    rank0: Layer0Executor<'ctx0>,
    rank1: Layer0Executor<'ctx1>,
    request0: Request,
    request1: Request,
    payload_mode: PpPayloadMode,
    phase_timing: bool,
    /// (rank 0, rank 1) host wall time of the latest `commit`, phase timing only.
    last_commit_seconds: (f64, f64),
}

impl<'ctx0, 'ctx1> TwoRankGenerator<'ctx0, 'ctx1> {
    pub fn new(
        mut rank0: Layer0Executor<'ctx0>,
        mut rank1: Layer0Executor<'ctx1>,
    ) -> Result<Self, ExecutorError> {
        let model = rank0.model_spec();
        if rank1.model_spec() != model {
            return Err(ExecutorError::InvalidPackage(format!(
                "rank 0 model {} does not match rank 1 model {}",
                model.name,
                rank1.model_spec().name
            )));
        }
        model.validate_pp_layers(rank0.layers(), rank1.layers())?;
        if !rank0.has_pipeline_payload() || !rank1.has_final_head() {
            return Err(ExecutorError::InvalidPackage(
                "two-rank generation needs the PP payload on rank 0 and the final head on rank 1"
                    .to_owned(),
            ));
        }
        let request0 = rank0.acquire()?;
        rank0.initialize_fresh(request0)?;
        let request1 = rank1.acquire()?;
        rank1.initialize_fresh(request1)?;
        Ok(Self {
            rank0,
            rank1,
            request0,
            request1,
            payload_mode: PpPayloadMode::Host,
            phase_timing: false,
            last_commit_seconds: (0.0, 0.0),
        })
    }

    pub fn payload_mode(&self) -> PpPayloadMode {
        self.payload_mode
    }

    /// Per-round phase breakdown on steps (`TwoRankStep` phase fields).
    /// Cheap by construction: host `Instant`s around work that already
    /// synchronizes, plus one event pair around the peer copy whose
    /// elapsed time is read after rank 1's existing step sync.
    pub fn set_phase_timing(&mut self, enabled: bool) {
        self.phase_timing = enabled;
    }

    /// Selects and, for peer mode, enables the payload path once at setup
    /// (after both ranks — and ideally the drafter — have allocated, since
    /// peer mappings tax later allocations). Enabling is idempotent
    /// (`CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED` is success). Returns the
    /// active mode and, when `Auto` fell back, the reason to log. A failed
    /// enable under `On` is an error; under `Auto` it falls back to host.
    pub fn configure_payload(
        &mut self,
        request: PpPeerRequest,
        probe: Option<PeerAccess>,
    ) -> Result<(PpPayloadMode, Option<String>), ExecutorError> {
        let selected = select_payload_mode(request, probe)?;
        if selected == PpPayloadMode::Host {
            self.payload_mode = PpPayloadMode::Host;
            let reason = (request == PpPeerRequest::Auto).then(|| match probe {
                Some(access) => format!(
                    "peer probe rank0->rank1={} rank1->rank0={}",
                    access.rank0_to_rank1, access.rank1_to_rank0
                ),
                None => "peer probe failed".to_owned(),
            });
            return Ok((PpPayloadMode::Host, reason));
        }
        let enabled = self
            .rank0
            .context
            .enable_peer_access(self.rank1.context)
            .and_then(|()| self.rank1.context.enable_peer_access(self.rank0.context));
        match enabled {
            Ok(()) => {
                self.payload_mode = PpPayloadMode::Peer;
                Ok((PpPayloadMode::Peer, None))
            }
            Err(error) if request == PpPeerRequest::Auto => {
                self.payload_mode = PpPayloadMode::Host;
                Ok((
                    PpPayloadMode::Host,
                    Some(format!("cuCtxEnablePeerAccess failed: {error}")),
                ))
            }
            Err(error) => Err(error.into()),
        }
    }

    /// Runs one prefill or decode chunk and commits every token. Empty
    /// `rank0_streams` selects token embedding; otherwise it must contain
    /// `[tokens, 10240]` BF16 values (used by mock tests).
    pub fn run_chunk(
        &mut self,
        token_ids: Vec<i64>,
        rank0_streams: Vec<u16>,
    ) -> Result<TwoRankStep, ExecutorError> {
        self.run_chunk_inner(token_ids, rank0_streams, false)
    }

    pub fn run_prompt_chunk(&mut self, token_ids: Vec<i64>) -> Result<TwoRankStep, ExecutorError> {
        self.run_chunk_inner(token_ids, Vec::new(), true)
    }

    fn run_chunk_inner(
        &mut self,
        token_ids: Vec<i64>,
        rank0_streams: Vec<u16>,
        prompt: bool,
    ) -> Result<TwoRankStep, ExecutorError> {
        let accepted = token_ids.len().saturating_sub(1);
        let mut step = self.run_verify_inner(token_ids, rank0_streams, prompt)?;
        self.commit(accepted)?;
        if self.phase_timing {
            step.commit_rank0_seconds = self.last_commit_seconds.0;
            step.commit_rank1_seconds = self.last_commit_seconds.1;
        }
        Ok(step)
    }

    /// Steps both ranks without committing: the caller verifies drafts
    /// against `step.argmax` and then calls [`Self::commit`] with the
    /// accepted count (docs/mtp.md). On error the caller must still commit
    /// or release, as both ranks hold a pending step.
    pub fn run_verify(
        &mut self,
        token_ids: Vec<i64>,
        rank0_streams: Vec<u16>,
    ) -> Result<TwoRankStep, ExecutorError> {
        self.run_verify_inner(token_ids, rank0_streams, false)
    }

    fn run_verify_inner(
        &mut self,
        token_ids: Vec<i64>,
        rank0_streams: Vec<u16>,
        prompt: bool,
    ) -> Result<TwoRankStep, ExecutorError> {
        if token_ids.is_empty() {
            return Err(ExecutorError::InvalidBatch(
                "a generation chunk needs at least one token".to_owned(),
            ));
        }
        let input0 = DecodeRequest {
            request: self.request0,
            tokens_bf16: rank0_streams,
            token_ids: token_ids.clone(),
            entry_pending: None,
            layer_inputs: Vec::new(),
            mtp_glue: None,
            device_inputs: false,
        };
        let tokens = token_ids.len();
        let peer = self.payload_mode == PpPayloadMode::Peer;
        let lossless_pack = prompt
            && peer
            && self.rank0.has_peer_lossless_pack()
            && self.rank1.has_peer_lossless_unpack();
        let rank0_started = Instant::now();
        // Peer mode keeps the payload on rank 0's device and copies it
        // device-to-device below; the rank-0 generation step has already
        // synchronized, so the copy on rank 1's stream needs no extra wait.
        let (mut output0, timing0) = if lossless_pack {
            self.rank0.step_generation_with_peer_pack_and_post_launch(
                &[input0],
                super::StepKind::GenerationPrompt,
                None,
                &[(self.request0, tokens)],
                |_| Ok(()),
            )?
        } else if prompt {
            self.rank0.step_generation_prompt(&[input0], !peer, true)?
        } else if peer {
            self.rank0.step_generation_timed_keep_payload(&[input0])?
        } else {
            self.rank0.step_generation_timed(&[input0])?
        };
        let rank0_wall_seconds = rank0_started.elapsed().as_secs_f64();
        let (payload, peer_events, peer_enqueue_seconds) = if peer {
            let enqueue_started = Instant::now();
            let events = if lossless_pack {
                let raw = self.rank0.peer_payload_handle(self.request0, tokens)?;
                let handle = self.rank0.peer_packed_payload_handle(tokens, raw)?;
                self.rank1
                    .copy_peer_payload_handle_into_inputs(handle, tokens, self.phase_timing)?
                    .into_peer_copy_events()
            } else {
                self.rank1.copy_peer_payload_into_inputs(
                    &self.rank0,
                    self.request0,
                    tokens,
                    self.phase_timing,
                )?
            };
            (Vec::new(), events, enqueue_started.elapsed().as_secs_f64())
        } else {
            (
                std::mem::take(&mut output0.requests[0].payload_bf16),
                None,
                0.0,
            )
        };
        let input1 = DecodeRequest {
            request: self.request1,
            tokens_bf16: payload,
            token_ids,
            entry_pending: None,
            layer_inputs: Vec::new(),
            mtp_glue: None,
            device_inputs: peer,
        };
        let rank1_started = Instant::now();
        let (output1, timing1) = if prompt {
            self.rank1.step_generation_prompt(&[input1], true, true)?
        } else {
            self.rank1.step_generation_timed(&[input1])?
        };
        let rank1_wall_seconds = rank1_started.elapsed().as_secs_f64();
        // Rank 1's step synchronized its end event, so the copy's events
        // are complete; reading them adds no synchronization.
        let peer_copy_gpu_seconds = peer_events.map(|events| events.gpu_seconds()).transpose()?;
        let next_token = output1.requests[0].next_token.ok_or_else(|| {
            ExecutorError::InvalidBatch("rank 1 returned no greedy token".to_owned())
        })?;
        Ok(TwoRankStep {
            next_token,
            argmax: output1.requests[0].argmax.clone(),
            multi_bf16: output1.requests[0].multi_bf16.clone(),
            margins: output1.requests[0].margins.clone(),
            rank0: timing0,
            rank1: timing1,
            rank0_wall_seconds,
            rank1_wall_seconds,
            payload_mode: self.payload_mode,
            phases_timed: self.phase_timing,
            peer_enqueue_seconds,
            peer_copy_gpu_seconds,
            accept_seconds: 0.0,
            commit_rank0_seconds: 0.0,
            commit_rank1_seconds: 0.0,
        })
    }

    /// Runs chunked prefill with rank 0 one chunk ahead of rank 1 and the
    /// optional drafter, retaining each chunk's `multi_bf16` for callers that
    /// inspect intermediate hidden rows. Decode and the serial `run_chunk` path
    /// are unchanged.
    pub fn run_prefill_overlap(
        &mut self,
        prompt_ids: &[i64],
        chunk_size: usize,
        drafter: Option<&mut MtpDrafter<'ctx1>>,
        draft_count: usize,
        draft_after: bool,
    ) -> Result<PrefillOutput, ExecutorError> {
        self.run_prefill_overlap_inner(
            prompt_ids,
            chunk_size,
            drafter,
            draft_count,
            draft_after,
            true,
            &mut || false,
        )?
        .ok_or_else(|| {
            ExecutorError::InvalidBatch("overlapped prefill unexpectedly aborted".into())
        })
    }

    /// Runs overlapped chunked prefill for serving callers that need only the
    /// final token and drafts, releasing each chunk's `multi_bf16` buffer
    /// immediately after draft absorption instead of retaining prompt-length
    /// hidden states in host memory.
    pub fn run_prefill_overlap_release_multi(
        &mut self,
        prompt_ids: &[i64],
        chunk_size: usize,
        drafter: Option<&mut MtpDrafter<'ctx1>>,
        draft_count: usize,
        draft_after: bool,
    ) -> Result<PrefillOutput, ExecutorError> {
        self.run_prefill_overlap_release_multi_cancellable(
            prompt_ids,
            chunk_size,
            drafter,
            draft_count,
            draft_after,
            &mut || false,
        )?
        .ok_or_else(|| {
            ExecutorError::InvalidBatch("overlapped prefill unexpectedly aborted".into())
        })
    }

    /// Like [`Self::run_prefill_overlap`], checking `should_abort` before each
    /// prompt chunk. On abort, stops staging further chunks, joins the rank-1
    /// worker so all already-staged work retires cleanly, and returns `Ok(None)`.
    pub fn run_prefill_overlap_cancellable(
        &mut self,
        prompt_ids: &[i64],
        chunk_size: usize,
        drafter: Option<&mut MtpDrafter<'ctx1>>,
        draft_count: usize,
        draft_after: bool,
        should_abort: &mut dyn FnMut() -> bool,
    ) -> Result<Option<PrefillOutput>, ExecutorError> {
        self.run_prefill_overlap_inner(
            prompt_ids,
            chunk_size,
            drafter,
            draft_count,
            draft_after,
            true,
            should_abort,
        )
    }

    /// Like [`Self::run_prefill_overlap_release_multi`], also checking
    /// `should_abort` before each prompt chunk. Used by serving so long
    /// overlapped prefills both drop consumed `multi_bf16` buffers and abort
    /// promptly when the client disconnects.
    pub fn run_prefill_overlap_release_multi_cancellable(
        &mut self,
        prompt_ids: &[i64],
        chunk_size: usize,
        drafter: Option<&mut MtpDrafter<'ctx1>>,
        draft_count: usize,
        draft_after: bool,
        should_abort: &mut dyn FnMut() -> bool,
    ) -> Result<Option<PrefillOutput>, ExecutorError> {
        self.run_prefill_overlap_inner(
            prompt_ids,
            chunk_size,
            drafter,
            draft_count,
            draft_after,
            false,
            should_abort,
        )
    }

    fn run_prefill_overlap_inner(
        &mut self,
        prompt_ids: &[i64],
        chunk_size: usize,
        mut drafter: Option<&mut MtpDrafter<'ctx1>>,
        draft_count: usize,
        draft_after: bool,
        retain_multi: bool,
        should_abort: &mut dyn FnMut() -> bool,
    ) -> Result<Option<PrefillOutput>, ExecutorError> {
        let limit = self
            .rank0
            .max_step_tokens()
            .min(self.rank1.max_step_tokens());
        if prompt_ids.is_empty() || chunk_size == 0 || chunk_size > limit {
            return Err(ExecutorError::InvalidBatch(format!(
                "overlapped prefill needs a nonempty prompt and chunks in 1..={limit}"
            )));
        }
        let chunks: Vec<&[i64]> = prompt_ids.chunks(chunk_size).collect();
        let (job_tx, job_rx) = std::sync::mpsc::channel();
        let (copy_tx, copy_rx) = std::sync::mpsc::channel();
        let (ack_tx, ack_rx) = std::sync::mpsc::channel();
        let rank0 = &mut self.rank0;
        let rank1 = &mut self.rank1;
        let request0 = self.request0;
        let request1 = self.request1;
        let payload_mode = self.payload_mode;
        let phase_timing = self.phase_timing;
        let double_buffer = payload_mode == PpPayloadMode::Peer && rank0.has_peer_staging();
        let lossless_pack = payload_mode == PpPayloadMode::Peer
            && rank0.has_peer_lossless_pack()
            && rank1.has_peer_lossless_unpack();
        let async_dma = double_buffer && rank1.has_peer_async_dma() && !lossless_pack;
        let (next_dma_tx, next_dma_rx) = if async_dma {
            let (tx, rx) = std::sync::mpsc::channel::<NextPeerDma>();
            (Some(tx), Some(rx))
        } else {
            (None, None)
        };
        let outcome = std::thread::scope(|scope| {
            let worker = OverlapRank1Worker {
                rank1,
                request1,
                drafter: drafter.as_deref_mut(),
                draft_count,
                draft_after,
                retain_multi,
                payload_mode,
                phase_timing,
                jobs: job_rx,
                copy_done: copy_tx,
                copy_ack: ack_rx,
                next_dma_rx,
            };
            let handle = scope.spawn(move || worker.run());
            // Keep `copy_rx` alive past `handle.join()` while dropping `ack_tx`,
            // `next_dma_tx`, and `job_tx` before joining so errors/aborts never
            // deadlock `PeerCopyAck` or `EventAck`.
            let produced = {
                let ack_tx = ack_tx;
                let next_dma_tx = next_dma_tx;
                (|| {
                    for (index, chunk) in chunks.iter().enumerate() {
                        if should_abort() {
                            return Ok(true);
                        }
                        let tokens = chunk.len();
                        let input0 = DecodeRequest {
                            request: request0,
                            tokens_bf16: Vec::new(),
                            token_ids: chunk.to_vec(),
                            entry_pending: None,
                            layer_inputs: Vec::new(),
                            mtp_glue: None,
                            device_inputs: false,
                        };
                        let rank0_started = Instant::now();
                        let (mut output0, timing0) = if double_buffer {
                            let mut r0_ready_ack = EventAck {
                                event: None,
                                ack: None,
                            };
                            let stepped = rank0.step_generation_with_peer_staging_and_post_launch(
                                &[input0],
                                super::StepKind::GenerationPrompt,
                                None,
                                &[(request0, tokens)],
                                |exec| {
                                    if index > 0 {
                                        let event = copy_rx.recv().map_err(|_| {
                                            ExecutorError::InvalidBatch(
                                                "rank-1 worker exited before publishing its payload copy"
                                                    .into(),
                                            )
                                        })?;
                                        exec.wait_for_peer_payload(event)?;
                                        let _ = ack_tx.send(());
                                    }
                                    Ok(())
                                },
                                |exec| {
                                    if async_dma && index > 0
                                        && let Some(tx) = next_dma_tx.as_ref()
                                    {
                                        let ready_event = exec.record_stream_event()?;
                                        let handle = exec.peer_staging_handle(0, tokens)?;
                                        let raw = ready_event.raw_handle();
                                        let (r0_ack_tx, r0_ack_rx) = std::sync::mpsc::channel();
                                        r0_ready_ack = EventAck {
                                            event: Some(ready_event),
                                            ack: Some(r0_ack_rx),
                                        };
                                        let _ = tx.send(NextPeerDma {
                                            r0_ready_event: raw,
                                            rows: vec![(handle, tokens)],
                                            ack_tx: r0_ack_tx,
                                        });
                                    }
                                    Ok(())
                                },
                            );
                            drop(r0_ready_ack);
                            match stepped {
                                Ok(stepped) => stepped,
                                Err(error) => {
                                    let _ = rank0.resolve_failed_generation_step(request0);
                                    return Err(error);
                                }
                            }
                        } else {
                            if index > 0 && payload_mode == PpPayloadMode::Peer {
                                let event = copy_rx.recv().map_err(|_| {
                                    ExecutorError::InvalidBatch(
                                        "rank-1 worker exited before publishing its payload copy"
                                            .into(),
                                    )
                                })?;
                                rank0.wait_for_peer_payload(event)?;
                                let _ = ack_tx.send(());
                            }
                            let stepped = if lossless_pack {
                                rank0.step_generation_with_peer_pack_and_post_launch(
                                    &[input0],
                                    super::StepKind::GenerationPrompt,
                                    None,
                                    &[(request0, tokens)],
                                    |_| Ok(()),
                                )
                            } else {
                                rank0.step_generation_prompt(
                                    &[input0],
                                    payload_mode != PpPayloadMode::Peer,
                                    true,
                                )
                            };
                            match stepped {
                                Ok(stepped) => stepped,
                                Err(error) => {
                                    let _ = rank0.resolve_failed_generation_step(request0);
                                    return Err(error);
                                }
                            }
                        };
                        let rank0_wall_seconds = rank0_started.elapsed().as_secs_f64();
                        let payload = match payload_mode {
                            PpPayloadMode::Host => Ok(Rank0Payload::Host(std::mem::take(
                                &mut output0.requests[0].payload_bf16,
                            ))),
                            PpPayloadMode::Peer if double_buffer => {
                                let raw = rank0.peer_staging_handle(0, tokens);
                                if lossless_pack {
                                    raw.and_then(|h| rank0.peer_packed_payload_handle(tokens, h))
                                        .map(Rank0Payload::Peer)
                                } else {
                                    raw.map(Rank0Payload::Peer)
                                }
                            }
                            PpPayloadMode::Peer => {
                                let raw = rank0.peer_payload_handle(request0, tokens);
                                if lossless_pack {
                                    raw.and_then(|h| rank0.peer_packed_payload_handle(tokens, h))
                                        .map(Rank0Payload::Peer)
                                } else {
                                    raw.map(Rank0Payload::Peer)
                                }
                            }
                        };
                        let commit_started = Instant::now();
                        let committed = rank0.commit(request0, tokens - 1);
                        let commit_rank0_seconds = commit_started.elapsed().as_secs_f64();
                        committed?;
                        let job = Rank1Job {
                            token_ids: chunk.to_vec(),
                            next_first: chunks.get(index + 1).map(|next| next[0]),
                            is_last: index + 1 == chunks.len(),
                            payload: payload?,
                            timing0,
                            rank0_wall_seconds,
                            commit_rank0_seconds,
                        };
                        job_tx.send(job).map_err(|_| {
                            ExecutorError::InvalidBatch(
                                "rank-1 worker exited before accepting a prefill chunk".into(),
                            )
                        })?;
                    }
                    Ok(false)
                })()
            };
            drop(job_tx);
            let worker_result = handle.join().map_err(|_| {
                ExecutorError::InvalidBatch("rank-1 prefill worker panicked".to_owned())
            })?;
            match (produced, worker_result) {
                (Err(_), Err(worker_error)) => Err(worker_error),
                (Err(error), Ok(_)) => Err(error),
                (Ok(true), Ok(_)) => Ok(None),
                (Ok(true), Err(worker_error)) => Err(worker_error),
                (Ok(false), Ok(output)) => Ok(Some(output)),
                (Ok(false), Err(worker_error)) => Err(worker_error),
            }
        });
        if async_dma {
            let _ = self.rank1.drain_peer_async_dma();
        }
        if outcome.is_err()
            && let Some(drafter) = drafter.as_deref()
        {
            let _ = drafter.drain_mtp_embed_async_dma();
        }
        outcome
    }

    /// Peer-access capability between the two rank devices (probe only;
    /// [`Self::configure_payload`] acts on it).
    pub fn peer_access(&self) -> Result<PeerAccess, ExecutorError> {
        let ordinal0 = self.rank0.context.device_info().ordinal;
        let ordinal1 = self.rank1.context.device_info().ordinal;
        Ok(PeerAccess {
            rank0_to_rank1: self.rank0.context.can_access_peer(ordinal1)?,
            rank1_to_rank0: self.rank1.context.can_access_peer(ordinal0)?,
        })
    }

    /// Commits the pending step on both ranks through input-token index
    /// `accepted` (the executor's commit contract).
    pub fn commit(&mut self, accepted: usize) -> Result<(), ExecutorError> {
        if self.phase_timing {
            let started = Instant::now();
            self.rank0.commit(self.request0, accepted)?;
            let rank0_seconds = started.elapsed().as_secs_f64();
            let started = Instant::now();
            self.rank1.commit(self.request1, accepted)?;
            self.last_commit_seconds = (rank0_seconds, started.elapsed().as_secs_f64());
            return Ok(());
        }
        self.rank0.commit(self.request0, accepted)?;
        self.rank1.commit(self.request1, accepted)
    }

    /// One MTP verify round (docs/mtp.md): steps `[current, drafts...]` on
    /// both ranks, greedily accepts against rank 1's per-row argmax, and
    /// commits both ranks through the accepted prefix (commit index =
    /// accepted count, covering `current` plus the accepted drafts — the
    /// exact state a plain `run_chunk` of those tokens would leave).
    /// Requires rank 1 loaded with `head_multi` so `step.argmax` is filled.
    pub fn verify_round(
        &mut self,
        current: i64,
        drafts: &[i32],
        rank0_streams: Vec<u16>,
    ) -> Result<(Accepted, TwoRankStep), ExecutorError> {
        let mut input = vec![current];
        input.extend(drafts.iter().map(|id| i64::from(*id)));
        let mut step = self.run_verify(input, rank0_streams)?;
        let accept_started = Instant::now();
        let accepted = greedy_accept(drafts, &step.argmax)?;
        if self.phase_timing {
            step.accept_seconds = accept_started.elapsed().as_secs_f64();
        }
        self.commit(accepted.count)?;
        if self.phase_timing {
            step.commit_rank0_seconds = self.last_commit_seconds.0;
            step.commit_rank1_seconds = self.last_commit_seconds.1;
        }
        Ok((accepted, step))
    }

    /// Rank 0's PLE n-gram context (the two tokens before its next step).
    pub fn rank0_ngram_context(&self) -> Result<[i64; 2], ExecutorError> {
        self.rank0.ngram_context(self.request0)
    }

    /// Best-effort early page-in of rank 0's host rows for the next
    /// verify step `[current, drafts...]` (PLE n-gram rows + embedding
    /// rows). MTP drivers call this while the drafter (rank 1) produces
    /// the drafts, so rank 0's gather in `run_verify` finds the pages
    /// resident; a prefix of the drafts prefetches exactly that prefix's
    /// rows. Pure hint — errors are dropped, semantics unchanged.
    pub fn prefetch_rank0_verify(&self, current: i64, drafts: &[i32]) {
        let mut ids = vec![current];
        ids.extend(drafts.iter().map(|id| i64::from(*id)));
        let _ = self.rank0.prefetch_token_inputs(self.request0, &ids);
    }

    #[cfg(test)]
    pub(crate) fn rank0_executor(&self) -> &Layer0Executor<'ctx0> {
        &self.rank0
    }

    #[cfg(test)]
    pub(crate) fn rank0_request(&self) -> Request {
        self.request0
    }

    pub fn committed_positions(&self) -> Result<(i64, i64), ExecutorError> {
        Ok((
            self.rank0.committed_position(self.request0)?,
            self.rank1.committed_position(self.request1)?,
        ))
    }

    pub fn release(mut self) -> Result<(), ExecutorError> {
        self.rank1.drain_peer_async_dma()?;
        self.rank0.release(self.request0)?;
        self.rank1.release(self.request1)
    }

    /// Converts into the batched generator (Unit GGG): releases the
    /// single request pair and hands both ranks, the configured payload
    /// mode and the phase-timing flag over unchanged. `sm80-serve
    /// --max-batch > 1` loads through the usual path, then converts.
    pub fn into_batched(mut self) -> Result<BatchedGenerator<'ctx0, 'ctx1>, ExecutorError> {
        self.rank1.drain_peer_async_dma()?;
        self.rank0.release(self.request0)?;
        self.rank1.release(self.request1)?;
        let this = std::mem::ManuallyDrop::new(self);
        // Exhaustively bind every field so adding a non-Copy field requires
        // updating this `ManuallyDrop` transfer.
        let TwoRankGenerator {
            rank0,
            rank1,
            request0: _,
            request1: _,
            payload_mode,
            phase_timing,
            last_commit_seconds: _,
        } = &*this;
        let payload_mode = *payload_mode;
        let phase_timing = *phase_timing;
        // SAFETY: `this` is wrapped in `ManuallyDrop` so `TwoRankGenerator::drop`
        // will not run (we already drained `peer_dma` above), `rank0` and `rank1`
        // are moved out once, and all remaining fields are `Copy` with no drop glue.
        let (rank0, rank1) = unsafe { (std::ptr::read(rank0), std::ptr::read(rank1)) };
        Ok(BatchedGenerator {
            rank0,
            rank1,
            payload_mode,
            phase_timing,
            pipeline_decode: false,
            decode_steps: 0,
            prefill_overlap: PrefillOverlap::Disabled,
            device1_worker: None,
            prefill_lookahead: None,
            prefill_lookahead_hits: 0,
            pending_rank0_commits: None,
            pending_rank0_tree_commit: None,
        })
    }

    /// Releases both rank requests and acquires fresh zeroed ones, so one
    /// loaded generator can serve the next request (sm80-serve). Requires
    /// no pending step, exactly the state after a committed chunk/round.
    /// The payload mode (and its peer-access enable) is kept.
    pub fn reset(&mut self) -> Result<(), ExecutorError> {
        self.rank1.drain_peer_async_dma()?;
        self.rank0.release(self.request0)?;
        self.rank1.release(self.request1)?;
        self.request0 = self.rank0.acquire()?;
        self.rank0.initialize_fresh(self.request0)?;
        self.request1 = self.rank1.acquire()?;
        self.rank1.initialize_fresh(self.request1)
    }
}

/// One admitted request's slot pair, one [`Request`] per rank. The two
/// ranks acquire independently, so the slot indices need not match.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BatchedRequest {
    pub rank0: Request,
    pub rank1: Request,
}

/// One committed prefill chunk's drafter-facing outputs (Unit III): the
/// greedy token after the chunk plus rank 1's pre-mixer multi rows
/// (`[tokens, 10240]`), the rows a drafter absorb consumes. Requires
/// rank 1 loaded with `head_multi`; otherwise `multi_bf16` is empty.
#[derive(Clone, Debug)]
pub struct BatchedPrefillChunk {
    pub next_token: i32,
    pub multi_bf16: Vec<u16>,
}

/// One request's outcome of a batched MTP verify step: its greedy
/// acceptance against its own argmax rows, and its `(1 + K)` pre-mixer
/// multi rows for the next drafter absorb. The rows stay on rank 1's
/// device, so the absorb must run before rank 1 steps again.
#[derive(Clone, Debug)]
pub struct BatchedVerifyOutcome {
    pub accepted: Accepted,
    pub multi: super::DeviceMultiRows,
    /// The forced rows the round reached where the model chose another
    /// token, with that token ([`forced_accept`]).
    pub replaced: ForcedRows,
}

#[derive(Clone, Debug, Default)]
pub struct BatchedVerifyTiming {
    pub rank0: StepTiming,
    pub rank1: StepTiming,
    /// Host wall time enqueueing the peer payload copies; zero in host mode.
    pub peer_copy_seconds: f64,
    pub accept_seconds: f64,
    pub commit_rank0_seconds: f64,
    pub commit_rank1_seconds: f64,
}

/// One request group's verify after only rank 0 has stepped (Unit OOO,
/// pipelined batched MTP). The listed slots hold a pending step on
/// rank 0 — stepped, payload extracted, not yet committed — until
/// [`BatchedGenerator::verify_finish_pending`] or
/// [`BatchedGenerator::verify_pipeline_step`] runs rank 1, accepts,
/// commits both ranks, and drafts the next round. In host mode the
/// payload is the concatenated per-request payload rows; in peer mode
/// it is a raw handle into rank 0's `streams_a` row 0 (the group was
/// stepped as its own batch, so its rows are compact from row 0),
/// which the next rank-0 step must not overwrite until rank 1's copy
/// has been waited on (see `verify_pipeline_step`).
pub struct PendingVerify {
    requests: Vec<BatchedRequest>,
    token_ids: Vec<Vec<i64>>,
    drafts: Vec<Vec<i32>>,
    /// Pre-step 2-token PLE n-gram contexts captured on rank 0 at stage time,
    /// so GPU 1's worker can compute exact post-commit contexts for async prefetch.
    ngram_contexts: Vec<[i64; 2]>,
    /// Each request's forced rows, applied when the group is accepted.
    forced: Vec<ForcedRows>,
    payload: Rank0Payload,
    rows: usize,
    timing0: StepTiming,
    rank0_wall_seconds: f64,
}

impl PendingVerify {
    pub fn requests(&self) -> &[BatchedRequest] {
        &self.requests
    }
}

/// A finished pipelined group: verify outcomes and next drafts in the
/// group's input order, with the phase timing of both ranks' steps.
pub struct MtpPipelineFinish {
    pub outcomes: Vec<BatchedVerifyOutcome>,
    pub next_drafts: Vec<Vec<i32>>,
    /// Uniform draft count verified by this pipelined group (`rows - 1`).
    pub verified_drafts: usize,
    pub timing: BatchedVerifyTiming,
    /// Wall time of the device-1 work before drafting (peer copy,
    /// rank-1 step, accept, rank-1 commit).
    pub verify_wall_seconds: f64,
    /// Wall time of the drafter round on device 1.
    pub draft_wall_seconds: f64,
    /// Total wall time on the device-1 side (verify + draft).
    pub device1_wall_seconds: f64,
    /// Rank 0's staged wall time for this group, spent in the earlier
    /// staging call.
    pub rank0_wall_seconds: f64,
}

/// Wall-time split of one concurrent pipeline step, for the overlap
/// accounting in the batched-MTP log: `device0 + device1 - wall` is
/// the time the two devices' host-visible work overlapped.
#[derive(Clone, Copy, Debug, Default)]
pub struct MtpPipelineStepTiming {
    pub wall_seconds: f64,
    pub device0_seconds: f64,
    pub device1_seconds: f64,
}

/// Multi-request counterpart of [`TwoRankGenerator`] for continuous
/// batching (Unit GGG, docs/batched-serving.md). It owns no request up
/// front: callers [`Self::admit`] up to [`Self::slot_count`] requests, prefill
/// serially with [`Self::prefill_chunk`] or together with
/// [`Self::prefill_chunks`], and decode every admitted request with
/// [`Self::decode_step`] (one token per request, flattened rows on both
/// ranks, the PP payload covering all rows in host or peer mode).
/// [`Self::release`] frees a request's slots
/// on both ranks at EOS, the token cap, or cancellation.
///
/// Error contract: a failed `prefill_chunk`/`decode_step` resolves every
/// involved pending step (committing the stepped tokens) before the
/// error returns, so every involved request stays releasable and no slot
/// is left with `StepPending`. The stepped positions are meaningless
/// after such an error; callers release the requests.
pub struct BatchedGenerator<'ctx0, 'ctx1> {
    rank0: Layer0Executor<'ctx0>,
    rank1: Layer0Executor<'ctx1>,
    payload_mode: PpPayloadMode,
    phase_timing: bool,
    pipeline_decode: bool,
    decode_steps: u64,
    prefill_overlap: PrefillOverlap,
    device1_worker: Option<Device1Worker>,
    /// Pre-gathered host PLE + embed rows for the next single-request prefill chunk,
    /// built on CPU during Rank 0's previous GPU execution (Wave Q16 Part B).
    prefill_lookahead: Option<super::PreparedPleAndEmbed>,
    prefill_lookahead_hits: u64,
    /// Wave D4 (`--fast-commit`): rank-0 commits deferred from `verify_step_timed_defer_rank0`
    /// so GPU 0's commit enqueues during GPU 1's draft wait (`post_launch`) with zero extra threads.
    pending_rank0_commits: Option<Vec<(Request, usize)>>,
    /// Deferred solo rank-0 tree commit (`--mtp-tree` + `--fast-commit`), flushed alongside
    /// `pending_rank0_commits` during GPU 1's draft absorb overlap window.
    pending_rank0_tree_commit: Option<(Request, Vec<usize>)>,
}

/// Graph step counters are logged this often; serve exits by signal, so the
/// `Drop` log alone never appears.
const GRAPH_LOG_INTERVAL: u64 = 2048;

impl<'ctx0, 'ctx1> BatchedGenerator<'ctx0, 'ctx1> {
    pub fn new(
        rank0: Layer0Executor<'ctx0>,
        rank1: Layer0Executor<'ctx1>,
    ) -> Result<Self, ExecutorError> {
        let model = rank0.model_spec();
        if rank1.model_spec() != model {
            return Err(ExecutorError::InvalidPackage(format!(
                "rank 0 model {} does not match rank 1 model {}",
                model.name,
                rank1.model_spec().name
            )));
        }
        model.validate_pp_layers(rank0.layers(), rank1.layers())?;
        if !rank0.has_pipeline_payload() || !rank1.has_final_head() {
            return Err(ExecutorError::InvalidPackage(
                "two-rank generation needs the PP payload on rank 0 and the final head on rank 1"
                    .to_owned(),
            ));
        }
        Ok(Self {
            rank0,
            rank1,
            payload_mode: PpPayloadMode::Host,
            phase_timing: false,
            pipeline_decode: false,
            decode_steps: 0,
            prefill_overlap: PrefillOverlap::Disabled,
            device1_worker: None,
            prefill_lookahead: None,
            prefill_lookahead_hits: 0,
            pending_rank0_commits: None,
            pending_rank0_tree_commit: None,
        })
    }

    pub fn fast_commit(&self) -> bool {
        self.rank0.fast_commit()
    }

    pub fn mtp_tree_enabled(&self) -> bool {
        self.rank0.mtp_tree_config().enabled && self.rank1.mtp_tree_config().enabled
    }

    /// Flushes any deferred rank-0 commits queued by [`Self::verify_step_timed_defer_rank0`]
    /// or [`Self::verify_tree_step_timed`]. Returns the host elapsed seconds spent enqueuing
    /// rank-0 commits (or `0.0` if none).
    pub fn flush_deferred_rank0_commit(&mut self) -> Result<f64, ExecutorError> {
        self.draft_ranks().1()
    }

    /// Root proposals can read rank 1's committed history while rank 0 finishes the verify commit.
    pub(crate) fn draft_ranks(
        &mut self,
    ) -> (
        &Layer0Executor<'ctx1>,
        impl FnMut() -> Result<f64, ExecutorError> + '_,
    ) {
        let rank0 = &mut self.rank0;
        let linear = &mut self.pending_rank0_commits;
        let tree = &mut self.pending_rank0_tree_commit;
        (&self.rank1, move || {
            let mut elapsed = 0.0;
            if let Some(commits0) = linear.take() {
                let started = Instant::now();
                if let Err(error) = rank0.commit_many(&commits0) {
                    for (request, _) in commits0 {
                        let _ = rank0.resolve_failed_generation_step(request);
                    }
                    return Err(error);
                }
                elapsed += started.elapsed().as_secs_f64();
            }
            if let Some((request0, path)) = tree.take() {
                let started = Instant::now();
                if let Err(error) = rank0.commit_tree(request0, &path, false) {
                    let _ = rank0.resolve_failed_generation_step(request0);
                    return Err(error);
                }
                elapsed += started.elapsed().as_secs_f64();
            }
            Ok(elapsed)
        })
    }

    #[cfg(test)]
    pub(crate) fn has_deferred_rank0_commit(&self) -> bool {
        self.pending_rank0_commits.is_some() || self.pending_rank0_tree_commit.is_some()
    }

    pub fn payload_mode(&self) -> PpPayloadMode {
        self.payload_mode
    }

    /// Requests that can be admitted at once: a request takes one slot on each rank.
    pub fn slot_count(&self) -> usize {
        self.rank0.slot_count().min(self.rank1.slot_count())
    }

    pub fn set_phase_timing(&mut self, enabled: bool) {
        self.phase_timing = enabled;
    }

    pub fn set_pipeline_decode(&mut self, enabled: bool) {
        self.pipeline_decode = enabled;
    }

    /// Enables [`Self::prefill_overlapped`] (`--pp-overlap-prefill` with
    /// `--max-batch > 1`). Default off: every other entry point is unchanged.
    pub fn set_overlap_prefill(&mut self, enabled: bool) -> Result<(), ExecutorError> {
        if !enabled {
            self.prefill_lookahead = None;
            self.rank1.drain_peer_async_dma()?;
        }
        self.prefill_overlap.set_enabled(enabled)
    }

    pub fn overlap_prefill(&self) -> bool {
        self.prefill_overlap.enabled()
    }

    /// Number of overlapped prefill chunks that consumed a pre-staged Rank-0
    /// lookahead cache entry (Wave Q16 Part B).
    pub fn prefill_lookahead_hits(&self) -> u64 {
        self.prefill_lookahead_hits
    }

    /// Whether a prefill step is currently staged on rank 0 waiting for
    /// its rank-1 + drafter half.
    pub fn prefill_staged(&self) -> bool {
        self.prefill_overlap.staged().is_some()
    }

    /// Whether `request`'s latest prefill chunk is staged: run on rank 0,
    /// not yet on rank 1.
    pub fn prefill_staged_contains(&self, request: BatchedRequest) -> bool {
        self.prefill_overlap
            .staged()
            .is_some_and(|pending| pending.requests.contains(&request))
    }

    /// A staged prefill step owes rank 1 and the drafter its chunks and,
    /// in peer mode, still names rank 0's payload rows. Only the next
    /// overlapped prefill step or the drain may follow it.
    fn no_staged_prefill(&self, what: &str) -> Result<(), ExecutorError> {
        if self.prefill_overlap.staged().is_some() {
            return Err(ExecutorError::InvalidBatch(format!(
                "{what} needs the staged prefill step drained first"
            )));
        }
        Ok(())
    }

    /// Same payload-path selection as [`TwoRankGenerator::configure_payload`].
    pub fn configure_payload(
        &mut self,
        request: PpPeerRequest,
        probe: Option<PeerAccess>,
    ) -> Result<(PpPayloadMode, Option<String>), ExecutorError> {
        let selected = select_payload_mode(request, probe)?;
        if selected == PpPayloadMode::Host {
            self.payload_mode = PpPayloadMode::Host;
            let reason = (request == PpPeerRequest::Auto).then(|| match probe {
                Some(access) => format!(
                    "peer probe rank0->rank1={} rank1->rank0={}",
                    access.rank0_to_rank1, access.rank1_to_rank0
                ),
                None => "peer probe failed".to_owned(),
            });
            return Ok((PpPayloadMode::Host, reason));
        }
        let enabled = self
            .rank0
            .context
            .enable_peer_access(self.rank1.context)
            .and_then(|()| self.rank1.context.enable_peer_access(self.rank0.context));
        match enabled {
            Ok(()) => {
                self.payload_mode = PpPayloadMode::Peer;
                Ok((PpPayloadMode::Peer, None))
            }
            Err(error) if request == PpPeerRequest::Auto => {
                self.payload_mode = PpPayloadMode::Host;
                Ok((
                    PpPayloadMode::Host,
                    Some(format!("cuCtxEnablePeerAccess failed: {error}")),
                ))
            }
            Err(error) => Err(error.into()),
        }
    }

    pub fn peer_access(&self) -> Result<PeerAccess, ExecutorError> {
        let ordinal0 = self.rank0.context.device_info().ordinal;
        let ordinal1 = self.rank1.context.device_info().ordinal;
        Ok(PeerAccess {
            rank0_to_rank1: self.rank0.context.can_access_peer(ordinal1)?,
            rank1_to_rank0: self.rank1.context.can_access_peer(ordinal0)?,
        })
    }

    /// Acquires and zeroes a fresh slot on both ranks. On any failure the
    /// rank-0 slot (when acquired) is released again, so a failed admit
    /// leaks nothing.
    pub fn admit(&mut self) -> Result<BatchedRequest, ExecutorError> {
        self.flush_deferred_rank0_commit()?;
        let rank0 = self.rank0.acquire()?;
        let admitted = (|| {
            self.rank0.initialize_fresh(rank0)?;
            let rank1 = self.rank1.acquire()?;
            if let Err(error) = self.rank1.initialize_fresh(rank1) {
                let _ = self.rank1.release(rank1);
                return Err(error);
            }
            Ok(BatchedRequest { rank0, rank1 })
        })();
        if admitted.is_err() {
            let _ = self.rank0.release(rank0);
        }
        admitted
    }

    /// Forks `source`'s committed state into a fresh slot on both ranks
    /// ([`Layer0Executor::fork`]). A failed fork leaks nothing, as `admit`.
    pub fn fork(&mut self, source: BatchedRequest) -> Result<BatchedRequest, ExecutorError> {
        self.flush_deferred_rank0_commit()?;
        self.no_staged_prefill("a fork")?;
        self.prefill_lookahead = None;
        let rank0 = self.rank0.fork(source.rank0)?;
        match self.rank1.fork(source.rank1) {
            Ok(rank1) => Ok(BatchedRequest { rank0, rank1 }),
            Err(error) => {
                let _ = self.rank0.release(rank0);
                Err(error)
            }
        }
    }

    /// Releases both ranks' slots. Both releases are attempted even when
    /// the first fails; the first error wins.
    pub fn release(&mut self, request: BatchedRequest) -> Result<(), ExecutorError> {
        self.flush_deferred_rank0_commit()?;
        if self.prefill_staged_contains(request) {
            return Err(ExecutorError::InvalidBatch(
                "cannot release a request whose prefill chunk is staged before draining it"
                    .to_owned(),
            ));
        }
        self.prefill_lookahead = None;
        let rank0 = self.rank0.release(request.rank0);
        let rank1 = self.rank1.release(request.rank1);
        rank0.and(rank1)
    }

    /// Samples `request`'s tokens until its release (docs/sampling.md).
    /// Rank 1 draws them where it hands back its argmax ids, so the first
    /// token after prefill, decode steps and verify rows all sample.
    pub fn set_sampling(
        &mut self,
        request: BatchedRequest,
        sampling: super::sample::Sampling,
        reply_start: usize,
    ) -> Result<(), ExecutorError> {
        self.rank1
            .set_sampling(request.rank1, sampling, reply_start)
    }

    /// Hands `request` the proposals its next verify step's drafts were
    /// drawn from ([`BatchedMtpDrafter::take_proposals`]).
    pub fn set_draft_proposals(
        &mut self,
        request: BatchedRequest,
        proposals: Vec<super::sample::Proposal>,
    ) -> Result<(), ExecutorError> {
        self.rank1.set_draft_proposals(request.rank1, proposals)
    }

    /// Best-effort page-in of this request's next verify rows while its
    /// drafter runs. Prefixes hash exactly as the full verify step does.
    pub fn prefetch_rank0_verify(&self, request: BatchedRequest, current: i64, drafts: &[i32]) {
        let mut ids = vec![current];
        ids.extend(drafts.iter().map(|id| i64::from(*id)));
        let _ = self.rank0.prefetch_token_inputs(request.rank0, &ids);
    }

    /// Rank 0's current 2-token PLE n-gram context for `request`.
    /// When rank-0 commits are deferred under `--fast-commit`, previews the exact
    /// post-commit context on host without switching CUDA contexts.
    pub fn rank0_ngram_context(&self, request: BatchedRequest) -> Result<[i64; 2], ExecutorError> {
        if let Some((pending_req, path)) = &self.pending_rank0_tree_commit
            && *pending_req == request.rank0
        {
            return self
                .rank0
                .peek_post_commit_tree_ngram_context(request.rank0, path);
        }
        if let Some(commits) = &self.pending_rank0_commits
            && let Some(&(_, accepted)) = commits.iter().find(|(req, _)| *req == request.rank0)
        {
            return self
                .rank0
                .peek_post_commit_ngram_context(request.rank0, accepted);
        }
        self.rank0.ngram_context(request.rank0)
    }

    /// Cloneable async PLE/embedding prefetcher for rank 0 when `--fast-ple-stage` is active.
    pub fn rank0_ple_prefetcher(&self) -> Option<PlePrefetcher> {
        self.rank0.ple_prefetcher()
    }

    /// Current committed position of a rank-0 request handle, accounting for any
    /// deferred rank-0 commit (`--fast-commit`).
    pub fn rank0_committed_position(&self, request: Request) -> Result<i64, ExecutorError> {
        let mut pos0 = self.rank0.committed_position(request)?;
        if let Some((pending_req, path)) = &self.pending_rank0_tree_commit
            && *pending_req == request
        {
            pos0 += path.len() as i64;
        } else if let Some(commits) = &self.pending_rank0_commits
            && let Some(&(_, accepted)) = commits.iter().find(|(req, _)| *req == request)
        {
            pos0 += accepted as i64 + 1;
        }
        Ok(pos0)
    }

    pub fn committed_positions(
        &self,
        request: BatchedRequest,
    ) -> Result<(i64, i64), ExecutorError> {
        let pos0 = self.rank0_committed_position(request.rank0)?;
        Ok((pos0, self.rank1.committed_position(request.rank1)?))
    }

    fn resolve_pending(&mut self, requests: &[BatchedRequest]) {
        let _ = self.flush_deferred_rank0_commit();
        for request in requests {
            let _ = self.rank0.resolve_failed_generation_step(request.rank0);
        }
        for request in requests {
            let _ = self.rank1.resolve_failed_generation_step(request.rank1);
        }
    }

    pub fn set_skip_prefill_lm_head(&self, skip: bool) {
        self.rank1.set_skip_prefill_lm_head(skip);
    }

    /// Consumes any pending Rank-1 `streams_a` compaction event recorded by `commit_tree`
    /// so the GPU-1 MTP drafter stream can wait on it without a host CPU sync.
    pub(crate) fn take_rank1_streams_compact_event(&self) -> Option<usize> {
        self.rank1.take_tree_streams_compact_event()
    }

    /// Active sampling configuration for `request`, or `None` when decoding greedily.
    pub fn slot_sampling(&self, request: BatchedRequest) -> Option<super::sample::Sampling> {
        self.rank1.slot_sampling(request.rank1)
    }

    /// Runs one prefill chunk of `request` on both ranks and commits
    /// every token; returns the greedy token after the chunk's last
    /// token. Chunks above `MAX_TOKENS` rows take the executor's
    /// single-request prefill path (eager, final-state-only), exactly
    /// like the serial generator's chunks. Other admitted requests are
    /// not stepped.
    pub fn prefill_chunk(
        &mut self,
        request: BatchedRequest,
        token_ids: &[i64],
    ) -> Result<i32, ExecutorError> {
        Ok(self
            .prefill_chunk_checked(request, token_ids, false)?
            .next_token)
    }

    /// [`Self::prefill_chunk`], additionally returning rank 1's multi
    /// rows for the chunk so the caller can absorb them into the
    /// request's drafter slot (Unit III). Rank 1 must run with
    /// `head_multi`; an empty or short multi result is an error here
    /// (after both ranks committed, matching `MtpDrafter::step_rows`),
    /// never a silent absorb of nothing.
    pub fn prefill_chunk_mtp(
        &mut self,
        request: BatchedRequest,
        token_ids: &[i64],
    ) -> Result<BatchedPrefillChunk, ExecutorError> {
        self.prefill_chunk_checked(request, token_ids, true)
    }

    fn prefill_chunk_checked(
        &mut self,
        request: BatchedRequest,
        token_ids: &[i64],
        require_multi: bool,
    ) -> Result<BatchedPrefillChunk, ExecutorError> {
        self.flush_deferred_rank0_commit()?;
        self.no_staged_prefill("a prefill chunk")?;
        self.prefill_lookahead = None;
        let limit = self
            .rank0
            .max_step_tokens()
            .min(self.rank1.max_step_tokens());
        if token_ids.is_empty() || token_ids.len() > limit {
            return Err(ExecutorError::InvalidBatch(format!(
                "a prefill chunk needs 1..={limit} tokens"
            )));
        }
        let chunk = match self.prefill_chunk_inner(request, token_ids) {
            Ok(chunk) => chunk,
            Err(error) => {
                self.resolve_pending(&[request]);
                return Err(error);
            }
        };
        let hc_w = self.rank1.model_spec().hc_width();
        if require_multi && chunk.multi_bf16.len() != token_ids.len() * hc_w {
            return Err(ExecutorError::InvalidBatch(
                "rank 1 returned no per-token multi rows for the drafter absorb \
                 (a head_multi rank 1 is required)"
                    .to_owned(),
            ));
        }
        Ok(chunk)
    }

    fn prefill_chunk_inner(
        &mut self,
        request: BatchedRequest,
        token_ids: &[i64],
    ) -> Result<BatchedPrefillChunk, ExecutorError> {
        let peer = self.payload_mode == PpPayloadMode::Peer;
        let input0 = DecodeRequest {
            request: request.rank0,
            tokens_bf16: Vec::new(),
            token_ids: token_ids.to_vec(),
            entry_pending: None,
            layer_inputs: Vec::new(),
            mtp_glue: None,
            device_inputs: false,
        };
        let (mut output0, _) = self.rank0.step_generation_prompt(&[input0], !peer, true)?;
        let (payload, peer_events) = if peer {
            let events = self.rank1.copy_peer_payload_into_inputs(
                &self.rank0,
                request.rank0,
                token_ids.len(),
                self.phase_timing,
            )?;
            (Vec::new(), events)
        } else {
            (std::mem::take(&mut output0.requests[0].payload_bf16), None)
        };
        let input1 = DecodeRequest {
            request: request.rank1,
            tokens_bf16: payload,
            token_ids: token_ids.to_vec(),
            entry_pending: None,
            layer_inputs: Vec::new(),
            mtp_glue: None,
            device_inputs: peer,
        };
        let (output1, _) = self.rank1.step_generation_prompt(&[input1], true, true)?;
        // Reading the copy's events after rank 1's synchronized step adds
        // no synchronization; it also surfaces a copy-side error here.
        let _ = peer_events.map(|events| events.gpu_seconds()).transpose()?;
        let next_token = output1.requests[0].next_token.ok_or_else(|| {
            ExecutorError::InvalidBatch("rank 1 returned no greedy token".to_owned())
        })?;
        let multi_bf16 = output1.requests[0].multi_bf16.clone();
        self.rank0.commit(request.rank0, token_ids.len() - 1)?;
        self.rank1.commit(request.rank1, token_ids.len() - 1)?;
        Ok(BatchedPrefillChunk {
            next_token,
            multi_bf16,
        })
    }

    /// Prefills every `(request, chunk)` in one flattened, eager step per
    /// rank. Every chunk commits whole through one `commit_many` per rank.
    pub fn prefill_chunks(
        &mut self,
        chunks: &[(BatchedRequest, &[i64])],
    ) -> Result<Vec<i32>, ExecutorError> {
        Ok(self
            .prefill_chunks_checked(chunks, false)?
            .into_iter()
            .map(|chunk| chunk.next_token)
            .collect())
    }

    /// [`Self::prefill_chunks`], returning each request's multi rows for a
    /// subsequent flattened drafter absorb.
    pub fn prefill_chunks_mtp(
        &mut self,
        chunks: &[(BatchedRequest, &[i64])],
    ) -> Result<Vec<BatchedPrefillChunk>, ExecutorError> {
        self.prefill_chunks_checked(chunks, true)
    }

    fn prefill_chunks_checked(
        &mut self,
        chunks: &[(BatchedRequest, &[i64])],
        require_multi: bool,
    ) -> Result<Vec<BatchedPrefillChunk>, ExecutorError> {
        self.flush_deferred_rank0_commit()?;
        self.no_staged_prefill("a prefill step")?;
        self.prefill_lookahead = None;
        let limit = self
            .rank0
            .max_step_tokens()
            .min(self.rank1.max_step_tokens());
        let total: usize = chunks.iter().map(|(_, ids)| ids.len()).sum();
        if chunks.is_empty()
            || chunks.len() > super::MAX_REQUESTS
            || total > limit
            || chunks
                .iter()
                .any(|(_, ids)| ids.is_empty() || ids.len() > limit)
        {
            return Err(ExecutorError::InvalidBatch(format!(
                "batched prefill needs nonempty chunks and at most {limit} flattened rows, got {total}"
            )));
        }
        let requests: Vec<_> = chunks.iter().map(|(request, _)| *request).collect();
        let outputs = match self.prefill_chunks_inner(chunks) {
            Ok(outputs) => outputs,
            Err(error) => {
                self.resolve_pending(&requests);
                return Err(error);
            }
        };
        let hc_w = self.rank1.model_spec().hc_width();
        if require_multi
            && outputs
                .iter()
                .zip(chunks)
                .any(|(output, (_, ids))| output.multi_bf16.len() != ids.len() * hc_w)
        {
            return Err(ExecutorError::InvalidBatch(
                "rank 1 returned no per-token multi rows for the drafter absorb \
                 (a head_multi rank 1 is required)"
                    .to_owned(),
            ));
        }
        Ok(outputs)
    }

    fn prefill_chunks_inner(
        &mut self,
        chunks: &[(BatchedRequest, &[i64])],
    ) -> Result<Vec<BatchedPrefillChunk>, ExecutorError> {
        let peer = self.payload_mode == PpPayloadMode::Peer;
        let batch0: Vec<DecodeRequest> = chunks
            .iter()
            .map(|(request, ids)| DecodeRequest {
                request: request.rank0,
                tokens_bf16: Vec::new(),
                token_ids: ids.to_vec(),
                entry_pending: None,
                layer_inputs: Vec::new(),
                mtp_glue: None,
                device_inputs: false,
            })
            .collect();
        let lossless_pack =
            peer && self.rank0.has_peer_lossless_pack() && self.rank1.has_peer_lossless_unpack();
        let rows: Vec<_> = chunks
            .iter()
            .map(|(request, ids)| (request.rank0, ids.len()))
            .collect();
        let total_rows: usize = rows.iter().map(|(_, n)| *n).sum();
        let (mut output0, _) = if lossless_pack {
            self.rank0.step_generation_with_peer_pack_and_post_launch(
                &batch0,
                super::StepKind::GenerationPrefill,
                None,
                &rows,
                |_| Ok(()),
            )?
        } else if peer {
            self.rank0
                .step_generation_prefill_timed_keep_payload(&batch0)?
        } else {
            self.rank0.step_generation_prefill_timed(&batch0)?
        };
        let (batch1, peer_events) = if peer {
            let events = if lossless_pack {
                let raw_fallback = self.rank0.peer_payload_handle(rows[0].0, rows[0].1)?;
                let handle = self
                    .rank0
                    .peer_packed_payload_handle(total_rows, raw_fallback)?;
                if handle.packed_bytes.is_some() {
                    self.rank1
                        .copy_peer_payload_handle_into_inputs(
                            handle,
                            total_rows,
                            self.phase_timing,
                        )?
                        .into_peer_copy_events()
                } else {
                    self.rank1.copy_peer_payload_into_inputs_batch(
                        &self.rank0,
                        &rows,
                        self.phase_timing,
                    )?
                }
            } else {
                self.rank1.copy_peer_payload_into_inputs_batch(
                    &self.rank0,
                    &rows,
                    self.phase_timing,
                )?
            };
            let batch = chunks
                .iter()
                .map(|(request, ids)| DecodeRequest {
                    request: request.rank1,
                    tokens_bf16: Vec::new(),
                    token_ids: ids.to_vec(),
                    entry_pending: None,
                    layer_inputs: Vec::new(),
                    mtp_glue: None,
                    device_inputs: true,
                })
                .collect();
            (batch, events)
        } else {
            let hc_w = self.rank0.model_spec().hc_width();
            let mut batch = Vec::with_capacity(chunks.len());
            for (index, (request, ids)) in chunks.iter().enumerate() {
                let payload = std::mem::take(&mut output0.requests[index].payload_bf16);
                if payload.len() != ids.len() * hc_w {
                    return Err(ExecutorError::InvalidBatch(
                        "rank 0 returned the wrong prefill payload row count".to_owned(),
                    ));
                }
                batch.push(DecodeRequest {
                    request: request.rank1,
                    tokens_bf16: payload,
                    token_ids: ids.to_vec(),
                    entry_pending: None,
                    layer_inputs: Vec::new(),
                    mtp_glue: None,
                    device_inputs: false,
                });
            }
            (batch, None)
        };
        let (output1, _) = self.rank1.step_generation_prefill_timed(&batch1)?;
        let _ = peer_events.map(|events| events.gpu_seconds()).transpose()?;
        let mut outputs = Vec::with_capacity(chunks.len());
        let mut commits0 = Vec::with_capacity(chunks.len());
        let mut commits1 = Vec::with_capacity(chunks.len());
        for ((request, ids), output) in chunks.iter().zip(output1.requests) {
            let next_token = output.next_token.ok_or_else(|| {
                ExecutorError::InvalidBatch("rank 1 returned no greedy token".to_owned())
            })?;
            commits0.push((request.rank0, ids.len() - 1));
            commits1.push((request.rank1, ids.len() - 1));
            outputs.push(BatchedPrefillChunk {
                next_token,
                multi_bf16: output.multi_bf16,
            });
        }
        self.rank0.commit_many(&commits0)?;
        self.rank1.commit_many(&commits1)?;
        Ok(outputs)
    }

    /// One overlapped prefill step (`--pp-overlap-prefill` in the batched
    /// path): runs `inputs` on rank 0 only (step and commit, on this
    /// thread) and stages them, while a scoped device-1 worker finishes
    /// the step staged by the previous call (rank-1 step and commit, the
    /// drafter absorb). `flattened` selects the multi-request step of
    /// [`Self::prefill_chunks`]; otherwise `inputs` is one request's
    /// chunk, stepped as [`Self::prefill_chunk`] steps it. In peer mode
    /// rank 0 enqueues `cuStreamWaitEvent` on the worker's payload-copy
    /// completion event before its first launch, so it cannot overwrite
    /// the `streams_a` rows the copy is reading.
    ///
    /// Per request, rank 0, rank 1 and the drafter each see exactly the
    /// unflagged step and commit sequence; only the interleaving across
    /// devices changes. The finished step's outcome is dropped: a step
    /// whose token or drafts are needed is drained instead. Invalid
    /// `inputs` are rejected with the staged step left in place. Until [`Self::prefill_drain`] or the next call finishes the staged
    /// step, every other step, a fork, and a release of a staged request
    /// are rejected. On error nothing stays staged or pending.
    pub fn prefill_overlapped(
        &mut self,
        drafter: Option<&mut BatchedMtpDrafter<'_>>,
        inputs: &[PrefillStepInput<'_>],
        flattened: bool,
        draft_count: usize,
    ) -> Result<(), ExecutorError> {
        self.prefill_overlapped_with_hint(drafter, inputs, flattened, draft_count, None)
    }

    /// [`Self::prefill_overlapped`], additionally accepting an optional lookahead
    /// hint `(request, next_chunk_token_ids)` for the next single-request prefill
    /// chunk (Wave Q16 Part B). Under `--fast-pipeline-stage`, Rank 0 pre-gathers
    /// the hinted chunk's pure-host PLE + embedding rows inside `post_launch`
    /// while GPU 0 executes the current chunk (after enqueuing `wait_for_peer_payload`
    /// + `copy_streams_a_to_peer_staging` when `--pp-peer-double-buffer` is active).
    /// On the next call, the cache is consumed only when `(request, position,
    /// ngram_context, token_ids)` match 100% identically; otherwise it is discarded.
    pub fn prefill_overlapped_with_hint(
        &mut self,
        mut drafter: Option<&mut BatchedMtpDrafter<'_>>,
        inputs: &[PrefillStepInput<'_>],
        flattened: bool,
        draft_count: usize,
        next_chunk_hint: Option<(BatchedRequest, &[i64])>,
    ) -> Result<(), ExecutorError> {
        if !self.prefill_overlap.enabled() {
            return Err(ExecutorError::InvalidBatch(
                "overlapped prefill is disabled".to_owned(),
            ));
        }
        self.flush_deferred_rank0_commit()?;
        let limit = self
            .rank0
            .max_step_tokens()
            .min(self.rank1.max_step_tokens());
        let total: usize = inputs.iter().map(|input| input.token_ids.len()).sum();
        let absorbing = inputs.iter().filter(|input| input.absorb.is_some()).count();
        if inputs.is_empty()
            || inputs.len() > if flattened { super::MAX_REQUESTS } else { 1 }
            || total > limit
            || inputs.iter().any(|input| input.token_ids.is_empty())
            || absorbing != if drafter.is_some() { inputs.len() } else { 0 }
        {
            return Err(ExecutorError::InvalidBatch(format!(
                "an overlapped prefill step needs nonempty chunks, at most {limit} flattened rows \
                 (one request unless flattened), and absorb inputs exactly with a drafter"
            )));
        }
        // Taken only once the call is accepted: a rejected call must leave
        // the staged step for the next one or the drain.
        let finish = self.prefill_overlap.take();
        let cached_lookahead = self.prefill_lookahead.take();
        let peer = self.payload_mode == PpPayloadMode::Peer;
        let fast = self.rank0.fast_pipeline_stage();
        let kind0 = if flattened {
            super::StepKind::GenerationPrefill
        } else {
            super::StepKind::GenerationPrompt
        };
        let lookahead_spec: Option<(Request, &[i64], &[i64])> = if (fast
            || self.rank0.has_packed_lookahead())
            && inputs.len() == 1
            && let Some((hint_req, hint_tokens)) = next_chunk_hint
            && hint_req == inputs[0].request
            && !hint_tokens.is_empty()
            && hint_tokens.len() <= limit
        {
            Some((hint_req.rank0, inputs[0].token_ids, hint_tokens))
        } else {
            None
        };
        let double_buffer = peer && self.rank0.has_peer_staging();
        let lossless_pack =
            peer && self.rank0.has_peer_lossless_pack() && self.rank1.has_peer_lossless_unpack();
        let async_dma = double_buffer && self.rank1.has_peer_async_dma() && !lossless_pack;
        let Some(finish) = finish else {
            let batch0 = build_prefill_rank0_batch(inputs);
            let (prepared, hit) = if cached_lookahead.is_some() {
                let (prepared, hit) = self.rank0.prepare_generation_staging_with_lookahead(
                    &batch0,
                    kind0,
                    cached_lookahead,
                )?;
                (Some(prepared), hit)
            } else {
                (None, false)
            };
            let mut next_lookahead: Option<super::PreparedPleAndEmbed> = None;
            let mut lookahead_hook = |exec: &Layer0Executor<'_>| {
                if let Some((hint_rank0, cur_tokens, hint_tokens)) = lookahead_spec
                    && let Ok(cur_ctx) = exec.ngram_context(hint_rank0)
                {
                    let next_ctx = advance_ngram_context_2(cur_ctx, cur_tokens);
                    next_lookahead = exec
                        .prepare_ple_and_embed_lookahead(
                            hint_rank0,
                            hint_tokens,
                            cur_tokens.len(),
                            Some(next_ctx),
                            kind0,
                        )
                        .ok()
                        .flatten();
                }
                Ok(())
            };
            let post_launch: Option<
                &mut dyn FnMut(&Layer0Executor<'_>) -> Result<(), ExecutorError>,
            > = lookahead_spec.is_some().then_some(&mut lookahead_hook);
            let staged = prefill_rank0_stage_with_hooks(
                &mut self.rank0,
                peer,
                inputs,
                flattened,
                &batch0,
                prepared,
                None,
                post_launch,
            )
            .inspect_err(|_| {
                for input in inputs {
                    let _ = self
                        .rank0
                        .resolve_failed_generation_step(input.request.rank0);
                }
            })?;
            // Wave P2: immediately kick off Chunk 0's P2P DMA onto GPU 1's dedicated DMA
            // stream into receive slot 0 while the scheduler prepares Chunk 1.
            if async_dma && let PrefillPayload::Peer(handles) = &staged.payload {
                let rows: Vec<_> = handles
                    .iter()
                    .copied()
                    .zip(&staged.token_ids)
                    .map(|(handle, ids)| (handle, ids.len()))
                    .collect();
                if let Err(error) =
                    self.rank1
                        .preload_peer_payload_async(None, 0, &rows, self.phase_timing)
                {
                    let _ = self.rank1.drain_peer_async_dma();
                    return Err(error);
                }
            }
            if hit {
                self.prefill_lookahead_hits += 1;
            }
            self.prefill_lookahead = next_lookahead;
            return self.prefill_overlap.stage(staged);
        };
        let job = PrefillRank1Job {
            pending: finish,
            draft_count,
            phase_timing: self.phase_timing,
        };
        let (copy_tx, copy_rx) = std::sync::mpsc::channel();
        let (ack_tx, ack_rx) = std::sync::mpsc::channel();
        let (next_dma_tx, next_dma_rx) = if async_dma {
            let (tx, rx) = std::sync::mpsc::channel::<NextPeerDma>();
            (Some(tx), Some(rx))
        } else {
            (None, None)
        };
        let step_result = if fast || self.rank0.has_packed_lookahead() {
            let worker_slot = self.device1_worker.get_or_insert_with(Device1Worker::spawn);
            let rank0 = &mut self.rank0;
            let rank1 = &mut self.rank1;
            let worker = PrefillRank1Worker {
                rank1,
                drafter: drafter.as_deref_mut(),
                job,
                copy_done: copy_tx,
                copy_ack: ack_rx,
                next_dma_rx,
            };
            // Keep `copy_rx` alive past `run_scoped` (matching the non-fast branch) so an early
            // `prepare_generation_staging` error is surfaced directly rather than masked by a
            // worker channel-disconnect error; `ack_tx` and `next_dma_tx` move into the parent
            // closure so dropping them on error unblocks `PeerCopyAck` and `next_dma_rx`.
            let (produced, worker_result) = worker_slot.run_scoped(
                move || worker.run(),
                || {
                    let ack_tx = ack_tx;
                    let mut next_dma_tx = next_dma_tx;
                    // Wave Q11 + Q16: prepare pure-host staging (consuming any matching
                    // pre-gathered PLE + embed lookahead from chunk k-1) BEFORE waiting on
                    // rank 1's peer-copy event. Safe because rank 0's prior prefill step
                    // already synchronized its stream and committed, and staging issues
                    // zero CUDA calls and never touches `streams_a`.
                    let batch0 = build_prefill_rank0_batch(inputs);
                    let (prepared, hit) = rank0.prepare_generation_staging_with_lookahead(
                        &batch0,
                        kind0,
                        cached_lookahead,
                    )?;
                    let mut next_lookahead: Option<super::PreparedPleAndEmbed> = None;
                    let mut after_copy_hook = |exec: &Layer0Executor<'_>| {
                        let _r0_ready_ack = if let Some(tx) = next_dma_tx.take() {
                            let ready_event = exec.record_stream_event()?;
                            let mut offset = 0usize;
                            let mut next_rows = Vec::with_capacity(inputs.len());
                            for input in inputs {
                                let tokens = input.token_ids.len();
                                next_rows.push((exec.peer_staging_handle(offset, tokens)?, tokens));
                                offset += tokens;
                            }
                            let raw = ready_event.raw_handle();
                            let (r0_ack_tx, r0_ack_rx) = std::sync::mpsc::channel();
                            let _ = tx.send(NextPeerDma {
                                r0_ready_event: raw,
                                rows: next_rows,
                                ack_tx: r0_ack_tx,
                            });
                            Some(EventAck {
                                event: Some(ready_event),
                                ack: Some(r0_ack_rx),
                            })
                        } else {
                            None
                        };
                        if let Some((hint_rank0, cur_tokens, hint_tokens)) = lookahead_spec
                            && let Ok(cur_ctx) = exec.ngram_context(hint_rank0)
                        {
                            let next_ctx = advance_ngram_context_2(cur_ctx, cur_tokens);
                            next_lookahead = exec
                                .prepare_ple_and_embed_lookahead(
                                    hint_rank0,
                                    hint_tokens,
                                    cur_tokens.len(),
                                    Some(next_ctx),
                                    kind0,
                                )
                                .ok()
                                .flatten();
                        }
                        Ok(())
                    };
                    let has_after_copy = async_dma || lookahead_spec.is_some();
                    let post_launch: Option<
                        &mut dyn FnMut(&Layer0Executor<'_>) -> Result<(), ExecutorError>,
                    > = has_after_copy.then_some(&mut after_copy_hook);
                    if double_buffer {
                        // Wave Q14 + Q16 + P2: rank 1 reads chunk k-1 from `peer_staging`
                        // (already preloaded into GPU 1's other receive slot under async DMA),
                        // so rank 0 launches chunk k into `streams_a` immediately; inside
                        // post_launch we FIRST wait on `copy_rx` and enqueue
                        // `streams_a -> peer_staging`, THEN publish `r0_ready_event` for GPU 1's
                        // `peer_dma.stream` and pre-stage chunk k+1 on CPU while GPU 0 executes.
                        let mut wait_hook = |exec: &Layer0Executor<'_>| {
                            let event = copy_rx.recv().map_err(|_| {
                                ExecutorError::InvalidBatch(
                                    "rank-1 worker exited before publishing its prefill payload copy"
                                        .into(),
                                )
                            })?;
                            exec.wait_for_peer_payload(event)?;
                            let _ = ack_tx.send(());
                            Ok(())
                        };
                        let staged = prefill_rank0_stage_with_hooks(
                            rank0,
                            peer,
                            inputs,
                            flattened,
                            &batch0,
                            Some(prepared),
                            Some(&mut wait_hook),
                            post_launch,
                        )
                        .inspect_err(|_| {
                            for input in inputs {
                                let _ = rank0.resolve_failed_generation_step(input.request.rank0);
                            }
                        })?;
                        Ok((staged, next_lookahead, hit))
                    } else {
                        if peer {
                            let event = copy_rx.recv().map_err(|_| {
                                ExecutorError::InvalidBatch(
                                    "rank-1 worker exited before publishing its prefill payload copy"
                                        .into(),
                                )
                            })?;
                            rank0.wait_for_peer_payload(event)?;
                            let _ = ack_tx.send(());
                        }
                        let staged = prefill_rank0_stage_with_hooks(
                            rank0,
                            peer,
                            inputs,
                            flattened,
                            &batch0,
                            Some(prepared),
                            None,
                            post_launch,
                        )
                        .inspect_err(|_| {
                            for input in inputs {
                                let _ = rank0.resolve_failed_generation_step(input.request.rank0);
                            }
                        })?;
                        Ok((staged, next_lookahead, hit))
                    }
                },
            );
            let worker_result = worker_result.map_err(ExecutorError::InvalidBatch);
            match (produced, worker_result) {
                (Err(_), Err(worker_error)) => Err(worker_error),
                (Err(error), Ok(Ok(_))) => Err(error),
                (Err(_), Ok(Err(worker_error))) => Err(worker_error),
                (Ok(_), Err(worker_error)) => Err(worker_error),
                (Ok(_), Ok(Err(error))) => Err(error),
                (Ok(staged), Ok(Ok(_))) => Ok(staged),
            }
        } else {
            let rank0 = &mut self.rank0;
            let rank1 = &mut self.rank1;
            std::thread::scope(|scope| {
                let worker = PrefillRank1Worker {
                    rank1,
                    drafter: drafter.as_deref_mut(),
                    job,
                    copy_done: copy_tx,
                    copy_ack: ack_rx,
                    next_dma_rx,
                };
                let handle = scope.spawn(move || worker.run());
                // `ack_tx` and `next_dma_tx` live only in this block, which ends before
                // the join below so errors/aborts never deadlock `PeerCopyAck` or `EventAck`.
                let produced = {
                    let ack_tx = ack_tx;
                    let mut next_dma_tx = next_dma_tx;
                    (|| {
                        let batch0 = build_prefill_rank0_batch(inputs);
                        let prepared = rank0.prepare_generation_staging(&batch0, kind0)?;
                        if double_buffer {
                            let mut wait_hook = |exec: &Layer0Executor<'_>| {
                                let event = copy_rx.recv().map_err(|_| {
                                    ExecutorError::InvalidBatch(
                                        "rank-1 worker exited before publishing its prefill payload copy"
                                            .into(),
                                    )
                                })?;
                                exec.wait_for_peer_payload(event)?;
                                let _ = ack_tx.send(());
                                Ok(())
                            };
                            let mut after_copy_hook = |exec: &Layer0Executor<'_>| {
                                if let Some(tx) = next_dma_tx.take() {
                                    let ready_event = exec.record_stream_event()?;
                                    let mut offset = 0usize;
                                    let mut next_rows = Vec::with_capacity(inputs.len());
                                    for input in inputs {
                                        let tokens = input.token_ids.len();
                                        next_rows.push((
                                            exec.peer_staging_handle(offset, tokens)?,
                                            tokens,
                                        ));
                                        offset += tokens;
                                    }
                                    let raw = ready_event.raw_handle();
                                    let (r0_ack_tx, r0_ack_rx) = std::sync::mpsc::channel();
                                    let _ = tx.send(NextPeerDma {
                                        r0_ready_event: raw,
                                        rows: next_rows,
                                        ack_tx: r0_ack_tx,
                                    });
                                    let _r0_ready_ack = EventAck {
                                        event: Some(ready_event),
                                        ack: Some(r0_ack_rx),
                                    };
                                }
                                Ok(())
                            };
                            let post_launch: Option<
                                &mut dyn FnMut(&Layer0Executor<'_>) -> Result<(), ExecutorError>,
                            > = async_dma.then_some(&mut after_copy_hook);
                            let staged = prefill_rank0_stage_with_hooks(
                                rank0,
                                peer,
                                inputs,
                                flattened,
                                &batch0,
                                Some(prepared),
                                Some(&mut wait_hook),
                                post_launch,
                            )
                            .inspect_err(|_| {
                                for input in inputs {
                                    let _ =
                                        rank0.resolve_failed_generation_step(input.request.rank0);
                                }
                            })?;
                            Ok((staged, None, false))
                        } else {
                            if peer {
                                let event = copy_rx.recv().map_err(|_| {
                                    ExecutorError::InvalidBatch(
                                        "rank-1 worker exited before publishing its prefill payload copy"
                                            .into(),
                                    )
                                })?;
                                rank0.wait_for_peer_payload(event)?;
                                let _ = ack_tx.send(());
                            }
                            let staged = prefill_rank0_stage_with(
                                rank0,
                                peer,
                                inputs,
                                flattened,
                                &batch0,
                                Some(prepared),
                            )
                            .inspect_err(|_| {
                                for input in inputs {
                                    let _ =
                                        rank0.resolve_failed_generation_step(input.request.rank0);
                                }
                            })?;
                            Ok((staged, None, false))
                        }
                    })()
                };
                let worker_result = handle.join().map_err(|_| {
                    ExecutorError::InvalidBatch("rank-1 prefill overlap worker panicked".to_owned())
                })?;
                match (produced, worker_result) {
                    (Err(_), Err(worker_error)) => Err(worker_error),
                    (Err(error), Ok(_)) => Err(error),
                    (Ok(_), Err(error)) => Err(error),
                    (Ok(staged), Ok(_)) => Ok(staged),
                }
            })
        };
        let (staged, next_lookahead, hit) = match step_result {
            Ok(step) => step,
            Err(error) => {
                if async_dma {
                    let _ = self.rank1.drain_peer_async_dma();
                }
                if let Some(drafter) = drafter.as_deref() {
                    let _ = drafter.drain_mtp_embed_async_dma();
                }
                return Err(error);
            }
        };
        if hit {
            self.prefill_lookahead_hits += 1;
        }
        self.prefill_lookahead = next_lookahead;
        self.prefill_overlap.stage(staged)
    }

    /// Finishes the staged prefill step on this thread: its device-1 half
    /// in serial order, with no rank-0 partner. Returns its next tokens
    /// and drafts (empty when nothing is staged). On error nothing stays
    /// staged or pending.
    pub fn prefill_drain(
        &mut self,
        mut drafter: Option<&mut BatchedMtpDrafter<'_>>,
        draft_count: usize,
    ) -> Result<Vec<(i32, Vec<i32>)>, ExecutorError> {
        self.prefill_lookahead = None;
        let Some(pending) = self.prefill_overlap.take() else {
            return Ok(Vec::new());
        };
        let job = PrefillRank1Job {
            pending,
            draft_count,
            phase_timing: self.phase_timing,
        };
        let result = prefill_rank1_finish(
            &mut self.rank1,
            drafter.as_deref_mut(),
            job,
            None,
            None,
            None,
        );
        if result.is_err() {
            let _ = self.rank1.drain_peer_async_dma();
            if let Some(drafter) = drafter.as_deref() {
                let _ = drafter.drain_mtp_embed_async_dma();
            }
        }
        result
    }

    /// One batched decode step: every `(request, token)` pair contributes
    /// one flattened row to a single generation step per rank, then every
    /// request commits its token (accepted index 0) on both ranks.
    /// Returns each request's greedy next token in input order.
    pub fn decode_step(
        &mut self,
        inputs: &[(BatchedRequest, i64)],
    ) -> Result<Vec<i32>, ExecutorError> {
        self.flush_deferred_rank0_commit()?;
        self.no_staged_prefill("a decode step")?;
        self.prefill_lookahead = None;
        self.decode_steps += 1;
        if self.decode_steps.is_multiple_of(GRAPH_LOG_INTERVAL) {
            log_graph_steps(0, &self.rank0);
            log_graph_steps(1, &self.rank1);
        }
        if inputs.is_empty() || inputs.len() > super::MAX_REQUESTS {
            return Err(ExecutorError::InvalidBatch(format!(
                "a batched decode step needs 1..={} requests",
                super::MAX_REQUESTS
            )));
        }
        let stepped = if self.pipeline_decode && inputs.len() > 1 {
            self.decode_step_pipelined(inputs)
        } else {
            self.decode_step_inner(inputs)
        };
        match stepped {
            Ok(next) => Ok(next),
            Err(error) => {
                let requests: Vec<_> = inputs.iter().map(|(request, _)| *request).collect();
                self.resolve_pending(&requests);
                Err(error)
            }
        }
    }

    /// One batched MTP verify step (Unit III): every `(request, current,
    /// drafts)` input contributes `1 + K` rows (`[current, drafts...]`)
    /// to a single flattened generation step per rank — `N * (1 + K)`
    /// rows total, within `MAX_FLAT_ROWS` — then each request's drafts
    /// are greedily accepted against its own rank-1 argmax rows and both
    /// ranks commit that request through its accepted count via
    /// `commit_many` (the exact per-slot state a plain chunk of
    /// `[current, accepted drafts...]` would leave, rollback snapshots
    /// included; see [`TwoRankGenerator::verify_round`]).
    ///
    /// Every input must carry the same draft count `K` in
    /// `1..=MAX_DRAFTS`, so the step is uniform and keys into its own
    /// CUDA-graph bucket per `(batch, 1 + K)` shape. Requires rank 1
    /// loaded with `head_multi`. The step always runs serially:
    /// `--pp-pipeline-decode` does not apply to MTP rounds (the
    /// pipelined form is `verify_rank0_stage`/`verify_pipeline_step`,
    /// Unit OOO). On error
    /// every involved pending step is resolved before returning, as
    /// with [`Self::decode_step`].
    pub fn verify_step(
        &mut self,
        inputs: &[(BatchedRequest, i64, &[i32])],
    ) -> Result<Vec<BatchedVerifyOutcome>, ExecutorError> {
        self.verify_step_timed(inputs, &[])
            .map(|(outcomes, _)| outcomes)
    }

    /// [`Self::verify_step`] with the host/GPU phase breakdown used by the
    /// batched-MTP interval log. Timing adds host `Instant`s only.
    /// `forced` holds each request's forced rows ([`forced_accept`]), or
    /// is empty when no request has any.
    pub fn verify_step_timed(
        &mut self,
        inputs: &[(BatchedRequest, i64, &[i32])],
        forced: &[ForcedRows],
    ) -> Result<(Vec<BatchedVerifyOutcome>, BatchedVerifyTiming), ExecutorError> {
        self.verify_step_timed_with(inputs, forced, false)
    }

    /// [`Self::verify_step_timed`] that, when `--fast-commit` is active, commits rank 1
    /// immediately (staying on GPU 1's CUDA context) and defers `rank0.commit_many` until
    /// [`Self::flush_deferred_rank0_commit`] runs during GPU 1's draft wait (Wave D4).
    pub fn verify_step_timed_defer_rank0(
        &mut self,
        inputs: &[(BatchedRequest, i64, &[i32])],
        forced: &[ForcedRows],
    ) -> Result<(Vec<BatchedVerifyOutcome>, BatchedVerifyTiming), ExecutorError> {
        self.verify_step_timed_with(inputs, forced, true)
    }

    /// Solo (`batch == 1`) opt-in 100% lossless MTP tree verify step (`--mtp-tree`).
    /// Steps Rank 0 and Rank 1 on the DFS-preorder tree `[current, drafts...]`, verifies
    /// greedily or via Without-Replacement residual rejection sampling, compacts Rank 1's
    /// KV + `streams_a` along `accepted_path`, and commits Rank 0 immediately (or defers it
    /// under `--fast-commit` when `defer_rank0_commit == true`).
    pub fn verify_tree_step_timed(
        &mut self,
        request: BatchedRequest,
        current: i64,
        drafts: &[i32],
        tree: super::tree_spec::TreeSpec,
        proposals: Option<&super::tree_spec::TreeProposals>,
        defer_rank0_commit: bool,
    ) -> Result<
        (
            super::tree_spec::TreeVerifyOutcome,
            super::DeviceMultiRows,
            BatchedVerifyTiming,
        ),
        ExecutorError,
    > {
        self.flush_deferred_rank0_commit()?;
        self.no_staged_prefill("a tree verify step")?;
        self.prefill_lookahead = None;
        self.decode_steps += 1;
        if self.decode_steps.is_multiple_of(GRAPH_LOG_INTERVAL) {
            log_graph_steps(0, &self.rank0);
            log_graph_steps(1, &self.rank1);
        }
        if drafts.len() + 1 != tree.len {
            return Err(ExecutorError::InvalidBatch(format!(
                "tree verify expected {} drafts for tree.len {}, got {}",
                tree.len.saturating_sub(1),
                tree.len,
                drafts.len()
            )));
        }
        if tree.len > self.max_decode_tokens() {
            return Err(ExecutorError::InvalidBatch(format!(
                "tree verify size {} exceeds max_decode_tokens {}",
                tree.len,
                self.max_decode_tokens()
            )));
        }
        match self.verify_tree_step_inner(
            request,
            current,
            drafts,
            tree,
            proposals,
            defer_rank0_commit,
        ) {
            Ok(outcome) => Ok(outcome),
            Err(error) => {
                self.resolve_pending(&[request]);
                Err(error)
            }
        }
    }

    fn verify_tree_step_inner(
        &mut self,
        request: BatchedRequest,
        current: i64,
        drafts: &[i32],
        tree: super::tree_spec::TreeSpec,
        proposals: Option<&super::tree_spec::TreeProposals>,
        defer_rank0_commit: bool,
    ) -> Result<
        (
            super::tree_spec::TreeVerifyOutcome,
            super::DeviceMultiRows,
            BatchedVerifyTiming,
        ),
        ExecutorError,
    > {
        let rows = tree.len;
        let mut token_ids = Vec::with_capacity(rows);
        token_ids.push(current);
        token_ids.extend(drafts.iter().map(|&id| i64::from(id)));
        let peer = self.payload_mode == PpPayloadMode::Peer;
        let req0 = DecodeRequest {
            request: request.rank0,
            tokens_bf16: Vec::new(),
            token_ids: token_ids.clone(),
            entry_pending: None,
            layer_inputs: Vec::new(),
            mtp_glue: None,
            device_inputs: false,
        };
        let (mut output0, timing0) = if peer {
            self.rank0
                .step_generation_tree_timed_keep_payload(req0, tree)?
        } else {
            self.rank0.step_generation_tree_timed(req0, tree)?
        };
        let mut peer_copy_seconds = 0.0;
        let (req1, peer_events) = if peer {
            let copy_started = Instant::now();
            let events = self.rank1.copy_peer_payload_into_inputs_batch(
                &self.rank0,
                &[(request.rank0, rows)],
                self.phase_timing,
            )?;
            peer_copy_seconds = copy_started.elapsed().as_secs_f64();
            let req1 = DecodeRequest {
                request: request.rank1,
                tokens_bf16: Vec::new(),
                token_ids,
                entry_pending: None,
                layer_inputs: Vec::new(),
                mtp_glue: None,
                device_inputs: true,
            };
            (req1, events)
        } else {
            let hc_w = self.rank0.model_spec().hc_width();
            let payload = std::mem::take(&mut output0.requests[0].payload_bf16);
            if payload.len() != rows * hc_w {
                return Err(ExecutorError::InvalidBatch(format!(
                    "rank 0 returned {} payload values for {rows} tree rows, expected {}",
                    payload.len(),
                    rows * hc_w
                )));
            }
            let req1 = DecodeRequest {
                request: request.rank1,
                tokens_bf16: payload,
                token_ids,
                entry_pending: None,
                layer_inputs: Vec::new(),
                mtp_glue: None,
                device_inputs: false,
            };
            (req1, None)
        };
        let (outcome, timing1) = self
            .rank1
            .step_generation_tree_verify_keep_multi(req1, tree, proposals)?;
        let _ = peer_events.map(|events| events.gpu_seconds()).transpose()?;
        let accept_started = Instant::now();
        let multi_all =
            verify_multi_rows(&self.rank1, request.rank1, rows).ok_or_else(no_verify_multi_rows)?;
        let multi = multi_all
            .prefix(outcome.accepted_path.len())
            .ok_or_else(no_verify_multi_rows)?;
        let accept_seconds = accept_started.elapsed().as_secs_f64();
        let (commit_rank0_seconds, commit_rank1_seconds) = if defer_rank0_commit
            && self.rank0.fast_commit()
        {
            let commit_started = Instant::now();
            self.rank1
                .commit_tree(request.rank1, &outcome.accepted_path, true)?;
            let commit_rank1_seconds = commit_started.elapsed().as_secs_f64();
            self.pending_rank0_tree_commit = Some((request.rank0, outcome.accepted_path.clone()));
            (0.0, commit_rank1_seconds)
        } else {
            let commit_started = Instant::now();
            self.rank0
                .commit_tree(request.rank0, &outcome.accepted_path, false)?;
            let commit_rank0_seconds = commit_started.elapsed().as_secs_f64();
            let commit_started = Instant::now();
            self.rank1
                .commit_tree(request.rank1, &outcome.accepted_path, true)?;
            let commit_rank1_seconds = commit_started.elapsed().as_secs_f64();
            (commit_rank0_seconds, commit_rank1_seconds)
        };
        Ok((
            outcome,
            multi,
            BatchedVerifyTiming {
                rank0: timing0,
                rank1: timing1,
                peer_copy_seconds,
                accept_seconds,
                commit_rank0_seconds,
                commit_rank1_seconds,
            },
        ))
    }

    fn verify_step_timed_with(
        &mut self,
        inputs: &[(BatchedRequest, i64, &[i32])],
        forced: &[ForcedRows],
        defer_rank0_commit: bool,
    ) -> Result<(Vec<BatchedVerifyOutcome>, BatchedVerifyTiming), ExecutorError> {
        self.flush_deferred_rank0_commit()?;
        self.no_staged_prefill("a verify step")?;
        self.prefill_lookahead = None;
        self.decode_steps += 1;
        if self.decode_steps.is_multiple_of(GRAPH_LOG_INTERVAL) {
            log_graph_steps(0, &self.rank0);
            log_graph_steps(1, &self.rank1);
        }
        check_verify_inputs(
            inputs,
            forced,
            self.max_decode_tokens().saturating_sub(1),
            self.max_step_tokens(),
        )?;
        match self.verify_step_inner(inputs, forced, defer_rank0_commit) {
            Ok(outcomes) => Ok(outcomes),
            Err(error) => {
                let requests: Vec<_> = inputs.iter().map(|(request, _, _)| *request).collect();
                self.resolve_pending(&requests);
                Err(error)
            }
        }
    }

    /// Resolves every listed request's pending step on both ranks
    /// (the pipelined backend's error cleanup; a no-op per slot with
    /// nothing pending).
    pub(crate) fn resolve_pending_requests(&mut self, requests: &[BatchedRequest]) {
        self.resolve_pending(requests);
    }

    /// Rank 0's half of a pipelined batched-MTP verify (Unit OOO):
    /// steps this group on rank 0 only and returns the pending group.
    /// The group's slots stay pending on rank 0 until the group is
    /// finished; other slots may step meanwhile. On error the group's
    /// rank-0 pending steps are resolved before returning.
    pub fn verify_rank0_stage(
        &mut self,
        inputs: &[(BatchedRequest, i64, &[i32])],
        forced: &[ForcedRows],
    ) -> Result<PendingVerify, ExecutorError> {
        self.flush_deferred_rank0_commit()?;
        self.no_staged_prefill("a pipelined verify stage")?;
        self.prefill_lookahead = None;
        self.decode_steps += 1;
        if self.decode_steps.is_multiple_of(GRAPH_LOG_INTERVAL) {
            log_graph_steps(0, &self.rank0);
            log_graph_steps(1, &self.rank1);
        }
        check_verify_inputs(
            inputs,
            forced,
            self.max_decode_tokens().saturating_sub(1),
            self.max_step_tokens(),
        )?;
        let peer = self.payload_mode == PpPayloadMode::Peer;
        match verify_rank0_stage_on(&mut self.rank0, peer, inputs, forced) {
            Ok(pending) => Ok(pending),
            Err(error) => {
                for (request, _, _) in inputs {
                    let _ = self.rank0.resolve_failed_generation_step(request.rank0);
                }
                Err(error)
            }
        }
    }

    /// Finishes a staged group serially on this thread (the pipeline
    /// drain): rank-1 step, acceptance, both ranks' commits and the
    /// drafter round for the group's slots, in unpipelined order.
    /// On error every involved pending step is resolved.
    pub fn verify_finish_pending(
        &mut self,
        drafter: &mut BatchedMtpDrafter<'_>,
        pending: PendingVerify,
        drafter_slots: &[Request],
        draft_count: usize,
    ) -> Result<MtpPipelineFinish, ExecutorError> {
        self.verify_finish_pending_with_stop(
            drafter,
            pending,
            drafter_slots,
            draft_count,
            MtpDraftStop::default(),
        )
    }

    pub fn verify_finish_pending_with_stop(
        &mut self,
        drafter: &mut BatchedMtpDrafter<'_>,
        pending: PendingVerify,
        drafter_slots: &[Request],
        draft_count: usize,
        draft_stop: MtpDraftStop,
    ) -> Result<MtpPipelineFinish, ExecutorError> {
        self.flush_deferred_rank0_commit()?;
        let requests = pending.requests().to_vec();
        if drafter_slots.len() != requests.len() {
            self.resolve_pending(&requests);
            return Err(ExecutorError::InvalidBatch(
                "drafter slots must match the pending verify group".to_owned(),
            ));
        }
        let job = MtpRank1Job {
            pending,
            drafter_slots: drafter_slots.to_vec(),
            draft_count,
            draft_stop,
            payload_mode: self.payload_mode,
            phase_timing: self.phase_timing,
            ple_prefetcher: self.rank0.ple_prefetcher(),
        };
        let mut finish = match mtp_rank1_finish(&mut self.rank1, drafter, job, None, None, None) {
            Ok(finish) => finish,
            Err(error) => {
                self.resolve_pending(&requests);
                return Err(error);
            }
        };
        self.commit_rank0_finish(&requests, &mut finish)
            .inspect_err(|_| self.resolve_pending(&requests))?;
        Ok(finish)
    }

    /// One concurrent pipeline step (Unit OOO): finishes `finish`
    /// (rank 1 + drafter, device 1, on a scoped worker) while staging
    /// `start_inputs` on rank 0 (device 0, this thread), then commits
    /// the finished group on rank 0. In peer mode rank 0 enqueues
    /// `cuStreamWaitEvent` on the worker's payload-copy completion
    /// event before its first launch, so the staged step cannot
    /// overwrite the shared `streams_a` rows the copy is reading.
    /// Per request, each executor sees exactly the unpipelined
    /// step/commit sequence; only the cross-device interleave and the
    /// flattened group shapes change. On any error the caller must
    /// resolve both groups (see `resolve_pending_requests`); the
    /// worker resolves its own rank-1/drafter pending steps.
    pub fn verify_pipeline_step(
        &mut self,
        drafter: &mut BatchedMtpDrafter<'_>,
        finish: PendingVerify,
        finish_drafter_slots: &[Request],
        start_inputs: &[(BatchedRequest, i64, &[i32])],
        start_forced: &[ForcedRows],
        draft_count: usize,
    ) -> Result<(PendingVerify, MtpPipelineFinish, MtpPipelineStepTiming), ExecutorError> {
        self.verify_pipeline_step_with_stop(
            drafter,
            finish,
            finish_drafter_slots,
            start_inputs,
            start_forced,
            draft_count,
            MtpDraftStop::default(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn verify_pipeline_step_with_stop(
        &mut self,
        drafter: &mut BatchedMtpDrafter<'_>,
        finish: PendingVerify,
        finish_drafter_slots: &[Request],
        start_inputs: &[(BatchedRequest, i64, &[i32])],
        start_forced: &[ForcedRows],
        draft_count: usize,
        draft_stop: MtpDraftStop,
    ) -> Result<(PendingVerify, MtpPipelineFinish, MtpPipelineStepTiming), ExecutorError> {
        self.flush_deferred_rank0_commit()?;
        self.no_staged_prefill("a pipelined verify step")?;
        let step_started = Instant::now();
        self.decode_steps += 1;
        if self.decode_steps.is_multiple_of(GRAPH_LOG_INTERVAL) {
            log_graph_steps(0, &self.rank0);
            log_graph_steps(1, &self.rank1);
        }
        check_verify_inputs(
            start_inputs,
            start_forced,
            self.max_decode_tokens().saturating_sub(1),
            self.max_step_tokens(),
        )?;
        if finish_drafter_slots.len() != finish.requests().len() {
            return Err(ExecutorError::InvalidBatch(
                "pipelined verify needs one drafter slot per finished request".to_owned(),
            ));
        }
        let finish_requests = finish.requests().to_vec();
        let job = MtpRank1Job {
            pending: finish,
            drafter_slots: finish_drafter_slots.to_vec(),
            draft_count,
            draft_stop,
            payload_mode: self.payload_mode,
            phase_timing: self.phase_timing,
            ple_prefetcher: self.rank0.ple_prefetcher(),
        };
        let (copy_tx, copy_rx) = std::sync::mpsc::channel();
        let (ack_tx, ack_rx) = std::sync::mpsc::channel();
        let payload_mode = self.payload_mode;
        let peer = payload_mode == PpPayloadMode::Peer;
        let fast = self.rank0.fast_pipeline_stage();
        let (staged, mut finished, rank0_committed_in_parallel) = if fast {
            let (commits0_tx, commits0_rx) = std::sync::mpsc::channel();
            let worker_slot = self.device1_worker.get_or_insert_with(Device1Worker::spawn);
            let rank0 = &mut self.rank0;
            let rank1 = &mut self.rank1;
            let worker = MtpPipelineRank1Worker {
                rank1,
                drafter,
                job,
                copy_done: copy_tx,
                copy_ack: ack_rx,
                commits0_tx: Some(commits0_tx),
            };
            let (produced, worker_result) = worker_slot.run_scoped(
                move || worker.run(),
                move || {
                    let ack_tx = ack_tx;
                    let copy_rx = copy_rx;
                    let commits0_rx = commits0_rx;
                    if peer {
                        let event = copy_rx.recv().map_err(|_| {
                            ExecutorError::InvalidBatch(
                                "rank-1 worker exited before publishing its MTP payload copy"
                                    .into(),
                            )
                        })?;
                        rank0.wait_for_peer_payload(event)?;
                        let _ = ack_tx.send(());
                    }
                    let (rows, token_ids, batch0) = build_verify_rank0_batch(start_inputs);
                    let staged = verify_rank0_stage_with(
                        rank0,
                        peer,
                        start_inputs,
                        start_forced,
                        rows,
                        token_ids,
                        &batch0,
                        None,
                    )?;
                    // Commit the finished group on rank 0 concurrently while GPU 1
                    // finishes its own commit and runs the drafter.
                    let commit_seconds = match commits0_rx.recv() {
                        Ok(commits0) => {
                            let started = Instant::now();
                            rank0.commit_many(&commits0)?;
                            Some(started.elapsed().as_secs_f64())
                        }
                        Err(_) => None,
                    };
                    Ok::<_, ExecutorError>((staged, commit_seconds))
                },
            );
            let worker_result = worker_result.map_err(ExecutorError::InvalidBatch)?;
            match (produced, worker_result) {
                (Err(_), Err(worker_error)) => return Err(worker_error),
                (Err(error), Ok(_)) => return Err(error),
                (Ok(_), Err(error)) => return Err(error),
                (Ok((staged, commit_seconds)), Ok(mut finished)) => {
                    let committed = if let Some(secs) = commit_seconds {
                        finished.timing.commit_rank0_seconds = secs;
                        true
                    } else {
                        false
                    };
                    (staged, finished, committed)
                }
            }
        } else {
            let rank0 = &mut self.rank0;
            let rank1 = &mut self.rank1;
            let (staged, finished) = std::thread::scope(|scope| {
                let worker = MtpPipelineRank1Worker {
                    rank1,
                    drafter,
                    job,
                    copy_done: copy_tx,
                    copy_ack: ack_rx,
                    commits0_tx: None,
                };
                let handle = scope.spawn(move || worker.run());
                // `ack_tx` lives only in this block, which ends before
                // the join below: sending after the wait releases the
                // worker's copy, and dropping it on this thread's error
                // path disconnects the ack and releases it too.
                let produced = {
                    let ack_tx = ack_tx;
                    (|| {
                        if peer {
                            let event = copy_rx.recv().map_err(|_| {
                                ExecutorError::InvalidBatch(
                                    "rank-1 worker exited before publishing its MTP payload copy"
                                        .into(),
                                )
                            })?;
                            rank0.wait_for_peer_payload(event)?;
                            let _ = ack_tx.send(());
                        }
                        verify_rank0_stage_on(rank0, peer, start_inputs, start_forced)
                    })()
                };
                let worker_result = handle.join().map_err(|_| {
                    ExecutorError::InvalidBatch("rank-1 MTP pipeline worker panicked".to_owned())
                })?;
                match (produced, worker_result) {
                    (Err(_), Err(worker_error)) => Err(worker_error),
                    (Err(error), Ok(_)) => Err(error),
                    (Ok(_), Err(error)) => Err(error),
                    (Ok(staged), Ok(finished)) => Ok((staged, finished)),
                }
            })?;
            (staged, finished, false)
        };
        let device0_seconds = staged.rank0_wall_seconds;
        if !rank0_committed_in_parallel {
            self.commit_rank0_finish(&finish_requests, &mut finished)?;
        }
        let timing = MtpPipelineStepTiming {
            wall_seconds: step_started.elapsed().as_secs_f64(),
            device0_seconds: device0_seconds + finished.timing.commit_rank0_seconds,
            device1_seconds: finished.device1_wall_seconds,
        };
        Ok((staged, finished, timing))
    }

    /// Mixed-turn overlap (Unit P8, `--overlap-mixed-turns`): finishes any
    /// staged prefill step on device 1 (rank 1 + drafter absorb, via a scoped
    /// worker) while staging a decode verify batch on rank 0 (device 0, this
    /// thread). In peer mode rank 0 enqueues `cuStreamWaitEvent` on the
    /// worker's prefill payload-copy completion event before its first launch
    /// (`peer_copy_ack`), so rank 0 never overwrites `streams_a` before
    /// rank 1 finishes copying the prefill payload.
    ///
    /// Slot isolation: no slot in `verify_inputs` may also be staged in the
    /// pending prefill step. Invalid inputs are rejected with any staged
    /// prefill step left intact; once execution begins, on error nothing stays
    /// staged or pending on either rank.
    pub fn verify_stage_overlapped_with_prefill_finish(
        &mut self,
        mut drafter: Option<&mut BatchedMtpDrafter<'_>>,
        verify_inputs: &[(BatchedRequest, i64, &[i32])],
        verify_forced: &[ForcedRows],
        draft_count: usize,
    ) -> Result<(PendingVerify, Vec<(i32, Vec<i32>)>), ExecutorError> {
        self.flush_deferred_rank0_commit()?;
        check_verify_inputs(
            verify_inputs,
            verify_forced,
            self.max_decode_tokens().saturating_sub(1),
            self.max_step_tokens(),
        )?;
        if let Some(staged) = self.prefill_overlap.staged() {
            if verify_inputs
                .iter()
                .any(|(request, _, _)| staged.requests.contains(request))
            {
                return Err(ExecutorError::InvalidBatch(
                    "cannot verify a request whose prefill chunk is still staged on rank 1"
                        .to_owned(),
                ));
            }
            if staged.absorbs.is_some() != drafter.is_some() {
                return Err(ExecutorError::InvalidBatch(
                    "a staged prefill step finishes with a drafter exactly when it carries \
                     absorb inputs"
                        .to_owned(),
                ));
            }
        }
        self.decode_steps += 1;
        if self.decode_steps.is_multiple_of(GRAPH_LOG_INTERVAL) {
            log_graph_steps(0, &self.rank0);
            log_graph_steps(1, &self.rank1);
        }
        let finish = self.prefill_overlap.take();
        self.prefill_lookahead = None;
        let peer = self.payload_mode == PpPayloadMode::Peer;
        let rank0 = &mut self.rank0;
        let stage_verify = |rank0: &mut Layer0Executor<'_>| {
            verify_rank0_stage_on(rank0, peer, verify_inputs, verify_forced).inspect_err(|_| {
                for (request, _, _) in verify_inputs {
                    let _ = rank0.resolve_failed_generation_step(request.rank0);
                }
            })
        };
        let Some(finish) = finish else {
            let pending = stage_verify(rank0)?;
            return Ok((pending, Vec::new()));
        };
        let finish_requests = finish.requests.clone();
        let job = PrefillRank1Job {
            pending: finish,
            draft_count,
            phase_timing: self.phase_timing,
        };
        let (copy_tx, copy_rx) = std::sync::mpsc::channel();
        let (ack_tx, ack_rx) = std::sync::mpsc::channel();
        let rank1 = &mut self.rank1;
        let result = std::thread::scope(|scope| {
            let worker = PrefillRank1Worker {
                rank1,
                drafter: drafter.as_deref_mut(),
                job,
                copy_done: copy_tx,
                copy_ack: ack_rx,
                next_dma_rx: None,
            };
            let handle = scope.spawn(move || worker.run());
            let produced = {
                let ack_tx = ack_tx;
                (|| {
                    if peer {
                        let event = copy_rx.recv().map_err(|_| {
                            ExecutorError::InvalidBatch(
                                "rank-1 worker exited before publishing its prefill payload copy"
                                    .into(),
                            )
                        })?;
                        rank0.wait_for_peer_payload(event)?;
                        let _ = ack_tx.send(());
                    }
                    stage_verify(rank0)
                })()
            };
            let worker_result = match handle.join() {
                Ok(result) => result,
                Err(_) => Err(ExecutorError::InvalidBatch(
                    "rank-1 prefill overlap worker panicked".to_owned(),
                )),
            };
            match (produced, worker_result) {
                (Ok(staged), Ok(prefill_outcomes)) => Ok((staged, prefill_outcomes)),
                (Ok(_), Err(worker_error)) => {
                    for (request, _, _) in verify_inputs {
                        let _ = rank0.resolve_failed_generation_step(request.rank0);
                    }
                    Err(worker_error)
                }
                (Err(_), Err(worker_error)) => Err(worker_error),
                (Err(error), Ok(_)) => Err(error),
            }
        });
        if result.is_err() {
            let _ = self.rank1.drain_peer_async_dma();
            if let Some(drafter) = drafter.as_deref() {
                let _ = drafter.drain_mtp_embed_async_dma();
            }
            self.resolve_pending(&finish_requests);
        }
        result
    }

    /// Mixed-turn overlap (Unit P8, `--overlap-mixed-turns`): finishes a
    /// staged MTP verify batch `finish` on device 1 (rank 1 + accept + drafter,
    /// via a scoped worker) while staging a prefill step `prefill_inputs` on
    /// rank 0 (device 0, this thread), then commits `finish`'s slots on rank 0
    /// (without touching `streams_a`) and keeps the prefill step staged.
    /// In peer mode rank 0 waits on the worker's verify payload-copy event
    /// (`peer_copy_ack`) before launching prefill so `streams_a` is never
    /// overwritten early.
    ///
    /// Slot isolation: no slot in `prefill_inputs` may appear in `finish`.
    /// On any error every involved pending step is resolved and nothing stays
    /// staged.
    pub fn prefill_stage_overlapped_with_verify_finish(
        &mut self,
        drafter: &mut BatchedMtpDrafter<'_>,
        finish: PendingVerify,
        finish_drafter_slots: &[Request],
        prefill_inputs: &[PrefillStepInput<'_>],
        flattened: bool,
        draft_count: usize,
    ) -> Result<(MtpPipelineFinish, MtpPipelineStepTiming), ExecutorError> {
        self.prefill_stage_overlapped_with_verify_finish_with_stop(
            drafter,
            finish,
            finish_drafter_slots,
            prefill_inputs,
            flattened,
            draft_count,
            MtpDraftStop::default(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn prefill_stage_overlapped_with_verify_finish_with_stop(
        &mut self,
        drafter: &mut BatchedMtpDrafter<'_>,
        finish: PendingVerify,
        finish_drafter_slots: &[Request],
        prefill_inputs: &[PrefillStepInput<'_>],
        flattened: bool,
        draft_count: usize,
        draft_stop: MtpDraftStop,
    ) -> Result<(MtpPipelineFinish, MtpPipelineStepTiming), ExecutorError> {
        let step_started = Instant::now();
        let finish_requests = finish.requests().to_vec();
        self.flush_deferred_rank0_commit()?;
        let validation: Result<(), ExecutorError> = (|| {
            if !self.prefill_overlap.enabled() {
                return Err(ExecutorError::InvalidBatch(
                    "overlapped prefill is disabled".to_owned(),
                ));
            }
            self.no_staged_prefill("a mixed overlapped prefill step")?;
            let limit = self
                .rank0
                .max_step_tokens()
                .min(self.rank1.max_step_tokens());
            let total: usize = prefill_inputs.iter().map(|i| i.token_ids.len()).sum();
            let absorbing = prefill_inputs.iter().filter(|i| i.absorb.is_some()).count();
            if prefill_inputs.is_empty()
                || prefill_inputs.len() > if flattened { super::MAX_REQUESTS } else { 1 }
                || total > limit
                || prefill_inputs.iter().any(|i| i.token_ids.is_empty())
                || absorbing != prefill_inputs.len()
            {
                return Err(ExecutorError::InvalidBatch(format!(
                    "an overlapped prefill step needs nonempty chunks, at most {limit} flattened rows \
                     (one request unless flattened), and absorb inputs for every chunk"
                )));
            }
            if finish_drafter_slots.len() != finish_requests.len() {
                return Err(ExecutorError::InvalidBatch(
                    "mixed overlapped prefill needs one drafter slot per finished verify request"
                        .to_owned(),
                ));
            }
            if prefill_inputs
                .iter()
                .any(|input| finish_requests.contains(&input.request))
            {
                return Err(ExecutorError::InvalidBatch(
                    "cannot prefill a request whose verify step is still staged on rank 1"
                        .to_owned(),
                ));
            }
            Ok(())
        })();
        if let Err(error) = validation {
            self.resolve_pending(&finish_requests);
            return Err(error);
        }
        self.prefill_lookahead = None;
        let job = MtpRank1Job {
            pending: finish,
            drafter_slots: finish_drafter_slots.to_vec(),
            draft_count,
            draft_stop,
            payload_mode: self.payload_mode,
            phase_timing: self.phase_timing,
            ple_prefetcher: self.rank0.ple_prefetcher(),
        };
        let (copy_tx, copy_rx) = std::sync::mpsc::channel();
        let (ack_tx, ack_rx) = std::sync::mpsc::channel();
        let rank0 = &mut self.rank0;
        let rank1 = &mut self.rank1;
        let peer = self.payload_mode == PpPayloadMode::Peer;
        let scope_result = std::thread::scope(|scope| {
            let worker = MtpPipelineRank1Worker {
                rank1,
                drafter,
                job,
                copy_done: copy_tx,
                copy_ack: ack_rx,
                commits0_tx: None,
            };
            let handle = scope.spawn(move || worker.run());
            let prefill_started = Instant::now();
            let produced = {
                let ack_tx = ack_tx;
                (|| {
                    let batch0 = build_prefill_rank0_batch(prefill_inputs);
                    let kind0 = if flattened {
                        super::StepKind::GenerationPrefill
                    } else {
                        super::StepKind::GenerationPrompt
                    };
                    let prepared = rank0.prepare_generation_staging(&batch0, kind0)?;
                    if peer {
                        let event = copy_rx.recv().map_err(|_| {
                            ExecutorError::InvalidBatch(
                                "rank-1 worker exited before publishing its MTP payload copy"
                                    .into(),
                            )
                        })?;
                        rank0.wait_for_peer_payload(event)?;
                        let _ = ack_tx.send(());
                    }
                    prefill_rank0_stage_with(
                        rank0,
                        peer,
                        prefill_inputs,
                        flattened,
                        &batch0,
                        Some(prepared),
                    )
                    .inspect_err(|_| {
                        for input in prefill_inputs {
                            let _ = rank0.resolve_failed_generation_step(input.request.rank0);
                        }
                    })
                })()
            };
            let device0_stage_seconds = prefill_started.elapsed().as_secs_f64();
            let worker_result = match handle.join() {
                Ok(result) => result,
                Err(_) => Err(ExecutorError::InvalidBatch(
                    "rank-1 MTP pipeline worker panicked".to_owned(),
                )),
            };
            match (produced, worker_result) {
                (Ok(staged), Ok(finished)) => Ok((staged, finished, device0_stage_seconds)),
                (Ok(_), Err(worker_error)) | (Err(_), Err(worker_error)) => {
                    for request in &finish_requests {
                        let _ = rank0.resolve_failed_generation_step(request.rank0);
                    }
                    Err(worker_error)
                }
                (Err(error), Ok(_)) => {
                    for request in &finish_requests {
                        let _ = rank0.resolve_failed_generation_step(request.rank0);
                    }
                    Err(error)
                }
            }
        });
        let (staged_prefill, mut finished, device0_stage_seconds) = match scope_result {
            Ok(values) => values,
            Err(error) => {
                self.resolve_pending(&finish_requests);
                return Err(error);
            }
        };
        self.commit_rank0_finish(&finish_requests, &mut finished)
            .inspect_err(|_| self.resolve_pending(&finish_requests))?;
        self.prefill_overlap.stage(staged_prefill)?;
        let timing = MtpPipelineStepTiming {
            wall_seconds: step_started.elapsed().as_secs_f64(),
            device0_seconds: device0_stage_seconds + finished.timing.commit_rank0_seconds,
            device1_seconds: finished.device1_wall_seconds,
        };
        Ok((finished, timing))
    }

    fn commit_rank0_finish(
        &mut self,
        requests: &[BatchedRequest],
        finish: &mut MtpPipelineFinish,
    ) -> Result<(), ExecutorError> {
        let commits: Vec<_> = requests
            .iter()
            .zip(&finish.outcomes)
            .map(|(request, outcome)| (request.rank0, outcome.accepted.count))
            .collect();
        let started = Instant::now();
        self.rank0.commit_many(&commits)?;
        finish.timing.commit_rank0_seconds = started.elapsed().as_secs_f64();
        Ok(())
    }

    fn verify_step_inner(
        &mut self,
        inputs: &[(BatchedRequest, i64, &[i32])],
        forced: &[ForcedRows],
        defer_rank0_commit: bool,
    ) -> Result<(Vec<BatchedVerifyOutcome>, BatchedVerifyTiming), ExecutorError> {
        let rows = inputs[0].2.len() + 1;
        let token_ids: Vec<Vec<i64>> = inputs
            .iter()
            .map(|(_, current, drafts)| {
                let mut ids = Vec::with_capacity(rows);
                ids.push(*current);
                ids.extend(drafts.iter().map(|id| i64::from(*id)));
                ids
            })
            .collect();
        let peer = self.payload_mode == PpPayloadMode::Peer;
        let batch0: Vec<DecodeRequest> = inputs
            .iter()
            .zip(&token_ids)
            .map(|((request, _, _), ids)| DecodeRequest {
                request: request.rank0,
                tokens_bf16: Vec::new(),
                token_ids: ids.clone(),
                entry_pending: None,
                layer_inputs: Vec::new(),
                mtp_glue: None,
                device_inputs: false,
            })
            .collect();
        let (mut output0, timing0) = if peer {
            self.rank0.step_generation_timed_keep_payload(&batch0)?
        } else {
            self.rank0.step_generation_timed(&batch0)?
        };
        let mut peer_copy_seconds = 0.0;
        let (batch1, peer_events) = if peer {
            let peer_rows: Vec<_> = inputs
                .iter()
                .map(|(request, _, _)| (request.rank0, rows))
                .collect();
            let copy_started = Instant::now();
            let events = self.rank1.copy_peer_payload_into_inputs_batch(
                &self.rank0,
                &peer_rows,
                self.phase_timing,
            )?;
            peer_copy_seconds = copy_started.elapsed().as_secs_f64();
            let batch1 = inputs
                .iter()
                .zip(&token_ids)
                .map(|((request, _, _), ids)| DecodeRequest {
                    request: request.rank1,
                    tokens_bf16: Vec::new(),
                    token_ids: ids.clone(),
                    entry_pending: None,
                    layer_inputs: Vec::new(),
                    mtp_glue: None,
                    device_inputs: true,
                })
                .collect();
            (batch1, events)
        } else {
            let hc_w = self.rank0.model_spec().hc_width();
            let mut batch1 = Vec::with_capacity(inputs.len());
            for (index, ((request, _, _), ids)) in inputs.iter().zip(&token_ids).enumerate() {
                let payload = std::mem::take(&mut output0.requests[index].payload_bf16);
                if payload.len() != rows * hc_w {
                    return Err(ExecutorError::InvalidBatch(format!(
                        "rank 0 returned {} payload values for {rows} verify rows, expected {}",
                        payload.len(),
                        rows * hc_w
                    )));
                }
                batch1.push(DecodeRequest {
                    request: request.rank1,
                    tokens_bf16: payload,
                    token_ids: ids.clone(),
                    entry_pending: None,
                    layer_inputs: Vec::new(),
                    mtp_glue: None,
                    device_inputs: false,
                });
            }
            (batch1, None)
        };
        let (output1, timing1) = self.rank1.step_generation_keep_multi(&batch1, false)?;
        let _ = peer_events.map(|events| events.gpu_seconds()).transpose()?;
        let accept_started = Instant::now();
        let mut outcomes = Vec::with_capacity(inputs.len());
        let mut commits0 = Vec::with_capacity(inputs.len());
        let mut commits1 = Vec::with_capacity(inputs.len());
        for (index, ((request, _, drafts), output)) in
            inputs.iter().zip(output1.requests).enumerate()
        {
            let multi = verify_multi_rows(&self.rank1, request.rank1, rows)
                .ok_or_else(no_verify_multi_rows)?;
            let (accepted, replaced) =
                forced_accept(drafts, &output.argmax, forced_rows_of(forced, index))?;
            commits0.push((request.rank0, accepted.count));
            commits1.push((request.rank1, accepted.count));
            outcomes.push(BatchedVerifyOutcome {
                accepted,
                multi,
                replaced,
            });
        }
        let accept_seconds = accept_started.elapsed().as_secs_f64();
        let (commit_rank0_seconds, commit_rank1_seconds) =
            if defer_rank0_commit && self.rank0.fast_commit() {
                // Stay on GPU 1 context right after rank1's verify step, commit rank 1 first,
                // and defer rank 0's commit until GPU 1's draft graph is already executing.
                let commit_started = Instant::now();
                self.rank1.commit_many(&commits1)?;
                let commit_rank1_seconds = commit_started.elapsed().as_secs_f64();
                self.pending_rank0_commits = Some(commits0);
                (0.0, commit_rank1_seconds)
            } else {
                let commit_started = Instant::now();
                self.rank0.commit_many(&commits0)?;
                let commit_rank0_seconds = commit_started.elapsed().as_secs_f64();
                let commit_started = Instant::now();
                self.rank1.commit_many(&commits1)?;
                let commit_rank1_seconds = commit_started.elapsed().as_secs_f64();
                (commit_rank0_seconds, commit_rank1_seconds)
            };
        Ok((
            outcomes,
            BatchedVerifyTiming {
                rank0: timing0,
                rank1: timing1,
                peer_copy_seconds,
                accept_seconds,
                commit_rank0_seconds,
                commit_rank1_seconds,
            },
        ))
    }

    fn decode_step_inner(
        &mut self,
        inputs: &[(BatchedRequest, i64)],
    ) -> Result<Vec<i32>, ExecutorError> {
        let peer = self.payload_mode == PpPayloadMode::Peer;
        let batch0: Vec<DecodeRequest> = inputs
            .iter()
            .map(|(request, token)| DecodeRequest {
                request: request.rank0,
                tokens_bf16: Vec::new(),
                token_ids: vec![*token],
                entry_pending: None,
                layer_inputs: Vec::new(),
                mtp_glue: None,
                device_inputs: false,
            })
            .collect();
        let (mut output0, _) = if peer {
            self.rank0.step_generation_timed_keep_payload(&batch0)?
        } else {
            self.rank0.step_generation_timed(&batch0)?
        };
        let (batch1, peer_events) = if peer {
            let rows: Vec<_> = inputs
                .iter()
                .map(|(request, _)| (request.rank0, 1))
                .collect();
            let events = self.rank1.copy_peer_payload_into_inputs_batch(
                &self.rank0,
                &rows,
                self.phase_timing,
            )?;
            let batch1 = inputs
                .iter()
                .map(|(request, token)| DecodeRequest {
                    request: request.rank1,
                    tokens_bf16: Vec::new(),
                    token_ids: vec![*token],
                    entry_pending: None,
                    layer_inputs: Vec::new(),
                    mtp_glue: None,
                    device_inputs: true,
                })
                .collect();
            (batch1, events)
        } else {
            let hc_w = self.rank0.model_spec().hc_width();
            let mut batch1 = Vec::with_capacity(inputs.len());
            for (index, (request, token)) in inputs.iter().enumerate() {
                let payload = std::mem::take(&mut output0.requests[index].payload_bf16);
                if payload.len() != hc_w {
                    return Err(ExecutorError::InvalidBatch(format!(
                        "rank 0 returned {} payload values for one decode row, expected {hc_w}",
                        payload.len(),
                    )));
                }
                batch1.push(DecodeRequest {
                    request: request.rank1,
                    tokens_bf16: payload,
                    token_ids: vec![*token],
                    entry_pending: None,
                    layer_inputs: Vec::new(),
                    mtp_glue: None,
                    device_inputs: false,
                });
            }
            (batch1, None)
        };
        let (output1, _) = self.rank1.step_generation_timed(&batch1)?;
        let _ = peer_events.map(|events| events.gpu_seconds()).transpose()?;
        let mut next_tokens = Vec::with_capacity(inputs.len());
        for output in &output1.requests {
            next_tokens.push(output.next_token.ok_or_else(|| {
                ExecutorError::InvalidBatch("rank 1 returned no greedy token".to_owned())
            })?);
        }
        let commits0: Vec<_> = inputs
            .iter()
            .map(|(request, _)| (request.rank0, 0))
            .collect();
        let commits1: Vec<_> = inputs
            .iter()
            .map(|(request, _)| (request.rank1, 0))
            .collect();
        self.rank0.commit_many(&commits0)?;
        self.rank1.commit_many(&commits1)?;
        Ok(next_tokens)
    }

    fn decode_step_pipelined(
        &mut self,
        inputs: &[(BatchedRequest, i64)],
    ) -> Result<Vec<i32>, ExecutorError> {
        let split = inputs.len().div_ceil(2);
        let groups = [&inputs[..split], &inputs[split..]];
        let (job_tx, job_rx) = std::sync::mpsc::channel();
        let (copy_tx, copy_rx) = std::sync::mpsc::channel();
        let (ack_tx, ack_rx) = std::sync::mpsc::channel();
        let rank0 = &mut self.rank0;
        let rank1 = &mut self.rank1;
        let payload_mode = self.payload_mode;
        let phase_timing = self.phase_timing;
        let peer = payload_mode == PpPayloadMode::Peer;
        let outputs = std::thread::scope(|scope| {
            let worker = DecodeRank1Worker {
                rank1,
                payload_mode,
                phase_timing,
                jobs: job_rx,
                copy_done: copy_tx,
                copy_ack: ack_rx,
            };
            let handle = scope.spawn(move || worker.run());
            let produced = (|| {
                for (group_index, group) in groups.iter().enumerate() {
                    if group_index > 0 && peer {
                        let event = copy_rx.recv().map_err(|_| {
                            ExecutorError::InvalidBatch(
                                "rank-1 worker exited before publishing its decode payload copy"
                                    .into(),
                            )
                        })?;
                        let waited = rank0.wait_for_peer_payload(event);
                        let _ = ack_tx.send(());
                        waited?;
                    }
                    let batch0: Vec<DecodeRequest> = group
                        .iter()
                        .map(|(request, token)| DecodeRequest {
                            request: request.rank0,
                            tokens_bf16: Vec::new(),
                            token_ids: vec![*token],
                            entry_pending: None,
                            layer_inputs: Vec::new(),
                            mtp_glue: None,
                            device_inputs: false,
                        })
                        .collect();
                    let (mut output0, _) = if peer {
                        rank0.step_generation_timed_keep_payload(&batch0)?
                    } else {
                        rank0.step_generation_timed(&batch0)?
                    };
                    let payload = if peer {
                        rank0
                            .peer_payload_handle(group[0].0.rank0, group.len())
                            .map(Rank0Payload::Peer)?
                    } else {
                        let hc_w = rank0.model_spec().hc_width();
                        let mut payload = Vec::with_capacity(group.len() * hc_w);
                        for output in &mut output0.requests {
                            let rows = std::mem::take(&mut output.payload_bf16);
                            if rows.len() != hc_w {
                                return Err(ExecutorError::InvalidBatch(format!(
                                    "rank 0 returned {} payload values for one decode row, expected {hc_w}",
                                    rows.len(),
                                )));
                            }
                            payload.extend_from_slice(&rows);
                        }
                        Rank0Payload::Host(payload)
                    };
                    job_tx
                        .send(DecodeRank1Job {
                            offset: if group_index == 0 { 0 } else { split },
                            inputs: group.to_vec(),
                            payload,
                            publish_copy_done: group_index + 1 < groups.len(),
                        })
                        .map_err(|_| {
                            ExecutorError::InvalidBatch(
                                "rank-1 worker exited before accepting a decode group".into(),
                            )
                        })?;
                }
                let commits: Vec<_> = inputs
                    .iter()
                    .map(|(request, _)| (request.rank0, 0))
                    .collect();
                rank0.commit_many(&commits)
            })();
            drop(job_tx);
            drop(ack_tx);
            let worker_result = handle.join().map_err(|_| {
                ExecutorError::InvalidBatch("rank-1 decode worker panicked".to_owned())
            })?;
            match (produced, worker_result) {
                (Err(_), Err(worker_error)) => Err(worker_error),
                (Err(error), Ok(_)) => Err(error),
                (Ok(()), result) => result,
            }
        })?;
        let mut next_tokens = vec![0; inputs.len()];
        for (offset, tokens) in outputs {
            next_tokens[offset..offset + tokens.len()].copy_from_slice(&tokens);
        }
        Ok(next_tokens)
    }

    #[cfg(test)]
    pub(crate) fn rank0_executor(&self) -> &Layer0Executor<'ctx0> {
        &self.rank0
    }

    pub fn max_decode_tokens(&self) -> usize {
        self.rank0
            .max_decode_tokens()
            .min(self.rank1.max_decode_tokens())
    }

    pub fn max_step_tokens(&self) -> usize {
        self.rank0
            .max_step_tokens()
            .min(self.rank1.max_step_tokens())
    }

    #[cfg(test)]
    pub(crate) fn rank1_executor(&self) -> &Layer0Executor<'ctx1> {
        &self.rank1
    }
}

/// The shared shape contract of every batched verify entry point:
/// 1..=16 requests, one uniform draft count in `1..=max_drafts`, at
/// most `max_flat_rows` flattened rows.
fn check_verify_inputs(
    inputs: &[(BatchedRequest, i64, &[i32])],
    forced: &[ForcedRows],
    max_drafts: usize,
    max_flat_rows: usize,
) -> Result<(), ExecutorError> {
    if !forced.is_empty() && forced.len() != inputs.len() {
        return Err(ExecutorError::InvalidBatch(format!(
            "a batched verify step with forced rows needs them for each of its {} requests, got {}",
            inputs.len(),
            forced.len()
        )));
    }
    if inputs.is_empty() || inputs.len() > super::MAX_REQUESTS {
        return Err(ExecutorError::InvalidBatch(format!(
            "a batched verify step needs 1..={} requests",
            super::MAX_REQUESTS
        )));
    }
    let drafts = inputs[0].2.len();
    if drafts == 0 || drafts > max_drafts || inputs.iter().any(|(_, _, d)| d.len() != drafts) {
        return Err(ExecutorError::InvalidBatch(format!(
            "a batched verify step needs a uniform draft count in 1..={max_drafts}"
        )));
    }
    if inputs.len() * (drafts + 1) > max_flat_rows {
        return Err(ExecutorError::InvalidBatch(format!(
            "a batched verify step needs at most {max_flat_rows} flattened rows, got {}",
            inputs.len() * (drafts + 1)
        )));
    }
    Ok(())
}

fn log_graph_steps(rank: usize, executor: &Layer0Executor<'_>) {
    let summary = if executor.graph_step_counts().is_empty() {
        "no graphed decode steps".to_owned()
    } else {
        executor
            .graph_step_counts()
            .iter()
            .map(|(batch, counts)| {
                format!("b{batch}={} replay/{} eager", counts.replayed, counts.eager)
            })
            .collect::<Vec<_>>()
            .join(", ")
    };
    match executor.context.memory_info() {
        Ok((free, _)) => eprintln!(
            "sm80-serve: CUDA graph steps rank{rank}: {summary}; free device memory {} MiB",
            free / (1 << 20)
        ),
        Err(error) => eprintln!(
            "sm80-serve: CUDA graph steps rank{rank}: {summary}; free device memory unavailable: {error}"
        ),
    }
}

impl Drop for TwoRankGenerator<'_, '_> {
    fn drop(&mut self) {
        // Synchronize any in-flight GPU 1 async P2P DMA before `self.rank0`
        // drops and frees its `peer_staging` source buffer.
        let _ = self.rank1.drain_peer_async_dma();
    }
}

impl Drop for BatchedGenerator<'_, '_> {
    fn drop(&mut self) {
        // Synchronize any in-flight GPU 1 async P2P DMA before `self.rank0`
        // drops and frees its `peer_staging` source buffer.
        let _ = self.rank1.drain_peer_async_dma();
        log_graph_steps(0, &self.rank0);
        log_graph_steps(1, &self.rank1);
    }
}

/// Outcome of one request inside [`SingleRankGenerator::verify_step_dflash2_timed`].
#[derive(Clone, Debug)]
pub struct DFlash2VerifyOutcome {
    pub accepted: Accepted,
    pub replaced: Vec<(usize, i32)>,
    /// Starting flat row of this request's verified tokens inside `dflash2_taps_buffer`.
    /// Committed tap rows are `first_tap_row .. first_tap_row + accepted.count + 1`.
    pub first_tap_row: usize,
    /// Absolute sequence position of `first_tap_row` (the anchor token's position).
    pub committed_start_pos: usize,
}

/// Single-GPU full-model generator wrapping one [`Layer0Executor`] that owns
/// every layer `0..=model.last_layer`, the embedding table, PLE, and final head
/// on a single CUDA device — zero PP=2 transfer and zero peer staging.
pub struct SingleRankGenerator<'ctx> {
    executor: Layer0Executor<'ctx>,
    decode_steps: u64,
}

impl<'ctx> SingleRankGenerator<'ctx> {
    pub fn new(executor: Layer0Executor<'ctx>) -> Result<Self, ExecutorError> {
        let model = executor.model_spec();
        let layers = executor.layers();
        if layers.len() != model.num_layers as usize
            || layers
                .iter()
                .enumerate()
                .any(|(index, &layer)| layer != index as u32)
        {
            return Err(ExecutorError::InvalidPackage(format!(
                "single-GPU generation for {} needs layers 0..={}, got {layers:?}",
                model.name, model.last_layer
            )));
        }
        if !executor.has_embedding() {
            return Err(ExecutorError::InvalidPackage(
                "single-GPU generation needs embed_tokens.weight".to_owned(),
            ));
        }
        if !executor.has_final_head() {
            return Err(ExecutorError::InvalidPackage(
                "single-GPU generation needs the final lm_head".to_owned(),
            ));
        }
        Ok(Self {
            executor,
            decode_steps: 0,
        })
    }

    pub fn model_spec(&self) -> QwenModelSpec {
        self.executor.model_spec()
    }

    pub fn executor(&self) -> &Layer0Executor<'ctx> {
        &self.executor
    }

    pub fn executor_mut(&mut self) -> &mut Layer0Executor<'ctx> {
        &mut self.executor
    }

    pub fn slot_count(&self) -> usize {
        self.executor.slot_count()
    }

    pub fn max_decode_tokens(&self) -> usize {
        self.executor.max_decode_tokens()
    }

    pub fn max_step_tokens(&self) -> usize {
        self.executor.max_step_tokens()
    }

    pub fn fast_commit(&self) -> bool {
        self.executor.fast_commit()
    }

    pub fn mtp_tree_enabled(&self) -> bool {
        self.executor.mtp_tree_config().enabled
    }

    pub fn dflash2_taps_enabled(&self) -> bool {
        self.executor.dflash2_taps_enabled()
    }

    pub fn set_skip_dflash2_taps(&self, skip: bool) {
        self.executor.set_skip_dflash2_taps(skip);
    }

    pub fn dflash2_taps_buffer(&self) -> Option<&crate::cuda::DeviceBuffer<'ctx, u16>> {
        self.executor.dflash2_taps_buffer()
    }

    pub fn dflash2_taps_device_ptr(&self) -> Option<u64> {
        self.executor.dflash2_taps_device_ptr()
    }

    pub fn dflash2_taps_ready_rows(&self) -> Option<usize> {
        self.executor.dflash2_taps_ready_rows()
    }

    pub fn dflash2_qsa_sidecar_taps_enabled(&self) -> bool {
        self.executor.dflash2_qsa_sidecar_taps_enabled()
    }

    pub fn dflash2_qsa_sel_buffer(&self) -> Option<(&crate::cuda::DeviceBuffer<'ctx, i32>, usize)> {
        self.executor.dflash2_qsa_sel_buffer()
    }

    pub fn dflash2_final_hidden_buffer(&self) -> Option<&crate::cuda::DeviceBuffer<'ctx, u16>> {
        self.executor.dflash2_final_hidden_buffer()
    }

    pub fn set_skip_prefill_lm_head(&self, skip: bool) {
        self.executor.set_skip_prefill_lm_head(skip);
    }

    pub fn admit(&mut self) -> Result<Request, ExecutorError> {
        let request = self.executor.acquire()?;
        if let Err(error) = self.executor.initialize_fresh(request) {
            let _ = self.executor.release(request);
            return Err(error);
        }
        Ok(request)
    }

    pub fn fork(&mut self, source: Request) -> Result<Request, ExecutorError> {
        self.executor.fork(source)
    }

    pub fn release(&mut self, request: Request) -> Result<(), ExecutorError> {
        self.executor.release(request)
    }

    pub fn set_sampling(
        &mut self,
        request: Request,
        sampling: super::sample::Sampling,
        reply_start: usize,
    ) -> Result<(), ExecutorError> {
        self.executor.set_sampling(request, sampling, reply_start)
    }

    pub fn set_draft_proposals(
        &mut self,
        request: Request,
        proposals: Vec<super::sample::Proposal>,
    ) -> Result<(), ExecutorError> {
        self.executor.set_draft_proposals(request, proposals)
    }

    pub fn slot_sampling(&self, request: Request) -> Option<super::sample::Sampling> {
        self.executor.slot_sampling(request)
    }

    pub(crate) fn slot_sampler(&self, request: Request) -> Option<&super::sample::SlotSampler> {
        self.executor.slot_sampler(request)
    }

    pub fn committed_position(&self, request: Request) -> Result<i64, ExecutorError> {
        self.executor.committed_position(request)
    }

    pub fn ngram_context(&self, request: Request) -> Result<[i64; 2], ExecutorError> {
        self.executor.ngram_context(request)
    }

    pub fn ple_prefetcher(&self) -> Option<PlePrefetcher> {
        self.executor.ple_prefetcher()
    }

    pub fn prefetch_verify(&self, request: Request, current: i64, drafts: &[i32]) {
        let mut ids = vec![current];
        ids.extend(drafts.iter().map(|id| i64::from(*id)));
        let _ = self.executor.prefetch_token_inputs(request, &ids);
    }

    pub(crate) fn take_streams_compact_event(&self) -> Option<usize> {
        self.executor.take_tree_streams_compact_event()
    }

    fn resolve_pending(&mut self, requests: &[Request]) {
        for &request in requests {
            let _ = self.executor.resolve_failed_generation_step(request);
        }
    }

    pub fn prefill_chunk(
        &mut self,
        request: Request,
        token_ids: &[i64],
    ) -> Result<i32, ExecutorError> {
        Ok(self
            .prefill_chunk_checked(request, token_ids, false)?
            .next_token)
    }

    pub fn prefill_chunk_mtp(
        &mut self,
        request: Request,
        token_ids: &[i64],
    ) -> Result<BatchedPrefillChunk, ExecutorError> {
        self.prefill_chunk_checked(request, token_ids, true)
    }

    fn prefill_chunk_checked(
        &mut self,
        request: Request,
        token_ids: &[i64],
        require_multi: bool,
    ) -> Result<BatchedPrefillChunk, ExecutorError> {
        let limit = self.executor.max_step_tokens();
        if token_ids.is_empty() || token_ids.len() > limit {
            return Err(ExecutorError::InvalidBatch(format!(
                "a prefill chunk needs 1..={limit} tokens"
            )));
        }
        let input = DecodeRequest {
            request,
            tokens_bf16: Vec::new(),
            token_ids: token_ids.to_vec(),
            entry_pending: None,
            layer_inputs: Vec::new(),
            mtp_glue: None,
            device_inputs: false,
        };
        let chunk = (|| -> Result<BatchedPrefillChunk, ExecutorError> {
            let (output, _) =
                self.executor
                    .step_generation_prompt(&[input], false, require_multi)?;
            let next_token = output.requests[0].next_token.ok_or_else(|| {
                ExecutorError::InvalidBatch(
                    "single-GPU executor returned no greedy token".to_owned(),
                )
            })?;
            let multi_bf16 = output.requests[0].multi_bf16.clone();
            self.executor.commit(request, token_ids.len() - 1)?;
            Ok(BatchedPrefillChunk {
                next_token,
                multi_bf16,
            })
        })();
        let chunk = match chunk {
            Ok(chunk) => chunk,
            Err(error) => {
                self.resolve_pending(&[request]);
                return Err(error);
            }
        };
        let hc_w = self.executor.model_spec().hc_width();
        if require_multi && chunk.multi_bf16.len() != token_ids.len() * hc_w {
            return Err(ExecutorError::InvalidBatch(
                "single-GPU executor returned no per-token multi rows for the drafter absorb \
                 (a head_multi executor is required)"
                    .to_owned(),
            ));
        }
        Ok(chunk)
    }

    pub fn prefill_chunks(&mut self, chunks: &[(Request, &[i64])]) -> Result<Vec<i32>, ExecutorError> {
        Ok(self
            .prefill_chunks_checked(chunks, false)?
            .into_iter()
            .map(|chunk| chunk.next_token)
            .collect())
    }

    pub fn prefill_chunks_mtp(
        &mut self,
        chunks: &[(Request, &[i64])],
    ) -> Result<Vec<BatchedPrefillChunk>, ExecutorError> {
        self.prefill_chunks_checked(chunks, true)
    }

    fn prefill_chunks_checked(
        &mut self,
        chunks: &[(Request, &[i64])],
        require_multi: bool,
    ) -> Result<Vec<BatchedPrefillChunk>, ExecutorError> {
        let limit = self.executor.max_step_tokens();
        let total: usize = chunks.iter().map(|(_, ids)| ids.len()).sum();
        if chunks.is_empty()
            || chunks.len() > super::MAX_REQUESTS
            || total > limit
            || chunks
                .iter()
                .any(|(_, ids)| ids.is_empty() || ids.len() > limit)
        {
            return Err(ExecutorError::InvalidBatch(format!(
                "batched prefill needs nonempty chunks and at most {limit} flattened rows, got {total}"
            )));
        }
        let requests: Vec<_> = chunks.iter().map(|(request, _)| *request).collect();
        let batch: Vec<DecodeRequest> = chunks
            .iter()
            .map(|(request, ids)| DecodeRequest {
                request: *request,
                tokens_bf16: Vec::new(),
                token_ids: ids.to_vec(),
                entry_pending: None,
                layer_inputs: Vec::new(),
                mtp_glue: None,
                device_inputs: false,
            })
            .collect();
        let outputs = (|| -> Result<Vec<BatchedPrefillChunk>, ExecutorError> {
            let (output, _) = self.executor.step_generation_prefill_timed(&batch)?;
            let mut result = Vec::with_capacity(chunks.len());
            let mut commits = Vec::with_capacity(chunks.len());
            for ((request, ids), out) in chunks.iter().zip(output.requests) {
                let next_token = out.next_token.ok_or_else(|| {
                    ExecutorError::InvalidBatch(
                        "single-GPU executor returned no greedy token".to_owned(),
                    )
                })?;
                commits.push((*request, ids.len() - 1));
                result.push(BatchedPrefillChunk {
                    next_token,
                    multi_bf16: out.multi_bf16,
                });
            }
            self.executor.commit_many(&commits)?;
            Ok(result)
        })();
        let outputs = match outputs {
            Ok(outputs) => outputs,
            Err(error) => {
                self.resolve_pending(&requests);
                return Err(error);
            }
        };
        let hc_w = self.executor.model_spec().hc_width();
        if require_multi
            && outputs
                .iter()
                .zip(chunks)
                .any(|(output, (_, ids))| output.multi_bf16.len() != ids.len() * hc_w)
        {
            return Err(ExecutorError::InvalidBatch(
                "single-GPU executor returned no per-token multi rows for the drafter absorb \
                 (a head_multi executor is required)"
                    .to_owned(),
            ));
        }
        Ok(outputs)
    }

    pub fn decode_step(&mut self, inputs: &[(Request, i64)]) -> Result<Vec<i32>, ExecutorError> {
        self.decode_steps += 1;
        if self.decode_steps.is_multiple_of(GRAPH_LOG_INTERVAL) {
            log_graph_steps(0, &self.executor);
        }
        if inputs.is_empty() || inputs.len() > super::MAX_REQUESTS {
            return Err(ExecutorError::InvalidBatch(format!(
                "a batched decode step needs 1..={} requests",
                super::MAX_REQUESTS
            )));
        }
        let batch: Vec<DecodeRequest> = inputs
            .iter()
            .map(|(request, token)| DecodeRequest {
                request: *request,
                tokens_bf16: Vec::new(),
                token_ids: vec![*token],
                entry_pending: None,
                layer_inputs: Vec::new(),
                mtp_glue: None,
                device_inputs: false,
            })
            .collect();
        let stepped = (|| -> Result<Vec<i32>, ExecutorError> {
            let (output, _) = self.executor.step_generation_timed(&batch)?;
            let mut next_tokens = Vec::with_capacity(inputs.len());
            for out in &output.requests {
                next_tokens.push(out.next_token.ok_or_else(|| {
                    ExecutorError::InvalidBatch(
                        "single-GPU executor returned no greedy token".to_owned(),
                    )
                })?);
            }
            let commits: Vec<_> = inputs.iter().map(|(request, _)| (*request, 0)).collect();
            self.executor.commit_many(&commits)?;
            Ok(next_tokens)
        })();
        match stepped {
            Ok(next) => Ok(next),
            Err(error) => {
                let requests: Vec<_> = inputs.iter().map(|(request, _)| *request).collect();
                self.resolve_pending(&requests);
                Err(error)
            }
        }
    }

    pub fn verify_step(
        &mut self,
        inputs: &[(Request, i64, &[i32])],
    ) -> Result<Vec<BatchedVerifyOutcome>, ExecutorError> {
        self.verify_step_timed(inputs, &[])
            .map(|(outcomes, _)| outcomes)
    }

    pub fn verify_step_timed(
        &mut self,
        inputs: &[(Request, i64, &[i32])],
        forced: &[ForcedRows],
    ) -> Result<(Vec<BatchedVerifyOutcome>, BatchedVerifyTiming), ExecutorError> {
        self.decode_steps += 1;
        if self.decode_steps.is_multiple_of(GRAPH_LOG_INTERVAL) {
            log_graph_steps(0, &self.executor);
        }
        let max_drafts = self.max_decode_tokens().saturating_sub(1);
        let max_step_tokens = self.max_step_tokens();
        if inputs.is_empty() || inputs.len() > super::MAX_REQUESTS {
            return Err(ExecutorError::InvalidBatch(format!(
                "a batched verify step needs 1..={} requests",
                super::MAX_REQUESTS
            )));
        }
        if !forced.is_empty() && forced.len() != inputs.len() {
            return Err(ExecutorError::InvalidBatch(
                "forced rows must cover every verify input or be empty".to_owned(),
            ));
        }
        let drafts_len = inputs[0].2.len();
        if drafts_len == 0 || drafts_len > max_drafts {
            return Err(ExecutorError::InvalidBatch(format!(
                "verify draft count must be in 1..={max_drafts}"
            )));
        }
        if inputs.iter().any(|(_, _, drafts)| drafts.len() != drafts_len) {
            return Err(ExecutorError::InvalidBatch(
                "batched verify needs uniform draft counts".to_owned(),
            ));
        }
        let rows = 1 + drafts_len;
        if inputs.len() * rows > max_step_tokens {
            return Err(ExecutorError::InvalidBatch(format!(
                "batched verify flattened rows {} exceeds limit {max_step_tokens}",
                inputs.len() * rows
            )));
        }
        let stepped = (|| -> Result<(Vec<BatchedVerifyOutcome>, BatchedVerifyTiming), ExecutorError> {
            let batch: Vec<DecodeRequest> = inputs
                .iter()
                .map(|(request, current, drafts)| {
                    let mut token_ids = Vec::with_capacity(rows);
                    token_ids.push(*current);
                    token_ids.extend(drafts.iter().map(|&id| i64::from(id)));
                    DecodeRequest {
                        request: *request,
                        tokens_bf16: Vec::new(),
                        token_ids,
                        entry_pending: None,
                        layer_inputs: Vec::new(),
                        mtp_glue: None,
                        device_inputs: false,
                    }
                })
                .collect();
            let (output, timing) = self.executor.step_generation_keep_multi(&batch, false)?;
            let accept_started = Instant::now();
            let mut outcomes = Vec::with_capacity(inputs.len());
            let mut commits = Vec::with_capacity(inputs.len());
            for (index, ((request, _, drafts), out)) in
                inputs.iter().zip(output.requests).enumerate()
            {
                let multi = verify_multi_rows(&self.executor, *request, rows)
                    .ok_or_else(no_verify_multi_rows)?;
                let (accepted, replaced) =
                    forced_accept(drafts, &out.argmax, forced_rows_of(forced, index))?;
                commits.push((*request, accepted.count));
                outcomes.push(BatchedVerifyOutcome {
                    accepted,
                    multi,
                    replaced,
                });
            }
            let accept_seconds = accept_started.elapsed().as_secs_f64();
            let commit_started = Instant::now();
            self.executor.commit_many(&commits)?;
            let commit_seconds = commit_started.elapsed().as_secs_f64();
            Ok((
                outcomes,
                BatchedVerifyTiming {
                    rank0: StepTiming::default(),
                    rank1: timing,
                    peer_copy_seconds: 0.0,
                    accept_seconds,
                    commit_rank0_seconds: 0.0,
                    commit_rank1_seconds: commit_seconds,
                },
            ))
        })();
        match stepped {
            Ok(res) => Ok(res),
            Err(error) => {
                let requests: Vec<_> = inputs.iter().map(|(request, _, _)| *request).collect();
                self.resolve_pending(&requests);
                Err(error)
            }
        }
    }

    /// Batched speculative verification for `Qwen4-35B-A3B-Dflash2`: runs the
    /// target forward pass with GPU-0 hidden taps enabled (no `head_multi`
    /// required), accepts the longest matching prefix (greedy or exact sampled
    /// via `SlotSampler` + `draft_proposals`), commits `accepted.count`, and
    /// returns the flat tap row offsets for zero-copy on-GPU projection.
    pub fn verify_step_dflash2_timed(
        &mut self,
        inputs: &[(Request, i64, &[i32])],
        forced: &[ForcedRows],
    ) -> Result<(Vec<DFlash2VerifyOutcome>, BatchedVerifyTiming), ExecutorError> {
        self.decode_steps += 1;
        if self.decode_steps.is_multiple_of(GRAPH_LOG_INTERVAL) {
            log_graph_steps(0, &self.executor);
        }
        let max_drafts = self.max_decode_tokens().saturating_sub(1);
        let max_step_tokens = self.max_step_tokens();
        if inputs.is_empty() || inputs.len() > super::MAX_REQUESTS {
            return Err(ExecutorError::InvalidBatch(format!(
                "a batched DFlash2 verify step needs 1..={} requests",
                super::MAX_REQUESTS
            )));
        }
        if !forced.is_empty() && forced.len() != inputs.len() {
            return Err(ExecutorError::InvalidBatch(
                "forced rows must cover every verify input or be empty".to_owned(),
            ));
        }
        let drafts_len = inputs[0].2.len();
        if drafts_len == 0 || drafts_len > max_drafts {
            return Err(ExecutorError::InvalidBatch(format!(
                "DFlash2 verify draft count must be in 1..={max_drafts}"
            )));
        }
        if inputs.iter().any(|(_, _, drafts)| drafts.len() != drafts_len) {
            return Err(ExecutorError::InvalidBatch(
                "batched DFlash2 verify needs uniform draft counts".to_owned(),
            ));
        }
        let rows = 1 + drafts_len;
        if inputs.len() * rows > max_step_tokens {
            return Err(ExecutorError::InvalidBatch(format!(
                "batched DFlash2 verify flattened rows {} exceeds limit {max_step_tokens}",
                inputs.len() * rows
            )));
        }
        let mut start_positions = Vec::with_capacity(inputs.len());
        for &(request, _, _) in inputs {
            let pos = self.executor.committed_position(request)?;
            let next_pos = usize::try_from(pos + 1).map_err(|_| {
                ExecutorError::InvalidBatch(format!("invalid committed position {pos}"))
            })?;
            start_positions.push(next_pos);
        }
        let stepped = (|| -> Result<(Vec<DFlash2VerifyOutcome>, BatchedVerifyTiming), ExecutorError> {
            let batch: Vec<DecodeRequest> = inputs
                .iter()
                .map(|(request, current, drafts)| {
                    let mut token_ids = Vec::with_capacity(rows);
                    token_ids.push(*current);
                    token_ids.extend(drafts.iter().map(|&id| i64::from(id)));
                    DecodeRequest {
                        request: *request,
                        tokens_bf16: Vec::new(),
                        token_ids,
                        entry_pending: None,
                        layer_inputs: Vec::new(),
                        mtp_glue: None,
                        device_inputs: false,
                    }
                })
                .collect();
            let (output, timing) = self.executor.step_generation_keep_multi(&batch, false)?;
            let accept_started = Instant::now();
            let mut outcomes = Vec::with_capacity(inputs.len());
            let mut commits = Vec::with_capacity(inputs.len());
            for (index, (((request, _, drafts), out), committed_start_pos)) in inputs
                .iter()
                .zip(output.requests)
                .zip(start_positions)
                .enumerate()
            {
                let (accepted, replaced) =
                    forced_accept(drafts, &out.argmax, forced_rows_of(forced, index))?;
                commits.push((*request, accepted.count));
                outcomes.push(DFlash2VerifyOutcome {
                    accepted,
                    replaced,
                    first_tap_row: index * rows,
                    committed_start_pos,
                });
            }
            let accept_seconds = accept_started.elapsed().as_secs_f64();
            let commit_started = Instant::now();
            self.executor.commit_many(&commits)?;
            let commit_seconds = commit_started.elapsed().as_secs_f64();
            Ok((
                outcomes,
                BatchedVerifyTiming {
                    rank0: StepTiming::default(),
                    rank1: timing,
                    peer_copy_seconds: 0.0,
                    accept_seconds,
                    commit_rank0_seconds: 0.0,
                    commit_rank1_seconds: commit_seconds,
                },
            ))
        })();
        match stepped {
            Ok(res) => Ok(res),
            Err(error) => {
                let requests: Vec<_> = inputs.iter().map(|(request, _, _)| *request).collect();
                self.resolve_pending(&requests);
                Err(error)
            }
        }
    }

    pub fn verify_tree_step_timed(
        &mut self,
        request: Request,
        current: i64,
        drafts: &[i32],
        tree: super::tree_spec::TreeSpec,
        proposals: Option<&super::tree_spec::TreeProposals>,
    ) -> Result<
        (
            super::tree_spec::TreeVerifyOutcome,
            super::DeviceMultiRows,
            BatchedVerifyTiming,
        ),
        ExecutorError,
    > {
        self.decode_steps += 1;
        if self.decode_steps.is_multiple_of(GRAPH_LOG_INTERVAL) {
            log_graph_steps(0, &self.executor);
        }
        if drafts.len() + 1 != tree.len {
            return Err(ExecutorError::InvalidBatch(format!(
                "tree verify expected {} drafts for tree.len {}, got {}",
                tree.len.saturating_sub(1),
                tree.len,
                drafts.len()
            )));
        }
        if tree.len > self.max_decode_tokens() {
            return Err(ExecutorError::InvalidBatch(format!(
                "tree verify size {} exceeds max_decode_tokens {}",
                tree.len,
                self.max_decode_tokens()
            )));
        }
        let stepped = (|| -> Result<_, ExecutorError> {
            let rows = tree.len;
            let mut token_ids = Vec::with_capacity(rows);
            token_ids.push(current);
            token_ids.extend(drafts.iter().map(|&id| i64::from(id)));
            let req = DecodeRequest {
                request,
                tokens_bf16: Vec::new(),
                token_ids,
                entry_pending: None,
                layer_inputs: Vec::new(),
                mtp_glue: None,
                device_inputs: false,
            };
            let (outcome, timing) = self
                .executor
                .step_generation_tree_verify_keep_multi(req, tree, proposals)?;
            let accept_started = Instant::now();
            let multi_all = verify_multi_rows(&self.executor, request, rows)
                .ok_or_else(no_verify_multi_rows)?;
            let multi = multi_all
                .prefix(outcome.accepted_path.len())
                .ok_or_else(no_verify_multi_rows)?;
            let accept_seconds = accept_started.elapsed().as_secs_f64();
            let commit_started = Instant::now();
            self.executor
                .commit_tree(request, &outcome.accepted_path, true)?;
            let commit_seconds = commit_started.elapsed().as_secs_f64();
            Ok((
                outcome,
                multi,
                BatchedVerifyTiming {
                    rank0: StepTiming::default(),
                    rank1: timing,
                    peer_copy_seconds: 0.0,
                    accept_seconds,
                    commit_rank0_seconds: 0.0,
                    commit_rank1_seconds: commit_seconds,
                },
            ))
        })();
        match stepped {
            Ok(res) => Ok(res),
            Err(error) => {
                self.resolve_pending(&[request]);
                Err(error)
            }
        }
    }
}

impl Drop for SingleRankGenerator<'_> {
    fn drop(&mut self) {
        log_graph_steps(0, &self.executor);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BOTH: Option<PeerAccess> = Some(PeerAccess {
        rank0_to_rank1: true,
        rank1_to_rank0: true,
    });
    const ONE_WAY: Option<PeerAccess> = Some(PeerAccess {
        rank0_to_rank1: true,
        rank1_to_rank0: false,
    });

    /// Dropping a held peer copy blocks until the parent acks its wait
    /// or drops the ack sender. The parent side sleeps first, so a drop
    /// that does not wait returns before `released` is set.
    #[test]
    fn peer_copy_ack_drop_waits_for_the_ack_or_a_dropped_sender() {
        use crate::cuda::{Context, ffi::mock};
        use std::sync::atomic::{AtomicBool, Ordering};
        mock::reset();
        let context = Context::with_driver(mock::driver(), 0).unwrap();
        let stream = context.stream().unwrap();
        for acked in [true, false] {
            let (ack_tx, ack_rx) = std::sync::mpsc::channel();
            let released = AtomicBool::new(false);
            let held = PeerCopyAck {
                copy: Some(OverlapPeerCopy {
                    start: None,
                    end: stream.record_event().unwrap(),
                }),
                ack: Some(&ack_rx),
            };
            std::thread::scope(|scope| {
                scope.spawn(|| {
                    std::thread::sleep(std::time::Duration::from_millis(100));
                    released.store(true, Ordering::SeqCst);
                    if acked {
                        ack_tx.send(()).unwrap();
                    } else {
                        drop(ack_tx);
                    }
                });
                drop(held);
                assert!(released.load(Ordering::SeqCst), "acked={acked}");
            });
        }
    }

    #[test]
    fn payload_mode_selection_falls_back_unless_peer_is_proven() {
        use PpPayloadMode::{Host, Peer};
        use PpPeerRequest::{Auto, Off, On};

        for (request, access, expected) in [
            (Off, BOTH, Some(Host)),
            (Auto, BOTH, Some(Peer)),
            (Auto, ONE_WAY, Some(Host)),
            (Auto, None, Some(Host)),
            (On, BOTH, Some(Peer)),
            (On, ONE_WAY, None),
            (On, None, None),
        ] {
            assert_eq!(select_payload_mode(request, access).ok(), expected);
        }
    }
}
