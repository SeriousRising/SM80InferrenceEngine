//! Zero-PCIe multi-replica (`--dp N`, `N in {1, 2}`) request router with
//! prefix-affinity + least-loaded slot scheduling and strict request
//! conservation matching `experiments/bend/LAWS.bend`.
//!
//! Each replica owns its own CUDA device, executor, optional DSpark drafter,
//! tokenizer pair, scheduler, and prefix cache — zero cross-GPU communication.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use serde_json::{Value, json};
use tokio::sync::mpsc;

use super::http::{
    Event, GroupLeaseCleanup, InFlight, Job, WakeOnDrop, WakingSender, WorkerHandle,
};
use super::openai::{ApiError, ChatRequest};
use super::thinking::ReplyFormat;

/// Chunk size in canonicalized prompt bytes (~64 tokens) for prefix-affinity hashing.
const PREFIX_BLOCK_BYTES: usize = 256;
/// Maximum cumulative block hashes evaluated per request.
const MAX_HASHES_PER_REQUEST: usize = 256;
/// Maximum prefix hashes retained per replica before LRU pruning.
const MAX_AFFINITY_HASHES_PER_REPLICA: usize = 4096;

/// Canonical multi-level prefix block hashes for a [`ChatRequest`].
///
/// Emits a cumulative FNV-1a hash every `PREFIX_BLOCK_BYTES` bytes and at each
/// message boundary so prompts sharing a system prompt, tool schema, or
/// multi-turn conversation prefix produce identical leading hashes.
pub fn canonical_prefix_hashes(request: &ChatRequest) -> Vec<u64> {
    struct PrefixHasher {
        hashes: Vec<u64>,
        state: u64,
        bytes_in_block: usize,
    }
    impl PrefixHasher {
        /// Folds template options into the running hash state without emitting
        /// a standalone prefix hash, so normalized default kwargs (like
        /// `{"enable_thinking": false}`) differentiate incompatible templates
        /// without making unrelated prompts appear to share a cached prefix.
        fn feed_salt(&mut self, bytes: &[u8]) {
            for &b in bytes {
                self.state ^= u64::from(b);
                self.state = self.state.wrapping_mul(0x0100_0000_01b3);
            }
        }

        fn is_full(&self) -> bool {
            self.hashes.len() >= MAX_HASHES_PER_REQUEST
        }

        fn feed_bytes(&mut self, bytes: &[u8]) {
            if self.is_full() {
                return;
            }
            for &b in bytes {
                self.state ^= u64::from(b);
                self.state = self.state.wrapping_mul(0x0100_0000_01b3);
                self.bytes_in_block += 1;
                if self.bytes_in_block >= PREFIX_BLOCK_BYTES {
                    self.hashes.push(self.state);
                    self.bytes_in_block = 0;
                    if self.is_full() {
                        return;
                    }
                }
            }
        }

        fn flush_boundary(&mut self) {
            if self.bytes_in_block > 0 && !self.is_full() {
                self.hashes.push(self.state);
            }
            self.bytes_in_block = 0;
        }
    }

    let mut hasher = PrefixHasher {
        hashes: Vec::new(),
        state: 0xcbf2_9ce4_8422_2325,
        bytes_in_block: 0,
    };

    if let Some(kwargs) = &request.chat_template_kwargs {
        hasher.feed_salt(kwargs.to_string().as_bytes());
        hasher.feed_salt(&[0x1d]);
    }
    if !request.tools.is_empty() {
        for tool in &request.tools {
            if hasher.is_full() {
                break;
            }
            hasher.feed_bytes(tool.to_string().as_bytes());
            hasher.feed_bytes(&[0x1f]);
        }
        hasher.flush_boundary();
    }
    'messages: for msg in &request.messages {
        if hasher.is_full() {
            break;
        }
        hasher.feed_bytes(msg.role.as_bytes());
        hasher.feed_bytes(&[0x00]);
        hasher.feed_bytes(msg.content.as_bytes());
        if !msg.extra.is_empty() && !hasher.is_full() {
            let mut keys: Vec<&String> = msg.extra.keys().collect();
            keys.sort();
            for key in keys {
                if hasher.is_full() {
                    break 'messages;
                }
                hasher.feed_bytes(&[0x01]);
                hasher.feed_bytes(key.as_bytes());
                hasher.feed_bytes(&[0x02]);
                if hasher.is_full() {
                    break 'messages;
                }
                hasher.feed_bytes(msg.extra[key].to_string().as_bytes());
            }
        }
        hasher.feed_bytes(&[0x1e]);
        hasher.flush_boundary();
    }
    hasher.hashes
}

struct ReplicaEntry {
    jobs: Arc<WakingSender<Job>>,
    inflight: Arc<AtomicUsize>,
    dead: Arc<AtomicBool>,
    routed_total: AtomicU64,
}

#[derive(Clone, Debug)]
struct GroupPin {
    pin_id: u64,
    replica: usize,
    count: usize,
    arrived: usize,
    active_leases: usize,
    seen_indices: HashSet<usize>,
}

pub(super) struct RouterState {
    seq: u64,
    next_pin_id: u64,
    replica_hashes: Vec<HashMap<u64, u64>>,
    group_pins: HashMap<String, GroupPin>,
}

impl RouterState {
    fn new(replicas: usize) -> Self {
        Self {
            seq: 0,
            next_pin_id: 1,
            replica_hashes: vec![HashMap::new(); replicas],
            group_pins: HashMap::new(),
        }
    }

    fn alloc_pin_id(&mut self) -> u64 {
        let id = self.next_pin_id;
        self.next_pin_id = self.next_pin_id.wrapping_add(1).max(1);
        id
    }

    fn longest_match_depth(&self, replica: usize, hashes: &[u64]) -> usize {
        let seen = &self.replica_hashes[replica];
        if seen.is_empty() {
            return 0;
        }
        for (i, hash) in hashes.iter().enumerate().rev() {
            if seen.contains_key(hash) {
                return i + 1;
            }
        }
        0
    }

    fn record_hashes(&mut self, replica: usize, hashes: &[u64]) {
        self.seq = self.seq.wrapping_add(1);
        let now = self.seq;
        let map = &mut self.replica_hashes[replica];
        for &hash in hashes {
            map.insert(hash, now);
        }
        if map.len() > MAX_AFFINITY_HASHES_PER_REPLICA {
            let mut entries: Vec<(u64, u64)> = map.iter().map(|(&k, &v)| (k, v)).collect();
            entries.sort_by_key(|&(_, seq)| seq);
            let remove_count = map.len() - (MAX_AFFINITY_HASHES_PER_REPLICA / 2);
            for (hash, _) in entries.into_iter().take(remove_count) {
                map.remove(&hash);
            }
        }
    }

    pub(super) fn release_group_lease(&mut self, group_id: &str, pin_id: u64) {
        if let Some(pin) = self.group_pins.get_mut(group_id)
            && pin.pin_id == pin_id
        {
            pin.active_leases = pin.active_leases.saturating_sub(1);
            if pin.active_leases == 0 {
                self.group_pins.remove(group_id);
            }
        }
    }
}

/// Zero-PCIe multi-replica router fronting `1..=2` independent [`WorkerHandle`]s.
pub struct DpRouter {
    replicas: Vec<ReplicaEntry>,
    /// Active slot capacity per replica (`max_batch.max(1)`).
    replica_capacity: usize,
    /// Shared queue allowance on top of healthy replica active slots.
    max_queued: usize,
    /// Total admission cap (`replicas.len() * replica_capacity + max_queued`).
    total_limit: usize,
    /// Whether prefix-affinity routing is active (enabled only when replica
    /// prefix caching is enabled, i.e. `prefix_cache > 0`). When false,
    /// requests balance strictly by load and free capacity.
    prefix_affinity: bool,
    total_inflight: Arc<AtomicUsize>,
    state: Arc<Mutex<RouterState>>,
}

impl DpRouter {
    /// Builds a router over one or more independent replica workers.
    ///
    /// Prefix-affinity routing defaults to off (`prefix_cache == 0`); call
    /// [`Self::with_prefix_cache`] or [`Self::with_prefix_affinity`] when
    /// replicas retain prefix cache entries.
    pub fn new(
        workers: &[WorkerHandle],
        replica_capacity: usize,
        max_queued: usize,
    ) -> Result<Self, String> {
        if workers.is_empty() {
            return Err("DpRouter requires at least one worker replica".to_owned());
        }
        if workers.len() == 1 {
            return Ok(Self::single(&workers[0], replica_capacity, max_queued));
        }
        let cap = replica_capacity.max(1);
        let total_limit = workers.len().saturating_mul(cap).saturating_add(max_queued);
        let replicas = workers
            .iter()
            .map(|worker| ReplicaEntry {
                jobs: Arc::clone(&worker.jobs),
                inflight: Arc::clone(&worker.inflight),
                dead: Arc::clone(&worker.dead),
                routed_total: AtomicU64::new(0),
            })
            .collect();
        Ok(Self {
            replicas,
            replica_capacity: cap,
            max_queued,
            total_limit,
            prefix_affinity: false,
            total_inflight: Arc::new(AtomicUsize::new(0)),
            state: Arc::new(Mutex::new(RouterState::new(workers.len()))),
        })
    }

    /// Wraps a single [`WorkerHandle`] with zero routing overhead (`dp == 1`).
    pub fn single(worker: &WorkerHandle, replica_capacity: usize, max_queued: usize) -> Self {
        let cap = replica_capacity.max(1);
        Self {
            replicas: vec![ReplicaEntry {
                jobs: Arc::clone(&worker.jobs),
                inflight: Arc::clone(&worker.inflight),
                dead: Arc::clone(&worker.dead),
                routed_total: AtomicU64::new(0),
            }],
            replica_capacity: cap,
            max_queued,
            total_limit: cap.saturating_add(max_queued),
            prefix_affinity: false,
            total_inflight: Arc::clone(&worker.inflight),
            state: Arc::new(Mutex::new(RouterState::new(1))),
        }
    }

    /// Enables prefix-affinity routing iff replica prefix caching is enabled (`entries > 0`).
    pub fn with_prefix_cache(mut self, entries: usize) -> Self {
        self.prefix_affinity = entries > 0;
        self
    }

    /// Explicitly toggles prefix-affinity routing.
    pub fn with_prefix_affinity(mut self, enabled: bool) -> Self {
        self.prefix_affinity = enabled;
        self
    }

    pub fn prefix_affinity(&self) -> bool {
        self.prefix_affinity
    }

    pub fn dp(&self) -> usize {
        self.replicas.len()
    }

    pub fn replica_capacity(&self) -> usize {
        self.replica_capacity
    }

    pub fn total_limit(&self) -> usize {
        self.total_limit
    }

    pub fn total_inflight(&self) -> usize {
        self.total_inflight.load(Ordering::Acquire)
    }

    pub fn replica_inflight(&self, replica: usize) -> usize {
        self.replicas
            .get(replica)
            .map_or(0, |r| r.inflight.load(Ordering::Acquire))
    }

    pub fn replica_routed_counts(&self) -> Vec<u64> {
        self.replicas
            .iter()
            .map(|r| r.routed_total.load(Ordering::Relaxed))
            .collect()
    }

    pub fn healthy_replicas(&self) -> usize {
        self.replicas
            .iter()
            .filter(|r| !r.dead.load(Ordering::Acquire))
            .count()
    }

    pub fn all_dead(&self) -> bool {
        self.healthy_replicas() == 0
    }

    /// Formats the `/health` JSON response. Preserves the exact legacy schema when `dp == 1`.
    pub fn health_status(&self) -> (bool, Value) {
        let inflight = self.total_inflight();
        if self.replicas.len() == 1 {
            let dead = self.replicas[0].dead.load(Ordering::Acquire);
            if dead {
                (
                    false,
                    json!({"status": "engine_dead", "busy": inflight > 0, "inflight": inflight}),
                )
            } else {
                (
                    true,
                    json!({"status": "ok", "busy": inflight > 0, "inflight": inflight}),
                )
            }
        } else {
            let healthy = self.healthy_replicas();
            let replica_inflight: Vec<usize> = self
                .replicas
                .iter()
                .map(|r| r.inflight.load(Ordering::Acquire))
                .collect();
            let active_slots: usize = replica_inflight
                .iter()
                .map(|&n| n.min(self.replica_capacity))
                .sum();
            let total_slots = self.replicas.len() * self.replica_capacity;
            let status = if healthy == self.replicas.len() {
                "ok"
            } else if healthy > 0 {
                "degraded"
            } else {
                "engine_dead"
            };
            (
                healthy > 0,
                json!({
                    "status": status,
                    "busy": inflight > 0,
                    "inflight": inflight,
                    "dp": self.replicas.len(),
                    "replicas_healthy": healthy,
                    "active_slots": active_slots,
                    "total_slots": total_slots,
                    "replica_inflight": replica_inflight,
                }),
            )
        }
    }

    /// One extra in-flight request can buy a prefix hit. Beyond that, prefer the lighter replica.
    fn choose_with_affinity(
        &self,
        candidates: &[usize],
        state: &RouterState,
        hashes: &[u64],
    ) -> usize {
        let min_load = candidates
            .iter()
            .map(|&i| self.replica_inflight(i))
            .min()
            .expect("healthy candidates");
        *candidates
            .iter()
            .min_by_key(|&&i| {
                let load = self.replica_inflight(i);
                let depth = if self.prefix_affinity && load <= min_load.saturating_add(1) {
                    state.longest_match_depth(i, hashes)
                } else {
                    0
                };
                (std::cmp::Reverse(depth), load, i)
            })
            .expect("healthy candidates")
    }

    /// Selects a replica, reserves its admission lease, and dispatches `Job` to that replica.
    ///
    /// Guarantees Bend admission conservation (`admitted + queued == pending`, `inflight <= limit`)
    /// via RAII [`InFlight`] drop guards on both per-replica and aggregate counters.
    pub(super) fn dispatch(
        &self,
        request: ChatRequest,
        events: mpsc::UnboundedSender<Event>,
        cancel: Arc<AtomicBool>,
        tokenize_only: bool,
        reply_format: ReplyFormat,
    ) -> Result<Option<WakeOnDrop>, ApiError> {
        if self.all_dead() {
            return Err(ApiError::unavailable(
                "engine worker died after a fatal error; restart sm80-serve",
            ));
        }

        // Fast single-replica path (`dp == 1`): zero mutex contention or prefix hashing.
        if self.replicas.len() == 1 {
            let replica = &self.replicas[0];
            if replica.inflight.fetch_add(1, Ordering::AcqRel) >= self.total_limit {
                replica.inflight.fetch_sub(1, Ordering::AcqRel);
                return Err(ApiError::too_many_requests(
                    "the native engine is at capacity and its queue is full",
                ));
            }
            replica.routed_total.fetch_add(1, Ordering::Relaxed);
            let job = Job {
                request,
                events,
                cancel,
                _inflight: InFlight::single(Arc::clone(&replica.inflight)),
                tokenize_only,
                reply_format,
            };
            if replica.jobs.send(job).is_err() {
                return Err(ApiError::unavailable(
                    "engine worker is not running; restart sm80-serve",
                ));
            }
            return Ok(replica.jobs.wake.clone());
        }

        let hashes = if tokenize_only || !self.prefix_affinity {
            Vec::new()
        } else {
            canonical_prefix_hashes(&request)
        };

        let (chosen, group_cleanup) = {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let healthy_indices: Vec<usize> = self
                .replicas
                .iter()
                .enumerate()
                .filter_map(|(i, r)| (!r.dead.load(Ordering::Acquire)).then_some(i))
                .collect();
            if healthy_indices.is_empty() {
                return Err(ApiError::unavailable(
                    "engine worker died after a fatal error; restart sm80-serve",
                ));
            }
            let effective_limit = healthy_indices
                .len()
                .saturating_mul(self.replica_capacity)
                .saturating_add(self.max_queued);
            if self.total_inflight.load(Ordering::Acquire) >= effective_limit {
                return Err(ApiError::too_many_requests(
                    "the native engine is at capacity and its queue is full",
                ));
            }

            let mut group_cleanup: Option<GroupLeaseCleanup> = None;
            let chosen = if tokenize_only {
                *healthy_indices
                    .iter()
                    .min_by_key(|&&i| (self.replicas[i].inflight.load(Ordering::Acquire), i))
                    .expect("nonempty healthy")
            } else if let Some(group) = &request.start_group {
                let existing = state
                    .group_pins
                    .get(&group.id)
                    .map(|pin| (pin.replica, pin.count));
                match existing {
                    Some((pinned_replica, _)) => {
                        if self.replicas[pinned_replica].dead.load(Ordering::Acquire) {
                            state.group_pins.remove(&group.id);
                            return Err(ApiError::unavailable(
                                "replica hosting start_group died; retry request",
                            ));
                        }
                        if let Some(pin) = state.group_pins.get_mut(&group.id) {
                            // Duplicate member index or mismatched count must route to the pinned
                            // replica so its enqueue_job rejects it with 400, without evicting or
                            // mutating the active pin that legitimate members still depend on.
                            let valid_member = group.count == pin.count
                                && !pin.seen_indices.contains(&group.index);
                            if valid_member {
                                pin.seen_indices.insert(group.index);
                                pin.arrived += 1;
                                pin.active_leases += 1;
                                let pin_id = pin.pin_id;
                                if pin.arrived >= pin.count {
                                    state.group_pins.remove(&group.id);
                                } else {
                                    group_cleanup = Some(GroupLeaseCleanup::new(
                                        Arc::clone(&self.state),
                                        group.id.clone(),
                                        pin_id,
                                    ));
                                }
                            }
                        }
                        pinned_replica
                    }
                    None => {
                        // Prefer a healthy replica that can fit the whole start group under capacity,
                        // maximizing prefix match depth and minimizing load.
                        let fits: Vec<usize> = healthy_indices
                            .iter()
                            .copied()
                            .filter(|&i| {
                                self.replicas[i].inflight.load(Ordering::Acquire) + group.count
                                    <= self.replica_capacity
                            })
                            .collect();
                        let candidates = if fits.is_empty() {
                            &healthy_indices
                        } else {
                            &fits
                        };
                        let best = self.choose_with_affinity(candidates, &state, &hashes);
                        if self.prefix_affinity && !hashes.is_empty() {
                            state.record_hashes(best, &hashes);
                        }
                        if group.count > 1 {
                            let pin_id = state.alloc_pin_id();
                            let mut seen_indices = HashSet::with_capacity(group.count);
                            seen_indices.insert(group.index);
                            state.group_pins.insert(
                                group.id.clone(),
                                GroupPin {
                                    pin_id,
                                    replica: best,
                                    count: group.count,
                                    arrived: 1,
                                    active_leases: 1,
                                    seen_indices,
                                },
                            );
                            group_cleanup = Some(GroupLeaseCleanup::new(
                                Arc::clone(&self.state),
                                group.id.clone(),
                                pin_id,
                            ));
                        }
                        best
                    }
                }
            } else {
                // Regular request: longest matching prefix among under-capacity healthy replicas,
                // tie-breaking by lowest (in_flight, replica_id); if all replicas are at capacity,
                // route to least-loaded healthy replica.
                let under_cap: Vec<usize> = healthy_indices
                    .iter()
                    .copied()
                    .filter(|&i| {
                        self.replicas[i].inflight.load(Ordering::Acquire) < self.replica_capacity
                    })
                    .collect();
                let best = if !under_cap.is_empty() {
                    self.choose_with_affinity(&under_cap, &state, &hashes)
                } else {
                    *healthy_indices
                        .iter()
                        .min_by_key(|&&i| (self.replicas[i].inflight.load(Ordering::Acquire), i))
                        .expect("nonempty healthy")
                };
                if self.prefix_affinity && !hashes.is_empty() {
                    state.record_hashes(best, &hashes);
                }
                best
            };

            self.replicas[chosen]
                .inflight
                .fetch_add(1, Ordering::AcqRel);
            self.total_inflight.fetch_add(1, Ordering::AcqRel);
            self.replicas[chosen]
                .routed_total
                .fetch_add(1, Ordering::Relaxed);
            (chosen, group_cleanup)
        };

        let replica = &self.replicas[chosen];
        let inflight_guard = InFlight::pooled(
            Arc::clone(&replica.inflight),
            Arc::clone(&self.total_inflight),
            group_cleanup,
        );
        let job = Job {
            request,
            events,
            cancel,
            _inflight: inflight_guard,
            tokenize_only,
            reply_format,
        };
        if replica.jobs.send(job).is_err() {
            return Err(ApiError::unavailable(
                "engine worker is not running; restart sm80-serve",
            ));
        }
        Ok(replica.jobs.wake.clone())
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;
    use std::sync::Arc;
    use std::time::Duration;

    use bytes::Bytes;
    use http_body_util::{BodyExt, Full};
    use hyper::{Method, Request, Response, StatusCode};
    use hyper_util::client::legacy::Client;
    use hyper_util::client::legacy::connect::HttpConnector;
    use hyper_util::rt::TokioExecutor;
    use serde_json::{Value, json};

    use super::*;
    use crate::serve::engine::{BatchedEngine, BatchedScheduler, FakeBatchBackend, ThinkingBudget};
    use crate::serve::http::{ServeConfig, Server, WorkerHandle, spawn_worker_batched};
    use crate::serve::inkling2;
    use crate::serve::thinking;
    use crate::serve::tokenizer::{
        MOCK_EOS, MOCK_INKLING2_CONTENT_INVOKE_TOOL_JSON, MOCK_INKLING2_CONTENT_TEXT,
        MOCK_INKLING2_CONTENT_THINKING, MOCK_INKLING2_END_MESSAGE, MOCK_INKLING2_END_SAMPLING,
        MOCK_INKLING2_MESSAGE_MODEL, MockTokenizer, Tokenizer,
    };

    type HttpClient = Client<HttpConnector, Full<Bytes>>;

    fn http_client() -> HttpClient {
        Client::builder(TokioExecutor::new()).build(HttpConnector::new())
    }

    async fn send_request(
        addr: std::net::SocketAddr,
        method: Method,
        path: &str,
        body: Bytes,
    ) -> Response<hyper::body::Incoming> {
        let req = Request::builder()
            .method(method)
            .uri(format!("http://{addr}{path}"))
            .header(hyper::header::CONTENT_TYPE, "application/json")
            .body(Full::new(body))
            .unwrap();
        http_client().request(req).await.unwrap()
    }

    async fn read_body_text(resp: Response<hyper::body::Incoming>) -> String {
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        String::from_utf8(bytes.to_vec()).unwrap()
    }

    fn parse_sse_events(body: &str) -> (Vec<Value>, bool) {
        let mut chunks = Vec::new();
        let mut saw_done = false;
        for line in body.lines() {
            let Some(payload) = line.strip_prefix("data: ") else {
                continue;
            };
            if payload == "[DONE]" {
                saw_done = true;
            } else {
                chunks.push(serde_json::from_str::<Value>(payload).unwrap());
            }
        }
        (chunks, saw_done)
    }

    fn spawn_mock_replica(
        max_batch: usize,
        prefix_cache: usize,
        group_prefix_cache: bool,
        decode_delay: Duration,
    ) -> WorkerHandle {
        let slot_limit = max_batch + prefix_cache;
        spawn_worker_batched(move || {
            let backend = FakeBatchBackend {
                slot_limit,
                decode_delay,
                ..FakeBatchBackend::default()
            };
            let scheduler = BatchedScheduler::new(
                backend,
                max_batch,
                4,
                crate::executor::DEFAULT_MAX_CONTEXT,
                vec![i64::from(MOCK_EOS)],
            )
            .with_prefix_cache(prefix_cache)
            .with_group_prefix_cache(group_prefix_cache);
            Ok((
                Box::new(scheduler) as Box<dyn BatchedEngine>,
                Box::new(MockTokenizer::default()) as Box<dyn Tokenizer + Send>,
                Box::new(MockTokenizer::default()) as Box<dyn Tokenizer + Send>,
            ))
        })
        .unwrap()
    }

    #[tokio::test]
    async fn dp1_health_schema_is_legacy_compatible() {
        let worker = spawn_mock_replica(4, 0, false, Duration::ZERO);
        let config = ServeConfig {
            model: "qwen3.8-flash-next".to_owned(),
            max_batch: 4,
            ..ServeConfig::default()
        };
        let server = Server::start("127.0.0.1:0".parse().unwrap(), config, &worker).unwrap();
        let resp = send_request(server.address, Method::GET, "/health", Bytes::new()).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let body: Value = serde_json::from_str(&read_body_text(resp).await).unwrap();
        assert_eq!(body["status"], "ok");
        assert_eq!(body["busy"], false);
        assert_eq!(body["inflight"], 0);
        assert!(
            body.get("dp").is_none(),
            "dp=1 must preserve legacy /health schema without 'dp' field: {body}"
        );
    }

    #[tokio::test]
    async fn dp2_concurrent_c1_c16_c32_streaming_and_health() {
        let workers = vec![
            spawn_mock_replica(16, 0, false, Duration::from_millis(2)),
            spawn_mock_replica(16, 0, false, Duration::from_millis(2)),
        ];
        let config = ServeConfig {
            model: "inkling-2-mini".to_owned(),
            max_batch: 16,
            max_queued: 64,
            ..ServeConfig::default()
        };
        let router = Arc::new(DpRouter::new(&workers, 16, config.max_queued).unwrap());
        let server =
            Server::start_dp("127.0.0.1:0".parse().unwrap(), config, Arc::clone(&router)).unwrap();
        let addr = server.address;

        // /health reports dp=2 metadata.
        let health_resp = send_request(addr, Method::GET, "/health", Bytes::new()).await;
        assert_eq!(health_resp.status(), StatusCode::OK);
        let health: Value = serde_json::from_str(&read_body_text(health_resp).await).unwrap();
        assert_eq!(health["status"], "ok");
        assert_eq!(health["dp"], 2);
        assert_eq!(health["replicas_healthy"], 2);
        assert_eq!(health["total_slots"], 32);
        assert_eq!(health["inflight"], 0);

        for concurrency in [1_usize, 16, 32] {
            let mut handles = Vec::with_capacity(concurrency);
            for i in 0..concurrency {
                let body = Bytes::from(
                    json!({
                        "model": "inkling-2-mini",
                        "messages": [{"role": "user", "content": format!("unique prompt c{concurrency}-req{i}-payload")}],
                        "temperature": 0,
                        "max_tokens": 6,
                        "stream": true,
                        "stream_options": {"include_usage": true},
                    })
                    .to_string(),
                );
                handles.push(tokio::spawn(async move {
                    let resp = send_request(addr, Method::POST, "/v1/chat/completions", body).await;
                    assert_eq!(resp.status(), StatusCode::OK);
                    let text = read_body_text(resp).await;
                    let (chunks, done) = parse_sse_events(&text);
                    assert!(done, "SSE stream must terminate with [DONE]");
                    assert!(
                        chunks.iter().any(|c| c["choices"]
                            .get(0)
                            .and_then(|ch| ch["finish_reason"].as_str())
                            .is_some()),
                        "missing finish_reason in SSE stream"
                    );
                    assert!(
                        chunks.iter().any(|c| c["usage"]["completion_tokens"]
                            .as_u64()
                            .is_some_and(|n| n >= 1)),
                        "missing usage chunk with completion tokens"
                    );
                }));
            }
            for h in handles {
                h.await.unwrap();
            }
        }

        // Wait briefly for detached drop guards to settle and check conservation.
        for _ in 0..50 {
            if router.total_inflight() == 0 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert_eq!(router.total_inflight(), 0);
        assert_eq!(router.replica_inflight(0), 0);
        assert_eq!(router.replica_inflight(1), 0);

        let routed = router.replica_routed_counts();
        assert_eq!(routed.iter().sum::<u64>(), 1 + 16 + 32);
        assert!(
            routed[0] >= 16 && routed[1] >= 16,
            "c16/c32 load should balance across both replicas, got {routed:?}"
        );
    }

    #[tokio::test]
    async fn dp2_prefix_affinity_and_spillover_when_preferred_replica_full() {
        let workers = vec![
            spawn_mock_replica(2, 2, false, Duration::from_millis(25)),
            spawn_mock_replica(2, 2, false, Duration::from_millis(25)),
        ];
        let config = ServeConfig {
            model: "inkling-2-mini".to_owned(),
            max_batch: 2,
            max_queued: 8,
            ..ServeConfig::default()
        };
        let router = Arc::new(
            DpRouter::new(&workers, 2, config.max_queued)
                .unwrap()
                .with_prefix_cache(2),
        );
        let server =
            Server::start_dp("127.0.0.1:0".parse().unwrap(), config, Arc::clone(&router)).unwrap();
        let addr = server.address;

        let shared_system = "You are a precise systems assistant. ".repeat(12);
        let make_req = |suffix: &str, max_tokens: usize| {
            Bytes::from(
                json!({
                    "model": "inkling-2-mini",
                    "messages": [
                        {"role": "system", "content": shared_system},
                        {"role": "user", "content": suffix}
                    ],
                    "temperature": 0,
                    "max_tokens": max_tokens,
                    "stream": true,
                })
                .to_string(),
            )
        };

        // 1. Prime prefix affinity with a quick request -> lands on replica 0.
        let r0 = send_request(
            addr,
            Method::POST,
            "/v1/chat/completions",
            make_req("prime", 2),
        )
        .await;
        assert_eq!(r0.status(), StatusCode::OK);
        let _ = read_body_text(r0).await;
        assert_eq!(router.replica_routed_counts(), vec![1, 0]);

        // 2. Follow-up with identical shared prefix under capacity -> sticks to replica 0!
        let r1 = send_request(
            addr,
            Method::POST,
            "/v1/chat/completions",
            make_req("follow-up", 2),
        )
        .await;
        assert_eq!(r1.status(), StatusCode::OK);
        let _ = read_body_text(r1).await;
        assert_eq!(
            router.replica_routed_counts(),
            vec![2, 0],
            "under-capacity prefix match must stick to replica 0"
        );

        // 3. Launch 3 concurrent long requests with the SAME shared prefix on 2-slot replicas:
        // first 2 fill replica 0's capacity (2/2), 3rd MUST spill over to replica 1!
        let mut tasks = Vec::new();
        for i in 0..3 {
            let body = make_req(&format!("burst-{i}"), 10);
            tasks.push(tokio::spawn(async move {
                let resp = send_request(addr, Method::POST, "/v1/chat/completions", body).await;
                assert_eq!(resp.status(), StatusCode::OK);
                let _ = read_body_text(resp).await;
            }));
            // Small stagger so replica 0 definitely records inflight=1,2 before request 3 dispatches.
            tokio::time::sleep(Duration::from_millis(15)).await;
        }
        for t in tasks {
            t.await.unwrap();
        }
        let counts = router.replica_routed_counts();
        assert_eq!(counts.iter().sum::<u64>(), 5);
        assert!(
            counts[1] >= 1,
            "3rd concurrent request with full preferred replica 0 must spill over to replica 1, got {counts:?}"
        );
    }

    #[tokio::test]
    async fn dp2_start_group_pins_to_one_replica_and_hits_prefix_cache() {
        let workers = vec![
            spawn_mock_replica(4, 2, true, Duration::from_millis(2)),
            spawn_mock_replica(4, 2, true, Duration::from_millis(2)),
        ];
        let config = ServeConfig {
            model: "inkling-2-mini".to_owned(),
            max_batch: 4,
            max_queued: 16,
            ..ServeConfig::default()
        };
        let router = Arc::new(
            DpRouter::new(&workers, 4, config.max_queued)
                .unwrap()
                .with_prefix_cache(2),
        );
        let server =
            Server::start_dp("127.0.0.1:0".parse().unwrap(), config, Arc::clone(&router)).unwrap();
        let addr = server.address;

        let shared_sys = "Shared system context for start_group prefix caching. ".repeat(8);
        let run_group = |group_id: &str| {
            let sys = shared_sys.clone();
            let gid = group_id.to_owned();
            async move {
                let mut tasks = Vec::new();
                for idx in 0..2 {
                    let body = Bytes::from(
                        json!({
                            "model": "inkling-2-mini",
                            "messages": [
                                {"role": "system", "content": sys},
                                {"role": "user", "content": format!("branch {idx} question")}
                            ],
                            "temperature": 0,
                            "max_tokens": 4,
                            "stream": false,
                            "shared_prefixes": [200],
                            "start_group": {"id": gid, "count": 2, "index": idx}
                        })
                        .to_string(),
                    );
                    tasks.push(tokio::spawn(async move {
                        let resp =
                            send_request(addr, Method::POST, "/v1/chat/completions", body).await;
                        assert_eq!(resp.status(), StatusCode::OK);
                        serde_json::from_str::<Value>(&read_body_text(resp).await).unwrap()
                    }));
                }
                let mut results = Vec::new();
                for t in tasks {
                    results.push(t.await.unwrap());
                }
                results
            }
        };

        // Group 1 pins both members to one replica (replica 0) and populates its prefix cache.
        let g1 = run_group("grp-alpha").await;
        assert_eq!(g1.len(), 2);
        assert_eq!(
            router.replica_routed_counts(),
            vec![2, 0],
            "both members of grp-alpha must pin to the same replica"
        );

        // Group 2 shares the exact system prefix -> routes to the same replica and hits prefix cache!
        let g2 = run_group("grp-beta").await;
        assert_eq!(g2.len(), 2);
        assert_eq!(
            router.replica_routed_counts(),
            vec![4, 0],
            "grp-beta with identical shared prefix must pin to warm replica 0"
        );
        let cached_hits: Vec<u64> = g2
            .iter()
            .map(|body| {
                body["usage"]["prompt_tokens_details"]["cached_tokens"]
                    .as_u64()
                    .unwrap_or(0)
            })
            .collect();
        assert!(
            cached_hits.iter().all(|&c| c > 0),
            "second group on pinned replica must hit prefix cache, got {g2:?}"
        );
    }

    #[tokio::test]
    async fn dp2_mid_stream_cancellation_frees_replica_slot_and_counters() {
        let workers = vec![
            spawn_mock_replica(2, 0, false, Duration::from_millis(30)),
            spawn_mock_replica(2, 0, false, Duration::from_millis(30)),
        ];
        let config = ServeConfig {
            model: "inkling-2-mini".to_owned(),
            max_batch: 2,
            max_queued: 4,
            ..ServeConfig::default()
        };
        let router = Arc::new(DpRouter::new(&workers, 2, config.max_queued).unwrap());
        let server =
            Server::start_dp("127.0.0.1:0".parse().unwrap(), config, Arc::clone(&router)).unwrap();
        let addr = server.address;

        let body = Bytes::from(
            json!({
                "model": "inkling-2-mini",
                "messages": [{"role": "user", "content": "stream then cancel"}],
                "temperature": 0,
                "max_tokens": 64,
                "stream": true,
            })
            .to_string(),
        );
        let resp = send_request(addr, Method::POST, "/v1/chat/completions", body).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let mut incoming = resp.into_body();
        // Read just the first SSE frame so the stream is actively generating, then drop the client body.
        let first_frame = incoming.frame().await.expect("first SSE frame").unwrap();
        assert!(first_frame.data_ref().is_some());
        drop(incoming);

        // Replica & total inflight must return to 0 promptly without waiting for 64 tokens.
        for _ in 0..80 {
            if router.total_inflight() == 0
                && router.replica_inflight(0) == 0
                && router.replica_inflight(1) == 0
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert_eq!(router.total_inflight(), 0);
        assert_eq!(router.replica_inflight(0), 0);
        assert_eq!(router.replica_inflight(1), 0);

        // Subsequent request succeeds cleanly.
        let follow = send_request(
            addr,
            Method::POST,
            "/v1/chat/completions",
            Bytes::from(
                json!({
                    "model": "inkling-2-mini",
                    "messages": [{"role": "user", "content": "after cancel"}],
                    "temperature": 0,
                    "max_tokens": 4,
                    "stream": false,
                })
                .to_string(),
            ),
        )
        .await;
        assert_eq!(follow.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn dp2_inkling2_sse_thinking_content_tool_calls_budget_and_usage() {
        let close = thinking::close_id(&mut MockTokenizer::inkling2()).unwrap();
        let open = thinking::open_id_for(ReplyFormat::Inkling2, &mut MockTokenizer::inkling2())
            .unwrap()
            .unwrap();
        let stop_ids = inkling2::stop_token_ids(&mut MockTokenizer::inkling2()).unwrap();

        // Build a scripted Inkling-2 reply that emits:
        // <|content_thinking|>0123456789<|end_message|>  (budget=5 forces <|end_message|> after "01234")
        // <|message_model|><|content_text|>Checking weather.<|end_message|>
        // <|message_model|><|content_invoke_tool_json|>{"name":"get_weather","arguments":{"city":"Tokyo"}}<|end_message|>
        // <|end_sampling|>
        let mut reply: Vec<Vec<i32>> = vec![vec![MOCK_INKLING2_CONTENT_THINKING]];
        reply.extend("0123456789".bytes().map(|b| vec![i32::from(b)]));
        reply.push(vec![MOCK_INKLING2_END_MESSAGE]);
        reply.push(vec![MOCK_INKLING2_MESSAGE_MODEL]);
        reply.push(vec![MOCK_INKLING2_CONTENT_TEXT]);
        reply.extend("Checking.".bytes().map(|b| vec![i32::from(b)]));
        reply.push(vec![MOCK_INKLING2_END_MESSAGE]);
        reply.push(vec![MOCK_INKLING2_MESSAGE_MODEL]);
        reply.push(vec![MOCK_INKLING2_CONTENT_INVOKE_TOOL_JSON]);
        reply.extend(
            r#"{"name":"get_weather","arguments":{"city":"Tokyo"}}"#
                .bytes()
                .map(|b| vec![i32::from(b)]),
        );
        reply.push(vec![MOCK_INKLING2_END_MESSAGE]);
        reply.push(vec![MOCK_INKLING2_END_SAMPLING]);
        let slices: Vec<&[i32]> = reply.iter().map(Vec::as_slice).collect();
        let scripted_prompt = FakeBatchBackend::scripted_prompt(&slices);

        let spawn_inkling_replica = |scripted: Vec<i64>, stop: Vec<i64>| {
            spawn_worker_batched(move || {
                let backend = FakeBatchBackend {
                    slot_limit: 4,
                    ..FakeBatchBackend::default()
                };
                let scheduler = BatchedScheduler::new(
                    backend,
                    4,
                    4,
                    crate::executor::DEFAULT_MAX_CONTEXT,
                    stop,
                )
                .with_thinking_budget(Some(ThinkingBudget::with_open(5, open, close)));
                let tokenizer = MockTokenizer {
                    encoded: Some(scripted),
                    ..MockTokenizer::inkling2()
                };
                Ok((
                    Box::new(scheduler) as Box<dyn BatchedEngine>,
                    Box::new(tokenizer) as Box<dyn Tokenizer + Send>,
                    Box::new(MockTokenizer::inkling2()) as Box<dyn Tokenizer + Send>,
                ))
            })
            .unwrap()
        };

        let workers = vec![
            spawn_inkling_replica(scripted_prompt.clone(), stop_ids.clone()),
            spawn_inkling_replica(scripted_prompt, stop_ids),
        ];
        let config = ServeConfig {
            model: "inkling-2-mini".to_owned(),
            max_batch: 4,
            max_queued: 16,
            reply_format: ReplyFormat::Inkling2,
            ..ServeConfig::default()
        };
        let router = Arc::new(DpRouter::new(&workers, 4, config.max_queued).unwrap());
        let server =
            Server::start_dp("127.0.0.1:0".parse().unwrap(), config, Arc::clone(&router)).unwrap();
        let addr = server.address;

        // Send 2 distinct requests concurrently so both DP=2 replicas serve full Inkling-2 SSE.
        let mut tasks = Vec::new();
        for i in 0..2 {
            let body = Bytes::from(
                json!({
                    "model": "inkling-2-mini",
                    "messages": [{"role": "user", "content": format!("weather query #{i}")}],
                    "tools": [{
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}
                        }
                    }],
                    "reasoning_effort": "high",
                    "temperature": 0,
                    "max_tokens": 128,
                    "stream": true,
                    "stream_options": {"include_usage": true},
                })
                .to_string(),
            );
            tasks.push(tokio::spawn(async move {
                let resp = send_request(addr, Method::POST, "/v1/chat/completions", body).await;
                assert_eq!(resp.status(), StatusCode::OK);
                read_body_text(resp).await
            }));
        }

        let mut seen_tool_names = HashSet::new();
        for t in tasks {
            let sse = t.await.unwrap();
            let (chunks, done) = parse_sse_events(&sse);
            assert!(done, "Inkling-2 SSE stream must end with [DONE]");

            let mut reasoning = String::new();
            let mut content = String::new();
            let mut tool_calls = Vec::new();
            let mut finish_reason = None;
            let mut reasoning_tokens = None;

            for chunk in &chunks {
                if let Some(choice) = chunk["choices"].get(0) {
                    if let Some(r) = choice["delta"]["reasoning_content"].as_str() {
                        reasoning.push_str(r);
                    }
                    if let Some(c) = choice["delta"]["content"].as_str() {
                        content.push_str(c);
                    }
                    if let Some(tcs) = choice["delta"]["tool_calls"].as_array() {
                        tool_calls.extend(tcs.iter().cloned());
                    }
                    if let Some(fr) = choice["finish_reason"].as_str() {
                        finish_reason = Some(fr.to_owned());
                    }
                }
                if let Some(rt) =
                    chunk["usage"]["completion_tokens_details"]["reasoning_tokens"].as_u64()
                {
                    reasoning_tokens = Some(rt);
                }
            }

            // Budget=5 truncated thinking "0123456789" at exact token 5 -> "01234".
            assert_eq!(reasoning, "01234");
            assert_eq!(reasoning_tokens, Some(5));
            assert!(
                content.contains("Checking."),
                "expected content text delta, got {content:?}"
            );
            assert_eq!(
                tool_calls.len(),
                1,
                "expected 1 Inkling-2 JSON tool call: {tool_calls:?}"
            );
            assert_eq!(tool_calls[0]["function"]["name"], "get_weather");
            let args: Value =
                serde_json::from_str(tool_calls[0]["function"]["arguments"].as_str().unwrap())
                    .unwrap();
            assert_eq!(args["city"], "Tokyo");
            seen_tool_names.insert(
                tool_calls[0]["function"]["name"]
                    .as_str()
                    .unwrap()
                    .to_owned(),
            );
            assert_eq!(finish_reason.as_deref(), Some("tool_calls"));
        }
        assert!(seen_tool_names.contains("get_weather"));
    }

    #[test]
    fn dp_router_new_single_worker_tracks_total_inflight_and_health() {
        let (worker, mut rx) = WorkerHandle::test_channel();
        let router = DpRouter::new(&[worker], 4, 8).unwrap();
        assert_eq!(router.dp(), 1);
        assert_eq!(router.total_inflight(), 0);

        let body = json!({
            "model": "test",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 4,
            "temperature": 0,
        })
        .to_string();
        let req = crate::serve::openai::parse_chat_request_with_format(
            body.as_bytes(),
            "test",
            64,
            4096,
            crate::serve::openai::SamplingPolicy::flags(crate::executor::sample::Sampling::GREEDY),
            false,
            ReplyFormat::Qwen,
        )
        .unwrap();
        let (ev_tx, _ev_rx) = mpsc::unbounded_channel();
        let cancel = Arc::new(AtomicBool::new(false));
        router
            .dispatch(req, ev_tx, cancel, false, ReplyFormat::Qwen)
            .unwrap();
        assert_eq!(router.total_inflight(), 1);
        let (healthy, h) = router.health_status();
        assert!(healthy);
        assert_eq!(h["inflight"], 1);
        assert_eq!(h["busy"], true);
        assert!(h.get("dp").is_none());

        drop(rx.try_recv().unwrap());
        assert_eq!(router.total_inflight(), 0);
        assert_eq!(router.health_status().1["busy"], false);
    }

    #[test]
    fn dp_router_start_group_pin_survives_stale_lease_drop_and_malformed_members() {
        let (w0, mut rx0) = WorkerHandle::test_channel();
        let (w1, mut rx1) = WorkerHandle::test_channel();
        let router = DpRouter::new(&[w0, w1], 4, 8).unwrap();

        let make_group_req = |id: &str, count: usize, index: usize| {
            let body = json!({
                "model": "test",
                "messages": [{"role": "user", "content": "shared group prompt"}],
                "max_tokens": 4,
                "temperature": 0,
                "start_group": {"id": id, "count": count, "index": index},
            })
            .to_string();
            crate::serve::openai::parse_chat_request_with_format(
                body.as_bytes(),
                "test",
                64,
                4096,
                crate::serve::openai::SamplingPolicy::flags(
                    crate::executor::sample::Sampling::GREEDY,
                ),
                false,
                ReplyFormat::Qwen,
            )
            .unwrap()
        };
        let recv_which = |rx0: &mut mpsc::UnboundedReceiver<Job>,
                          rx1: &mut mpsc::UnboundedReceiver<Job>| {
            if let Ok(job) = rx0.try_recv() {
                (0usize, job)
            } else if let Ok(job) = rx1.try_recv() {
                (1usize, job)
            } else {
                panic!("expected job on replica 0 or 1");
            }
        };

        // 1. Complete a 2-member group "grp-retry" while holding member 0's Job (and its old
        // GroupLeaseCleanup) alive! Then start a NEW retried group with the same id "grp-retry",
        // drop the old member 0 Job, and verify the new pin is NOT deleted.
        let (tx0, _rx_ev0) = mpsc::unbounded_channel();
        router
            .dispatch(
                make_group_req("grp-retry", 2, 0),
                tx0,
                Arc::new(AtomicBool::new(false)),
                false,
                ReplyFormat::Qwen,
            )
            .unwrap();
        let (r0, old_job0) = recv_which(&mut rx0, &mut rx1);

        let (tx1, _rx_ev1) = mpsc::unbounded_channel();
        router
            .dispatch(
                make_group_req("grp-retry", 2, 1),
                tx1,
                Arc::new(AtomicBool::new(false)),
                false,
                ReplyFormat::Qwen,
            )
            .unwrap();
        let (r1, old_job1) = recv_which(&mut rx0, &mut rx1);
        assert_eq!(r0, r1);

        // Start retried group "grp-retry" (member 0).
        let (tx_new0, _) = mpsc::unbounded_channel();
        router
            .dispatch(
                make_group_req("grp-retry", 2, 0),
                tx_new0,
                Arc::new(AtomicBool::new(false)),
                false,
                ReplyFormat::Qwen,
            )
            .unwrap();
        let (new_r0, new_job0) = recv_which(&mut rx0, &mut rx1);

        // Drop stale jobs from the first group — must NOT delete the new pin!
        drop(old_job0);
        drop(old_job1);
        {
            let st = router.state.lock().unwrap();
            assert!(
                st.group_pins.contains_key("grp-retry"),
                "stale GroupLeaseCleanup must not delete a retried GroupPin"
            );
        }

        // 2. Duplicate index=0 and mismatched count=3 must route to new_r0 WITHOUT evicting the pin.
        let (tx_dup, _) = mpsc::unbounded_channel();
        router
            .dispatch(
                make_group_req("grp-retry", 2, 0),
                tx_dup,
                Arc::new(AtomicBool::new(false)),
                false,
                ReplyFormat::Qwen,
            )
            .unwrap();
        let (dup_r, dup_job) = recv_which(&mut rx0, &mut rx1);
        assert_eq!(dup_r, new_r0);

        let (tx_bad_cnt, _) = mpsc::unbounded_channel();
        router
            .dispatch(
                make_group_req("grp-retry", 3, 1),
                tx_bad_cnt,
                Arc::new(AtomicBool::new(false)),
                false,
                ReplyFormat::Qwen,
            )
            .unwrap();
        let (bad_cnt_r, bad_cnt_job) = recv_which(&mut rx0, &mut rx1);
        assert_eq!(bad_cnt_r, new_r0);
        drop(dup_job);
        drop(bad_cnt_job);
        {
            let st = router.state.lock().unwrap();
            let pin = st
                .group_pins
                .get("grp-retry")
                .expect("pin must stay alive after malformed members");
            assert_eq!(pin.arrived, 1);
            assert_eq!(pin.active_leases, 1);
        }

        // Legitimate member 1 arrives -> routes to new_r0 and completes the pin!
        let (tx_new1, _) = mpsc::unbounded_channel();
        router
            .dispatch(
                make_group_req("grp-retry", 2, 1),
                tx_new1,
                Arc::new(AtomicBool::new(false)),
                false,
                ReplyFormat::Qwen,
            )
            .unwrap();
        let (new_r1, new_job1) = recv_which(&mut rx0, &mut rx1);
        assert_eq!(new_r1, new_r0);
        {
            let st = router.state.lock().unwrap();
            assert!(!st.group_pins.contains_key("grp-retry"));
        }
        drop(new_job0);
        drop(new_job1);
        assert_eq!(router.total_inflight(), 0);
    }

    #[test]
    fn dp2_unrelated_prompts_balance_evenly_with_prefix_cache_disabled() {
        let (w0, mut rx0) = WorkerHandle::test_channel();
        let (w1, mut rx1) = WorkerHandle::test_channel();
        let router = DpRouter::new(&[w0, w1], 16, 16)
            .unwrap()
            .with_prefix_cache(0);
        assert!(!router.prefix_affinity());

        let parse_req = |messages: Value| {
            let body = json!({
                "model": "test",
                "messages": messages,
                "max_tokens": 16,
                "temperature": 0,
            })
            .to_string();
            crate::serve::openai::parse_chat_request_with_format(
                body.as_bytes(),
                "test",
                256,
                4096,
                crate::serve::openai::SamplingPolicy::flags(
                    crate::executor::sample::Sampling::GREEDY,
                ),
                false,
                ReplyFormat::Qwen,
            )
            .unwrap()
        };

        // 8 unrelated prompts to 2 initially idle 16-slot replicas with prefix_cache == 0 -> 4-4.
        let mut held = Vec::new();
        for i in 0..8 {
            let req = parse_req(json!([
                {"role": "user", "content": format!("distinct unrelated question #{i} about topic {i}")}
            ]));
            // Normalized default template kwargs are present on every parsed request.
            assert!(req.chat_template_kwargs.is_some());
            let (ev_tx, _ev_rx) = mpsc::unbounded_channel();
            router
                .dispatch(
                    req,
                    ev_tx,
                    Arc::new(AtomicBool::new(false)),
                    false,
                    ReplyFormat::Qwen,
                )
                .unwrap();
            if let Ok(job) = rx0.try_recv() {
                held.push(job);
            } else if let Ok(job) = rx1.try_recv() {
                held.push(job);
            } else {
                panic!("expected dispatched job");
            }
        }
        assert_eq!(router.replica_inflight(0), 4);
        assert_eq!(router.replica_inflight(1), 4);
        assert_eq!(router.replica_routed_counts(), vec![4, 4]);
        drop(held);
        assert_eq!(router.total_inflight(), 0);

        // Even prompts sharing a system prompt must balance 4-4 when prefix_cache == 0.
        let shared_sys =
            "Shared system context that is not cached when prefix_cache == 0. ".repeat(8);
        let mut held = Vec::new();
        for i in 0..8 {
            let req = parse_req(json!([
                {"role": "system", "content": shared_sys},
                {"role": "user", "content": format!("follow-up #{i}")}
            ]));
            let (ev_tx, _ev_rx) = mpsc::unbounded_channel();
            router
                .dispatch(
                    req,
                    ev_tx,
                    Arc::new(AtomicBool::new(false)),
                    false,
                    ReplyFormat::Qwen,
                )
                .unwrap();
            if let Ok(job) = rx0.try_recv() {
                held.push(job);
            } else if let Ok(job) = rx1.try_recv() {
                held.push(job);
            } else {
                panic!("expected dispatched job");
            }
        }
        assert_eq!(router.replica_inflight(0), 4);
        assert_eq!(router.replica_inflight(1), 4);
        assert_eq!(router.replica_routed_counts(), vec![8, 8]);
        drop(held);
        assert_eq!(router.total_inflight(), 0);
    }

    #[test]
    fn dp2_prefix_cache_enabled_balances_unrelated_prompts_and_keeps_shared_prefix_affinity() {
        let (w0, mut rx0) = WorkerHandle::test_channel();
        let (w1, mut rx1) = WorkerHandle::test_channel();
        let router = DpRouter::new(&[w0, w1], 16, 16)
            .unwrap()
            .with_prefix_cache(4);
        assert!(router.prefix_affinity());

        let parse_req = |messages: Value, thinking: bool| {
            let body = json!({
                "model": "test",
                "messages": messages,
                "max_tokens": 16,
                "temperature": 0,
            })
            .to_string();
            crate::serve::openai::parse_chat_request_with_format(
                body.as_bytes(),
                "test",
                256,
                4096,
                crate::serve::openai::SamplingPolicy::flags(
                    crate::executor::sample::Sampling::GREEDY,
                ),
                thinking,
                ReplyFormat::Qwen,
            )
            .unwrap()
        };

        // Normalized default chat_template_kwargs alone must never collide across unrelated prompts.
        let h_a = canonical_prefix_hashes(&parse_req(
            json!([{"role": "user", "content": "Explain B-trees"}]),
            false,
        ));
        let h_b = canonical_prefix_hashes(&parse_req(
            json!([{"role": "user", "content": "Summarize TCP congestion control"}]),
            false,
        ));
        assert!(
            h_a.iter().all(|h| !h_b.contains(h)),
            "unrelated prompts must share no prefix hashes: {h_a:?} vs {h_b:?}"
        );

        // 8 unrelated prompts with prefix caching enabled still balance 4-4!
        let mut held = Vec::new();
        for i in 0..8 {
            let req = parse_req(
                json!([{"role": "user", "content": format!("independent prompt #{i}")}]),
                false,
            );
            let (ev_tx, _ev_rx) = mpsc::unbounded_channel();
            router
                .dispatch(
                    req,
                    ev_tx,
                    Arc::new(AtomicBool::new(false)),
                    false,
                    ReplyFormat::Qwen,
                )
                .unwrap();
            if let Ok(job) = rx0.try_recv() {
                held.push(job);
            } else if let Ok(job) = rx1.try_recv() {
                held.push(job);
            } else {
                panic!("expected dispatched job");
            }
        }
        assert_eq!(router.replica_inflight(0), 4);
        assert_eq!(router.replica_inflight(1), 4);
        assert_eq!(router.replica_routed_counts(), vec![4, 4]);
        drop(held);

        // Genuine shared-prefix prompts with prefix caching enabled still stick to the warm replica.
        let shared_sys = "Reusable system prompt for prefix affinity verification. ".repeat(10);
        let shared_a = parse_req(
            json!([
                {"role": "system", "content": shared_sys},
                {"role": "user", "content": "question A"}
            ]),
            false,
        );
        let shared_b = parse_req(
            json!([
                {"role": "system", "content": shared_sys},
                {"role": "user", "content": "question B"}
            ]),
            false,
        );
        // Same system prompt with different enable_thinking must NOT collide.
        let shared_thinking = parse_req(
            json!([
                {"role": "system", "content": shared_sys},
                {"role": "user", "content": "question C"}
            ]),
            true,
        );
        let hashes_a = canonical_prefix_hashes(&shared_a);
        let hashes_b = canonical_prefix_hashes(&shared_b);
        let hashes_t = canonical_prefix_hashes(&shared_thinking);
        assert_eq!(hashes_a[0], hashes_b[0]);
        assert_ne!(hashes_a[0], hashes_t[0]);

        let (tx_a, _) = mpsc::unbounded_channel();
        router
            .dispatch(
                shared_a,
                tx_a,
                Arc::new(AtomicBool::new(false)),
                false,
                ReplyFormat::Qwen,
            )
            .unwrap();
        let job_a = rx0.try_recv().expect("prime request lands on replica 0");
        let (tx_b, _) = mpsc::unbounded_channel();
        router
            .dispatch(
                shared_b,
                tx_b,
                Arc::new(AtomicBool::new(false)),
                false,
                ReplyFormat::Qwen,
            )
            .unwrap();
        let job_b = rx0
            .try_recv()
            .expect("follow-up with identical shared prefix sticks to warm replica 0");
        assert_eq!(router.replica_inflight(0), 2);
        assert_eq!(router.replica_inflight(1), 0);
        assert_eq!(router.replica_routed_counts(), vec![6, 4]);
        // A 3rd concurrent shared-prefix request sees load(0) = 2 > min_load(0) + 1
        // and spills to idle replica 1 even though replica 0 is below replica_capacity (8).
        let shared_c = parse_req(
            json!([
                {"role": "system", "content": shared_sys},
                {"role": "user", "content": "question D"}
            ]),
            false,
        );
        let (tx_c, _) = mpsc::unbounded_channel();
        router
            .dispatch(
                shared_c,
                tx_c,
                Arc::new(AtomicBool::new(false)),
                false,
                ReplyFormat::Qwen,
            )
            .unwrap();
        let job_c = rx1
            .try_recv()
            .expect("load-aware affinity spills 3rd concurrent request to idle replica 1");
        assert_eq!(router.replica_inflight(0), 2);
        assert_eq!(router.replica_inflight(1), 1);
        drop(job_c);
        let mut group = parse_req(
            json!([
                {"role": "system", "content": shared_sys}, {"role": "user", "content": "group"}
            ]),
            false,
        );
        group.start_group = Some(crate::serve::openai::StartGroup {
            id: "load-cap".into(),
            count: 2,
            index: 0,
        });
        for index in 0..2 {
            group.start_group.as_mut().unwrap().index = index;
            let (tx, _) = mpsc::unbounded_channel();
            router
                .dispatch(
                    group.clone(),
                    tx,
                    Arc::new(AtomicBool::new(false)),
                    false,
                    ReplyFormat::Qwen,
                )
                .unwrap();
        }
        let first_member = rx1.try_recv().expect("new group chooses the idle replica");
        let second_member = rx1.try_recv().expect("remaining member follows its group");
        drop((first_member, second_member));
        drop(job_a);
        drop(job_b);
        assert_eq!(router.total_inflight(), 0);
    }
}
