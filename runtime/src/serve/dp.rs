//! Zero-PCIe multi-replica (`--dp N`, `N in {1, 2}`) request router with
//! prefix-affinity + least-loaded slot scheduling and strict request
//! conservation matching `experiments/bend/LAWS.bend`.
//!
//! Each replica owns its engine, tokenizers, scheduler, and prefix cache.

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
    use super::*;
    use crate::serve::http::WorkerHandle;

    #[test]
    fn prefix_affinity_and_group_pins_yield_to_capacity_without_leaking_leases() {
        for affinity in [false, true] {
            let (w0, mut rx0) = WorkerHandle::test_channel();
            let (w1, mut rx1) = WorkerHandle::test_channel();
            let router = DpRouter::new(&[w0, w1], 2, 0)
                .unwrap()
                .with_prefix_affinity(affinity);
            let dispatch = |group: Option<usize>| {
                let mut body = json!({"messages": [
                    {"role": "system", "content": "common context ".repeat(100)},
                    {"role": "user", "content": "hi"},
                ]});
                if let Some(index) = group {
                    body["start_group"] = json!({"id":"g", "count":2, "index":index});
                }
                let req = crate::serve::openai::parse_chat_request(
                    body.to_string().as_bytes(),
                    "test",
                    64,
                    4096,
                    crate::serve::openai::SamplingPolicy::GreedyOnly,
                    false,
                )
                .unwrap();
                let (events, _receiver) = mpsc::unbounded_channel();
                router.dispatch(
                    req,
                    events,
                    Arc::new(AtomicBool::new(false)),
                    false,
                    ReplyFormat::Qwen,
                )
            };

            dispatch(None).unwrap();
            let first = rx0.try_recv().unwrap();
            dispatch(None).unwrap();
            let second = if affinity {
                rx0.try_recv()
            } else {
                rx1.try_recv()
            }
            .unwrap();
            dispatch(None).unwrap();
            let third = if affinity {
                rx1.try_recv()
            } else {
                rx0.try_recv()
            }
            .unwrap();
            dispatch(None).unwrap();
            let fourth = rx1.try_recv().unwrap();
            assert_eq!(dispatch(None).err().unwrap().status, 429);
            drop((first, second, third, fourth));
            assert_eq!(router.total_inflight(), 0);

            dispatch(Some(0)).unwrap();
            let (pinned, first) = if let Ok(job) = rx0.try_recv() {
                (&mut rx0, job)
            } else {
                let job = rx1.try_recv().unwrap();
                (&mut rx1, job)
            };
            dispatch(Some(1)).unwrap();
            let second = pinned.try_recv().expect("same-replica group");
            assert_eq!(router.health_status().1["inflight"], 2);
            drop((first, second));
            assert_eq!(router.total_inflight(), 0);
        }
    }
}
