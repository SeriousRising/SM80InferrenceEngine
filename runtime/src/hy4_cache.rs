//! Cache ownership for Avifenesh/Hy4-flash-NVFP4 at f9eac06cf022cfd3dc2e8ed423922466b2adcd87.
//! Each store belongs to one model, tokenizer and execution configuration. Positions
//! here are unpadded text slots.
//!
//! Open a slot, begin a prefill or verification, and obtain its [`TargetPlan`]. Run the
//! target into the plan's staging spans. After *all* work using that ticket has finished,
//! call [`CacheStore::finish`] or [`CacheStore::discard`]. The committed ring remains
//! readable throughout a six-query verify. DFly reads the last committed target hidden row
//! and selection from each of its five target layers. Its own block uses separate scratch.
//!
//! All device addresses are byte offsets into one caller-owned allocation on each rank.
//! [`CacheIo`] executes device copies. Allocation, kernel dispatch and stream fencing
//! belong to the executor.

use crate::executor::hy4::{LAYERS, ResidentSplit};
use crate::hy4_engram::{Ngram, TokenHistory};
use std::collections::VecDeque;
use std::fmt;
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

pub const DSA_LAYERS: [usize; 12] = [0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41];
pub const DFLY_LAYERS: [usize; 5] = [25, 29, 33, 37, 41];
pub const WINDOW: usize = 512;
pub const PAGE: usize = 64;
pub const GROUP: usize = 4;
pub const VERIFY_ROWS: usize = 6;
pub const SELECTED_GROUPS: usize = 2048 / GROUP;
pub const KV_BYTES: usize = (512 + 64) * 2;
pub const INDEX_BYTES: usize = 128 * 2;
pub const HIDDEN_BYTES: usize = 3072 * 2;
const SELECTION_BYTES: usize = SELECTED_GROUPS * 4;
const MODEL_CONTEXT: usize = 1_048_576;
const VOCAB: u32 = 120_832;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CacheError {
    Invalid(&'static str),
    Overflow,
    DeviceBudget {
        rank: usize,
        required: u64,
        available: u64,
    },
    NoSlot,
    StaleSlot,
    Busy,
    StaleTicket,
    Cancelled,
    Copy(String),
}

impl fmt::Display for CacheError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(reason) => f.write_str(reason),
            Self::Overflow => f.write_str("Hy4 cache size or identifier overflow"),
            Self::DeviceBudget {
                rank,
                required,
                available,
            } => write!(
                f,
                "Hy4 cache on rank {rank} requires {required} bytes, {available} available"
            ),
            Self::NoSlot => f.write_str("all Hy4 cache slots are occupied"),
            Self::StaleSlot => f.write_str("unknown Hy4 cache slot generation"),
            Self::Busy => f.write_str("Hy4 cache slot has work in flight"),
            Self::StaleTicket => f.write_str("unknown or completed Hy4 cache ticket"),
            Self::Cancelled => f.write_str("Hy4 cache slot was cancelled"),
            Self::Copy(reason) => write!(f, "Hy4 cache copy failed: {reason}"),
        }
    }
}

impl std::error::Error for CacheError {}
type Result<T> = std::result::Result<T, CacheError>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub rank: usize,
    pub offset: u64,
    pub bytes: u64,
}

/// Addresses of this layer in physical page zero and distances between successive
/// physical pages, in bytes. Device kernels index these using Committed::page_ids.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IndexedPages {
    pub kv: Span,
    pub kv_stride: u64,
    pub pooled: Span,
    pub pooled_stride: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CopyOp {
    pub src: Span,
    pub dst: Span,
}

/// On return, including an error after partial submission, all submitted copies must
/// have finished or been drained. A failed commit retires its slot. Prefix and fork
/// copies only write their destination, so their source remains valid on failure.
pub trait CacheIo {
    fn copy(&mut self, ops: &[CopyOp]) -> std::result::Result<(), String>;
}

/// Every region is `[owner, layer, row, bytes]`. Long-lived pages use a physical page ID
/// as owner. Banks use slot or retained-prefix indices. Ticket staging, DFly workspace
/// and device page IDs use a live slot index. The executor fills page IDs from
/// [`Committed::page_ids`]. IndexScores and the rank-0 IndexSelection use owner zero:
/// the rank's stream orders each layer's writes and reads before the next layer or
/// ticket uses this scratch. Rank 1 writes selections directly into StageSelection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum Buffer {
    PageKv,
    PageIndex,
    BankSwa,
    BankPending,
    BankSelection,
    BankHidden,
    StageKv,
    StageKeys,
    StagePooled,
    StageSelection,
    StageHidden,
    IndexScores,
    IndexSelection,
    DraftBlockKv,
    DraftGatherKv,
    EngramRows,
    EngramMask,
    PageIds,
}
use Buffer::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Region {
    pub offset: u64,
    pub bytes: u64,
    pub owners: usize,
    pub layers: usize,
    pub rows: usize,
    pub row_bytes: u64,
}

impl Region {
    fn span(
        self,
        rank: usize,
        owner: usize,
        layer: usize,
        row: usize,
        count: usize,
    ) -> Option<Span> {
        if owner >= self.owners
            || layer >= self.layers
            || count == 0
            || row.checked_add(count)? > self.rows
        {
            return None;
        }
        // Construction checked the product of all four dimensions and its ending offset.
        let index =
            (owner as u64 * self.layers as u64 + layer as u64) * self.rows as u64 + row as u64;
        Some(Span {
            rank,
            offset: self.offset + index * self.row_bytes,
            bytes: count as u64 * self.row_bytes,
        })
    }

    fn owner(self, rank: usize, owner: usize) -> Option<Span> {
        if owner >= self.owners || self.bytes == 0 {
            return None;
        }
        let bytes = self.bytes / self.owners as u64;
        Some(Span {
            rank,
            offset: self.offset + owner as u64 * bytes,
            bytes,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct RankLayout {
    regions: Vec<Region>,
    bytes: u64,
}

fn align(bytes: u64) -> Result<u64> {
    Ok(bytes.checked_add(255).ok_or(CacheError::Overflow)? & !255)
}

impl RankLayout {
    fn add(
        &mut self,
        buffer: Buffer,
        owners: usize,
        layers: usize,
        rows: usize,
        row_bytes: usize,
    ) -> Result<()> {
        assert_eq!(self.regions.len(), buffer as usize);
        let offset = align(self.bytes)?;
        let bytes = [owners, layers, rows, row_bytes]
            .into_iter()
            .try_fold(1u64, |n, d| {
                n.checked_mul(d as u64).ok_or(CacheError::Overflow)
            })?;
        self.bytes = offset.checked_add(bytes).ok_or(CacheError::Overflow)?;
        self.regions.push(Region {
            offset,
            bytes,
            owners,
            layers,
            rows,
            row_bytes: row_bytes as u64,
        });
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CacheLayout {
    split: ResidentSplit,
    context: usize,
    slots: usize,
    prefixes: usize,
    prefill_rows: usize,
    stage_rows: usize,
    pages: usize,
    ranks: [RankLayout; 2],
}

impl CacheLayout {
    /// `prefixes` reserves extra bounded ring/snapshot banks. Retained and live
    /// sequences share the same DSA page pool. `prefill_rows` bounds a single launch.
    pub fn new(context: usize, slots: usize, prefixes: usize, prefill_rows: usize) -> Result<Self> {
        Self::with_split(context, slots, prefixes, prefill_rows, ResidentSplit::DEFAULT)
    }

    pub fn with_split(
        context: usize,
        slots: usize,
        prefixes: usize,
        prefill_rows: usize,
        split: ResidentSplit,
    ) -> Result<Self> {
        if !matches!(
            (context, slots),
            (262_144, 5) | (1_048_576, 1) | (16_384, 16)
        ) {
            return Err(CacheError::Invalid(
                "unsupported Hy4 context and slot count",
            ));
        }
        Self::build(context, slots, prefixes, prefill_rows, split)
    }

    fn build(context: usize, slots: usize, prefixes: usize, prefill_rows: usize, split: ResidentSplit) -> Result<Self> {
        if prefill_rows == 0
            || prefill_rows > context
            || !context.is_multiple_of(PAGE)
            || context > MODEL_CONTEXT
            || slots == 0
        {
            return Err(CacheError::Invalid("invalid Hy4 cache geometry"));
        }
        let stage_rows = prefill_rows.max(VERIFY_ROWS);
        let banks = slots.checked_add(prefixes).ok_or(CacheError::Overflow)?;
        let pages = (context / PAGE)
            .checked_mul(slots)
            .ok_or(CacheError::Overflow)?;
        u32::try_from(pages).map_err(|_| CacheError::Overflow)?;
        let mut ranks = std::array::from_fn(|_| RankLayout {
            regions: Vec::new(),
            bytes: 0,
        });
        for (rank, r) in ranks.iter_mut().enumerate() {
            let span = split.span(rank);
            let dsa = DSA_LAYERS.iter().filter(|i| span.contains(i)).count();
            let draft_rank = usize::from(rank == 1);
            let draft = DFLY_LAYERS.len() * draft_rank;
            r.add(PageKv, pages, dsa, PAGE, KV_BYTES)?;
            r.add(PageIndex, pages, dsa, PAGE / GROUP, INDEX_BYTES)?;
            r.add(BankSwa, banks, span.len() - dsa, WINDOW, KV_BYTES)?;
            r.add(BankPending, banks, dsa, GROUP - 1, INDEX_BYTES)?;
            r.add(BankSelection, banks, draft, 1, SELECTION_BYTES)?;
            r.add(BankHidden, banks, draft_rank, 1, HIDDEN_BYTES)?;
            r.add(StageKv, slots, span.len(), stage_rows, KV_BYTES)?;
            r.add(StageKeys, slots, dsa, GROUP - 1 + stage_rows, INDEX_BYTES)?;
            r.add(
                StagePooled,
                slots,
                dsa,
                (GROUP - 1 + stage_rows) / GROUP,
                INDEX_BYTES,
            )?;
            r.add(StageSelection, slots, draft, stage_rows, SELECTION_BYTES)?;
            r.add(StageHidden, slots, draft_rank, stage_rows, HIDDEN_BYTES)?;
            r.add(IndexScores, 1, 1, stage_rows, (context / GROUP) * 4)?;
            r.add(
                IndexSelection,
                1,
                usize::from(dsa > draft),
                stage_rows,
                SELECTION_BYTES,
            )?;
            r.add(DraftBlockKv, slots, draft, VERIFY_ROWS, KV_BYTES)?;
            r.add(
                DraftGatherKv,
                slots,
                draft_rank,
                SELECTED_GROUPS * GROUP,
                KV_BYTES,
            )?;
            r.add(
                EngramRows,
                slots,
                1,
                stage_rows,
                crate::hy4_engram::WIDTH * 2,
            )?;
            r.add(EngramMask, slots, 1, stage_rows, 1)?;
            r.add(PageIds, slots, 1, context / PAGE, 4)?;
            r.bytes = align(r.bytes)?;
        }
        Ok(Self {
            split,
            context,
            slots,
            prefixes,
            prefill_rows,
            stage_rows,
            pages,
            ranks,
        })
    }

    pub fn context(&self) -> usize {
        self.context
    }
    pub fn split(&self) -> ResidentSplit {
        self.split
    }
    pub fn slots(&self) -> usize {
        self.slots
    }
    pub fn max_stage_rows(&self) -> usize {
        self.stage_rows
    }
    /// Physical device allocation per rank for this cache and its declared scratch.
    /// Pass the available bytes *after* weights, compute workspaces and other allocations.
    pub fn device_bytes(&self) -> [u64; 2] {
        [self.ranks[0].bytes, self.ranks[1].bytes]
    }
    pub fn region(&self, rank: usize, buffer: Buffer) -> Option<Region> {
        Some(*self.ranks.get(rank)?.regions.get(buffer as usize)?)
    }
    pub fn indexed_pages(&self, layer: usize) -> Option<IndexedPages> {
        let l = self.layer(layer)?;
        if !l.indexed {
            return None;
        }
        let kv = self.region(l.rank, PageKv)?;
        let pooled = self.region(l.rank, PageIndex)?;
        Some(IndexedPages {
            kv: kv.span(l.rank, 0, l.kind, 0, PAGE)?,
            kv_stride: kv.bytes / kv.owners as u64,
            pooled: pooled.span(l.rank, 0, l.kind, 0, PAGE / GROUP)?,
            pooled_stride: pooled.bytes / pooled.owners as u64,
        })
    }
    pub fn span(
        &self,
        rank: usize,
        buffer: Buffer,
        owner: usize,
        layer: usize,
        row: usize,
        count: usize,
    ) -> Option<Span> {
        self.region(rank, buffer)?
            .span(rank, owner, layer, row, count)
    }
    fn addr(
        &self,
        rank: usize,
        buffer: Buffer,
        owner: usize,
        layer: usize,
        row: usize,
        count: usize,
    ) -> Span {
        self.span(rank, buffer, owner, layer, row, count)
            .expect("validated cache geometry")
    }
    fn layer(&self, index: usize) -> Option<Layer> {
        if index >= LAYERS {
            return None;
        }
        let rank = usize::from(index >= self.split.layer());
        let first = self.split.span(rank).start;
        let local = index - first;
        let earlier_dsa = DSA_LAYERS.partition_point(|&i| i < index);
        let local_dsa = earlier_dsa - DSA_LAYERS.partition_point(|&i| i < first);
        let indexed = DSA_LAYERS.get(earlier_dsa) == Some(&index);
        let kind = if indexed {
            local_dsa
        } else {
            local - local_dsa
        };
        Some(Layer {
            rank,
            local,
            kind,
            indexed,
            draft: DFLY_LAYERS.iter().position(|&i| i == index),
        })
    }
}

#[derive(Clone, Copy)]
struct Layer {
    rank: usize,
    local: usize,
    kind: usize,
    indexed: bool,
    draft: Option<usize>,
}

/// A completed 64-row page can outlive its original slot. Only the final, private
/// page can be extended. A fork inside a page copies its live tail once.
struct PageLease {
    id: u32,
    free: Arc<Mutex<Vec<u32>>>,
}

impl Drop for PageLease {
    fn drop(&mut self) {
        self.free.lock().unwrap().push(self.id);
    }
}

type Leaf = [Option<Arc<PageLease>>; 32];
type Branch = [Option<Arc<Leaf>>; 32];

/// 32^3 entries cover the model's 16,384 logical pages. Forking takes one Arc.
/// Appending detaches at most three arrays of 32 pointers, even at one million tokens.
#[derive(Clone, Default)]
struct PageTable(Arc<[Option<Arc<Branch>>; 32]>);

impl PageTable {
    fn get(&self, p: usize) -> &PageLease {
        self.0[p >> 10].as_ref().unwrap()[(p >> 5) % 32]
            .as_ref()
            .unwrap()[p % 32]
            .as_deref()
            .unwrap()
    }

    fn put(&mut self, p: usize, page: Arc<PageLease>) {
        let branch = Arc::make_mut(&mut self.0)[p >> 10].get_or_insert_with(Default::default);
        let leaf = Arc::make_mut(branch)[(p >> 5) % 32].get_or_insert_with(Default::default);
        Arc::make_mut(leaf)[p % 32] = Some(page);
    }
}

#[derive(Clone)]
struct Boundary {
    origin: u32,
    len: usize,
    history: TokenHistory,
    table: PageTable,
}

impl Boundary {
    fn new(origin: u32) -> Self {
        Self {
            origin,
            len: 0,
            history: TokenHistory::default(),
            table: PageTable::default(),
        }
    }
}

/// A slot and its tickets are scoped to the issuing store. Reopening an index issues a
/// new generation. Dropping a handle has no effect on asynchronous device work.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Slot {
    index: usize,
    store: u64,
    generation: u64,
}
impl Slot {
    pub fn index(self) -> usize {
        self.index
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Ticket {
    slot: Slot,
    serial: u64,
}
impl Ticket {
    pub fn slot(self) -> Slot {
        self.slot
    }

    pub(crate) fn serial(self) -> u64 {
        self.serial
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Position {
    /// Zero-based logical token slot. Index groups and SWA ring offsets use this coordinate.
    pub relative: usize,
    /// Text RoPE position, including the sequence origin.
    pub absolute: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TargetRow {
    pub token: u32,
    pub position: Position,
    pub ngram: Ngram,
    after: TokenHistory,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StepKind {
    Prefill,
    Verify,
}

struct Flight {
    ticket: Ticket,
    kind: StepKind,
    rows: Vec<TargetRow>,
}

enum Phase {
    Ready,
    Drafting(Ticket),
    Running(Flight),
    Draining(Ticket),
}

impl Phase {
    fn ticket(&self) -> Option<Ticket> {
        match self {
            Self::Ready => None,
            Self::Drafting(t) | Self::Draining(t) => Some(*t),
            Self::Running(f) => Some(f.ticket),
        }
    }
}

struct Active {
    slot: Slot,
    boundary: Boundary,
    phase: Phase,
    pending_anchor: Option<u32>,
}

struct Prefix {
    bank: usize,
    boundary: Boundary,
}

/// Only fully verified input rows have KV, pooled keys and hidden/selection state.
/// The next target sample is emitted externally and remains an unconsumed anchor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Decision {
    Prefill,
    Verify {
        accepted_drafts: usize,
        next_anchor: u32,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Commit {
    pub consumed: usize,
    pub end: usize,
    pub pending_anchor: Option<u32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cancellation {
    Released,
    AwaitCompletion(Ticket),
}

pub struct CacheStore {
    id: u64,
    layout: CacheLayout,
    active: Vec<Option<Active>>,
    prefixes: VecDeque<Prefix>,
    // Exactly one token array per physical device page, shared on a fork and used for
    // exact prefix comparisons without copying the prompt or depending on a hash.
    tokens: Vec<[u32; PAGE]>,
    free: Arc<Mutex<Vec<u32>>>,
    serial: u64,
}

impl CacheStore {
    pub fn new(layout: CacheLayout, available: [u64; 2]) -> Result<Self> {
        for (rank, required) in layout.device_bytes().into_iter().enumerate() {
            if required > available[rank] {
                return Err(CacheError::DeviceBudget {
                    rank,
                    required,
                    available: available[rank],
                });
            }
        }
        static NEXT_STORE: AtomicU64 = AtomicU64::new(0);
        let id = NEXT_STORE
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1))
            .map_err(|_| CacheError::Overflow)?;
        Ok(Self {
            id,
            active: (0..layout.slots).map(|_| None).collect(),
            prefixes: VecDeque::new(),
            tokens: vec![[0; PAGE]; layout.pages],
            free: Arc::new(Mutex::new((0..layout.pages as u32).rev().collect())),
            serial: 0,
            layout,
        })
    }
    pub fn layout(&self) -> &CacheLayout {
        &self.layout
    }
    pub fn free_pages(&self) -> usize {
        self.free.lock().unwrap().len()
    }
    pub fn retained(&self) -> usize {
        self.prefixes.len()
    }

    fn serial(&mut self) -> Result<u64> {
        self.serial = self.serial.checked_add(1).ok_or(CacheError::Overflow)?;
        Ok(self.serial)
    }
    fn empty_slot(&mut self) -> Result<Slot> {
        let index = self
            .active
            .iter()
            .position(Option::is_none)
            .ok_or(CacheError::NoSlot)?;
        Ok(Slot {
            index,
            store: self.id,
            generation: self.serial()?,
        })
    }
    fn active(&self, slot: Slot) -> Result<&Active> {
        self.active
            .get(slot.index)
            .and_then(Option::as_ref)
            .filter(|a| a.slot == slot)
            .ok_or(CacheError::StaleSlot)
    }
    fn ready(&self, slot: Slot) -> Result<&Active> {
        let a = self.active(slot)?;
        match a.phase {
            Phase::Ready => Ok(a),
            Phase::Drafting(_) | Phase::Running(_) => Err(CacheError::Busy),
            Phase::Draining(_) => Err(CacheError::Cancelled),
        }
    }
    fn flight(&self, ticket: Ticket) -> Result<(&Active, &Flight)> {
        let a = self.active(ticket.slot)?;
        match &a.phase {
            Phase::Running(f) if f.ticket == ticket => Ok((a, f)),
            Phase::Draining(t) if *t == ticket => Err(CacheError::Cancelled),
            _ => Err(CacheError::StaleTicket),
        }
    }
    fn install(&mut self, slot: Slot, boundary: Boundary, pending_anchor: Option<u32>) {
        self.active[slot.index] = Some(Active {
            slot,
            phase: Phase::Ready,
            boundary,
            pending_anchor,
        });
    }

    fn bank_copies(&self, from: usize, to: usize, len: usize) -> Vec<CopyOp> {
        let mut ops = Vec::new();
        if len == 0 {
            return ops;
        }
        for rank in 0..2 {
            for (b, rows) in [
                (BankSwa, len.min(WINDOW)),
                (BankPending, len % GROUP),
                (BankSelection, 1),
                (BankHidden, 1),
            ] {
                let region = self.layout.region(rank, b).unwrap();
                if rows == 0 || region.layers == 0 {
                    continue;
                }
                if rows == region.rows {
                    ops.push(CopyOp {
                        src: region.owner(rank, from).unwrap(),
                        dst: region.owner(rank, to).unwrap(),
                    });
                } else {
                    for layer in 0..region.layers {
                        ops.push(CopyOp {
                            src: region.span(rank, from, layer, 0, rows).unwrap(),
                            dst: region.span(rank, to, layer, 0, rows).unwrap(),
                        });
                    }
                }
            }
        }
        ops
    }

    fn reserve_pages(&mut self, count: usize) -> Result<()> {
        while self.free_pages() < count {
            if self.prefixes.pop_front().is_none() {
                return Err(CacheError::Invalid("no unreferenced DSA pages"));
            }
        }
        Ok(())
    }
    fn page(&self) -> Arc<PageLease> {
        let id = self
            .free
            .lock()
            .unwrap()
            .pop()
            .expect("reserved physical page");
        Arc::new(PageLease {
            id,
            free: self.free.clone(),
        })
    }

    fn page_tokens(&self, b: &Boundary, p: usize) -> &[u32] {
        let count = (b.len - p * PAGE).min(PAGE);
        &self.tokens[b.table.get(p).id as usize][..count]
    }

    fn matches(&self, saved: &Boundary, origin: u32, prompt: &[u32]) -> bool {
        saved.origin == origin
            && saved.len <= prompt.len()
            && prompt[..saved.len]
                .chunks(PAGE)
                .enumerate()
                .all(|(p, chunk)| chunk == self.page_tokens(saved, p))
    }

    /// Open at the deepest retained cut with identical raw token IDs and RoPE origin.
    /// A hit shorter than 64 tokens gets a private DSA page for its continuation.
    /// An exact-prompt hit can project the saved hidden row and sample its own anchor.
    pub fn open(
        &mut self,
        io: &mut impl CacheIo,
        origin: u32,
        prompt: &[u32],
    ) -> Result<(Slot, usize)> {
        self.check_range(origin, 0, prompt.len())?;
        let slot = self.empty_slot()?;
        let hit = self
            .prefixes
            .iter()
            .enumerate()
            .filter(|(_, p)| self.matches(&p.boundary, origin, prompt))
            .max_by_key(|(_, p)| p.boundary.len)
            .map(|(i, _)| i);
        let boundary = if let Some(i) = hit {
            // Hold the source outside the eviction queue while reserving a private tail.
            let p = self.prefixes.remove(i).unwrap();
            let boundary = self.copy_boundary(io, p.bank, slot.index, p.boundary.clone());
            self.prefixes.push_back(p);
            boundary?
        } else {
            Boundary::new(origin)
        };
        let end = boundary.len;
        self.install(slot, boundary, None);
        Ok((slot, end))
    }

    /// Publish any nonempty cut in the first 64 tokens, then cuts on the 64-token grid.
    /// End prefill at the desired cut. Short snapshots own one private DSA page from the
    /// existing pool. The LRU bank limit bounds SWA, selection and hidden snapshots.
    pub fn retain(&mut self, io: &mut impl CacheIo, slot: Slot) -> Result<()> {
        let boundary = self.ready(slot)?.boundary.clone();
        if boundary.len == 0
            || (boundary.len > PAGE && !boundary.len.is_multiple_of(PAGE))
            || self.layout.prefixes == 0
        {
            return Err(CacheError::Invalid(
                "retention requires an enabled nonempty first-page or page-aligned cut",
            ));
        }
        if let Some(i) = self.prefixes.iter().position(|p| {
            p.boundary.len == boundary.len
                && p.boundary.origin == boundary.origin
                && (0..boundary.len.div_ceil(PAGE)).all(|n| {
                    let a = p.boundary.table.get(n).id;
                    let b = boundary.table.get(n).id;
                    a == b || self.page_tokens(&p.boundary, n) == self.page_tokens(&boundary, n)
                })
        }) {
            let p = self.prefixes.remove(i).unwrap();
            self.prefixes.push_back(p);
            return Ok(());
        }
        let bank = if self.prefixes.len() == self.layout.prefixes {
            self.prefixes.pop_front().unwrap().bank
        } else {
            (self.layout.slots..self.layout.slots + self.layout.prefixes)
                .find(|b| self.prefixes.iter().all(|p| p.bank != *b))
                .unwrap()
        };
        let boundary = self.copy_boundary(io, slot.index, bank, boundary)?;
        self.prefixes.push_back(Prefix { bank, boundary });
        Ok(())
    }

    /// Fork any idle live slot, including a partial four-key group. The fork inherits
    /// its pending sampled anchor. Only the partial DSA page and the bounded bank copy.
    pub fn fork(&mut self, io: &mut impl CacheIo, source: Slot) -> Result<Slot> {
        let a = self.ready(source)?;
        let pending = a.pending_anchor;
        let boundary = a.boundary.clone();
        let slot = self.empty_slot()?;
        let boundary = self.copy_boundary(io, source.index, slot.index, boundary)?;
        self.install(slot, boundary, pending);
        Ok(slot)
    }

    fn copy_boundary(
        &mut self,
        io: &mut impl CacheIo,
        from: usize,
        to: usize,
        mut boundary: Boundary,
    ) -> Result<Boundary> {
        let mut ops = self.bank_copies(from, to, boundary.len);
        let tail = boundary.len % PAGE;
        if tail > 0 {
            self.reserve_pages(1)?;
            let p = boundary.len / PAGE;
            let old = boundary.table.get(p).id as usize;
            let page = self.page();
            let new = page.id as usize;
            let [source, destination] = self
                .tokens
                .get_disjoint_mut([old, new])
                .expect("distinct leased pages");
            destination[..tail].copy_from_slice(&source[..tail]);
            for rank in 0..2 {
                for d in 0..self.layout.region(rank, PageIndex).unwrap().layers {
                    for (kind, count) in [(PageKv, tail), (PageIndex, tail / GROUP)] {
                        if count > 0 {
                            ops.push(CopyOp {
                                src: self.layout.addr(rank, kind, old, d, 0, count),
                                dst: self.layout.addr(rank, kind, new, d, 0, count),
                            });
                        }
                    }
                }
            }
            boundary.table.put(p, page);
        }
        io.copy(&ops).map_err(CacheError::Copy)?;
        Ok(boundary)
    }

    fn check_range(&self, origin: u32, start: usize, rows: usize) -> Result<()> {
        let end = start.checked_add(rows).ok_or(CacheError::Overflow)?;
        if end > self.layout.context
            || (origin as usize)
                .checked_add(end)
                .ok_or(CacheError::Overflow)?
                > MODEL_CONTEXT
        {
            return Err(CacheError::Invalid(
                "target rows exceed cache or RoPE capacity",
            ));
        }
        Ok(())
    }

    pub fn begin_prefill(
        &mut self,
        io: &mut impl CacheIo,
        slot: Slot,
        tokens: &[u32],
    ) -> Result<Ticket> {
        if tokens.len() > self.layout.prefill_rows {
            return Err(CacheError::Invalid("prefill exceeds launch capacity"));
        }
        self.begin(io, slot, tokens, StepKind::Prefill)
    }

    pub fn begin_verify(
        &mut self,
        io: &mut impl CacheIo,
        slot: Slot,
        anchor: u32,
        drafts: &[u32],
    ) -> Result<Ticket> {
        if drafts.len() >= VERIFY_ROWS {
            return Err(CacheError::Invalid("DFly supports at most five drafts"));
        }
        let mut inputs = [0; VERIFY_ROWS];
        inputs[0] = anchor;
        inputs[1..1 + drafts.len()].copy_from_slice(drafts);
        self.begin(io, slot, &inputs[..1 + drafts.len()], StepKind::Verify)
    }

    fn begin(
        &mut self,
        io: &mut impl CacheIo,
        slot: Slot,
        tokens: &[u32],
        kind: StepKind,
    ) -> Result<Ticket> {
        let a = self.ready(slot)?;
        let b = &a.boundary;
        if tokens.is_empty()
            || tokens.len() > self.layout.stage_rows
            || tokens.iter().any(|&t| t >= VOCAB)
        {
            return Err(CacheError::Invalid("invalid target rows or token id"));
        }
        if kind == StepKind::Verify && b.len == 0 {
            return Err(CacheError::Invalid("DFly requires a target prefix"));
        }
        if let Some(anchor) = a.pending_anchor {
            if kind != StepKind::Verify || tokens[0] != anchor {
                return Err(CacheError::Invalid("expected the unconsumed target anchor"));
            }
        }
        self.check_range(b.origin, b.len, tokens.len())?;
        let mut history = b.history;
        let rows = tokens
            .iter()
            .enumerate()
            .map(|(i, &token)| {
                let relative = b.len + i;
                let position = Position {
                    relative,
                    absolute: b.origin + relative as u32,
                };
                let ngram = history.push(token, Some(relative as u32));
                TargetRow {
                    token,
                    position,
                    ngram,
                    after: history,
                }
            })
            .collect();
        let tail = b.len % GROUP;
        if tail > 0 {
            let mut ops = Vec::with_capacity(DSA_LAYERS.len());
            for rank in 0..2 {
                for d in 0..self.layout.region(rank, PageIndex).unwrap().layers {
                    ops.push(CopyOp {
                        src: self.layout.addr(rank, BankPending, slot.index, d, 0, tail),
                        dst: self.layout.addr(rank, StageKeys, slot.index, d, 0, tail),
                    });
                }
            }
            io.copy(&ops).map_err(CacheError::Copy)?;
        }
        let ticket = Ticket {
            slot,
            serial: self.serial()?,
        };
        self.active[slot.index].as_mut().unwrap().phase =
            Phase::Running(Flight { ticket, kind, rows });
        Ok(ticket)
    }

    fn view<'a>(&'a self, a: &'a Active) -> Committed<'a> {
        Committed {
            layout: &self.layout,
            bank: a.slot.index,
            boundary: &a.boundary,
            pending_anchor: a.pending_anchor,
        }
    }

    /// Inspect an idle slot synchronously. Pin asynchronous reads with begin_draft.
    pub fn committed(&self, slot: Slot) -> Result<Committed<'_>> {
        Ok(self.view(self.ready(slot)?))
    }

    /// Pin the committed pages, bank and slot scratch for a DFly launch or head
    /// projection. After its last device read has finished, acknowledge with discard.
    pub fn begin_draft(&mut self, slot: Slot) -> Result<Ticket> {
        if self.ready(slot)?.boundary.len == 0 {
            return Err(CacheError::Invalid("DFly requires a target prefix"));
        }
        let ticket = Ticket {
            slot,
            serial: self.serial()?,
        };
        self.active[slot.index].as_mut().unwrap().phase = Phase::Drafting(ticket);
        Ok(ticket)
    }

    pub fn draft(&self, ticket: Ticket) -> Result<Committed<'_>> {
        let a = self.active(ticket.slot)?;
        match a.phase {
            Phase::Drafting(t) if t == ticket => Ok(self.view(a)),
            Phase::Draining(t) if t == ticket => Err(CacheError::Cancelled),
            _ => Err(CacheError::StaleTicket),
        }
    }

    pub fn target(&self, ticket: Ticket) -> Result<TargetPlan<'_>> {
        let (a, flight) = self.flight(ticket)?;
        Ok(TargetPlan {
            ticket,
            kind: flight.kind,
            past: self.view(a),
            rows: &flight.rows,
        })
    }

    /// May be called before a launch finishes. Only the matching terminal completion
    /// can free an in-flight bank and its pages for subsequent slot generations.
    pub fn cancel(&mut self, slot: Slot) -> Result<Cancellation> {
        let a = self.active(slot)?;
        let Some(ticket) = a.phase.ticket() else {
            self.active[slot.index] = None;
            return Ok(Cancellation::Released);
        };
        self.active[slot.index].as_mut().unwrap().phase = Phase::Draining(ticket);
        Ok(Cancellation::AwaitCompletion(ticket))
    }

    /// Acknowledge a completed draft or a drained target launch without committing rows.
    /// An uncancelled slot stays at the pre-launch boundary and can be retried.
    pub fn discard(&mut self, ticket: Ticket) -> Result<()> {
        let a = self.active(ticket.slot)?;
        if a.phase.ticket() != Some(ticket) {
            return Err(CacheError::StaleTicket);
        }
        if matches!(a.phase, Phase::Draining(_)) {
            self.active[ticket.slot.index] = None;
        } else {
            self.active[ticket.slot.index].as_mut().unwrap().phase = Phase::Ready;
        }
        Ok(())
    }

    /// Call after the target writes complete. Verify consumes row zero (the anchor)
    /// and exactly `accepted_drafts` subsequent inputs. The correction or bonus token
    /// becomes the *next* round's anchor. Even full acceptance consumes at most six rows.
    pub fn finish(
        &mut self,
        io: &mut impl CacheIo,
        ticket: Ticket,
        decision: Decision,
    ) -> Result<Commit> {
        let (a, f) = match self.flight(ticket) {
            Err(CacheError::Cancelled) => {
                self.active[ticket.slot.index] = None;
                return Err(CacheError::Cancelled);
            }
            other => other?,
        };
        let (n, pending_anchor) = match (f.kind, decision) {
            (StepKind::Prefill, Decision::Prefill) => (f.rows.len(), None),
            (
                StepKind::Verify,
                Decision::Verify {
                    accepted_drafts,
                    next_anchor,
                },
            ) if accepted_drafts < f.rows.len() && next_anchor < VOCAB => {
                (accepted_drafts + 1, Some(next_anchor))
            }
            _ => {
                return Err(CacheError::Invalid(
                    "invalid decision for this target block",
                ));
            }
        };
        let start = a.boundary.len;
        let end = start + n;
        let old_pages = start.div_ceil(PAGE);
        let new_pages = end.div_ceil(PAGE);
        self.reserve_pages(new_pages - old_pages)?;
        let bank = ticket.slot.index;
        // Failure after copying any ring or snapshot bytes makes this live slot unusable.
        // The extracted owner and any new page leases drop only after CacheIo has drained.
        let mut a = self.active[bank].take().unwrap();
        for p in old_pages..new_pages {
            a.boundary.table.put(p, self.page());
        }
        let Phase::Running(f) = std::mem::replace(&mut a.phase, Phase::Ready) else {
            unreachable!()
        };
        let ops = self.commit_ops(bank, &a.boundary, n);
        io.copy(&ops).map_err(CacheError::Copy)?;
        let mut pos = start;
        while pos < end {
            let count = (PAGE - pos % PAGE).min(end - pos);
            let page = &mut self.tokens[a.boundary.table.get(pos / PAGE).id as usize];
            for (out, r) in page[pos % PAGE..pos % PAGE + count]
                .iter_mut()
                .zip(&f.rows[pos - start..])
            {
                *out = r.token;
            }
            pos += count;
        }
        a.boundary.len = end;
        a.boundary.history = f.rows[n - 1].after;
        a.pending_anchor = pending_anchor;
        self.active[bank] = Some(a);
        Ok(Commit {
            consumed: n,
            end,
            pending_anchor,
        })
    }

    fn commit_ops(&self, bank: usize, b: &Boundary, n: usize) -> Vec<CopyOp> {
        let start = b.len;
        let end = start + n;
        let mut ops = Vec::new();
        for index in 0..LAYERS {
            let l = self.layout.layer(index).unwrap();
            let at = |buf, owner, layer, first, count| {
                self.layout.addr(l.rank, buf, owner, layer, first, count)
            };
            if l.indexed {
                for (buf, stage, first, last, page_rows, stage_layer) in [
                    (PageKv, StageKv, start, end, PAGE, l.local),
                    (
                        PageIndex,
                        StagePooled,
                        start / GROUP,
                        end / GROUP,
                        PAGE / GROUP,
                        l.kind,
                    ),
                ] {
                    let mut pos = first;
                    while pos < last {
                        let count = (page_rows - pos % page_rows).min(last - pos);
                        let owner = b.table.get(pos / page_rows).id as usize;
                        ops.push(CopyOp {
                            src: at(stage, bank, stage_layer, pos - first, count),
                            dst: at(buf, owner, l.kind, pos % page_rows, count),
                        });
                        pos += count;
                    }
                }
                if end % GROUP != 0 {
                    let from = (start % GROUP + n) / GROUP * GROUP;
                    ops.push(CopyOp {
                        src: at(StageKeys, bank, l.kind, from, end % GROUP),
                        dst: at(BankPending, bank, l.kind, 0, end % GROUP),
                    });
                }
                if let Some(draft) = l.draft {
                    ops.push(CopyOp {
                        src: at(StageSelection, bank, draft, n - 1, 1),
                        dst: at(BankSelection, bank, draft, 0, 1),
                    });
                }
            } else {
                let mut pos = end.saturating_sub(WINDOW).max(start);
                while pos < end {
                    let count = (WINDOW - pos % WINDOW).min(end - pos);
                    ops.push(CopyOp {
                        src: at(StageKv, bank, l.local, pos - start, count),
                        dst: at(BankSwa, bank, l.kind, pos % WINDOW, count),
                    });
                    pos += count;
                }
            }
        }
        ops.push(CopyOp {
            src: self.layout.addr(1, StageHidden, bank, 0, n - 1, 1),
            dst: self.layout.addr(1, BankHidden, bank, 0, 0, 1),
        });
        ops
    }
}

/// Read-only committed state, including the past side of an in-flight target plan.
pub struct Committed<'a> {
    layout: &'a CacheLayout,
    bank: usize,
    boundary: &'a Boundary,
    pending_anchor: Option<u32>,
}

impl Committed<'_> {
    pub fn layout(&self) -> &CacheLayout {
        self.layout
    }
    pub fn slot_index(&self) -> usize {
        self.bank
    }
    pub fn len(&self) -> usize {
        self.boundary.len
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub fn origin(&self) -> u32 {
        self.boundary.origin
    }
    pub fn history(&self) -> TokenHistory {
        self.boundary.history
    }
    pub fn pending_anchor(&self) -> Option<u32> {
        self.pending_anchor
    }

    /// Fill any slice of the logical-to-physical DSA page table. Only the final page
    /// may be partial. Reload the mapping on a new slot generation, including prefix
    /// hits and forks. For the same live slot, subsequent commits only append page IDs.
    pub fn page_ids(&self, first: usize, output: &mut [u32]) -> Result<()> {
        if first
            .checked_add(output.len())
            .ok_or(CacheError::Overflow)?
            > self.len().div_ceil(PAGE)
        {
            return Err(CacheError::Invalid("uncommitted logical page"));
        }
        for (i, p) in output.iter_mut().enumerate() {
            *p = self.boundary.table.get(first + i).id;
        }
        Ok(())
    }

    pub fn kv(&self, layer: usize, relative: usize) -> Option<Span> {
        let l = self.layout.layer(layer)?;
        if relative >= self.len() {
            return None;
        }
        if l.indexed {
            let owner = self.boundary.table.get(relative / PAGE).id as usize;
            self.layout
                .span(l.rank, PageKv, owner, l.kind, relative % PAGE, 1)
        } else if relative >= self.len().saturating_sub(WINDOW) {
            self.layout
                .span(l.rank, BankSwa, self.bank, l.kind, relative % WINDOW, 1)
        } else {
            None
        }
    }

    /// Physical 512-row SWA ring. Within `len().saturating_sub(WINDOW)..len()`,
    /// address rows by logical position % WINDOW.
    pub fn swa_ring(&self, layer: usize) -> Option<Span> {
        let l = self.layout.layer(layer)?;
        if l.indexed {
            return None;
        }
        self.layout
            .span(l.rank, BankSwa, self.bank, l.kind, 0, WINDOW)
    }

    pub fn pooled(&self, layer: usize, group: usize) -> Option<Span> {
        let l = self.layout.layer(layer)?;
        if !l.indexed || group >= self.len() / GROUP {
            return None;
        }
        let per_page = PAGE / GROUP;
        let owner = self.boundary.table.get(group / per_page).id as usize;
        self.layout
            .span(l.rank, PageIndex, owner, l.kind, group % per_page, 1)
    }

    /// Zero to three normalized BF16 token keys from the incomplete group.
    pub fn pending_keys(&self, layer: usize) -> Option<Span> {
        let l = self.layout.layer(layer)?;
        if !l.indexed {
            return None;
        }
        self.layout.span(
            l.rank,
            BankPending,
            self.bank,
            l.kind,
            0,
            self.len() % GROUP,
        )
    }

    /// Signed i32 logical group IDs for the last target query, padded with -1 to 512.
    /// Expand each valid ID into four token slots, clipping the last group at len().
    /// DFly layer i reads these IDs against the target KV of DFLY_LAYERS[i].
    pub fn draft_selection(&self, draft_layer: usize) -> Option<Span> {
        if self.is_empty() {
            return None;
        }
        self.layout
            .span(1, BankSelection, self.bank, draft_layer, 0, 1)
    }

    pub fn draft_kv(&self, draft_layer: usize, relative: usize) -> Option<Span> {
        self.kv(*DFLY_LAYERS.get(draft_layer)?, relative)
    }

    pub fn selected_tokens(&self, group_id: i32) -> Option<Range<usize>> {
        let first = usize::try_from(group_id).ok()?.checked_mul(GROUP)?;
        (first < self.len()).then(|| first..(first + GROUP).min(self.len()))
    }

    pub fn hidden(&self) -> Option<Span> {
        if self.is_empty() {
            return None;
        }
        self.layout.span(1, BankHidden, self.bank, 0, 0, 1)
    }
}

pub struct TargetPlan<'a> {
    ticket: Ticket,
    kind: StepKind,
    past: Committed<'a>,
    rows: &'a [TargetRow],
}

impl TargetPlan<'_> {
    pub fn ticket(&self) -> Ticket {
        self.ticket
    }
    /// True for tickets from [`CacheStore::begin_verify`], including an anchor with zero drafts.
    pub fn is_verification(&self) -> bool {
        self.kind == StepKind::Verify
    }
    pub fn layout(&self) -> &CacheLayout {
        self.past.layout
    }
    pub fn slot_index(&self) -> usize {
        self.past.bank
    }
    pub fn past(&self) -> &Committed<'_> {
        &self.past
    }
    pub fn rows(&self) -> &[TargetRow] {
        self.rows
    }
    fn stage(&self, l: Layer, buf: Buffer, index: usize, row: usize, count: usize) -> Option<Span> {
        self.past
            .layout
            .span(l.rank, buf, self.past.bank, index, row, count)
    }

    /// Write all normalized target KV latents followed by their rotated 64-wide PE.
    /// Both attention kinds use BF16 `[rows, 576]`.
    pub fn write_kv(&self, layer: usize) -> Option<Span> {
        let l = self.layout().layer(layer)?;
        self.stage(l, StageKv, l.local, 0, self.rows.len())
    }

    /// Normalized keys retained from the previous group precede this launch's keys.
    /// Write new keys at write_keys(). Pool consecutive complete groups in pool_input()
    /// using the first token's absolute position for group RoPE.
    pub fn pool_start(&self) -> Position {
        let relative = self.past.len() / GROUP * GROUP;
        Position {
            relative,
            absolute: self.past.origin() + relative as u32,
        }
    }
    pub fn write_keys(&self, layer: usize) -> Option<Span> {
        let l = self.layout().layer(layer)?;
        if !l.indexed {
            return None;
        }
        self.stage(
            l,
            StageKeys,
            l.kind,
            self.past.len() % GROUP,
            self.rows.len(),
        )
    }
    pub fn pool_input(&self, layer: usize) -> Option<Span> {
        let l = self.layout().layer(layer)?;
        if !l.indexed {
            return None;
        }
        let count = (self.rows.len() + self.past.len() % GROUP) / GROUP * GROUP;
        self.stage(l, StageKeys, l.kind, 0, count)
    }
    pub fn write_pooled(&self, layer: usize) -> Option<Span> {
        let l = self.layout().layer(layer)?;
        if !l.indexed {
            return None;
        }
        self.stage(
            l,
            StagePooled,
            l.kind,
            0,
            (self.rows.len() + self.past.len() % GROUP) / GROUP,
        )
    }

    /// Rank-local FP32 scratch for this indexed layer's [query, pooled group] scores.
    /// The kernel packs rows at the current group count. The allocation covers the
    /// maximum context. Submit scoring and selection in order on the same rank stream
    /// before any other layer or ticket reuses the scores. Commit never reads them.
    pub fn index_scores(&self, layer: usize) -> Option<Span> {
        let l = self.layout().layer(layer)?;
        if !l.indexed {
            return None;
        }
        self.layout()
            .span(l.rank, IndexScores, 0, 0, 0, self.rows.len())
    }

    /// Write 512 signed group IDs per query, including its own group and -1 padding.
    /// Other layers consume them on their rank stream before reusing shared scratch.
    /// Rank 1 keeps each DFly layer's selections in this ticket's slot until commit
    /// chooses the accepted row, including when another ticket runs first. A dense
    /// shortcut must still produce the group list for each of these five target layers.
    pub fn write_selection(&self, layer: usize) -> Option<Span> {
        self.write_selection_at(layer, 0)
    }

    /// Variant of [`Self::write_selection`] that places non-DFly shared `IndexSelection`
    /// scratch at `scratch_row_offset` so fused multi-request batches keep per-slot group
    /// selections disjoint across all slots before absorbed MLA consumes them.
    pub fn write_selection_at(&self, layer: usize, scratch_row_offset: usize) -> Option<Span> {
        let l = self.layout().layer(layer)?;
        if !l.indexed {
            return None;
        }
        if let Some(draft) = l.draft {
            self.stage(l, StageSelection, draft, 0, self.rows.len())
        } else {
            self.layout().span(
                l.rank,
                IndexSelection,
                0,
                0,
                scratch_row_offset,
                self.rows.len(),
            )
        }
    }
    /// Final target HyperHead and RMSNorm output, BF16 `[rows, 3072]`. The last
    /// accepted row supplies slot-zero DFly fusion and logits at a retained prefix.
    pub fn write_hidden(&self) -> Span {
        self.past
            .layout
            .addr(1, StageHidden, self.past.bank, 0, 0, self.rows.len())
    }

    /// Resolve a query's causal KV address before applying DSA selection. A staged
    /// row can never overwrite an older ring row still visible to an earlier query.
    pub fn causal_kv(&self, layer: usize, query: usize, relative: usize) -> Option<Span> {
        let position = self.rows.get(query)?.position.relative;
        let l = self.layout().layer(layer)?;
        if relative > position || (!l.indexed && relative < (position + 1).saturating_sub(WINDOW)) {
            return None;
        }
        if relative < self.past.len() {
            return self.past.kv(layer, relative);
        }
        self.stage(l, StageKv, l.local, relative - self.past.len(), 1)
    }

    /// Score only groups that closed before the query's own group. Its own group
    /// is always recalled without scoring, even when verification fills it later.
    pub fn score_key(&self, layer: usize, query: usize, group: usize) -> Option<Span> {
        let position = self.rows.get(query)?.position.relative;
        let l = self.layout().layer(layer)?;
        if !l.indexed || group >= position / GROUP {
            return None;
        }
        let old = self.past.len() / GROUP;
        if group < old {
            return self.past.pooled(layer, group);
        }
        self.stage(l, StagePooled, l.kind, group - old, 1)
    }
}

#[cfg(test)]
mod tests;
