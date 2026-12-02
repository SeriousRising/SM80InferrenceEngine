use super::*;
use crate::hy4_engram::PAD;
use std::collections::BTreeMap;

fn store(context: usize, slots: usize, retained: usize, chunk: usize) -> CacheStore {
    let layout = CacheLayout::build(context, slots, retained, chunk, ResidentSplit::DEFAULT).unwrap();
    let bytes = layout.device_bytes();
    CacheStore::new(layout, bytes).unwrap()
}

#[test]
fn alternate_splits_keep_draft_snapshots_and_restore_both_rank_tails_after_a_failed_commit() {
    for split in [21, 22, 23] {
        let split = ResidentSplit::new(split).unwrap();
        let layout = CacheLayout::build(128, 3, 1, 64, split).unwrap();
        let mut cache = CacheStore::new(layout.clone(), layout.device_bytes()).unwrap();
        let mut io = Cpu::default();
        let ids = inputs(63, 12);
        let (a, _) = cache.open(&mut io, 0, &ids).unwrap();
        prefill(&mut cache, &mut io, a, &ids);
        cache.retain(&mut io, a).unwrap();
        let (b, hit) = cache.open(&mut io, 0, &ids).unwrap();
        assert_eq!(hit, ids.len());
        let tokens = [70, 71, 72, 73, 74, 75];
        let t = cache.begin_verify(&mut io, a, tokens[0], &tokens[1..]).unwrap();
        let u = cache.begin_verify(&mut io, b, tokens[0], &tokens[1..]).unwrap();
        for ticket in [t, u] {
            let plan = cache.target(ticket).unwrap();
            for layer in 0..LAYERS {
                assert_eq!(plan.write_kv(layer).unwrap().rank, usize::from(layer >= split.layer()));
            }
            let l21 = plan.write_selection(21).unwrap();
            let scratch = layout.span(l21.rank, IndexSelection, 0, 0, 0, VERIFY_ROWS).unwrap();
            assert_eq!(l21, scratch);
            for (i, layer) in DFLY_LAYERS.into_iter().enumerate() {
                assert_eq!(plan.write_selection(layer),
                           layout.span(1, StageSelection, plan.slot_index(), i, 0, VERIFY_ROWS));
                assert_eq!(plan.past().draft_kv(i, 1).unwrap().rank, 1);
                assert_eq!(layout.indexed_pages(layer).unwrap().pooled.rank, 1);
            }
            execute_target(&cache, &mut io, ticket);
        }
        let decision = Decision::Verify { accepted_drafts: 4, next_anchor: 90 };
        io.fail_after = Some(50);
        assert!(matches!(cache.finish(&mut io, t, decision), Err(CacheError::Copy(_))));
        assert!(cache.committed(a).is_err());
        cache.finish(&mut io, u, decision).unwrap();
        let expected: Vec<_> = ids.iter().copied().chain(tokens[..5].iter().copied()).collect();
        check_slot(&cache, &io, b, 0, &expected);
        let (restored, hit) = cache.open(&mut io, 0, &ids).unwrap();
        assert_eq!(hit, ids.len());
        check_slot(&cache, &io, restored, 0, &ids);
    }
}

// A sparse CPU allocation per rank. Mark both ends of each tensor row so copying the
// wrong width, byte offset or rank is observable without allocating gigabytes of KV.
#[derive(Default)]
struct Cpu {
    words: [BTreeMap<u64, u64>; 2],
    fail_after: Option<usize>,
}

fn row(span: Span, i: usize, width: usize) -> Span {
    let width = width as u64;
    assert!((i as u64 + 1) * width <= span.bytes);
    Span {
        rank: span.rank,
        offset: span.offset + i as u64 * width,
        bytes: width,
    }
}

impl Cpu {
    fn write(&mut self, s: Span, value: u64) {
        let w = &mut self.words[s.rank];
        w.insert(s.offset, value);
        w.insert(s.offset + s.bytes - 1, !value);
    }
    fn read(&self, s: Span) -> u64 {
        let w = &self.words[s.rank];
        let value = w[&s.offset];
        assert_eq!(w[&(s.offset + s.bytes - 1)], !value);
        value
    }
}

impl CacheIo for Cpu {
    fn copy(&mut self, ops: &[CopyOp]) -> std::result::Result<(), String> {
        let fail = self.fail_after.take();
        for (i, op) in ops.iter().enumerate() {
            if fail == Some(i) {
                return Err("injected copy failure".into());
            }
            let CopyOp { src, dst } = *op;
            assert_eq!(src.bytes, dst.bytes);
            assert_eq!(src.rank, dst.rank);
            let w = &mut self.words[src.rank];
            let copied: Vec<_> = w
                .range(src.offset..src.offset + src.bytes)
                .map(|(&k, &v)| (dst.offset + (k - src.offset), v))
                .collect();
            let stale: Vec<_> = w
                .range(dst.offset..dst.offset + dst.bytes)
                .map(|(&k, _)| k)
                .collect();
            for k in stale {
                w.remove(&k);
            }
            w.extend(copied);
        }
        Ok(())
    }
}

const EMPTY_HIDDEN: u64 = 0x856f_6147_d31d_4379;
fn absorb(hidden: u64, token: u32, position: u32) -> u64 {
    hidden
        .rotate_left(17)
        .wrapping_add(u64::from(token) * 257 + u64::from(position))
}
fn kv(hidden: u64, layer: usize) -> u64 {
    hidden.rotate_left(5) ^ (layer as u64 * 11 + 6391)
}
fn key(hidden: u64, layer: usize) -> u64 {
    hidden.rotate_left(9) ^ (layer as u64 * 7 + 19)
}
fn pool(keys: [u64; GROUP], absolute: u32) -> u64 {
    keys.into_iter().fold(u64::from(absolute), |sum, x| {
        sum.rotate_left(7).wrapping_add(x)
    })
}
fn selection(hidden: u64, layer: usize, relative: usize) -> u64 {
    hidden.rotate_right(11) ^ ((layer as u64) << 32) ^ (relative / GROUP) as u64
}

fn execute_target(store: &CacheStore, io: &mut Cpu, ticket: Ticket) {
    let plan = store.target(ticket).unwrap();
    let mut hidden = plan
        .past()
        .hidden()
        .map(|s| io.read(s))
        .unwrap_or(EMPTY_HIDDEN);
    let hidden_rows: Vec<_> = plan
        .rows()
        .iter()
        .map(|r| {
            hidden = absorb(hidden, r.token, r.position.absolute);
            hidden
        })
        .collect();
    for layer in 0..42 {
        let packed = plan.write_kv(layer).unwrap();
        for (i, &h) in hidden_rows.iter().enumerate() {
            io.write(row(packed, i, KV_BYTES), kv(h, layer));
        }
        if let Some(keys) = plan.write_keys(layer) {
            let choices = plan.write_selection(layer).unwrap();
            for (i, &h) in hidden_rows.iter().enumerate() {
                io.write(row(keys, i, INDEX_BYTES), key(h, layer));
                io.write(
                    row(choices, i, SELECTION_BYTES),
                    selection(h, layer, plan.rows()[i].position.relative),
                );
            }
            if let Some(out) = plan.write_pooled(layer) {
                let input = plan.pool_input(layer).unwrap();
                assert_eq!(input.bytes / GROUP as u64, out.bytes);
                for g in 0..out.bytes as usize / INDEX_BYTES {
                    let raw =
                        std::array::from_fn(|i| io.read(row(input, g * GROUP + i, INDEX_BYTES)));
                    io.write(
                        row(out, g, INDEX_BYTES),
                        pool(raw, plan.pool_start().absolute + (g * GROUP) as u32),
                    );
                }
            } else {
                assert!(plan.pool_input(layer).is_none());
            }
        } else {
            assert!(plan.write_selection(layer).is_none());
        }
    }
    for (i, &h) in hidden_rows.iter().enumerate() {
        io.write(row(plan.write_hidden(), i, HIDDEN_BYTES), h);
    }
}

fn prefill(store: &mut CacheStore, io: &mut Cpu, slot: Slot, tokens: &[u32]) {
    for chunk in tokens.chunks(store.layout.prefill_rows) {
        let t = store.begin_prefill(io, slot, chunk).unwrap();
        execute_target(store, io, t);
        assert_eq!(
            store.finish(io, t, Decision::Prefill).unwrap().consumed,
            chunk.len()
        );
    }
}

fn inputs(len: usize, seed: u32) -> Vec<u32> {
    (0..len)
        .map(|i| ((i * 193 + seed as usize) % 119_997) as u32)
        .collect()
}

fn check_slot(store: &CacheStore, io: &Cpu, slot: Slot, origin: u32, ids: &[u32]) {
    let committed = store.committed(slot).unwrap();
    assert_eq!((committed.len(), committed.origin()), (ids.len(), origin));
    let mut hidden = EMPTY_HIDDEN;
    let hs: Vec<_> = ids
        .iter()
        .enumerate()
        .map(|(i, &token)| {
            hidden = absorb(hidden, token, origin + i as u32);
            hidden
        })
        .collect();
    let end = ids.len();
    let oldest = end.saturating_sub(WINDOW);
    let previous = |d| end.checked_sub(d).map(|i| ids[i]).unwrap_or(PAD);
    assert_eq!(
        committed.history().push(17, None),
        Ngram([17, previous(1), previous(2)])
    );
    assert_eq!(committed.hidden().map(|s| io.read(s)), hs.last().copied());
    let mut positions = vec![0, 1, end.saturating_sub(1), end, oldest.saturating_sub(1)];
    positions.extend(oldest..oldest + VERIFY_ROWS);
    positions.extend(end.saturating_sub(VERIFY_ROWS)..end);
    for layer in 0..42 {
        let indexed = DSA_LAYERS.contains(&layer);
        let pages = committed.layout().indexed_pages(layer);
        let ring = committed.swa_ring(layer);
        assert_eq!((pages.is_some(), ring.is_some()), (indexed, !indexed));
        for &p in &positions {
            let present = p < end && (indexed || p >= oldest);
            assert_eq!(
                committed.kv(layer, p).map(|s| io.read(s)),
                present.then(|| kv(hs[p], layer)),
                "KV at layer {layer}, position {p}, end {end}"
            );
            if present {
                let mut base = if let Some(pages) = pages {
                    let mut id = [0];
                    committed.page_ids(p / PAGE, &mut id).unwrap();
                    let mut base = pages.kv;
                    base.offset += u64::from(id[0]) * pages.kv_stride;
                    base
                } else {
                    ring.unwrap()
                };
                let width = if indexed { PAGE } else { WINDOW };
                base = row(base, p % width, KV_BYTES);
                assert_eq!(committed.kv(layer, p), Some(base));
            }
        }
        if indexed {
            for g in [
                0,
                1,
                (end / GROUP).saturating_sub(2),
                (end / GROUP).saturating_sub(1),
                end / GROUP,
            ] {
                let expected = (g < end / GROUP).then(|| {
                    pool(
                        std::array::from_fn(|i| key(hs[g * GROUP + i], layer)),
                        origin + (g * GROUP) as u32,
                    )
                });
                assert_eq!(committed.pooled(layer, g).map(|s| io.read(s)), expected);
                if g < end / GROUP {
                    let pages = pages.unwrap();
                    let mut id = [0];
                    committed.page_ids(g / (PAGE / GROUP), &mut id).unwrap();
                    let mut base = pages.pooled;
                    base.offset += u64::from(id[0]) * pages.pooled_stride;
                    assert_eq!(
                        committed.pooled(layer, g),
                        Some(row(base, g % (PAGE / GROUP), INDEX_BYTES))
                    );
                }
            }
            if end % GROUP == 0 {
                assert!(committed.pending_keys(layer).is_none());
            } else {
                let keys = committed.pending_keys(layer).unwrap();
                assert_eq!(keys.bytes, (end % GROUP * INDEX_BYTES) as u64);
                for i in 0..end % GROUP {
                    assert_eq!(
                        io.read(row(keys, i, INDEX_BYTES)),
                        key(hs[end / GROUP * GROUP + i], layer)
                    );
                }
            }
        }
    }
    for (draft, &layer) in DFLY_LAYERS.iter().enumerate() {
        assert_eq!(
            committed.draft_selection(draft).map(|s| io.read(s)),
            hs.last().map(|&h| selection(h, layer, end - 1))
        );
        assert_eq!(committed.draft_kv(draft, 0), committed.kv(layer, 0));
    }
}

#[test]
fn pinned_schedule_and_complete_byte_budgets() {
    for (ctx, slots) in [(262_144, 5), (1_048_576, 1), (16_384, 16)] {
        let layout = CacheLayout::new(ctx, slots, 2, 64).unwrap();
        for rank in 0..2 {
            let dsa = [7, 5][rank];
            let size = |b| layout.region(rank, b).unwrap().bytes as usize;
            assert_eq!(size(PageKv), ctx * slots * dsa * 1152);
            assert_eq!(size(PageIndex), ctx / 4 * slots * dsa * 256);
            assert_eq!(size(BankSwa), (slots + 2) * 15 * 512 * 1152);
            assert_eq!(size(BankPending), (slots + 2) * dsa * 3 * 256);
            assert_eq!(size(BankSelection), (slots + 2) * rank * 5 * 512 * 4);
            assert_eq!(size(BankHidden), (slots + 2) * rank * 6144);
            assert_eq!(size(StageKv), slots * (15 + dsa) * 64 * 1152);
            assert_eq!(size(StageKeys), slots * dsa * 67 * 256);
            assert_eq!(size(StagePooled), slots * dsa * 16 * 256);
            assert_eq!(size(StageSelection), slots * rank * 5 * 64 * 2048);
            assert_eq!(size(StageHidden), slots * rank * 64 * 6144);
            assert_eq!(size(IndexScores), 64 * (ctx / 4) * 4);
            assert_eq!(size(IndexSelection), (1 - rank) * 64 * 2048);
            assert_eq!(size(DraftGatherKv), slots * rank * 2048 * 1152);
            assert_eq!(size(DraftBlockKv), slots * rank * 5 * 6 * 1152);
            assert_eq!(size(EngramRows), slots * 64 * 1536 * 2);
            assert_eq!(size(EngramMask), slots * 64);
            assert_eq!(size(PageIds), slots * (ctx / 64) * 4);
            let mut end = 0;
            for r in &layout.ranks[rank].regions {
                assert!(r.offset >= end && r.offset % 256 == 0);
                end = r.offset + r.bytes;
            }
            assert_eq!(layout.device_bytes()[rank], end.next_multiple_of(256));
        }
        let mut available = layout.device_bytes();
        available[1] -= 1;
        assert!(matches!(
            CacheStore::new(layout, available),
            Err(CacheError::DeviceBudget { rank: 1, .. })
        ));
        let layout = CacheLayout::new(ctx, slots, 0, 1).unwrap();
        let available = layout.device_bytes();
        let mut store = CacheStore::new(layout, available).unwrap();
        let mut io = Cpu::default();
        for _ in 0..slots {
            store.open(&mut io, 0, &[]).unwrap();
        }
        assert_eq!(store.open(&mut io, 0, &[]), Err(CacheError::NoSlot));
    }
    assert_eq!(
        DSA_LAYERS
            .iter()
            .copied()
            .filter(|&l| l >= 22)
            .collect::<Vec<_>>(),
        [25, 29, 33, 37, 41]
    );
    assert_eq!(DFLY_LAYERS, [25, 29, 33, 37, 41]);
    assert!(CacheLayout::new(262_144, 6, 0, 1).is_err());
    assert!(matches!(
        CacheLayout::new(1_048_576, 1, usize::MAX, 1),
        Err(CacheError::Overflow)
    ));
    assert!(matches!(
        CacheLayout::new(16_384, 16, usize::MAX / 2, 6),
        Err(CacheError::Overflow)
    ));
}

#[test]
fn profile_allocations_cover_every_prefill_chunk_from_512_through_3072() {
    // Exact aligned arenas, no retained prefix banks. Budgets passed to CacheStore
    // are the remaining bytes after the caller's target, DFly and compute allocations.
    for (ctx, slots, at_512, at_3072) in [
        (
            262_144,
            5,
            [11_414_969_344, 8_272_691_968],
            [12_483_710_464, 9_508_222_208],
        ),
        (
            1_048_576,
            1,
            [9_488_018_432, 6_946_121_472],
            [12_256_097_792, 9_743_364_352],
        ),
        (
            16_384,
            16,
            [2_633_695_232, 2_143_727_616],
            [3_936_591_872, 3_991_883_776],
        ),
    ] {
        assert_eq!(
            CacheLayout::new(ctx, slots, 0, 512).unwrap().device_bytes(),
            at_512
        );
        let mut previous = at_512;
        for rows in 512..=3072 {
            let layout = CacheLayout::new(ctx, slots, 0, rows).unwrap();
            let bytes = layout.device_bytes();
            for rank in 0..2 {
                assert!((previous[rank]..=at_3072[rank]).contains(&bytes[rank]));
                let scores = layout.region(rank, IndexScores).unwrap();
                assert_eq!((scores.owners, scores.layers, scores.rows), (1, 1, rows));
                assert_eq!(scores.row_bytes, (ctx / GROUP * size_of::<f32>()) as u64);
                let last = layout.span(rank, IndexScores, 0, 0, rows - 1, 1).unwrap();
                assert_eq!(last.offset + last.bytes, scores.offset + scores.bytes);
                assert!(layout.span(rank, IndexScores, 1, 0, 0, 1).is_none());
            }
            previous = bytes;
        }
        assert_eq!(previous, at_3072);
        let layout = CacheLayout::new(ctx, slots, 0, 3072).unwrap();
        for rank in 0..2 {
            let mut available = at_3072;
            available[rank] -= 1;
            assert!(matches!(
                CacheStore::new(layout.clone(), available),
                Err(CacheError::DeviceBudget { rank: r, required, available: a })
                    if r == rank && required == at_3072[rank] && a == available[rank]
            ));
        }
        assert!(CacheStore::new(layout, at_3072).is_ok());
    }
}

#[test]
fn rank_scratch_reuse_preserves_two_outstanding_dfly_selections() {
    let layout = CacheLayout::new(262_144, 5, 1, 3072).unwrap();
    let budget = layout.device_bytes();
    let mut cache = CacheStore::new(layout, budget).unwrap();
    let mut io = Cpu::default();
    let ids = inputs(SELECTED_GROUPS * GROUP, 91);
    let (left, _) = cache.open(&mut io, 0, &ids).unwrap();
    prefill(&mut cache, &mut io, left, &ids);
    cache.retain(&mut io, left).unwrap();
    let (right, cut) = cache.open(&mut io, 0, &ids).unwrap();
    assert_eq!(cut, ids.len());
    let (filling, cut) = cache.open(&mut io, 0, &ids).unwrap();
    assert_eq!(cut, ids.len());

    let left_rows = [11, 12, 13, 14, 15, 16];
    let right_rows = [81, 82, 83, 84, 85, 86];
    let a = cache
        .begin_verify(&mut io, left, left_rows[0], &left_rows[1..])
        .unwrap();
    let b = cache
        .begin_verify(&mut io, right, right_rows[0], &right_rows[1..])
        .unwrap();
    let full = cache
        .begin_prefill(&mut io, filling, &inputs(3072, 613))
        .unwrap();
    let p = cache.target(a).unwrap();
    let q = cache.target(b).unwrap();
    let prefill = cache.target(full).unwrap();
    for (rank, first, last) in [(0, 0, 21), (1, 25, 41)] {
        let scratch = p.index_scores(first).unwrap();
        assert_eq!(scratch.rank, rank);
        assert_eq!(scratch.bytes, (VERIFY_ROWS * (262_144 / GROUP) * 4) as u64);
        assert_eq!(q.index_scores(last), Some(scratch));
        let larger = prefill.index_scores(first).unwrap();
        assert_eq!(larger.offset, scratch.offset);
        assert_eq!(larger.bytes, 3072 * 262_144);
    }
    assert!(p.index_scores(2).is_none() && p.index_scores(42).is_none());
    assert_eq!(p.write_selection(0), q.write_selection(21));
    assert!(cache.layout().span(1, IndexSelection, 0, 0, 0, 1).is_none());
    let mut protected = Vec::new();
    for plan in [&p, &q, &prefill] {
        for (i, &layer) in DFLY_LAYERS.iter().enumerate() {
            let staged = plan.write_selection(layer).unwrap();
            assert_eq!(staged.bytes, (plan.rows().len() * SELECTION_BYTES) as u64);
            protected.push(staged);
            protected.push(plan.past().draft_selection(i).unwrap());
        }
    }
    protected.sort_by_key(|s| s.offset);
    assert!(protected.iter().all(|s| s.rank == 1));
    assert!(
        protected
            .windows(2)
            .all(|pair| pair[0].offset + pair[0].bytes <= pair[1].offset)
    );

    execute_target(&cache, &mut io, a);
    execute_target(&cache, &mut io, b);
    // The next prefill uses the entire rank scratch while both six-row results await
    // a decision. Touch the rows each verifier will commit and the last prefill row.
    for &layer in &DSA_LAYERS {
        io.write(prefill.index_scores(layer).unwrap(), layer as u64);
        let selected = prefill.write_selection(layer).unwrap();
        for i in [1, VERIFY_ROWS - 1, prefill.rows().len() - 1] {
            io.write(row(selected, i, SELECTION_BYTES), layer as u64);
        }
    }
    assert_eq!(
        cache.cancel(filling).unwrap(),
        Cancellation::AwaitCompletion(full)
    );
    cache.discard(full).unwrap();
    cache
        .finish(
            &mut io,
            b,
            Decision::Verify {
                accepted_drafts: 5,
                next_anchor: 87,
            },
        )
        .unwrap();
    let drafting = cache.begin_draft(right).unwrap();
    cache
        .finish(
            &mut io,
            a,
            Decision::Verify {
                accepted_drafts: 1,
                next_anchor: 391,
            },
        )
        .unwrap();
    let right_hidden = ids
        .iter()
        .chain(&right_rows)
        .enumerate()
        .fold(EMPTY_HIDDEN, |h, (i, &id)| absorb(h, id, i as u32));
    for (i, &layer) in DFLY_LAYERS.iter().enumerate() {
        assert_eq!(
            io.read(cache.draft(drafting).unwrap().draft_selection(i).unwrap()),
            selection(right_hidden, layer, ids.len() + VERIFY_ROWS - 1),
        );
    }
    cache.discard(drafting).unwrap();
    check_slot(&cache, &io, left, 0, &[&ids[..], &left_rows[..2]].concat());
    check_slot(&cache, &io, right, 0, &[&ids[..], &right_rows].concat());
    let (restored, cut) = cache.open(&mut io, 0, &ids).unwrap();
    assert_eq!((restored.index(), cut), (filling.index(), ids.len()));
    check_slot(&cache, &io, restored, 0, &ids);
}

#[test]
fn all_six_decisions_across_swa_wrap_and_partial_index_groups() {
    let mut store = store(1024, 2, 1, 257);
    let mut io = Cpu::default();
    let origin = 43;
    let (parent, _) = store.open(&mut io, origin, &[]).unwrap();
    let mut base = inputs(511, 31);
    prefill(&mut store, &mut io, parent, &base);
    for past in 511..=515 {
        if base.len() < past {
            let token = 200 + past as u32;
            prefill(&mut store, &mut io, parent, &[token]);
            base.push(token);
        }
        for accepted in 0..=5 {
            let slot = store.fork(&mut io, parent).unwrap();
            let block = [710, 711, 712, 713, 714, 715];
            let t = store
                .begin_verify(&mut io, slot, block[0], &block[1..])
                .unwrap();
            let plan = store.target(t).unwrap();
            assert_eq!(
                plan.rows()[0].ngram,
                Ngram([710, base[past - 1], base[past - 2]])
            );
            assert_eq!(plan.rows()[1].ngram, Ngram([711, 710, base[past - 1]]));
            assert_eq!(plan.rows()[5].ngram, Ngram([715, 714, 713]));
            for q in 0..VERIFY_ROWS {
                let p = past + q;
                assert_eq!(
                    plan.rows()[q].position,
                    Position {
                        relative: p,
                        absolute: origin + p as u32
                    }
                );
                let floor = (p + 1).saturating_sub(WINDOW);
                assert!(plan.causal_kv(2, q, floor).is_some());
                if floor > 0 {
                    assert!(plan.causal_kv(2, q, floor - 1).is_none());
                }
                assert!(plan.causal_kv(2, q, p + 1).is_none());
                assert!(plan.score_key(25, q, p / GROUP).is_none());
                assert!(plan.score_key(25, q, p / GROUP - 1).is_some());
            }
            execute_target(&store, &mut io, t);
            // The row later queries will evict is still readable by query zero.
            let p0 = past + 1 - WINDOW;
            let before = store.committed(parent).unwrap().kv(2, p0).unwrap();
            assert_eq!(
                io.read(store.target(t).unwrap().causal_kv(2, 0, p0).unwrap()),
                io.read(before)
            );
            let next = 98_700 + accepted as u32;
            let done = store
                .finish(
                    &mut io,
                    t,
                    Decision::Verify {
                        accepted_drafts: accepted,
                        next_anchor: next,
                    },
                )
                .unwrap();
            assert_eq!(
                done,
                Commit {
                    consumed: accepted + 1,
                    end: past + accepted + 1,
                    pending_anchor: Some(next)
                }
            );
            let mut expected = base.clone();
            expected.extend(&block[..=accepted]);
            check_slot(&store, &io, slot, origin, &expected);
            assert_eq!(store.committed(slot).unwrap().pending_anchor(), Some(next));
            assert!(store.begin_verify(&mut io, slot, block[0], &[]).is_err());
            let t = store.begin_verify(&mut io, slot, next, &[]).unwrap();
            execute_target(&store, &mut io, t);
            store
                .finish(
                    &mut io,
                    t,
                    Decision::Verify {
                        accepted_drafts: 0,
                        next_anchor: 37,
                    },
                )
                .unwrap();
            expected.push(next);
            check_slot(&store, &io, slot, origin, &expected);
            store.cancel(slot).unwrap();
        }
        check_slot(&store, &io, parent, origin, &base);
    }
}

#[test]
fn exact_cuts_divergent_siblings_and_unconsumed_bonus() {
    let mut store = store(4096, 3, 2, 600);
    let mut io = Cpu::default();
    let origin = 13;
    let ids = inputs(2120, 17);
    let (trunk, _) = store.open(&mut io, origin, &ids).unwrap();
    prefill(&mut store, &mut io, trunk, &ids[..1984]);
    store.retain(&mut io, trunk).unwrap();
    prefill(&mut store, &mut io, trunk, &ids[1984..2047]);
    assert!(store.retain(&mut io, trunk).is_err());
    let rejected: [u32; 5] = [771, 772, 773, 774, 775];
    let ticket = store
        .begin_verify(&mut io, trunk, ids[2047], &rejected)
        .unwrap();
    execute_target(&store, &mut io, ticket);
    assert_eq!(store.retain(&mut io, trunk), Err(CacheError::Busy));
    store
        .finish(
            &mut io,
            ticket,
            Decision::Verify {
                accepted_drafts: 0,
                next_anchor: 996,
            },
        )
        .unwrap();
    store.retain(&mut io, trunk).unwrap();
    let (left, cut) = store.open(&mut io, origin, &ids[..2048]).unwrap();
    assert_eq!(cut, 2048);
    check_slot(&store, &io, left, origin, &ids[..cut]);
    assert_eq!(store.committed(trunk).unwrap().pending_anchor(), Some(996));
    assert_eq!(store.committed(left).unwrap().pending_anchor(), None);
    let (right, cut) = store.open(&mut io, origin, &ids).unwrap();
    assert_eq!(cut, 2048);
    assert_eq!(
        store.committed(left).unwrap().kv(25, 177),
        store.committed(right).unwrap().kv(25, 177)
    );
    assert_ne!(
        store.committed(left).unwrap().kv(24, 2022),
        store.committed(right).unwrap().kv(24, 2022)
    );
    let mut left_ids = ids[..cut].to_vec();
    let mut right_ids = left_ids.clone();
    for (slot, actual, accepted, a) in [
        (left, &mut left_ids, 1, 81),
        (right, &mut right_ids, 5, 601),
    ] {
        let block = [a, a + 1, a + 2, a + 3, a + 4, a + 5];
        let t = store.begin_verify(&mut io, slot, a, &block[1..]).unwrap();
        execute_target(&store, &mut io, t);
        store
            .finish(
                &mut io,
                t,
                Decision::Verify {
                    accepted_drafts: accepted,
                    next_anchor: 19,
                },
            )
            .unwrap();
        actual.extend(&block[..=accepted]);
        check_slot(&store, &io, slot, origin, actual);
        let state = store.committed(slot).unwrap();
        let g = ((state.len() - 1) / GROUP) as i32;
        assert_eq!(state.selected_tokens(g), Some(g as usize * 4..actual.len()));
        assert!(state.selected_tokens(-1).is_none() && state.selected_tokens(g + 1).is_none());
    }
    assert_ne!(
        store.committed(left).unwrap().kv(25, cut),
        store.committed(right).unwrap().kv(25, cut)
    );
    check_slot(&store, &io, left, origin, &left_ids);
    check_slot(&store, &io, trunk, origin, &ids[..cut]);
    store.cancel(right).unwrap();
    store.cancel(left).unwrap();
    // One mismatching token inside the deeper cut must fall back to the earlier one.
    let mut other = ids.clone();
    other[2047] = 89_000;
    let (s, cut) = store.open(&mut io, origin, &other).unwrap();
    assert_eq!(cut, 1984);
    check_slot(&store, &io, s, origin, &other[..cut]);
    store.cancel(s).unwrap();
    let (s, cut) = store.open(&mut io, origin + 1, &ids).unwrap();
    assert_eq!(cut, 0);
    check_slot(&store, &io, s, origin + 1, &[]);
}

#[test]
fn cancellation_requires_the_matching_fence_and_partial_copy_failure_retires_only_its_slot() {
    let mut store = store(1024, 1, 1, 73);
    let mut io = Cpu::default();
    let ids = inputs(64, 203);
    let (first, _) = store.open(&mut io, 0, &[]).unwrap();
    prefill(&mut store, &mut io, first, &ids);
    store.retain(&mut io, first).unwrap();

    let old = store
        .begin_verify(&mut io, first, 7, &[8, 9, 10, 11, 12])
        .unwrap();
    execute_target(&store, &mut io, old);
    store.discard(old).unwrap();
    check_slot(&store, &io, first, 0, &ids);
    let running = store.begin_verify(&mut io, first, 31, &[32]).unwrap();
    execute_target(&store, &mut io, running);
    assert_eq!(
        store.cancel(first).unwrap(),
        Cancellation::AwaitCompletion(running)
    );
    assert_eq!(store.discard(old), Err(CacheError::StaleTicket));
    assert_eq!(store.open(&mut io, 0, &[]), Err(CacheError::NoSlot));
    assert_eq!(
        store.cancel(first).unwrap(),
        Cancellation::AwaitCompletion(running)
    );
    assert!(matches!(store.target(running), Err(CacheError::Cancelled)));
    assert_eq!(
        store.finish(
            &mut io,
            running,
            Decision::Verify {
                accepted_drafts: 1,
                next_anchor: 13
            }
        ),
        Err(CacheError::Cancelled)
    );
    let (second, cut) = store.open(&mut io, 0, &ids).unwrap();
    assert_eq!(cut, 64);
    assert_eq!(second.index(), first.index());
    assert_ne!(second, first);
    assert_eq!(store.discard(running), Err(CacheError::StaleSlot));
    check_slot(&store, &io, second, 0, &ids);

    let f = store
        .begin_verify(&mut io, second, 7, &[8, 9, 10, 11, 12])
        .unwrap();
    execute_target(&store, &mut io, f);
    assert!(
        store
            .finish(
                &mut io,
                f,
                Decision::Verify {
                    accepted_drafts: 6,
                    next_anchor: 70
                }
            )
            .is_err()
    );
    assert!(store.target(f).is_ok());
    let before = store.free_pages();
    io.fail_after = Some(14);
    assert!(matches!(
        store.finish(
            &mut io,
            f,
            Decision::Verify {
                accepted_drafts: 4,
                next_anchor: 70
            }
        ),
        Err(CacheError::Copy(_))
    ));
    assert!(matches!(
        store.committed(second),
        Err(CacheError::StaleSlot)
    ));
    assert_eq!(store.free_pages(), before);
    let (third, cut) = store.open(&mut io, 0, &ids).unwrap();
    assert_eq!(cut, 64);
    check_slot(&store, &io, third, 0, &ids);
    let pending = store.begin_verify(&mut io, third, 91, &[93]).unwrap();
    store.cancel(third).unwrap();
    store.discard(pending).unwrap();
    let (fresh, cut) = store.open(&mut io, 0, &[333]).unwrap();
    assert_eq!(cut, 0);
    check_slot(&store, &io, fresh, 0, &[]);
    assert!(matches!(store.target(pending), Err(CacheError::StaleSlot)));
}

struct DeviceAudit {
    budget: [u64; 2],
    last_bytes: u64,
    // Only sentinel rows are materialized in the million-token and page-pressure cases.
    memory: Cpu,
}

impl CacheIo for DeviceAudit {
    fn copy(&mut self, ops: &[CopyOp]) -> std::result::Result<(), String> {
        self.last_bytes = 0;
        for op in ops {
            for s in [op.src, op.dst] {
                assert!(s.offset + s.bytes <= self.budget[s.rank]);
            }
            self.last_bytes += op.src.bytes;
        }
        self.memory.copy(ops)
    }
}

fn marker(position: usize, token: u32) -> u64 {
    (position as u64) << 32 | u64::from(token)
}

fn append_marked(store: &mut CacheStore, io: &mut DeviceAudit, slot: Slot, ids: &[u32]) {
    for chunk in ids.chunks(store.layout.prefill_rows) {
        let t = store.begin_prefill(io, slot, chunk).unwrap();
        let plan = store.target(t).unwrap();
        let last = plan.rows().len() - 1;
        let r = plan.rows()[last];
        let mark = marker(r.position.relative, r.token);
        for layer in [0, 2, 41] {
            io.memory
                .write(row(plan.write_kv(layer).unwrap(), last, KV_BYTES), mark);
        }
        io.memory
            .write(row(plan.write_hidden(), last, HIDDEN_BYTES), mark);
        store.finish(io, t, Decision::Prefill).unwrap();
    }
}

#[test]
fn long_shared_pages_survive_lru_eviction_and_fork_pressure() {
    let ctx = 131_072;
    let cut = 65_600; // crosses both a leaf and a 1,024-page radix branch
    let mut store = store(ctx, 2, 2, 2048);
    let mut io = DeviceAudit {
        budget: store.layout().device_bytes(),
        last_bytes: 0,
        memory: Cpu::default(),
    };
    let obsolete_ids = inputs(ctx, 7);
    let (obsolete, _) = store.open(&mut io, 0, &[]).unwrap();
    append_marked(&mut store, &mut io, obsolete, &obsolete_ids);
    store.retain(&mut io, obsolete).unwrap();
    store.cancel(obsolete).unwrap();
    let trunk_ids = inputs(ctx, 31);
    let (trunk, miss) = store.open(&mut io, 0, &trunk_ids).unwrap();
    assert_eq!(miss, 0);
    append_marked(&mut store, &mut io, trunk, &trunk_ids[..cut]);
    store.retain(&mut io, trunk).unwrap();
    let pages_before = store.free_pages();
    let (sibling, got) = store.open(&mut io, 0, &trunk_ids).unwrap();
    assert_eq!(got, cut);
    assert_eq!(pages_before, store.free_pages());
    assert!(
        io.last_bytes
            <= (30 * WINDOW * KV_BYTES + 12 * 3 * INDEX_BYTES + 5 * SELECTION_BYTES + HIDDEN_BYTES)
                as u64
    );
    let t = store.committed(trunk).unwrap();
    let s = store.committed(sibling).unwrap();
    for p in [0, 31, 32, 1023, 1024] {
        let mut a = [u32::MAX];
        let mut b = [u32::MAX];
        t.page_ids(p, &mut a).unwrap();
        s.page_ids(p, &mut b).unwrap();
        assert_eq!(a, b);
    }
    assert_eq!(t.kv(0, cut - 1), s.kv(0, cut - 1));
    assert_ne!(t.kv(2, cut - 1), s.kv(2, cut - 1));
    assert_eq!(
        io.memory.read(s.kv(2, cut - 1).unwrap()),
        marker(cut - 1, trunk_ids[cut - 1])
    );
    let sibling_tail = inputs(ctx - cut, 135);
    append_marked(&mut store, &mut io, trunk, &trunk_ids[cut..]);
    append_marked(&mut store, &mut io, sibling, &sibling_tail);
    assert_eq!(store.retained(), 1);
    assert_eq!(store.free_pages(), cut / PAGE);
    let t = store.committed(trunk).unwrap();
    let s = store.committed(sibling).unwrap();
    for layer in [0, 41] {
        assert_eq!(t.kv(layer, cut - 1), s.kv(layer, cut - 1));
        assert_eq!(
            io.memory.read(t.kv(layer, cut - 1).unwrap()),
            marker(cut - 1, trunk_ids[cut - 1])
        );
        assert_ne!(t.kv(layer, ctx - 1), s.kv(layer, ctx - 1));
        assert_eq!(
            io.memory.read(t.kv(layer, ctx - 1).unwrap()),
            marker(ctx - 1, trunk_ids[ctx - 1])
        );
        assert_eq!(
            io.memory.read(s.kv(layer, ctx - 1).unwrap()),
            marker(ctx - 1, *sibling_tail.last().unwrap())
        );
    }
    store.cancel(trunk).unwrap();
    store.cancel(sibling).unwrap();
    let (s, miss) = store.open(&mut io, 0, &obsolete_ids).unwrap();
    assert_eq!(miss, 0);
    store.cancel(s).unwrap();
    let (s, hit) = store.open(&mut io, 0, &trunk_ids).unwrap();
    assert_eq!(hit, cut);
    let tail = [8, 91, 31, 72, 88, 90, 19];
    append_marked(&mut store, &mut io, s, &tail);
    let free = store.free_pages();
    let fork = store.fork(&mut io, s).unwrap();
    assert_eq!(store.free_pages(), free - 1);
    let banks = 30 * WINDOW * KV_BYTES + 12 * 3 * INDEX_BYTES + 5 * SELECTION_BYTES + HIDDEN_BYTES;
    assert_eq!(
        io.last_bytes,
        (banks + 12 * (tail.len() * KV_BYTES + INDEX_BYTES)) as u64
    );
    let parent = store.committed(s).unwrap();
    let child = store.committed(fork).unwrap();
    assert_eq!(parent.kv(0, cut - 1), child.kv(0, cut - 1));
    assert_ne!(parent.kv(0, cut), child.kv(0, cut));
    assert_eq!(
        io.memory.read(child.kv(41, cut + 6).unwrap()),
        marker(cut + 6, 19)
    );
}

#[test]
fn one_million_token_boundary_has_no_phantom_bonus_row() {
    let rows = 3072;
    let layout = CacheLayout::new(MODEL_CONTEXT, 1, 0, rows).unwrap();
    let budget = layout.device_bytes();
    let mut cache = CacheStore::new(layout, budget).unwrap();
    let mut io = DeviceAudit {
        budget,
        last_bytes: 0,
        memory: Cpu::default(),
    };
    let (s, _) = cache.open(&mut io, 0, &[]).unwrap();
    let ids = inputs(MODEL_CONTEXT, 61);
    let start = MODEL_CONTEXT - rows;
    append_marked(&mut cache, &mut io, s, &ids[..start]);
    let full = cache.begin_prefill(&mut io, s, &ids[start..]).unwrap();
    let plan = cache.target(full).unwrap();
    assert_eq!(
        plan.rows().last().unwrap().position.relative,
        MODEL_CONTEXT - 1
    );
    for &layer in &DSA_LAYERS {
        let scores = plan.index_scores(layer).unwrap();
        let groups = (plan.past().len() + plan.rows().len()) / GROUP;
        assert_eq!(scores.bytes, (rows * groups * size_of::<f32>()) as u64);
        let arena = cache.layout().region(scores.rank, IndexScores).unwrap();
        assert_eq!((scores.offset, scores.bytes), (arena.offset, arena.bytes));
        let selected = plan.write_selection(layer).unwrap();
        assert_eq!(selected.bytes, (rows * SELECTION_BYTES) as u64);
    }
    assert_eq!(
        cache.begin_prefill(&mut io, s, &[93]),
        Err(CacheError::Busy)
    );
    assert_eq!(cache.open(&mut io, 0, &[]), Err(CacheError::NoSlot));
    cache.discard(full).unwrap();
    assert_eq!(cache.committed(s).unwrap().len(), start);
    append_marked(&mut cache, &mut io, s, &ids[start..MODEL_CONTEXT - 6]);
    assert!(cache.begin_verify(&mut io, s, 11, &[12; 6]).is_err());
    let t = cache.begin_verify(&mut io, s, 11, &[12; 5]).unwrap();
    let p = cache.target(t).unwrap();
    assert_eq!(p.rows()[5].position.absolute, 1_048_575);
    let last = row(p.write_hidden(), 5, HIDDEN_BYTES);
    io.memory.write(last, marker(MODEL_CONTEXT - 1, 12));
    let done = cache
        .finish(
            &mut io,
            t,
            Decision::Verify {
                accepted_drafts: 5,
                next_anchor: 51,
            },
        )
        .unwrap();
    assert_eq!((done.end, done.pending_anchor), (MODEL_CONTEXT, Some(51)));
    assert_eq!(cache.free_pages(), 0);
    assert!(cache.begin_verify(&mut io, s, 51, &[]).is_err());
    let end = cache.committed(s).unwrap();
    assert!(end.kv(41, MODEL_CONTEXT).is_none());
    assert_eq!(
        io.memory.read(end.hidden().unwrap()),
        marker(MODEL_CONTEXT - 1, 12)
    );
    cache.cancel(s).unwrap();
    assert_eq!(cache.free_pages(), MODEL_CONTEXT / PAGE);
    let (s, _) = cache.open(&mut io, MODEL_CONTEXT as u32 - 1, &[]).unwrap();
    assert!(cache.begin_prefill(&mut io, s, &[1, 2]).is_err());
}

#[test]
fn geometry_matches_pinned_checkpoint_config() {
    let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../tests/fixtures/hy4_pinned_headers.json.gz");
    let output = std::process::Command::new("gzip")
        .arg("-dc")
        .arg(fixture)
        .output()
        .unwrap();
    assert!(output.status.success());
    let fixture: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    let source = fixture["config.json"].as_str().unwrap();
    assert_eq!(
        crate::execution_package::sha256(source.as_bytes()).hex(),
        "c88f950d8050be7402a9d969a28fa2af8d09fa46bce04920a3a14ae0dbf4b999"
    );
    let cfg: serde_json::Value = serde_json::from_str(source).unwrap();
    let text = &cfg["text_config"];
    let layers = text["layer_types"].as_array().unwrap();
    assert_eq!(layers.len(), 42);
    assert_eq!(
        layers
            .iter()
            .enumerate()
            .filter(|(_, kind)| *kind == "deepseek_sparse_attention")
            .map(|(i, _)| i)
            .collect::<Vec<_>>(),
        DSA_LAYERS
    );
    assert_eq!(
        layers.iter().filter(|k| *k == "sliding_attention").count(),
        30
    );
    for name in ["dfly_target_kv_layers", "dfly_target_index_layer"] {
        assert_eq!(cfg[name], serde_json::json!(DFLY_LAYERS));
    }
    let n = |key: &str| text[key].as_u64().unwrap() as usize;
    assert_eq!(WINDOW, n("sliding_window"));
    assert_eq!(GROUP, n("compressed_indexer_compress_ratio"));
    assert_eq!(KV_BYTES, 2 * (n("kv_lora_rank") + n("qk_rope_head_dim")));
    assert_eq!(INDEX_BYTES, 2 * n("compressed_indexer_head_dim"));
    assert_eq!(HIDDEN_BYTES, 2 * n("hidden_size"));
    assert_eq!(SELECTED_GROUPS * GROUP, n("index_topk"));
    assert_eq!(
        SELECTED_GROUPS * GROUP,
        cfg["dfly_target_index_topk"].as_u64().unwrap() as usize
    );
    assert_eq!(
        VERIFY_ROWS,
        cfg["speculative_config"]["num_speculative_tokens"]
            .as_u64()
            .unwrap() as usize
            + 1
    );
    assert_eq!(MODEL_CONTEXT, n("max_position_embeddings"));
    assert_eq!(VOCAB as usize, n("vocab_size"));
    assert_eq!(n("engram_max_ngram_size"), 3);
}

#[test]
fn verification_kind_follows_the_ticket_even_when_prefill_rows_match() {
    let mut cache = store(128, 2, 0, VERIFY_ROWS);
    let mut io = Cpu::default();
    let (prompt_slot, _) = cache.open(&mut io, 0, &[]).unwrap();
    prefill(&mut cache, &mut io, prompt_slot, &[7]);
    let verify_slot = cache.fork(&mut io, prompt_slot).unwrap();
    let tokens = [31, 32, 33, 34, 35, 36];
    for len in 1..=VERIFY_ROWS {
        let prompt = cache
            .begin_prefill(&mut io, prompt_slot, &tokens[..len])
            .unwrap();
        let verify = cache
            .begin_verify(&mut io, verify_slot, tokens[0], &tokens[1..len])
            .unwrap();
        let p = cache.target(prompt).unwrap();
        let v = cache.target(verify).unwrap();
        assert_eq!(p.rows(), v.rows());
        assert!(!p.is_verification());
        assert!(v.is_verification());
        if len == VERIFY_ROWS {
            assert_eq!(
                cache.cancel(verify_slot).unwrap(),
                Cancellation::AwaitCompletion(verify)
            );
            assert!(matches!(cache.target(verify), Err(CacheError::Cancelled)));
            assert!(!cache.target(prompt).unwrap().is_verification());
        }
        cache.discard(verify).unwrap();
        cache.discard(prompt).unwrap();
    }
}

#[test]
fn draft_reads_and_rank_handoffs_are_bound_to_the_slot_and_ticket() {
    let mut a = store(128, 1, 0, 1);
    let mut b = store(128, 1, 0, 1);
    let mut io = Cpu::default();
    let (first, _) = a.open(&mut io, 0, &[]).unwrap();
    let (other_store, _) = b.open(&mut io, 0, &[]).unwrap();
    assert_eq!(
        a.begin_draft(first),
        Err(CacheError::Invalid("DFly requires a target prefix"))
    );
    assert!(matches!(
        a.committed(other_store),
        Err(CacheError::StaleSlot)
    ));
    let t = a.begin_prefill(&mut io, first, &[15]).unwrap();
    let plan = a.target(t).unwrap();
    assert_eq!(plan.ticket(), t);
    assert_eq!(plan.slot_index(), first.index());
    assert_eq!(plan.past().slot_index(), first.index());
    assert_eq!(plan.layout().clone(), *a.layout());
    assert_eq!(plan.rows()[0].token, 15);
    assert!(matches!(b.target(t), Err(CacheError::StaleSlot)));
    execute_target(&a, &mut io, t);
    a.finish(&mut io, t, Decision::Prefill).unwrap();
    let draft = a.begin_draft(first).unwrap();
    assert_ne!(t, draft);
    let view = a.draft(draft).unwrap();
    assert_eq!(view.slot_index(), first.index());
    assert_eq!(view.layout(), a.layout());
    assert_eq!(io.read(view.hidden().unwrap()), absorb(EMPTY_HIDDEN, 15, 0));
    assert!(a.target(draft).is_err() && a.draft(t).is_err());
    assert_eq!(
        a.begin_verify(&mut io, first, 1, &[2]),
        Err(CacheError::Busy)
    );
    a.discard(draft).unwrap();
    check_slot(&a, &io, first, 0, &[15]);
    let pending = a.begin_draft(first).unwrap();
    assert_eq!(
        a.cancel(first).unwrap(),
        Cancellation::AwaitCompletion(pending)
    );
    assert_eq!(a.open(&mut io, 0, &[]), Err(CacheError::NoSlot));
    assert_eq!(a.discard(draft), Err(CacheError::StaleTicket));
    assert!(matches!(a.draft(pending), Err(CacheError::Cancelled)));
    a.discard(pending).unwrap();
    let (next, _) = a.open(&mut io, 0, &[]).unwrap();
    assert_eq!(next.index(), first.index());
    check_slot(&a, &io, next, 0, &[]);
}

fn selected_ids(layer: usize, position: usize, token: u32) -> [i32; SELECTED_GROUPS] {
    let own = position / GROUP;
    let start = (layer + token as usize) % own.max(1);
    let mut ids = [-1; SELECTED_GROUPS];
    let mut i = 0;
    for g in 0..own {
        if (g + own - start) % own < SELECTED_GROUPS - 1 {
            ids[i] = g as i32;
            i += 1;
        }
    }
    ids[i] = own as i32;
    ids
}

#[test]
fn draft_reads_all_five_selected_group_lists_from_the_accepted_query_after_a_prefix_hit() {
    let mut store = store(4096, 2, 1, 256);
    let mut io = Cpu::default();
    let mut ids = inputs(2110, 714);
    let (slot, _) = store.open(&mut io, 0, &ids).unwrap();
    prefill(&mut store, &mut io, slot, &ids);
    let block = [15, 11, 60, 22, 413, 7];
    let t = store
        .begin_verify(&mut io, slot, block[0], &block[1..])
        .unwrap();
    execute_target(&store, &mut io, t);
    let p = store.target(t).unwrap();
    for &layer in &DFLY_LAYERS {
        let span = p.write_selection(layer).unwrap();
        for (q, r) in p.rows().iter().enumerate() {
            let dst = row(span, q, SELECTION_BYTES);
            for (i, id) in selected_ids(layer, r.position.relative, r.token)
                .into_iter()
                .enumerate()
            {
                io.words[dst.rank].insert(dst.offset + (4 * i) as u64, id as u32 as u64);
            }
        }
    }
    // The last verifier query scores the group that was incomplete before this launch.
    let first = p.pool_start().relative;
    assert_eq!(first, 2108);
    let key_span = p.score_key(25, 5, first / GROUP).unwrap();
    let mut h = EMPTY_HIDDEN;
    let raw: Vec<_> = ids
        .iter()
        .chain(&block)
        .enumerate()
        .map(|(i, &id)| {
            h = absorb(h, id, i as u32);
            key(h, 25)
        })
        .collect();
    assert_eq!(
        io.read(key_span),
        pool(raw[first..first + GROUP].try_into().unwrap(), first as u32)
    );
    store
        .finish(
            &mut io,
            t,
            Decision::Verify {
                accepted_drafts: 1,
                next_anchor: 91,
            },
        )
        .unwrap();
    ids.extend(&block[..2]);
    store.retain(&mut io, slot).unwrap();
    let (fork, hit) = store.open(&mut io, 0, &ids).unwrap();
    assert_eq!(hit, 2112);
    let read = store.begin_draft(fork).unwrap();
    let c = store.draft(read).unwrap();
    for (d, &layer) in DFLY_LAYERS.iter().enumerate() {
        let span = c.draft_selection(d).unwrap();
        let actual: [i32; SELECTED_GROUPS] = std::array::from_fn(|i| {
            io.words[span.rank][&(span.offset + (4 * i) as u64)] as u32 as i32
        });
        assert_eq!(actual, selected_ids(layer, 2111, 11));
        assert_ne!(actual, selected_ids(layer, 2115, 7));
        let visible: Vec<_> = actual
            .into_iter()
            .flat_map(|g| c.selected_tokens(g).unwrap())
            .collect();
        assert_eq!(visible.len(), 2048);
        assert_eq!(visible.last(), Some(&2111));
        for position in visible {
            assert_eq!(c.draft_kv(d, position), c.kv(layer, position));
        }
    }
    store.discard(read).unwrap();
}

#[test]
fn all_slots_can_commit_the_full_independent_context_in_both_multiuser_profiles() {
    for (ctx, slots) in [(262_144, 5), (16_384, 16)] {
        let layout = CacheLayout::new(ctx, slots, 0, 2048).unwrap();
        let budget = layout.device_bytes();
        let mut store = CacheStore::new(layout, budget).unwrap();
        let mut io = DeviceAudit {
            budget,
            last_bytes: 0,
            memory: Cpu::default(),
        };
        let mut active = Vec::new();
        let mut last_pages = std::collections::BTreeSet::new();
        for seed in 0..slots {
            let ids = inputs(ctx, seed as u32);
            let (s, _) = store.open(&mut io, 0, &[]).unwrap();
            append_marked(&mut store, &mut io, s, &ids);
            let mut id = [u32::MAX];
            let c = store.committed(s).unwrap();
            c.page_ids(ctx / PAGE - 1, &mut id).unwrap();
            assert!(last_pages.insert(id[0]));
            assert_eq!(
                io.memory.read(c.kv(41, ctx - 1).unwrap()),
                marker(ctx - 1, ids[ctx - 1])
            );
            assert!(store.begin_prefill(&mut io, s, &[1]).is_err());
            active.push(s);
        }
        assert_eq!(store.free_pages(), 0);
        assert_eq!(store.open(&mut io, 0, &[]), Err(CacheError::NoSlot));
        for (i, s) in active.into_iter().enumerate() {
            assert_eq!(store.cancel(s).unwrap(), Cancellation::Released);
            assert_eq!(store.free_pages(), (i + 1) * (ctx / PAGE));
        }
    }
}

#[test]
fn short_prime_and_warm_prompts_restore_their_exact_common_cut() {
    for (prompt_len, cut) in [(32, 18), (52, 18), (52, 25)] {
        let mut store = store(128, 3, 2, 64);
        let mut io = DeviceAudit {
            budget: store.layout().device_bytes(),
            last_bytes: 0,
            memory: Cpu::default(),
        };
        let origin = 7;
        let prime = inputs(prompt_len, 31);
        let mut warm = prime[..cut].to_vec();
        warm.extend(inputs(prompt_len - cut, 51));

        let (source, _) = store.open(&mut io, origin, &prime).unwrap();
        prefill(&mut store, &mut io.memory, source, &prime[..cut]);
        let free = store.free_pages();
        store.retain(&mut io, source).unwrap();
        assert_eq!(store.free_pages(), free - 1);
        let copy_bytes = (42 * cut * KV_BYTES
            + 12 * (cut / GROUP + cut % GROUP) * INDEX_BYTES
            + 5 * SELECTION_BYTES
            + HIDDEN_BYTES) as u64;
        assert_eq!(io.last_bytes, copy_bytes);
        prefill(&mut store, &mut io.memory, source, &prime[cut..]);
        store.retain(&mut io, source).unwrap();
        assert_eq!(store.retained(), 2);

        let mut wrong = warm.clone();
        wrong[cut - 1] ^= 1;
        for (candidate, at) in [
            (&wrong[..], origin),
            (&warm[..cut - 1], origin),
            (&warm[..], origin + 1),
        ] {
            let (slot, hit) = store.open(&mut io, at, candidate).unwrap();
            assert_eq!(hit, 0);
            store.cancel(slot).unwrap();
        }

        let (branch, hit) = store.open(&mut io, origin, &warm).unwrap();
        assert_eq!(hit, cut);
        assert_eq!(io.last_bytes, copy_bytes);
        check_slot(&store, &io.memory, branch, origin, &prime[..cut]);
        let old = store.committed(source).unwrap();
        let fork = store.committed(branch).unwrap();
        assert_ne!(old.kv(25, 0), fork.kv(25, 0));
        assert_ne!(old.pooled(41, 0), fork.pooled(41, 0));
        let free = store.free_pages();
        store.retain(&mut io, branch).unwrap();
        assert_eq!(store.retained(), 2);
        assert_eq!(store.free_pages(), free);

        let t = store
            .begin_verify(&mut io, branch, warm[cut], &warm[cut + 1..cut + 6])
            .unwrap();
        execute_target(&store, &mut io.memory, t);
        store
            .finish(
                &mut io,
                t,
                Decision::Verify {
                    accepted_drafts: 2,
                    next_anchor: warm[cut + 3],
                },
            )
            .unwrap();
        check_slot(&store, &io.memory, branch, origin, &warm[..cut + 3]);
        check_slot(&store, &io.memory, source, origin, &prime);

        let (again, hit) = store.open(&mut io, origin, &warm).unwrap();
        assert_eq!(hit, cut);
        assert_eq!(store.committed(again).unwrap().pending_anchor(), None);
        check_slot(&store, &io.memory, again, origin, &warm[..cut]);
        store.cancel(again).unwrap();
        let (exact, full) = store.open(&mut io, origin, &prime).unwrap();
        assert_eq!(full, prompt_len);
        check_slot(&store, &io.memory, exact, origin, &prime);
    }
}

#[test]
fn short_snapshot_copy_failure_and_eviction_keep_both_live_tails_intact() {
    let mut store = store(128, 2, 2, 64);
    let mut io = Cpu::default();
    let mut a_ids = inputs(19, 12);
    let mut b_ids = a_ids.clone();
    b_ids[18] ^= 1;
    let (a, _) = store.open(&mut io, 0, &a_ids).unwrap();
    let (b, _) = store.open(&mut io, 0, &b_ids).unwrap();
    prefill(&mut store, &mut io, a, &a_ids);
    prefill(&mut store, &mut io, b, &b_ids);

    io.fail_after = Some(1);
    assert!(matches!(store.retain(&mut io, a), Err(CacheError::Copy(_))));
    assert_eq!((store.free_pages(), store.retained()), (2, 0));
    check_slot(&store, &io, a, 0, &a_ids);
    store.retain(&mut io, a).unwrap();
    store.retain(&mut io, b).unwrap();
    assert_eq!((store.free_pages(), store.retained()), (0, 2));
    store.cancel(a).unwrap();
    store.cancel(b).unwrap();

    io.fail_after = Some(1);
    assert!(matches!(
        store.open(&mut io, 0, &a_ids),
        Err(CacheError::Copy(_))
    ));
    assert_eq!((store.free_pages(), store.retained()), (2, 2));
    let (a, a_hit) = store.open(&mut io, 0, &a_ids).unwrap();
    let (b, b_hit) = store.open(&mut io, 0, &b_ids).unwrap();
    assert_eq!((a_hit, b_hit), (19, 19));
    assert_eq!(store.free_pages(), 0);
    check_slot(&store, &io, a, 0, &a_ids);
    check_slot(&store, &io, b, 0, &b_ids);
    let a_tail = inputs(50, 900);
    let b_tail = inputs(52, 171);
    prefill(&mut store, &mut io, a, &a_tail);
    a_ids.extend(a_tail);
    assert_eq!((store.free_pages(), store.retained()), (0, 1));
    prefill(&mut store, &mut io, b, &b_tail);
    b_ids.extend(b_tail);
    assert_eq!((store.free_pages(), store.retained()), (0, 0));
    check_slot(&store, &io, a, 0, &a_ids);
    check_slot(&store, &io, b, 0, &b_ids);
}
