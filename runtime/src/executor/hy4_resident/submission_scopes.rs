//! Exercise real rank submissions between authenticated short rank-zero and layer-41
//! checkpoints on the driver mock. The fixture checks range attribution, transfers and
//! copy order. The two complete ranks have a separate physical numerical gate.
use super::*;
use std::cell::RefCell;

struct Range<'a> {
    label: (Ticket, usize),
    peers: usize,
    downloads: usize,
    log: &'a RefCell<Vec<((Ticket, usize), Vec<usize>)>>,
}

impl Drop for Range<'_> {
    fn drop(&mut self) {
        assert_eq!(
            self.peers,
            mock::peer_copies().len(),
            "peer transfer included in a rank range"
        );
        self.log
            .borrow_mut()
            .push((self.label, mock::downloads()[self.downloads..].to_vec()));
    }
}

struct CheckedCopies<'a, 'c>(&'a mut ResidentTarget<'c>, usize);

impl CacheIo for CheckedCopies<'_, '_> {
    fn copy(&mut self, ops: &[CopyOp]) -> Result<(), String> {
        let mut want: Vec<_> = ops.iter().map(|op| op.src.rank).collect();
        want.dedup();
        let mut got = Vec::new();
        self.0.copy_scoped(ops, |rank| got.push(rank))?;
        assert_eq!(got, want);
        self.1 += ops.len();
        Ok(())
    }
}

fn with_rank_pair(
    run: impl FnOnce(ResidentTarget<'_>, CacheStore) -> Result<(), String>,
) -> Result<(), String> {
    let last_file = MappedFile::open(Path::new(&env_string("LAST_SLICE")?)).map_err(err)?;
    let last = ReferencePackage::open(
        last_file.bytes(),
        &env_string("LAST_SLICE_SHA256")?,
        Path::new(&env_string("CHECKPOINT")?),
    )
    .map_err(err)?;
    if !matches!(last.manifest().shape,ExecutionShape::Hy4Flash(s) if s.part==Part::Rank1 && s.first_layer==41 && s.last_layer==41)
    {
        return Err(
            "expected the checkpoint-native layer-41 slice and real vocabulary head".into(),
        );
    }
    with_slice(|first, packs, layers| {
        mock::reset();
        cublaslt::mock::reset();
        let a = Context::with_driver(mock::driver(), 0).map_err(err)?;
        let b = Context::with_driver(mock::driver(), 1).map_err(err)?;
        let layout = CacheLayout::new(16384, 16, 0, 6).map_err(err)?;
        let rows = layout.max_stage_rows();
        let mode = checkpoint_gate::mode()?;
        let r0 = Rank::from_source(
            &a,
            0,
            &layout,
            0..layers,
            first,
            packs,
            mode,
            Blas::with_library(&a, cublaslt::mock::library()).map_err(err)?,
        )?;
        let r1 = Rank::from_source(
            &b,
            1,
            &layout,
            41..42,
            &last,
            packs,
            mode,
            Blas::with_library(&b, cublaslt::mock::library()).map_err(err)?,
        )?;
        let target = ResidentTarget {
            startup_sources: None,
            head: Head::new(&r1, rows)?,
            input: Input::new(&a, first.host_tensors().clone(), rows)?,
            ranks: [r0, r1],
            transfer: Transfer::Peer,
            pending: None,
            trace_enabled: false,
            routing: HashMap::new(),
            retired: None,
        };
        let store = CacheStore::new(layout, target.cache_bytes()).map_err(err)?;
        run(target, store)
    })
}

#[test]
#[ignore = "requires native HY4_RESIDENT_SLICE and HY4_RESIDENT_LAST_SLICE, their detached digests and both kernel packs; uses the CUDA mock"]
fn capture_ranges_follow_request_and_rank_for_real_submissions() -> Result<(), String> {
    with_rank_pair(|mut target, mut store| {
        let (left, _) = store.open(&mut target, 0, &[]).map_err(err)?;
        let (right, _) = store.open(&mut target, 0, &[]).map_err(err)?;
        let ta = store.begin_prefill(&mut target, left, &[12]).map_err(err)?;
        let tb = store
            .begin_prefill(&mut target, right, &[29, 41, 58])
            .map_err(err)?;
        let log = RefCell::new(Vec::new());
        let enter = |ticket, rank| Range {
            label: (ticket, rank),
            peers: mock::peer_copies().len(),
            downloads: mock::downloads().len(),
            log: &log,
        };
        let result = target.forward_pair_scoped(
            &store.target(ta).map_err(err)?,
            &store.target(tb).map_err(err)?,
            HeadRows::All,
            enter,
        )?;
        assert_eq!(result.map(|v| v.len()), [VOCAB, 3 * VOCAB]);
        assert_eq!(
            *log.borrow(),
            [
                ((ta, 0), vec![]),
                ((ta, 1), vec![]),
                ((tb, 0), vec![]),
                ((ta, 1), vec![4 * VOCAB]),
                ((tb, 1), vec![3 * 4 * VOCAB])
            ]
        );
        let mut copies = CheckedCopies(&mut target, 0);
        for ticket in [ta, tb] {
            store
                .finish(&mut copies, ticket, Decision::Prefill)
                .map_err(err)?;
        }
        assert!(copies.1 > 2);
        let tc = store.begin_verify(&mut target, left, 7, &[]).map_err(err)?;
        log.borrow_mut().clear();
        let out = target.forward_scoped(&store.target(tc).map_err(err)?, HeadRows::Last, enter)?;
        assert_eq!(out.len(), VOCAB);
        assert_eq!(
            *log.borrow(),
            [((tc, 0), vec![]), ((tc, 1), vec![4 * VOCAB])]
        );
        store.discard(tc).map_err(err)?;
        target.drain()
    })
}

fn env_string(key: &str) -> Result<String, String> {
    env::var(format!("HY4_RESIDENT_{key}")).map_err(err)
}

#[test]
#[ignore = "requires the authenticated L0..2/L41 slices and ordered packs; executes both ranks on the CUDA driver mock"]
fn one_m6_ticket_submits_six_q1_operators_and_one_handoff() -> Result<(), String> {
    with_rank_pair(|mut target, mut store| {
        let (slot, _) = store.open(&mut target, 0, &[]).map_err(err)?;
        let pre = store
            .begin_prefill(&mut target, slot, &[120000])
            .map_err(err)?;
        let plan = store.target(pre).map_err(err)?;
        assert!(
            target
                .forward_independent_q1_scoped(&plan, HeadRows::All, |_, _| ())
                .is_err()
        );
        target.forward(&plan, HeadRows::Last)?;
        store
            .finish(&mut target, pre, Decision::Prefill)
            .map_err(err)?;
        let ticket = store
            .begin_verify(&mut target, slot, 220, &[516, 220, 516, 220, 1366])
            .map_err(err)?;
        let plan = store.target(ticket).map_err(err)?;
        assert!(
            target
                .forward_independent_q1_scoped(&plan, HeadRows::Last, |_, _| ())
                .is_err()
        );
        mock::clear_launches();
        let peers = mock::peer_copies().len();
        let mut scopes = Vec::new();
        let logits = target
            .forward_independent_q1_scoped(&plan, HeadRows::All, |t, r| scopes.push((t, r)))?;
        assert_eq!(scopes, [(ticket, 0), (ticket, 1)]);
        assert_eq!(mock::peer_copies().len(), peers + 1);
        assert_eq!(mock::peer_copies()[peers].bytes, 6 * HIDDEN * STREAMS * 2);
        assert_eq!(logits.len(), 6 * VOCAB);
        let records = mock::launches();
        let named = |name: &str| {
            records
                .iter()
                .filter(|l| l.name == name)
                .collect::<Vec<_>>()
        };
        for name in [
            "hy4_ordered_hc",
            "hy4_engram_project",
            "hy4_ordered_bf16",
            "hy4_fidelity_input",
        ] {
            let runs = named(name);
            assert!(!runs.is_empty(), "missing {name}");
            let axis = usize::from(matches!(name, "hy4_ordered_bf16" | "hy4_fidelity_input"));
            assert!(runs.iter().all(|r| r.grid[axis] == 1), "{name}");
        }
        let heads = named("hy4_ordered_fp32_head");
        assert_eq!(heads.len(), 6);
        for r in 0..6 {
            assert_eq!(
                heads[r].arguments[0],
                heads[0].arguments[0] + (4 * r * HIDDEN) as u64
            );
            assert_eq!(heads[r].arguments[1], heads[0].arguments[1]);
            assert_eq!(
                heads[r].arguments[2],
                heads[0].arguments[2] + (4 * r * VOCAB) as u64
            );
        }
        assert!(named("hy4_ordered_fp32_batched_head").is_empty());
        let eager = named("hy4_fidelity_eager");
        assert!(!eager.is_empty());
        for layer in eager.chunks_exact(6) {
            for (q, run) in layer.iter().enumerate() {
                assert_eq!(run.arguments[7..], [1, (q + 2) as u64]);
            }
        }
        let dequants = named("hy4_fp8_dequant_bf16").len();
        assert!(dequants > 0);
        mock::clear_launches();
        target.forward(&plan, HeadRows::All)?;
        let ordinary = mock::launches();
        assert_eq!(
            ordinary
                .iter()
                .filter(|r| r.name == "hy4_fp8_dequant_bf16")
                .count(),
            dequants
        );
        assert!(
            ordinary
                .iter()
                .any(|r| r.name == "hy4_ordered_fp32_batched_head" && r.grid[1] == 6)
        );
        assert!(
            ordinary
                .iter()
                .any(|r| r.name == "hy4_ordered_hc" && r.grid[0] == 6)
        );
        mock::fail_once(mock::Operation::LaunchKernel);
        assert!(
            target
                .forward_independent_q1_scoped(&plan, HeadRows::All, |_, _| ())
                .is_err()
        );
        assert!(target.ranks.iter().all(|r| !r.dev.independent_q1()));
        store.discard(ticket).map_err(err)?;
        assert_eq!(store.committed(slot).map_err(err)?.len(), 1);
        target.drain()
    })
}
