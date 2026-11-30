use super::*;

// vLLM requests layer_id + 1 at layer entry. Here the hook runs after the MLP.
const TARGET_LAYERS: [u32; 5] = [5, 15, 25, 35, 45];
const MEAN_PTX: &[u8] = include_bytes!("../../../kernels/dflash2/hc_mean.ptx");
const MEAN_THREADS: u32 = 256;
fn mean_grid(rows: u32) -> LaunchConfig {
    LaunchConfig::new(
        [HIDDEN_SIZE as u32 / MEAN_THREADS, rows, 1],
        [MEAN_THREADS, 1, 1],
        0,
    )
}

const _: () = assert!(HIDDEN_SIZE == 2560 && HC_STREAMS == 4);

pub(super) struct Taps<'ctx> {
    outputs: BTreeMap<u32, DeviceBuffer<'ctx, u16>>,
    mean: Function<'ctx>,
    ready: Vec<(Request, i64, usize)>,
    saved: Vec<SavedMatrix<'ctx>>,
}

// The private-context allocations and CUDA wrappers contain Rc and stay on
// their rank. Only immutable addresses and a checked lease cross threads.
struct SavedMatrix<'ctx> {
    data: DeviceBuffer<'ctx, u16>,
    ready: SyncEvent<'ctx>,
    live: Arc<Mutex<bool>>,
}

impl Drop for SavedMatrix<'_> {
    fn drop(&mut self) {
        // A bridge read holds this lock through its synchronous peer copies.
        *self.live.lock().unwrap_or_else(|e| e.into_inner()) = false;
    }
}

/// ABI v1 borrows a row-major [rows, taps * HIDDEN_SIZE] BF16 matrix.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct Dflash2TapMatrix {
    pub(crate) data: u64,
    context: usize,
    ready_event: usize,
    rows: i64,
    first_tap: i64,
    tap_count: i64,
}

#[derive(Debug)]
pub(crate) struct Dflash2TapSnapshot {
    layout: Vec<(Request, i64, usize)>,
    matrix: Option<(Dflash2TapMatrix, Arc<Mutex<bool>>)>,
}

impl Dflash2TapSnapshot {
    pub(crate) fn matches(&self, entries: impl IntoIterator<Item = (Request, i64, usize)>) -> bool {
        self.layout.iter().copied().eq(entries)
    }

    pub(crate) fn with_matrix<T>(
        &self,
        read: impl FnOnce(Option<Dflash2TapMatrix>) -> Result<T, String>,
    ) -> Result<T, String> {
        let Some((matrix, live)) = &self.matrix else {
            return read(None);
        };
        let guard = live.lock().map_err(|_| "poisoned DFlash2 tap snapshot")?;
        if !*guard {
            return Err("DFlash2 tap snapshot's executor has closed".into());
        }
        read(Some(*matrix))
    }
}

fn save_taps<'ctx>(
    context: &'ctx Context,
    stream: &Stream<'ctx>,
    outputs: &BTreeMap<u32, DeviceBuffer<'ctx, u16>>,
    layout: &[(Request, i64, usize)],
    rows: usize,
    pool: &mut Vec<SavedMatrix<'ctx>>,
) -> Result<Dflash2TapSnapshot, ExecutorError> {
    if outputs.is_empty() {
        return Ok(Dflash2TapSnapshot {
            layout: layout.to_vec(),
            matrix: None,
        });
    }
    let count = outputs.len();
    let first = TARGET_LAYERS
        .iter()
        .position(|layer| outputs.contains_key(layer));
    let first = first
        .filter(|&i| {
            TARGET_LAYERS
                .get(i..i + count)
                .is_some_and(|expected| expected.iter().eq(outputs.keys()))
        })
        .ok_or_else(|| ExecutorError::InvalidBatch("noncontiguous DFlash2 rank taps".into()))?;
    let needed = rows
        .checked_mul(count * HIDDEN_SIZE)
        .ok_or_else(|| ExecutorError::InvalidBatch("DFlash2 tap snapshot too large".into()))?;
    // Reusing this storage on the same stream is ordered even when the
    // previous consumer cancelled before its producer event completed.
    let free = pool.iter().position(|m| Arc::strong_count(&m.live) == 1);
    let index = free.unwrap_or(pool.len());
    if free.is_none_or(|i| pool[i].data.len() < needed) {
        let matrix = SavedMatrix {
            data: context.allocate(needed)?,
            ready: context.sync_event()?,
            live: Arc::new(Mutex::new(true)),
        };
        if free.is_some() {
            pool[index] = matrix;
        } else {
            pool.push(matrix);
        }
    }
    let saved = &pool[index];
    for (column, src) in outputs.values().enumerate() {
        stream.copy_device_strided(
            src,
            0,
            HIDDEN_SIZE,
            &saved.data,
            column * HIDDEN_SIZE,
            count * HIDDEN_SIZE,
            HIDDEN_SIZE,
            rows,
        )?;
    }
    stream.record_sync_event(&saved.ready)?;
    let matrix = Dflash2TapMatrix {
        data: saved.data.raw_address(),
        context: context.raw_handle(),
        ready_event: saved.ready.raw_handle(),
        rows: rows as i64,
        first_tap: first as i64,
        tap_count: count as i64,
    };
    Ok(Dflash2TapSnapshot {
        layout: layout.to_vec(),
        matrix: Some((matrix, Arc::clone(&saved.live))),
    })
}

impl<'ctx> Layer0Executor<'ctx> {
    /// Enable completed-block HC means for this rank of the Qwen DFlash2 target.
    pub fn enable_dflash2_taps(&mut self) -> Result<(), ExecutorError> {
        if self.dflash2_taps.is_some() {
            return Ok(());
        }
        let mut outputs = BTreeMap::new();
        for &layer in &self.layers {
            if TARGET_LAYERS.contains(&layer) {
                outputs.insert(
                    layer,
                    self.context.allocate(self.max_flat_rows * HIDDEN_SIZE)?,
                );
            }
        }
        if self.mtp_head {
            return Err(ExecutorError::InvalidPackage(
                "DFlash2 taps require a target executor".into(),
            ));
        }
        let mean = self
            .context
            .load_module(MEAN_PTX)?
            .get_function("dflash2_hc_mean")?;
        // Cached graphs from before opt-in lack the two capture nodes per tap.
        self.graphs.clear();
        self.graph_nodes.clear();
        self.dflash2_taps = Some(Box::new(Taps {
            outputs,
            mean,
            ready: Vec::new(),
            saved: Vec::new(),
        }));
        Ok(())
    }

    pub(super) fn capture_dflash2_layer(
        &self,
        taps: &Taps<'ctx>,
        layer: u32,
        tokens: u32,
        batch: u32,
    ) -> Result<(), ExecutorError> {
        let Some(output) = taps.outputs.get(&layer) else {
            return Ok(());
        };
        // Across fused and unfused paths the completed MLP is still a delayed tuple.
        // streams_a is dead until the following layer (or final head) recomputes it.
        self.launch(
            "hc_combine",
            tokens,
            batch,
            1,
            &[
                self.scratch.streams_b.as_arg(),
                self.scratch.pending_block.as_arg(),
                self.scratch.pending_injection.as_arg(),
                self.scratch.ones.as_arg(),
                self.scratch.streams_a.as_arg(),
            ],
        )?;
        self.stream.launch(
            &taps.mean,
            mean_grid(tokens),
            &[self.scratch.streams_a.as_arg(), output.as_arg()],
        )?;
        Ok(())
    }

    pub(super) fn invalidate_dflash2_taps(&mut self) {
        if let Some(taps) = &mut self.dflash2_taps {
            taps.ready.clear();
        }
    }

    pub(super) fn finish_dflash2_taps(&mut self, batch: &[DecodeRequest]) {
        if let Some(taps) = &mut self.dflash2_taps {
            taps.ready.clear();
            taps.ready.extend(batch.iter().map(|item| {
                (
                    item.request,
                    self.slots[item.request.slot_index()].position + 1,
                    item.token_count(),
                )
            }));
        }
    }

    fn check_dflash2_rows(&self, rows: usize) -> Result<(), ExecutorError> {
        let taps = self.dflash2_taps.as_ref().ok_or_else(|| {
            ExecutorError::InvalidBatch("DFlash2 target taps are disabled".into())
        })?;
        let ready: usize = taps.ready.iter().map(|entry| entry.2).sum();
        if rows != ready || rows == 0 {
            return Err(ExecutorError::InvalidBatch(format!(
                "DFlash2 requested {rows} rows; completed step rows {ready}",
            )));
        }
        Ok(())
    }

    /// Save this rank's completed tap rows before the next step overwrites them.
    pub(crate) fn snapshot_dflash2_taps(
        &mut self,
        rows: usize,
    ) -> Result<Dflash2TapSnapshot, ExecutorError> {
        self.check_dflash2_rows(rows)?;
        let taps = self.dflash2_taps.as_mut().unwrap();
        save_taps(
            self.context,
            &self.stream,
            &taps.outputs,
            &taps.ready,
            rows,
            &mut taps.saved,
        )
    }

    /// Read one [rows, 2560] BF16 matrix per local checkpoint tap in flat token order.
    pub fn read_dflash2_taps(&self, rows: usize) -> Result<Vec<(usize, Vec<u16>)>, ExecutorError> {
        self.check_dflash2_rows(rows)?;
        let taps = self.dflash2_taps.as_ref().unwrap();
        self.context.make_current()?;
        taps.outputs
            .iter()
            .map(|(&layer, src)| {
                Ok((
                    layer as usize,
                    read_range(&self.stream, src, 0, rows * HIDDEN_SIZE)?,
                ))
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legacy_bridge_still_appends_and_cancellation_invalidates_both_rank_identities() {
        use crate::dflash2::Dflash2;
        use crate::executor::generate::BatchedRequest;
        use std::process::Command;
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "sm80-dflash2-legacy-{}-{stamp}",
            std::process::id()
        ));
        std::fs::create_dir(&dir).unwrap();
        assert!(
            Command::new("cc")
                .args([
                    "-shared",
                    "-fPIC",
                    concat!(
                        env!("CARGO_MANIFEST_DIR"),
                        "/tests/fixtures/dflash2_legacy.c"
                    ),
                    "-o"
                ])
                .arg(dir.join("libsm80_dflash2.so"))
                .status()
                .unwrap()
                .success()
        );
        let mut model = Dflash2::load(&dir.join("dummy.pt"), 1, 2).unwrap();
        assert!(
            model
                .require_device_handoff()
                .unwrap_err()
                .contains("append_device_v1")
        );
        let first = BatchedRequest {
            rank0: Request {
                slot: 0,
                generation: 1,
            },
            rank1: Request {
                slot: 1,
                generation: 8,
            },
        };
        let child = BatchedRequest {
            rank0: Request {
                slot: 1,
                generation: 4,
            },
            rank1: Request {
                slot: 0,
                generation: 3,
            },
        };
        model.reset_request(first).unwrap();
        model.append(&[(0, 0, &vec![11; 5 * HIDDEN_SIZE])]).unwrap();
        model.fork_request(first, child).unwrap();
        assert_eq!(
            model.draft(&[(1, 1, 8)]).unwrap(),
            [vec![1, 2, 3, 4, 5, 6, 7]]
        );
        let snapshot = |rank| Dflash2TapSnapshot {
            layout: vec![(rank, 0, 4)],
            matrix: None,
        };
        let append = |model: &mut Dflash2, entry: BatchedRequest| {
            model.append_device(
                snapshot(first.rank0),
                snapshot(first.rank1),
                &[(entry, 0, 4, 2)],
            )
        };
        model.reset(0).unwrap();
        assert!(
            append(&mut model, first)
                .unwrap_err()
                .contains("released or reused")
        );
        let reused = BatchedRequest {
            rank0: Request {
                generation: 2,
                ..first.rank0
            },
            ..first
        };
        model.reset_request(reused).unwrap();
        assert!(
            append(&mut model, first)
                .unwrap_err()
                .contains("released or reused")
        );
        assert!(
            append(&mut model, reused)
                .unwrap_err()
                .contains("snapshot does not match")
        );
        let wrong_rank1 = BatchedRequest {
            rank1: child.rank1,
            ..first
        };
        assert!(
            append(&mut model, wrong_rank1)
                .unwrap_err()
                .contains("snapshot does not match")
        );
        drop(model);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn saved_taps_survive_another_step_and_expire_with_the_executor() {
        use crate::cuda::ffi::mock;
        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();
        let stream = ctx.stream().unwrap();
        let outputs = BTreeMap::from([
            (5, ctx.allocate::<u16>(4 * HIDDEN_SIZE).unwrap()),
            (15, ctx.allocate::<u16>(4 * HIDDEN_SIZE).unwrap()),
        ]);
        let mut pool = Vec::new();
        let save = |pool: &mut Vec<_>, generation| {
            let request = Request {
                slot: 0,
                generation,
            };
            save_taps(&ctx, &stream, &outputs, &[(request, 13, 4)], 4, pool).unwrap()
        };
        let first = save(&mut pool, 1);
        let second = save(&mut pool, 2);
        let address = |t: &Dflash2TapSnapshot| t.with_matrix(|m| Ok(m.unwrap().data)).unwrap();
        assert_ne!(address(&first), address(&second));
        let first_ptr = address(&first);
        let copies = mock::device_copies();
        assert_eq!(copies[0].destination, first_ptr);
        assert_eq!(copies[1].destination, first_ptr + (HIDDEN_SIZE * 2) as u64);
        assert_eq!(
            (
                copies[1].rows,
                copies[1].row_bytes,
                copies[1].destination_pitch
            ),
            (4, 5120, 10240)
        );
        assert!(first.matches([(
            Request {
                slot: 0,
                generation: 1
            },
            13,
            4
        )]));
        assert!(!first.matches([(
            Request {
                slot: 0,
                generation: 2
            },
            13,
            4
        )]));
        assert!(!first.matches([(
            Request {
                slot: 0,
                generation: 1
            },
            14,
            4
        )]));
        drop(first);
        let third = save(&mut pool, 3);
        assert_eq!(address(&third), first_ptr);
        drop(pool);
        assert!(second.with_matrix(|_| Ok(())).is_err());
        assert!(third.with_matrix(|_| Ok(())).is_err());
    }

    #[test]
    fn checkpoint_ids_select_completed_blocks_on_each_rank() {
        let local = |r: std::ops::Range<u32>| {
            r.filter(|id| TARGET_LAYERS.contains(id))
                .collect::<Vec<_>>()
        };
        assert_eq!(local(0..24), [5, 15]);
        assert_eq!(local(24..48), [25, 35, 45]);
    }

    #[test]
    #[ignore = "requires an approved SM80 GPU window"]
    fn dflash2_mean_replay_reads_new_rows() -> Result<(), ExecutorError> {
        const ROWS: usize = 3;
        let ctx = Context::new(0)?;
        let stream = ctx.stream()?;
        let func = ctx.load_module(MEAN_PTX)?.get_function("dflash2_hc_mean")?;
        let src = ctx.allocate::<u16>(ROWS * HC_WIDTH)?;
        let dst = ctx.allocate::<u16>(ROWS * HIDDEN_SIZE)?;
        let mut input = ctx.allocate_pinned::<u16>(src.len())?;
        stream.begin_capture(CaptureMode::ThreadLocal)?;
        stream.launch(&func, mean_grid(ROWS as u32), &[src.as_arg(), dst.as_arg()])?;
        let graph = stream.end_capture()?.instantiate()?;
        let bf16 = |x: f32| (x.to_bits() >> 16) as u16;
        for bias in [0, 32] {
            for (i, cell) in input.as_mut_slice()?.iter_mut().enumerate() {
                let row = i / HC_WIDTH;
                let hc = i / HIDDEN_SIZE % HC_STREAMS;
                *cell = bf16((bias + 8 * row + 2 * hc + i % HIDDEN_SIZE % 7) as f32);
            }
            stream.copy_from_host(&input, &src)?;
            stream.launch_graph(&graph)?;
            let rows = read_range(&stream, &dst, 0, ROWS * HIDDEN_SIZE)?;
            for (i, cell) in rows.iter().enumerate() {
                assert_eq!(
                    *cell,
                    bf16((bias + 8 * (i / HIDDEN_SIZE) + 3 + i % HIDDEN_SIZE % 7) as f32)
                );
            }
        }
        Ok(())
    }
}
