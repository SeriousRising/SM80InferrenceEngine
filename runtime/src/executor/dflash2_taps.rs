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
    ready_rows: Option<usize>,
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
        self.dflash2_taps = Some(Taps {
            outputs,
            mean,
            ready_rows: None,
        });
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
            taps.ready_rows = None;
        }
    }

    pub(super) fn finish_dflash2_taps(&mut self, batch: &[DecodeRequest]) {
        if let Some(taps) = &mut self.dflash2_taps {
            taps.ready_rows = Some(batch.iter().map(DecodeRequest::token_count).sum());
        }
    }

    /// Read one [rows, 2560] BF16 matrix per local checkpoint tap in flat token order.
    pub fn read_dflash2_taps(&self, rows: usize) -> Result<Vec<(usize, Vec<u16>)>, ExecutorError> {
        let taps = self.dflash2_taps.as_ref().ok_or_else(|| {
            ExecutorError::InvalidBatch("DFlash2 target taps are disabled".into())
        })?;
        if taps.ready_rows != Some(rows) || rows == 0 {
            return Err(ExecutorError::InvalidBatch(format!(
                "DFlash2 requested {rows} rows; completed step rows {:?}",
                taps.ready_rows
            )));
        }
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
    fn checkpoint_ids_select_completed_blocks_on_each_rank() {
        let local = |r: std::ops::Range<u32>| {
            r.filter(|id| TARGET_LAYERS.contains(id))
                .collect::<Vec<_>>()
        };
        assert_eq!(local(0..24), [5, 15]);
        assert_eq!(local(24..48), [25, 35, 45]);
        for split in MIN_PP_SPLIT..=LAST_LAYER {
            let combined: Vec<_> = local(0..split)
                .into_iter()
                .chain(local(split..48))
                .collect();
            assert_eq!(combined, TARGET_LAYERS);
        }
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
