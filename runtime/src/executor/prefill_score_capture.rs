use std::fs::{self, DirBuilder, File, OpenOptions};
use std::io::{self, BufWriter, Write};
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use super::{
    BLOCK_TOPK, COMPRESS_RATIO, DecodeRequest, ExecutorError, INDEX_DIM, LAST_LAYER,
    Layer0Executor, MAX_FLAT_ROWS, MAX_STEP_TOKENS, MIN_PP_SPLIT, MTP_LAYER, PAGE,
    SELECTION_STRIDE, StepKind,
    qsa::{INDEX_HEADS, visible_blocks},
    read_range,
};

const DEPTHS: [usize; 3] = [8192, 96000, 184000];
const ROWS: usize = 80;
const _: () = assert!(ROWS == MAX_STEP_TOKENS && SELECTION_STRIDE == 2052);

struct Destination {
    path: PathBuf,
    claimed: OnceLock<Result<(), String>>,
}

impl Destination {
    fn claim(&self) -> Result<(), ExecutorError> {
        self.claimed
            .get_or_init(|| claim_private_directory(&self.path).map_err(|error| error.to_string()))
            .as_ref()
            .copied()
            .map_err(|error| io_error(&self.path, io::Error::other(error.as_str())))
    }
}

fn claim_private_directory(path: &Path) -> io::Result<()> {
    let meta = fs::symlink_metadata(path)?;
    if !meta.is_dir() || meta.permissions().mode() & 0o777 != 0o700 {
        return Err(io::Error::other(
            "capture requires a private 0700 directory",
        ));
    }
    if fs::read_dir(path)?.next().transpose()?.is_some() {
        return Err(io::Error::other("capture requires a fresh empty directory"));
    }
    // Claim it exclusively even if two processes both saw an empty directory.
    new_file(&path.join(".capture-owner"))?;
    Ok(())
}

fn io_error(path: &Path, source: io::Error) -> ExecutorError {
    ExecutorError::Io {
        path: path.to_owned(),
        source,
    }
}

fn new_directory(path: &Path) -> Result<(), ExecutorError> {
    DirBuilder::new()
        .mode(0o700)
        .create(path)
        .map_err(|error| io_error(path, error))
}

fn new_file(path: &Path) -> io::Result<File> {
    OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(path)
}

fn write_file(
    dir: &Path,
    name: &str,
    write: impl FnOnce(&mut BufWriter<File>) -> io::Result<()>,
) -> Result<(), ExecutorError> {
    let path = dir.join(name);
    let result = (|| {
        let mut output = BufWriter::new(new_file(&path)?);
        write(&mut output)?;
        output.flush()
    })();
    result.map_err(|error| io_error(&path, error))
}

fn write_bf16(dir: &Path, name: &str, words: Vec<u16>) -> Result<(), ExecutorError> {
    write_file(dir, name, |output| {
        for word in words {
            output.write_all(&word.to_le_bytes())?;
        }
        Ok(())
    })
}

fn invalid(message: &str) -> ExecutorError {
    ExecutorError::InvalidBatch(format!("prefill score capture: {message}"))
}

struct CaptureCell<'a> {
    positions: &'a [i32],
    score_stride: usize,
    native_score_stride: usize,
}

impl<'a> CaptureCell<'a> {
    fn new(
        positions: &'a [i32],
        max_position: u32,
        max_context: usize,
    ) -> Result<Self, ExecutorError> {
        let [first, .., last] = positions else {
            return Err(invalid("missing staged positions"));
        };
        if positions.len() != ROWS
            || *first <= 0
            || u32::try_from(*last) != Ok(max_position)
            || positions
                .windows(2)
                .any(|pair| pair[0].checked_add(1) != Some(pair[1]))
        {
            return Err(invalid(
                "expected 80 consecutive, positive staged positions",
            ));
        }
        let score_stride = visible_blocks(max_position) as usize;
        let native_score_stride = max_context / COMPRESS_RATIO;
        if max_position as usize >= max_context
            || !max_context.is_multiple_of(PAGE)
            || visible_blocks(*first as u32) as usize <= BLOCK_TOPK
            || score_stride > native_score_stride
        {
            return Err(invalid("invalid native or exported score stride"));
        }
        Ok(Self {
            positions,
            score_stride,
            native_score_stride,
        })
    }

    fn write_scores(
        &self,
        path: &Path,
        output: &mut impl Write,
        mut read: impl FnMut(usize, usize) -> Result<Vec<f32>, ExecutorError>,
    ) -> Result<(), ExecutorError> {
        let zeros = vec![0; self.score_stride * size_of::<f32>()];
        for (row, &position) in self.positions.iter().enumerate() {
            let visible = visible_blocks(position as u32) as usize;
            let scores = read(row * self.native_score_stride, visible)?;
            if scores.len() != visible {
                return Err(invalid("native score read returned a short row"));
            }
            let bytes: Vec<_> = scores.into_iter().flat_map(f32::to_le_bytes).collect();
            output
                .write_all(&bytes)
                .and_then(|()| output.write_all(&zeros[bytes.len()..]))
                .map_err(|error| io_error(path, error))?;
        }
        Ok(())
    }
}

impl Layer0Executor<'_> {
    pub(super) fn capture_prefill_scores(
        &mut self,
        batch: &[DecodeRequest],
    ) -> Result<(), ExecutorError> {
        let [decode] = batch else { return Ok(()) };
        if self.step_kind.get() != StepKind::GenerationPrefill || decode.token_count() != ROWS {
            return Ok(());
        }
        static DESTINATION: OnceLock<Option<Destination>> = OnceLock::new();
        let Some(destination) = DESTINATION.get_or_init(|| {
            std::env::var_os("SM80_PREFILL_SCORE_CAPTURE").map(|path| Destination {
                path: PathBuf::from(path),
                claimed: OnceLock::new(),
            })
        }) else {
            return Ok(());
        };
        let Some(scratch) = &self.qsa else {
            return Ok(());
        };
        let positions = &scratch.staged_positions.as_slice()?[..ROWS];
        let Some(depth_index) = DEPTHS.iter().position(|&depth| {
            let first = depth.div_ceil(ROWS) * ROWS;
            positions[0] == first as i32
        }) else {
            return Ok(());
        };
        let bit = 1 << depth_index;
        if self.prefill_score_captures & bit != 0 {
            return Ok(());
        }
        let rank = self.layers[0];
        let native_rank = match rank {
            0 => self.pipeline_payload && !self.final_head && !self.mtp_head,
            MIN_PP_SPLIT..=LAST_LAYER => self.final_head && !self.mtp_head,
            MTP_LAYER => self.mtp_head && decode.mtp_glue.is_some(),
            _ => false,
        };
        if !native_rank {
            return Err(invalid(
                "expected a native pipeline target or MTP drafter rank",
            ));
        }
        let slot = self.validate_request(decode.request)?;
        if scratch.staged_request_slot.as_slice()?[0] != slot as i32
            || self.staging.query_starts.as_slice()?[..2] != [0, ROWS as i32]
            || self.staging.token_request.as_slice()?[..ROWS] != [0; ROWS]
            || self.slots[slot].position + 1 != i64::from(positions[0])
            || self.scratch.output_tokens[slot] != ROWS
        {
            return Err(invalid(
                "staged rows do not belong to the active request slot",
            ));
        }
        let cell = CaptureCell::new(positions, scratch.max_position, scratch.max_context)?;
        let mut qsa_layers = self
            .layers
            .iter()
            .zip(&self.states)
            .filter_map(|(&layer, state)| state.qsa().map(|cache| (layer, cache)));
        let first = qsa_layers
            .next()
            .ok_or_else(|| invalid("rank has no QSA layer"))?;
        let last = qsa_layers.next_back();
        if rank == MTP_LAYER && (first.0 != MTP_LAYER || last.is_some()) {
            return Err(invalid("drafter must have exactly one QSA layer"));
        }

        destination.claim()?;
        let depth = DEPTHS[depth_index];
        let folder = destination
            .path
            .join(format!("depth-{depth}-rank{rank}-sample1"));
        new_directory(&folder)?;
        let query_producer = last.unwrap_or(first).0;
        static INPUTS: OnceLock<Option<Destination>> = OnceLock::new();
        let inputs = INPUTS.get_or_init(|| {
            std::env::var_os("SM80_PREFILL_SCORE_INPUTS").map(|path| Destination {
                path: PathBuf::from(path),
                claimed: OnceLock::new(),
            })
        });
        for (layer, cache) in [Some(first), last].into_iter().flatten() {
            if cache.scores.len() != MAX_FLAT_ROWS * cell.native_score_stride
                || cache.selection.len() != MAX_FLAT_ROWS * SELECTION_STRIDE
            {
                return Err(invalid(
                    "native score or packed selection allocation has the wrong size",
                ));
            }
            let path = folder.join(format!("layer-{layer}"));
            new_directory(&path)?;
            write_file(&path, "positions.i32", |output| {
                for position in positions {
                    output.write_all(&position.to_le_bytes())?;
                }
                Ok(())
            })?;
            let scores_path = path.join("scores.f32");
            let mut scores = BufWriter::new(
                new_file(&scores_path).map_err(|error| io_error(&scores_path, error))?,
            );
            let host_scores = self.stream.allocate_pinned::<f32>(cell.score_stride)?;
            cell.write_scores(&scores_path, &mut scores, |offset, len| {
                self.stream
                    .copy_to_host_range_len(&cache.scores, offset, &host_scores, len)?;
                Ok(host_scores.as_slice()?[..len].to_vec())
            })?;
            scores
                .flush()
                .map_err(|error| io_error(&scores_path, error))?;
            let selection = read_range(&self.stream, &cache.selection, 0, ROWS * SELECTION_STRIDE)?;
            write_file(&path, "selection.i32", |output| {
                for index in selection {
                    output.write_all(&index.to_le_bytes())?;
                }
                Ok(())
            })?;
            // The query scratch is shared across QSA layers. Its surviving rows
            // belong to the final producing layer on this rank.
            if layer == query_producer
                && let Some(inputs) = inputs
            {
                inputs.claim()?;
                let input_case = inputs
                    .path
                    .join(format!("depth-{depth}-rank{rank}-sample1"));
                new_directory(&input_case)?;
                let input_layer = input_case.join(format!("layer-{layer}"));
                new_directory(&input_layer)?;
                let pages_per_slot = scratch.max_context / PAGE;
                let pages_used = (positions[ROWS - 1] as usize + 1).div_ceil(PAGE);
                let page_table = scratch.staged_page_table.as_slice()?;
                if !page_table[..pages_used]
                    .iter()
                    .enumerate()
                    .all(|(i, &page)| usize::try_from(page) == Ok(slot * pages_per_slot + i))
                {
                    return Err(invalid(
                        "slot-local input export requires contiguous physical pages",
                    ));
                }
                let queries = read_range(
                    &self.stream,
                    &scratch.index_query,
                    0,
                    ROWS * INDEX_HEADS * INDEX_DIM,
                )?;
                write_bf16(&input_layer, "query.bf16", queries)?;
                let keys = read_range(
                    &self.stream,
                    &cache.compressed,
                    slot * cell.native_score_stride * INDEX_DIM,
                    cell.score_stride * INDEX_DIM,
                )?;
                write_bf16(&input_layer, "keys.bf16", keys)?;
                write_file(&input_layer, "meta.json", |output| {
                    serde_json::to_writer_pretty(
                        &mut *output,
                        &serde_json::json!({
                            "rank": rank, "layer": layer, "depth": depth, "slot": slot,
                            "generation": decode.request.generation, "row_count": ROWS,
                            "first_position": positions[0], "last_position": positions[ROWS-1],
                            "native_score_stride": cell.native_score_stride, "score_stride": cell.score_stride,
                            "max_context": scratch.max_context, "index_heads": INDEX_HEADS, "index_dim": INDEX_DIM,
                            "page_size": PAGE, "physical_page_base": slot * pages_per_slot,
                        }),
                    )?;
                    writeln!(output)
                })?;
            }
            write_file(&path, "meta.json", |output| {
                serde_json::to_writer_pretty(
                    &mut *output,
                    &serde_json::json!({
                        "rank": rank,
                        "depth": depth,
                        "layer": layer,
                        "first_position": positions[0],
                        "last_position": positions[ROWS - 1],
                        "row_count": positions.len(),
                        "score_stride": cell.score_stride,
                        "native_score_stride": cell.native_score_stride,
                        "max_context": scratch.max_context,
                        "selection_stride": SELECTION_STRIDE,
                        "slot": slot,
                        "generation": decode.request.generation,
                    }),
                )?;
                writeln!(output)
            })?;
        }
        self.prefill_score_captures |= bit;
        eprintln!("sm80_private_prefill_score_capture {}", folder.display());
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefill_score_capture_reads_native_pitch_at_all_depths() {
        for (first, dense_stride) in [(8240, 2080), (96000, 24020), (184000, 46020)] {
            let positions: Vec<_> = (first..first + 80).collect();
            let cell = CaptureCell::new(&positions, (first + 79) as u32, 262144).unwrap();
            assert_eq!(cell.native_score_stride, 65536);
            assert_eq!(cell.score_stride, dense_stride);
            let mut output = Vec::new();
            let mut row = 0;
            cell.write_scores(Path::new("scores.f32"), &mut output, |offset, len| {
                assert_eq!(offset, row * 65536);
                assert_eq!(len, (first as usize + row + 1) / 4);
                let data: Vec<_> = (0..len)
                    .map(|column| (offset + column + 1) as f32)
                    .collect();
                row += 1;
                Ok(data)
            })
            .unwrap();
            assert_eq!(row, 80);
            assert_eq!(output.len(), 80 * dense_stride * 4);
            for (row, bytes) in output.chunks_exact(dense_stride * 4).enumerate() {
                let visible = (first as usize + row + 1) / 4;
                let score_at = |column| {
                    f32::from_le_bytes(bytes[column * 4..(column + 1) * 4].try_into().unwrap())
                };
                assert_eq!(score_at(0), (row * 65536 + 1) as f32);
                assert_eq!(score_at(visible - 1), (row * 65536 + visible) as f32);
                assert!(bytes[visible * 4..].iter().all(|&byte| byte == 0));
            }
        }
    }

    #[test]
    fn prefill_score_capture_rejects_bad_shape_and_destination_reuse() {
        use super::super::tests::Directory;
        let mut positions: Vec<_> = (8240..8320).collect();
        assert!(CaptureCell::new(&positions[..79], 8319, 8704).is_err());
        assert!(CaptureCell::new(&positions, 8320, 8704).is_err());
        assert!(CaptureCell::new(&positions, 8319, 0).is_err());
        assert!(CaptureCell::new(&positions, 8319, 8192).is_err());
        positions[17] += 1;
        assert!(CaptureCell::new(&positions, 8319, 8704).is_err());

        let directory = Directory::new();
        fs::set_permissions(&directory.0, fs::Permissions::from_mode(0o755)).unwrap();
        assert!(claim_private_directory(&directory.0).is_err());
        fs::set_permissions(&directory.0, fs::Permissions::from_mode(0o700)).unwrap();
        claim_private_directory(&directory.0).unwrap();
        assert!(claim_private_directory(&directory.0).is_err());
        let file = directory.0.join(".capture-owner");
        assert_eq!(
            fs::metadata(&file).unwrap().permissions().mode() & 0o777,
            0o600
        );
        assert_eq!(
            new_file(&file).unwrap_err().kind(),
            io::ErrorKind::AlreadyExists
        );
    }
}
