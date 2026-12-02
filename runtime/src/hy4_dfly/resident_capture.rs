//! Replay the resident proposal on one device using the five pairs in a target capture.
//! Compact physical pages are shared across layers, exactly as in the serving arena.
use super::super::backbone::{History, floats};
use super::super::last_logits;
use super::*;
use crate::executor::hy4::{Arithmetic, Boundary, LAYERS, MathVersion, WORKSPACE_BYTES};

const KV_BYTES: usize = (KV_RANK + ROPE) * 2;
const PAGE_BYTES: usize = PAGE * KV_BYTES;

fn span(start: usize, bytes: usize) -> Span {
    Span {
        rank: 1,
        offset: start as u64,
        bytes: bytes as u64,
    }
}

fn selection(tokens: &[i64], length: usize) -> (Vec<i32>, Option<usize>) {
    let groups = tokens
        .iter()
        .map(|t| *t as i32 / 4)
        .fold(Vec::new(), |mut out, g| {
            if out.last() != Some(&g) {
                out.push(g);
            }
            out
        });
    if groups.len() <= 512
        && groups
            .iter()
            .flat_map(|&g| i64::from(g) * 4..(i64::from(g) * 4 + 4).min(length as i64))
            .eq(tokens.iter().copied())
    {
        let mut padded = groups;
        padded.resize(512, -1);
        (padded, None)
    } else {
        (
            tokens.iter().map(|&t| t as i32).collect(),
            Some(tokens.len()),
        )
    }
}

fn put_bf16(dst: &mut [u8], values: &[f32]) {
    for (out, &value) in dst.as_chunks_mut::<2>().0.iter_mut().zip(values) {
        out.copy_from_slice(&f32_to_bf16(value).to_le_bytes());
    }
}

fn pack(state: &Boundary) -> Result<(DevicePrefix, Vec<u8>), String> {
    let len = state.tokens().len();
    if state.next_layer() != LAYERS
        || state.math_version() != MathVersion::Production
        || state.arithmetic() != Some(Arithmetic::Bf16)
        || !(1..=MAX_POSITIONS - BLOCK).contains(&len)
    {
        return Err("resident DFly capture requires a completed production BF16 target prefix with six positions available".into());
    }
    let history = TARGET_LAYERS
        .into_iter()
        .map(|layer| History::from_target(state, layer))
        .collect::<Result<Vec<_>, _>>()?;
    let mut pages = vec![u32::MAX; len.div_ceil(PAGE)];
    let mut n_physical = 0;
    for h in &history {
        for &token in h.selected {
            let id = &mut pages[token as usize / PAGE];
            if *id == u32::MAX {
                *id = n_physical;
                n_physical += 1;
            }
        }
    }
    let stride = PAGE_BYTES * SLOTS;
    let mut bytes = vec![0; stride * n_physical.max(1) as usize];
    let mut layers = Vec::with_capacity(SLOTS);
    for (i, h) in history.iter().enumerate() {
        let layer = i * PAGE_BYTES;
        for &token in h.selected {
            let t = token as usize;
            let start = pages[t / PAGE] as usize * stride + layer + (t % PAGE) * KV_BYTES;
            let (kv, rope) = bytes[start..start + KV_BYTES].split_at_mut(KV_RANK * 2);
            put_bf16(kv, &h.latent[t * KV_RANK..(t + 1) * KV_RANK]);
            put_bf16(rope, &h.rotary[t * ROPE..(t + 1) * ROPE]);
        }
        let (ids, explicit_tokens) = selection(h.selected, len);
        let indices = span(bytes.len(), ids.len() * 4);
        bytes.extend(ids.into_iter().flat_map(i32::to_le_bytes));
        layers.push(PairedLayer {
            kv: span(layer, PAGE_BYTES),
            page_stride: stride as u64,
            selection: indices,
            explicit_tokens,
        });
    }
    let hidden = span(bytes.len(), HIDDEN * 2);
    let x = floats(state, "target.hidden", &[1, len, HIDDEN])?;
    bytes.extend(
        x[(len - 1) * HIDDEN..]
            .iter()
            .flat_map(|&v| f32_to_bf16(v).to_le_bytes()),
    );
    let prefix = DevicePrefix {
        len,
        position: len,
        hidden,
        pages,
        layers: layers.try_into().map_err(|_| "missing DFly layers")?,
    };
    Ok((prefix, bytes))
}

pub struct ResidentCapture<'a> {
    pub device: &'a Context,
    pub pack: &'a DflyKernelPack,
    pub cublaslt: Option<&'a Path>,
    pub backend: Backend,
    pub sampling: Sampling,
    pub anchor: Option<i32>,
    pub teacher: Option<&'a [i32; SLOTS - 1]>,
    /// Explicit compact-table diagnostic. Rows must equal their authenticated
    /// checkpoint entries and cover the mask, anchor and all used predecessors.
    pub embedding_rows: Option<&'a [(i32, &'a [u8])]>,
}

impl DflyModel {
    /// Run the same GPU1 backbone, sequential corrections, FP32 head and top-64
    /// kernels used by ResidentDfly::propose, with captured KV and hidden inputs.
    /// This standalone diagnostic needs only one SM80 and the authenticated draft shard.
    pub fn capture_resident(
        &self,
        state: &mut Boundary,
        capture: ResidentCapture<'_>,
    ) -> Result<DraftBlock, String> {
        self.capture_resident_with_head(
            state,
            capture,
            None,
            #[cfg(test)]
            false,
            #[cfg(test)]
            |_| {},
        )
    }

    pub(super) fn capture_resident_with_head(
        &self,
        state: &mut Boundary,
        capture: ResidentCapture<'_>,
        proposal_head: Option<&crate::executor::hy4_resident::OrderedHeadSingletonSource>,
        #[cfg(test)] correction_graph: bool,
        #[cfg(test)] configure: impl FnOnce(&ResidentDfly<'_>),
    ) -> Result<DraftBlock, String> {
        let ResidentCapture {
            device,
            pack: kernel_pack,
            cublaslt,
            backend,
            sampling,
            anchor,
            teacher,
            embedding_rows,
        } = capture;
        super::super::verify::check_sampling(&sampling)?;
        let anchor = match anchor {
            Some(id) => id,
            None => HeadCandidates::from_dense(last_logits(state)?)?.argmax(),
        };
        let legal = |&id: &i32| (0..VOCAB as i32).contains(&id);
        if !legal(&anchor) || teacher.is_some_and(|tokens| !tokens.iter().all(legal)) {
            return Err("resident DFly predecessor outside vocabulary".into());
        }
        let (prefix, bytes) = pack(state)?;
        let stream = device.stream().map_err(err)?;
        let additional = (bytes.len()
            + self.weights.head_bytes().len()
            + if backend == Backend::Cuda {
                WORKSPACE_BYTES
            } else {
                0
            }) as u64;
        let model = ResidentDfly::load_embeddings(
            self,
            device,
            &stream,
            kernel_pack,
            backend,
            embedding_rows,
            additional,
            proposal_head,
        )?;
        #[cfg(test)]
        let model = {
            let mut model = model;
            if correction_graph && !model.prepare_correction_graph(&stream)? {
                return Err("requested proposal parity graph is inactive".into());
            }
            configure(&model);
            model
        };
        let cache = upload::<u8>(device, &stream, &bytes)?;
        let head = upload::<u16>(device, &stream, self.weights.head_bytes())?;
        let blas = if backend == Backend::Cuda {
            Some((
                Blas::new(device, cublaslt).map_err(err)?,
                device.allocate::<u8>(WORKSPACE_BYTES).map_err(err)?,
            ))
        } else {
            None
        };
        let run = DeviceRun {
            model: &model,
            stream: &stream,
            blas: blas.as_ref().map(|(b, w)| (b, w)),
        };
        let input = Inputs {
            prefix: &prefix,
            cache: &cache,
            head: &head,
        };
        let mut trace = Trace::new();
        let result = run.propose(&input, anchor, sampling, teacher, Some(&mut trace));
        stream.synchronize().map_err(err)?;
        let block = result?;
        super::super::backbone::verify_trace(&trace)?;
        state.outputs.extend(trace);
        Ok(block)
    }
}

#[cfg(test)]
#[path = "proposal_head_test.rs"]
mod proposal_head_test;

#[cfg(test)]
mod tests {
    use super::selection;

    #[test]
    fn packed_capture_respects_reranked_groups_partial_group_and_explicit_tokens() {
        let (groups, count) = selection(&[4, 5, 0, 1, 2, 3], 6);
        assert_eq!(count, None);
        assert_eq!(&groups[..3], &[1, 0, -1]);
        assert_eq!(groups.len(), 512);
        assert_eq!(selection(&[1, 4, 0], 6), (vec![1, 4, 0], Some(3)));
        assert_eq!(selection(&[], 6), (vec![-1; 512], None));
    }
}
