use super::super::capture::Array;
use super::super::math::{Arithmetic, Math, dot, rms, silu, vector_exp, vector_sigmoid};
use super::super::{Boundary, LAYERS, MathVersion};
use super::verify::HeadCandidates;
use super::weights::DraftWeights;
use super::{
    BLOCK, DraftBlock, HIDDEN, KV_RANK, MASK_TOKEN, MAX_POSITIONS, MAX_SELECTED, ROPE, SLOTS,
    TARGET_LAYERS, VOCAB,
};
use crate::executor::sample::Sampling;
use std::collections::{BTreeMap, HashSet};

const Q_RANK: usize = 1024;
const HEADS: usize = 32;
const NOPE: usize = 192;
const VALUE: usize = 256;
const QK: usize = NOPE + ROPE;
const KV: usize = NOPE + VALUE;
const INNER: usize = 9216;
const EPS: f32 = 1e-5;

pub(super) struct History<'a> {
    pub latent: &'a [f32],
    pub rotary: &'a [f32],
    pub selected: &'a [i64],
}

pub(super) fn floats<'a>(
    state: &'a Boundary,
    key: &str,
    shape: &[usize],
) -> Result<&'a [f32], String> {
    state
        .output_f32(key)
        .filter(|(s, v)| *s == shape && v.len() == shape.iter().product::<usize>())
        .map(|(_, v)| v)
        .ok_or_else(|| format!("missing or invalid {key}, expected {shape:?}"))
}

impl<'a> History<'a> {
    pub(super) fn from_target(state: &'a Boundary, layer: usize) -> Result<Self, String> {
        let base = format!("history.{layer}");
        let n = state.tokens().len();
        let (extent, selected) = state
            .output_i64(&format!("{base}.selected"))
            .ok_or_else(|| format!("missing {base}.selected"))?;
        let mut seen = HashSet::with_capacity(selected.len().min(MAX_SELECTED));
        if extent != [selected.len()]
            || selected.len() > MAX_SELECTED
            || selected
                .iter()
                .any(|&i| !(0..n as i64).contains(&i) || !seen.insert(i))
        {
            return Err(format!("invalid {base} logical selection"));
        }
        Ok(Self {
            latent: floats(state, &format!("{base}.latent"), &[1, 1, n, KV_RANK])?,
            rotary: floats(state, &format!("{base}.rope"), &[1, 1, n, ROPE])?,
            selected,
        })
    }
}

pub(super) type Trace = BTreeMap<String, Array>;

/// Require all model outputs even when a reference comparison only iterates
/// recorded outputs. Shapes, dtypes, every float and every ID are then compared
/// against the independent safetensors file by Boundary::compare.
pub(super) fn verify_trace(trace: &Trace) -> Result<(), String> {
    let check = |key: &str, shape: &[usize], ids: bool| {
        let found = match trace.get(key) {
            Some(Array::I64(s, v)) if ids => {
                s == shape && v.len() == shape.iter().product::<usize>()
            }
            Some(Array::F32(s, v)) if !ids => {
                s == shape && v.len() == shape.iter().product::<usize>()
            }
            _ => false,
        };
        if found {
            Ok(())
        } else {
            Err(format!("missing or invalid DFly capture tensor {key}"))
        }
    };
    for layer in 0..SLOTS {
        let base = format!("dfly.layer.{layer}");
        check(&format!("{base}.hidden"), &[1, BLOCK, HIDDEN], false)?;
        for (name, n, k) in [
            ("q_b_proj", HEADS * QK, Q_RANK),
            ("o_proj", HIDDEN, HEADS * VALUE),
            ("linear_gate", HEADS * VALUE, HIDDEN),
        ] {
            check(&format!("{base}.{name}.last_input"), &[1, 1, k], false)?;
            check(&format!("{base}.{name}.last_output"), &[1, 1, n], false)?;
        }
    }
    check("dfly.block_ids", &[1, BLOCK], true)?;
    check("dfly.previous_ids", &[1, SLOTS], true)?;
    check("dfly.greedy_ids", &[1, SLOTS], true)?;
    check("dfly.hidden", &[1, BLOCK, HIDDEN], false)?;
    check("dfly.corrected", &[1, SLOTS, HIDDEN], false)?;
    check("dfly.confidence_logits", &[1, SLOTS], false)?;
    check("dfly.logits", &[1, SLOTS, VOCAB], false)
}

pub(super) struct Run<'a, 'ctx> {
    pub weights: &'a DraftWeights,
    pub math: &'a Math<'ctx>,
    pub version: MathVersion,
}

// Only the three MLA LlamaRMSNorm modules are compiled in the pinned
// AngelSpec source. The surrounding DFlashRMSNorm modules stay eager.
pub(super) fn mla_norm(x: &mut [f32], gain: &[f32], a: Arithmetic, version: MathVersion) {
    if version == MathVersion::HfEager {
        return rms(x, gain, EPS, a);
    }
    // The pinned compiled CPU reference accumulates one vector of 32
    // widened BF16 squares (16 FP32 squares for the FP32 diagnostic).
    // It horizontally adds the halves, then applies the gain before narrowing.
    let lanes = if a == Arithmetic::Bf16 { 32 } else { 16 };
    for row in x.chunks_exact_mut(gain.len()) {
        let mut sum = [0f32; 32];
        for chunk in row.chunks(lanes) {
            for (s, &v) in sum.iter_mut().zip(chunk) {
                *s += v * v;
            }
        }
        let mut offset = lanes / 2;
        while offset != 0 {
            for i in 0..offset {
                sum[i] += sum[i + offset];
            }
            offset /= 2;
        }
        let inv = (sum[0] / row.len() as f32 + EPS).sqrt().recip();
        for (v, &g) in row.iter_mut().zip(gain) {
            *v = a.cast((*v * inv) * g);
        }
    }
}

impl Run<'_, '_> {
    fn norm(&self, name: &str, rows: &mut [f32], width: usize) -> Result<(), String> {
        let gain = self.weights.vector(&format!("{name}.weight"), width)?;
        rms(rows, &gain, EPS, self.math.arithmetic());
        Ok(())
    }

    fn attention_norm(&self, name: &str, x: &mut [f32], width: usize) -> Result<(), String> {
        let gain = self.weights.vector(&format!("{name}.weight"), width)?;
        mla_norm(x, &gain, self.math.arithmetic(), self.version);
        Ok(())
    }

    fn project(&self, key: &str, x: &[f32], n: usize, k: usize) -> Result<Vec<f32>, String> {
        self.math.project(x, self.weights.matrix(key, n, k)?)
    }

    fn swiglu(&self, prefix: &str, x: &[f32], k: usize, inner: usize) -> Result<Vec<f32>, String> {
        let a = self.math.arithmetic();
        let mut gate = self.project(&format!("{prefix}.gate_proj"), x, inner, k)?;
        let up = self.project(&format!("{prefix}.up_proj"), x, inner, k)?;
        for (g, u) in gate.iter_mut().zip(up) {
            *g = a.cast(a.cast(silu(*g, a)) * u);
        }
        self.project(&format!("{prefix}.down_proj"), &gate, HIDDEN, inner)
    }

    fn attention(
        &self,
        layer: usize,
        x: &[f32],
        history: History<'_>,
        frequencies: &[[(f32, f32); ROPE / 2]; BLOCK],
        mut trace: Option<&mut Trace>,
    ) -> Result<Vec<f32>, String> {
        let a = self.math.arithmetic();
        let prefix = format!("{layer}.self_attn");
        let mut qa = self.project(&format!("{prefix}.q_a_proj"), x, Q_RANK, HIDDEN)?;
        self.attention_norm(&format!("{prefix}.q_a_layernorm"), &mut qa, Q_RANK)?;
        let mut q = self.project(&format!("{prefix}.q_b_proj"), &qa, HEADS * QK, Q_RANK)?;
        let mut record = |name: &str, input: &[f32], output: &[f32]| {
            if let Some(tr) = trace.as_deref_mut() {
                for (which, tensor) in [("input", input), ("output", output)] {
                    let width = tensor.len() / BLOCK;
                    tr.insert(
                        format!("dfly.layer.{layer}.{name}.last_{which}"),
                        Array::F32(vec![1, 1, width], tensor[tensor.len() - width..].to_vec()),
                    );
                }
            }
        };
        record("q_b_proj", &qa, &q);
        let raw = self.project(
            &format!("{prefix}.kv_a_proj_with_mqa"),
            x,
            KV_RANK + ROPE,
            HIDDEN,
        )?;
        let past = history.selected.len();
        let mut latent = Vec::with_capacity((past + BLOCK) * KV_RANK);
        let mut rotary = Vec::with_capacity((past + BLOCK) * ROPE);
        for &i in history.selected {
            let i = i as usize;
            latent.extend_from_slice(&history.latent[i * KV_RANK..(i + 1) * KV_RANK]);
            rotary.extend_from_slice(&history.rotary[i * ROPE..(i + 1) * ROPE]);
        }
        for (t, (row, freq)) in raw
            .as_chunks::<{ KV_RANK + ROPE }>()
            .0
            .iter()
            .zip(frequencies)
            .enumerate()
        {
            latent.extend_from_slice(&row[..KV_RANK]);
            rotary.extend_from_slice(&row[KV_RANK..]);
            rotate(&mut rotary[(past + t) * ROPE..], freq, a);
            for head in q[t * HEADS * QK..(t + 1) * HEADS * QK]
                .as_chunks_mut::<QK>()
                .0
            {
                rotate(&mut head[NOPE..], freq, a);
            }
        }
        self.attention_norm(
            &format!("{prefix}.kv_a_layernorm"),
            &mut latent[past * KV_RANK..],
            KV_RANK,
        )?;
        let expanded =
            self.project(&format!("{prefix}.kv_b_proj"), &latent, HEADS * KV, KV_RANK)?;
        let gate = self.project(&format!("{prefix}.linear_gate"), x, HEADS * VALUE, HIDDEN)?;
        record("linear_gate", x, &gate);
        let sinks = self
            .weights
            .vector(&format!("{prefix}.learnable_sink_param"), HEADS)?;
        let mut v = vec![0.; BLOCK * HEADS * VALUE];
        let mut scores = Vec::with_capacity(past + BLOCK);
        for t in 0..BLOCK {
            for (h, &sink) in sinks.iter().enumerate() {
                let row = t * HEADS + h;
                let q = &q[row * QK..(row + 1) * QK];
                scores.clear();
                let mut peak = sink;
                for pos in 0..=past + t {
                    let k = (pos * HEADS + h) * KV;
                    let body = &expanded[k..k + NOPE];
                    let pe = &rotary[pos * ROPE..(pos + 1) * ROPE];
                    let qk = match a {
                        Arithmetic::Bf16 => dot(&q[..NOPE], body) + dot(&q[NOPE..], pe),
                        Arithmetic::Fp32 => fp32_score(q, body, pe, pos, past + BLOCK),
                    };
                    let score = a.cast(a.cast(qk) * (1. / 16.));
                    scores.push(score);
                    peak = peak.max(score);
                }
                probabilities(&mut scores, sink, peak, past + BLOCK + 1, a);
                let out = &mut v[row * VALUE..(row + 1) * VALUE];
                // The pinned FP32 batched value GEMM accumulates products
                // by FMA. BF16 operands already have exact FP32 products.
                for (pos, &probability) in scores.iter().enumerate() {
                    let start = (pos * HEADS + h) * KV + NOPE;
                    for (v, &val) in out.iter_mut().zip(&expanded[start..start + VALUE]) {
                        *v = probability.mul_add(val, *v);
                    }
                }
                for (v, &g) in out.iter_mut().zip(&gate[row * VALUE..(row + 1) * VALUE]) {
                    *v = a.cast(a.cast(*v) * a.cast(vector_sigmoid(g, a)));
                }
            }
        }
        let projected = self.project(&format!("{prefix}.o_proj"), &v, HIDDEN, HEADS * VALUE)?;
        record("o_proj", &v, &projected);
        Ok(projected)
    }

    pub fn run(
        &self,
        state: &Boundary,
        anchor: i32,
        sampling: Sampling,
        teacher: Option<&[i32; SLOTS - 1]>,
        trace: bool,
    ) -> Result<(DraftBlock, Trace), String> {
        let at = state.tokens().len();
        if state.next_layer() != LAYERS
            || state.arithmetic() != Some(self.math.arithmetic())
            || at == 0
            || at > MAX_POSITIONS - BLOCK
        {
            return Err("DFly requires a complete, arithmetic-matched target prefix with room for six query positions".into());
        }
        if !(0..VOCAB as i32).contains(&anchor)
            || teacher.is_some_and(|v| v.iter().any(|id| !(0..VOCAB as i32).contains(id)))
        {
            return Err("DFly predecessor outside vocabulary".into());
        }
        super::verify::check_sampling(&sampling)?;
        let pairs = TARGET_LAYERS.map(|i| History::from_target(state, i));
        let [p0, p1, p2, p3, p4] = pairs;
        let pairs = [p0?, p1?, p2?, p3?, p4?];
        let a = self.math.arithmetic();
        let mut anchor_hidden = self.weights.embed(anchor)?;
        let mut feature = anchor_hidden.clone();
        self.norm("mtp_fusion.enorm", &mut feature, HIDDEN)?;
        feature.extend_from_slice(
            &floats(state, "target.hidden", &[1, at, HIDDEN])?[(at - 1) * HIDDEN..],
        );
        self.norm("mtp_fusion.hnorm", &mut feature[HIDDEN..], HIDDEN)?;
        let fused = self.project("mtp_fusion.eh_proj", &feature, HIDDEN, 2 * HIDDEN)?;
        let scale = self.weights.vector("mtp_fusion.gate", HIDDEN)?;
        for ((v, f), s) in anchor_hidden.iter_mut().zip(fused).zip(scale) {
            *v = a.cast(*v + a.cast(f * s));
        }
        let mask = self.weights.embed(MASK_TOKEN)?;
        let mut hidden = anchor_hidden;
        for _ in 0..SLOTS {
            hidden.extend_from_slice(&mask);
        }
        let inverse = crate::executor::hy4_resident::indexed_inverse_frequencies();
        let frequencies = std::array::from_fn(|i| {
            std::array::from_fn(|j| {
                let inv = f32::from_bits(inverse[j]);
                ((at + i) as f32 * inv).sin_cos()
            })
        });
        let mut outputs = Trace::new();
        for (layer, pair) in pairs.into_iter().enumerate() {
            let mut x = hidden.clone();
            self.norm(&format!("{layer}.input_layernorm"), &mut x, HIDDEN)?;
            let mut attention =
                self.attention(layer, &x, pair, &frequencies, trace.then_some(&mut outputs))?;
            self.attention_norm(
                &format!("{layer}.self_attn.post_proj_norm"),
                &mut attention,
                HIDDEN,
            )?;
            add(&mut hidden, &attention, a);
            x.copy_from_slice(&hidden);
            self.norm(&format!("{layer}.post_attention_layernorm"), &mut x, HIDDEN)?;
            let mlp = self.swiglu(&format!("{layer}.mlp"), &x, HIDDEN, INNER)?;
            add(&mut hidden, &mlp, a);
            if trace {
                outputs.insert(
                    format!("dfly.layer.{layer}.hidden"),
                    Array::F32(vec![1, BLOCK, HIDDEN], hidden.clone()),
                );
            }
        }
        self.norm("final_norm", &mut hidden, HIDDEN)?;
        let mut previous = anchor;
        let mut proposals = Vec::with_capacity(SLOTS);
        let mut previous_ids = Vec::new();
        let mut greedy_ids = Vec::new();
        let mut corrected = Vec::new();
        let mut logits = Vec::new();
        let mut confidence = Vec::new();
        for (i, row) in hidden.as_chunks::<HIDDEN>().0.iter().skip(1).enumerate() {
            let mut feature = row.to_vec();
            self.norm("hidden_correction.hidden_norm", &mut feature, HIDDEN)?;
            feature.extend(self.weights.embed(previous)?);
            self.norm(
                "hidden_correction.embed_norm",
                &mut feature[HIDDEN..],
                HIDDEN,
            )?;
            let mut x = self.swiglu("hidden_correction", &feature, 2 * HIDDEN, HIDDEN)?;
            add(&mut x, row, a);
            let scores = self.math.project_head(&x, self.weights.head())?;
            let head = HeadCandidates::from_dense(&scores)?;
            let proposal = head.propose(&sampling, (at + i + 1) as u64);
            if trace {
                previous_ids.push(i64::from(previous));
                greedy_ids.push(i64::from(head.argmax()));
                corrected.extend_from_slice(&x);
                logits.extend(scores);
                // The confidence weight is a [1,H] matrix with a fused bias.
                let w = self.weights.matrix("confidence_head.proj", 1, HIDDEN)?;
                let score = self.math.project_f32(&x, w)?[0]
                    + self.weights.vector("confidence_head.proj.bias", 1)?[0];
                confidence.push(a.cast(score));
            }
            previous = teacher
                .and_then(|ids| ids.get(i))
                .copied()
                .unwrap_or(proposal.token);
            proposals.push(proposal);
        }
        if trace {
            let mut ids = vec![i64::from(MASK_TOKEN); BLOCK];
            ids[0] = i64::from(anchor);
            outputs.insert("dfly.block_ids".into(), Array::I64(vec![1, BLOCK], ids));
            outputs.insert(
                "dfly.previous_ids".into(),
                Array::I64(vec![1, SLOTS], previous_ids),
            );
            outputs.insert(
                "dfly.greedy_ids".into(),
                Array::I64(vec![1, SLOTS], greedy_ids),
            );
            outputs.insert(
                "dfly.hidden".into(),
                Array::F32(vec![1, BLOCK, HIDDEN], hidden),
            );
            outputs.insert(
                "dfly.corrected".into(),
                Array::F32(vec![1, SLOTS, HIDDEN], corrected),
            );
            outputs.insert(
                "dfly.logits".into(),
                Array::F32(vec![1, SLOTS, VOCAB], logits),
            );
            outputs.insert(
                "dfly.confidence_logits".into(),
                Array::F32(vec![1, SLOTS], confidence),
            );
        }
        Ok((
            DraftBlock {
                anchor,
                anchor_position: at,
                sampling,
                proposals: proposals.try_into().unwrap(),
                kv_projection_launches: None,
            },
            outputs,
        ))
    }
}

fn probabilities(scores: &mut [f32], sink: f32, peak: f32, width: usize, a: Arithmetic) {
    for score in scores.iter_mut() {
        *score = vector_exp(*score - peak, a);
    }
    let sink = vector_exp(sink - peak, a);
    if a == Arithmetic::Bf16 {
        let mass = scores.iter().fold(sink, |m, &p| m + p);
        for p in scores {
            *p = a.cast(*p / mass);
        }
    } else {
        // The physical softmax axis has masked causal columns between the valid
        // keys and the last (sink) column. ATen reduces short rows left to right.
        let mass = if width < 16 {
            scores.iter().sum::<f32>() + sink
        } else {
            let mut lanes = [0f32; 16];
            for (i, &p) in scores.iter().enumerate() {
                lanes[i % 16] += p;
            }
            lanes[(width - 1) % 16] += sink;
            for step in [8, 4, 2, 1] {
                for i in 0..step {
                    lanes[i] += lanes[i + step];
                }
            }
            lanes[0]
        };
        let inverse = mass.recip();
        for p in scores {
            *p *= inverse;
        }
    }
}

// MKL's FP32 BMM uses four columns at a time for the small [6,N,256]
// attention product. Its final one to three columns use eight reduction
// lanes. The larger N path uses two 128-wide fused panels.
fn fp32_score(q: &[f32], body: &[f32], pe: &[f32], column: usize, columns: usize) -> f32 {
    let mut key = [0f32; QK];
    key[..NOPE].copy_from_slice(body);
    key[NOPE..].copy_from_slice(pe);
    if columns >= 12 {
        return q
            .chunks(128)
            .zip(key.chunks(128))
            .map(|(x, w)| {
                x.iter()
                    .zip(w)
                    .fold(0f32, |sum, (&x, &w)| x.mul_add(w, sum))
            })
            .sum();
    }
    let lanes = if column < columns / 4 * 4 { 4 } else { 8 };
    let mut sums = [0f32; 8];
    for (x, w) in q.chunks(lanes).zip(key.chunks(lanes)) {
        for ((sum, &v), &k) in sums.iter_mut().zip(x).zip(w) {
            *sum += v * k;
        }
    }
    if lanes == 8 {
        for i in 0..4 {
            sums[i] += sums[i + 4];
        }
    }
    (sums[0] + sums[2]) + (sums[1] + sums[3])
}

fn rotate(row: &mut [f32], frequencies: &[(f32, f32); ROPE / 2], a: Arithmetic) {
    for (pair, &(s, c)) in row.as_chunks_mut::<2>().0.iter_mut().zip(frequencies) {
        let (x, y) = (pair[0], pair[1]);
        pair[0] = a.cast(x * c - y * s);
        pair[1] = a.cast(y * c + x * s);
    }
}

fn add(dst: &mut [f32], delta: &[f32], a: Arithmetic) {
    for (v, &d) in dst.iter_mut().zip(delta) {
        *v = a.cast(*v + d);
    }
}
