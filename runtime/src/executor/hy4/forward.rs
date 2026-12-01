use super::capture::{Array, Boundary};
use super::math::{
    Arithmetic, Math, dot, dot4, inv_rms, rms, rms_affine, sigmoid, silu, vector_exp,
    vector_sigmoid,
};
use super::weights::{FP8, RankWeights};
use super::{EXPERTS, HIDDEN, STREAM_WIDTH, STREAMS, VOCAB};
use crate::execution_package::DType::{Bf16, F32};
use crate::hy4_engram::{self as engram, EngramHost, TokenHistory};

const NORM_EPS: f32 = 1e-5;
const HC_EPS: f32 = 1e-6;
const Q_RANK: usize = 1024;
const KV_RANK: usize = 512;
const NOPE: usize = 192;
const ROPE: usize = 64;
const QK: usize = NOPE + ROPE;
const VALUE: usize = 256;
const KV: usize = NOPE + VALUE;
const LATENT: usize = 1536;
const TOP_K: usize = 16;

pub(super) struct Layer<'r, 'ctx> {
    pub index: usize,
    pub weights: &'r RankWeights,
    pub math: &'r Math<'ctx>,
}

impl Layer<'_, '_> {
    fn name(&self, key: &str) -> String {
        format!("model.layers.{}.{key}", self.index)
    }

    fn vector(&self, key: &str, n: usize) -> Result<Vec<f32>, String> {
        self.weights.small(&self.name(key), Bf16, &[n])
    }

    fn norm(&self, key: &str, x: &mut [f32], n: usize) -> Result<(), String> {
        rms(x, &self.vector(key, n)?, NORM_EPS, self.math.arithmetic());
        Ok(())
    }

    fn linear(&self, key: &str, x: &[f32], n: usize, k: usize) -> Result<Vec<f32>, String> {
        self.math
            .project(x, self.weights.matrix(&self.name(key), n, k, None)?)
    }

    fn hc(&self, which: &str, streams: &[f32]) -> Result<(Vec<f32>, Vec<f32>), String> {
        let key = self.name(&format!("hc_{which}_layer.hc_pre.hc"));
        let (hidden, post) = hyper_mix(self.weights, &key, streams, true, self.math.arithmetic())?;
        Ok((hidden, post))
    }

    pub fn run(&self, state: &mut Boundary, trace: bool) -> Result<(), String> {
        if let Some(memory) = self.weights.engrams.get(&self.index) {
            self.engram(memory, state, trace)?;
        }
        let (mut x, post) = self.hc("attn", &state.streams)?;
        self.norm("input_layernorm.weight", &mut x, HIDDEN)?;
        let mut x = self.attention(&x, state, trace)?;
        self.norm("self_attn.post_proj_norm.weight", &mut x, HIDDEN)?;
        inject(&mut state.streams, &x, &post, self.math.arithmetic());

        let (mut x, post) = self.hc("mlp", &state.streams)?;
        self.norm("post_attention_layernorm.weight", &mut x, HIDDEN)?;
        let output = if self.index == 0 {
            let mut dense = self.mlp("mlp", &x, 13824)?;
            self.norm("mlp.post_fc2_norm.weight", &mut dense, HIDDEN)?;
            dense
        } else {
            self.moe(&x, state, trace)?
        };
        inject(&mut state.streams, &output, &post, self.math.arithmetic());
        if !state.streams.iter().all(|v| v.is_finite()) {
            return Err(format!("non-finite stream after Hy4 layer {}", self.index));
        }
        state.next_layer = self.index + 1;
        if trace {
            state.outputs.insert(
                format!("layer.{}.streams", self.index),
                Array::F32(
                    vec![1, state.ids.len(), STREAMS, HIDDEN],
                    state.streams.clone(),
                ),
            );
        }
        Ok(())
    }

    fn attention(&self, x: &[f32], state: &mut Boundary, trace: bool) -> Result<Vec<f32>, String> {
        let tokens = state.ids.len();
        let a = self.math.arithmetic();
        let indexed = self.index == 0 || self.index % 4 == 1;
        let heads = if indexed { 32 } else { 64 };
        let inverse = crate::executor::hy4_resident::inverse_frequencies(indexed);
        let mut qa = self.linear("self_attn.q_a_proj", x, Q_RANK, HIDDEN)?;
        self.norm("self_attn.q_a_layernorm.weight", &mut qa, Q_RANK)?;
        let mut q = self.linear("self_attn.q_b_proj", &qa, heads * QK, Q_RANK)?;
        if trace {
            trace_projection(state, self.index, "q_b_proj", &qa, Q_RANK, &q, heads * QK);
        }
        let raw = self.linear("self_attn.kv_a_proj_with_mqa", x, KV_RANK + ROPE, HIDDEN)?;
        let mut latent = Vec::with_capacity(tokens * KV_RANK);
        let mut rope = Vec::with_capacity(tokens * ROPE);
        for (t, row) in raw.chunks_exact(KV_RANK + ROPE).enumerate() {
            latent.extend_from_slice(&row[..KV_RANK]);
            rope.extend_from_slice(&row[KV_RANK..]);
            let mut frequencies = [(0., 0.); ROPE / 2];
            for (pair, &bits) in frequencies.iter_mut().zip(inverse) {
                *pair = (t as f32 * f32::from_bits(bits)).sin_cos();
            }
            rotate(&mut rope[t * ROPE..(t + 1) * ROPE], &frequencies, a);
            for head in q[t * heads * QK..(t + 1) * heads * QK].chunks_exact_mut(QK) {
                rotate(&mut head[NOPE..], &frequencies, a);
            }
        }
        self.norm("self_attn.kv_a_layernorm.weight", &mut latent, KV_RANK)?;
        let expanded = self.linear("self_attn.kv_b_proj", &latent, heads * KV, KV_RANK)?;
        let gate = self.linear("self_attn.linear_gate", x, heads * VALUE, HIDDEN)?;
        if trace {
            trace_projection(
                state,
                self.index,
                "linear_gate",
                x,
                HIDDEN,
                &gate,
                heads * VALUE,
            );
        }
        let sinks =
            self.weights
                .small(&self.name("self_attn.learnable_sink_param"), F32, &[heads])?;
        let mut v = vec![0.; tokens * heads * VALUE];
        let mut scores = Vec::with_capacity(tokens);
        for t in 0..tokens {
            // The pinned compressed indexer returns the causal mask unchanged through 2048
            // positions. The bound at admission guarantees exactly this branch for DSA.
            let first = if indexed {
                0
            } else {
                (t + 1).saturating_sub(512)
            };
            for (h, &sink) in sinks.iter().enumerate() {
                let index = t * heads + h;
                let query = &q[index * QK..(index + 1) * QK];
                scores.clear();
                let mut peak = sink;
                for s in first..=t {
                    let start = (s * heads + h) * KV;
                    let key_nope = &expanded[start..start + NOPE];
                    let key_rope = &rope[s * ROPE..(s + 1) * ROPE];
                    let qk = if a == Arithmetic::Fp32 {
                        qk_fp32(query, key_nope, key_rope, tokens)
                    } else {
                        dot(&query[..NOPE], key_nope) + dot(&query[NOPE..], key_rope)
                    };
                    let score = a.cast(a.cast(qk) * 0.0625);
                    scores.push(score);
                    peak = peak.max(score);
                }
                let mut denominator = 0.;
                for score in &mut scores {
                    *score = vector_exp(*score - peak, a);
                    denominator += *score;
                }
                let inverse = (denominator + vector_exp(sink - peak, a)).recip();
                let out = &mut v[index * VALUE..(index + 1) * VALUE];
                for (s, score) in (first..=t).zip(&scores) {
                    let prob = a.cast(score * inverse);
                    let start = (s * heads + h) * KV + NOPE;
                    for (dest, val) in out.iter_mut().zip(&expanded[start..start + VALUE]) {
                        *dest += prob * val;
                    }
                }
                for (dest, g) in out
                    .iter_mut()
                    .zip(&gate[index * VALUE..(index + 1) * VALUE])
                {
                    *dest = a.cast(a.cast(*dest) * a.cast(vector_sigmoid(*g, a)));
                }
            }
        }
        if trace && indexed {
            state.outputs.insert(
                format!("layer.{}.selected", self.index),
                Array::I64(vec![tokens], (0..tokens as i64).collect()),
            );
        }
        if matches!(self.index, 25 | 29 | 33 | 37 | 41) {
            let prefix = format!("history.{}", self.index);
            state.outputs.insert(
                format!("{prefix}.latent"),
                Array::F32(vec![1, 1, tokens, KV_RANK], latent),
            );
            state.outputs.insert(
                format!("{prefix}.rope"),
                Array::F32(vec![1, 1, tokens, ROPE], rope),
            );
            state.outputs.insert(
                format!("{prefix}.selected"),
                Array::I64(vec![tokens], (0..tokens as i64).collect()),
            );
        }
        let out = self.linear("self_attn.o_proj", &v, HIDDEN, heads * VALUE)?;
        if trace {
            trace_projection(state, self.index, "o_proj", &v, heads * VALUE, &out, HIDDEN);
        }
        Ok(out)
    }

    fn mlp(&self, prefix: &str, x: &[f32], inner: usize) -> Result<Vec<f32>, String> {
        let mut gate = self.linear(&format!("{prefix}.gate_proj"), x, inner, HIDDEN)?;
        let up = self.linear(&format!("{prefix}.up_proj"), x, inner, HIDDEN)?;
        for (g, u) in gate.iter_mut().zip(up) {
            let a = self.math.arithmetic();
            *g = a.cast(a.cast(silu(*g, a)) * u);
        }
        self.linear(&format!("{prefix}.down_proj"), &gate, HIDDEN, inner)
    }

    fn moe(&self, x: &[f32], state: &mut Boundary, trace: bool) -> Result<Vec<f32>, String> {
        // The trained router evaluates both operands in FP32 even when the backbone uses BF16.
        let a = self.math.arithmetic();
        let weights = self
            .weights
            .matrix(&self.name("mlp.gate"), EXPERTS, HIDDEN, None)?;
        let logits = Math::CpuF32.project(x, weights)?;
        let bias = self.weights.small(
            &self.name("mlp.gate.e_score_correction_bias"),
            F32,
            &[EXPERTS],
        )?;
        let mut gather = vec![Vec::new(); EXPERTS];
        let mut ids = Vec::new();
        let mut probs = Vec::new();
        for (t, row) in logits.chunks_exact(EXPERTS).enumerate() {
            for (e, prob) in route(row, &bias) {
                gather[e].push((t, prob));
                if trace {
                    ids.push(e as i64);
                    probs.push(prob);
                }
            }
        }
        let routed = self.linear("mlp.routed_expert_down_proj", x, LATENT, HIDDEN)?;
        let mut accumulated = vec![0.; routed.len()];
        for (e, rows) in gather.iter().enumerate().filter(|(_, r)| !r.is_empty()) {
            let project = |key, input: &[f32]| {
                let key = self.name(&format!("mlp.experts.{key}_proj"));
                self.math
                    .project(input, self.weights.matrix(&key, LATENT, LATENT, Some(e))?)
            };
            let mut inputs = Vec::with_capacity(rows.len() * LATENT);
            for &(t, _) in rows {
                inputs.extend_from_slice(&routed[t * LATENT..(t + 1) * LATENT]);
            }
            let mut gate = project("gate", &inputs)?;
            let up = project("up", &inputs)?;
            for (g, u) in gate.iter_mut().zip(up) {
                let capped = g.min(10.);
                *g = a.cast(a.cast(silu(capped, a)) * u.clamp(-10., 10.));
            }
            let down = project("down", &gate)?;
            for (&(t, prob), row) in rows.iter().zip(down.chunks_exact(LATENT)) {
                for (dest, v) in accumulated[t * LATENT..(t + 1) * LATENT]
                    .iter_mut()
                    .zip(row)
                {
                    *dest = a.cast(*dest + a.cast(prob * v));
                }
            }
        }
        let mut output = self.linear("mlp.routed_expert_up_proj", &accumulated, HIDDEN, LATENT)?;
        let shared = self.mlp("mlp.shared_experts", x, LATENT)?;
        for (o, s) in output.iter_mut().zip(shared) {
            *o = a.cast(*o + s);
        }
        self.norm("mlp.combine_output_norm.weight", &mut output, HIDDEN)?;
        if trace {
            let prefix = format!("layer.{}", self.index);
            let tokens = state.ids.len();
            state.outputs.insert(
                format!("{prefix}.router_logits"),
                Array::F32(vec![tokens, EXPERTS], logits),
            );
            state.outputs.insert(
                format!("{prefix}.expert_weights"),
                Array::F32(vec![tokens, TOP_K], probs),
            );
            state.outputs.insert(
                format!("{prefix}.expert_ids"),
                Array::I64(vec![tokens, TOP_K], ids),
            );
        }
        Ok(output)
    }

    fn engram(&self, memory: &EngramHost, state: &mut Boundary, trace: bool) -> Result<(), String> {
        let mut history = TokenHistory::default();
        let grams: Vec<_> = state
            .ids
            .iter()
            .map(|&id| history.push(id as u32, None))
            .collect();
        let a = self.math.arithmetic();
        let tokens = grams.len();
        if trace {
            let masked_rows = state.math_version == super::MathVersion::Production;
            state.outputs.insert(
                format!("layer.{}.engram_rows", self.index),
                Array::I64(
                    vec![1, tokens, engram::HEADS],
                    grams
                        .iter()
                        .flat_map(|&g| {
                            if masked_rows && !g.active() {
                                [-1; engram::HEADS]
                            } else {
                                memory.row_ids(g).map(i64::from)
                            }
                        })
                        .collect(),
                ),
            );
        }
        let mut codes = vec![0; tokens * engram::WIDTH];
        let mut scales = vec![0.; tokens * engram::HEADS];
        memory.gather_raw_into(&grams, &mut codes, &mut scales)?;
        let mut rows = vec![0.; codes.len()];
        for h in 0..engram::HEADS {
            let gain = self.vector(
                &format!("engram_layer.lookup_per_head_norms.{h}.weight"),
                engram::HEAD_DIM,
            )?;
            for t in 0..tokens {
                let idx = t * engram::HEADS + h;
                let range = idx * engram::HEAD_DIM..(idx + 1) * engram::HEAD_DIM;
                let row = &mut rows[range.clone()];
                for (v, &c) in row.iter_mut().zip(&codes[range]) {
                    *v = a.cast(FP8[c as usize] * scales[idx]);
                }
                engram_norm(row, &gain, a);
            }
        }
        let project = |key: &str| -> Result<Vec<f32>, String> {
            let weight = self
                .weights
                .matrix(&self.name(key), HIDDEN, engram::WIDTH, None)?;
            let mut result = self.math.project_f32(&rows, weight)?;
            let bias = self.vector(&format!("{key}.bias"), HIDDEN)?;
            for row in result.chunks_exact_mut(HIDDEN) {
                for (v, b) in row.iter_mut().zip(&bias) {
                    *v = a.cast(*v + b);
                }
            }
            Ok(result)
        };
        let mut signal = project("engram_layer.value_proj")?;
        let gamma = self.vector("engram_layer.unified_pre_gamma", HIDDEN)?;
        rms(&mut signal, &gamma, f32::EPSILON, a);
        let mut query = vec![0.; HIDDEN];
        for hc in 0..STREAMS {
            let mut key = project(&format!("engram_layer.key_projs.{hc}"))?;
            let kn = self.vector(&format!("engram_layer.norm_key.{hc}.weight"), HIDDEN)?;
            let qn = self.vector(&format!("engram_layer.norm_query.{hc}.weight"), HIDDEN)?;
            let branch =
                self.vector(&format!("engram_layer.unified_per_hc_scales.{hc}"), HIDDEN)?;
            engram_norm(&mut key, &kn, a);
            for (t, gram) in grams.iter().enumerate() {
                if !gram.active() {
                    continue;
                }
                let start = (t * STREAMS + hc) * HIDDEN;
                let stream = &mut state.streams[start..start + HIDDEN];
                query.copy_from_slice(stream);
                engram_norm(&mut query, &qn, a);
                let key_row = &key[t * HIDDEN..(t + 1) * HIDDEN];
                for (q, k) in query.iter_mut().zip(key_row) {
                    *q = a.cast(*q * k);
                }
                let dot = if a == Arithmetic::Fp32 {
                    super::math::ordered_sum(&query, |x| x)
                        * ((HIDDEN as f64).sqrt().recip() as f32)
                } else {
                    a.cast(a.cast(query.iter().sum()) / (HIDDEN as f32).sqrt())
                };
                let gate = if dot == 0. {
                    0.5
                } else {
                    a.cast(sigmoid(
                        a.cast(dot.abs().max(a.cast(1e-6)).sqrt()).copysign(dot),
                    ))
                };
                for ((v, b), s) in stream
                    .iter_mut()
                    .zip(&branch)
                    .zip(&signal[t * HIDDEN..(t + 1) * HIDDEN])
                {
                    *v = a.cast(*v + a.cast(a.cast(gate * s) + a.cast(b * s)));
                }
            }
        }
        Ok(())
    }
}

fn trace_projection(
    state: &mut Boundary,
    layer: usize,
    name: &str,
    input: &[f32],
    k: usize,
    output: &[f32],
    n: usize,
) {
    for (suffix, data, width) in [("last_input", input, k), ("last_output", output, n)] {
        state.outputs.insert(
            format!("layer.{layer}.{name}.{suffix}"),
            Array::F32(vec![1, 1, width], data[data.len() - width..].to_vec()),
        );
    }
}

// torch.nn.RMSNorm keeps its affine multiply in FP32, unlike the backbone RMSNorm.
fn engram_norm(x: &mut [f32], gain: &[f32], a: Arithmetic) {
    rms_affine(x, gain, f32::EPSILON, a)
}

fn rotate(row: &mut [f32], frequencies: &[(f32, f32)], a: Arithmetic) {
    for (pair, &(sin, cos)) in row.chunks_exact_mut(2).zip(frequencies) {
        let (x, y) = (pair[0], pair[1]);
        pair[0] = a.cast(x * cos - y * sin);
        pair[1] = a.cast(y * cos + x * sin);
    }
}

// The pinned eager bmm reduces the concatenated non-rotary and rotary key.
// Its single-position path is scalar; the three-position fixture uses eight lanes.
fn qk_fp32(query: &[f32], key_nope: &[f32], key_rope: &[f32], rows: usize) -> f32 {
    if rows == 1 {
        return query
            .iter()
            .zip(key_nope.iter().chain(key_rope))
            .fold(0., |sum, (q, k)| sum + q * k);
    }
    let mut lanes = [0.; 8];
    for (q, k) in query
        .chunks_exact(8)
        .zip(key_nope.chunks_exact(8).chain(key_rope.chunks_exact(8)))
    {
        for i in 0..8 {
            lanes[i] += q[i] * k[i];
        }
    }
    ((lanes[0] + lanes[4]) + (lanes[2] + lanes[6]))
        + ((lanes[1] + lanes[5]) + (lanes[3] + lanes[7]))
}

fn route(logits: &[f32], bias: &[f32]) -> Vec<(usize, f32)> {
    let mut candidates: Vec<_> = logits
        .iter()
        .zip(bias)
        .enumerate()
        .map(|(i, (&l, &b))| {
            let prob = vector_sigmoid(l, Arithmetic::Fp32);
            (i, prob + b, prob)
        })
        .collect();
    // HF keeps the router in FP32 for both backbones. CPU topk(sorted=false)
    // supplies the reduction order. A one-bit change to an FP32 weight can
    // move a trained expert output across its BF16 rounding midpoint.
    partition_topk(&mut candidates);
    let total = (0..8)
        .map(|i| candidates[i].2 + candidates[i + 8].2)
        .sum::<f32>()
        + 1e-20;
    let chosen = &candidates[..TOP_K];
    chosen
        .iter()
        .map(|&(i, _, p)| (i, p / total * 3.998))
        .collect()
}

#[test]
fn router_preserves_hf_unsorted_fp32_sum_for_bf16_expert_products() {
    let logits: Vec<_> = (0..512)
        .map(|i| (((i * 179 + 17) % 521) as f32 - 260.) / 64.)
        .collect();
    let bias: Vec<_> = (0..512)
        .map(|i| (((i * 71 + 13) % 109) as f32 - 54.) / 512.)
        .collect();
    let result = route(&logits, &bias);
    // Pinned HF sigmoid, unsorted top-k and (scores / scores.sum()) * 3.998.
    let ids = [
        477, 250, 253, 256, 445, 448, 451, 474, 52, 61, 58, 55, 480, 279, 471, 276,
    ];
    let weights = [
        0x3e7f7d79, 0x3e800f06, 0x3e80eb9a, 0x3e819975, 0x3e7fdf3b, 0x3e80d2cd, 0x3e8185ef,
        0x3e7d259b, 0x3e7e3d32, 0x3e81ac66, 0x3e8103ad, 0x3e802d88, 0x3e80ac32, 0x3e7d7862,
        0x3e7a3351, 0x3e7a9b2f,
    ];
    for ((id, weight), (expected_id, bits)) in result.into_iter().zip(ids.into_iter().zip(weights))
    {
        assert_eq!((id, weight.to_bits()), (expected_id, bits));
    }
}

// Median-of-three quickselect with the same pivot and tie ordering as the
// pinned ATen CPU top-k. The router always selects 16 out of 512 finite scores.
fn partition_topk(candidates: &mut [(usize, f32, f32)]) {
    let mut lo = 0;
    let mut hi = candidates.len();
    while hi - lo > 3 {
        let (a, b, c) = (lo + 1, lo + (hi - lo) / 2, hi - 1);
        let score = |i: usize| candidates[i].1;
        let median = if score(a) > score(b) {
            if score(b) > score(c) {
                b
            } else if score(a) > score(c) {
                c
            } else {
                a
            }
        } else if score(a) > score(c) {
            a
        } else if score(b) > score(c) {
            c
        } else {
            b
        };
        candidates.swap(lo, median);
        let pivot = candidates[lo].1;
        let mut left = lo + 1;
        let mut right = hi;
        loop {
            while candidates[left].1 > pivot {
                left += 1;
            }
            right -= 1;
            while candidates[right].1 < pivot {
                right -= 1;
            }
            if left >= right {
                break;
            }
            candidates.swap(left, right);
            left += 1;
        }
        if left < TOP_K {
            lo = left;
        } else {
            hi = left;
        }
    }
    candidates[lo..hi].sort_by(|a, b| b.1.total_cmp(&a.1));
}

fn hyper_mix(
    weights: &RankWeights,
    key: &str,
    streams: &[f32],
    post: bool,
    a: Arithmetic,
) -> Result<(Vec<f32>, Vec<f32>), String> {
    let groups = if post { 2 } else { 1 };
    let n = groups * STREAMS;
    let f = weights.small(&format!("{key}_fn"), F32, &[n, STREAM_WIDTH])?;
    let scale = weights.small(&format!("{key}_scale"), F32, &[groups])?;
    let base = weights.small(&format!("{key}_base"), F32, &[n])?;
    let mut output = Vec::with_capacity(streams.len() / STREAMS);
    let mut mix = Vec::new();
    for row in streams.chunks_exact(STREAM_WIDTH) {
        let inv = inv_rms(row, NORM_EPS);
        let mut hidden = vec![0.; HIDDEN];
        for (i, w) in f.chunks_exact(STREAM_WIDTH).enumerate() {
            let p = sigmoid(
                dot4(row, w, streams.len() == STREAM_WIDTH) * inv * scale[i / STREAMS] + base[i],
            );
            if i < STREAMS {
                let pre = p + HC_EPS;
                for (v, x) in hidden.iter_mut().zip(&row[i * HIDDEN..(i + 1) * HIDDEN]) {
                    *v += pre * x;
                }
            } else {
                mix.push(2. * p + HC_EPS);
            }
        }
        output.extend(hidden.into_iter().map(|v| a.cast(v)));
    }
    Ok((output, mix))
}

fn inject(streams: &mut [f32], x: &[f32], post: &[f32], a: Arithmetic) {
    for (t, row) in x.chunks_exact(HIDDEN).enumerate() {
        for h in 0..STREAMS {
            let i = t * STREAMS + h;
            for (v, y) in streams[i * HIDDEN..(i + 1) * HIDDEN].iter_mut().zip(row) {
                *v = a.cast(post[i] * y + *v);
            }
        }
    }
}

pub(super) fn head(
    weights: &RankWeights,
    math: &Math<'_>,
    streams: &[f32],
) -> Result<(Vec<f32>, Vec<f32>), String> {
    let (mut hidden, _) = hyper_mix(
        weights,
        "model.hc_head.hc_head",
        streams,
        false,
        math.arithmetic(),
    )?;
    rms(
        &mut hidden,
        &weights.small("model.norm.weight", Bf16, &[HIDDEN])?,
        NORM_EPS,
        math.arithmetic(),
    );
    let logits = math.project_head(&hidden, weights.matrix("lm_head", VOCAB, HIDDEN, None)?)?;
    if !logits.iter().all(|v| v.is_finite()) {
        return Err("non-finite Hy4 logits".into());
    }
    Ok((hidden, logits))
}
