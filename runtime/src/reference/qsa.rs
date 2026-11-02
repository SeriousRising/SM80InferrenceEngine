//! CPU reference for a QSA (full-attention) decoder layer from a `qsa_decode` package; the same
//! algorithm and BF16 cache rounding as `tools/reference_qsa.py`. HC and MoE reuse the layer-0
//! reference's code on this layer's weights.

use super::{
    ExpertWeights, GROUP_SIZE, HyperConnection, Layer0Config, Layer0Reference, RMS_NORM_EPS,
    ReferenceError, combine, decode_bf16, dimensions, linear, rms_norm, sigmoid,
};
use crate::execution_package::{DType, ExecutionShape, Layout, ValidatedPackage};
use std::borrow::Cow;
use std::cmp::Ordering;

/// Hyperparameters the package does not carry; its `config_sha256` pins the config.json they come
/// from (`rope_parameters.rope_theta`, `head_dim * partial_rotary_factor`, `indexer_budget`).
pub const ROPE_THETA: f32 = 1.0e7;
pub const ROTARY_DIM: usize = 64;
pub const INDEX_TOPK: usize = 2048;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QsaDims {
    pub hidden_size: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
    pub rope_theta: f32,
    pub index_heads: usize,
    pub index_head_dim: usize,
    pub index_topk: usize,
    pub compress_ratio: usize,
    pub ring_rows: usize,
}

impl QsaDims {
    pub fn block_topk(&self) -> usize {
        self.index_topk / self.compress_ratio
    }

    /// Token-index columns of a packed selection row; the valid count follows them.
    pub fn selection_width(&self) -> usize {
        self.index_topk + self.compress_ratio - 1
    }

    pub fn qkv_rows(&self) -> usize {
        2 * self.num_heads * self.head_dim + 2 * self.num_kv_heads * self.head_dim
    }

    pub fn index_rows(&self) -> usize {
        (self.index_heads + 1) * self.index_head_dim
    }
}

/// One request's caches addressed by position, holding BF16-rounded values.
#[derive(Clone, Debug, PartialEq)]
pub struct QsaCache {
    dims: QsaDims,
    pub key: Vec<f32>,
    pub value: Vec<f32>,
    pub ring: Vec<f32>,
    pub compressed: Vec<f32>,
}

impl QsaCache {
    pub fn new(dims: QsaDims) -> Self {
        Self {
            dims,
            key: Vec::new(),
            value: Vec::new(),
            ring: vec![0.0; dims.ring_rows * dims.index_head_dim],
            compressed: Vec::new(),
        }
    }

    pub fn reserve(&mut self, positions: usize) {
        let d = &self.dims;
        let row = d.num_kv_heads * d.head_dim;
        if self.key.len() < positions * row {
            self.key.resize(positions * row, 0.0);
            self.value.resize(positions * row, 0.0);
        }
        let blocks = positions / d.compress_ratio + 1;
        if self.compressed.len() < blocks * d.index_head_dim {
            self.compressed.resize(blocks * d.index_head_dim, 0.0);
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct QsaTokenOutput {
    pub projected_index: Vec<f32>,
    pub query: Vec<f32>,
    pub key: Vec<f32>,
    pub value: Vec<f32>,
    pub output_gate: Vec<f32>,
    pub index_query: Vec<f32>,
    pub compressed_key: Option<Vec<f32>>,
    pub selected: Vec<i32>,
    pub attn_output: Vec<f32>,
    pub output: Vec<f32>,
}

pub struct QsaAttention {
    pub dims: QsaDims,
    /// `[qkv_rows + index_rows, hidden]`: per head Q then gate, K, V, indexer Q heads, indexer K.
    pub qkv_index: Vec<f32>,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    pub index_q_norm: Vec<f32>,
    pub index_k_norm: Vec<f32>,
    pub o_proj: Vec<f32>,
}

impl QsaAttention {
    /// One token in step order: earlier tokens of the step must already be in `cache`.
    pub fn token(&self, input: &[f32], position: usize, cache: &mut QsaCache) -> QsaTokenOutput {
        let d = &self.dims;
        let rows = d.qkv_rows() + d.index_rows();
        let projected = linear(input, &self.qkv_index, rows, d.hidden_size);
        let mut output = self.from_projections(
            &projected[..d.qkv_rows()],
            &projected[d.qkv_rows()..],
            position,
            cache,
        );
        output.output = linear(
            &output.attn_output,
            &self.o_proj,
            d.hidden_size,
            d.num_heads * d.head_dim,
        );
        output
    }

    /// Everything between the input projections and o_proj (`output` stays empty).
    pub fn from_projections(
        &self,
        qkv: &[f32],
        index: &[f32],
        position: usize,
        cache: &mut QsaCache,
    ) -> QsaTokenOutput {
        let d = self.dims;
        let (hd, di, r) = (d.head_dim, d.index_head_dim, d.compress_ratio);
        cache.reserve(position + 1);
        let (cos, sin) = rope_cos_sin(position, d.rotary_dim, d.rope_theta);

        let mut query = vec![0.0; d.num_heads * hd];
        let mut output_gate = vec![0.0; d.num_heads * hd];
        for head in 0..d.num_heads {
            let source = &qkv[head * 2 * hd..(head + 1) * 2 * hd];
            rms_norm(
                &source[..hd],
                &self.q_norm,
                RMS_NORM_EPS,
                true,
                &mut query[head * hd..(head + 1) * hd],
            );
            output_gate[head * hd..(head + 1) * hd].copy_from_slice(&source[hd..]);
        }
        apply_rope(&mut query, hd, &cos, &sin, d.rotary_dim);
        let kv_start = 2 * d.num_heads * hd;
        let kv_width = d.num_kv_heads * hd;
        let mut key = vec![0.0; kv_width];
        for head in 0..d.num_kv_heads {
            let span = head * hd..(head + 1) * hd;
            rms_norm(
                &qkv[kv_start + span.start..kv_start + span.end],
                &self.k_norm,
                RMS_NORM_EPS,
                true,
                &mut key[span],
            );
        }
        apply_rope(&mut key, hd, &cos, &sin, d.rotary_dim);
        let value = qkv[kv_start + kv_width..kv_start + 2 * kv_width].to_vec();
        let row = position * kv_width;
        for (target, &source) in cache.key[row..row + kv_width].iter_mut().zip(&key) {
            *target = bf16_round(source);
        }
        for (target, &source) in cache.value[row..row + kv_width].iter_mut().zip(&value) {
            *target = bf16_round(source);
        }

        let mut index_query = vec![0.0; d.index_heads * di];
        for head in 0..d.index_heads {
            let span = head * di..(head + 1) * di;
            rms_norm(
                &index[span.clone()],
                &self.index_q_norm,
                RMS_NORM_EPS,
                true,
                &mut index_query[span],
            );
        }
        apply_rope(&mut index_query, di, &cos, &sin, d.rotary_dim);
        let ring_row = (position % d.ring_rows) * di;
        for (target, &source) in cache.ring[ring_row..ring_row + di]
            .iter_mut()
            .zip(&index[d.index_heads * di..])
        {
            *target = bf16_round(source);
        }
        let mut compressed_key = None;
        if (position + 1).is_multiple_of(r) {
            let first = position + 1 - r;
            let mut pooled = vec![0.0_f32; di];
            for member in first..=position {
                let row = (member % d.ring_rows) * di;
                for (sum, &value) in pooled.iter_mut().zip(&cache.ring[row..row + di]) {
                    *sum += value;
                }
            }
            // vLLM pools in float32 and stores the mean as BF16 before the RMSNorm.
            let pooled: Vec<f32> = pooled
                .iter()
                .map(|sum| bf16_round(sum / r as f32))
                .collect();
            let mut normed = vec![0.0; di];
            rms_norm(&pooled, &self.index_k_norm, RMS_NORM_EPS, true, &mut normed);
            let (first_cos, first_sin) = rope_cos_sin(first, d.rotary_dim, d.rope_theta);
            apply_rope(&mut normed, di, &first_cos, &first_sin, d.rotary_dim);
            let block = (position / r) * di;
            for (target, &source) in cache.compressed[block..block + di].iter_mut().zip(&normed) {
                *target = bf16_round(source);
            }
            compressed_key = Some(normed);
        }

        let visible = (position + 1) / r;
        let scores: Vec<f32> = (0..visible)
            .map(|block| {
                let key = &cache.compressed[block * di..(block + 1) * di];
                index_query
                    .chunks_exact(di)
                    .map(|query| super::dot(query, key).max(0.0))
                    .sum()
            })
            .collect();
        let selected = packed_selection(&select_blocks(&scores, d.block_topk()), position, &d);
        let count = selected[selected.len() - 1] as usize;
        let attn_output = self.attend(&query, &output_gate, &selected[..count], cache);
        QsaTokenOutput {
            projected_index: index.to_vec(),
            query,
            key,
            value,
            output_gate,
            index_query,
            compressed_key,
            selected,
            attn_output,
            output: Vec::new(),
        }
    }

    /// Gated GQA over the cached positions `tokens`: query/gate `[heads * head_dim]`.
    pub fn attend(
        &self,
        query: &[f32],
        gate: &[f32],
        tokens: &[i32],
        cache: &QsaCache,
    ) -> Vec<f32> {
        let d = &self.dims;
        let hd = d.head_dim;
        let group = d.num_heads / d.num_kv_heads;
        let scale = (hd as f32).sqrt();
        let mut output = vec![0.0; d.num_heads * hd];
        for head in 0..d.num_heads {
            let kv_head = head / group;
            let q = &query[head * hd..(head + 1) * hd];
            let row = |position: i32| (position as usize * d.num_kv_heads + kv_head) * hd;
            let logits: Vec<f32> = tokens
                .iter()
                .map(|&position| {
                    super::dot(q, &cache.key[row(position)..row(position) + hd]) / scale
                })
                .collect();
            let maximum = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let weights: Vec<f32> = logits.iter().map(|logit| (logit - maximum).exp()).collect();
            let total = weights.iter().sum::<f32>();
            let target = &mut output[head * hd..(head + 1) * hd];
            for (&position, &weight) in tokens.iter().zip(&weights) {
                let value = &cache.value[row(position)..row(position) + hd];
                for (sum, &v) in target.iter_mut().zip(value) {
                    *sum += weight / total * v;
                }
            }
            for (value, &g) in target.iter_mut().zip(&gate[head * hd..(head + 1) * hd]) {
                *value *= sigmoid(g);
            }
        }
        output
    }
}

/// Round to the nearest BF16 (ties to even), kept as f32.
pub fn bf16_round(value: f32) -> f32 {
    let bits = value.to_bits();
    f32::from_bits((bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff_0000)
}

/// BF16-rounded cos/sin for one position; vLLM keeps its RoPE cache in BF16.
pub fn rope_cos_sin(position: usize, rotary_dim: usize, theta: f32) -> (Vec<f32>, Vec<f32>) {
    (0..rotary_dim / 2)
        .map(|lane| {
            let inverse = 1.0 / theta.powf((2 * lane) as f32 / rotary_dim as f32);
            let angle = position as f32 * inverse;
            (bf16_round(angle.cos()), bf16_round(angle.sin()))
        })
        .unzip()
}

/// NeoX partial RoPE on the leading `rotary_dim` lanes of every `width`-wide head in `values`.
fn apply_rope(values: &mut [f32], width: usize, cos: &[f32], sin: &[f32], rotary_dim: usize) {
    let half = rotary_dim / 2;
    for head in values.chunks_exact_mut(width) {
        for lane in 0..half {
            let (first, second) = (head[lane], head[lane + half]);
            head[lane] = first * cos[lane] - second * sin[lane];
            head[lane + half] = second * cos[lane] + first * sin[lane];
        }
    }
}

/// The `block_topk` largest scores (ties to the lower index), in ascending block order.
pub fn select_blocks(scores: &[f32], block_topk: usize) -> Vec<i32> {
    let mut order: Vec<usize> = (0..scores.len()).collect();
    if scores.len() > block_topk {
        order.sort_by(|&a, &b| {
            scores[b]
                .partial_cmp(&scores[a])
                .unwrap_or(Ordering::Equal)
                .then(a.cmp(&b))
        });
        order.truncate(block_topk);
        order.sort_unstable();
    }
    order.into_iter().map(|block| block as i32).collect()
}

/// vLLM's packed row: selected blocks' tokens, the open group's causal tail, -1 padding, count.
pub fn packed_selection(blocks: &[i32], position: usize, dims: &QsaDims) -> Vec<i32> {
    let r = dims.compress_ratio;
    let tail_start = (position + 1) / r * r;
    let mut row: Vec<i32> = blocks
        .iter()
        .flat_map(|&block| (0..r as i32).map(move |member| block * r as i32 + member))
        .chain(tail_start as i32..=position as i32)
        .collect();
    let count = row.len() as i32;
    row.resize(dims.selection_width(), -1);
    row.push(count);
    row
}

#[derive(Clone, Debug, PartialEq)]
pub struct QsaStepOutput {
    pub streams: Vec<f32>,
    pub pending_block: Vec<f32>,
    pub pending_injection: Vec<f32>,
    pub router_indices: Vec<i32>,
    pub router_weights: Vec<f32>,
    pub attention: Vec<QsaTokenOutput>,
}

pub struct QsaLayerReference<'a> {
    /// Supplies the HC combine/mix and MoE; its GDN weights stay empty.
    layer: Layer0Reference<'a>,
    pub attention: QsaAttention,
}

impl<'a> QsaLayerReference<'a> {
    pub fn from_package(package: &ValidatedPackage<'a>) -> Result<Self, ReferenceError> {
        let ExecutionShape::QsaDecode(shape) = package.manifest().shape else {
            return Err(ReferenceError(
                "package is not a qsa_decode package".to_owned(),
            ));
        };
        let prefix = format!("layers.{}.", shape.layer_index);
        let state = |name: &str| {
            package
                .manifest()
                .states
                .iter()
                .find(|state| state.name == name)
                .map(|state| dimensions(&state.shape))
                .ok_or_else(|| ReferenceError(format!("missing state {name}")))
        };
        let key_state = state("qsa_key")?;
        let ring_state = state("qsa_index_ring")?;
        let compressed_state = state("qsa_index_compressed")?;
        let streams = state("hc_streams")?;
        let shape_of = |suffix: &str| {
            package
                .tensor(&format!("{prefix}{suffix}"))
                .map(|(descriptor, _)| dimensions(&descriptor.shape))
                .ok_or_else(|| ReferenceError(format!("missing tensor {prefix}{suffix}")))
        };
        let fused = shape_of("self_attn.qkv_index_proj.weight")?;
        let o_proj = shape_of("self_attn.o_proj.weight")?;
        let router = shape_of("mlp.gate.weight")?;
        let up = shape_of("attn_hyper_connection.input_mix_weight_up.weight")?;
        let w13 = shape_of("mlp.experts.w13_weight")?;
        if key_state.len() != 3
            || ring_state.len() != 2
            || compressed_state.len() != 2
            || streams.len() != 3
            || fused.len() != 2
            || o_proj.len() != 2
            || w13.len() != 3
        {
            return Err(ReferenceError(
                "unexpected QSA tensor or state rank".to_owned(),
            ));
        }
        let (hidden_size, head_dim, index_head_dim) = (streams[2], key_state[2], ring_state[1]);
        let num_kv_heads = key_state[1];
        let num_heads = o_proj[1] / head_dim;
        let kv_rows = 2 * num_heads * head_dim + 2 * num_kv_heads * head_dim;
        let index_rows = fused[0].saturating_sub(kv_rows);
        let compress_ratio = key_state[0] / compressed_state[0].max(1);
        if index_rows == 0
            || !index_rows.is_multiple_of(index_head_dim)
            || index_rows / index_head_dim < 2
            || fused[1] != hidden_size
            || o_proj[0] != hidden_size
            || compress_ratio * compressed_state[0] != key_state[0]
            || !INDEX_TOPK.is_multiple_of(compress_ratio)
        {
            return Err(ReferenceError("inconsistent QSA dimensions".to_owned()));
        }
        let dims = QsaDims {
            hidden_size,
            num_heads,
            num_kv_heads,
            head_dim,
            rotary_dim: ROTARY_DIM,
            rope_theta: ROPE_THETA,
            index_heads: index_rows / index_head_dim - 1,
            index_head_dim,
            index_topk: INDEX_TOPK,
            compress_ratio,
            ring_rows: ring_state[0],
        };
        let bf16 = |suffix: &str, shape: &[usize]| {
            weights(
                package,
                &format!("{prefix}{suffix}"),
                Layout::RowMajor,
                shape,
            )
        };
        let attention = QsaAttention {
            dims,
            qkv_index: bf16("self_attn.qkv_index_proj.weight", &fused)?,
            q_norm: bf16("self_attn.q_norm.weight", &[head_dim])?,
            k_norm: bf16("self_attn.k_norm.weight", &[head_dim])?,
            index_q_norm: bf16("self_attn.indexer.q_layernorm.weight", &[index_head_dim])?,
            index_k_norm: bf16("self_attn.indexer.k_layernorm.weight", &[index_head_dim])?,
            o_proj: bf16("self_attn.o_proj.weight", &o_proj)?,
        };
        let config = Layer0Config {
            hidden_size,
            hc_count: streams[1],
            hc_lowrank: up[1],
            num_key_heads: 0,
            num_value_heads: 0,
            key_head_dim: 0,
            value_head_dim: 0,
            conv_kernel_size: 0,
            num_experts: router[0],
            top_k: 10.min(router[0]),
            intermediate_size: w13[1] / 2,
            rms_norm_eps: RMS_NORM_EPS,
        };
        let intermediate = config.intermediate_size;
        let hc = |role: &str| hyper_connection(package, &format!("{prefix}{role}"), &config);
        let raw = |suffix: &str, dtype, layout, shape: &[usize]| {
            Ok::<Cow<'_, [u8]>, ReferenceError>(Cow::Borrowed(tensor_bytes(
                package,
                &format!("{prefix}{suffix}"),
                dtype,
                layout,
                shape,
            )?))
        };
        let experts = config.num_experts;
        let layer = Layer0Reference {
            attn: hc("attn_hyper_connection")?,
            mlp: hc("mlp_hyper_connection")?,
            qkvz: Vec::new(),
            ba: Vec::new(),
            conv: Vec::new(),
            dt_bias: Vec::new(),
            a_log: Vec::new(),
            gdn_norm: Vec::new(),
            out: Vec::new(),
            router: bf16("mlp.gate.weight", &router)?,
            shared_expert_gate: bf16("mlp.shared_expert_gate.weight", &[1, hidden_size])?,
            shared_gate_up: bf16(
                "mlp.shared_expert.gate_up_proj.weight",
                &[2 * intermediate, hidden_size],
            )?,
            shared_down: bf16(
                "mlp.shared_expert.down_proj.weight",
                &[hidden_size, intermediate],
            )?,
            experts: ExpertWeights {
                w13: raw(
                    "mlp.experts.w13_weight",
                    DType::U8,
                    Layout::ModeloptNvfp4WeightV1,
                    &w13,
                )?,
                w13_scales: raw(
                    "mlp.experts.w13_weight_scale",
                    DType::Fp8E4m3,
                    Layout::ModeloptNvfp4BlockScaleV1,
                    &[experts, 2 * intermediate, hidden_size / GROUP_SIZE],
                )?,
                w13_globals: raw(
                    "mlp.experts.w13_weight_scale_2",
                    DType::F32,
                    Layout::ModeloptNvfp4GlobalScaleV1,
                    &[experts, 2],
                )?,
                w2: raw(
                    "mlp.experts.w2_weight",
                    DType::U8,
                    Layout::ModeloptNvfp4WeightV1,
                    &[experts, hidden_size, intermediate / 2],
                )?,
                w2_scales: raw(
                    "mlp.experts.w2_weight_scale",
                    DType::Fp8E4m3,
                    Layout::ModeloptNvfp4BlockScaleV1,
                    &[experts, hidden_size, intermediate / GROUP_SIZE],
                )?,
                w2_globals: raw(
                    "mlp.experts.w2_weight_scale_2",
                    DType::F32,
                    Layout::ModeloptNvfp4GlobalScaleV1,
                    &[experts],
                )?,
            },
            config,
        };
        Ok(Self { layer, attention })
    }

    pub fn config(&self) -> &Layer0Config {
        &self.layer.config
    }

    /// One request's step: `tokens` is `[T, HC, H]` at consecutive `positions`; `pending` holds
    /// per-token entry HC block `[T, H]` and injection `[T, HC]`.
    pub fn run_step(
        &self,
        tokens: &[f32],
        positions: &[usize],
        cache: &mut QsaCache,
        pending: Option<(&[f32], &[f32])>,
    ) -> Result<QsaStepOutput, ReferenceError> {
        let c = &self.layer.config;
        let width = c.hc_count * c.hidden_size;
        if positions.is_empty()
            || tokens.len() != positions.len() * width
            || positions.windows(2).any(|pair| pair[1] != pair[0] + 1)
            || pending.is_some_and(|(block, injection)| {
                block.len() != positions.len() * c.hidden_size
                    || injection.len() != positions.len() * c.hc_count
            })
        {
            return Err(ReferenceError(
                "step needs [T,HC,H] tokens, consecutive positions and per-token pending"
                    .to_owned(),
            ));
        }
        let mut output = QsaStepOutput {
            streams: Vec::new(),
            pending_block: Vec::new(),
            pending_injection: Vec::new(),
            router_indices: Vec::new(),
            router_weights: Vec::new(),
            attention: Vec::new(),
        };
        for (index, &position) in positions.iter().enumerate() {
            let streams = &tokens[index * width..(index + 1) * width];
            let entry = pending.map(|(block, injection)| {
                (
                    &block[index * c.hidden_size..(index + 1) * c.hidden_size],
                    &injection[index * c.hc_count..(index + 1) * c.hc_count],
                )
            });
            let combined = combine(
                streams,
                entry.map(|(block, _)| block),
                entry.map(|(_, injection)| injection),
                c.hc_count,
            );
            let (attn_input, attn_injection) = self.layer.mix(&self.layer.attn, &combined);
            let attention = self.attention.token(&attn_input, position, cache);
            let combined = combine(
                &combined,
                Some(&attention.output),
                Some(&attn_injection),
                c.hc_count,
            );
            let (mlp_input, mlp_injection) = self.layer.mix(&self.layer.mlp, &combined);
            let (block, indices, weights, _, _) = self.layer.moe(&mlp_input, None);
            output.streams.extend(combined);
            output.pending_block.extend(block);
            output.pending_injection.extend(mlp_injection);
            output.router_indices.extend(indices);
            output.router_weights.extend(weights);
            output.attention.push(attention);
        }
        Ok(output)
    }
}

fn tensor_bytes<'a>(
    package: &ValidatedPackage<'a>,
    name: &str,
    dtype: DType,
    layout: Layout,
    shape: &[usize],
) -> Result<&'a [u8], ReferenceError> {
    let (descriptor, bytes) = package
        .tensor(name)
        .ok_or_else(|| ReferenceError(format!("missing tensor {name}")))?;
    if descriptor.dtype != dtype
        || descriptor.layout != layout
        || dimensions(&descriptor.shape) != shape
    {
        return Err(ReferenceError(format!(
            "tensor metadata mismatch for {name}"
        )));
    }
    Ok(bytes)
}

fn weights(
    package: &ValidatedPackage<'_>,
    name: &str,
    layout: Layout,
    shape: &[usize],
) -> Result<Vec<f32>, ReferenceError> {
    Ok(tensor_bytes(package, name, DType::Bf16, layout, shape)?
        .as_chunks::<2>()
        .0
        .iter()
        .map(|chunk| decode_bf16(u16::from_le_bytes(*chunk)))
        .collect())
}

// shortcut: mirrors load_hyper_connection with an explicit prefix; drop once Unit Q's prefixed
// loader (t3/layer-range-ple) is merged.
fn hyper_connection(
    package: &ValidatedPackage<'_>,
    prefix: &str,
    config: &Layer0Config,
) -> Result<HyperConnection, ReferenceError> {
    let flat = config.hc_count * config.hidden_size;
    let fused_name = format!("{prefix}.input_mix_weight_down_block_inject.weight");
    let fused_shape = package
        .tensor(&fused_name)
        .map(|(descriptor, _)| dimensions(&descriptor.shape))
        .ok_or_else(|| ReferenceError(format!("missing tensor {fused_name}")))?;
    if fused_shape.len() != 2
        || fused_shape[1] != flat
        || fused_shape[0] < config.hc_lowrank + config.hc_count
    {
        return Err(ReferenceError(format!(
            "invalid fused HC shape for {prefix}"
        )));
    }
    let fused = weights(package, &fused_name, Layout::HcDownInjectV1, &fused_shape)?;
    let down_end = config.hc_lowrank * flat;
    Ok(HyperConnection {
        norm: weights(
            package,
            &format!("{prefix}.hc_norm.weight"),
            Layout::RowMajor,
            &[flat],
        )?,
        down: fused[..down_end].to_vec(),
        inject: fused[down_end..down_end + config.hc_count * flat].to_vec(),
        up: weights(
            package,
            &format!("{prefix}.input_mix_weight_up.weight"),
            Layout::RowMajor,
            &[flat, config.hc_lowrank],
        )?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny() -> QsaAttention {
        let dims = QsaDims {
            hidden_size: 16,
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: 8,
            rotary_dim: 4,
            rope_theta: 10_000.0,
            index_heads: 2,
            index_head_dim: 8,
            index_topk: 8,
            compress_ratio: 4,
            ring_rows: 8,
        };
        let generated = |count: usize, seed: usize| -> Vec<f32> {
            (0..count)
                .map(|index| ((index * 37 + seed * 11) % 101) as f32 / 100.0 - 0.5)
                .collect()
        };
        QsaAttention {
            dims,
            qkv_index: generated((dims.qkv_rows() + dims.index_rows()) * 16, 1),
            q_norm: generated(8, 2),
            k_norm: generated(8, 3),
            index_q_norm: generated(8, 4),
            index_k_norm: generated(8, 5),
            o_proj: generated(16 * 32, 6),
        }
    }

    fn inputs(count: usize) -> Vec<Vec<f32>> {
        (0..count)
            .map(|token| {
                (0..16)
                    .map(|lane| (((token * 16 + lane) * 53 % 97) as f32 / 48.0) - 1.0)
                    .collect()
            })
            .collect()
    }

    #[test]
    fn selection_takes_top_blocks_ascending_with_lower_index_ties() {
        assert_eq!(select_blocks(&[3.0, 1.0, 2.0], 4), [0, 1, 2]);
        assert_eq!(select_blocks(&[1.0, 5.0, 2.0, 5.0, 5.0, 0.0], 2), [1, 3]);
        let dims = tiny().dims;
        let row = packed_selection(&[0, 2], 13, &dims);
        assert_eq!(row.len(), dims.selection_width() + 1);
        assert_eq!(&row[..10], [0, 1, 2, 3, 8, 9, 10, 11, 12, 13]);
        assert!(row[10..row.len() - 1].iter().all(|&value| value == -1));
        assert_eq!(row[row.len() - 1], 10);
    }

    #[test]
    fn bf16_rounding_ties_to_even() {
        assert_eq!(bf16_round(1.0 + 2.0_f32.powi(-8)), 1.0);
        assert_eq!(
            bf16_round(1.0 + 3.0 * 2.0_f32.powi(-8)),
            1.0 + 2.0_f32.powi(-6)
        );
        assert_eq!(bf16_round(-2.5), -2.5);
    }

    #[test]
    fn splitting_steps_does_not_change_outputs() {
        let attention = tiny();
        let inputs = inputs(23);
        let run = |splits: &[usize]| {
            let mut cache = QsaCache::new(attention.dims);
            let mut outputs = Vec::new();
            let mut position = 0;
            for &size in splits {
                for _ in 0..size {
                    outputs.push(attention.token(&inputs[position], position, &mut cache));
                    position += 1;
                }
            }
            outputs
        };
        assert_eq!(run(&[23]), run(&[7, 5, 5, 1, 5]));
    }

    #[test]
    fn over_budget_attention_reads_only_the_top_blocks() {
        let attention = tiny();
        let dims = attention.dims;
        let mut cache = QsaCache::new(dims);
        let inputs = inputs(30);
        let last = (0..30)
            .map(|position| attention.token(&inputs[position], position, &mut cache))
            .last()
            .unwrap();
        let count = last.selected[last.selected.len() - 1] as usize;
        let di = dims.index_head_dim;
        let scores: Vec<f32> = (0..30 / 4)
            .map(|block| {
                last.index_query
                    .chunks_exact(di)
                    .map(|query| {
                        super::super::dot(query, &cache.compressed[block * di..][..di]).max(0.0)
                    })
                    .sum()
            })
            .collect();
        let mut order: Vec<usize> = (0..scores.len()).collect();
        order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
        let mut top = order[..dims.block_topk()].to_vec();
        top.sort_unstable();
        let expected: Vec<i32> = top
            .iter()
            .flat_map(|&block| (0..4).map(move |member| (block * 4 + member) as i32))
            .chain([28, 29])
            .collect();
        assert_eq!(&last.selected[..count], expected);
    }
}
