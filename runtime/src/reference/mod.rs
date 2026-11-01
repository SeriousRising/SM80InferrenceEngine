pub mod npz;
mod numeric;
pub mod qsa;
#[cfg(test)]
mod tests;

pub use numeric::{decode_bf16, decode_e2m1, decode_fp8_e4m3};

use crate::execution_package::{DType, Layout, PackageError, ValidatedPackage};
use std::cmp::Ordering;
use std::error::Error;
use std::fmt;

const PREFIX: &str = "layers.0.";
const GROUP_SIZE: usize = 16;
const RMS_NORM_EPS: f32 = 1e-6;

#[derive(Clone, Debug, PartialEq)]
pub struct Layer0Config {
    pub hidden_size: usize,
    pub hc_count: usize,
    pub hc_lowrank: usize,
    pub num_key_heads: usize,
    pub num_value_heads: usize,
    pub key_head_dim: usize,
    pub value_head_dim: usize,
    pub conv_kernel_size: usize,
    pub num_experts: usize,
    pub top_k: usize,
    pub intermediate_size: usize,
    pub rms_norm_eps: f32,
}

impl Layer0Config {
    pub fn key_dim(&self) -> usize {
        self.num_key_heads * self.key_head_dim
    }

    pub fn value_dim(&self) -> usize {
        self.num_value_heads * self.value_head_dim
    }

    pub fn conv_dim(&self) -> usize {
        2 * self.key_dim() + self.value_dim()
    }

    fn from_package(package: &ValidatedPackage<'_>) -> Result<Self, ReferenceError> {
        let recurrent = package
            .manifest()
            .states
            .iter()
            .find(|state| state.name == "gdn_recurrent")
            .ok_or_else(|| ReferenceError("missing recurrent state shape".to_owned()))?;
        let recurrent_shape = dimensions(&recurrent.shape);
        if recurrent_shape.len() != 4 || recurrent_shape[0] != 5 {
            return Err(ReferenceError(
                "gdn_recurrent must have shape [5,heads,value,key]".to_owned(),
            ));
        }
        let streams = package
            .manifest()
            .states
            .iter()
            .find(|state| state.name == "hc_streams")
            .ok_or_else(|| ReferenceError("missing HC stream state shape".to_owned()))?;
        let stream_shape = dimensions(&streams.shape);
        if stream_shape.len() != 3 || stream_shape[0] != 5 {
            return Err(ReferenceError(
                "hc_streams must have shape [5,streams,hidden]".to_owned(),
            ));
        }
        let hc_count = stream_shape[1];
        let hidden_size = stream_shape[2];
        let num_value_heads = recurrent_shape[1];
        let value_head_dim = recurrent_shape[2];
        let key_head_dim = recurrent_shape[3];
        let qkvz_shape = tensor_shape(package, "linear_attn.in_proj_qkvz.weight")?;
        let router_shape = tensor_shape(package, "mlp.gate.weight")?;
        let up_shape = tensor_shape(package, "attn_hyper_connection.input_mix_weight_up.weight")?;
        let w13_shape = tensor_shape(package, "mlp.experts.w13_weight")?;
        let conv_shape = tensor_shape(package, "linear_attn.conv1d.weight")?;
        if qkvz_shape.len() != 2
            || router_shape.len() != 2
            || up_shape.len() != 2
            || w13_shape.len() != 3
            || conv_shape.len() != 2
            || qkvz_shape[1] != hidden_size
            || router_shape[1] != hidden_size
            || up_shape[0] != hc_count * hidden_size
            || w13_shape[0] != router_shape[0]
            || w13_shape[2] * 2 != hidden_size
            || conv_shape[1] != 4
        {
            return Err(ReferenceError(
                "inconsistent layer-0 tensor shapes".to_owned(),
            ));
        }
        let value_dim = num_value_heads * value_head_dim;
        let conv_dim = qkvz_shape[0]
            .checked_sub(value_dim)
            .ok_or_else(|| ReferenceError("QKVZ is smaller than its Z projection".to_owned()))?;
        let key_width = conv_dim
            .checked_sub(value_dim)
            .ok_or_else(|| ReferenceError("invalid GDN convolution width".to_owned()))?
            / 2;
        if !key_width.is_multiple_of(key_head_dim)
            || !hidden_size.is_multiple_of(GROUP_SIZE)
            || !w13_shape[1].is_multiple_of(2)
        {
            return Err(ReferenceError("invalid GDN or NVFP4 dimensions".to_owned()));
        }
        let num_key_heads = key_width / key_head_dim;
        if num_key_heads == 0 || !num_value_heads.is_multiple_of(num_key_heads) {
            return Err(ReferenceError(
                "value heads must be divisible by key heads".to_owned(),
            ));
        }
        let intermediate_size = w13_shape[1] / 2;
        if !intermediate_size.is_multiple_of(GROUP_SIZE) || conv_shape[0] != conv_dim {
            return Err(ReferenceError(
                "invalid expert or convolution dimensions".to_owned(),
            ));
        }
        let config = Self {
            hidden_size,
            hc_count,
            hc_lowrank: up_shape[1],
            num_key_heads,
            num_value_heads,
            key_head_dim,
            value_head_dim,
            conv_kernel_size: conv_shape[1],
            num_experts: router_shape[0],
            top_k: 10.min(router_shape[0]),
            intermediate_size,
            rms_norm_eps: RMS_NORM_EPS,
        };
        if config.conv_dim() != conv_dim || config.value_dim() != value_dim {
            return Err(ReferenceError("derived GDN dimensions disagree".to_owned()));
        }
        Ok(config)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct RequestState {
    pub conv_history: Vec<f32>,
    pub recurrent: Vec<f32>,
    pub position: i64,
    pub pending_block: Option<Vec<f32>>,
    pub pending_injection: Option<Vec<f32>>,
}

impl RequestState {
    pub fn zeros(config: &Layer0Config) -> Self {
        Self {
            conv_history: vec![0.0; config.conv_dim() * (config.conv_kernel_size - 1)],
            recurrent: vec![
                0.0;
                config.num_value_heads * config.value_head_dim * config.key_head_dim
            ],
            position: 0,
            pending_block: None,
            pending_injection: None,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct RequestInput {
    pub tokens: usize,
    pub streams: Vec<f32>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct RequestOutput {
    pub streams: Vec<f32>,
    pub pending_block: Vec<f32>,
    pub pending_injection: Vec<f32>,
    pub conv_states: Vec<f32>,
    pub recurrent_states: Vec<f32>,
    pub positions: Vec<i64>,
    pub router_indices: Vec<i32>,
    pub router_weights: Vec<f32>,
    pub router_probabilities: Vec<f32>,
}

impl RequestOutput {
    pub fn tokens(&self) -> usize {
        self.positions.len()
    }

    pub fn final_state(&self, config: &Layer0Config) -> Result<RequestState, ReferenceError> {
        self.rollback_state(self.tokens() - 1, config)
    }

    pub fn rollback_state(
        &self,
        accepted_speculative: usize,
        config: &Layer0Config,
    ) -> Result<RequestState, ReferenceError> {
        if accepted_speculative >= self.tokens() {
            return Err(ReferenceError(
                "rollback snapshot is out of bounds".to_owned(),
            ));
        }
        let conv_size = config.conv_dim() * (config.conv_kernel_size - 1);
        let recurrent_size = config.num_value_heads * config.value_head_dim * config.key_head_dim;
        Ok(RequestState {
            conv_history: self.conv_states
                [accepted_speculative * conv_size..(accepted_speculative + 1) * conv_size]
                .to_vec(),
            recurrent: self.recurrent_states[accepted_speculative * recurrent_size
                ..(accepted_speculative + 1) * recurrent_size]
                .to_vec(),
            position: self.positions[accepted_speculative],
            pending_block: Some(
                self.pending_block[accepted_speculative * config.hidden_size
                    ..(accepted_speculative + 1) * config.hidden_size]
                    .to_vec(),
            ),
            pending_injection: Some(
                self.pending_injection[accepted_speculative * config.hc_count
                    ..(accepted_speculative + 1) * config.hc_count]
                    .to_vec(),
            ),
        })
    }
}

#[derive(Debug)]
pub struct ReferenceError(pub String);

impl fmt::Display for ReferenceError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl Error for ReferenceError {}

impl From<PackageError> for ReferenceError {
    fn from(error: PackageError) -> Self {
        Self(error.to_string())
    }
}

struct HyperConnection {
    norm: Vec<f32>,
    down: Vec<f32>,
    inject: Vec<f32>,
    up: Vec<f32>,
}

struct ExpertWeights<'a> {
    w13: &'a [u8],
    w13_scales: &'a [u8],
    w13_globals: &'a [u8],
    w2: &'a [u8],
    w2_scales: &'a [u8],
    w2_globals: &'a [u8],
}

pub struct Layer0Reference<'a> {
    config: Layer0Config,
    attn: HyperConnection,
    mlp: HyperConnection,
    qkvz: Vec<f32>,
    ba: Vec<f32>,
    conv: Vec<f32>,
    dt_bias: Vec<f32>,
    a_log: Vec<f32>,
    gdn_norm: Vec<f32>,
    out: Vec<f32>,
    router: Vec<f32>,
    shared_expert_gate: Vec<f32>,
    shared_gate_up: Vec<f32>,
    shared_down: Vec<f32>,
    experts: ExpertWeights<'a>,
}

impl<'a> Layer0Reference<'a> {
    pub fn from_package(package: ValidatedPackage<'a>) -> Result<Self, ReferenceError> {
        let config = Layer0Config::from_package(&package)?;
        let c = &config;
        let attn = load_hyper_connection(&package, "attn_hyper_connection", c)?;
        let mlp = load_hyper_connection(&package, "mlp_hyper_connection", c)?;
        let qkvz = dense(
            &package,
            "linear_attn.in_proj_qkvz.weight",
            DType::Bf16,
            Layout::RowMajor,
            &[c.conv_dim() + c.value_dim(), c.hidden_size],
        )?;
        let ba = dense(
            &package,
            "linear_attn.in_proj_ba.weight",
            DType::Bf16,
            Layout::RowMajor,
            &[2 * c.num_value_heads, c.hidden_size],
        )?;
        let conv = dense(
            &package,
            "linear_attn.conv1d.weight",
            DType::Bf16,
            Layout::GdnConvV1,
            &[c.conv_dim(), c.conv_kernel_size],
        )?;
        let dt_bias = dense(
            &package,
            "linear_attn.dt_bias",
            DType::Bf16,
            Layout::RowMajor,
            &[c.num_value_heads],
        )?;
        let a_log = dense(
            &package,
            "linear_attn.A_log",
            DType::F32,
            Layout::RowMajor,
            &[c.num_value_heads],
        )?;
        let gdn_norm = dense(
            &package,
            "linear_attn.norm.weight",
            DType::Bf16,
            Layout::RowMajor,
            &[c.value_head_dim],
        )?;
        let out = dense(
            &package,
            "linear_attn.out_proj.weight",
            DType::Bf16,
            Layout::RowMajor,
            &[c.hidden_size, c.value_dim()],
        )?;
        let router = dense(
            &package,
            "mlp.gate.weight",
            DType::Bf16,
            Layout::RowMajor,
            &[c.num_experts, c.hidden_size],
        )?;
        let shared_expert_gate = dense(
            &package,
            "mlp.shared_expert_gate.weight",
            DType::Bf16,
            Layout::RowMajor,
            &[1, c.hidden_size],
        )?;
        let shared_gate_up = dense(
            &package,
            "mlp.shared_expert.gate_up_proj.weight",
            DType::Bf16,
            Layout::RowMajor,
            &[2 * c.intermediate_size, c.hidden_size],
        )?;
        let shared_down = dense(
            &package,
            "mlp.shared_expert.down_proj.weight",
            DType::Bf16,
            Layout::RowMajor,
            &[c.hidden_size, c.intermediate_size],
        )?;
        let experts = ExpertWeights {
            w13: raw(
                &package,
                "mlp.experts.w13_weight",
                DType::U8,
                Layout::ModeloptNvfp4WeightV1,
                &[c.num_experts, 2 * c.intermediate_size, c.hidden_size / 2],
            )?,
            w13_scales: raw(
                &package,
                "mlp.experts.w13_weight_scale",
                DType::Fp8E4m3,
                Layout::ModeloptNvfp4BlockScaleV1,
                &[
                    c.num_experts,
                    2 * c.intermediate_size,
                    c.hidden_size / GROUP_SIZE,
                ],
            )?,
            w13_globals: raw(
                &package,
                "mlp.experts.w13_weight_scale_2",
                DType::F32,
                Layout::ModeloptNvfp4GlobalScaleV1,
                &[c.num_experts, 2],
            )?,
            w2: raw(
                &package,
                "mlp.experts.w2_weight",
                DType::U8,
                Layout::ModeloptNvfp4WeightV1,
                &[c.num_experts, c.hidden_size, c.intermediate_size / 2],
            )?,
            w2_scales: raw(
                &package,
                "mlp.experts.w2_weight_scale",
                DType::Fp8E4m3,
                Layout::ModeloptNvfp4BlockScaleV1,
                &[
                    c.num_experts,
                    c.hidden_size,
                    c.intermediate_size / GROUP_SIZE,
                ],
            )?,
            w2_globals: raw(
                &package,
                "mlp.experts.w2_weight_scale_2",
                DType::F32,
                Layout::ModeloptNvfp4GlobalScaleV1,
                &[c.num_experts],
            )?,
        };
        Ok(Self {
            config,
            attn,
            mlp,
            qkvz,
            ba,
            conv,
            dt_bias,
            a_log,
            gdn_norm,
            out,
            router,
            shared_expert_gate,
            shared_gate_up,
            shared_down,
            experts,
        })
    }

    pub fn config(&self) -> &Layer0Config {
        &self.config
    }

    pub fn run_decode_step(
        &self,
        inputs: &[RequestInput],
        states: &[RequestState],
    ) -> Result<Vec<RequestOutput>, ReferenceError> {
        if inputs.is_empty() || inputs.len() > 16 || inputs.len() != states.len() {
            return Err(ReferenceError(
                "decode batch must contain 1..=16 matching requests".to_owned(),
            ));
        }
        for (input, state) in inputs.iter().zip(states) {
            self.validate_request(input, state)?;
        }
        if inputs.len() == 1 {
            return Ok(vec![self.run_request(&inputs[0], &states[0])]);
        }
        Ok(std::thread::scope(|scope| {
            let handles: Vec<_> = inputs
                .iter()
                .zip(states)
                .map(|(input, state)| scope.spawn(move || self.run_request(input, state)))
                .collect();
            handles
                .into_iter()
                .map(|handle| handle.join().expect("reference worker panicked"))
                .collect()
        }))
    }

    fn validate_request(
        &self,
        input: &RequestInput,
        state: &RequestState,
    ) -> Result<(), ReferenceError> {
        let c = &self.config;
        if !(1..=5).contains(&input.tokens)
            || input.streams.len() != input.tokens * c.hc_count * c.hidden_size
            || state.conv_history.len() != c.conv_dim() * (c.conv_kernel_size - 1)
            || state.recurrent.len() != c.num_value_heads * c.value_head_dim * c.key_head_dim
            || state.pending_block.is_some() != state.pending_injection.is_some()
            || state
                .pending_block
                .as_ref()
                .is_some_and(|block| block.len() != c.hidden_size)
            || state
                .pending_injection
                .as_ref()
                .is_some_and(|injection| injection.len() != c.hc_count)
        {
            return Err(ReferenceError(
                "request input or state shape is invalid".to_owned(),
            ));
        }
        Ok(())
    }

    fn run_request(&self, input: &RequestInput, initial: &RequestState) -> RequestOutput {
        let c = &self.config;
        let token_size = c.hc_count * c.hidden_size;
        let conv_size = c.conv_dim() * (c.conv_kernel_size - 1);
        let recurrent_size = c.num_value_heads * c.value_head_dim * c.key_head_dim;
        let mut output = RequestOutput {
            streams: Vec::with_capacity(input.tokens * token_size),
            pending_block: Vec::with_capacity(input.tokens * c.hidden_size),
            pending_injection: Vec::with_capacity(input.tokens * c.hc_count),
            conv_states: Vec::with_capacity(input.tokens * conv_size),
            recurrent_states: Vec::with_capacity(input.tokens * recurrent_size),
            positions: Vec::with_capacity(input.tokens),
            router_indices: Vec::with_capacity(input.tokens * c.top_k),
            router_weights: Vec::with_capacity(input.tokens * c.top_k),
            router_probabilities: Vec::with_capacity(input.tokens * c.num_experts),
        };
        let mut state = initial.clone();
        for token in 0..input.tokens {
            let streams = &input.streams[token * token_size..(token + 1) * token_size];
            let combined = combine(
                streams,
                state.pending_block.as_deref(),
                state.pending_injection.as_deref(),
                c.hc_count,
            );
            let (attn_input, attn_injection) = self.mix(&self.attn, &combined);
            let (attn_output, conv_history, recurrent) =
                self.gdn(&attn_input, &state.conv_history, &state.recurrent);
            let combined = combine(
                &combined,
                Some(&attn_output),
                Some(&attn_injection),
                c.hc_count,
            );
            let (mlp_input, mlp_injection) = self.mix(&self.mlp, &combined);
            let (mlp_output, indices, weights, probabilities) = self.moe(&mlp_input);
            output.streams.extend_from_slice(&combined);
            output.pending_block.extend_from_slice(&mlp_output);
            output.pending_injection.extend_from_slice(&mlp_injection);
            output.conv_states.extend_from_slice(&conv_history);
            output.recurrent_states.extend_from_slice(&recurrent);
            output.router_indices.extend_from_slice(&indices);
            output.router_weights.extend_from_slice(&weights);
            output
                .router_probabilities
                .extend_from_slice(&probabilities);
            state = RequestState {
                conv_history,
                recurrent,
                position: state.position + 1,
                pending_block: initial.pending_block.clone(),
                pending_injection: initial.pending_injection.clone(),
            };
            output.positions.push(state.position);
        }
        output
    }

    fn mix(&self, weights: &HyperConnection, streams: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let c = &self.config;
        let mut normed = vec![0.0; streams.len()];
        for stream in 0..c.hc_count {
            let offset = stream * c.hidden_size;
            rms_norm(
                &streams[offset..offset + c.hidden_size],
                &weights.norm[offset..offset + c.hidden_size],
                c.rms_norm_eps,
                true,
                &mut normed[offset..offset + c.hidden_size],
            );
        }
        let lowrank = linear(&normed, &weights.down, c.hc_lowrank, normed.len());
        let injection = linear(&normed, &weights.inject, c.hc_count, normed.len());
        let activated: Vec<f32> = lowrank
            .iter()
            .map(|&value| silu(value / c.hc_count as f32))
            .collect();
        let gate = linear(&activated, &weights.up, normed.len(), c.hc_lowrank);
        let mut block_input = vec![0.0; c.hidden_size];
        for (hidden, output) in block_input.iter_mut().enumerate() {
            let mut sum = 0.0;
            for stream in 0..c.hc_count {
                let index = stream * c.hidden_size + hidden;
                sum += sigmoid(gate[index]) * normed[index];
            }
            *output = sum / c.hc_count as f32;
        }
        (block_input, injection)
    }

    fn gdn(
        &self,
        input: &[f32],
        history: &[f32],
        initial: &[f32],
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let c = &self.config;
        let conv_dim = c.conv_dim();
        let value_dim = c.value_dim();
        let key_dim = c.key_dim();
        let qkvz = linear(input, &self.qkvz, conv_dim + value_dim, c.hidden_size);
        let ba = linear(input, &self.ba, 2 * c.num_value_heads, c.hidden_size);
        let qkv = &qkvz[..conv_dim];
        let z = &qkvz[conv_dim..];
        let mut convolved = vec![0.0; conv_dim];
        let mut next_history = vec![0.0; history.len()];
        for channel in 0..conv_dim {
            let mut sum = 0.0;
            for tap in 0..c.conv_kernel_size {
                let value = if tap + 1 == c.conv_kernel_size {
                    qkv[channel]
                } else {
                    history[channel * (c.conv_kernel_size - 1) + tap]
                };
                sum += value * self.conv[channel * c.conv_kernel_size + tap];
            }
            convolved[channel] = silu(sum);
            for tap in 0..c.conv_kernel_size - 1 {
                next_history[channel * (c.conv_kernel_size - 1) + tap] =
                    if tap + 2 == c.conv_kernel_size {
                        qkv[channel]
                    } else {
                        history[channel * (c.conv_kernel_size - 1) + tap + 1]
                    };
            }
        }
        let mut q = convolved[..key_dim].to_vec();
        let mut k = convolved[key_dim..2 * key_dim].to_vec();
        let v = &convolved[2 * key_dim..];
        for head in 0..c.num_key_heads {
            let offset = head * c.key_head_dim;
            l2_normalize(&mut q[offset..offset + c.key_head_dim]);
            l2_normalize(&mut k[offset..offset + c.key_head_dim]);
            let scale = (c.key_head_dim as f32).sqrt().recip();
            for value in &mut q[offset..offset + c.key_head_dim] {
                *value *= scale;
            }
        }
        let mut recurrent = initial.to_vec();
        let mut core = vec![0.0; value_dim];
        let state_head_size = c.value_head_dim * c.key_head_dim;
        for head in 0..c.num_value_heads {
            let a = ba[c.num_value_heads + head];
            let decay = (-self.a_log[head].exp() * softplus(a + self.dt_bias[head])).exp();
            let beta = sigmoid(ba[head]);
            let state = &mut recurrent[head * state_head_size..(head + 1) * state_head_size];
            for value in state.iter_mut() {
                *value *= decay;
            }
            let key_head = head / (c.num_value_heads / c.num_key_heads);
            let key = &k[key_head * c.key_head_dim..(key_head + 1) * c.key_head_dim];
            let query = &q[key_head * c.key_head_dim..(key_head + 1) * c.key_head_dim];
            let mut delta = vec![0.0; c.value_head_dim];
            for value_dim_index in 0..c.value_head_dim {
                let row = &state
                    [value_dim_index * c.key_head_dim..(value_dim_index + 1) * c.key_head_dim];
                let projected = dot(row, key);
                delta[value_dim_index] =
                    (v[head * c.value_head_dim + value_dim_index] - projected) * beta;
            }
            for value_dim_index in 0..c.value_head_dim {
                for key_dim_index in 0..c.key_head_dim {
                    state[value_dim_index * c.key_head_dim + key_dim_index] +=
                        delta[value_dim_index] * key[key_dim_index];
                }
            }
            for value_dim_index in 0..c.value_head_dim {
                let row = &state
                    [value_dim_index * c.key_head_dim..(value_dim_index + 1) * c.key_head_dim];
                core[head * c.value_head_dim + value_dim_index] = dot(row, query);
            }
        }
        for head in 0..c.num_value_heads {
            let offset = head * c.value_head_dim;
            let mut normalized = vec![0.0; c.value_head_dim];
            rms_norm(
                &core[offset..offset + c.value_head_dim],
                &self.gdn_norm,
                c.rms_norm_eps,
                false,
                &mut normalized,
            );
            for index in 0..c.value_head_dim {
                core[offset + index] = normalized[index] * sigmoid(z[offset + index]);
            }
        }
        (
            linear(&core, &self.out, c.hidden_size, value_dim),
            next_history,
            recurrent,
        )
    }

    fn moe(&self, input: &[f32]) -> (Vec<f32>, Vec<i32>, Vec<f32>, Vec<f32>) {
        let c = &self.config;
        let logits = linear(input, &self.router, c.num_experts, c.hidden_size);
        let maximum = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut probabilities: Vec<f32> = logits
            .iter()
            .map(|&logit| (logit - maximum).exp())
            .collect();
        let sum = probabilities.iter().copied().sum::<f32>();
        for probability in &mut probabilities {
            *probability /= sum;
        }
        let mut order: Vec<usize> = (0..c.num_experts).collect();
        order.sort_by(|&left, &right| {
            probabilities[right]
                .partial_cmp(&probabilities[left])
                .unwrap_or(Ordering::Equal)
        });
        order.truncate(c.top_k);
        let mut weights: Vec<f32> = order.iter().map(|&index| probabilities[index]).collect();
        let selected_sum = weights.iter().copied().sum::<f32>();
        for weight in &mut weights {
            *weight /= selected_sum;
        }
        let mut routed = vec![0.0; c.hidden_size];
        for (&expert, &weight) in order.iter().zip(&weights) {
            let global = read_f32(self.experts.w13_globals, expert * 2);
            let gate_up = nvfp4_linear(
                input,
                self.experts.w13,
                self.experts.w13_scales,
                expert,
                2 * c.intermediate_size,
                c.hidden_size,
                global,
            );
            let mut hidden = vec![0.0; c.intermediate_size];
            for index in 0..c.intermediate_size {
                hidden[index] = silu(gate_up[index]) * gate_up[c.intermediate_size + index];
            }
            let global = read_f32(self.experts.w2_globals, expert);
            let expert_output = nvfp4_linear(
                &hidden,
                self.experts.w2,
                self.experts.w2_scales,
                expert,
                c.hidden_size,
                c.intermediate_size,
                global,
            );
            for index in 0..c.hidden_size {
                routed[index] += weight * expert_output[index];
            }
        }
        let shared_gate_up = linear(
            input,
            &self.shared_gate_up,
            2 * c.intermediate_size,
            c.hidden_size,
        );
        let mut shared_hidden = vec![0.0; c.intermediate_size];
        for index in 0..c.intermediate_size {
            shared_hidden[index] =
                silu(shared_gate_up[index]) * shared_gate_up[c.intermediate_size + index];
        }
        let mut shared = linear(
            &shared_hidden,
            &self.shared_down,
            c.hidden_size,
            c.intermediate_size,
        );
        let shared_gate = sigmoid(linear(input, &self.shared_expert_gate, 1, c.hidden_size)[0]);
        let indices = order.iter().map(|&index| index as i32).collect();
        for index in 0..c.hidden_size {
            shared[index] = routed[index] + shared[index] * shared_gate;
        }
        (shared, indices, weights, probabilities)
    }
}

fn load_hyper_connection(
    package: &ValidatedPackage<'_>,
    role: &str,
    config: &Layer0Config,
) -> Result<HyperConnection, ReferenceError> {
    let flat = config.hc_count * config.hidden_size;
    let norm = dense(
        package,
        &format!("{role}.hc_norm.weight"),
        DType::Bf16,
        Layout::RowMajor,
        &[flat],
    )?;
    let up = dense(
        package,
        &format!("{role}.input_mix_weight_up.weight"),
        DType::Bf16,
        Layout::RowMajor,
        &[flat, config.hc_lowrank],
    )?;
    let fused_name = format!("{role}.input_mix_weight_down_block_inject.weight");
    let shape = tensor_shape(package, &fused_name)?;
    if shape.len() != 2 || shape[1] != flat || shape[0] < config.hc_lowrank + config.hc_count {
        return Err(ReferenceError(format!("invalid fused HC shape for {role}")));
    }
    let fused = dense(
        package,
        &fused_name,
        DType::Bf16,
        Layout::HcDownInjectV1,
        &shape,
    )?;
    let down_end = config.hc_lowrank * flat;
    let inject_end = down_end + config.hc_count * flat;
    Ok(HyperConnection {
        norm,
        down: fused[..down_end].to_vec(),
        inject: fused[down_end..inject_end].to_vec(),
        up,
    })
}

fn tensor_shape(
    package: &ValidatedPackage<'_>,
    suffix: &str,
) -> Result<Vec<usize>, ReferenceError> {
    let name = if suffix.starts_with(PREFIX) {
        suffix.to_owned()
    } else {
        format!("{PREFIX}{suffix}")
    };
    package
        .tensor(&name)
        .map(|(descriptor, _)| dimensions(&descriptor.shape))
        .ok_or_else(|| ReferenceError(format!("missing tensor {name}")))
}

fn raw<'a>(
    package: &ValidatedPackage<'a>,
    suffix: &str,
    dtype: DType,
    layout: Layout,
    shape: &[usize],
) -> Result<&'a [u8], ReferenceError> {
    let name = format!("{PREFIX}{suffix}");
    let (descriptor, bytes) = package
        .tensor(&name)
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

fn dense(
    package: &ValidatedPackage<'_>,
    suffix: &str,
    dtype: DType,
    layout: Layout,
    shape: &[usize],
) -> Result<Vec<f32>, ReferenceError> {
    let bytes = raw(package, suffix, dtype, layout, shape)?;
    match dtype {
        DType::Bf16 => Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|chunk| decode_bf16(u16::from_le_bytes(*chunk)))
            .collect()),
        DType::F32 => Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| f32::from_le_bytes(*chunk))
            .collect()),
        _ => Err(ReferenceError(format!("cannot decode {suffix} as float32"))),
    }
}

fn dimensions(dimensions: &[std::num::NonZeroU64]) -> Vec<usize> {
    dimensions
        .iter()
        .map(|dimension| dimension.get() as usize)
        .collect()
}

fn read_f32(bytes: &[u8], index: usize) -> f32 {
    f32::from_le_bytes(bytes[index * 4..index * 4 + 4].try_into().unwrap())
}

fn combine(
    streams: &[f32],
    block: Option<&[f32]>,
    injection: Option<&[f32]>,
    hc_count: usize,
) -> Vec<f32> {
    let Some(block) = block else {
        return streams.to_vec();
    };
    let injection = injection.expect("pending injection must accompany its block");
    let hidden = block.len();
    let mut output = streams.to_vec();
    for stream in 0..hc_count {
        let weight = 2.0 * sigmoid(injection[stream] / hc_count as f32);
        for index in 0..hidden {
            output[stream * hidden + index] += weight * block[index];
        }
    }
    output
}

fn linear(input: &[f32], weight: &[f32], rows: usize, columns: usize) -> Vec<f32> {
    debug_assert_eq!(input.len(), columns);
    debug_assert_eq!(weight.len(), rows * columns);
    let mut output = vec![0.0; rows];
    for (row, target) in weight.chunks_exact(columns).zip(&mut output) {
        *target = dot(input, row);
    }
    output
}

fn dot(left: &[f32], right: &[f32]) -> f32 {
    debug_assert_eq!(left.len(), right.len());
    let mut sum = 0.0;
    for (&left, &right) in left.iter().zip(right) {
        sum += left * right;
    }
    sum
}

fn nvfp4_linear(
    input: &[f32],
    packed: &[u8],
    scales: &[u8],
    expert: usize,
    rows: usize,
    columns: usize,
    global_scale: f32,
) -> Vec<f32> {
    let packed_columns = columns / 2;
    let groups = columns / GROUP_SIZE;
    let packed_base = expert * rows * packed_columns;
    let scale_base = expert * rows * groups;
    let mut output = vec![0.0; rows];
    for row in 0..rows {
        let mut sum = 0.0;
        for group in 0..groups {
            let block_scale = decode_fp8_e4m3(scales[scale_base + row * groups + group]);
            for column in group * GROUP_SIZE..(group + 1) * GROUP_SIZE {
                let byte = packed[packed_base + row * packed_columns + column / 2];
                let nibble = if column % 2 == 0 {
                    byte & 0x0f
                } else {
                    byte >> 4
                };
                let weight = (decode_e2m1(nibble) * block_scale) * global_scale;
                sum += input[column] * weight;
            }
        }
        output[row] = sum;
    }
    output
}

fn rms_norm(input: &[f32], weight: &[f32], epsilon: f32, gemma: bool, output: &mut [f32]) {
    let mean = input.iter().map(|value| value * value).sum::<f32>() / input.len() as f32;
    let reciprocal = (mean + epsilon).sqrt().recip();
    for index in 0..input.len() {
        let affine = if gemma {
            1.0 + weight[index]
        } else {
            weight[index]
        };
        output[index] = input[index] * reciprocal * affine;
    }
}

fn l2_normalize(values: &mut [f32]) {
    let sum = values.iter().map(|value| value * value).sum::<f32>();
    let reciprocal = (sum + 1e-6).sqrt().recip();
    for value in values {
        *value *= reciprocal;
    }
}

fn sigmoid(value: f32) -> f32 {
    (1.0 + (-value).exp()).recip()
}

fn silu(value: f32) -> f32 {
    value * sigmoid(value)
}

fn softplus(value: f32) -> f32 {
    if value > 0.0 {
        value + (-value).exp().ln_1p()
    } else {
        value.exp().ln_1p()
    }
}
