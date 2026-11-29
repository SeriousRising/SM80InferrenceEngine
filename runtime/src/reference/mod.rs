pub mod inkling2;
pub mod npz;
mod numeric;
pub mod qsa;
#[cfg(test)]
mod tests;

pub use numeric::{decode_bf16, decode_e2m1, decode_fp8_e4m3};

use crate::execution_package::{DType, Layout, PackageError, ValidatedPackage};
use crate::host_tensors::HostTensors;
use crate::ple::PleHost;
use std::borrow::Cow;
use std::error::Error;
use std::fmt;
use std::sync::Arc;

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

    fn from_package(
        package: &ValidatedPackage<'_>,
        host: Option<&HostTensors>,
        prefix: &str,
    ) -> Result<Self, ReferenceError> {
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
        let qkvz_shape = tensor_shape(package, host, prefix, "linear_attn.in_proj_qkvz.weight")?;
        let router_shape = tensor_shape(package, host, prefix, "mlp.gate.weight")?;
        let up_shape = tensor_shape(
            package,
            host,
            prefix,
            "attn_hyper_connection.input_mix_weight_up.weight",
        )?;
        let w13_shape = tensor_shape(package, host, prefix, "mlp.experts.w13_weight")?;
        let conv_shape = tensor_shape(package, host, prefix, "linear_attn.conv1d.weight")?;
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

type MoeOutput = (Vec<f32>, Vec<i32>, Vec<f32>, Vec<f32>, Vec<f32>);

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
    pub router_logits: Vec<f32>,
    pub router_probabilities: Vec<f32>,
    /// PLE layers only: post-token short-convolution history `[tokens, channels, window]`.
    pub ple_conv_states: Vec<f32>,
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
    w13: Cow<'a, [u8]>,
    w13_scales: Cow<'a, [u8]>,
    w13_globals: Cow<'a, [u8]>,
    w2: Cow<'a, [u8]>,
    w2_scales: Cow<'a, [u8]>,
    w2_globals: Cow<'a, [u8]>,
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
        Self::from_package_layer(&package, 0)
    }

    pub fn from_package_layer(
        package: &ValidatedPackage<'a>,
        layer: u32,
    ) -> Result<Self, ReferenceError> {
        Self::from_package_layer_with_host(package, layer, None)
    }

    pub fn from_package_layer_with_host(
        package: &ValidatedPackage<'a>,
        layer: u32,
        host: Option<Arc<HostTensors>>,
    ) -> Result<Self, ReferenceError> {
        let host = host.as_deref();
        let prefix = &format!("layers.{layer}.");
        let config = Layer0Config::from_package(package, host, prefix)?;
        let c = &config;
        let attn = load_hyper_connection(package, host, prefix, "attn_hyper_connection", c)?;
        let mlp = load_hyper_connection(package, host, prefix, "mlp_hyper_connection", c)?;
        let qkvz = dense(
            package,
            host,
            prefix,
            "linear_attn.in_proj_qkvz.weight",
            DType::Bf16,
            Layout::RowMajor,
            &[c.conv_dim() + c.value_dim(), c.hidden_size],
        )?;
        let ba = dense(
            package,
            host,
            prefix,
            "linear_attn.in_proj_ba.weight",
            DType::Bf16,
            Layout::RowMajor,
            &[2 * c.num_value_heads, c.hidden_size],
        )?;
        let conv = dense(
            package,
            host,
            prefix,
            "linear_attn.conv1d.weight",
            DType::Bf16,
            Layout::GdnConvV1,
            &[c.conv_dim(), c.conv_kernel_size],
        )?;
        let dt_bias = dense(
            package,
            host,
            prefix,
            "linear_attn.dt_bias",
            DType::Bf16,
            Layout::RowMajor,
            &[c.num_value_heads],
        )?;
        let a_log = dense(
            package,
            host,
            prefix,
            "linear_attn.A_log",
            DType::F32,
            Layout::RowMajor,
            &[c.num_value_heads],
        )?;
        let gdn_norm = dense(
            package,
            host,
            prefix,
            "linear_attn.norm.weight",
            DType::Bf16,
            Layout::RowMajor,
            &[c.value_head_dim],
        )?;
        let out = dense(
            package,
            host,
            prefix,
            "linear_attn.out_proj.weight",
            DType::Bf16,
            Layout::RowMajor,
            &[c.hidden_size, c.value_dim()],
        )?;
        let router = dense(
            package,
            host,
            prefix,
            "mlp.gate.weight",
            DType::Bf16,
            Layout::RowMajor,
            &[c.num_experts, c.hidden_size],
        )?;
        let shared_expert_gate = dense(
            package,
            host,
            prefix,
            "mlp.shared_expert_gate.weight",
            DType::Bf16,
            Layout::RowMajor,
            &[1, c.hidden_size],
        )?;
        let shared_gate_up = dense(
            package,
            host,
            prefix,
            "mlp.shared_expert.gate_up_proj.weight",
            DType::Bf16,
            Layout::RowMajor,
            &[2 * c.intermediate_size, c.hidden_size],
        )?;
        let shared_down = dense(
            package,
            host,
            prefix,
            "mlp.shared_expert.down_proj.weight",
            DType::Bf16,
            Layout::RowMajor,
            &[c.hidden_size, c.intermediate_size],
        )?;
        let experts = ExpertWeights {
            w13: raw(
                package,
                host,
                prefix,
                "mlp.experts.w13_weight",
                DType::U8,
                Layout::ModeloptNvfp4WeightV1,
                &[c.num_experts, 2 * c.intermediate_size, c.hidden_size / 2],
            )?,
            w13_scales: raw(
                package,
                host,
                prefix,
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
                package,
                host,
                prefix,
                "mlp.experts.w13_weight_scale_2",
                DType::F32,
                Layout::ModeloptNvfp4GlobalScaleV1,
                &[c.num_experts, 2],
            )?,
            w2: raw(
                package,
                host,
                prefix,
                "mlp.experts.w2_weight",
                DType::U8,
                Layout::ModeloptNvfp4WeightV1,
                &[c.num_experts, c.hidden_size, c.intermediate_size / 2],
            )?,
            w2_scales: raw(
                package,
                host,
                prefix,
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
                package,
                host,
                prefix,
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
        self.run_decode_step_impl(inputs, states, None, None)
    }

    pub fn run_decode_step_with_teacher_force(
        &self,
        inputs: &[RequestInput],
        states: &[RequestState],
        teacher_force: &[Vec<i32>],
        teacher_logits: &[Vec<f32>],
    ) -> Result<Vec<RequestOutput>, ReferenceError> {
        self.run_decode_step_impl(inputs, states, Some(teacher_force), Some(teacher_logits))
    }

    fn run_decode_step_impl(
        &self,
        inputs: &[RequestInput],
        states: &[RequestState],
        teacher_force: Option<&[Vec<i32>]>,
        teacher_logits: Option<&[Vec<f32>]>,
    ) -> Result<Vec<RequestOutput>, ReferenceError> {
        if inputs.is_empty() || inputs.len() > 16 || inputs.len() != states.len() {
            return Err(ReferenceError(
                "decode batch must contain 1..=16 matching requests".to_owned(),
            ));
        }
        if teacher_force.is_some_and(|forced| forced.len() != inputs.len())
            || teacher_logits.is_some_and(|logits| logits.len() != inputs.len())
        {
            return Err(ReferenceError(
                "teacher-forced router data must match the request count".to_owned(),
            ));
        }
        for (index, (input, state)) in inputs.iter().zip(states).enumerate() {
            self.validate_request(input, state)?;
            if teacher_force
                .is_some_and(|forced| forced[index].len() != input.tokens * self.config.top_k)
                || teacher_logits.is_some_and(|logits| {
                    logits[index].len() != input.tokens * self.config.num_experts
                })
            {
                return Err(ReferenceError(
                    "teacher-forced router data has an invalid shape".to_owned(),
                ));
            }
        }
        if inputs.len() == 1 {
            let forced = teacher_force
                .zip(teacher_logits)
                .map(|(indices, logits)| (indices[0].as_slice(), logits[0].as_slice()));
            return Ok(vec![self.run_request(&inputs[0], &states[0], forced)]);
        }
        Ok(std::thread::scope(|scope| {
            let handles: Vec<_> = inputs
                .iter()
                .zip(states)
                .enumerate()
                .map(|(index, (input, state))| {
                    scope.spawn(move || {
                        let forced = teacher_force.zip(teacher_logits).map(|(indices, logits)| {
                            (indices[index].as_slice(), logits[index].as_slice())
                        });
                        self.run_request(input, state, forced)
                    })
                })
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

    fn run_request(
        &self,
        input: &RequestInput,
        initial: &RequestState,
        teacher_force: Option<(&[i32], &[f32])>,
    ) -> RequestOutput {
        let pending = initial
            .pending_block
            .as_ref()
            .zip(initial.pending_injection.as_ref())
            .map(|(block, injection)| (block.repeat(input.tokens), injection.repeat(input.tokens)));
        let mut output = self.run_layer(
            input,
            pending
                .as_ref()
                .map(|(block, injection)| (block.as_slice(), injection.as_slice())),
            initial,
            None,
            teacher_force,
        );
        output.ple_conv_states.clear();
        output
    }

    /// One request through this layer. `pending` is per token (block `[T,H]`, injection
    /// `[T,HC]`); PLE, when given, runs on the materialized streams before the attention mix.
    fn run_layer(
        &self,
        input: &RequestInput,
        pending: Option<(&[f32], &[f32])>,
        initial: &RequestState,
        ple: Option<PleStep<'_>>,
        teacher_force: Option<(&[i32], &[f32])>,
    ) -> RequestOutput {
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
            router_logits: Vec::with_capacity(input.tokens * c.num_experts),
            router_probabilities: Vec::with_capacity(input.tokens * c.num_experts),
            ple_conv_states: Vec::new(),
        };
        let mut entry = Vec::with_capacity(input.tokens * token_size);
        for token in 0..input.tokens {
            let streams = &input.streams[token * token_size..(token + 1) * token_size];
            entry.extend(combine(
                streams,
                pending
                    .map(|(block, _)| &block[token * c.hidden_size..(token + 1) * c.hidden_size]),
                pending
                    .map(|(_, injection)| &injection[token * c.hc_count..(token + 1) * c.hc_count]),
                c.hc_count,
            ));
        }
        if let Some(step) = ple {
            let (streams, histories) =
                step.ple
                    .forward(&entry, step.tokens, step.context, step.history);
            entry = streams;
            output.ple_conv_states = histories;
        }
        let mut state = initial.clone();
        for token in 0..input.tokens {
            let combined = &entry[token * token_size..(token + 1) * token_size];
            let (attn_input, attn_injection) = self.mix(&self.attn, combined);
            let (attn_output, conv_history, recurrent) =
                self.gdn(&attn_input, &state.conv_history, &state.recurrent);
            let combined = combine(
                combined,
                Some(&attn_output),
                Some(&attn_injection),
                c.hc_count,
            );
            let (mlp_input, mlp_injection) = self.mix(&self.mlp, &combined);
            let forced = teacher_force.map(|(indices, logits)| {
                (
                    &indices[token * c.top_k..(token + 1) * c.top_k],
                    &logits[token * c.num_experts..(token + 1) * c.num_experts],
                )
            });
            let (mlp_output, indices, weights, logits, probabilities) =
                self.moe(&mlp_input, forced);
            output.streams.extend_from_slice(&combined);
            output.pending_block.extend_from_slice(&mlp_output);
            output.pending_injection.extend_from_slice(&mlp_injection);
            output.conv_states.extend_from_slice(&conv_history);
            output.recurrent_states.extend_from_slice(&recurrent);
            output.router_indices.extend_from_slice(&indices);
            output.router_weights.extend_from_slice(&weights);
            output.router_logits.extend_from_slice(&logits);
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

    fn moe(&self, input: &[f32], teacher_force: Option<(&[i32], &[f32])>) -> MoeOutput {
        let c = &self.config;
        let logits: Vec<f32> = linear(input, &self.router, c.num_experts, c.hidden_size)
            .into_iter()
            .map(round_bf16)
            .collect();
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
            let norm = |x: f32| if x == 0.0 { 0.0 } else { x };
            norm(probabilities[right])
                .total_cmp(&norm(probabilities[left]))
                .then_with(|| left.cmp(&right))
        });
        order.truncate(c.top_k);
        if let Some(forced) = teacher_force.and_then(|(captured, expected_logits)| {
            teacher_forced_order(&order, captured, expected_logits, &logits)
        }) {
            order = forced;
        }
        let mut weights: Vec<f32> = order.iter().map(|&index| probabilities[index]).collect();
        let selected_sum = weights.iter().copied().sum::<f32>();
        for weight in &mut weights {
            *weight /= selected_sum;
        }
        let mut routed = vec![0.0; c.hidden_size];
        for (&expert, &weight) in order.iter().zip(&weights) {
            let gate_global = read_f32(&self.experts.w13_globals, expert * 2);
            let up_global = read_f32(&self.experts.w13_globals, expert * 2 + 1);
            let gate_up = nvfp4_linear_w13(
                input,
                &self.experts.w13,
                &self.experts.w13_scales,
                expert,
                c.intermediate_size,
                c.hidden_size,
                gate_global,
                up_global,
            );
            let mut hidden = vec![0.0; c.intermediate_size];
            for index in 0..c.intermediate_size {
                hidden[index] = silu(gate_up[index]) * gate_up[c.intermediate_size + index];
            }
            let global = read_f32(&self.experts.w2_globals, expert);
            let expert_output = nvfp4_linear(
                &hidden,
                &self.experts.w2,
                &self.experts.w2_scales,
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
        (shared, indices, weights, logits, probabilities)
    }
}

fn round_bf16(value: f32) -> f32 {
    let bits = value.to_bits();
    let rounding = 0x7fff + ((bits >> 16) & 1);
    f32::from_bits(bits.wrapping_add(rounding) & 0xffff_0000)
}

fn reference_bf16_ulp(value: f32) -> f64 {
    let biased = (value.to_bits() >> 23) & 0xff;
    let exponent = i32::try_from(biased).unwrap().max(1) - 127;
    2f64.powi(exponent - 7)
}

fn teacher_forced_order(
    natural: &[usize],
    captured: &[i32],
    expected_logits: &[f32],
    natural_logits: &[f32],
) -> Option<Vec<usize>> {
    let natural_ids: Vec<i32> = natural.iter().map(|&expert| expert as i32).collect();
    crate::executor::compare::router_set_exception(
        &natural_ids,
        captured,
        Some(natural_logits),
        expected_logits,
        natural.len(),
    )?;
    Some(captured.iter().map(|&expert| expert as usize).collect())
}

struct PleStep<'r> {
    ple: &'r PleReference,
    tokens: &'r [i64],
    context: &'r [i64],
    history: &'r [f32],
}

/// PLE for one layer, in f32 like the rest of the reference. Sources (recovered vLLM,
/// `vllm/models/qwen4_exp/nvidia/`): `ple_layer.py:394-429` (forward), `ops/ple.py:185-240`
/// (gate) and `:319-486` (dilated short convolution), `model.py:313-331` (placement).
pub struct PleReference {
    host: PleHost,
    hidden_size: usize,
    hc_count: usize,
    kernel_size: usize,
    epsilon: f32,
    kv: Vec<f32>,
    norm_key: Vec<f32>,
    norm_query: Vec<f32>,
    norm_conv: Vec<f32>,
    conv: Vec<f32>,
}

impl PleReference {
    fn from_package(
        package: &ValidatedPackage<'_>,
        host: Arc<HostTensors>,
        layer: u32,
        config: &Layer0Config,
    ) -> Result<Option<Self>, ReferenceError> {
        let device_host = host.clone();
        let Some(host) = PleHost::from_package(package, host, layer).map_err(ReferenceError)?
        else {
            return Ok(None);
        };
        let prefix = &format!("layers.{layer}.ple.");
        let width = config.hc_count * config.hidden_size;
        let embed = host.hash.heads() * host.row_bytes();
        let conv_shape =
            tensor_shape(package, Some(device_host.as_ref()), prefix, "conv1d.weight")?;
        if conv_shape.len() != 2 || conv_shape[0] != width {
            return Err(ReferenceError("invalid PLE convolution shape".to_owned()));
        }
        let norm = |name: &str| {
            dense(
                package,
                Some(device_host.as_ref()),
                prefix,
                name,
                DType::Bf16,
                Layout::RowMajor,
                &[width],
            )
        };
        Ok(Some(Self {
            hidden_size: config.hidden_size,
            hc_count: config.hc_count,
            kernel_size: conv_shape[1],
            epsilon: config.rms_norm_eps,
            kv: dense(
                package,
                Some(device_host.as_ref()),
                prefix,
                "kv_proj.weight",
                DType::Bf16,
                Layout::RowMajor,
                &[width + config.hidden_size, embed],
            )?,
            norm_key: norm("norm_key.weight")?,
            norm_query: norm("norm_query.weight")?,
            norm_conv: norm("norm_conv.weight")?,
            conv: dense(
                package,
                Some(device_host.as_ref()),
                prefix,
                "conv1d.weight",
                DType::Bf16,
                Layout::RowMajor,
                &conv_shape,
            )?,
            host,
        }))
    }

    /// History window length: `(kernel - 1) * dilation`, with dilation = n-gram size.
    pub fn state_len(&self) -> usize {
        (self.kernel_size - 1) * (self.host.hash.context_len() + 1)
    }

    /// One request's PLE output `[T, HC*H]` and post-token histories `[T, HC*H, state_len]`.
    fn forward(
        &self,
        hidden: &[f32],
        tokens: &[i64],
        context: &[i64],
        history: &[f32],
    ) -> (Vec<f32>, Vec<f32>) {
        let (h, width) = (self.hidden_size, self.hc_count * self.hidden_size);
        let dilation = self.host.hash.context_len() + 1;
        let state_len = self.state_len();
        let embeddings = self
            .host
            .embeddings(tokens, context)
            .expect("validated PLE table covers every hashed row");
        let embed = embeddings.len() / tokens.len();
        let mut gated = vec![0.0; hidden.len()];
        let mut conv_input = vec![0.0; hidden.len()];
        for token in 0..tokens.len() {
            let kv = linear(
                &embeddings[token * embed..(token + 1) * embed],
                &self.kv,
                width + h,
                embed,
            );
            let value = &kv[width..];
            for stream in 0..self.hc_count {
                let range = token * width + stream * h..token * width + (stream + 1) * h;
                let group = stream * h..(stream + 1) * h;
                let mut key = vec![0.0; h];
                let mut query = vec![0.0; h];
                rms_norm(
                    &kv[group.clone()],
                    &self.norm_key[group.clone()],
                    self.epsilon,
                    true,
                    &mut key,
                );
                rms_norm(
                    &hidden[range.clone()],
                    &self.norm_query[group.clone()],
                    self.epsilon,
                    true,
                    &mut query,
                );
                let d = dot(&key, &query) / (h as f32).sqrt();
                let gate = sigmoid(d.signum() * (d.abs().max(1e-6)).sqrt() * f32::from(d != 0.0));
                let scaled: Vec<f32> = value.iter().map(|value| gate * value).collect();
                rms_norm(
                    &scaled,
                    &self.norm_conv[group],
                    self.epsilon,
                    true,
                    &mut conv_input[range.clone()],
                );
                gated[range].copy_from_slice(&scaled);
            }
        }
        let mut output = vec![0.0; hidden.len()];
        let mut histories = vec![0.0; tokens.len() * width * state_len];
        // The virtual sequence is [history ; this step's convolution inputs].
        let tap = |channel: usize, index: usize| {
            if index < state_len {
                history[channel * state_len + index]
            } else {
                conv_input[(index - state_len) * width + channel]
            }
        };
        for token in 0..tokens.len() {
            for channel in 0..width {
                let mut sum = 0.0;
                for k in 0..self.kernel_size {
                    sum += self.conv[channel * self.kernel_size + k]
                        * tap(channel, token + dilation * k);
                }
                let index = token * width + channel;
                output[index] = hidden[index] + gated[index] + silu(sum);
                for window in 0..state_len {
                    histories[(token * width + channel) * state_len + window] =
                        tap(channel, token + 1 + window);
                }
            }
        }
        (output, histories)
    }
}

/// One decoder layer of a range.
pub struct RangeLayer<'a> {
    pub index: u32,
    pub model: Layer0Reference<'a>,
    pub ple: Option<PleReference>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct RangeInput {
    pub input: RequestInput,
    pub token_ids: Vec<i64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct RangeState {
    /// One state per layer; only the first layer's pending block/injection are used.
    pub layers: Vec<RequestState>,
    pub ngram_context: Vec<i64>,
    /// `[HC*H, state_len]` dim-major; empty when the range has no PLE layer.
    pub ple_history: Vec<f32>,
}

/// Contiguous GDN layers run token-parallel: each layer consumes the previous layer's per-token
/// streams and pending block/injection (`model.py:535-543`).
pub struct RangeReference<'a> {
    pub layers: Vec<RangeLayer<'a>>,
}

impl<'a> RangeReference<'a> {
    pub fn from_package(
        package: &ValidatedPackage<'a>,
        host: Option<Arc<HostTensors>>,
    ) -> Result<Self, ReferenceError> {
        let shape = package
            .manifest()
            .shape
            .layer_range()
            .ok_or_else(|| ReferenceError("package has no layer range".to_owned()))?;
        Self::for_layers(package, host, &shape.layers().collect::<Vec<_>>())
    }

    /// A contiguous subset of the package's layers.
    pub fn for_layers(
        package: &ValidatedPackage<'a>,
        host: Option<Arc<HostTensors>>,
        indices: &[u32],
    ) -> Result<Self, ReferenceError> {
        let mut layers = Vec::new();
        for &index in indices {
            let model =
                Layer0Reference::from_package_layer_with_host(package, index, host.clone())?;
            let ple = match &host {
                Some(host) => {
                    PleReference::from_package(package, host.clone(), index, model.config())?
                }
                None if package
                    .tensor_metadata_with_host(
                        &format!("layers.{index}.ple.kv_proj.weight"),
                        host.as_deref(),
                    )
                    .is_some() =>
                {
                    return Err(ReferenceError(format!(
                        "layer {index} has PLE but no host table was supplied"
                    )));
                }
                None => None,
            };
            layers.push(RangeLayer { index, model, ple });
        }
        Ok(Self { layers })
    }

    pub fn ple(&self) -> Option<&PleReference> {
        self.layers.iter().find_map(|layer| layer.ple.as_ref())
    }

    /// Outputs indexed `[layer][request]`.
    pub fn run_decode_step(
        &self,
        inputs: &[RangeInput],
        states: &[RangeState],
    ) -> Result<Vec<Vec<RequestOutput>>, ReferenceError> {
        self.run_decode_step_impl(inputs, states, None, None)
    }

    pub fn run_decode_step_with_teacher_force(
        &self,
        inputs: &[RangeInput],
        states: &[RangeState],
        teacher_force: &[Vec<Vec<i32>>],
        teacher_logits: &[Vec<Vec<f32>>],
    ) -> Result<Vec<Vec<RequestOutput>>, ReferenceError> {
        self.run_decode_step_impl(inputs, states, Some(teacher_force), Some(teacher_logits))
    }

    fn run_decode_step_impl(
        &self,
        inputs: &[RangeInput],
        states: &[RangeState],
        teacher_force: Option<&[Vec<Vec<i32>>]>,
        teacher_logits: Option<&[Vec<Vec<f32>>]>,
    ) -> Result<Vec<Vec<RequestOutput>>, ReferenceError> {
        if inputs.is_empty() || inputs.len() > 16 || inputs.len() != states.len() {
            return Err(ReferenceError(
                "decode batch must contain 1..=16 matching requests".to_owned(),
            ));
        }
        if teacher_force.is_some_and(|forced| forced.len() != self.layers.len())
            || teacher_logits.is_some_and(|logits| logits.len() != self.layers.len())
        {
            return Err(ReferenceError(
                "teacher-forced router data must match the layer count".to_owned(),
            ));
        }
        for (request, (input, state)) in inputs.iter().zip(states).enumerate() {
            if state.layers.len() != self.layers.len()
                || input.token_ids.len() != input.input.tokens
            {
                return Err(ReferenceError(
                    "each request needs one state per layer and one token id per token".to_owned(),
                ));
            }
            for (position, (layer, layer_state)) in
                self.layers.iter().zip(&state.layers).enumerate()
            {
                layer.model.validate_request(&input.input, layer_state)?;
                if teacher_force.is_some_and(|forced| {
                    forced[position].len() != inputs.len()
                        || forced[position][request].len()
                            != input.input.tokens * layer.model.config.top_k
                }) || teacher_logits.is_some_and(|logits| {
                    logits[position].len() != inputs.len()
                        || logits[position][request].len()
                            != input.input.tokens * layer.model.config.num_experts
                }) {
                    return Err(ReferenceError(
                        "teacher-forced router data has an invalid shape".to_owned(),
                    ));
                }
            }
            if let Some(ple) = self.ple() {
                let width = ple.hc_count * ple.hidden_size;
                if state.ngram_context.len() != ple.host.hash.context_len()
                    || state.ple_history.len() != width * ple.state_len()
                {
                    return Err(ReferenceError("invalid PLE request state".to_owned()));
                }
            }
        }
        let per_request: Vec<Vec<RequestOutput>> = std::thread::scope(|scope| {
            let handles: Vec<_> = inputs
                .iter()
                .zip(states)
                .enumerate()
                .map(|(request, (input, state))| {
                    scope.spawn(move || {
                        self.run_request(
                            input,
                            state,
                            teacher_force.map(|forced| {
                                forced
                                    .iter()
                                    .map(|layer| layer[request].clone())
                                    .collect::<Vec<_>>()
                            }),
                            teacher_logits.map(|logits| {
                                logits
                                    .iter()
                                    .map(|layer| layer[request].clone())
                                    .collect::<Vec<_>>()
                            }),
                        )
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|handle| handle.join().expect("reference worker panicked"))
                .collect()
        });
        Ok((0..self.layers.len())
            .map(|layer| {
                per_request
                    .iter()
                    .map(|outputs| outputs[layer].clone())
                    .collect()
            })
            .collect())
    }

    fn run_request(
        &self,
        input: &RangeInput,
        state: &RangeState,
        teacher_force: Option<Vec<Vec<i32>>>,
        teacher_logits: Option<Vec<Vec<f32>>>,
    ) -> Vec<RequestOutput> {
        let first = &state.layers[0];
        let mut pending = first
            .pending_block
            .as_ref()
            .zip(first.pending_injection.as_ref())
            .map(|(block, injection)| {
                (
                    block.repeat(input.input.tokens),
                    injection.repeat(input.input.tokens),
                )
            });
        let mut streams = input.input.clone();
        let mut outputs = Vec::with_capacity(self.layers.len());
        for (position, (layer, layer_state)) in self.layers.iter().zip(&state.layers).enumerate() {
            let step = layer.ple.as_ref().map(|ple| PleStep {
                ple,
                tokens: &input.token_ids,
                context: &state.ngram_context,
                history: &state.ple_history,
            });
            let output = layer.model.run_layer(
                &streams,
                pending
                    .as_ref()
                    .map(|(block, injection)| (block.as_slice(), injection.as_slice())),
                layer_state,
                step,
                teacher_force
                    .as_ref()
                    .zip(teacher_logits.as_ref())
                    .map(|(forced, logits)| {
                        (forced[position].as_slice(), logits[position].as_slice())
                    }),
            );
            streams.streams.clone_from(&output.streams);
            pending = Some((
                output.pending_block.clone(),
                output.pending_injection.clone(),
            ));
            outputs.push(output);
        }
        outputs
    }
}

fn load_hyper_connection(
    package: &ValidatedPackage<'_>,
    host: Option<&HostTensors>,
    prefix: &str,
    role: &str,
    config: &Layer0Config,
) -> Result<HyperConnection, ReferenceError> {
    let flat = config.hc_count * config.hidden_size;
    let norm = dense(
        package,
        host,
        prefix,
        &format!("{role}.hc_norm.weight"),
        DType::Bf16,
        Layout::RowMajor,
        &[flat],
    )?;
    let up = dense(
        package,
        host,
        prefix,
        &format!("{role}.input_mix_weight_up.weight"),
        DType::Bf16,
        Layout::RowMajor,
        &[flat, config.hc_lowrank],
    )?;
    let fused_name = format!("{role}.input_mix_weight_down_block_inject.weight");
    let shape = tensor_shape(package, host, prefix, &fused_name)?;
    if shape.len() != 2 || shape[1] != flat || shape[0] < config.hc_lowrank + config.hc_count {
        return Err(ReferenceError(format!("invalid fused HC shape for {role}")));
    }
    let fused = dense(
        package,
        host,
        prefix,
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
    host: Option<&HostTensors>,
    prefix: &str,
    suffix: &str,
) -> Result<Vec<usize>, ReferenceError> {
    let name = format!("{prefix}{suffix}");
    package
        .tensor_metadata_with_host(&name, host)
        .map(|(_, shape, _)| dimensions(shape))
        .ok_or_else(|| ReferenceError(format!("missing tensor {name}")))
}

fn raw<'a>(
    package: &ValidatedPackage<'a>,
    host: Option<&HostTensors>,
    prefix: &str,
    suffix: &str,
    dtype: DType,
    layout: Layout,
    shape: &[usize],
) -> Result<Cow<'a, [u8]>, ReferenceError> {
    let name = format!("{prefix}{suffix}");
    let validate = |actual_dtype, actual_shape, actual_layout| {
        if actual_dtype != dtype || actual_layout != layout || dimensions(actual_shape) != shape {
            return Err(ReferenceError(format!(
                "tensor metadata mismatch for {name}"
            )));
        }
        Ok(())
    };
    if let Some((descriptor, bytes)) = package.tensor(&name) {
        validate(descriptor.dtype, &descriptor.shape, descriptor.layout)?;
        return Ok(Cow::Borrowed(bytes));
    }
    let (actual_dtype, actual_shape, actual_layout, bytes) = package
        .tensor_with_host(&name, host)
        .ok_or_else(|| ReferenceError(format!("missing tensor {name}")))?;
    validate(actual_dtype, actual_shape, actual_layout)?;
    Ok(Cow::Owned(bytes.into_owned()))
}

fn dense(
    package: &ValidatedPackage<'_>,
    host: Option<&HostTensors>,
    prefix: &str,
    suffix: &str,
    dtype: DType,
    layout: Layout,
    shape: &[usize],
) -> Result<Vec<f32>, ReferenceError> {
    let name = format!("{prefix}{suffix}");
    let (actual_dtype, actual_shape, actual_layout, bytes) = package
        .tensor_with_host(&name, host)
        .ok_or_else(|| ReferenceError(format!("missing tensor {name}")))?;
    if actual_dtype != dtype || actual_layout != layout || dimensions(actual_shape) != shape {
        return Err(ReferenceError(format!(
            "tensor metadata mismatch for {name}"
        )));
    }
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

pub(crate) fn combine(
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

#[allow(clippy::too_many_arguments)]
fn nvfp4_linear_w13(
    input: &[f32],
    packed: &[u8],
    scales: &[u8],
    expert: usize,
    intermediate: usize,
    columns: usize,
    gate_global: f32,
    up_global: f32,
) -> Vec<f32> {
    let rows = 2 * intermediate;
    let packed_columns = columns / 2;
    let groups = columns / GROUP_SIZE;
    let packed_base = expert * rows * packed_columns;
    let scale_base = expert * rows * groups;
    let mut output = vec![0.0; rows];
    for row in 0..rows {
        let global_scale = if row < intermediate {
            gate_global
        } else {
            up_global
        };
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

/// CPU reference for the rank-1 tail (docs/rank1.md): the final HC mixer
/// (`use_combine=False`, no new injection) plus the untied BF16 lm_head.
/// Mirrors vLLM model.py:611-624 and hyperconnection.py:153-188.
pub struct FinalHeadReference {
    pub hidden_size: usize,
    pub hc_count: usize,
    pub hc_lowrank: usize,
    pub vocab_size: usize,
    norm: Vec<f32>,
    down: Vec<f32>,
    up: Vec<f32>,
    lm_head: Vec<f32>,
}

/// One token's head outputs: materialized streams, sampled stream, logits, greedy id.
pub struct HeadOutput {
    pub multi: Vec<f32>,
    pub sample: Vec<f32>,
    /// BF16-rounded logits, as vLLM's BF16 lm_head emits them.
    pub logits: Vec<f32>,
    pub argmax: usize,
    /// Top-1/top-2 gap within 1 BF16 ulp: another correct implementation may pick either.
    pub near_tie: bool,
}

impl FinalHeadReference {
    pub fn from_package(package: &ValidatedPackage<'_>) -> Result<Self, ReferenceError> {
        Self::from_package_with_host(package, None)
    }

    pub fn from_package_with_host(
        package: &ValidatedPackage<'_>,
        host: Option<&HostTensors>,
    ) -> Result<Self, ReferenceError> {
        let shape = |name: &str| -> Result<Vec<usize>, ReferenceError> {
            let (_, shape, _) = package
                .tensor_metadata_with_host(name, host)
                .ok_or_else(|| ReferenceError(format!("missing tensor {name}")))?;
            Ok(dimensions(shape))
        };
        let norm_shape = shape("hyper_connection_mixer.hc_norm.weight")?;
        let down_shape = shape("hyper_connection_mixer.input_mix_weight_down.weight")?;
        let lm_shape = shape("lm_head.weight")?;
        if norm_shape.len() != 1 || down_shape.len() != 2 || down_shape[1] != norm_shape[0] {
            return Err(ReferenceError("invalid final mixer shapes".to_owned()));
        }
        if lm_shape.len() != 2 {
            return Err(ReferenceError(
                "lm_head.weight must be [vocab, hidden]".to_owned(),
            ));
        }
        let (vocab_size, hidden_size) = (lm_shape[0], lm_shape[1]);
        if hidden_size == 0 || !norm_shape[0].is_multiple_of(hidden_size) {
            return Err(ReferenceError(
                "hc_norm width is not a multiple of hidden".to_owned(),
            ));
        }
        let flat = norm_shape[0];
        Ok(Self {
            hidden_size,
            hc_count: flat / hidden_size,
            hc_lowrank: down_shape[0],
            vocab_size,
            norm: dense(
                package,
                host,
                "",
                "hyper_connection_mixer.hc_norm.weight",
                DType::Bf16,
                Layout::RowMajor,
                &[flat],
            )?,
            down: dense(
                package,
                host,
                "",
                "hyper_connection_mixer.input_mix_weight_down.weight",
                DType::Bf16,
                Layout::RowMajor,
                &down_shape,
            )?,
            up: dense(
                package,
                host,
                "",
                "hyper_connection_mixer.input_mix_weight_up.weight",
                DType::Bf16,
                Layout::RowMajor,
                &[flat, down_shape[0]],
            )?,
            lm_head: dense(
                package,
                host,
                "",
                "lm_head.weight",
                DType::Bf16,
                Layout::RowMajor,
                &lm_shape,
            )?,
        })
    }

    /// Synthetic head for tests; shapes follow from the weight lengths.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_parts(
        hidden_size: usize,
        hc_count: usize,
        hc_lowrank: usize,
        vocab_size: usize,
        norm: Vec<f32>,
        down: Vec<f32>,
        up: Vec<f32>,
        lm_head: Vec<f32>,
    ) -> Self {
        Self {
            hidden_size,
            hc_count,
            hc_lowrank,
            vocab_size,
            norm,
            down,
            up,
            lm_head,
        }
    }

    pub fn forward(
        &self,
        streams: &[f32],
        pending_block: Option<&[f32]>,
        pending_injection: Option<&[f32]>,
    ) -> Result<HeadOutput, ReferenceError> {
        let flat = self.hc_count * self.hidden_size;
        if streams.len() != flat {
            return Err(ReferenceError(
                "streams must have HC*hidden values".to_owned(),
            ));
        }
        if pending_block.is_some() != pending_injection.is_some() {
            return Err(ReferenceError(
                "pending block and injection go together".to_owned(),
            ));
        }
        if let (Some(block), Some(injection)) = (pending_block, pending_injection)
            && (block.len() != self.hidden_size || injection.len() != self.hc_count)
        {
            return Err(ReferenceError(
                "pending block/injection shape mismatch".to_owned(),
            ));
        }
        // vLLM's hc_combine_norm stores the combined streams in BF16 before the norm.
        let multi: Vec<f32> = combine(streams, pending_block, pending_injection, self.hc_count)
            .iter()
            .map(|&value| round_bf16(value))
            .collect();
        let mut normed = vec![0.0; flat];
        for stream in 0..self.hc_count {
            let offset = stream * self.hidden_size;
            rms_norm(
                &multi[offset..offset + self.hidden_size],
                &self.norm[offset..offset + self.hidden_size],
                RMS_NORM_EPS,
                true,
                &mut normed[offset..offset + self.hidden_size],
            );
        }
        // vLLM stores every final-mixer intermediate in BF16 (docs/rank1.md):
        // normed xn, down output, hc_silu output and the up gate.
        for value in &mut normed {
            *value = round_bf16(*value);
        }
        let lowrank: Vec<f32> = linear(&normed, &self.down, self.hc_lowrank, flat)
            .iter()
            .map(|&value| round_bf16(value))
            .collect();
        let activated: Vec<f32> = lowrank
            .iter()
            .map(|&value| round_bf16(silu(value / self.hc_count as f32)))
            .collect();
        let gate: Vec<f32> = linear(&activated, &self.up, flat, self.hc_lowrank)
            .iter()
            .map(|&value| round_bf16(value))
            .collect();
        let mut sample = vec![0.0; self.hidden_size];
        for (hidden, output) in sample.iter_mut().enumerate() {
            let mut sum = 0.0;
            for stream in 0..self.hc_count {
                let index = stream * self.hidden_size + hidden;
                sum += sigmoid(gate[index]) * normed[index];
            }
            *output = sum / self.hc_count as f32;
        }
        for value in &mut sample {
            *value = round_bf16(*value);
        }
        let logits: Vec<f32> = linear(&sample, &self.lm_head, self.vocab_size, self.hidden_size)
            .iter()
            .map(|&value| round_bf16(value))
            .collect();
        // First maximal index wins, matching greedy sampling tie behavior.
        let mut argmax = 0;
        let mut runner_up = f32::NEG_INFINITY;
        for (index, &value) in logits.iter().enumerate() {
            if value > logits[argmax] {
                runner_up = runner_up.max(logits[argmax]);
                argmax = index;
            } else if index != argmax {
                runner_up = runner_up.max(value);
            }
        }
        let near_tie = self.vocab_size > 1
            && f64::from(logits[argmax] - runner_up) <= reference_bf16_ulp(logits[argmax]);
        Ok(HeadOutput {
            multi,
            sample,
            logits,
            argmax,
            near_tie,
        })
    }
}
