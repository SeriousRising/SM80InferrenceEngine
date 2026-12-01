//! Per-family step timing (docs/perf-step.md): classifies the kernels of one
//! executor step into the families the perf report aggregates, and runs the
//! synthetic timing-only step (`layer0-run --perf-step`) that needs no E1
//! reference, no capture and no output downloads.

use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

use crate::cuda::Context;
use crate::execution_package::ExecutionPackage;

use super::e1::{BenchmarkReport, PhaseTiming, TimingSummary, benchmark_report};
use super::{
    DecodeRequest, ExecutorError, ExecutorOptions, HC_WIDTH, KernelTiming, Layer0Executor,
    MAX_REQUESTS, StepTiming,
};

/// The launch section a kernel belongs to; set by the executor before each
/// section launches so the generic GEMM names (`cublas_bf16_gemm`,
/// `bf16_gemm`) still land in the right family.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum TimingSection {
    #[default]
    Other,
    /// HC combine/mix launches around the token mixer and MLP.
    Hc,
    /// GDN in/out projections (qkvz BF16 or W8A16, ba, out_proj).
    GdnProjection,
    /// GDN causal conv, recurrent delta-rule update and their unpack/norm.
    GdnConvRecurrent,
    /// The whole QSA attention section (docs/kernels-qsa.md).
    QsaAttention,
    /// Router GEMM plus `router_top10`.
    Router,
    /// Expert projections, alignment, shared expert and the final reduce.
    Moe,
    /// PLE kv projection, gate and short conv (host lookup is in `PleTiming`).
    Ple,
    /// Final HC mixer, lm_head GEMM and argmax.
    FinalHead,
}

impl TimingSection {
    pub fn family(self) -> &'static str {
        match self {
            Self::Other => "other",
            Self::Hc => "hc",
            Self::GdnProjection => "gdn_projection",
            Self::GdnConvRecurrent => "gdn_conv_recurrent",
            Self::QsaAttention => "qsa_attention",
            Self::Router => "router",
            Self::Moe => "moe",
            Self::Ple => "ple",
            Self::FinalHead => "final_head",
        }
    }
}

/// Family for a kernel launched outside a marked section (tuners, future
/// call sites). Section-stamped timings never reach this fallback.
pub fn classify_kernel(name: &str) -> &'static str {
    let base = name.split('/').next().unwrap_or(name);
    match base {
        "nvfp4_gate_up"
        | "nvfp4_down"
        | "moe_align_block_size"
        | "moe_reduce_shared_gate"
        | "marlin_moe_align8"
        | "marlin_moe_align8_warp"
        | "marlin_moe_align8_chunk256"
        | "marlin_moe_align8_fast_e512_k10"
        | "marlin_moe_align16_fast_e512_k10"
        | "marlin_moe_align32_fast_e512_k10"
        | "marlin_moe_align32_fast3072_e512_k10"
        | "marlin_moe_align64_fast_e512_k10"
        | "marlin_nvfp4_m8_k128_n128_t256"
        | "marlin_nvfp4_m8_k64_n128_t128"
        | "marlin_nvfp4_m8_k128_n64_t128"
        | "silu_and_mul"
        | "silu_and_mul_strided_bf16"
        | super::router_cuda::SILU_STRIDED_V2_KERNEL
        | "moe_reduce_shared_gate_strided_bf16"
        | "moe_reduce_shared_gate_strided_bf16_v2"
        | super::router_cuda::MOE_REDUCE_SHARED_GATE_V4_KERNEL
        | super::small_gemm_cuda::TC_M8_SILU_MUL_N8_KERNEL
        | super::small_gemm_cuda::TC_M8_SILU_MUL_N16_KERNEL
        | super::small_gemm_cuda::TC_M8_SILU_MUL_N8_PREPACKED_KERNEL
        | super::small_gemm_cuda::TC_M8_SILU_MUL_N16_PREPACKED_KERNEL => "moe",
        name if name.starts_with("marlin_nvfp4_fast_") => "moe",
        "router_top10"
        | "router_top10_cuda"
        | "router_top10_align8_fused_e512_k10"
        | "router_top10_align8_m8_v2_e512_k10"
        | "router_top10_align8_m64_v2_e512_k10"
        | super::small_gemm_cuda::TC_M8_N8_KERNEL
        | super::small_gemm_cuda::TC_M8_N16_KERNEL
        | super::small_gemm_cuda::TC_M8_N8_PREPACKED_KERNEL
        | super::small_gemm_cuda::TC_M8_REPACK_B_KERNEL => "router",
        "gdn_conv_history"
        | "gdn_conv_history_k8"
        | "causal_conv1d_update"
        | "gdn_unpack_qkv"
        | "fused_sigmoid_gating_delta_rule_update"
        | "gdn_conv_prepare"
        | "gdn_recurrent_prepared"
        | "gdn_conv_prefill"
        | "gdn_conv_final_state"
        | "gdn_chunk_prefill"
        | "gdn_prefill_prepare"
        | "gdn_prefill_warp"
        | "gdn_recurrent_warp"
        | super::gdn_cuda::RECURRENT_K8_KERNEL
        | super::gdn_cuda::RECURRENT_K8_FUSED_NORM_KERNEL
        | super::gdn_cuda::RECURRENT_TREE_K8_KERNEL
        | super::gdn_cuda::CONV_PREPARE_BA_KERNEL
        | super::gdn_cuda::CONV_PREPARE_BA_K8_KERNEL
        | super::gdn_cuda::CONV_PREPARE_BA_WINDOW_KERNEL
        | super::gdn_cuda::CONV_PREPARE_BA_K8_WINDOW_KERNEL
        | super::gdn_cuda::CONV_PREPARE_BA_TREE_K8_KERNEL
        | super::gdn_cuda::GATED_RMS_NORM_KERNEL
        | super::gdn_cuda::BATCH_COMMIT_RESTORE_KERNEL
        | super::gdn_cuda::DELTA_REPLAY_K8_KERNEL
        | super::gdn_cuda::DELTA_REPLAY_K8_V2_KERNEL
        | super::gdn_cuda::DELTA_REPLAY_K8_FUSED_NORM_KERNEL
        | super::gdn_cuda::DELTA_REPLAY_BATCH_FUSED_NORM_KERNEL
        | super::gdn_cuda::DELTA_REPLAY_TREE_K8_KERNEL
        | super::gdn_cuda::FLUSH_DELTA_REPLAY_KERNEL
        | super::gdn_chunk_cuda::WY_PREP_KERNEL
        | super::gdn_chunk_cuda::WY_PREP_V5_KERNEL
        | super::gdn_chunk_cuda::WY_PREP_V6_KERNEL
        | super::gdn_chunk_cuda::STATE_SCAN_KERNEL
        | super::gdn_chunk_cuda::STATE_SCAN_V4_KERNEL
        | super::gdn_chunk_cuda::STATE_SCAN_V5_KERNEL
        | super::gdn_chunk_cuda::STATE_SCAN_V6_KERNEL
        | super::gdn_chunk_cuda::CONV_PREPARE_BA_PREFILL_KERNEL
        | super::gdn_chunk_cuda::CONV_PREPARE_BA_PREFILL_V4_KERNEL
        | super::gdn_chunk_cuda::CONV_PREPARE_BA_PREFILL_V5_KERNEL
        | super::gdn_chunk_cuda::CONV_PREPARE_BA_PREFILL_V6_KERNEL
        | "gdn_gated_rms_norm" => "gdn_conv_recurrent",
        "w8a16_gemm" | "split_ba_bf16" | super::small_gemm_cuda::TC_M8_SMALL_N_SK_KERNEL => {
            "gdn_projection"
        }
        name if name.starts_with("marlin_dense_u8_") => "gdn_projection",
        "qsa_qk_norm_rope_cache"
        | "qsa_index_prep"
        | "qsa_prep_fused_cuda"
        | "qsa_ring_snapshot_k8"
        | "qsa_index_scores"
        | super::qsa::FULL80_SCORES
        | super::qsa::DECODE_FAST_SCORES5
        | super::qsa::DECODE_FAST_SCORES
        | super::qsa_scores_cuda::SCORES_M1_KERNEL
        | super::qsa_scores_cuda::SCORES_M8_KERNEL
        | super::qsa_scores_cuda::SCORES_M16_KERNEL
        | super::qsa_scores_cuda::SCORES_M32_KERNEL => "qsa_attention",
        name if name.starts_with("qsa_index_scores_") => "qsa_attention",
        "qsa_select"
        | super::qsa_cuda::SELECT_KERNEL
        | super::qsa_cuda::SELECT_SPLIT_HIST_KERNEL
        | super::qsa_cuda::SELECT_SPLIT_THRESH_KERNEL
        | super::qsa_cuda::SELECT_SPLIT_COMPACT_KERNEL
        | super::qsa_cuda::SELECT_SPLIT_FINALIZE_KERNEL
        | super::qsa_cuda::TREE_QK_NORM_ROPE_CACHE_KERNEL
        | super::qsa_cuda::TREE_INDEX_PREP_KERNEL
        | super::qsa_cuda::TREE_BLOCK_SCORES_KERNEL
        | super::qsa_cuda::TREE_REMAP_SELECTION_KERNEL
        | super::qsa_cuda::TREE_COMMIT_COMPACT_KERNEL
        | super::qsa::SELECT_TILES
        | super::qsa::SELECT_JOIN
        | super::qsa::SELECT_PACK
        | "qsa_attention"
        | super::qsa::FULL80_ATTENTION
        | "qsa_attention_split"
        | super::qsa::DECODE_FAST_ATTENTION_SPLIT
        | "qsa_attention_merge"
        | super::qsa_prefill_cuda::DIRECT_KERNEL
        | super::qsa_prefill_cuda::SPLIT_KERNEL
        | super::qsa_prefill_cuda::MERGE_KERNEL => "qsa_attention",
        "hc_combine"
        | "hc_gemma_rms_norm"
        | "hc_combine_norm"
        | "hc_combine_norm_partial"
        | "hc_combine_norm_finish"
        | "hc_lowrank_silu"
        | "hc_down_epilogue"
        | super::hc_cuda::DOWN_EPILOGUE_KERNEL
        | "hc_gated_mix"
        | "hc_gated_mix_chunks"
        | "split_hc_down_bf16"
        | super::hc_cuda::COMBINE_NORM_KERNEL
        | super::hc_cuda::COMBINE_NORM_160_KERNEL
        | super::hc_cuda::DOWN_BF16_FUSED_KERNEL
        | super::hc_cuda::DOWN_W8A16_FUSED_KERNEL
        | super::hc_cuda::UP_GATED_MIX_BF16_KERNEL
        | super::hc_cuda::UP_GATED_MIX_W8A16_KERNEL
        | super::hc_cuda::UP_REPACK_W8A16_KERNEL
        | super::hc_cuda::UP_GATED_MIX_W8A16_REPACKED_KERNEL
        | super::hc_cuda::REPACK_DOWN_W8A16_KERNEL
        | super::hc_cuda::COMBINE_NORM_DOWN_W8A16_REPACKED_M8_KERNEL
        | super::hc_cuda::DOWN_W8A16_REPACKED_FUSED_KERNEL
        | super::hc_cuda::DOWN_W8A16_REPACKED_N24_SK5_KERNEL
        | super::hc_cuda::UP_GATED_MIX_W8A16_REPACKED_M8_KERNEL
        | super::hc_cuda::DOWN_W8A16_REPACKED_FUSED_M64_KERNEL
        | super::hc_cuda::UP_GATED_MIX_W8A16_REPACKED_M64_KERNEL
        | super::hc_cuda::GATED_MIX_CHUNKS_KERNEL => "hc",
        "ple_gate"
        | "ple_short_conv"
        | "ple_short_conv_k8"
        | "ple_short_conv_prefill_cuda"
        | super::router_cuda::PLE_GATE_KERNEL
        | super::router_cuda::PLE_SHORT_CONV_DECODE_KERNEL
        | super::gdn_cuda::PLE_SHORT_CONV_TREE_K8_KERNEL => "ple",
        "lm_argmax"
        | "lm_topk"
        | "lm_topk_split_cuda"
        | "lm_topk_merge_cuda"
        | "lm_topk20_split_cuda"
        | "lm_topk20_merge_cuda"
        | "lm_topk20_penalized_split_cuda"
        | "lm_topk20_penalized_tree_split_cuda"
        | "lm_topk20_penalized_batch_split_cuda"
        | "lm_topk20_penalized_merge_cuda"
        | "lm_argmax_split_cuda"
        | "lm_argmax_merge_cuda"
        | "mtp_gather_last_rows_cuda"
        | "mtp_chain_step_link_cuda"
        | "mtp_chain_step_link_v2_cuda"
        | "mtp_chain_step_link_v3_cuda"
        | "mtp_chain_step_link_v4_cuda"
        | "mtp_chain_step_link_batch_cuda" => "final_head",
        _ => "other",
    }
}

/// Median GPU seconds and launch count of one family over benchmark steps.
#[derive(Clone, Debug)]
pub struct FamilyBenchmark {
    pub family: String,
    pub gpu: TimingSummary,
    /// Launches per step (from the first step; fixed for a step shape).
    pub launches: usize,
}

/// Median GPU seconds of one (layer, family) cell over benchmark steps.
#[derive(Clone, Debug)]
pub struct LayerFamilyBenchmark {
    pub layer: u32,
    /// `gdn`, `qsa`, `head` or `-` for launches outside a layer.
    pub layer_kind: String,
    pub family: String,
    pub gpu: TimingSummary,
    pub launches: usize,
}

fn summarize(values: Vec<f64>) -> TimingSummary {
    let mut values = values;
    values.sort_by(f64::total_cmp);
    let percentile = |p: f64| values[((values.len() - 1) as f64 * p) as usize];
    TimingSummary {
        median_seconds: percentile(0.5),
        p10_seconds: percentile(0.1),
        p90_seconds: percentile(0.9),
    }
}

fn aggregate<K: Clone + Ord>(
    steps: &[StepTiming],
    key: fn(&KernelTiming) -> K,
) -> Vec<(K, TimingSummary, usize)> {
    let mut samples = BTreeMap::<K, Vec<f64>>::new();
    let mut launches = BTreeMap::<K, usize>::new();
    for (index, step) in steps.iter().enumerate() {
        let mut totals = BTreeMap::<K, f64>::new();
        let mut counts = BTreeMap::<K, usize>::new();
        for kernel in &step.kernels {
            let cell = key(kernel);
            *totals.entry(cell.clone()).or_default() += kernel.gpu_seconds;
            *counts.entry(cell).or_default() += 1;
        }
        for (cell, total) in totals {
            samples.entry(cell).or_default().push(total);
        }
        if index == 0 {
            launches = counts;
        }
    }
    samples
        .into_iter()
        .map(|(cell, values)| {
            let count = launches.get(&cell).copied().unwrap_or(0);
            (cell, summarize(values), count)
        })
        .collect()
}

/// Per-family medians over `steps`, slowest first.
pub fn family_benchmarks(steps: &[StepTiming]) -> Vec<FamilyBenchmark> {
    let mut families: Vec<_> = aggregate(steps, |kernel| kernel.family.to_owned())
        .into_iter()
        .map(|(family, gpu, launches)| FamilyBenchmark {
            family,
            gpu,
            launches,
        })
        .collect();
    families.sort_by(|a, b| b.gpu.median_seconds.total_cmp(&a.gpu.median_seconds));
    families
}

/// Per-(layer, family) medians over `steps`, by layer then slowest first.
pub fn layer_family_benchmarks(steps: &[StepTiming]) -> Vec<LayerFamilyBenchmark> {
    let mut cells: Vec<_> = aggregate(steps, |kernel| {
        (
            kernel.layer.unwrap_or(u32::MAX),
            kernel.layer_kind.to_owned(),
            kernel.family.to_owned(),
        )
    })
    .into_iter()
    .map(
        |((layer, layer_kind, family), gpu, launches)| LayerFamilyBenchmark {
            layer,
            layer_kind,
            family,
            gpu,
            launches,
        },
    )
    .collect();
    cells.sort_by(|a, b| {
        a.layer
            .cmp(&b.layer)
            .then(b.gpu.median_seconds.total_cmp(&a.gpu.median_seconds))
    });
    cells
}

/// Step GPU time no timed kernel accounts for: the untimed D2D copies
/// (HC split copies, B/A split, `save_snapshots`) plus launch gaps, median.
pub fn unaccounted_seconds(steps: &[StepTiming]) -> Option<f64> {
    if steps.is_empty() || steps.iter().all(|step| step.kernels.is_empty()) {
        return None;
    }
    let mut values: Vec<f64> = steps
        .iter()
        .map(|step| {
            step.gpu_seconds
                - step
                    .kernels
                    .iter()
                    .map(|kernel| kernel.gpu_seconds)
                    .sum::<f64>()
        })
        .collect();
    values.sort_by(f64::total_cmp);
    Some(values[values.len() / 2])
}

/// Synthetic hidden-state source. Random mode probes the model router before
/// falling back to seeded uniform routing below half the uniform expectation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PerfInputs {
    #[default]
    Zero,
    Random,
}

pub const PERF_INPUT_SEED: u64 = 20261105;

impl PerfInputs {
    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "zero" => Ok(Self::Zero),
            "random" => Ok(Self::Random),
            _ => Err("--perf-inputs must be zero or random".to_owned()),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Zero => "zero",
            Self::Random => "random",
        }
    }

    fn hidden(self, count: usize, state: &mut u64) -> Vec<u16> {
        if self == Self::Zero {
            return vec![0; count];
        }
        (0..count)
            .map(|_| {
                // Fixed xorshift64* stream, uniform [-sqrt(3), sqrt(3)), RMS ~1.
                let bits = random_u64(state) >> 40;
                let value = (bits as f32 / 16777216.0 * 2.0 - 1.0) * 1.732_050_8;
                let bits = value.to_bits();
                ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16
            })
            .collect()
    }
}

fn random_u64(state: &mut u64) -> u64 {
    *state ^= *state >> 12;
    *state ^= *state << 25;
    *state ^= *state >> 27;
    state.wrapping_mul(2685821657736338717)
}

fn uniform_router_logits(rows: usize, state: &mut u64) -> Vec<u16> {
    let mut logits = vec![0xc100; rows * 512]; // -8 BF16 for unselected experts.
    for row in logits.as_chunks_mut::<512>().0 {
        let mut experts: Vec<usize> = (0..512).collect();
        for rank in 0..10 {
            let selected = rank + random_u64(state) as usize % (512 - rank);
            experts.swap(rank, selected);
            // Top-10 logits in [0, 1), yielding normalized weights about 0.04..0.23.
            let value = (random_u64(state) >> 40) as f32 / 16777216.0;
            let bits = value.to_bits();
            row[experts[rank]] = ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16;
        }
    }
    logits
}

#[derive(Clone, Debug)]
pub struct LayerRouting {
    pub layer: u32,
    pub pairs: usize,
    pub distinct_experts: usize,
    pub expected_distinct_experts: f64,
}

impl LayerRouting {
    pub fn uniform_expectation_fraction(&self) -> f64 {
        self.distinct_experts as f64 / self.expected_distinct_experts
    }

    pub fn status(&self) -> &'static str {
        if self.uniform_expectation_fraction() < 0.5 {
            "partial-collapse"
        } else {
            "uniform-range"
        }
    }
}

fn routing_count(layer: u32, ids: &[i32]) -> Result<LayerRouting, ExecutorError> {
    let mut seen = [false; 512];
    for &id in ids {
        if !(0..512).contains(&id) {
            return Err(ExecutorError::InvalidBatch(format!(
                "perf routing layer {layer}: invalid expert {id}"
            )));
        }
        seen[id as usize] = true;
    }
    Ok(LayerRouting {
        layer,
        pairs: ids.len(),
        distinct_experts: seen.iter().filter(|&&x| x).count(),
        // Top-10 picks distinct experts per token: P(expert unused by one token) = 502/512.
        expected_distinct_experts: 512.0
            * (1.0 - (502.0_f64 / 512.0).powf(ids.len() as f64 / 10.0)),
    })
}

#[derive(Clone, Debug)]
pub struct PerfReport {
    pub layers: Vec<u32>,
    pub tokens: usize,
    pub inputs: PerfInputs,
    pub routing_source: &'static str,
    /// One untimed eager probe after the benchmark, using the same input rows.
    pub routing: Vec<LayerRouting>,
    /// Discarded model-router trial, retained when seeded fallback is used.
    pub model_router_routing: Vec<LayerRouting>,
    /// True above `MAX_TOKENS`: steps ran the generation prefill path
    /// (`bench_step_prefill`), not the decode step.
    pub prefill: bool,
    pub warmup_steps: usize,
    pub timing: PhaseTiming,
    pub benchmark: BenchmarkReport,
}

/// Synthetic timing-only steps: fresh requests of `tokens` BF16 stream rows
/// from `inputs` (token id 1 for PLE), `warmup_steps` discarded steps, then
/// `benchmark_steps` timed steps. Routing downloads use a separate untimed probe.
/// At `tokens <= MAX_TOKENS` the steps are generation decode steps
/// (`bench_step_generation`); above that they are generation prefill chunks
/// (`bench_step_prefill`, up to `MAX_STEP_TOKENS` = 80), the exact step
/// `sm80-generate --prefill-chunk` runs. Both omit output downloads and
/// reference-only snapshots. Shape-true for every family; MoE routing of zero
/// inputs may pick fewer distinct experts than real activations, so read
/// grouped-MoE medians against a capture-step `--kernel-timing` run.
#[allow(clippy::too_many_arguments)]
pub fn run_perf_step(
    ctx: &Context,
    package_path: impl AsRef<Path>,
    kernels_dir: impl AsRef<Path>,
    tokens: usize,
    requests: usize,
    inputs: PerfInputs,
    warmup_steps: usize,
    benchmark_steps: usize,
    options: &ExecutorOptions,
) -> Result<PerfReport, ExecutorError> {
    let max_step = options.effective_max_step_tokens()?;
    let max_decode = options.effective_max_decode_tokens()?;
    if !(1..=max_step).contains(&tokens) || benchmark_steps == 0 {
        return Err(ExecutorError::InvalidBatch(format!(
            "perf-step needs 1..={max_step} tokens and at least one benchmark step"
        )));
    }
    if requests == 0
        || requests > MAX_REQUESTS
        || (requests > 1 && tokens > max_decode)
        || requests * tokens > max_step
    {
        return Err(ExecutorError::InvalidBatch(format!(
            "perf-step needs 1..={MAX_REQUESTS} requests; several requests need <= {max_decode} tokens each and <= {max_step} flattened rows"
        )));
    }
    let mut timing = PhaseTiming::default();
    let package_path = package_path.as_ref();
    let started = Instant::now();
    let mapped = crate::host_tensors::MappedFile::open(package_path).map_err(|source| {
        ExecutorError::Io {
            path: package_path.to_owned(),
            source,
        }
    })?;
    let package_bytes = mapped.bytes();
    timing.package_read_seconds = started.elapsed().as_secs_f64();
    let (options, host_seconds) = super::open_host_tensors(package_bytes, options)?;
    timing.host_table_seconds = host_seconds;
    let package = ExecutionPackage::parse(package_bytes)?;
    let (executor, load_timing) =
        Layer0Executor::load_with_options(ctx, package, kernels_dir, &options)?;
    timing.load = load_timing;
    run_perf_with_executor(
        executor,
        tokens,
        requests,
        inputs,
        warmup_steps,
        benchmark_steps,
        timing,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_perf_with_executor(
    mut executor: Layer0Executor<'_>,
    tokens: usize,
    requests: usize,
    inputs: PerfInputs,
    warmup_steps: usize,
    benchmark_steps: usize,
    mut timing: PhaseTiming,
) -> Result<PerfReport, ExecutorError> {
    let layers = executor.layers().to_vec();
    let prefill = tokens > executor.max_decode_tokens();
    // Sixteen 32-position tiles saturate the split count at every decode shape,
    // including one flattened row. Starting there keeps one QSA graph bucket
    // throughout warmup and timing instead of measuring new bucket captures.
    let initial_position = if prefill { -1 } else { 511 };
    if let Some(qsa) = &executor.qsa {
        let step_positions = (warmup_steps + benchmark_steps + 1) * tokens;
        let needed = initial_position + step_positions as i64;
        if needed >= qsa.max_context as i64 {
            return Err(ExecutorError::InvalidBatch(format!(
                "--perf-step needs positions through {needed} (initial position plus \
                 (warmup + bench + routing probe) x tokens); raise --max-context above {needed} or lower --bench"
            )));
        }
    }
    let mut random_state = PERF_INPUT_SEED;
    let mut batch = Vec::with_capacity(requests);
    for _ in 0..requests {
        let request = executor.acquire()?;
        executor.initialize_fresh_at(request, initial_position)?;
        batch.push(DecodeRequest {
            request,
            tokens_bf16: inputs.hidden(tokens * HC_WIDTH, &mut random_state),
            token_ids: vec![1; tokens],
            entry_pending: None,
            layer_inputs: Vec::new(),
            mtp_glue: None,
            device_inputs: false,
        });
    }
    let commits: Vec<_> = batch
        .iter()
        .map(|decode| (decode.request, tokens - 1))
        .collect();
    let step_once = |executor: &mut Layer0Executor<'_>| -> Result<StepTiming, ExecutorError> {
        // Commits do not wait for the device; a timed step must start on an idle stream.
        executor.stream.synchronize()?;
        let timing = if prefill {
            executor.bench_step_prefill(&batch)
        } else {
            executor.bench_step_generation(&batch)
        }?;
        executor.commit_many(&commits)?;
        Ok(timing)
    };
    for _ in 0..warmup_steps {
        step_once(&mut executor)?;
    }
    let mut steps = Vec::with_capacity(benchmark_steps);
    for _ in 0..benchmark_steps {
        steps.push(step_once(&mut executor)?);
    }
    if executor.cuda_graph {
        let eager_steps = steps.iter().filter(|step| !step.graph.replay).count();
        if eager_steps != 0 {
            return Err(ExecutorError::InvalidBatch(format!(
                "--perf-step --cuda-graph ran {eager_steps} of {benchmark_steps} timed steps \
                 eagerly; every timed step must replay (increase --perf-warmup for a new shape)"
            )));
        }
    }
    // Keep downloads and diagnostic copies out of every measured step and graph.
    let cuda_graph = executor.cuda_graph;
    let kernel_timing = executor.kernel_timing;
    executor.cuda_graph = false;
    executor.kernel_timing = false;
    let mut routing = Vec::new();
    if !executor.qwen_slim_scratch {
        executor.perf_routing_probe = true;
    }
    if prefill {
        executor.bench_step_prefill(&batch)?;
    } else {
        executor.bench_step_generation(&batch)?;
    }
    if !executor.qwen_slim_scratch {
        routing.reserve(layers.len());
        for (position, &layer) in layers.iter().enumerate() {
            let ids = super::read_range(
                &executor.stream,
                &executor.scratch.router_ids_history,
                position * executor.max_step_tokens() * 10,
                requests * tokens * 10,
            )?;
            let logits = super::read_range(
                &executor.stream,
                &executor.scratch.router_logits[position],
                0,
                requests * tokens * 512,
            )?;
            if logits.iter().any(|bits| bits & 0x7f80 == 0x7f80) {
                return Err(ExecutorError::InvalidBatch(format!(
                    "perf routing layer {layer}: non-finite logits"
                )));
            }
            routing.push(routing_count(layer, &ids)?);
        }
    }
    let streams = if executor.pipeline_payload || executor.head_active() {
        &executor.scratch.streams_a
    } else {
        &executor.scratch.streams_b
    };
    for (name, buffer, width) in [
        ("final streams", streams, HC_WIDTH),
        (
            "last layer MoE output",
            &executor.scratch.pending_block,
            super::HIDDEN_SIZE,
        ),
    ] {
        let rows = super::read_range(&executor.stream, buffer, 0, requests * tokens * width)?;
        if rows.iter().any(|bits| bits & 0x7f80 == 0x7f80) {
            return Err(ExecutorError::InvalidBatch(format!(
                "perf routing: non-finite {name}"
            )));
        }
    }
    executor.commit_many(&commits)?;
    for decode in &batch {
        executor.release(decode.request)?;
    }
    let fallback = inputs == PerfInputs::Random
        && executor.perf_router_logits.is_empty()
        && requests * tokens > 1
        && routing.iter().any(|row| row.status() == "partial-collapse");
    if fallback {
        // Discard the degenerate timings and restart fresh requests and graph buckets.
        // Keep the real router GEMM cost, but give top10 seeded synthetic logits.
        eprintln!(
            "perf random routing partial-collapse below 50% of uniform expectation; restarting with seeded uniform top10 routing"
        );
        executor.graphs.clear();
        executor.cuda_graph = cuda_graph;
        executor.kernel_timing = kernel_timing;
        executor.perf_routing_probe = false;
        let mut state = PERF_INPUT_SEED ^ 0x6d6f655f726f7574;
        for _ in &layers {
            let logits = uniform_router_logits(requests * tokens, &mut state);
            let buffer = executor.context.allocate(logits.len())?;
            let mut host = executor.stream.allocate_pinned(logits.len())?;
            host.as_mut_slice()?.copy_from_slice(&logits);
            executor.stream.copy_from_host(&host, &buffer)?;
            executor.footprint.step_scratch += logits.len() * 2;
            executor.perf_router_logits.push(buffer);
        }
        let mut report = run_perf_with_executor(
            executor,
            tokens,
            requests,
            inputs,
            warmup_steps,
            benchmark_steps,
            timing,
        )?;
        report.model_router_routing = routing;
        return Ok(report);
    }
    let routing_source = if executor.perf_router_logits.is_empty() {
        "model-router"
    } else {
        "seeded-uniform-fallback"
    };
    let benchmark = benchmark_report(steps);
    timing.step = benchmark
        .steps
        .first()
        .cloned()
        .unwrap_or_else(StepTiming::default);
    Ok(PerfReport {
        layers,
        tokens,
        inputs,
        routing_source,
        routing,
        model_router_routing: Vec::new(),
        prefill,
        warmup_steps,
        timing,
        benchmark,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kernel(
        name: &str,
        family: &'static str,
        layer: u32,
        kind: &'static str,
        ms: f64,
    ) -> KernelTiming {
        KernelTiming {
            name: name.to_owned(),
            gpu_seconds: ms / 1000.0,
            family,
            layer: Some(layer),
            layer_kind: kind,
        }
    }

    fn step(gpu_ms: f64, kernels: Vec<KernelTiming>) -> StepTiming {
        StepTiming {
            gpu_seconds: gpu_ms / 1000.0,
            kernels,
            ..StepTiming::default()
        }
    }

    #[test]
    fn classify_covers_every_family_and_variant_names() {
        assert_eq!(classify_kernel("nvfp4_gate_up/grouped_m16"), "moe");
        assert_eq!(classify_kernel("marlin_moe_align64_fast_e512_k10"), "moe");
        assert_eq!(
            classify_kernel("marlin_nvfp4_fast_m8_k64_n128_t128_s3"),
            "moe"
        );
        assert_eq!(classify_kernel("router_top10"), "router");
        assert_eq!(
            classify_kernel("router_top10_align8_fused_e512_k10"),
            "router"
        );
        assert_eq!(
            classify_kernel("router_top10_align8_m8_v2_e512_k10"),
            "router"
        );
        assert_eq!(
            classify_kernel("moe_reduce_shared_gate_strided_bf16_v2"),
            "moe"
        );
        assert_eq!(
            classify_kernel("fused_sigmoid_gating_delta_rule_update"),
            "gdn_conv_recurrent"
        );
        assert_eq!(
            classify_kernel("gdn_chunk64_wy_prep_cuda"),
            "gdn_conv_recurrent"
        );
        assert_eq!(
            classify_kernel("gdn_chunk64_state_scan_cuda"),
            "gdn_conv_recurrent"
        );
        assert_eq!(
            classify_kernel("gdn_conv_prepare_ba_cuda"),
            "gdn_conv_recurrent"
        );
        assert_eq!(
            classify_kernel("gdn_gated_rms_norm_cuda"),
            "gdn_conv_recurrent"
        );
        assert_eq!(
            classify_kernel("gdn_recurrent_warp_k8_fused_norm"),
            "gdn_conv_recurrent"
        );
        assert_eq!(classify_kernel("w8a16_gemm/n32_k512_w4"), "gdn_projection");
        assert_eq!(classify_kernel("qsa_attention_split"), "qsa_attention");
        assert_eq!(classify_kernel("qsa_index_scores_m1_cuda"), "qsa_attention");
        assert_eq!(classify_kernel("qsa_index_scores_m8_cuda"), "qsa_attention");
        assert_eq!(
            classify_kernel("qsa_index_scores_m16_cuda"),
            "qsa_attention"
        );
        assert_eq!(
            classify_kernel("qsa_index_scores_m32_cuda"),
            "qsa_attention"
        );
        for split_sel in [
            "qsa_select_split_hist_cuda",
            "qsa_select_split_thresh_cuda",
            "qsa_select_split_compact_cuda",
            "qsa_select_split_finalize_cuda",
        ] {
            assert_eq!(classify_kernel(split_sel), "qsa_attention");
        }
        assert_eq!(
            classify_kernel("qsa_prefill_attn_direct_cuda"),
            "qsa_attention"
        );
        assert_eq!(
            classify_kernel("qsa_prefill_attn_split_cuda"),
            "qsa_attention"
        );
        assert_eq!(
            classify_kernel("qsa_prefill_attn_merge_cuda"),
            "qsa_attention"
        );
        assert_eq!(classify_kernel("hc_gated_mix"), "hc");
        for name in [
            "hc_combine_norm_partial",
            "hc_combine_norm_finish",
            "hc_down_epilogue",
            "hc_gated_mix_chunks",
            "hc_combine_norm_cuda",
            "hc_down_bf16_fused_cuda",
            "hc_down_w8a16_fused_cuda",
            "hc_up_gated_mix_bf16_cuda",
            "hc_up_gated_mix_w8a16_cuda",
            "hc_up_repack_w8a16_cuda",
            "hc_up_gated_mix_w8a16_repacked_cuda",
            "hc_repack_down_w8a16_cuda",
            "hc_combine_norm_down_w8a16_repacked_m8_cuda",
            "hc_down_w8a16_repacked_fused_cuda",
            "hc_up_gated_mix_w8a16_repacked_m8_cuda",
        ] {
            assert_eq!(classify_kernel(name), "hc");
        }
        assert_eq!(classify_kernel("ple_short_conv"), "ple");
        assert_eq!(classify_kernel("lm_argmax"), "final_head");
        assert_eq!(classify_kernel("lm_argmax_split_cuda"), "final_head");
        assert_eq!(classify_kernel("lm_argmax_merge_cuda"), "final_head");
        assert_eq!(classify_kernel("lm_topk20_split_cuda"), "final_head");
        assert_eq!(classify_kernel("lm_topk20_merge_cuda"), "final_head");
        assert_eq!(
            classify_kernel("lm_topk20_penalized_split_cuda"),
            "final_head"
        );
        assert_eq!(
            classify_kernel("lm_topk20_penalized_merge_cuda"),
            "final_head"
        );
        assert_eq!(classify_kernel("mtp_chain_step_link_cuda"), "final_head");
        assert_eq!(classify_kernel("mtp_chain_step_link_v2_cuda"), "final_head");
        assert_eq!(classify_kernel("bf16_gemm_tc_m8_n8_cuda"), "router");
        assert_eq!(classify_kernel("bf16_gemm_tc_m8_n16_cuda"), "router");
        assert_eq!(classify_kernel("mtp_chain_step_link_v3_cuda"), "final_head");
        assert_eq!(classify_kernel("mtp_chain_step_link_v4_cuda"), "final_head");
        assert_eq!(classify_kernel("bf16_gemm"), "other");
        assert_eq!(classify_kernel("something_new"), "other");
    }

    #[test]
    fn section_families_match_the_report_names() {
        assert_eq!(TimingSection::GdnProjection.family(), "gdn_projection");
        assert_eq!(TimingSection::QsaAttention.family(), "qsa_attention");
        assert_eq!(TimingSection::FinalHead.family(), "final_head");
        assert_eq!(TimingSection::Other.family(), "other");
    }

    #[test]
    fn families_sum_per_step_then_take_the_median() {
        let steps = vec![
            step(
                10.0,
                vec![
                    kernel("nvfp4_gate_up", "moe", 0, "gdn", 3.0),
                    kernel("nvfp4_down", "moe", 0, "gdn", 2.0),
                    kernel("hc_combine", "hc", 0, "gdn", 1.0),
                ],
            ),
            step(
                12.0,
                vec![
                    kernel("nvfp4_gate_up", "moe", 0, "gdn", 4.0),
                    kernel("nvfp4_down", "moe", 0, "gdn", 3.0),
                    kernel("hc_combine", "hc", 0, "gdn", 1.0),
                ],
            ),
        ];
        let families = family_benchmarks(&steps);
        assert_eq!(families.len(), 2);
        assert_eq!(families[0].family, "moe");
        assert_eq!(families[0].launches, 2);
        assert!((families[0].gpu.median_seconds - 0.005).abs() < 1e-12);
        assert_eq!(families[1].family, "hc");
        let unaccounted = unaccounted_seconds(&steps).expect("timed steps");
        assert!((unaccounted - 0.004).abs() < 1e-12, "{unaccounted}");
    }

    #[test]
    fn layer_cells_keep_layer_kind_and_order() {
        let steps = vec![step(
            9.0,
            vec![
                kernel("qsa_attention", "qsa_attention", 3, "qsa", 4.0),
                kernel("cublas_bf16_gemm", "gdn_projection", 0, "gdn", 2.0),
                kernel("lm_argmax", "final_head", 47, "head", 1.0),
            ],
        )];
        let cells = layer_family_benchmarks(&steps);
        assert_eq!(cells.len(), 3);
        assert_eq!((cells[0].layer, cells[0].layer_kind.as_str()), (0, "gdn"));
        assert_eq!((cells[1].layer, cells[1].layer_kind.as_str()), (3, "qsa"));
        assert_eq!((cells[2].layer, cells[2].layer_kind.as_str()), (47, "head"));
    }

    #[test]
    fn staging_prefixes_cover_exactly_the_read_regions() {
        // Decode shapes of the perf report: 1x1 and 1x5. HC_WIDTH is 10240.
        let one = super::super::staging_lengths(1, 1);
        assert_eq!(one.inputs, 10240);
        assert_eq!(one.pending_block, 2560);
        assert_eq!(one.per_request_tokens, 5);
        assert_eq!(one.query_starts, 2);
        let five = super::super::staging_lengths(1, 5);
        assert_eq!(five.inputs, 5 * 10240);
        assert_eq!(five.has_pending, 5);
        // The full buffers stage 16 requests x 5 tokens; prefixes must be
        // far below that at decode shapes and equal to it only at 16x5.
        assert!(five.inputs < 16 * 5 * 10240);
        let full = super::super::staging_lengths(16, 80);
        assert_eq!(full.inputs, 16 * 5 * 10240);
        assert_eq!(full.per_request_tokens, 16 * 5);
    }

    #[test]
    fn unaccounted_is_none_without_kernel_timing() {
        assert_eq!(unaccounted_seconds(&[]), None);
        assert_eq!(unaccounted_seconds(&[step(5.0, Vec::new())]), None);
    }
}

#[cfg(test)]
mod input_tests {
    use super::*;

    #[test]
    fn seeded_hidden_states_are_finite_nontrivial_and_repeatable() {
        assert_eq!(PerfInputs::default(), PerfInputs::Zero);
        assert_eq!(PerfInputs::parse("zero").unwrap(), PerfInputs::Zero);
        assert_eq!(PerfInputs::parse("random").unwrap(), PerfInputs::Random);
        assert!(PerfInputs::parse("uniform").is_err());
        let mut zero_state = PERF_INPUT_SEED;
        assert_eq!(PerfInputs::Zero.hidden(100, &mut zero_state), vec![0; 100]);
        assert_eq!(zero_state, PERF_INPUT_SEED);
        let mut state = PERF_INPUT_SEED;
        let first = PerfInputs::Random.hidden(HC_WIDTH * 5, &mut state);
        let second = PerfInputs::Random.hidden(HC_WIDTH * 5, &mut state);
        let mut repeated = PERF_INPUT_SEED;
        assert_eq!(
            first,
            PerfInputs::Random.hidden(HC_WIDTH * 5, &mut repeated)
        );
        assert_ne!(first, second, "requests must not receive the same rows");
        let values: Vec<_> = first
            .iter()
            .map(|&x| f32::from_bits((x as u32) << 16))
            .collect();
        assert!(values.iter().all(|x| x.is_finite()));
        assert!(values.iter().any(|&x| x < -1.0));
        assert!(values.iter().any(|&x| x > 1.0));
        let mean = values.iter().sum::<f32>() / values.len() as f32;
        let square = values.iter().map(|x| x * x).sum::<f32>() / values.len() as f32;
        assert!(mean.abs() < 0.02, "mean={mean}");
        assert!((square - 1.0).abs() < 0.02, "mean square={square}");
    }

    #[test]
    fn fallback_logits_select_ten_distinct_experts_per_row() {
        let mut state = PERF_INPUT_SEED;
        let logits = uniform_router_logits(80, &mut state);
        let mut repeated = PERF_INPUT_SEED;
        assert_eq!(logits, uniform_router_logits(80, &mut repeated));
        assert!(
            logits
                .iter()
                .all(|&x| f32::from_bits((x as u32) << 16).is_finite())
        );
        let mut ids = Vec::new();
        for row in logits.as_chunks::<512>().0 {
            let selected: Vec<_> = row
                .iter()
                .enumerate()
                .filter(|(_, x)| **x != 0xc100)
                .collect();
            assert_eq!(selected.len(), 10);
            let exps: Vec<_> = selected
                .iter()
                .map(|(_, x)| f32::from_bits((**x as u32) << 16).exp())
                .collect();
            let sum: f32 = exps.iter().sum();
            assert!(exps.iter().all(|x| (0.04..0.24).contains(&(x / sum))));
            ids.extend(selected.into_iter().map(|(id, _)| id as i32));
        }
        assert!(routing_count(0, &ids).unwrap().distinct_experts > 380);
        assert_ne!(logits, uniform_router_logits(80, &mut state));
    }

    #[test]
    fn routing_expectation_labels_partial_collapse_at_large_m() {
        for (rows, expected) in [(5, 48.0847), (40, 279.3944), (80, 406.3254)] {
            let ids: Vec<_> = (0..rows * 10).map(|p| p % 512).collect();
            let row = routing_count(0, &ids).unwrap();
            assert!((row.expected_distinct_experts - expected).abs() < 0.0001);
            assert_eq!(row.status(), "uniform-range");
            let below = (row.expected_distinct_experts * 0.5).floor() as i32;
            let ids: Vec<_> = (0..rows * 10).map(|p| p % below).collect();
            assert_eq!(routing_count(0, &ids).unwrap().status(), "partial-collapse");
            let ids: Vec<_> = (0..rows * 10).map(|p| p % (below + 1)).collect();
            assert_eq!(routing_count(0, &ids).unwrap().status(), "uniform-range");
        }
        let ids: Vec<_> = (0..800).map(|p| p % 40).collect();
        assert_eq!(routing_count(0, &ids).unwrap().status(), "partial-collapse");
    }

    #[test]
    fn observed_routing_counts_repeated_experts_and_rejects_invalid_ids() {
        let ids = [0, 511, 4, 4, 0, 42];
        let row = routing_count(28, &ids).unwrap();
        assert_eq!((row.layer, row.pairs, row.distinct_experts), (28, 6, 4));
        assert!(routing_count(0, &[-1]).is_err());
        assert!(routing_count(0, &[512]).is_err());
    }
}
