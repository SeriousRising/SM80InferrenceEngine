//! Native serving backend for `thinkingmachines/Inkling-2-Mini` (`inkling2_loop`)
//! with optional `DSpark` (`inkling2_dspark`) block-8 speculative decoding.
//!
//! Wraps [`Inkling2Executor`] (Unit I7) and `Option<DSparkDrafter>` (Unit I8) behind:
//! - [`Inkling2BatchBackend`]: implements [`BatchBackend`] for continuous batching
//!   (`--max-batch > 1`) with prefix caching (`retain`/`fork`), sampling + penalties,
//!   `--thinking-budget` / `--tool-call-header-newline` forced rows, and `1..=7`
//!   DSpark speculative drafts (greedy or `--draft-sampling`, plus `--adaptive-mtp`).
//! - [`Inkling2Engine`]: implements [`Engine`] for single-stream serving (`--max-batch 1`).
//! - [`load_inkling2_engine`]: loads a single-GPU `inkling2_loop` target package and
//!   optional `inkling2_dspark` drafter onto one CUDA device with zero-copy shared
//!   target `unembed` (`883 MiB` VRAM saved per GPU) and immediate drop of the temporary
//!   host `unembed` copy after FP64 `MarkovHead` folding.

use std::error::Error;
use std::path::Path;
use std::sync::Arc;

use crate::cuda::{Context, CublasLtTuning, DeviceBuffer};
use crate::execution_package::{
    DType, ExecutionPackage, ExecutionShape, Layout, Manifest, ValidatedPackage,
};
use crate::executor::dspark::{
    DSPARK_HEAD_DIM, DSPARK_MAX_DRAFTS, DSPARK_NUM_KV_HEADS, DSPARK_NUM_TAPS,
    DSPARK_SLIDING_WINDOW, DSparkDraftRequest, DSparkDrafter, DSparkKernelDirs, DSparkModelDims,
    DSparkOptions, DSparkUnembed, FoldedMarkovHead, load_or_compute_folded_markov_head_verified,
    verify_dspark_greedy, verify_dspark_sampled,
};
use crate::executor::generate::MtpDraftStop;
#[cfg(test)]
use crate::executor::inkling2::read_unembed_host_bf16;
use crate::executor::inkling2::{
    self, DEFAULT_MAX_STEP_TOKENS, HIDDEN_SIZE, Inkling2Executor, Inkling2ExecutorOptions,
    Inkling2Request, Inkling2StepRequest, MAX_STEP_TOKENS_LIMIT, TOPK_CANDIDATES, VOCAB_SIZE,
    read_unembed_host_bf16_verified,
};
use crate::executor::mtp::{AdaptiveMtpConfig, ForcedRows, forced_accept, forced_rows_of};
use crate::executor::sample::{Proposal, Sampling, SlotSampler};
use crate::executor::{DraftVocab, ExecutorError};
use crate::host_tensors::{HostTensors, MappedFile, VerifiedDeviceRanges};

use super::engine::{
    BatchBackend, BatchPrefillInput, BatchPrefillOutcome, BatchedEngine, BatchedScheduler, Engine,
    EngineConfig, GenerateOutcome, MtpAcceptanceStats, MtpRoundOutcome, ThinkingBudget,
    load_draft_vocab,
};
use super::inkling2::Inkling2TokenIds;
use super::openai::ApiError;
use super::tool_calls::HeaderIds;

const DSPARK_STATS_LOG_INTERVAL: u64 = 256;

/// Reads only the package header (zero tensor hashing) and returns its [`ExecutionShape`].
pub fn peek_package_shape(path: &Path) -> Result<ExecutionShape, String> {
    let mapped = MappedFile::open(path).map_err(|error| format!("{}: {error}", path.display()))?;
    let parsed = ExecutionPackage::parse(mapped.bytes())
        .map_err(|error| format!("{}: {error}", path.display()))?;
    Ok(parsed.manifest().shape)
}

/// A fully loaded single-GPU `Inkling2Executor` plus optional `DSparkDrafter` on one device.
pub struct LoadedInkling2 {
    pub executor: Inkling2Executor<'static>,
    pub drafter: Option<DSparkDrafter<'static>>,
    pub draft_vocab: Option<Arc<DraftVocab>>,
    pub draft_count: usize,
    pub device: i32,
}

#[cfg(test)]
thread_local! {
    static EMBEDDED_PACKAGE_VALIDATIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Owns a read-only `MappedFile` alongside the [`ValidatedPackage`] verified once against
/// that mapping, so multi-replica startup never rehashes embedded payloads per replica.
struct MappedValidatedPackage {
    // Field order is load-bearing: `validated` borrows from `_mapped`'s mmap region,
    // so Rust drops `validated` before `_mapped` unmaps the memory.
    validated: ValidatedPackage<'static>,
    _mapped: Box<MappedFile>,
}

impl MappedValidatedPackage {
    fn open_and_validate<F>(path: &Path, precheck: F) -> Result<Self, Box<dyn Error>>
    where
        F: FnOnce(&Manifest) -> Result<(), Box<dyn Error>>,
    {
        let mapped = Box::new(MappedFile::open(path)?);
        let raw_bytes = mapped.bytes();
        // SAFETY: `mapped` owns a read-only private `mmap` whose virtual address and length
        // stay valid and immutable until `_mapped` drops. `validated` is declared before
        // `_mapped` (so it drops first), and `validated()` only hands out borrows tied to `&self`.
        let static_bytes: &'static [u8] =
            unsafe { std::slice::from_raw_parts(raw_bytes.as_ptr(), raw_bytes.len()) };
        let parsed = ExecutionPackage::parse(static_bytes)?;
        precheck(parsed.manifest())?;
        #[cfg(test)]
        EMBEDDED_PACKAGE_VALIDATIONS.with(|count| count.set(count.get() + 1));
        let validated = parsed.validate()?;
        Ok(Self {
            validated,
            _mapped: mapped,
        })
    }

    fn validated(&self) -> &ValidatedPackage<'_> {
        &self.validated
    }
}

fn validate_dspark_manifest_states(manifest: &Manifest) -> Result<(), Box<dyn Error>> {
    let expected = [
        2_u64,
        DSPARK_SLIDING_WINDOW as u64,
        DSPARK_NUM_KV_HEADS as u64,
        DSPARK_HEAD_DIM as u64,
    ];
    for name in ["dspark_swa_key", "dspark_swa_value"] {
        let state = manifest
            .states
            .iter()
            .find(|state| state.name == name)
            .ok_or_else(|| format!("DSpark package is missing required state {name}"))?;
        let dims: Vec<u64> = state.shape.iter().map(|d| d.get()).collect();
        if dims.len() == 4 && dims[1] != DSPARK_SLIDING_WINDOW as u64 {
            return Err(format!(
                "DSpark state {name} declares unsupported sliding window {}; DSparkDrafter requires {DSPARK_SLIDING_WINDOW}",
                dims[1]
            )
            .into());
        }
        if state.dtype != DType::Bf16
            || dims.as_slice() != expected
            || state.layout != Layout::RowMajor
        {
            return Err(format!(
                "DSpark state {name}: expected (Bf16, {expected:?}, RowMajor), got ({:?}, {dims:?}, {:?})",
                state.dtype, state.layout
            )
            .into());
        }
    }
    Ok(())
}

/// Host-side resources opened, SHA-256-verified, and FP64-folded ONCE before launching
/// one or more `Inkling2Executor` + `DSparkDrafter` GPU replicas (`--dp 1` or `--dp 2`).
pub struct SharedInkling2Startup {
    target_package: MappedValidatedPackage,
    target_host_tensors: Option<Arc<HostTensors>>,
    verified_ranges: Arc<VerifiedDeviceRanges>,
    draft_vocab: Option<Arc<DraftVocab>>,
    draft_count: usize,
    dspark_package: Option<MappedValidatedPackage>,
    dspark_host_tensors: Option<Arc<HostTensors>>,
    precomputed_fold: Option<Arc<FoldedMarkovHead>>,
    /// Kept non-empty only when `draft_vocab.is_some()` so each replica can gather its
    /// pruned `unembed_eff` rows; immediately empty (`0 B`) when `draft_vocab.is_none()`
    /// because replicas share `executor.unembed_device()` zero-copy on GPU.
    unembed_host_for_pruned: Vec<u16>,
}

impl SharedInkling2Startup {
    /// Releases OS page cache (`POSIX_FADV_DONTNEED`) across all device-only safetensors
    /// files once every replica has finished uploading weights to GPU.
    pub fn drop_device_only_page_cache(&self) {
        if let Some(host) = &self.target_host_tensors {
            host.drop_all_device_only_page_cache();
        }
        if let Some(host) = &self.dspark_host_tensors {
            host.drop_all_device_only_page_cache();
        }
    }
}

/// Opens and SHA-256-verifies package headers, embedded payloads, `HostTensors`, external
/// checkpoint device ranges (via parallel 16-thread + AVX2 8-way `sha256_mb`), optional pruned
/// `DraftVocab`, and (when `draft_count > 0`) computes or loads the parallel/disk-cached FP64
/// `MarkovHead` fold ONCE so `sm80-serve --dp 2` never duplicates CPU folding or SHA-256 hashing.
pub fn prepare_inkling2_shared_startup(
    config: &EngineConfig,
    defer_page_cache_drop: bool,
) -> Result<SharedInkling2Startup, Box<dyn Error>> {
    let target_path = config
        .inkling2_target_package()
        .ok_or("Inkling-2 target package (--package or --rank0-package) is required")?;
    let _ = config
        .inkling2_kernel_dirs()
        .map_err(Box::<dyn Error>::from)?;
    let draft_count = config.effective_dspark_drafts();
    let dspark_path = config.inkling2_dspark_package();
    if draft_count > 0 && dspark_path.is_none() {
        return Err("--dspark-drafts / --mtp requires --dspark-package (or --mtp-package)".into());
    }
    if draft_count > DSPARK_MAX_DRAFTS {
        return Err(format!(
            "configured DSpark draft_count={draft_count} exceeds maximum {DSPARK_MAX_DRAFTS}"
        )
        .into());
    }
    if let Some(dir) = config.options.host_dir.as_deref() {
        inkling2::validate_checkpoint_config_dir(dir, draft_count > 0)?;
    }

    let draft_vocab = match &config.draft_vocab_file {
        Some(path) => {
            let vocab = load_draft_vocab(path, config.draft_vocab_size)?;
            eprintln!(
                "dspark draft vocabulary: {} ids from {}, {} rows",
                vocab.file_len(),
                path.display(),
                vocab.len(),
            );
            Some(Arc::new(vocab))
        }
        None => None,
    };

    let max_context = config.max_context();
    let target_package = MappedValidatedPackage::open_and_validate(target_path, |manifest| {
        match manifest.shape {
            ExecutionShape::Inkling2Loop(shape)
                if shape.first_layer == 0
                    && shape.last_layer == (inkling2::NUM_LAYERS - 1) as u32
                    && shape.num_visits == inkling2::NUM_VISITS as u32 =>
            {
                inkling2::validate_target_manifest_states(manifest, max_context)?;
                let target_max_spec =
                    usize::from(shape.max_speculative_tokens).min(inkling2::MAX_SPEC_TOKENS);
                if draft_count > target_max_spec {
                    return Err(format!(
                        "configured DSpark draft_count={draft_count} requires {} verify rows per request, exceeding target package max_spec={target_max_spec} (max_verify_len={}); re-export the target package with --max-spec >= {draft_count} or lower --dspark-drafts",
                        draft_count + 1,
                        target_max_spec + 1,
                    )
                    .into());
                }
                Ok(())
            }
            other => Err(format!(
                "Inkling-2 target package requires shape inkling2_loop 0..23 visits 48, got {other:?}"
            )
            .into()),
        }
    })?;
    let validated_target = target_package.validated();
    let target_host_tensors = open_package_host_tensors(
        validated_target.manifest(),
        config.options.host_dir.as_deref(),
    )?;

    let mut verified = VerifiedDeviceRanges::new();
    if let Some(host) = target_host_tensors.as_deref() {
        host.preverify_device_ranges_into(&mut verified)?;
    }

    let (dspark_package, dspark_host_tensors, precomputed_fold, unembed_host_for_pruned) =
        if draft_count > 0 {
            let dspark_pkg_path = dspark_path.expect("checked above");
            let dspark_pkg = MappedValidatedPackage::open_and_validate(
                dspark_pkg_path,
                |manifest| match manifest.shape {
                    ExecutionShape::Inkling2DSpark(shape) => {
                        let dspark_max_drafts = usize::from(shape.block_size.saturating_sub(1));
                        if draft_count > dspark_max_drafts {
                            return Err(format!(
                                "configured DSpark draft_count={draft_count} exceeds DSpark package block_size={} limit ({dspark_max_drafts})",
                                shape.block_size
                            )
                            .into());
                        }
                        validate_dspark_manifest_states(manifest)?;
                        Ok(())
                    }
                    other => Err(format!(
                        "DSpark package requires shape inkling2_dspark, got {other:?}"
                    )
                    .into()),
                },
            )?;
            let validated_dspark = dspark_pkg.validated();
            let dspark_host = open_package_host_tensors(
                validated_dspark.manifest(),
                config.options.host_dir.as_deref(),
            )?;
            if let Some(host) = dspark_host.as_deref() {
                host.preverify_device_ranges_into(&mut verified)?;
            }
            // Always keep `unembed.weight` and `hidden_out.*` in OS page cache during
            // `prepare_inkling2_shared_startup` so subsequent replica GPU uploads read warm
            // RAM pages; `drop_device_only_page_cache()` releases them once loading finishes.
            let unembed_host = read_unembed_host_bf16_verified(
                validated_target,
                target_host_tensors.as_deref(),
                Some(&verified),
                true,
            )?;
            let fold = load_or_compute_folded_markov_head_verified(
                validated_dspark,
                dspark_host.as_deref(),
                &unembed_host,
                &DSparkModelDims::INKLING2_MINI,
                draft_vocab.as_deref(),
                config.dspark_fold_cache.as_deref(),
                Some(&verified),
                defer_page_cache_drop,
            )?;
            let keep_unembed = if draft_vocab.is_some() {
                unembed_host
            } else {
                drop(unembed_host);
                Vec::new()
            };
            (Some(dspark_pkg), dspark_host, Some(fold), keep_unembed)
        } else {
            (None, None, None, Vec::new())
        };

    Ok(SharedInkling2Startup {
        target_package,
        target_host_tensors,
        verified_ranges: Arc::new(verified),
        draft_vocab,
        draft_count,
        dspark_package,
        dspark_host_tensors,
        precomputed_fold,
        unembed_host_for_pruned,
    })
}

fn inkling2_executor_options(
    config: &EngineConfig,
    max_slots: usize,
    draft_count: usize,
) -> Inkling2ExecutorOptions {
    let max_context = config.max_context();
    let verify_step_need = if draft_count > 0 {
        max_slots.saturating_mul(draft_count + 1)
    } else {
        max_slots
    };
    let max_step_tokens = config
        .prefill_chunk
        .max(DEFAULT_MAX_STEP_TOKENS)
        .max(verify_step_need)
        .min(MAX_STEP_TOKENS_LIMIT);

    Inkling2ExecutorOptions {
        max_slots,
        max_context,
        max_step_tokens,
        cuda_graph: config.options.cuda_graph,
        full_graph_buckets: config.inkling_full_graphs,
        serve_graph_buckets: config.inkling_serve_graphs,
        nvfp4_exact_smem: config.inkling_marlin_l1,
        fused_projections: config.inkling_fused_proj,
        loop_cd_logits: config.inkling_loop_cd_logits,
        loop_cd_omega: config.inkling_loop_cd_omega,
        loop_cd_adaptive: config.inkling_loop_cd_adaptive,
        loop_cd_non_thinking_only: config.inkling_loop_cd_non_thinking_only,
        loop_cd_preserve_control_tokens: config.inkling_loop_cd_preserve_control_tokens,
        greedy_argmax_fast: config.inkling_greedy_argmax,
        fast_message_gate: config.inkling_fast_mgate,
        prefill_last_row_logits: config.inkling_prefill_last_logits,
        startup_max_verify_rows: Some(draft_count + 1),
        startup_min_verify_rows: config
            .adaptive_mtp_config()
            .filter(|_| draft_count > 0)
            .map(|adaptive| adaptive.min_drafts + 1),
        fast_ops: config.inkling_fast_ops,
        fast_ops_v2: config.inkling_fast_ops_v2,
        fast_moe_align: config.inkling_fast_moe_align,
        moe_m64: config.inkling_moe_m64,
        attnres_vec4: config.inkling_attnres_vec4,
        skinny_bf16_gemm: config.inkling_skinny_bf16_gemm,
        skinny_bf16_m4: config.inkling_skinny_bf16_m4,
        skinny_bf16_tc_reg: config.inkling_skinny_bf16_tc_reg,
        skinny_bf16_tc_reg_m4: config.inkling_skinny_bf16_tc_reg_m4,
        attnres_smallm: config.inkling_attnres_smallm,
        moe_sconv_par8: config.inkling_moe_sconv_par8,
        packed_qkv_prep: config.inkling_packed_qkv_prep,
        fast_sconv_v3: config.inkling_fast_sconv_v3,
        attnres_v3: config.inkling_attnres_v3,
        batched_message_gate: config.inkling_batched_mgate,
        prefill_bm20_attn: config.inkling_prefill_bm20,
        bm20_multiwave_attn: config.inkling_bm20_multiwave,
        bm20_weighted_attn: config.inkling_bm20_weighted,
        global_bm20_fast: config.inkling_global_bm20_fast,
        swa_bm20_tc: config.inkling_swa_bm20_tc,
        swa_bm20_split_fast: config.inkling_swa_bm20_split_fast,
        fast_attn_merge: config.inkling_fast_attn_merge,
        mgate_vec4: config.inkling_mgate_vec4,
        autotune_cublaslt: config.inkling_autotune_cublaslt,
        prefill_bm80_attn: config.inkling_prefill_bm80,
        verify_bm5_attn: config.inkling_verify_bm5,
        marlin_e128_select: config.inkling_moe_e128,
        marlin_m16_moe: config.inkling_moe_m16,
        marlin_m32_moe: config.inkling_moe_m32,
        marlin_m32_n256_moe: config.inkling_moe_m32_n256,
        mxfp8_s3_moe: config.inkling_mxfp8_s3,
        moe_fused_swiglu: config.inkling_moe_fused_swiglu,
        moe_fused_router: config.inkling_moe_fused_router,
        fast_router_m64: config.inkling_fast_router_m64,
        fast_router_gemm: config.inkling_fast_router_gemm,
        fused_moe_sconv: config.inkling_fused_moe_sconv,
        fused_moe_sconv_v2: config.inkling_fused_moe_sconv_v2,
        swa_splitk_attn: config.inkling_swa_splitk,
        swa_splitk_fast: config.inkling_swa_splitk_fast,
        prefill_bm5_attn: config.inkling_prefill_bm5,
        cublaslt_autotune_startup: config.options.cublaslt_autotune_startup,
        capture_dspark_taps: draft_count > 0,
        cublaslt_library: config.cublaslt_library().map(Path::to_path_buf),
        host_dir: config.options.host_dir.clone(),
        ..Inkling2ExecutorOptions::default()
    }
}

/// Loads one GPU replica using pre-validated [`SharedInkling2Startup`] resources.
pub fn load_inkling2_engine_shared(
    config: &EngineConfig,
    shared: &SharedInkling2Startup,
    device: i32,
    max_slots: usize,
    save_cublaslt_tuning: bool,
    defer_page_cache_drop: bool,
) -> Result<LoadedInkling2, Box<dyn Error>> {
    let context: &'static Context = Box::leak(Box::new(Context::new(device)?));
    let (executor, drafter) = load_inkling2_replica_on_context(
        context,
        config,
        shared,
        device,
        max_slots,
        save_cublaslt_tuning,
        defer_page_cache_drop,
        false,
    )?;
    Ok(LoadedInkling2 {
        executor,
        drafter,
        draft_vocab: shared.draft_vocab.clone(),
        draft_count: shared.draft_count,
        device,
    })
}

#[allow(clippy::too_many_arguments)]
fn load_inkling2_replica_on_context<'ctx>(
    context: &'ctx Context,
    config: &EngineConfig,
    shared: &SharedInkling2Startup,
    device: i32,
    max_slots: usize,
    save_cublaslt_tuning: bool,
    defer_page_cache_drop: bool,
    use_mock_blas: bool,
) -> Result<(Inkling2Executor<'ctx>, Option<DSparkDrafter<'ctx>>), Box<dyn Error>> {
    #[cfg(not(test))]
    let _ = use_mock_blas;
    let kernel_dirs = config
        .inkling2_kernel_dirs()
        .map_err(Box::<dyn Error>::from)?;
    let draft_count = shared.draft_count;
    let draft_vocab = shared.draft_vocab.clone();

    let info = context.device_info();
    if (info.compute_capability_major, info.compute_capability_minor) != (8, 0) {
        return Err(format!("device {} is not SM80", info.ordinal).into());
    }

    let cublaslt_tuning = match &config.options.cublaslt_tuning {
        Some(path) => {
            let text = std::fs::read_to_string(path).map_err(|error| {
                format!(
                    "failed to read --cublaslt-tuning {}: {error}",
                    path.display()
                )
            })?;
            Some(CublasLtTuning::parse(&text)?)
        }
        None => None,
    };

    let validated_target = shared.target_package.validated();
    let exec_options = Inkling2ExecutorOptions {
        cublaslt_tuning,
        host_tensors: shared.target_host_tensors.clone(),
        verified_ranges: Some(Arc::clone(&shared.verified_ranges)),
        defer_page_cache_drop,
        #[cfg(test)]
        use_mock_blas,
        ..inkling2_executor_options(config, max_slots, draft_count)
    };
    let max_context = exec_options.max_context;
    let max_step_tokens = exec_options.max_step_tokens;

    let executor = Inkling2Executor::load(context, validated_target, &kernel_dirs, exec_options)?;
    if config.inkling_fused_proj && !executor.fused_projections_active() {
        return Err(format!(
            "--inkling-fused-proj was requested, but {} lacks the 4 IK3 fused/epilogue kernels; rebuild inkling_ops_cuda",
            kernel_dirs.inkling_ops_cuda.display()
        )
        .into());
    }
    if config.inkling_prefill_bm5 && !executor.prefill_bm5_active() {
        return Err(format!(
            "--inkling-prefill-bm5 was requested, but {} lacks the 2 IK2 BM_Q=5 prefill kernels; rebuild inkling_attn_cuda",
            kernel_dirs.inkling_attn_cuda.display()
        )
        .into());
    }
    eprintln!(
        "loaded Inkling2Executor on device {device}: slots={max_slots} max_context={max_context} max_step_tokens={max_step_tokens} marlin_fast={} marlin_l1={} full_graphs={} fused_proj={} prefill_bm5={} prefill_last_logits={} ({})",
        executor.marlin_moe_fast_active(),
        config.inkling_marlin_l1,
        config.inkling_full_graphs,
        executor.fused_projections_active(),
        executor.prefill_bm5_active(),
        config.inkling_prefill_last_logits,
        executor.vram_footprint()
    );

    if save_cublaslt_tuning && let Some(save_path) = config.options.save_cublaslt_tuning.as_deref()
    {
        let table = executor.export_cublaslt_tuning();
        table.write_atomic(save_path)?;
        eprintln!(
            "cublaslt tuning saved to {} ({} entries)",
            save_path.display(),
            table.entries.len()
        );
    }

    let drafter = if draft_count > 0 {
        let validated_dspark = shared
            .dspark_package
            .as_ref()
            .expect("dspark_package prepared when draft_count > 0")
            .validated();
        let dspark_dirs = DSparkKernelDirs {
            attn_dir: kernel_dirs.inkling_attn_cuda.clone(),
            ops_dir: kernel_dirs.inkling_ops_cuda.clone(),
        };
        let dspark_opts = DSparkOptions {
            max_slots,
            max_context,
            max_batch: max_slots,
            max_drafts: draft_count,
            fast_draft: config.dspark_fast_draft,
            fused_head: config.dspark_fused_head,
            greedy_argmax_fast: config.inkling_greedy_argmax,
            draft_vocab: draft_vocab.clone(),
            host_tensors: shared.dspark_host_tensors.clone(),
            verified_ranges: Some(Arc::clone(&shared.verified_ranges)),
            autotune_cublaslt: config.inkling_autotune_cublaslt,
            cublas_library: config.cublaslt_library().map(Path::to_path_buf),
            precomputed_fold: shared.precomputed_fold.clone(),
            fold_cache_dir: config.dspark_fold_cache.clone(),
            cuda_graph: config.dspark_cuda_graph && !config.options.kernel_timing,
            defer_page_cache_drop,
            #[cfg(test)]
            mock_cublas: use_mock_blas,
            ..DSparkOptions::default()
        };
        let shared_device = if draft_vocab.is_none() {
            Some(executor.unembed_device().share())
        } else {
            None
        };
        let drafter = DSparkDrafter::load(
            context,
            validated_dspark,
            &dspark_dirs,
            DSparkUnembed {
                host_bf16: &shared.unembed_host_for_pruned,
                shared_device,
            },
            dspark_opts,
        )?;
        eprintln!(
            "loaded DSparkDrafter on device {device}: drafts={draft_count} cuda_graph={} ({})",
            config.dspark_cuda_graph && !config.options.kernel_timing,
            drafter.vram_footprint()
        );
        Some(drafter)
    } else {
        None
    };

    Ok((executor, drafter))
}

/// Loads a single-GPU `inkling2_loop` target executor and optional `inkling2_dspark` drafter
/// onto `device`. Reuses `executor.unembed_device().share()` zero-copy for full-vocab DSpark
/// (saving 883 MiB VRAM per GPU) and drops the host `unembed` buffer immediately after load.
pub fn load_inkling2_engine(
    config: &EngineConfig,
    device: i32,
    max_slots: usize,
    save_cublaslt_tuning: bool,
) -> Result<LoadedInkling2, Box<dyn Error>> {
    let shared = prepare_inkling2_shared_startup(config, false)?;
    let loaded = load_inkling2_engine_shared(
        config,
        &shared,
        device,
        max_slots,
        save_cublaslt_tuning,
        false,
    )?;
    shared.drop_device_only_page_cache();
    Ok(loaded)
}

fn open_package_host_tensors(
    manifest: &crate::execution_package::Manifest,
    host_dir: Option<&Path>,
) -> Result<Option<Arc<HostTensors>>, Box<dyn Error>> {
    if manifest.host_tensors.is_empty() && manifest.device_tensors.is_empty() {
        return Ok(None);
    }
    let dir = host_dir
        .ok_or("package references external checkpoint weights; --checkpoint-dir is required")?;
    let host =
        HostTensors::open_with_device(&manifest.host_tensors, &manifest.device_tensors, dir)?;
    Ok(Some(Arc::new(host)))
}

/// Builds a [`BatchedScheduler`] backed by [`Inkling2BatchBackend`] for `sm80-serve --max-batch > 1`.
#[allow(clippy::too_many_arguments)]
pub fn native_inkling2_batched_engine(
    loaded: LoadedInkling2,
    config: &EngineConfig,
    max_batch: usize,
    batched_prefill: bool,
    prefix_cache: usize,
    eos_ids: Vec<i64>,
    header: Option<HeaderIds>,
    mut budget: Option<ThinkingBudget>,
    inkling2_ids: Option<Inkling2TokenIds>,
) -> Result<Box<dyn BatchedEngine>, String> {
    if let (Some(b), Some(ids)) = (budget.as_mut(), inkling2_ids.as_ref()) {
        b.add_exits(ids.exit_ids());
    }
    let mut backend =
        Inkling2BatchBackend::new(loaded.executor, loaded.drafter, loaded.draft_count)
            .map_err(|error| error.to_string())?
            .with_draft_sampling(config.draft_sampling)
            .with_inkling2_token_ids(inkling2_ids);
    if loaded.draft_count > 0
        && let Some(adaptive) = config.adaptive_mtp_config()
    {
        backend = backend.with_adaptive_mtp(Some(adaptive))?;
    }
    Ok(Box::new(
        BatchedScheduler::new(
            backend,
            max_batch,
            config.prefill_chunk,
            config.max_context(),
            eos_ids,
        )
        .with_batched_prefill(batched_prefill)
        .with_prefix_cache(prefix_cache)
        .with_group_prefix_cache(config.group_prefix_cache)
        .with_lookup_shadow(config.lookup_shadow)
        .with_tool_call_header_newline(header)
        .with_thinking_budget(budget),
    ))
}

fn checked_token_i32(token: i64) -> Result<i32, ApiError> {
    let id = i32::try_from(token)
        .ok()
        .filter(|&id| id >= 0 && (id as usize) < VOCAB_SIZE)
        .ok_or_else(|| {
            ApiError::bad_request(format!(
                "token id {token} is outside Inkling-2 vocabulary 0..{VOCAB_SIZE}"
            ))
        })?;
    Ok(id)
}

fn internal_err(error: ExecutorError) -> ApiError {
    ApiError::internal(error.to_string())
}

/// Native single-GPU serving backend wrapping [`Inkling2Executor`] + optional [`DSparkDrafter`].
pub struct Inkling2BatchBackend<'ctx> {
    executor: Inkling2Executor<'ctx>,
    drafter: Option<DSparkDrafter<'ctx>>,
    /// Scratch buffer `[max_step_tokens, 4, HIDDEN_SIZE]` BF16 used to pack only the committed
    /// verify rows (`0..=accepted`) before `DSparkDrafter::absorb_committed`, ensuring zero
    /// KV pollution on rejected drafts.
    committed_taps_scratch: Option<DeviceBuffer<'ctx, u16>>,
    draft_count: usize,
    adaptive_mtp: Option<AdaptiveMtpConfig>,
    draft_sampling: bool,
    slot_samplers: Vec<Option<SlotSampler>>,
    slot_proposals: Vec<Vec<Proposal>>,
    slot_retired: Vec<bool>,
    inkling2_ids: Option<Inkling2TokenIds>,
    slot_in_thinking: Vec<bool>,
    anchor_embeds_scratch: Vec<Vec<u16>>,
    stats: MtpAcceptanceStats,
    logged_stats: MtpAcceptanceStats,
}

impl<'ctx> Inkling2BatchBackend<'ctx> {
    pub fn new(
        executor: Inkling2Executor<'ctx>,
        drafter: Option<DSparkDrafter<'ctx>>,
        draft_count: usize,
    ) -> Result<Self, ExecutorError> {
        let max_slots = executor.options().max_slots;
        let max_step_tokens = executor.options().max_step_tokens;
        let committed_taps_scratch = match &drafter {
            Some(d) => {
                if draft_count == 0
                    || draft_count > DSPARK_MAX_DRAFTS
                    || draft_count > d.options().max_drafts
                {
                    return Err(ExecutorError::InvalidBatch(format!(
                        "DSpark draft_count must be in 1..={}, got {draft_count}",
                        DSPARK_MAX_DRAFTS.min(d.options().max_drafts)
                    )));
                }
                let target_max_spec = executor.max_speculative_tokens();
                if draft_count > target_max_spec {
                    return Err(ExecutorError::InvalidBatch(format!(
                        "DSpark draft_count={draft_count} requires {} verify rows per request, exceeding target package max_spec={target_max_spec} (max_verify_len={})",
                        draft_count + 1,
                        executor.max_verify_len(),
                    )));
                }
                if !executor.options().capture_dspark_taps {
                    return Err(ExecutorError::InvalidBatch(
                        "DSparkDrafter requires Inkling2ExecutorOptions::capture_dspark_taps=true"
                            .to_owned(),
                    ));
                }
                if d.options().max_slots < max_slots {
                    return Err(ExecutorError::InvalidBatch(format!(
                        "DSparkDrafter max_slots={} is smaller than Inkling2Executor max_slots={max_slots}",
                        d.options().max_slots
                    )));
                }
                Some(
                    executor
                        .context()
                        .allocate::<u16>(max_step_tokens * DSPARK_NUM_TAPS * HIDDEN_SIZE)?,
                )
            }
            None => {
                if draft_count != 0 {
                    return Err(ExecutorError::InvalidBatch(format!(
                        "draft_count={draft_count} requires a loaded DSparkDrafter"
                    )));
                }
                None
            }
        };

        Ok(Self {
            executor,
            drafter,
            committed_taps_scratch,
            draft_count,
            adaptive_mtp: None,
            draft_sampling: false,
            slot_samplers: vec![None; max_slots],
            slot_proposals: vec![Vec::new(); max_slots],
            slot_retired: vec![false; max_slots],
            inkling2_ids: None,
            slot_in_thinking: vec![false; max_slots],
            anchor_embeds_scratch: Vec::new(),
            stats: MtpAcceptanceStats::default(),
            logged_stats: MtpAcceptanceStats::default(),
        })
    }

    pub fn with_adaptive_mtp(mut self, config: Option<AdaptiveMtpConfig>) -> Result<Self, String> {
        if let Some(cfg) = config {
            if self.draft_count == 0 {
                return Err("--adaptive-mtp requires DSpark drafting enabled".to_owned());
            }
            cfg.validate(self.draft_count)
                .map_err(|error| error.to_string())?;
        }
        self.adaptive_mtp = config;
        Ok(self)
    }

    pub fn with_draft_sampling(mut self, enabled: bool) -> Self {
        self.draft_sampling = enabled;
        self
    }

    pub fn with_inkling2_token_ids(mut self, ids: Option<Inkling2TokenIds>) -> Self {
        self.inkling2_ids = ids;
        self
    }

    fn loop_cd_row_mask(&self, requests: &[Inkling2StepRequest]) -> Option<Vec<bool>> {
        let options = self.executor.options();
        if !options.loop_cd_logits || !options.loop_cd_non_thinking_only {
            return None;
        }
        let ids = self.inkling2_ids.as_ref()?;
        let mut mask = Vec::with_capacity(requests.iter().map(|req| req.token_ids.len()).sum());
        for req in requests {
            ids.extend_loop_cd_row_mask(
                self.slot_in_thinking[req.request.slot_index()],
                &req.token_ids,
                &mut mask,
            );
        }
        Some(mask)
    }

    fn commit_thinking(&mut self, request: &Inkling2StepRequest, keep: usize) {
        if let Some(ids) = &self.inkling2_ids {
            let state = &mut self.slot_in_thinking[request.request.slot_index()];
            *state = ids.advance_thinking(*state, &request.token_ids[..keep]);
        }
    }

    pub fn stats(&self) -> MtpAcceptanceStats {
        self.stats
    }

    pub fn executor(&self) -> &Inkling2Executor<'ctx> {
        &self.executor
    }

    pub fn drafter(&self) -> Option<&DSparkDrafter<'ctx>> {
        self.drafter.as_ref()
    }

    fn check_dspark_ready(&self) -> Result<(), ApiError> {
        if let Some(drafter) = &self.drafter {
            drafter.check_not_poisoned().map_err(internal_err)?;
        }
        self.executor.check_not_poisoned().map_err(internal_err)?;
        Ok(())
    }

    fn check_slot_not_retired(&self, request: Inkling2Request) -> Result<(), ApiError> {
        let slot = request.slot_index();
        if self.slot_retired.get(slot) == Some(&true) {
            return Err(ApiError::internal(format!(
                "Inkling-2 slot {slot} is retired after a failed DSpark tap handoff; release it before reuse"
            )));
        }
        Ok(())
    }

    fn absorb_target_taps(
        &mut self,
        slots: &[usize],
        seq_starts: &[i32],
        copy_ranges: Option<&[(usize, usize)]>,
    ) -> Result<(), ApiError> {
        let drafter = self.drafter.as_mut().expect("checked drafter");
        let result = (|| {
            let taps = if let Some(ranges) = copy_ranges {
                let scratch = self
                    .committed_taps_scratch
                    .as_ref()
                    .expect("drafter requires committed tap scratch");
                let (copied, ready) = self
                    .executor
                    .copy_dspark_taps_rows_async(ranges, scratch)
                    .map_err(internal_err)?;
                debug_assert_eq!(
                    copied,
                    *seq_starts.last().expect("absorb row count") as usize
                );
                if let Some(event) = &ready {
                    drafter
                        .wait_for_external_event(event)
                        .map_err(internal_err)?;
                }
                scratch
            } else {
                self.executor.dspark_taps_device().ok_or_else(|| {
                    ApiError::internal("Inkling2Executor did not capture DSpark taps")
                })?
            };
            drafter
                .absorb_committed(slots, seq_starts, taps)
                .map_err(internal_err)?;
            self.executor
                .order_after_dspark_absorb(drafter)
                .map_err(internal_err)
        })();
        if result.is_err() {
            // The target already committed these rows, so the slot may be out of sync with DSpark.
            for &slot in slots {
                self.slot_retired[slot] = true;
            }
            // A failed handoff can leave either stream using the shared tap buffers.
            if let Err(err) = self.executor.synchronize_stream() {
                self.executor.poison(err.to_string());
                drafter.poison();
            }
            drafter.drain_after_error();
        }
        result
    }

    /// Runs `DSparkDrafter::draft_block` for `(slot, anchor_token, first_draft_position)` entries
    /// and stores any `--draft-sampling` proposals per slot.
    fn draft_for_anchors(
        &mut self,
        anchors: &[(Inkling2Request, i32, u64)],
    ) -> Result<Vec<Vec<i32>>, ApiError> {
        if anchors.is_empty() {
            return Ok(Vec::new());
        }
        let Some(drafter) = self.drafter.as_mut() else {
            return Ok(vec![Vec::new(); anchors.len()]);
        };
        if self.anchor_embeds_scratch.len() < anchors.len() {
            self.anchor_embeds_scratch
                .resize_with(anchors.len(), || vec![0_u16; HIDDEN_SIZE]);
        }
        for (i, &(_, anchor_tok, _)) in anchors.iter().enumerate() {
            self.executor
                .embed_normed_host_row(anchor_tok, &mut self.anchor_embeds_scratch[i])
                .map_err(internal_err)?;
        }
        let draft_sampling = self.draft_sampling;
        let draft_reqs: Vec<DSparkDraftRequest<'_>> = anchors
            .iter()
            .enumerate()
            .map(|(i, &(req, anchor_tok, first_draft_pos))| {
                let slot = req.slot_index();
                let sampling = draft_sampling
                    .then(|| self.slot_samplers[slot].as_ref().map(|s| *s.sampling()))
                    .flatten();
                DSparkDraftRequest {
                    slot,
                    anchor_token: anchor_tok,
                    anchor_embed_bf16: &self.anchor_embeds_scratch[i],
                    sampling,
                    first_draft_position: first_draft_pos,
                }
            })
            .collect();
        let results = drafter
            .draft_block(&draft_reqs, self.draft_count, None, self.adaptive_mtp)
            .map_err(internal_err)?;
        let mut out = Vec::with_capacity(results.len());
        for (&(req, _, _), res) in anchors.iter().zip(results) {
            let slot = req.slot_index();
            self.slot_proposals[slot] = res.proposals;
            out.push(res.tokens);
        }
        Ok(out)
    }

    fn run_prefill_subbatch(
        &mut self,
        inputs: &[BatchPrefillInput<'_, Inkling2Request>],
    ) -> Result<Vec<BatchPrefillOutcome>, ApiError> {
        if inputs.is_empty() {
            return Ok(Vec::new());
        }
        let mut step_reqs = Vec::with_capacity(inputs.len());
        let mut start_positions = Vec::with_capacity(inputs.len());
        let mut seq_starts = Vec::with_capacity(inputs.len() + 1);
        seq_starts.push(0_i32);
        let mut absorb_slots = Vec::with_capacity(inputs.len());

        for input in inputs {
            self.check_slot_not_retired(input.slot)?;
            let start_pos = (self
                .executor
                .committed_position(input.slot)
                .map_err(internal_err)?
                + 1) as u64;
            let token_ids: Vec<i32> = input
                .token_ids
                .iter()
                .map(|&t| checked_token_i32(t))
                .collect::<Result<_, _>>()?;
            let next_end = seq_starts.last().copied().unwrap_or(0) + token_ids.len() as i32;
            seq_starts.push(next_end);
            absorb_slots.push(input.slot.slot_index());
            start_positions.push(start_pos);
            step_reqs.push(Inkling2StepRequest {
                request: input.slot,
                token_ids,
            });
        }

        let emit_last: Vec<_> = inputs
            .iter()
            .map(|input| input.next_first.is_none())
            .collect();
        let skip_intermediate = self.executor.options().prefill_last_row_logits;
        let greedy_only = self.executor.options().greedy_argmax_fast
            && inputs.iter().zip(&emit_last).all(|(input, &emit)| {
                (!emit && skip_intermediate)
                    || self.slot_samplers[input.slot.slot_index()].is_none()
            });
        let out = self
            .executor
            .step_prefill_with_emit(&step_reqs, &emit_last, greedy_only)
            .map_err(internal_err)?;

        for req in &step_reqs {
            self.commit_thinking(req, req.token_ids.len());
        }

        // Compute each request's predicted next token from the last row of its chunk.
        let mut next_tokens = Vec::with_capacity(inputs.len());
        for (i, input) in inputs.iter().enumerate() {
            let len = input.token_ids.len();
            let last_row = (seq_starts[i + 1] as usize) - 1;
            let slot = input.slot.slot_index();
            let next_token = if !emit_last[i] && skip_intermediate {
                if let Some(sampler) = self.slot_samplers[slot].as_mut() {
                    sampler.commit(input.token_ids, start_positions[i]);
                }
                0
            } else if let Some(sampler) = self.slot_samplers[slot].as_mut() {
                let logits =
                    &out.topk_logits[last_row * TOPK_CANDIDATES..(last_row + 1) * TOPK_CANDIDATES];
                let ids =
                    &out.topk_ids[last_row * TOPK_CANDIDATES..(last_row + 1) * TOPK_CANDIDATES];
                let chosen = sampler.rows(
                    logits,
                    ids,
                    &[out.argmax[last_row]],
                    input.token_ids,
                    start_positions[i],
                    len - 1,
                )[0];
                sampler.commit(input.token_ids, start_positions[i]);
                chosen
            } else {
                out.argmax[last_row]
            };
            next_tokens.push(next_token);
        }

        // Absorb all committed prefill rows directly into DSpark (already contiguous).
        if self.drafter.is_some() {
            self.absorb_target_taps(&absorb_slots, &seq_starts, None)?;
        }

        // Draft the first speculative block for requests finishing prefill with want_drafts.
        let mut want_indices = Vec::new();
        let mut anchors = Vec::new();
        if self.drafter.is_some() {
            for (i, input) in inputs.iter().enumerate() {
                if input.next_first.is_none() && input.want_drafts {
                    let committed_pos = self
                        .executor
                        .committed_position(input.slot)
                        .map_err(internal_err)?;
                    // `next_tokens[i]` sits at `committed_pos + 1`; first draft is at `+ 2`.
                    let first_draft_pos = (committed_pos + 2) as u64;
                    want_indices.push(i);
                    anchors.push((input.slot, next_tokens[i], first_draft_pos));
                }
            }
        }
        let drafted_sets = self.draft_for_anchors(&anchors)?;

        let mut outcomes: Vec<BatchPrefillOutcome> = next_tokens
            .into_iter()
            .map(|next_token| BatchPrefillOutcome {
                next_token,
                drafts: Vec::new(),
            })
            .collect();
        for (idx, drafts) in want_indices.into_iter().zip(drafted_sets) {
            outcomes[idx].drafts = drafts;
        }
        Ok(outcomes)
    }

    fn note_acceptance(&mut self, rounds: &[(usize, usize, usize)]) {
        let prev_bucket = self.stats.rounds / DSPARK_STATS_LOG_INTERVAL;
        for &(drafted, accepted, emitted) in rounds {
            self.stats.rounds += 1;
            self.stats.drafted_tokens += drafted as u64;
            self.stats.accepted_drafts += accepted as u64;
            self.stats.emitted_tokens += emitted as u64;
        }
        if self.stats.rounds / DSPARK_STATS_LOG_INTERVAL > prev_bucket {
            let delta_rounds = self.stats.rounds - self.logged_stats.rounds;
            let delta_drafted = self.stats.drafted_tokens - self.logged_stats.drafted_tokens;
            let delta_accepted = self.stats.accepted_drafts - self.logged_stats.accepted_drafts;
            let delta_emitted = self.stats.emitted_tokens - self.logged_stats.emitted_tokens;
            self.logged_stats = self.stats;
            eprintln!(
                "sm80-serve: Inkling-2 DSpark acceptance after {} request-rounds (last {}): \
                 mean accepted {:.3}/{} (mean drafted {:.3}), mean emitted {:.3} tokens/round",
                self.stats.rounds,
                delta_rounds,
                delta_accepted as f64 / delta_rounds.max(1) as f64,
                self.draft_count,
                delta_drafted as f64 / delta_rounds.max(1) as f64,
                delta_emitted as f64 / delta_rounds.max(1) as f64,
            );
        }
    }

    fn run_verify_subbatch(
        &mut self,
        inputs: &[(Inkling2Request, i64, Vec<i32>)],
        forced: &[ForcedRows],
        draft_stop: &MtpDraftStop,
    ) -> Result<Vec<MtpRoundOutcome>, ApiError> {
        if inputs.is_empty() {
            return Ok(Vec::new());
        }
        if self.drafter.is_none() {
            return Err(ApiError::internal(
                "Inkling2BatchBackend has no DSparkDrafter loaded",
            ));
        }

        // Normalize draft length across batch if adaptive MTP mixed lengths across joins.
        let uniform_k = if self.adaptive_mtp.is_some() {
            let min_len = inputs.iter().map(|(_, _, d)| d.len()).min().unwrap_or(0);
            let max_len = inputs.iter().map(|(_, _, d)| d.len()).max().unwrap_or(0);
            (min_len > 0 && min_len < max_len).then_some(min_len)
        } else {
            None
        };

        let mut step_reqs = Vec::with_capacity(inputs.len());
        let mut start_positions = Vec::with_capacity(inputs.len());
        let mut row_starts = Vec::with_capacity(inputs.len() + 1);
        row_starts.push(0_usize);
        let mut verify_slices: Vec<&[i32]> = Vec::with_capacity(inputs.len());

        for &(req, anchor_i64, ref drafts) in inputs {
            self.check_slot_not_retired(req)?;
            let anchor = checked_token_i32(anchor_i64)?;
            let slice = match uniform_k {
                Some(k) => &drafts[..k],
                None => drafts.as_slice(),
            };
            if slice.is_empty() || slice.len() > DSPARK_MAX_DRAFTS {
                return Err(ApiError::internal(format!(
                    "DSpark verify needs 1..={DSPARK_MAX_DRAFTS} drafts, got {}",
                    slice.len()
                )));
            }
            let start_pos = (self
                .executor
                .committed_position(req)
                .map_err(internal_err)?
                + 1) as u64;
            let mut token_ids = Vec::with_capacity(1 + slice.len());
            token_ids.push(anchor);
            token_ids.extend_from_slice(slice);
            row_starts.push(row_starts.last().copied().unwrap_or(0) + token_ids.len());
            start_positions.push(start_pos);
            verify_slices.push(slice);
            step_reqs.push(Inkling2StepRequest {
                request: req,
                token_ids,
            });
        }

        // 1. Run target speculative verify step (`[anchor, d_0, ..., d_{k-1}]`).
        let greedy_only = self.executor.options().greedy_argmax_fast
            && inputs
                .iter()
                .all(|(req, _, _)| self.slot_samplers[req.slot_index()].is_none());
        let row_active = self.loop_cd_row_mask(&step_reqs);
        let verify_out = self
            .executor
            .step_verify_with_loop_cd_mask(&step_reqs, row_active.as_deref(), greedy_only)
            .map_err(internal_err)?;

        // 2. Verify each request (greedy or lossless `--draft-sampling` rejection sampling),
        //    honoring `ForcedRows` (`--thinking-budget` / tool headers) and per-slot sampling.
        let mut verified = Vec::with_capacity(inputs.len());
        let mut commits = Vec::with_capacity(inputs.len());
        let mut accept_counts = Vec::with_capacity(inputs.len());

        for (i, &(req, anchor_i64, _)) in inputs.iter().enumerate() {
            let slot = req.slot_index();
            let drafts = verify_slices[i];
            let r0 = row_starts[i];
            let r1 = row_starts[i + 1];
            let rows_argmax = &verify_out.argmax[r0..r1];
            let req_forced_raw = forced_rows_of(forced, i);
            let req_forced_trimmed: Vec<(usize, i32)>;
            let req_forced: &[(usize, i32)] = match uniform_k {
                Some(k) => {
                    req_forced_trimmed = req_forced_raw
                        .iter()
                        .copied()
                        .filter(|(row, _)| *row <= k)
                        .collect();
                    &req_forced_trimmed
                }
                None => req_forced_raw,
            };

            let mut proposals = std::mem::take(&mut self.slot_proposals[slot]);
            if let Some(k) = uniform_k {
                proposals.truncate(k);
            }

            let outcome = if let Some(sampler) = self.slot_samplers[slot].as_mut() {
                let logits_slice =
                    &verify_out.topk_logits[r0 * TOPK_CANDIDATES..r1 * TOPK_CANDIDATES];
                let ids_slice = &verify_out.topk_ids[r0 * TOPK_CANDIDATES..r1 * TOPK_CANDIDATES];
                let at = start_positions[i];
                let first_draft_pos = at + 1;
                let anchor_tok = anchor_i64 as i32;
                let anchor_is_reply = at >= sampler.reply_start();
                let prop_opt = (!proposals.is_empty()).then_some(proposals.as_slice());
                let res = verify_dspark_sampled(
                    drafts,
                    prop_opt,
                    logits_slice,
                    ids_slice,
                    rows_argmax,
                    sampler.sampling(),
                    first_draft_pos,
                    req_forced,
                    |id| {
                        sampler.committed_count(id) + u32::from(anchor_is_reply && anchor_tok == id)
                    },
                )
                .map_err(internal_err)?;
                // Commit ONLY the accepted inputs `[anchor, d_0, ..., d_{accepted - 1}]` to history.
                let committed_inputs: Vec<i64> = step_reqs[i].token_ids[..=res.accepted]
                    .iter()
                    .map(|&t| i64::from(t))
                    .collect();
                sampler.commit(&committed_inputs, at);
                res
            } else {
                verify_dspark_greedy(drafts, rows_argmax, req_forced).map_err(internal_err)?
            };

            commits.push((req, outcome.accepted));
            accept_counts.push((drafts.len(), outcome.accepted, outcome.emitted.len()));
            verified.push(outcome);
        }

        // 3. Commit accepted counts on target (`sconv4_commit_cuda` + SWA ring restore).
        self.executor.commit(&commits).map_err(internal_err)?;
        for (req, v) in step_reqs.iter().zip(&verified) {
            self.commit_thinking(req, v.accepted + 1);
        }

        // 4. Absorb ONLY committed target rows `0..=accepted` for requests that
        //    will continue past this round (zero KV pollution on rejected drafts
        //    and zero wasted draft chain on completing requests!).
        let needs_draft: Vec<bool> = verified
            .iter()
            .enumerate()
            .map(|(i, v)| !draft_stop.finishes(i, &v.emitted))
            .collect();
        let total_verify_rows = *row_starts.last().unwrap_or(&0);
        let mut active_indices = Vec::with_capacity(inputs.len());
        let mut absorb_slots = Vec::with_capacity(inputs.len());
        let mut absorb_seq_starts = Vec::with_capacity(inputs.len() + 1);
        absorb_seq_starts.push(0_i32);
        let mut copy_ranges = Vec::with_capacity(inputs.len());
        let mut total_committed_rows = 0usize;
        let mut anchors = Vec::with_capacity(inputs.len());
        for (i, ((req, _, _), v)) in inputs.iter().zip(&verified).enumerate() {
            if !needs_draft[i] {
                continue;
            }
            active_indices.push(i);
            absorb_slots.push(req.slot_index());
            let keep = v.accepted + 1;
            total_committed_rows += keep;
            copy_ranges.push((row_starts[i], keep));
            let prev = *absorb_seq_starts.last().unwrap_or(&0);
            absorb_seq_starts.push(prev + keep as i32);
            let committed_pos = self
                .executor
                .committed_position(*req)
                .map_err(internal_err)?;
            anchors.push((*req, v.bonus, (committed_pos + 2) as u64));
        }

        // 5. Draft the next round ONLY for continuing requests.
        let mut next_drafts = vec![Vec::new(); inputs.len()];
        if !anchors.is_empty() {
            self.absorb_target_taps(
                &absorb_slots,
                &absorb_seq_starts,
                (total_committed_rows != total_verify_rows).then_some(copy_ranges.as_slice()),
            )?;
            let active_drafts = self.draft_for_anchors(&anchors)?;
            for (i, drafts) in active_indices.into_iter().zip(active_drafts) {
                next_drafts[i] = drafts;
            }
        }

        self.note_acceptance(&accept_counts);

        Ok(verified
            .into_iter()
            .zip(next_drafts)
            .map(|(v, drafts)| MtpRoundOutcome {
                emitted: v.emitted,
                accepted: v.accepted,
                next_drafts: drafts,
                replaced: v.forced_replaced,
            })
            .collect())
    }
}

impl<'ctx> BatchBackend for Inkling2BatchBackend<'ctx> {
    type Slot = Inkling2Request;

    fn slots(&self) -> usize {
        self.executor.options().max_slots
    }

    fn admit(&mut self) -> Result<Self::Slot, ApiError> {
        self.check_dspark_ready()?;
        let req = self.executor.admit().map_err(internal_err)?;
        let slot = req.slot_index();
        if let Some(drafter) = self.drafter.as_mut()
            && let Err(error) = drafter.admit_slot(slot)
        {
            let _ = self.executor.release(req);
            return Err(internal_err(error));
        }
        self.slot_samplers[slot] = None;
        self.slot_proposals[slot].clear();
        self.slot_retired[slot] = false;
        self.slot_in_thinking[slot] = false;
        Ok(req)
    }

    fn fork(&mut self, source: Self::Slot) -> Result<Self::Slot, ApiError> {
        self.check_slot_not_retired(source)?;
        self.check_dspark_ready()?;
        let dst = self.executor.fork(source).map_err(internal_err)?;
        let src_idx = source.slot_index();
        let dst_idx = dst.slot_index();
        if let Some(drafter) = self.drafter.as_mut() {
            if let Err(error) = drafter.admit_slot(dst_idx) {
                let _ = self.executor.release(dst);
                return Err(internal_err(error));
            }
            if let Err(error) = drafter.fork_slot(src_idx, dst_idx) {
                let _ = drafter.release_slot(dst_idx);
                let _ = self.executor.release(dst);
                return Err(internal_err(error));
            }
        }
        self.slot_samplers[dst_idx] = None;
        self.slot_proposals[dst_idx].clear();
        self.slot_retired[dst_idx] = false;
        self.slot_in_thinking[dst_idx] = self.slot_in_thinking[src_idx];
        Ok(dst)
    }

    fn retain(&mut self, source: Self::Slot) -> Result<Self::Slot, ApiError> {
        self.fork(source)
    }

    fn set_sampling(
        &mut self,
        slot: Self::Slot,
        sampling: Sampling,
        reply_start: usize,
    ) -> Result<(), ApiError> {
        self.check_slot_not_retired(slot)?;
        let _ = self
            .executor
            .committed_position(slot)
            .map_err(internal_err)?;
        let idx = slot.slot_index();
        self.slot_samplers[idx] = Some(SlotSampler::new(sampling, reply_start as u64));
        self.slot_proposals[idx].clear();
        Ok(())
    }

    fn prefill_chunk(&mut self, slot: Self::Slot, token_ids: &[i64]) -> Result<i32, ApiError> {
        self.prefill_chunk_with_next(slot, token_ids, None)
    }

    fn prefill_chunk_with_next(
        &mut self,
        slot: Self::Slot,
        token_ids: &[i64],
        next_first: Option<i64>,
    ) -> Result<i32, ApiError> {
        self.prefill_chunk_mtp(slot, token_ids, next_first, false)
            .map(|(next_token, _)| next_token)
    }

    fn prefill_chunk_mtp(
        &mut self,
        slot: Self::Slot,
        token_ids: &[i64],
        next_first: Option<i64>,
        want_drafts: bool,
    ) -> Result<(i32, Vec<i32>), ApiError> {
        let input = BatchPrefillInput {
            slot,
            token_ids,
            next_first,
            want_drafts,
        };
        let mut out = self.prefill_chunks(std::slice::from_ref(&input))?;
        let outcome = out.pop().expect("one prefill outcome");
        Ok((outcome.next_token, outcome.drafts))
    }

    fn prefill_chunks(
        &mut self,
        inputs: &[BatchPrefillInput<'_, Self::Slot>],
    ) -> Result<Vec<BatchPrefillOutcome>, ApiError> {
        self.check_dspark_ready()?;
        if inputs.is_empty() {
            return Ok(Vec::new());
        }
        let max_step = self.executor.options().max_step_tokens;
        let total: usize = inputs.iter().map(|i| i.token_ids.len()).sum();
        if total <= max_step {
            return self.run_prefill_subbatch(inputs);
        }
        for input in inputs {
            self.check_slot_not_retired(input.slot)?;
        }
        // Sub-batch safely when caller passes more tokens than `max_step_tokens`.
        let mut outcomes = Vec::with_capacity(inputs.len());
        let mut start = 0;
        while start < inputs.len() {
            let mut end = start;
            let mut rows = 0;
            while end < inputs.len() {
                let len = inputs[end].token_ids.len();
                if rows > 0 && rows + len > max_step {
                    break;
                }
                rows += len;
                end += 1;
            }
            outcomes.extend(self.run_prefill_subbatch(&inputs[start..end])?);
            start = end;
        }
        Ok(outcomes)
    }

    fn decode_step(
        &mut self,
        inputs: &[(Self::Slot, i64)],
        forced: &[ForcedRows],
    ) -> Result<Vec<(i32, Option<i32>)>, ApiError> {
        self.check_dspark_ready()?;
        if inputs.is_empty() {
            return Ok(Vec::new());
        }
        let mut step_reqs = Vec::with_capacity(inputs.len());
        let mut start_positions = Vec::with_capacity(inputs.len());
        for &(slot, token) in inputs {
            self.check_slot_not_retired(slot)?;
            let tok_i32 = checked_token_i32(token)?;
            let start_pos = (self
                .executor
                .committed_position(slot)
                .map_err(internal_err)?
                + 1) as u64;
            start_positions.push(start_pos);
            step_reqs.push(Inkling2StepRequest {
                request: slot,
                token_ids: vec![tok_i32],
            });
        }

        let greedy_only = self.executor.options().greedy_argmax_fast
            && inputs
                .iter()
                .all(|(req, _)| self.slot_samplers[req.slot_index()].is_none());
        let row_active = self.loop_cd_row_mask(&step_reqs);
        let out = self
            .executor
            .step_with_loop_cd_mask(&step_reqs, row_active.as_deref(), greedy_only)
            .map_err(internal_err)?;
        for req in &step_reqs {
            self.commit_thinking(req, 1);
        }
        let mut results = Vec::with_capacity(inputs.len());
        for (i, &(req, token_i64)) in inputs.iter().enumerate() {
            let slot = req.slot_index();
            let chosen = if let Some(sampler) = self.slot_samplers[slot].as_mut() {
                let logits = &out.topk_logits[i * TOPK_CANDIDATES..(i + 1) * TOPK_CANDIDATES];
                let ids = &out.topk_ids[i * TOPK_CANDIDATES..(i + 1) * TOPK_CANDIDATES];
                let token = sampler.rows(
                    logits,
                    ids,
                    &[out.argmax[i]],
                    &[token_i64],
                    start_positions[i],
                    0,
                )[0];
                sampler.commit(&[token_i64], start_positions[i]);
                token
            } else {
                out.argmax[i]
            };
            let (accepted, replaced) =
                forced_accept(&[], &[chosen], forced_rows_of(forced, i)).map_err(internal_err)?;
            results.push((accepted.bonus, replaced.first().map(|(_, tok)| *tok)));
        }
        Ok(results)
    }

    fn release(&mut self, slot: Self::Slot) -> Result<(), ApiError> {
        let idx = slot.slot_index();
        self.executor.release(slot).map_err(internal_err)?;
        if idx < self.slot_samplers.len() {
            self.slot_samplers[idx] = None;
            self.slot_proposals[idx].clear();
            self.slot_retired[idx] = false;
            self.slot_in_thinking[idx] = false;
        }
        if let Some(d) = self.drafter.as_mut() {
            d.release_slot(idx).map_err(internal_err)?;
        }
        Ok(())
    }

    fn draft_count(&self) -> usize {
        self.draft_count
    }

    fn adaptive_mtp_enabled(&self) -> bool {
        self.adaptive_mtp.is_some()
    }

    fn mtp_round(
        &mut self,
        inputs: &[(Self::Slot, i64, Vec<i32>)],
        forced: &[ForcedRows],
    ) -> Result<Vec<MtpRoundOutcome>, ApiError> {
        self.mtp_round_with_stop(inputs, forced, &MtpDraftStop::default())
    }

    fn mtp_round_with_stop(
        &mut self,
        inputs: &[(Self::Slot, i64, Vec<i32>)],
        forced: &[ForcedRows],
        draft_stop: &MtpDraftStop,
    ) -> Result<Vec<MtpRoundOutcome>, ApiError> {
        self.check_dspark_ready()?;
        if inputs.is_empty() {
            return Ok(Vec::new());
        }
        let max_step = self.executor.options().max_step_tokens;
        let total: usize = inputs.iter().map(|(_, _, d)| 1 + d.len()).sum();
        if total <= max_step {
            return self.run_verify_subbatch(inputs, forced, draft_stop);
        }
        for &(slot, _, _) in inputs {
            self.check_slot_not_retired(slot)?;
        }
        let mut outcomes = Vec::with_capacity(inputs.len());
        let mut start = 0;
        while start < inputs.len() {
            let mut end = start;
            let mut rows = 0;
            while end < inputs.len() {
                let len = 1 + inputs[end].2.len();
                if rows > 0 && rows + len > max_step {
                    break;
                }
                rows += len;
                end += 1;
            }
            let forced_slice = if forced.is_empty() {
                &[][..]
            } else {
                &forced[start..end]
            };
            let sub_stop = if draft_stop.remaining.is_empty() {
                MtpDraftStop::default()
            } else {
                MtpDraftStop {
                    remaining: draft_stop.remaining[start..end].to_vec(),
                    eos_ids: draft_stop.eos_ids.clone(),
                    forbid_tree_verify: draft_stop.forbid_tree_verify,
                }
            };
            outcomes.extend(self.run_verify_subbatch(
                &inputs[start..end],
                forced_slice,
                &sub_stop,
            )?);
            start = end;
        }
        Ok(outcomes)
    }
}

/// Single-stream `Engine` adapter over [`Inkling2BatchBackend`] for `sm80-serve --max-batch 1`.
pub struct Inkling2Engine<'ctx> {
    backend: Inkling2BatchBackend<'ctx>,
    prefill_chunk: usize,
    max_context: usize,
}

impl<'ctx> Inkling2Engine<'ctx> {
    pub fn from_backend(
        backend: Inkling2BatchBackend<'ctx>,
        prefill_chunk: usize,
        max_context: usize,
    ) -> Self {
        Self {
            backend,
            prefill_chunk,
            max_context,
        }
    }
}

impl Inkling2Engine<'static> {
    pub fn from_loaded(
        loaded: LoadedInkling2,
        config: &EngineConfig,
        inkling2_ids: Option<Inkling2TokenIds>,
    ) -> Result<Self, String> {
        let mut backend =
            Inkling2BatchBackend::new(loaded.executor, loaded.drafter, loaded.draft_count)
                .map_err(|error| error.to_string())?
                .with_inkling2_token_ids(inkling2_ids);
        if loaded.draft_count > 0
            && let Some(adaptive) = config.adaptive_mtp_config()
        {
            backend = backend.with_adaptive_mtp(Some(adaptive))?;
        }
        Ok(Self {
            backend,
            prefill_chunk: config.prefill_chunk,
            max_context: config.max_context(),
        })
    }
}

fn check_inkling2_context(
    prompt_tokens: usize,
    max_tokens: usize,
    drafts: usize,
    max_context: usize,
) -> Result<(), ApiError> {
    let reserve = super::engine::mtp_context_reserve(max_tokens, drafts);
    let needed = prompt_tokens
        .checked_add(max_tokens)
        .and_then(|sum| sum.checked_add(reserve));
    if needed.is_none_or(|needed| needed > max_context) {
        return Err(ApiError::context_length_exceeded(
            max_context.saturating_sub(reserve),
            prompt_tokens,
        ));
    }
    Ok(())
}

impl<'ctx> Engine for Inkling2Engine<'ctx> {
    fn validate(&self, prompt_tokens: usize, max_tokens: usize) -> Result<(), ApiError> {
        check_inkling2_context(
            prompt_tokens,
            max_tokens,
            self.backend.draft_count(),
            self.max_context,
        )
    }

    fn generate(
        &mut self,
        prompt_ids: &[i64],
        max_tokens: usize,
        eos_ids: &[i64],
        emit: &mut dyn FnMut(&[i32]) -> bool,
    ) -> Result<GenerateOutcome, ApiError> {
        self.generate_with_cancel(prompt_ids, max_tokens, eos_ids, emit, &mut || false)
    }

    fn generate_with_cancel(
        &mut self,
        prompt_ids: &[i64],
        max_tokens: usize,
        eos_ids: &[i64],
        emit: &mut dyn FnMut(&[i32]) -> bool,
        should_abort: &mut dyn FnMut() -> bool,
    ) -> Result<GenerateOutcome, ApiError> {
        if prompt_ids.is_empty() || max_tokens == 0 {
            return Err(ApiError::bad_request(
                "generation requires a nonempty prompt and max_tokens >= 1",
            ));
        }
        self.validate(prompt_ids.len(), max_tokens)?;
        if should_abort() {
            return Ok(GenerateOutcome::Aborted);
        }
        let slot = self.backend.admit()?;
        let result =
            self.generate_in_slot(slot, prompt_ids, max_tokens, eos_ids, emit, should_abort);
        let release_res = self.backend.release(slot);
        match (result, release_res) {
            (Ok(outcome), Ok(())) => Ok(outcome),
            (Err(err), _) => Err(err),
            (Ok(_), Err(err)) => Err(err),
        }
    }
}

impl<'ctx> Inkling2Engine<'ctx> {
    fn generate_in_slot(
        &mut self,
        slot: Inkling2Request,
        prompt_ids: &[i64],
        max_tokens: usize,
        eos_ids: &[i64],
        emit: &mut dyn FnMut(&[i32]) -> bool,
        should_abort: &mut dyn FnMut() -> bool,
    ) -> Result<GenerateOutcome, ApiError> {
        let chunks: Vec<&[i64]> = prompt_ids.chunks(self.prefill_chunk).collect();
        let mut last_token = 0_i32;
        let mut drafts: Vec<i32> = Vec::new();
        let drafting = self.backend.draft_count() > 0;

        for (index, chunk) in chunks.iter().enumerate() {
            if should_abort() {
                return Ok(GenerateOutcome::Aborted);
            }
            let is_last = index + 1 == chunks.len();
            let next_first = (!is_last).then(|| chunks[index + 1][0]);
            if drafting {
                let (next, first_drafts) = self.backend.prefill_chunk_mtp(
                    slot,
                    chunk,
                    next_first,
                    is_last && max_tokens > 1,
                )?;
                if is_last {
                    last_token = next;
                    drafts = first_drafts;
                }
            } else {
                let outcomes = self.backend.prefill_chunks(&[BatchPrefillInput {
                    slot,
                    token_ids: chunk,
                    next_first,
                    want_drafts: false,
                }])?;
                if is_last {
                    last_token = outcomes[0].next_token;
                }
            }
            if !is_last && should_abort() {
                return Ok(GenerateOutcome::Aborted);
            }
        }

        let mut generated = 1_usize;
        if !emit(&[last_token]) {
            return Ok(GenerateOutcome::Aborted);
        }
        let mut stopped = eos_ids.contains(&i64::from(last_token));

        if drafting {
            while generated < max_tokens && !stopped {
                let draft_stop = MtpDraftStop {
                    remaining: vec![max_tokens - generated],
                    eos_ids: eos_ids.to_vec(),
                    forbid_tree_verify: false,
                };
                let mut outcomes = self.backend.mtp_round_with_stop(
                    &[(slot, i64::from(last_token), drafts.clone())],
                    &[],
                    &draft_stop,
                )?;
                let outcome = outcomes.pop().expect("one verify outcome");
                let remaining = max_tokens - generated;
                let mut batch = Vec::with_capacity(outcome.emitted.len().min(remaining));
                for &tok in outcome.emitted.iter().take(remaining) {
                    batch.push(tok);
                    last_token = tok;
                    generated += 1;
                    if eos_ids.contains(&i64::from(tok)) {
                        stopped = true;
                        break;
                    }
                }
                if !batch.is_empty() && !emit(&batch) {
                    return Ok(GenerateOutcome::Aborted);
                }
                drafts = outcome.next_drafts;
            }
            return Ok(GenerateOutcome::Finished { stop: stopped });
        }

        while generated < max_tokens && !stopped {
            let mut decoded = self
                .backend
                .decode_step(&[(slot, i64::from(last_token))], &[])?;
            let (next, _) = decoded.pop().expect("one decode token");
            last_token = next;
            generated += 1;
            if !emit(&[last_token]) {
                return Ok(GenerateOutcome::Aborted);
            }
            stopped = eos_ids.contains(&i64::from(last_token));
        }
        Ok(GenerateOutcome::Finished { stop: stopped })
    }
}

/// Computes `TokenMargin` from the top-2 FP32 softcapped logits returned by `Inkling2Executor`.
pub fn inkling2_margin_from_topk(
    topk_logits: &[f32],
    topk_ids: &[i32],
) -> crate::executor::TokenMargin {
    use crate::executor::dspark::f32_to_bf16_rn;
    let top1 = topk_logits.first().copied().unwrap_or(f32::NEG_INFINITY);
    let top2 = topk_logits.get(1).copied().unwrap_or(f32::NEG_INFINITY);
    let top2_id = topk_ids.get(1).copied().unwrap_or(0);
    let top1_bf16 = f32_to_bf16_rn(top1);
    let top2_bf16 = f32_to_bf16_rn(top2);
    let ordered = |bits: u16| -> i32 {
        if bits & 0x8000 != 0 {
            -(i32::from(bits & 0x7fff))
        } else {
            i32::from(bits)
        }
    };
    let gap_steps = if top1.is_finite() && top2.is_finite() {
        ordered(top1_bf16).saturating_sub(ordered(top2_bf16)).max(0) as u32
    } else {
        0
    };
    crate::executor::TokenMargin {
        top1_bf16,
        top2_bf16,
        top2_id: u32::try_from(top2_id).unwrap_or(0),
        gap_steps,
    }
}

/// Checks if a checkpoint's `config.json` / `tokenizer_config.json` identifies an Inkling-2 model.
pub fn is_inkling2_checkpoint_dir(dir: &Path) -> bool {
    if let Ok(bytes) = std::fs::read(dir.join("config.json"))
        && let Ok(json) = serde_json::from_slice::<serde_json::Value>(&bytes)
    {
        if json["architectures"].as_array().is_some_and(|arr| {
            arr.iter()
                .any(|v| v.as_str().is_some_and(|s| s.contains("Inkling2")))
        }) {
            return true;
        }
        if json["model_type"]
            .as_str()
            .is_some_and(|s| s.contains("inkling2"))
        {
            return true;
        }
    }
    false
}

/// Helper to read `inkling2::Inkling2KernelDirs` error cleanly.
pub fn validate_inkling2_package_shape(path: &Path) -> Result<(), String> {
    match peek_package_shape(path)? {
        ExecutionShape::Inkling2Loop(shape)
            if shape.first_layer == 0
                && shape.last_layer == (inkling2::NUM_LAYERS - 1) as u32
                && shape.num_visits == inkling2::NUM_VISITS as u32 =>
        {
            Ok(())
        }
        other => Err(format!(
            "{}: expected shape inkling2_loop 0..23 visits 48, found {other:?}",
            path.display()
        )),
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;
    use crate::cuda::cublaslt::mock as blas_mock;
    use crate::cuda::ffi::mock as cuda_mock;
    use crate::execution_package::{FORMAT_VERSION_V3, TENSOR_ALIGNMENT, sha256};
    use crate::executor::dspark::{
        DSPARK_BLOCK_SIZE, DSPARK_HEAD_DIM, DSPARK_HIDDEN_SIZE, DSPARK_INTERMEDIATE_SIZE,
        DSPARK_MARKOV_RANK, DSPARK_NUM_HEADS, DSPARK_NUM_KV_HEADS, DSPARK_NUM_LAYERS,
        DSPARK_SLIDING_WINDOW, DSPARK_VOCAB_SIZE,
    };
    use crate::executor::inkling2::tests as inkling2_tests;

    static NEXT_TEST_DIR: AtomicUsize = AtomicUsize::new(0);

    #[test]
    fn wave15_flags_and_configured_verify_rows_reach_executor_options() {
        let mut config = EngineConfig::default();
        for flag in [
            "--inkling-skinny-bf16-gemm",
            "--inkling-skinny-bf16-m4",
            "--inkling-skinny-bf16-tc-reg",
            "--inkling-skinny-bf16-tc-reg-m4",
        ] {
            assert!(config.apply(flag, &mut std::iter::empty()).unwrap());
        }
        for drafts in [0, 3] {
            let options = inkling2_executor_options(&config, 4, drafts);
            assert!(options.skinny_bf16_gemm);
            assert!(options.skinny_bf16_m4);
            assert!(options.skinny_bf16_tc_reg);
            assert!(options.skinny_bf16_tc_reg_m4);
            assert_eq!(options.startup_max_verify_rows, Some(drafts + 1));
            assert_eq!(options.startup_min_verify_rows, None);
        }
        config.adaptive_mtp = true;
        config.adaptive_mtp_min_drafts = Some(1);
        let options = inkling2_executor_options(&config, 5, 2);
        assert_eq!(options.startup_max_verify_rows, Some(3));
        assert_eq!(options.startup_min_verify_rows, Some(2));
    }

    #[test]
    fn wave13_flags_forward_independently_to_executor_options() {
        for (skinny_bf16_gemm, attnres_smallm) in
            [(false, false), (true, false), (false, true), (true, true)]
        {
            let mut config = EngineConfig::default();
            for (flag, enabled) in [
                ("--inkling-skinny-bf16-gemm", skinny_bf16_gemm),
                ("--inkling-attnres-smallm", attnres_smallm),
                ("--inkling-attnres-vec4", true),
                ("--inkling-global-bm20-fast", true),
            ] {
                if enabled {
                    assert!(config.apply(flag, &mut std::iter::empty()).unwrap());
                }
            }
            let options = inkling2_executor_options(&config, 1, 0);
            assert_eq!(options.skinny_bf16_gemm, skinny_bf16_gemm);
            assert_eq!(options.attnres_smallm, attnres_smallm);
            assert!(options.attnres_vec4 && options.global_bm20_fast);
        }
    }

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(label: &str) -> Self {
            let seq = NEXT_TEST_DIR.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "sm80-inkling2-serve-{label}-{}-{seq}",
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&path);
            std::fs::create_dir_all(&path).unwrap();
            Self(path)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// Builds a by-reference `sm80-exec/v3` `inkling2_dspark` package (54 canonical BF16
    /// tensors referencing a tiny 4 KiB checkpoint shard + `zero_tail_bytes`), so full
    /// `DSparkModelDims::INKLING2_MINI` loads in milliseconds under mock CUDA.
    fn build_synthetic_dspark_ref_package(checkpoint_dir: &Path) -> Vec<u8> {
        const SHARD: &str = "mtp.safetensors";
        let shard_data = vec![0_u8; 4096];
        std::fs::write(checkpoint_dir.join(SHARD), &shard_data).unwrap();
        let range_256_sha = sha256(&shard_data[..256]).hex();

        let h = DSPARK_HIDDEN_SIZE as u64;
        let q = (DSPARK_NUM_HEADS * DSPARK_HEAD_DIM) as u64;
        let kv = (DSPARK_NUM_KV_HEADS * DSPARK_HEAD_DIM) as u64;
        let inter = DSPARK_INTERMEDIATE_SIZE as u64;
        let hd = DSPARK_HEAD_DIM as u64;
        let rank = DSPARK_MARKOV_RANK as u64;
        let rnn_out = 3 * rank;
        let rnn_in = 2 * rank + 2 * h;

        let mut tensors: Vec<(String, Vec<u64>)> = Vec::with_capacity(54);
        tensors.push((
            "fuse_weight".to_owned(),
            vec![(DSPARK_NUM_LAYERS + 1) as u64, DSPARK_NUM_TAPS as u64],
        ));
        tensors.push(("mask_embed".to_owned(), vec![h]));
        tensors.push(("norm.weight".to_owned(), vec![h]));
        for l in 0..DSPARK_NUM_LAYERS {
            let p = format!("layers.{l}");
            tensors.push((format!("{p}.dflare_norm.weight"), vec![h]));
            tensors.push((format!("{p}.input_layernorm.weight"), vec![h]));
            tensors.push((format!("{p}.post_attention_layernorm.weight"), vec![h]));
            tensors.push((format!("{p}.self_attn.q_proj.weight"), vec![q, h]));
            tensors.push((format!("{p}.self_attn.k_proj.weight"), vec![kv, h]));
            tensors.push((format!("{p}.self_attn.v_proj.weight"), vec![kv, h]));
            tensors.push((format!("{p}.self_attn.k_proj_ctx.weight"), vec![kv, h]));
            tensors.push((format!("{p}.self_attn.v_proj_ctx.weight"), vec![kv, h]));
            tensors.push((format!("{p}.self_attn.o_proj.weight"), vec![h, q]));
            tensors.push((format!("{p}.self_attn.q_norm.weight"), vec![hd]));
            tensors.push((format!("{p}.self_attn.k_norm.weight"), vec![hd]));
            tensors.push((format!("{p}.self_attn.k_norm_ctx.weight"), vec![hd]));
            tensors.push((format!("{p}.mlp.gate_proj.weight"), vec![inter, h]));
            tensors.push((format!("{p}.mlp.up_proj.weight"), vec![inter, h]));
            tensors.push((format!("{p}.mlp.down_proj.weight"), vec![h, inter]));
        }
        tensors.push(("markov_head.dflare_norm.weight".to_owned(), vec![h]));
        tensors.push((
            "markov_head.markov_w1.weight".to_owned(),
            vec![DSPARK_VOCAB_SIZE as u64, rank],
        ));
        tensors.push((
            "markov_head.rnn_proj.weight".to_owned(),
            vec![rnn_out, rnn_in],
        ));
        tensors.push(("markov_head.rnn_proj.bias".to_owned(), vec![rnn_out]));
        tensors.push(("markov_head.hidden_out.weight".to_owned(), vec![h, rank]));
        tensors.push(("markov_head.hidden_out.bias".to_owned(), vec![h]));
        assert_eq!(tensors.len(), 54);

        let zero_sha = "0".repeat(64);
        let build_header = |file_bytes: u64| -> String {
            let mut lines = vec![
                FORMAT_VERSION_V3.to_owned(),
                "model thinkingmachines/Inkling-2-Mini".to_owned(),
                format!("config_sha256 {zero_sha}"),
                format!("checkpoint {SHARD} {zero_sha}"),
                format!("kernel inkling_attn_cuda v1 {zero_sha}"),
                format!("kernel inkling_ops_cuda v1 {zero_sha}"),
                "exporter test_dspark_ref v3".to_owned(),
                format!(
                    "shape inkling2_dspark layers {DSPARK_NUM_LAYERS} block {DSPARK_BLOCK_SIZE} batch 1..32"
                ),
                format!("alignment {TENSOR_ALIGNMENT}"),
                format!("file_bytes {file_bytes}"),
                format!(
                    "state dspark_swa_key bf16 2,{DSPARK_SLIDING_WINDOW},{DSPARK_NUM_KV_HEADS},{DSPARK_HEAD_DIM} row-major"
                ),
                format!(
                    "state dspark_swa_value bf16 2,{DSPARK_SLIDING_WINDOW},{DSPARK_NUM_KV_HEADS},{DSPARK_HEAD_DIM} row-major"
                ),
                format!(
                    "state dspark_global_key bf16 1,8192,{DSPARK_NUM_KV_HEADS},{DSPARK_HEAD_DIM} row-major"
                ),
                format!(
                    "state dspark_global_value bf16 1,8192,{DSPARK_NUM_KV_HEADS},{DSPARK_HEAD_DIM} row-major"
                ),
                "state position i64 1 row-major".to_owned(),
                "tolerance layer_output 0.02 0.02".to_owned(),
                "tolerance logits 0.05 0.05".to_owned(),
                "tensor_count 0".to_owned(),
            ];
            for (name, shape) in &tensors {
                let bytes: u64 = shape.iter().product::<u64>() * 2;
                let shape_s = shape
                    .iter()
                    .map(|d| d.to_string())
                    .collect::<Vec<_>>()
                    .join(",");
                let range_len = bytes.min(256);
                let tail = bytes - range_len;
                let range_sha = if range_len == 256 {
                    range_256_sha.clone()
                } else {
                    sha256(&shard_data[..range_len as usize]).hex()
                };
                lines.push(format!(
                    "device_tensor {name} bf16 {shape_s} row-major 1 {tail}"
                ));
                lines.push(format!(
                    "device_range {name} {SHARD} 0 {range_len} {range_sha}"
                ));
            }
            for (name, _) in &tensors {
                lines.push(format!("provenance {name} copy {name}"));
            }
            lines.push("end".to_owned());
            let mut out = lines.join("\n");
            out.push('\n');
            out
        };

        let mut total = 0_u64;
        loop {
            let header = build_header(total);
            let next = (header.len() as u64).next_multiple_of(TENSOR_ALIGNMENT);
            if next == total {
                let mut bytes = header.into_bytes();
                bytes.resize(total as usize, 0);
                return bytes;
            }
            total = next;
        }
    }

    fn load_mock_backend<'ctx>(
        ctx: &'ctx Context,
        tmp: &Path,
        max_slots: usize,
        draft_count: usize,
        wave4: bool,
    ) -> Inkling2BatchBackend<'ctx> {
        load_mock_backend_with_prefill_skip(ctx, tmp, max_slots, draft_count, wave4, wave4)
    }

    fn load_mock_backend_with_prefill_skip<'ctx>(
        ctx: &'ctx Context,
        tmp: &Path,
        max_slots: usize,
        draft_count: usize,
        wave4: bool,
        prefill_last_row_logits: bool,
    ) -> Inkling2BatchBackend<'ctx> {
        load_mock_backend_with_loop_cd(
            ctx,
            tmp,
            max_slots,
            draft_count,
            wave4,
            prefill_last_row_logits,
            false,
        )
    }

    fn load_mock_backend_with_loop_cd<'ctx>(
        ctx: &'ctx Context,
        tmp: &Path,
        max_slots: usize,
        draft_count: usize,
        wave4: bool,
        prefill_last_row_logits: bool,
        loop_cd: bool,
    ) -> Inkling2BatchBackend<'ctx> {
        let kernels_root = tmp.join("kernels");
        let ckpt = tmp.join("ckpt");
        std::fs::create_dir_all(&ckpt).unwrap();
        let kernel_dirs = inkling2_tests::write_mock_kernel_packs_with_dspark(&kernels_root);
        if wave4 {
            inkling2_tests::append_ik17_optional_ops(&kernel_dirs.inkling_ops_cuda);
        }
        if loop_cd {
            inkling2_tests::export_mock_kernel_pack(
                &kernel_dirs.inkling_ops_cuda,
                "inkling_ops_cuda",
            );
        }
        let target_pkg = inkling2_tests::build_synthetic_inkling2_package_for_tests(&ckpt);
        let validated_target = ExecutionPackage::parse(&target_pkg)
            .unwrap()
            .validate()
            .unwrap();
        let target_host =
            open_package_host_tensors(validated_target.manifest(), Some(&ckpt)).unwrap();

        let executor = Inkling2Executor::load(
            ctx,
            &validated_target,
            &kernel_dirs,
            Inkling2ExecutorOptions {
                max_slots,
                max_context: 128,
                max_step_tokens: 64,
                loop_cd_logits: loop_cd,
                loop_cd_omega: if loop_cd { 0.5 } else { 0.0 },
                capture_dspark_taps: draft_count > 0,
                greedy_argmax_fast: wave4,
                prefill_last_row_logits,
                host_dir: Some(ckpt.clone()),
                host_tensors: target_host.clone(),
                use_mock_blas: true,
                ..Inkling2ExecutorOptions::default()
            },
        )
        .unwrap();

        let drafter = if draft_count > 0 {
            let dspark_pkg = build_synthetic_dspark_ref_package(&ckpt);
            let validated_dspark = ExecutionPackage::parse(&dspark_pkg)
                .unwrap()
                .validate()
                .unwrap();
            let dspark_host =
                open_package_host_tensors(validated_dspark.manifest(), Some(&ckpt)).unwrap();
            // Use a 64-token DraftVocab in mock tests so FP64 folding finishes in < 5 ms!
            let vocab = Arc::new(DraftVocab::new((0..64).collect()).unwrap());
            let unembed_host =
                read_unembed_host_bf16(&validated_target, target_host.as_deref()).unwrap();
            let dspark_dirs = DSparkKernelDirs {
                attn_dir: kernel_dirs.inkling_attn_cuda.clone(),
                ops_dir: kernel_dirs.inkling_ops_cuda.clone(),
            };
            Some(
                DSparkDrafter::load(
                    ctx,
                    &validated_dspark,
                    &dspark_dirs,
                    DSparkUnembed {
                        host_bf16: &unembed_host,
                        shared_device: None,
                    },
                    DSparkOptions {
                        max_slots,
                        max_context: 128,
                        max_batch: max_slots,
                        max_drafts: draft_count,
                        greedy_argmax_fast: wave4,
                        draft_vocab: Some(vocab),
                        host_tensors: dspark_host,
                        max_absorb_tokens: 64,
                        cublas_workspace_bytes: 1 << 20,
                        mock_cublas: true,
                        ..DSparkOptions::default()
                    },
                )
                .unwrap(),
            )
        } else {
            None
        };

        Inkling2BatchBackend::new(executor, drafter, draft_count).unwrap()
    }

    #[test]
    fn inkling2_wave4_serving_uses_topk_when_an_emitting_slot_has_a_sampler() {
        cuda_mock::reset();
        blas_mock::reset();
        let ctx = Context::with_driver(cuda_mock::driver(), 0).unwrap();
        let tmp = TempDir::new("wave4-sampled");
        let mut backend = load_mock_backend(&ctx, &tmp.0, 2, 1, true);
        let greedy = backend.admit().unwrap();
        let sampled = backend.admit().unwrap();
        backend
            .set_sampling(
                sampled,
                Sampling {
                    presence_penalty: 0.2,
                    ..Sampling::GREEDY
                },
                0,
            )
            .unwrap();

        let assert_head = |kind, rows| {
            let launches = cuda_mock::launches();
            let heads: Vec<_> = launches
                .iter()
                .filter(|l| {
                    l.name == "lm_argmax_softcap_f32_merge_cuda"
                        || l.name == "lm_topk_softcap_f32_merge_cuda"
                })
                .collect();
            assert_eq!(heads.len(), 1);
            assert_eq!(heads[0].name, format!("lm_{kind}_softcap_f32_merge_cuda"));
            assert_eq!(heads[0].grid, [rows, 1, 1]);
        };

        let inputs = |sampled_next_first| {
            [
                BatchPrefillInput {
                    slot: greedy,
                    token_ids: &[1, 2],
                    next_first: None,
                    want_drafts: false,
                },
                BatchPrefillInput {
                    slot: sampled,
                    token_ids: &[3, 3],
                    next_first: sampled_next_first,
                    want_drafts: false,
                },
            ]
        };
        cuda_mock::clear_launches();
        let outcome = backend.prefill_chunks(&inputs(Some(3))).unwrap();
        assert_eq!(outcome[1].next_token, 0);
        assert_head("argmax", 1);
        assert_eq!(
            backend.slot_samplers[sampled.slot_index()]
                .as_ref()
                .unwrap()
                .committed_count(3),
            2
        );
        assert_eq!(
            backend
                .drafter()
                .unwrap()
                .slot_ctx_len(sampled.slot_index())
                .unwrap(),
            2
        );

        cuda_mock::clear_launches();
        backend.prefill_chunks(&inputs(None)).unwrap();
        assert_head("topk", 2);
        assert_eq!(
            backend
                .drafter()
                .unwrap()
                .slot_ctx_len(sampled.slot_index())
                .unwrap(),
            4
        );

        cuda_mock::clear_launches();
        backend
            .decode_step(&[(greedy, 1), (sampled, 3)], &[])
            .unwrap();
        assert_head("topk", 2);
        cuda_mock::clear_launches();
        backend.decode_step(&[(greedy, 1)], &[]).unwrap();
        assert_head("argmax", 1);

        cuda_mock::clear_launches();
        backend
            .run_verify_subbatch(
                &[(greedy, 1, vec![0]), (sampled, 3, vec![0])],
                &[],
                &MtpDraftStop::default(),
            )
            .unwrap();
        assert_head("topk", 4);
        cuda_mock::clear_launches();
        backend
            .run_verify_subbatch(&[(greedy, 1, vec![0])], &[], &MtpDraftStop::default())
            .unwrap();
        assert_head("argmax", 2);

        // Regression check: with `greedy_argmax_fast = true` and `prefill_last_row_logits = false`
        // (default), an intermediate prefill chunk on a sampled slot still consumes `topk_logits`
        // and must dispatch top-64 rather than argmax-only.
        let tmp_no_skip = TempDir::new("wave4-sampled-no-skip");
        let mut backend_no_skip =
            load_mock_backend_with_prefill_skip(&ctx, &tmp_no_skip.0, 2, 1, true, false);
        let greedy2 = backend_no_skip.admit().unwrap();
        let sampled2 = backend_no_skip.admit().unwrap();
        backend_no_skip
            .set_sampling(
                sampled2,
                Sampling {
                    presence_penalty: 0.2,
                    ..Sampling::GREEDY
                },
                0,
            )
            .unwrap();
        cuda_mock::clear_launches();
        let mid_outcome = backend_no_skip
            .prefill_chunks(&[
                BatchPrefillInput {
                    slot: greedy2,
                    token_ids: &[1, 2],
                    next_first: None,
                    want_drafts: false,
                },
                BatchPrefillInput {
                    slot: sampled2,
                    token_ids: &[3, 3],
                    next_first: Some(3),
                    want_drafts: false,
                },
            ])
            .unwrap();
        assert_eq!(mid_outcome.len(), 2);
        assert_head("topk", 4);
        assert_eq!(
            backend_no_skip.slot_samplers[sampled2.slot_index()]
                .as_ref()
                .unwrap()
                .committed_count(3),
            2
        );
    }

    #[test]
    fn inkling2_wave4_target_only_serving_skips_intermediate_logits() {
        cuda_mock::reset();
        blas_mock::reset();
        let ctx = Context::with_driver(cuda_mock::driver(), 0).unwrap();
        let tmp = TempDir::new("wave4-target-only");
        let backend = load_mock_backend(&ctx, &tmp.0, 1, 0, true);
        let mut engine = Inkling2Engine::from_backend(backend, 2, 128);
        let mut emitted = Vec::new();
        cuda_mock::clear_launches();
        let outcome = engine
            .generate(&[1, 2, 3, 4, 5], 1, &[999], &mut |tokens| {
                emitted.extend_from_slice(tokens);
                true
            })
            .unwrap();
        assert_eq!(outcome, GenerateOutcome::Finished { stop: false });
        assert_eq!(emitted.len(), 1);
        assert_eq!(
            cuda_mock::launches()
                .iter()
                .filter(|l| l.name == "lm_argmax_softcap_f32_merge_cuda")
                .count(),
            1
        );

        let mut scheduler = BatchedScheduler::new(engine.backend, 1, 2, 128, vec![999]);
        cuda_mock::clear_launches();
        scheduler.submit(1, vec![1, 2, 3, 4, 5], 1).unwrap();
        let mut events = Vec::new();
        for _ in 0..3 {
            scheduler.step(&mut events).unwrap();
        }
        assert!(scheduler.is_idle());
        assert_eq!(
            cuda_mock::launches()
                .iter()
                .filter(|l| l.name == "lm_argmax_softcap_f32_merge_cuda")
                .count(),
            1
        );
    }

    #[test]
    fn loop_cd_executor_options_propagate_to_replica_setup() {
        let mut config = EngineConfig::default();
        config.inkling_loop_cd_logits = true;
        config.inkling_loop_cd_omega = 1.25;
        config.inkling_loop_cd_adaptive = false;
        config.inkling_loop_cd_non_thinking_only = false;
        config.inkling_loop_cd_preserve_control_tokens = false;
        let options = inkling2_executor_options(&config, 4, 3);
        assert!(options.loop_cd_logits);
        assert_eq!(options.loop_cd_omega, 1.25);
        assert!(!options.loop_cd_adaptive && !options.loop_cd_non_thinking_only);
        assert!(!options.loop_cd_preserve_control_tokens);
        assert!(options.loop_cd_control_token_ids.is_empty());
    }

    #[test]
    fn loop_cd_serving_preserves_prefix_thinking_and_discards_rejected_transitions() {
        use crate::serve::tokenizer::{
            MOCK_INKLING2_CONTENT_TEXT, MOCK_INKLING2_CONTENT_THINKING, MockTokenizer,
        };

        cuda_mock::reset();
        blas_mock::reset();
        let ctx = Context::with_driver(cuda_mock::driver(), 0).unwrap();
        let tmp = TempDir::new("loop-cd-serving");
        let ids = Inkling2TokenIds::resolve(&mut MockTokenizer::inkling2()).unwrap();
        let mut backend = load_mock_backend_with_loop_cd(&ctx, &tmp.0, 4, 3, false, false, true)
            .with_inkling2_token_ids(Some(ids));
        let thinking = MOCK_INKLING2_CONTENT_THINKING;
        let text = MOCK_INKLING2_CONTENT_TEXT;
        let s0 = backend.admit().unwrap();
        cuda_mock::clear_launches();
        backend
            .prefill_chunk(s0, &[33, i64::from(thinking), 34])
            .unwrap();
        assert!(backend.slot_in_thinking[s0.slot_index()]);
        assert!(
            !cuda_mock::launches()
                .iter()
                .any(|l| l.name.starts_with("loop_cd"))
        );

        let retained = backend.retain(s0).unwrap();
        let s1 = backend.fork(retained).unwrap();
        assert!(backend.slot_in_thinking[retained.slot_index()]);
        assert!(backend.slot_in_thinking[s1.slot_index()]);
        let drafts = vec![0, text, thinking];
        let inputs = [(s1, 35, drafts), (s0, i64::from(text), vec![thinking])];
        let verify_reqs = [
            Inkling2StepRequest {
                request: s1,
                token_ids: vec![35, 0, text, thinking],
            },
            Inkling2StepRequest {
                request: s0,
                token_ids: vec![text, thinking],
            },
        ];
        let expected_mask = [false, false, true, false, true, false];
        assert_eq!(
            backend.loop_cd_row_mask(&verify_reqs).unwrap(),
            expected_mask
        );
        cuda_mock::clear_uploads();
        cuda_mock::enable_upload_contents();
        let round = backend
            .run_verify_subbatch(&inputs, &[], &MtpDraftStop::default())
            .unwrap();
        assert!(cuda_mock::upload_contents().contains(&expected_mask.map(u8::from).to_vec()));
        assert_eq!(round[0].accepted, 1);
        assert_eq!(round[1].accepted, 0);
        assert!(backend.slot_in_thinking[s1.slot_index()]);
        assert!(!backend.slot_in_thinking[s0.slot_index()]);

        cuda_mock::clear_launches();
        backend.decode_step(&[(s1, 36)], &[]).unwrap();
        assert!(
            !cuda_mock::launches()
                .iter()
                .any(|l| l.name.starts_with("loop_cd"))
        );
        backend.decode_step(&[(s1, i64::from(text))], &[]).unwrap();
        assert!(
            cuda_mock::launches()
                .iter()
                .any(|l| l.name == "loop_cd_logits_apply_f32_cuda")
        );
        assert!(!backend.slot_in_thinking[s1.slot_index()]);

        backend.release(retained).unwrap();
        let reused = backend.admit().unwrap();
        assert_eq!(reused.slot_index(), retained.slot_index());
        assert!(!backend.slot_in_thinking[reused.slot_index()]);
    }

    #[test]
    fn mock_cuda_prefill_decode_fork_retain_and_release() {
        cuda_mock::reset();
        blas_mock::reset();
        let ctx = Context::with_driver(cuda_mock::driver(), 0).unwrap();
        let tmp = TempDir::new("basic");
        let mut backend = load_mock_backend(&ctx, &tmp.0, 4, 0, false);

        assert_eq!(backend.slots(), 4);
        assert_eq!(backend.draft_count(), 0);

        // Single-request prefill + decode + fork + retain + release.
        let s0 = backend.admit().unwrap();
        let tok0 = backend.prefill_chunk(s0, &[1, 2, 3, 4]).unwrap();
        assert_eq!(backend.executor().committed_position(s0).unwrap(), 3);

        // Retain prefix & fork into sibling slot.
        let retained = backend.retain(s0).unwrap();
        let sibling = backend.fork(retained).unwrap();
        assert_eq!(backend.executor().committed_position(retained).unwrap(), 3);
        assert_eq!(backend.executor().committed_position(sibling).unwrap(), 3);

        // Batched prefill on sibling suffix + batched decode on s0 and sibling.
        let pref = backend
            .prefill_chunks(&[BatchPrefillInput {
                slot: sibling,
                token_ids: &[5, 6],
                next_first: None,
                want_drafts: false,
            }])
            .unwrap();
        assert_eq!(pref.len(), 1);
        assert_eq!(backend.executor().committed_position(sibling).unwrap(), 5);

        // Decode with forced row 0 on s0 (simulating --thinking-budget close).
        let decoded = backend
            .decode_step(
                &[
                    (s0, i64::from(tok0)),
                    (sibling, i64::from(pref[0].next_token)),
                ],
                &[vec![(0, 77)], vec![]],
            )
            .unwrap();
        assert_eq!(decoded[0].0, 77);
        assert_eq!(decoded[0].1, Some(0)); // mock argmax 0 replaced by 77
        assert_eq!(decoded[1].1, None);
        assert_eq!(backend.executor().committed_position(s0).unwrap(), 4);
        assert_eq!(backend.executor().committed_position(sibling).unwrap(), 6);

        backend.release(sibling).unwrap();
        backend.release(retained).unwrap();
        backend.release(s0).unwrap();
        assert_eq!(backend.executor().active_slots(), 0);
    }

    #[test]
    fn mock_cuda_dspark_verify_drains_or_poisons_after_handoff_failure() {
        use cuda_mock::Operation::{EventRecord, StreamSynchronize, StreamWaitEvent};

        for (failure, drafter_sync_fails, executor_sync_fails) in [
            (EventRecord, false, false),
            (EventRecord, true, false),
            (EventRecord, false, true),
            (StreamWaitEvent, false, false),
        ] {
            cuda_mock::reset();
            blas_mock::reset();
            let ctx = Context::with_driver(cuda_mock::driver(), 0).unwrap();
            let tmp = TempDir::new("dspark-verify-event-failure");
            let mut backend = load_mock_backend(&ctx, &tmp.0, 3, 1, false);
            cuda_mock::clear_launches();
            let failed_slot = backend.admit().unwrap();
            let next_slot = backend.admit().unwrap();
            let failed_anchor = backend.prefill_chunk(failed_slot, &[10]).unwrap();
            let next_anchor = backend.prefill_chunk(next_slot, &[11]).unwrap();
            let launches = cuda_mock::launch_streams();
            let draft_stream = launches
                .iter()
                .find(|(name, _)| name == "dspark_ctx_kv_rope_cache_cuda")
                .unwrap()
                .1;
            let target_stream = launches
                .iter()
                .find(|(_, stream)| *stream != draft_stream)
                .unwrap()
                .1;

            cuda_mock::clear_calls();
            cuda_mock::fail_once_on_stream(failure, draft_stream);
            if drafter_sync_fails {
                cuda_mock::fail_once_on_stream(StreamSynchronize, draft_stream);
            }
            if executor_sync_fails {
                cuda_mock::fail_once_on_stream(StreamSynchronize, target_stream);
            }
            // Partial acceptance packs committed taps on the target stream before absorb.
            let forced = [vec![(0, 42)]];
            let error = backend
                .mtp_round(&[(failed_slot, i64::from(failed_anchor), vec![0])], &forced)
                .err()
                .unwrap();
            let failed_call = if failure == EventRecord {
                "cuEventRecord"
            } else {
                "cuStreamWaitEvent"
            };
            assert!(error.message.contains(failed_call), "{}", error.message);
            assert!(
                cuda_mock::calls()
                    .iter()
                    .filter(|&&op| op == StreamSynchronize)
                    .count()
                    >= 2
            );

            cuda_mock::clear_calls();
            if !drafter_sync_fails && !executor_sync_fails {
                let error = backend
                    .mtp_round(&[(failed_slot, i64::from(failed_anchor), vec![0])], &forced)
                    .err()
                    .expect("retired slot was accepted for MTP");
                assert!(error.message.contains("retired"), "{}", error.message);
                let error = backend.fork(failed_slot).unwrap_err();
                assert!(error.message.contains("retired"), "{}", error.message);
                assert!(cuda_mock::calls().is_empty());
            }

            let result =
                backend.mtp_round(&[(next_slot, i64::from(next_anchor), vec![0])], &forced);
            if drafter_sync_fails || executor_sync_fails {
                let error = result.err().unwrap();
                assert!(
                    error.message.contains("DSpark drafter is poisoned"),
                    "{}",
                    error.message
                );
                assert!(cuda_mock::calls().is_empty());
                assert!(
                    backend
                        .decode_step(&[(next_slot, i64::from(next_anchor))], &[])
                        .is_err()
                );
                assert!(cuda_mock::calls().is_empty());
            } else {
                let result = result.unwrap();
                assert_eq!(result[0].emitted, [42]);
                assert_eq!(result[0].next_drafts.len(), 1);
                assert_eq!(
                    backend
                        .drafter()
                        .unwrap()
                        .slot_ctx_len(next_slot.slot_index())
                        .unwrap(),
                    2
                );

                backend.release(failed_slot).unwrap();
                let readmitted = backend.admit().unwrap();
                assert_eq!(readmitted.slot_index(), failed_slot.slot_index());
                let anchor = backend.prefill_chunk(readmitted, &[12]).unwrap();
                let reused = backend
                    .mtp_round(&[(readmitted, i64::from(anchor), vec![0])], &forced)
                    .unwrap();
                assert_eq!(reused[0].emitted, [42]);
                assert_eq!(
                    backend
                        .drafter()
                        .unwrap()
                        .slot_ctx_len(readmitted.slot_index())
                        .unwrap(),
                    2
                );
            }
        }
    }

    #[test]
    fn mock_cuda_dspark_prefill_retires_every_slot_in_failed_absorb() {
        use cuda_mock::Operation::EventRecord;

        cuda_mock::reset();
        blas_mock::reset();
        let ctx = Context::with_driver(cuda_mock::driver(), 0).unwrap();
        let tmp = TempDir::new("dspark-prefill-absorb-failure");
        let mut backend = load_mock_backend(&ctx, &tmp.0, 3, 1, false);
        let healthy = backend.admit().unwrap();
        backend.prefill_chunk(healthy, &[10]).unwrap();
        let draft_stream = cuda_mock::launch_streams()
            .into_iter()
            .find(|(name, _)| name == "dspark_ctx_kv_rope_cache_cuda")
            .unwrap()
            .1;
        let failed = [backend.admit().unwrap(), backend.admit().unwrap()];
        let input = |slot| BatchPrefillInput {
            slot,
            token_ids: &[11],
            next_first: None,
            want_drafts: false,
        };

        cuda_mock::fail_once_on_stream(EventRecord, draft_stream);
        let error = backend.prefill_chunks(&failed.map(input)).err().unwrap();
        assert!(error.message.contains("cuEventRecord"), "{}", error.message);

        cuda_mock::clear_calls();
        for slot in failed {
            for error in [
                backend.prefill_chunk(slot, &[12]).unwrap_err(),
                backend.decode_step(&[(slot, 12)], &[]).unwrap_err(),
                backend.set_sampling(slot, Sampling::GREEDY, 1).unwrap_err(),
                backend.retain(slot).unwrap_err(),
            ] {
                assert_eq!(error.status, 500);
                assert!(error.message.contains("retired"), "{}", error.message);
            }
        }
        let full_chunk = vec![12; backend.executor().options().max_step_tokens];
        let error = backend
            .prefill_chunks(&[
                BatchPrefillInput {
                    token_ids: &full_chunk,
                    ..input(healthy)
                },
                input(failed[0]),
            ])
            .err()
            .unwrap();
        assert!(error.message.contains("retired"), "{}", error.message);
        assert!(cuda_mock::calls().is_empty());
        assert_eq!(backend.executor().committed_position(healthy).unwrap(), 0);
    }

    #[test]
    fn mock_cuda_dspark_backend_releases_poisoned_slot() {
        cuda_mock::reset();
        blas_mock::reset();
        let ctx = Context::with_driver(cuda_mock::driver(), 0).unwrap();
        let tmp = TempDir::new("dspark-poisoned-release");
        let mut backend = load_mock_backend(&ctx, &tmp.0, 1, 1, false);
        let slot = backend.admit().unwrap();
        let idx = slot.slot_index();
        let drafter = backend.drafter.as_mut().unwrap();
        assert!(drafter.is_slot_admitted(idx));
        drafter.poison();

        cuda_mock::clear_calls();
        backend.release(slot).unwrap();
        assert_eq!(backend.executor().active_slots(), 0);
        assert!(!backend.drafter().unwrap().is_slot_admitted(idx));
        assert!(cuda_mock::calls().is_empty());
    }

    #[test]
    fn mock_cuda_dspark_verify_k1_k3_k7_committed_only_absorb_and_rollback() {
        for &k in &[1_usize, 3, 7] {
            cuda_mock::reset();
            blas_mock::reset();
            let ctx = Context::with_driver(cuda_mock::driver(), 0).unwrap();
            let tmp = TempDir::new(&format!("dspark-k{k}"));
            let mut backend = load_mock_backend(&ctx, &tmp.0, 4, k, false);

            assert_eq!(backend.draft_count(), k);
            let s0 = backend.admit().unwrap();
            let s1 = backend.admit().unwrap();
            assert_eq!(
                backend
                    .drafter()
                    .unwrap()
                    .slot_ctx_len(s0.slot_index())
                    .unwrap(),
                0
            );

            // Prefill chunk 1 (mid-prompt) -> absorbs taps, no drafts yet.
            let (t0_mid, d0_mid) = backend
                .prefill_chunk_mtp(s0, &[10, 11, 12], Some(13), false)
                .unwrap();
            assert!(d0_mid.is_empty());
            assert_eq!(backend.executor().committed_position(s0).unwrap(), 2);
            assert_eq!(
                backend
                    .drafter()
                    .unwrap()
                    .slot_ctx_len(s0.slot_index())
                    .unwrap(),
                3
            );
            let _ = t0_mid;

            // Fork s0 into s2 before finishing s0: both target and DSpark ctx_len match!
            let s2 = backend.fork(s0).unwrap();
            assert_eq!(
                backend
                    .drafter()
                    .unwrap()
                    .slot_ctx_len(s2.slot_index())
                    .unwrap(),
                3
            );

            // Finish prefill on s0 and s1 in one flattened prefill_chunks call -> drafts k tokens!
            let pre_out = backend
                .prefill_chunks(&[
                    BatchPrefillInput {
                        slot: s0,
                        token_ids: &[13, 14],
                        next_first: None,
                        want_drafts: true,
                    },
                    BatchPrefillInput {
                        slot: s1,
                        token_ids: &[20, 21, 22, 23],
                        next_first: None,
                        want_drafts: true,
                    },
                ])
                .unwrap();
            assert_eq!(pre_out[0].drafts.len(), k);
            assert_eq!(pre_out[1].drafts.len(), k);
            assert_eq!(
                backend
                    .drafter()
                    .unwrap()
                    .slot_ctx_len(s0.slot_index())
                    .unwrap(),
                5
            );
            assert_eq!(
                backend
                    .drafter()
                    .unwrap()
                    .slot_ctx_len(s1.slot_index())
                    .unwrap(),
                4
            );

            // Verify round with partial rejection on s0 (forced row 0 -> accepted=0, 1 committed row)
            // and full acceptance on s1 (mock argmax == mock draft 0 -> accepted=k, k+1 committed rows).
            use crate::cuda::ffi::mock::{Operation, StreamOp};
            cuda_mock::clear_launches();
            cuda_mock::clear_calls();
            cuda_mock::clear_stream_log();
            let round = backend
                .mtp_round(
                    &[
                        (
                            s0,
                            i64::from(pre_out[0].next_token),
                            pre_out[0].drafts.clone(),
                        ),
                        (
                            s1,
                            i64::from(pre_out[1].next_token),
                            pre_out[1].drafts.clone(),
                        ),
                    ],
                    &[vec![(0, 42)], vec![]],
                )
                .unwrap();

            let calls = cuda_mock::calls();
            assert_eq!(
                calls
                    .iter()
                    .filter(|&&call| call == Operation::EventSynchronize)
                    .count(),
                3 + k,
                "only target verify, target commit, drafter absorb and draft downloads"
            );
            let streams = cuda_mock::launch_streams();
            let stream_for =
                |kernel: &str| streams.iter().find(|(name, _)| name == kernel).unwrap().1;
            let target = stream_for("sconv4_commit_cuda");
            let draft = stream_for("dspark_ctx_kv_rope_cache_cuda");
            let trace = cuda_mock::stream_log();
            let [(wait_stream, event)] = cuda_mock::stream_waits()[..] else {
                panic!("expected one asynchronous tap handoff");
            };
            assert_eq!(wait_stream, draft);
            let recorded = trace
                .iter()
                .position(|op| {
                    *op == StreamOp::Record {
                        stream: target,
                        event,
                    }
                })
                .unwrap();
            let waited = trace
                .iter()
                .position(|op| {
                    *op == StreamOp::Wait {
                        stream: draft,
                        event,
                    }
                })
                .unwrap();
            let absorb = trace
                .iter()
                .position(|op| *op == StreamOp::Launch { stream: draft })
                .unwrap();
            assert!(recorded < waited && waited < absorb);

            // s0 rejected at row 0 -> accepted=0, emitted=[42], committed_pos += 1, DSpark ctx_len += 1 (ZERO KV pollution!)
            assert_eq!(round[0].accepted, 0);
            assert_eq!(round[0].emitted, vec![42]);
            assert_eq!(round[0].replaced, vec![(0, 0)]);
            assert_eq!(round[0].next_drafts.len(), k);
            assert_eq!(backend.executor().committed_position(s0).unwrap(), 5);
            assert_eq!(
                backend
                    .drafter()
                    .unwrap()
                    .slot_ctx_len(s0.slot_index())
                    .unwrap(),
                6
            );

            // s1 accepted all k drafts -> accepted=k, emitted len = k+1, DSpark ctx_len += k+1!
            assert_eq!(round[1].accepted, k);
            assert_eq!(round[1].emitted.len(), k + 1);
            assert_eq!(round[1].next_drafts.len(), k);
            assert_eq!(
                backend.executor().committed_position(s1).unwrap(),
                3 + (k as i64) + 1
            );
            assert_eq!(
                backend
                    .drafter()
                    .unwrap()
                    .slot_ctx_len(s1.slot_index())
                    .unwrap(),
                4 + k + 1
            );

            // Confirm `sconv4_commit_cuda` ran (48 visits x 4 pools = 192 launches) and
            // `dspark_ctx_kv_rope_cache_cuda` absorbed ONLY the committed rows (`1 + (k + 1)`),
            // NEVER the rejected draft rows!
            let launches = cuda_mock::launches();
            let sconv_commits = launches
                .iter()
                .filter(|l| l.name == "sconv4_commit_cuda")
                .count();
            assert_eq!(sconv_commits, 48 * 4);
            let ctx_kv_launches: Vec<_> = launches
                .iter()
                .filter(|l| l.name == "dspark_ctx_kv_rope_cache_cuda")
                .collect();
            assert_eq!(ctx_kv_launches.len(), 3); // 3 DSpark layers
            let expected_committed = (1 + (k + 1)) as u32;
            for l in ctx_kv_launches {
                assert_eq!(
                    l.grid[0], expected_committed,
                    "k={k}: DSpark absorb must process ONLY committed rows ({expected_committed}), never rejected drafts"
                );
            }

            backend.release(s2).unwrap();
            backend.release(s1).unwrap();
            backend.release(s0).unwrap();
            assert_eq!(backend.executor().active_slots(), 0);
        }
    }

    #[test]
    fn mock_cuda_dspark_draft_sampling_and_single_stream_engine() {
        cuda_mock::reset();
        blas_mock::reset();
        let ctx = Context::with_driver(cuda_mock::driver(), 0).unwrap();
        let tmp = TempDir::new("draft-sampling");
        let mut backend = load_mock_backend(&ctx, &tmp.0, 2, 3, false).with_draft_sampling(true);

        let slot = backend.admit().unwrap();
        let sampling = Sampling {
            temperature: 0.8,
            // Mock CUDA zero-fills GPU top-k IDs (`[0, 0, ...]`); `top_k = 1` keeps
            // distinct candidate IDs while exercising full `Proposal` + `verify_dspark_sampled`.
            top_k: 1,
            top_p: 0.95,
            repetition_penalty: 1.05,
            presence_penalty: 0.2,
            frequency_penalty: 0.1,
            seed: 12345,
        };
        backend.set_sampling(slot, sampling, 4).unwrap();
        let (first, drafts) = backend
            .prefill_chunk_mtp(slot, &[1, 2, 3, 4], None, true)
            .unwrap();
        assert_eq!(drafts.len(), 3);
        // Proposals were captured for `--draft-sampling`!
        assert_eq!(backend.slot_proposals[slot.slot_index()].len(), 3);

        // Verify with `--draft-sampling` + forced row 1 -> partial acceptance (accepted = 1, 2 rows committed).
        let out = backend
            .mtp_round(&[(slot, i64::from(first), drafts)], &[vec![(1, 55)]])
            .unwrap();
        assert_eq!(out[0].accepted, 1);
        assert_eq!(out[0].emitted.len(), 2);
        assert_eq!(out[0].emitted[1], 55);
        assert_eq!(
            backend
                .drafter()
                .unwrap()
                .slot_ctx_len(slot.slot_index())
                .unwrap(),
            6
        );

        backend.release(slot).unwrap();

        // With default flags off (`prefill_last_row_logits == false`), intermediate `prefill_chunk_mtp`
        // preserves the computed final-row prediction instead of substituting `0`.
        let greedy_slot = backend.admit().unwrap();
        cuda_mock::queue_download_contents(
            backend.executor().scratch_argmax_address_for_tests(),
            [11_i32, 77_i32]
                .into_iter()
                .flat_map(i32::to_le_bytes)
                .collect(),
        );
        let (mid_tok, mid_drafts) = backend
            .prefill_chunk_mtp(greedy_slot, &[1, 2], Some(3), false)
            .unwrap();
        assert_eq!(mid_tok, 77);
        assert!(mid_drafts.is_empty());
        backend.release(greedy_slot).unwrap();

        // Now wrap the same backend in single-stream `Inkling2Engine` and run `Engine::generate`.
        let mut engine = Inkling2Engine::from_backend(backend, 4, 128);
        let mut emitted = Vec::new();
        let outcome = engine
            .generate(&[1, 2, 3, 4, 5], 6, &[999], &mut |batch| {
                emitted.extend_from_slice(batch);
                true
            })
            .unwrap();
        assert_eq!(outcome, GenerateOutcome::Finished { stop: false });
        assert_eq!(emitted.len(), 6);
        assert_eq!(engine.backend.executor().active_slots(), 0);
    }

    #[test]
    fn shared_startup_preverifies_target_and_dspark_ranges_once_and_dspark_catches_corruption() {
        cuda_mock::reset();
        blas_mock::reset();
        let ctx = Context::with_driver(cuda_mock::driver(), 0).unwrap();
        let tmp = TempDir::new("shared-startup-ik6");
        let kernels_root = tmp.0.join("kernels");
        let ckpt = tmp.0.join("ckpt");
        std::fs::create_dir_all(&ckpt).unwrap();

        let kernel_dirs = inkling2_tests::write_mock_kernel_packs_with_dspark(&kernels_root);
        let target_pkg_bytes = inkling2_tests::build_synthetic_inkling2_package_for_tests(&ckpt);
        let dspark_pkg_bytes = build_synthetic_dspark_ref_package(&ckpt);
        let target_pkg_path = tmp.0.join("target.ref.qep");
        let dspark_pkg_path = tmp.0.join("dspark.ref.qep");
        std::fs::write(&target_pkg_path, &target_pkg_bytes).unwrap();
        std::fs::write(&dspark_pkg_path, &dspark_pkg_bytes).unwrap();

        let vocab_path = tmp.0.join("draft_vocab_64.json");
        let ids_json: Vec<String> = (0..64).map(|i| i.to_string()).collect();
        std::fs::write(&vocab_path, format!("[{}]", ids_json.join(","))).unwrap();

        let mut cfg = EngineConfig::default();
        cfg.rank0_package = Some(target_pkg_path);
        cfg.dspark_package = Some(dspark_pkg_path);
        cfg.dspark_drafts = Some(3);
        cfg.draft_vocab_file = Some(vocab_path);
        cfg.kernels = Some(kernels_root);
        cfg.options.host_dir = Some(ckpt.clone());

        let shared = prepare_inkling2_shared_startup(&cfg, true).unwrap();
        // 2 unique target ranges (`256` & `512`) + 2 unique DSpark ranges (`16` for fuse_weight & `256`).
        assert_eq!(shared.verified_ranges.len(), 4);
        assert_eq!(Arc::strong_count(&shared.verified_ranges), 1);

        // Verify DSparkDrafter::load reuses `shared.verified_ranges` and drops its clone on return.
        let validated_dspark = ExecutionPackage::parse(&dspark_pkg_bytes)
            .unwrap()
            .validate()
            .unwrap();
        let dspark_dirs = DSparkKernelDirs {
            attn_dir: kernel_dirs.inkling_attn_cuda.clone(),
            ops_dir: kernel_dirs.inkling_ops_cuda.clone(),
        };
        let drafter = DSparkDrafter::load(
            &ctx,
            &validated_dspark,
            &dspark_dirs,
            DSparkUnembed {
                host_bf16: &shared.unembed_host_for_pruned,
                shared_device: None,
            },
            DSparkOptions {
                max_slots: 2,
                max_context: 128,
                max_batch: 2,
                max_drafts: 3,
                draft_vocab: shared.draft_vocab.clone(),
                host_tensors: shared.dspark_host_tensors.clone(),
                verified_ranges: Some(Arc::clone(&shared.verified_ranges)),
                precomputed_fold: shared.precomputed_fold.clone(),
                max_absorb_tokens: 64,
                cublas_workspace_bytes: 1 << 20,
                defer_page_cache_drop: true,
                mock_cublas: true,
                ..DSparkOptions::default()
            },
        )
        .unwrap();
        assert!(drafter.options().verified_ranges.is_none());
        assert_eq!(Arc::strong_count(&shared.verified_ranges), 1);
        drop(drafter);
        shared.drop_device_only_page_cache();

        // Corrupting `mtp.safetensors` by 1 bit causes standalone DSparkDrafter auto-preverify
        // to reject with `PackageError::HashMismatch("fuse_weight")` (first DSpark tensor).
        let mtp_path = ckpt.join("mtp.safetensors");
        let mut mtp_bytes = std::fs::read(&mtp_path).unwrap();
        mtp_bytes[0] ^= 0x01;
        std::fs::write(&mtp_path, &mtp_bytes).unwrap();
        let bad_dspark_ht =
            open_package_host_tensors(validated_dspark.manifest(), Some(&ckpt)).unwrap();
        let err = match DSparkDrafter::load(
            &ctx,
            &validated_dspark,
            &dspark_dirs,
            DSparkUnembed {
                host_bf16: &shared.unembed_host_for_pruned,
                shared_device: None,
            },
            DSparkOptions {
                max_slots: 2,
                max_context: 128,
                max_batch: 2,
                max_drafts: 3,
                draft_vocab: shared.draft_vocab.clone(),
                host_tensors: bad_dspark_ht,
                precomputed_fold: shared.precomputed_fold.clone(),
                max_absorb_tokens: 64,
                cublas_workspace_bytes: 1 << 20,
                mock_cublas: true,
                ..DSparkOptions::default()
            },
        ) {
            Ok(_) => panic!("expected HashMismatch on corrupted mtp.safetensors"),
            Err(err) => err,
        };
        assert!(
            matches!(
                err,
                ExecutorError::Package(crate::execution_package::PackageError::HashMismatch(ref name))
                    if name == "fuse_weight"
            ),
            "expected HashMismatch(fuse_weight), got {err:?}"
        );
    }

    /// Builds a synthetic DSpark package with one inline embedded tensor (`fuse_weight`) and
    /// external references for the remaining 53 tensors, plus a configurable SWA window.
    fn build_synthetic_dspark_embedded_package(
        checkpoint_dir: &Path,
        swa_window: usize,
    ) -> Vec<u8> {
        const SHARD: &str = "mtp.safetensors";
        let shard_data = vec![0_u8; 4096];
        std::fs::write(checkpoint_dir.join(SHARD), &shard_data).unwrap();
        let range_256_sha = sha256(&shard_data[..256]).hex();

        let h = DSPARK_HIDDEN_SIZE as u64;
        let q = (DSPARK_NUM_HEADS * DSPARK_HEAD_DIM) as u64;
        let kv = (DSPARK_NUM_KV_HEADS * DSPARK_HEAD_DIM) as u64;
        let inter = DSPARK_INTERMEDIATE_SIZE as u64;
        let hd = DSPARK_HEAD_DIM as u64;
        let rank = DSPARK_MARKOV_RANK as u64;
        let rnn_out = 3 * rank;
        let rnn_in = 2 * rank + 2 * h;

        let fuse_payload = vec![0_u8; (DSPARK_NUM_LAYERS + 1) * DSPARK_NUM_TAPS * 2];
        let fuse_sha = sha256(&fuse_payload).hex();

        let mut dev_tensors: Vec<(String, Vec<u64>)> = Vec::with_capacity(53);
        dev_tensors.push(("mask_embed".to_owned(), vec![h]));
        dev_tensors.push(("norm.weight".to_owned(), vec![h]));
        for l in 0..DSPARK_NUM_LAYERS {
            let p = format!("layers.{l}");
            dev_tensors.push((format!("{p}.dflare_norm.weight"), vec![h]));
            dev_tensors.push((format!("{p}.input_layernorm.weight"), vec![h]));
            dev_tensors.push((format!("{p}.post_attention_layernorm.weight"), vec![h]));
            dev_tensors.push((format!("{p}.self_attn.q_proj.weight"), vec![q, h]));
            dev_tensors.push((format!("{p}.self_attn.k_proj.weight"), vec![kv, h]));
            dev_tensors.push((format!("{p}.self_attn.v_proj.weight"), vec![kv, h]));
            dev_tensors.push((format!("{p}.self_attn.k_proj_ctx.weight"), vec![kv, h]));
            dev_tensors.push((format!("{p}.self_attn.v_proj_ctx.weight"), vec![kv, h]));
            dev_tensors.push((format!("{p}.self_attn.o_proj.weight"), vec![h, q]));
            dev_tensors.push((format!("{p}.self_attn.q_norm.weight"), vec![hd]));
            dev_tensors.push((format!("{p}.self_attn.k_norm.weight"), vec![hd]));
            dev_tensors.push((format!("{p}.self_attn.k_norm_ctx.weight"), vec![hd]));
            dev_tensors.push((format!("{p}.mlp.gate_proj.weight"), vec![inter, h]));
            dev_tensors.push((format!("{p}.mlp.up_proj.weight"), vec![inter, h]));
            dev_tensors.push((format!("{p}.mlp.down_proj.weight"), vec![h, inter]));
        }
        dev_tensors.push(("markov_head.dflare_norm.weight".to_owned(), vec![h]));
        dev_tensors.push((
            "markov_head.markov_w1.weight".to_owned(),
            vec![DSPARK_VOCAB_SIZE as u64, rank],
        ));
        dev_tensors.push((
            "markov_head.rnn_proj.weight".to_owned(),
            vec![rnn_out, rnn_in],
        ));
        dev_tensors.push(("markov_head.rnn_proj.bias".to_owned(), vec![rnn_out]));
        dev_tensors.push(("markov_head.hidden_out.weight".to_owned(), vec![h, rank]));
        dev_tensors.push(("markov_head.hidden_out.bias".to_owned(), vec![h]));
        assert_eq!(dev_tensors.len(), 53);

        let zero_sha = "0".repeat(64);
        let mut fuse_offset = 0_u64;
        let mut file_bytes = 0_u64;
        let header = loop {
            let mut lines = vec![
                FORMAT_VERSION_V3.to_owned(),
                "model thinkingmachines/Inkling-2-Mini".to_owned(),
                format!("config_sha256 {zero_sha}"),
                format!("checkpoint {SHARD} {}", sha256(&shard_data).hex()),
                format!("kernel inkling2-dspark synthetic {zero_sha}"),
                "exporter export_inkling2.py v3".to_owned(),
                format!(
                    "shape inkling2_dspark layers {DSPARK_NUM_LAYERS} block {DSPARK_BLOCK_SIZE} batch 1..32"
                ),
                format!("alignment {TENSOR_ALIGNMENT}"),
                format!("file_bytes {file_bytes}"),
                format!(
                    "state dspark_swa_key bf16 2,{swa_window},{DSPARK_NUM_KV_HEADS},{DSPARK_HEAD_DIM} row-major"
                ),
                format!(
                    "state dspark_swa_value bf16 2,{swa_window},{DSPARK_NUM_KV_HEADS},{DSPARK_HEAD_DIM} row-major"
                ),
                format!(
                    "state dspark_global_key bf16 1,1048576,{DSPARK_NUM_KV_HEADS},{DSPARK_HEAD_DIM} row-major"
                ),
                format!(
                    "state dspark_global_value bf16 1,1048576,{DSPARK_NUM_KV_HEADS},{DSPARK_HEAD_DIM} row-major"
                ),
                "state position i64 1 row-major".to_owned(),
                "tolerance layer_output 0.02 0.02".to_owned(),
                "tolerance logits 0.05 0.05".to_owned(),
                "tensor_count 1".to_owned(),
                format!(
                    "tensor fuse_weight bf16 {},{} row-major {fuse_offset} {} {fuse_sha}",
                    DSPARK_NUM_LAYERS + 1,
                    DSPARK_NUM_TAPS,
                    fuse_payload.len(),
                ),
            ];
            for (name, shape) in &dev_tensors {
                let shape_s = shape
                    .iter()
                    .map(u64::to_string)
                    .collect::<Vec<_>>()
                    .join(",");
                let total_bytes: u64 = shape.iter().product::<u64>() * 2;
                let zero_tail = total_bytes - 256;
                lines.push(format!(
                    "device_tensor {name} bf16 {shape_s} row-major 1 {zero_tail}"
                ));
                lines.push(format!("device_range {name} {SHARD} 0 256 {range_256_sha}"));
            }
            lines.push("provenance fuse_weight copy fuse_weight".to_owned());
            for (name, _) in &dev_tensors {
                lines.push(format!("provenance {name} host-copy {name}"));
            }
            lines.push("end".to_owned());
            let mut text = lines.join("\n");
            text.push('\n');
            let next_off = (text.len() as u64).next_multiple_of(TENSOR_ALIGNMENT);
            let next_total = next_off + fuse_payload.len() as u64;
            if next_off == fuse_offset && next_total == file_bytes {
                break text;
            }
            fuse_offset = next_off;
            file_bytes = next_total;
        };

        let mut bytes = vec![0_u8; file_bytes as usize];
        bytes[..header.len()].copy_from_slice(header.as_bytes());
        bytes[fuse_offset as usize..fuse_offset as usize + fuse_payload.len()]
            .copy_from_slice(&fuse_payload);
        bytes
    }

    #[test]
    fn mock_cuda_target_event_record_error_recovers_or_marks_unhealthy() {
        use cuda_mock::Operation::{EventRecord, StreamSynchronize};

        cuda_mock::reset();
        blas_mock::reset();
        let ctx = Context::with_driver(cuda_mock::driver(), 0).unwrap();
        let tmp = TempDir::new("target-event-record-recovery");
        let backend = load_mock_backend(&ctx, &tmp.0, 2, 0, false);
        let mut engine = Inkling2Engine::from_backend(backend, 16, 128);

        // Inject one cuEventRecord failure during target generate; staging must be drained so
        // two subsequent independent 1-token requests both succeed cleanly.
        cuda_mock::fail_once(EventRecord);
        let mut emitted = Vec::new();
        let err = engine
            .generate(&[10], 1, &[999], &mut |batch| {
                emitted.extend_from_slice(batch);
                true
            })
            .unwrap_err();
        assert!(err.message.contains("cuEventRecord"), "{}", err.message);
        assert!(emitted.is_empty());
        assert!(engine.backend.executor().is_healthy());
        assert_eq!(engine.backend.executor().active_slots(), 0);

        for prompt in [&[20_i64][..], &[30_i64][..]] {
            let mut out = Vec::new();
            let outcome = engine
                .generate(prompt, 1, &[999], &mut |batch| {
                    out.extend_from_slice(batch);
                    true
                })
                .unwrap();
            assert_eq!(outcome, GenerateOutcome::Finished { stop: false });
            assert_eq!(out.len(), 1);
            assert_eq!(engine.backend.executor().active_slots(), 0);
        }

        // Inject an unrecoverable cleanup failure (EventRecord + StreamSynchronize):
        // executor must be marked unhealthy and reject subsequent requests with zero CUDA calls.
        cuda_mock::fail_once(EventRecord);
        cuda_mock::fail_once(StreamSynchronize);
        let err = engine
            .generate(&[40], 1, &[999], &mut |_| true)
            .unwrap_err();
        assert!(err.message.contains("cuEventRecord"), "{}", err.message);
        assert!(!engine.backend.executor().is_healthy());
        assert_eq!(engine.backend.executor().active_slots(), 0);

        cuda_mock::clear_calls();
        let err = engine
            .generate(&[41], 1, &[999], &mut |_| true)
            .unwrap_err();
        assert_eq!(err.status, 500);
        assert!(err.message.contains("unhealthy"), "{}", err.message);
        assert!(cuda_mock::calls().is_empty());
    }

    #[test]
    fn incompatible_target_max_spec_rejected_at_shared_startup_and_direct_backend_construction() {
        cuda_mock::reset();
        blas_mock::reset();
        let ctx = Context::with_driver(cuda_mock::driver(), 0).unwrap();
        let tmp = TempDir::new("max-spec-validation");
        let kernels_root = tmp.0.join("kernels");
        let ckpt = tmp.0.join("ckpt");
        std::fs::create_dir_all(&ckpt).unwrap();

        let kernel_dirs = inkling2_tests::write_mock_kernel_packs_with_dspark(&kernels_root);
        let target_spec1_bytes =
            inkling2_tests::build_synthetic_inkling2_package_with_spec_for_tests(&ckpt, 1);
        let dspark_pkg_bytes = build_synthetic_dspark_ref_package(&ckpt);
        let target_pkg_path = tmp.0.join("target.spec1.qep");
        let dspark_pkg_path = tmp.0.join("dspark.ref.qep");
        std::fs::write(&target_pkg_path, &target_spec1_bytes).unwrap();
        std::fs::write(&dspark_pkg_path, &dspark_pkg_bytes).unwrap();

        let vocab_path = tmp.0.join("draft_vocab_64.json");
        let ids_json: Vec<String> = (0..64).map(|i| i.to_string()).collect();
        std::fs::write(&vocab_path, format!("[{}]", ids_json.join(","))).unwrap();

        // 1. Shared startup preparation rejects dspark_drafts=3 against target max_spec=1.
        let mut cfg = EngineConfig::default();
        cfg.rank0_package = Some(target_pkg_path);
        cfg.dspark_package = Some(dspark_pkg_path);
        cfg.dspark_drafts = Some(3);
        cfg.draft_vocab_file = Some(vocab_path);
        cfg.kernels = Some(kernels_root);
        cfg.options.host_dir = Some(ckpt.clone());

        let err = prepare_inkling2_shared_startup(&cfg, true)
            .err()
            .expect("dspark_drafts=3 must be rejected against max_spec=1 target");
        assert!(
            err.to_string().contains("max_spec=1") && err.to_string().contains("draft_count=3"),
            "unexpected error: {err}"
        );

        // Compatible dspark_drafts=1 passes shared startup.
        cfg.dspark_drafts = Some(1);
        let _shared_ok = prepare_inkling2_shared_startup(&cfg, true).unwrap();

        // 2. Direct Inkling2BatchBackend::new rejects draft_count=3 against max_spec=1 target.
        let validated_target = ExecutionPackage::parse(&target_spec1_bytes)
            .unwrap()
            .validate()
            .unwrap();
        let target_host =
            open_package_host_tensors(validated_target.manifest(), Some(&ckpt)).unwrap();
        let validated_dspark = ExecutionPackage::parse(&dspark_pkg_bytes)
            .unwrap()
            .validate()
            .unwrap();
        let dspark_host =
            open_package_host_tensors(validated_dspark.manifest(), Some(&ckpt)).unwrap();
        let unembed_host =
            read_unembed_host_bf16(&validated_target, target_host.as_deref()).unwrap();
        let vocab = Arc::new(DraftVocab::new((0..64).collect()).unwrap());
        let dspark_dirs = DSparkKernelDirs {
            attn_dir: kernel_dirs.inkling_attn_cuda.clone(),
            ops_dir: kernel_dirs.inkling_ops_cuda.clone(),
        };

        let make_pair = |max_drafts: usize| {
            let executor = Inkling2Executor::load(
                &ctx,
                &validated_target,
                &kernel_dirs,
                Inkling2ExecutorOptions {
                    max_slots: 2,
                    max_context: 128,
                    max_step_tokens: 64,
                    capture_dspark_taps: true,
                    host_dir: Some(ckpt.clone()),
                    host_tensors: target_host.clone(),
                    use_mock_blas: true,
                    ..Inkling2ExecutorOptions::default()
                },
            )
            .unwrap();
            let drafter = DSparkDrafter::load(
                &ctx,
                &validated_dspark,
                &dspark_dirs,
                DSparkUnembed {
                    host_bf16: &unembed_host,
                    shared_device: None,
                },
                DSparkOptions {
                    max_slots: 2,
                    max_context: 128,
                    max_batch: 2,
                    max_drafts,
                    draft_vocab: Some(Arc::clone(&vocab)),
                    host_tensors: dspark_host.clone(),
                    max_absorb_tokens: 64,
                    cublas_workspace_bytes: 1 << 20,
                    mock_cublas: true,
                    ..DSparkOptions::default()
                },
            )
            .unwrap();
            (executor, drafter)
        };

        let (executor, drafter) = make_pair(3);
        let err = Inkling2BatchBackend::new(executor, Some(drafter), 3)
            .err()
            .expect("direct Inkling2BatchBackend::new must reject draft_count=3 on max_spec=1");
        assert!(
            err.to_string().contains("max_spec=1") && err.to_string().contains("draft_count=3"),
            "unexpected error: {err}"
        );

        let (executor, drafter) = make_pair(1);
        let backend = Inkling2BatchBackend::new(executor, Some(drafter), 1).unwrap();
        assert_eq!(backend.draft_count(), 1);
    }

    #[test]
    fn shared_startup_rejects_unsupported_mini_window_and_tap_visits() {
        cuda_mock::reset();
        blas_mock::reset();
        let tmp = TempDir::new("shared-startup-mini-settings");
        let kernels_root = tmp.0.join("kernels");
        let ckpt = tmp.0.join("ckpt");
        std::fs::create_dir_all(&ckpt).unwrap();

        let _kernel_dirs = inkling2_tests::write_mock_kernel_packs_with_dspark(&kernels_root);
        let target_pkg_bytes = inkling2_tests::build_synthetic_inkling2_package_for_tests(&ckpt);
        let bad_dspark_window = build_synthetic_dspark_embedded_package(&ckpt, 512);
        let good_dspark = build_synthetic_dspark_embedded_package(&ckpt, DSPARK_SLIDING_WINDOW);
        let target_pkg_path = tmp.0.join("target.qep");
        let bad_dspark_path = tmp.0.join("dspark.win512.qep");
        let good_dspark_path = tmp.0.join("dspark.good.qep");
        std::fs::write(&target_pkg_path, &target_pkg_bytes).unwrap();
        std::fs::write(&bad_dspark_path, &bad_dspark_window).unwrap();
        std::fs::write(&good_dspark_path, &good_dspark).unwrap();

        let vocab_path = tmp.0.join("draft_vocab_64.json");
        let ids_json: Vec<String> = (0..64).map(|i| i.to_string()).collect();
        std::fs::write(&vocab_path, format!("[{}]", ids_json.join(","))).unwrap();

        let mut cfg = EngineConfig::default();
        cfg.rank0_package = Some(target_pkg_path);
        cfg.dspark_package = Some(bad_dspark_path);
        cfg.dspark_drafts = Some(2);
        cfg.draft_vocab_file = Some(vocab_path);
        cfg.kernels = Some(kernels_root);
        cfg.options.host_dir = Some(ckpt.clone());

        let err = prepare_inkling2_shared_startup(&cfg, true)
            .err()
            .expect("non-1024 DSpark SWA state must be rejected");
        assert!(err.to_string().contains("512"), "{err}");

        cfg.dspark_package = Some(good_dspark_path);
        std::fs::write(
            ckpt.join("config.json"),
            r#"{
                "text_config": {"sliding_window_size": 1024},
                "mtp_config": {
                    "sliding_window_size": 1024,
                    "local_layer_ids": [0, 2],
                    "target_layer_ids": [4, 22, 40, 48]
                }
            }"#,
        )
        .unwrap();
        let err = prepare_inkling2_shared_startup(&cfg, true)
            .err()
            .expect("non-default tap visits in config.json must be rejected");
        assert!(err.to_string().contains("target_layer_ids"), "{err}");
    }

    #[test]
    fn shared_startup_hashes_embedded_weights_once_across_replicas_and_catches_tampering() {
        cuda_mock::reset();
        blas_mock::reset();
        let ctx0 = Context::with_driver(cuda_mock::driver(), 0).unwrap();
        let ctx1 = Context::with_driver(cuda_mock::driver(), 0).unwrap();
        let tmp = TempDir::new("shared-startup-single-hash");
        let kernels_root = tmp.0.join("kernels");
        let ckpt = tmp.0.join("ckpt");
        std::fs::create_dir_all(&ckpt).unwrap();

        let _kernel_dirs = inkling2_tests::write_mock_kernel_packs_with_dspark(&kernels_root);
        let target_pkg_bytes = inkling2_tests::build_synthetic_inkling2_package_for_tests(&ckpt);
        let dspark_pkg_bytes =
            build_synthetic_dspark_embedded_package(&ckpt, DSPARK_SLIDING_WINDOW);
        let target_pkg_path = tmp.0.join("target.emb.qep");
        let dspark_pkg_path = tmp.0.join("dspark.emb.qep");
        std::fs::write(&target_pkg_path, &target_pkg_bytes).unwrap();
        std::fs::write(&dspark_pkg_path, &dspark_pkg_bytes).unwrap();

        let vocab_path = tmp.0.join("draft_vocab_64.json");
        let ids_json: Vec<String> = (0..64).map(|i| i.to_string()).collect();
        std::fs::write(&vocab_path, format!("[{}]", ids_json.join(","))).unwrap();

        let mut cfg = EngineConfig::default();
        cfg.rank0_package = Some(target_pkg_path.clone());
        cfg.dspark_package = Some(dspark_pkg_path.clone());
        cfg.dspark_drafts = Some(2);
        cfg.draft_vocab_file = Some(vocab_path);
        cfg.kernels = Some(kernels_root);
        cfg.options.host_dir = Some(ckpt.clone());
        cfg.options.max_context = Some(128);
        cfg.prefill_chunk = 64;

        EMBEDDED_PACKAGE_VALIDATIONS.with(|count| count.set(0));
        let shared = prepare_inkling2_shared_startup(&cfg, true).unwrap();
        assert_eq!(
            EMBEDDED_PACKAGE_VALIDATIONS.with(|count| count.get()),
            2,
            "shared startup must validate target and dspark embedded payloads exactly once"
        );
        assert!(
            !shared
                .target_package
                .validated()
                .manifest()
                .tensors
                .is_empty()
        );
        assert!(
            !shared
                .dspark_package
                .as_ref()
                .unwrap()
                .validated()
                .manifest()
                .tensors
                .is_empty()
        );

        // Load two replicas from the shared validated mappings: zero additional embedded hashes.
        let (exec0, draft0) =
            load_inkling2_replica_on_context(&ctx0, &cfg, &shared, 0, 2, false, true, true)
                .unwrap();
        let (exec1, draft1) =
            load_inkling2_replica_on_context(&ctx1, &cfg, &shared, 1, 2, false, true, true)
                .unwrap();
        assert_eq!(
            EMBEDDED_PACKAGE_VALIDATIONS.with(|count| count.get()),
            2,
            "replica loads must reuse shared validated mappings without rehashing embedded weights"
        );
        assert!(draft0.is_some() && draft1.is_some());
        drop((exec0, draft0, exec1, draft1));
        shared.drop_device_only_page_cache();

        // Tampering 1 byte of an inline embedded tensor in the target package must still be caught.
        let mut tampered_target = target_pkg_bytes.clone();
        let last = tampered_target.len() - 1;
        tampered_target[last] ^= 0x01;
        std::fs::write(&target_pkg_path, &tampered_target).unwrap();
        let err = prepare_inkling2_shared_startup(&cfg, true)
            .err()
            .expect("tampered embedded target payload must fail SHA-256 verification");
        assert!(
            err.to_string().contains("SHA-256") || err.to_string().contains("mismatch"),
            "{err}"
        );

        // Restore target and tamper 1 byte of the inline embedded tensor in the DSpark package.
        std::fs::write(&target_pkg_path, &target_pkg_bytes).unwrap();
        let mut tampered_dspark = dspark_pkg_bytes.clone();
        let last = tampered_dspark.len() - 1;
        tampered_dspark[last] ^= 0x01;
        std::fs::write(&dspark_pkg_path, &tampered_dspark).unwrap();
        let err = prepare_inkling2_shared_startup(&cfg, true)
            .err()
            .expect("tampered embedded DSpark payload must fail SHA-256 verification");
        assert!(
            err.to_string().contains("fuse_weight"),
            "expected fuse_weight hash mismatch, got {err}"
        );
    }

    #[test]
    fn inkling2_serial_prefill_aborts_after_chunk_one_and_releases_slot() {
        cuda_mock::reset();
        blas_mock::reset();
        let ctx = Context::with_driver(cuda_mock::driver(), 0).unwrap();
        let tmp = TempDir::new("inkling2-prefill-cancel");
        let backend = load_mock_backend(&ctx, &tmp.0, 1, 0, true);
        let mut engine = Inkling2Engine::from_backend(backend, 2, 128);

        // Measure launches for a single 2-token prefill chunk baseline.
        let mut baseline_emitted = Vec::new();
        cuda_mock::clear_launches();
        let base_outcome = engine
            .generate(&[1, 2], 1, &[999], &mut |tokens| {
                baseline_emitted.extend_from_slice(tokens);
                true
            })
            .unwrap();
        assert_eq!(base_outcome, GenerateOutcome::Finished { stop: false });
        let single_chunk_launches = cuda_mock::launches().len();
        assert!(single_chunk_launches > 0);
        assert_eq!(engine.backend.executor().active_slots(), 0);

        // Now run a 10-token prompt (5 chunks of 2 tokens) where client disconnects
        // right after chunk 1 completes.
        // `should_abort` is consulted: (1) before admit, (2) before chunk 0, (3) after chunk 0.
        let mut checks = 0usize;
        let mut aborted_emitted = Vec::new();
        cuda_mock::clear_launches();
        let outcome = engine
            .generate_with_cancel(
                &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
                4,
                &[999],
                &mut |tokens| {
                    aborted_emitted.extend_from_slice(tokens);
                    true
                },
                &mut || {
                    checks += 1;
                    // Allow pre-admit (1) and chunk-0 entry (2); abort immediately after chunk 0 (3).
                    checks >= 3
                },
            )
            .unwrap();
        assert_eq!(outcome, GenerateOutcome::Aborted);
        assert!(
            aborted_emitted.is_empty(),
            "aborted prefill must emit zero tokens"
        );
        assert_eq!(
            engine.backend.executor().active_slots(),
            0,
            "aborted prefill must release its Inkling-2 executor slot"
        );
        let aborted_launches = cuda_mock::launches().len();
        assert!(
            aborted_launches <= single_chunk_launches,
            "aborted 5-chunk prefill must run at most 1 chunk ({aborted_launches} <= {single_chunk_launches})"
        );

        // A queued follow-up request runs cleanly on the freed slot.
        let mut next_emitted = Vec::new();
        let next_outcome = engine
            .generate(&[1, 2, 3, 4], 2, &[999], &mut |tokens| {
                next_emitted.extend_from_slice(tokens);
                true
            })
            .unwrap();
        assert_eq!(next_outcome, GenerateOutcome::Finished { stop: false });
        assert_eq!(next_emitted.len(), 2);
        assert_eq!(engine.backend.executor().active_slots(), 0);
    }
}
