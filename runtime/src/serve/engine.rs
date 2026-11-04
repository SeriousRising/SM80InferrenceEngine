//! Shared native-engine setup and the generation loop used by
//! `sm80-generate` (setup only; it keeps its reporting loop) and
//! `sm80-serve` (setup + [`NativeEngine`]). Contexts are leaked to
//! `'static`: both binaries load the engine once for the process
//! lifetime, and the executors borrow their CUDA contexts.

use std::error::Error;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde_json::Value;

use crate::cuda::Context;
use crate::execution_package::ExecutionPackage;
use crate::executor::generate::{
    BatchedGenerator, BatchedRequest, PeerAccess, PpPayloadMode, PpPeerRequest, TwoRankGenerator,
};
use crate::executor::mtp::{MAX_DRAFTS, MtpDrafter, draft_next_round_with_hook};
use crate::executor::{
    DEFAULT_MAX_CONTEXT, DraftHead, DraftVocab, ExecutorOptions, GdnKernels, GemmBackend,
    GemmFamily, HcKernels, Layer0Executor, MAX_STEP_TOKENS, MoeBackend, W8A16_LM_HEAD_BYTES,
    W8a16Backend, open_host_tensors,
};

use super::openai::ApiError;
use super::tokenizer::{DEFAULT_READ_TIMEOUT, TokenizerCommand};

/// Every engine flag shared by `sm80-generate` and `sm80-serve`.
#[derive(Clone)]
pub struct EngineConfig {
    pub rank0_package: Option<PathBuf>,
    pub rank1_package: Option<PathBuf>,
    pub mtp_package: Option<PathBuf>,
    pub mtp: usize,
    pub draft_vocab_file: Option<PathBuf>,
    pub draft_vocab_size: Option<usize>,
    pub pp_peer: PpPeerRequest,
    pub phase_timing: bool,
    pub prefill_chunk: usize,
    pub pp_overlap_prefill: bool,
    pub kernels: Option<PathBuf>,
    pub device0: i32,
    pub device1: i32,
    pub eos_id: Option<i64>,
    pub python: PathBuf,
    pub tokenizer_helper: PathBuf,
    pub tokenizer_command: Option<PathBuf>,
    pub tokenizer_timeout: std::time::Duration,
    pub options: ExecutorOptions,
    gemm: String,
    cublaslt: Option<PathBuf>,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            rank0_package: None,
            rank1_package: None,
            mtp_package: None,
            mtp: 0,
            draft_vocab_file: None,
            draft_vocab_size: None,
            pp_peer: PpPeerRequest::Auto,
            phase_timing: false,
            prefill_chunk: 5,
            pp_overlap_prefill: false,
            kernels: None,
            device0: 0,
            device1: 1,
            eos_id: None,
            python: PathBuf::from("python3"),
            tokenizer_helper: PathBuf::from("../tools/tokenize_prompt.py"),
            tokenizer_command: None,
            tokenizer_timeout: DEFAULT_READ_TIMEOUT,
            options: ExecutorOptions::default(),
            gemm: "triton".to_owned(),
            cublaslt: None,
        }
    }
}

pub const ENGINE_USAGE: &str = "\
 --rank0-package FILE.qep --rank1-package FILE.qep --kernels DIR --qsa-kernels DIR --checkpoint-dir DIR\n\
 --device0 N --device1 N       CUDA ordinals (defaults 0 and 1)\n\
 --eos-id N                   override checkpoint text_config.eos_token_id\n\
 --python PATH --tokenizer-helper PATH | --tokenizer-command PATH\n\
 --tokenizer-timeout-secs N   tokenizer helper reply deadline before kill+respawn (default 30)\n\
 --gemm triton|cublas --cublaslt LIBRARY --w8a16-tuning TABLE.json\n\
 --hc-kernels legacy|fused-elementwise|fused-exact  HC elementwise path (default legacy; projections unchanged; fused-exact to M=80, fused-elementwise M<=5)\n\
 --gdn-kernels legacy|fused-exact|chunk-prefill  GDN kernels: exact fusion at M<=5, or chunked WY recurrence for prefill chunks >5 (default legacy)\n\
 --gemm-triton-ops LIST       BF16 GEMM families on Triton under --gemm cublas (hc,router,shared,qsa,gdn,ple,final,all)\n\
 --moe-tuning TABLE.json --cuda-graph --max-context N\n\
 --moe-backend triton|marlin|marlin-hybrid --marlin-kernels DIR  routed experts (default triton; hybrid: Marlin M>=2, Triton M==1, both layouts resident)\n\
 --w8a16-backend triton|marlin --marlin-dense-kernels DIR  int8 qkvz/draft head on dense Marlin in <=16-row calls (default triton)\n\
 --mtp N --mtp-package FILE.qep  MTP speculative decoding with N drafts (1..=4, default off; docs/mtp.md)\n\
 --draft-head bf16|w8a16       draft lm_head format (default bf16; verify always BF16)\n\
 --draft-vocab FILE.json      pruned draft vocabulary: JSON list of token ids, most frequent first (requires --draft-head w8a16; verify stays full BF16)\n\
 --draft-vocab-size N         keep only the first N ids of --draft-vocab (default: the whole file)\n\
 --kernel-timing              per-kernel GPU times (eager only; refuses --cuda-graph)\n\
 --pp-peer auto|on|off        PP payload path (default auto: cuMemcpyPeerAsync when the probe passes, else pinned host)\n\
 --phase-timing               per-round wall-clock phase breakdown (no extra syncs)\n\
 --prefill-chunk N            prompt tokens per step, 1..=80 (default 5; decode/MTP stays at 5)\n\
 --pp-overlap-prefill          overlap rank 0 chunk N+1 with rank 1 + drafter chunk N (opt-in)\n\
 --shared-int8                shared expert via load-time int8 W8A16 GEMV copies at M<=5 (opt-in; docs/kernels-moe.md)";

impl EngineConfig {
    /// Consumes one engine flag (and its value, if any) from `args`.
    /// Returns false when `argument` is not an engine flag so the caller
    /// can handle its own flags.
    pub fn apply(
        &mut self,
        argument: &str,
        args: &mut impl Iterator<Item = String>,
    ) -> Result<bool, String> {
        match argument {
            "--cuda-graph" => self.options.cuda_graph = true,
            "--kernel-timing" => self.options.kernel_timing = true,
            "--phase-timing" => self.phase_timing = true,
            "--pp-overlap-prefill" => self.pp_overlap_prefill = true,
            "--shared-int8" => self.options.shared_int8 = true,
            "--rank0-package"
            | "--rank1-package"
            | "--mtp-package"
            | "--pp-peer"
            | "--prefill-chunk"
            | "--mtp"
            | "--draft-head"
            | "--draft-vocab"
            | "--draft-vocab-size"
            | "--kernels"
            | "--device0"
            | "--device1"
            | "--eos-id"
            | "--python"
            | "--tokenizer-helper"
            | "--tokenizer-command"
            | "--tokenizer-timeout-secs"
            | "--gemm"
            | "--hc-kernels"
            | "--gdn-kernels"
            | "--gemm-triton-ops"
            | "--cublaslt"
            | "--w8a16-tuning"
            | "--moe-tuning"
            | "--moe-backend"
            | "--marlin-kernels"
            | "--w8a16-backend"
            | "--marlin-dense-kernels"
            | "--checkpoint-dir"
            | "--ple-dir"
            | "--qsa-kernels"
            | "--max-context" => {
                let value = args
                    .next()
                    .ok_or_else(|| format!("missing value for {argument}"))?;
                self.apply_value(argument, value)?;
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    fn apply_value(&mut self, argument: &str, value: String) -> Result<(), String> {
        match argument {
            "--rank0-package" => self.rank0_package = Some(PathBuf::from(value)),
            "--rank1-package" => self.rank1_package = Some(PathBuf::from(value)),
            "--mtp-package" => self.mtp_package = Some(PathBuf::from(value)),
            "--pp-peer" => {
                self.pp_peer = match value.as_str() {
                    "auto" => PpPeerRequest::Auto,
                    "on" => PpPeerRequest::On,
                    "off" => PpPeerRequest::Off,
                    _ => return Err("--pp-peer must be auto, on or off".to_owned()),
                }
            }
            "--prefill-chunk" => {
                self.prefill_chunk = value
                    .parse::<usize>()
                    .ok()
                    .filter(|count| (1..=MAX_STEP_TOKENS).contains(count))
                    .ok_or_else(|| format!("--prefill-chunk must be in 1..={MAX_STEP_TOKENS}"))?
            }
            "--mtp" => {
                self.mtp = value
                    .parse::<usize>()
                    .ok()
                    .filter(|count| (1..=MAX_DRAFTS).contains(count))
                    .ok_or_else(|| format!("--mtp must be in 1..={MAX_DRAFTS}"))?
            }
            "--draft-head" => {
                self.options.draft_head = match value.as_str() {
                    "bf16" => DraftHead::Bf16,
                    "w8a16" => DraftHead::W8a16,
                    _ => return Err("--draft-head must be bf16 or w8a16".to_owned()),
                }
            }
            "--draft-vocab" => self.draft_vocab_file = Some(PathBuf::from(value)),
            "--draft-vocab-size" => {
                self.draft_vocab_size = Some(
                    value
                        .parse::<usize>()
                        .ok()
                        .filter(|count| *count > 0)
                        .ok_or_else(|| {
                            "--draft-vocab-size must be a positive integer".to_owned()
                        })?,
                )
            }
            "--kernels" => self.kernels = Some(PathBuf::from(value)),
            "--device0" => {
                self.device0 = value
                    .parse()
                    .map_err(|_| "--device0 must be an integer".to_owned())?
            }
            "--device1" => {
                self.device1 = value
                    .parse()
                    .map_err(|_| "--device1 must be an integer".to_owned())?
            }
            "--eos-id" => {
                self.eos_id = Some(
                    value
                        .parse()
                        .map_err(|_| "--eos-id must be an integer".to_owned())?,
                )
            }
            "--python" => self.python = PathBuf::from(value),
            "--tokenizer-helper" => self.tokenizer_helper = PathBuf::from(value),
            "--tokenizer-command" => self.tokenizer_command = Some(PathBuf::from(value)),
            "--tokenizer-timeout-secs" => {
                self.tokenizer_timeout = std::time::Duration::from_secs(
                    value
                        .parse::<u64>()
                        .ok()
                        .filter(|secs| *secs > 0)
                        .ok_or_else(|| {
                            "--tokenizer-timeout-secs must be a positive integer".to_owned()
                        })?,
                )
            }
            "--gemm" => self.gemm = value,
            "--hc-kernels" => self.options.hc_kernels = HcKernels::parse(&value)?,
            "--gdn-kernels" => self.options.gdn_kernels = GdnKernels::parse(&value)?,
            "--gemm-triton-ops" => {
                self.options.gemm_triton_families = GemmFamily::parse_list(&value)?
            }
            "--cublaslt" => self.cublaslt = Some(PathBuf::from(value)),
            "--w8a16-tuning" => self.options.w8a16_tuning = Some(PathBuf::from(value)),
            "--moe-tuning" => self.options.moe_tuning = Some(PathBuf::from(value)),
            "--moe-backend" => {
                self.options.moe_backend = match value.as_str() {
                    "triton" => MoeBackend::Triton,
                    "marlin" => MoeBackend::Marlin,
                    "marlin-hybrid" => MoeBackend::MarlinHybrid,
                    _ => {
                        return Err(
                            "--moe-backend must be triton, marlin or marlin-hybrid".to_owned()
                        );
                    }
                }
            }
            "--marlin-kernels" => self.options.marlin_kernels = Some(PathBuf::from(value)),
            "--w8a16-backend" => self.options.w8a16_backend = W8a16Backend::parse(&value)?,
            "--marlin-dense-kernels" => {
                self.options.marlin_dense_kernels = Some(PathBuf::from(value))
            }
            "--checkpoint-dir" | "--ple-dir" => self.options.host_dir = Some(PathBuf::from(value)),
            "--qsa-kernels" => self.options.qsa_kernels = Some(PathBuf::from(value)),
            "--max-context" => {
                self.options.max_context = Some(
                    value
                        .parse()
                        .map_err(|_| "--max-context must be a positive integer".to_owned())?,
                )
            }
            _ => unreachable!("apply() gates the flag list"),
        }
        Ok(())
    }

    /// Cross-flag checks both binaries share; resolves `--gemm`.
    pub fn finish(&mut self) -> Result<(), String> {
        self.options.gemm = match self.gemm.as_str() {
            "triton" => GemmBackend::Triton,
            "cublas" => GemmBackend::Cublas {
                library: self.cublaslt.clone(),
            },
            _ => return Err("--gemm must be triton or cublas".to_owned()),
        };
        if matches!(self.options.moe_backend, MoeBackend::Triton)
            && self.options.marlin_kernels.is_some()
        {
            return Err(
                "--marlin-kernels requires --moe-backend marlin or marlin-hybrid".to_owned(),
            );
        }
        if self.mtp > 0 && self.mtp_package.is_none() {
            return Err(
                "--mtp needs --mtp-package (tools/export_package.py --mtp-package)".to_owned(),
            );
        }
        if self.mtp == 0 && self.mtp_package.is_some() {
            return Err("--mtp-package without --mtp would never run".to_owned());
        }
        if self.mtp == 0 && self.options.draft_head != DraftHead::Bf16 {
            return Err("--draft-head w8a16 requires --mtp".to_owned());
        }
        if self.draft_vocab_size.is_some() && self.draft_vocab_file.is_none() {
            return Err("--draft-vocab-size requires --draft-vocab".to_owned());
        }
        if self.draft_vocab_file.is_some() && self.options.draft_head != DraftHead::W8a16 {
            return Err(
                "--draft-vocab requires --draft-head w8a16 (the pruned head is int8)".to_owned(),
            );
        }
        if self.options.kernel_timing && self.options.cuda_graph {
            return Err(
                "--kernel-timing needs eager steps; drop --cuda-graph for the timing run"
                    .to_owned(),
            );
        }
        Ok(())
    }

    pub fn require_packages(&self) -> Result<(&Path, &Path, &Path), String> {
        Ok((
            self.rank0_package
                .as_deref()
                .ok_or_else(|| "--rank0-package is required".to_owned())?,
            self.rank1_package
                .as_deref()
                .ok_or_else(|| "--rank1-package is required".to_owned())?,
            self.kernels
                .as_deref()
                .ok_or_else(|| "--kernels is required".to_owned())?,
        ))
    }

    pub fn tokenizer_command(&self) -> Result<TokenizerCommand, String> {
        Ok(TokenizerCommand {
            python: self.python.clone(),
            helper: self.tokenizer_helper.clone(),
            command: self.tokenizer_command.clone(),
            read_timeout: self.tokenizer_timeout,
            checkpoint_dir: self
                .options
                .host_dir
                .clone()
                .ok_or_else(|| "--checkpoint-dir is required".to_owned())?,
        })
    }

    /// Effective per-request context cap (executor default when unset).
    pub fn max_context(&self) -> usize {
        self.options.max_context.unwrap_or(DEFAULT_MAX_CONTEXT)
    }
}

/// Reads a `--draft-vocab` file: a JSON list of token ids, most
/// frequent first (`tools/draft_vocab.py`). `size` keeps the first
/// `size` ids (the most frequent ones); asking for more ids than the
/// file holds is an error, never a silent clamp.
pub fn load_draft_vocab(path: &Path, size: Option<usize>) -> Result<DraftVocab, Box<dyn Error>> {
    let value: Value = serde_json::from_slice(&std::fs::read(path)?)?;
    let entries = value
        .as_array()
        .ok_or("--draft-vocab file must be a JSON list of token ids")?;
    if let Some(size) = size
        && size > entries.len()
    {
        return Err(format!(
            "--draft-vocab-size {size} exceeds the {} ids in {}",
            entries.len(),
            path.display()
        )
        .into());
    }
    let all = entries
        .iter()
        .map(|entry| {
            entry
                .as_i64()
                .and_then(|id| i32::try_from(id).ok())
                .ok_or_else(|| "--draft-vocab entries must be integer token ids".to_owned())
        })
        .collect::<Result<Vec<_>, _>>()?;
    let keep = size.unwrap_or(all.len());
    // tools/draft_vocab.py writes ids sorted ascending, not by frequency: truncating such a
    // file keeps the lowest ids (dropping EOS near 248044), so only whole files are allowed.
    if keep < all.len() && all.windows(2).all(|pair| pair[0] < pair[1]) {
        return Err(
            "--draft-vocab-size needs a frequency-ordered id file; this one is sorted by id \
                    (use the whole file or re-rank it most frequent first)"
                .into(),
        );
    }
    Ok(DraftVocab::new(all[..keep].to_vec())?)
}

fn append_eos_ids(ids: &mut Vec<i64>, value: &Value) {
    if let Some(id) = value.as_i64() {
        if !ids.contains(&id) {
            ids.push(id);
        }
    } else if let Some(values) = value.as_array() {
        for value in values {
            append_eos_ids(ids, value);
        }
    }
}

pub fn eos_ids_from_configs(config: &Value, generation: Option<&Value>) -> Vec<i64> {
    let mut ids = Vec::new();
    append_eos_ids(&mut ids, &config["text_config"]["eos_token_id"]);
    append_eos_ids(&mut ids, &config["eos_token_id"]);
    if let Some(generation) = generation {
        append_eos_ids(&mut ids, &generation["eos_token_id"]);
    }
    ids
}

/// EOS ids from the checkpoint configs, or the `--eos-id` override.
pub fn eos_ids(config: &EngineConfig) -> Result<Vec<i64>, Box<dyn Error>> {
    if let Some(id) = config.eos_id {
        return Ok(vec![id]);
    }
    let checkpoint = config
        .options
        .host_dir
        .as_ref()
        .ok_or("--checkpoint-dir is required")?;
    let config_json: Value =
        serde_json::from_slice(&std::fs::read(checkpoint.join("config.json"))?)?;
    let generation = match std::fs::read(checkpoint.join("generation_config.json")) {
        Ok(bytes) => Some(serde_json::from_slice::<Value>(&bytes)?),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => None,
        Err(error) => return Err(error.into()),
    };
    let ids = eos_ids_from_configs(&config_json, generation.as_ref());
    if ids.is_empty() {
        return Err("checkpoint configs have no eos_token_id; use --eos-id".into());
    }
    Ok(ids)
}

fn require_sm80(context: &Context) -> Result<(), Box<dyn Error>> {
    let info = context.device_info();
    if (info.compute_capability_major, info.compute_capability_minor) != (8, 0) {
        return Err(format!("device {} is not SM80", info.ordinal).into());
    }
    Ok(())
}

fn load_rank<'ctx>(
    context: &'ctx Context,
    package: &Path,
    kernels: &Path,
    options: &ExecutorOptions,
) -> Result<Layer0Executor<'ctx>, Box<dyn Error>> {
    let bytes = std::fs::read(package)?;
    let (options, _) = open_host_tensors(&bytes, options)?;
    let (executor, _) = Layer0Executor::load_with_options(
        context,
        ExecutionPackage::parse(&bytes)?,
        kernels,
        &options,
    )?;
    Ok(executor)
}

/// A fully loaded two-rank engine plus its optional MTP drafter.
pub struct LoadedEngine {
    pub generator: TwoRankGenerator<'static, 'static>,
    pub drafter: Option<MtpDrafter<'static>>,
    pub draft_vocab: Option<Arc<DraftVocab>>,
    pub draft_head_additional_device_bytes: usize,
    pub payload_mode: PpPayloadMode,
    pub peer_access: Option<PeerAccess>,
}

/// Loads both ranks, the drafter and the PP payload path exactly as
/// `sm80-generate` always has (load order matters: each new CUDA context
/// is current on this thread while its weights allocate). The two
/// contexts are leaked; the engine lives for the process lifetime.
pub fn load_engine(
    config: &EngineConfig,
    record_margins: bool,
) -> Result<LoadedEngine, Box<dyn Error>> {
    let (rank0_package, rank1_package, kernels) =
        config.require_packages().map_err(Box::<dyn Error>::from)?;
    let draft_vocab = match &config.draft_vocab_file {
        Some(path) => {
            let vocab = load_draft_vocab(path, config.draft_vocab_size)?;
            eprintln!(
                "draft vocabulary: {} ids ({} padded rows, {} device bytes) from {}",
                vocab.len(),
                vocab.padded_rows(),
                vocab.device_bytes(),
                path.display()
            );
            Some(Arc::new(vocab))
        }
        None => None,
    };
    let draft_head_additional_device_bytes = match (&draft_vocab, config.options.draft_head) {
        (_, DraftHead::Bf16) => 0,
        (Some(vocab), DraftHead::W8a16) => vocab.device_bytes(),
        (None, DraftHead::W8a16) => W8A16_LM_HEAD_BYTES,
    };

    let context0: &'static Context = Box::leak(Box::new(Context::new(config.device0)?));
    require_sm80(context0)?;
    let options0 = ExecutorOptions {
        pipeline_payload: true,
        ..config.options.clone()
    };
    let rank0 = load_rank(context0, rank0_package, kernels, &options0)?;
    if !rank0.has_embedding() {
        return Err("rank-0 package has no embed_tokens.weight".into());
    }
    eprintln!("loaded rank 0 on device {}", config.device0);
    let context1: &'static Context = Box::leak(Box::new(Context::new(config.device1)?));
    require_sm80(context1)?;
    let options1 = ExecutorOptions {
        final_head: true,
        head_multi: config.mtp > 0,
        head_margins: record_margins,
        ..config.options.clone()
    };
    let rank1 = load_rank(context1, rank1_package, kernels, &options1)?;
    eprintln!("loaded rank 1 on device {}", config.device1);
    let shared_lm_head = if config.mtp > 0 && config.options.draft_head == DraftHead::Bf16 {
        Some(
            rank1
                .shared_lm_head()
                .ok_or("rank 1 has no lm_head to share with the drafter")?,
        )
    } else {
        None
    };
    let drafter = match &config.mtp_package {
        Some(package) => {
            let bytes = std::fs::read(package)?;
            let options = ExecutorOptions {
                mtp_head: true,
                external_lm_head: true,
                draft_vocab: draft_vocab.clone(),
                ..config.options.clone()
            };
            let (options, _) = open_host_tensors(&bytes, &options)?;
            let host = options
                .host_tensors
                .clone()
                .ok_or("the MTP package needs its host tensors (--checkpoint-dir)")?;
            let (mut executor, _) = Layer0Executor::load_with_options(
                context1,
                ExecutionPackage::parse(&bytes)?,
                kernels,
                &options,
            )?;
            match config.options.draft_head {
                DraftHead::Bf16 => executor.install_shared_lm_head(
                    shared_lm_head.ok_or("rank 1 has no lm_head to share with the drafter")?,
                )?,
                DraftHead::W8a16 => {
                    let head = match &draft_vocab {
                        Some(vocab) => rank1.quantized_lm_head_pruned(vocab)?,
                        None => rank1.quantized_lm_head()?,
                    };
                    executor.install_quantized_lm_head(head)?;
                }
            }
            eprintln!(
                "loaded MTP drafter on device {} with {} lm_head{}",
                config.device1,
                config.options.draft_head.as_str(),
                draft_vocab.as_ref().map_or_else(String::new, |vocab| {
                    format!(
                        " pruned to {} ids ({} rows)",
                        vocab.len(),
                        vocab.padded_rows()
                    )
                })
            );
            Some(MtpDrafter::new(executor, host)?)
        }
        None => None,
    };
    let mut generator = TwoRankGenerator::new(rank0, rank1)?;
    generator.set_phase_timing(config.phase_timing);
    // PP payload path (docs/perf-step.md): probe + enable peer access once,
    // after every executor has allocated (peer mappings tax later allocs).
    let probe = match generator.peer_access() {
        Ok(access) => Some(access),
        Err(error) => {
            if config.pp_peer == PpPeerRequest::On {
                return Err(error.into());
            }
            eprintln!("pp peer access probe failed: {error} (pinned-host fallback)");
            None
        }
    };
    let (payload_mode, fallback) = generator.configure_payload(config.pp_peer, probe)?;
    if let Some(access) = &probe {
        eprintln!(
            "pp peer access: device{}->device{}={} device{}->device{}={}",
            config.device0,
            config.device1,
            access.rank0_to_rank1,
            config.device1,
            config.device0,
            access.rank1_to_rank0,
        );
    }
    eprintln!(
        "pp payload: {} (--pp-peer {}){}",
        payload_mode.as_str(),
        config.pp_peer.as_str(),
        fallback.map_or_else(String::new, |reason| format!(" (fallback: {reason})")),
    );
    Ok(LoadedEngine {
        generator,
        drafter,
        draft_vocab,
        draft_head_additional_device_bytes,
        payload_mode,
        peer_access: probe,
    })
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GenerateOutcome {
    /// Ran to EOS (`stop`) or the token cap (`length`).
    Finished { stop: bool },
    /// The emit callback refused a token (client went away).
    Aborted,
}

/// One greedy generation at a time. `emit` receives each committed
/// batch of generated ids (one prefill/decode step, or one MTP verify
/// round including a terminating EOS) and returns false to abort;
/// aborting is only observed between committed chunks/rounds, so engine
/// state stays releasable and the next request starts from a reset.
/// Batching lets the caller detokenize once per round, not per token.
///
/// Not `Send`: the native executor owns `Rc`/`RefCell` CUDA bookkeeping.
/// Engines are constructed on, and only ever used by, the worker thread
/// (`http::spawn_worker` takes a factory it runs there).
pub trait Engine {
    /// Cheap pre-flight (context length) run before the worker reports
    /// the request started, so a rejection is an HTTP error rather than
    /// a mid-stream failure. `generate` re-checks.
    fn validate(&self, _prompt_tokens: usize, _max_tokens: usize) -> Result<(), ApiError> {
        Ok(())
    }

    fn generate(
        &mut self,
        prompt_ids: &[i64],
        max_tokens: usize,
        eos_ids: &[i64],
        emit: &mut dyn FnMut(&[i32]) -> bool,
    ) -> Result<GenerateOutcome, ApiError>;
}

/// The native two-rank engine behind [`Engine`]: the `sm80-generate`
/// prefill/decode/MTP loop without its report bookkeeping, reset before
/// every request after the first.
pub struct NativeEngine {
    generator: TwoRankGenerator<'static, 'static>,
    drafter: Option<MtpDrafter<'static>>,
    mtp: usize,
    prefill_chunk: usize,
    pp_overlap_prefill: bool,
    max_context: usize,
    dirty: bool,
}

impl NativeEngine {
    pub fn new(loaded: LoadedEngine, config: &EngineConfig) -> Self {
        Self {
            generator: loaded.generator,
            drafter: loaded.drafter,
            mtp: config.mtp,
            prefill_chunk: config.prefill_chunk,
            pp_overlap_prefill: config.pp_overlap_prefill,
            max_context: config.max_context(),
            dirty: false,
        }
    }

    fn run(
        &mut self,
        prompt_ids: &[i64],
        max_tokens: usize,
        eos_ids: &[i64],
        emit: &mut dyn FnMut(&[i32]) -> bool,
    ) -> Result<GenerateOutcome, ApiError> {
        let internal = |e: crate::executor::ExecutorError| ApiError::internal(e.to_string());
        self.validate(prompt_ids.len(), max_tokens)?;
        if self.dirty {
            self.generator.reset().map_err(internal)?;
            if let Some(drafter) = self.drafter.as_mut() {
                drafter.reset().map_err(internal)?;
            }
            self.dirty = false;
        }
        self.dirty = true;

        let mut generated = 0usize;
        let mut stopped = false;
        let mut drafts: Vec<i32> = Vec::new();
        let chunks: Vec<&[i64]> = prompt_ids.chunks(self.prefill_chunk).collect();
        let mut last_token = 0i32;
        if self.pp_overlap_prefill {
            let prefill = self
                .generator
                .run_prefill_overlap(
                    prompt_ids,
                    self.prefill_chunk,
                    self.drafter.as_mut(),
                    self.mtp,
                    max_tokens > 1,
                )
                .map_err(internal)?;
            drafts = prefill.drafts;
            last_token = prefill
                .chunks
                .last()
                .ok_or_else(|| ApiError::internal("overlapped prefill returned no chunks"))?
                .step
                .next_token;
            generated += 1;
            if !emit(&[last_token]) {
                return Ok(GenerateOutcome::Aborted);
            }
            stopped = eos_ids.contains(&i64::from(last_token));
        } else {
            for (index, chunk) in chunks.iter().enumerate() {
                let step = self
                    .generator
                    .run_chunk(chunk.to_vec(), Vec::new())
                    .map_err(internal)?;
                let is_last = index + 1 == chunks.len();
                if let Some(drafter) = self.drafter.as_mut() {
                    let mut next_ids: Vec<i64> = chunk[1..].to_vec();
                    next_ids.push(if is_last {
                        i64::from(step.next_token)
                    } else {
                        chunks[index + 1][0]
                    });
                    if is_last && max_tokens > 1 {
                        let generator = &self.generator;
                        let first = step.next_token;
                        let round = drafter
                            .draft_after_target_with_hook(
                                &next_ids,
                                &step.multi_bf16,
                                self.mtp,
                                &mut |drafts_so_far| {
                                    generator.prefetch_rank0_verify(i64::from(first), drafts_so_far)
                                },
                            )
                            .map_err(internal)?;
                        drafts = round.drafts;
                    } else {
                        drafter
                            .absorb(&next_ids, &step.multi_bf16)
                            .map_err(internal)?;
                    }
                }
                if is_last {
                    last_token = step.next_token;
                    generated += 1;
                    if !emit(&[last_token]) {
                        return Ok(GenerateOutcome::Aborted);
                    }
                    stopped = eos_ids.contains(&i64::from(last_token));
                }
            }
        }

        if let Some(drafter) = self.drafter.as_mut() {
            while generated < max_tokens && !stopped {
                let current = i64::from(last_token);
                let (accepted, step) = self
                    .generator
                    .verify_round(current, &drafts, Vec::new())
                    .map_err(internal)?;
                let remaining = max_tokens - generated;
                // One emit per verify round, truncated at the cap and at
                // (and including) the first EOS, as the per-token loop did.
                let mut batch: Vec<i32> = Vec::new();
                for token in accepted.emitted.iter().take(remaining) {
                    batch.push(*token);
                    last_token = *token;
                    generated += 1;
                    if eos_ids.contains(&i64::from(last_token)) {
                        stopped = true;
                        break;
                    }
                }
                if !batch.is_empty() && !emit(&batch) {
                    return Ok(GenerateOutcome::Aborted);
                }
                if !stopped && generated < max_tokens {
                    self.generator
                        .prefetch_rank0_verify(i64::from(accepted.bonus), &[]);
                    let generator = &self.generator;
                    let bonus = accepted.bonus;
                    let round = draft_next_round_with_hook(
                        drafter,
                        &accepted,
                        &drafts,
                        &step.multi_bf16,
                        self.mtp,
                        &mut |drafts_so_far| {
                            generator.prefetch_rank0_verify(i64::from(bonus), drafts_so_far)
                        },
                    )
                    .map_err(internal)?;
                    drafts = round.drafts;
                }
            }
            return Ok(GenerateOutcome::Finished { stop: stopped });
        }

        while generated < max_tokens && !stopped {
            let step = self
                .generator
                .run_chunk(vec![i64::from(last_token)], Vec::new())
                .map_err(internal)?;
            last_token = step.next_token;
            generated += 1;
            if !emit(&[last_token]) {
                return Ok(GenerateOutcome::Aborted);
            }
            stopped = eos_ids.contains(&i64::from(last_token));
        }
        Ok(GenerateOutcome::Finished { stop: stopped })
    }
}

impl Engine for NativeEngine {
    fn validate(&self, prompt_tokens: usize, max_tokens: usize) -> Result<(), ApiError> {
        // MTP verify/draft steps touch up to `mtp` speculative positions
        // past the last emitted token (sm80-generate reserves them too).
        // Checked: an unchecked sum wraps in release for huge max_tokens.
        let needed = prompt_tokens
            .checked_add(max_tokens)
            .and_then(|sum| sum.checked_add(self.mtp));
        if needed.is_none_or(|needed| needed > self.max_context) {
            return Err(ApiError::bad_request(format!(
                "prompt ({prompt_tokens} tokens) plus max_tokens ({max_tokens}) plus drafts ({}) \
                 exceeds the {}-position context",
                self.mtp, self.max_context
            )));
        }
        Ok(())
    }

    fn generate(
        &mut self,
        prompt_ids: &[i64],
        max_tokens: usize,
        eos_ids: &[i64],
        emit: &mut dyn FnMut(&[i32]) -> bool,
    ) -> Result<GenerateOutcome, ApiError> {
        self.run(prompt_ids, max_tokens, eos_ids, emit)
    }
}

/// Deterministic engine for CPU tests and `sm80-serve --mock-engine`.
pub struct MockEngine {
    /// Reply used once the per-call queue is empty.
    pub reply: Vec<i32>,
    /// Per-call replies, consumed in order first.
    pub replies: std::collections::VecDeque<Vec<i32>>,
    pub max_context: usize,
    pub fail: bool,
    /// Emit this many tokens, then fail mid-generation (injected
    /// executor error; exercises the dead-engine path).
    pub fail_after: Option<usize>,
    /// Sleep per emitted token (exercises queueing/disconnect paths).
    pub token_delay: std::time::Duration,
    pub calls: usize,
}

// clippy::derivable_impls wants ..Default::default() where tests spell fields out.
impl Default for MockEngine {
    fn default() -> Self {
        Self {
            reply: super::tokenizer::mock_reply_ids("mock reply"),
            replies: std::collections::VecDeque::new(),
            max_context: DEFAULT_MAX_CONTEXT,
            fail: false,
            fail_after: None,
            token_delay: std::time::Duration::ZERO,
            calls: 0,
        }
    }
}

impl Engine for MockEngine {
    fn validate(&self, prompt_tokens: usize, max_tokens: usize) -> Result<(), ApiError> {
        let needed = prompt_tokens.checked_add(max_tokens);
        if needed.is_none_or(|needed| needed > self.max_context) {
            return Err(ApiError::bad_request(format!(
                "prompt ({prompt_tokens} tokens) plus max_tokens ({max_tokens}) exceeds the {}-position context",
                self.max_context
            )));
        }
        Ok(())
    }

    fn generate(
        &mut self,
        prompt_ids: &[i64],
        max_tokens: usize,
        eos_ids: &[i64],
        emit: &mut dyn FnMut(&[i32]) -> bool,
    ) -> Result<GenerateOutcome, ApiError> {
        self.calls += 1;
        self.validate(prompt_ids.len(), max_tokens)?;
        if self.fail {
            return Err(ApiError::internal("mock engine failure"));
        }
        let reply = self
            .replies
            .pop_front()
            .unwrap_or_else(|| self.reply.clone());
        // Tokens this call would emit, truncated at the cap, EOS, and
        // the injected mid-step failure point; sent in batches of up to
        // four, like an MTP verify round.
        let limit = max_tokens.min(self.fail_after.unwrap_or(usize::MAX));
        let mut tokens: Vec<i32> = Vec::new();
        let mut stop = false;
        for token in reply.iter().take(limit) {
            tokens.push(*token);
            if eos_ids.contains(&i64::from(*token)) {
                stop = true;
                break;
            }
        }
        let failed = self.fail_after == Some(tokens.len()) && !stop;
        for batch in tokens.chunks(4) {
            if !self.token_delay.is_zero() {
                std::thread::sleep(self.token_delay * batch.len() as u32);
            }
            if !emit(batch) {
                return Ok(GenerateOutcome::Aborted);
            }
        }
        if failed {
            return Err(ApiError::internal("mock engine failure mid-step"));
        }
        Ok(GenerateOutcome::Finished { stop })
    }
}

/// One scheduler-visible outcome of a [`BatchedEngine::step`]: a token
/// committed for a request, or its finish (EOS `stop`, else the cap).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BatchEvent {
    Token { id: u64, token: i32 },
    Finished { id: u64, stop: bool },
}

/// The steppable multi-request engine the batched HTTP worker drives
/// (Unit GGG). Requests are submitted with caller-chosen ids, prefilled
/// one at a time between decode steps, and decoded together — one token
/// per request per step. `step` performs one unit of work (one prefill
/// chunk or one batched decode step) and appends its events. A `step`
/// error is fatal to the worker (the engine is marked dead, as with the
/// single-request path); the backend guarantees no pending executor step
/// survives it, so `cancel` can still release every slot.
pub trait BatchedEngine {
    fn validate(&self, prompt_tokens: usize, max_tokens: usize) -> Result<(), ApiError>;
    /// Requests that can still be submitted (active + prefilling counted).
    fn capacity(&self) -> usize;
    fn submit(&mut self, id: u64, prompt_ids: Vec<i64>, max_tokens: usize) -> Result<(), ApiError>;
    /// Releases the request's slots; unknown ids are a no-op.
    fn cancel(&mut self, id: u64) -> Result<(), ApiError>;
    fn is_idle(&self) -> bool;
    fn step(&mut self, events: &mut Vec<BatchEvent>) -> Result<(), ApiError>;
}

/// The two-rank operations the scheduler needs, abstracted so the
/// scheduler is testable against a deterministic fake. Implementations
/// must leave no pending executor step behind when they return an
/// error, so `release` always works afterwards.
pub trait BatchBackend {
    type Slot: Copy;
    fn admit(&mut self) -> Result<Self::Slot, ApiError>;
    /// Steps one prefill chunk and returns the token after its last row.
    fn prefill_chunk(&mut self, slot: Self::Slot, token_ids: &[i64]) -> Result<i32, ApiError>;
    /// Steps every `(slot, token)` pair as one batch; next tokens in order.
    fn decode_step(&mut self, inputs: &[(Self::Slot, i64)]) -> Result<Vec<i32>, ApiError>;
    fn release(&mut self, slot: Self::Slot) -> Result<(), ApiError>;
}

impl BatchBackend for BatchedGenerator<'static, 'static> {
    type Slot = BatchedRequest;

    fn admit(&mut self) -> Result<Self::Slot, ApiError> {
        BatchedGenerator::admit(self).map_err(|e| ApiError::internal(e.to_string()))
    }

    fn prefill_chunk(&mut self, slot: Self::Slot, token_ids: &[i64]) -> Result<i32, ApiError> {
        BatchedGenerator::prefill_chunk(self, slot, token_ids)
            .map_err(|e| ApiError::internal(e.to_string()))
    }

    fn decode_step(&mut self, inputs: &[(Self::Slot, i64)]) -> Result<Vec<i32>, ApiError> {
        BatchedGenerator::decode_step(self, inputs).map_err(|e| ApiError::internal(e.to_string()))
    }

    fn release(&mut self, slot: Self::Slot) -> Result<(), ApiError> {
        BatchedGenerator::release(self, slot).map_err(|e| ApiError::internal(e.to_string()))
    }
}

struct SchedRequest<S: Copy> {
    id: u64,
    slot: S,
    prompt: Vec<i64>,
    prefilled: usize,
    max_tokens: usize,
    generated: usize,
    last_token: i32,
    decoding: bool,
}

/// Continuous-batching scheduler over a [`BatchBackend`]: FIFO
/// admission, chunked prefill of one request at a time alternating with
/// batched decode steps over every decoding request, per-request
/// release at EOS / the token cap / cancel. No global reset: every
/// request owns fresh backend slots from `submit` to its release, which
/// is what makes concurrent outputs scheduling-independent.
pub struct BatchedScheduler<B: BatchBackend> {
    backend: B,
    max_batch: usize,
    prefill_chunk: usize,
    max_context: usize,
    eos_ids: Vec<i64>,
    requests: Vec<SchedRequest<B::Slot>>,
    prefill_turn: bool,
}

impl<B: BatchBackend> BatchedScheduler<B> {
    pub fn new(
        backend: B,
        max_batch: usize,
        prefill_chunk: usize,
        max_context: usize,
        eos_ids: Vec<i64>,
    ) -> Self {
        Self {
            backend,
            max_batch,
            prefill_chunk,
            max_context,
            eos_ids,
            requests: Vec::new(),
            prefill_turn: true,
        }
    }

    pub fn backend(&self) -> &B {
        &self.backend
    }

    pub fn backend_mut(&mut self) -> &mut B {
        &mut self.backend
    }

    fn finish(
        &mut self,
        id: u64,
        stop: bool,
        events: &mut Vec<BatchEvent>,
    ) -> Result<(), ApiError> {
        let Some(position) = self.requests.iter().position(|request| request.id == id) else {
            return Ok(());
        };
        let request = self.requests.remove(position);
        self.backend.release(request.slot)?;
        events.push(BatchEvent::Finished { id, stop });
        Ok(())
    }
}

impl<B: BatchBackend> BatchedEngine for BatchedScheduler<B> {
    fn validate(&self, prompt_tokens: usize, max_tokens: usize) -> Result<(), ApiError> {
        let needed = prompt_tokens.checked_add(max_tokens);
        if needed.is_none_or(|needed| needed > self.max_context) {
            return Err(ApiError::bad_request(format!(
                "prompt ({prompt_tokens} tokens) plus max_tokens ({max_tokens}) \
                 exceeds the {}-position context",
                self.max_context
            )));
        }
        Ok(())
    }

    fn capacity(&self) -> usize {
        self.max_batch.saturating_sub(self.requests.len())
    }

    fn submit(&mut self, id: u64, prompt_ids: Vec<i64>, max_tokens: usize) -> Result<(), ApiError> {
        if prompt_ids.is_empty() || max_tokens == 0 {
            return Err(ApiError::bad_request(
                "a batched request needs a nonempty prompt and max_tokens >= 1",
            ));
        }
        if self.capacity() == 0 {
            return Err(ApiError::internal(
                "batched scheduler submitted past its capacity",
            ));
        }
        self.validate(prompt_ids.len(), max_tokens)?;
        let slot = self.backend.admit()?;
        self.requests.push(SchedRequest {
            id,
            slot,
            prompt: prompt_ids,
            prefilled: 0,
            max_tokens,
            generated: 0,
            last_token: 0,
            decoding: false,
        });
        Ok(())
    }

    fn cancel(&mut self, id: u64) -> Result<(), ApiError> {
        let Some(position) = self.requests.iter().position(|request| request.id == id) else {
            return Ok(());
        };
        let request = self.requests.remove(position);
        self.backend.release(request.slot)
    }

    fn is_idle(&self) -> bool {
        self.requests.is_empty()
    }

    fn step(&mut self, events: &mut Vec<BatchEvent>) -> Result<(), ApiError> {
        let has_prefill = self.requests.iter().any(|request| !request.decoding);
        let has_decode = self.requests.iter().any(|request| request.decoding);
        if has_prefill && (!has_decode || self.prefill_turn) {
            self.prefill_turn = false;
            let index = self
                .requests
                .iter()
                .position(|request| !request.decoding)
                .expect("has_prefill checked");
            let (id, slot, start, end) = {
                let request = &self.requests[index];
                let end = (request.prefilled + self.prefill_chunk).min(request.prompt.len());
                (request.id, request.slot, request.prefilled, end)
            };
            let chunk: Vec<i64> = self.requests[index].prompt[start..end].to_vec();
            let next = self.backend.prefill_chunk(slot, &chunk)?;
            let request = &mut self.requests[index];
            request.prefilled = end;
            if end == request.prompt.len() {
                request.decoding = true;
                request.generated = 1;
                request.last_token = next;
                events.push(BatchEvent::Token { id, token: next });
                let stop = self.eos_ids.contains(&i64::from(next));
                if stop || request.generated >= request.max_tokens {
                    self.finish(id, stop, events)?;
                }
            }
            return Ok(());
        }
        if has_decode {
            self.prefill_turn = true;
            let inputs: Vec<_> = self
                .requests
                .iter()
                .filter(|request| request.decoding)
                .map(|request| (request.slot, i64::from(request.last_token)))
                .collect();
            let ids: Vec<u64> = self
                .requests
                .iter()
                .filter(|request| request.decoding)
                .map(|request| request.id)
                .collect();
            let next_tokens = self.backend.decode_step(&inputs)?;
            if next_tokens.len() != ids.len() {
                return Err(ApiError::internal(
                    "batched backend returned the wrong token count",
                ));
            }
            let mut finished = Vec::new();
            for (id, next) in ids.into_iter().zip(next_tokens) {
                let request = self
                    .requests
                    .iter_mut()
                    .find(|request| request.id == id)
                    .expect("decoding ids collected from requests");
                request.generated += 1;
                request.last_token = next;
                events.push(BatchEvent::Token { id, token: next });
                let stop = self.eos_ids.contains(&i64::from(next));
                if stop || request.generated >= request.max_tokens {
                    finished.push((id, stop));
                }
            }
            for (id, stop) in finished {
                self.finish(id, stop, events)?;
            }
        }
        Ok(())
    }
}

/// The native batched engine: the scheduler over the two-rank batched
/// generator. Built from a [`LoadedEngine`] whose MTP drafter must be
/// absent (batched serving runs without MTP; `sm80-serve` strips it).
pub type NativeBatchedEngine = BatchedScheduler<BatchedGenerator<'static, 'static>>;

pub fn native_batched_engine(
    loaded: LoadedEngine,
    config: &EngineConfig,
    max_batch: usize,
    pipeline_decode: bool,
    eos_ids: Vec<i64>,
) -> Result<NativeBatchedEngine, String> {
    if loaded.drafter.is_some() {
        return Err("batched serving does not run the MTP drafter".to_owned());
    }
    let mut generator = loaded
        .generator
        .into_batched()
        .map_err(|error| error.to_string())?;
    generator.set_pipeline_decode(pipeline_decode);
    Ok(BatchedScheduler::new(
        generator,
        max_batch,
        config.prefill_chunk,
        config.max_context(),
        eos_ids,
    ))
}

pub struct FakeSlot {
    pub prompt: Vec<i64>,
    pub decode_count: usize,
    /// The token this slot last produced; its next decode input must equal
    /// it, so a scheduler that feeds one request's token to another fails.
    pub last_output: Option<i32>,
}

/// Deterministic [`BatchBackend`] for CPU tests and `sm80-serve
/// --mock-engine --max-batch > 1`. A request's generated tokens are a
/// pure function of its prompt and the generation index (printable
/// ASCII, then `eos_token` last), so solo and batched runs must agree
/// token for token. Call counters witness that decode steps really
/// batch and that releases really happen.
pub struct FakeBatchBackend {
    pub eos_token: i32,
    /// 1-indexed prefill/decode call that fails once (error-path tests).
    pub fail_prefill_on_call: Option<usize>,
    pub fail_decode_on_call: Option<usize>,
    /// Sleep per decode step (lets HTTP tests observe true concurrency).
    pub decode_delay: std::time::Duration,
    pub prefill_calls: usize,
    pub decode_calls: usize,
    pub max_decode_batch: usize,
    pub admitted: usize,
    pub released: usize,
    pub slots: std::collections::HashMap<usize, FakeSlot>,
    pub next_slot: usize,
}

impl Default for FakeBatchBackend {
    fn default() -> Self {
        Self {
            eos_token: super::tokenizer::MOCK_EOS,
            fail_prefill_on_call: None,
            fail_decode_on_call: None,
            decode_delay: std::time::Duration::ZERO,
            prefill_calls: 0,
            decode_calls: 0,
            max_decode_batch: 0,
            admitted: 0,
            released: 0,
            slots: std::collections::HashMap::new(),
            next_slot: 0,
        }
    }
}

impl FakeBatchBackend {
    pub fn live_slots(&self) -> usize {
        self.slots.len()
    }

    fn reply_len(prompt: &[i64]) -> usize {
        3 + (prompt.first().copied().unwrap_or(0).unsigned_abs() % 4) as usize
    }

    fn token(eos_token: i32, prompt: &[i64], generation: usize) -> i32 {
        if generation + 1 >= Self::reply_len(prompt) {
            return eos_token;
        }
        let mut hash: u64 = 0x100_0000_01b3;
        for id in prompt {
            hash = (hash ^ (*id as u64).wrapping_add(1)).wrapping_mul(0x100_0000_0193);
        }
        hash ^= (generation as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        33 + (hash % 90) as i32
    }
}

impl BatchBackend for FakeBatchBackend {
    type Slot = usize;

    fn admit(&mut self) -> Result<Self::Slot, ApiError> {
        let slot = self.next_slot;
        self.next_slot += 1;
        self.admitted += 1;
        self.slots.insert(
            slot,
            FakeSlot {
                prompt: Vec::new(),
                decode_count: 0,
                last_output: None,
            },
        );
        Ok(slot)
    }

    fn prefill_chunk(&mut self, slot: Self::Slot, token_ids: &[i64]) -> Result<i32, ApiError> {
        self.prefill_calls += 1;
        if self.fail_prefill_on_call == Some(self.prefill_calls) {
            return Err(ApiError::internal("fake backend prefill failure"));
        }
        let fake = self
            .slots
            .get_mut(&slot)
            .ok_or_else(|| ApiError::internal("fake backend prefill on a released slot"))?;
        fake.prompt.extend_from_slice(token_ids);
        let token = Self::token(self.eos_token, &fake.prompt, 0);
        fake.last_output = Some(token);
        Ok(token)
    }

    fn decode_step(&mut self, inputs: &[(Self::Slot, i64)]) -> Result<Vec<i32>, ApiError> {
        self.decode_calls += 1;
        self.max_decode_batch = self.max_decode_batch.max(inputs.len());
        if self.fail_decode_on_call == Some(self.decode_calls) {
            return Err(ApiError::internal("fake backend decode failure"));
        }
        if !self.decode_delay.is_zero() {
            std::thread::sleep(self.decode_delay);
        }
        let mut next = Vec::with_capacity(inputs.len());
        for (slot, input) in inputs {
            let fake = self
                .slots
                .get_mut(slot)
                .ok_or_else(|| ApiError::internal("fake backend decode on a released slot"))?;
            if fake.last_output.map(i64::from) != Some(*input) {
                return Err(ApiError::internal(
                    "fake backend decode input is not this slot's last output",
                ));
            }
            fake.decode_count += 1;
            let token = Self::token(self.eos_token, &fake.prompt, fake.decode_count);
            fake.last_output = Some(token);
            next.push(token);
        }
        Ok(next)
    }

    fn release(&mut self, slot: Self::Slot) -> Result<(), ApiError> {
        if self.slots.remove(&slot).is_none() {
            return Err(ApiError::internal("fake backend double release"));
        }
        self.released += 1;
        Ok(())
    }
}

/// Mock batched engine for `sm80-serve --mock-engine --max-batch > 1`.
pub type MockBatchedEngine = BatchedScheduler<FakeBatchBackend>;

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn engine_flags_parse_and_cross_check() {
        let mut config = EngineConfig::default();
        let mut args = [
            "--cuda-graph",
            "--gemm",
            "cublas",
            "--moe-backend",
            "marlin",
            "--prefill-chunk",
            "80",
            "--pp-overlap-prefill",
            "--mtp",
            "4",
        ]
        .into_iter()
        .map(str::to_owned);
        while let Some(arg) = args.clone().next() {
            let arg = args.next().unwrap_or(arg);
            assert!(config.apply(&arg, &mut args).unwrap(), "{arg}");
        }
        // --mtp without a package is the classic footgun finish() rejects.
        assert!(config.finish().is_err());
        let mut args = ["--mtp-package", "mtp.qep"].into_iter().map(str::to_owned);
        let flag = args.next().unwrap();
        assert!(config.apply(&flag, &mut args).unwrap());
        config.finish().unwrap();
        assert!(matches!(config.options.gemm, GemmBackend::Cublas { .. }));
        assert!(config.options.cuda_graph);
        assert_eq!(config.mtp, 4);
        assert_eq!(config.prefill_chunk, 80);
        assert!(config.pp_overlap_prefill);
        assert!(!EngineConfig::default().pp_overlap_prefill);
        for invalid in ["0", "81", "many"] {
            let mut args = ["--prefill-chunk", invalid].into_iter().map(str::to_owned);
            let flag = args.next().unwrap();
            assert!(EngineConfig::default().apply(&flag, &mut args).is_err());
        }
        // Unknown flags are the caller's business.
        let mut empty = std::iter::empty();
        assert!(
            !EngineConfig::default()
                .apply("--listen", &mut empty)
                .unwrap()
        );
    }

    #[test]
    fn draft_vocab_file_parses_truncates_and_rejects_bad_lists() {
        let dir = std::env::temp_dir().join(format!(
            "sm80-serve-draft-vocab-test-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("ids.json");
        std::fs::write(&file, "[248046, 11, 7, 42, 1000]").unwrap();
        assert_eq!(
            load_draft_vocab(&file, None).unwrap().ids(),
            [248046, 11, 7, 42, 1000]
        );
        assert_eq!(
            load_draft_vocab(&file, Some(3)).unwrap().ids(),
            [248046, 11, 7]
        );
        assert!(load_draft_vocab(&file, Some(6)).is_err(), "size above file");
        std::fs::write(&file, "[3, 7, 11, 248046]").unwrap();
        assert!(
            load_draft_vocab(&file, None).is_ok(),
            "whole id-sorted file"
        );
        assert!(
            load_draft_vocab(&file, Some(2)).is_err(),
            "truncating an id-sorted file"
        );
        std::fs::write(&file, "[1, 2, 2]").unwrap();
        assert!(load_draft_vocab(&file, None).is_err(), "duplicate id");
        std::fs::write(&file, "[-1, 5]").unwrap();
        assert!(load_draft_vocab(&file, None).is_err(), "negative id");
        std::fs::write(&file, "[7, 1.5]").unwrap();
        assert!(load_draft_vocab(&file, None).is_err(), "non-integer id");
        std::fs::write(&file, "[7, \"11\"]").unwrap();
        assert!(load_draft_vocab(&file, None).is_err(), "string id");
        std::fs::write(&file, "{\"ids\": [1]}").unwrap();
        assert!(load_draft_vocab(&file, None).is_err(), "not a list");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn eos_stops_on_the_union_of_both_checkpoint_configs() {
        let config = json!({"text_config": {"eos_token_id": 248044}});
        let generation = json!({"eos_token_id": [248046, 248044]});
        assert_eq!(
            eos_ids_from_configs(&config, Some(&generation)),
            [248044, 248046]
        );
        assert_eq!(eos_ids_from_configs(&config, None), [248044]);
    }

    #[test]
    fn mock_engine_stops_on_eos_caps_and_aborts() {
        let mut engine = MockEngine {
            reply: vec![10, 11, 256, 12],
            ..MockEngine::default()
        };
        let mut emitted = Vec::new();
        let outcome = engine
            .generate(&[1, 2], 10, &[256], &mut |batch| {
                emitted.extend_from_slice(batch);
                true
            })
            .unwrap();
        assert_eq!(outcome, GenerateOutcome::Finished { stop: true });
        assert_eq!(emitted, [10, 11, 256]);
        let outcome = engine.generate(&[1], 2, &[256], &mut |_| true).unwrap();
        assert_eq!(outcome, GenerateOutcome::Finished { stop: false });
        let outcome = engine.generate(&[1], 4, &[256], &mut |_| false).unwrap();
        assert_eq!(outcome, GenerateOutcome::Aborted);
        assert!(engine.generate(&[1], 99999, &[256], &mut |_| true).is_err());
        // Checked arithmetic (H1): a wrapping sum must not pass validate.
        assert_eq!(engine.validate(27, usize::MAX).unwrap_err().status, 400);
        // Injected mid-step failure emits its tokens, then errs.
        let mut engine = MockEngine {
            fail_after: Some(2),
            ..MockEngine::default()
        };
        let mut emitted = Vec::new();
        let error = engine
            .generate(&[1], 10, &[256], &mut |batch| {
                emitted.extend_from_slice(batch);
                true
            })
            .unwrap_err();
        assert_eq!(error.status, 500);
        assert_eq!(emitted.len(), 2);
    }

    /// Runs a scheduler to idle, collecting per-request tokens and the
    /// finish flag. The step cap turns a scheduler wedge into a failure
    /// instead of a hang.
    fn run_to_idle(
        engine: &mut MockBatchedEngine,
        outputs: &mut std::collections::HashMap<u64, (Vec<i32>, Option<bool>)>,
    ) {
        let mut events = Vec::new();
        for _ in 0..10_000 {
            if engine.is_idle() {
                return;
            }
            engine.step(&mut events).unwrap();
            for event in events.drain(..) {
                match event {
                    BatchEvent::Token { id, token } => outputs.entry(id).or_default().0.push(token),
                    BatchEvent::Finished { id, stop } => {
                        outputs.entry(id).or_default().1 = Some(stop)
                    }
                }
            }
        }
        panic!("scheduler did not go idle");
    }

    fn mock_scheduler(max_batch: usize) -> MockBatchedEngine {
        // Prefill chunk 2 forces multi-chunk prefills on the test prompts.
        BatchedScheduler::new(
            FakeBatchBackend::default(),
            max_batch,
            2,
            DEFAULT_MAX_CONTEXT,
            vec![i64::from(super::super::tokenizer::MOCK_EOS)],
        )
    }

    /// Solo reference: one request alone on a max_batch=1 scheduler.
    fn solo_output(prompt: &[i64], max_tokens: usize) -> (Vec<i32>, Option<bool>) {
        let mut engine = mock_scheduler(1);
        engine.submit(1, prompt.to_vec(), max_tokens).unwrap();
        let mut outputs = std::collections::HashMap::new();
        run_to_idle(&mut engine, &mut outputs);
        assert_eq!(engine.backend().live_slots(), 0);
        outputs.remove(&1).expect("solo request produced output")
    }

    #[test]
    fn batched_scheduler_concurrent_outputs_match_solo_runs() {
        // Short prompts (two prefill chunks each) and length-6 replies,
        // so all three are decoding together well before any finishes.
        let prompts: Vec<Vec<i64>> = vec![vec![7, 10, 11], vec![11, 20, 21], vec![15, 30, 31]];
        let solo: Vec<_> = prompts
            .iter()
            .map(|prompt| solo_output(prompt, 64))
            .collect();
        // Sanity: the fake really makes distinct, EOS-terminated replies.
        assert!(solo.iter().all(|(_, stop)| *stop == Some(true)));
        assert_ne!(solo[0].0, solo[1].0);

        let mut engine = mock_scheduler(3);
        for (index, prompt) in prompts.iter().enumerate() {
            engine.submit(index as u64 + 1, prompt.clone(), 64).unwrap();
        }
        assert_eq!(engine.capacity(), 0);
        let mut outputs = std::collections::HashMap::new();
        run_to_idle(&mut engine, &mut outputs);
        for (index, expected) in solo.iter().enumerate() {
            assert_eq!(
                outputs.get(&(index as u64 + 1)),
                Some(expected),
                "request {} diverged under batching",
                index + 1
            );
        }
        // The decode steps really batched, and every slot came back.
        assert_eq!(engine.backend().max_decode_batch, 3);
        assert_eq!(engine.backend().admitted, 3);
        assert_eq!(engine.backend().released, 3);
        assert_eq!(engine.backend().live_slots(), 0);
        assert_eq!(engine.capacity(), 3);
    }

    #[test]
    fn batched_scheduler_join_and_leave_mid_stream() {
        let long = vec![7, 40, 41, 42, 43]; // fake reply length 6
        let short = vec![4, 50, 51]; // fake reply length 3
        let late = vec![6, 60, 61, 62, 63]; // fake reply length 5
        let mut engine = mock_scheduler(2);
        engine.submit(1, long.clone(), 64).unwrap();
        let mut outputs: std::collections::HashMap<u64, (Vec<i32>, Option<bool>)> =
            std::collections::HashMap::new();
        // Step the long request into decode before anyone joins.
        let mut events = Vec::new();
        while outputs.get(&1).map_or(0, |(tokens, _)| tokens.len()) < 2 {
            engine.step(&mut events).unwrap();
            for event in events.drain(..) {
                if let BatchEvent::Token { id, token } = event {
                    outputs.entry(id).or_default().0.push(token);
                }
            }
        }
        engine.submit(2, short.clone(), 64).unwrap();
        // Run until the short request finishes; the long one must still
        // be mid-stream (it leaves later).
        let mut short_finished = false;
        for _ in 0..10_000 {
            if short_finished {
                break;
            }
            engine.step(&mut events).unwrap();
            for event in events.drain(..) {
                match event {
                    BatchEvent::Token { id, token } => outputs.entry(id).or_default().0.push(token),
                    BatchEvent::Finished { id, stop } => {
                        outputs.entry(id).or_default().1 = Some(stop);
                        short_finished = id == 2;
                    }
                }
            }
        }
        assert!(short_finished);
        assert_eq!(outputs[&1].1, None, "long request finished too early");
        assert_eq!(engine.capacity(), 1, "finished slot must free capacity");
        // A new request joins the still-decoding long request.
        engine.submit(3, late.clone(), 64).unwrap();
        run_to_idle(&mut engine, &mut outputs);
        assert_eq!(outputs[&1], solo_output(&long, 64));
        assert_eq!(outputs[&2], solo_output(&short, 64));
        assert_eq!(outputs[&3], solo_output(&late, 64));
        assert_eq!(engine.backend().live_slots(), 0);
    }

    #[test]
    fn batched_scheduler_cancel_releases_its_slots() {
        let keep = vec![6, 70, 71, 72];
        let drop_prompt = vec![7, 80, 81, 82, 83];
        let mut engine = mock_scheduler(2);
        engine.submit(1, keep.clone(), 64).unwrap();
        engine.submit(2, drop_prompt, 64).unwrap();
        // A few steps in, cancel request 2; request 1 must be unaffected.
        let mut outputs = std::collections::HashMap::new();
        let mut events = Vec::new();
        for _ in 0..3 {
            engine.step(&mut events).unwrap();
            for event in events.drain(..) {
                if let BatchEvent::Token { id, token } = event {
                    outputs
                        .entry(id)
                        .or_insert((Vec::new(), None))
                        .0
                        .push(token);
                }
            }
        }
        assert_eq!(engine.backend().live_slots(), 2);
        engine.cancel(2).unwrap();
        assert_eq!(engine.backend().live_slots(), 1);
        assert_eq!(engine.backend().released, 1);
        assert_eq!(engine.capacity(), 1);
        // Cancelling again (or an unknown id) is a no-op, not an error.
        engine.cancel(2).unwrap();
        engine.cancel(99).unwrap();
        assert_eq!(engine.backend().released, 1);
        run_to_idle(&mut engine, &mut outputs);
        assert_eq!(outputs[&1], solo_output(&keep, 64));
        assert!(!outputs.contains_key(&2) || outputs[&2].1.is_none());
        assert_eq!(engine.backend().live_slots(), 0);
        assert_eq!(engine.backend().released, 2);
    }

    #[test]
    fn batched_scheduler_error_leaves_engine_resettable() {
        let prompt_a = vec![6, 90, 91, 92];
        let prompt_b = vec![5, 95, 96, 97, 98];
        let mut engine = mock_scheduler(2);
        engine.backend_mut().fail_decode_on_call = Some(1);
        engine.submit(1, prompt_a.clone(), 64).unwrap();
        engine.submit(2, prompt_b.clone(), 64).unwrap();
        let mut events = Vec::new();
        let mut error = None;
        for _ in 0..100 {
            match engine.step(&mut events) {
                Ok(()) => events.clear(),
                Err(failed) => {
                    error = Some(failed);
                    break;
                }
            }
        }
        let error = error.expect("injected decode failure must surface");
        assert_eq!(error.status, 500);
        // No pending-step wedge: both slots release cleanly after the
        // error, capacity returns, and fresh work runs solo-identical.
        engine.cancel(1).unwrap();
        engine.cancel(2).unwrap();
        assert_eq!(engine.backend().live_slots(), 0);
        assert_eq!(engine.capacity(), 2);
        engine.backend_mut().fail_decode_on_call = None;
        engine.submit(3, prompt_a.clone(), 64).unwrap();
        let mut outputs = std::collections::HashMap::new();
        run_to_idle(&mut engine, &mut outputs);
        assert_eq!(outputs[&3], solo_output(&prompt_a, 64));
    }

    #[test]
    fn batched_scheduler_caps_length_and_validates_context() {
        let mut engine = mock_scheduler(1);
        // The cap wins over the fake's longer reply: length, not stop.
        engine.submit(1, vec![7, 1, 2], 2).unwrap();
        let mut outputs = std::collections::HashMap::new();
        run_to_idle(&mut engine, &mut outputs);
        assert_eq!(outputs[&1].0.len(), 2);
        assert_eq!(outputs[&1].1, Some(false));
        // Context validation mirrors the single-request engine.
        assert_eq!(engine.validate(4090, 10).unwrap_err().status, 400);
        assert_eq!(engine.validate(27, usize::MAX).unwrap_err().status, 400);
        // Submitting past capacity is an internal error, never a queue.
        engine.submit(2, vec![1], 4).unwrap();
        assert_eq!(engine.submit(3, vec![1], 4).unwrap_err().status, 500);
        engine.cancel(2).unwrap();
        assert!(engine.submit(4, vec![], 4).is_err());
        assert!(engine.submit(4, vec![1], 0).is_err());
    }
}
