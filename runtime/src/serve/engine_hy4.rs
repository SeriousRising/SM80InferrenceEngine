//! Native two-rank Hy4 short-prefix replay, exposed through sm80-serve.
use super::engine::{Engine, GenerateOutcome};
use super::openai::ApiError;
use super::{Hy4Tokenizer, ReplyFormat, ServeConfig, Server, spawn_worker};
use crate::executor::hy4::{
    self, Backend, Boundary, CaptureTrust, CheckedCapture, DEFAULT_SPLIT, EOS, Hy4Executor, LAYERS,
    MAX_PREFIX, MathVersion, RankLayout, TILE_ELEMENTS, WORKSPACE_BYTES, WeightLayout, rank_spans,
    ROPE_PHASE_CACHE_VERSION, RopePhaseSource,
};
use serde_json::json;
use std::net::SocketAddr;
use std::ops::Range;
use std::path::{Path, PathBuf};

pub const USAGE: &str = r#"sm80-serve hy4-forward --tokens 120000,42 --stop-layer 1 --output OUT.safetensors [OPTIONS]
sm80-serve hy4-forward --resume IN.safetensors --stop-layer 3 --output OUT.safetensors [OPTIONS]
sm80-serve hy4-replay --tokenizer-dir DIR [OPTIONS]

--checkpoint-dir DIR              immutable pinned Avifenesh/Hy4-flash-NVFP4 checkpoint
--rank0-package FILE              exported rank 0 .qep
--rank1-package FILE              exported rank 1 .qep
--rank0-manifest-sha256 HEX       trusted exporter digest for rank 0
--rank1-manifest-sha256 HEX       trusted exporter digest for rank 1
--pp-split N                      first layer on rank 1 (default 22)
--device0 N / --device1 N         CUDA ordinals (default 0 and 1)
--cublaslt FILE                   optional path to a CUDA-compatible libcublasLt.so
--execute                         run on the chosen backend (default is package-layout inspection)

hy4-forward executes a half-open target layer range. Supply only ranks it touches.
--tokens ID,... or --resume FILE   whole text prefix or a matching pinned BF16/FP32 stream boundary
--start-layer N                   select an intermediate boundary from a traced --resume file
--stop-layer N                    exclusive layer end, 1..42 (default 1)
--output FILE                     write streams, IDs, trained draft KV, and hidden/logits at end 42
--terminal-head                   also capture a one-row FP32 vocabulary projection of the last normalized hidden row
--hy4-rope-cache FILE --hy4-rope-cache-sha256 HEX
                                  use the pinned text phase cache for CPU replay
--trace                           also record intermediate streams, routing and attention probes
--compare FILE                    compare output against oracle (at most one BF16 ULP, exact IDs)
--compare-sha256 HEX              trusted SHA-256 of the comparison capture
--resume-sha256 HEX               trusted SHA-256 of the input capture
--capture-trust audited|legacy-diagnostic
                                  with a checksum, audited verifies the full pinned shard proof
                                  legacy-diagnostic accepts historical checksum-anchored oracles
--math production|hf-eager        use the capture contract on resume/compare, otherwise production
--backend cuda|cuda-ordered|cpu-bf16|cpu-f32
                                  cuBLASLt (default), fixed-order SM80 BF16, or native host replay

hy4-replay serves one greedy text request at a time on two SM80s. Each output token replays
the prefix. The diagnostic backend supports up to 128 tokens and host-stages the rank handoff.
--backend cuda|cuda-ordered       cuBLASLt (default) or fixed-order SM80 BF16
--tokenizer-dir DIR               pinned Hy4 tokenizer and chat template
--listen ADDR                     default 127.0.0.1:18431
--max-context N                   request context cap, 1..128 (default 128)
--default-max-tokens N            default response length (default 16)
--thinking high|no_think          default reply mode (default high; on/off are aliases)"#;

#[derive(Default)]
struct PackageSource {
    file: Option<PathBuf>,
    digest: Option<String>,
}

struct Options {
    packages: [PackageSource; 2],
    checkpoint: PathBuf,
    library: Option<PathBuf>,
    devices: [i32; 2],
    split: usize,
    execute: bool,
    backend: Backend,
    boundary: Option<Boundary>,
    stop: usize,
    output: Option<PathBuf>,
    compare: Option<PathBuf>,
    checked_compare: Option<CheckedCapture>,
    capture_trust: Option<CaptureTrust>,
    resume_sha256: Option<String>,
    trace: bool,
    terminal_head: bool,
    rope_phase_cache: Option<RopePhaseSource>,
    tokenizer: Option<PathBuf>,
    listen: SocketAddr,
    serve: ServeConfig,
}

impl Options {
    fn parse(forward: bool, args: Vec<String>) -> Result<Self, String> {
        let mut opts = Self {
            packages: Default::default(),
            checkpoint: PathBuf::new(),
            library: None,
            devices: [0, 1],
            split: DEFAULT_SPLIT,
            execute: false,
            backend: Backend::Cuda,
            boundary: None,
            stop: if forward { 1 } else { LAYERS },
            output: None,
            compare: None,
            checked_compare: None,
            capture_trust: None,
            resume_sha256: None,
            trace: false,
            terminal_head: false,
            rope_phase_cache: None,
            tokenizer: None,
            listen: "127.0.0.1:18431".parse().unwrap(),
            serve: ServeConfig {
                model: "Hy4-flash-NVFP4".into(),
                max_context: MAX_PREFIX,
                default_max_tokens: 16,
                reply_format: ReplyFormat::Hy4,
                thinking: true,
                ..ServeConfig::default()
            },
        };
        let mut args = args.into_iter();
        let mut resume = None;
        let mut ids = None;
        let mut math_version = None;
        let mut start_layer = None;
        let mut compare_sha: Option<String> = None;
        let mut resume_sha: Option<String> = None;
        let (mut rope_path, mut rope_digest) = (None, None);
        while let Some(flag) = args.next() {
            let mut value = || {
                args.next()
                    .ok_or_else(|| format!("missing value for {flag}"))
            };
            match flag.as_str() {
                "--checkpoint-dir" => opts.checkpoint = value()?.into(),
                "--rank0-package" => opts.packages[0].file = Some(value()?.into()),
                "--rank1-package" => opts.packages[1].file = Some(value()?.into()),
                "--rank0-manifest-sha256" => opts.packages[0].digest = Some(value()?),
                "--rank1-manifest-sha256" => opts.packages[1].digest = Some(value()?),
                "--cublaslt" => opts.library = Some(value()?.into()),
                "--hy4-rope-cache" if forward => rope_path = Some(value()?.into()),
                "--hy4-rope-cache-sha256" if forward => rope_digest = Some(value()?),
                "--pp-split" => opts.split = value()?.parse().map_err(|_| "invalid pp split")?,
                "--device0" => opts.devices[0] = value()?.parse().map_err(|_| "invalid device0")?,
                "--device1" => opts.devices[1] = value()?.parse().map_err(|_| "invalid device1")?,
                "--execute" => opts.execute = true,
                "--backend" => {
                    opts.backend = match value()?.as_str() {
                        "cuda" => Backend::Cuda,
                        "cuda-ordered" => Backend::CudaOrdered,
                        "cpu-f32" if forward => Backend::CpuF32,
                        "cpu-bf16" if forward => Backend::CpuBf16,
                        "cpu-f32" | "cpu-bf16" => {
                            return Err("Hy4 replay server requires cuda or cuda-ordered".into());
                        }
                        s => return Err(format!("unknown Hy4 backend {s}")),
                    }
                }
                "--math" if forward => {
                    math_version = Some(match value()?.as_str() {
                        "production" => MathVersion::Production,
                        "hf-eager" => MathVersion::HfEager,
                        s => return Err(format!("unknown Hy4 math policy {s}")),
                    });
                }
                "--tokens" if forward && ids.is_none() && resume.is_none() => {
                    ids = Some(
                        value()?
                            .split(',')
                            .map(|s| s.parse::<i64>().map_err(|_| "invalid token ID"))
                            .collect::<Result<Vec<_>, _>>()?,
                    );
                }
                "--resume" if forward && ids.is_none() && resume.is_none() => {
                    resume = Some(PathBuf::from(value()?));
                }
                "--start-layer" if forward => {
                    start_layer = Some(value()?.parse().map_err(|_| "invalid start layer")?);
                }
                "--compare-sha256" if forward => compare_sha = Some(value()?),
                "--resume-sha256" if forward => resume_sha = Some(value()?),
                "--capture-trust" if forward => {
                    opts.capture_trust = Some(match value()?.as_str() {
                        "audited" => CaptureTrust::Audited,
                        "legacy-diagnostic" => CaptureTrust::LegacyDiagnostic,
                        _ => {
                            return Err(
                                "--capture-trust accepts audited or legacy-diagnostic".into()
                            );
                        }
                    })
                }
                "--stop-layer" if forward => {
                    opts.stop = value()?.parse().map_err(|_| "invalid stop layer")?
                }
                "--output" if forward => opts.output = Some(value()?.into()),
                "--compare" if forward => opts.compare = Some(value()?.into()),
                "--trace" if forward => opts.trace = true,
                "--terminal-head" if forward => opts.terminal_head = true,
                "--listen" if !forward => {
                    opts.listen = value()?.parse().map_err(|_| "invalid listen address")?
                }
                "--tokenizer-dir" if !forward => opts.tokenizer = Some(value()?.into()),
                "--max-context" if !forward => {
                    opts.serve.max_context = value()?.parse().map_err(|_| "invalid max context")?
                }
                "--default-max-tokens" if !forward => {
                    opts.serve.default_max_tokens =
                        value()?.parse().map_err(|_| "invalid default max tokens")?
                }
                "--thinking" if !forward => {
                    opts.serve.thinking = match value()?.as_str() {
                        "on" | "high" => true,
                        "off" | "no_think" => false,
                        _ => return Err("--thinking accepts high/on or no_think/off".into()),
                    }
                }
                _ => {
                    return Err(format!(
                        "unsupported or conflicting Hy4 argument {flag}; use --help"
                    ));
                }
            }
        }
        if opts.checkpoint.as_os_str().is_empty() {
            return Err("missing --checkpoint-dir".into());
        }
        if resume.is_none() && start_layer.is_some() {
            return Err("--start-layer requires --resume".into());
        }
        if forward {
            opts.rope_phase_cache = match (rope_path, rope_digest) {
                (Some(path), Some(sha)) if !opts.backend.uses_cuda() =>
                    Some(RopePhaseSource::new(path, sha)?),
                (None, None) => None,
                _ => return Err("a diagnostic RoPE cache requires a CPU backend, file and trusted SHA-256".into()),
            };
            if opts.terminal_head && opts.stop != LAYERS {
                return Err("--terminal-head requires the final target layer".into());
            }
            if (compare_sha.is_some() && opts.compare.is_none())
                || (resume_sha.is_some() && resume.is_none())
            {
                return Err("a capture SHA-256 requires its --compare or --resume file".into());
            }
            if (compare_sha.is_some() || resume_sha.is_some()) && opts.capture_trust.is_none() {
                opts.capture_trust = Some(CaptureTrust::Audited);
            }
            let same = resume.is_some() && resume == opts.compare;
            if same {
                if let (Some(a), Some(b)) = (&compare_sha, &resume_sha)
                    && !a.eq_ignore_ascii_case(b)
                {
                    return Err("conflicting SHA-256 anchors for the same capture".into());
                }
                if compare_sha.is_none() {
                    compare_sha = resume_sha.clone();
                }
                if resume_sha.is_none() {
                    resume_sha = compare_sha.clone();
                }
            }
            let checked = |path: &Path,
                           digest: Option<&str>|
             -> Result<Option<CheckedCapture>, String> {
                opts.capture_trust
                    .map(|trust| {
                        CheckedCapture::open(
                            path,
                            digest
                                .ok_or("checked captures require an externally supplied SHA-256")?,
                            trust,
                        )
                    })
                    .transpose()
            };
            if opts.capture_trust.is_some() && resume.is_none() && opts.compare.is_none() {
                return Err("--capture-trust requires --resume or --compare".into());
            }
            opts.checked_compare = opts
                .compare
                .as_deref()
                .map(|p| checked(p, compare_sha.as_deref()))
                .transpose()?
                .flatten();
            let oracle = match &opts.checked_compare {
                Some(file) => Some(file.policy()),
                None => opts
                    .compare
                    .as_deref()
                    .map(Boundary::capture_policy)
                    .transpose()?,
            };
            let state = if let Some(path) = resume.as_ref() {
                let input = if same {
                    None
                } else {
                    checked(path, resume_sha.as_deref())?
                };
                let source = if same {
                    opts.checked_compare.as_ref()
                } else {
                    input.as_ref()
                };
                match source {
                    Some(file) => {
                        opts.resume_sha256 = Some(file.sha256().to_owned());
                        file.replay_at(start_layer)?
                    }
                    None => Boundary::restore_at(path, start_layer)?,
                }
            } else {
                let ids = ids.ok_or("supply --tokens or --resume")?;
                Boundary::with_math(
                    ids,
                    math_version
                        .or(oracle.map(|(_, v)| v))
                        .unwrap_or(MathVersion::Production),
                )?
            };
            if state
                .arithmetic()
                .is_some_and(|v| v != opts.backend.arithmetic())
                || oracle.is_some_and(|(a, _)| a != opts.backend.arithmetic())
            {
                return Err("capture arithmetic differs from the requested backend".into());
            }
            if math_version.is_some_and(|v| v != state.math_version())
                || oracle.is_some_and(|(_, v)| v != state.math_version())
            {
                return Err("Hy4 math_version differs between the request and its captures".into());
            }
            opts.boundary = Some(state);
            let output = opts.output.as_deref().ok_or("missing --output")?;
            protect_sources(output, &opts, resume.as_deref())?;
        } else {
            if opts.tokenizer.is_none() {
                return Err("missing --tokenizer-dir".into());
            }
            if !(1..=MAX_PREFIX).contains(&opts.serve.max_context)
                || opts.serve.default_max_tokens == 0
            {
                return Err(format!(
                    "Hy4 requires --max-context in 1..={MAX_PREFIX} and positive default max tokens"
                ));
            }
        }
        Ok(opts)
    }

    fn layouts(&self, range: Range<usize>) -> Result<Vec<RankLayout>, String> {
        let spans = rank_spans(range, self.split)?;
        if self.backend.uses_cuda() && spans.len() == 2 && self.devices[0] == self.devices[1] {
            return Err("a two-rank CUDA forward needs distinct --device0 and --device1".into());
        }
        let mut layouts = Vec::new();
        for (rank, layers) in spans {
            let source = &self.packages[rank];
            let file = source
                .file
                .as_ref()
                .ok_or_else(|| format!("missing --rank{rank}-package"))?;
            let digest = source
                .digest
                .as_ref()
                .ok_or_else(|| format!("missing trusted --rank{rank}-manifest-sha256"))?;
            let device = self.devices[rank];
            if device < 0 {
                return Err(format!("invalid rank {rank} CUDA ordinal {device}"));
            }
            let weights = WeightLayout::inspect(file, digest, rank, self.split, layers)?;
            layouts.push(RankLayout {
                rank,
                device,
                weights,
            });
        }
        Ok(layouts)
    }
}

fn protect_sources(output: &Path, options: &Options, input: Option<&Path>) -> Result<(), String> {
    if let Ok(out) = output.canonicalize() {
        if options
            .checkpoint
            .canonicalize()
            .is_ok_and(|root| out.starts_with(root))
            || options
                .packages
                .iter()
                .filter_map(|p| p.file.as_deref())
                .chain(input)
                .chain(options.compare.as_deref())
                .chain(options.rope_phase_cache.as_ref().map(|source| source.path.as_path()))
                .any(|p| p.canonicalize().is_ok_and(|path| path == out))
        {
            return Err(
                "capture output would overwrite a checkpoint, package or input capture".into(),
            );
        }
    }
    Ok(())
}

pub async fn run(forward: bool, args: Vec<String>) -> Result<(), String> {
    if args.iter().any(|arg| arg == "--help" || arg == "-h") {
        println!("{USAGE}");
        return Ok(());
    }
    let mut options = Options::parse(forward, args)?;
    let start = options.boundary.as_ref().map_or(0, Boundary::next_layer);
    let layouts = options.layouts(start..options.stop)?;
    let plan:Vec<_> = layouts.iter().map(|r|json!({
        "rank":r.rank,"device":r.device,"layers":[r.weights.layers.start,r.weights.layers.end],
        "checkpoint_host_tensor_bytes":r.weights.host_source_bytes,"checkpoint_device_tensor_bytes":r.weights.device_source_bytes,
    })).collect();
    println!(
        "{}",
        json!({"mode":if forward {"hy4-forward"} else {"hy4-replay"},"execute":options.execute,
        "backend":options.backend.name(),"pp_split":options.split,"ranks":plan,"context_limit":options.serve.max_context,
        "capture_trust":options.capture_trust.map(CaptureTrust::name),"resume_sha256":options.resume_sha256,
        "compare_sha256":options.checked_compare.as_ref().map(CheckedCapture::sha256),
        "rope_phase_cache":options.rope_phase_cache.as_ref().map(|source|
            json!({"sha256":source.sha256,"version":ROPE_PHASE_CACHE_VERSION})),
        "matrix_tile_limit_elements":TILE_ELEMENTS,"cublas_workspace_bytes":if options.backend == Backend::Cuda {WORKSPACE_BYTES} else {0},
        "math_version":options.boundary.as_ref().map_or(MathVersion::Production, Boundary::math_version).tag(),
        "tokens":options.boundary.as_ref().map(|b| b.tokens().len())})
    );
    if !options.execute {
        return Ok(());
    }
    if forward {
        let mut engine = Hy4Executor::load(
            layouts,
            &options.checkpoint,
            options.backend,
            options.library,
        )?;
        if let Some(source) = &options.rope_phase_cache {
            engine.set_cpu_rope_cache(source, &options.checkpoint)?;
        }
        let mut state = options.boundary.take().unwrap();
        engine.forward(&mut state, options.trace)?;
        if options.terminal_head {
            engine.capture_terminal_logits(&mut state)?;
        }
        let output = options.output.as_deref().unwrap();
        let comparison = match &options.checked_compare {
            Some(file) => Some(file.compare(&state)),
            None => options.compare.as_ref().map(|p| state.compare(p)),
        };
        state.save(output, options.backend)?;
        println!(
            "{}",
            json!({"output":output,"layers":[start,options.stop],"backend":options.backend.name(),
                   "terminal_head":options.terminal_head})
        );
        if let Some(result) = comparison {
            let (report, pass) = result?;
            println!("{report}");
            if !pass {
                return Err("Hy4 parity gate failed; capture written".into());
            }
        }
        return Ok(());
    }
    let max_context = options.serve.max_context;
    let tokenizer_dir = options.tokenizer.unwrap();
    let worker = spawn_worker(vec![EOS], move || {
        let tokenizer = Hy4Tokenizer::load(&tokenizer_dir)?;
        let executor = Hy4Executor::load(
            layouts,
            &options.checkpoint,
            options.backend,
            options.library,
        )?;
        Ok((
            Box::new(Hy4Engine {
                executor,
                max_context,
            }),
            Box::new(tokenizer.clone()),
            Box::new(tokenizer),
        ))
    })?;
    let server =
        Server::start(options.listen, options.serve, &worker).map_err(|e| e.to_string())?;
    println!(
        "Hy4 short-prefix replay worker listening on http://{}",
        server.address
    );
    std::future::pending::<()>().await;
    Ok(())
}

struct Hy4Engine {
    executor: Hy4Executor,
    max_context: usize,
}

impl Engine for Hy4Engine {
    fn validate(&self, prompt_tokens: usize, max_tokens: usize) -> Result<(), ApiError> {
        if prompt_tokens == 0
            || prompt_tokens
                .checked_add(max_tokens)
                .is_none_or(|n| n > self.max_context)
        {
            return Err(ApiError::bad_request(format!(
                "Hy4 needs a nonempty text prompt and room for its reply in {} tokens",
                self.max_context
            )));
        }
        Ok(())
    }
    fn generate(
        &mut self,
        prompt: &[i64],
        max: usize,
        eos: &[i64],
        emit: &mut dyn FnMut(&[i32]) -> bool,
    ) -> Result<GenerateOutcome, ApiError> {
        self.generate_with_cancel(prompt, max, eos, emit, &mut || false)
    }
    fn generate_with_cancel(
        &mut self,
        prompt: &[i64],
        max: usize,
        eos: &[i64],
        emit: &mut dyn FnMut(&[i32]) -> bool,
        cancel: &mut dyn FnMut() -> bool,
    ) -> Result<GenerateOutcome, ApiError> {
        self.validate(prompt.len(), max)?;
        hy4::validate_prefix(prompt).map_err(ApiError::bad_request)?;
        let mut ids = prompt.to_vec();
        for _ in 0..max {
            let Some(token) = self
                .executor
                .next_token(&ids, cancel)
                .map_err(ApiError::internal)?
            else {
                return Ok(GenerateOutcome::Aborted);
            };
            if !emit(&[token]) {
                return Ok(GenerateOutcome::Aborted);
            }
            ids.push(i64::from(token));
            if eos.contains(&i64::from(token)) {
                return Ok(GenerateOutcome::Finished { stop: true });
            }
        }
        Ok(GenerateOutcome::Finished { stop: false })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replay_defaults_to_high_with_explicit_no_think_override() {
        let parse = |extra: &[&str]| {
            Options::parse(
                false,
                ["--checkpoint-dir", "model", "--tokenizer-dir", "tok"]
                    .into_iter()
                    .chain(extra.iter().copied())
                    .map(str::to_owned)
                    .collect(),
            )
            .unwrap()
        };
        assert!(parse(&[]).serve.thinking);
        assert!(!parse(&["--thinking", "no_think"]).serve.thinking);
        assert!(!parse(&["--thinking", "off"]).serve.thinking);
        assert_eq!(
            parse(&["--backend", "cuda-ordered"]).backend,
            Backend::CudaOrdered
        );
        assert!(!parse(&[]).execute);
    }
}
