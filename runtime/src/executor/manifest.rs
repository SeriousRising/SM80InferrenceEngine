use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use crate::execution_package::sha256;

use super::ExecutorError;
use super::grid::Grid;

#[derive(Clone, Debug)]
pub(crate) struct KernelManifest {
    pub architecture: u32,
    pub kernels: Vec<KernelSpec>,
    native_cuda: bool,
}

#[derive(Clone, Debug)]
pub(crate) struct KernelSpec {
    pub name: String,
    pub entry_symbol: String,
    pub arguments: Vec<KernelArgument>,
    pub grid: Grid,
    pub cubin: String,
    pub sha256: [u8; 32],
    pub num_warps: u32,
    pub shared_memory_bytes: u32,
    /// Alternative tile builds with the same arguments; `name` holds the variant label.
    pub variants: Vec<KernelSpec>,
    /// Integer compile-time constants, plus strictly checked boolean flags for optional QSA builds.
    pub constexprs: BTreeMap<String, u32>,
}

type CubinImage = (Arc<[u8]>, [u8; 32]);
type CubinSlot = Arc<Mutex<Option<CubinImage>>>;
pub(super) type VerifiedCubins = HashMap<String, CubinImage>;

/// One engine startup takes one host snapshot of each cubin. Each pack still checks
/// its own expected digest and loads a separate CUDA module in its own context.
#[derive(Clone, Default)]
pub(crate) struct StartupCubins(Arc<Mutex<HashMap<PathBuf, CubinSlot>>>);

thread_local! {
    static STARTUP_CUBINS: RefCell<Option<StartupCubins>> = const { RefCell::new(None) };
}

impl StartupCubins {
    pub(crate) fn during<T>(&self, load: impl FnOnce() -> T) -> T {
        struct Restore(Option<StartupCubins>);
        impl Drop for Restore {
            fn drop(&mut self) {
                STARTUP_CUBINS.replace(self.0.take());
            }
        }
        let _restore = Restore(STARTUP_CUBINS.replace(Some(self.clone())));
        load()
    }
}

pub(super) fn cubin_image(path: &Path) -> Result<CubinImage, ExecutorError> {
    let read = || {
        let _time = crate::hy4_startup::span("kernel_image_read_sha");
        let bytes = std::fs::read(path).map_err(|source| ExecutorError::Io {
            path: path.to_owned(),
            source,
        })?;
        let digest = *sha256(&bytes).as_bytes();
        Ok((Arc::from(bytes), digest))
    };
    STARTUP_CUBINS.with_borrow(|scope| {
        let Some(cache) = scope else {
            return read();
        };
        // Different paths can be read and hashed concurrently. A given path has
        // one loading slot, shared by rank 0, rank 1 and the drafter.
        let slot = cache
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entry(path.to_owned())
            .or_default()
            .clone();
        let mut cached = slot.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(image) = cached.as_ref() {
            return Ok(image.clone());
        }
        let image = read()?;
        *cached = Some(image.clone());
        Ok(image)
    })
}

pub(super) fn credit_uncached_cubin(path: &Path, size: usize) {
    if crate::hy4_startup::enabled() && STARTUP_CUBINS.with_borrow(Option::is_none) {
        crate::hy4_startup::verified("kernel_image_read_sha", path, size as u64);
    }
}

pub(super) fn verify_cubins<'a>(
    directory: &Path,
    specs: impl IntoIterator<Item = &'a KernelSpec>,
) -> Result<VerifiedCubins, ExecutorError> {
    let mut images = VerifiedCubins::new();
    for spec in specs {
        if !images.contains_key(&spec.cubin) {
            let path = directory.join(&spec.cubin);
            images.insert(spec.cubin.clone(), cubin_image(&path)?);
        }
        if images[&spec.cubin].1 != spec.sha256 {
            return Err(ExecutorError::KernelHashMismatch(spec.name.clone()));
        }
    }
    if crate::hy4_startup::enabled() {
        for (name, (bytes, _)) in &images {
            credit_uncached_cubin(&directory.join(name), bytes.len());
        }
    }
    Ok(images)
}

/// Tuning-table name for a kernel's top-level build.
pub(crate) const DEFAULT_VARIANT: &str = "default";

/// Manifest constexpr marker indicating a kernel handles dual `[E, 2]` gate/up NVFP4 w13 global
/// scales (0 or absent = legacy single-scale, 1 = dual gate/up scales).
pub(crate) const DUAL_W13_GLOBAL_SCALE_KEY: &str = "dual_w13_global_scale";

impl KernelSpec {
    pub(crate) fn dual_w13_global_scale(&self) -> Result<bool, ExecutorError> {
        self.dual_w13_global_scale_labeled(&self.name)
    }

    pub(crate) fn dual_w13_global_scale_labeled(&self, label: &str) -> Result<bool, ExecutorError> {
        match self.constexprs.get(DUAL_W13_GLOBAL_SCALE_KEY).copied() {
            None | Some(0) => Ok(false),
            Some(1) => Ok(true),
            Some(other) => Err(ExecutorError::Manifest(format!(
                "invalid {DUAL_W13_GLOBAL_SCALE_KEY}={other} for {label}"
            ))),
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct KernelArgument {
    pub name: String,
    pub argument_type: String,
}

impl KernelManifest {
    pub(super) fn read_native(directory: &Path, pack: &str) -> Result<Self, ExecutorError> {
        let path = directory.join("manifest.json");
        let text = std::fs::read_to_string(&path).map_err(|source| ExecutorError::Io {
            path: path.clone(),
            source,
        })?;
        let manifest = Self::parse_any(&text)?;
        if !manifest.is_native_cuda() {
            return Err(ExecutorError::Manifest(format!(
                "{pack} kernel set must use sm80-cuda-kernels/v1 format"
            )));
        }
        Ok(manifest)
    }

    pub(super) fn is_native_cuda(&self) -> bool {
        self.native_cuda
    }

    /// Validates that this kernel pack's compiled SM architecture can execute on `info`.
    /// SM80 cubins run on SM80 and SM86 (Ampere forward compatibility); SM86 cubins run only on SM86.
    pub(crate) fn validate_device(
        &self,
        info: &crate::cuda::DeviceInfo,
    ) -> Result<(), ExecutorError> {
        let cc = (info.compute_capability_major, info.compute_capability_minor);
        match (cc, self.architecture) {
            ((8, 0), 80) | ((8, 6), 80 | 86) => Ok(()),
            ((8, 0), 86) => Err(ExecutorError::Manifest(format!(
                "kernel pack targets sm_86, which cannot run on SM80 device {}",
                info.ordinal
            ))),
            _ => Err(ExecutorError::Manifest(format!(
                "kernel pack targets sm_{}, incompatible with device {} (SM{}{})",
                self.architecture,
                info.ordinal,
                info.compute_capability_major,
                info.compute_capability_minor
            ))),
        }
    }

    /// Whether every `nvfp4_gate_up*` kernel build (default and all variants) in a layer-0 Triton
    /// manifest declares `dual_w13_global_scale == 1`. Returns `Ok(false)` on legacy packs where
    /// all `nvfp4_gate_up*` builds omit the flag (or set `0`), and rejects invalid values (`> 1`)
    /// or mixed legacy/dual builds within the same pack.
    pub(crate) fn triton_gate_up_dual_w13_global_scale(&self) -> Result<bool, ExecutorError> {
        let mut saw_gate_up = false;
        let mut dual: Option<bool> = None;
        for spec in self
            .kernels
            .iter()
            .filter(|spec| spec.name == "nvfp4_gate_up" || spec.name.starts_with("nvfp4_gate_up_"))
        {
            saw_gate_up = true;
            for (label, build) in std::iter::once((spec.name.clone(), spec)).chain(
                spec.variants
                    .iter()
                    .map(|variant| (format!("{}/{}", spec.name, variant.name), variant)),
            ) {
                let flag = build.dual_w13_global_scale_labeled(&label)?;
                if let Some(expected) = dual {
                    if flag != expected {
                        return Err(ExecutorError::Manifest(format!(
                            "layer0 Triton pack has mixed {DUAL_W13_GLOBAL_SCALE_KEY} values across \
                             nvfp4_gate_up builds ({label} has {flag}, expected {expected}); \
                             rebuild the layer0 Triton kernel pack"
                        )));
                    }
                } else {
                    dual = Some(flag);
                }
            }
        }
        Ok(saw_gate_up && dual.unwrap_or(false))
    }

    pub(crate) fn parse(text: &str) -> Result<Self, ExecutorError> {
        let manifest = Self::parse_any(text)?;
        // Layer-0 builds have 18 kernels, PLE, MoE alignment, the final-head argmax, two
        // BF16 GEMV split-K stages, five fused-HC stages, two fused-GDN stages, three
        // chunk-prefill GDN stages, the small-GEMM split-K stage, the commit restore, the
        // drafter's hidden norm, and up to five optional Wave Q27 k8 entries.
        if manifest.native_cuda || !(18..=42).contains(&manifest.kernels.len()) {
            return Err(ExecutorError::Manifest(format!(
                "expected 18..=42 kernels, found {}",
                manifest.kernels.len()
            )));
        }
        Ok(manifest)
    }

    /// Any kernel set (the QSA build has its own); callers check the names they need.
    pub(crate) fn parse_any(text: &str) -> Result<Self, ExecutorError> {
        Self::parse_with_strict_kernels(text, &[])
    }

    pub(super) fn parse_with_strict_kernels(
        text: &str,
        strict_kernels: &[&str],
    ) -> Result<Self, ExecutorError> {
        let root = JsonParser::new(text).parse()?;
        let root = object(&root, "root")?;
        let format = string(required(root, "format")?, "format")?;
        let native_cuda = match format {
            "sm80-triton-kernels/v1" => false,
            "sm80-cuda-kernels/v1" => true,
            _ => {
                return Err(ExecutorError::Manifest(
                    "unsupported kernel manifest format".to_owned(),
                ));
            }
        };
        let target = object(required(root, "target")?, "target")?;
        let architecture = number(required(target, "architecture")?, "target.architecture")?;
        if string(required(target, "backend")?, "target.backend")? != "cuda"
            || !matches!(architecture, 80 | 86)
            || number(required(target, "warp_size")?, "target.warp_size")? != 32
        {
            return Err(ExecutorError::Manifest(
                "kernel target must be CUDA sm_80 or sm_86 with 32-thread warps".to_owned(),
            ));
        }
        let entries = array(required(root, "kernels")?, "kernels")?;
        let mut names = HashSet::new();
        let mut kernels = Vec::with_capacity(entries.len());
        for entry in entries {
            let entry = object(entry, "kernel")?;
            let name = string(required(entry, "name")?, "kernel.name")?.to_owned();
            if !names.insert(name.clone()) {
                return Err(ExecutorError::Manifest(format!("duplicate kernel {name}")));
            }
            let arguments = array(required(entry, "arguments")?, "kernel.arguments")?
                .iter()
                .map(|argument| {
                    let argument = object(argument, "kernel argument")?;
                    Ok(KernelArgument {
                        name: string(required(argument, "name")?, "argument.name")?.to_owned(),
                        argument_type: string(required(argument, "type")?, "argument.type")?
                            .to_owned(),
                    })
                })
                .collect::<Result<Vec<_>, ExecutorError>>()?;
            let strict = strict_kernels.contains(&name.as_str());
            let mut spec =
                compiled_kernel(native_cuda, strict, entry, name.clone(), arguments.clone())?;
            if let Some(variants) = entry.get("variants") {
                let mut labels = HashSet::new();
                for variant in array(variants, "kernel.variants")? {
                    let variant = object(variant, "kernel variant")?;
                    let label = string(required(variant, "name")?, "variant.name")?.to_owned();
                    if label.is_empty()
                        || label == DEFAULT_VARIANT
                        || label.contains(['/', '\0'])
                        || !labels.insert(label.clone())
                    {
                        return Err(ExecutorError::Manifest(format!(
                            "invalid or duplicate variant {label:?} for {name}"
                        )));
                    }
                    spec.variants.push(compiled_kernel(
                        native_cuda,
                        strict,
                        variant,
                        label,
                        arguments.clone(),
                    )?);
                }
            }
            kernels.push(spec);
        }
        Ok(Self {
            architecture,
            kernels,
            native_cuda,
        })
    }
}

/// Fields every compiled cubin carries, for a kernel's default build and each tile variant.
fn compiled_kernel(
    native_cuda: bool,
    strict: bool,
    entry: &BTreeMap<String, Json>,
    name: String,
    arguments: Vec<KernelArgument>,
) -> Result<KernelSpec, ExecutorError> {
    let cubin = string(required(entry, "cubin")?, "kernel.cubin")?.to_owned();
    if cubin.is_empty() || cubin.contains(['/', '\\', '\0']) || cubin == "." || cubin == ".." {
        return Err(ExecutorError::Manifest(format!(
            "unsafe cubin path for {name}"
        )));
    }
    let hidden = array(
        required(entry, "hidden_arguments")?,
        "kernel.hidden_arguments",
    )?;
    let hidden_names = hidden
        .iter()
        .map(|argument| {
            let argument = object(argument, "hidden argument")?;
            let hidden_name = string(required(argument, "name")?, "hidden.name")?;
            if strict && string(required(argument, "type")?, "hidden.type")? != "*i8" {
                return Err(ExecutorError::Manifest(format!(
                    "{name} has an invalid hidden argument type for {hidden_name}"
                )));
            }
            // Scratch-using kernels would need a per-launch buffer the executor does not allocate yet.
            if number(required(argument, "bytes")?, "hidden.bytes")? != 0 {
                return Err(ExecutorError::Manifest(format!(
                    "{name} needs Triton {hidden_name} memory, which the executor does not provide"
                )));
            }
            Ok(hidden_name)
        })
        .collect::<Result<Vec<_>, ExecutorError>>()?;
    let expected_hidden: &[&str] = if native_cuda {
        &[]
    } else {
        &["global_scratch", "profile_scratch"]
    };
    if hidden_names != expected_hidden {
        return Err(ExecutorError::Manifest(format!(
            "{name} has the wrong hidden kernel parameters"
        )));
    }
    let num_warps = number(required(entry, "num_warps")?, "kernel.num_warps")?;
    if num_warps == 0 || num_warps > 32 {
        return Err(ExecutorError::Manifest(format!(
            "invalid num_warps for {name}"
        )));
    }
    let shared_memory_bytes = number(
        required(entry, "shared_memory_bytes")?,
        "kernel.shared_memory_bytes",
    )?;
    if !native_cuda && shared_memory_bytes > 48 * 1024 {
        return Err(ExecutorError::Manifest(format!(
            "{name} needs {shared_memory_bytes} bytes of shared memory, above 48 KiB"
        )));
    }
    let full80_flag = if strict {
        match name.as_str() {
            super::qsa::FULL80_SCORES => Some("STOCK_COLUMNS"),
            super::qsa::FULL80_ATTENTION | super::qsa::DECODE_FAST_ATTENTION_SPLIT => {
                Some("DIRECT")
            }
            _ => None,
        }
    } else {
        None
    };
    let require_two_stage = full80_flag.is_some()
        || (strict && super::qsa::DECODE_FAST_KERNEL_NAMES.contains(&name.as_str()));
    if require_two_stage
        && (native_cuda || number(required(entry, "num_stages")?, "kernel.num_stages")? != 2)
    {
        return Err(ExecutorError::Manifest(format!(
            "{name} requires a two-stage Triton build"
        )));
    }
    let mut constexprs = BTreeMap::new();
    if let Some(values) = entry.get("constexprs") {
        for (key, value) in object(values, "kernel.constexprs")? {
            if full80_flag == Some(key.as_str()) {
                let Json::Bool(enabled) = value else {
                    return Err(ExecutorError::Manifest(format!(
                        "{name} {key} must be a boolean"
                    )));
                };
                constexprs.insert(key.clone(), u32::from(*enabled));
            } else if strict || matches!(value, Json::Number(_)) {
                constexprs.insert(key.clone(), number(value, "kernel.constexprs")?);
            }
        }
    }
    let spec = KernelSpec {
        constexprs,
        grid: Grid::parse(string(required(entry, "grid")?, "kernel.grid")?)?,
        name,
        entry_symbol: string(required(entry, "entry_symbol")?, "kernel.entry_symbol")?.to_owned(),
        arguments,
        cubin,
        sha256: parse_sha256(string(required(entry, "sha256")?, "kernel.sha256")?)?,
        num_warps,
        shared_memory_bytes,
        variants: Vec::new(),
    };
    if spec.entry_symbol.is_empty() || spec.entry_symbol.contains('\0') {
        return Err(ExecutorError::Manifest(
            "entry symbol is empty or contains NUL".to_owned(),
        ));
    }
    Ok(spec)
}

fn parse_sha256(text: &str) -> Result<[u8; 32], ExecutorError> {
    if text.len() != 64
        || !text
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    {
        return Err(ExecutorError::Manifest(
            "kernel SHA-256 must be 64 lowercase hexadecimal digits".to_owned(),
        ));
    }
    let mut digest = [0; 32];
    for (index, byte) in digest.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&text[index * 2..index * 2 + 2], 16)
            .map_err(|_| ExecutorError::Manifest("invalid kernel SHA-256".to_owned()))?;
    }
    Ok(digest)
}

fn required<'a>(object: &'a BTreeMap<String, Json>, key: &str) -> Result<&'a Json, ExecutorError> {
    object
        .get(key)
        .ok_or_else(|| ExecutorError::Manifest(format!("missing {key}")))
}

fn object<'a>(value: &'a Json, what: &str) -> Result<&'a BTreeMap<String, Json>, ExecutorError> {
    match value {
        Json::Object(value) => Ok(value),
        _ => Err(ExecutorError::Manifest(format!("{what} must be an object"))),
    }
}

fn array<'a>(value: &'a Json, what: &str) -> Result<&'a [Json], ExecutorError> {
    match value {
        Json::Array(value) => Ok(value),
        _ => Err(ExecutorError::Manifest(format!("{what} must be an array"))),
    }
}

fn string<'a>(value: &'a Json, what: &str) -> Result<&'a str, ExecutorError> {
    match value {
        Json::String(value) => Ok(value),
        _ => Err(ExecutorError::Manifest(format!("{what} must be a string"))),
    }
}

fn number(value: &Json, what: &str) -> Result<u32, ExecutorError> {
    match value {
        Json::Number(value) => value
            .parse()
            .map_err(|_| ExecutorError::Manifest(format!("{what} must be a u32"))),
        _ => Err(ExecutorError::Manifest(format!("{what} must be a number"))),
    }
}

#[derive(Debug)]
enum Json {
    Null,
    Bool(bool),
    Number(String),
    String(String),
    Array(Vec<Self>),
    Object(BTreeMap<String, Self>),
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    position: usize,
}

impl<'a> JsonParser<'a> {
    fn new(text: &'a str) -> Self {
        Self {
            bytes: text.as_bytes(),
            position: 0,
        }
    }

    fn parse(mut self) -> Result<Json, ExecutorError> {
        let value = self.value(0)?;
        self.whitespace();
        if self.position != self.bytes.len() {
            return self.error("trailing JSON input");
        }
        Ok(value)
    }

    fn value(&mut self, depth: usize) -> Result<Json, ExecutorError> {
        if depth > 32 {
            return self.error("JSON nesting exceeds 32");
        }
        self.whitespace();
        match self.bytes.get(self.position).copied() {
            Some(b'{') => self.object(depth + 1),
            Some(b'[') => self.array(depth + 1),
            Some(b'"') => self.string().map(Json::String),
            Some(b't') => {
                self.literal(b"true")?;
                Ok(Json::Bool(true))
            }
            Some(b'f') => {
                self.literal(b"false")?;
                Ok(Json::Bool(false))
            }
            Some(b'n') => {
                self.literal(b"null")?;
                Ok(Json::Null)
            }
            Some(b'-' | b'0'..=b'9') => self.number().map(Json::Number),
            _ => self.error("expected a JSON value"),
        }
    }

    fn object(&mut self, depth: usize) -> Result<Json, ExecutorError> {
        self.position += 1;
        let mut values = BTreeMap::new();
        self.whitespace();
        if self.consume(b'}') {
            return Ok(Json::Object(values));
        }
        loop {
            self.whitespace();
            if self.bytes.get(self.position) != Some(&b'"') {
                return self.error("expected an object key");
            }
            let key = self.string()?;
            self.whitespace();
            self.expect(b':')?;
            let value = self.value(depth)?;
            if values.insert(key, value).is_some() {
                return self.error("duplicate object key");
            }
            self.whitespace();
            if self.consume(b'}') {
                return Ok(Json::Object(values));
            }
            self.expect(b',')?;
        }
    }

    fn array(&mut self, depth: usize) -> Result<Json, ExecutorError> {
        self.position += 1;
        let mut values = Vec::new();
        self.whitespace();
        if self.consume(b']') {
            return Ok(Json::Array(values));
        }
        loop {
            values.push(self.value(depth)?);
            self.whitespace();
            if self.consume(b']') {
                return Ok(Json::Array(values));
            }
            self.expect(b',')?;
        }
    }

    fn string(&mut self) -> Result<String, ExecutorError> {
        self.expect(b'"')?;
        let mut output = String::new();
        let mut start = self.position;
        loop {
            let byte = self
                .bytes
                .get(self.position)
                .copied()
                .ok_or_else(|| self.make_error("unterminated string"))?;
            match byte {
                b'"' => {
                    let text = std::str::from_utf8(&self.bytes[start..self.position])
                        .map_err(|_| self.make_error("string is not UTF-8"))?;
                    output.push_str(text);
                    self.position += 1;
                    return Ok(output);
                }
                b'\\' => {
                    let text = std::str::from_utf8(&self.bytes[start..self.position])
                        .map_err(|_| self.make_error("string is not UTF-8"))?;
                    output.push_str(text);
                    self.position += 1;
                    let escaped = self
                        .bytes
                        .get(self.position)
                        .copied()
                        .ok_or_else(|| self.make_error("unterminated escape"))?;
                    self.position += 1;
                    match escaped {
                        b'"' => output.push('"'),
                        b'\\' => output.push('\\'),
                        b'/' => output.push('/'),
                        b'b' => output.push('\u{8}'),
                        b'f' => output.push('\u{c}'),
                        b'n' => output.push('\n'),
                        b'r' => output.push('\r'),
                        b't' => output.push('\t'),
                        b'u' => {
                            let first = self.hex_quad()?;
                            let scalar = if (0xd800..0xdc00).contains(&first) {
                                if self.bytes.get(self.position..self.position + 2) != Some(b"\\u")
                                {
                                    return self.error("unpaired high surrogate");
                                }
                                self.position += 2;
                                let second = self.hex_quad()?;
                                if !(0xdc00..0xe000).contains(&second) {
                                    return self.error("invalid low surrogate");
                                }
                                0x10000 + ((first - 0xd800) << 10) + (second - 0xdc00)
                            } else if (0xdc00..0xe000).contains(&first) {
                                return self.error("unpaired low surrogate");
                            } else {
                                first
                            };
                            output.push(
                                char::from_u32(scalar)
                                    .ok_or_else(|| self.make_error("invalid Unicode escape"))?,
                            );
                        }
                        _ => return self.error("invalid string escape"),
                    }
                    start = self.position;
                }
                0..=31 => return self.error("control byte in string"),
                _ => self.position += 1,
            }
        }
    }

    fn hex_quad(&mut self) -> Result<u32, ExecutorError> {
        let end = self.position.checked_add(4);
        let digits = end
            .and_then(|end| self.bytes.get(self.position..end))
            .ok_or_else(|| self.make_error("short Unicode escape"))?;
        let text = std::str::from_utf8(digits).map_err(|_| self.make_error("invalid escape"))?;
        let value =
            u32::from_str_radix(text, 16).map_err(|_| self.make_error("invalid Unicode escape"))?;
        self.position += 4;
        Ok(value)
    }

    fn number(&mut self) -> Result<String, ExecutorError> {
        let start = self.position;
        self.consume(b'-');
        if self.consume(b'0') {
            if self
                .bytes
                .get(self.position)
                .is_some_and(u8::is_ascii_digit)
            {
                return self.error("leading zero in number");
            }
        } else {
            self.digits()?;
        }
        if self.consume(b'.') {
            self.digits()?;
        }
        if self.consume(b'e') || self.consume(b'E') {
            let _ = self.consume(b'+') || self.consume(b'-');
            self.digits()?;
        }
        String::from_utf8(self.bytes[start..self.position].to_vec())
            .map_err(|_| self.make_error("invalid number"))
    }

    fn digits(&mut self) -> Result<(), ExecutorError> {
        let start = self.position;
        while self
            .bytes
            .get(self.position)
            .is_some_and(u8::is_ascii_digit)
        {
            self.position += 1;
        }
        if self.position == start {
            return self.error("expected digits");
        }
        Ok(())
    }

    fn literal(&mut self, literal: &[u8]) -> Result<(), ExecutorError> {
        if self.bytes.get(self.position..self.position + literal.len()) == Some(literal) {
            self.position += literal.len();
            Ok(())
        } else {
            self.error("invalid literal")
        }
    }

    fn whitespace(&mut self) {
        while self
            .bytes
            .get(self.position)
            .is_some_and(u8::is_ascii_whitespace)
        {
            self.position += 1;
        }
    }

    fn consume(&mut self, expected: u8) -> bool {
        if self.bytes.get(self.position) == Some(&expected) {
            self.position += 1;
            true
        } else {
            false
        }
    }

    fn expect(&mut self, expected: u8) -> Result<(), ExecutorError> {
        if self.consume(expected) {
            Ok(())
        } else {
            self.error("unexpected JSON punctuation")
        }
    }

    fn error<T>(&self, message: &str) -> Result<T, ExecutorError> {
        Err(self.make_error(message))
    }

    fn make_error(&self, message: &str) -> ExecutorError {
        ExecutorError::Manifest(format!("{message} at byte {}", self.position))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda::DeviceInfo;

    fn minimal_manifest(format: &str, architecture: u32) -> String {
        let hidden = if format == "sm80-cuda-kernels/v1" {
            "[]"
        } else {
            r#"[{"name":"global_scratch","type":"*i8","bytes":0},{"name":"profile_scratch","type":"*i8","bytes":0}]"#
        };
        format!(
            r#"{{
  "format": "{format}",
  "target": {{"backend": "cuda", "architecture": {architecture}, "warp_size": 32}},
  "kernels": [{{
    "name": "dummy_kernel",
    "entry_symbol": "dummy_kernel",
    "arguments": [{{"name": "x", "type": "*bf16"}}],
    "hidden_arguments": {hidden},
    "constexprs": {{}},
    "num_warps": 4,
    "num_stages": 2,
    "shared_memory_bytes": 0,
    "grid": "(1, 1, 1)",
    "cubin": "dummy.cubin",
    "sha256": "{sha}"
  }}]
}}"#,
            sha = "0".repeat(64)
        )
    }

    #[test]
    fn parse_accepts_sm80_and_sm86_and_rejects_other_architectures() {
        for format in ["sm80-cuda-kernels/v1", "sm80-triton-kernels/v1"] {
            let m80 = KernelManifest::parse_any(&minimal_manifest(format, 80)).unwrap();
            assert_eq!(m80.architecture, 80);
            let m86 = KernelManifest::parse_any(&minimal_manifest(format, 86)).unwrap();
            assert_eq!(m86.architecture, 86);
            for unsupported in [70, 75, 87, 89, 90] {
                let err = KernelManifest::parse_any(&minimal_manifest(format, unsupported))
                    .unwrap_err();
                assert!(
                    err.to_string().contains("sm_80 or sm_86"),
                    "unexpected error for arch {unsupported}: {err}"
                );
            }
        }
    }

    #[test]
    fn validate_device_ampere_compatibility_matrix() {
        let m80 = KernelManifest::parse_any(&minimal_manifest("sm80-cuda-kernels/v1", 80)).unwrap();
        let m86 = KernelManifest::parse_any(&minimal_manifest("sm80-cuda-kernels/v1", 86)).unwrap();

        let dev = |major, minor| DeviceInfo {
            ordinal: 0,
            compute_capability_major: major,
            compute_capability_minor: minor,
        };

        // SM80 cubins run on SM80 and SM86.
        m80.validate_device(&dev(8, 0)).unwrap();
        m80.validate_device(&dev(8, 6)).unwrap();

        // SM86 cubins run on SM86 and are rejected on SM80.
        m86.validate_device(&dev(8, 6)).unwrap();
        let sm86_on_sm80 = m86.validate_device(&dev(8, 0)).unwrap_err().to_string();
        assert!(sm86_on_sm80.contains("sm_86"), "{sm86_on_sm80}");
        assert!(sm86_on_sm80.contains("SM80"), "{sm86_on_sm80}");

        // Non-Ampere or unsupported compute capabilities are rejected for both.
        for (major, minor) in [(7, 5), (8, 7), (8, 9), (9, 0)] {
            assert!(m80.validate_device(&dev(major, minor)).is_err());
            assert!(m86.validate_device(&dev(major, minor)).is_err());
        }
    }
}
