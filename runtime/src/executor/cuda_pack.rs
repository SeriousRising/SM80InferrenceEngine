//! The steps every loader of a CUDA kernel pack shares: read the manifest, check which kernels
//! it has, check each kernel against the ABI the launch code expects and load the functions.
//! Also the launch steps the backends share.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use crate::cuda::{Context, Function, KernelArg, LaunchConfig, Module, Stream};

use super::ExecutorError;
use super::grid::{Grid, GridVariables};
use super::manifest::{KernelManifest, KernelSpec, VerifiedCubins};

/// Reads `directory/manifest.json` and checks that its kernels can run on this device.
pub(super) fn read_manifest(
    ctx: &Context,
    directory: &Path,
) -> Result<KernelManifest, ExecutorError> {
    let path = directory.join("manifest.json");
    let text =
        std::fs::read_to_string(&path).map_err(|source| ExecutorError::Io { path, source })?;
    let manifest = KernelManifest::parse_any(&text)?;
    manifest.validate_device(&ctx.device_info())?;
    Ok(manifest)
}

/// [`read_manifest`] for a pack that must hold native CUDA kernels, not Triton ones.
pub(super) fn read_native_manifest(
    ctx: &Context,
    directory: &Path,
    pack: &str,
) -> Result<KernelManifest, ExecutorError> {
    let manifest = read_manifest(ctx, directory)?;
    if !manifest.is_native_cuda() {
        return Err(ExecutorError::Manifest(format!(
            "{pack} kernel set must use format sm80-cuda-kernels/v1"
        )));
    }
    Ok(manifest)
}

/// Fails on the first of `names` the pack lacks.
pub(super) fn require_kernels(
    specs: &HashMap<String, KernelSpec>,
    pack: &str,
    names: &[&str],
) -> Result<(), ExecutorError> {
    for name in names {
        if !specs.contains_key(*name) {
            return Err(ExecutorError::Manifest(format!(
                "{pack} kernel set is missing {name}"
            )));
        }
    }
    Ok(())
}

/// [`require_kernels`] for optional kernels that `option` switches on.
pub(super) fn require_kernels_for(
    option: &str,
    specs: &HashMap<String, KernelSpec>,
    pack: &str,
    names: &[&str],
) -> Result<(), ExecutorError> {
    for name in names {
        if !specs.contains_key(*name) {
            return Err(ExecutorError::Manifest(format!(
                "{option} requires {name} in {pack} kernel set \
                 (rebuild with tools/build_kernels.py --set {pack})"
            )));
        }
    }
    Ok(())
}

/// Whether the pack has some of `names` but not all.
pub(super) fn has_only_some(specs: &HashMap<String, KernelSpec>, names: &[&str]) -> bool {
    let present = names
        .iter()
        .filter(|name| specs.contains_key(**name))
        .count();
    present != 0 && present != names.len()
}

pub(super) fn check_entry_symbol(spec: &KernelSpec) -> Result<(), ExecutorError> {
    if spec.entry_symbol != spec.name {
        return Err(ExecutorError::Manifest(format!(
            "{}: entry_symbol must match kernel name",
            spec.name
        )));
    }
    Ok(())
}

pub(super) fn check_warps(spec: &KernelSpec, expected: u32) -> Result<(), ExecutorError> {
    if spec.num_warps != expected {
        return Err(ExecutorError::Manifest(format!(
            "{}: expected num_warps={expected}, found {}",
            spec.name, spec.num_warps
        )));
    }
    Ok(())
}

/// Whether the kernel takes exactly the `expected` arguments, given as (name, type).
pub(super) fn has_arguments(spec: &KernelSpec, expected: &[(&str, &str)]) -> bool {
    spec.arguments
        .iter()
        .map(|argument| (argument.name.as_str(), argument.argument_type.as_str()))
        .eq(expected.iter().copied())
}

pub(super) fn check_arguments(
    spec: &KernelSpec,
    pack: &str,
    expected: &[(&str, &str)],
) -> Result<(), ExecutorError> {
    if !has_arguments(spec, expected) {
        return Err(ExecutorError::Manifest(format!(
            "{}: argument list does not match the {pack} ABI",
            spec.name
        )));
    }
    Ok(())
}

/// Checks the arguments, warps and grid of a kernel that uses no shared memory.
pub(super) fn check_abi(
    spec: &KernelSpec,
    pack: &str,
    arguments: &[(&str, &str)],
    warps: u32,
    grid: &str,
) -> Result<(), ExecutorError> {
    if !has_arguments(spec, arguments) {
        return Err(ExecutorError::KernelArgumentMismatch(spec.name.clone()));
    }
    if spec.num_warps != warps || spec.shared_memory_bytes != 0 {
        return Err(ExecutorError::Manifest(format!(
            "invalid {pack} launch config for {} (warps={}, shared={})",
            spec.name, spec.num_warps, spec.shared_memory_bytes
        )));
    }
    if spec.grid != Grid::parse(grid)? {
        return Err(ExecutorError::Manifest(format!(
            "invalid {pack} grid for {}: expected {grid}",
            spec.name
        )));
    }
    Ok(())
}

/// The compile-time constant `key`, which the manifest must declare.
pub(super) fn constexpr(spec: &KernelSpec, key: &str) -> Result<u32, ExecutorError> {
    spec.constexprs
        .get(key)
        .copied()
        .ok_or_else(|| ExecutorError::Manifest(format!("{}: missing constexpr {key}", spec.name)))
}

pub(super) fn constexpr_map(pairs: &[(&str, u32)]) -> BTreeMap<String, u32> {
    pairs
        .iter()
        .map(|&(key, value)| (key.to_owned(), value))
        .collect()
}

pub(super) fn check_constexprs(
    spec: &KernelSpec,
    pack: &str,
    expected: &BTreeMap<String, u32>,
) -> Result<(), ExecutorError> {
    if spec.constexprs != *expected {
        return Err(ExecutorError::Manifest(format!(
            "invalid {pack} constexprs for {}: expected {expected:?}, got {:?}",
            spec.name, spec.constexprs
        )));
    }
    Ok(())
}

/// Looks up the function of `spec`, loading its cubin into `modules` on first use.
pub(super) fn load_function<'ctx>(
    ctx: &'ctx Context,
    images: &VerifiedCubins,
    modules: &mut HashMap<String, Module<'ctx>>,
    spec: &KernelSpec,
) -> Result<Function<'ctx>, ExecutorError> {
    if !modules.contains_key(&spec.cubin) {
        modules.insert(spec.cubin.clone(), ctx.load_module(&images[&spec.cubin].0)?);
    }
    Ok(modules[&spec.cubin].get_function(&spec.entry_symbol)?)
}

/// The functions of `specs` by kernel name.
pub(super) fn load_functions<'a, 'ctx>(
    ctx: &'ctx Context,
    images: &VerifiedCubins,
    specs: impl IntoIterator<Item = &'a KernelSpec>,
) -> Result<HashMap<String, Function<'ctx>>, ExecutorError> {
    let mut modules = HashMap::new();
    specs
        .into_iter()
        .map(|spec| {
            let function = load_function(ctx, images, &mut modules, spec)?;
            Ok((spec.name.clone(), function))
        })
        .collect()
}

/// The manifest entry and the function of kernel `name`.
pub(super) fn find_kernel<'a, 'ctx>(
    pack: &str,
    specs: &'a HashMap<String, KernelSpec>,
    functions: &'a HashMap<String, Function<'ctx>>,
    name: &str,
) -> Result<(&'a KernelSpec, &'a Function<'ctx>), ExecutorError> {
    specs
        .get(name)
        .zip(functions.get(name))
        .ok_or_else(|| ExecutorError::Manifest(format!("{pack} kernel set is missing {name}")))
}

/// The launch shape of `spec` over `grid` blocks.
pub(super) fn launch_config(spec: &KernelSpec, grid: [u32; 3]) -> LaunchConfig {
    LaunchConfig::new(grid, [spec.num_warps * 32, 1, 1], spec.shared_memory_bytes)
}

/// Launches `function` in the shape `config` if the argument count matches its manifest entry.
pub(super) fn launch_with<'ctx>(
    stream: &Stream<'ctx>,
    spec: &KernelSpec,
    function: &Function<'ctx>,
    config: LaunchConfig,
    arguments: &[KernelArg<'ctx, '_>],
) -> Result<(), ExecutorError> {
    if arguments.len() != spec.arguments.len() {
        return Err(ExecutorError::KernelArgumentMismatch(spec.name.clone()));
    }
    Ok(stream.launch(function, config, arguments)?)
}

/// Launches `function` over the grid its manifest entry gives for `tokens` rows and `splits`.
pub(super) fn launch_checked<'ctx>(
    stream: &Stream<'ctx>,
    spec: &KernelSpec,
    function: &Function<'ctx>,
    tokens: u32,
    splits: u32,
    arguments: &[KernelArg<'ctx, '_>],
) -> Result<(), ExecutorError> {
    if arguments.len() != spec.arguments.len() {
        return Err(ExecutorError::KernelArgumentMismatch(spec.name.clone()));
    }
    let grid = spec.grid.evaluate(GridVariables {
        m: tokens,
        b: tokens,
        n: splits,
    })?;
    Ok(stream.launch(function, launch_config(spec, grid), arguments)?)
}
