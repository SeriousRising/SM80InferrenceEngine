//! `sm80-cuda-kernels/v1` kernel pack loader and strict ABI validator for the
//! 13 native SM80 CUDA kernels in `qwen4_dflash2.cubin`.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use serde::Deserialize;

use crate::cuda::{Context, Function, LaunchConfig};
use crate::execution_package::sha256;
use crate::executor::ExecutorError;

pub const DFLASH2_CUBIN_NAME: &str = "qwen4_dflash2.cubin";
pub const DFLASH2_KERNEL_MANIFEST_FORMAT: &str = "sm80-cuda-kernels/v1";
pub const DFLASH2_MAX_SPLITS: u32 = 16;

pub const K_HC_COMBINE_MEAN: &str = "dflash2_hc_combine_mean_2048_cuda";
pub const K_RMSNORM: &str = "dflash2_rmsnorm_2048_cuda";
pub const K_ADD_RMSNORM: &str = "dflash2_add_rmsnorm_2048_cuda";
pub const K_GCONV_PREPARE: &str = "dflash2_gconv_prepare_2048_cuda";
pub const K_GCONV_FINISH: &str = "dflash2_gconv_finish_2048_cuda";
pub const K_GCONV_FINISH_ADD_RMSNORM: &str = "dflash2_gconv_finish_add_rmsnorm_2048_cuda";
pub const K_K_NORM_ROPE_RING_WRITE: &str = "dflash2_k_norm_rope_ring_write_cuda";
pub const K_QK_NORM_ROPE_BLOCK: &str = "dflash2_qk_norm_rope_block_cuda";
pub const K_ATTN_CAUSAL_SWA_SPLIT: &str = "dflash2_attn_causal_swa_split_cuda";
pub const K_ATTN_CAUSAL_SWA_MERGE: &str = "dflash2_attn_causal_swa_merge_cuda";
pub const K_SILU_MUL: &str = "dflash2_silu_mul_6144_cuda";
pub const K_EMBED_BLOCK: &str = "dflash2_embed_block_2048_cuda";
pub const K_SELECTOR_WALK: &str = "dflash2_selector_walk_cuda";
pub const K_MTP_FUSION_PREP: &str = "dflash2_mtp_fusion_prep_2048_cuda";
pub const K_MTP_FUSION_APPLY: &str = "dflash2_mtp_fusion_apply_2048_cuda";
pub const K_GCONV_FINISH_ADD_GEMMA_RMSNORM: &str = "dflash2_gconv_finish_add_gemma_rmsnorm_2048_cuda";
pub const K_QSA_Q_NORM_ROPE_BLOCK: &str = "dflash2_qsa_q_norm_rope_block_cuda";
pub const K_QSA_SPARSE_ATTN_SPLIT: &str = "dflash2_qsa_sparse_attn_split_cuda";
pub const K_QSA_SPARSE_ATTN_MERGE_GATE: &str = "dflash2_qsa_sparse_attn_merge_gate_cuda";

pub const DFLASH2_QSA_SIDECAR_KERNEL_NAMES: [&str; 6] = [
    K_MTP_FUSION_PREP,
    K_MTP_FUSION_APPLY,
    K_GCONV_FINISH_ADD_GEMMA_RMSNORM,
    K_QSA_Q_NORM_ROPE_BLOCK,
    K_QSA_SPARSE_ATTN_SPLIT,
    K_QSA_SPARSE_ATTN_MERGE_GATE,
];

pub const DFLASH2_KERNEL_NAMES: [&str; 13] = [
    K_HC_COMBINE_MEAN,
    K_RMSNORM,
    K_ADD_RMSNORM,
    K_GCONV_PREPARE,
    K_GCONV_FINISH,
    K_GCONV_FINISH_ADD_RMSNORM,
    K_K_NORM_ROPE_RING_WRITE,
    K_QK_NORM_ROPE_BLOCK,
    K_ATTN_CAUSAL_SWA_SPLIT,
    K_ATTN_CAUSAL_SWA_MERGE,
    K_SILU_MUL,
    K_EMBED_BLOCK,
    K_SELECTOR_WALK,
];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ArgKind {
    PtrBf16,
    PtrInt32,
    PtrFp32,
    PtrUniform,
    PtrBoolMask,
    ScalarU32,
}

#[derive(Clone, Copy, Debug)]
struct KernelContract {
    name: &'static str,
    num_warps: u32,
    grid: &'static str,
    constexprs: &'static [(&'static str, u32)],
    args: &'static [ArgKind],
}

const CONTRACTS: [KernelContract; 19] = [
    KernelContract {
        name: K_HC_COMBINE_MEAN,
        num_warps: 8,
        grid: "(rows, 1, 1)",
        constexprs: &[("H", 2048), ("HC", 4)],
        args: &[
            ArgKind::PtrBf16,
            ArgKind::PtrBf16,
            ArgKind::PtrBf16,
            ArgKind::PtrBf16,
            ArgKind::ScalarU32,
            ArgKind::ScalarU32,
            ArgKind::ScalarU32,
        ],
    },
    KernelContract {
        name: K_RMSNORM,
        num_warps: 8,
        grid: "(rows, 1, 1)",
        constexprs: &[("H", 2048)],
        args: &[
            ArgKind::PtrBf16,
            ArgKind::PtrBf16,
            ArgKind::PtrBf16,
            ArgKind::ScalarU32,
        ],
    },
    KernelContract {
        name: K_ADD_RMSNORM,
        num_warps: 8,
        grid: "(rows, 1, 1)",
        constexprs: &[("H", 2048)],
        args: &[
            ArgKind::PtrBf16,
            ArgKind::PtrBf16,
            ArgKind::PtrBf16,
            ArgKind::PtrBf16,
            ArgKind::ScalarU32,
        ],
    },
    KernelContract {
        name: K_GCONV_PREPARE,
        num_warps: 8,
        grid: "(batch, 8, 1)",
        constexprs: &[("H", 2048), ("GROUP", 16), ("TAPS", 2), ("BLOCK", 8)],
        args: &[
            ArgKind::PtrBf16,
            ArgKind::PtrBf16,
            ArgKind::PtrBf16,
            ArgKind::PtrBf16,
            ArgKind::ScalarU32,
        ],
    },
    KernelContract {
        name: K_GCONV_FINISH,
        num_warps: 8,
        grid: "(batch, 8, 1)",
        constexprs: &[("H", 2048), ("GROUP", 16), ("TAPS", 2), ("BLOCK", 8)],
        args: &[
            ArgKind::PtrBf16,
            ArgKind::PtrBf16,
            ArgKind::PtrBf16,
            ArgKind::PtrBf16,
            ArgKind::ScalarU32,
        ],
    },
    KernelContract {
        name: K_GCONV_FINISH_ADD_RMSNORM,
        num_warps: 8,
        grid: "(batch, 8, 1)",
        constexprs: &[("H", 2048), ("GROUP", 16), ("TAPS", 2), ("BLOCK", 8)],
        args: &[
            ArgKind::PtrBf16,
            ArgKind::PtrBf16,
            ArgKind::PtrBf16,
            ArgKind::PtrBf16,
            ArgKind::PtrBf16,
            ArgKind::PtrBf16,
            ArgKind::ScalarU32,
        ],
    },
    KernelContract {
        name: K_K_NORM_ROPE_RING_WRITE,
        num_warps: 2,
        grid: "(rows, 1, 1)",
        constexprs: &[("KV_HEADS", 2), ("D", 128), ("WINDOW", 2048)],
        args: &[
            ArgKind::PtrBf16,
            ArgKind::PtrBf16,
            ArgKind::PtrInt32,
            ArgKind::PtrInt32,
            ArgKind::PtrBf16,
            ArgKind::PtrBf16,
            ArgKind::ScalarU32,
            ArgKind::ScalarU32,
            ArgKind::ScalarU32,
        ],
    },
    KernelContract {
        name: K_QK_NORM_ROPE_BLOCK,
        num_warps: 4,
        grid: "(rows, 18, 1)",
        constexprs: &[("Q_HEADS", 16), ("KV_HEADS", 2), ("D", 128)],
        args: &[
            ArgKind::PtrBf16,
            ArgKind::PtrBf16,
            ArgKind::PtrBf16,
            ArgKind::PtrInt32,
            ArgKind::ScalarU32,
        ],
    },
    KernelContract {
        name: K_ATTN_CAUSAL_SWA_SPLIT,
        num_warps: 8,
        grid: "(batch * 2 * splits, 8, 1)",
        constexprs: &[
            ("Q_HEADS", 16),
            ("KV_HEADS", 2),
            ("D", 128),
            ("WINDOW", 2048),
            ("BLOCK", 8),
            ("MAX_SPLITS", 16),
        ],
        args: &[
            ArgKind::PtrBf16,
            ArgKind::PtrBf16,
            ArgKind::PtrBf16,
            ArgKind::PtrInt32,
            ArgKind::PtrInt32,
            ArgKind::PtrInt32,
            ArgKind::ScalarU32,
            ArgKind::ScalarU32,
            ArgKind::ScalarU32,
            ArgKind::PtrFp32,
            ArgKind::PtrFp32,
            ArgKind::ScalarU32,
        ],
    },
    KernelContract {
        name: K_ATTN_CAUSAL_SWA_MERGE,
        num_warps: 4,
        grid: "(batch * 8, 16, 1)",
        constexprs: &[
            ("Q_HEADS", 16),
            ("D", 128),
            ("BLOCK", 8),
            ("MAX_SPLITS", 16),
        ],
        args: &[
            ArgKind::PtrFp32,
            ArgKind::PtrFp32,
            ArgKind::PtrBf16,
            ArgKind::ScalarU32,
            ArgKind::ScalarU32,
        ],
    },
    KernelContract {
        name: K_SILU_MUL,
        num_warps: 8,
        grid: "(rows, 3, 1)",
        constexprs: &[("INTER", 6144)],
        args: &[ArgKind::PtrBf16, ArgKind::PtrBf16, ArgKind::ScalarU32],
    },
    KernelContract {
        name: K_EMBED_BLOCK,
        num_warps: 8,
        grid: "(batch, 8, 1)",
        constexprs: &[("H", 2048), ("BLOCK", 8)],
        args: &[
            ArgKind::PtrBf16,
            ArgKind::PtrInt32,
            ArgKind::PtrBf16,
            ArgKind::ScalarU32,
            ArgKind::ScalarU32,
        ],
    },
    KernelContract {
        name: K_SELECTOR_WALK,
        num_warps: 8,
        grid: "(batch, 1, 1)",
        constexprs: &[("RANK", 256), ("TOPK", 16), ("STEPS", 7)],
        args: &[
            ArgKind::PtrBf16,
            ArgKind::PtrBf16,
            ArgKind::PtrBf16,
            ArgKind::PtrInt32,
            ArgKind::PtrInt32,
            ArgKind::PtrFp32,
            ArgKind::PtrUniform,
            ArgKind::PtrFp32,
            ArgKind::PtrBoolMask,
            ArgKind::PtrInt32,
            ArgKind::PtrFp32,
            ArgKind::ScalarU32,
        ],
    },
    KernelContract {
        name: K_MTP_FUSION_PREP,
        num_warps: 8,
        grid: "(batch, 1, 1)",
        constexprs: &[("H", 2048), ("BLOCK", 8)],
        args: &[
            ArgKind::PtrBf16,
            ArgKind::PtrBf16,
            ArgKind::PtrInt32,
            ArgKind::PtrBf16,
            ArgKind::PtrBf16,
            ArgKind::PtrBf16,
            ArgKind::ScalarU32,
        ],
    },
    KernelContract {
        name: K_MTP_FUSION_APPLY,
        num_warps: 8,
        grid: "(batch, 1, 1)",
        constexprs: &[("H", 2048), ("BLOCK", 8)],
        args: &[
            ArgKind::PtrBf16,
            ArgKind::PtrBf16,
            ArgKind::PtrInt32,
            ArgKind::ScalarU32,
            ArgKind::PtrBf16,
            ArgKind::ScalarU32,
        ],
    },
    KernelContract {
        name: K_GCONV_FINISH_ADD_GEMMA_RMSNORM,
        num_warps: 8,
        grid: "(batch, 8, 1)",
        constexprs: &[("H", 2048), ("GROUP", 16), ("TAPS", 2), ("BLOCK", 8)],
        args: &[
            ArgKind::PtrBf16,
            ArgKind::PtrBf16,
            ArgKind::PtrBf16,
            ArgKind::PtrBf16,
            ArgKind::PtrBf16,
            ArgKind::PtrBf16,
            ArgKind::ScalarU32,
        ],
    },
    KernelContract {
        name: K_QSA_Q_NORM_ROPE_BLOCK,
        num_warps: 8,
        grid: "(rows, 16, 1)",
        constexprs: &[("Q_HEADS", 16), ("QSA_D", 256), ("QSA_ROTARY", 64)],
        args: &[
            ArgKind::PtrBf16,
            ArgKind::PtrBf16,
            ArgKind::PtrInt32,
            ArgKind::ScalarU32,
        ],
    },
    KernelContract {
        name: K_QSA_SPARSE_ATTN_SPLIT,
        num_warps: 8,
        grid: "(batch * 2 * splits, 8, 1)",
        constexprs: &[
            ("Q_HEADS", 16),
            ("KV_HEADS", 2),
            ("QSA_D", 256),
            ("QSA_SEL_STRIDE", 2052),
            ("BLOCK", 8),
            ("MAX_SPLITS", 16),
        ],
        args: &[
            ArgKind::PtrBf16,
            ArgKind::PtrBf16,
            ArgKind::PtrBf16,
            ArgKind::PtrInt32,
            ArgKind::PtrInt32,
            ArgKind::PtrInt32,
            ArgKind::PtrInt32,
            ArgKind::ScalarU32,
            ArgKind::ScalarU32,
            ArgKind::ScalarU32,
            ArgKind::ScalarU32,
            ArgKind::ScalarU32,
            ArgKind::PtrFp32,
            ArgKind::PtrFp32,
            ArgKind::ScalarU32,
        ],
    },
    KernelContract {
        name: K_QSA_SPARSE_ATTN_MERGE_GATE,
        num_warps: 8,
        grid: "(batch * 8, 16, 1)",
        constexprs: &[("Q_HEADS", 16), ("QSA_D", 256), ("BLOCK", 8), ("MAX_SPLITS", 16)],
        args: &[
            ArgKind::PtrFp32,
            ArgKind::PtrFp32,
            ArgKind::PtrBf16,
            ArgKind::PtrBf16,
            ArgKind::ScalarU32,
            ArgKind::ScalarU32,
        ],
    },
];

/// ABI width of `greedy_mask` declared by `dflash2_selector_walk_cuda` in `manifest.json`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GreedyMaskAbi {
    U8,
    U32,
}

/// ABI width of `uniforms` declared by `dflash2_selector_walk_cuda` in `manifest.json`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum UniformsAbi {
    F32,
    F64,
}

#[derive(Clone, Debug, Deserialize)]
struct RawKernelManifest {
    format: String,
    target: RawTarget,
    kernels: Vec<RawKernelSpec>,
}

#[derive(Clone, Debug, Deserialize)]
struct RawTarget {
    backend: String,
    architecture: u32,
    warp_size: u32,
}

#[derive(Clone, Debug, Deserialize)]
struct RawArg {
    #[allow(dead_code)]
    name: String,
    #[serde(rename = "type")]
    arg_type: String,
}

#[derive(Clone, Debug, Deserialize)]
struct RawKernelSpec {
    name: String,
    entry_symbol: String,
    cubin: String,
    sha256: String,
    num_warps: u32,
    shared_memory_bytes: u32,
    grid: String,
    #[serde(default)]
    hidden_arguments: Vec<serde_json::Value>,
    arguments: Vec<RawArg>,
    #[serde(default)]
    constexprs: BTreeMap<String, serde_json::Value>,
}

#[derive(Clone, Debug)]
pub struct ValidatedKernelMeta {
    pub name: String,
    pub entry_symbol: String,
    pub cubin: String,
    pub sha256: [u8; 32],
    pub num_warps: u32,
    pub shared_memory_bytes: u32,
    pub grid: String,
}

#[derive(Clone, Debug)]
pub struct DFlash2KernelManifest {
    pub architecture: u32,
    pub kernels: HashMap<String, ValidatedKernelMeta>,
    pub greedy_mask_abi: GreedyMaskAbi,
    pub uniforms_abi: UniformsAbi,
}

fn parse_sha256(text: &str) -> Result<[u8; 32], ExecutorError> {
    if text.len() != 64
        || !text
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    {
        return Err(ExecutorError::Manifest(
            "dflash2 kernel SHA-256 must be 64 lowercase hexadecimal digits".to_owned(),
        ));
    }
    let mut digest = [0u8; 32];
    for (idx, slot) in digest.iter_mut().enumerate() {
        *slot = u8::from_str_radix(&text[idx * 2..idx * 2 + 2], 16)
            .map_err(|_| ExecutorError::Manifest("invalid dflash2 kernel SHA-256".to_owned()))?;
    }
    Ok(digest)
}

fn normalize_ws(text: &str) -> String {
    text.chars().filter(|c| !c.is_ascii_whitespace()).collect()
}

fn check_arg_type(
    kernel_name: &str,
    idx: usize,
    actual: &str,
    expected: ArgKind,
) -> Result<(), ExecutorError> {
    let ok = match expected {
        ArgKind::PtrBf16 => actual == "*bf16" || actual == "*u16",
        ArgKind::PtrInt32 => actual == "*i32" || actual == "*u32",
        ArgKind::PtrFp32 => actual == "*fp32" || actual == "*f32",
        ArgKind::PtrUniform => {
            actual == "*fp32" || actual == "*f32" || actual == "*fp64" || actual == "*f64"
        }
        ArgKind::PtrBoolMask => {
            actual == "*u8" || actual == "*i8" || actual == "*u32" || actual == "*i32"
        }
        ArgKind::ScalarU32 => actual == "u32" || actual == "i32",
    };
    if !ok {
        return Err(ExecutorError::Manifest(format!(
            "dflash2 kernel {kernel_name} arg[{idx}] type {actual:?} does not match {expected:?}"
        )));
    }
    Ok(())
}

impl DFlash2KernelManifest {
    pub fn parse(text: &str) -> Result<Self, ExecutorError> {
        let raw: RawKernelManifest = serde_json::from_str(text).map_err(|error| {
            ExecutorError::Manifest(format!("invalid dflash2 kernel manifest JSON: {error}"))
        })?;
        if raw.format != DFLASH2_KERNEL_MANIFEST_FORMAT {
            return Err(ExecutorError::Manifest(format!(
                "dflash2 kernel manifest format must be {DFLASH2_KERNEL_MANIFEST_FORMAT:?}, got {:?}",
                raw.format
            )));
        }
        if raw.target.backend != "cuda"
            || !matches!(raw.target.architecture, 80 | 86)
            || raw.target.warp_size != 32
        {
            return Err(ExecutorError::Manifest(
                "dflash2 kernel target must be CUDA sm_80 or sm_86 with 32-thread warps".to_owned(),
            ));
        }

        let contract_by_name: HashMap<&str, KernelContract> =
            CONTRACTS.iter().copied().map(|c| (c.name, c)).collect();
        let mut kernels = HashMap::new();
        let mut greedy_mask_abi = GreedyMaskAbi::U32;
        let mut uniforms_abi = UniformsAbi::F32;

        for spec in raw.kernels {
            let Some(&contract) = contract_by_name.get(spec.name.as_str()) else {
                return Err(ExecutorError::Manifest(format!(
                    "unexpected kernel {:?} in dflash2 kernel manifest",
                    spec.name
                )));
            };
            if spec.entry_symbol.is_empty() || spec.entry_symbol.contains('\0') {
                return Err(ExecutorError::Manifest(format!(
                    "invalid entry_symbol for dflash2 kernel {}",
                    spec.name
                )));
            }
            if spec.cubin != DFLASH2_CUBIN_NAME {
                return Err(ExecutorError::Manifest(format!(
                    "dflash2 kernel {} cubin must be {DFLASH2_CUBIN_NAME:?}, got {:?}",
                    spec.name, spec.cubin
                )));
            }
            if !spec.hidden_arguments.is_empty() {
                return Err(ExecutorError::Manifest(format!(
                    "dflash2 kernel {} must not have hidden_arguments",
                    spec.name
                )));
            }
            if spec.num_warps != contract.num_warps {
                return Err(ExecutorError::Manifest(format!(
                    "dflash2 kernel {} num_warps must be {}, got {}",
                    spec.name, contract.num_warps, spec.num_warps
                )));
            }
            if normalize_ws(&spec.grid) != normalize_ws(contract.grid) {
                return Err(ExecutorError::Manifest(format!(
                    "dflash2 kernel {} grid must be {:?}, got {:?}",
                    spec.name, contract.grid, spec.grid
                )));
            }
            if spec.arguments.len() != contract.args.len() {
                return Err(ExecutorError::Manifest(format!(
                    "dflash2 kernel {} expected {} arguments, got {}",
                    spec.name,
                    contract.args.len(),
                    spec.arguments.len()
                )));
            }
            for (idx, (arg, &kind)) in spec.arguments.iter().zip(contract.args.iter()).enumerate() {
                check_arg_type(&spec.name, idx, &arg.arg_type, kind)?;
                if spec.name == K_SELECTOR_WALK && idx == 6 {
                    uniforms_abi = if arg.arg_type == "*fp64" || arg.arg_type == "*f64" {
                        UniformsAbi::F64
                    } else {
                        UniformsAbi::F32
                    };
                }
                if spec.name == K_SELECTOR_WALK && idx == 8 {
                    greedy_mask_abi = if arg.arg_type == "*u8" || arg.arg_type == "*i8" {
                        GreedyMaskAbi::U8
                    } else {
                        GreedyMaskAbi::U32
                    };
                }
            }
            for &(key, expected_val) in contract.constexprs {
                let actual = spec
                    .constexprs
                    .get(key)
                    .and_then(|v| v.as_u64())
                    .and_then(|v| u32::try_from(v).ok());
                if actual != Some(expected_val) {
                    return Err(ExecutorError::Manifest(format!(
                        "dflash2 kernel {} constexpr {key} must be {expected_val}, got {:?}",
                        spec.name,
                        spec.constexprs.get(key)
                    )));
                }
            }
            let sha = parse_sha256(&spec.sha256)?;
            let meta = ValidatedKernelMeta {
                name: spec.name.clone(),
                entry_symbol: spec.entry_symbol,
                cubin: spec.cubin,
                sha256: sha,
                num_warps: spec.num_warps,
                shared_memory_bytes: spec.shared_memory_bytes,
                grid: spec.grid,
            };
            if kernels.insert(spec.name.clone(), meta).is_some() {
                return Err(ExecutorError::Manifest(format!(
                    "duplicate kernel {} in dflash2 kernel manifest",
                    spec.name
                )));
            }
        }

        for required in DFLASH2_KERNEL_NAMES {
            if !kernels.contains_key(required) {
                return Err(ExecutorError::Manifest(format!(
                    "dflash2 kernel pack is missing required kernel {required}"
                )));
            }
        }

        Ok(Self {
            architecture: raw.target.architecture,
            kernels,
            greedy_mask_abi,
            uniforms_abi,
        })
    }

    pub fn validate_device(&self, info: &crate::cuda::DeviceInfo) -> Result<(), ExecutorError> {
        let cc = (info.compute_capability_major, info.compute_capability_minor);
        let ok = matches!((cc, self.architecture), ((8, 0), 80) | ((8, 6), 80 | 86));
        if !ok {
            return Err(ExecutorError::Manifest(format!(
                "dflash2 sm_{} kernel pack is incompatible with device {} (SM{}{})",
                self.architecture, info.ordinal, cc.0, cc.1
            )));
        }
        Ok(())
    }

    pub fn load_file(directory: &Path) -> Result<Self, ExecutorError> {
        let path = directory.join("manifest.json");
        let text = std::fs::read_to_string(&path).map_err(|source| ExecutorError::Io {
            path,
            source,
        })?;
        Self::parse(&text)
    }
}

/// Loaded and ABI-verified `qwen4_dflash2.cubin` kernel pack containing all 13 entry points.
pub struct DFlash2KernelPack<'ctx> {
    manifest: DFlash2KernelManifest,
    functions: HashMap<String, Function<'ctx>>,
}

impl<'ctx> DFlash2KernelPack<'ctx> {
    pub fn load(ctx: &'ctx Context, directory: &Path) -> Result<Self, ExecutorError> {
        let manifest = DFlash2KernelManifest::load_file(directory)?;
        manifest.validate_device(&ctx.device_info())?;
        let cubin_path = directory.join(DFLASH2_CUBIN_NAME);
        let bytes = std::fs::read(&cubin_path).map_err(|source| ExecutorError::Io {
            path: cubin_path,
            source,
        })?;
        let actual_sha = *sha256(&bytes).as_bytes();
        for meta in manifest.kernels.values() {
            if meta.sha256 != actual_sha {
                return Err(ExecutorError::KernelHashMismatch(meta.name.clone()));
            }
        }
        let module = ctx.load_module(&bytes)?;
        let mut functions = HashMap::with_capacity(DFLASH2_KERNEL_NAMES.len());
        for (name, meta) in &manifest.kernels {
            let func = module.get_function(&meta.entry_symbol)?;
            functions.insert(name.clone(), func);
        }
        Ok(Self {
            manifest,
            functions,
        })
    }

    /// Loads only `dflash2_hc_combine_mean_2048_cuda` (plus its verified warp/smem metadata)
    /// for installation on the target `Layer0Executor` tap hook.
    pub fn load_combine_mean_function(
        ctx: &'ctx Context,
        directory: &Path,
    ) -> Result<(Function<'ctx>, u32, u32), ExecutorError> {
        let manifest = DFlash2KernelManifest::load_file(directory)?;
        manifest.validate_device(&ctx.device_info())?;
        let meta = &manifest.kernels[K_HC_COMBINE_MEAN];
        let cubin_path = directory.join(&meta.cubin);
        let bytes = std::fs::read(&cubin_path).map_err(|source| ExecutorError::Io {
            path: cubin_path,
            source,
        })?;
        let actual_sha = *sha256(&bytes).as_bytes();
        if meta.sha256 != actual_sha {
            return Err(ExecutorError::KernelHashMismatch(meta.name.clone()));
        }
        let module = ctx.load_module(&bytes)?;
        let func = module.get_function(&meta.entry_symbol)?;
        Ok((func, meta.num_warps, meta.shared_memory_bytes))
    }

    pub fn greedy_mask_abi(&self) -> GreedyMaskAbi {
        self.manifest.greedy_mask_abi
    }

    pub fn uniforms_abi(&self) -> UniformsAbi {
        self.manifest.uniforms_abi
    }

    pub fn has_qsa_sidecar_kernels(&self) -> bool {
        DFLASH2_QSA_SIDECAR_KERNEL_NAMES
            .iter()
            .all(|name| self.functions.contains_key(*name))
    }

    pub fn function(&self, name: &str) -> &Function<'ctx> {
        &self.functions[name]
    }

    pub fn meta(&self, name: &str) -> &ValidatedKernelMeta {
        &self.manifest.kernels[name]
    }

    pub fn launch_config(&self, name: &str, grid: [u32; 3]) -> LaunchConfig {
        let meta = &self.manifest.kernels[name];
        LaunchConfig::new(grid, [meta.num_warps * 32, 1, 1], meta.shared_memory_bytes)
    }
}
