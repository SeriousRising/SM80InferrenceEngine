//! Raw SM80 CUDA BF16 Tensor-Core Chunk-64 WY GDN prefill backend (Wave Q8b, `--gdn-kernels cuda-chunk`).
//!
//! Sources live in `kernels/gdn_chunk_cuda/gdn_chunk_prefill.cu` and compile with
//! `tools/gdn_chunk_cuda.py` / `tools/build_kernels.py --set gdn_chunk_cuda`
//! (`sm80-cuda-kernels/v1`). Two core entry points plus one optional Wave P5a entry point are
//! loaded from `gdn_chunk_prefill.cubin`:
//! - `gdn_chunk64_wy_prep_cuda`: chunk-parallel WY preparation (BF16 `W`, BF16 `U`, FP32 `g_cum`)
//!   via SM80 BF16 Tensor Cores and exact FP32 block triangular inversion.
//! - `gdn_chunk64_state_scan_cuda`: inter-chunk BF16 Tensor-Core recurrence and BF16 output
//!   across `V_TILES = 4` value-row tiles (`BV = 32`), writing final state `ht` once per
//!   sequence (`FINAL_STATE_ONLY=true`).
//! - `gdn_conv_prepare_ba_prefill_cuda` (optional, Wave P5a `--gdn-prefill-conv-fused`): fused
//!   causal conv1d + final-state update + BF16 SiLU + L2-norm `q`/`k` + `v` + `ba` decay/beta
//!   preparation.

use std::collections::HashMap;
use std::path::Path;
#[cfg(test)]
use std::path::PathBuf;

use crate::cuda::{Context, Function, KernelArg, LaunchConfig, Stream};
#[cfg(test)]
use crate::execution_package::sha256;

use super::ExecutorError;
use super::grid::Grid;
use super::manifest::{KernelManifest, KernelSpec};

pub(crate) const WY_PREP_KERNEL: &str = "gdn_chunk64_wy_prep_cuda";
pub(crate) const WY_PREP_V5_KERNEL: &str = "gdn_chunk64_wy_prep_v5_cuda";
pub(crate) const WY_PREP_V6_KERNEL: &str = "gdn_chunk64_wy_prep_v6_cuda";
pub(crate) const STATE_SCAN_KERNEL: &str = "gdn_chunk64_state_scan_cuda";
pub(crate) const STATE_SCAN_V4_KERNEL: &str = "gdn_chunk64_state_scan_v4_cuda";
pub(crate) const STATE_SCAN_V5_KERNEL: &str = "gdn_chunk64_state_scan_v5_cuda";
pub(crate) const STATE_SCAN_V6_KERNEL: &str = "gdn_chunk64_state_scan_v6_cuda";
pub(crate) const CONV_PREPARE_BA_PREFILL_KERNEL: &str = "gdn_conv_prepare_ba_prefill_cuda";
pub(crate) const CONV_PREPARE_BA_PREFILL_V4_KERNEL: &str = "gdn_conv_prepare_ba_prefill_v4_cuda";
pub(crate) const CONV_PREPARE_BA_PREFILL_V5_KERNEL: &str = "gdn_conv_prepare_ba_prefill_v5_cuda";
pub(crate) const CONV_PREPARE_BA_PREFILL_V6_KERNEL: &str = "gdn_conv_prepare_ba_prefill_v6_cuda";

pub(crate) const GDN_H: u32 = 16;
pub(crate) const GDN_HV: u32 = 48;
pub(crate) const GDN_K: u32 = 128;
pub(crate) const GDN_V: u32 = 128;
pub(crate) const GDN_CONV_DIM: u32 = 10_240;
pub(crate) const GDN_CONV_CHUNKS: u32 = GDN_CONV_DIM / GDN_K;
pub(crate) const GDN_CONV_STATE_STRIDE: u32 = 7;
pub(crate) const GDN_CONV_STATE_SEQ_STRIDE: u32 = GDN_CONV_DIM * GDN_CONV_STATE_STRIDE;
pub(crate) const GDN_BA_STRIDE: u32 = 2 * GDN_HV;
pub(crate) const GDN_CHUNK_SIZE: u32 = 64;
pub(crate) const GDN_BV: u32 = 32;
pub(crate) const GDN_V_TILES: u32 = 4;
pub(crate) const GDN_NUM_WARPS: u32 = 4;
pub(crate) const GDN_INDICES_SEQ_STRIDE: u32 = 5;

const WY_PREP_V6_SHARED_BYTES: u32 = 58_384;
const STATE_SCAN_V6_SHARED_BYTES: u32 = 57_872;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum HoistedChunk {
    V5,
    V6,
}

impl HoistedChunk {
    pub(crate) const fn kernels(self) -> [&'static str; 3] {
        match self {
            Self::V5 => [
                CONV_PREPARE_BA_PREFILL_V5_KERNEL,
                WY_PREP_V5_KERNEL,
                STATE_SCAN_V5_KERNEL,
            ],
            Self::V6 => [
                CONV_PREPARE_BA_PREFILL_V6_KERNEL,
                WY_PREP_V6_KERNEL,
                STATE_SCAN_V6_KERNEL,
            ],
        }
    }
}

fn v6_shared(name: &str) -> u32 {
    match name {
        WY_PREP_V6_KERNEL => WY_PREP_V6_SHARED_BYTES,
        STATE_SCAN_V6_KERNEL => STATE_SCAN_V6_SHARED_BYTES,
        _ => 0,
    }
}

fn v6_abi(name: &str, kind: &'static str, kernel: &str) -> &'static str {
    if HoistedChunk::V6.kernels().contains(&kernel) && matches!(name, "k" | "k_ptr") {
        "*bf16"
    } else {
        kind
    }
}

const CORE_KERNEL_NAMES: [&str; 2] = [WY_PREP_KERNEL, STATE_SCAN_KERNEL];

const WY_PREP_ARGS: &[(&str, &str)] = &[
    ("decay", "*fp32"),
    ("beta", "*fp32"),
    ("k", "*fp32"),
    ("v", "*bf16"),
    ("w_out", "*bf16"),
    ("u_out", "*bf16"),
    ("g_cum_out", "*fp32"),
    ("cu_seqlens", "*i32"),
    ("ssm_state_indices", "*i32"),
    ("num_accepted_tokens", "*i32"),
    ("N", "i64"),
    ("T", "i64"),
];

const WY_PREP_V5_ARGS: &[(&str, &str)] = &[
    ("decay", "*fp32"),
    ("beta", "*fp32"),
    ("q", "*bf16"),
    ("k", "*fp32"),
    ("v", "*bf16"),
    ("w_out", "*bf16"),
    ("u_out", "*bf16"),
    ("g_cum_out", "*fp32"),
    ("p_out", "*bf16"),
    ("cu_seqlens", "*i32"),
    ("ssm_state_indices", "*i32"),
    ("num_accepted_tokens", "*i32"),
    ("N", "i64"),
    ("T", "i64"),
];

const STATE_SCAN_ARGS: &[(&str, &str)] = &[
    ("q", "*fp32"),
    ("k", "*fp32"),
    ("w", "*bf16"),
    ("u", "*bf16"),
    ("g_cum", "*fp32"),
    ("o", "*bf16"),
    ("h0", "*fp32"),
    ("ht", "*fp32"),
    ("cu_seqlens", "*i32"),
    ("ssm_state_indices", "*i32"),
    ("num_accepted_tokens", "*i32"),
    ("N", "i64"),
    ("T", "i64"),
];

const STATE_SCAN_V4_ARGS: &[(&str, &str)] = &[
    ("q", "*bf16"),
    ("k", "*fp32"),
    ("w", "*bf16"),
    ("u", "*bf16"),
    ("g_cum", "*fp32"),
    ("o", "*bf16"),
    ("h0", "*fp32"),
    ("ht", "*fp32"),
    ("cu_seqlens", "*i32"),
    ("ssm_state_indices", "*i32"),
    ("num_accepted_tokens", "*i32"),
    ("N", "i64"),
    ("T", "i64"),
];

const STATE_SCAN_V5_ARGS: &[(&str, &str)] = &[
    ("q", "*bf16"),
    ("k", "*fp32"),
    ("w", "*bf16"),
    ("u", "*bf16"),
    ("g_cum", "*fp32"),
    ("p_in", "*bf16"),
    ("o", "*bf16"),
    ("h0", "*fp32"),
    ("ht", "*fp32"),
    ("cu_seqlens", "*i32"),
    ("ssm_state_indices", "*i32"),
    ("num_accepted_tokens", "*i32"),
    ("N", "i64"),
    ("T", "i64"),
];

const CONV_PREPARE_BA_PREFILL_ARGS: &[(&str, &str)] = &[
    ("x_ptr", "*bf16"),
    ("w_ptr", "*bf16"),
    ("conv_state_ptr", "*bf16"),
    ("conv_state_indices_ptr", "*i32"),
    ("num_accepted_tokens_ptr", "*i32"),
    ("query_start_loc_ptr", "*i32"),
    ("o_ptr", "*bf16"),
    ("q_ptr", "*fp32"),
    ("k_ptr", "*fp32"),
    ("v_ptr", "*bf16"),
    ("A_log_ptr", "*fp32"),
    ("ba_ptr", "*bf16"),
    ("dt_bias_ptr", "*bf16"),
    ("decay_ptr", "*fp32"),
    ("beta_ptr", "*fp32"),
    ("scale", "fp32"),
    ("softplus_beta", "fp32"),
    ("softplus_threshold", "fp32"),
    ("batch", "i32"),
    ("num_cache_lines", "i32"),
    ("stride_x_token", "i64"),
    ("stride_o_token", "i64"),
];

const CONV_PREPARE_BA_PREFILL_V4_ARGS: &[(&str, &str)] = &[
    ("x_ptr", "*bf16"),
    ("w_ptr", "*bf16"),
    ("conv_state_ptr", "*bf16"),
    ("conv_state_indices_ptr", "*i32"),
    ("num_accepted_tokens_ptr", "*i32"),
    ("query_start_loc_ptr", "*i32"),
    ("o_ptr", "*bf16"),
    ("q_ptr", "*bf16"),
    ("k_ptr", "*fp32"),
    ("v_ptr", "*bf16"),
    ("A_log_ptr", "*fp32"),
    ("ba_ptr", "*bf16"),
    ("dt_bias_ptr", "*bf16"),
    ("decay_ptr", "*fp32"),
    ("beta_ptr", "*fp32"),
    ("scale", "fp32"),
    ("softplus_beta", "fp32"),
    ("softplus_threshold", "fp32"),
    ("batch", "i32"),
    ("num_cache_lines", "i32"),
    ("stride_x_token", "i64"),
    ("stride_o_token", "i64"),
];

pub(crate) struct GdnChunkCudaBackend<'ctx> {
    specs: HashMap<String, KernelSpec>,
    functions: HashMap<String, Function<'ctx>>,
}

impl<'ctx> GdnChunkCudaBackend<'ctx> {
    /// Device scratch bytes (`w` and `u` in BF16, `g_cum` in FP32) required by `gdn_chunk_cuda`.
    pub(crate) const fn workspace_bytes(flat_rows: usize) -> usize {
        flat_rows
            * (GDN_HV as usize * (GDN_K as usize + GDN_V as usize) * size_of::<u16>()
                + GDN_HV as usize * size_of::<f32>())
    }

    /// Additional BF16 hoisted-`P` scratch bytes (`[flat_rows, 48, 64]` = `flat_rows * 6,144 B`)
    /// shared by the opt-in v5 and v6 paths (`0 B` when both are off).
    pub(crate) const fn p_workspace_bytes(flat_rows: usize) -> usize {
        flat_rows * GDN_HV as usize * GDN_CHUNK_SIZE as usize * size_of::<u16>()
    }

    pub(crate) const fn workspace_bytes_with_p(flat_rows: usize, hoisted_p: bool) -> usize {
        Self::workspace_bytes(flat_rows)
            + if hoisted_p {
                Self::p_workspace_bytes(flat_rows)
            } else {
                0
            }
    }

    pub fn load(
        ctx: &'ctx Context,
        directory: &Path,
        require_conv_prepare_prefill: bool,
        enable_v6: bool,
    ) -> Result<Self, ExecutorError> {
        let path = directory.join("manifest.json");
        let text = std::fs::read_to_string(&path).map_err(|source| ExecutorError::Io {
            path: path.clone(),
            source,
        })?;
        let manifest = KernelManifest::parse_any(&text)?;
        if !manifest.is_native_cuda() {
            return Err(ExecutorError::Manifest(
                "gdn_chunk_cuda kernel set must use format sm80-cuda-kernels/v1".to_owned(),
            ));
        }
        let mut specs = HashMap::new();
        for spec in manifest.kernels {
            validate_spec(&spec)?;
            if specs.insert(spec.name.clone(), spec).is_some() {
                return Err(ExecutorError::Manifest(
                    "gdn_chunk_cuda manifest has duplicate kernel entry".to_owned(),
                ));
            }
        }
        for name in CORE_KERNEL_NAMES {
            if !specs.contains_key(name) {
                return Err(ExecutorError::Manifest(format!(
                    "gdn_chunk_cuda kernel set is missing {name}"
                )));
            }
        }
        if require_conv_prepare_prefill && !specs.contains_key(CONV_PREPARE_BA_PREFILL_KERNEL) {
            return Err(ExecutorError::Manifest(format!(
                "--gdn-prefill-conv-fused requires {CONV_PREPARE_BA_PREFILL_KERNEL} in \
                 gdn_chunk_cuda kernel set (rebuild with tools/build_kernels.py --set gdn_chunk_cuda)"
            )));
        }

        let mut functions = HashMap::new();
        let images = super::manifest::verify_cubins(directory, specs.values())?;
        let mut modules = HashMap::new();
        for spec in specs.values() {
            if !enable_v6 && HoistedChunk::V6.kernels().contains(&spec.name.as_str()) {
                continue;
            }
            if !modules.contains_key(&spec.cubin) {
                modules.insert(spec.cubin.clone(), ctx.load_module(&images[&spec.cubin].0)?);
            }
            let function = modules[&spec.cubin].get_function(&spec.entry_symbol)?;
            if spec.shared_memory_bytes > 48 * 1024 {
                function.set_max_dynamic_shared_memory(spec.shared_memory_bytes)?;
            }
            functions.insert(spec.name.clone(), function);
        }
        Ok(Self { specs, functions })
    }

    pub fn has_conv_prepare_ba_prefill(&self) -> bool {
        self.functions.contains_key(CONV_PREPARE_BA_PREFILL_KERNEL)
    }

    pub fn has_v4(&self) -> bool {
        self.functions.contains_key(STATE_SCAN_V4_KERNEL)
            && self
                .functions
                .contains_key(CONV_PREPARE_BA_PREFILL_V4_KERNEL)
    }

    pub fn has_hoisted(&self, chunk: HoistedChunk) -> bool {
        chunk
            .kernels()
            .iter()
            .all(|name| self.functions.contains_key(*name))
    }

    pub fn launch_conv_prepare_ba_prefill(
        &self,
        stream: &Stream<'ctx>,
        batch: u32,
        tokens: u32,
        args: &[KernelArg<'ctx, '_>],
    ) -> Result<(), ExecutorError> {
        self.launch_conv_prepare_named(CONV_PREPARE_BA_PREFILL_KERNEL, stream, batch, tokens, args)
    }

    pub fn launch_conv_prepare_ba_prefill_v4(
        &self,
        stream: &Stream<'ctx>,
        batch: u32,
        tokens: u32,
        args: &[KernelArg<'ctx, '_>],
    ) -> Result<(), ExecutorError> {
        self.launch_conv_prepare_named(
            CONV_PREPARE_BA_PREFILL_V4_KERNEL,
            stream,
            batch,
            tokens,
            args,
        )
    }

    pub fn launch_conv_prepare_hoisted(
        &self,
        chunk: HoistedChunk,
        stream: &Stream<'ctx>,
        batch: u32,
        tokens: u32,
        args: &[KernelArg<'ctx, '_>],
    ) -> Result<(), ExecutorError> {
        self.launch_conv_prepare_named(chunk.kernels()[0], stream, batch, tokens, args)
    }

    fn launch_conv_prepare_named(
        &self,
        name: &str,
        stream: &Stream<'ctx>,
        batch: u32,
        tokens: u32,
        args: &[KernelArg<'ctx, '_>],
    ) -> Result<(), ExecutorError> {
        if batch == 0 || tokens == 0 {
            return Err(ExecutorError::InvalidBatch(format!(
                "{name} requires batch > 0 and tokens > 0, got batch={batch} tokens={tokens}"
            )));
        }
        debug_assert_eq!(args.len(), CONV_PREPARE_BA_PREFILL_ARGS.len());
        let spec = self.specs.get(name).ok_or_else(|| {
            ExecutorError::Manifest(format!("gdn_chunk_cuda kernel set is missing {name}"))
        })?;
        let function = self.functions.get(name).ok_or_else(|| {
            ExecutorError::Manifest(format!("gdn_chunk_cuda kernel set is missing {name}"))
        })?;
        let max_tiles = tokens.div_ceil(GDN_CHUNK_SIZE);
        let config = LaunchConfig::new(
            [max_tiles, batch * GDN_CONV_CHUNKS, 1],
            [spec.num_warps * 32, 1, 1],
            spec.shared_memory_bytes,
        );
        stream.launch(function, config, args)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_wy_prep(
        &self,
        stream: &Stream<'ctx>,
        decay: KernelArg<'ctx, '_>,
        beta: KernelArg<'ctx, '_>,
        k: KernelArg<'ctx, '_>,
        v: KernelArg<'ctx, '_>,
        w_out: KernelArg<'ctx, '_>,
        u_out: KernelArg<'ctx, '_>,
        g_cum_out: KernelArg<'ctx, '_>,
        cu_seqlens: KernelArg<'ctx, '_>,
        ssm_state_indices: KernelArg<'ctx, '_>,
        num_accepted_tokens: KernelArg<'ctx, '_>,
        batch: u32,
        tokens: u32,
    ) -> Result<(), ExecutorError> {
        if batch == 0 || tokens == 0 {
            return Err(ExecutorError::InvalidBatch(format!(
                "{WY_PREP_KERNEL} requires batch > 0 and tokens > 0, got batch={batch} tokens={tokens}"
            )));
        }
        let spec = &self.specs[WY_PREP_KERNEL];
        let max_chunks = tokens.div_ceil(GDN_CHUNK_SIZE);
        let config = LaunchConfig::new(
            [max_chunks, batch * GDN_HV, 1],
            [spec.num_warps * 32, 1, 1],
            spec.shared_memory_bytes,
        );
        stream.launch(
            &self.functions[WY_PREP_KERNEL],
            config,
            &[
                decay,
                beta,
                k,
                v,
                w_out,
                u_out,
                g_cum_out,
                cu_seqlens,
                ssm_state_indices,
                num_accepted_tokens,
                i64::from(batch).into(),
                i64::from(tokens).into(),
            ],
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_wy_prep_hoisted(
        &self,
        chunk: HoistedChunk,
        stream: &Stream<'ctx>,
        decay: KernelArg<'ctx, '_>,
        beta: KernelArg<'ctx, '_>,
        q: KernelArg<'ctx, '_>,
        k: KernelArg<'ctx, '_>,
        v: KernelArg<'ctx, '_>,
        w_out: KernelArg<'ctx, '_>,
        u_out: KernelArg<'ctx, '_>,
        g_cum_out: KernelArg<'ctx, '_>,
        p_out: KernelArg<'ctx, '_>,
        cu_seqlens: KernelArg<'ctx, '_>,
        ssm_state_indices: KernelArg<'ctx, '_>,
        num_accepted_tokens: KernelArg<'ctx, '_>,
        batch: u32,
        tokens: u32,
    ) -> Result<(), ExecutorError> {
        let name = chunk.kernels()[1];
        if batch == 0 || tokens == 0 {
            return Err(ExecutorError::InvalidBatch(format!(
                "{name} requires batch > 0 and tokens > 0, got batch={batch} tokens={tokens}"
            )));
        }
        let spec = self.specs.get(name).ok_or_else(|| {
            ExecutorError::Manifest(format!("gdn_chunk_cuda kernel set is missing {name}"))
        })?;
        let function = self.functions.get(name).ok_or_else(|| {
            ExecutorError::Manifest(format!("gdn_chunk_cuda kernel set is missing {name}"))
        })?;
        let max_chunks = tokens.div_ceil(GDN_CHUNK_SIZE);
        let heads = if chunk == HoistedChunk::V6 {
            GDN_H
        } else {
            GDN_HV
        };
        let config = LaunchConfig::new(
            [max_chunks, batch * heads, 1],
            [spec.num_warps * 32, 1, 1],
            spec.shared_memory_bytes,
        );
        stream.launch(
            function,
            config,
            &[
                decay,
                beta,
                q,
                k,
                v,
                w_out,
                u_out,
                g_cum_out,
                p_out,
                cu_seqlens,
                ssm_state_indices,
                num_accepted_tokens,
                i64::from(batch).into(),
                i64::from(tokens).into(),
            ],
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_state_scan(
        &self,
        stream: &Stream<'ctx>,
        q: KernelArg<'ctx, '_>,
        k: KernelArg<'ctx, '_>,
        w: KernelArg<'ctx, '_>,
        u: KernelArg<'ctx, '_>,
        g_cum: KernelArg<'ctx, '_>,
        o: KernelArg<'ctx, '_>,
        h0: KernelArg<'ctx, '_>,
        ht: KernelArg<'ctx, '_>,
        cu_seqlens: KernelArg<'ctx, '_>,
        ssm_state_indices: KernelArg<'ctx, '_>,
        num_accepted_tokens: KernelArg<'ctx, '_>,
        batch: u32,
        tokens: u32,
    ) -> Result<(), ExecutorError> {
        self.launch_state_scan_named(
            STATE_SCAN_KERNEL,
            stream,
            q,
            k,
            w,
            u,
            g_cum,
            o,
            h0,
            ht,
            cu_seqlens,
            ssm_state_indices,
            num_accepted_tokens,
            batch,
            tokens,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_state_scan_v4(
        &self,
        stream: &Stream<'ctx>,
        q: KernelArg<'ctx, '_>,
        k: KernelArg<'ctx, '_>,
        w: KernelArg<'ctx, '_>,
        u: KernelArg<'ctx, '_>,
        g_cum: KernelArg<'ctx, '_>,
        o: KernelArg<'ctx, '_>,
        h0: KernelArg<'ctx, '_>,
        ht: KernelArg<'ctx, '_>,
        cu_seqlens: KernelArg<'ctx, '_>,
        ssm_state_indices: KernelArg<'ctx, '_>,
        num_accepted_tokens: KernelArg<'ctx, '_>,
        batch: u32,
        tokens: u32,
    ) -> Result<(), ExecutorError> {
        self.launch_state_scan_named(
            STATE_SCAN_V4_KERNEL,
            stream,
            q,
            k,
            w,
            u,
            g_cum,
            o,
            h0,
            ht,
            cu_seqlens,
            ssm_state_indices,
            num_accepted_tokens,
            batch,
            tokens,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_state_scan_named(
        &self,
        name: &str,
        stream: &Stream<'ctx>,
        q: KernelArg<'ctx, '_>,
        k: KernelArg<'ctx, '_>,
        w: KernelArg<'ctx, '_>,
        u: KernelArg<'ctx, '_>,
        g_cum: KernelArg<'ctx, '_>,
        o: KernelArg<'ctx, '_>,
        h0: KernelArg<'ctx, '_>,
        ht: KernelArg<'ctx, '_>,
        cu_seqlens: KernelArg<'ctx, '_>,
        ssm_state_indices: KernelArg<'ctx, '_>,
        num_accepted_tokens: KernelArg<'ctx, '_>,
        batch: u32,
        tokens: u32,
    ) -> Result<(), ExecutorError> {
        if batch == 0 || tokens == 0 {
            return Err(ExecutorError::InvalidBatch(format!(
                "{name} requires batch > 0 and tokens > 0, got batch={batch} tokens={tokens}"
            )));
        }
        let spec = self.specs.get(name).ok_or_else(|| {
            ExecutorError::Manifest(format!("gdn_chunk_cuda kernel set is missing {name}"))
        })?;
        let function = self.functions.get(name).ok_or_else(|| {
            ExecutorError::Manifest(format!("gdn_chunk_cuda kernel set is missing {name}"))
        })?;
        let config = LaunchConfig::new(
            [GDN_V_TILES, batch * GDN_HV, 1],
            [spec.num_warps * 32, 1, 1],
            spec.shared_memory_bytes,
        );
        stream.launch(
            function,
            config,
            &[
                q,
                k,
                w,
                u,
                g_cum,
                o,
                h0,
                ht,
                cu_seqlens,
                ssm_state_indices,
                num_accepted_tokens,
                i64::from(batch).into(),
                i64::from(tokens).into(),
            ],
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_state_scan_hoisted(
        &self,
        chunk: HoistedChunk,
        stream: &Stream<'ctx>,
        q: KernelArg<'ctx, '_>,
        k: KernelArg<'ctx, '_>,
        w: KernelArg<'ctx, '_>,
        u: KernelArg<'ctx, '_>,
        g_cum: KernelArg<'ctx, '_>,
        p_in: KernelArg<'ctx, '_>,
        o: KernelArg<'ctx, '_>,
        h0: KernelArg<'ctx, '_>,
        ht: KernelArg<'ctx, '_>,
        cu_seqlens: KernelArg<'ctx, '_>,
        ssm_state_indices: KernelArg<'ctx, '_>,
        num_accepted_tokens: KernelArg<'ctx, '_>,
        batch: u32,
        tokens: u32,
    ) -> Result<(), ExecutorError> {
        let name = chunk.kernels()[2];
        if batch == 0 || tokens == 0 {
            return Err(ExecutorError::InvalidBatch(format!(
                "{name} requires batch > 0 and tokens > 0, got batch={batch} tokens={tokens}"
            )));
        }
        let spec = self.specs.get(name).ok_or_else(|| {
            ExecutorError::Manifest(format!("gdn_chunk_cuda kernel set is missing {name}"))
        })?;
        let function = self.functions.get(name).ok_or_else(|| {
            ExecutorError::Manifest(format!("gdn_chunk_cuda kernel set is missing {name}"))
        })?;
        let config = LaunchConfig::new(
            [GDN_V_TILES, batch * GDN_HV, 1],
            [spec.num_warps * 32, 1, 1],
            spec.shared_memory_bytes,
        );
        stream.launch(
            function,
            config,
            &[
                q,
                k,
                w,
                u,
                g_cum,
                p_in,
                o,
                h0,
                ht,
                cu_seqlens,
                ssm_state_indices,
                num_accepted_tokens,
                i64::from(batch).into(),
                i64::from(tokens).into(),
            ],
        )?;
        Ok(())
    }
}

fn validate_spec(spec: &KernelSpec) -> Result<(), ExecutorError> {
    let (expected_args, expected_grid): (&[(&str, &str)], &str) = match spec.name.as_str() {
        WY_PREP_KERNEL => (WY_PREP_ARGS, "(cdiv(M, 64), B * 48, 1)"),
        WY_PREP_V5_KERNEL => (WY_PREP_V5_ARGS, "(cdiv(M, 64), B * 48, 1)"),
        WY_PREP_V6_KERNEL => (WY_PREP_V5_ARGS, "(cdiv(M, 64), B * 16, 1)"),
        STATE_SCAN_KERNEL => (STATE_SCAN_ARGS, "(4, B * 48, 1)"),
        STATE_SCAN_V4_KERNEL => (STATE_SCAN_V4_ARGS, "(4, B * 48, 1)"),
        STATE_SCAN_V5_KERNEL | STATE_SCAN_V6_KERNEL => (STATE_SCAN_V5_ARGS, "(4, B * 48, 1)"),
        CONV_PREPARE_BA_PREFILL_KERNEL => {
            (CONV_PREPARE_BA_PREFILL_ARGS, "(cdiv(M, 64), B * 80, 1)")
        }
        CONV_PREPARE_BA_PREFILL_V4_KERNEL
        | CONV_PREPARE_BA_PREFILL_V5_KERNEL
        | CONV_PREPARE_BA_PREFILL_V6_KERNEL => {
            (CONV_PREPARE_BA_PREFILL_V4_ARGS, "(cdiv(M, 64), B * 80, 1)")
        }
        other => {
            return Err(ExecutorError::Manifest(format!(
                "unexpected gdn_chunk_cuda kernel {other}"
            )));
        }
    };
    if spec.entry_symbol != spec.name {
        return Err(ExecutorError::Manifest(format!(
            "{}: entry_symbol must match kernel name",
            spec.name
        )));
    }
    let shared = v6_shared(&spec.name);
    if spec.num_warps != GDN_NUM_WARPS || spec.shared_memory_bytes != shared {
        return Err(ExecutorError::Manifest(format!(
            "{}: wrong gdn_chunk_cuda launch config (expected num_warps={GDN_NUM_WARPS}, smem={shared})",
            spec.name
        )));
    }
    if spec.grid != Grid::parse(expected_grid)? {
        return Err(ExecutorError::Manifest(format!(
            "{}: wrong gdn_chunk_cuda grid (expected {expected_grid})",
            spec.name
        )));
    }
    let actual: Vec<(&str, &str)> = spec
        .arguments
        .iter()
        .map(|arg| (arg.name.as_str(), arg.argument_type.as_str()))
        .collect();
    let expected = expected_args
        .iter()
        .map(|&(name, kind)| (name, v6_abi(name, kind, &spec.name)));
    if actual.into_iter().ne(expected) {
        return Err(ExecutorError::Manifest(format!(
            "{}: wrong gdn_chunk_cuda ABI",
            spec.name
        )));
    }
    let get = |key: &str| -> Result<u32, ExecutorError> {
        spec.constexprs.get(key).copied().ok_or_else(|| {
            ExecutorError::Manifest(format!("{}: missing constexpr {key}", spec.name))
        })
    };
    let h = get("H")?;
    let hv = get("HV")?;
    let k = get("K")?;
    let v = get("V")?;
    if spec.name == CONV_PREPARE_BA_PREFILL_KERNEL
        || spec.name == CONV_PREPARE_BA_PREFILL_V4_KERNEL
        || spec.name == CONV_PREPARE_BA_PREFILL_V5_KERNEL
        || spec.name == CONV_PREPARE_BA_PREFILL_V6_KERNEL
    {
        let conv_dim = get("CONV_DIM")?;
        let state_len = get("STATE_LEN")?;
        let stride_conv_state_seq = get("STRIDE_CONV_STATE_SEQ")?;
        let stride_state_indices = get("STRIDE_STATE_INDICES")?;
        let ba_stride = get("BA_STRIDE")?;
        let tile_t = get("TILE_T")?;
        if h != GDN_H
            || hv != GDN_HV
            || k != GDN_K
            || v != GDN_V
            || conv_dim != GDN_CONV_DIM
            || state_len != GDN_CONV_STATE_STRIDE
            || stride_conv_state_seq != GDN_CONV_STATE_SEQ_STRIDE
            || stride_state_indices != GDN_INDICES_SEQ_STRIDE
            || ba_stride != GDN_BA_STRIDE
            || tile_t != GDN_CHUNK_SIZE
        {
            return Err(ExecutorError::Manifest(format!(
                "{}: unsupported conv_prepare_ba_prefill geometry H={h} HV={hv} K={k} V={v} \
                 CONV_DIM={conv_dim} STATE_LEN={state_len} STRIDE_CONV_STATE_SEQ={stride_conv_state_seq} \
                 STRIDE_STATE_INDICES={stride_state_indices} BA_STRIDE={ba_stride} TILE_T={tile_t}",
                spec.name
            )));
        }
        return Ok(());
    }
    let chunk = get("CHUNK")?;
    let stride = get("INDICES_SEQ_STRIDE")?;
    if h != GDN_H
        || hv != GDN_HV
        || k != GDN_K
        || v != GDN_V
        || chunk != GDN_CHUNK_SIZE
        || stride != GDN_INDICES_SEQ_STRIDE
    {
        return Err(ExecutorError::Manifest(format!(
            "{}: unsupported geometry H={h} HV={hv} K={k} V={v} CHUNK={chunk} STRIDE={stride}",
            spec.name
        )));
    }
    if spec.name == STATE_SCAN_KERNEL
        || spec.name == STATE_SCAN_V4_KERNEL
        || spec.name == STATE_SCAN_V5_KERNEL
        || spec.name == STATE_SCAN_V6_KERNEL
    {
        let bv = get("BV")?;
        let v_tiles = get("V_TILES")?;
        if bv != GDN_BV || v_tiles != GDN_V_TILES {
            return Err(ExecutorError::Manifest(format!(
                "{}: unsupported tiling BV={bv} V_TILES={v_tiles}",
                spec.name
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
pub(crate) fn write_mock_pack(directory: &Path) {
    write_mock_pack_entries(directory, true);
}

#[cfg(test)]
pub(crate) fn write_mock_pack_v2(directory: &Path) {
    write_mock_pack_entries(directory, false);
}

#[cfg(test)]
fn write_mock_pack_entries(directory: &Path, include_conv_prepare_prefill: bool) {
    use std::fmt::Write as _;

    std::fs::create_dir_all(directory).unwrap();
    let image = b"mock gdn_chunk_prefill cubin";
    std::fs::write(directory.join("gdn_chunk_prefill.cubin"), image).unwrap();
    let digest = sha256(image).hex();

    let mut entries: Vec<(&str, &[(&str, &str)], &str, &str)> = vec![
        (
            WY_PREP_KERNEL,
            WY_PREP_ARGS,
            "(cdiv(M, 64), B * 48, 1)",
            "{\"H\": 16, \"HV\": 48, \"K\": 128, \"V\": 128, \"CHUNK\": 64, \"INDICES_SEQ_STRIDE\": 5}",
        ),
        (
            STATE_SCAN_KERNEL,
            STATE_SCAN_ARGS,
            "(4, B * 48, 1)",
            "{\"H\": 16, \"HV\": 48, \"K\": 128, \"V\": 128, \"CHUNK\": 64, \"BV\": 32, \"V_TILES\": 4, \"INDICES_SEQ_STRIDE\": 5}",
        ),
    ];
    if include_conv_prepare_prefill {
        entries.push((
            CONV_PREPARE_BA_PREFILL_KERNEL,
            CONV_PREPARE_BA_PREFILL_ARGS,
            "(cdiv(M, 64), B * 80, 1)",
            "{\"H\": 16, \"HV\": 48, \"K\": 128, \"V\": 128, \"CONV_DIM\": 10240, \"STATE_LEN\": 7, \"STRIDE_CONV_STATE_SEQ\": 71680, \"STRIDE_STATE_INDICES\": 5, \"BA_STRIDE\": 96, \"TILE_T\": 64}",
        ));
        entries.push((
            STATE_SCAN_V4_KERNEL,
            STATE_SCAN_V4_ARGS,
            "(4, B * 48, 1)",
            "{\"H\": 16, \"HV\": 48, \"K\": 128, \"V\": 128, \"CHUNK\": 64, \"BV\": 32, \"V_TILES\": 4, \"INDICES_SEQ_STRIDE\": 5}",
        ));
        entries.push((
            CONV_PREPARE_BA_PREFILL_V4_KERNEL,
            CONV_PREPARE_BA_PREFILL_V4_ARGS,
            "(cdiv(M, 64), B * 80, 1)",
            "{\"H\": 16, \"HV\": 48, \"K\": 128, \"V\": 128, \"CONV_DIM\": 10240, \"STATE_LEN\": 7, \"STRIDE_CONV_STATE_SEQ\": 71680, \"STRIDE_STATE_INDICES\": 5, \"BA_STRIDE\": 96, \"TILE_T\": 64}",
        ));
        entries.push((
            WY_PREP_V5_KERNEL,
            WY_PREP_V5_ARGS,
            "(cdiv(M, 64), B * 48, 1)",
            "{\"H\": 16, \"HV\": 48, \"K\": 128, \"V\": 128, \"CHUNK\": 64, \"INDICES_SEQ_STRIDE\": 5}",
        ));
        entries.push((
            STATE_SCAN_V5_KERNEL,
            STATE_SCAN_V5_ARGS,
            "(4, B * 48, 1)",
            "{\"H\": 16, \"HV\": 48, \"K\": 128, \"V\": 128, \"CHUNK\": 64, \"BV\": 32, \"V_TILES\": 4, \"INDICES_SEQ_STRIDE\": 5}",
        ));
        entries.push((
            CONV_PREPARE_BA_PREFILL_V5_KERNEL,
            CONV_PREPARE_BA_PREFILL_V4_ARGS,
            "(cdiv(M, 64), B * 80, 1)",
            "{\"H\": 16, \"HV\": 48, \"K\": 128, \"V\": 128, \"CONV_DIM\": 10240, \"STATE_LEN\": 7, \"STRIDE_CONV_STATE_SEQ\": 71680, \"STRIDE_STATE_INDICES\": 5, \"BA_STRIDE\": 96, \"TILE_T\": 64}",
        ));
    }

    if include_conv_prepare_prefill {
        for (v5, v6) in HoistedChunk::V5
            .kernels()
            .into_iter()
            .zip(HoistedChunk::V6.kernels())
        {
            let &(_, args, grid, constexprs) = entries.iter().find(|entry| entry.0 == v5).unwrap();
            let grid = if v6 == WY_PREP_V6_KERNEL {
                "(cdiv(M, 64), B * 16, 1)"
            } else {
                grid
            };
            entries.push((v6, args, grid, constexprs));
        }
    }

    let mut json = String::from(
        "{\n  \"format\": \"sm80-cuda-kernels/v1\",\n  \"target\": {\"backend\": \"cuda\", \"architecture\": 80, \"warp_size\": 32},\n  \"kernels\": [\n",
    );
    for (idx, (name, args, grid, constexprs)) in entries.iter().enumerate() {
        if idx > 0 {
            json.push_str(",\n");
        }
        let mut args_json = String::new();
        for (a_idx, (a_name, a_ty)) in args.iter().enumerate() {
            if a_idx > 0 {
                args_json.push_str(", ");
            }
            let a_ty = v6_abi(a_name, a_ty, name);
            let _ = write!(
                args_json,
                "{{\"name\": \"{a_name}\", \"type\": \"{a_ty}\"}}"
            );
        }
        let shared = v6_shared(name);
        let _ = write!(
            json,
            "    {{\"name\": \"{name}\", \"entry_symbol\": \"{name}\", \"arguments\": [{args_json}], \"hidden_arguments\": [], \"constexprs\": {constexprs}, \"num_warps\": {GDN_NUM_WARPS}, \"num_stages\": 1, \"shared_memory_bytes\": {shared}, \"grid\": \"{grid}\", \"cubin\": \"gdn_chunk_prefill.cubin\", \"sha256\": \"{digest}\"}}"
        );
    }
    json.push_str("\n  ]\n}\n");
    std::fs::write(directory.join("manifest.json"), json).unwrap();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda::ffi::mock;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static COUNTER: AtomicUsize = AtomicUsize::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(label: &str) -> Self {
            let id = COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "sm80-gdn-chunk-cuda-{label}-{}-{id}",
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

    #[test]
    fn load_validates_manifest_sha_abi_grid_and_launches_both_kernels() {
        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();

        let valid = TempDir::new("valid");
        write_mock_pack(&valid.0);

        // Corrupt cubin -> KernelHashMismatch.
        let corrupt = TempDir::new("corrupt");
        write_mock_pack(&corrupt.0);
        std::fs::write(corrupt.0.join("gdn_chunk_prefill.cubin"), b"corrupt").unwrap();
        let err = GdnChunkCudaBackend::load(&ctx, &corrupt.0, false, false)
            .err()
            .unwrap();
        assert!(matches!(err, ExecutorError::KernelHashMismatch(_)), "{err}");

        // Wrong ABI -> Manifest error.
        let bad_abi = TempDir::new("badabi");
        write_mock_pack(&bad_abi.0);
        let manifest = std::fs::read_to_string(bad_abi.0.join("manifest.json")).unwrap();
        std::fs::write(
            bad_abi.0.join("manifest.json"),
            manifest.replace("\"N\", \"type\": \"i64\"", "\"N\", \"type\": \"i32\""),
        )
        .unwrap();
        let err = GdnChunkCudaBackend::load(&ctx, &bad_abi.0, false, false)
            .err()
            .unwrap();
        assert!(
            matches!(err, ExecutorError::Manifest(ref msg) if msg.contains("wrong gdn_chunk_cuda ABI")),
            "{err}"
        );

        // Wrong warps -> Manifest error.
        let bad_warps = TempDir::new("badwarps");
        write_mock_pack(&bad_warps.0);
        let manifest = std::fs::read_to_string(bad_warps.0.join("manifest.json")).unwrap();
        std::fs::write(
            bad_warps.0.join("manifest.json"),
            manifest.replacen("\"num_warps\": 4", "\"num_warps\": 8", 1),
        )
        .unwrap();
        let err = GdnChunkCudaBackend::load(&ctx, &bad_warps.0, false, false)
            .err()
            .unwrap();
        assert!(
            matches!(err, ExecutorError::Manifest(ref msg) if msg.contains("wrong gdn_chunk_cuda launch config")),
            "{err}"
        );

        // Wrong grid -> Manifest error.
        let bad_grid = TempDir::new("badgrid");
        write_mock_pack(&bad_grid.0);
        let manifest = std::fs::read_to_string(bad_grid.0.join("manifest.json")).unwrap();
        std::fs::write(
            bad_grid.0.join("manifest.json"),
            manifest.replace("(4, B * 48, 1)", "(8, B * 48, 1)"),
        )
        .unwrap();
        let err = GdnChunkCudaBackend::load(&ctx, &bad_grid.0, false, false)
            .err()
            .unwrap();
        assert!(
            matches!(err, ExecutorError::Manifest(ref msg) if msg.contains("wrong gdn_chunk_cuda grid")),
            "{err}"
        );

        // Legacy v1 FP32 w_out/u_out ABI -> Manifest error.
        let legacy_fp32 = TempDir::new("legacyfp32");
        write_mock_pack(&legacy_fp32.0);
        let manifest = std::fs::read_to_string(legacy_fp32.0.join("manifest.json")).unwrap();
        std::fs::write(
            legacy_fp32.0.join("manifest.json"),
            manifest.replace(
                "\"w_out\", \"type\": \"*bf16\"",
                "\"w_out\", \"type\": \"*fp32\"",
            ),
        )
        .unwrap();
        let err = GdnChunkCudaBackend::load(&ctx, &legacy_fp32.0, false, false)
            .err()
            .unwrap();
        assert!(
            matches!(err, ExecutorError::Manifest(ref msg) if msg.contains("wrong gdn_chunk_cuda ABI")),
            "{err}"
        );

        assert_eq!(
            GdnChunkCudaBackend::workspace_bytes(2048),
            2048 * (2 * 48 * 128 * 2 + 48 * 4)
        );

        // Backward compat: legacy v2 2-entry pack loads cleanly when require_conv_prepare_prefill=false,
        // and rejects when require_conv_prepare_prefill=true.
        let v2_pack = TempDir::new("v2compat");
        write_mock_pack_v2(&v2_pack.0);
        let legacy = GdnChunkCudaBackend::load(&ctx, &v2_pack.0, false, false).unwrap();
        assert!(!legacy.has_conv_prepare_ba_prefill());
        let err = GdnChunkCudaBackend::load(&ctx, &v2_pack.0, true, false)
            .err()
            .unwrap();
        assert!(
            matches!(err, ExecutorError::Manifest(ref msg) if msg.contains(CONV_PREPARE_BA_PREFILL_KERNEL)),
            "{err}"
        );

        // The legacy pipeline never configures the optional v6 functions.
        mock::clear_calls();
        let backend = GdnChunkCudaBackend::load(&ctx, &valid.0, true, false).unwrap();
        assert!(!backend.has_hoisted(HoistedChunk::V6));
        assert!(!mock::calls().contains(&mock::Operation::FunctionSetAttribute));
        assert!(backend.has_conv_prepare_ba_prefill());
        let stream = ctx.stream().unwrap();
        let f32_buf = ctx.allocate::<f32>(128 * 48 * 128).unwrap();
        let bf16_buf = ctx.allocate::<u16>(128 * 48 * 128).unwrap();
        let i32_buf = ctx.allocate::<i32>(16).unwrap();

        mock::clear_launches();
        backend
            .launch_wy_prep(
                &stream,
                f32_buf.as_arg(),
                f32_buf.as_arg(),
                f32_buf.as_arg(),
                bf16_buf.as_arg(),
                bf16_buf.as_arg(),
                bf16_buf.as_arg(),
                f32_buf.as_arg(),
                i32_buf.as_arg(),
                i32_buf.as_arg(),
                i32_buf.as_arg(),
                2,
                130,
            )
            .unwrap();
        backend
            .launch_state_scan(
                &stream,
                f32_buf.as_arg(),
                f32_buf.as_arg(),
                bf16_buf.as_arg(),
                bf16_buf.as_arg(),
                f32_buf.as_arg(),
                bf16_buf.as_arg(),
                f32_buf.as_arg(),
                f32_buf.as_arg(),
                i32_buf.as_arg(),
                i32_buf.as_arg(),
                i32_buf.as_arg(),
                2,
                130,
            )
            .unwrap();

        let launches = mock::launches();
        assert_eq!(launches.len(), 2);
        assert_eq!(launches[0].name, WY_PREP_KERNEL);
        assert_eq!(launches[0].grid, [3, 96, 1]);
        assert_eq!(launches[0].block, [128, 1, 1]);
        assert_eq!(launches[0].shared_memory_bytes, 0);
        assert_eq!(launches[0].arguments.len(), 12);
        assert_eq!(&launches[0].arguments[10..], &[2, 130]);

        assert_eq!(launches[1].name, STATE_SCAN_KERNEL);
        assert_eq!(launches[1].grid, [4, 96, 1]);
        assert_eq!(launches[1].block, [128, 1, 1]);
        assert_eq!(launches[1].shared_memory_bytes, 0);
        assert_eq!(launches[1].arguments.len(), 13);
        assert_eq!(&launches[1].arguments[11..], &[2, 130]);

        // Wave P5a: launch gdn_conv_prepare_ba_prefill_cuda with M=3072, B=2.
        mock::clear_launches();
        let conv_args = [
            bf16_buf.as_arg(),
            bf16_buf.as_arg(),
            bf16_buf.as_arg(),
            i32_buf.as_arg(),
            i32_buf.as_arg(),
            i32_buf.as_arg(),
            0_u64.into(),
            f32_buf.as_arg(),
            f32_buf.as_arg(),
            bf16_buf.as_arg(),
            f32_buf.as_arg(),
            bf16_buf.as_arg(),
            bf16_buf.as_arg(),
            f32_buf.as_arg(),
            f32_buf.as_arg(),
            (1.0_f32 / 128.0_f32.sqrt()).into(),
            1.0_f32.into(),
            20.0_f32.into(),
            2_i32.into(),
            17_i32.into(),
            16384_i64.into(),
            10240_i64.into(),
        ];
        backend
            .launch_conv_prepare_ba_prefill(&stream, 2, 3072, &conv_args)
            .unwrap();
        let conv_launches = mock::launches();
        assert_eq!(conv_launches.len(), 1);
        assert_eq!(conv_launches[0].name, CONV_PREPARE_BA_PREFILL_KERNEL);
        assert_eq!(conv_launches[0].grid, [48, 160, 1]);
        assert_eq!(conv_launches[0].block, [128, 1, 1]);
        assert_eq!(conv_launches[0].shared_memory_bytes, 0);
        assert_eq!(conv_launches[0].arguments.len(), 22);
        assert_eq!(conv_launches[0].arguments[6], 0);
        assert_eq!(conv_launches[0].arguments[18], 2);
        assert_eq!(conv_launches[0].arguments[20], 16384);
        assert!(
            backend
                .launch_conv_prepare_ba_prefill(&stream, 0, 64, &conv_args)
                .is_err()
        );
        assert!(
            backend
                .launch_conv_prepare_ba_prefill(&stream, 1, 0, &conv_args)
                .is_err()
        );

        // Zero batch/tokens rejected.
        assert!(
            backend
                .launch_wy_prep(
                    &stream,
                    f32_buf.as_arg(),
                    f32_buf.as_arg(),
                    f32_buf.as_arg(),
                    bf16_buf.as_arg(),
                    bf16_buf.as_arg(),
                    bf16_buf.as_arg(),
                    f32_buf.as_arg(),
                    i32_buf.as_arg(),
                    i32_buf.as_arg(),
                    i32_buf.as_arg(),
                    0,
                    64,
                )
                .is_err()
        );
        assert!(
            backend
                .launch_state_scan(
                    &stream,
                    f32_buf.as_arg(),
                    f32_buf.as_arg(),
                    bf16_buf.as_arg(),
                    bf16_buf.as_arg(),
                    f32_buf.as_arg(),
                    bf16_buf.as_arg(),
                    f32_buf.as_arg(),
                    f32_buf.as_arg(),
                    i32_buf.as_arg(),
                    i32_buf.as_arg(),
                    i32_buf.as_arg(),
                    1,
                    0,
                )
                .is_err()
        );

        // Wave V3: verify v5 workspace accounting (0 B when off, flat * 6144 B when on) and launches.
        assert_eq!(
            GdnChunkCudaBackend::workspace_bytes_with_p(3072, false),
            GdnChunkCudaBackend::workspace_bytes(3072)
        );
        assert_eq!(
            GdnChunkCudaBackend::workspace_bytes_with_p(3072, true)
                - GdnChunkCudaBackend::workspace_bytes(3072),
            3072 * 6_144
        );
        assert!(backend.has_hoisted(HoistedChunk::V5));
        assert!(!legacy.has_hoisted(HoistedChunk::V5));
        mock::clear_calls();
        let v6 = GdnChunkCudaBackend::load(&ctx, &valid.0, true, true).unwrap();
        assert!(v6.has_hoisted(HoistedChunk::V6));
        assert_eq!(
            mock::calls()
                .iter()
                .filter(|&&op| op == mock::Operation::FunctionSetAttribute)
                .count(),
            2
        );
        for (chunk, backend, wy_heads) in [
            (HoistedChunk::V5, &backend, 96),
            (HoistedChunk::V6, &v6, 32),
        ] {
            mock::clear_launches();
            backend
                .launch_conv_prepare_hoisted(chunk, &stream, 2, 130, &conv_args)
                .unwrap();
            backend
                .launch_wy_prep_hoisted(
                    chunk,
                    &stream,
                    f32_buf.as_arg(),
                    f32_buf.as_arg(),
                    bf16_buf.as_arg(),
                    f32_buf.as_arg(),
                    bf16_buf.as_arg(),
                    bf16_buf.as_arg(),
                    bf16_buf.as_arg(),
                    f32_buf.as_arg(),
                    bf16_buf.as_arg(),
                    i32_buf.as_arg(),
                    i32_buf.as_arg(),
                    i32_buf.as_arg(),
                    2,
                    130,
                )
                .unwrap();
            backend
                .launch_state_scan_hoisted(
                    chunk,
                    &stream,
                    bf16_buf.as_arg(),
                    f32_buf.as_arg(),
                    bf16_buf.as_arg(),
                    bf16_buf.as_arg(),
                    f32_buf.as_arg(),
                    bf16_buf.as_arg(),
                    bf16_buf.as_arg(),
                    f32_buf.as_arg(),
                    f32_buf.as_arg(),
                    i32_buf.as_arg(),
                    i32_buf.as_arg(),
                    i32_buf.as_arg(),
                    2,
                    130,
                )
                .unwrap();
            let launches = mock::launches();
            assert_eq!(launches.len(), 3);
            assert_eq!(launches[0].name, chunk.kernels()[0]);
            assert_eq!(launches[0].grid, [3, 160, 1]);
            assert_eq!(launches[1].name, chunk.kernels()[1]);
            assert_eq!(launches[1].grid, [3, wy_heads, 1]);
            assert_eq!(launches[1].arguments.len(), 14);
            assert_eq!(&launches[1].arguments[12..], &[2, 130]);
            assert_eq!(launches[2].name, chunk.kernels()[2]);
            assert_eq!(launches[2].grid, [4, 96, 1]);
            for launch in &launches {
                assert_eq!(launch.shared_memory_bytes, v6_shared(&launch.name));
            }
            assert_eq!(launches[2].arguments.len(), 14);
            assert_eq!(&launches[2].arguments[12..], &[2, 130]);
        }
    }
}
