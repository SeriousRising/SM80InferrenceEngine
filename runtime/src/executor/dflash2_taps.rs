//! Opt-in GPU-0 hidden-state tap capture for `Qwen4-35B-A3B-Dflash2`.
//!
//! When disabled (`None`), consumes `0 B` VRAM and adds `0` kernel launches.
//! When enabled on `QwenModelSpec::QWEN4_35B_A3B`, allocates a single contiguous
//! `[max_flat_rows, 5, 2048]` BF16 buffer on GPU 0 and launches the fused
//! `dflash2_hc_combine_mean_2048_cuda` kernel at the end of layers
//! `[19, 23, 27, 31, 35]` (immediately after MLP completes, before the next
//! layer's `hc_combine`). Captures cleanly inside CUDA Graphs with zero host sync
//! and zero PCIe transfers.

use super::*;

pub const QWEN4_DFLASH2_TARGET_LAYERS: [u32; 5] = [19, 23, 27, 31, 35];
pub const QWEN4_DFLASH2_NUM_TAPS: usize = 5;
pub const QWEN4_DFLASH2_HIDDEN_SIZE: usize = 2048;

pub(super) struct DFlash2QsaSidecarTaps<'ctx> {
    /// Captured QSA selection indices `[5, row_cap, SELECTION_STRIDE]` i32 for target layers
    /// `[19, 23, 27, 31, 35]`. Decode/verify stores `tokens` rows; prefill stores `batch` last rows.
    qsa_sel_buf: DeviceBuffer<'ctx, i32>,
    /// Captured target final hidden (`head_sample`) `[row_cap, 2048]` BF16 for DFly2 MTPFusion.
    final_hidden_buf: DeviceBuffer<'ctx, u16>,
    row_cap: usize,
    /// Minimum slot context length at which the QSA sidecar activates; target tap copies
    /// are gated on `max_pos + 16 >= min_ctx` so short-context verify pays 0 D2D overhead.
    min_ctx: usize,
}

pub(super) struct DFlash2Taps<'ctx> {
    target_layers: [u32; QWEN4_DFLASH2_NUM_TAPS],
    taps_buf: DeviceBuffer<'ctx, u16>,
    #[allow(dead_code)]
    combine_mean: Function<'ctx>,
    #[allow(dead_code)]
    combine_mean_num_warps: u32,
    #[allow(dead_code)]
    combine_mean_smem: u32,
    use_stream_mean: bool,
    skip_capture: std::cell::Cell<bool>,
    qsa_taps_active: std::cell::Cell<bool>,
    ready_rows: Option<usize>,
    qsa_sidecar: Option<DFlash2QsaSidecarTaps<'ctx>>,
}

impl<'ctx> Layer0Executor<'ctx> {
    /// Enables opt-in GPU-0 target hidden taps for `Qwen4-35B-A3B-Dflash2`.
    ///
    /// Allocates `[max_flat_rows, 5, 2048]` BF16 on GPU 0 and installs the fused
    /// `dflash2_hc_combine_mean_2048_cuda` hook at the end of `target_layers`.
    /// Clears any previously captured CUDA graphs so subsequent captures include
    /// the 5 tap nodes.
    pub fn enable_dflash2_taps(
        &mut self,
        combine_mean: Function<'ctx>,
        num_warps: u32,
        shared_memory_bytes: u32,
        target_layers: [u32; QWEN4_DFLASH2_NUM_TAPS],
    ) -> Result<(), ExecutorError> {
        if self.mtp_head {
            return Err(ExecutorError::InvalidPackage(
                "DFlash2 taps require a target executor, not an MTP drafter".to_owned(),
            ));
        }
        if self.model != QwenModelSpec::QWEN4_35B_A3B {
            return Err(ExecutorError::InvalidPackage(format!(
                "Qwen4 DFlash2 taps require {} (H=2048), got {}",
                QwenModelSpec::QWEN4_35B_A3B.name,
                self.model.name
            )));
        }
        if num_warps == 0 || num_warps > 32 {
            return Err(ExecutorError::Manifest(format!(
                "invalid dflash2_hc_combine_mean_2048_cuda num_warps {num_warps}"
            )));
        }
        for (idx, &layer) in target_layers.iter().enumerate() {
            if !self.layers.contains(&layer) || !self.layers.contains(&(layer + 1)) {
                return Err(ExecutorError::InvalidPackage(format!(
                    "DFlash2 tap layer {layer} (and next layer {}) must be in this executor's layers {:?}",
                    layer + 1,
                    self.layers
                )));
            }
            if target_layers[..idx].contains(&layer) {
                return Err(ExecutorError::InvalidPackage(format!(
                    "duplicate DFlash2 tap layer {layer}"
                )));
            }
        }
        let elems = self
            .max_flat_rows
            .checked_mul(QWEN4_DFLASH2_NUM_TAPS * QWEN4_DFLASH2_HIDDEN_SIZE)
            .ok_or_else(|| {
                ExecutorError::InvalidPackage("DFlash2 taps buffer size overflow".to_owned())
            })?;
        let taps_buf = self.context.allocate::<u16>(elems)?;
        self.footprint.step_scratch = self
            .footprint
            .step_scratch
            .saturating_add(taps_buf.byte_len());
        // Previously captured CUDA graphs do not include the 5 tap launches.
        self.graphs.clear();
        self.graph_nodes.clear();
        self.dflash2_taps = Some(DFlash2Taps {
            target_layers,
            taps_buf,
            combine_mean,
            combine_mean_num_warps: num_warps,
            combine_mean_smem: shared_memory_bytes,
            use_stream_mean: false,
            skip_capture: std::cell::Cell::new(false),
            qsa_taps_active: std::cell::Cell::new(false),
            ready_rows: None,
            qsa_sidecar: None,
        });
        Ok(())
    }

    /// Enables opt-in GPU-0 QSA selection + final-hidden capture for `DFlash2 + DFly2 QSA-Sparse`.
    /// Requires [`Self::enable_dflash2_taps`] to have been called first.
    /// Allocates ~3.6 MiB (`[5, row_cap, 2052]` i32 + `[row_cap, 2048]` BF16) and clears any
    /// previously captured CUDA graphs so subsequent captures include the D2D tap copies.
    pub fn enable_dflash2_qsa_sidecar_taps(&mut self) -> Result<(), ExecutorError> {
        self.enable_dflash2_qsa_sidecar_taps_with_min_ctx(0)
    }

    pub fn enable_dflash2_qsa_sidecar_taps_with_min_ctx(
        &mut self,
        min_ctx: usize,
    ) -> Result<(), ExecutorError> {
        let target_layers = self
            .dflash2_taps
            .as_ref()
            .ok_or_else(|| {
                ExecutorError::InvalidPackage(
                    "enable_dflash2_qsa_sidecar_taps requires enable_dflash2_taps first".to_owned(),
                )
            })?
            .target_layers;
        for &layer in &target_layers {
            let Some(pos) = self.layers.iter().position(|&l| l == layer) else {
                return Err(ExecutorError::InvalidPackage(format!(
                    "DFlash2 QSA sidecar target layer {layer} missing from executor"
                )));
            };
            if self.states[pos].qsa().is_none() {
                return Err(ExecutorError::InvalidPackage(format!(
                    "DFlash2 QSA sidecar target layer {layer} is not a QSA layer"
                )));
            }
        }
        // Both GenerationPrefill and GenerationPrompt compact each request's last token into
        // row `0..batch.len()`, so only decode/verify steps store uncompacted per-token rows
        // (<= MAX_REQUESTS * max_decode_tokens). Bounding row_cap here keeps VRAM at <= ~5.7 MiB
        // even when --prefill-chunk is 4096.
        let row_cap = (MAX_REQUESTS * self.max_decode_tokens).max(MAX_REQUESTS);
        let sel_elems = QWEN4_DFLASH2_NUM_TAPS
            .checked_mul(row_cap)
            .and_then(|v| v.checked_mul(qsa::SELECTION_STRIDE))
            .ok_or_else(|| {
                ExecutorError::InvalidPackage("DFlash2 QSA sel taps buffer overflow".to_owned())
            })?;
        let hid_elems = row_cap
            .checked_mul(QWEN4_DFLASH2_HIDDEN_SIZE)
            .ok_or_else(|| {
                ExecutorError::InvalidPackage("DFlash2 final hidden taps overflow".to_owned())
            })?;
        let qsa_sel_buf = self.context.allocate::<i32>(sel_elems)?;
        let final_hidden_buf = self.context.allocate::<u16>(hid_elems)?;
        let extra = qsa_sel_buf.byte_len() + final_hidden_buf.byte_len();
        self.footprint.step_scratch = self.footprint.step_scratch.saturating_add(extra);
        self.graphs.clear();
        self.graph_nodes.clear();
        if let Some(taps) = self.dflash2_taps.as_mut() {
            taps.qsa_taps_active.set(min_ctx == 0);
            taps.qsa_sidecar = Some(DFlash2QsaSidecarTaps {
                qsa_sel_buf,
                final_hidden_buf,
                row_cap,
                min_ctx,
            });
        }
        Ok(())
    }

    pub(super) fn update_dflash2_qsa_taps_active(&self, max_position: usize) -> bool {
        let Some(taps) = self.dflash2_taps.as_ref() else {
            return false;
        };
        let active = taps
            .qsa_sidecar
            .as_ref()
            .is_some_and(|sc| max_position.saturating_add(32) >= sc.min_ctx);
        taps.qsa_taps_active.set(active);
        active
    }

    pub(super) fn dflash2_qsa_taps_active(&self) -> bool {
        self.dflash2_taps
            .as_ref()
            .is_some_and(|taps| taps.qsa_sidecar.is_some() && taps.qsa_taps_active.get())
    }

    pub fn dflash2_qsa_sidecar_taps_enabled(&self) -> bool {
        self.dflash2_taps
            .as_ref()
            .is_some_and(|taps| taps.qsa_sidecar.is_some())
    }

    pub fn dflash2_qsa_sel_buffer(&self) -> Option<(&DeviceBuffer<'ctx, i32>, usize)> {
        self.dflash2_taps
            .as_ref()
            .and_then(|taps| taps.qsa_sidecar.as_ref())
            .map(|sc| (&sc.qsa_sel_buf, sc.row_cap))
    }

    pub fn dflash2_final_hidden_buffer(&self) -> Option<&DeviceBuffer<'ctx, u16>> {
        self.dflash2_taps
            .as_ref()
            .and_then(|taps| taps.qsa_sidecar.as_ref())
            .map(|sc| &sc.final_hidden_buf)
    }

    /// Returns zero-copy shared handles to the target QSA `[slots * max_context, 2, 256]` BF16
    /// K/V caches for DFlash2 tap layers `[19, 23, 27, 31, 35]`, plus `max_context`.
    #[allow(clippy::type_complexity)]
    pub fn dflash2_qsa_kv_shared(
        &self,
    ) -> Option<(
        [(DeviceBuffer<'ctx, u16>, DeviceBuffer<'ctx, u16>); QWEN4_DFLASH2_NUM_TAPS],
        usize,
    )> {
        let taps = self.dflash2_taps.as_ref()?;
        let max_ctx = self.qsa.as_ref()?.max_context;
        let mut pairs: Vec<(DeviceBuffer<'ctx, u16>, DeviceBuffer<'ctx, u16>)> =
            Vec::with_capacity(QWEN4_DFLASH2_NUM_TAPS);
        for &layer in &taps.target_layers {
            let pos = self.layers.iter().position(|&l| l == layer)?;
            let caches = self.states[pos].qsa()?;
            pairs.push((caches.key.share(), caches.value.share()));
        }
        let arr: [(DeviceBuffer<'ctx, u16>, DeviceBuffer<'ctx, u16>); QWEN4_DFLASH2_NUM_TAPS] =
            pairs.try_into().ok()?;
        Some((arr, max_ctx))
    }

    /// Captures QSA `caches.selection` for DFlash2 QSA-Sparse tap layers `[19, 23, 27, 31, 35]`
    /// before the next QSA layer overwrites shared selection scratch.
    pub(super) fn capture_dflash2_qsa_selection(
        &self,
        layer: u32,
        selection: &DeviceBuffer<'ctx, i32>,
        tokens: u32,
        is_prefill: bool,
    ) -> Result<(), ExecutorError> {
        let Some(taps) = self.dflash2_taps.as_ref() else {
            return Ok(());
        };
        if !taps.qsa_taps_active.get() {
            return Ok(());
        }
        let Some(sc) = taps.qsa_sidecar.as_ref() else {
            return Ok(());
        };
        let Some(tap_idx) = taps.target_layers.iter().position(|&t| t == layer) else {
            return Ok(());
        };
        let stride = qsa::SELECTION_STRIDE;
        let layer_base = tap_idx * sc.row_cap * stride;
        if is_prefill {
            let last_rows = self.prefill_last_rows.borrow();
            let count = if last_rows.len > 0 { last_rows.len } else { 1 };
            let cap_count = count.min(sc.row_cap);
            for i in 0..cap_count {
                let row = if last_rows.len > 0 {
                    last_rows.rows[i] as usize
                } else {
                    tokens.saturating_sub(1) as usize
                };
                self.stream.copy_device_range(
                    selection,
                    row * stride,
                    &sc.qsa_sel_buf,
                    layer_base + i * stride,
                    stride,
                )?;
            }
        } else {
            let rows = (tokens as usize).min(sc.row_cap);
            if rows > 0 {
                self.stream.copy_device_range(
                    selection,
                    0,
                    &sc.qsa_sel_buf,
                    layer_base,
                    rows * stride,
                )?;
            }
        }
        Ok(())
    }

    /// Captures a single target final-hidden row (`head_sample[src_row]`) into `final_hidden_buf[dst_row]`.
    pub(super) fn capture_dflash2_final_hidden_row(
        &self,
        src_row: usize,
        dst_row: usize,
    ) -> Result<(), ExecutorError> {
        let Some(taps) = self.dflash2_taps.as_ref() else {
            return Ok(());
        };
        if !taps.qsa_taps_active.get() {
            return Ok(());
        }
        let Some(sc) = taps.qsa_sidecar.as_ref() else {
            return Ok(());
        };
        if dst_row < sc.row_cap {
            self.stream.copy_device_range(
                &self.scratch.head_sample,
                src_row * QWEN4_DFLASH2_HIDDEN_SIZE,
                &sc.final_hidden_buf,
                dst_row * QWEN4_DFLASH2_HIDDEN_SIZE,
                QWEN4_DFLASH2_HIDDEN_SIZE,
            )?;
        }
        Ok(())
    }

    /// Captures contiguous `rows` of `head_sample[0..rows]` (or prefill `last_rows`) into `final_hidden_buf`.
    pub(super) fn capture_dflash2_final_hidden_rows(
        &self,
        head_tokens: u32,
        is_prefill: bool,
        already_compacted_last_rows: bool,
    ) -> Result<(), ExecutorError> {
        let Some(taps) = self.dflash2_taps.as_ref() else {
            return Ok(());
        };
        if !taps.qsa_taps_active.get() {
            return Ok(());
        }
        let Some(sc) = taps.qsa_sidecar.as_ref() else {
            return Ok(());
        };
        if is_prefill && !already_compacted_last_rows {
            let last_rows = self.prefill_last_rows.borrow();
            let count = if last_rows.len > 0 { last_rows.len } else { 1 };
            let cap_count = count.min(sc.row_cap);
            for i in 0..cap_count {
                let row = if last_rows.len > 0 {
                    last_rows.rows[i] as usize
                } else {
                    head_tokens.saturating_sub(1) as usize
                };
                self.stream.copy_device_range(
                    &self.scratch.head_sample,
                    row * QWEN4_DFLASH2_HIDDEN_SIZE,
                    &sc.final_hidden_buf,
                    i * QWEN4_DFLASH2_HIDDEN_SIZE,
                    QWEN4_DFLASH2_HIDDEN_SIZE,
                )?;
            }
        } else {
            let rows = (head_tokens as usize).min(sc.row_cap);
            if rows > 0 {
                self.stream.copy_device_range(
                    &self.scratch.head_sample,
                    0,
                    &sc.final_hidden_buf,
                    0,
                    rows * QWEN4_DFLASH2_HIDDEN_SIZE,
                )?;
            }
        }
        Ok(())
    }

    pub fn dflash2_taps_enabled(&self) -> bool {
        self.dflash2_taps.is_some()
    }

    pub fn set_skip_dflash2_taps(&self, skip: bool) {
        if let Some(taps) = self.dflash2_taps.as_ref() {
            taps.skip_capture.set(skip);
        }
    }

    pub fn dflash2_taps_ready_rows(&self) -> Option<usize> {
        self.dflash2_taps.as_ref().and_then(|taps| taps.ready_rows)
    }

    pub fn dflash2_taps_buffer(&self) -> Option<&DeviceBuffer<'ctx, u16>> {
        self.dflash2_taps.as_ref().map(|taps| &taps.taps_buf)
    }

    /// Raw GPU-0 device address of `[max_flat_rows, 5, 2048]` BF16 taps for zero-copy
    /// consumption by `Qwen4DFlash2Drafter`.
    pub fn dflash2_taps_device_ptr(&self) -> Option<u64> {
        self.dflash2_taps
            .as_ref()
            .map(|taps| taps.taps_buf.raw_address())
    }

    /// Captures the learned `attn_hyper_connection.mix` (`attn_input`) at layer
    /// `target_layer_id + 1` (`[20, 24, 28, 32, 36]`), matching the tap contract
    /// used by `RadixArk/Qwen4-35B-A3B-Dflash2` (SGLang PR #38642).
    pub(super) fn capture_dflash2_attn_input(
        &self,
        layer: u32,
        tokens: u32,
    ) -> Result<(), ExecutorError> {
        let Some(taps) = self.dflash2_taps.as_ref() else {
            return Ok(());
        };
        if taps.use_stream_mean || taps.skip_capture.get() {
            return Ok(());
        }
        let Some(prev_layer) = layer.checked_sub(1) else {
            return Ok(());
        };
        let Some(tap_idx) = taps.target_layers.iter().position(|&target| target == prev_layer) else {
            return Ok(());
        };
        self.stream.copy_device_strided(
            &self.scratch.attn_input,
            0,
            QWEN4_DFLASH2_HIDDEN_SIZE,
            &taps.taps_buf,
            tap_idx * QWEN4_DFLASH2_HIDDEN_SIZE,
            QWEN4_DFLASH2_NUM_TAPS * QWEN4_DFLASH2_HIDDEN_SIZE,
            QWEN4_DFLASH2_HIDDEN_SIZE,
            tokens as usize,
        )?;
        Ok(())
    }

    pub(super) fn capture_dflash2_layer(&self, layer: u32, tokens: u32) -> Result<(), ExecutorError> {
        let Some(taps) = self.dflash2_taps.as_ref() else {
            return Ok(());
        };
        if !taps.use_stream_mean || taps.skip_capture.get() {
            return Ok(());
        }
        let Some(tap_idx) = taps.target_layers.iter().position(|&target| target == layer) else {
            return Ok(());
        };
        let cfg = LaunchConfig::new(
            [tokens, 1, 1],
            [taps.combine_mean_num_warps * 32, 1, 1],
            taps.combine_mean_smem,
        );
        let args = [
            self.scratch.streams_b.as_arg(),
            self.scratch.pending_block.as_arg(),
            self.scratch.pending_injection.as_arg(),
            taps.taps_buf.as_arg(),
            (tap_idx as u32).into(),
            (QWEN4_DFLASH2_NUM_TAPS as u32).into(),
            tokens.into(),
        ];
        self.stream.launch(&taps.combine_mean, cfg, &args)?;
        Ok(())
    }

    pub(super) fn invalidate_dflash2_taps(&mut self) {
        if let Some(taps) = self.dflash2_taps.as_mut() {
            taps.ready_rows = None;
        }
    }

    pub(super) fn finish_dflash2_taps(&mut self, total_rows: usize) {
        if let Some(taps) = self.dflash2_taps.as_mut() {
            taps.ready_rows = Some(total_rows);
        }
    }
}
