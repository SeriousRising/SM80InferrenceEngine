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
    ready_rows: Option<usize>,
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
            ready_rows: None,
        });
        Ok(())
    }

    pub fn dflash2_taps_enabled(&self) -> bool {
        self.dflash2_taps.is_some()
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
        if taps.use_stream_mean {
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
        if !taps.use_stream_mean {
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
