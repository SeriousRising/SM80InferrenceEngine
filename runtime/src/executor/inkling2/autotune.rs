use super::*;

impl<'ctx> Inkling2Executor<'ctx> {
    pub(super) fn autotune_cublaslt(&mut self) -> Result<(), ExecutorError> {
        let buckets = [1, 4, 8, 16, 32, 56];
        let mut rows = buckets
            .into_iter()
            .filter(|&m| m <= self.options.max_step_tokens)
            .collect::<Vec<_>>();
        if rows.last() != Some(&self.options.max_step_tokens) {
            rows.push(self.options.max_step_tokens);
        }

        let s = &self.scratch;
        let h = HIDDEN_SIZE;
        for m in rows {
            preplan_batched_message_gate(&self.blas, &self.options, m)?;
            let mut bf16_shapes = HashSet::new();
            let mut fp32_shapes = HashSet::new();
            let mut tune_bf16 =
                |blas: &mut Blas<'ctx>, x, w, y, n, k| -> Result<(), ExecutorError> {
                    if self
                        .options
                        .skinny_gemm_kernel([m, n, k], GemmOutput::Bf16)
                        .is_none()
                        && bf16_shapes.insert([n, k])
                    {
                        blas.autotune_shape(
                            &self.stream,
                            &s.cublas_workspace,
                            x,
                            w,
                            y,
                            m as u32,
                            n as u32,
                            k as u32,
                        )?;
                    }
                    Ok(())
                };
            let mut tune_fp32 =
                |blas: &mut Blas<'ctx>, x, w, y, n, k| -> Result<(), ExecutorError> {
                    if self
                        .options
                        .skinny_gemm_kernel([m, n, k], GemmOutput::F32)
                        .is_none()
                        && fp32_shapes.insert([n, k])
                    {
                        blas.autotune_shape_f32(
                            &self.stream,
                            &s.cublas_workspace,
                            x,
                            w,
                            y,
                            m as u32,
                            n as u32,
                            k as u32,
                        )?;
                    }
                    Ok(())
                };

            for layer in &self.weights.layers {
                let qrsg = match &layer.qrsg {
                    LayerQrsgWeights::Split {
                        wq_du,
                        wr_du,
                        sink_proj,
                        ..
                    } => [
                        Some((wq_du, &s.q_proj_bf16, Q_DIM)),
                        Some((wr_du, &s.r_proj_bf16, R_DIM)),
                        Some((sink_proj, &s.sink_bf16, HEADS)),
                    ],
                    LayerQrsgWeights::Fused { wqrsg } => {
                        [Some((wqrsg, &s.moe_gate_up_bf16, QRSG_DIM)), None, None]
                    }
                };
                let kv = match &layer.kv {
                    LayerKvWeights::Split { wk_dv, .. } => (wk_dv, &s.k_proj_bf16, KV_DIM),
                    LayerKvWeights::Fused { wkv } => (wkv, &s.moe_partial_bf16, KV_PACKED_DIM),
                    LayerKvWeights::GlobalFused { wk, .. } => {
                        (wk, &s.moe_partial_bf16, GLOBAL_KV_PACKED_DIM)
                    }
                };
                for (w, y, n) in qrsg.into_iter().flatten().chain([kv]) {
                    tune_bf16(&mut self.blas, &s.norm_q_bf16, w, y, n, h)?;
                }
                if let LayerNormAndSconv::Global {
                    k_weight_proj: Some(w),
                    ..
                } = &layer.norm_and_sconv
                {
                    tune_bf16(
                        &mut self.blas,
                        &s.norm_q_bf16,
                        w,
                        &s.k_dyn_bf16,
                        DYNAMIC_SCONV_DIM,
                        h,
                    )?;
                }
                tune_bf16(
                    &mut self.blas,
                    &s.attn_out_bf16,
                    &layer.wo_ud,
                    &s.o_proj_bf16,
                    h,
                    Q_DIM,
                )?;
                if !self.options.use_fast_router_gemm(m) {
                    tune_bf16(
                        &mut self.blas,
                        &s.mlp_in_bf16,
                        &layer.gate_weight,
                        &s.router_logits_bf16,
                        NUM_EXPERTS,
                        h,
                    )?;
                }

                // The MLP controller always uses the single-branch path, even with batched attention controllers.
                let Some(controllers) = &layer.controllers else {
                    continue;
                };
                let gate = controllers.mlp();
                if matches!(&gate.up, MessageGateUpWeights::Split { .. })
                    && m <= MESSAGE_GATE_FUSED_MAX_M
                {
                    continue;
                }
                tune_bf16(
                    &mut self.blas,
                    &s.mg_cat_bf16,
                    &gate.down,
                    &s.mg_gate_bf16,
                    GATE_RANK,
                    2 * h,
                )?;
                match &gate.up {
                    MessageGateUpWeights::Split { forget, .. } => tune_fp32(
                        &mut self.blas,
                        &s.mg_gate_bf16,
                        forget,
                        &s.mg_forget_f32,
                        h,
                        GATE_RANK,
                    )?,
                    MessageGateUpWeights::Fused { forget_gain }
                        if !self.options.fast_message_gate || m > MESSAGE_GATE_TC_MAX_M =>
                    {
                        tune_fp32(
                            &mut self.blas,
                            &s.mg_gate_bf16,
                            forget_gain,
                            &s.logits_f32,
                            2 * h,
                            GATE_RANK,
                        )?;
                    }
                    MessageGateUpWeights::Fused { .. } => {}
                }
            }
        }

        let max_rows = max_startup_logit_rows(&self.options, self.max_verify_len);
        let mut logit_rows: Vec<_> = buckets.into_iter().filter(|&m| m <= max_rows).collect();
        if self.options.prefill_last_row_logits && logit_rows.last() != Some(&max_rows) {
            logit_rows.push(max_rows);
        }
        for m in logit_rows {
            if self
                .options
                .skinny_gemm_kernel([m, VOCAB_SIZE, h], GemmOutput::F32)
                .is_some()
            {
                continue;
            }
            self.blas.autotune_shape_f32(
                &self.stream,
                &s.cublas_workspace,
                &s.final_normed_bf16,
                &self.weights.unembed,
                &s.logits_f32,
                m as u32,
                VOCAB_SIZE as u32,
                h as u32,
            )?;
        }
        Ok(())
    }
}
