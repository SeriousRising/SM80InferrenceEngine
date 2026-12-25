//! Pixtral Vision Encoder (`30L`, `patch_size=14`, `spatial_merge_size=2`, `max_image_size=1540`)
//! + `pre_mm_projector_norm` + channel-major 2x2 `patch_merger` + `vision_language_adapter` (`GELU(tanh)`).

use crate::cuda::{Blas, Context, DeviceBuffer, KernelArg, LaunchConfig, Stream};

use super::config::{ShardedSafetensors, VisionEncoderConfig};
use super::kernels::NemoChonkKernels;

const CLIP_MEAN: [f32; 3] = [0.48145466, 0.4578275, 0.40821073];
const CLIP_STD: [f32; 3] = [0.26862954, 0.26130258, 0.27577711];

#[derive(Clone, Debug)]
pub struct PreprocessedImage {
    pub chw: Vec<f32>,
    pub h_px: usize,
    pub w_px: usize,
    pub h_p: usize,
    pub w_p: usize,
    pub nrows: usize,
    pub ncols: usize,
}

/// Compute Pixtral target pixel dimensions (multiples of `patch_size * spatial_merge_size = 28`,
/// preserving aspect ratio, capped at `max_image_size = 1540`).
pub fn pixtral_target_dims(
    height: usize,
    width: usize,
    patch_size: usize,
    merge_size: usize,
    max_image_size: usize,
) -> (usize, usize, usize, usize) {
    let eff = patch_size * merge_size; // 28
    let max_f = max_image_size as f64;
    let ratio = (height as f64 / max_f).max(width as f64 / max_f);
    let (h1, w1) = if ratio > 1.0 {
        (
            ((height as f64 / ratio).floor() as usize).max(1),
            ((width as f64 / ratio).floor() as usize).max(1),
        )
    } else {
        (height.max(1), width.max(1))
    };
    let nrows = h1.div_ceil(eff).clamp(1, max_image_size / eff);
    let ncols = w1.div_ceil(eff).clamp(1, max_image_size / eff);
    (nrows * eff, ncols * eff, nrows, ncols)
}

/// Preprocess packed RGB u8 image `[H * W * 3]` into CLIP-normalized CHW float32
/// resized via Catmull-Rom bicubic interpolation to Pixtral's `(H_px, W_px)` grid.
pub fn preprocess_rgb_image(
    rgb: &[u8],
    src_h: usize,
    src_w: usize,
    cfg: &VisionEncoderConfig,
) -> Result<PreprocessedImage, String> {
    if src_h == 0 || src_w == 0 {
        return Err(format!("image dimensions must be non-zero, got {src_h}x{src_w}"));
    }
    let expected = src_h
        .checked_mul(src_w)
        .and_then(|v| v.checked_mul(3))
        .ok_or_else(|| format!("RGB dimension overflow for {src_h}x{src_w}"))?;
    if rgb.len() != expected {
        return Err(format!(
            "RGB buffer len {} != {}x{}x3",
            rgb.len(),
            src_h,
            src_w
        ));
    }
    let (h_px, w_px, nrows, ncols) = pixtral_target_dims(
        src_h,
        src_w,
        cfg.patch_size,
        cfg.spatial_merge_size,
        cfg.max_image_size,
    );
    let mut chw = vec![0.0f32; 3 * h_px * w_px];

    let cubic_w = |t: f32| -> f32 {
        let a = t.abs();
        if a < 1.0 {
            1.5 * a * a * a - 2.5 * a * a + 1.0
        } else if a < 2.0 {
            -0.5 * a * a * a + 2.5 * a * a - 4.0 * a + 2.0
        } else {
            0.0
        }
    };

    let scale_y = src_h as f32 / h_px as f32;
    let scale_x = src_w as f32 / w_px as f32;

    // Separable 2-pass Catmull-Rom bicubic resize (horizontal -> vertical): 4+4 taps vs 16 taps!
    let mut x_taps: Vec<([usize; 4], [f32; 4])> = Vec::with_capacity(w_px);
    for x in 0..w_px {
        let sx = (x as f32 + 0.5) * scale_x - 0.5;
        let ix = sx.floor() as isize;
        let fx = sx - ix as f32;
        let mut xs = [0usize; 4];
        let mut wx = [0.0f32; 4];
        let mut wx_sum = 0.0f32;
        for k in 0..4 {
            xs[k] = (ix + k as isize - 1).clamp(0, src_w as isize - 1) as usize;
            let w = cubic_w(k as f32 - 1.0 - fx);
            wx[k] = w;
            wx_sum += w;
        }
        let inv = if wx_sum != 0.0 { 1.0 / wx_sum } else { 1.0 };
        for w in &mut wx {
            *w *= inv;
        }
        x_taps.push((xs, wx));
    }

    // Pass 1: horizontal resample [src_h, w_px, 3]
    let mut horiz = vec![0.0f32; src_h * w_px * 3];
    for y in 0..src_h {
        let src_row = &rgb[y * src_w * 3..(y + 1) * src_w * 3];
        let dst_row = &mut horiz[y * w_px * 3..(y + 1) * w_px * 3];
        for (x, &(xs, wx)) in x_taps.iter().enumerate() {
            let mut r = 0.0f32;
            let mut g = 0.0f32;
            let mut b = 0.0f32;
            for k in 0..4 {
                let off = xs[k] * 3;
                let w = wx[k];
                r += w * (src_row[off] as f32);
                g += w * (src_row[off + 1] as f32);
                b += w * (src_row[off + 2] as f32);
            }
            let d = x * 3;
            dst_row[d] = r;
            dst_row[d + 1] = g;
            dst_row[d + 2] = b;
        }
    }

    // Pass 2: vertical resample + CLIP normalize into CHW [3, h_px, w_px]
    let plane = h_px * w_px;
    let inv_255 = 1.0f32 / 255.0;
    let inv_std = [1.0 / CLIP_STD[0], 1.0 / CLIP_STD[1], 1.0 / CLIP_STD[2]];
    for y in 0..h_px {
        let sy = (y as f32 + 0.5) * scale_y - 0.5;
        let iy = sy.floor() as isize;
        let fy = sy - iy as f32;
        let mut ys = [0usize; 4];
        let mut wy = [0.0f32; 4];
        let mut wy_sum = 0.0f32;
        for k in 0..4 {
            ys[k] = (iy + k as isize - 1).clamp(0, src_h as isize - 1) as usize;
            let w = cubic_w(k as f32 - 1.0 - fy);
            wy[k] = w;
            wy_sum += w;
        }
        let inv = if wy_sum != 0.0 { 1.0 / wy_sum } else { 1.0 };
        for w in &mut wy {
            *w *= inv;
        }
        let row0 = &horiz[ys[0] * w_px * 3..(ys[0] + 1) * w_px * 3];
        let row1 = &horiz[ys[1] * w_px * 3..(ys[1] + 1) * w_px * 3];
        let row2 = &horiz[ys[2] * w_px * 3..(ys[2] + 1) * w_px * 3];
        let row3 = &horiz[ys[3] * w_px * 3..(ys[3] + 1) * w_px * 3];
        let (wy0, wy1, wy2, wy3) = (wy[0], wy[1], wy[2], wy[3]);
        let dst_off = y * w_px;
        for x in 0..w_px {
            let s = x * 3;
            let r = (wy0 * row0[s] + wy1 * row1[s] + wy2 * row2[s] + wy3 * row3[s]) * inv_255;
            let g = (wy0 * row0[s + 1] + wy1 * row1[s + 1] + wy2 * row2[s + 1] + wy3 * row3[s + 1]) * inv_255;
            let b = (wy0 * row0[s + 2] + wy1 * row1[s + 2] + wy2 * row2[s + 2] + wy3 * row3[s + 2]) * inv_255;
            chw[dst_off + x] = (r.clamp(0.0, 1.0) - CLIP_MEAN[0]) * inv_std[0];
            chw[plane + dst_off + x] = (g.clamp(0.0, 1.0) - CLIP_MEAN[1]) * inv_std[1];
            chw[2 * plane + dst_off + x] = (b.clamp(0.0, 1.0) - CLIP_MEAN[2]) * inv_std[2];
        }
    }

    Ok(PreprocessedImage {
        chw,
        h_px,
        w_px,
        h_p: h_px / cfg.patch_size,
        w_p: w_px / cfg.patch_size,
        nrows,
        ncols,
    })
}

struct VitLayerWeights<'ctx> {
    attn_norm: DeviceBuffer<'ctx, u16>,
    wq: DeviceBuffer<'ctx, u16>,
    wk: DeviceBuffer<'ctx, u16>,
    wv: DeviceBuffer<'ctx, u16>,
    wo: DeviceBuffer<'ctx, u16>,
    ffn_norm: DeviceBuffer<'ctx, u16>,
    w1: DeviceBuffer<'ctx, u16>,
    w2: DeviceBuffer<'ctx, u16>,
    w3: DeviceBuffer<'ctx, u16>,
}

pub struct PixtralVisionEncoder<'ctx> {
    pub cfg: VisionEncoderConfig,
    lm_dim: usize,
    norm_eps: f32,
    patch_conv: DeviceBuffer<'ctx, u16>,
    ln_pre: DeviceBuffer<'ctx, u16>,
    layers: Vec<VitLayerWeights<'ctx>>,
    pre_mm_norm: DeviceBuffer<'ctx, u16>,
    patch_merger: DeviceBuffer<'ctx, u16>,
    adapter_w_in: DeviceBuffer<'ctx, u16>,
    adapter_w_out: DeviceBuffer<'ctx, u16>,
}

impl<'ctx> PixtralVisionEncoder<'ctx> {
    pub fn load(
        ctx: &'ctx Context,
        stream: &Stream<'ctx>,
        sf: &ShardedSafetensors,
        cfg: &VisionEncoderConfig,
        lm_dim: usize,
        norm_eps: f32,
    ) -> Result<Self, String> {
        let upload = |name: &str| -> Result<DeviceBuffer<'ctx, u16>, String> {
            let (_meta, data) = sf.read_bf16_u16(name)?;
            let buf = ctx
                .allocate::<u16>(data.len())
                .map_err(|e| format!("alloc {name}: {e}"))?;
            stream
                .copy_from_host_slice_at_async(&data, &buf, 0)
                .map_err(|e| format!("upload {name}: {e}"))?;
            Ok(buf)
        };

        let patch_conv = upload("vision_encoder.patch_conv.weight")?;
        let ln_pre = upload("vision_encoder.ln_pre.weight")?;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let p = format!("vision_encoder.transformer.layers.{l}");
            layers.push(VitLayerWeights {
                attn_norm: upload(&format!("{p}.attention_norm.weight"))?,
                wq: upload(&format!("{p}.attention.wq.weight"))?,
                wk: upload(&format!("{p}.attention.wk.weight"))?,
                wv: upload(&format!("{p}.attention.wv.weight"))?,
                wo: upload(&format!("{p}.attention.wo.weight"))?,
                ffn_norm: upload(&format!("{p}.ffn_norm.weight"))?,
                w1: upload(&format!("{p}.feed_forward.w1.weight"))?,
                w2: upload(&format!("{p}.feed_forward.w2.weight"))?,
                w3: upload(&format!("{p}.feed_forward.w3.weight"))?,
            });
        }
        let pre_mm_norm = upload("pre_mm_projector_norm.weight")?;
        let patch_merger = upload("patch_merger.merging_layer.weight")?;
        let adapter_w_in = upload("vision_language_adapter.w_in.weight")?;
        let adapter_w_out = upload("vision_language_adapter.w_out.weight")?;
        stream
            .synchronize()
            .map_err(|e| format!("vision sync: {e}"))?;

        Ok(Self {
            cfg: cfg.clone(),
            lm_dim,
            norm_eps,
            patch_conv,
            ln_pre,
            layers,
            pre_mm_norm,
            patch_merger,
            adapter_w_in,
            adapter_w_out,
        })
    }

    /// Encode one preprocessed image into `[nrows * ncols, lm_dim]` BF16 device embeddings.
    pub fn encode(
        &self,
        ctx: &'ctx Context,
        stream: &Stream<'ctx>,
        blas: &Blas<'ctx>,
        blas_ws: &DeviceBuffer<'ctx, u8>,
        k: &NemoChonkKernels<'ctx>,
        img: &PreprocessedImage,
    ) -> Result<DeviceBuffer<'ctx, u16>, String> {
        let d = self.cfg.hidden_size;
        let inter = self.cfg.intermediate_size;
        let n_heads = self.cfg.num_attention_heads;
        let p = self.cfg.patch_size;
        let n_patches = img.h_p * img.w_p;
        let feat_dim = 3 * p * p;
        let n_merged = img.nrows * img.ncols;

        let d_img = ctx
            .allocate::<f32>(img.chw.len())
            .map_err(|e| e.to_string())?;
        stream
            .copy_from_host_slice_at_async(&img.chw, &d_img, 0)
            .map_err(|e| e.to_string())?;

        let d_patches = ctx
            .allocate::<u16>(n_patches * feat_dim)
            .map_err(|e| e.to_string())?;
        let d_x = ctx.allocate::<u16>(n_patches * d).map_err(|e| e.to_string())?;
        let d_norm = ctx.allocate::<u16>(n_patches * d).map_err(|e| e.to_string())?;
        let d_q = ctx.allocate::<u16>(n_patches * d).map_err(|e| e.to_string())?;
        let d_k = ctx.allocate::<u16>(n_patches * d).map_err(|e| e.to_string())?;
        let d_v = ctx.allocate::<u16>(n_patches * d).map_err(|e| e.to_string())?;
        let d_attn = ctx.allocate::<u16>(n_patches * d).map_err(|e| e.to_string())?;
        let d_proj = ctx.allocate::<u16>(n_patches * d).map_err(|e| e.to_string())?;
        let d_g1 = ctx
            .allocate::<u16>(n_patches * inter)
            .map_err(|e| e.to_string())?;
        let d_g3 = ctx
            .allocate::<u16>(n_patches * inter)
            .map_err(|e| e.to_string())?;

        // 1. Patchify -> patch_conv GEMM -> ln_pre
        stream
            .launch(
                &k.vit_patchify_bf16,
                LaunchConfig::new([(feat_dim as u32).div_ceil(256), n_patches as u32, 1], [256, 1, 1], 0),
                &[
                    d_img.as_arg(),
                    d_patches.as_arg(),
                    KernelArg::from(img.h_p as i32),
                    KernelArg::from(img.w_p as i32),
                    KernelArg::from(p as i32),
                ],
            )
            .map_err(|e| e.to_string())?;
        blas.gemm_bf16(
            stream,
            blas_ws,
            &d_patches,
            &self.patch_conv,
            &d_norm,
            n_patches as u32,
            d as u32,
            feat_dim as u32,
        )
        .map_err(|e| e.to_string())?;
        stream
            .launch(
                &k.rmsnorm_bf16,
                LaunchConfig::new([n_patches as u32, 1, 1], [256, 1, 1], 0),
                &[
                    d_norm.as_arg(),
                    self.ln_pre.as_arg(),
                    d_x.as_arg(),
                    KernelArg::from(n_patches as i32),
                    KernelArg::from(d as i32),
                    KernelArg::from(self.norm_eps),
                ],
            )
            .map_err(|e| e.to_string())?;

        // 2. 30 Pixtral ViT blocks
        let n_elems_d = (n_patches * d) as i64;
        let n_elems_ff = (n_patches * inter) as i64;
        for layer in &self.layers {
            stream
                .launch(
                    &k.rmsnorm_bf16,
                    LaunchConfig::new([n_patches as u32, 1, 1], [256, 1, 1], 0),
                    &[
                        d_x.as_arg(),
                        layer.attn_norm.as_arg(),
                        d_norm.as_arg(),
                        KernelArg::from(n_patches as i32),
                        KernelArg::from(d as i32),
                        KernelArg::from(self.norm_eps),
                    ],
                )
                .map_err(|e| e.to_string())?;

            blas.gemm_bf16(stream, blas_ws, &d_norm, &layer.wq, &d_q, n_patches as u32, d as u32, d as u32)
                .map_err(|e| e.to_string())?;
            blas.gemm_bf16(stream, blas_ws, &d_norm, &layer.wk, &d_k, n_patches as u32, d as u32, d as u32)
                .map_err(|e| e.to_string())?;
            blas.gemm_bf16(stream, blas_ws, &d_norm, &layer.wv, &d_v, n_patches as u32, d as u32, d as u32)
                .map_err(|e| e.to_string())?;

            stream
                .launch(
                    &k.vit_rope_interleaved_bf16,
                    LaunchConfig::new([n_patches as u32, n_heads as u32, 1], [64, 1, 1], 0),
                    &[
                        d_q.as_arg(),
                        d_k.as_arg(),
                        KernelArg::from(img.h_p as i32),
                        KernelArg::from(img.w_p as i32),
                        KernelArg::from(n_heads as i32),
                        KernelArg::from(self.cfg.rope_theta),
                    ],
                )
                .map_err(|e| e.to_string())?;

            stream
                .launch(
                    &k.vit_attn_bf16,
                    LaunchConfig::new([(n_patches as u32).div_ceil(64), n_heads as u32, 1], [128, 1, 1], 0),
                    &[
                        d_q.as_arg(),
                        d_k.as_arg(),
                        d_v.as_arg(),
                        d_attn.as_arg(),
                        KernelArg::from(n_patches as i32),
                        KernelArg::from(n_heads as i32),
                    ],
                )
                .map_err(|e| e.to_string())?;

            blas.gemm_bf16(stream, blas_ws, &d_attn, &layer.wo, &d_proj, n_patches as u32, d as u32, d as u32)
                .map_err(|e| e.to_string())?;
            stream
                .launch(
                    &k.add_bf16,
                    LaunchConfig::one_dimensional((n_elems_d as u32).div_ceil(256), 256),
                    &[d_x.as_arg(), d_proj.as_arg(), d_x.as_arg(), KernelArg::from(n_elems_d)],
                )
                .map_err(|e| e.to_string())?;

            // SwiGLU FFN
            stream
                .launch(
                    &k.rmsnorm_bf16,
                    LaunchConfig::new([n_patches as u32, 1, 1], [256, 1, 1], 0),
                    &[
                        d_x.as_arg(),
                        layer.ffn_norm.as_arg(),
                        d_norm.as_arg(),
                        KernelArg::from(n_patches as i32),
                        KernelArg::from(d as i32),
                        KernelArg::from(self.norm_eps),
                    ],
                )
                .map_err(|e| e.to_string())?;
            blas.gemm_bf16(stream, blas_ws, &d_norm, &layer.w1, &d_g1, n_patches as u32, inter as u32, d as u32)
                .map_err(|e| e.to_string())?;
            blas.gemm_bf16(stream, blas_ws, &d_norm, &layer.w3, &d_g3, n_patches as u32, inter as u32, d as u32)
                .map_err(|e| e.to_string())?;
            stream
                .launch(
                    &k.vit_swiglu_bf16,
                    LaunchConfig::one_dimensional((n_elems_ff as u32).div_ceil(256), 256),
                    &[d_g1.as_arg(), d_g3.as_arg(), d_g1.as_arg(), KernelArg::from(n_elems_ff)],
                )
                .map_err(|e| e.to_string())?;
            blas.gemm_bf16(stream, blas_ws, &d_g1, &layer.w2, &d_proj, n_patches as u32, d as u32, inter as u32)
                .map_err(|e| e.to_string())?;
            stream
                .launch(
                    &k.add_bf16,
                    LaunchConfig::one_dimensional((n_elems_d as u32).div_ceil(256), 256),
                    &[d_x.as_arg(), d_proj.as_arg(), d_x.as_arg(), KernelArg::from(n_elems_d)],
                )
                .map_err(|e| e.to_string())?;
        }

        // 3. pre_mm_projector_norm -> channel-major 2x2 patch_merger -> vision_language_adapter (GELU tanh)
        stream
            .launch(
                &k.rmsnorm_bf16,
                LaunchConfig::new([n_patches as u32, 1, 1], [256, 1, 1], 0),
                &[
                    d_x.as_arg(),
                    self.pre_mm_norm.as_arg(),
                    d_norm.as_arg(),
                    KernelArg::from(n_patches as i32),
                    KernelArg::from(d as i32),
                    KernelArg::from(self.norm_eps),
                ],
            )
            .map_err(|e| e.to_string())?;

        let d_unfold = ctx
            .allocate::<u16>(n_merged * d * 4)
            .map_err(|e| e.to_string())?;
        stream
            .launch(
                &k.vit_patch_merge_bf16,
                LaunchConfig::new([(d as u32).div_ceil(256), n_merged as u32, 1], [256, 1, 1], 0),
                &[
                    d_norm.as_arg(),
                    d_unfold.as_arg(),
                    KernelArg::from(img.h_p as i32),
                    KernelArg::from(img.w_p as i32),
                    KernelArg::from(d as i32),
                ],
            )
            .map_err(|e| e.to_string())?;

        let d_merged = ctx.allocate::<u16>(n_merged * d).map_err(|e| e.to_string())?;
        blas.gemm_bf16(
            stream,
            blas_ws,
            &d_unfold,
            &self.patch_merger,
            &d_merged,
            n_merged as u32,
            d as u32,
            (d * 4) as u32,
        )
        .map_err(|e| e.to_string())?;

        let d_adapt = ctx
            .allocate::<u16>(n_merged * self.lm_dim)
            .map_err(|e| e.to_string())?;
        blas.gemm_bf16(
            stream,
            blas_ws,
            &d_merged,
            &self.adapter_w_in,
            &d_adapt,
            n_merged as u32,
            self.lm_dim as u32,
            d as u32,
        )
        .map_err(|e| e.to_string())?;

        let adapt_elems = (n_merged * self.lm_dim) as i64;
        stream
            .launch(
                &k.vit_gelu_tanh_bf16,
                LaunchConfig::one_dimensional((adapt_elems as u32).div_ceil(256), 256),
                &[d_adapt.as_arg(), KernelArg::from(adapt_elems)],
            )
            .map_err(|e| e.to_string())?;

        let d_out = ctx
            .allocate::<u16>(n_merged * self.lm_dim)
            .map_err(|e| e.to_string())?;
        blas.gemm_bf16(
            stream,
            blas_ws,
            &d_adapt,
            &self.adapter_w_out,
            &d_out,
            n_merged as u32,
            self.lm_dim as u32,
            self.lm_dim as u32,
        )
        .map_err(|e| e.to_string())?;
        Ok(d_out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pixtral_resize_dims_are_multiples_of_28_and_bounded() {
        assert_eq!(pixtral_target_dims(512, 512, 14, 2, 1540), (532, 532, 19, 19));
        assert_eq!(pixtral_target_dims(3080, 1540, 14, 2, 1540), (1540, 784, 55, 28));
        assert_eq!(pixtral_target_dims(28, 56, 14, 2, 1540), (28, 56, 1, 2));
    }
}
