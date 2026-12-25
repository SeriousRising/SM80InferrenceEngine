//! Native SM80 50-layer ViT-G/14 Perception Encoder + `vision_adapter` + `vision_projection`
//! + weightless `perception_emb_norm` for `meta-models/Muse-Glimmer-1.5-30B-NVFP4`.
//!
//! Supports PNG, JPEG, WebP, and PPM image inputs via `image` crate, exact
//! `MuseGlimmerImageProcessor` LANCZOS resizing & `temporal_patch_size=2` patchification,
//! `use_ij_pos_encoding=true` zero-padded bilinear position embeddings, `32×32` patch window
//! attention + full attention (`vision_config.layer_types`), 1-indexed `(w, h)` NEOX 2D RoPE,
//! OCP MXFP8 + NVFP4 on-the-fly dequant + `cuBLASLt` BF16 GEMMs, channel-major 2×2 pixel shuffle,
//! and double exact-GELU `vision_adapter`.

use std::cell::RefCell;
use std::sync::Arc;

use image::imageops::FilterType;
use sha2::{Digest, Sha256};

use crate::cuda::{Blas, Context, DeviceBuffer, KernelArg, LaunchConfig, Stream};

use super::config::{
    MuseVisionConfig, MuseVisionLayerKind, ShardedSafetensors,
};
use super::kernels::MuseKernels;

#[inline]
pub fn f32_to_bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7fffu32 + lsb;
    ((bits.wrapping_add(rounding_bias)) >> 16) as u16
}

#[derive(Clone, Debug)]
pub struct PreprocessedMuseImage {
    /// Flattened BF16 patch vectors `[grid_h * grid_w, 1176]` in `(t=2, c=3, py=14, px=14)` order.
    pub patches_bf16: Arc<Vec<u16>>,
    pub grid_h: usize,
    pub grid_w: usize,
    /// Number of merged visual tokens `(grid_h / 2) * (grid_w / 2)`.
    pub num_tokens: usize,
    /// 256-bit content digest used for instant ViT embedding & multimodal prefix cache hits.
    pub content_hash: [u8; 32],
}

/// Decodes raw PNG, JPEG, WebP, or PPM bytes into packed RGB8 `(rgb, height, width)`.
pub fn decode_image_bytes(bytes: &[u8]) -> Result<(Vec<u8>, usize, usize), String> {
    let img = image::load_from_memory(bytes)
        .map_err(|e| format!("failed to decode image bytes: {e}"))?;
    let rgb = img.to_rgb8();
    let (w, h) = rgb.dimensions();
    if w == 0 || h == 0 {
        return Err("decoded image has zero dimension".to_owned());
    }
    Ok((rgb.into_raw(), h as usize, w as usize))
}

/// Exact `MuseGlimmerImageProcessor` aspect-ratio-preserving target grid size.
/// Returns `(resized_h, resized_w, grid_h, grid_w, num_tokens)`.
pub fn muse_target_size(
    height: usize,
    width: usize,
    patch_size: usize,
    merge_size: usize,
    max_image_tokens: usize,
) -> (usize, usize, usize, usize, usize) {
    let p = (patch_size * merge_size).max(1) as f64;
    let m = max_image_tokens.max(1) as f64;
    let h_f = height.max(1) as f64;
    let w_f = width.max(1) as f64;
    let mut ideal_h = h_f / p;
    let mut ideal_w = w_f / p;
    let ratio = if ideal_h > 0.0 {
        ideal_w / ideal_h
    } else {
        1.0
    };
    if ideal_h * ideal_w > m {
        ideal_h = (m / ratio).sqrt();
        ideal_w = ideal_h * ratio;
    }

    let hs = [ideal_h.floor() as usize, ideal_h.ceil() as usize];
    let ws = [ideal_w.floor() as usize, ideal_w.ceil() as usize];
    let mut candidates: Vec<(usize, usize)> = Vec::new();
    for &ph in &hs {
        for &pw in &ws {
            if ph >= 1
                && pw >= 1
                && ph * pw <= max_image_tokens
                && !candidates.contains(&(ph, pw))
            {
                candidates.push((ph, pw));
            }
        }
    }
    if candidates.is_empty() {
        let mut ph = (ideal_h.round().max(1.0) as usize).min(max_image_tokens);
        let mut pw = (ideal_w.round().max(1.0) as usize).min(max_image_tokens);
        if ph.saturating_mul(pw) > max_image_tokens {
            if ph >= pw {
                ph = (max_image_tokens / pw.max(1)).max(1);
            } else {
                pw = (max_image_tokens / ph.max(1)).max(1);
            }
        }
        candidates.push((ph, pw));
    }

    let target_ar = h_f / w_f;
    let mut best = candidates[0];
    let mut best_err = ((best.0 as f64 / best.1 as f64) - target_ar).abs();
    for &(ph, pw) in &candidates[1..] {
        let err = ((ph as f64 / pw as f64) - target_ar).abs();
        if err < best_err {
            best = (ph, pw);
            best_err = err;
        }
    }
    let resized_h = best.0 * patch_size * merge_size;
    let resized_w = best.1 * patch_size * merge_size;
    let grid_h = best.0 * merge_size;
    let grid_w = best.1 * merge_size;
    let num_tokens = best.0 * best.1;
    (resized_h, resized_w, grid_h, grid_w, num_tokens)
}

/// Preprocesses packed RGB8 image `[H * W * 3]` into Muse Glimmer 1.5 BF16 patches
/// `[grid_h * grid_w, patch_temporal * 3 * patch_size * patch_size]`.
pub fn preprocess_muse_rgb(
    rgb: &[u8],
    src_h: usize,
    src_w: usize,
    cfg: &MuseVisionConfig,
) -> Result<PreprocessedMuseImage, String> {
    preprocess_muse_rgb_with_hash(rgb, src_h, src_w, cfg, None)
}

/// Same as `preprocess_muse_rgb`, but accepts an optional precomputed 256-bit content hash
/// (e.g. SHA-256 of the raw compressed PNG/JPEG bytes) to avoid hashing the expanded BF16 patches.
pub fn preprocess_muse_rgb_with_hash(
    rgb: &[u8],
    src_h: usize,
    src_w: usize,
    cfg: &MuseVisionConfig,
    precomputed_hash: Option<[u8; 32]>,
) -> Result<PreprocessedMuseImage, String> {
    if rgb.len() != src_h * src_w * 3 {
        return Err(format!(
            "RGB buffer len {} != {}x{}x3",
            rgb.len(),
            src_h,
            src_w
        ));
    }
    let (res_h, res_w, grid_h, grid_w, num_tokens) = muse_target_size(
        src_h,
        src_w,
        cfg.patch_size,
        cfg.merge_size,
        cfg.max_image_tokens,
    );

    let resized_rgb: Vec<u8> = if res_h == src_h && res_w == src_w {
        rgb.to_vec()
    } else {
        let src_img = image::RgbImage::from_raw(src_w as u32, src_h as u32, rgb.to_vec())
            .ok_or_else(|| "failed to construct RgbImage".to_owned())?;
        image::imageops::resize(&src_img, res_w as u32, res_h as u32, FilterType::Lanczos3)
            .into_raw()
    };

    let ps = cfg.patch_size;
    let pt = cfg.patch_temporal; // 2
    let patch_dim = pt * 3 * ps * ps; // 1176
    let n_patches = grid_h * grid_w;
    let mut patches_bf16 = vec![0u16; n_patches * patch_dim];
    let scale = 2.0f32 / 255.0f32;

    for gh in 0..grid_h {
        for gw in 0..grid_w {
            let p_idx = gh * grid_w + gw;
            let dst = &mut patches_bf16[p_idx * patch_dim..(p_idx + 1) * patch_dim];
            // Fill t_local = 0: (c in 0..3, py in 0..ps, px in 0..ps)
            let frame_stride = 3 * ps * ps;
            for c in 0..3 {
                for py in 0..ps {
                    let y = gh * ps + py;
                    for px in 0..ps {
                        let x = gw * ps + px;
                        let v = resized_rgb[(y * res_w + x) * 3 + c] as f32 * scale - 1.0f32;
                        let bf = f32_to_bf16_bits(v);
                        let off = (c * ps + py) * ps + px;
                        dst[off] = bf;
                    }
                }
            }
            // Still image: duplicate t_local = 0 to t_local = 1..pt
            for t in 1..pt {
                dst.copy_within(0..frame_stride, t * frame_stride);
            }
        }
    }

    let content_hash = precomputed_hash
        .unwrap_or_else(|| fast_hash_patches(grid_h, grid_w, num_tokens, &patches_bf16));
    Ok(PreprocessedMuseImage {
        patches_bf16: Arc::new(patches_bf16),
        grid_h,
        grid_w,
        num_tokens,
        content_hash,
    })
}

/// Fast zero-allocation 256-bit digest over BF16 patches (~1 ms on 21 MB) when raw compressed
/// image bytes aren't hashed directly by the HTTP frontend.
pub fn fast_hash_patches(grid_h: usize, grid_w: usize, num_tokens: usize, patches: &[u16]) -> [u8; 32] {
    let mut s0: u64 = 0x9e37_79b9_7f4a_7c15 ^ (grid_h as u64);
    let mut s1: u64 = 0xbf58_476d_1ce4_e5b9 ^ (grid_w as u64);
    let mut s2: u64 = 0x94d0_49bb_1331_11eb ^ (num_tokens as u64);
    let mut s3: u64 = 0xd6e8_feb8_6659_fd93 ^ (patches.len() as u64);
    let mut chunks = patches.chunks_exact(16);
    for ch in &mut chunks {
        let w0 = (ch[0] as u64) | ((ch[1] as u64) << 16) | ((ch[2] as u64) << 32) | ((ch[3] as u64) << 48);
        let w1 = (ch[4] as u64) | ((ch[5] as u64) << 16) | ((ch[6] as u64) << 32) | ((ch[7] as u64) << 48);
        let w2 = (ch[8] as u64) | ((ch[9] as u64) << 16) | ((ch[10] as u64) << 32) | ((ch[11] as u64) << 48);
        let w3 = (ch[12] as u64) | ((ch[13] as u64) << 16) | ((ch[14] as u64) << 32) | ((ch[15] as u64) << 48);
        s0 = (s0 ^ w0).wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(27);
        s1 = (s1 ^ w1).wrapping_mul(0xbf58_476d_1ce4_e5b9).rotate_left(31);
        s2 = (s2 ^ w2).wrapping_mul(0x94d0_49bb_1331_11eb).rotate_left(29);
        s3 = (s3 ^ w3).wrapping_mul(0xd6e8_feb8_6659_fd93).rotate_left(33);
    }
    for &w in chunks.remainder() {
        s0 = (s0 ^ (w as u64)).wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(19);
    }
    let mut h = Sha256::new();
    h.update(s0.to_le_bytes());
    h.update(s1.to_le_bytes());
    h.update(s2.to_le_bytes());
    h.update(s3.to_le_bytes());
    let dig = h.finalize();
    let mut out = [0u8; 32];
    out.copy_from_slice(&dig);
    out
}

/// Builds `32×32` patch window permutation (`window_order`, `inverse_order`, `cu_window_seqlens`, `max_win_len`).
pub fn build_window_partition(
    grid_h: usize,
    grid_w: usize,
    win_h: usize,
    win_w: usize,
) -> (Vec<i32>, Vec<i32>, Vec<i32>, usize) {
    let n = grid_h * grid_w;
    let num_bh = grid_h.div_ceil(win_h);
    let num_bw = grid_w.div_ceil(win_w);
    let mut window_order = Vec::with_capacity(n);
    let mut cu_seqlens = Vec::with_capacity(num_bh * num_bw + 1);
    cu_seqlens.push(0i32);
    let mut max_len = 0usize;

    for bh in 0..num_bh {
        let r0 = bh * win_h;
        let r1 = (r0 + win_h).min(grid_h);
        for bw in 0..num_bw {
            let c0 = bw * win_w;
            let c1 = (c0 + win_w).min(grid_w);
            let mut cnt = 0usize;
            for r in r0..r1 {
                for c in c0..c1 {
                    window_order.push((r * grid_w + c) as i32);
                    cnt += 1;
                }
            }
            max_len = max_len.max(cnt);
            cu_seqlens.push(window_order.len() as i32);
        }
    }

    let mut inverse_order = vec![0i32; n];
    for (perm_idx, &orig_idx) in window_order.iter().enumerate() {
        inverse_order[orig_idx as usize] = perm_idx as i32;
    }
    (window_order, inverse_order, cu_seqlens, max_len)
}

/// Builds 1-indexed 2D RoPE `(cos, sin)` tables `[N, head_dim/2]` already ordered by `window_order`.
/// Exact Muse Glimmer 1.5 layout: width (`c+1`) in `0..head_dim/4`, height (`r+1`) in `head_dim/4..head_dim/2`.
pub fn build_vit_rope_2d(
    grid_h: usize,
    grid_w: usize,
    window_order: &[i32],
    head_dim: usize,
    rope_theta: f32,
) -> (Vec<f32>, Vec<f32>) {
    let half_d = head_dim / 2; // 48
    let quarter_d = half_d / 2; // 24
    let mut inv_freq = vec![0.0f32; quarter_d];
    for k in 0..quarter_d {
        inv_freq[k] = 1.0f32 / rope_theta.powf((2 * k) as f32 / half_d as f32);
    }
    let n = grid_h * grid_w;
    let mut cos_tbl = vec![0.0f32; n * half_d];
    let mut sin_tbl = vec![0.0f32; n * half_d];
    for (perm_idx, &orig_idx) in window_order.iter().enumerate() {
        let orig = orig_idx as usize;
        let r = orig / grid_w;
        let c = orig % grid_w;
        let h_coord = (r + 1) as f32;
        let w_coord = (c + 1) as f32;
        let base = perm_idx * half_d;
        for k in 0..quarter_d {
            let fw = w_coord * inv_freq[k];
            cos_tbl[base + k] = fw.cos();
            sin_tbl[base + k] = fw.sin();
            let fh = h_coord * inv_freq[k];
            cos_tbl[base + quarter_d + k] = fh.cos();
            sin_tbl[base + quarter_d + k] = fh.sin();
        }
    }
    (cos_tbl, sin_tbl)
}

struct Mxfp8Linear<'ctx> {
    weight: DeviceBuffer<'ctx, u8>,
    scale_inv: DeviceBuffer<'ctx, u8>,
    bias: DeviceBuffer<'ctx, u16>,
    out_dim: usize,
    in_dim: usize,
}

struct Nvfp4BiasedLinear<'ctx> {
    weight: DeviceBuffer<'ctx, u8>,
    scale: DeviceBuffer<'ctx, u8>,
    global_scale: f32,
    bias: DeviceBuffer<'ctx, u16>,
    out_dim: usize,
    in_dim: usize,
}

enum VitLinear<'ctx> {
    CachedBf16 {
        weight: DeviceBuffer<'ctx, u16>,
        bias: DeviceBuffer<'ctx, u16>,
        out_dim: usize,
        in_dim: usize,
    },
    Mxfp8(Mxfp8Linear<'ctx>),
    Nvfp4(Nvfp4BiasedLinear<'ctx>),
}

impl<'ctx> VitLinear<'ctx> {
    fn bias(&self) -> &DeviceBuffer<'ctx, u16> {
        match self {
            Self::CachedBf16 { bias, .. } => bias,
            Self::Mxfp8(m) => &m.bias,
            Self::Nvfp4(n) => &n.bias,
        }
    }
}

struct VitLayer<'ctx> {
    kind: MuseVisionLayerKind,
    norm1_w: DeviceBuffer<'ctx, u16>,
    norm1_b: DeviceBuffer<'ctx, u16>,
    qkv_proj: VitLinear<'ctx>, // fused [q, k, v] [3*D, D]
    proj: VitLinear<'ctx>,
    norm2_w: DeviceBuffer<'ctx, u16>,
    norm2_b: DeviceBuffer<'ctx, u16>,
    mlp_fc1: VitLinear<'ctx>,
    mlp_fc2: VitLinear<'ctx>,
}

struct VitScratch<'ctx> {
    cap_patches: usize,
    cap_merged: usize,
    cap_cu_win: usize,
    d_patches: DeviceBuffer<'ctx, u16>,
    d_h0: DeviceBuffer<'ctx, u16>,
    d_h: DeviceBuffer<'ctx, u16>,
    d_norm: DeviceBuffer<'ctx, u16>,
    d_qkv: DeviceBuffer<'ctx, u16>,
    d_q: DeviceBuffer<'ctx, u16>,
    d_k: DeviceBuffer<'ctx, u16>,
    d_v: DeviceBuffer<'ctx, u16>,
    d_attn: DeviceBuffer<'ctx, u16>,
    d_mlp: DeviceBuffer<'ctx, u16>,
    d_win_order: DeviceBuffer<'ctx, i32>,
    d_inv_order: DeviceBuffer<'ctx, i32>,
    d_cu_win: DeviceBuffer<'ctx, i32>,
    d_cu_full: DeviceBuffer<'ctx, i32>,
    d_cos: DeviceBuffer<'ctx, f32>,
    d_sin: DeviceBuffer<'ctx, f32>,
    d_merged: DeviceBuffer<'ctx, u16>,
    d_ad1: DeviceBuffer<'ctx, u16>,
    d_ad2: DeviceBuffer<'ctx, u16>,
    d_proj_raw: DeviceBuffer<'ctx, u16>,
}

const VIT_EMBED_CACHE_MAX: usize = 8;

pub struct MuseVisionEncoder<'ctx> {
    pub cfg: MuseVisionConfig,
    pub text_hidden_size: usize,
    pub text_rms_norm_eps: f32,
    sm_count: u32,
    pub bf16_cached: bool,
    patch_embedding: DeviceBuffer<'ctx, u16>,
    pos_emb_table: DeviceBuffer<'ctx, u16>,
    ln_pre_w: DeviceBuffer<'ctx, u16>,
    ln_pre_b: DeviceBuffer<'ctx, u16>,
    layers: Vec<VitLayer<'ctx>>,
    ln_post_w: DeviceBuffer<'ctx, u16>,
    ln_post_b: DeviceBuffer<'ctx, u16>,
    adapter_fc1: DeviceBuffer<'ctx, u16>,
    adapter_fc2: DeviceBuffer<'ctx, u16>,
    vision_proj: DeviceBuffer<'ctx, u16>,
    /// Reusable BF16 dequant scratch `[8960 * 1536]` (`26.25 MiB`) when not BF16-cached.
    dequant_buf: Option<DeviceBuffer<'ctx, u16>>,
    scratch: RefCell<Option<VitScratch<'ctx>>>,
    embed_cache: RefCell<Vec<([u8; 32], usize, DeviceBuffer<'ctx, u16>)>>,
}

fn load_bf16<'ctx>(
    ctx: &'ctx Context,
    stream: &Stream<'ctx>,
    reader: &ShardedSafetensors,
    name: &str,
) -> Result<DeviceBuffer<'ctx, u16>, String> {
    let (_, words) = reader.read_bf16_u16(name)?;
    let buf = ctx
        .allocate::<u16>(words.len())
        .map_err(|e| format!("alloc {name}: {e}"))?;
    stream
        .copy_from_host_slice_at_async(&words, &buf, 0)
        .map_err(|e| format!("upload {name}: {e}"))?;
    Ok(buf)
}

fn load_u8<'ctx>(
    ctx: &'ctx Context,
    stream: &Stream<'ctx>,
    reader: &ShardedSafetensors,
    name: &str,
) -> Result<DeviceBuffer<'ctx, u8>, String> {
    let (_, raw) = reader.read_u8_or_fp8(name)?;
    let buf = ctx
        .allocate::<u8>(raw.len())
        .map_err(|e| format!("alloc {name}: {e}"))?;
    stream
        .copy_from_host_slice_at_async(&raw, &buf, 0)
        .map_err(|e| format!("upload {name}: {e}"))?;
    Ok(buf)
}

fn load_f32_scalar(reader: &ShardedSafetensors, name: &str) -> Result<f32, String> {
    reader.read_f32_scalar(name)
}

fn load_concat_mxfp8<'ctx>(
    ctx: &'ctx Context,
    stream: &Stream<'ctx>,
    reader: &ShardedSafetensors,
    bases: &[String],
    out_dim_each: usize,
    in_dim: usize,
) -> Result<Mxfp8Linear<'ctx>, String> {
    let total_out = out_dim_each * bases.len();
    let mut w_all = Vec::with_capacity(total_out * in_dim);
    let mut s_all = Vec::with_capacity(total_out * (in_dim / 32));
    let mut b_all = Vec::with_capacity(total_out);
    for base in bases {
        let (_, w) = reader.read_u8_or_fp8(&format!("{base}.weight"))?;
        let (_, s) = reader.read_u8_or_fp8(&format!("{base}.weight_scale_inv"))?;
        let (_, b) = reader.read_bf16_u16(&format!("{base}.bias"))?;
        w_all.extend_from_slice(&w);
        s_all.extend_from_slice(&s);
        b_all.extend_from_slice(&b);
    }
    let weight = ctx.allocate::<u8>(w_all.len()).map_err(|e| e.to_string())?;
    let scale_inv = ctx.allocate::<u8>(s_all.len()).map_err(|e| e.to_string())?;
    let bias = ctx.allocate::<u16>(b_all.len()).map_err(|e| e.to_string())?;
    stream.copy_from_host_slice_at_async(&w_all, &weight, 0).map_err(|e| e.to_string())?;
    stream.copy_from_host_slice_at_async(&s_all, &scale_inv, 0).map_err(|e| e.to_string())?;
    stream.copy_from_host_slice_at_async(&b_all, &bias, 0).map_err(|e| e.to_string())?;
    Ok(Mxfp8Linear {
        weight,
        scale_inv,
        bias,
        out_dim: total_out,
        in_dim,
    })
}

fn hash_preprocessed_image(img: &PreprocessedMuseImage) -> [u8; 32] {
    img.content_hash
}

impl<'ctx> MuseVisionEncoder<'ctx> {
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        ctx: &'ctx Context,
        stream: &Stream<'ctx>,
        k: &MuseKernels<'ctx>,
        reader: &ShardedSafetensors,
        cfg: MuseVisionConfig,
        text_hidden_size: usize,
        text_rms_norm_eps: f32,
    ) -> Result<Self, String> {
        let d = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let sm_count = ctx.sm_count();
        let (free_b, total_b) = ctx.memory_info().map_err(|e| e.to_string())?;
        let bf16_cached = match std::env::var("MUSE_VIT_BF16_CACHE").ok().as_deref() {
            Some("0") | Some("false") => false,
            Some("1") | Some("true") => true,
            _ => total_b >= 60usize * 1024 * 1024 * 1024 && free_b >= 12usize * 1024 * 1024 * 1024,
        };

        let patch_embedding = load_bf16(
            ctx,
            stream,
            reader,
            "model.vision_tower.patch_embedder.patch_embedding.weight",
        )?;
        let pos_emb_table = load_bf16(
            ctx,
            stream,
            reader,
            "model.vision_tower.patch_embedder.position_embedding_table.weight",
        )?;
        let ln_pre_w = load_bf16(ctx, stream, reader, "model.vision_tower.ln_pre.weight")?;
        let ln_pre_b = load_bf16(ctx, stream, reader, "model.vision_tower.ln_pre.bias")?;
        let ln_post_w = load_bf16(ctx, stream, reader, "model.vision_tower.ln_post.weight")?;
        let ln_post_b = load_bf16(ctx, stream, reader, "model.vision_tower.ln_post.bias")?;
        let adapter_fc1 = load_bf16(ctx, stream, reader, "model.vision_adapter.fc1.weight")?;
        let adapter_fc2 = load_bf16(ctx, stream, reader, "model.vision_adapter.fc2.weight")?;
        let vision_proj = load_bf16(ctx, stream, reader, "model.vision_projection.weight")?;

        let max_grid16 = sm_count.saturating_mul(16).max(1);
        // Keep temporary quantized buffers alive across asynchronous dequant launches and sync in
        // batches of 8 layers instead of syncing after every single matrix (~190 fewer sync stalls).
        let mut pending_mxfp8: Vec<Mxfp8Linear<'ctx>> = Vec::new();
        let mut pending_nvfp4: Vec<Nvfp4BiasedLinear<'ctx>> = Vec::new();

        let finalize_mxfp8 =
            |lin: Mxfp8Linear<'ctx>,
             pending: &mut Vec<Mxfp8Linear<'ctx>>|
             -> Result<VitLinear<'ctx>, String> {
                if !bf16_cached {
                    return Ok(VitLinear::Mxfp8(lin));
                }
                let out_w = ctx
                    .allocate::<u16>(lin.out_dim * lin.in_dim)
                    .map_err(|e| {
                        format!(
                            "alloc vit bf16 cache [{}, {}]: {e}",
                            lin.out_dim, lin.in_dim
                        )
                    })?;
                let g8 = (lin.out_dim * lin.in_dim) / 8;
                let grid = (g8.div_ceil(256) as u32).min(max_grid16).max(1);
                stream
                    .launch(
                        &k.mxfp8_dequant_bf16_2d,
                        LaunchConfig::one_dimensional(grid, 256),
                        &[
                            lin.weight.as_arg(),
                            lin.scale_inv.as_arg(),
                            out_w.as_arg(),
                            KernelArg::from(lin.out_dim as i32),
                            KernelArg::from(lin.in_dim as i32),
                        ],
                    )
                    .map_err(|e| e.to_string())?;
                let bias = lin.bias;
                let out_dim = lin.out_dim;
                let in_dim = lin.in_dim;
                let dummy_bias = ctx.allocate::<u16>(1).map_err(|e| e.to_string())?;
                pending.push(Mxfp8Linear {
                    weight: lin.weight,
                    scale_inv: lin.scale_inv,
                    bias: dummy_bias,
                    out_dim,
                    in_dim,
                });
                Ok(VitLinear::CachedBf16 {
                    weight: out_w,
                    bias,
                    out_dim,
                    in_dim,
                })
            };

        let finalize_nvfp4 =
            |lin: Nvfp4BiasedLinear<'ctx>,
             pending: &mut Vec<Nvfp4BiasedLinear<'ctx>>|
             -> Result<VitLinear<'ctx>, String> {
                if !bf16_cached {
                    return Ok(VitLinear::Nvfp4(lin));
                }
                let out_w = ctx
                    .allocate::<u16>(lin.out_dim * lin.in_dim)
                    .map_err(|e| {
                        format!(
                            "alloc vit bf16 cache [{}, {}]: {e}",
                            lin.out_dim, lin.in_dim
                        )
                    })?;
                let g8 = (lin.out_dim * lin.in_dim) / 8;
                let grid = (g8.div_ceil(256) as u32).min(max_grid16).max(1);
                stream
                    .launch(
                        &k.nvfp4_dequant_bf16_2d,
                        LaunchConfig::one_dimensional(grid, 256),
                        &[
                            lin.weight.as_arg(),
                            lin.scale.as_arg(),
                            KernelArg::from(lin.global_scale),
                            out_w.as_arg(),
                            KernelArg::from(lin.out_dim as i32),
                            KernelArg::from(lin.in_dim as i32),
                        ],
                    )
                    .map_err(|e| e.to_string())?;
                let bias = lin.bias;
                let out_dim = lin.out_dim;
                let in_dim = lin.in_dim;
                let dummy_bias = ctx.allocate::<u16>(1).map_err(|e| e.to_string())?;
                pending.push(Nvfp4BiasedLinear {
                    weight: lin.weight,
                    scale: lin.scale,
                    global_scale: lin.global_scale,
                    bias: dummy_bias,
                    out_dim,
                    in_dim,
                });
                Ok(VitLinear::CachedBf16 {
                    weight: out_w,
                    bias,
                    out_dim,
                    in_dim,
                })
            };

        let load_mxfp8 = |base: &str,
                          out_dim: usize,
                          in_dim: usize,
                          pending: &mut Vec<Mxfp8Linear<'ctx>>|
         -> Result<VitLinear<'ctx>, String> {
            let lin = Mxfp8Linear {
                weight: load_u8(ctx, stream, reader, &format!("{base}.weight"))?,
                scale_inv: load_u8(ctx, stream, reader, &format!("{base}.weight_scale_inv"))?,
                bias: load_bf16(ctx, stream, reader, &format!("{base}.bias"))?,
                out_dim,
                in_dim,
            };
            finalize_mxfp8(lin, pending)
        };

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let p = format!("model.vision_tower.layers.{i}");
            let kind = cfg
                .layer_types
                .get(i)
                .copied()
                .unwrap_or(MuseVisionLayerKind::WindowAttention);
            let qkv_raw = load_concat_mxfp8(
                ctx,
                stream,
                reader,
                &[
                    format!("{p}.attn.q_proj"),
                    format!("{p}.attn.k_proj"),
                    format!("{p}.attn.v_proj"),
                ],
                d,
                d,
            )?;
            let qkv_proj = finalize_mxfp8(qkv_raw, &mut pending_mxfp8)?;
            let fc1_raw = Nvfp4BiasedLinear {
                weight: load_u8(ctx, stream, reader, &format!("{p}.mlp.fc1.weight"))?,
                scale: load_u8(ctx, stream, reader, &format!("{p}.mlp.fc1.weight_scale"))?,
                global_scale: load_f32_scalar(reader, &format!("{p}.mlp.fc1.weight_scale_2"))?,
                bias: load_bf16(ctx, stream, reader, &format!("{p}.mlp.fc1.bias"))?,
                out_dim: inter,
                in_dim: d,
            };
            let proj = load_mxfp8(&format!("{p}.attn.proj"), d, d, &mut pending_mxfp8)?;
            let mlp_fc1 = finalize_nvfp4(fc1_raw, &mut pending_nvfp4)?;
            let mlp_fc2 = load_mxfp8(&format!("{p}.mlp.fc2"), d, inter, &mut pending_mxfp8)?;
            layers.push(VitLayer {
                kind,
                norm1_w: load_bf16(ctx, stream, reader, &format!("{p}.norm1.weight"))?,
                norm1_b: load_bf16(ctx, stream, reader, &format!("{p}.norm1.bias"))?,
                qkv_proj,
                proj,
                norm2_w: load_bf16(ctx, stream, reader, &format!("{p}.norm2.weight"))?,
                norm2_b: load_bf16(ctx, stream, reader, &format!("{p}.norm2.bias"))?,
                mlp_fc1,
                mlp_fc2,
            });
            if bf16_cached && (i + 1) % 8 == 0 {
                stream.synchronize().map_err(|e| e.to_string())?;
                pending_mxfp8.clear();
                pending_nvfp4.clear();
            }
        }
        if !pending_mxfp8.is_empty() || !pending_nvfp4.is_empty() {
            stream.synchronize().map_err(|e| e.to_string())?;
            pending_mxfp8.clear();
            pending_nvfp4.clear();
        }

        let dequant_buf = if bf16_cached {
            None
        } else {
            Some(
                ctx.allocate::<u16>(inter * d)
                    .map_err(|e| format!("alloc vit dequant scratch: {e}"))?,
            )
        };
        stream.synchronize().map_err(|e| e.to_string())?;

        Ok(Self {
            cfg,
            text_hidden_size,
            text_rms_norm_eps,
            sm_count,
            bf16_cached,
            patch_embedding,
            pos_emb_table,
            ln_pre_w,
            ln_pre_b,
            layers,
            ln_post_w,
            ln_post_b,
            adapter_fc1,
            adapter_fc2,
            vision_proj,
            dequant_buf,
            scratch: RefCell::new(None),
            embed_cache: RefCell::new(Vec::with_capacity(VIT_EMBED_CACHE_MAX)),
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn run_linear(
        &self,
        stream: &Stream<'ctx>,
        k: &MuseKernels<'ctx>,
        blas: &Blas<'ctx>,
        blas_ws: &DeviceBuffer<'ctx, u8>,
        x: &DeviceBuffer<'ctx, u16>,
        lin: &VitLinear<'ctx>,
        y: &DeviceBuffer<'ctx, u16>,
        n_tokens: usize,
    ) -> Result<(), String> {
        let max_grid16 = self.sm_count.saturating_mul(16).max(1);
        match lin {
            VitLinear::CachedBf16 {
                weight,
                out_dim,
                in_dim,
                ..
            } => blas
                .gemm_bf16(
                    stream,
                    blas_ws,
                    x,
                    weight,
                    y,
                    n_tokens as u32,
                    *out_dim as u32,
                    *in_dim as u32,
                )
                .map_err(|e| e.to_string()),
            VitLinear::Mxfp8(m) => {
                let dq = self
                    .dequant_buf
                    .as_ref()
                    .ok_or_else(|| "missing vit dequant_buf".to_owned())?;
                let g8 = (m.out_dim * m.in_dim) / 8;
                let grid = (g8.div_ceil(256) as u32).min(max_grid16).max(1);
                stream
                    .launch(
                        &k.mxfp8_dequant_bf16_2d,
                        LaunchConfig::one_dimensional(grid, 256),
                        &[
                            m.weight.as_arg(),
                            m.scale_inv.as_arg(),
                            dq.as_arg(),
                            KernelArg::from(m.out_dim as i32),
                            KernelArg::from(m.in_dim as i32),
                        ],
                    )
                    .map_err(|e| e.to_string())?;
                blas.gemm_bf16(
                    stream,
                    blas_ws,
                    x,
                    dq,
                    y,
                    n_tokens as u32,
                    m.out_dim as u32,
                    m.in_dim as u32,
                )
                .map_err(|e| e.to_string())
            }
            VitLinear::Nvfp4(n) => {
                let dq = self
                    .dequant_buf
                    .as_ref()
                    .ok_or_else(|| "missing vit dequant_buf".to_owned())?;
                let g8 = (n.out_dim * n.in_dim) / 8;
                let grid = (g8.div_ceil(256) as u32).min(max_grid16).max(1);
                stream
                    .launch(
                        &k.nvfp4_dequant_bf16_2d,
                        LaunchConfig::one_dimensional(grid, 256),
                        &[
                            n.weight.as_arg(),
                            n.scale.as_arg(),
                            KernelArg::from(n.global_scale),
                            dq.as_arg(),
                            KernelArg::from(n.out_dim as i32),
                            KernelArg::from(n.in_dim as i32),
                        ],
                    )
                    .map_err(|e| e.to_string())?;
                blas.gemm_bf16(
                    stream,
                    blas_ws,
                    x,
                    dq,
                    y,
                    n_tokens as u32,
                    n.out_dim as u32,
                    n.in_dim as u32,
                )
                .map_err(|e| e.to_string())
            }
        }
    }

    fn ensure_scratch(
        &self,
        ctx: &'ctx Context,
        n_patches: usize,
        n_merged: usize,
        cu_win_len: usize,
    ) -> Result<(), String> {
        let mut guard = self.scratch.borrow_mut();
        let need_alloc = match guard.as_ref() {
            Some(s) => {
                s.cap_patches < n_patches || s.cap_merged < n_merged || s.cap_cu_win < cu_win_len
            }
            None => true,
        };
        if !need_alloc {
            return Ok(());
        }
        let prev_p = guard.as_ref().map_or(0, |s| s.cap_patches);
        let prev_m = guard.as_ref().map_or(0, |s| s.cap_merged);
        let prev_c = guard.as_ref().map_or(0, |s| s.cap_cu_win);
        let cap_patches = n_patches.max(prev_p).max(256);
        let cap_merged = n_merged.max(prev_m).max(64);
        let cap_cu_win = cu_win_len.max(prev_c).max(32);

        let d = self.cfg.hidden_size;
        let inter = self.cfg.intermediate_size;
        let patch_dim = self.cfg.patch_temporal * 3 * self.cfg.patch_size * self.cfg.patch_size;
        let half_d = self.cfg.head_dim / 2;
        let out_h = self.cfg.out_hidden_size;
        let proj_h = self.cfg.projector_hidden_size;

        *guard = Some(VitScratch {
            cap_patches,
            cap_merged,
            cap_cu_win,
            d_patches: ctx.allocate::<u16>(cap_patches * patch_dim).map_err(|e| e.to_string())?,
            d_h0: ctx.allocate::<u16>(cap_patches * d).map_err(|e| e.to_string())?,
            d_h: ctx.allocate::<u16>(cap_patches * d).map_err(|e| e.to_string())?,
            d_norm: ctx.allocate::<u16>(cap_patches * d).map_err(|e| e.to_string())?,
            d_qkv: ctx.allocate::<u16>(cap_patches * 3 * d).map_err(|e| e.to_string())?,
            d_q: ctx.allocate::<u16>(cap_patches * d).map_err(|e| e.to_string())?,
            d_k: ctx.allocate::<u16>(cap_patches * d).map_err(|e| e.to_string())?,
            d_v: ctx.allocate::<u16>(cap_patches * d).map_err(|e| e.to_string())?,
            d_attn: ctx.allocate::<u16>(cap_patches * d).map_err(|e| e.to_string())?,
            d_mlp: ctx.allocate::<u16>(cap_patches * inter).map_err(|e| e.to_string())?,
            d_win_order: ctx.allocate::<i32>(cap_patches).map_err(|e| e.to_string())?,
            d_inv_order: ctx.allocate::<i32>(cap_patches).map_err(|e| e.to_string())?,
            d_cu_win: ctx.allocate::<i32>(cap_cu_win).map_err(|e| e.to_string())?,
            d_cu_full: ctx.allocate::<i32>(2).map_err(|e| e.to_string())?,
            d_cos: ctx.allocate::<f32>(cap_patches * half_d).map_err(|e| e.to_string())?,
            d_sin: ctx.allocate::<f32>(cap_patches * half_d).map_err(|e| e.to_string())?,
            d_merged: ctx.allocate::<u16>(cap_merged * out_h).map_err(|e| e.to_string())?,
            d_ad1: ctx.allocate::<u16>(cap_merged * proj_h).map_err(|e| e.to_string())?,
            d_ad2: ctx.allocate::<u16>(cap_merged * proj_h).map_err(|e| e.to_string())?,
            d_proj_raw: ctx
                .allocate::<u16>(cap_merged * self.text_hidden_size)
                .map_err(|e| e.to_string())?,
        });
        Ok(())
    }

    /// Encodes one preprocessed image into `[num_tokens, text_hidden_size]` BF16 visual embeddings
    /// (already passed through `vision_adapter`, `vision_projection`, and weightless `perception_emb_norm`).
    /// Uses SHA-256 LRU cache (`< 0.1 ms` hit), fused QKV+RoPE, `64x64` TC FlashAttention,
    /// persistent scratch buffers, and auto BF16 weight caching on >= 60 GiB GPUs.
    pub fn encode_image(
        &self,
        ctx: &'ctx Context,
        stream: &Stream<'ctx>,
        k: &MuseKernels<'ctx>,
        blas: &Blas<'ctx>,
        blas_ws: &DeviceBuffer<'ctx, u8>,
        img: &PreprocessedMuseImage,
    ) -> Result<DeviceBuffer<'ctx, u16>, String> {
        let key = hash_preprocessed_image(img);
        let elems = img.num_tokens * self.text_hidden_size;
        {
            let mut cache = self.embed_cache.borrow_mut();
            if let Some(pos) = cache.iter().position(|(h, n, _)| *h == key && *n == img.num_tokens) {
                let entry = cache.remove(pos);
                let out = ctx.allocate::<u16>(elems).map_err(|e| e.to_string())?;
                stream
                    .copy_device_range(&entry.2, 0, &out, 0, elems)
                    .map_err(|e| e.to_string())?;
                cache.push(entry);
                return Ok(out);
            }
        }

        let n_patches = img.grid_h * img.grid_w;
        let d = self.cfg.hidden_size; // 1536
        let inter = self.cfg.intermediate_size; // 8960
        let patch_dim = self.cfg.patch_temporal * 3 * self.cfg.patch_size * self.cfg.patch_size;
        let n_heads = self.cfg.num_attention_heads; // 16
        let head_dim = self.cfg.head_dim; // 96
        let n_merged = img.num_tokens;
        let out_h = self.cfg.out_hidden_size; // 6144
        let proj_h = self.cfg.projector_hidden_size; // 4096

        let (win_order, inv_order, cu_win, max_win_len) = build_window_partition(
            img.grid_h,
            img.grid_w,
            self.cfg.pos_emb_height,
            self.cfg.pos_emb_width,
        );
        let cu_full = [0i32, n_patches as i32];
        let (cos_tbl, sin_tbl) = build_vit_rope_2d(
            img.grid_h,
            img.grid_w,
            &win_order,
            head_dim,
            self.cfg.rope_theta,
        );

        self.ensure_scratch(ctx, n_patches, n_merged, cu_win.len())?;
        let s_guard = self.scratch.borrow();
        let sc = s_guard.as_ref().unwrap();

        stream.copy_from_host_slice_at_async(&img.patches_bf16[..], &sc.d_patches, 0).map_err(|e| e.to_string())?;
        stream.copy_from_host_slice_at_async(&win_order, &sc.d_win_order, 0).map_err(|e| e.to_string())?;
        stream.copy_from_host_slice_at_async(&inv_order, &sc.d_inv_order, 0).map_err(|e| e.to_string())?;
        stream.copy_from_host_slice_at_async(&cu_win, &sc.d_cu_win, 0).map_err(|e| e.to_string())?;
        stream.copy_from_host_slice_at_async(&cu_full, &sc.d_cu_full, 0).map_err(|e| e.to_string())?;
        stream.copy_from_host_slice_at_async(&cos_tbl, &sc.d_cos, 0).map_err(|e| e.to_string())?;
        stream.copy_from_host_slice_at_async(&sin_tbl, &sc.d_sin, 0).map_err(|e| e.to_string())?;

        // 1. Patch embedding linear `[N, 1176] @ [1536, 1176]^T -> [N, 1536]`
        blas.gemm_bf16(
            stream,
            blas_ws,
            &sc.d_patches,
            &self.patch_embedding,
            &sc.d_h0,
            n_patches as u32,
            d as u32,
            patch_dim as u32,
        )
        .map_err(|e| e.to_string())?;

        // 2. Add zero-padded bilinear position embedding (`use_ij_pos_encoding=true`)
        stream
            .launch(
                &k.vit_add_pos_emb_ij,
                LaunchConfig::one_dimensional(n_patches as u32, 256),
                &[
                    sc.d_h0.as_arg(),
                    self.pos_emb_table.as_arg(),
                    KernelArg::from(img.grid_h as i32),
                    KernelArg::from(img.grid_w as i32),
                    KernelArg::from(self.cfg.pos_emb_height as i32),
                    KernelArg::from(self.cfg.pos_emb_width as i32),
                    KernelArg::from(d as i32),
                ],
            )
            .map_err(|e| e.to_string())?;

        // 3. `ln_pre`
        stream
            .launch(
                &k.vit_layernorm_bf16,
                LaunchConfig::one_dimensional(n_patches as u32, 256),
                &[
                    sc.d_h0.as_arg(),
                    self.ln_pre_w.as_arg(),
                    self.ln_pre_b.as_arg(),
                    sc.d_norm.as_arg(),
                    KernelArg::from(n_patches as i32),
                    KernelArg::from(d as i32),
                    KernelArg::from(self.cfg.layer_norm_eps),
                ],
            )
            .map_err(|e| e.to_string())?;

        // 4. Permute once into 32x32 window order
        stream
            .launch(
                &k.vit_permute_gather,
                LaunchConfig::one_dimensional(n_patches as u32, 256),
                &[
                    sc.d_norm.as_arg(),
                    sc.d_win_order.as_arg(),
                    sc.d_h.as_arg(),
                    KernelArg::from(n_patches as i32),
                    KernelArg::from(d as i32),
                ],
            )
            .map_err(|e| e.to_string())?;

        let max_grid16 = self.sm_count.saturating_mul(16).max(1);
        let grid_nd = ((n_patches * d).div_ceil(256) as u32).min(max_grid16).max(1);
        let grid_ni = ((n_patches * inter).div_ceil(256) as u32).min(max_grid16).max(1);
        let attn_scale = 1.0f32 / (head_dim as f32).sqrt();
        let num_wins = (cu_win.len() - 1) as i32;

        // 5. 50 ViT-G/14 layers (Layer 0 norm1 runs once; subsequent norm2 & next-layer norm1 are fused!)
        stream
            .launch(
                &k.vit_layernorm_bf16,
                LaunchConfig::one_dimensional(n_patches as u32, 256),
                &[
                    sc.d_h.as_arg(),
                    self.layers[0].norm1_w.as_arg(),
                    self.layers[0].norm1_b.as_arg(),
                    sc.d_norm.as_arg(),
                    KernelArg::from(n_patches as i32),
                    KernelArg::from(d as i32),
                    KernelArg::from(self.cfg.layer_norm_eps),
                ],
            )
            .map_err(|e| e.to_string())?;

        let gelu_blocks_y = (inter / 8).div_ceil(256) as u32;
        for (li, layer) in self.layers.iter().enumerate() {
            // Fused QKV GEMM (`[N, 4608]`) + fused QKV split/bias/2D NEOX RoPE!
            self.run_linear(stream, k, blas, blas_ws, &sc.d_norm, &layer.qkv_proj, &sc.d_qkv, n_patches)?;
            stream
                .launch(
                    &k.vit_qkv_bias_rope_2d_neox,
                    LaunchConfig::new([n_patches as u32, n_heads as u32, 1], [64, 1, 1], 0),
                    &[
                        sc.d_qkv.as_arg(),
                        layer.qkv_proj.bias().as_arg(),
                        sc.d_cos.as_arg(),
                        sc.d_sin.as_arg(),
                        sc.d_q.as_arg(),
                        sc.d_k.as_arg(),
                        sc.d_v.as_arg(),
                        KernelArg::from(n_patches as i32),
                        KernelArg::from(n_heads as i32),
                        KernelArg::from(head_dim as i32),
                    ],
                )
                .map_err(|e| e.to_string())?;

            // Bidirectional varlen attention (64x64 SM80 TC FlashAttention when head_dim == 96!)
            let (cu_arg, n_seqs, max_s) = match layer.kind {
                MuseVisionLayerKind::WindowAttention => (sc.d_cu_win.as_arg(), num_wins, max_win_len),
                MuseVisionLayerKind::FullAttention => (sc.d_cu_full.as_arg(), 1i32, n_patches),
            };
            let (attn_fn, q_tiles) = if head_dim == 96 {
                (&k.vit_attn_tc_bf16, max_s.div_ceil(64) as u32)
            } else {
                (&k.vit_attn_bf16, max_s.div_ceil(16) as u32)
            };
            stream
                .launch(
                    attn_fn,
                    LaunchConfig::new([q_tiles, n_heads as u32, n_seqs as u32], [128, 1, 1], 0),
                    &[
                        sc.d_q.as_arg(),
                        sc.d_k.as_arg(),
                        sc.d_v.as_arg(),
                        sc.d_attn.as_arg(),
                        cu_arg,
                        KernelArg::from(n_seqs),
                        KernelArg::from(max_s as i32),
                        KernelArg::from(n_heads as i32),
                        KernelArg::from(head_dim as i32),
                        KernelArg::from(attn_scale),
                    ],
                )
                .map_err(|e| e.to_string())?;

            // Output proj + FUSED bias + residual add + norm2!
            self.run_linear(stream, k, blas, blas_ws, &sc.d_attn, &layer.proj, &sc.d_qkv, n_patches)?;
            stream
                .launch(
                    &k.vit_bias_res_layernorm_bf16,
                    LaunchConfig::one_dimensional(n_patches as u32, 256),
                    &[
                        sc.d_qkv.as_arg(),
                        layer.proj.bias().as_arg(),
                        sc.d_h.as_arg(),
                        layer.norm2_w.as_arg(),
                        layer.norm2_b.as_arg(),
                        sc.d_norm.as_arg(),
                        KernelArg::from(n_patches as i32),
                        KernelArg::from(d as i32),
                        KernelArg::from(self.cfg.layer_norm_eps),
                    ],
                )
                .map_err(|e| e.to_string())?;

            // MLP fc1 + vectorized exact GELU (zero 64-bit modulo!)
            self.run_linear(stream, k, blas, blas_ws, &sc.d_norm, &layer.mlp_fc1, &sc.d_mlp, n_patches)?;
            if inter.is_multiple_of(8) {
                stream
                    .launch(
                        &k.vit_bias_gelu_exact_vec,
                        LaunchConfig::new([n_patches as u32, gelu_blocks_y, 1], [256, 1, 1], 0),
                        &[
                            sc.d_mlp.as_arg(),
                            layer.mlp_fc1.bias().as_arg(),
                            KernelArg::from(n_patches as i32),
                            KernelArg::from(inter as i32),
                        ],
                    )
                    .map_err(|e| e.to_string())?;
            } else {
                stream
                    .launch(
                        &k.vit_bias_gelu_exact,
                        LaunchConfig::one_dimensional(grid_ni, 256),
                        &[
                            sc.d_mlp.as_arg(),
                            layer.mlp_fc1.bias().as_arg(),
                            KernelArg::from(n_patches as i32),
                            KernelArg::from(inter as i32),
                        ],
                    )
                    .map_err(|e| e.to_string())?;
            }

            // MLP fc2 + FUSED bias + residual add + next layer norm1 (or bias+res on final layer)
            self.run_linear(stream, k, blas, blas_ws, &sc.d_mlp, &layer.mlp_fc2, &sc.d_qkv, n_patches)?;
            if li + 1 < self.layers.len() {
                let next_l = &self.layers[li + 1];
                stream
                    .launch(
                        &k.vit_bias_res_layernorm_bf16,
                        LaunchConfig::one_dimensional(n_patches as u32, 256),
                        &[
                            sc.d_qkv.as_arg(),
                            layer.mlp_fc2.bias().as_arg(),
                            sc.d_h.as_arg(),
                            next_l.norm1_w.as_arg(),
                            next_l.norm1_b.as_arg(),
                            sc.d_norm.as_arg(),
                            KernelArg::from(n_patches as i32),
                            KernelArg::from(d as i32),
                            KernelArg::from(self.cfg.layer_norm_eps),
                        ],
                    )
                    .map_err(|e| e.to_string())?;
            } else {
                stream
                    .launch(
                        &k.vit_bias_add_residual,
                        LaunchConfig::one_dimensional(grid_nd, 256),
                        &[
                            sc.d_qkv.as_arg(),
                            layer.mlp_fc2.bias().as_arg(),
                            sc.d_h.as_arg(),
                            KernelArg::from(n_patches as i32),
                            KernelArg::from(d as i32),
                        ],
                    )
                    .map_err(|e| e.to_string())?;
            }
        }

        // 6. Unpermute back to raster order
        stream
            .launch(
                &k.vit_permute_gather,
                LaunchConfig::one_dimensional(n_patches as u32, 256),
                &[
                    sc.d_h.as_arg(),
                    sc.d_inv_order.as_arg(),
                    sc.d_h0.as_arg(),
                    KernelArg::from(n_patches as i32),
                    KernelArg::from(d as i32),
                ],
            )
            .map_err(|e| e.to_string())?;

        // 7. `ln_post`
        stream
            .launch(
                &k.vit_layernorm_bf16,
                LaunchConfig::one_dimensional(n_patches as u32, 256),
                &[
                    sc.d_h0.as_arg(),
                    self.ln_post_w.as_arg(),
                    self.ln_post_b.as_arg(),
                    sc.d_norm.as_arg(),
                    KernelArg::from(n_patches as i32),
                    KernelArg::from(d as i32),
                    KernelArg::from(self.cfg.layer_norm_eps),
                ],
            )
            .map_err(|e| e.to_string())?;

        // 8. Channel-major 2x2 pixel shuffle `[grid_h, grid_w, 1536] -> [num_tokens, 6144]`
        let d_out = ctx.allocate::<u16>(elems).map_err(|e| e.to_string())?;

        stream
            .launch(
                &k.vit_pixel_shuffle_channel_major,
                LaunchConfig::one_dimensional(n_merged as u32, 256),
                &[
                    sc.d_norm.as_arg(),
                    sc.d_merged.as_arg(),
                    KernelArg::from(img.grid_h as i32),
                    KernelArg::from(img.grid_w as i32),
                    KernelArg::from(d as i32),
                ],
            )
            .map_err(|e| e.to_string())?;

        // 9. `vision_adapter`: `gelu(fc2(gelu(fc1(merged))))` (no bias)
        let grid_ad = ((n_merged * proj_h).div_ceil(256) as u32).min(max_grid16).max(1);
        blas.gemm_bf16(
            stream,
            blas_ws,
            &sc.d_merged,
            &self.adapter_fc1,
            &sc.d_ad1,
            n_merged as u32,
            proj_h as u32,
            out_h as u32,
        )
        .map_err(|e| e.to_string())?;
        stream
            .launch(
                &k.vit_bias_gelu_exact,
                LaunchConfig::one_dimensional(grid_ad, 256),
                &[
                    sc.d_ad1.as_arg(),
                    KernelArg::from(0u64),
                    KernelArg::from(n_merged as i32),
                    KernelArg::from(proj_h as i32),
                ],
            )
            .map_err(|e| e.to_string())?;

        blas.gemm_bf16(
            stream,
            blas_ws,
            &sc.d_ad1,
            &self.adapter_fc2,
            &sc.d_ad2,
            n_merged as u32,
            proj_h as u32,
            proj_h as u32,
        )
        .map_err(|e| e.to_string())?;
        stream
            .launch(
                &k.vit_bias_gelu_exact,
                LaunchConfig::one_dimensional(grid_ad, 256),
                &[
                    sc.d_ad2.as_arg(),
                    KernelArg::from(0u64),
                    KernelArg::from(n_merged as i32),
                    KernelArg::from(proj_h as i32),
                ],
            )
            .map_err(|e| e.to_string())?;

        // 10. `vision_projection`: `4096 -> 6656` (no bias)
        blas.gemm_bf16(
            stream,
            blas_ws,
            &sc.d_ad2,
            &self.vision_proj,
            &sc.d_proj_raw,
            n_merged as u32,
            self.text_hidden_size as u32,
            proj_h as u32,
        )
        .map_err(|e| e.to_string())?;

        // 11. Weightless `perception_emb_norm` (RMSNorm eps=1e-5)
        stream
            .launch(
                &k.plain_rmsnorm,
                LaunchConfig::one_dimensional(n_merged as u32, 256),
                &[
                    sc.d_proj_raw.as_arg(),
                    KernelArg::from(0u64),
                    d_out.as_arg(),
                    KernelArg::from(n_merged as i32),
                    KernelArg::from(self.text_hidden_size as i32),
                    KernelArg::from(self.text_rms_norm_eps),
                ],
            )
            .map_err(|e| e.to_string())?;

        // Cache encoded embeddings in SHA-256 LRU for instant repeat multimodal turns.
        let cached_buf = ctx.allocate::<u16>(elems).map_err(|e| e.to_string())?;
        stream
            .copy_device_range(&d_out, 0, &cached_buf, 0, elems)
            .map_err(|e| e.to_string())?;
        stream.synchronize().map_err(|e| e.to_string())?;
        {
            let mut cache = self.embed_cache.borrow_mut();
            if cache.len() >= VIT_EMBED_CACHE_MAX {
                cache.remove(0);
            }
            cache.push((key, img.num_tokens, cached_buf));
        }
        Ok(d_out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn target_size_preserves_aspect_and_caps_tokens() {
        let (rh, rw, gh, gw, nt) = muse_target_size(224, 224, 14, 2, 4096);
        assert_eq!((rh, rw, gh, gw, nt), (224, 224, 16, 16, 64));

        // Large 4000x3000 image must cap <= 4096 merged tokens and preserve ~4:3 aspect.
        let (rh2, rw2, gh2, gw2, nt2) = muse_target_size(4000, 3000, 14, 2, 4096);
        assert!(nt2 <= 4096);
        assert_eq!(rh2, gh2 * 14);
        assert_eq!(rw2, gw2 * 14);
        assert_eq!(nt2, (gh2 / 2) * (gw2 / 2));
        let ar = rh2 as f64 / rw2 as f64;
        assert!((ar - 4.0 / 3.0).abs() < 0.05, "ar={ar}");
    }

    #[test]
    fn window_partition_is_bijection() {
        let (order, inv, cu, max_l) = build_window_partition(40, 36, 32, 32);
        assert_eq!(order.len(), 40 * 36);
        assert_eq!(inv.len(), 40 * 36);
        assert_eq!(*cu.last().unwrap() as usize, 40 * 36);
        assert_eq!(cu.len(), 5); // 2x2 windows
        assert_eq!(max_l, 32 * 32);
        for i in 0..order.len() {
            assert_eq!(order[inv[i] as usize] as usize, i);
        }
    }
}
