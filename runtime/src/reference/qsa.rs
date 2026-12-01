//! QSA RoPE constants and BF16 table construction.

pub const ROPE_THETA: f32 = 1.0e7;
pub const ROTARY_DIM: usize = 64;

/// Round to the nearest BF16 (ties to even), kept as f32.
pub fn bf16_round(value: f32) -> f32 {
    let bits = value.to_bits();
    f32::from_bits((bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff_0000)
}

/// BF16-rounded cos/sin for one position; vLLM keeps its RoPE cache in BF16.
pub fn rope_cos_sin(position: usize, rotary_dim: usize, theta: f32) -> (Vec<f32>, Vec<f32>) {
    (0..rotary_dim / 2)
        .map(|lane| {
            let inverse = 1.0 / theta.powf((2 * lane) as f32 / rotary_dim as f32);
            let angle = position as f32 * inverse;
            (bf16_round(angle.cos()), bf16_round(angle.sin()))
        })
        .unzip()
}
