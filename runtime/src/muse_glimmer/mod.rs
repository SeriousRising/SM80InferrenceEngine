//! Native single-card SM80 CUDA engine for `meta-models/Muse-Glimmer-1.5-30B-NVFP4`
//! (+ optional `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant` DFlash-2 drafter
//!  and 50-layer ViT-G/14 Perception Encoder).

pub mod config;
pub mod engine;
pub mod kernels;
pub mod tokenizer;
pub mod vision;

pub use config::{
    MuseDFlash2Config, MuseFootprint, MuseGlimmerConfig, MuseLayerKind, MuseVisionConfig,
    MuseVisionLayerKind, is_puli_ternary_dir,
};
pub use engine::{GenerateRequest, GenerateStats, MuseEngine, MuseEngineConfig};
pub use kernels::MuseKernels;
pub use tokenizer::{MuseTokenizer, ParsedAtemReply, parse_atem_reply};
pub use vision::{
    PreprocessedMuseImage, decode_image_bytes, preprocess_muse_rgb, preprocess_muse_rgb_with_hash,
};
