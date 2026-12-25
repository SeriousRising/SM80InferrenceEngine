//! Native single-card SM80 CUDA engine for `meta-models/Muse-Glimmer-1.5-30B-NVFP4`
//! (+ optional `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant` DFlash-2 drafter
//!  and 50-layer ViT-G/14 Perception Encoder).

pub mod config;
pub mod engine;
pub mod kernels;
pub mod tokenizer;
pub mod vision;

pub use config::{MuseDFlash2Config, MuseGlimmerConfig, MuseVisionConfig, is_puli_ternary_dir};
pub use engine::{GenerateRequest, GenerateStats, MuseEngine, MuseEngineConfig};
pub use tokenizer::MuseTokenizer;
pub use vision::{PreprocessedMuseImage, decode_image_bytes, preprocess_muse_rgb};
