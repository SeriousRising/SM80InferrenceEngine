//! Native SM80 CUDA engine for Mistral 5 NemoChonk Nano (`95B-A7B`, MXFP4).
//!
//! Targets single-card `1× CMP 170HX` (`64 GiB HBM2e`, SM80) with:
//! - Direct sharded `consolidated-*.safetensors` loading + parallel SHA-256 verification
//! - Host-resident `tok_embeddings.weight` (`1.50 GiB` saved from VRAM)
//! - GPU-side Marlin W8A16 dense quantization (GDP + DSA + Shared + Dense FFN)
//! - Direct linear SM80 MXFP4 MoE (`512E`, top-10, `clamped_relu2` + zero-block skip)
//! - Exact GDP (`num_householder=3`), DSA Sparse MQA (`528 B/tok` FP8 KV, `1M` ctx),
//!   Wide Residual (`3` streams), MTP (`depth=3`), Pixtral ViT (`30L`), and Tekken v15.

pub mod config;
pub mod engine;
pub mod kernels;
pub mod tekken;
pub mod vision;

pub use config::{
    BlockSpec, FfnKind, MixerKind, NemoChonkConfig, NemoChonkFootprint, ShardedSafetensors,
    parse_hybrid_pattern,
};
pub use engine::{
    DensePrecision, EmbeddingsPlacement, GenerateRequest, GenerateStats, ImageInput,
    NemoChonkEngine, NemoChonkEngineConfig,
};
pub use tekken::{ChatMessage, ReasoningEffort, TekkenTokenizer, ToolCallSpec};
