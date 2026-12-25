//! Native single-card SM80 CUDA engine for `unsloth/Qwen3.8-27B-NVFP4`
//! (+ optional `z-lab/Qwen3.8-27B-DFlash2` W4G32 speculative drafter).
//!
//! Targets single-card SM80 GPUs (`CMP 170HX 64 GiB` / `A100`) with:
//! - Direct sharded `model-*.safetensors` / `model.safetensors` loading (`F8_E4M3`, `BF16`, `F32`, `U8`)
//! - 64L hybrid backbone (`48` Gated DeltaNet + `16` Gated GQA) with FP8 attention/GDN & NVFP4 dense MLP
//! - Prefill via `q38_nvfp4_direct_hmma_prefill` + `q38_fp8_dequant_bf16_2d` + `cuBLASLt` `Blas`
//! - Static CUDA Graph captured decode (`M=1`) and DFlash2 speculative verify (`M=8`) + zero-replay GDN rollback
//! - Native `tokenizers` + `minijinja` Qwen3.5/3.8 chat template with `<think>`/`</think>` and `<tool_call>` parsing

pub mod config;
pub mod engine;
pub mod kernels;
pub mod tokenizer;

pub use config::{
    DFlash2Config, LayerKind, Qwen38Config, Qwen38Footprint, ShardedSafetensors,
};
pub use engine::{
    GenerateRequest, GenerateStats, Qwen38Engine, Qwen38EngineConfig,
    nvfp4_dequant_global_scale, resolve_thinking_budget, sample_logits_f32,
};
pub use kernels::Qwen38Kernels;
pub use tokenizer::{
    ParsedAssistantReply, Qwen38Tokenizer, StreamingReplyParser, resolve_thinking_mode,
};
