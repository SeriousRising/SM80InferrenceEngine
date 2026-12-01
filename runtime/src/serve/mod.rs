//! OpenAI-compatible serving of the native engine (`sm80-serve`):
//! request parsing/SSE (`openai`), reasoning and tool calls in generated
//! text (`thinking`, `tool_calls`), the persistent tokenizer client (`tokenizer`), shared engine setup + the native/mock engines
//! (`engine`), and the single-worker HTTP server (`http`).
//! See docs/native-serve.md for the API surface and GPU commands.

pub mod dp;
pub mod engine;
pub mod engine_hy4;
pub mod http;
mod hy4;
pub mod hy4_native;
mod hy4_reply;
#[cfg(test)]
mod hy4_tests;
mod lookup_shadow;
pub mod openai;
pub mod thinking;
pub mod tokenizer;
pub mod tool_calls;

pub use dp::DpRouter;
pub use engine::{
    BatchBackend, BatchEvent, BatchedEngine, BatchedMtpBackend, BatchedMtpSlot, BatchedScheduler,
    Engine, EngineConfig, FakeBatchBackend, GenerateOutcome, GroupMember, MockBatchedEngine,
    MockEngine, MtpAcceptanceStats, MtpRoundOutcome, NativeBatchedEngine, NativeBatchedMtpEngine,
    NativeEngine, eos_ids, load_engine, load_engine_batched, native_batched_engine,
};
pub use http::{
    ServeConfig, Server, WorkerHandle, spawn_worker, spawn_worker_batched,
    spawn_worker_batched_with_fast_ipc,
};
pub use openai::{MODEL_CARD_NON_THINKING, MODEL_CARD_THINKING, SamplingPolicy};
pub use thinking::ReplyFormat;
pub use tokenizer::{
    ControlledMockTokenizer, DetokControl, Hy4Tokenizer, MockTokenizer, NativeByteLevelDetokenizer,
    PersistentTokenizer, Tokenizer, TokenizerCommand, TokenizerError,
};
