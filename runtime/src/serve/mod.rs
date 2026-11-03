//! OpenAI-compatible serving of the native engine (`sm80-serve`):
//! request parsing/SSE (`openai`), the persistent tokenizer client
//! (`tokenizer`), shared engine setup + the native/mock engines
//! (`engine`), and the single-worker HTTP server (`http`).
//! See docs/native-serve.md for the API surface and GPU commands.

pub mod engine;
pub mod http;
pub mod openai;
pub mod tokenizer;

pub use engine::{
    Engine, EngineConfig, GenerateOutcome, MockEngine, NativeEngine, eos_ids, load_engine,
};
pub use http::{ServeConfig, Server, WorkerHandle, spawn_worker};
pub use tokenizer::{
    MockTokenizer, PersistentTokenizer, Tokenizer, TokenizerCommand, TokenizerError,
};
