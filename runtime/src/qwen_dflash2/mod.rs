//! Pure native Rust + SM80 CUDA `Qwen4-35B-A3B-Dflash2` speculative drafter.
//!
//! Zero libtorch, zero Python, zero PCIe transfers during generation:
//! - The hidden taps of target layers `[19, 23, 27, 31, 35]` stay on GPU 0
//!   (`[max_flat_rows, 5, 2048]` BF16, see `executor::dflash2_taps`).
//! - `Qwen4DFlash2Drafter` projects committed tap rows into per-slot sliding-window
//!   ring KV caches `[slots, 5, 2048, 2, 128]` and runs the 5-layer causal SWA
//!   draft network + shared `lm_head` + `TopkCudaBackend` + `dflash2_selector_walk_cuda`
//!   inside per-`(batch, splits)` CUDA Graphs on GPU 0.

pub mod drafter;
pub mod kernels;
pub mod package;

#[cfg(test)]
mod tests;

pub(crate) use drafter::DFlash2LmHead;
pub use drafter::{DFLASH2_BLAS_WORKSPACE_BYTES, Qwen4DFlash2Drafter};
pub use kernels::DFlash2KernelPack;
pub use package::{
    DFLASH2_QSA_DEFAULT_MIN_CTX, DFLASH2_SELECTOR_TOP_K, DFLASH2_SLIDING_WINDOW, DFLASH2_STEPS,
    DFlash2Manifest, DFlash2Weights,
};
