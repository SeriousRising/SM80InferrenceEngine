//! Pure native Rust + SM80 CUDA `Qwen4-35B-A3B-Dflash2` speculative drafter.
//!
//! Zero libtorch, zero Python, zero PCIe transfers during generation:
//! - Target layers `[19, 23, 27, 31, 35]` write HC-mean hidden taps directly to
//!   GPU 0 (`[max_flat_rows, 5, 2048]` BF16) via `dflash2_hc_combine_mean_2048_cuda`.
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
pub use drafter::{DFLASH2_BLAS_WORKSPACE_BYTES, DFlash2DraftOutput, Qwen4DFlash2Drafter};
pub use kernels::{
    DFLASH2_CUBIN_NAME, DFLASH2_KERNEL_NAMES, DFLASH2_MAX_SPLITS, DFLASH2_QSA_SIDECAR_KERNEL_NAMES,
    DFlash2KernelManifest, DFlash2KernelPack, GreedyMaskAbi, UniformsAbi,
};
pub use package::{
    DFLASH2_BLOCK_SIZE, DFLASH2_CONV_GROUP_SIZE, DFLASH2_CONV_KERNEL_SIZE,
    DFLASH2_EXPECTED_TENSOR_COUNT, DFLASH2_HEAD_DIM, DFLASH2_HIDDEN_SIZE,
    DFLASH2_INTERMEDIATE_SIZE, DFLASH2_MASK_TOKEN_ID, DFLASH2_MODEL_TYPE, DFLASH2_NUM_KV_HEADS,
    DFLASH2_NUM_LAYERS, DFLASH2_NUM_Q_HEADS, DFLASH2_PACKAGE_FORMAT, DFLASH2_QSA_DEFAULT_MIN_CTX,
    DFLASH2_QSA_SIDECAR_HEAD_DIM, DFLASH2_QSA_SIDECAR_Q_DIM, DFLASH2_QSA_SIDECAR_TENSOR_COUNT,
    DFLASH2_RMS_NORM_EPS, DFLASH2_ROPE_THETA, DFLASH2_SELECTOR_RANK, DFLASH2_SELECTOR_TOP_K,
    DFLASH2_SLIDING_WINDOW, DFLASH2_STEPS, DFLASH2_TARGET_LAYER_IDS, DFLASH2_VOCAB_SIZE,
    DFlash2Config, DFlash2Manifest, DFlash2QsaSidecarLayerWeights, DFlash2QsaSidecarWeights,
    DFlash2TensorEntry, DFlash2Weights, expected_qsa_sidecar_tensor_shapes, expected_tensor_shapes,
};
