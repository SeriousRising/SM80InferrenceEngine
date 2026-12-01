"""Kernel launch contracts for the standalone Hy4 SM80 pack."""
from tools.marlin_moe import GEMM_ARGUMENTS, PREPROCESS_CONFIGS
from tools.router_cuda import kernel_entry


def args(signature):
    return [tuple(field.split(":")) for field in signature.split()]


# name -> (translation unit, warps, dynamic shared bytes, grid, arguments)
ABI = {
    "hy4_fidelity_input": ("fidelity", 4, 0, "(B,M,1)",
        args("x:*bf16 pre:*bf16 shared_gate:*bf16 shared_up:*bf16 router:*bf16 "
             "latent_x:*bf16 gate:*bf16 up:*bf16 logits:*fp32 logical_rows:i32 router_only:i32")),
    "hy4_fidelity_route": ("fidelity", 4, 0, "(M,1,1)",
        args("logits:*fp32 bias:*fp32 ids:*i32 weights:*fp32")),
    "hy4_fidelity_counts": ("fidelity", 4, 0, "(1,1,1)",
        args("ids:*i32 counts:*i32 pairs:i32 append:i32")),
    "hy4_fidelity_expert": ("fidelity", 4, 0, "(48,M,1)",
        args("x:*bf16 w:*u8 scales:*u8 global:*fp32 ids:*i32 counts:*i32 out:*bf16 top:i32")),
    "hy4_fidelity_output": ("fidelity", 4, 0, "(96,M,1)",
        args("routed:*bf16 shared:*bf16 post:*bf16 shared_down:*bf16 joined:*bf16 single:i32")),
    "hy4_router_top16": ("moe", 4, 0, "(M,1,1)",
                         args("logits:*fp32 bias:*fp32 ids:*i32 weights:*fp32")),
    "hy4_align8": ("moe", 8, 24576, "(1,1,1)",
                   args("ids:*i32 sorted:*i32 blocks:*i32 total:*i32 rows:i32")),
    "hy4_swiglu": ("moe", 8, 0, "(cdiv(N,256),1,1)",
                   args("gate:*bf16 up:*bf16 out:*bf16 count:i32 capped:i32")),
    "hy4_reduce": ("moe", 8, 0, "(cdiv(M*1536,256),1,1)",
                   args("down:*bf16 weights:*fp32 out:*bf16 rows:i32")),
    "hy4_input_projections": ("moe", 1, 0, "(320,cdiv(M,16),1)",
        args("x:*bf16 pre:*bf16 shared_gate:*bf16 shared_up:*bf16 router:*bf16 "
             "latent_x:*bf16 gate:*bf16 up:*bf16 logits:*fp32 rows:i32")),
    "hy4_output_projections": ("moe", 1, 0, "(192,cdiv(M,16),1)",
        args("routed:*bf16 shared:*bf16 post:*bf16 shared_down:*bf16 joined:*bf16 rows:i32")),
    "hy4_output_norm": ("moe", 8, 0, "(M,1,1)", args("joined:*bf16 gain:*bf16 out:*bf16")),
    "hy4_marlin": ("marlin", 4, 49152, "(B,1,1)", GEMM_ARGUMENTS),
    "hy4_repack_scales": ("marlin", 8, 0, "(cdiv(N,256),B,1)",
                          args("raw:*u8 packed:*u8 n:i32 groups:i32")),
    "marlin_repack_nvfp4": ("repack", 8, 4096, "(M,B,1)", PREPROCESS_CONFIGS[0][1]),
}


def entries_for(unit):
    return [name for name, (stem, *_) in ABI.items() if stem == unit]


def manifest_entry(name, filename, digest, stats):
    _, warps, shared, grid, arguments = ABI[name]
    entry = kernel_entry(name, filename, digest, arguments, warps, shared, grid, {})
    if name == "hy4_marlin":
        entry["num_stages"] = 4
        entry["constexprs"] = dict(THREADS=128, THREAD_K=64, THREAD_N=128, MOE_BLOCK_SIZE=8, GROUP_BLOCKS=1)
    entry["ptxas"] = stats
    return entry
