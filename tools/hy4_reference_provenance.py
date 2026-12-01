"""Fingerprint the CPU arithmetic used to produce a Hy4 capture."""

import hashlib
import os
import platform
import sys

import numpy as np
import torch


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def cpu_provenance(arithmetic, math_contract):
    build = [line.strip(" -") for line in torch.__config__.show().splitlines()]
    caps = torch.cpu.get_capabilities() if hasattr(torch.cpu, "get_capabilities") else {}
    # Exact halfway values spanning even and odd BF16 mantissas. Persist the result
    # so comparisons can distinguish actual cast behavior from the backend's name.
    halfway = torch.tensor([1 + 1 / 256, 1 + 3 / 256], dtype=torch.float32, device="cpu")
    rounded = halfway.bfloat16().float().tolist()
    env = ("ATEN_CPU_CAPABILITY", "ONEDNN_MAX_CPU_ISA", "DNNL_MAX_CPU_ISA", "ONEDNN_DEFAULT_FPMATH_MODE",
           "DNNL_DEFAULT_FPMATH_MODE", "MKL_CBWR", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "USE_HUB_KERNELS",
           "TORCH_COMPILE_DISABLE")
    return {
        "device": "cpu", "architecture": platform.machine(), "cpu_name": caps.get("cpu_name", platform.processor()),
        "cpu_features": sorted(k for k, v in caps.items() if v is True), "aten_isa": torch.backends.cpu.get_cpu_capability(),
        "python_version": platform.python_version(), "torch_version": str(torch.__version__),
        "torch_git": torch.version.git_version, "numpy_version": np.__version__,
        "onednn_build": next((s for s in build if "MKL-DNN" in s or "oneDNN" in s), None),
        "blas_build": next((s for s in build if "Math Kernel Library" in s or "OpenBLAS" in s), None),
        "onednn_enabled": torch.backends.mkldnn.enabled, "intraop_threads": torch.get_num_threads(),
        "interop_threads": torch.get_num_interop_threads(), "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "torch_fp32_precision": getattr(torch.backends, "fp32_precision", None),
        "onednn_matmul_fp32_precision": getattr(torch.backends.mkldnn.matmul, "fp32_precision", None),
        "tf32": "unused on CPU", "cpu_autocast": torch.is_autocast_enabled("cpu"),
        "arithmetic": arithmetic, "math_contract": math_contract, "projection_dtype": arithmetic, "dequant_scale_dtype": "fp32",
        "draft_mla_norm": "AngelSpec torch.compile" if math_contract == "production" else "eager",
        "group_key_gain_dtype": "fp32" if math_contract == "production" else arithmetic,
        "rms_variance_dtype": "fp32", "target_router_dtype": "fp32", "lm_head_dtype": "fp32",
        "flt_rounds_at_interpreter_start": sys.float_info.rounds,
        "bf16_halfway_cast": {"inputs": halfway.tolist(), "outputs": rounded,
                              "nearest_ties_even": rounded == [1.0, 1.015625]},
        "environment": {k: os.environ[k] for k in env if k in os.environ},
    }
