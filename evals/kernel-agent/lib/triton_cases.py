"""Shared plumbing for hidden Triton-interpreter checks.

Run with the pinned Triton venv and TRITON_INTERPRET=1, with the candidate tree as the working
directory. Test helpers (the Buffer shim, BF16 rounding) come from the pristine base tree, never
from the candidate, so an edited test helper cannot change the verdict.
"""

import os
from pathlib import Path
import sys
import traceback

assert os.environ.get("TRITON_INTERPRET") == "1", "hidden Triton checks run in the interpreter"
PRISTINE = Path(os.environ["KAE_PRISTINE"])
sys.path.insert(0, str(PRISTINE / "tests"))
from test_head_kernels import Buffer, bf16_bits, from_bf16, patch_interpreter_bf16_dot  # noqa: E402,F401
sys.path.pop(0)
sys.path[:0] = [os.getcwd(), os.path.join(os.getcwd(), "tools")]

import numpy as np  # noqa: E402


def candidate_specs():
    from build_kernels import kernel_specs
    return {spec.name: spec for spec in kernel_specs()}


def launch(spec, grid, constants=None, **arguments):
    """Launch one kernel on numpy buffers; argument names and order must match the spec."""
    if list(arguments) != list(spec.types):
        raise AssertionError(f"{spec.name}: arguments {list(spec.types)} do not match the briefed ABI {list(arguments)}")
    wrapped = {key: Buffer(value) if isinstance(value, np.ndarray) else value for key, value in arguments.items()}
    spec.function[grid](**wrapped, **(spec.constants if constants is None else constants))


def same_bits(actual, expected):
    return actual.shape == expected.shape and actual.dtype == expected.dtype and np.array_equal(
        np.ascontiguousarray(actual).view(np.uint8), np.ascontiguousarray(expected).view(np.uint8))


def run_cases(cases):
    """cases: {name: callable returning None or raising}. Prints the KAE case protocol."""
    for name, case in cases.items():
        try:
            case()
            print(f"KAE_CASE {name} PASS", flush=True)
        except Exception as problem:  # one broken case must not hide the rest
            detail = str(problem).splitlines()[0][:160] if str(problem) else traceback.format_exc().splitlines()[-1][:160]
            print(f"KAE_CASE {name} FAIL {type(problem).__name__}: {detail}", flush=True)
    print(f"KAE_TOTAL {len(cases)}", flush=True)
