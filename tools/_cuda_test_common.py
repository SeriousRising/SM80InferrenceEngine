"""CUDA driver and numerical checks shared by the SM80 parity harnesses."""

import ctypes
import hashlib
import json
import re
import statistics


_ARGUMENT_TYPES = {
    "i32": ctypes.c_int32,
    "i64": ctypes.c_int64,
    "u64": ctypes.c_uint64,
    "fp32": ctypes.c_float,
    "fp64": ctypes.c_double,
}


class Driver:
    def __init__(self):
        self.lib = ctypes.CDLL("libcuda.so.1")
        self.check(self.lib.cuInit(0))
        ptr = ctypes.c_void_p
        out = ctypes.POINTER(ptr)
        integer = ctypes.c_int
        uint = ctypes.c_uint
        self.lib.cuModuleLoadData.argtypes = [out, ptr]
        self.lib.cuModuleUnload.argtypes = [ptr]
        self.lib.cuModuleGetFunction.argtypes = [out, ptr, ctypes.c_char_p]
        self.lib.cuFuncGetAttribute.argtypes = [ctypes.POINTER(integer), integer, ptr]
        self.lib.cuDeviceGetAttribute.argtypes = [ctypes.POINTER(integer), integer, integer]
        self.lib.cuFuncSetAttribute.argtypes = [ptr, integer, integer]
        self.lib.cuLaunchKernel.argtypes = [ptr, *([uint] * 7), ptr, out, out]

    @staticmethod
    def check(result):
        if result:
            raise RuntimeError(f"CUDA driver error {result}")

    def load_pack(self, directory, *, expected_format="sm80-cuda-kernels/v1"):
        _, functions = self.load_modules(directory, expected_format=expected_format)
        return functions

    def load_modules(self, directory, *, expected_format="sm80-cuda-kernels/v1", manifest_sha256=None):
        raw_manifest = (directory / "manifest.json").read_bytes()
        if manifest_sha256 is not None and hashlib.sha256(raw_manifest).hexdigest() != manifest_sha256:
            raise RuntimeError(f"CUDA pack manifest SHA-256 mismatch for {directory}")
        manifest = json.loads(raw_manifest)
        if expected_format is not None and manifest.get("format") != expected_format:
            raise RuntimeError(f"unexpected manifest format: {manifest.get('format')}")
        images = {}
        digests = {}
        for spec in manifest["kernels"]:
            cubin = spec["cubin"]
            if cubin not in digests:
                images[cubin] = (directory / cubin).read_bytes()
                digests[cubin] = hashlib.sha256(images[cubin]).hexdigest()
            if digests[cubin] != spec["sha256"]:
                raise RuntimeError(f"SHA-256 mismatch for {spec['name']} ({cubin})")

        modules = {}
        functions = {}
        try:
            for spec in manifest["kernels"]:
                cubin = spec["cubin"]
                if cubin not in modules:
                    modules[cubin] = self.load_cubin(images[cubin])
                function = self.get_function(modules[cubin], spec["entry_symbol"])
                functions[spec["name"]] = (spec, function)
        except Exception:
            for module in modules.values():
                self.lib.cuModuleUnload(module)
            raise
        return list(modules.values()), functions

    def load_cubin(self, image):
        module = ctypes.c_void_p()
        self.check(self.lib.cuModuleLoadData(ctypes.byref(module), image))
        return module

    def get_function(self, module, symbol):
        function = ctypes.c_void_p()
        self.check(self.lib.cuModuleGetFunction(ctypes.byref(function), module, symbol.encode()))
        return function

    def unload(self, modules):
        for module in modules:
            self.check(self.lib.cuModuleUnload(module))

    def device_attribute(self, device, attribute):
        result = ctypes.c_int()
        self.check(self.lib.cuDeviceGetAttribute(ctypes.byref(result), attribute, device))
        return result.value

    def func_attribute(self, function, attribute):
        result = ctypes.c_int()
        self.check(self.lib.cuFuncGetAttribute(ctypes.byref(result), attribute, function))
        return result.value

    def local_size_bytes(self, function):
        return self.func_attribute(function, 3)

    def num_registers(self, function):
        return self.func_attribute(function, 4)

    def set_max_dynamic_shared(self, function, max_shared):
        self.check(self.lib.cuFuncSetAttribute(function, 8, max_shared))

    def prepare_launch(self, entry, grid, block, shared, arguments, stream, hidden_ptrs=None):
        spec, function = entry
        declared = spec["arguments"]
        if len(arguments) != len(declared):
            raise RuntimeError(
                f"{spec['name']}: expected {len(declared)} args, got {len(arguments)}"
            )
        values = []
        for value, arg in zip(arguments, declared, strict=True):
            kind = arg["type"]
            if kind.startswith("*"):
                ptr = value.data_ptr() if hasattr(value, "data_ptr") else int(value)
                values.append(ctypes.c_uint64(ptr))
            elif kind in _ARGUMENT_TYPES:
                scalar = float(value) if kind.startswith("fp") else int(value)
                values.append(_ARGUMENT_TYPES[kind](scalar))
            else:
                raise RuntimeError(f"unsupported arg type {kind}")
        hidden_count = len(spec.get("hidden_arguments", []))
        if hidden_ptrs is None:
            hidden_ptrs = [0] * hidden_count
        if len(hidden_ptrs) != hidden_count:
            raise RuntimeError(
                f"{spec['name']}: expected {hidden_count} hidden args, got {len(hidden_ptrs)}"
            )
        values.extend(ctypes.c_uint64(int(ptr)) for ptr in hidden_ptrs)
        pointers = argument_pointers(*values)

        def launch():
            # The allocation behind each pointer must outlive the driver call.
            _ = values
            self.check(self.lib.cuLaunchKernel(
                function, *grid, *block, shared, stream, pointers, None
            ))

        return launch

    def launch(self, entry, grid, block, shared, arguments, stream, hidden_ptrs=None):
        self.prepare_launch(entry, grid, block, shared, arguments, stream, hidden_ptrs)()

    def launch_manifest(self, entry, grid, arguments, stream):
        spec, _ = entry
        block = (int(spec["num_warps"]) * 32, 1, 1)
        self.launch(entry, grid, block, int(spec["shared_memory_bytes"]), arguments, stream)


def argument_pointers(*values):
    return (ctypes.c_void_p * len(values))(*(ctypes.addressof(value) for value in values))


def time_batched_ms(fn, warmup, iters):
    import torch

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def time_batched_us(fn, warmup, iters):
    return 1000.0 * time_batched_ms(fn, warmup, iters)


def time_median_ms(fn, warmup, iters, *, upper_median=False):
    import torch

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    samples = []
    for _ in range(iters):
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(end))
    if upper_median:
        return sorted(samples)[len(samples) // 2]
    return statistics.median(samples)


def bf16_ulp_distance(a, b):
    import torch

    def ordered(tensor):
        bits = tensor.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
        return torch.where(bits & 0x8000 != 0, 0x8000 - (bits & 0x7FFF), 0x8000 + bits)

    return (ordered(a) - ordered(b)).abs()


def bf16_max_ulp(a, b, *, reject_nan=False):
    import torch

    if reject_nan and (torch.isnan(a).any() or torch.isnan(b).any()):
        raise AssertionError("NaN detected in BF16 parity comparison")
    if a.numel() == 0:
        return 0
    return int(bf16_ulp_distance(a, b).max().item())


_PTXAS_ENTRY = re.compile(r"Compiling entry function '([^']+)'|Function properties for\s+([^\s:]+)")
_PTXAS_SPILLS = re.compile(
    r"(\d+)\s+bytes stack frame,\s+(\d+)\s+bytes spill stores,\s+(\d+)\s+bytes spill loads"
)
_PTXAS_REGS = re.compile(r"Used\s+(\d+)\s+registers")
_PTXAS_SMEM = re.compile(r"(\d+)\s+bytes\s+smem")
_PTXAS_CMEM = re.compile(r"(\d+)\s+bytes\s+cmem\[\d+\]")
_SPILL_FIELDS = ("stack_frame_bytes", "spill_stores_bytes", "spill_loads_bytes")


def parse_ptxas_v(output):
    stats = {}
    current = None
    for line in output.splitlines():
        if entry := _PTXAS_ENTRY.search(line):
            name = entry.group(1) or entry.group(2)
            current = stats.setdefault(
                name, dict.fromkeys(("registers", "smem_bytes", "cmem_bytes", *_SPILL_FIELDS), 0)
            )
        elif current is not None:
            if spills := _PTXAS_SPILLS.search(line):
                current.update(zip(_SPILL_FIELDS, map(int, spills.groups()), strict=True))
            elif regs := _PTXAS_REGS.search(line):
                current["registers"] = int(regs.group(1))
                if smem := _PTXAS_SMEM.search(line):
                    current["smem_bytes"] = int(smem.group(1))
                current["cmem_bytes"] = sum(int(match) for match in _PTXAS_CMEM.findall(line))
    return stats


def verify_ptxas(stats, *, expected_names=(), max_smem_bytes=None):
    missing = [name for name in expected_names if name not in stats]
    if missing:
        raise RuntimeError(f"missing ptxas -v stats for kernels: {missing}")
    for name, info in stats.items():
        stack, stores, loads = (info.get(key, 0) for key in _SPILL_FIELDS)
        if stack or stores or loads:
            raise RuntimeError(
                f"{name}: non-zero register spills detected "
                f"(stack={stack} B, spill_stores={stores} B, spill_loads={loads} B)"
            )
        smem = info.get("smem_bytes", 0)
        if max_smem_bytes is not None and smem > max_smem_bytes:
            raise RuntimeError(
                f"{name}: static shared memory {smem} B exceeds {max_smem_bytes} B limit"
            )


def f32_to_bf16_bits_np(arr):
    """Round FP32 array to IEEE-754 BF16 uint16 using round-to-nearest-even."""
    import numpy as np

    f32 = np.asarray(arr, dtype=np.float32)
    bits = f32.view(np.uint32)
    is_nan = (bits & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    rounding_bias = np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1))
    rounded = ((bits + rounding_bias) >> np.uint32(16)).astype(np.uint16)
    nan_bits = ((bits >> np.uint32(16)) | np.uint32(0x0040)).astype(np.uint16)
    return np.where(is_nan, nan_bits, rounded)


def bf16_bits_to_f32_np(bits):
    import numpy as np

    return (np.asarray(bits, dtype=np.uint16).astype(np.uint32) << np.uint32(16)).view(
        np.float32
    )


def f32_to_bf16_rn_np(arr):
    """Quantize FP32 values to exact BF16-representable FP32 values (RNE)."""
    return bf16_bits_to_f32_np(f32_to_bf16_bits_np(arr))
