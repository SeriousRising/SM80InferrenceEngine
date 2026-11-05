"""Load the manifest's SM80 cubins for the explicit GDN device gate."""

import ctypes as ct
import hashlib
import json
from pathlib import Path


class AotLauncher:
    def __init__(self, manifest: Path):
        import torch

        torch.cuda.init()
        self.driver = ct.CDLL("libcuda.so.1")
        self.driver.cuModuleLoadData.argtypes = [ct.POINTER(ct.c_void_p), ct.c_void_p]
        self.driver.cuModuleGetFunction.argtypes = [ct.POINTER(ct.c_void_p), ct.c_void_p, ct.c_char_p]
        self.driver.cuFuncSetAttribute.argtypes = [ct.c_void_p, ct.c_int, ct.c_int]
        self.driver.cuLaunchKernel.argtypes = [ct.c_void_p, *([ct.c_uint] * 7), ct.c_void_p,
                                               ct.POINTER(ct.c_void_p), ct.c_void_p]
        data = json.loads(manifest.read_text())
        if data["target"] != {"backend": "cuda", "architecture": 80, "warp_size": 32}:
            raise ValueError("the GDN gate requires the SM80 manifest")
        self.specs = {entry["name"]: entry for entry in data["kernels"]}
        self.directory = manifest.resolve().parent
        self.loaded = {}

    @staticmethod
    def check(result, operation):
        if result:
            raise RuntimeError(f"{operation} failed with CUDA driver status {result}")

    def launch(self, name, variant, grid, arguments):
        import torch

        spec = self.specs[name]
        build = next(item for item in spec["variants"] if item["name"] == variant) if variant else spec
        key = (name, variant)
        if key not in self.loaded:
            image = (self.directory / build["cubin"]).read_bytes()
            if hashlib.sha256(image).hexdigest() != build["sha256"]:
                raise ValueError(f"{key}: cubin SHA-256 mismatch")
            module, function = ct.c_void_p(), ct.c_void_p()
            self.check(self.driver.cuModuleLoadData(ct.byref(module), ct.c_char_p(image)), "cuModuleLoadData")
            self.check(self.driver.cuModuleGetFunction(ct.byref(function), module, build["entry_symbol"].encode()),
                       "cuModuleGetFunction")
            if build["shared_memory_bytes"] > 48 * 1024:
                self.check(self.driver.cuFuncSetAttribute(function, 8, build["shared_memory_bytes"]),
                           "cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES)")
            self.loaded[key] = module, function
        values = []
        if list(arguments) != [item["name"] for item in spec["arguments"]]:
            raise ValueError(f"{key}: AOT argument order mismatch")
        for item in spec["arguments"]:
            value = arguments[item["name"]]
            ty = item["type"]
            if ty.startswith("*"):
                values.append(ct.c_uint64(value.data_ptr()))
            else:
                values.append({"i32": ct.c_int32, "i64": ct.c_int64, "fp32": ct.c_float}[ty](value))
        for hidden in build["hidden_arguments"]:
            if hidden["name"] not in ("global_scratch", "profile_scratch"):
                raise ValueError(f"unsupported hidden argument {hidden}")
            values.append(ct.c_uint64(0))
        pointers = (ct.c_void_p * len(values))(*(ct.addressof(value) for value in values))
        self.check(self.driver.cuLaunchKernel(self.loaded[key][1], *grid, build["num_warps"] * 32, 1, 1,
                                              build["shared_memory_bytes"],
                                              ct.c_void_p(torch.cuda.current_stream().cuda_stream), pointers, None),
                   f"cuLaunchKernel({key})")
