"""CUDA Driver calls used by the standalone parity and event gate."""
from contextlib import ExitStack
import ctypes as ct

import numpy as np


Handle, Int, Uint, Ptr = ct.c_void_p, ct.c_int, ct.c_uint, ct.c_uint64
HPtr, IPtr = ct.POINTER(Handle), ct.POINTER(Int)


class Driver(ExitStack):
    def __init__(self, ordinal):
        super().__init__()
        self.lib = ct.CDLL("libcuda.so.1")
        self.device, self.stream = Int(), Handle()
        try:
            self.call("cuInit", [Uint], 0)
            self.call("cuDeviceGet", [IPtr, Int], ct.byref(self.device), ordinal)
            arch = (self.attribute(75), self.attribute(76))
            if arch != (8, 0):
                raise RuntimeError(f"CUDA device {ordinal} is sm_{arch[0]}{arch[1]}, expected sm_80")
            self.resource(self, "cuCtxCreate_v2", "cuCtxDestroy_v2",
                          [HPtr, Uint, Int], 0, self.device)
            self.stream = self.resource(self, "cuStreamCreate", "cuStreamDestroy_v2",
                                        [HPtr, Uint], 1)
        except BaseException:
            self.close()
            raise

    def call(self, name, signature, *args):
        fn = getattr(self.lib, name)
        fn.argtypes = signature
        fn.restype = Int
        result = fn(*args)
        if result:
            reason = ct.c_char_p()
            self.lib.cuGetErrorName(Int(result), ct.byref(reason))
            raise RuntimeError(f"{name} failed with {result} ({reason.value!r})")

    def attribute(self, attribute):
        value = Int()
        self.call("cuDeviceGetAttribute", [IPtr, Int, Int],
                  ct.byref(value), attribute, self.device)
        return value.value

    def identity(self):
        version, uuid = Int(), (ct.c_ubyte * 16)()
        name = ct.create_string_buffer(256)
        self.call("cuDriverGetVersion", [IPtr], ct.byref(version))
        self.call("cuDeviceGetName", [Handle, Int, Int], name, len(name), self.device)
        self.call("cuDeviceGetUuid", [Handle, Int], uuid, self.device)
        return {"name": name.value.decode(), "uuid": bytes(uuid).hex(),
                "driver_api": version.value, "sms": self.attribute(16), "arch": "sm_80"}

    def resource(self, scope, create, destroy, signature, *args):
        value = Handle()
        self.call(create, signature, ct.byref(value), *args)
        scope.callback(self.call, destroy, [Handle], value)
        return value

    def module(self, path):
        # The W15 embedded PTX is JIT loaded on the same device as the candidate cubin.
        data = ct.create_string_buffer(path.read_bytes())
        return self.resource(self, "cuModuleLoadData", "cuModuleUnload", [HPtr, Handle], data)

    def function(self, module, name):
        handle = Handle()
        self.call("cuModuleGetFunction", [HPtr, Handle, ct.c_char_p],
                  ct.byref(handle), module, name.encode())
        return handle

    def resources(self, handle, threads):
        result = {}
        for name, attr in [("static_shared_bytes", 1), ("local_bytes_per_thread", 3),
                           ("registers_per_thread", 4), ("binary_version", 6)]:
            value = Int()
            self.call("cuFuncGetAttribute", [IPtr, Int, Handle], ct.byref(value), attr, handle)
            result[name] = value.value
        value = Int()
        self.call("cuOccupancyMaxActiveBlocksPerMultiprocessor",
                  [IPtr, Handle, Int, ct.c_size_t], ct.byref(value), handle, threads, 0)
        return dict(result, max_blocks_per_sm=value.value)

    def allocate(self, scope, size, source=None):
        value = Ptr()
        self.call("cuMemAlloc_v2", [ct.POINTER(Ptr), ct.c_size_t], ct.byref(value), size)
        scope.callback(self.call, "cuMemFree_v2", [Ptr], value)
        if source is not None:
            if source.nbytes != size or not source.flags.c_contiguous:
                raise ValueError("invalid host source for upload")
            self.call("cuMemcpyHtoD_v2", [Ptr, Handle, ct.c_size_t], value, source.ctypes.data, size)
        return value.value

    def read(self, ptr, size, dtype):
        out = np.empty(size, dtype=dtype)
        self.call("cuMemcpyDtoH_v2", [Handle, Ptr, ct.c_size_t], out.ctypes.data, ptr, out.nbytes)
        return out

    def fill(self, ptr, size, byte):
        self.call("cuMemsetD8Async", [Ptr, ct.c_ubyte, ct.c_size_t, Handle],
                  ptr, byte, size, self.stream)

    def sync(self):
        self.call("cuStreamSynchronize", [Handle], self.stream)

    def launch(self, function, grid, block, values):
        pointers = (Handle * len(values))(*(ct.addressof(v) for v in values))
        self.call("cuLaunchKernel", [Handle] + [Uint] * 7 + [Handle, Handle, Handle],
                  function, *grid, block, 1, 1, 0, self.stream, pointers, None)

    def event_span(self, scope, work):
        events = [self.resource(scope, "cuEventCreate", "cuEventDestroy_v2", [HPtr, Uint], 0)
                  for _ in range(2)]

        def recorded():
            self.call("cuEventRecordWithFlags", [Handle, Handle, Uint], events[0], self.stream, 1)
            work()
            self.call("cuEventRecordWithFlags", [Handle, Handle, Uint], events[1], self.stream, 1)

        def elapsed():
            value = ct.c_float()
            self.call("cuEventElapsedTime", [ct.POINTER(ct.c_float), Handle, Handle],
                      ct.byref(value), *events)
            return value.value

        return recorded, elapsed

    def timed_graph(self, scope, work):
        recorded, elapsed = self.event_span(scope, work)
        graph = Handle()
        self.call("cuStreamBeginCapture_v2", [Handle, Int], self.stream, 0)
        try:
            recorded()
        finally:
            self.call("cuStreamEndCapture", [Handle, HPtr], self.stream, ct.byref(graph))
            if graph:
                scope.callback(self.call, "cuGraphDestroy", [Handle], graph)
        executable = self.resource(scope, "cuGraphInstantiateWithFlags", "cuGraphExecDestroy",
                                   [HPtr, Handle, ct.c_uint64], graph, 0)
        self.call("cuGraphUpload", [Handle, Handle], executable, self.stream)
        self.sync()

        def sample():
            self.call("cuGraphLaunch", [Handle, Handle], executable, self.stream)
            self.sync()
            return elapsed()

        return sample
