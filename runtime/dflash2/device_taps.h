#pragma once
#include <cstdint>

namespace dflash2 {
// Source offset includes rejected rows. Destination contains only retained,
// committed rows in the same order as the projection's position tensor.
struct TapRange { int64_t source, destination, count; };
}

#ifdef SM80_DFLASH2_DEVICE_TAPS
#include <ATen/DeviceAccelerator.h>
#include <ATen/DynamicLibrary.h>
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace dflash2 {
constexpr int64_t tap_width = 2560, tap_layers = 5;

struct TapMatrix {
    uint64_t data;
    uintptr_t context, ready_event;
    int64_t rows, first_tap, tap_count;
};

template<class Work, class Cleanup> void with_cleanup(Work work, Cleanup cleanup) {
    try {
        work();
    } catch (...) {
        cleanup();
        throw;
    }
    cleanup();
}

// Resolve the driver only on device append. The same DSO can export a model
// or use the old host ABI with no CUDA driver installed.
struct TapDriver {
    at::DynamicLibrary library{"libcuda.so.1"};
    template<class T> T symbol(const char *name) { return reinterpret_cast<T>(library.sym(name)); }
    decltype(&cuGetErrorString) error_string = symbol<decltype(error_string)>("cuGetErrorString");
    decltype(&cuDeviceGet) device_get = symbol<decltype(device_get)>("cuDeviceGet");
    decltype(&cuDevicePrimaryCtxRetain) retain = symbol<decltype(retain)>("cuDevicePrimaryCtxRetain");
    decltype(&cuDevicePrimaryCtxRelease) release = symbol<decltype(release)>("cuDevicePrimaryCtxRelease_v2");
    decltype(&cuCtxPushCurrent) push = symbol<decltype(push)>("cuCtxPushCurrent_v2");
    decltype(&cuCtxPopCurrent) pop = symbol<decltype(pop)>("cuCtxPopCurrent_v2");
    decltype(&cuCtxGetCurrent) get = symbol<decltype(get)>("cuCtxGetCurrent");
    decltype(&cuCtxSetCurrent) set = symbol<decltype(set)>("cuCtxSetCurrent");
    decltype(&cuStreamGetCtx) stream_context = symbol<decltype(stream_context)>("cuStreamGetCtx");
    decltype(&cuPointerGetAttributes) attributes = symbol<decltype(attributes)>("cuPointerGetAttributes");
    decltype(&cuDeviceCanAccessPeer) can_peer = symbol<decltype(can_peer)>("cuDeviceCanAccessPeer");
    decltype(&cuCtxEnablePeerAccess) enable_peer = symbol<decltype(enable_peer)>("cuCtxEnablePeerAccess");
    decltype(&cuStreamWaitEvent) wait = symbol<decltype(wait)>("cuStreamWaitEvent");
    decltype(&cuMemcpy3DPeerAsync) copy_peer = symbol<decltype(copy_peer)>("cuMemcpy3DPeerAsync");
    decltype(&cuStreamSynchronize) sync = symbol<decltype(sync)>("cuStreamSynchronize");

    void check(CUresult status, const char *operation) const {
        if (status != CUDA_SUCCESS) {
            const char *description = nullptr;
            error_string(status, &description);
            throw std::runtime_error(std::string("DFlash2 device taps ") + operation + " failed (" +
                                     std::to_string(int(status)) + "): " + (description ? description : "unknown"));
        }
    }

    CUcontext current() const {
        CUcontext context{};
        check(get(&context), "cuCtxGetCurrent");
        return context;
    }

    // CUDA runtime device guards can replace the top driver frame. Check
    // what the caller actually gets back, including a null or private context.
    void restore_frame(CUcontext caller, CUcontext expected_top, int ordinal) const {
        CUcontext popped{};
        auto status = pop(&popped);
        auto restored = current();
        if (restored != caller) check(set(caller), "cuCtxSetCurrent restoring caller");
        TORCH_CHECK(status == CUDA_SUCCESS && restored == caller && (!expected_top || popped == expected_top),
                    "DFlash2 context restore on device ", ordinal, " status=", int(status),
                    " caller=", caller, " restored=", restored, " popped=", popped, " expected_top=", expected_top);
    }

    template<class Work>
    void on_stream(CUcontext primary, CUdevice ordinal, CUstream stream, Work work) const {
        auto caller = current();
        check(push(primary), "cuCtxPushCurrent for transfer");
        with_cleanup([&] {
            if (stream) {
                CUcontext owner{};
                check(stream_context(stream, &owner), "cuStreamGetCtx");
                TORCH_CHECK(owner == primary, "DFlash2 stream belongs to ", owner, " expected ", primary);
            }
            work();
        }, [&] { restore_frame(caller, primary, ordinal); });
    }

    void validate_source(const TapMatrix &m, size_t bytes, CUdevice device) const {
        CUcontext owner{};
        CUdevice source_device = -1;
        CUmemorytype memory{};
        CUdeviceptr base{};
        size_t size = 0;
        CUpointer_attribute names[]{CU_POINTER_ATTRIBUTE_CONTEXT, CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL,
            CU_POINTER_ATTRIBUTE_MEMORY_TYPE, CU_POINTER_ATTRIBUTE_RANGE_START_ADDR, CU_POINTER_ATTRIBUTE_RANGE_SIZE};
        void *values[]{&owner, &source_device, &memory, &base, &size};
        check(attributes(5, names, values, m.data), "cuPointerGetAttributes");
        TORCH_CHECK(owner && owner == reinterpret_cast<CUcontext>(m.context) && memory == CU_MEMORYTYPE_DEVICE &&
                    base == m.data && bytes <= size, "invalid DFlash2 source allocation, context or size");
        if (device != source_device) {
            int supported = 0;
            check(can_peer(&supported, device, source_device), "cuDeviceCanAccessPeer");
            TORCH_CHECK(supported, "DFlash2 device taps require direct peer access between GPUs ",
                        device, " and ", source_device, "; use host tap mode on this topology");
            // This is the primary -> target direction. The driver releases
            // the mapping when either context dies; no peer handle is cached.
            auto status = enable_peer(owner, 0);
            if (status != CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED) check(status, "cuCtxEnablePeerAccess");
        }
    }

    void copy(const TapMatrix *matrices, int64_t ranks, const std::vector<TapRange> &ranges,
              int64_t rows, int64_t kept, CUdevice device, CUcontext primary,
              CUstream stream, CUdeviceptr destination) const {
        int64_t next_tap = 0;
        constexpr size_t tap_bytes = tap_width * sizeof(uint16_t);
        CUcontext destination_context{};
        CUpointer_attribute attribute = CU_POINTER_ATTRIBUTE_CONTEXT;
        void *output = &destination_context;
        check(attributes(1, &attribute, &output, destination), "cuPointerGetAttributes for destination");
        TORCH_CHECK(destination_context == primary, "DFlash2 bridge scratch belongs to ", destination_context,
                    " expected ", primary, " on device ", device);
        for (int64_t i = 0; i < ranks; ++i) {
            const auto &m = matrices[i];
            TORCH_CHECK(m.rows == rows && m.first_tap == next_tap && m.tap_count > 0 &&
                        m.tap_count <= tap_layers - next_tap && m.ready_event,
                        "invalid DFlash2 rank tap rows, event or layer coverage");
            size_t pitch = m.tap_count * tap_bytes;
            TORCH_CHECK(uint64_t(rows) <= std::numeric_limits<size_t>::max() / pitch, "DFlash2 tap size overflow");
            validate_source(m, rows * pitch, device);
            check(wait(stream, reinterpret_cast<CUevent>(m.ready_event), 0), "cuStreamWaitEvent");
            CUDA_MEMCPY3D_PEER transfer{};
            transfer.srcMemoryType = transfer.dstMemoryType = CU_MEMORYTYPE_DEVICE;
            transfer.srcContext = reinterpret_cast<CUcontext>(m.context);
            transfer.srcDevice = m.data;
            transfer.srcPitch = transfer.WidthInBytes = pitch;
            transfer.srcHeight = rows;
            transfer.dstContext = primary;
            transfer.dstDevice = destination;
            transfer.dstPitch = tap_layers * tap_bytes;
            transfer.dstXInBytes = next_tap * tap_bytes;
            transfer.dstHeight = kept;
            transfer.Depth = 1;
            for (const auto &r : ranges) {
                transfer.srcY = r.source;
                transfer.dstY = r.destination;
                transfer.Height = r.count;
                check(copy_peer(&transfer, stream), "cuMemcpy3DPeerAsync");
            }
            next_tap += m.tap_count;
        }
        TORCH_CHECK(next_tap == tap_layers, "incomplete DFlash2 tap matrices");
    }
};

template<class Work> void with_primary(int ordinal, Work work) {
    static const TapDriver cuda;
    CUdevice device;
    CUcontext primary;
    cuda.check(cuda.device_get(&device, ordinal), "cuDeviceGet");
    cuda.check(cuda.retain(&primary, device), "cuDevicePrimaryCtxRetain");
    with_cleanup([&] {
        auto caller = cuda.current();
        c10::DeviceIndex previous = -1;
        // GetDevice can initialize the runtime on a previously unbound thread.
        with_cleanup([&] { C10_CUDA_CHECK(c10::cuda::GetDevice(&previous)); }, [&] {
            if (cuda.current() != caller) cuda.check(cuda.set(caller), "cuCtxSetCurrent after GetDevice");
        });
        cuda.check(cuda.push(primary), "cuCtxPushCurrent");
        with_cleanup([&] {
            // A driver push does not clear libtorch's deferred CUDA device.
            // Force its logical device before any tensor allocation or BLAS call.
            C10_CUDA_CHECK(c10::cuda::SetDevice(c10::DeviceIndex(ordinal), /*force=*/true));
            auto active = cuda.current();
            TORCH_CHECK(active == primary, "DFlash2 set device ", ordinal, " selected ", active,
                        " expected primary ", primary, " from caller ", caller, " device ", int(previous));
            work(cuda, device, primary);
        }, [&] {
            // Restore libtorch's device inside our frame. That restore may
            // itself replace the active primary. The frame below is the caller's.
            with_cleanup([&] {
                if (std::getenv("SM80_DFLASH2_CONTEXT_TRACE"))
                    std::fprintf(stderr, "DFlash2 context: entry=%p previous_device=%d primary=%p model_device=%d after_project=%p\n",
                                 static_cast<void *>(caller), int(previous), static_cast<void *>(primary), ordinal,
                                 static_cast<void *>(cuda.current()));
                C10_CUDA_CHECK(c10::cuda::MaybeSetDevice(previous));
            }, [&] { cuda.restore_frame(caller, nullptr, ordinal); });
        });
    }, [&] { cuda.check(cuda.release(device), "cuDevicePrimaryCtxRelease"); });
}
}
#endif
