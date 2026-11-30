// CPU-only CUDA driver for the DFlash2 transfer and ring failure tests.
#include <cuda.h>
#include <algorithm>
#include <array>
#include <cassert>
#include <cstring>
#include <cstdio>
#include <map>
#include <string_view>
#include <thread>
#include <tuple>
#include <vector>

namespace {
CUcontext context(uintptr_t id) { return reinterpret_cast<CUcontext>(id); }
thread_local std::vector<CUcontext> frames{context(10), context(20)};
std::array<CUdeviceptr, 2> sources{};
std::string_view fault;
int pushes, pops, queries, copies, stream_fences, context_fences, retains;
std::thread::id submitter;
bool get_failed, restore_failed;
int displaced_fences;
using Queue = std::tuple<CUcontext, CUstream, std::thread::id>;
std::map<Queue, std::vector<char>> pending;

Queue queue(CUstream stream) {
    auto owner = uintptr_t(stream) > 2 ? context(fault == "foreign-stream" ? 21 : 11) : frames.back();
    return {owner, stream, stream == CU_STREAM_PER_THREAD ? std::this_thread::get_id() : std::thread::id{}};
}
}

extern "C" {
void configure_tap_fault(const char *name, CUdeviceptr left, CUdeviceptr right) {
    fault = name;
    sources = {left, right};
    pushes = pops = queries = copies = stream_fences = context_fences = 0;
    displaced_fences = 0;
    get_failed = restore_failed = false;
    submitter = std::this_thread::get_id();
}
int frame_depth() { return int(frames.size()); }
int context_id() { return frames.empty() ? 0 : int(uintptr_t(frames.back())); }
int retained_contexts() { return retains; }
void clear_caller_stack() { frames.clear(); }
void enqueue_test_work(CUstream stream, char kind) { pending[queue(stream)].push_back(kind); }
int outstanding(char kind) {
    int count = 0;
    for (const auto &[key, work] : pending) count += int(std::count(work.begin(), work.end(), kind));
    return count;
}
CUresult cuGetErrorString(CUresult, const char **out) { *out = "injected CUDA fault"; return CUDA_SUCCESS; }
CUresult cuDeviceGet(CUdevice *out, int device) { *out = device; return CUDA_SUCCESS; }
CUresult cuDevicePrimaryCtxRetain(CUcontext *out, CUdevice device) {
    *out = context(10 + device);
    ++retains;
    return CUDA_SUCCESS;
}
CUresult cuDevicePrimaryCtxRelease(CUdevice) {
    --retains;
    return fault == "release-error" ? CUDA_ERROR_INVALID_CONTEXT : CUDA_SUCCESS;
}
CUresult cuCtxGetCurrent(CUcontext *out) {
    if (fault == "final-get" && !get_failed && outstanding('r') > 0) {
        get_failed = true;
        return CUDA_ERROR_INVALID_CONTEXT;
    }
    *out = frames.empty() ? nullptr : frames.back();
    return CUDA_SUCCESS;
}
CUresult cuCtxPushCurrent(CUcontext ctx) {
    ++pushes;
    if ((fault == "copy-push" && pushes == 2) || (fault == "fence-push" && pushes == 3))
        return CUDA_ERROR_OUT_OF_MEMORY;
    frames.push_back(ctx);
    return CUDA_SUCCESS;
}
CUresult cuCtxPopCurrent(CUcontext *out) {
    ++pops;
    if ((fault == "copy-pop" && pops == 1) || (fault == "restore-pop" && pops == 2) || frames.empty())
        return CUDA_ERROR_INVALID_CONTEXT;
    *out = frames.back();
    frames.pop_back();
    return CUDA_SUCCESS;
}
CUresult cuCtxSetCurrent(CUcontext ctx) {
    if ((fault == "ptds-restore" || fault == "ptds-null-restore") && !restore_failed &&
        std::this_thread::get_id() == submitter && context_id() == 11 && ctx != context(11)) {
        restore_failed = true;
        return CUDA_ERROR_INVALID_CONTEXT;
    }
    if (!ctx) { if (!frames.empty()) frames.pop_back(); }
    else if (frames.empty()) frames.push_back(ctx);
    else frames.back() = ctx;
    return CUDA_SUCCESS;
}
CUresult cuStreamGetCtx(CUstream stream, CUcontext *out) {
    if (++queries == 2 && fault == "fence-query") return CUDA_ERROR_INVALID_HANDLE;
    *out = std::get<0>(queue(stream));
    return CUDA_SUCCESS;
}
CUresult cuStreamSynchronize(CUstream stream) {
    ++stream_fences;
    if ((fault == "sync-error" && stream_fences == 1) || (fault == "ring-sync" && stream_fences == 2) ||
        fault == "quarantine") return CUDA_ERROR_INVALID_HANDLE;
    pending.erase(queue(stream));
    return CUDA_SUCCESS;
}
CUresult cuCtxSynchronize() {
    if (++context_fences <= 2 && fault == "quarantine") return CUDA_ERROR_INVALID_HANDLE;
    if (context_id() == 21 && (fault == "ring-displaced-fence" || fault == "ring-permanent")) {
        if (++displaced_fences == 2)
            std::fprintf(stderr, "retained ring writes=%d on displaced context\n", outstanding('r'));
        if (displaced_fences <= 2 || fault == "ring-permanent") return CUDA_ERROR_INVALID_CONTEXT;
    }
    std::erase_if(pending, [](const auto &entry) { return std::get<0>(entry.first) == frames.back(); });
    return CUDA_SUCCESS;
}
CUresult cuPointerGetAttributes(unsigned n, CUpointer_attribute *attrs, void **values, CUdeviceptr ptr) {
    int rank = ptr == sources[0] ? 0 : ptr == sources[1] ? 1 : -1;
    for (unsigned i = 0; i < n; ++i) {
        switch (attrs[i]) {
        case CU_POINTER_ATTRIBUTE_CONTEXT: *static_cast<CUcontext *>(values[i]) = context(rank < 0 ? 11 : 20 + rank); break;
        case CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL: *static_cast<int *>(values[i]) = rank; break;
        case CU_POINTER_ATTRIBUTE_MEMORY_TYPE: *static_cast<CUmemorytype *>(values[i]) = CU_MEMORYTYPE_DEVICE; break;
        case CU_POINTER_ATTRIBUTE_RANGE_START_ADDR: *static_cast<CUdeviceptr *>(values[i]) = ptr; break;
        case CU_POINTER_ATTRIBUTE_RANGE_SIZE: *static_cast<size_t *>(values[i]) = 2 * 3 * 2560 * 2; break;
        default: return CUDA_ERROR_INVALID_VALUE;
        }
    }
    return CUDA_SUCCESS;
}
CUresult cuDeviceCanAccessPeer(int *out, CUdevice, CUdevice) { *out = 1; return CUDA_SUCCESS; }
CUresult cuCtxEnablePeerAccess(CUcontext, unsigned) { return CUDA_SUCCESS; }
CUresult cuStreamWaitEvent(CUstream, CUevent, unsigned) { return CUDA_SUCCESS; }
CUresult cuMemcpy3DPeerAsync(const CUDA_MEMCPY3D_PEER *copy, CUstream stream) {
    if (++copies == 3 && fault == "partial-copy") return CUDA_ERROR_INVALID_VALUE;
    for (size_t y = 0; y < copy->Height; ++y)
        std::memcpy(reinterpret_cast<void *>(copy->dstDevice + (copy->dstY+y)*copy->dstPitch + copy->dstXInBytes),
                    reinterpret_cast<const void *>(copy->srcDevice + (copy->srcY+y)*copy->srcPitch), copy->WidthInBytes);
    pending[queue(stream)].push_back('s');
    return CUDA_SUCCESS;
}
}
