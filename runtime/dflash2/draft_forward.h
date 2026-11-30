#pragma once
#include <torch/script.h>

#ifdef SM80_DFLASH2_GRAPHS
#include <ATen/core/CachingHostAllocator.h>
#include <ATen/cuda/CUDAContextLight.h>
#include <ATen/cuda/CUDAGraph.h>
#include <ATen/cuda/MemPool.h>
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <string_view>
#endif

namespace dflash2 {
struct DraftInputs {
    at::Tensor anchors, positions, keys, values, valid;

    at::Tensor forward(torch::jit::Module &module) const {
        return module.forward({anchors, positions, keys, values, valid}).toTensor();
    }
};

#ifdef SM80_DFLASH2_GRAPHS
// Each capture has its own stream, cuBLAS workspace, allocator pool and IO.
// The Rust worker serializes access and copies proposals to the host before its next job.
struct CaptureStream {
    cudaStream_t raw{};
    explicit CaptureStream() { C10_CUDA_CHECK(cudaStreamCreateWithFlags(&raw, cudaStreamNonBlocking)); }
    CaptureStream(const CaptureStream &) = delete;
    ~CaptureStream() {
        at::cuda::clearCublasWorkspacesForStream(raw);
        C10_CUDA_CHECK_WARN(cudaStreamDestroy(raw));
    }
};

inline bool graph_resource_error(const std::exception &e) {
    if (dynamic_cast<const c10::OutOfMemoryError *>(&e)) return true;
    if (auto cuda = dynamic_cast<const c10::AcceleratorError *>(&e)) {
        int code = cuda->get_error_code();
        return code == cudaErrorMemoryAllocation ||
               (code >= cudaErrorStreamCaptureUnsupported && code <= cudaErrorStreamCaptureWrongThread);
    }
    // TorchScript wraps ATen exceptions. Match CUDA's specific diagnostics,
    // including the symbolic code, rather than swallowing a forward error.
    std::string_view msg(e.what());
    return msg.find("CUDA out of memory") != msg.npos ||
           msg.find("CUDA error: out of memory") != msg.npos ||
           msg.find("cudaErrorMemoryAllocation") != msg.npos ||
           msg.find("cudaErrorStreamCapture") != msg.npos ||
           msg.find("operation not permitted when stream is capturing") != msg.npos ||
           msg.find("Current cudaStreamCaptureStatus: cudaStreamCaptureStatusActive") != msg.npos;
}

struct CapturedDraft {
    CaptureStream stream;
    DraftInputs inputs;
    at::Tensor output;
    std::unique_ptr<at::cuda::CUDAGraph> graph;

    void capture(torch::jit::Module &module) {
        auto device = inputs.keys.get_device();
        auto side = c10::cuda::getStreamFromExternal(stream.raw, device);
        // Only the first call for a bucket crosses streams. The caller packed the
        // static inputs and rings on its own current stream.
        c10::cuda::getCurrentCUDAStream(device).synchronize();
        c10::cuda::CUDAStreamGuard guard(side);
        try {
            for (int i = 0; i < 5; ++i) {
                auto warm = inputs.forward(module);
                TORCH_CHECK(warm.device() == inputs.keys.device() && warm.scalar_type() == at::kLong &&
                            warm.sizes() == at::IntArrayRef({8, 7}), "invalid DFlash2 graph proposal block");
            }
        } catch (...) {
            side.synchronize();
            throw;
        }
        side.synchronize();

        // PyTorch 2.13 ends allocator routing on invalidated capture, but its
        // CUDAGraph destructor releases pool references only after successful
        // end-capture. An independently owned pool makes both paths observable.
        at::cuda::MemPool pool;
        auto id = pool.id();
        // A partial but still valid capture must be endable without allocating
        // an executable graph on the recovery path.
        graph = std::make_unique<at::cuda::CUDAGraph>(true);
        bool ending = false;
        try {
            graph->capture_begin(id, cudaStreamCaptureModeThreadLocal);
            output = inputs.forward(module);
            ending = true;
            graph->capture_end();
            graph->instantiate();
        } catch (...) {
            auto original = std::current_exception();
            if (!ending) {
                cudaStreamCaptureStatus status{};
                C10_CUDA_CHECK(cudaStreamIsCapturing(stream.raw, &status));
                if (status != cudaStreamCaptureStatusNone) {
                    try {
                        graph->capture_end();
                    } catch (const c10::AcceleratorError &end_error) {
                        if (status != cudaStreamCaptureStatusInvalidated ||
                            end_error.get_error_code() != cudaErrorStreamCaptureInvalidated) throw;
                    }
                } else if (pool.use_count() > 1) {
                    // cudaStreamBeginCapture itself failed after both routes opened.
                    c10::cuda::CUDACachingAllocator::endAllocateToPool(device, id);
                    at::getHostAllocator(at::kCUDA)->end_allocate_to_pool(id);
                }
            }
            graph.reset();
            output = at::Tensor();
            if (pool.use_count() > 1) {
                c10::cuda::CUDACachingAllocator::releasePool(device, id);
                at::getHostAllocator(at::kCUDA)->release_pool(id);
            }
            side.synchronize();
            std::rethrow_exception(original);
        }
        side.synchronize();
    }
};

class DraftGraphs {
    static constexpr std::array<int64_t, 3> widths{128, 384, 896};
    std::array<std::unique_ptr<CapturedDraft>, widths.size()> entries;
    at::Device device{at::kCPU};

public:
    void enable(at::Device target) {
        const char *flag = std::getenv("SM80_DFLASH2_CUDA_GRAPHS");
        if (target.is_cuda() && flag && std::strcmp(flag, "1") == 0) {
            // Expandable segments can synchronize their original stream when
            // unmapped, even after this model has released its allocations.
            if (!c10::CachingAllocator::AcceleratorAllocatorConfig::use_expandable_segments() &&
                c10::cuda::CUDACachingAllocator::name() == "native" &&
                c10::cuda::CUDACachingAllocator::get()->isEnabled()) {
                device = target;
            } else {
                std::fprintf(stderr, "DFlash2 graphs require native caching with fixed segments; using eager\n");
            }
        }
    }

    ~DraftGraphs() {
        if (device.is_cuda()) {
            c10::cuda::CUDAGuard guard(device);
            entries = {};
        }
    }

    template<class Fill>
    at::Tensor try_forward(torch::jit::Module &module, int64_t lanes, int64_t length, Fill &&fill) {
        if (!device.is_cuda() || lanes != 8) return {};
        auto it = std::lower_bound(widths.begin(), widths.end(), length);
        if (it == widths.end()) return {};
        auto &entry = entries[it - widths.begin()];
        // Model load and append can leave another ordinal current in the caller.
        c10::cuda::CUDAGuard guard(device);
        try {
            if (!entry) entry = std::make_unique<CapturedDraft>();
            fill(entry->inputs, *it);
            const bool fresh = !entry->graph;
            if (fresh) entry->capture(module);
            entry->graph->replay();
            if (fresh) std::fprintf(stderr, "DFlash2 graph replay b=8 ctx=%lld\n", (long long)*it);
            return entry->output;
        } catch (const std::exception &e) {
            if (!graph_resource_error(e)) {
                entry.reset();
                throw;
            }
            // Earlier proposals completed their synchronous D2H. Release every
            // retained graph so that exact-width eager execution can reclaim space.
            entries = {};
            device = at::Device(at::kCPU);
            std::fprintf(stderr, "DFlash2 graphs disabled after ctx=%lld setup/replay: %.350s\n",
                         (long long)*it, e.what());
            return {};
        }
    }
};
#endif
} // namespace dflash2

