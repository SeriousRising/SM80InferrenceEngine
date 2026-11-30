// Compiled by test_dflash2_native_faults.py with the instrumented production
// bridge, real CPU TorchScript project/forward and a fault-injecting driver.
#include <array>
#include <cassert>
#include <iostream>
#include <string_view>
#include <thread>
#include "instrumented.cpp"

extern "C" void configure_tap_fault(const char *, CUdeviceptr, CUdeviceptr), enqueue_test_work(CUstream, char);
extern "C" void clear_caller_stack();
extern "C" int frame_depth(), context_id(), retained_contexts(), outstanding(char);

namespace {
const auto submitter = std::this_thread::get_id();
CUstream expected_stream{};
std::string_view scenario;
}
void after_test_projection() {
    if (std::this_thread::get_id() == submitter) return;
    assert(outstanding('u') == 0);
    if (scenario == "same-ordinal-private")
        cuCtxSetCurrent(reinterpret_cast<CUcontext>(21));
    if (scenario == "stream-project") {
        auto side = c10::cuda::getStreamFromExternal(reinterpret_cast<CUstream>(0x200), 1);
        c10::cuda::setCurrentCUDAStream(side);
        enqueue_test_work(side.stream(), 'p');
    }
}
void before_test_ring(int64_t lane) {
    assert(outstanding('p') == 0);
    if (std::this_thread::get_id() != submitter && lane == 1 && scenario == "partial-ring")
        throw std::runtime_error("injected partial ring write");
}
void record_test_ring() {
    if (std::this_thread::get_id() == submitter) return; // legacy CPU append
    assert(c10::cuda::getCurrentCUDAStream(1).stream() == expected_stream);
    if (scenario == "ring-private" || scenario == "ring-displaced-fence" || scenario == "ring-permanent")
        cuCtxSetCurrent(reinterpret_cast<CUcontext>(21));
    else assert(context_id() == 11);
    enqueue_test_work(expected_stream, 'r');
}

namespace c10::cuda {
thread_local c10::StreamId selected_stream = 0;
CUDAStream getStreamFromExternal(cudaStream_t handle, DeviceIndex ordinal) {
    return CUDAStream(CUDAStream::UNCHECKED, c10::Stream(c10::Stream::UNSAFE, c10::Device(c10::kCUDA, ordinal),
                                                         c10::StreamId(uintptr_t(handle))));
}
CUDAStream getCurrentCUDAStream(DeviceIndex ordinal) {
    return getStreamFromExternal(reinterpret_cast<cudaStream_t>(selected_stream), ordinal);
}
void setCurrentCUDAStream(CUDAStream s) { selected_stream = s.id(); }
cudaStream_t CUDAStream::stream() const { return reinterpret_cast<cudaStream_t>(id()); }
void c10_cuda_check_implementation(int32_t error, const char *, const char *, uint32_t, bool) {
    if (error) throw std::runtime_error("injected runtime error");
}
cudaError_t SetDevice(DeviceIndex ordinal, bool) {
    cuCtxSetCurrent(reinterpret_cast<CUcontext>(uintptr_t(10 + ordinal)));
    return cudaSuccess;
}
}

int main(int argc, char **argv) {
    assert(argc == 3);
    std::string_view test = argv[1];
    if (test == "ptds-null-restore") clear_caller_stack();
    int initial_depth = frame_depth(), initial_context = context_id();
    expected_stream = reinterpret_cast<CUstream>(std::stoul(argv[2]));
    c10::cuda::setCurrentCUDAStream(c10::cuda::getStreamFromExternal(expected_stream, 1));
    void *handle = nullptr;
    assert(!sm80_dflash2_open("fixture.pt", -1, 3, &handle));
    auto *model = static_cast<Model *>(handle);
    std::vector<at::BFloat16> left(2 * 3 * 2560), right(2 * 2 * 2560);
    std::array<dflash2::TapMatrix, 2> matrices{{
        {uintptr_t(left.data()), 20, 30, 2, 0, 3}, {uintptr_t(right.data()), 21, 31, 2, 3, 2}}};
    int64_t physical[]{1, 1};
    auto configure = [&](const char *name) {
        scenario = name;
        configure_tap_fault(name, uintptr_t(left.data()), uintptr_t(right.data()));
    };
    auto append = [&](int64_t position, int value) {
        Span spans[]{{0, position, 1}, {1, position, 1}};
        std::fill_n(left.begin(), 3 * 2560, at::BFloat16(value));
        std::fill(left.begin() + 3 * 2560, left.end(), at::BFloat16(value + 1));
        return sm80_dflash2_append_device_v1(model, spans, 2, physical, matrices.data(), 2);
    };
    auto draft = [&](int64_t position, int value) {
        Span spans[]{{0, position, 1}, {1, position, 1}};
        int32_t ids[14];
        assert(!sm80_dflash2_draft(model, spans, 2, ids));
        for (int lane = 0; lane < 2; ++lane)
            for (int token = 0; token < 7; ++token)
                assert(ids[7 * lane + token] == value + lane + position + token + 1);
    };

    configure("ordinary");
    assert(!append(0, 10));
    draft(1, 10);
    configure(argv[1]);
    if (expected_stream == CU_STREAM_PER_THREAD) {
        assert(cuCtxPushCurrent(reinterpret_cast<CUcontext>(11)) == CUDA_SUCCESS);
        enqueue_test_work(expected_stream, 'u');
        CUcontext popped{};
        assert(cuCtxPopCurrent(&popped) == CUDA_SUCCESS);
    }
    auto error = append(1, test == "project-error" ? 99 : 21);
    bool success = test == "ordinary" || test == "fence-push" || test == "same-ordinal-private" || test == "stream-project";
    bool poisoned = test == "partial-ring" || test == "release-error" || test == "restore-pop" ||
                    test == "ring-sync" || test == "ring-private" || test == "final-get" || test == "ring-displaced-fence";
    int expected_position = success ? 2 : poisoned ? -1 : 1;
    assert((error == nullptr) == success);
    assert(model->slot(0).position == expected_position && model->slot(1).position == expected_position);
    assert(frame_depth() == initial_depth && context_id() == initial_context && retained_contexts() == 0);
    assert(outstanding('s') == 0 && outstanding('r') == 0 && outstanding('p') == 0 && outstanding('u') == 0);

    configure("ordinary");
    if (success) draft(2, 21);
    else {
        if (!poisoned) draft(1, 10);
        else {
            Span stale[]{{0, 2, 1}, {1, 2, 1}};
            int32_t ids[14];
            assert(sm80_dflash2_draft(model, stale, 2, ids));
        }
        assert(!sm80_dflash2_reset(model, 0));
        assert(!sm80_dflash2_reset(model, 1));
        std::vector<at::BFloat16> host(2 * 12800, at::BFloat16(36));
        std::fill(host.begin() + 12800, host.end(), at::BFloat16(37));
        Span rows[]{{0, 0, 1}, {1, 0, 1}};
        assert(!sm80_dflash2_append(model, rows, 2, reinterpret_cast<const uint16_t *>(host.data()), 2));
        draft(1, 36);
    }
    assert(model->slot(2).position == 0);
    sm80_dflash2_close(model);
    std::cout << test << " stream=" << uintptr_t(expected_stream) << " positions=" << expected_position
              << " pending source reads=0, ring writes=0, caller stack intact\n";
}
