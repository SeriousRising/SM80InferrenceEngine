// Python's normal CUDA device getter performs lazy initialization. Call the
// pinned public c10 API directly to observe a deferred device before model load.
#include <c10/cuda/CUDAFunctions.h>

extern "C" int sm80_test_c10_device(int *ordinal) {
    c10::DeviceIndex index = -1;
    auto status = c10::cuda::GetDevice(&index);
    *ordinal = index;
    return int(status);
}
extern "C" int sm80_test_c10_maybe_set_device(int ordinal) {
    return int(c10::cuda::MaybeSetDevice(c10::DeviceIndex(ordinal)));
}
