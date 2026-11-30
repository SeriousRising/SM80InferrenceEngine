// The scripted module evaluates its existing ATen reference on CPU. Register
// the schema there as well so that libtorch can deserialize the CUDA branch.
#include <torch/library.h>

TORCH_LIBRARY(sm80_dflash2, m) {
    m.def("gconv2(Tensor x, Tensor delta, Tensor base, int group) -> Tensor");
}

#ifdef SM80_GCONV_CUDA
#include <ATen/DeviceAccelerator.h>
#include <ATen/DynamicLibrary.h>
#include <ATen/ops/empty.h>
#include <c10/core/DeviceGuard.h>
#include <cuda.h>
#include <bit>
#include <limits>
#include "gconv2_ptx.h"

namespace {
// A CUlibrary kernel can be launched in any context. Resolve the driver on
// first CUDA use so CPU export needs neither a driver nor a visible device.
struct GconvKernel {
    at::DynamicLibrary driver{"libcuda.so.1"};
    template<typename T> T symbol(const char *name) {
        return reinterpret_cast<T>(driver.sym(name));
    }
    decltype(&cuGetErrorString) error_string = symbol<decltype(&cuGetErrorString)>("cuGetErrorString");
    decltype(&cuLibraryUnload) unload = symbol<decltype(&cuLibraryUnload)>("cuLibraryUnload");
    decltype(&cuLaunchKernel) launch = symbol<decltype(&cuLaunchKernel)>("cuLaunchKernel");
    CUlibrary library{};
    CUkernel kernel{};

    void check(CUresult status, const char *call) const {
        if (status != CUDA_SUCCESS) {
            const char *description = nullptr;
            error_string(status, &description);
            throw c10::AcceleratorError({__func__, __FILE__, __LINE__}, int(status),
                c10::str("DFlash2 gconv2 ", call, " failed (", int(status), "): ",
                         description ? description : "unknown CUDA driver error"));
        }
    }

    GconvKernel() {
        auto load = symbol<decltype(&cuLibraryLoadData)>("cuLibraryLoadData");
        auto find = symbol<decltype(&cuLibraryGetKernel)>("cuLibraryGetKernel");
        check(load(&library, gconv2_ptx, nullptr, nullptr, 0, nullptr, nullptr, 0), "cuLibraryLoadData");
        auto status = find(&kernel, library, "dflash2_gconv2");
        if (status != CUDA_SUCCESS) {
            unload(library);
            check(status, "cuLibraryGetKernel");
        }
    }
    ~GconvKernel() { unload(library); }
};

at::Tensor gconv2_cuda(const at::Tensor &x, const at::Tensor &delta, const at::Tensor &base, int64_t group) {
    TORCH_CHECK(x.is_cuda() && delta.device() == x.device() && base.device() == x.device(),
                "DFlash2 gconv2 requires all inputs on the same CUDA device");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16 && delta.scalar_type() == at::kBFloat16 &&
                base.scalar_type() == at::kBFloat16, "DFlash2 gconv2 requires BF16 inputs");
    TORCH_CHECK(x.dim() == 3 && delta.dim() == 4 && base.dim() == 2,
                "DFlash2 gconv2 requires x[B,S,H], delta[B,S,2,H/group] and base[2,H]");
    auto b = x.size(0), s = x.size(1), h = x.size(2);
    TORCH_CHECK(group > 0 && std::has_single_bit(uint64_t(group)) && h % group == 0,
                "DFlash2 gconv2 requires a power-of-two group dividing the hidden width");
    TORCH_CHECK(delta.size(0) == b && delta.size(1) == s && delta.size(2) == 2 &&
                delta.size(3) == h / group && base.size(0) == 2 && base.size(1) == h,
                "invalid DFlash2 gconv2 coefficient shape");
    TORCH_CHECK(x.is_contiguous() && base.is_contiguous() && delta.layout() == at::kStrided &&
                delta.stride(3) == 1 && !x.is_neg() && !base.is_neg() && !delta.is_neg(),
                "DFlash2 gconv2 requires contiguous x and base, dense delta groups, and resolved signs");
    TORCH_CHECK(b <= 65535 && s <= 65535 && h <= std::numeric_limits<int32_t>::max(),
                "DFlash2 gconv2 input exceeds CUDA grid limits");
    const c10::DeviceGuard guard(x.device());
    auto out = at::empty(x.sizes(), x.options());
    if (out.numel() == 0) return out;

    static const GconvKernel code;
    auto stream = static_cast<CUstream>(at::accelerator::getCurrentStream(x.get_device()).native_handle());
    auto xp = x.const_data_ptr(), dp = delta.const_data_ptr(), wp = base.const_data_ptr();
    auto yp = out.mutable_data_ptr();
    auto hidden = uint32_t(h), shift = uint32_t(std::countr_zero(uint64_t(group)));
    auto db = delta.stride(0), ds = delta.stride(1), dt = delta.stride(2);
    void *args[] = {&xp, &dp, &wp, &yp, &hidden, &shift, &db, &ds, &dt};
    constexpr uint32_t threads = 128;
    code.check(code.launch(reinterpret_cast<CUfunction>(code.kernel),
                           (hidden + threads - 1) / threads, s, b, threads, 1, 1,
                           0, stream, args, nullptr), "cuLaunchKernel");
    return out;
}
} // namespace

TORCH_LIBRARY_IMPL(sm80_dflash2, CUDA, m) {
    m.impl("gconv2", TORCH_FN(gconv2_cuda));
}
#endif
