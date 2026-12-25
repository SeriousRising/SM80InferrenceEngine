// SPDX-License-Identifier: Apache-2.0
// Ported from vLLM a5a30471ff2bb7f0824f2da10e358af98d304472,
// csrc/libtorch_stable/quantization/marlin/marlin_dtypes.cuh.
#ifndef _data_types_cuh
#define _data_types_cuh
#include "marlin_moe_common.cuh"
#include "scalar_type.hpp"
#include <cuda_bf16.h>

#ifndef MARLIN_NAMESPACE_NAME
  #define MARLIN_NAMESPACE_NAME marlin
#endif

namespace MARLIN_NAMESPACE_NAME {

template <long scalar_type_id>
class MarlinScalarType {};

template <>
class MarlinScalarType<vllm::kBFloat16.id()> {
 public:
  // Matrix fragments for tensor core instructions; their precise layout is
  // documented here:
  // https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#matrix-fragments-for-mma-m16n8k16-with-floating-point-type
  using FragA = Vec<nv_bfloat162, 4>;
  using FragB = Vec<nv_bfloat162, 2>;
  using FragC = Vec<float, 4>;
  using FragS = Vec<nv_bfloat162, 1>;

  static __device__ float inline num2float(const nv_bfloat16 x) {
    return __bfloat162float(x);
  }

  static __device__ nv_bfloat162 inline num2num2(const nv_bfloat16 x) {
    return __bfloat162bfloat162(x);
  }

  static __device__ nv_bfloat162 inline nums2num2(const nv_bfloat16 x1,
                                                  const nv_bfloat16 x2) {
    return __halves2bfloat162(x1, x2);
  }

  static __host__ __device__ nv_bfloat16 inline float2num(const float x) {
    return __float2bfloat16(x);
  }
};

using Bf16 = MarlinScalarType<vllm::kBFloat16.id()>;
using FragA = Bf16::FragA;
using FragB = Bf16::FragB;
using FragC = Bf16::FragC;
using FragS = Bf16::FragS;

}  // namespace MARLIN_NAMESPACE_NAME

#endif
