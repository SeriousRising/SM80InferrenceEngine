// SPDX-License-Identifier: Apache-2.0
// CPU twin of the device arithmetic for trained-case qualification without a GPU.
#include "fidelity_router.cuh"
namespace r = hy4_fidelity_router;

extern "C" void hy4_router_cpu(const uint16_t* input, const uint16_t* gate, const float* bias,
                               int rows, float* logits, int* ids, float* weights) {
  const int mode = rows == 1 ? r::singleton : rows <= 3 ? r::small : r::panels;
  for (int m = 0; m < rows; ++m) {
    int order[r::experts];
    float probs[r::experts], biased[r::experts];
    for (int e = 0; e < r::experts; ++e) {
      const auto term = [&](int k) {
        return r::mul(r::bits(uint32_t(input[m * r::width + k]) << 16),
                      r::bits(uint32_t(gate[e * r::width + k]) << 16));
      };
      float sum = 0.f;
      if (mode == r::panels) {
        for (int lane = 0; lane < r::width / r::panel; ++lane)
          sum = r::add(sum, r::partial(term, mode, lane));
      } else {
        float lane[4];
        for (int i = 0; i < 4; ++i) lane[i] = r::partial(term, mode, i);
        sum = r::add(r::add(lane[0], lane[2]), r::add(lane[1], lane[3]));
      }
      logits[m * r::experts + e] = sum;
      order[e] = e;
      probs[e] = r::sigmoid(sum);
      biased[e] = r::add(probs[e], bias[e]);
    }
    r::finish(order, biased, probs, ids + m * r::top, weights + m * r::top);
  }
}

extern "C" void hy4_route_logits_cpu(const float* logits, const float* bias,
                                     int* positional_ids, int* sorted_ids, float* weights) {
  int order[r::experts];
  float probs[r::experts], biased[r::experts];
  for (int e = 0; e < r::experts; ++e) {
    order[e] = e;
    probs[e] = r::sigmoid(logits[e]);
    biased[e] = r::add(probs[e], bias[e]);
  }
  r::finish(order, biased, probs, sorted_ids, weights);
  for (int i = 0; i < r::top; ++i) positional_ids[i] = order[i];
}
