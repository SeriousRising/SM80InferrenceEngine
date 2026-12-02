// Expose intermediate words from the frozen ordinary ordered arithmetic on a
// zero-prefix, dense causal ticket. The production host entry checks the final
// output separately. Optional upstream scores/probabilities isolate each stage.
#include "../hy4_mla_cuda/fidelity.cuh"
#include <vector>

using namespace fidelity;

extern "C" void trace_ordered(int rows, int heads,
        const bits* q, const bits* kv, const bits* expanded, const float* sinks,
        const bits* gate, const bits* upstream_scaled, const bits* upstream_probability,
        bits* scaled, bits* probability, bits* ungated, bits* sigmoid, bits* gated) {
#pragma omp parallel for collapse(2)
    for (int row = 0; row < rows; ++row) for (int head = 0; head < heads; ++head) {
        size_t index = size_t(row) * heads + head;
        const bits* query = q + index * 256;
        const bits* values = expanded + head * 448;
        const bits* g = gate + index * 256;
        std::vector<float> s(row + 1);
        for (int key = 0; key <= row; ++key) {
            bits word = bf(logit(query, kv + size_t(key) * 576,
                                 values + size_t(key) * heads * 448));
            size_t slot = index * rows + key;
            scaled[slot] = word;
            s[key] = fp(upstream_scaled ? upstream_scaled[slot] : word);
        }
        probabilities(s.data(), row + 1, sinks[head]);
        for (int key = 0; key <= row; ++key) {
            size_t slot = index * rows + key;
            probability[slot] = bf(s[key]);
            if (upstream_probability) s[key] = fp(upstream_probability[slot]);
        }
        for (int d = 0; d < 256; ++d) {
            size_t dst = index * 256 + d;
            ungated[dst] = value(s.data(), values, row + 1, heads, d, nullptr);
            sigmoid[dst] = bf(1.f / add(1.f, expf(-fp(g[d]))));
            gated[dst] = value(s.data(), values, row + 1, heads, d, g);
        }
    }
}
