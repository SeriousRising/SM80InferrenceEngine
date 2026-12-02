#include <cuda_runtime.h>

#include "format.h"

using namespace pp_pack;

namespace {
constexpr unsigned warp_mask = 0xffffffff;

__device__ unsigned inclusive_escapes(unsigned count, unsigned lane) {
#pragma unroll
    for (int delta = 1; delta < 32; delta *= 2) {
        const unsigned left = __shfl_up_sync(warp_mask, count, delta);
        if (lane >= delta)
            count += left;
    }
    return count;
}

__device__ unsigned warp_lane() { return threadIdx.x & 31; }
__device__ unsigned tile_index() { return 4 * blockIdx.x + (threadIdx.x >> 5); }
}

extern "C" __global__ __launch_bounds__(128) void hy4_pp_pack(
    const uint2* __restrict__ words, uint8_t* __restrict__ packed,
    unsigned tiles, unsigned* __restrict__ raw_required) {
    const unsigned tile = tile_index();
    if (tile >= tiles)
        return;
    const unsigned lane = warp_lane();
    const auto raw = words[tile * 32 + lane];
    const uint16_t word[4] = {uint16_t(raw.x), uint16_t(raw.x >> 16),
                             uint16_t(raw.y), uint16_t(raw.y >> 16)};
    unsigned local_max = 0;
#pragma unroll
    for (unsigned j = 0; j < 4; ++j)
        local_max = max(local_max, finite_exponent(word[j]));
    const unsigned base = base_for(__reduce_max_sync(warp_mask, local_max));

    unsigned codes = 0;
    unsigned sm = 0;
    unsigned local_count = 0;
#pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
        const unsigned code = code_for(exponent(word[j]), base);
        local_count += code == 15;
        codes |= code << (4 * j);
        sm |= unsigned(sign_mantissa(word[j])) << (8 * j);
    }
    const unsigned count = __reduce_add_sync(warp_mask, local_count);
    if (count > max_escapes) {
        if (lane == 0)
            atomicOr(raw_required, 1);
        return;
    }

    auto* out = packed + tile * packed_tile_bytes;
    reinterpret_cast<uint32_t*>(out)[lane] = sm;
    reinterpret_cast<uint16_t*>(out + nibble_offset)[lane] = codes;
    if (lane == 0)
        out[base_offset] = base;
    if (lane >= count && lane < max_escapes)
        out[escape_offset + lane] = 0;
    if (count != 0) {
        unsigned index = inclusive_escapes(local_count, lane) - local_count;
#pragma unroll
        for (unsigned j = 0; j < 4; ++j)
            if (((codes >> (4 * j)) & 15) == 15)
                out[escape_offset + index++] = exponent(word[j]);
    }
}

extern "C" __global__ __launch_bounds__(128) void hy4_pp_unpack(
    const uint8_t* __restrict__ packed, uint2* __restrict__ words,
    unsigned tiles) {
    const unsigned tile = tile_index();
    if (tile >= tiles)
        return;
    const unsigned lane = warp_lane();
    const auto* in = packed + tile * packed_tile_bytes;
    const unsigned sm = reinterpret_cast<const uint32_t*>(in)[lane];
    const unsigned codes = reinterpret_cast<const uint16_t*>(in + nibble_offset)[lane];
    const unsigned base = in[base_offset];
    unsigned local_count = 0;
#pragma unroll
    for (unsigned j = 0; j < 4; ++j)
        local_count += ((codes >> (4 * j)) & 15) == 15;
    const unsigned count = __reduce_add_sync(warp_mask, local_count);
    if (count > max_escapes)
        return;
    unsigned index = count == 0 ? 0 : inclusive_escapes(local_count, lane) - local_count;
    unsigned word[4];
#pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
        const unsigned code = (codes >> (4 * j)) & 15;
        unsigned e = base + code;
        if (code == 15)
            e = in[escape_offset + index++];
        word[j] = restore((sm >> (8 * j)) & 255, e);
    }
    words[tile * 32 + lane] = make_uint2(word[0] | (word[1] << 16), word[2] | (word[3] << 16));
}
