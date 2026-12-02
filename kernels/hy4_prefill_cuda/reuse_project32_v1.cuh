#pragma once
#include "reuse_math.cuh"

namespace reuse_project32_v1 {
using namespace reuse_kv;

constexpr int warps = 4;
constexpr int long_tile = 32;

HY4_ORDERED int tile_base(int block) { return block * long_tile; }
HY4_ORDERED int active_tile(int remaining) {
    return remaining <= 0 ? 0 : remaining <= tile_keys ? tile_keys : long_tile;
}
HY4_ORDERED int position(int warp, int row) { return warp + warps * row; }
HY4_ORDERED int paired_k(int j) { return j ^ 1; }
HY4_ORDERED float step(float acc, float x, float w) { return add(acc, mul(x, w)); }
}
