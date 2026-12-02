#pragma once

#include <cstddef>
#include <cstdint>

#ifdef __CUDACC__
#define HD __host__ __device__
#else
#define HD
#endif

namespace pp_pack {
constexpr unsigned tile_words = 128;
constexpr unsigned row_words = 4 * 3072;
constexpr unsigned nibble_offset = tile_words;
constexpr unsigned base_offset = nibble_offset + tile_words / 2;
constexpr unsigned escape_offset = base_offset + 1;
constexpr unsigned max_escapes = 7;
constexpr unsigned packed_tile_bytes = escape_offset + max_escapes;
constexpr unsigned max_rows = 512;
static_assert(row_words % tile_words == 0);
static_assert(packed_tile_bytes % 8 == 0);

HD inline unsigned exponent(uint16_t word) { return (word >> 7) & 255; }
HD inline unsigned finite_exponent(uint16_t word) {
    const unsigned e = exponent(word);
    return e == 255 ? 0 : e;
}
HD inline unsigned base_for(unsigned max_e) { return max_e > 14 ? max_e - 14 : 0; }
HD inline unsigned code_for(unsigned e, unsigned base) {
    const unsigned delta = e - base;
    return delta < 15 ? delta : 15;
}
HD inline uint8_t sign_mantissa(uint16_t word) { return (word & 127) | ((word >> 8) & 128); }
HD inline uint16_t restore(unsigned sm, unsigned e) {
    return (sm & 127) | ((sm & 128) << 8) | (e << 7);
}
}  // namespace pp_pack

#undef HD
