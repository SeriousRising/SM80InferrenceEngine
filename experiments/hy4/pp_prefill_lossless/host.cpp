#include <algorithm>
#include "format.h"

using namespace pp_pack;

extern "C" int host_pack(const uint16_t* words, uint8_t* packed, size_t rows) {
    if (rows == 0 || rows > max_rows)
        return -1;
    const size_t tiles = rows * (row_words / tile_words);
    for (size_t i = 0; i < tiles; ++i) {
        const auto* src = words + i * tile_words;
        auto* dst = packed + i * packed_tile_bytes;
        unsigned max_e = 0;
        for (unsigned j = 0; j < tile_words; ++j)
            max_e = std::max(max_e, finite_exponent(src[j]));
        const unsigned base = base_for(max_e);
        dst[base_offset] = base;
        std::fill(dst + escape_offset, dst + packed_tile_bytes, 0);
        unsigned count = 0;
        for (unsigned j = 0; j < tile_words; j += 2) {
            unsigned codes = 0;
            for (unsigned k = 0; k < 2; ++k) {
                const uint16_t word = src[j + k];
                const unsigned e = exponent(word);
                const unsigned code = code_for(e, base);
                if (code == 15) {
                    if (count == max_escapes)
                        return 1;
                    dst[escape_offset + count++] = e;
                }
                dst[j + k] = sign_mantissa(word);
                codes |= code << (4 * k);
            }
            dst[nibble_offset + j / 2] = codes;
        }
    }
    return 0;
}

extern "C" int host_unpack(const uint8_t* packed, uint16_t* words, size_t rows) {
    if (rows == 0 || rows > max_rows)
        return -1;
    const size_t tiles = rows * (row_words / tile_words);
    for (size_t i = 0; i < tiles; ++i) {
        const auto* src = packed + i * packed_tile_bytes;
        auto* dst = words + i * tile_words;
        unsigned count = 0;
        for (unsigned j = 0; j < tile_words; ++j) {
            const unsigned code = (src[nibble_offset + j / 2] >> (4 * (j % 2))) & 15;
            unsigned e = src[base_offset] + code;
            if (code == 15) {
                if (count == max_escapes)
                    return -1;
                e = src[escape_offset + count++];
            }
            dst[j] = restore(src[j], e);
        }
    }
    return 0;
}
