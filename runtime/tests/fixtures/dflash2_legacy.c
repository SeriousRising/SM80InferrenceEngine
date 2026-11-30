#include <stdint.h>

// The six-symbol pre-device package. Its result identifies the committed position.
typedef struct { int64_t slot, position, value; } Span;
static int64_t positions[2];

const char *sm80_dflash2_open(const char *path, int device, int64_t slots, void **model) {
    if (slots != 2) return "expected two slots";
    *model = positions;
    return 0;
}
void sm80_dflash2_close(void *model) {}
const char *sm80_dflash2_reset(void *model, int64_t slot) {
    positions[slot] = 0;
    return 0;
}
const char *sm80_dflash2_fork(void *model, int64_t from, int64_t to) {
    positions[to] = positions[from];
    return 0;
}
const char *sm80_dflash2_append(void *model, const Span *batch, int64_t n, const uint16_t *data, int64_t rows) {
    if (n != 1 || rows != 1 || data[0] != 11 || positions[batch->slot] != batch->position) return "bad host append";
    positions[batch->slot] += batch->value;
    return 0;
}
const char *sm80_dflash2_draft(void *model, const Span *batch, int64_t n, int32_t *out) {
    for (int64_t i = 0; i < n; ++i) {
        if (positions[batch[i].slot] != batch[i].position) return "bad draft position";
        for (int j = 0; j < 7; ++j) out[7*i+j] = (int32_t)(batch[i].position + j);
    }
    return 0;
}
