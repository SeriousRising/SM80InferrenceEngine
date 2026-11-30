#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>

// CPU receiver for the real serving ABI. Mock CUDA addresses are opaque here.
typedef struct { int64_t slot, position, value; } Span;
typedef struct {
    uint64_t data;
    uintptr_t context, ready_event;
    int64_t rows, first_tap, tap_count;
} Matrix;
typedef struct { FILE *receipts; int64_t position[16]; } Model;

const char *sm80_dflash2_open(const char *path, int device, int64_t slots, void **out) {
    if (device != 1 || slots > 16) return "invalid test configuration";
    Model *model = calloc(1, sizeof(*model));
    if (!model) return "allocation failed";
    model->receipts = fopen(path, "w");
    if (!model->receipts) { free(model); return "could not open receipt"; }
    *out = model;
    return NULL;
}
void sm80_dflash2_close(Model *model) { fclose(model->receipts); free(model); }
const char *sm80_dflash2_reset(Model *model, int64_t slot) {
    model->position[slot] = 0;
    return NULL;
}
const char *sm80_dflash2_fork(Model *model, int64_t src, int64_t dst) {
    model->position[dst] = model->position[src];
    return NULL;
}
const char *sm80_dflash2_draft(Model *model, const Span *s, int64_t n, int32_t *out) {
    return "one-token requests should finish at prefill";
}
static const char *advance(Model *model, const Span *s, int64_t n) {
    for (int64_t i = 0; i < n; ++i) {
        if (s[i].slot < 0 || s[i].slot >= 16 || s[i].position != model->position[s[i].slot])
            return "wrong prefill commit position";
        model->position[s[i].slot] += s[i].value;
    }
    return NULL;
}
const char *sm80_dflash2_append(Model *model, const Span *s, int64_t n, const uint16_t *data, int64_t rows) {
    int64_t flat = 0;
    for (int64_t i = 0; i < n; ++i) {
        for (int64_t r = 0; r < s[i].value; ++r, ++flat) {
            if (flat >= rows) return "short prefill feature matrix";
            for (int tap = 0; tap < 5; ++tap) {
                uint16_t want = (uint16_t)((s[i].slot + 1) * 1000 + (s[i].position + r) * 10 + tap);
                for (int col = 0; col < 2560; ++col)
                    if (data[(flat * 5 + tap) * 2560 + col] != want) return "wrong prefill feature";
            }
        }
    }
    if (rows != flat) return "extra prefill feature rows";
    return advance(model, s, n);
}
const char *sm80_dflash2_append_device_v1(Model *model, const Span *s, int64_t n, const int64_t *physical,
                                          const Matrix *m, int64_t count) {
    int64_t rows = 0;
    for (int64_t i = 0; i < n; ++i) {
        if (s[i].value != physical[i]) return "partial prefill";
        rows += physical[i];
    }
    if (count != 2 || m[0].first_tap != 0 || m[0].tap_count != 2 ||
        m[1].first_tap != 2 || m[1].tap_count != 3 || m[0].context == m[1].context)
        return "wrong target tap columns";
    for (int i = 0; i < 2; ++i)
        if (!m[i].data || !m[i].ready_event || m[i].rows != rows) return "wrong target tap matrix";
    fprintf(model->receipts, "%" PRIu64 " %" PRIu64 "\n", m[0].data, m[1].data);
    fflush(model->receipts);
    return advance(model, s, n);
}
