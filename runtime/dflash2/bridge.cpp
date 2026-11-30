// Native Qwen DFlash2 module execution. The v16 scheduler owns the target and
// passes only committed target features and the next anchor to this cache.
#include <torch/script.h>
#include <c10/core/InferenceMode.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>
#include "draft_forward.h"

namespace {
using at::Tensor;
constexpr int64_t window = 2048, layers = 5, heads = 8, width = 128;
constexpr int64_t feature_width = 12800, block = 8, vocabulary = 248320;
struct Span { int64_t slot, position, value; }; // row count on append, anchor token on draft
struct Slot {
    int64_t position = 0;
    Tensor keys, values;
};

struct Model {
    at::Device device;
    torch::jit::Module module;
    std::vector<Slot> slots;
#ifdef SM80_DFLASH2_GRAPHS
    dflash2::DraftGraphs graphs;
#endif
    Model(const char *path, int ordinal, int64_t count)
        : device(ordinal < 0 ? at::Device(at::kCPU) : at::Device(at::kCUDA, ordinal)),
          module(torch::jit::load(path, device)), slots(count) {
        module.eval();
        module.get_method("project");
        module.get_method("forward");
#ifdef SM80_DFLASH2_GRAPHS
        graphs.enable(device);
#endif
    }

    Slot &slot(int64_t id) {
        TORCH_CHECK(id >= 0 && size_t(id) < slots.size(), "invalid DFlash2 slot ", id);
        return slots[id];
    }

    void validate(const Span *spans, int64_t n) {
        TORCH_CHECK(n > 0 && size_t(n) <= slots.size(), "invalid DFlash2 batch size");
        std::vector<bool> seen(slots.size(), false);
        for (int64_t i = 0; i < n; ++i) {
            const auto &s = spans[i];
            const auto &cache = slot(s.slot);
            TORCH_CHECK(cache.position == s.position, "DFlash2 slot ", s.slot, " at ",
                        cache.position, " expected ", s.position);
            TORCH_CHECK(!seen[s.slot], "duplicate DFlash2 slot ", s.slot);
            seen[s.slot] = true;
        }
    }

    // Copy a chronological slice into or out of its fixed-size physical ring.
    static void move_ring(const Tensor &ring, const Tensor &linear, int64_t start, bool write) {
        int64_t length = linear.size(1), offset = start % window;
        int64_t first = std::min(length, window - offset);
        auto copy = [&](int64_t physical, int64_t logical, int64_t count) {
            auto ring_rows = ring.narrow(1, physical, count);
            auto linear_rows = linear.narrow(1, logical, count);
            if (write) ring_rows.copy_(linear_rows);
            else linear_rows.copy_(ring_rows);
        };
        copy(offset, 0, first);
        if (first < length) copy(0, first, length - first);
    }

    void append(const Span *spans, int64_t n, const uint16_t *rows, int64_t total) {
        validate(spans, n);
        TORCH_CHECK(total > 0 && total <= std::numeric_limits<int64_t>::max() / feature_width,
                    "invalid DFlash2 feature count");
        int64_t offset = 0;
        auto host = at::from_blob(const_cast<uint16_t *>(rows), {total, feature_width}, at::kBFloat16);
        std::vector<Tensor> inputs;
        std::vector<int64_t> positions;
        for (int64_t i = 0; i < n; ++i) {
            const auto &s = spans[i];
            TORCH_CHECK(s.value > 0 && s.value <= total - offset &&
                        s.position <= std::numeric_limits<int64_t>::max() - s.value,
                        "invalid DFlash2 append span");
            auto take = std::min(window, s.value);
            auto end = s.position + s.value;
            for (int64_t j = end - take; j < end; ++j) positions.push_back(j);
            inputs.push_back(host.narrow(0, offset + s.value - take, take));
            offset += s.value;
        }
        TORCH_CHECK(offset == total, "DFlash2 span sizes do not match features");
        auto features = (n == 1 ? inputs.front() : at::cat(inputs)).to(device);
        auto projected = module.get_method("project")({features, at::tensor(positions, at::kLong).to(device)}).toTuple();
        const auto &kv = projected->elements();
        TORCH_CHECK(kv.size() == 2, "DFlash2 project must return keys and values");
        auto keys = kv[0].toTensor(), values = kv[1].toTensor();
        std::vector<int64_t> shape{layers, int64_t(positions.size()), heads, width};
        TORCH_CHECK(keys.sizes() == shape && values.sizes() == shape &&
                    keys.scalar_type() == at::kBFloat16 && values.scalar_type() == at::kBFloat16 &&
                    keys.device() == device && values.device() == device, "invalid DFlash2 projected KV");
        offset = 0;
        try {
            for (int64_t i = 0; i < n; ++i) {
                const auto &s = spans[i];
                Slot &cache = slot(s.slot);
                if (!cache.keys.defined()) {
                    cache.keys = at::empty({layers, window, heads, width}, keys.options());
                    cache.values = at::empty_like(cache.keys);
                }
                int64_t take = std::min(window, s.value);
                int64_t start = s.position + s.value - take;
                move_ring(cache.keys, keys.narrow(1, offset, take), start, true);
                move_ring(cache.values, values.narrow(1, offset, take), start, true);
                cache.position += s.value;
                offset += take;
            }
        } catch (...) {
            // An earlier write may have overwritten a live ring position. Require reset on error.
            for (int64_t i = 0; i < n; ++i) slot(spans[i].slot).position = -1;
            throw;
        }
    }

    void pack(dflash2::DraftInputs &in, int64_t length, const Span *spans,
              const std::vector<int64_t> &anchors, const std::vector<int64_t> &starts,
              const std::vector<int64_t> &lengths) {
        int64_t n = starts.size();
        auto options = at::TensorOptions().device(device);
        if (!in.keys.defined()) {
            in.keys = at::empty({layers, n, length, heads, width}, options.dtype(at::kBFloat16));
            in.values = at::empty_like(in.keys);
        }
        // In particular, clear old tail rows after lane reorder, reset or reuse.
        in.keys.zero_();
        in.values.zero_();
        for (int64_t i = 0; i < n; ++i) {
            const auto &cache = slot(spans[i].slot);
            int64_t first = starts[i] - lengths[i];
            move_ring(cache.keys, in.keys.select(1, i).narrow(1, 0, lengths[i]), first, false);
            move_ring(cache.values, in.values.select(1, i).narrow(1, 0, lengths[i]), first, false);
        }
        auto integer = options.dtype(at::kLong);
        auto positions = at::tensor(starts, at::kLong).to(device).unsqueeze(1) + at::arange(block, integer);
        auto valid = at::arange(length, integer) < at::tensor(lengths, at::kLong).to(device).unsqueeze(1);
        auto tokens = at::tensor(anchors, at::kLong).to(device);
        if (in.anchors.defined()) {
            in.anchors.copy_(tokens);
            in.positions.copy_(positions);
            in.valid.copy_(valid);
        } else {
            in.anchors = std::move(tokens);
            in.positions = std::move(positions);
            in.valid = std::move(valid);
        }
    }

    void draft(const Span *spans, int64_t n, int32_t *out) {
        validate(spans, n);
        std::vector<int64_t> anchors, starts, lengths;
        for (int64_t i = 0; i < n; ++i) {
            const auto &s = spans[i];
            TORCH_CHECK(s.value >= 0 && s.value < vocabulary && s.position > 0 &&
                        s.position <= std::numeric_limits<int64_t>::max() - block,
                        "invalid DFlash2 anchor");
            anchors.push_back(s.value);
            starts.push_back(s.position);
            lengths.push_back(std::min(window, s.position));
        }
        int64_t length = *std::max_element(lengths.begin(), lengths.end());
        auto fill = [&](dflash2::DraftInputs &in, int64_t capacity) {
            pack(in, capacity, spans, anchors, starts, lengths);
        };
        Tensor tokens;
#ifdef SM80_DFLASH2_GRAPHS
        tokens = graphs.try_forward(module, n, length, fill);
#endif
        if (!tokens.defined()) {
            dflash2::DraftInputs eager;
            fill(eager, length);
            tokens = eager.forward(module);
        }
        TORCH_CHECK(tokens.dim() == 2 && tokens.size(0) == n && tokens.size(1) == block - 1 &&
                    tokens.scalar_type() == at::kLong, "invalid DFlash2 proposal block");
        auto ids = tokens.to(at::kCPU).contiguous();
        auto raw = ids.data_ptr<int64_t>();
        for (int64_t i = 0; i < n * (block - 1); ++i) {
            TORCH_CHECK(raw[i] >= 0 && raw[i] < vocabulary, "invalid DFlash2 token ", raw[i]);
            out[i] = int32_t(raw[i]);
        }
    }
};

thread_local std::string last_error;
template<class Fn> const char *checked(Fn &&call) noexcept {
    try {
        c10::InferenceMode guard;
        call();
        return nullptr;
    } catch (const c10::Error &e) {
        last_error = e.what_without_backtrace();
    } catch (const std::exception &e) {
        last_error = e.what();
    } catch (...) {
        last_error = "unknown native DFlash2 exception";
    }
    return last_error.c_str();
}
} // namespace

extern "C" {
const char *sm80_dflash2_open(const char *path, int device, int64_t slots, void **out) {
    return checked([&] {
        TORCH_CHECK(slots > 0 && slots <= 65536, "invalid DFlash2 slot count");
        *out = new Model(path, device, slots);
    });
}
const char *sm80_dflash2_append(Model *m, const Span *s, int64_t n, const uint16_t *features, int64_t rows) {
    return checked([&] { m->append(s, n, features, rows); });
}
const char *sm80_dflash2_draft(Model *m, const Span *s, int64_t n, int32_t *out) {
    return checked([&] { m->draft(s, n, out); });
}
const char *sm80_dflash2_reset(Model *m, int64_t id) {
    return checked([&] { m->slot(id) = Slot{}; });
}
const char *sm80_dflash2_fork(Model *m, int64_t from, int64_t to) {
    return checked([&] {
        auto &src = m->slot(from);
        auto &dst = m->slot(to);
        TORCH_CHECK(from != to && dst.position == 0 && src.position >= 0, "invalid DFlash2 fork");
        if (!src.position) return;
        Slot copy{src.position, at::empty_like(src.keys), at::empty_like(src.values)};
        int64_t valid = std::min(src.position, window);
        copy.keys.narrow(1, 0, valid).copy_(src.keys.narrow(1, 0, valid));
        copy.values.narrow(1, 0, valid).copy_(src.values.narrow(1, 0, valid));
        dst = std::move(copy);
    });
}
void sm80_dflash2_close(Model *m) { delete m; }
}
