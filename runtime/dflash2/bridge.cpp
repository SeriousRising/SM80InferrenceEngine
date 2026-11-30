// Native Qwen DFlash2 module execution. The v16 scheduler owns the target and
// passes only committed target features and the next anchor to this cache.
#include <torch/script.h>
#include <c10/core/InferenceMode.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>
#include "draft_forward.h"
#include "device_taps.h"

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
#ifdef SM80_DFLASH2_DEVICE_TAPS
    dflash2::TapWorker tap_worker;
    std::once_flag tap_streams_ready;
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

    template<class Op>
    auto retry_after_graph_oom([[maybe_unused]] const char *operation, Op &&run) {
#ifdef SM80_DFLASH2_GRAPHS
        try {
            return run();
        } catch (const std::exception &e) {
            if (!graphs.evict_on_oom(e, operation)) throw;
        }
#endif
        return run();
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

    template<class Gather>
    void append(const Span *spans, int64_t n, const int64_t *physical, int64_t total, Gather &&gather,
                const std::function<void()> &before_ring = {}, std::vector<Tensor> *held = nullptr) {
        validate(spans, n);
        TORCH_CHECK(total > 0 && total <= std::numeric_limits<int64_t>::max() / feature_width,
                    "invalid DFlash2 feature count");
        int64_t offset = 0;
        std::vector<dflash2::TapRange> ranges;
        std::vector<int64_t> positions;
        for (int64_t i = 0; i < n; ++i) {
            const auto &s = spans[i];
            auto target_rows = physical ? physical[i] : s.value;
            TORCH_CHECK(s.position >= 0 && s.value > 0 && s.value <= target_rows && target_rows <= total - offset &&
                        s.position <= std::numeric_limits<int64_t>::max() - s.value,
                        "invalid DFlash2 append span");
            auto take = std::min(window, s.value);
            auto end = s.position + s.value;
            ranges.push_back({offset + s.value - take, int64_t(positions.size()), take});
            for (int64_t j = end - take; j < end; ++j) positions.push_back(j);
            offset += target_rows;
        }
        TORCH_CHECK(offset == total, "DFlash2 span sizes do not match features");
        auto projected = retry_after_graph_oom("project", [&] {
            auto features = gather(ranges, int64_t(positions.size()));
            auto locations = at::tensor(positions, at::kLong).to(device);
            if (held) { held->push_back(features); held->push_back(locations); }
            return module.get_method("project")({features, locations}).toTuple();
        });
        const auto &kv = projected->elements();
        TORCH_CHECK(kv.size() == 2, "DFlash2 project must return keys and values");
        auto keys = kv[0].toTensor(), values = kv[1].toTensor();
        if (held) { held->push_back(keys); held->push_back(values); }
        std::vector<int64_t> shape{layers, int64_t(positions.size()), heads, width};
        TORCH_CHECK(keys.sizes() == shape && values.sizes() == shape &&
                    keys.scalar_type() == at::kBFloat16 && values.scalar_type() == at::kBFloat16 &&
                    keys.device() == device && values.device() == device, "invalid DFlash2 projected KV");
        if (before_ring) before_ring();
        // Finish all allocations before the first copy can overwrite a live ring.
        auto new_rings = retry_after_graph_oom("append ring", [&] {
            std::vector<std::pair<Slot *, Slot>> pending;
            for (int64_t i = 0; i < n; ++i) {
                auto &cache = slot(spans[i].slot);
                if (!cache.keys.defined()) {
                    auto k = at::empty({layers, window, heads, width}, keys.options());
                    pending.emplace_back(&cache, Slot{0, k, at::empty_like(k)});
                }
            }
            return pending;
        });
        for (auto &[cache, ring] : new_rings) *cache = std::move(ring);
        if (held) for (int64_t i = 0; i < n; ++i) {
            auto &ring = slot(spans[i].slot);
            held->push_back(ring.keys);
            held->push_back(ring.values);
        }
        offset = 0;
        try {
            for (int64_t i = 0; i < n; ++i) {
                const auto &s = spans[i];
                Slot &cache = slot(s.slot);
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
            tokens = retry_after_graph_oom("eager draft", [&] {
                dflash2::DraftInputs eager;
                fill(eager, length);
                return eager.forward(module);
            });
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
    return checked([&] {
        m->append(s, n, nullptr, rows, [&](const auto &ranges, int64_t) {
            auto host = at::from_blob(const_cast<uint16_t *>(features), {rows, feature_width}, at::kBFloat16);
            std::vector<Tensor> inputs;
            for (const auto &r : ranges) inputs.push_back(host.narrow(0, r.source, r.count));
            return (n == 1 ? inputs.front() : at::cat(inputs)).to(m->device);
        });
    });
}
#ifdef SM80_DFLASH2_DEVICE_TAPS
// Source contexts, events and allocations are borrowed through return. The
// destination is the model's primary context and its current PyTorch stream.
const char *sm80_dflash2_append_device_v1(Model *m, const Span *s, int64_t n, const int64_t *physical,
                                          const dflash2::TapMatrix *matrices, int64_t ranks) {
    return checked([&] {
        TORCH_CHECK(m && m->device.is_cuda() && s && physical && matrices && ranks >= 1 && ranks <= 2,
                    "invalid DFlash2 device tap arguments");
        auto ordinal = m->device.index();
        // Complete libtorch's process-wide stream initialization on our worker.
        // The explicit-device getter then only reads the submitter's stream TLS.
        std::call_once(m->tap_streams_ready, [&] {
            m->tap_worker.run([&] {
                dflash2::with_worker_primary(ordinal, [&](auto &, CUdevice, CUcontext) {
                    (void)c10::cuda::getCurrentCUDAStream(ordinal);
                });
            });
        });
        auto caller_stream = c10::cuda::getCurrentCUDAStream(ordinal);
        if (caller_stream == c10::cuda::getStreamFromExternal(cudaStreamPerThread, ordinal)) {
            // CUDA's per-thread stream handle selects a different queue on
            // another thread. Complete its pending work before we hand off.
            dflash2::with_retained_primary(ordinal, [&](auto &cuda, CUdevice d, CUcontext p) {
                auto caller = cuda.current();
                dflash2::with_cleanup([&] {
                    if (caller != p) cuda.check(cuda.set(p), "bind caller per-thread stream");
                    cuda.drain(CU_STREAM_PER_THREAD);
                }, [&] {
                    dflash2::TapDriver::FenceError error;
                    cuda.restore_binding(caller, error);
                    cuda.check(error.status, error.operation);
                });
            });
        }
        m->tap_worker.run(at::wrapPropagateTLSState([&] {
            auto rows = matrices[0].rows;
            bool rings_written = false;
            try {
                dflash2::with_worker_primary(ordinal, [&](auto &cuda, CUdevice device, CUcontext primary) {
                    c10::cuda::setCurrentCUDAStream(caller_stream);
                    auto stream = static_cast<CUstream>(caller_stream.stream());
                    cuda.validate_stream(primary, stream);
                    // Keep all bridge-owned inputs, outputs and ring storage
                    // alive until every producing queue has completed.
                    std::vector<Tensor> held;
                    dflash2::with_cleanup([&] {
                        m->append(s, n, physical, rows, [&](const auto &ranges, int64_t kept) {
                            static_assert(feature_width == dflash2::tap_width * layers);
                            auto result = at::empty({kept, feature_width},
                                                    at::TensorOptions().device(m->device).dtype(at::kBFloat16));
                            cuda.on_stream(primary, device, stream, [&] {
                                dflash2::with_cleanup([&] {
                                    cuda.copy(matrices, ranks, ranges, rows, kept, device, primary, stream,
                                              reinterpret_cast<CUdeviceptr>(result.data_ptr()));
                                }, [&] { cuda.drain(stream); });
                            });
                            return result;
                        }, [&] {
                            cuda.finish_work(primary, stream, false);
                            C10_CUDA_CHECK(c10::cuda::SetDevice(ordinal, true));
                            c10::cuda::setCurrentCUDAStream(caller_stream);
                        }, &held);
                        rings_written = true;
                    }, [&] {
                        auto displaced = cuda.finish_work(primary, stream, true);
                        TORCH_CHECK(!displaced || !rings_written, "DFlash2 ring writes changed the worker CUDA context");
                    });
                });
            } catch (...) {
                // An asynchronous error discovered at the fence may have left
                // only some device ring writes visible. Require reset to reuse.
                if (rings_written) for (int64_t i = 0; i < n; ++i) m->slot(s[i].slot).position = -1;
                throw;
            }
        }));
    });
}
#endif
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
        dst = m->retry_after_graph_oom("fork", [&] {
            Slot copy{src.position, at::empty_like(src.keys), at::empty_like(src.values)};
            int64_t valid = std::min(src.position, window);
            copy.keys.narrow(1, 0, valid).copy_(src.keys.narrow(1, 0, valid));
            copy.values.narrow(1, 0, valid).copy_(src.values.narrow(1, 0, valid));
            return copy;
        });
    });
}
void sm80_dflash2_close(Model *m) { delete m; }
}
