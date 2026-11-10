// Hidden driver for a-warp-align: argv[1] = tokens, argv[2] = seed. Exit 0 only when every pattern
// and repetition reproduces the stable layout exactly and leaves everything past it untouched.
#include "align_shim.hpp"
#include "align_kernel.inc"
int main(int argc, char** argv) {
    const int tokens = std::atoi(argv[1]);
    std::mt19937 rng(std::atoi(argv[2]));
    constexpr int capacity = 800 + 512 * 7, poison = -777;
    const int pairs = tokens * 10;
    for (int pattern = 0; pattern < 8; ++pattern) {
        for (int repeat = 0; repeat < 3; ++repeat) {
            std::vector<int> ids(pairs), sorted(capacity, poison), experts(capacity / 8, poison);
            for (int p = 0; p < pairs; ++p) {
                switch (pattern) {
                    case 0: ids[p] = rng() % 512; break;
                    case 1: ids[p] = 511; break;
                    case 2: ids[p] = 254 + p % 2; break;              // neighbours that may share a packed word
                    case 3: ids[p] = p / 32; break;
                    case 4: ids[p] = p % 7 < 4 ? std::array{-1, 512, 70000, -5}[p % 7] : (p * 37) % 512; break;
                    case 5: ids[p] = -1; break;                       // nothing valid: total must be 0
                    case 6: ids[p] = std::array{0, 255, 256, 511}[rng() % 4]; break;
                    default: break;
                }
            }
            if (pattern == 7) {  // realistic routing: ten distinct experts per token
                std::vector<int> all(512);
                std::iota(all.begin(), all.end(), 0);
                for (int t = 0; t < tokens; ++t) {
                    std::shuffle(all.begin(), all.end(), rng);
                    std::copy(all.begin(), all.begin() + 10, ids.begin() + t * 10);
                }
            }
            const std::vector<int> ids_before = ids;
            std::array<std::vector<int>, 512> by_expert;
            for (int p = 0; p < pairs; ++p)
                if (ids[p] >= 0 && ids[p] < 512) by_expert[ids[p]].push_back(p);
            std::vector<int> expected_sorted, expected_experts;
            for (int e = 0; e < 512; ++e) {
                for (int p : by_expert[e]) expected_sorted.push_back(p);
                const int blocks = (by_expert[e].size() + 7) / 8;
                expected_sorted.resize(expected_sorted.size() + blocks * 8 - by_expert[e].size(), pairs);
                for (int b = 0; b < blocks; ++b) expected_experts.push_back(e);
            }
            int total = poison;
            std::vector<std::thread> threads;
            for (int t = 0; t < 256; ++t) threads.emplace_back([&, t] {
                threadIdx.x = t;
                if ((t * 7 + repeat) % 5 == 0) std::this_thread::yield();  // vary arrival order
                marlin_moe_align8_warp(ids.data(), sorted.data(), experts.data(), &total,
                                      tokens, capacity, capacity / 8);
            });
            for (auto& thread : threads) thread.join();
            const bool ok =
                total == static_cast<int>(expected_sorted.size()) && ids == ids_before &&
                std::equal(expected_sorted.begin(), expected_sorted.end(), sorted.begin()) &&
                std::equal(expected_experts.begin(), expected_experts.end(), experts.begin()) &&
                std::all_of(sorted.begin() + expected_sorted.size(), sorted.end(), [](int x) { return x == poison; }) &&
                std::all_of(experts.begin() + expected_experts.size(), experts.end(), [](int x) { return x == poison; });
            if (!ok) {
                std::cout << "MISMATCH tokens=" << tokens << " pattern=" << pattern << " repeat=" << repeat
                          << " total=" << total << " expected=" << expected_sorted.size() << "\n";
                return 1;
            }
        }
    }
    std::cout << "OK tokens=" << tokens << "\n";
    return 0;
}
