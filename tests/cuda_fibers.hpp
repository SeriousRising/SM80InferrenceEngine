// Emulates the threads of one GPU block for the CPU parity tests, on a single CPU thread.
// Each GPU thread is a coroutine and a barrier switches to the next one. With one CPU thread per GPU
// thread, every sync had to wake hundreds of sleeping threads and the tests took minutes.
//
// The schedule is chosen to expose a missing barrier. A released warp runs on as far as it can before
// any other thread, and the thread order flips on every launch.
#pragma once
#include <ucontext.h>

#include <csetjmp>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <memory>
#include <vector>

namespace fibers {

// g++ -O2 swaps longjmp for a checked version that rejects a jump to another stack. This is the plain one.
extern "C" [[noreturn]] void plain_longjmp(jmp_buf, int) __asm__("_longjmp");

struct Fiber {
  ucontext_t entry;
  jmp_buf at;
  std::unique_ptr<char[]> stack;
  bool started;
};
inline std::vector<Fiber> pool;
inline std::vector<int> ready;  // a stack: the back runs next
inline std::function<void()> body;
inline std::function<void(int)> select;
inline jmp_buf home;
inline int now, left;
inline bool backward;

inline void next() {
  if (ready.empty()) {
    std::fputs("deadlock: every thread left in the block waits at a barrier\n", stderr);
    std::abort();
  }
  now = ready.back();
  ready.pop_back();
  select(now);
  if (pool[now].started) plain_longjmp(pool[now].at, 1);
  pool[now].started = true;
  setcontext(&pool[now].entry);
}

inline void enter() {
  body();
  if (--left == 0) plain_longjmp(home, 1);
  next();
}

// Runs `kernel` once for every thread of a block and keeps threadIdx.x at the running thread.
template <class Index, class Kernel>
void run(int threads, Index& threadIdx, Kernel&& kernel) {
  constexpr size_t kStack = 256 << 10;
  if (pool.size() < static_cast<size_t>(threads)) pool.resize(threads);
  body = [&] { kernel(); };
  select = [&](int t) { threadIdx = {}; threadIdx.x = t; };
  backward = !backward;
  for (int i = 0; i < threads; ++i) {
    const int t = backward ? i : threads - 1 - i;
    Fiber& f = pool[t];
    if (!f.stack) f.stack.reset(new char[kStack]);
    f.started = false;
    getcontext(&f.entry);
    f.entry.uc_stack.ss_sp = f.stack.get();
    f.entry.uc_stack.ss_size = kStack;
    f.entry.uc_link = nullptr;
    makecontext(&f.entry, enter, 0);
    ready.push_back(t);
  }
  left = threads;
  if (!_setjmp(home)) next();
}

class barrier {
 public:
  explicit barrier(size_t threads) : threads_(threads) {}
  void arrive_and_wait() {
    waiting_.push_back(now);
    if (waiting_.size() == threads_) {
      ready.insert(ready.end(), waiting_.rbegin(), waiting_.rend());
      waiting_.clear();
    }
    if (!_setjmp(pool[now].at)) next();
  }

 private:
  size_t threads_;
  std::vector<int> waiting_;
};

}  // namespace fibers
