#pragma once
#include <condition_variable>
#include <future>
#include <mutex>
#include <queue>
#include <thread>

namespace dflash2 {
// The C ABI borrows its arguments through return. A persistent worker lets
// libtorch select devices without ever changing the submitter's deferred
// CUDA device. Waiting on the future also propagates the native exception.
class TapWorker {
    std::mutex mutex;
    std::condition_variable wake;
    std::queue<std::packaged_task<void()>> jobs;
    bool stopping = false;
    std::thread thread;

    void loop() {
        for (;;) {
            std::packaged_task<void()> job;
            {
                std::unique_lock lock(mutex);
                wake.wait(lock, [&] { return stopping || !jobs.empty(); });
                if (jobs.empty()) return;
                job = std::move(jobs.front());
                jobs.pop();
            }
            job();
        }
    }
public:
    template<class Work> void run(Work work) {
        std::packaged_task<void()> job(std::move(work));
        auto done = job.get_future();
        {
            std::lock_guard lock(mutex);
            if (!thread.joinable()) thread = std::thread([this] { loop(); });
            jobs.push(std::move(job));
        }
        wake.notify_one();
        done.get();
    }

    ~TapWorker() {
        if (!thread.joinable()) return;
        {
            std::lock_guard lock(mutex);
            stopping = true;
        }
        wake.notify_one();
        thread.join();
    }
};
}
