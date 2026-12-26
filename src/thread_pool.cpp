#include "thread_pool.h"

namespace ct2n {

static inline void cpu_relax() {
#if defined(__aarch64__) || defined(__arm64__)
    asm volatile("yield" ::: "memory");
#elif defined(__x86_64__)
    asm volatile("pause" ::: "memory");
#else
    std::this_thread::yield();
#endif
}

ThreadPool::ThreadPool(int n_threads) : n_threads_(n_threads < 1 ? 1 : n_threads) {
    slots_.resize(static_cast<size_t>(n_threads_), nullptr);
    workers_.reserve(static_cast<size_t>(n_threads_ - 1));
    for (int t = 1; t < n_threads_; ++t) {
        slots_[t] = new WorkerSlot();
    }
    for (int t = 1; t < n_threads_; ++t) {
        workers_.emplace_back([this, t] { worker_loop(t); });
    }
}

ThreadPool::~ThreadPool() {
    if (!workers_.empty()) {
        stop_.store(true, std::memory_order_release);
        for (int t = 1; t < n_threads_; ++t) {
            auto *s = slots_[t];
            s->wake.fetch_add(1, std::memory_order_acq_rel);
            {
                std::lock_guard<std::mutex> lk(s->mu);
            }
            s->cv.notify_one();
        }
        for (auto &w : workers_) {
            if (w.joinable()) w.join();
        }
    }
    for (auto *s : slots_) delete s;
}

void ThreadPool::dispatch(TaskFn fn, void *ctx, int active_threads) {
    current_fn_ = fn;
    current_ctx_ = ctx;
    current_active_ = active_threads;

    uint64_t target[64];
    for (int t = 1; t < active_threads; ++t) {
        auto *s = slots_[t];
        uint64_t next = s->wake.load(std::memory_order_relaxed) + 1;
        target[t] = next;
        s->wake.store(next, std::memory_order_seq_cst);
        if (s->sleeping.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(s->mu);
            s->cv.notify_one();
        }
    }

    // Main thread runs tid=0
    fn(ctx, 0, active_threads);

    // Wait ONLY for the active workers (idle workers t >= active_threads were never woken!)
    for (int t = 1; t < active_threads; ++t) {
        auto *s = slots_[t];
        while (s->done.load(std::memory_order_acquire) != target[t]) {
            cpu_relax();
        }
    }
}

void ThreadPool::worker_loop(int tid) {
    auto *s = slots_[tid];
    uint64_t seen = 0;
    constexpr int kSpinIters = 60000;

    while (true) {
        uint64_t cur = s->wake.load(std::memory_order_acquire);
        if (cur == seen) {
            int spins = 0;
            while ((cur = s->wake.load(std::memory_order_acquire)) == seen && spins < kSpinIters) {
                cpu_relax();
                ++spins;
            }
            if (cur == seen) {
                s->sleeping.store(1, std::memory_order_seq_cst);
                std::unique_lock<std::mutex> lk(s->mu);
                s->cv.wait(lk, [&] {
                    return s->wake.load(std::memory_order_seq_cst) != seen ||
                           stop_.load(std::memory_order_acquire);
                });
                s->sleeping.store(0, std::memory_order_release);
                cur = s->wake.load(std::memory_order_acquire);
            }
        }
        if (stop_.load(std::memory_order_acquire)) {
            return;
        }
        seen = cur;
        TaskFn fn = current_fn_;
        void *ctx = current_ctx_;
        int active = current_active_;
        fn(ctx, tid, active);
        s->done.store(seen, std::memory_order_release);
    }
}

} // namespace ct2n
