#ifndef CT2N_THREAD_POOL_H
#define CT2N_THREAD_POOL_H

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <type_traits>
#include <vector>

namespace ct2n {

class ThreadPool {
public:
    explicit ThreadPool(int n_threads);
    ~ThreadPool();

    ThreadPool(const ThreadPool &) = delete;
    ThreadPool &operator=(const ThreadPool &) = delete;

    int num_threads() const { return n_threads_; }

    // Execute fn(tid, active_threads) across up to max_threads (including calling thread tid=0).
    template <typename Fn>
    void parallel_for_threads_capped(int max_threads, Fn &&fn) {
        int active = n_threads_;
        if (max_threads > 0 && max_threads < active) active = max_threads;
        if (active <= 1) {
            fn(0, 1);
            return;
        }
        using RawFn = std::remove_reference_t<Fn>;
        auto thunk = [](void *ctx, int tid, int n) {
            (*static_cast<RawFn *>(ctx))(tid, n);
        };
        dispatch(thunk, &fn, active);
    }

    // Execute fn(tid, n_threads) across all threads (including calling thread tid=0).
    template <typename Fn>
    void parallel_for_threads(Fn &&fn) {
        parallel_for_threads_capped(n_threads_, fn);
    }

    // Split [0, total) across up to max_threads in contiguous chunks of at least grain elements.
    template <typename Fn>
    void parallel_for_capped(int total, int grain, int max_threads, Fn &&fn) {
        if (total <= 0) return;
        int cap = n_threads_;
        if (max_threads > 0 && max_threads < cap) cap = max_threads;
        if (cap <= 1 || total <= grain) {
            fn(0, total);
            return;
        }
        int active = (total + grain - 1) / grain;
        if (active > cap) active = cap;
        int n_units = (total + grain - 1) / grain;
        auto work = [&](int tid, int) {
            if (tid >= active) return;
            int u_base = n_units / active;
            int u_rem = n_units % active;
            int u_begin = tid * u_base + (tid < u_rem ? tid : u_rem);
            int u_end = u_begin + u_base + (tid < u_rem ? 1 : 0);
            int begin = u_begin * grain;
            int end = u_end * grain;
            if (begin >= total) return;
            if (end > total) end = total;
            fn(begin, end);
        };
        parallel_for_threads_capped(active, work);
    }

    // Split [0, total) across all threads in contiguous chunks of at least grain elements.
    template <typename Fn>
    void parallel_for(int total, int grain, Fn &&fn) {
        parallel_for_capped(total, grain, n_threads_, fn);
    }

private:
    using TaskFn = void (*)(void *, int, int);

    void dispatch(TaskFn fn, void *ctx, int active_threads);
    void worker_loop(int tid);

    struct alignas(64) WorkerSlot {
        std::atomic<uint64_t> wake{0};
        std::atomic<uint64_t> done{0};
        std::atomic<int> sleeping{0};
        std::mutex mu;
        std::condition_variable cv;
    };

    int n_threads_;
    std::vector<std::thread> workers_;
    std::vector<WorkerSlot *> slots_; // 1-indexed [1..n_threads_-1]

    TaskFn current_fn_ = nullptr;
    void *current_ctx_ = nullptr;
    int current_active_ = 1;
    std::atomic<bool> stop_{false};
};

} // namespace ct2n

#endif /* CT2N_THREAD_POOL_H */
