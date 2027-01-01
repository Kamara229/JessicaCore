// An input token fixes all 16 K37A row IDs at once. Run the existing
// reference decoder on independent destinations. No guessed rows, extra
// cache or persistent decoded weights. The caller waits only for this batch.
#include <chrono>
#include <condition_variable>
#include <pthread.h>

namespace k16ple {
struct gather {
    std::mutex submit, queue;
    std::condition_variable jobs, complete;
    bool stopping = false;
    pthread_t threads[15];
    unsigned helpers = 0;
    const char *path = nullptr;
    const int32_t *ids = nullptr;
    char *dst = nullptr;
    size_t stride = 0;
    int count = 0, cursor = 0, pending = 0, active = 0, peak = 0;
    unsigned long long batches = 0, rows = 0, delegated = 0, ns = 0;

    static void *serve(void *opaque) {
        auto &pool = *static_cast<gather *>(opaque);
        std::unique_lock<std::mutex> guard(pool.queue);
        for (;;) {
            pool.jobs.wait(guard,[&]{ return pool.stopping || pool.cursor < pool.count; });
            if (pool.stopping) return nullptr;
            pool.work(guard,true);
        }
    }

    gather() {
        pthread_attr_t attr;
        if (pthread_attr_init(&attr)) return;
        if (!pthread_attr_setstacksize(&attr,256u*1024)) {
            while (helpers < 15 && !pthread_create(&threads[helpers],&attr,serve,this)) ++helpers;
        }
        pthread_attr_destroy(&attr);
    }

    ~gather() {
        {
            std::lock_guard<std::mutex> guard(queue);
            stopping = true;
        }
        jobs.notify_all();
        for (unsigned i=0; i<helpers; ++i) pthread_join(threads[i],nullptr);
    }

    void work(std::unique_lock<std::mutex> &guard, bool helper) {
        while (cursor < count) {
            const int pos = cursor++;
            const uint32_t id = (uint32_t)ids[pos];
            float *out = reinterpret_cast<float *>(dst+stride*pos);
            if (++active > peak) peak = active;
            // Do not serialize remote page faults. k35_read retains all
            // archive checks, the packed row cache and scalar arithmetic.
            guard.unlock();
            GGML_ASSERT(k35_read(path,id,out));
            guard.lock();
            if (helper) ++delegated;
            --active;
            if (--pending == 0) complete.notify_one();
        }
    }

    void run(const char *archive, int n, const int32_t *input, char *output,
             size_t output_stride, int outer) {
        std::lock_guard<std::mutex> one(submit);
        using clock_type = std::chrono::steady_clock;
        const auto start = clock_type::now();
        for (int j=0; j<n; ++j) GGML_ASSERT(input[j]>=0 && input[j]<320001536);
        std::unique_lock<std::mutex> guard(queue);
        path=archive;
        ids=input;
        dst=output;
        stride=output_stride;
        cursor=0;
        pending=count=n;
        jobs.notify_all();
        // On resource-constrained systems this also handles zero helpers.
        work(guard,false);
        complete.wait(guard,[&]{return pending==0;});
        GGML_ASSERT(active==0 && cursor==count);
        path=nullptr;
        ids=nullptr;
        dst=nullptr;
        ++batches;
        rows+=(unsigned)n;
        ns+=std::chrono::duration_cast<std::chrono::nanoseconds>(clock_type::now()-start).count();
        if (batches==1) std::fprintf(stderr,"K3MOD_ARCHIVE_ONLY\n");
        std::fprintf(stderr,"K16_PLE workers=%u batches=%llu rows=%llu parallel_rows=%llu "
            "fallbacks=%llu ns=%llu peak=%d outer=%d\n",
            helpers+1,batches,rows,delegated,helpers ? 0ULL : batches,ns,peak,outer);
    }
};
}
