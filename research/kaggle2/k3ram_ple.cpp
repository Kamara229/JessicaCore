// Read K37A rows directly in ggml-cpu/ops.cpp. The archive is immutable
// for the lifetime of a server. Never fall back to the original GGUF row.
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_set>
#include <sys/mman.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

struct k37_ple {
    const uint8_t *data = nullptr;
    size_t length = 0;
    uint32_t n = 0;
    float table[384] = {};
    std::atomic<uint64_t> hits{0};
    std::mutex log_lock;

    // Count completed decodes only. A miss always terminates the server.
    // Serialize only periodic reports and fatal errors, never row decoding.
    void report(unsigned misses = 0) {
        std::lock_guard<std::mutex> guard(log_lock);
        const unsigned long long done = hits.load(std::memory_order_relaxed);
        std::fprintf(stderr, "K37_PLE requests=%llu hits=%llu misses=%u\n",
                     done + misses, done, misses);
        std::fflush(stderr);
    }
    [[noreturn]] void fail() {
        report(1);
        std::abort();
    }
    uint32_t word(size_t pos) const {
        uint32_t v;
        std::memcpy(&v, data+pos, 4);
        return v;
    }
    explicit k37_ple(const char *path) {
        if (!path) fail();
        int fd = open(path, O_RDONLY);
        struct stat st{};
        if (fd < 0 || fstat(fd, &st) || st.st_size < 792) fail();
        length = (size_t)st.st_size;
        data = (const uint8_t *)mmap(nullptr, length, PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd);
        if (data == MAP_FAILED) fail();
#ifdef MADV_RANDOM
        // Sparse embedding lookups should not trigger sequential read-ahead.
        (void)madvise((void *)data, length, MADV_RANDOM);
#endif
        if (std::memcmp(data, "K37A", 4) || word(4)!=160 ||
            word(8)!=4 || word(12)!=5 || word(20)!=32) fail();
        n = word(16);
        if (!n || length != 792ULL + 26ULL*n) fail();
        for (unsigned j=0; j<384; ++j) {
            uint16_t h;
            std::memcpy(&h, data+24+2*j, 2);
            if ((h & 0x7c00u)==0x7c00u) fail();
            table[j] = GGML_FP16_TO_FP32(h);
            if (j>=128 && (table[j]<0 || (j>128 && table[j]<table[j-1]))) fail();
        }
    }
    bool row(uint32_t id, float *out) {
        if (id>=n || !out) fail();
        const uint8_t *p = data + 792ULL + 26ULL*id;
        const float scale = table[128 + *p++];
        // Eight 5-bit symbols occupy exactly five bytes. Read no padding,
        // including when the archive ends exactly on a page boundary.
        for (unsigned block=0; block<5; ++block, p+=5) {
            uint32_t low;
            std::memcpy(&low, p, 4);
            const uint64_t bits = low | (uint64_t(p[4]) << 32);
            for (unsigned j=0; j<8; ++j) {
                const unsigned k = ((bits >> (j*5)) & 31u)*4;
                for (unsigned z=0; z<4; ++z) out[32*block+4*j+z]=scale*table[k+z];
            }
        }
        const uint64_t done = hits.fetch_add(1, std::memory_order_relaxed)+1;
        if (done==1 || done%128==0) report();
        return true;
    }
    ~k37_ple() {
        report();
        if (data) munmap((void *)data,length);
    }
};
static bool k35_read(const char *path, uint32_t id, float *out) {
    // Function-local static initialization synchronizes all workers in C++11.
    static k37_ple archive(path);
    return archive.row(id,out);
}
static void k35_trace(const char *path, uint32_t id) {
    static std::mutex lock;
    static std::unordered_set<uint32_t> seen;
    std::lock_guard<std::mutex> guard(lock);
    if (seen.insert(id).second) {
        FILE *f=std::fopen(path,"ab");
        if (!f || std::fwrite(&id,4,1,f)!=1 || std::fclose(f)) std::abort();
    }
}
