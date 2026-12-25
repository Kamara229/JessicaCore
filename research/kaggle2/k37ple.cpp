// Inserted in ggml-cpu/ops.cpp. K37A is a dense, read-only table.
// A requested row is either decoded here or terminates the candidate run.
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
    uint64_t requests = 0, hits = 0, misses = 0;
    std::mutex lock;
    void report() const {
        std::fprintf(stderr, "K37_PLE requests=%llu hits=%llu misses=%llu\n",
            (unsigned long long)requests, (unsigned long long)hits, (unsigned long long)misses);
        std::fflush(stderr);
    }
    [[noreturn]] void fail() {
        ++misses;
        report();
        std::abort();
    }
    uint32_t word(size_t pos) const {
        uint32_t v;
        std::memcpy(&v, data+pos, 4);
        return v;
    }
    void init(const char *path) {
        int fd = open(path, O_RDONLY);
        struct stat st{};
        if (fd < 0 || fstat(fd, &st) || st.st_size < 792) fail();
        length = (size_t)st.st_size;
        data = (const uint8_t *)mmap(nullptr, length, PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd);
        if (data == MAP_FAILED || std::memcmp(data, "K37A", 4) ||
            word(4)!=160 || word(8)!=4 || word(12)!=5 || word(20)!=32) fail();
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
    bool row(const char *path, uint32_t id, float *out) {
        // Keep counters coherent even when multiple ggml workers request the same ID.
        std::lock_guard<std::mutex> guard(lock);
        ++requests;
        if (!data) init(path);
        if (id>=n || !out) fail();
        const uint8_t *p = data + 792ULL + 26ULL*id;
        const float scale = table[128 + *p++];
        for (unsigned j=0; j<40; ++j) {
            const unsigned bit=5*j, b=bit/8, shift=bit%8;
            unsigned v=p[b];
            if (shift>3) v|=unsigned(p[b+1])<<8;
            const unsigned k=((v>>shift)&31u)*4;
            for (unsigned z=0; z<4; ++z) out[4*j+z]=scale*table[k+z];
        }
        ++hits;
        if (requests==1 || requests%128==0) report();
        return true;
    }
    ~k37_ple() {
        report();
        if (data) munmap((void *)data,length);
    }
};
static bool k35_read(const char *path, uint32_t id, float *out) {
    static k37_ple archive;
    return archive.row(path,id,out);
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
