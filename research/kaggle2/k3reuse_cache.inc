// Linux, one immutable model per server. Only GGML worker zero calls this
// before the dispatch barrier. Counters measure policy decisions, not faults.
#include <stdlib.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <unistd.h>
#include <inttypes.h>

static uint64_t k3_first, k3_repeats, k3_reload, k3_reload_bytes, k3_probe_errors;
static uint64_t k3_route, k3_file_releases, k3_prefetch_bytes;
static uint64_t k3_hits, k3_misses, k3_drops, k3_advice_errors;

struct k3_cache_slot {
    uintptr_t base;
    size_t stride, page;
    off_t offset;
    uint16_t score[512];
    uint8_t keep[512], seen[512], retired[512];
    unsigned tick;
};

static int k3_mode(void) {
    const char *mode = getenv("K3_REUSE");
    return mode && (*mode=='1'||*mode=='2') ? *mode-'0' : 0;
}

// Reuse keeps clean pages eligible for a second hit after unmapping.
// Packed also trims cold file pages in batches under measured pressure.
static bool k3_pressure(void) {
    static unsigned tick;
    static bool pressure;
    if (tick++ % 24) return pressure;
    const char *path = getenv("K3_GROUP_USAGE");
    FILE *f = fopen(path ? path : "/sys/fs/cgroup/memory.current", "r");
    if (!f) f = fopen("/sys/fs/cgroup/memory/memory.usage_in_bytes", "r");
    uint64_t bytes;
    if (!f || fscanf(f, "%" SCNu64, &bytes)!=1) {
        pressure = true;
        ++k3_advice_errors;
    } else if (bytes >= UINT64_C(14800000000)) pressure = true;
    else if (bytes < UINT64_C(14200000000)) pressure = false;
    if (f) fclose(f);
    return pressure;
}

static struct k3_cache_slot k3_slots[144];
// All 144 expert tensors are in one shard. One shared read-only handle,
// automatically closed on process exit and never inherited across exec.
static int k3_shard_fd = -1;

static bool k3_cache_map(struct k3_cache_slot *s, uintptr_t base, size_t stride) {
    const long p = sysconf(_SC_PAGESIZE);
    if (p <= 0 || stride < 2*(size_t)p || stride > (UINTPTR_MAX-base)/512) return false;
    FILE *maps = fopen("/proc/self/maps", "r");
    if (!maps) return false;
    char line[4608], mode[5];
    bool valid = false;
    while (fgets(line, sizeof line, maps)) {
        uintptr_t lo, hi;
        uint64_t offset, ino;
        unsigned dev_hi, dev_lo;
        int n = 0;
        if (sscanf(line, "%" SCNxPTR "-%" SCNxPTR " %4s %" SCNx64 " %x:%x %" SCNu64 " %n",
                   &lo, &hi, mode, &offset, &dev_hi, &dev_lo, &ino, &n) != 7 || !n ||
            base < lo || base+512*stride > hi) continue;
        char *path = line+n;
        size_t len = strlen(path);
        if (strcmp(mode,"r--s") || !ino || len <= 6 || *path != '/' || strcmp(path+len-6,".gguf\n")) break;
        path[len-1] = 0;
        struct stat st;
        if (stat(path, &st) || !S_ISREG(st.st_mode) || st.st_ino != ino ||
            major(st.st_dev) != dev_hi || minor(st.st_dev) != dev_lo ||
            st.st_size < 0 || offset > (uint64_t)st.st_size ||
            base-lo+512*stride > (uint64_t)st.st_size-offset) break;
        int fd = k3_shard_fd;
        if (fd < 0) fd = open(path, O_RDONLY|O_CLOEXEC|O_NOFOLLOW|O_NONBLOCK);
        if (fd < 0) break;
        struct stat actual;
        if (fstat(fd,&actual) || actual.st_dev != st.st_dev || actual.st_ino != st.st_ino ||
            actual.st_size != st.st_size) {
            if (k3_shard_fd < 0) close(fd);
            break;
        }
        k3_shard_fd = fd;
        s->base = base;
        s->stride = stride;
        s->offset = (off_t)(offset+(base-lo));
        s->page = (size_t)p;
        // Restrict speculative reads to avoid pulling unrelated experts into
        // the page cache. Leave partial pages shared with other tensors alone.
        const uintptr_t start = base+(s->page-base%s->page)%s->page;
        const uintptr_t end = base+512*stride;
        if (k3_mode() && madvise((void *)start, end-end%s->page-start, MADV_RANDOM)) ++k3_advice_errors;
        valid = true;
        break;
    }
    fclose(maps);
    return valid;
}

static bool k3_cache_touch(const struct ggml_tensor *w, const struct ggml_tensor *ids, int slot) {
    if ((unsigned)slot >= 144 || !w || !w->data || !ids || !ids->data ||
        ids->type != GGML_TYPE_I32 || ids->ne[0] < 1 || ids->ne[0] > 512 ||
        ids->ne[1] < 1 || ids->ne[1] > 1024 || ids->ne[2] != 1 || ids->ne[3] != 1 ||
        ids->nb[0] != sizeof(int32_t) || ids->nb[1] < sizeof(int32_t)*(size_t)ids->ne[0] ||
        ids->nb[1] > 1048576 || w->ne[2] != 512 || w->ne[3] != 1 ||
        w->ne[0] <= 0 || w->ne[0] > 4096 || w->ne[1] <= 0 || w->ne[1] > 4096 ||
        w->ne[0]*w->ne[1] != 1638400 || !ggml_is_contiguous(w)) return false;

    struct k3_cache_slot *s = k3_slots+slot;
    const uintptr_t base = (uintptr_t)w->data;
    const size_t stride = w->nb[2];
    if (!stride || stride > (UINTPTR_MAX-base)/512 || ggml_nbytes(w) != 512*stride ||
        (s->base && (s->base != base || s->stride != stride))) return false;
    uint8_t active[512] = {0};
    for (int64_t t=0; t<ids->ne[1]; ++t) {
        for (int64_t j=0; j<ids->ne[0]; ++j) {
            int32_t id;
            memcpy(&id, (const char *)ids->data+t*ids->nb[1]+j*ids->nb[0], sizeof id);
            if (id == -1) continue; // GGML padding
            if ((uint32_t)id >= 512) return false;
            k3_route = (k3_route ^ ((uint64_t)slot*512+(unsigned)id+1)) * UINT64_C(1099511628211);
            if (active[id] < 4) ++active[id];
        }
    }
    if (!s->base && !k3_cache_map(s, base, stride)) return false;

    const int mode = k3_mode();
    const size_t page = s->page;
    const bool trim = mode==2 && k3_pressure();
    // 144 x 140 expert slices average 9.13 GB. Under cgroup pressure
    // reserve extra room for dense weights, PLE, the server and notebook.
    const unsigned target = trim ? 128 : 140;
    const bool sweep = trim && (++s->tick % 3 == 0);
    unsigned count = 0, hist[256] = {0};
    for (int i=0; i<512; ++i) {
        if (active[i]) {
            const uintptr_t addr = base+i*stride;
            const uintptr_t start = addr-addr%page;
            const size_t pages = (addr-start+stride+page-1)/page;
            unsigned char vec[256];
            if (pages>sizeof vec) return false;
            if (s->seen[i]) ++k3_repeats;
            else ++k3_first;
            // Snapshot page-cache residency BEFORE any hint. Count only
            // missing bytes of a previously touched slice as a reload.
            if (mincore((void *)start,pages*page,vec)) {
                ++k3_probe_errors;
            } else {
                size_t missing = 0;
                for (size_t j=0; j<pages; ) {
                    if (vec[j]&1) { ++j; continue; }
                    const size_t first=j;
                    while (j<pages && !(vec[j]&1) && j-first<32) ++j;
                    const uintptr_t lo=start+first*page, hi=start+j*page;
                    missing += (hi>addr+stride ? addr+stride : hi) - (lo<addr ? addr : lo);
                    // 128 KiB windows on a 4 KiB host, including the tail.
                    // A single large WILLNEED can stop at the readahead cap.
                    if (mode) {
                        if (madvise((void *)lo,hi-lo,MADV_WILLNEED)) ++k3_advice_errors;
                        else k3_prefetch_bytes+=hi-lo;
                    }
                }
                if (s->seen[i] && missing) {
                    ++k3_reload;
                    k3_reload_bytes += missing;
                }
            }
            s->seen[i] = 1;
        }
        if (!mode) continue;
        // Keep long-term popularity and update recency on each projection.
        // A wide prompt cannot permanently displace a frequently used slice.
        s->score[i] = (uint16_t)(s->score[i]*63/64 + 32*active[i]);
        if (active[i]) {
            if (s->keep[i]) ++k3_hits;
            else ++k3_misses;
            s->keep[i] = 1;
            s->retired[i] = 0;
        } else if (s->keep[i]) {
            ++hist[s->score[i]>>5];
        }
        count += s->keep[i];
    }
    if (!mode || (count<=target && !sweep)) return true;
    unsigned drop = count>target ? count-target : 0, threshold = 0;
    while (threshold<255 && drop>hist[threshold]) drop -= hist[threshold++];
    uint8_t discarded[512] = {0};
    for (int i=0; i<512; ++i) {
        const unsigned bucket = s->score[i]>>5;
        if (!active[i] && s->keep[i] && (bucket<threshold || (bucket==threshold && drop))) {
            if (bucket==threshold) --drop;
            s->keep[i]=0;
            discarded[i]=s->retired[i]=1;
            ++k3_drops;
        }
    }
    for (int i=0; i<512;) {
        if (s->keep[i]) { ++i; continue; }
        const int first = i;
        bool evicted = false, release = false;
        while (i<512 && !s->keep[i]) {
            evicted |= discarded[i]!=0;
            release |= sweep && s->retired[i]!=0;
            ++i;
        }
        if (!evicted && !release) continue;
        uintptr_t lo = base+first*stride, hi = base+i*stride;
        lo += (page-lo%page)%page;
        hi -= hi%page;
        // Keep boundary pages of neighboring experts intact.
        if (madvise((void *)lo,hi-lo,MADV_DONTNEED)) { ++k3_advice_errors; continue; }
        if (release) {
            if (posix_fadvise(k3_shard_fd, s->offset+(off_t)(lo-base), (off_t)(hi-lo),
                              POSIX_FADV_DONTNEED)) ++k3_advice_errors;
            else {
                ++k3_file_releases;
                memset(s->retired+first,0,i-first);
            }
        }
    }
    return true;
}
