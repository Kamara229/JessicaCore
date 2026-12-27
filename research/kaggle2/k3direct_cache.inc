// Linux, one immutable model per server. Only GGML worker zero calls this
// before the dispatch barrier. Counters measure policy decisions, not faults.
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <unistd.h>
#include <inttypes.h>

static uint64_t k3_hits, k3_misses, k3_drops, k3_advice_errors;

struct k3_cache_slot {
    uintptr_t base;
    size_t stride, page;
    off_t offset;
    uint16_t score[512];
    uint8_t keep[512];
};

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
        if (madvise((void *)start, end-end%s->page-start, MADV_RANDOM)) ++k3_advice_errors;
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
            if (active[id] < 4) ++active[id];
        }
    }
    if (!s->base && !k3_cache_map(s, base, stride)) return false;

    // Decay by 1/16 per projection call. A short burst raises priority,
    // but an old hot set cannot monopolize the budget after a topic switch.
    unsigned hist[256] = {0};
    unsigned count = 0;
    const size_t page = s->page;
    for (int i=0; i<512; ++i) {
        s->score[i] = (uint16_t)(s->score[i]*15/16 + 64*active[i]);
        if (active[i]) {
            if (s->keep[i]) {
                ++k3_hits;
            } else {
                ++k3_misses;
                s->keep[i] = 1;
                // Submit cold reads before the workers enter the dot products.
                const uintptr_t lo = base+i*stride;
                const uintptr_t hi = lo+stride;
                const uintptr_t start = lo-lo%page;
                if (madvise((void *)start, hi+(page-hi%page)%page-start, MADV_WILLNEED))
                    ++k3_advice_errors;
            }
        } else if (s->keep[i]) {
            ++hist[s->score[i]>>4];
        }
        count += s->keep[i];
    }
    // A wide prefill may need more than the budget in a single operation.
    // Never evict a current expert. Recover the budget on the next call.
    if (count <= 105) return true;
    unsigned drop = count-105, threshold = 0;
    while (threshold < 255 && drop > hist[threshold]) drop -= hist[threshold++];
    uint8_t discarded[512] = {0};
    for (int i=0; i<512; ++i) {
        const unsigned bucket = s->score[i]>>4;
        if (s->keep[i] && !active[i] && (bucket < threshold || (bucket == threshold && drop))) {
            if (bucket == threshold) --drop;
            s->keep[i] = 0;
            discarded[i] = 1;
            ++k3_drops;
        }
    }
    for (int i=0; i<512;) {
        if (s->keep[i]) { ++i; continue; }
        const int first = i;
        bool evicted = false;
        while (i<512 && !s->keep[i]) {
            evicted |= discarded[i] != 0;
            ++i;
        }
        if (!evicted) continue;
        // Coalesce runs of inactive neighbors. Only discard pages lying
        // wholly inside the run, never the page of an adjacent live slice.
        uintptr_t lo = base+first*stride, hi = base+i*stride;
        lo += (page-lo%page)%page;
        hi -= hi%page;
        if (madvise((void *)lo, hi-lo, MADV_DONTNEED)) ++k3_advice_errors;
        else if (posix_fadvise(k3_shard_fd, s->offset+(off_t)(lo-base), (off_t)(hi-lo),
                               POSIX_FADV_DONTNEED)) ++k3_advice_errors;
    }
    return true;
}
