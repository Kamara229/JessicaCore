// Linux CPU, single immutable model. Reclaim only entire clean GGUF pages.
// Successful hints do not imply free RAM: Linux can retain its file cache.
#include <pthread.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <inttypes.h>

static int ram_gguf_span(uintptr_t start, uintptr_t end) {
    FILE *maps = fopen("/proc/self/maps", "r");
    if (!maps) return 0;
    char line[4608], mode[5];
    int valid = 0;
    while (fgets(line, sizeof line, maps)) {
        uintptr_t lo, hi;
        uint64_t offset, inode;
        int n = 0;
        if (sscanf(line, "%" SCNxPTR "-%" SCNxPTR " %4s %" SCNx64 " %*s %" SCNu64 " %n",
                   &lo, &hi, mode, &offset, &inode, &n) != 5 || !n || start < lo || end > hi) continue;
        // Pinned llama-mmap.cpp uses MAP_SHARED, PROT_READ. Even a read-only
        // private map might have dirty COW pages left from an earlier mprotect.
        const char *path = line+n;
        size_t len = strlen(path);
        struct stat info;
        if (!strcmp(mode,"r--s") && inode && len > 6 && *path == '/' &&
            !strcmp(path+len-6,".gguf\n")) {
            line[n+len-1] = 0;
            valid = !stat(path,&info) && S_ISREG(info.st_mode) && info.st_ino == inode &&
                    offset <= (uint64_t)info.st_size && end-lo <= (uint64_t)info.st_size-offset;
        }
        break;
    }
    fclose(maps);
    return valid;
}

static void ram_moe(const struct ggml_compute_params *params, struct ggml_tensor *dst) {
    if (params->ith != 0) return;
    const char *enabled = getenv("K3RAM_TRIM");
    if (!enabled || strcmp(enabled,"1")) return;
    const struct ggml_tensor *w = dst->src[0], *ids = dst->src[2];
    if (!w || !w->data || !ids || !ids->data || ids->type != GGML_TYPE_I32 ||
        w->ne[2] != 512 || w->ne[3] != 1 || !ggml_is_contiguous(w) ||
        w->ne[0] <= 0 || w->ne[0] > 4096 || w->ne[1] <= 0 || w->ne[1] > 4096 ||
        w->ne[0]*w->ne[1] != 1638400 || ids->ne[0] < 1 || ids->ne[0] > 512 ||
        ids->ne[1] < 1 || ids->ne[1] > 1024 || ids->ne[2] != 1 || ids->ne[3] != 1) return;
    int layer, n = 0;
    char name[5];
    if (sscanf(w->name,"blk.%2d.ffn_%4[a-z]_exps.weight%n",&layer,name,&n) != 2 ||
        !n || w->name[n] || layer < 0 || layer >= 48) return;
    int proj = !strcmp(name,"down") ? 0 : !strcmp(name,"gate") ? 1 : !strcmp(name,"up") ? 2 : -1;
    uintptr_t base = (uintptr_t)w->data;
    size_t stride = w->nb[2];
    if (proj < 0 || !stride || stride > (UINTPTR_MAX-base)/512 || ggml_nbytes(w) != 512*stride) return;

    // One bitmap per tensor. No barrier: the current experts are always
    // retained, including every expert still being read by other workers.
    struct ram_window {
        uintptr_t base;
        size_t stride;
        unsigned calls;
        unsigned char hot[512];
    };
    static struct ram_window windows[48][3];
    static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
    static unsigned long long sweeps, ranges, errors, skipped;
    pthread_mutex_lock(&lock);
    struct ram_window *win = &windows[layer][proj];
    if (win->base != base || win->stride != stride) {
        memset(win,0,sizeof *win);
        win->base = base;
        win->stride = stride;
    }
    for (int64_t t=0; t<ids->ne[1]; ++t) {
        for (int64_t j=0; j<ids->ne[0]; ++j) {
            int32_t id;
            memcpy(&id,(const char*)ids->data+t*ids->nb[1]+j*ids->nb[0],sizeof id);
            if (id>=0 && id<512) win->hot[id]=1;
        }
    }
    if (++win->calls == 12) {
        ++sweeps;
        long page = sysconf(_SC_PAGESIZE);
        if (page<=0 || !ram_gguf_span(base,base+512*stride)) {
            ++skipped;
        } else {
            for (unsigned i=0; i<512;) {
                if (win->hot[i]) { ++i; continue; }
                uintptr_t lo=base+i*stride;
                while (i<512 && !win->hot[i]) ++i;
                uintptr_t hi=base+i*stride;
                if (lo % page) lo += page-lo%page;
                hi -= hi%page;
                if (hi>lo) {
                    if (madvise((void*)lo,hi-lo,MADV_DONTNEED)==0) ++ranges;
                    else ++errors;
                }
            }
        }
        win->calls = 0;
        memset(win->hot,0,sizeof win->hot);
        if (sweeps==1 || sweeps%144==0) {
            fprintf(stderr,"K3RAM_TRIM sweeps=%llu ranges=%llu errors=%llu skipped=%llu\n",
                    sweeps,ranges,errors,skipped);
        }
    }
    pthread_mutex_unlock(&lock);
}
