// Secondary storage for single aligned reads. Source descriptors are read-only.
// Never alias pool buffers, speculative siblings or GGUF mappings. A collision
// bypasses the cache. Only completed writes publish a tag. A new server starts
// with empty tags and reuses the same bounded private scratch file.
#include <stdint.h>
#include <stdatomic.h>
#include <sys/stat.h>
#include <unistd.h>
#include <fcntl.h>
#include <stdlib.h>
#include <errno.h>
#include <string.h>
enum { K13_SLOTS=512, K13_WIDTH=544*1024 };
struct k13_line {
    _Atomic unsigned busy;
    off_t off;
    size_t len;
    uint64_t check;
};
static struct k13_line k13_lines[K13_SLOTS];
static _Atomic uint64_t k13_hits, k13_read, k13_write, k13_errors, k13_conflicts;
static int k13_fd=-1;

static void k13_open(void) {
    const char *path=getenv("K13_CACHE");
    if (!path || !*path) return;
    int fd=open(path,O_RDWR|O_CLOEXEC|O_DIRECT|O_NOFOLLOW|O_NONBLOCK);
    struct stat st;
    if (fd<0 || fstat(fd,&st) || !S_ISREG(st.st_mode) || st.st_nlink!=1 ||
        st.st_uid!=geteuid() || (st.st_mode&077) || st.st_size>K13_SLOTS*K13_WIDTH) {
        if (fd>=0) close(fd);
        ++k13_errors;
        return;
    }
    k13_fd=fd;
}

// Cheap scratch corruption detection. The immutable source and PLE undergo
// independent full SHA-256 checks. Aligned requests are multiples of 4096.
static uint64_t k13_check(const unsigned char *p,size_t n) {
    uint64_t sum[4]={1,2,3,4};
    for (size_t j=0;j<n;j+=32) {
        uint64_t w[4];
        memcpy(w,p+j,32);
        for (int k=0;k<4;k++) sum[k]=sum[k]*UINT64_C(65599)+w[k];
    }
    return sum[0]^sum[1]*17^sum[2]*31^sum[3]*67;
}

static ssize_t k13_read_block(int fd,void *buf,size_t len,off_t off) {
    if (k13_fd<0 || !len || len>K13_WIDTH || len%4096 || off<0 || off%4096)
        return pread(fd,buf,len,off);
    uint64_t x=(uint64_t)off/4096;
    const unsigned slot=(unsigned)((x*UINT64_C(11400714819323198485))>>55);
    const off_t pos=(off_t)slot*K13_WIDTH;
    struct k13_line *c=k13_lines+slot;
    if (atomic_exchange_explicit(&c->busy,1,memory_order_acquire)) {
        ++k13_conflicts;
        return pread(fd,buf,len,off);
    }
    if (c->len==len && c->off==off) {
        ssize_t got=pread(k13_fd,buf,len,pos);
        if (got==(ssize_t)len && k13_check(buf,len)==c->check) {
            ++k13_hits;
            k13_read+=len;
            atomic_store_explicit(&c->busy,0,memory_order_release);
            return got;
        }
        ++k13_errors;
        c->len=0;
    }
    ssize_t n=pread(fd,buf,len,off);
    int saved=errno;
    if (n==(ssize_t)len) {
        c->len=0;
        if (pwrite(k13_fd,buf,len,pos)==n) {
            c->off=off;
            c->check=k13_check(buf,len);
            c->len=len;
            k13_write+=len;
        } else ++k13_errors;
    }
    atomic_store_explicit(&c->busy,0,memory_order_release);
    errno=saved;
    return n;
}
