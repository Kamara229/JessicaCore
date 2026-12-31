// One immutable shard per process. Ready cache lines contain only original
// page-aligned source bytes. Never hold a set lock across a source read.
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <unistd.h>

enum { K13_SLOTS=512, K13_WIDTH=544*1024, K141_WAYS=4, K141_SETS=128,
       K141_DIRECT=1, K141_BUFFERED=2 };
struct k141_line {
    off_t off;
    size_t len;
    uint64_t check;
    unsigned stamp, score;
};
struct k141_set {
    _Atomic unsigned busy;
    unsigned tick;
    struct k141_line lines[K141_WAYS];
    // Distinct from resident tags. A conflict can only lose admission history.
    struct { off_t off; unsigned len, stamp; } history[1024];
};
static struct k141_set k141_sets[K141_SETS];
static _Atomic uint64_t k13_hits, k13_read, k13_write, k13_errors, k13_conflicts;
static _Atomic uint64_t k141_source_bytes, k141_released, k141_candidates;
static int k13_fd=-1, k141_input=-1, k141_reader=-1;
static int k141_enabled, k141_mode, k141_admit;

static void k13_open(void) {
    const char *path=getenv("K13_CACHE");
    if (!path || !*path) return;
    k141_enabled=1;
    const char *a=getenv("K141_ADMIT");
    if (!a || (strcmp(a,"1") && strcmp(a,"0"))) {
        ++k13_errors;
        return;
    }
    k141_admit=(*a=='1');
    if (!k141_admit) return;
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

// Bind once before starting workers. The pilot and server both receive an
// independently opened O_DIRECT descriptor. A buffered trial must positively
// establish its own open file description, permissions and device/inode.
static int k141_bind(int fd) {
    struct stat src, other;
    const char *m=getenv("K141_MODE");
    int flags=fcntl(fd,F_GETFL);
    if (!k141_enabled || k141_mode || k13_errors || !m || flags<0 ||
        !(flags&O_DIRECT) || (flags&O_ACCMODE)!=O_RDONLY ||
        fstat(fd,&src) || !S_ISREG(src.st_mode) ||
        (k141_admit && (fstat(k13_fd,&other) ||
            (other.st_dev==src.st_dev && other.st_ino==src.st_ino)))) goto bad;
    if (!strcmp(m,"buffered")) {
        char path[64];
        snprintf(path,sizeof path,"/proc/self/fd/%d",fd);
        int b=open(path,O_RDONLY|O_CLOEXEC|O_NONBLOCK);
        if (b<0) goto bad;
        flags=fcntl(b,F_GETFL);
        if (flags<0 || (flags&O_DIRECT) || (flags&O_ACCMODE)!=O_RDONLY ||
            fstat(b,&other) || other.st_dev!=src.st_dev || other.st_ino!=src.st_ino ||
            other.st_size!=src.st_size || posix_fadvise(b,0,0,POSIX_FADV_RANDOM)) {
            close(b);
            goto bad;
        }
        k141_reader=b;
        k141_mode=K141_BUFFERED;
    } else if (!strcmp(m,"direct")) {
        k141_reader=fd;
        k141_mode=K141_DIRECT;
    } else goto bad;
    k141_input=fd;
    return k141_mode;
bad:
    ++k13_errors;
    return 0;
}

static ssize_t k141_source(int fd, void *buf, size_t len, const struct iovec *v, int count, off_t off) {
    if (!k141_enabled)
        return v ? preadv(fd,v,count,off) : pread(fd,buf,len,off);
    if (fd!=k141_input || !k141_mode) {
        ++k13_errors;
        errno=EINVAL;
        return -1;
    }
    ssize_t n=v ? preadv(k141_reader,v,count,off) : pread(k141_reader,buf,len,off);
    if (n>0) {
        k141_source_bytes+=(uint64_t)n;
        if (k141_mode==K141_BUFFERED) {
            // Advise only the completed range. Zero would mean through EOF.
            if (posix_fadvise(k141_reader,off,n,POSIX_FADV_DONTNEED)) ++k13_errors;
            else k141_released+=(uint64_t)n;
        }
    }
    return n;
}

// Scratch integrity check. Full input SHA-256 verification is independent.
static uint64_t k141_check(const unsigned char *p,size_t n) {
    uint64_t sum[4]={1,2,3,4};
    for (size_t j=0;j<n;j+=32) {
        uint64_t w[4];
        memcpy(w,p+j,32);
        for (int k=0;k<4;k++) sum[k]=sum[k]*UINT64_C(65599)+w[k];
    }
    return sum[0]^sum[1]*17^sum[2]*31^sum[3]*67;
}

static unsigned k141_decay(const struct k141_line *c, unsigned now) {
    const unsigned shift=(now-c->stamp)/64;
    return shift>=8 ? 0 : c->score>>shift;
}

static ssize_t k13_read_block(int fd,void *buf,size_t len,off_t off) {
    if (k13_fd<0 || fd!=k141_input || !len || len>K13_WIDTH || len%4096 || off<0 || off%4096)
        return k141_source(fd,buf,len,NULL,0,off);
    const uint64_t h=((uint64_t)off/4096)*UINT64_C(11400714819323198485);
    const unsigned index=h>>57, bucket=(h>>47)&1023;
    struct k141_set *s=&k141_sets[index];
    const off_t base=(off_t)index*K141_WAYS*K13_WIDTH;
    if (atomic_exchange_explicit(&s->busy,1,memory_order_acquire)) {
        ++k13_conflicts;
        return k141_source(fd,buf,len,NULL,0,off);
    }
    unsigned now=++s->tick;
    for (int i=0;i<K141_WAYS;i++) {
        struct k141_line *c=s->lines+i;
        if (c->len!=len || c->off!=off) continue;
        ssize_t got;
        do got=pread(k13_fd,buf,len,base+i*K13_WIDTH); while (got<0 && errno==EINTR);
        if (got==(ssize_t)len && k141_check(buf,len)==c->check) {
            unsigned score=k141_decay(c,now);
            c->score=score<255 ? score+1 : 255;
            c->stamp=now;
            ++k13_hits;
            k13_read+=len;
            atomic_store_explicit(&s->busy,0,memory_order_release);
            return got;
        }
        ++k13_errors;
        c->len=0;
        break;
    }
    // A one-pass scan must neither write nor displace a cached block.
    int seen=s->history[bucket].len==len && s->history[bucket].off==off &&
             now-s->history[bucket].stamp<=256;
    s->history[bucket].off=off;
    s->history[bucket].len=(unsigned)len;
    s->history[bucket].stamp=now;
    atomic_store_explicit(&s->busy,0,memory_order_release);
    ssize_t n=k141_source(fd,buf,len,NULL,0,off);
    if (!seen || n!=(ssize_t)len || atomic_load(&k14_pressure)) return n;

    ++k141_candidates;
    if (atomic_exchange_explicit(&s->busy,1,memory_order_acquire)) {
        ++k13_conflicts;
        return n;
    }
    // Another reader could have published the same key during the miss.
    now=s->tick;
    int victim=-1;
    unsigned least=2, age=0;
    for (int i=0;i<K141_WAYS;i++) {
        const struct k141_line *c=s->lines+i;
        if (c->len==len && c->off==off) {
            victim=-1;
            break;
        }
        if (!c->len) {
            victim=i;
            least=0;
            age=UINT32_MAX;
            continue;
        }
        unsigned score=k141_decay(c,now);
        if (score<least || (score==least && now-c->stamp>age)) {
            victim=i;
            least=score;
            age=now-c->stamp;
        }
    }
    if (victim>=0 && !atomic_load(&k14_pressure)) {
        struct k141_line *c=s->lines+victim;
        c->len=0;
        ssize_t written;
        do written=pwrite(k13_fd,buf,len,base+victim*K13_WIDTH); while (written<0 && errno==EINTR);
        if (written==n) {
            *c=(struct k141_line){off,len,k141_check(buf,len),now,2};
            k13_write+=len;
        } else ++k13_errors;
    }
    atomic_store_explicit(&s->busy,0,memory_order_release);
    return n;
}
