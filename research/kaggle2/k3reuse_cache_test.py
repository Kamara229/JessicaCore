"""Exercise the bounded policy on a small real Linux mapping, no model needed."""
from pathlib import Path
import subprocess
import tempfile

HARNESS = r"""
#define _GNU_SOURCE
#include <assert.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
enum { GGML_TYPE_I32=1 };
struct ggml_tensor { void *data; int type; int64_t ne[4]; size_t nb[4]; };
static size_t ggml_nbytes(const struct ggml_tensor *w) { return w->nb[2]*512; }
static bool ggml_is_contiguous(const struct ggml_tensor *w) { return w->nb[3]==ggml_nbytes(w); }

static size_t page, stride, file_offset;
static uintptr_t base;
static int pin[512], fail, releases, file_releases;
static int checked_madvise(void *addr, size_t len, int advice) {
    uintptr_t lo=(uintptr_t)addr;
    assert(len && !(lo%page) && !(len%page));
    if (advice==MADV_DONTNEED) {
        assert(lo>=base && lo+len<=base+512*stride);
        for (int i=0;i<512;++i) {
            if (pin[i]) assert(lo+len<=base+i*stride || lo>=base+(i+1)*stride);
        }
        ++releases;
    } else assert(advice==MADV_WILLNEED || advice==MADV_RANDOM);
    if(fail) return -1;
    return madvise(addr,len,advice);
}
static int checked_fadvise(int fd, off_t offset, off_t len, int advice) {
    assert(advice==POSIX_FADV_DONTNEED && offset>=(off_t)file_offset);
    assert(offset+len<=(off_t)(file_offset+512*stride) && !(offset%page) && !(len%page));
    ++file_releases;
    return posix_fadvise(fd,offset,len,advice);
}
#define madvise checked_madvise
#define posix_fadvise checked_fadvise
#include "k3reuse_cache.inc"
#undef madvise
#undef posix_fadvise

static void run(struct ggml_tensor *w, struct ggml_tensor *ids, int slot) {
    memset(pin,0,sizeof pin);
    unsigned live=0;
    for (int i=0;i<ids->ne[1];++i) for (int j=0;j<ids->ne[0];++j) {
        int id=*(int *)((char *)ids->data+i*ids->nb[1]+4*j);
        if(id>=0 && !pin[id]) { ++live; pin[id]=1; }
    }
    base=(uintptr_t)w->data;
    uint64_t before=k3_hits+k3_misses;
    assert(k3_cache_touch(w,ids,slot));
    assert(k3_hits+k3_misses-before==live);
    unsigned resident=0;
    for (int i=0;i<512;++i) {
        if(pin[i]) assert(k3_slots[slot].keep[i]);
        resident+=k3_slots[slot].keep[i];
    }
    assert(resident<=(live>140?live:140));
}

int main(int argc,char **argv) {
    assert(argc==3);
    assert(!setenv("K3_REUSE","1",1));
    page=(size_t)sysconf(_SC_PAGESIZE);
    stride=page*2+64;
    const size_t span=stride*512;
    const size_t bytes=span*2+page;
    int fd=open(argv[1],O_RDWR|O_CREAT|O_TRUNC,0600);
    assert(fd>=0 && !ftruncate(fd,bytes+page));
    unsigned char *rw=mmap(NULL,bytes,PROT_READ|PROT_WRITE,MAP_SHARED,fd,page);
    unsigned char *ro=mmap(NULL,bytes,PROT_READ,MAP_SHARED,fd,page);
    void *priv=mmap(NULL,bytes,PROT_READ,MAP_PRIVATE,fd,page);
    assert(rw!=MAP_FAILED && ro!=MAP_FAILED && priv!=MAP_FAILED);
    for(size_t i=0;i<bytes;++i) rw[i]=(unsigned char)(17*i+9);
    assert(!msync(rw,bytes,MS_SYNC));
    assert(!munmap(rw,bytes));
    close(fd);
    int32_t route[16][16]={0};
    struct ggml_tensor ids={.data=route,.type=GGML_TYPE_I32,.ne={10,1,1,1},.nb={4,64,64,64}};
    struct ggml_tensor w={.data=priv,.ne={2560,640,512,1},.nb={1,32,stride,span}};
    assert(!k3_cache_touch(&w,&ids,0));
    fd=open(argv[2],O_RDWR|O_CREAT|O_TRUNC,0600);
    assert(fd>=0 && !ftruncate(fd,bytes));
    w.data=mmap(NULL,bytes,PROT_READ,MAP_SHARED,fd,0);
    assert(w.data!=MAP_FAILED && !k3_cache_touch(&w,&ids,0));
    close(fd);
    w.data=ro+96;
    assert(!k3_cache_touch(&w,&ids,144));
    route[0][9]=512;
    assert(!k3_cache_touch(&w,&ids,0));
    route[0][9]=-1;
    file_offset=page+96;
    run(&w,&ids,0);
    assert(k3_hits==0 && k3_misses==1);
    run(&w,&ids,0);
    assert(k3_hits==1 && k3_misses==1);
    for(int t=0;t<240;t++) {
        for(int j=0;j<10;j++) route[0][j]=(j==0?511:(t*19+j)%511);
        run(&w,&ids,0);
        if(t>12) assert(k3_slots[0].keep[511]);
    }
    assert(k3_drops>0 && k3_misses-k3_drops==140);
    ids.ne[1]=16;
    for(int t=0;t<16;t++) for(int j=0;j<10;j++) route[t][j]=t*10+j;
    run(&w,&ids,0);
    ids.ne[1]=1;
    run(&w,&ids,0);
    assert(k3_misses-k3_drops==140 && releases>0 && !file_releases);
    assert(!k3_advice_errors && !k3_probe_errors && k3_first && k3_repeats);
    assert(k3_hits+k3_misses==k3_first+k3_repeats);
    // A genuinely missing interior page of a repeated slice is counted.
    (void)madvise(ro,span,MADV_DONTNEED);
    assert(!posix_fadvise(k3_shard_fd,page,span,POSIX_FADV_DONTNEED));
    uint64_t old_reload=k3_reload_bytes;
    run(&w,&ids,0);
    assert(k3_reload_bytes>=old_reload);
    // Force pressure via a synthetic memory.current during this C-only test.
    assert(!setenv("K3_REUSE","2",1));
    for(int t=0;t<12;t++) {
        for(int j=0;j<10;j++) route[0][j]=(170+t*10+j)%512;
        run(&w,&ids,0);
    }
    assert(file_releases>0 && k3_misses-k3_drops==128);
    assert(!setenv("K3_REUSE","0",1));
    int old_releases=releases;
    assert(k3_cache_touch(&w,&ids,0));
    assert(old_releases==releases);
    assert(!setenv("K3_REUSE","1",1));
    w.data=ro+96+span;
    assert(!k3_cache_touch(&w,&ids,0));
    file_offset+=span;
    fail=1;
    run(&w,&ids,143);
    assert(k3_advice_errors>0);
    for(size_t i=0;i<bytes;i++) assert(ro[i]==(unsigned char)(17*i+9));
    puts("K3REUSE_CACHE_OK");
}
"""

def test_cache():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root/'used').write_text('15100000000')
        code = (Path(__file__).parent/'k3reuse_cache.inc').read_text()
        (root/'k3reuse_cache.inc').write_text(code.replace('/sys/fs/cgroup/memory.current',str(root/'used')))
        (root/'test.c').write_text(HARNESS)
        subprocess.run(['gcc', '-std=c11', '-O2', '-Wall', '-Wextra', '-Werror',
                        '-I', str(Path(__file__).resolve().parent),
                        str(root/'test.c'), '-o', str(root/'test')], check=True, timeout=45)
        subprocess.run([root/'test', root/'sample model.gguf', root/'other.bin'],
                       check=True, timeout=30)


if __name__ == '__main__':
    test_cache()
