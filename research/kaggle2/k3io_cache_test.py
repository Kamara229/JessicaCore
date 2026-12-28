"""Exercise the exact assembled cache against two real, read-only Linux mappings."""
from pathlib import Path
import subprocess
import tempfile


HARNESS = r"""
#define _GNU_SOURCE
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#define GGML_ASSERT(x) assert(x)
enum { GGML_TYPE_I32=1 };
struct ggml_tensor { void *data; int type; int64_t ne[4]; size_t nb[4]; };
static size_t ggml_nbytes(const struct ggml_tensor *w) { return w->nb[2]*512; }
static bool ggml_is_contiguous(const struct ggml_tensor *w) { return w->nb[3]==ggml_nbytes(w); }

static uint64_t read_calls;
static ssize_t observed_pread(int fd, void *buf, size_t n, off_t off) {
    ++read_calls;
    return pread(fd,buf,n,off);
}
#define pread observed_pread
#include "assembled.inc"
#undef pread

static void pressure(const char *path, const char *bytes) {
    FILE *f=fopen(path,"w");
    assert(f && fprintf(f,"%s\n",bytes)>0 && !fclose(f));
}

static void run(int slot, unsigned char *base, size_t stride, int32_t *route,
                int width, int batch, int workers) {
    struct ggml_tensor w={.data=base,.ne={2560,640,512,1},.nb={1,32,stride,512*stride}};
    struct ggml_tensor ids={.data=route,.type=GGML_TYPE_I32,.ne={width,batch,1,1},
                            .nb={4,4u*width,4u*width*batch,4u*width*batch}};
    const struct kio_slot *c=&kio_slots[slot];
    unsigned char live[512]={0};
    unsigned hits=0, misses=0, reloads=0;
    for (int i=0;i<width*batch;i++) {
        const int e=route[i];
        if (e<0 || live[e]) continue;
        live[e]=1;
        if (c->cell_of[e]) ++hits;
        else {
            ++misses;
            reloads+=!!k3_slots[slot].seen[e];
        }
    }
    uint64_t h=k3_hits, m=k3_misses, r=k3_reload, rb=k3_reload_bytes;
    uint64_t calls=read_calls, bytes=atomic_load(&kio_read_bytes);
    assert(k3_cache_touch(&w,&ids,slot));
    assert(kio_n==(int)misses && k3_hits-h==hits && k3_misses-m==misses);
    assert(k3_reload-r==reloads && k3_reload_bytes-rb==reloads*stride);
    // Workers own disjoint queue indices. Execute in reverse order to expose
    // any dependency on worker zero filling before the other workers.
    for (int ith=workers-1;ith>=0;--ith) k3_fill(slot,ith,workers);
    if (!misses) assert(calls==read_calls && bytes==atomic_load(&kio_read_bytes));
    assert(atomic_load(&kio_direct_reads)+atomic_load(&kio_buffered_reads)==k3_misses);
    unsigned used=0;
    unsigned char occupied[KIO_MAX]={0};
    for (int i=0;i<512;i++) {
        if (c->cell_of[i]) {
            unsigned key=c->cell_of[i]-1;
            assert(key<KIO_MAX && !occupied[key]);
            occupied[key]=1;
            ++used;
        }
        if (!live[i]) continue;
        const unsigned char *orig=base+i*stride;
        const unsigned char *packed=k3_data(slot,i,orig);
        assert(packed!=orig && !memcmp(packed,orig,stride));
        if (c->cell_of[i]) {
            size_t skip=(k3_slots[slot].offset+(off_t)(i*stride))%4096;
            assert(packed==c->arena+(c->cell_of[i]-1)*c->cell+skip);
        } else {
            assert((uintptr_t)packed>=(uintptr_t)kio_scratch);
            assert((uintptr_t)packed+stride<=(uintptr_t)kio_scratch+512*KIO_WIDTH);
        }
    }
    assert(used==c->used && used<=c->limit);
}

int main(int argc, char **argv) {
    assert(argc==5 && sysconf(_SC_PAGESIZE)==4096);
    int mode=atoi(argv[3]), buffered=atoi(argv[4]);
    assert(!setenv("K3_REUSE",argv[3],1) && !setenv("K3_GROUP_USAGE",argv[2],1));
    pressure(argv[2],"1000000000");
    assert(k3_mode()==mode);
    if (buffered) atomic_store(&kio_no_direct,1);

    // The second tensor ends at EOF in the middle of a page. The two
    // unaligned strides exercise different skip values and aligned read spans.
    const size_t page=4096, head=96, s0=2*page+94, s1=3*page-112;
    const size_t bytes=head+512*(s0+s1);
    int fd=open(argv[1],O_RDWR|O_CREAT|O_EXCL,0600);
    assert(fd>=0 && !ftruncate(fd,(off_t)(page+bytes)));
    unsigned char *data=mmap(NULL,bytes,PROT_READ|PROT_WRITE,MAP_SHARED,fd,page);
    assert(data!=MAP_FAILED);
    uint32_t rng=0x4bc3cb21u;
    for (size_t j=0;j<bytes;j++) {
        rng^=rng<<13; rng^=rng>>17; rng^=rng<<5;
        data[j]=(unsigned char)rng;
    }
    assert(!msync(data,bytes,MS_SYNC) && !munmap(data,bytes) && !close(fd));
    fd=open(argv[1],O_RDONLY);
    assert(fd>=0);
    data=mmap(NULL,bytes,PROT_READ,MAP_SHARED,fd,page);
    assert(data!=MAP_FAILED && !close(fd));
    unsigned char *a=data+head, *b=a+512*s0;
    int32_t hot[]={511,0,511,-1,17,511}, broad[512];
    for (int j=0;j<512;j++) broad[j]=j;
    run(0,a,s0,hot,3,2,4);
    assert(k3_first==3 && k3_misses==3 && k3_hits==0);
    uint64_t cold=read_calls;
    for (int t=0;t<435;t++) run(0,a,s0,hot,3,2,4);
    assert(cold==read_calls && k3_hits==435*3);
    const unsigned max_keep=mode==3 ? 140 : 150;
    assert(kio_slots[0].limit==max_keep);

    // All 512 unique routes are live at once. In LRU mode 511 is a
    // hit evicted on this dispatch and must survive in scratch. Adaptive
    // mode keeps it because of its high historical frequency.
    run(0,a,s0,broad,32,16,4);
    assert(kio_slots[0].used==max_keep && kio_bypass>0);
    assert(!!kio_slots[0].cell_of[511]==(mode==4));
    run(143,b,s1,broad,32,16,7);
    assert(kio_n==512 && kio_slots[143].used==max_keep);
    assert(atomic_load(&kio_checks)==2 && kio_probe_bytes==s0+s1);
    int32_t evicted=0;
    while (evicted<512 && kio_slots[0].cell_of[evicted]) ++evicted;
    assert(evicted<512);
    run(0,a,s0,&evicted,1,1,4);
    assert(kio_n==1 && k3_reload_bytes==s0);
    run(0,a,s0,hot,3,2,4);
    pressure(argv[2],"15500000000");
    uint64_t old=kio_resident;
    for (int i=0;i<145;i++) run(0,a,s0,hot,3,2,4);
    run(143,b,s1,broad,32,16,4);
    const unsigned min_keep=mode==3 ? 140 : 96;
    assert(kio_slots[0].limit==min_keep && kio_slots[143].limit==min_keep);
    assert(kio_resident==min_keep*(kio_slots[0].cell+kio_slots[143].cell));
    if (mode==4) assert(kio_shrinks>0 && kio_resident<old);
    else assert(!kio_shrinks && kio_resident==old);
    assert(k3_drops && k3_reload && !k3_probe_errors && !k3_advice_errors);
    assert(k3_hits+k3_misses==k3_first+k3_repeats && kio_prepared==k3_misses);
    assert(atomic_load(&kio_read_bytes)>=kio_payload_bytes);
    if (buffered) {
        assert(!atomic_load(&kio_direct_reads) && atomic_load(&kio_buffered_reads)==kio_prepared);
        assert(atomic_load(&kio_read_bytes)==kio_payload_bytes);
    } else assert(atomic_load(&kio_direct_reads) || atomic_load(&kio_no_direct));
    printf("K3IO_CACHE_OK mode=%d forced_buffered=%d direct=%" PRIu64 " buffered=%" PRIu64 "\n",
           mode,buffered,atomic_load(&kio_direct_reads),atomic_load(&kio_buffered_reads));
    assert(!munmap(data,bytes));
    return 0;
}
"""


def test_cache():
    from k3io_prepare import cache_source
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root/'assembled.inc').write_text(cache_source())
        (root/'test.c').write_text(HARNESS)
        subprocess.run(['gcc', '-std=c11', '-O2', '-Wall', '-Wextra', '-Werror',
                        root/'test.c', '-o', root/'test'], check=True, timeout=45)
        for mode in ('3', '4'):
            for buffered in ('0', '1'):
                subprocess.run([root/'test', root/f'sample {mode}-{buffered}.gguf',
                                root/'memory.current', mode, buffered], check=True, timeout=45)


if __name__ == '__main__':
    test_cache()
