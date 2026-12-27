"""Exercise the injected expert trimmer on Linux with a temporary synthetic file."""
from pathlib import Path
import subprocess
import tempfile


HARNESS = r"""
#define _GNU_SOURCE
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <unistd.h>
#include <fcntl.h>

struct ggml_compute_params {int ith;};
struct ggml_tensor {
    int type;
    void *data;
    int64_t ne[4];
    size_t nb[4];
    char name[64];
    struct ggml_tensor *src[4];
};
enum { GGML_TYPE_I32=1 };
static size_t ggml_nbytes(const struct ggml_tensor *w) { return w->nb[2]*w->ne[2]; }
static int ggml_is_contiguous(const struct ggml_tensor *w) {return w->nb[3]==ggml_nbytes(w);}

static uintptr_t base;
static size_t stride, calls;
static int checked(void *ptr, size_t size, int advice) {
    uintptr_t lo=(uintptr_t)ptr, hi=lo+size;
    size_t page=(size_t)sysconf(_SC_PAGESIZE);
    assert(lo>=base && hi<=base+512*stride && lo%page==0 && size%page==0);
    assert(size>0 && advice==MADV_DONTNEED);
    const unsigned hot[] = {0,12,54,55,233,511};
    for (size_t i=0;i<sizeof hot/sizeof hot[0];++i) {
        uintptr_t start=base+hot[i]*stride;
        assert(hi<=start || lo>=start+stride);
    }
    calls++;
    return madvise(ptr,size,advice);
}
#define madvise checked
#include "k3ram_moe.c"
#undef madvise

static void batch(struct ggml_tensor *dst,int ith) {
    struct ggml_compute_params params={ith};
    int32_t *id=dst->src[2]->data;
    for(int i=0;i<12;i++) {
        id[0]=i==0 ? 12 : 54;
        id[1]=i==11 ? 55 : 233;
        ram_moe(&params,dst);
    }
}

int main(int argc,char **argv) {
    assert(argc==3);
    const size_t page=(size_t)sysconf(_SC_PAGESIZE);
    stride=page*8+64;
    size_t bytes=stride*512+page;
    int fd=open(argv[1],O_CREAT|O_RDWR|O_TRUNC,0600);
    assert(fd>=0 && !ftruncate(fd,bytes));
    unsigned char *rw=mmap(NULL,bytes,PROT_READ|PROT_WRITE,MAP_SHARED,fd,0);
    unsigned char *ro=mmap(NULL,bytes,PROT_READ,MAP_SHARED,fd,0);
    void *priv=mmap(NULL,bytes,PROT_READ,MAP_PRIVATE,fd,0);
    void *anon=mmap(NULL,bytes,PROT_READ,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
    assert(rw!=MAP_FAILED && ro!=MAP_FAILED && priv!=MAP_FAILED && anon!=MAP_FAILED);
    for(size_t i=0;i<bytes;i++) rw[i]=(unsigned char)(17*i+9);
    assert(memcmp(rw,ro,bytes)==0);
    struct ggml_tensor w={.data=rw,.name="blk.47.ffn_gate_exps.weight",
        .ne={2560,640,512,1},.nb={1,32,stride,512*stride}};
    int32_t route[]={12,54,-1,-1,511,0};
    struct ggml_tensor ids={.type=GGML_TYPE_I32,.data=route,.ne={2,2,1,1},.nb={4,16,32,32}};
    struct ggml_tensor dst={.src={&w,NULL,&ids,NULL}};
    setenv("K3RAM_TRIM","1",1);
    batch(&dst,0);
    w.data=priv; batch(&dst,0);
    w.data=anon; batch(&dst,0);
    w.data=ro+page+32; batch(&dst,0); // extends past the file
    int other=open(argv[2],O_CREAT|O_RDWR|O_TRUNC,0600);
    assert(other>=0 && !ftruncate(other,bytes));
    w.data=mmap(NULL,bytes,PROT_READ,MAP_SHARED,other,0);
    assert(w.data!=MAP_FAILED);
    batch(&dst,0);
    w.data=ro+96; base=(uintptr_t)w.data;
    batch(&dst,1);
    setenv("K3RAM_TRIM","0",1);
    batch(&dst,0);
    setenv("K3RAM_TRIM","1",1);
    w.name[0]='a'; batch(&dst,0); w.name[0]='b';
    assert(!calls);
    batch(&dst,0);
    assert(calls==4);
    assert(memcmp(rw,ro,bytes)==0);
    batch(&dst,0);
    assert(calls==8);
    for(size_t i=0;i<bytes;i++) assert(ro[i]==(unsigned char)(17*i+9));
    puts("K3RAM_MOE_OK");
}
"""


def test_moe():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root/'main.c').write_text(HARNESS)
        exe = root/'moe'
        subprocess.run(['gcc', '-std=c11', '-O2', '-Wall', '-Wextra', '-Werror',
                        '-pthread', '-I', str(Path(__file__).resolve().parent),
                        str(root/'main.c'), '-o', str(exe)], check=True, timeout=45)
        out = subprocess.run([exe, root/'test model.gguf', root/'other.bin'],
                             capture_output=True, text=True, timeout=30)
        assert out.returncode == 0 and 'K3RAM_MOE_OK' in out.stdout, out.stderr


if __name__ == '__main__':
    test_moe()
    print('K3RAM_MOE_OK synthetic')
