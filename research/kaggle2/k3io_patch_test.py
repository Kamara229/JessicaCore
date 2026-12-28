"""Four-worker GGML dispatch test on synthetic data, no model or network."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import k3io_patch


# Isolate MUL_MAT_ID with the actual pinned tiled C++ implementation, native
# x86 vec_dot and packed kernels. Only the cache and GGML support API are stubs.
SUPPORT = r"""
#include "ggml-cpu-impl.h"
#include "ggml-cpu.h"
#include "ops.h"
#include "tiled/tiled.h"
#include "quants.h"
#include <assert.h>
#include <pthread.h>
#include <stdatomic.h>
#include <sys/mman.h>
#include <immintrin.h>
#include <stdio.h>

enum { NTH=4, K=1024, M=257, E=6, TOKENS=19 };
static pthread_barrier_t barrier;
static struct ggml_tensor w, x, ids, y;
static unsigned char *source, *cache;
static int ready, filled[NTH], tiled, verified, reports;
static atomic_int lookups;
static _Thread_local int barriers;
static bool cached;
float ggml_table_f32_f16[65536];
static const struct ggml_type_traits_cpu type_traits_cpu[GGML_TYPE_COUNT]={
    [GGML_TYPE_Q2_0]={NULL,ggml_vec_dot_q2_0_q8_0,GGML_TYPE_Q8_0,1},
    [GGML_TYPE_IQ2_S]={NULL,ggml_vec_dot_iq2_s_q8_K,GGML_TYPE_Q8_K,1},
    [GGML_TYPE_IQ2_XXS]={NULL,ggml_vec_dot_iq2_xxs_q8_K,GGML_TYPE_Q8_K,1},
};
const struct ggml_type_traits_cpu *ggml_get_type_traits_cpu(enum ggml_type t){return type_traits_cpu+t;}
void ggml_abort(const char *f,int line,const char *fmt,...){fprintf(stderr,"%s:%d %s\n",f,line,fmt);abort();}
float ggml_fp16_to_fp32(ggml_fp16_t h){return _cvtsh_ss(h);}
bool ggml_is_contiguous(const struct ggml_tensor *t){return true;}
int64_t ggml_nelements(const struct ggml_tensor *t){return t->ne[0]*t->ne[1]*t->ne[2]*t->ne[3];}
int64_t ggml_blck_size(enum ggml_type t){
    return t==GGML_TYPE_Q2_0 ? QK2_0 : t==GGML_TYPE_Q8_0 ? QK8_0 : QK_K;
}
size_t ggml_type_size(enum ggml_type t){
    switch(t){
        case GGML_TYPE_Q2_0: return sizeof(block_q2_0);
        case GGML_TYPE_Q8_0: return sizeof(block_q8_0);
        case GGML_TYPE_IQ2_XXS: return sizeof(block_iq2_xxs);
        case GGML_TYPE_IQ2_S: return sizeof(block_iq2_s);
        case GGML_TYPE_Q8_K: return sizeof(block_q8_K);
        default: abort();
    }
}
size_t ggml_row_size(enum ggml_type t,int64_t n){return ggml_type_size(t)*(n/ggml_blck_size(t));}
bool ggml_is_numa(void){return false;}
void ggml_barrier(struct ggml_threadpool *tp){++barriers; pthread_barrier_wait(&barrier);}
void ggml_threadpool_chunk_set(struct ggml_threadpool *tp,int value){abort();}
int ggml_threadpool_chunk_add(struct ggml_threadpool *tp,int value){abort();}
#define ggml_cpu_bf16_to_vec_dot_type(...) abort()
"""

HOOKS = r"""
extern bool k3_packed_rows(enum ggml_type,int,int,float *,const void *,size_t,const void *);
static int k3_slot_of(const struct ggml_tensor *t){assert(t==&w);return 7;}
static void k3_before(const struct ggml_tensor *t,const struct ggml_tensor *i,int slot){
    assert(t==&w && i==&ids && slot==7 && barriers==0);
    ++ready;
}
static void k3_fill(int slot,int ith,int nth){
    assert(cached && slot==7 && ready==1 && nth==NTH && barriers==1);
    // Reorder the experts so using the original byte offset twice cannot work.
    for(int i=ith;i<E;i+=nth) memcpy(cache+(E-1-i)*w.nb[2],source+i*w.nb[2],w.nb[2]);
    ++filled[ith];
}
static void kio_report(void){
    assert(cached && barriers==2);
    for(int i=0;i<NTH;i++) assert(filled[i]==1);
    ++reports;
}
static const void *k3_data(int slot,int e,const void *original){
    assert(cached && slot==7 && barriers==2 && original==(char *)w.data+e*w.nb[2]);
    for(int i=0;i<NTH;i++) assert(filled[i]==1);
    assert(e==5 || e==3 || (e==1 && ids.ne[1]>1));
    atomic_fetch_add(&lookups,1);
    return cache+(E-1-e)*w.nb[2];
}
static void k3_tiled(int slot){assert(slot==7); ++tiled;}
static void k3_verify(int slot,enum ggml_type t,int n,const void *p,size_t stride,
                      const void *a,const float *out,int rows,bool decode,ggml_vec_dot_t dot){
    assert(slot==7 && decode && ids.ne[1]==1);
    ++verified;
}
"""

DRIVER = r"""
static void *worker(void *p){
    ggml_compute_forward_mul_mat_id(p,&y);
    assert(barriers==(cached ? 2 : 1));
    return NULL;
}
static void check(enum ggml_type wt,int tokens){
    const enum ggml_type xt=type_traits_cpu[wt].vec_dot_type;
    const size_t wb=ggml_type_size(wt), xb=ggml_type_size(xt);
    const size_t wr=ggml_row_size(wt,K), xr=ggml_row_size(xt,K), bytes=M*wr*E;
    unsigned char *mapped=mmap(NULL,bytes,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
    assert(mapped!=MAP_FAILED);
    source=malloc(bytes); cache=malloc(bytes);
    unsigned char *act=malloc(tokens*xr);
    assert(source && cache && act);
    for(size_t j=0;j<bytes;j++) source[j]=rand()%256;
    for(size_t j=0;j<bytes;j+=wb) *(uint16_t *)(source+j)=0x3011+j%123;
    for(size_t j=0;j<tokens*xr;j++) act[j]=rand()%127;
    for(size_t j=0;j<tokens*xr;j+=xb){
        if(xt==GGML_TYPE_Q8_K) *(float *)(act+j)=0.83f;
        else *(uint16_t *)(act+j)=0x3412;
    }
    memcpy(mapped,source,bytes);
    float result[2*TOKENS*M], ref[2*TOKENS*M];
    int32_t routes[2*TOKENS];
    for(int j=0;j<tokens;j++){
        routes[2*j]=5;
        routes[2*j+1]=j==0 ? 3 : j<=8 ? 1 : -1;
    }
    w=(struct ggml_tensor){.type=wt,.ne={K,M,E,1},.nb={wb,wr,wr*M,bytes},.data=mapped};
    x=(struct ggml_tensor){.type=xt,.ne={K,1,tokens,1},.nb={xb,xr,xr,xr*tokens},.data=act};
    ids=(struct ggml_tensor){.type=GGML_TYPE_I32,.ne={2,tokens,1,1},.nb={4,8,8*tokens,8*tokens},.data=routes};
    y=(struct ggml_tensor){.type=GGML_TYPE_F32,.ne={M,2,tokens,1},.nb={4,4*M,8*M,8*M*tokens},
                           .data=result,.src={&w,&x,&ids}};
    const size_t ws=ggml_tiled_wdata_size(NTH,&y)+65536;
    void *scratch=NULL;
    assert(!posix_memalign(&scratch,64,ws));
    for(int mode=0;mode<=4;mode++){
        char name[2]={'0'+mode,0};
        assert(!setenv("K3_REUSE",name,1));
        cached=mode>=3;
        // Any direct read of the original in a cache arm faults immediately.
        assert(!mprotect(mapped,bytes,cached ? PROT_NONE : PROT_READ));
        memset(cache,0,bytes);
        memset(filled,0,sizeof filled);
        memset(result,0xff,sizeof result);
        ready=tiled=verified=lookups=reports=0;
        pthread_t threads[NTH];
        struct ggml_compute_params params[NTH];
        for(int i=0;i<NTH;i++){
            params[i]=(struct ggml_compute_params){.ith=i,.nth=NTH,.wdata=scratch,.wsize=ws};
            assert(!pthread_create(threads+i,NULL,worker,params+i));
        }
        for(int i=0;i<NTH;i++) assert(!pthread_join(threads[i],NULL));
        assert(w.data==mapped && y.src[0]==&w && w.ne[2]==E && w.nb[3]==bytes);
        assert(reports==cached);
        assert(ready==1 && verified==(mode>=2 && tokens==1));
        assert(tiled==(wt!=GGML_TYPE_Q2_0 && tokens==TOKENS ? 2 : 0));
        assert(lookups==(cached ? NTH*(tokens==1 ? 2 : 3) : 0));
        for(int i=0;i<2*tokens*M;i++) assert(isfinite(result[i]));
        if(!mode) memcpy(ref,result,y.nb[3]);
        else assert(!memcmp(ref,result,y.nb[3]));
    }
    free(scratch); free(act); free(cache); free(source); munmap(mapped,bytes);
}
int main(void){
    unsetenv("GGML_CPU_TILED_MM"); unsetenv("GGML_CPU_TILED_MM_FORCE");
    assert(!pthread_barrier_init(&barrier,NULL,NTH));
    for(int i=0;i<65536;i++) ggml_table_f32_f16[i]=_cvtsh_ss(i);
    const enum ggml_type types[]={GGML_TYPE_Q2_0,GGML_TYPE_IQ2_XXS,GGML_TYPE_IQ2_S};
    for(int i=0;i<3;i++){check(types[i],1);check(types[i],TOKENS);}
    pthread_barrier_destroy(&barrier);
    puts("K3_IO_DISPATCH_BIT_EXACT workers=4 modes=5 formats=3");
}
"""


class Dispatch(unittest.TestCase):
    def test_protected_mapping(self):
        src = Path(os.environ["K3_LLAMA_SRC"]).resolve()
        ggml = src / "ggml"
        cpu = ggml / "src/ggml-cpu"
        here = Path(__file__).resolve().parent
        kernels = "\n".join((here / f"k3direct_{name}.inc").read_text() for name in ("q2", "iq"))
        with tempfile.TemporaryDirectory() as tmp:
            tree = Path(tmp)
            dest = tree / "ggml/src/ggml-cpu"
            (dest / "arch/x86").mkdir(parents=True)
            for f in ("ggml-cpu.c", "arch/x86/quants.c"):
                shutil.copyfile(cpu / f, dest / f)
            with patch.multiple(k3io_patch, create=True, K3_KERNELS=kernels, K3_DISPATCH=HOOKS):
                self.assertEqual(len(k3io_patch.patch_moe37(tree)), 64)
            body = (dest / "ggml-cpu.c").read_text()
            start = body.index("#define MMID_MATRIX_ROW(")
            stop = body.index("static void ggml_compute_forward(", start)
            (tree / "dispatch.c").write_text(SUPPORT + body[start:stop] + DRIVER)
            flags = ["-D_GNU_SOURCE", "-O2", "-mf16c", "-mfma", "-mavx2", "-pthread",
                     "-fno-strict-aliasing", "-ffunction-sections", "-fdata-sections"]
            flags += ["-I" + str(d) for d in (ggml/"include", ggml/"src", cpu, cpu/"arch/x86")]
            for f in (tree / "dispatch.c", dest / "arch/x86/quants.c"):
                subprocess.run(["gcc", *flags, "-c", f, "-o", tree / (f.stem + ".o")], check=True)
            subprocess.run(["g++", *flags, cpu/"tiled/tiled.cpp", cpu/"tiled/tiled-kernel.cpp",
                            tree/"dispatch.o", tree/"quants.o", "-Wl,--gc-sections", "-o", tree/"test"],
                           check=True)
            subprocess.run([tree/"test"], check=True, timeout=20)


if __name__ == "__main__":
    unittest.main()
