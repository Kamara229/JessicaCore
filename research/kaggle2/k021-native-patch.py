"""K2-021 opt-in CPU-only experimental hooks; exact archive and activation trace."""
from pathlib import Path
import sys
root=Path(sys.argv[1])
cpu=root/"ggml/src/ggml-cpu/ggml-cpu.c"
ops=root/"ggml/src/ggml-cpu/ops.cpp"
s=cpu.read_text()
anchor="// ggml_compute_forward_mul_mat_id\n"
assert s.count(anchor)==1
preamble=r'''
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <dlfcn.h>

/* Thread-local, bounded scratch; opt-in and fail closed. K21X is little endian:
 * magic, raw bytes u64, step u32, chunk count u32, then mode/u32 size/payload.
 * Each compressed chunk contains byte-plane transposed Q2_0 blocks. */
struct k21_index { long pos; uint32_t len; unsigned char mode; };
static _Thread_local FILE * k21_fp;
static _Thread_local struct k21_index * k21_ix;
static _Thread_local uint32_t k21_step, k21_count;
static _Thread_local uint64_t k21_size;
static _Thread_local unsigned char * k21_encoded, * k21_planes, * k21_raw, * k21_expert;
static _Thread_local size_t k21_expert_cap;
static _Thread_local int64_t k21_cached = -1;
static _Thread_local unsigned long k21_reads = 0, k21_misses = 0;
typedef size_t (*k21_dec_t)(void *,size_t,const void *,size_t);
typedef unsigned (*k21_err_t)(size_t);
static _Thread_local k21_dec_t k21_dec;
static _Thread_local k21_err_t k21_err;
static void k21_read_exact(void * out,size_t n,FILE * f) {
    GGML_ASSERT(fread(out,1,n,f)==n);
}
static void k21_open(const char * path) {
    k21_fp=fopen(path,"rb"); GGML_ASSERT(k21_fp);
    char magic[4];k21_read_exact(magic,4,k21_fp);GGML_ASSERT(memcmp(magic,"K21X",4)==0);
    k21_read_exact(&k21_size,8,k21_fp);k21_read_exact(&k21_step,4,k21_fp);k21_read_exact(&k21_count,4,k21_fp);
    GGML_ASSERT(k21_size==235929600ULL && k21_step%18==0 && k21_step<=1048576 && k21_step>0);
    GGML_ASSERT(k21_count==(k21_size+k21_step-1)/k21_step);
    k21_ix=calloc(k21_count,sizeof(*k21_ix)); GGML_ASSERT(k21_ix);
    for(uint32_t i=0;i<k21_count;i++){
        k21_read_exact(&k21_ix[i].mode,1,k21_fp);k21_read_exact(&k21_ix[i].len,4,k21_fp);
        uint64_t remain=k21_size-(uint64_t)i*k21_step;
        size_t want=remain<k21_step?remain:k21_step;
        GGML_ASSERT(k21_ix[i].mode<=1 && k21_ix[i].len>0 && k21_ix[i].len<=want);
        if(!k21_ix[i].mode)GGML_ASSERT(k21_ix[i].len==want);
        k21_ix[i].pos=ftell(k21_fp);GGML_ASSERT(k21_ix[i].pos>=0);
        GGML_ASSERT(fseek(k21_fp,k21_ix[i].len,SEEK_CUR)==0);
    }
    unsigned char footer[32];k21_read_exact(footer,32,k21_fp);GGML_ASSERT(fgetc(k21_fp)==EOF);
    k21_encoded=malloc(k21_step);k21_planes=malloc(k21_step);k21_raw=malloc(k21_step);
    GGML_ASSERT(k21_encoded && k21_planes && k21_raw);
    void * handle=dlopen("libzstd.so.1",RTLD_NOW|RTLD_LOCAL);GGML_ASSERT(handle);
    k21_dec=(k21_dec_t)dlsym(handle,"ZSTD_decompress");k21_err=(k21_err_t)dlsym(handle,"ZSTD_isError");
    GGML_ASSERT(k21_dec && k21_err);
}
static size_t k21_chunk(uint32_t i) {
    GGML_ASSERT(i<k21_count);
    uint64_t remain=k21_size-(uint64_t)i*k21_step;
    size_t n=remain<k21_step?remain:k21_step;
    if(k21_cached==(int64_t)i)return n;
    struct k21_index e=k21_ix[i];GGML_ASSERT(fseek(k21_fp,e.pos,SEEK_SET)==0);
    if(!e.mode) k21_read_exact(k21_raw,n,k21_fp);
    else {
        k21_read_exact(k21_encoded,e.len,k21_fp);
        size_t got=k21_dec(k21_planes,n,k21_encoded,e.len);
        GGML_ASSERT(!k21_err(got)&&got==n);
        size_t nb=n/18;
        for(size_t j=0;j<nb;j++)for(size_t k=0;k<18;k++)k21_raw[j*18+k]=k21_planes[k*nb+j];
    }
    k21_cached=i;k21_misses++;return n;
}
static const char * k21_read_expert(const char * path,uint64_t off,size_t n,int ith,int expert){
    if(!k21_fp)k21_open(path);
    GGML_ASSERT(off+n<=k21_size && n<=2*1024*1024);
    if(k21_expert_cap<n){free(k21_expert);k21_expert=malloc(n);GGML_ASSERT(k21_expert);k21_expert_cap=n;}
    size_t done=0;
    while(done<n){
        uint32_t i=(uint32_t)((off+done)/k21_step);size_t inner=(off+done)%k21_step;
        size_t avail=k21_chunk(i)-inner;size_t take=n-done<avail?n-done:avail;
        memcpy(k21_expert+done,k21_raw+inner,take);done+=take;
    }
    k21_reads++;
    if(ith==0 && (k21_reads<=8 || k21_reads%256==0))
        fprintf(stderr,"K21_ARCHIVE_KERNEL expert=%d reads=%lu misses=%lu bytes=%zu\n",expert,k21_reads,k21_misses,n);
    return (const char *) k21_expert;
}
'''
s=s.replace(anchor,preamble+"\n"+anchor)
needle='        if (ggml_compute_forward_mul_mat_id_tiled(params, dst, cur_a, cne1, (const int32_t *) &MMID_MATRIX_ROW(cur_a, 0), tiled_scratch)) {'
assert s.count(needle)==1
s=s.replace(needle,'''        const bool k21_target = getenv("K21_TARGET") && strcmp(src0->name,"blk.4.ffn_down_exps.weight")==0 &&
                                ggml_nbytes(src0)==235929600ULL && src0->type==GGML_TYPE_Q2_0;
        const char * k21_path = k21_target ? getenv("K21_ARCHIVE") : NULL;
        if (!k21_target && ggml_compute_forward_mul_mat_id_tiled(params, dst, cur_a, cne1, (const int32_t *) &MMID_MATRIX_ROW(cur_a, 0), tiled_scratch)) {''')
needle='        const char * src0_cur = (const char *) src0->data + cur_a * nb02;'
assert s.count(needle)==1
s=s.replace(needle,needle+'''
        if (k21_path && *k21_path) {
            GGML_ASSERT((uint64_t)nb02*ne02==235929600ULL);
            src0_cur=k21_read_expert(k21_path,(uint64_t)cur_a*nb02,nb02,ith,cur_a);
        }''')
cpu.write_text(s)
s=ops.read_text()
a=s.index("static void ggml_compute_forward_get_rows_q(")
b=s.index("static void ggml_compute_forward_get_rows_f16(",a)
part=s[a:b]
needle='                     (float *) ((char *)  dst->data + i10*nb1  + i11*nb2  + i12*nb3), nc);'
assert part.count(needle)==1
# Trace real row gather outputs. Use a binary fixed record, capped to 64 rows;
# record actual row offset and 256 contiguous dequantized values.
part=part.replace(needle,needle+r'''
        const char * trace_path=std::getenv("K21_TRACE");
        if (trace_path && src0->type==GGML_TYPE_IQ4_NL &&
            std::strcmp(src0->name,"per_layer_token_embd.weight")==0 &&
            ggml_nbytes(src0)==28800138240ULL && nc>=256) {
            static std::mutex trace_mutex;
            static unsigned trace_rows=0;
            std::lock_guard<std::mutex> guard(trace_mutex);
            if(trace_rows<64){
                const float * values=(const float *)((char *)dst->data+i10*nb1+i11*nb2+i12*nb3);
                uint64_t meta[3]={(uint64_t)i01,(uint64_t)(i01*nb01+i11*nb02+i12*nb03),(uint64_t)nc};
                FILE * f=std::fopen(trace_path,"ab");
                GGML_ASSERT(f);
                GGML_ASSERT(std::fwrite(meta,sizeof(meta),1,f)==1);
                // Deterministic aligned segment within the observed row.
                uint64_t at=((uint64_t)(trace_rows*997)%((uint64_t)nc/256))*256;
                GGML_ASSERT(std::fwrite(&at,sizeof(at),1,f)==1);
                GGML_ASSERT(std::fwrite(values+at,sizeof(float),256,f)==256);
                std::fclose(f);trace_rows++;
                if(trace_rows<=4 || trace_rows==64)std::fprintf(stderr,"K21_NGRAM_GATHER row=%lld nc=%lld count=%u\n",(long long)i01,(long long)nc,trace_rows);
            }
        }
''')
s=s[:a]+part+s[b:]
s='#include <mutex>\n#include <cstdlib>\n#include <cstdio>\n#include <cstring>\n#include <cstdint>\n'+s
ops.write_text(s)
print("K21_NATIVE_PATCH_APPLIED",flush=True)
