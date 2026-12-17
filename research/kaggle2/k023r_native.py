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
#include <pthread.h>
struct k22_ix { long pos; uint32_t len; unsigned char mode; };
struct k22_archive {
    FILE * fp; struct k22_ix * ix; uint32_t step,count,bs; uint64_t size;
    unsigned char * enc,*plane,*raw; int64_t cached;
};
struct k22_slot { int matrix,expert; size_t len; uint64_t tick; unsigned refs; unsigned char * data; };
static struct k22_archive k22_arch[12];
static struct k22_slot k22_slots[600];
static pthread_mutex_t k22_mu=PTHREAD_MUTEX_INITIALIZER;
static uint64_t k22_tick,k22_hits,k22_misses,k22_reads,k22_decodes,k22_bytes,k22_matrix_reads[12];
static size_t k22_capacity,k22_used;

typedef size_t (*k22_dec_t)(void *,size_t,const void *,size_t);
typedef unsigned (*k22_err_t)(size_t);
static k22_dec_t k22_dec; static k22_err_t k22_err;
static const char * k22_names[]={"blk.4.ffn_down_exps.weight","blk.6.ffn_down_exps.weight","blk.4.ffn_gate_exps.weight","blk.4.ffn_up_exps.weight","blk.6.ffn_gate_exps.weight","blk.6.ffn_up_exps.weight","blk.8.ffn_down_exps.weight","blk.8.ffn_gate_exps.weight","blk.8.ffn_up_exps.weight","blk.10.ffn_down_exps.weight","blk.10.ffn_gate_exps.weight","blk.10.ffn_up_exps.weight"};
static const char * k22_env[]={"K22_A0","K22_A1","K22_A2","K22_A3","K22_A4","K22_A5","K22_A6","K22_A7","K22_A8","K22_A9","K22_A10","K22_A11"};
_Static_assert(sizeof k22_env/sizeof *k22_env == sizeof k22_names/sizeof *k22_names, "archive key count");
static const uint64_t k22_sizes[]={235929600ULL,235929600ULL,268697600ULL,268697600ULL,216268800ULL,216268800ULL,235929600ULL,216268800ULL,216268800ULL,235929600ULL,216268800ULL,216268800ULL};
static const uint32_t k22_bs[]={18,18,82,82,66,66,18,66,66,18,66,66};
static int k22_matrix(const struct ggml_tensor * t) {
    for(int i=0;i<12;i++)if(strcmp(t->name,k22_names[i])==0 && ggml_nbytes(t)==k22_sizes[i])return i;
    return -1;
}
static void k22_read(void * p,size_t n,FILE * f){GGML_ASSERT(fread(p,1,n,f)==n);}
static void k22_open(int m,const char * path){
    struct k22_archive * a=&k22_arch[m];
    a->fp=fopen(path,"rb");GGML_ASSERT(a->fp);
    char magic[4];k22_read(magic,4,a->fp);GGML_ASSERT(memcmp(magic,"K22X",4)==0);
    k22_read(&a->size,8,a->fp);k22_read(&a->step,4,a->fp);k22_read(&a->count,4,a->fp);k22_read(&a->bs,4,a->fp);
    GGML_ASSERT(a->size==k22_sizes[m] && a->bs==k22_bs[m] && a->step>0 && a->step<=1048576 && a->step%a->bs==0);
    GGML_ASSERT(a->count==(a->size+a->step-1)/a->step);
    a->ix=calloc(a->count,sizeof(*a->ix));GGML_ASSERT(a->ix);
    for(uint32_t i=0;i<a->count;i++){
        struct k22_ix *e=&a->ix[i];k22_read(&e->mode,1,a->fp);k22_read(&e->len,4,a->fp);
        uint64_t rem=a->size-(uint64_t)i*a->step;size_t n=rem<a->step?rem:a->step;
        GGML_ASSERT(e->mode<=1 && e->len>0 && e->len<=n && (e->mode || e->len==n));
        e->pos=ftell(a->fp);GGML_ASSERT(e->pos>=0 && fseek(a->fp,e->len,SEEK_CUR)==0);
    }
    unsigned char footer[32];k22_read(footer,32,a->fp);GGML_ASSERT(fgetc(a->fp)==EOF);
    a->enc=malloc(a->step);a->plane=malloc(a->step);a->raw=malloc(a->step);a->cached=-1;
    GGML_ASSERT(a->enc && a->plane && a->raw);
    if(!k22_dec){
        void * lib=dlopen("libzstd.so.1",RTLD_NOW|RTLD_LOCAL);GGML_ASSERT(lib);
        k22_dec=(k22_dec_t)dlsym(lib,"ZSTD_decompress");k22_err=(k22_err_t)dlsym(lib,"ZSTD_isError");GGML_ASSERT(k22_dec && k22_err);
        const char * cap=getenv("K22_CACHE_MIB");long mb=cap?strtol(cap,NULL,10):64;
        GGML_ASSERT(mb>=32 && mb<=256);k22_capacity=(size_t)mb*1024*1024;
    }
}
static size_t k22_chunk(struct k22_archive *a,uint32_t i){
    GGML_ASSERT(i<a->count);uint64_t rem=a->size-(uint64_t)i*a->step;size_t n=rem<a->step?rem:a->step;
    if(a->cached==(int64_t)i)return n;
    struct k22_ix e=a->ix[i];GGML_ASSERT(fseek(a->fp,e.pos,SEEK_SET)==0);
    if(!e.mode)k22_read(a->raw,n,a->fp);
    else{
        k22_read(a->enc,e.len,a->fp);size_t got=k22_dec(a->plane,n,a->enc,e.len);GGML_ASSERT(!k22_err(got)&&got==n);
        size_t nb=n/a->bs;
        for(size_t j=0;j<nb;j++)for(size_t k=0;k<a->bs;k++)a->raw[j*a->bs+k]=a->plane[k*nb+j];
    }
    a->cached=i;k22_decodes++;k22_bytes+=n;return n;
}
static const char * k22_expert(int matrix,const char *path,uint64_t off,size_t n,int expert){
    GGML_ASSERT(n>0 && n<=2*1024*1024);
    pthread_mutex_lock(&k22_mu);
    struct k22_archive *a=&k22_arch[matrix];if(!a->fp)k22_open(matrix,path);
    GGML_ASSERT(off+n<=a->size && n<=k22_capacity);
    k22_reads++;k22_tick++;k22_matrix_reads[matrix]++;
    int hit=-1,empty=-1;
    for(int j=0;j<600;j++){
        if(!k22_slots[j].data){if(empty<0)empty=j;continue;}
        if(k22_slots[j].matrix==matrix && k22_slots[j].expert==expert){hit=j;break;}
    }
    if(hit>=0){k22_hits++;GGML_ASSERT(k22_slots[hit].len==n);}
    else{
        k22_misses++;
        while(k22_used+n>k22_capacity || empty<0){
            int victim=-1;
            for(int j=0;j<600;j++)if(k22_slots[j].data && k22_slots[j].refs==0 && (victim<0 || k22_slots[j].tick<k22_slots[victim].tick))victim=j;
            GGML_ASSERT(victim>=0);k22_used-=k22_slots[victim].len;free(k22_slots[victim].data);k22_slots[victim].data=NULL;empty=victim;
        }
        hit=empty;struct k22_slot *s=&k22_slots[hit];s->data=malloc(n);GGML_ASSERT(s->data);
        s->matrix=matrix;s->expert=expert;s->len=n;s->refs=0;k22_used+=n;
        size_t done=0;
        while(done<n){
            uint32_t i=(uint32_t)((off+done)/a->step);size_t inner=(off+done)%a->step;
            size_t avail=k22_chunk(a,i)-inner;size_t take=n-done<avail?n-done:avail;
            memcpy(s->data+done,a->raw+inner,take);done+=take;
        }
    }
    k22_slots[hit].tick=k22_tick;
    /* Pin the slot until the caller finishes synchronous vec_dot. */
    k22_slots[hit].refs++;
    const char * result=(const char *)k22_slots[hit].data;
    if(k22_matrix_reads[matrix]<=2 || k22_reads<=12 || k22_reads%256==0)
        fprintf(stderr,"K22_ARCHIVE_KERNEL matrix=%d expert=%d reads=%llu hits=%llu misses=%llu decodes=%llu decoded=%llu cache=%zu\n",matrix,expert,(unsigned long long)k22_reads,(unsigned long long)k22_hits,(unsigned long long)k22_misses,(unsigned long long)k22_decodes,(unsigned long long)k22_bytes,k22_used);
    pthread_mutex_unlock(&k22_mu);
    return result;
}
static void k22_release(int matrix,int expert) {
    pthread_mutex_lock(&k22_mu);
    int found=0;
    for(int j=0;j<600;j++) {
        struct k22_slot *s=&k22_slots[j];
        if(s->data && s->matrix==matrix && s->expert==expert) {
            GGML_ASSERT(s->refs>0);s->refs--;found=1;break;
        }
    }
    GGML_ASSERT(found);
    pthread_mutex_unlock(&k22_mu);
}
'''
s=s.replace(anchor,preamble+"\n"+anchor)
needle='        if (ggml_compute_forward_mul_mat_id_tiled(params, dst, cur_a, cne1, (const int32_t *) &MMID_MATRIX_ROW(cur_a, 0), tiled_scratch)) {'
assert s.count(needle)==1
s=s.replace(needle,'''        const int k22_id=k22_matrix(src0);
        const char * k22_path=k22_id>=0 ? getenv(k22_env[k22_id]) : NULL;
        const bool k22_force=k22_id>=0 && getenv("K22_TARGET");
        if (!k22_force && !k22_path && ggml_compute_forward_mul_mat_id_tiled(params, dst, cur_a, cne1, (const int32_t *) &MMID_MATRIX_ROW(cur_a, 0), tiled_scratch)) {''')
needle='        const char * src0_cur = (const char *) src0->data + cur_a * nb02;'
assert s.count(needle)==1
s=s.replace(needle,needle+'''
        if(k22_path && *k22_path){
            GGML_ASSERT((uint64_t)nb02*ne02==k22_sizes[k22_id]);
            src0_cur=k22_expert(k22_id,k22_path,(uint64_t)cur_a*nb02,nb02,cur_a);
        }''')
# Record actual named CPU graph inputs even if GET_ROWS is not the path.
needle="    // extra_buffer op?\n"
assert s.count(needle)==1
s=s.replace(needle,r'''
    if(getenv("K21_TRACE")){
        for(int j=0;j<GGML_MAX_SRC;j++){
            const struct ggml_tensor * t=tensor->src[j];
            if(t && (strstr(t->name,"per_layer_token_embd") || ggml_nbytes(t)==28800138240ULL)){
                static atomic_int seen=0;
                int n=atomic_fetch_add_explicit(&seen,1,memory_order_relaxed);
                if(n<40)fprintf(stderr,"K22_NGRAM_PATH op=%s src=%s type=%d bytes=%zu dst=%s\n",ggml_op_name(tensor->op),t->name,t->type,ggml_nbytes(t),tensor->name);
            }
        }
    }
'''+needle)
# Release only after all synchronous expert dot products in this thread.
a=s.index("static void ggml_compute_forward_mul_mat_id(")
b=s.index("\n/////////////////////////////////",a)
part=s[a:b]
needle="    }\n\n    ggml_compute_forward_mul_mat_id_scale(params, dst);"
assert part.count(needle)==1
part=part.replace(needle,"        if(k22_path && *k22_path)k22_release(k22_id,cur_a);\n"+needle)
s=s[:a]+part+s[b:]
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
            (std::strstr(src0->name,"per_layer_token_embd") || ggml_nbytes(src0)==28800138240ULL) && nc>=32) {
            static std::mutex trace_mutex;
            static unsigned trace_rows=0;
            std::lock_guard<std::mutex> guard(trace_mutex);
            {
                const float * values=(const float *)((char *)dst->data+i10*nb1+i11*nb2+i12*nb3);
                uint64_t meta[3]={(uint64_t)i01,(uint64_t)(i01*nb01+i11*nb02+i12*nb03),(uint64_t)nc};
                // Deterministic reservoir sampling: cover the entire generation, not
                // merely the first prefill. Store 4096 fixed records.
                const uint64_t seen=(uint64_t)trace_rows++;
                uint64_t z=(seen+1)*UINT64_C(0x9e3779b97f4a7c15);
                z=(z^(z>>30))*UINT64_C(0xbf58476d1ce4e5b9);
                z=(z^(z>>27))*UINT64_C(0x94d049bb133111eb);z^=z>>31;
                const uint64_t slot=seen<4096?seen:z%(seen+1);
                if(slot<4096){
                FILE * f=std::fopen(trace_path,seen==0?"wb+":"rb+");
                if(!f)f=std::fopen(trace_path,"wb+");
                GGML_ASSERT(f && std::fseek(f,(long)(slot*(32+256*4)),SEEK_SET)==0);
                GGML_ASSERT(f);
                GGML_ASSERT(std::fwrite(meta,sizeof(meta),1,f)==1);
                // Deterministic aligned segment within the observed row.
                uint64_t take=nc<256?(uint64_t)nc:256;
                uint64_t at=((uint64_t)(trace_rows*997)%((uint64_t)nc/take))*take;
                GGML_ASSERT(std::fwrite(&at,sizeof(at),1,f)==1);
                float buf[256]={0};std::memcpy(buf,values+at,take*sizeof(float));
                GGML_ASSERT(std::fwrite(buf,sizeof(float),256,f)==256);
                std::fclose(f);
                if(trace_rows<=4 || trace_rows==1024)std::fprintf(stderr,"K21_NGRAM_GATHER row=%lld nc=%lld count=%u\n",(long long)i01,(long long)nc,trace_rows);
                }
            }
        }
''')
s=s[:a]+part+s[b:]
s='#include <mutex>\n#include <cstdlib>\n#include <cstdio>\n#include <cstring>\n#include <cstdint>\n'+s
ops.write_text(s)
model=root/"src/models/qwen4exp.cpp"
s=model.read_text()
needle="    ggml_backend_tensor_set(rows, idx.data(), 0, idx.size()*ggml_element_size(rows));"
assert s.count(needle)==1
s=s.replace(needle,r'''
    // Observe actual runtime row requests, including when a special lazy
    // backend bypasses the generic CPU get_rows implementation.
    if (const char * path=std::getenv("K22_PLE_IDS")) {
        static unsigned recorded=0;
        if(recorded<32768){
            FILE * f=std::fopen(path,"ab");GGML_ASSERT(f);
            const size_t take=std::min(idx.size(),size_t(32768-recorded));
            GGML_ASSERT(std::fwrite(idx.data(),sizeof(int32_t),take,f)==take);
            std::fclose(f);recorded+=take;
            if(recorded<=128 || recorded==32768)
                std::fprintf(stderr,"K22_PLE_IDS rows=%u head_dim=%u\n",recorded,(unsigned)hparams.ple_head_dim);
        }
    }
'''+needle)
model.write_text("#include <cstdlib>\n#include <cstdio>\n"+s)
print("K22R_NATIVE_PATCH_APPLIED",flush=True)
