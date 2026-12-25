// Capture MMID activations for a fixed set of layers. Reconstructed FP32
// slices are for behavioural ablation only. Never write to original files.
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <errno.h>
#include <unistd.h>
static void kamara37_mmid(const struct ggml_compute_params * params,struct ggml_tensor *dst) {
    const char * trace = getenv("K37_TRACE");
    const char * patch = getenv("K37_SLICES");
    if (!trace && !patch) return;
    const struct ggml_tensor *w=dst->src[0], *x=dst->src[1], *ids=dst->src[2];
    if(!w || !x || !ids || w->ne[2]!=512 || ids->type!=GGML_TYPE_I32 || dst->type!=GGML_TYPE_F32 ||
      (x->type!=GGML_TYPE_F32 && x->type!=GGML_TYPE_BF16) || x->ne[0]>4096 || x->ne[0]<1 || x->ne[1]<1) return;
    int layer=-1;
    const char * prefix = strstr(w->name,"blk.");
    if (!prefix || sscanf(prefix,"blk.%d.",&layer)!=1) return;
    int block=layer==0?0:layer==4?1:layer==18?2:layer==31?3:layer==47?4:-1;
    if (block<0) return;
    int proj=strstr(prefix,"ffn_down_exps")?0:strstr(prefix,"ffn_gate_exps")?1:strstr(prefix,"ffn_up_exps")?2:-1;
    if(proj<0) return;
    // Synchronize all workers before editing a finished expert result.
    ggml_barrier(params->threadpool);
    if (params->ith==0) {
        static uint32_t seen[5][3][512];
        static const float * weights[5][3][512];
        static int attempted[5][3][512];
        const char * name=proj==0?"down":proj==1?"gate":"up";
        const int width=(int)x->ne[0], height=(int)dst->ne[0];
        float xs[4096];
        FILE *f=trace?fopen(trace,"ab"):NULL;
        if(trace) GGML_ASSERT(f!=NULL);
        static unsigned long routed=0, changed=0;
        for(int64_t t=0;t<ids->ne[1];t++) {
            for(int64_t j=0;j<ids->ne[0];j++) {
                int32_t e=*(const int32_t*)((const char*)ids->data+t*ids->nb[1]+j*ids->nb[0]);
                if(e<0 || e>=512) continue;
                routed++;
                const float *mat=NULL;
                if(patch){
                    if(!attempted[block][proj][e]) {
                        char path[1024];
                        int cnt=snprintf(path,sizeof(path),"%s/%d_%s_%d.bin",patch,layer,name,e);
                        GGML_ASSERT(cnt>0 && (size_t)cnt<sizeof(path));
                        int fd=open(path,O_RDONLY);
                        if(fd>=0) {
                            size_t len=(size_t)width*height*sizeof(float);
                            struct stat st; GGML_ASSERT(fstat(fd,&st)==0 && st.st_size==(off_t)len);
                            const void *p=mmap(NULL,len,PROT_READ,MAP_PRIVATE,fd,0);close(fd);
                            GGML_ASSERT(p!=MAP_FAILED);
                            weights[block][proj][e]=(const float*)p;
                        } else GGML_ASSERT(errno==ENOENT);
                        attempted[block][proj][e]=1;
                    }
                    mat=weights[block][proj][e];
                }
                const int n=(f && seen[block][proj][e]++ < 12)?width:0;
                if(mat || n) {
                    const char *v=(const char*)x->data+(j%x->ne[1])*x->nb[1]+t*x->nb[2];
                    if(x->type==GGML_TYPE_BF16) ggml_cpu_bf16_to_fp32((const ggml_bf16_t*)v,xs,width);
                    else memcpy(xs,v,(size_t)width*sizeof(float));
                }
                if(f) {
                    const int32_t hdr[4]={layer,proj,e,n};
                    GGML_ASSERT(fwrite(hdr,sizeof(int32_t),4,f)==4);
                    if(n)GGML_ASSERT(fwrite(xs,sizeof(float),n,f)==(size_t)n);
                }
                if(mat){
                    float *out=(float*)((char*)dst->data+j*dst->nb[1]+t*dst->nb[2]);
                    for(int row=0;row<height;row++){
                        float dot=0.0f;
                        for(int k=0;k<width;k++)dot+=xs[k]*mat[(size_t)row*width+k];
                        out[row]=dot;
                    }
                    changed++;
                    if(changed==1 || changed%256==0)fprintf(stderr,"K37_SWAP touched=%lu routed=%lu\n",changed,routed);
                }
            }
        }
        if(f) GGML_ASSERT(fclose(f)==0);
    }
    ggml_barrier(params->threadpool);
}
