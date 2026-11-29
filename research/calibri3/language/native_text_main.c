/* Native end-to-end text generation and offline TRAIN feature extraction.
 * Text requests never contain target tokens. Feature requests contain only
 * causal prefixes, no future tokens beyond those prefixes. */
#include "native_architecture.h"
#include "native_early_audit.h"
#include "native_tokenizer.h"
#include "native_adaptive_generation.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
static long peak(void){
    FILE *f=fopen("/proc/self/status","r");if(!f)return -1;
    char line[256];long v=-1;
    while(fgets(line,sizeof line,f))if(sscanf(line,"VmHWM: %ld",&v)==1)break;
    fclose(f);return v;
}
int main(int argc,char **argv){
    /* 8 physical plans, tokenizer, vocab recipe (or -), learned head (or -),
       command, request file, response file. */
    if(argc!=15&&argc!=16)return 1;
    C3Runtime *r=malloc(sizeof *r);if(!r)return 2;
    C3Tokenizer tok;
    if(runtime_open(r,argv[1],argv[2],argv[3],argv[4],argv[5],argv[6],argv[7],argv[8]))return 3;
    if(tok_open(&tok,argv[9]))return 4;
    if(strcmp(argv[10],"-")&&vocab_open(&r->vocab,argv[10]))return 5;
    unsigned vocab=C3_VOCAB+r->vocab.count;
    if(tok.vocab!=vocab)return 6;
    if(strcmp(argv[11],"-")&&language_open(&r->language,argv[11],vocab))return 7;
    if(argc==16&&strcmp(argv[15],"-")&&copy_open(&r->copy,argv[15],vocab))return 25;
    int contextual=!strcmp(argv[12],"context");
    int late=!strcmp(argv[12],"late");
    int joint=!strcmp(argv[12],"joint6");
    int early=joint||!strcmp(argv[12],"early6");
    int tail7=early||!strcmp(argv[12],"tail7");
    int tail=tail7||!strcmp(argv[12],"tail11");
    int feature=tail||contextual||late||!strcmp(argv[12],"features");
    int adaptive=!strcmp(argv[12],"adaptive");
    if(!feature&&!adaptive&&strcmp(argv[12],"text"))return 8;
    if(feature&&(r->language.count||r->copy.data))return 9;
    FILE *f=fopen(argv[13],"rb"),*out=fopen(argv[14],"wb");if(!f||!out)return 10;
    uint32_t count;if(fread(&count,4,1,f)!=1||count<1||count>10000||fwrite(&count,4,1,out)!=1)return 11;
    float threshold=0;
    if(adaptive&&(fread(&threshold,4,1,f)!=1||!isfinite(threshold)||threshold<0))return 33;
    float *a=NULL,*b=NULL,*context=NULL,*trace=NULL;
    if(tail){trace=malloc(C3_CONTEXT*(H+GT_RANK)*sizeof(float));if(!trace)return 30;}
    if(late){trace=malloc(C3_LATE_WIDTH*sizeof(float));if(!trace)return 28;}
    if(contextual){context=malloc(C3_CONTEXT*320*sizeof(float));if(!context)return 26;}
    if(feature||adaptive){a=malloc(vocab*4);b=malloc(vocab*4);if(!a||!b)return 12;}
    unsigned total=0,eos=0;
    for(unsigned i=0;i<count;i++){
        uint32_t ids[C3_CONTEXT],n=0,calls=0;
        if(feature){
            uint32_t t;float h[640];
            if(fread(&t,4,1,f)!=1||t<2||t>C3_CONTEXT||fread(ids,4,t,f)!=t)return 13;
            for(unsigned j=0;j<t;j++)if(ids[j]>=vocab)return 14;
            if(tail?(tail7?runtime_tail7_boundary(r,ids,t,a,b,h,trace):runtime_tail_boundary(r,ids,t,a,b,h,trace)):(late?runtime_late(r,ids,t,a,b,h,trace):(contextual?runtime_context(r,ids,t,a,b,h,context):runtime_features(r,ids,t,a,b,h))))return 15;
            if(fwrite(h,4,640,out)!=640||fwrite(a,4,vocab,out)!=vocab||fwrite(b,4,vocab,out)!=vocab)return 16;
            if(contextual&&fwrite(context,4,t*320,out)!=t*320)return 27;
            if(tail&&fwrite(trace,4,t*(H+GT_RANK),out)!=t*(H+GT_RANK))return 31;
            if(early&&early_audit_write(r,t,out,joint))return 32;
            if(late&&fwrite(trace,4,C3_LATE_WIDTH,out)!=C3_LATE_WIDTH)return 29;
            continue;
        }
        uint32_t hdr[3],generated[64];
        char text[8192],decoded[16384];size_t t=0,len=0;
        if(fread(hdr,4,3,f)!=3||hdr[0]>sizeof text||hdr[1]<1||hdr[1]>64||hdr[2]>1||fread(text,1,hdr[0],f)!=hdr[0])return 17;
        if(tok_chat(&tok,text,hdr[0],ids,C3_CONTEXT,&t)||t<2||t>C3_CONTEXT-hdr[1])return 18;
        uint32_t prefix=(uint32_t)t;
        if(fwrite(&prefix,4,1,out)!=1||fwrite(ids,4,t,out)!=t)return 19;
        while(n<hdr[1]){
            uint32_t top[2]={0,0};
            unsigned use=hdr[2];
            if(adaptive){
                float first_margin,second_margin;
                if(runtime_scores(r,ids,t+n,a,b))return 20;
                top[0]=adaptive_top(a,vocab,&first_margin);
                top[1]=adaptive_top(b,vocab,&second_margin);
                use=top[0]!=2&&second_margin>=threshold;
            }else if(runtime_forward(r,ids,t+n,hdr[2],top))return 20;
            calls++;
            for(unsigned j=0;j<=use&&n<hdr[1];j++){
                ids[t+n]=generated[n]=top[j];n++;
                if(top[j]==2)break;
            }
            if(generated[n-1]==2)break;
        }
        if(tok_decode(&tok,generated,n,1,decoded,sizeof decoded,&len))return 21;
        uint32_t h[3]={n,calls,(uint32_t)len};
        if(fwrite(h,4,3,out)!=3||fwrite(generated,4,n,out)!=n||fwrite(decoded,1,len,out)!=len)return 22;
        total+=n;eos+=generated[n-1]==2;
    }
    if(fgetc(f)!=EOF||fclose(f)||fclose(out))return 23;
    unsigned used=0;for(unsigned j=0;j<409;j++)used+=r->bank.used[j]>0;
    long rss=peak();if(rss<=0||used!=409)return 24;
#ifdef C3_PREFIX_CACHE
    printf("NATIVE_PREFIX {\"reused\":%llu,\"computed\":%llu,\"resets\":%llu,\"capacity\":%zu,\"resident_bytes\":%zu}\n",
        (unsigned long long)r->prefix.reused,(unsigned long long)r->prefix.computed,(unsigned long long)r->prefix.resets,
        r->prefix.cap,r->prefix.cap*(sizeof(uint32_t)+(6*H+6*8*D+GT_RANK)*sizeof(float)));
#endif
#ifdef C3_FULL_CACHE
    printf("NATIVE_UPPER {\"reused\":%llu,\"computed\":%llu,\"capacity\":%zu,\"resident_bytes\":%zu}\n",
        (unsigned long long)r->upper.reused,(unsigned long long)r->upper.computed,r->upper.cap,
        r->upper.cap*(6*8*D+H)*sizeof(float));
#endif
    printf("NATIVE_TEXT {\"rows\":%u,\"feature_mode\":%u,\"vocab\":%u,\"generated_tokens\":%u,\"EOS_rows\":%u,\"core_forwards\":%u,\"peak_rss_kib\":%ld,\"model_loads\":1,\"tokenizer_loads\":1,\"learned_bytes\":%zu}\n",count,feature,vocab,total,eos,r->forwards,rss,r->language.bytes);
    free(trace);free(context);free(a);free(b);tok_close(&tok);runtime_close(r);free(r);return 0;
}
