/* Compose and execute all twelve native core layers from physical packed weights.
 * Input contains actual BPE ids, no precomputed hidden states.
 * Output checkpoints are for offline parity; no GT/NRA/slot/head adapter yet. */
#include "native_core.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <sys/resource.h>
int main(int argc,char **argv){
    if(argc!=5)return 1;
    C3Bank bank;CorePlan plan;
    if(c3_open(&bank,argv[1]))return 2;
    FILE *f=fopen(argv[2],"rb");if(!f)return 3;
    if(fread(&plan,sizeof plan,1,f)!=1||fgetc(f)!=EOF)return 4;
    fclose(f);
    if(plan.embedding>=409||plan.epsilon<=0||plan.theta!=100000.f)return 5;
    f=fopen(argv[3],"rb");if(!f)return 6;
    uint32_t t;if(fread(&t,4,1,f)!=1||t<2||t>256)return 7;
    uint32_t ids[256];if(fread(ids,4,t,f)!=t||fgetc(f)!=EOF)return 8;
    fclose(f);
    float *h=malloc(t*H*sizeof(float)),*logits=malloc(49152*sizeof(float));if(!h||!logits)return 9;
    f=fopen(argv[4],"wb");if(!f)return 10;
    for(unsigned i=0;i<t;i++)if(c3_embed(&bank,plan.embedding,ids[i],h+i*H,H))return 11;
    if(fwrite(h,4,t*H,f)!=t*H)return 12;
    for(unsigned i=0;i<NL;i++){
        if(core_layer(&bank,&plan.layer[i],h,t,plan.epsilon,plan.theta))return 13;
        for(size_t j=0;j<t*H;j++)if(!isfinite(h[j]))return 14;
        if(fwrite(h,4,t*H,f)!=t*H)return 15;
    }
    float last[H];core_norm(last,h+(t-1)*H,plan.final_norm,1,plan.epsilon);
    if(c3_linear(&bank,plan.embedding,last,logits,H,49152))return 16;
    unsigned top=0;for(unsigned i=0;i<49152;i++){if(!isfinite(logits[i]))return 17;if(logits[i]>logits[top])top=i;}
    if(fwrite(logits,4,49152,f)!=49152||fclose(f))return 18;
    unsigned used=0;for(unsigned i=0;i<409;i++)used+=bank.used[i]>0;
    struct rusage u;if(getrusage(RUSAGE_SELF,&u))return 19;
    printf("NATIVE_CORE {\"tokens\":%u,\"layers\":12,\"used_matrices\":%u,\"peak_rss_kib\":%ld,\"top_id\":%u,\"bank_bytes\":%zu,\"plan_bytes\":%zu}\n",t,used,u.ru_maxrss,top,bank.bytes,sizeof plan);
    free(h);free(logits);c3_close(&bank);return used==409?0:20;
}
