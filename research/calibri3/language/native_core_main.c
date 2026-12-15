/* Compose and execute all twelve native core layers from physical packed weights.
 * Input contains actual BPE ids, no precomputed hidden states.
 * Output checkpoints are for offline parity; no GT/NRA/slot/head adapter yet. */
#include "native_core.h"
#ifdef C3_GT
#include "native_tunnel.h"
#endif
#ifdef C3_ADAPTERS
#include "native_adapters.h"
#endif
#ifdef C3_LEGACY
#include "native_legacy.h"
#endif
#ifdef C3_NRA_ONPATH
#include "native_nra_onpath.h"
#endif
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <sys/resource.h>
static long peak_kib(void){
    FILE *f=fopen("/proc/self/status","r");if(!f)return -1;
    char line[256];long v=-1;
    while(fgets(line,sizeof line,f))if(sscanf(line,"VmHWM: %ld",&v)==1)break;
    fclose(f);return v;
}
int main(int argc,char **argv){
    #ifdef C3_GT
    #ifdef C3_ADAPTERS
    #ifdef C3_LEGACY
    #ifdef C3_NRA_ONPATH
    if(argc!=11)return 1;
    NraOnpath *nra=malloc(sizeof *nra);if(!nra)return 34;
    if(nra_open(nra,argv[8],argv[9],argv[10]))return 35;
    #else
    if(argc!=8)return 1;
    #endif
    LegacyPlan *legacy=malloc(sizeof *legacy);if(!legacy)return 31;
    FILE *lf=fopen(argv[7],"rb");if(!lf)return 32;
    if(fread(legacy,sizeof *legacy,1,lf)!=1||fgetc(lf)!=EOF)return 33;
    fclose(lf);
    #else
    if(argc!=7)return 1;
    #endif
    AdapterPlan *ad=malloc(sizeof *ad);if(!ad)return 25;
    FILE *af=fopen(argv[6],"rb");if(!af)return 26;
    if(fread(ad,sizeof *ad,1,af)!=1||fgetc(af)!=EOF)return 27;
    fclose(af);
    #else
    if(argc!=6)return 1;
    #endif
    TunnelPlan tunnel;
    FILE *gt=fopen(argv[5],"rb");if(!gt)return 21;
    if(fread(&tunnel,sizeof tunnel,1,gt)!=1||fgetc(gt)!=EOF)return 22;
    fclose(gt);
    #else
    if(argc!=5)return 1;
    #endif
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
    #ifdef C3_GT
    float *carry=calloc(t*GT_RANK,sizeof(float));if(!carry)return 23;
    #endif
    f=fopen(argv[4],"wb");if(!f)return 10;
    for(unsigned i=0;i<t;i++)if(c3_embed(&bank,plan.embedding,ids[i],h+i*H,H))return 11;
    if(fwrite(h,4,t*H,f)!=t*H)return 12;
    for(unsigned i=0;i<NL;i++){
        if(core_layer(&bank,&plan.layer[i],h,t,plan.epsilon,plan.theta))return 13;
        #ifdef C3_LEGACY
        legacy_donor(legacy,h,t,i);
        #endif
        #ifdef C3_GT
        if(tunnel_layer(&tunnel,h,carry,t,i))return 24;
        #endif
        #ifdef C3_LEGACY
        legacy_expand(legacy,h,t,i);
        #endif
        #ifdef C3_ADAPTERS
        if(i==5)c3_l6(ad,h,t);
        #endif
        #ifdef C3_NRA_ONPATH
        if(nra_observe(nra,h,t,i))return 36;
        #endif
        for(size_t j=0;j<t*H;j++)if(!isfinite(h[j]))return 14;
        if(fwrite(h,4,t*H,f)!=t*H)return 15;
    }
    float last[H];core_norm(last,h+(t-1)*H,plan.final_norm,1,plan.epsilon);
    if(c3_linear(&bank,plan.embedding,last,logits,H,49152))return 16;
    #ifdef C3_ADAPTERS
    c3_head(ad,last,logits);
    #endif
    unsigned top=0;for(unsigned i=0;i<49152;i++){if(!isfinite(logits[i]))return 17;if(logits[i]>logits[top])top=i;}
    if(fwrite(logits,4,49152,f)!=49152)return 18;
    #ifdef C3_ADAPTERS
    float second[H];c3_slot(ad,last,second);
    if(c3_linear(&bank,plan.embedding,second,logits,H,49152))return 28;
    c3_head(ad,second,logits);
    unsigned top2=0;
    for(unsigned i=0;i<49152;i++){if(!isfinite(logits[i]))return 29;if(logits[i]>logits[top2])top2=i;}
    if(fwrite(logits,4,49152,f)!=49152)return 30;
    printf("NATIVE_SLOT {\"top_id\":%u,\"adapter_plan_bytes\":%zu}\n",top2,sizeof *ad);
    free(ad);
    #endif
    #ifdef C3_NRA_ONPATH
    if(nra->called!=1||nra->captured!=6||nra->hidden)return 37;
    if(fwrite(nra->raw,4,320,f)!=320||fwrite(nra->applied,4,320,f)!=320)return 38;
    printf("NATIVE_ONPATH {\"calls\":%u,\"captured\":%u,\"plan_bytes\":%zu,\"early_workspace_released\":true}\n",nra->called,nra->captured,sizeof *nra);
    nra_close(nra);free(nra);
    #endif
    if(fclose(f))return 18;
    unsigned used=0;for(unsigned i=0;i<409;i++)used+=bank.used[i]>0;
    long peak=peak_kib();if(peak<=0)return 19;
    printf("NATIVE_CORE {\"tokens\":%u,\"layers\":12,\"used_matrices\":%u,\"peak_rss_kib\":%ld,\"top_id\":%u,\"bank_bytes\":%zu,\"plan_bytes\":%zu}\n",t,used,peak,top,bank.bytes,sizeof plan);
    #ifdef C3_GT
    free(carry);
    #endif
    #ifdef C3_LEGACY
    free(legacy);
    #endif
    free(h);free(logits);c3_close(&bank);return used==409?0:20;
}
