/* Physical expanded vocabulary gate: reconstruct all tied FP16 rows,
 * then run actual prefix readout in both slots, old and expanded modes. */
#include "native_architecture.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static long peak(void){
    FILE *f=fopen("/proc/self/status","r");if(!f)return -1;
    char line[256];long v=-1;
    while(fgets(line,sizeof line,f))if(sscanf(line,"VmHWM: %ld",&v)==1)break;
    fclose(f);return v;
}
int main(int argc,char **argv){
    if(argc!=12)return 1;
    C3Runtime *r=malloc(sizeof *r);if(!r)return 2;
    if(runtime_open(r,argv[1],argv[2],argv[3],argv[4],argv[5],argv[6],argv[7],argv[8]))return 3;
    if(vocab_open(&r->vocab,argv[9]))return 4;
    uint32_t extra=r->vocab.count;
    FILE *f=fopen(argv[10],"rb"),*out=fopen(argv[11],"wb");if(!f||!out)return 5;
    float row[320];
    for(unsigned i=0;i<extra;i++){
        if(vocab_row(&r->vocab,&r->bank,r->core.embedding,C3_VOCAB+i,row))return 6;
        if(fwrite(row,4,320,out)!=320)return 7;
    }
    uint32_t count;if(fread(&count,4,1,f)!=1||count<1||count>256)return 8;
    float *a=malloc((C3_VOCAB+extra)*4),*b=malloc((C3_VOCAB+extra)*4);if(!a||!b)return 9;
    unsigned extended=0,new_inputs=0;
    for(unsigned i=0;i<count;i++){
        uint32_t hdr[2],ids[C3_CONTEXT];
        if(fread(hdr,4,2,f)!=2||hdr[0]<2||hdr[0]>C3_CONTEXT||hdr[1]>1)return 10;
        unsigned t=hdr[0],mode=hdr[1];r->vocab.count=mode?extra:0;
        if(fread(ids,4,t,f)!=t)return 11;
        unsigned n=C3_VOCAB+r->vocab.count;
        for(unsigned j=0;j<t;j++){if(ids[j]>=n)return 12;new_inputs+=ids[j]>=C3_VOCAB;}
        if(runtime_scores(r,ids,t,a,b))return 13;
        if(fwrite(a,4,n,out)!=n||fwrite(b,4,n,out)!=n)return 14;
        extended+=mode;
    }
    r->vocab.count=extra;
    if(fgetc(f)!=EOF||fclose(f)||fclose(out))return 15;
    unsigned used=0;for(unsigned i=0;i<409;i++)used+=r->bank.used[i]>0;
    long rss=peak();if(rss<=0||used!=409)return 16;
    printf("NATIVE_VOCAB {\"extra\":%u,\"recipe_bytes\":%zu,\"offset_bytes\":%zu,\"rows_checked\":%u,\"forwards\":%u,\"expanded_forwards\":%u,\"new_input_ids\":%u,\"peak_rss_kib\":%ld,\"used_matrices\":%u}\n",extra,r->vocab.bytes,extra*4ul,extra,r->forwards,extended,new_inputs,rss,used);
    free(a);free(b);runtime_close(r);free(r);
    return 0;
}
