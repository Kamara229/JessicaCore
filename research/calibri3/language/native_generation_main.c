/* Native generation of BPE IDs, resident model loaded once for all prompts.
 * C3RQ: count, then (length, cap, mode, prefix IDs). C3RS: count, then
 * (generated length, core passes, generated IDs). No expected IDs in input. */
#include "native_architecture.h"
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
static long peak(void){
    FILE *f=fopen("/proc/self/status","r");if(!f)return -1;
    char line[256];long v=-1;
    while(fgets(line,sizeof line,f))if(sscanf(line,"VmHWM: %ld",&v)==1)break;
    fclose(f);return v;
}
int main(int argc,char **argv){
    if(argc!=11&&argc!=12)return 1;
    C3Runtime *r=malloc(sizeof *r);if(!r)return 2;
    if(runtime_open(r,argv[1],argv[2],argv[3],argv[4],argv[5],argv[6],argv[7],argv[8]))return 3;
    if(argc==12&&vocab_open(&r->vocab,argv[11]))return 14;
    FILE *f=fopen(argv[9],"rb"),*out=fopen(argv[10],"wb");if(!f||!out)return 4;
    char magic[4];uint32_t count;
    if(fread(magic,1,4,f)!=4||memcmp(magic,"C3RQ",4)||fread(&count,4,1,f)!=1||count<1||count>1024)return 5;
    if(fwrite("C3RS",1,4,out)!=4||fwrite(&count,4,1,out)!=1)return 6;
    unsigned total=0,eos=0;
    for(unsigned i=0;i<count;i++){
        uint32_t head[3],ids[C3_CONTEXT],generated[64],n=0,calls=0;
        if(fread(head,4,3,f)!=3)return 7;
        uint32_t t=head[0],cap=head[1],mode=head[2];
        if(t<2||cap<1||cap>64||t>C3_CONTEXT-cap||mode>1||fread(ids,4,t,f)!=t)return 8;
        for(unsigned j=0;j<t;j++)if(ids[j]>=C3_VOCAB+r->vocab.count)return 9;
        while(n<cap){
            uint32_t top[2]={0,0};
            if(runtime_forward(r,ids,t+n,mode,top))return 10;
            calls++;
            for(unsigned j=0;j<=mode&&n<cap;j++){
                generated[n]=top[j];ids[t+n]=top[j];n++;
                if(top[j]==2)break;
            }
            if(generated[n-1]==2)break;
        }
        if(fwrite(&n,4,1,out)!=1||fwrite(&calls,4,1,out)!=1||fwrite(generated,4,n,out)!=n)return 11;
        total+=n;eos+=generated[n-1]==2;
    }
    if(fgetc(f)!=EOF||fclose(f)||fclose(out))return 12;
    unsigned used=0;for(unsigned i=0;i<409;i++)used+=r->bank.used[i]>0;
    long rss=peak();if(rss<=0||used!=409)return 13;
    printf("NATIVE_GENERATION {\"rows\":%u,\"generated_tokens\":%u,\"EOS_rows\":%u,\"core_forwards\":%u,\"used_matrices\":%u,\"peak_rss_kib\":%ld,\"model_loads\":1}\n",count,total,eos,r->forwards,used,rss);
    runtime_close(r);free(r);return 0;
}
