/* Offline native tokenizer parity runner. No Python dependency in this process. */
#include "native_tokenizer.h"
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
static long peak(void){
    FILE *f=fopen("/proc/self/status","r");if(!f)return -1;
    char line[256];long v=-1;
    while(fgets(line,sizeof line,f))if(sscanf(line,"VmHWM: %ld",&v)==1)break;
    fclose(f);return v;
}
int main(int argc,char **argv){
    if(argc!=4)return 1;
    C3Tokenizer t;if(tok_open(&t,argv[1]))return 2;
    FILE *f=fopen(argv[2],"rb"),*out=fopen(argv[3],"wb");if(!f||!out)return 3;
    uint32_t count;if(fread(&count,4,1,f)!=1||count>100000)return 4;
    char *text=malloc(65536),*bytes=malloc(65536);uint32_t *ids=malloc(65536*4);
    if(!text||!bytes||!ids)return 5;
    if(fwrite(&t.vocab,4,1,out)!=1)return 6;
    for(uint32_t i=0;i<t.vocab;i++){
        size_t len=0;if(tok_decode(&t,&i,1,0,bytes,65536,&len))return 7;
        uint32_t n=(uint32_t)len;
        if(fwrite(&n,4,1,out)!=1||fwrite(bytes,1,len,out)!=len)return 8;
    }
    for(unsigned i=0;i<count;i++){
        uint32_t head[2];if(fread(head,4,2,f)!=2||head[0]>1||head[1]>65536||fread(text,1,head[1],f)!=head[1])return 9;
        size_t n=0,len=0;
        int rc=head[0]?tok_chat(&t,text,head[1],ids,65536,&n):tok_encode(&t,text,head[1],ids,65536,&n);
        if(rc){fprintf(stderr,"tokenizer row %u rc %d\n",i,rc);return 10;}
        if(tok_decode(&t,ids,n,1,bytes,65536,&len))return 11;
        uint32_t h[2]={(uint32_t)n,(uint32_t)len};
        if(fwrite(h,4,2,out)!=2||fwrite(ids,4,n,out)!=n||fwrite(bytes,1,len,out)!=len)return 12;
    }
    if(fgetc(f)!=EOF||fclose(f)||fclose(out))return 13;
    long rss=peak();if(rss<=0)return 14;
    printf("NATIVE_TOKENIZER {\"vocab\":%u,\"merges\":%u,\"requests\":%u,\"peak_rss_kib\":%ld,\"hash_bytes\":%zu,\"merge_bytes\":%u}\n",t.vocab,t.merges,count,rss,t.hash_cap*4,t.merges*4);
    free(text);free(bytes);free(ids);tok_close(&t);return 0;
}
