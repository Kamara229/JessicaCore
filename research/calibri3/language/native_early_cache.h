/* Training-only exact pre-NRA state stream, one ordered prefix set. */
#ifndef C3_EARLY_CACHE_H
#define C3_EARLY_CACHE_H
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define EC_LAYERS 6u
#define EC_WIDTH 320u
#define EC_RANK 32u
#define EC_MAX_T 8192u
typedef struct {FILE *f;uint32_t count,done;int write;} EarlyCache;
extern EarlyCache c3_early_cache;
static int ec_open(EarlyCache *e,const char *path,int write,uint32_t count){
    const uint32_t header[]={0x31434543u,EC_LAYERS,EC_WIDTH,EC_RANK,count};
    uint32_t actual[5];memset(e,0,sizeof *e);
    if(!path||!count||count>10000)return 1;
    e->f=fopen(path,write?"wb":"rb");if(!e->f)return 2;
    e->write=write;e->count=count;
    if(write?fwrite(header,4,5,e->f)!=5:(fread(actual,4,5,e->f)!=5||memcmp(actual,header,sizeof header))){fclose(e->f);e->f=NULL;return 3;}
    return 0;
}
static int ec_record(EarlyCache *e,const uint32_t *ids,uint32_t t,float *states,size_t stride,float *carry){
    if(!e->f||e->done>=e->count||!ids||!states||!carry||t<2||t>EC_MAX_T||stride<t)return 1;
    size_t n=(size_t)t*EC_WIDTH,c=(size_t)t*EC_RANK;
    if(e->write){
        if(fwrite(&t,4,1,e->f)!=1||fwrite(ids,4,t,e->f)!=t)return 2;
        for(unsigned l=0;l<EC_LAYERS;l++)if(fwrite(states+l*stride*EC_WIDTH,4,n,e->f)!=n)return 3;
        if(fwrite(carry,4,c,e->f)!=c)return 4;
    }else{
        uint32_t len,check[EC_MAX_T];
        if(fread(&len,4,1,e->f)!=1||len!=t||fread(check,4,t,e->f)!=t||memcmp(check,ids,t*4))return 5;
        for(unsigned l=0;l<EC_LAYERS;l++)if(fread(states+l*stride*EC_WIDTH,4,n,e->f)!=n)return 6;
        if(fread(carry,4,c,e->f)!=c)return 7;
    }
    e->done++;return 0;
}
static int ec_close(EarlyCache *e){
    if(!e->f)return 1;int bad=e->done!=e->count;
    if(!e->write&&fgetc(e->f)!=EOF)bad=1;
    if(ferror(e->f))bad=1;if(fclose(e->f))bad=1;e->f=NULL;return bad;
}
#endif
