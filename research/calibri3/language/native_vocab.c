#include "native_vocab.h"
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
static unsigned u16(const uint8_t *p){return p[0]|(unsigned)p[1]<<8;}
static uint32_t u32(const uint8_t *p){return u16(p)|(uint32_t)u16(p+2)<<16;}
static float from_half(unsigned v){
    unsigned e=(v>>10)&31,m=v&1023;
    float x=e==0?ldexpf((float)m,-24):e==31?NAN:ldexpf((float)(1024+m),(int)e-25);
    return v&32768?-x:x;
}
/* IEEE binary32 -> binary16 round-to-nearest-even, independent of F16C. */
static unsigned to_half(float v){
    uint32_t b;memcpy(&b,&v,4);
    unsigned sign=(b>>16)&32768,exp=(b>>23)&255,m=b&0x7fffff;
    int e=(int)exp-127;
    if(exp==255||e>15)return sign|0x7c00;
    if(e< -25)return sign;
    if(e< -14){
        m|=0x800000;unsigned sh=(unsigned)(-e-1);
        unsigned q=m>>sh,rem=m&((1u<<sh)-1),mid=1u<<(sh-1);
        return sign|(q+(rem>mid||(rem==mid&&(q&1))));
    }
    unsigned q=m>>13,rem=m&8191;
    return sign|(((unsigned)(e+15)<<10)+q+(rem>4096||(rem==4096&&(q&1))));
}
void vocab_close(C3Vocab *v){free(v->data);free(v->offset);memset(v,0,sizeof *v);}
int vocab_open(C3Vocab *v,const char *path){
    memset(v,0,sizeof *v);
    FILE *f=fopen(path,"rb");if(!f)return 1;
    if(fseek(f,0,SEEK_END)){fclose(f);return 2;}
    long n=ftell(f);rewind(f);
    if(n<12||n>16*1024*1024){fclose(f);return 3;}
    v->bytes=(size_t)n;v->data=malloc(v->bytes);
    if(!v->data||fread(v->data,1,v->bytes,f)!=v->bytes){fclose(f);goto bad;}
    fclose(f);
    if(memcmp(v->data,"C3VX",4)||u32(v->data+4)!=1)goto bad;
    v->count=u32(v->data+8);if(!v->count||v->count>C3_MAX_NEW)goto bad;
    v->offset=malloc(v->count*4);if(!v->offset)goto bad;
    size_t pos=12;
    for(unsigned i=0;i<v->count;i++){
        if(v->bytes-pos<4)goto bad;
        v->offset[i]=(uint32_t)pos;
        unsigned k=u16(v->data+pos),p=u16(v->data+pos+2);pos+=4;
        if(!k||k>128||p>320||2*k+4*p>v->bytes-pos)goto bad;
        for(unsigned j=0;j<k;j++)if(u16(v->data+pos+2*j)>=C3_OLD_VOCAB)goto bad;
        pos+=2*k;
        for(unsigned j=0;j<p;j++){
            unsigned ix=u16(v->data+pos+4*j),val=u16(v->data+pos+4*j+2);
            if(ix>=320||!isfinite(from_half(val))||(j&&ix<=u16(v->data+pos+4*(j-1))))goto bad;
        }
        pos+=4*p;
    }
    if(pos!=v->bytes)goto bad;
    return 0;
bad:vocab_close(v);return 4;
}
int vocab_row(const C3Vocab *v,C3Bank *b,unsigned embedding,unsigned row,float *y){
    if(row<C3_OLD_VOCAB)return c3_embed(b,embedding,row,y,320);
    row-=C3_OLD_VOCAB;if(row>=v->count)return 1;
    const uint8_t *p=v->data+v->offset[row];
    unsigned k=u16(p),n=u16(p+2);p+=4;
    double sum[320]={0};float x[320];
    for(unsigned i=0;i<k;i++){
        if(c3_embed(b,embedding,u16(p+2*i),x,320))return 2;
        for(unsigned j=0;j<320;j++)sum[j]+=(double)x[j];
    }
    for(unsigned j=0;j<320;j++)y[j]=from_half(to_half((float)(sum[j]/k)));
    p+=2*k;
    for(unsigned i=0;i<n;i++)y[u16(p+4*i)]=from_half(u16(p+4*i+2));
    return 0;
}
int vocab_scores(const C3Vocab *v,C3Bank *b,unsigned embedding,const float *h,float *out){
    float row[320];
    for(unsigned i=0;i<v->count;i++){
        if(vocab_row(v,b,embedding,C3_OLD_VOCAB+i,row))return 1;
        float z=0;for(unsigned j=0;j<320;j++)z+=h[j]*row[j];
        out[i]=z;
    }
    return 0;
}
