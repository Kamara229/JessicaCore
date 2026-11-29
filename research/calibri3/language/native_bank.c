#include "native_bank.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
extern int gemv(const uint8_t*,size_t,const float*,const float*,size_t,size_t,unsigned,const float*,float*);
extern int slab(const uint8_t*,size_t,const float*,const float*,size_t,size_t,unsigned,size_t,size_t,float*);
extern int gemm8(const uint8_t*,size_t,const float*,const float*,size_t,size_t,unsigned,const float*,float*,size_t);
static uint32_t rd(const uint8_t *p){return (uint32_t)p[0]|(uint32_t)p[1]<<8|(uint32_t)p[2]<<16|(uint32_t)p[3]<<24;}
static float half(const uint8_t *p){
    unsigned v=p[0]|(unsigned)p[1]<<8,e=(v>>10)&31,m=v&1023;
    float z=e==0?ldexpf((float)m,-24):e==31?NAN:ldexpf((float)(1024+m),(int)e-25);
    return v&32768?-z:z;
}
void c3_close(C3Bank *b){free(b->data);free(b->scales);memset(b,0,sizeof *b);}
int c3_open(C3Bank *b,const char *path){
    memset(b,0,sizeof *b);
    FILE *f=fopen(path,"rb");if(!f)return 1;
    if(fseek(f,0,SEEK_END)){fclose(f);return 2;}
    long n=ftell(f);rewind(f);
    if(n<12||n>64*1024*1024){fclose(f);return 3;}
    b->bytes=(size_t)n;b->data=malloc(b->bytes);
    if(!b->data||fread(b->data,1,b->bytes,f)!=b->bytes){fclose(f);c3_close(b);return 4;}
    fclose(f);
    if(memcmp(b->data,"C3PK",4)||rd(b->data+4)!=1||rd(b->data+8)!=409)goto bad;
    size_t pos=12,total=0;
    for(unsigned i=0;i<409;i++){
        if(pos>b->bytes||b->bytes-pos<16)goto bad;
        const uint8_t *p=b->data+pos;C3Matrix *m=b->m+i;
        m->rows=rd(p);m->cols=rd(p+4);m->bits=rd(p+8);m->n=rd(p+12);
        if(!m->rows||!m->cols||m->rows>65536||m->cols>65536||m->cols%8||m->bits<1||m->bits>5||m->n!=(m->rows*(m->cols/8)*m->bits+7)/8)goto bad;
        size_t cb=(1u<<m->bits)*16, sb=m->rows*2;
        if(m->n+cb+sb>b->bytes-pos-16)goto bad;
        m->codes=p+16;m->centers=m->codes+m->n;m->scales=m->centers+cb;
        pos+=16+m->n+cb+sb;total+=m->rows*m->cols;
        if(m->rows>b->max_rows)b->max_rows=m->rows;
    }
    if(pos!=b->bytes||total!=133693440)goto bad;
    b->scales=malloc(b->max_rows*sizeof(float));if(!b->scales)goto bad;
    return 0;
bad:c3_close(b);return 5;
}
static int prep(C3Bank *b,unsigned id){
    if(id>=409)return 1;
    C3Matrix *m=b->m+id;
    for(size_t i=0;i<(1u<<m->bits)*8;i++){b->centers[i]=half(m->centers+i*2);if(!isfinite(b->centers[i]))return 2;}
    for(size_t i=0;i<m->rows;i++){b->scales[i]=half(m->scales+i*2);if(!isfinite(b->scales[i]))return 3;}
    b->used[id]++;
    return 0;
}
int c3_linear(C3Bank *b,unsigned id,const float *x,float *y,size_t in,size_t out){
    if(id>=409||b->m[id].cols!=in||b->m[id].rows!=out||prep(b,id))return 1;
    C3Matrix *m=b->m+id;
    return gemv(m->codes,m->n,b->centers,b->scales,m->rows,m->cols,m->bits,x,y);
}
int c3_embed(C3Bank *b,unsigned id,unsigned row,float *y,size_t width){
    if(id>=409||b->m[id].cols!=width||row>=b->m[id].rows)return 1;
    C3Matrix *m=b->m+id;
    /* Only requested row's scale, never walk the entire embedding table. */
    float scale=half(m->scales+2*row);
    if(!isfinite(scale))return 2;
    size_t groups=width/8;
    for(size_t g=0;g<groups;g++){
        size_t pos=(row*groups+g)*m->bits, byte=pos>>3;
        unsigned shift=pos&7,v=m->codes[byte];
        if(shift+m->bits>8&&byte+1<m->n)v|=(unsigned)m->codes[byte+1]<<8;
        unsigned k=(v>>shift)&((1u<<m->bits)-1);
        for(unsigned j=0;j<8;j++){
            float z=half(m->centers+2*(k*8+j));if(!isfinite(z))return 3;
            y[g*8+j]=z*scale;
        }
    }
    b->used[id]++;
    return 0;
}

int c3_linear_many(C3Bank *b,unsigned id,const float *x,float *y,size_t in,size_t out,size_t t){
    if(id>=409||b->m[id].cols!=in||b->m[id].rows!=out||!t||prep(b,id))return 1;
    C3Matrix *m=b->m+id;
    return gemm8(m->codes,m->n,b->centers,b->scales,m->rows,m->cols,m->bits,x,y,t);
}
