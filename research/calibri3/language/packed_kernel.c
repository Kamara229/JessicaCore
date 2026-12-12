/* Packed codebook inference kernels. Little-endian indices, 1..5 bits, 8 weights/group.
 * Single vector uses direct LUT; prefill uses a caller-owned bounded row slab.
 * No complete weight matrix or persistent expanded indices. */
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>

static inline unsigned code_at(const uint8_t *p,size_t n,size_t idx,unsigned bits){
    size_t pos=idx*bits,b=pos>>3; unsigned shift=pos&7;
    unsigned v=p[b];
    if(shift+bits>8 && b+1<n)v|=(unsigned)p[b+1]<<8;
    return (v>>shift)&((1u<<bits)-1);
}
int pack_codes(const int64_t *ids,size_t count,unsigned bits,uint8_t *p,size_t n){
    if(bits<1||bits>5||n!=(count*bits+7)/8)return 1;
    for(size_t i=0;i<n;i++)p[i]=0;
    for(size_t i=0;i<count;i++){
        if(ids[i]<0||ids[i]>=(1<<bits))return 2;
        size_t pos=i*bits,b=pos>>3; unsigned shift=pos&7,v=(unsigned)ids[i]<<shift;
        p[b]|=(uint8_t)v;
        if(shift+bits>8)p[b+1]|=(uint8_t)(v>>8);
    }
    for(size_t i=0;i<count;i++)if(code_at(p,n,i,bits)!=(unsigned)ids[i])return 3;
    return 0;
}
int slab(const uint8_t *p,size_t n,const float *c,const float *s,
         size_t rows,size_t cols,unsigned bits,size_t start,size_t count,float *out){
    if(bits<1||bits>5||cols%8||start+count>rows||n!=(rows*(cols/8)*bits+7)/8)return 1;
    size_t groups=cols/8;
    for(size_t r=0;r<count;r++){
        size_t rr=start+r;
        for(size_t g=0;g<groups;g++){
            unsigned idx=code_at(p,n,rr*groups+g,bits);
            for(size_t j=0;j<8;j++)out[r*cols+g*8+j]=c[idx*8+j]*s[rr];
        }
    }
    return 0;
}
int gemv(const uint8_t *p,size_t n,const float *c,const float *s,
         size_t rows,size_t cols,unsigned bits,const float *x,float *y){
    if(bits<1||bits>5||cols%8||n!=(rows*(cols/8)*bits+7)/8)return 1;
    size_t groups=cols/8,k=1u<<bits;
    float *lut=malloc(groups*k*sizeof(float));if(!lut)return 2;
    for(size_t g=0;g<groups;g++)for(size_t j=0;j<k;j++){
        float z=0;for(size_t i=0;i<8;i++)z+=x[g*8+i]*c[j*8+i];lut[g*k+j]=z;
    }
    #pragma omp parallel for schedule(static) num_threads(2)
    for(size_t r=0;r<rows;r++){
        float z=0;for(size_t g=0;g<groups;g++)z+=lut[g*k+code_at(p,n,r*groups+g,bits)];
        y[r]=z*s[r];
    }
    free(lut);return 0;
}

/* Eight-position LUT tile, same accumulation order as gemv per position.
 * Decode each packed group once per tile; vectorize across positions rather
 * than reassociate the dot product. No dense weight reconstruction. */
int gemm8(const uint8_t *p,size_t n,const float *c,const float *s,
          size_t rows,size_t cols,unsigned bits,const float *x,float *y,size_t t){
    if(bits<1||bits>5||cols%8||!t||n!=(rows*(cols/8)*bits+7)/8)return 1;
    size_t groups=cols/8,k=1u<<bits;
    float *lut=malloc(groups*k*8*sizeof(float));if(!lut)return 2;
    for(size_t start=0;start<t;start+=8){
        unsigned count=t-start<8?(unsigned)(t-start):8;
        for(size_t g=0;g<groups;g++)for(size_t j=0;j<k;j++){
            float *v=lut+(g*k+j)*8;
            for(unsigned a=0;a<8;a++){
                float z=0;
                if(a<count)for(size_t d=0;d<8;d++)z+=x[(start+a)*cols+g*8+d]*c[j*8+d];
                v[a]=z;
            }
        }
        #pragma omp parallel for schedule(static) num_threads(2)
        for(size_t r=0;r<rows;r++){
            float z[8]={0};
            for(size_t g=0;g<groups;g++){
                const float *v=lut+(g*k+code_at(p,n,r*groups+g,bits))*8;
                for(unsigned a=0;a<8;a++)z[a]+=v[a];
            }
            for(unsigned a=0;a<count;a++)y[(start+a)*rows+r]=z[a]*s[r];
        }
    }
    free(lut);return 0;
}
