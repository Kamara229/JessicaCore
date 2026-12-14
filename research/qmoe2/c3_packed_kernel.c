/* QMoE2 N1: packed group GEMV/GEMM. No decoded weight tile or matrix.
   Derived design: CALIBRI F19 row kernel, with ASC scalar codes rather than vector LUTs. */
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <omp.h>
static inline float bf(uint16_t v){uint32_t u=(uint32_t)v<<16;float f;memcpy(&f,&u,4);return f;}
static inline float hf(uint16_t v){_Float16 h;memcpy(&h,&v,2);return (float)h;}
/* modes 4,5,6,8: homogeneous; 16: INT8 + BF16 escape; 68: INT6 + INT8 escape.
   map indexed by physical group: positive low-rank, negative -(high-rank+1).
   scales for modes 56 and 68 indexed by physical group; mode 16 by low-rank. */
int qmoe_mm(const float*x,float*y,const uint8_t*lo,const uint8_t*hi,
 const uint16_t*sc,const int32_t*map,size_t batch,size_t rows,size_t cols,size_t g,int mode){
 if(!x||!y||!lo||!sc||!g||cols%g||g%4||!rows||!batch)return 1;
 if((mode==16||mode==68||mode==56)&&(!map||!hi))return 2;
 if(mode!=4&&mode!=5&&mode!=6&&mode!=8&&mode!=16&&mode!=68&&mode!=56)return 3;
 if((mode==5||mode==56)&&g%8)return 4;
 size_t ng=cols/g;
 #pragma omp parallel for schedule(static) num_threads(2) if(batch*rows*cols>=200000)
 for(size_t br=0;br<batch*rows;br++){
  size_t r=br%rows,b=br/rows;const float *a=x+b*cols;
  float total=0;
  for(size_t k=0;k<ng;k++){
   size_t z=r*ng+k;int32_t ix=map?map[z]:(int32_t)z;
   const float *v=a+k*g;float dot=0;
   if(ix<0&&mode==16){
    const uint16_t *q=(const uint16_t*)hi+(size_t)(-ix-1)*g;
    #pragma omp simd reduction(+:dot)
    for(size_t t=0;t<g;t++)dot+=v[t]*bf(q[t]);
   }else if(mode==8||mode==16||(mode==68&&ix<0)){
    const int8_t *q=(const int8_t*)(ix<0?hi:lo)+(size_t)(ix<0?-ix-1:ix)*g;
    #pragma omp simd reduction(+:dot)
    for(size_t t=0;t<g;t++)dot+=v[t]*(float)q[t];
    dot*=hf(sc[(mode==68||mode==56)?z:(size_t)ix]);
   }else if(mode==4){
    const uint8_t *q=lo+(size_t)ix*(g/2);
    #pragma omp simd reduction(+:dot)
    for(size_t t=0;t<g/2;t++){
      unsigned u=q[t];dot+=v[2*t]*((int)(u&15)-7)+v[2*t+1]*((int)(u>>4)-7);
    }
    dot*=hf(sc[ix]);
   }else if(mode==5||(mode==56&&ix>=0)){
    const uint8_t *q=lo+(size_t)ix*(g/8*5);
    for(size_t t=0;t<g/8;t++){
      const uint8_t *b=q+5*t;
      uint64_t u=(uint64_t)b[0]|((uint64_t)b[1]<<8)|((uint64_t)b[2]<<16)|((uint64_t)b[3]<<24)|((uint64_t)b[4]<<32);
      for(size_t j=0;j<8;j++)dot+=v[8*t+j]*((int)((u>>(5*j))&31)-15);
    }
    dot*=hf(sc[mode==56?z:(size_t)ix]);
   }else{
    const uint8_t *q=(mode==56&&ix<0?hi:lo)+(size_t)(ix<0?-ix-1:ix)*(g/4*3);
    #pragma omp simd reduction(+:dot)
    for(size_t t=0;t<g/4;t++){
     uint32_t u=(uint32_t)q[3*t]|((uint32_t)q[3*t+1]<<8)|((uint32_t)q[3*t+2]<<16);
     dot+=v[4*t]*((int)(u&63)-31)+v[4*t+1]*((int)((u>>6)&63)-31)+v[4*t+2]*((int)((u>>12)&63)-31)+v[4*t+3]*((int)((u>>18)&63)-31);
    }
    dot*=hf(sc[(mode==68||mode==56)?z:(size_t)ix]);
   }
   total+=dot;
  }
  y[br]=total;
 }
 return 0;
}
int qmoe_bf16(const float*x,float*y,const uint16_t*w,size_t batch,size_t rows,size_t cols){
 if(!x||!y||!w||!batch||!rows||!cols)return 1;
 #pragma omp parallel for schedule(static) num_threads(2) if(batch*rows*cols>=200000)
 for(size_t br=0;br<batch*rows;br++){
  const float*a=x+br/rows*cols;const uint16_t*q=w+br%rows*cols;float dot=0;
  #pragma omp simd reduction(+:dot)
  for(size_t j=0;j<cols;j++)dot+=a[j]*bf(q[j]);
  y[br]=dot;
 }
 return 0;
}
