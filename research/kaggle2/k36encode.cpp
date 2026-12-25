#include <cmath>
#include <cstdint>
#include <cstring>
#include <algorithm>
extern "C" void encode(int n,const float *x,const float *book,float *scale,uint8_t *codes){
    alignas(64) float c[5][32]={};
    for(int j=0;j<32;j++)for(int a=0;a<4;a++){
        float v=book[j*4+a]; c[a][j]=2*v;c[4][j]+=v*v;
    }
    #pragma omp parallel for schedule(static) num_threads(4)
    for(int i=0;i<n;i++){
        const float *v=x+160*i;
        float ss=0;for(int j=0;j<160;j++)ss+=v[j]*v[j];
        float s=std::max(5.9604645e-8f,std::sqrt(ss/160));
        uint8_t *p=codes+25*i;std::memset(p,0,25);
        for(int loop=0;loop<4;loop++){
            float dot=0,norm=0;
            for(int g=0;g<40;g++){
                auto a=v+4*g;alignas(64) float scores[32];
                #pragma omp simd
                for(int j=0;j<32;j++)scores[j]=a[0]*c[0][j]+a[1]*c[1][j]+a[2]*c[2][j]+a[3]*c[3][j]-s*c[4][j];
                float best=-1e30f;
                #pragma omp simd reduction(max:best)
                for(int j=0;j<32;j++)best=std::max(best,scores[j]);
                int k=0;while(k<31 && scores[k]<best)++k;
                if(loop==3){
                    int b=g*5/8,r=g*5%8;p[b]|=uint8_t(k<<r);if(r>3)p[b+1]|=uint8_t(k>>(8-r));
                }else{
                    for(int j=0;j<4;j++)dot+=a[j]*book[4*k+j];
                    norm+=c[4][k];
                }
            }
            if(loop<3)s=std::max(5.9604645e-8f,dot/std::max(norm,1e-20f));
        }
        scale[i]=s;
    }
}
