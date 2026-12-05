/* Standalone packed matrix package loader. No Python, PyTorch, mmap or expanded codes.
 * File: C3PK, u32 version, u32 count; repeated rows,cols,bits,packed_bytes (LE u32),
 * packed codes, 2^bits * 8 FP16 centers, rows FP16 scales.
 * Only current matrix fields are converted to float; all packed data resident.
 * This executable verifies the matrix subsystem, not the full language model. */
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <sys/resource.h>

extern int gemv(const uint8_t*,size_t,const float*,const float*,size_t,size_t,unsigned,const float*,float*);
static uint32_t u32(const uint8_t *p){
    return (uint32_t)p[0]|(uint32_t)p[1]<<8|(uint32_t)p[2]<<16|(uint32_t)p[3]<<24;
}
static float half(const uint8_t *p){
    unsigned v=p[0]|(unsigned)p[1]<<8, e=(v>>10)&31,m=v&1023;
    float z=e==0?ldexpf((float)m,-24):e==31?NAN:ldexpf((float)(1024+m),(int)e-25);
    return v&32768?-z:z;
}
static long rss_kib(const char *key){
    FILE *f=fopen("/proc/self/status","r");if(!f)return -1;
    char line[256];long v=-1;
    while(fgets(line,sizeof line,f))if(!strncmp(line,key,strlen(key))){
        if(sscanf(line+strlen(key),"%ld",&v)!=1)v=-1;
        break;
    }
    fclose(f);return v;
}
int main(int argc,char **argv){
    if(argc!=3)return 1;
    long initial=rss_kib("VmRSS:");
    FILE *f=fopen(argv[1],"rb");if(!f)return 2;
    if(fseek(f,0,SEEK_END))return 3;
    long len=ftell(f);if(len<12||len>64*1024*1024)return 4;
    rewind(f);uint8_t *buf=malloc((size_t)len);if(!buf)return 5;
    if(fread(buf,1,(size_t)len,f)!=(size_t)len)return 6;
    fclose(f);
    if(memcmp(buf,"C3PK",4)||u32(buf+4)!=1||u32(buf+8)!=409)return 7;
    size_t offset=12,max_r=0,max_c=0,packed=0,fields=0,entries=0;
    const uint8_t *end=buf+len;
    for(unsigned i=0;i<409;i++){
        if(offset>(size_t)len||16>(size_t)len-offset)return 8;
        const uint8_t *p=buf+offset;
        size_t r=u32(p),c=u32(p+4),bits=u32(p+8),n=u32(p+12);
        if(!r||!c||r>65536||c>65536||c%8||bits<1||bits>5||n!=(r*(c/8)*bits+7)/8)return 9;
        size_t extra=2*((1u<<bits)*8+r);
        if(n+extra>(size_t)len-offset-16)return 10;
        if(r>max_r)max_r=r;
        if(c>max_c)max_c=c;
        entries+=r*c;packed+=n;fields+=extra;offset+=16+n+extra;
    }
    if(buf+offset!=end||entries!=133693440)return 11;
    long loaded=rss_kib("VmRSS:");
    float *x=malloc(max_c*sizeof(float)),*y=malloc(max_r*sizeof(float)),
          *scales=malloc(max_r*sizeof(float)),centers[32*8];
    if(!x||!y||!scales)return 12;
    FILE *out=fopen(argv[2],"wb");if(!out)return 13;
    offset=12;
    for(unsigned i=0;i<409;i++){
        const uint8_t *p=buf+offset;
        size_t r=u32(p),c=u32(p+4),bits=u32(p+8),n=u32(p+12),k=1u<<bits;
        const uint8_t *codes=p+16,*cp=codes+n,*sp=cp+2*k*8;
        for(size_t j=0;j<k*8;j++){centers[j]=half(cp+2*j);if(!isfinite(centers[j]))return 14;}
        for(size_t j=0;j<r;j++){scales[j]=half(sp+2*j);if(!isfinite(scales[j]))return 15;}
        for(size_t j=0;j<c;j++)x[j]=(float)((int)((j*17+i*13)%257)-128)/128.f;
        if(gemv(codes,n,centers,scales,r,c,(unsigned)bits,x,y))return 16;
        for(size_t j=0;j<r;j++)if(!isfinite(y[j]))return 17;
        if(fwrite(y,sizeof(float),r,out)!=r)return 18;
        offset+=16+n+2*(k*8+r);
    }
    if(fclose(out))return 19;
    printf("NATIVE_LOADER {\"matrix_count\":409,\"logical_entries\":%zu,\"package_bytes\":%ld,\"packed_index_bytes\":%zu,\"FP16_field_bytes\":%zu,\"initial_rss_kib\":%ld,\"loaded_rss_kib\":%ld,\"final_rss_kib\":%ld,\"peak_rss_kib\":%ld,\"max_reused_buffer_bytes\":%zu}\n",entries,len,packed,fields,initial,loaded,rss_kib("VmRSS:"),rss_kib("VmHWM:"),(max_c+2*max_r+256)*sizeof(float));
    free(x);free(y);free(scales);free(buf);return 0;
}
