// Each frame is one independent GGML expert. Tables contain strictly positive
// frequencies and are shared by all frames of one GGML type. Little-endian CPU.
#include <stddef.h>
#include <stdint.h>
#include <string.h>

enum { SCALE=14, TOT=1<<SCALE, LOW=1<<23, MAX_RAW=544*1024, NCTX=5, MAX_SYM=1024 };
typedef struct {
    uint16_t freq[MAX_SYM], start[MAX_SYM], sym[TOT];
} table;
static table tables[NCTX];
static int fmt, mode, width, count, cls[82], sizes[NCTX];
static const int widths[]={18,66,82};

// fmt Q2_0 / IQ2_XXS / IQ2_S. Mode 1 is the type-specific byte histogram
// control. Mode 2 separates the two scale bytes, packed quants or grid,
// sign bytes, and packed subscales. Rejoin 10-bit IQ2_S indices before coding.
static int config(int type, int coding) {
    if (type<0 || type>2 || (coding!=1 && coding!=2)) return 0;
    fmt=type; mode=coding; width=widths[fmt];
    count=width;
    int ncls=coding==1?1:(type==0?3:5);
    for (int i=0;i<ncls;++i) sizes[i]=256;
    for (int i=0;i<width;++i) cls[i]=0;
    if (coding==2) {
        cls[1]=1;
        for (int i=2;i<width;++i) {
            if (!fmt) cls[i]=2;
            if (fmt==1) {
                int lane=(i-2)%8;
                cls[i]=lane<4?2:(lane<7?3:4);
            }
            if (fmt==2) cls[i]=i<34?2:(i<66?3:4);
        }
        if (fmt==2) {sizes[2]=1024; count=74;}
    }
    return ncls;
}
static inline int field(const uint8_t *p, int i) {
    if (count==74 && i>=2) {
        if (i<34) return p[i] | (((p[66+(i-2)/4]>>(2*((i-2)%4)))&3)<<8);
        if (i>=66) return p[i+8];
    }
    return p[i];
}
int k16_fit(int type, int coding, const uint8_t *data, int bytes, uint16_t *model) {
    int nc=config(type,coding);
    if (!nc || bytes<=0 || bytes>MAX_RAW*16 || bytes%width) return 0;
    uint32_t hist[NCTX][MAX_SYM]={{0}};
    for (int j=0;j<bytes;j+=width)
        for (int i=0;i<count;++i) ++hist[cls[i]][field(data+j,i)];
    int len=0;
    for (int c=0;c<nc;++c) {
        uint64_t sum=0, prefix=0, prev=0;
        for (int k=0;k<sizes[c];++k) sum+=hist[c][k];
        if (!sum) return 0;
        for (int k=0;k<sizes[c];++k) {
            prefix+=hist[c][k];
            uint64_t next=(TOT-sizes[c])*prefix/sum;
            model[len++]=(uint16_t)(1+next-prev);
            prev=next;
        }
    }
    return len;
}
int k16_load(int type, int coding, const uint16_t *model, int len) {
    int nc=config(type,coding);
    int pos=0;
    if (!nc) return 0;
    for (int c=0;c<nc;++c) {
        table *t=tables+c;
        int j=0;
        for (int k=0;k<sizes[c];++k) {
            if (pos>=len) return 0;
            int n=model[pos++];
            if (!n || j+n>TOT) return 0;
            t->freq[k]=n;
            t->start[k]=j;
            for (int v=0;v<n;++v) t->sym[j++]=k;
        }
        if (j!=TOT) return 0;
    }
    return pos==len;
}
// Directory offsets supply frame lengths. The 8-byte header contains
// version, format, codec and the output size. State precedes the payload.
int k16_pack(const uint8_t *src, int n, uint8_t *dst) {
    if (n<=0 || n>MAX_RAW || n%width) return 0;
    uint8_t *end=dst+8+n, *p=end;
    uint32_t x=LOW;
    dst[0]='K'; dst[1]=16; dst[2]=fmt; dst[3]=mode;
    memcpy(dst+4,&n,4);
    for (int j=n-width;j>=0;j-=width) {
        for (int i=count-1;i>=0;--i) {
            int v=field(src+j,i);
            const table *t=tables+cls[i];
            uint32_t f=t->freq[v];
            while (x>=((LOW>>SCALE)<<8)*f) {
                if (p<=dst+12) goto fallback;
                *--p=(uint8_t)x;
                x>>=8;
            }
            x=((x/f)<<SCALE)+(x%f)+t->start[v];
        }
    }
    if (p<=dst+12) goto fallback;
    memcpy(dst+8,&x,4);
    memmove(dst+12,p,end-p);
    return 12+(int)(end-p);
fallback:
    dst[3]=0;
    memcpy(dst+8,src,n);
    return 8+n;
}
int k16_unpack(const uint8_t *src, int n, uint8_t *dst, int cap) {
    int size;
    if (n<12 || src[0]!='K' || src[1]!=16 || src[2]!=fmt) return 0;
    memcpy(&size,src+4,4);
    if (size<=0 || size>cap || size>MAX_RAW || size%width) return 0;
    if (!src[3]) {
        if (n!=8+size) return 0;
        memcpy(dst,src+8,size);
        return size;
    }
    if (src[3]!=mode) return 0;
    const uint8_t *p=src+12,*end=src+n;
    uint32_t x;
    memcpy(&x,src+8,4);
    if (x<LOW || x>=LOW*256u) return 0;
    for (int j=0;j<size;j+=width) {
        uint8_t *q=dst+j;
        if (count==74) memset(q+66,0,8);
        for (int i=0;i<count;++i) {
            const table *t=tables+cls[i];
            uint32_t a=x&(TOT-1), v=t->sym[a];
            x=t->freq[v]*(x>>SCALE)+a-t->start[v];
            while (x<LOW) {
                if (p==end) return 0;
                x=(x<<8)|*p++;
            }
            if (count==74 && i>=2 && i<34)
                q[66+(i-2)/4]|=(v>>8)<<(2*((i-2)%4));
            q[i+(count==74 && i>=66 ? 8:0)]=(uint8_t)v;
        }
    }
    return p==end && x==LOW ? size : 0;
}
int k16_tables_bytes(void) {return (int)sizeof(tables);}
