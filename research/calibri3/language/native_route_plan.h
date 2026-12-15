/* A2 research-only packed routes: 11 transitions x 32 channels x 2 bits.
 * Loaded once before any prefix cache is populated. No runtime mutation. */
#ifndef C3_NATIVE_ROUTE_PLAN_H
#define C3_NATIVE_ROUTE_PLAN_H
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#define C3_ROUTE_BYTES 88
static int route_load(const char *path,TunnelPlan *p){
    FILE *f=fopen(path,"rb");if(!f)return 1;
    const size_t original=sizeof(float)*(2*GT_RANK*H+2*NL);
    unsigned char header[12];
    int rc=fread(p,1,original,f)!=original;
    if(!rc){
        int ch=fgetc(f);
        if(ch!=EOF){
            header[0]=(unsigned char)ch;
            if(fread(header+1,1,11,f)!=11||memcmp(header,"C3R",3)||
               (header[3]!='1'&&header[3]!='2')||header[4]!=11||header[6]||header[7]||
               (header[3]=='1'?header[5]!=0:(header[5]<2||header[5]>6))||
               header[8]!=32||header[9]||header[10]||header[11]||
               fread(p->routes,1,C3_ROUTE_BYTES,f)!=C3_ROUTE_BYTES||fgetc(f)!=EOF)rc=1;
            if(!rc)p->route_shift=header[5];
        }
    }
    if(ferror(f))rc=1;
    fclose(f);return rc;
}
static inline unsigned route_at(const TunnelPlan *p,unsigned layer,unsigned channel){
    unsigned i=(layer-1)*GT_RANK+channel;
    return (p->routes[i>>2]>>((i&3)*2))&3;
}
#endif
