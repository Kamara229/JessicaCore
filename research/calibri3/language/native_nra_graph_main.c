/* Offline graph bridge consuming the six actual early layer states of native core.
 * The graph is not yet injected at L6; no Python in this process. */
#include "native_nra_graph.h"
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
static long peak(void){
    FILE *f=fopen("/proc/self/status","r");if(!f)return -1;
    char line[256];long v=-1;
    while(fgets(line,sizeof line,f))if(sscanf(line,"VmHWM: %ld",&v)==1)break;
    fclose(f);return v;
}
int main(int argc,char **argv){
    if(argc!=5)return 1;
    size_t t=strtoul(argv[1],NULL,10);if(t<2||t>256)return 2;
    NraProjector *p=malloc(sizeof *p);NraGraphPlan *g=malloc(sizeof *g);
    float *early=malloc(6*t*320*4),*projected=malloc(12*t*320*4),
          *output=malloc(t*(6+8+16+8)*4);
    if(!p||!g||!early||!projected||!output)return 3;
    FILE *f=fopen(argv[2],"rb");if(!f)return 4;
    if(fread(p,sizeof *p,1,f)!=1||fread(g,sizeof *g,1,f)!=1||fgetc(f)!=EOF)return 5;
    fclose(f);
    f=fopen(argv[3],"rb");if(!f)return 6;
    /* Native trace starts with embeddings, then post-hook L1..L12. */
    if(fseek(f,(long)(t*320*4),SEEK_SET)||fread(early,4,6*t*320,f)!=6*t*320)return 7;
    fclose(f);
    nra_project(p,early,projected,t);
    if(nra_graph(g,projected,t,output,output+6*t,output+14*t,output+30*t))return 8;
    for(size_t j=0;j<12*t*320;j++)if(!isfinite(projected[j]))return 9;
    for(size_t j=0;j<38*t;j++)if(!isfinite(output[j]))return 10;
    f=fopen(argv[4],"wb");if(!f)return 11;
    if(fwrite(projected,4,12*t*320,f)!=12*t*320||fwrite(output,4,38*t,f)!=38*t||fclose(f))return 12;
    long rss=peak();if(rss<=0)return 13;
    printf("NATIVE_NRA_GRAPH {\"tokens\":%zu,\"peak_rss_kib\":%ld,\"projector_bytes\":%zu,\"graph_plan_bytes\":%zu,\"score_row_bytes\":%zu,\"graph_scratch_bytes\":%zu}\n",t,rss,sizeof *p,sizeof *g,t*4,t*397*4);
    free(p);free(g);free(early);free(projected);free(output);
    return 0;
}
