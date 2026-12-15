"""Build the isolated training-only pre-NRA stream variant."""
from pathlib import Path
def change(path,a,b):
    s=path.read_text();assert s.count(a)==1,(path,a);path.write_text(s.replace(a,b))
def patch_early(scratch):
    p=scratch/'native_text_main.c'
    change(p,'#include "native_architecture.h"','#include "native_architecture.h"\n#include "native_early_cache.h"\nEarlyCache c3_early_cache;')
    change(p,'    float threshold=0;', '''    const char *ec_read=getenv("C3_EARLY_READ"),*ec_write=getenv("C3_EARLY_WRITE");
    if(ec_read||ec_write){
        if(!audit_context||(ec_read&&ec_write)||ec_open(&c3_early_cache,ec_read?ec_read:ec_write,ec_write!=NULL,count))return 40;
    }
    float threshold=0;''')
    change(p,'    if(fgetc(f)!=EOF||fclose(f)||fclose(out))return 23;', '''    if(c3_early_cache.f&&ec_close(&c3_early_cache))return 41;
    if(fgetc(f)!=EOF||fclose(f)||fclose(out))return 23;''')
    change(p,'if(rss<=0||used!=409)return 24;', 'if(rss<=0||(ec_read?used==0:used!=409))return 24;\n    if(ec_read)printf("C3_EARLY_REPLAY %u\\n",c3_early_cache.done);')
    p=scratch/'native_prefix_cache.c'
    change(p,'#include "native_architecture.h"','#include "native_architecture.h"\n#include "native_early_cache.h"')
    change(p,'    size_t start=0;', '''    if(c3_early_cache.f&&!c3_early_cache.write){
        if(reserve(c,t,0))return 40;
        c->len=0;
        if(ec_record(&c3_early_cache,ids,(uint32_t)t,c->states,c->cap,carry))return 41;
        for(unsigned l=0;l<EARLY;l++){
            memcpy(h,c->states+l*c->cap*H,t*H*sizeof(float));
            if(nra_observe(&r->nra,h,t,l))return 42;
        }
        memcpy(c->carry,carry,t*GT_RANK*sizeof(float));
        memcpy(c->ids,ids,t*sizeof(uint32_t));c->len=t;c->reused+=t;
        return 0;
    }
    size_t start=0;''')
    change(p,'    c->reused+=start;c->computed+=n;', '''    if(c3_early_cache.f&&c3_early_cache.write&&ec_record(&c3_early_cache,ids,(uint32_t)t,c->states,c->cap,carry))return 43;
    c->reused+=start;c->computed+=n;''')
