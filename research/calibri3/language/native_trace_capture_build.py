"""FAST-9 isolated native training build: export all L12 pre-down traces
during the normal cached context_scores pass. Do not patch deployment files."""
from pathlib import Path
import re

def change(p,a,b):
    s=p.read_text();assert s.count(a)==1,(p,a);p.write_text(s.replace(a,b))

def patch_trace(scratch):
    p=scratch/'native_core.c';s=p.read_text()
    # Existing ffn last-token ABI is kept. A nonzero stride writes each row.
    s=s.replace('size_t t,float *trace){','size_t t,float *trace,size_t trace_stride){',1)
    old='if(trace&&p+n==t)memcpy(trace,gate+(n-1)*FF,FF*sizeof(float));'
    assert s.count(old)==1
    s=s.replace(old,'''if(trace){
            if(trace_stride)for(size_t j=0;j<n;j++)memcpy(trace+(p+j)*trace_stride,gate+j*FF,FF*sizeof(float));
            else if(p+n==t)memcpy(trace,gate+(n-1)*FF,FF*sizeof(float));
        }''')
    old='if(trace&&p+1==t)memcpy(trace,gate,FF*sizeof(float));'
    assert s.count(old)==1
    s=s.replace(old,'''if(trace){
            if(trace_stride)memcpy(trace+p*trace_stride,gate,FF*sizeof(float));
            else if(p+1==t)memcpy(trace,gate,FF*sizeof(float));
        }''')
    # Both original functions use last-token-only semantics.
    s,n=re.subn(r'(trace\?trace\+H\+[0-5]\*FF:NULL)\)',r'\1,0)',s)
    assert n==12
    start=s.index('int core_layer_cached(');end=s.index('\n#endif',start)
    fn=s[start:end]
    assert fn.count('float *trace=NULL;')==1
    fn=fn.replace('int core_layer_cached(','int core_layer_cached_full_trace(',1).replace('size_t cap){','size_t cap,float *trace){',1).replace('    float *trace=NULL;\n','',1)
    old='if(trace)memcpy(trace,h+(t-1)*H,H*sizeof(float));'
    assert fn.count(old)==1
    fn=fn.replace(old,'if(trace)for(size_t j=0;j<t;j++)memcpy(trace+j*C3_LATE_WIDTH,h+j*H,H*sizeof(float));')
    fn,n=re.subn(r'(trace\?trace\+H\+[0-5]\*FF:NULL),0\)',r'\1,C3_LATE_WIDTH)',fn)
    assert n==6
    p.write_text(s[:end]+'\n'+fn+s[end:])
    p=scratch/'native_core.h'
    change(p,'void core_norm(','''#ifdef C3_FULL_CACHE
int core_layer_cached_full_trace(C3Bank*,const CoreLayer*,float*,size_t,float,float,size_t,float*,size_t,float*);
extern int c3_trace_enabled;
#endif
void core_norm(''')
    p=scratch/'native_upper_cache.h'
    change(p,'float *kv,*final;','float *kv,*final,*training_trace;')
    p=scratch/'native_upper_cache.c'
    change(p,'free(c->kv);free(c->final);memset','free(c->kv);free(c->final);free(c->training_trace);memset')
    change(p,'    if(!kv||!final){free(kv);free(final);return 1;}','''    float *trace=c3_trace_enabled?malloc(cap*C3_LATE_WIDTH*sizeof(float)):NULL;
    if(!kv||!final||(c3_trace_enabled&&!trace)){free(kv);free(final);free(trace);return 1;}''')
    change(p,'        memcpy(final,c->final,keep*H*sizeof(float));','''        memcpy(final,c->final,keep*H*sizeof(float));
        if(trace)memcpy(trace,c->training_trace,keep*C3_LATE_WIDTH*sizeof(float));''')
    change(p,'    free(c->kv);free(c->final);\n    c->kv=kv;c->final=final;c->cap=cap;','''    free(c->kv);free(c->final);free(c->training_trace);
    c->kv=kv;c->final=final;c->training_trace=trace;c->cap=cap;''')
    change(p,'        if(core_layer_cached(&r->bank,&r->core.layer[l],suffix,n,r->core.epsilon,r->core.theta,keep,c->kv+(l-6)*KV_ROWS*c->cap*D,c->cap))return 3;','''        float *kv=c->kv+(l-6)*KV_ROWS*c->cap*D;
        if(c3_trace_enabled&&l==11){
            float *trace=c->training_trace+keep*C3_LATE_WIDTH;
            for(size_t j=0;j<n;j++)memcpy(trace+j*C3_LATE_WIDTH+H+6*FF,z+j*GT_RANK,GT_RANK*sizeof(float));
            if(core_layer_cached_full_trace(&r->bank,&r->core.layer[l],suffix,n,r->core.epsilon,r->core.theta,keep,kv,c->cap,trace))return 3;
        }else if(core_layer_cached(&r->bank,&r->core.layer[l],suffix,n,r->core.epsilon,r->core.theta,keep,kv,c->cap))return 3;''')
    p=scratch/'native_text_main.c'
    change(p,'static long peak(void){','int c3_trace_enabled;\nstatic long peak(void){')
    change(p,'    float threshold=0;','''    const char *trace_path=getenv("C3_TRACE_DUMP");
    FILE *trace_file=NULL;
    if(trace_path){
        if(!audit_context||!(trace_file=fopen(trace_path,"wb")))return 44;
        c3_trace_enabled=1;
        if(fwrite(&count,4,1,trace_file)!=1)return 45;
    }
    float threshold=0;''')
    change(p,'            if(contextual&&fwrite(context,4,t*320,out)!=t*320)return 27;','''            if(contextual&&fwrite(context,4,t*320,out)!=t*320)return 27;
            if(trace_file){
                if(r->upper.len!=t||!r->upper.training_trace||fwrite(&t,4,1,trace_file)!=1||
                   fwrite(r->upper.training_trace,4,(size_t)t*C3_LATE_WIDTH,trace_file)!=(size_t)t*C3_LATE_WIDTH)return 46;
            }''')
    change(p,'    if(fgetc(f)!=EOF||fclose(f)||fclose(out))return 23;','''    if(trace_file&&fclose(trace_file))return 47;
    if(fgetc(f)!=EOF||fclose(f)||fclose(out))return 23;''')
