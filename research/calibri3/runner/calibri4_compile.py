"""Build a research-only native executable supporting old C3L2 and new C3L3.
Original portable manifest and all source files remain immutable.
"""
import json,shutil,subprocess,sys,hashlib
from pathlib import Path
w=Path(sys.argv[1]);r=w/"portable_f55";m=json.loads((r/"manifest.json").read_text())
assert all(hashlib.sha256((r/p).read_bytes()).hexdigest()==v for p,v in m["sha256"].items())
s=w/"wide_src";shutil.copytree(r/"src",s)
p=s/"native_language_head.c";a=p.read_text()
def repl(x,y):
 global a
 assert a.count(x)==1,x
 a=a.replace(x,y)
repl("(h[0]!=0x314c3343&&h[0]!=0x324c3343)","(h[0]!=0x314c3343&&h[0]!=0x324c3343&&h[0]!=0x334c3343&&h[0]!=0x344c3343&&h[0]!=0x354c3343)")
repl("p->slots=h[0]==0x324c3343?2:1;p->rank=p->slots==2?64:32;","p->slots=h[0]==0x314c3343?1:2;p->rank=(h[0]==0x344c3343||h[0]==0x354c3343)?2048:(h[0]==0x334c3343?128:(p->slots==2?64:32));")
repl("float x[320],z[64],m=0,v=0;","float x[320],z[2048],m=0,v=0;")
repl("size_t stride=p->rank*320+p->count*(p->rank+2),n=p->slots*stride;","p->global=h[0]==0x354c3343;size_t stride=p->rank*320+p->count*(p->rank+2),n=p->slots*stride+(p->global?p->rank*320:0);")
repl("    return 0;\nbad:language_close(p);return 4;","    if(p->global)for(size_t j=p->slots*stride;j<n;j++)if(!isfinite(half(p->data[j])))goto bad;\n    return 0;\nbad:language_close(p);return 4;")
a+=r"""
/* C4 global tied-vocabulary residual with pooled normalized context.
 * Retain old sparse correction for exact migration. Shared up projection.
 */
static void c4_norm(const float *h,float *x){
 float m=0,v=0;for(unsigned j=0;j<320;j++)m+=h[j];m/=320;
 for(unsigned j=0;j<320;j++){x[j]=h[j]-m;v+=x[j]*x[j];}
 float inv=1.f/sqrtf(v/320+1e-5f);for(unsigned j=0;j<320;j++)x[j]*=inv;
}
int language_global(const C3Language *p,const float *h,const float *context,size_t t,unsigned slot,float *out){
 if(!p->global)return 0;
 if(p->rank!=2048||slot>1||!t)return 1;
 size_t stride=p->rank*320+p->count*(p->rank+2);
 const uint16_t *d=p->data+slot*stride,*g=p->data+p->slots*stride;
 float x[320],tmp[320],z[2048];c4_norm(h,x);
 for(size_t i=0;i<t;i++){c4_norm(context+i*320,tmp);for(unsigned j=0;j<320;j++)x[j]+=.25f*tmp[j]/(float)t;}
 for(unsigned i=0;i<p->rank;i++){
  float a=0;for(unsigned j=0;j<320;j++)a+=half(d[i*320+j])*x[j];
  z[i]=.5f*a*(1.f+erff(a*.7071067811865475244f));
 }
 for(unsigned i=0;i<320;i++){
  float a=0;for(unsigned j=0;j<p->rank;j++)a+=half(g[i*p->rank+j])*z[j];
  if(!isfinite(a))return 2;out[i]=a;
 }
 return 0;
}
"""
p.write_text(a)
p=s/"native_language_head.h";a=p.read_text()
repl("unsigned count,vocab,rank,slots;","unsigned count,vocab,rank,slots,global;")
repl("int language_apply(","int language_global(const C3Language *,const float *,const float *,size_t,unsigned,float *);\nint language_apply(")
p.write_text(a)
p=s/"native_architecture.c";a=p.read_text()
repl("    if(copy_apply(&r->copy,ids,context,t,h,logits,slot))return 5;",r"""    if(r->language.global){
        float delta[H];size_t n=C3_VOCAB+r->vocab.count;float *extra=malloc(n*sizeof(float));
        if(!extra)return 6;
        int rc=language_global(&r->language,h,context,t,slot,delta);
        if(!rc)rc=c3_linear(&r->bank,r->core.embedding,delta,extra,H,C3_VOCAB);
        if(!rc)rc=vocab_scores(&r->vocab,&r->bank,r->core.embedding,delta,extra+C3_VOCAB);
        if(!rc)for(size_t j=0;j<n;j++)logits[j]+=extra[j];
        free(extra);if(rc)return 6;
    }
    if(copy_apply(&r->copy,ids,context,t,h,logits,slot))return 5;""")
repl("if(context||r->copy.data){","if(context||r->copy.data||r->language.global){")
p.write_text(a)
(w/"native").rename(w/"native-original")
subprocess.run(["cc",*m["flags"],"-I",str(s),*[str(s/n) for n in m["sources"]],"-lm","-lpcre2-8","-lz","-o",str(w/"native")],check=True,timeout=240)
print("WIDTH_NATIVE_BUILD",hashlib.sha256((w/"native").read_bytes()).hexdigest(),flush=True)
