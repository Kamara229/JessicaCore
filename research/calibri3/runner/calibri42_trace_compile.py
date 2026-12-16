"""Diagnostic-only native build; never changes the pinned portable sources."""
import json,sys,subprocess
from pathlib import Path
w=Path(sys.argv[1]);s=w/"wide_src"
p=s/"native_architecture.c";a=p.read_text()
a='#include <stdio.h>\n'+a
def insert(old,new):
 global a
 assert a.count(old)==1,old
 a=a.replace(old,new)
dump=r'''{const char *trace=getenv("C42_LAYER_TRACE");if(trace){FILE *f=fopen(trace,"ab");if(!f)goto done;size_t nh=fwrite(h,sizeof(float),t*H,f),ng=fwrite(carry,sizeof(float),t*GT_RANK,f);int rc0=fclose(f);if(rc0||nh!=t*H||ng!=t*GT_RANK)goto done;}}'''
insert("    for(unsigned l=first_layer;l<NL;l++){","    "+dump+"\n    for(unsigned l=first_layer;l<NL;l++){")
insert("        if(nra_observe(&r->nra,h,t,l))goto done;","        "+dump+"\n        if(nra_observe(&r->nra,h,t,l))goto done;\n        "+dump)
p.write_text(a)
m=json.loads((w/"portable_f55/manifest.json").read_text())
flags=[f for f in m["flags"] if not f.startswith(("-DC3_PREFIX_CACHE","-DC3_FULL_CACHE"))]
(w/"native").rename(w/"native-cached")
subprocess.run(["cc",*flags,"-I",str(s),*[str(s/n) for n in m["sources"]],"-lm","-lpcre2-8","-lz","-o",str(w/"native")],check=True,timeout=240)
print("C42_TRACE_BUILD",flags,flush=True)
