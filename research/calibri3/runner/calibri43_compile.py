"""Build the native NRA bridge from the verified research source tree."""
import json,sys,subprocess
from pathlib import Path
w=Path(sys.argv[1]);s=w/"wide_src"
p=s/"nra43_bridge.c"
p.write_text(r'''
#include "native_architecture.h"
#include <stdlib.h>
#include <string.h>
void *nra43_open(const char *graph,const char *joint,const char *balance){
 NraOnpath *p=calloc(1,sizeof *p);if(!p)return NULL;
 if(nra_open(p,graph,joint,balance)){free(p);return NULL;}
 return p;
}
int nra43_run(void *ptr,const float *states,size_t t,float *out){
 NraOnpath *p=ptr;if(!p||t<2||t>8192)return 1;
 nra_close(p);p->captured=p->called=0;p->tokens=0;
 float *h=malloc(t*320*sizeof(float));if(!h)return 2;
 int rc=0;
 for(unsigned l=0;l<6;l++){
  memcpy(h,states+l*t*320,t*320*sizeof(float));
  rc=nra_observe(p,h,t,l);if(rc)break;
 }
 if(!rc)memcpy(out,p->applied,320*sizeof(float));
 free(h);nra_close(p);return rc;
}
''')
m=json.loads((w/"portable_f55/manifest.json").read_text())
subprocess.run(["cc",*m["flags"],"-fPIC","-shared","-I",str(s),*[str(s/n) for n in m["sources"]],str(p),"-lm","-lpcre2-8","-lz","-o",str(w/"nra43.so")],check=True,timeout=240)
print("C43_NRA_BRIDGE_BUILT",flush=True)
