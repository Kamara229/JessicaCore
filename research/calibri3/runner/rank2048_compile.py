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
repl("(h[0]!=0x314c3343&&h[0]!=0x324c3343)","(h[0]!=0x314c3343&&h[0]!=0x324c3343&&h[0]!=0x334c3343&&h[0]!=0x344c3343)")
repl("p->slots=h[0]==0x324c3343?2:1;p->rank=p->slots==2?64:32;","p->slots=h[0]==0x314c3343?1:2;p->rank=h[0]==0x344c3343?2048:(h[0]==0x334c3343?128:(p->slots==2?64:32));")
repl("float x[320],z[64],m=0,v=0;","float x[320],z[2048],m=0,v=0;")
p.write_text(a)
(w/"native").rename(w/"native-original")
subprocess.run(["cc",*m["flags"],"-I",str(s),*[str(s/n) for n in m["sources"]],"-lm","-lpcre2-8","-lz","-o",str(w/"native")],check=True,timeout=240)
print("WIDTH_NATIVE_BUILD",hashlib.sha256((w/"native").read_bytes()).hexdigest(),flush=True)
