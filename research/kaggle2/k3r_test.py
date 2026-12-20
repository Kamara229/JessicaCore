from pathlib import Path
import ast,json
from k3c_protocol import protocol
a,b,c=protocol()
assert len(a)==2500 and len(b)==50 and len(c)==100
assert not {x["prompt"] for x in a}&{x["prompt"] for x in b+c}
prefix=Path("k3b_remote.py").read_text().split('try:\n    assert r["cpu_only"]',1)[0]
source=prefix+"\n"+Path("k3c_protocol.py").read_text()+"\n"+Path("k3r_stage.py").read_text()
source=source.replace("__K3_PHASE__",repr("transfer")).replace("__K3_INPUTS__",repr({"seed":json.loads(Path("k3b_seed.json").read_text())})).replace("__PROBE_NONCE_VALUE__",repr("unit")).replace("__BENCHMARK_SECONDS__","120")
compile(source,"payload","exec")
ast.parse(Path("k3r_stage.py").read_text())
print("PASS: disjoint transfer/validation/test protocol and structural payload compilation")
