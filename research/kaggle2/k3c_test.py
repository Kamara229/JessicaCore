import ast,json
from pathlib import Path
from k3c_protocol import protocol,features,DOMAINS
a,b,c=protocol()
assert [len(x) for x in (a,b,c)]==[2500,50,100]
assert len({x["id"] for x in a+b+c})==2650
assert all(x["expected"]==x["answer"] for x in a+b+c)
assert len(features("Python code"))==256 and features("Python code")==features("Python code")
assert features("Python code")!=features("русский текст")
prefix=Path("k3b_remote.py").read_text().split('try:\n    assert r["cpu_only"]',1)[0]
source=prefix+"\n"+Path("k3c_protocol.py").read_text()+"\n"+Path("k3c_stage.py").read_text()
source=source.replace("__K3_PHASE__",repr("audit")).replace("__K3_INPUTS__",repr({"seed":json.loads(Path("k3b_seed.json").read_text())})).replace("__PROBE_NONCE_VALUE__",repr("unit")).replace("__BENCHMARK_SECONDS__","120")
compile(source,"payload","exec")
print("PASS: disjoint 2500/50/100 protocol, deterministic routing features, payload compilation")
