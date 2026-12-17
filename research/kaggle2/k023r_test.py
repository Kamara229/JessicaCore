from pathlib import Path
import ast, re, time, subprocess, sys
from unittest.mock import patch
root=Path(__file__).parent
native=(root/'k023r_native.py').read_text()
remote=(root/'k023r_remote.py').read_text()
session=(root/'k023r_session.py').read_text()
for src in (session,native,remote):compile(src,"source","exec")
keys=re.findall(r'"K22_A(\d+)"',native)
assert list(map(int,keys))==list(range(12))
assert remote.index("dependency_preflight")<remote.index('first="UD-IQ1_S/')
assert remote.index("def checkpoint(")<remote.index('checkpoint("hardware"')
assert 'actual_gather_outputs",0)<1024' in session
for profile in ("physical","runtime","multi","activation","thinking"):
    src=remote.replace("__K2_NATIVE__",repr(native)).replace("__K2_SMOKE__","False").replace("__K2_PROFILE__",repr(profile)).replace("__BENCHMARK_SECONDS__","3600").replace("__PROBE_NONCE_VALUE__","'test'")
    compile(src,"remote","exec")
def extract(s,name):
    f=next(n for n in ast.walk(ast.parse(s)) if isinstance(n,ast.FunctionDef) and n.name==name)
    exec(compile(ast.Module(body=[f],type_ignores=[]),"test","exec"),globals())
extract(remote,"remaining_download")
experiment_deadline=time.monotonic()+2100
assert 1378<=remaining_download()<=1380
experiment_deadline=time.monotonic()+750
try:remaining_download()
except TimeoutError:pass
else:raise AssertionError
extract(session,"cli")
workflow_started=time.monotonic()
bad=subprocess.CompletedProcess([],1,"","HTTP 429")
ok=subprocess.CompletedProcess([],0,"COMPLETE","")
with patch("time.sleep") as wait,patch("subprocess.run",side_effect=[bad,ok]):
    assert cli("kernels","status") is ok
    wait.assert_called_once_with(30)
with patch("time.sleep"),patch("subprocess.run",return_value=bad) as call:
    try:cli("kernels","status")
    except SystemExit as exc:assert 'RATE_LIMITED' in str(exc)
    else:raise AssertionError
    assert call.call_count==4
print("K023R_PREFLIGHT_OK")
from types import SimpleNamespace
import math
numpy=SimpleNamespace(prod=math.prod)
extract(remote,"collect_inventory")
counts={}
collect_inventory(counts,SimpleNamespace(tensors=[]))
assert counts=={}
for name,group in [('blk.4.ffn_down_exps.weight','experts'),('per_layer_token_embd.weight','ple'),('output.weight','other')]:
    t=SimpleNamespace(name=name,shape=[10,20],n_bytes=50)
    collect_inventory(counts,SimpleNamespace(tensors=[t]))
    assert counts[group]==dict(parameters=200,tensor_bytes=50,count=1)
print("GGUF_INVENTORY_OK")
