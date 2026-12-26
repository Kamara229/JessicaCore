"""Offline preflight of the actual serialized module + client and skill checks."""
from k38prepare import build38,client38,here,read
from k38fit import encode38,fit38,scaled38,digest38
from k38learnset import LEARN38,DEV38
from k38exam import EXAM38
from k37tasks import TASKS37
from collections import Counter
from pathlib import Path
import tempfile,subprocess,struct,base64,json
import numpy as np
assert digest38(TASKS37)=='79d0196e1f289f75f87ef17b63168b62a25336b0e927ec8e235d135c0fc5c1f2'
for bank,n in [(LEARN38,8),(DEV38,2),(EXAM38[:12],3),(EXAM38[12:],3)]:
    assert Counter(x['domain'] for x in bank)==dict.fromkeys(('code','logic','data','engineering'),n)
assert len({x['prompt'] for x in LEARN38+DEV38+EXAM38+TASKS37})==112
rng=np.random.default_rng(38)
rows=[(rng.normal(size=32).astype('<f4'),i%5,6+i%6,-1) for i in range(32)]
blob,d=fit38(rows,rows[:8],16)
assert d['chosen']>0
ck=dict(phase='learn',adapter_b64=base64.b64encode(blob).decode(),adapter_sha256=digest38(blob))
for p in ('learn','verify'):
    s=build38(p,ck if p=='verify' else None)
    assert 'k38_inventory' in s and 'k38_start' in s and 'r["head_patch_sha256"]=patch38(src)' in s
    assert s.count('__PROBE_NONCE_VALUE__')==s.count('__BENCHMARK_SECONDS__')==1
    g={'__PROBE_NONCE_VALUE__':'test','__BENCHMARK_SECONDS__':10000}
    exec(s.split('import threading\n_stop37=')[0],g)
    assert g['phase']==p and g['digest38'](g['EXAM38'])==digest38(EXAM38)
    assert '_p37_pilots(root,xtr,xh,n)' not in s
assert 'k38payload.py' in client38()
with tempfile.TemporaryDirectory() as td:
    path=Path(td)
    (path/'ggml.h').write_text('#include <cassert>\n#define GGML_ASSERT assert\n')
    (path/'unit.cpp').write_text(read('k38head.cpp')+'''
int main(){
    float logits[16]={}, x[32]={};
    if(std::fread(x,4,32,stdin)!=32) return 2;
    kamara38(logits,16,x,32,".");
    return std::fwrite(logits,4,16,stdout)==16?0:3;
}
''')
    subprocess.run(['g++','-std=c++17','-Wall','-Wextra','-Werror','unit.cpp','-o','unit'],check=True,cwd=td)
    x=rows[0][0]
    def run(mode):
        (path/'mode').write_text(mode)
        return np.frombuffer(subprocess.check_output(['./unit'],input=x.tobytes(),cwd=td),'<f4')
    raw=scaled38(blob,.5)
    (path/'head').write_bytes(raw)
    assert not run('O').any() and not run('T').any()
    buf=(path/'capture').read_bytes()
    assert np.array_equal(np.frombuffer(buf,'<f4',32,8),x)
    k=struct.unpack_from('<4i',raw)[-1]
    ids=np.frombuffer(raw,'<i4',k,16)
    a=np.frombuffer(raw,'<f4',offset=16+4*k)
    out=(x/np.linalg.norm(x)-a[:32])@a[32:160].reshape(32,4)@a[160:].reshape(k,4).T
    actual=run('A')
    assert np.allclose(actual[ids],np.clip(out,-1.5,1.5),atol=1e-5) and actual.any()
    assert np.argmax(run('S'))==ids[0]
    (path/'head').write_bytes(encode38(16,[1],np.zeros(32),np.zeros((32,4)),np.zeros((1,4))))
    assert not run('Z').any()
print('K38_PREFLIGHT_OK: balanced training/dev/exam, native rank-4 capture, zero, live, override, payloads')
