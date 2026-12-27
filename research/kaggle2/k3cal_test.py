"""Run the actual serialized experiment with fake inference and real C++ adapter."""
from k3cal_prepare import payload,head_cal,client_cal
from k3cal_guard import event,retryable,safe
from k3cal_summary import valid_adapter,MANDATORY
from pathlib import Path
from collections import Counter
import json,base64,struct,time,tempfile,subprocess,hashlib
import numpy as np

def scope(phase,ck=None):
    code=payload(phase,ck)
    assert code.count('__PROBE_NONCE_VALUE__')==code.count('__BENCHMARK_SECONDS__')==1
    assert 'k3cal_inventory' in code and 'k3cal_start' in code
    assert '("--reasoning","off")' in code and 'enable_thinking' in code
    assert 'r["head_patch_sha256"]=patch38(src)' in code
    assert 'candidates=_p37_pilots' not in code
    g=dict(__PROBE_NONCE_VALUE__='smoke',__BENCHMARK_SECONDS__=12000)
    exec(code.split('import threading\n_stop37=')[0],g)
    assert g['phase']==phase and g['prior_cal']==ck
    assert g['digest38'](g['TASKS37'])=="79d0196e1f289f75f87ef17b63168b62a25336b0e927ec8e235d135c0fc5c1f2"
    bank=g['cal_bank']()
    ids=[t['id'] for phase_ in bank for t in bank[phase_]]
    assert len(ids)==len(set(ids))==64 and set(MANDATORY).issubset(ids)
    assert len(set(q['prompt'] for q in g['LEARN_CAL']+g['DEV_CAL']+g['EXAM_CAL']))==104
    for items in bank.values():
        assert Counter(q['domain'] for q in items[:12])==dict.fromkeys(['logic','engineering','code','data'],3)
    t=next(q for q in bank['verify'] if q['id']=='k37-repair-12')
    rejection=g['evaluate37'](t,'def solve(a,b):\n import sys')
    assert rejection['failure']=='policy' and rejection['node']=='Import' and not rejection['executed']
    assert g['evaluate37'](t,'def solve(a,b): return sorted(a)==sorted(b)')['correct']
    return g

def exercise(g,root):
    # Hidden states are synthetic. Exercise the real fit and rank search.
    def capture(prefix):
        rng=np.random.default_rng(sum(prefix))
        return None,rng.normal(size=2560).astype('f'),rng.normal(size=248320).astype('f')
    records=[]
    def smoke():
        g['r']['hook']=dict(d=2560,vocab=248320)
        return 2560,248320
    def answer(q,arm,until):
        records.append((q['id'],arm))
        g['r']['results'].append(dict(id=q['id'],arm=arm,complete=True))
        g['r']['live_adapter'] |= arm=='adapted'
    g.update(smoke38=smoke,cal_answer=answer,manifest=[],ple={'sha256':'a'},root=root,
             tokens38=lambda s:[ord(t)%1024 for t in s],prefix38=lambda s:[len(s)],capture38=capture,
             process38=type('Live',(),dict(poll=lambda self:None))(),
             emit=lambda event,**kw:json.dumps(kw,allow_nan=False))
    g['r'].update(head_patch_sha256='a',runtime_commit='b',runtime_patch_sha256='c',ple_patch_sha256='d')
    g['cycle_cal']()
    ck=g['r']['checkpoint']; raw=base64.b64decode(ck['adapter_b64'])
    assert len(records)==2*len(g['cal_bank']()[g['phase']])==len(set(records))
    assert g['r']['live_adapter'] and g['r']['promotion']==False
    assert len(ck['training']['scores'])==19 and ck['training']['fit']==64 and ck['training']['dev']==16
    assert valid_adapter(raw) and ck['adapter_sha256']==hashlib.sha256(raw).hexdigest()
    return ck

client=client_cal()
assert 'k3cal_payload.py' in client and 'K3CAL_PRIOR_STATUS' in client
assert client.index('PREVIOUS_STATUS_UNCONFIRMED')<client.index('save_kernel(request)')
assert 'enable_gpu=False' in client and 'is_private=True' in client
st=dict(requested=False,no_request=False,terminal=False,transport=False,frozen=False,
        complete=False,closed=False,cancelled=False)
event(st,'K3CAL_SESSION_REQUESTING')
event(st,'JUPYTER_ERROR_TYPE ReadTimeout')
event(st,'K3CAL_CLEANUP {"ids":1,"accepted":1}')
assert not safe(st) and not retryable(st)
event(st,'K3CAL_KERNEL_CLOSED')
assert retryable(st)
event(st,'K2_CPU_PROGRESS {"stage":"k3cal_feature"}')
assert not retryable(st)
with tempfile.TemporaryDirectory() as tmp:
    p=Path(tmp)
    learn=scope('learn')
    ck=exercise(learn,p)
    ck2=exercise(scope('verify',json.loads(json.dumps(ck))),p)
    assert ck2['identity']==ck['identity'] and ck2['adapter_sha256']==ck['adapter_sha256']
    try:scope('verify',dict(ck,adapter_sha256='bad'))
    except AssertionError:pass
    else:raise AssertionError('corrupt checkpoint accepted')
    (p/'ggml.h').write_text('#include <cassert>\n#define GGML_ASSERT assert\n')
    (p/'unit.cpp').write_text(head_cal()+'''
int main(){
    std::vector<float> scores(248320), h(2560);
    if(std::fread(h.data(),4,h.size(),stdin)!=h.size()) return 1;
    kamara38(scores.data(),scores.size(),h.data(),h.size(),".");
    return std::fwrite(scores.data(),4,scores.size(),stdout)==scores.size()?0:2;
}
''')
    subprocess.run(['g++','-std=c++17','-Wall','-Wextra','-Werror','unit.cpp','-o','unit'],check=True,cwd=tmp)
    x=np.random.default_rng(810).normal(size=2560).astype('<f4')
    def run(mode):
        (p/'mode').write_text(mode)
        return np.frombuffer(subprocess.check_output(['./unit'],input=x.tobytes(),cwd=tmp),'<f4')
    raw=(p/'head').read_bytes()
    assert not run('O').any() and not run('T').any()
    assert np.array_equal(np.frombuffer((p/'capture').read_bytes(),'<f4',2560,8),x)
    magic,d,nv,k=struct.unpack_from('<4i',raw)
    ids=np.frombuffer(raw,'<i4',k,16)
    v=np.frombuffer(raw,'<f4',offset=16+4*k)
    expected=(x/np.linalg.norm(x)-v[:d])@v[d:17*d].reshape(d,16)@v[17*d:].reshape(k,16).T
    actual=run('A')
    assert np.allclose(actual[ids],np.clip(expected,-1.5,1.5),atol=1e-5) and actual.any()
    assert np.argmax(run('S'))==ids[0]
    (p/'head').write_bytes(learn['encode_cal'](nv,[1],np.zeros(d),np.zeros((d,16)),np.zeros((1,16))))
    assert not run('Z').any()
print('K3CAL_OK: CPU adapter, calibration, controlled switching, fresh pairs, frozen restore, safety checks.')
