"""Offline workflow preflight. Exercise stage wiring, missed cases and expansion gates."""
from k39prepare import build39,client39,read,here
from k39guard import event,retryable
from pathlib import Path
from collections import Counter
import time, json, tempfile
client=client39()
assert 'k39payload.py' in client and 'K39_KERNEL_CLOSED' in client and 'K39_CLEANUP' in client
assert 'enable_gpu=False' in client and 'is_private=True' in client
assert 'K39_SESSION_REQUESTING' in client
def fake(phase,prior,lose=None):
    payload=build39(phase,prior)
    assert payload.count('__PROBE_NONCE_VALUE__')==payload.count('__BENCHMARK_SECONDS__')==1
    assert 'k39_start' in payload and 'k39_inventory' in payload and 'r["mmid_patch_sha256"]=patch_moe37(src)' in payload
    ns=dict(__PROBE_NONCE_VALUE__='test',__BENCHMARK_SECONDS__=12000)
    exec(payload.split('import threading\n_stop37=')[0],ns)
    assert ns['phase']==phase and ns['prior39']==prior
    assert ns['hash39'](ns['TASKS37'])=='79d0196e1f289f75f87ef17b63168b62a25336b0e927ec8e235d135c0fc5c1f2'
    picked=ns['_m39_choose']({},ns['frozen39'],False)[0]
    assert len(picked)==60
    bank=ns['tasks39']()
    assert [t['id'] for t in bank['diagnose'][:2]]==['k37-composition-11','k37-composition-12']
    assert Counter(t['domain'] for t in bank['expand'])=={'logic':6,'code':6,'data':6,'engineering':6}
    assert min(t['limit'] for t in bank['expand'])==96
    assert all(len(a)==len({t['id'] for t in a}) for a in bank.values())
    assert len({t['id'] for t in bank['expand']+bank['extra']})==38
    report=ns['r'];report.update(servers=[],results=[],comparisons=[])
    def dummy(arm,selected,until,archive=None,slices=None):
        assert (archive is not None)==(phase!='diagnose')
        assert time.monotonic()<until<ns['deadline']
        assert (slices is None)==(arm in ('base','ple26'))
        rows=[]
        for i,t in enumerate(selected):
            item=dict(id=t['id'],complete=True,correct=True,arm=arm)
            if not i and arm==lose:item['correct']=False
            if not i and arm+'!'==lose:item['complete']=False
            rows.append(item)
        return dict(arm=arm,rows=rows,runtime_verified=True)
    ns.update(root=Path('.'),run39=dummy,emit=lambda tag,**kw:json.dumps(kw,allow_nan=False))
    def stats(x,n=60):
        return dict(bpp=.53,measured_experts=n,experts=n,joint=dict(n=n*2,mean=x,p95=x+.02),weights=dict(mean=x))
    codec=dict(c3=stats(.98),better=stats(.93))
    allow=bool(phase=='expand' and prior['decision']['allow_expansion'])
    if allow:codec['expanded']=stats(.94,120)
    ns['run_study39'](bank,codec,Path('a') if phase!='diagnose' else None,allow)
    assert not ns['improvement39'](dict(c3=stats(.8),better=stats(.9)))
    return dict(phase=phase,identity={},verified=True,signatures={'c3':'abc','better':'def'},decision=report['decision'])
ok=fake('diagnose',None)
assert ok['decision']['missing_solved']==2
combo=fake('combine',ok)
assert combo['decision']['allow_expansion'] and fake('expand',combo)['decision']['expanded']
for bad in ('better','better!','joint','joint!'):
    combo=fake('combine',fake('diagnose',None,bad),bad)
    assert not combo['decision']['allow_expansion'] and not fake('expand',combo)['decision']['expanded']
print('K39 offline preflight: exact replay IDs, paired tests, positive/negative/incomplete gates, 3 payloads verified')
