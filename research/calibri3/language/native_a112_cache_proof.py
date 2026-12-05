"""A10.12 proof-only native early-cache benchmark for independent-role plans.

No training, deployment, or model promotion. Replay must match exact native
logits, hidden states and context on BOTH banks before cache reuse is allowed.
"""
import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from .native_route_audit import build_routes,compare
from .native_c3p4_audit import extract
from .native_text_bridge import TextRuntime
from .native_early_cache_key import seal,verify
from .native_a112_cache_scope import scope_key,verify_pair,self_test
from .native_route_learning import sha

class ReplayRuntime(TextRuntime):
    def call(self,*args,**kwargs):
        stats=super().call(*args,**kwargs)
        assert stats['early_replayed']==stats['core_forwards']==stats['rows']
        return stats

def prove(parent,trial,recipe,tokenizer,head,copy,role,prefixes,out,full):
    out=Path(out).resolve()
    self_test()
    assert len(parent)==len(trial)==8 and parent[0]!=trial[0]
    assert [sha(p) for p in parent[1:]]==[sha(p) for p in trial[1:]]
    assert sha(parent[0])!=sha(trial[0]) and verify_pair(parent[0],trial[0],parent[1])
    frozen={p:sha(p) for p in (*parent,*trial,recipe,tokenizer,head,copy,role,full)}
    replay=build_routes(out,True,training_fast=True,early_cache=True,independent_roles=True,early_role_proof=True)
    env={'C3_A910_ROLE_PLAN':str(role)}
    def key(plans):return scope_key(replay,plans,recipe,tokenizer,head,copy,role,prefixes)
    k=key(parent)
    assert key(trial)==k
    timings={}
    def scores(runtime,label):
        t=time.perf_counter()
        rows=extract(runtime,label,prefixes,tokenizer,recipe,head,'context_scores',copy)
        timings[label]=time.perf_counter()-t
        return rows
    with TemporaryDirectory(prefix='a112_cache_',dir=out) as td:
        p=Path(td)/'early.bin'
        base=scores(TextRuntime(full,parent,out,env),'a112_parent_full')
        captured=scores(TextRuntime(replay,parent,out,{**env,'C3_EARLY_WRITE':str(p)}),'a112_capture')
        capture_parity=compare(base,captured)
        assert capture_parity['bitwise_equal'],capture_parity
        del captured
        meta=seal(p,k,prefixes)
        assert verify(p,key(parent),prefixes)
        replayed=scores(ReplayRuntime(replay,parent,out,{**env,'C3_EARLY_READ':str(p)}),'a112_parent_replay')
        base_parity=compare(base,replayed)
        assert base_parity['bitwise_equal'],base_parity
        del base,replayed
        assert verify(p,key(trial),prefixes)
        expected=scores(TextRuntime(full,trial,out,env),'a112_trial_full')
        actual=scores(ReplayRuntime(replay,trial,out,{**env,'C3_EARLY_READ':str(p)}),'a112_trial_replay')
        trial_parity=compare(expected,actual)
        assert trial_parity['bitwise_equal'],trial_parity
        assert verify(p,key(trial),prefixes)
        del expected,actual
    assert all(sha(p)==s for p,s in frozen.items())
    result=dict(stage='A10.12',prefixes=len(prefixes),parent_bank_sha=sha(parent[0]),
        trial_bank_sha=sha(trial[0]),role_sha=sha(role),capture_parity=capture_parity,
        parent_parity=base_parity,trial_parity=trial_parity,scope_verified=True,
        cache=meta,seconds=timings,speedup=timings['a112_trial_full']/timings['a112_trial_replay'],
        immutable=True,training_performed=False,candidate_accepted=False,
        limitations='One ordered TRAIN prefix set, two physical banks, proof only; no runtime RAM or generation speed claim.')
    raw=json.dumps(result,allow_nan=False)
    (out/'A112_REPORT.json').write_text(raw+'\n')
    print('A112_REPORT',raw,flush=True)
    return result
