"""A10.15: transaction-scoped, read-only early cache for packed core trials.

The cache is training scratch only. Its dependency scope is A10.12; its
concurrent evaluation layout is A10.13. Normal native final gates remain
independent. No role, GT, NRA, tokenizer or early-layer edits are permitted.
"""
import json,struct,time
from pathlib import Path
import numpy as np
from .native_a112_cache_scope import scope_key,verify_pair
from .native_a112_cache_proof import ReplayRuntime
from .native_early_cache_key import seal,verify
from .native_route_audit import build_routes,compare
from .native_c3p4_audit import extract
from .native_a114_candidate_eval import layout
from .native_experiment_parallel import ordered
from .native_text_bridge import TextRuntime
from .native_route_learning import train_values,sha

class CacheSession:
    def __init__(self,plans,recipe,tokenizer,head,copy,role,prefixes,samples,full,out):
        self.out=Path(out).resolve()
        self.recipe,self.tokenizer,self.head,self.copy,self.role=recipe,tokenizer,head,copy,role
        self.prefixes,self.samples=prefixes,samples
        assert len(prefixes)==846 and len(samples)==1232
        proof_path=self.out.parent.parent/'inputs'/'a112'/'A112_REPORT.json'
        proof=json.loads(proof_path.read_text())
        assert proof['stage']=='A10.12' and proof['prefixes']==846
        assert proof['immutable'] and not proof['training_performed'] and not proof['candidate_accepted']
        assert proof['scope_verified'] and proof['role_sha']==sha(role)
        assert all(proof[k]['bitwise_equal'] for k in ('capture_parity','parent_parity','trial_parity'))
        assert proof['parent_bank_sha']=='001587374d42d979ada9cbb41f6be700f1335a7ab928449b5148f6262d3b7343'
        assert proof['trial_bank_sha']=='753ceb6007bd4c5cc52193943e6c514f8b7c120aa7653bbd4e8edeb3b75b53a8'
        assert proof['speedup']>1
        self.exe=build_routes(self.out,True,training_fast=True,early_cache=True,independent_roles=True,early_role_proof=True)
        self.bank=tuple(plans)
        self.path=self.out/'a115_early.bin'
        assert not self.path.exists()
        self.frozen={p:sha(p) for p in (proof_path,*plans,recipe,tokenizer,head,copy,role,full,self.exe)}
        self.key=self.scope(plans)
        self.meta=None
        self.full=full
        self.proof_speedup=proof['speedup']
    def scope(self,plans):
        return scope_key(self.exe,plans,self.recipe,self.tokenizer,self.head,self.copy,self.role,self.prefixes)
    def check(self,plans):
        assert self.scope(plans)==self.key
        assert verify_pair(self.bank[0],plans[0],plans[1])
        assert all(sha(p)==s for p,s in self.frozen.items())
        if self.meta is not None:
            assert verify(self.path,self.key,self.prefixes)
    def env(self,threads=2):
        return {'C3_A910_ROLE_PLAN':str(self.role),'OMP_NUM_THREADS':str(threads),'OMP_DYNAMIC':'FALSE'}
    def read_boundary(self):
        result=[]
        with self.path.open('rb') as f:
            assert struct.unpack('<5I',f.read(20))==(0x31434543,6,320,32,len(self.prefixes))
            for ids in self.prefixes:
                t,=struct.unpack('<I',f.read(4));assert t==len(ids)
                assert struct.unpack('<'+'I'*t,f.read(4*t))==tuple(ids)
                h=np.frombuffer(f.read(4*t*6*320),dtype='<f4').copy().reshape(6,t,320)
                carry=np.frombuffer(f.read(4*t*32),dtype='<f4').copy().reshape(t,32)
                assert np.isfinite(h).all() and np.isfinite(carry).all()
                result.append((h,carry))
            assert not f.read(1)
        return result
    def reference(self,plans,tag,baseline_boundary=None):
        self.check(plans)
        start=time.perf_counter()
        args=(self.prefixes,self.tokenizer,self.recipe,self.head,'context_scores',self.copy)
        if self.meta is None:
            assert baseline_boundary is not None
            expected=extract(TextRuntime(self.full,plans,self.out,self.env()),tag+'_full',*args)
            native=extract(TextRuntime(self.exe,plans,self.out,{**self.env(),'C3_EARLY_WRITE':str(self.path)}),tag+'_capture',*args)
            assert compare(expected,native)['bitwise_equal']
            del expected
            self.meta=seal(self.path,self.key,self.prefixes)
            boundary=self.read_boundary()
            assert len(boundary)==len(baseline_boundary)
            assert all(np.array_equal(a,b) for row,ref in zip(boundary,baseline_boundary) for a,b in zip(row,ref))
            self.path.chmod(0o444)
            captured=True
        else:
            assert baseline_boundary is None
            native=extract(ReplayRuntime(self.exe,plans,self.out,{**self.env(),'C3_EARLY_READ':str(self.path)}),tag+'_replay',*args)
            boundary=self.read_boundary()
            captured=False
        self.check(plans)
        return boundary,native,dict(**self.meta,captured=captured,seconds=time.perf_counter()-start,scope_verified=True)
    def evaluate(self,trials,tag):
        assert self.meta is not None
        proof_path=self.out.parent.parent/'inputs'/'a113'/'A113_REPORT.json'
        chosen=layout(json.loads(proof_path.read_text()))
        frozen={proof_path:sha(proof_path)}
        for trial in trials:
            self.check(trial)
            frozen.update({p:sha(p) for p in trial})
        assert len({p[0] for p in trials})==len(trials)
        def call(i):
            rt=ReplayRuntime(self.exe,trials[i],self.out,{**self.env(chosen['threads']),'C3_EARLY_READ':str(self.path)})
            return train_values(rt,tag+'_cached_eval_'+str(i),self.prefixes,self.samples,self.tokenizer,self.recipe,self.head,self.copy)
        values=ordered(call,range(len(trials)),chosen['workers'])
        assert all(sha(p)==s for p,s in frozen.items())
        self.check(self.bank)
        return values,dict(**chosen,early_cache=True,cache_sha=self.meta['sha256'],cache_proof_speedup=self.proof_speedup)
    def close(self):
        self.check(self.bank)
        self.path.unlink()
        self.path.with_suffix('.json').unlink()
