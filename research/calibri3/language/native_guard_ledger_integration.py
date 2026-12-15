"""Integration helper for subsequent native learning, not a new experiment.
Always measure the current parent freshly; preserve all historically measured
positive positions and reserves. Persist the new candidate arrays losslessly.
"""
import json,time
from pathlib import Path
import numpy as np
from .native_frozen_guard_history import FrozenHistory,STAGES
from .native_guard_cache import cumulative_reserve,cached_metrics,digest,hash_json

def prepare_guards(*,history_root,history_plans,parent_rt,prefixes,legacy,school,tok,recipe,head,copy,role,out):
    start=time.perf_counter()
    ledger=FrozenHistory(history_root)
    assert set(history_plans)==set(STAGES)
    result={};root=Path(out)/'guard_metrics'
    for label,ps,ss in [('legacy',prefixes[:846],legacy),('school',prefixes[846:],[(i-846,k,y,w) for i,k,y,w in school])]:
        archived=[ledger.observations(stage,label,history_plans[stage],ps,ss,tok,recipe,head,copy,role) for stage in STAGES]
        c,m=cached_metrics(parent_rt,'current_parent_'+label,ps,ss,tok,recipe,head,copy,write_root=root,fresh=True)
        historical=[ma for _,ma in archived]
        reserve=cumulative_reserve([*historical,m])
        protected=np.logical_or.reduce([ma>0 for ma in [*historical,m]])
        assert np.all(m[protected]>0) and np.all(m[protected]>=reserve[protected]),(label,'parent violates historical reserve')
        w=np.asarray([s[3] for s in ss],dtype=np.float64)
        result[label]=dict(ce=c,margin=m,reserve=reserve,protected=protected,weight=w,prefixes=ps,targets=ss,archived=archived)
    print('GUARD_LEDGER_PREPARED',json.dumps({'historical_sets':12,'fresh_parent_sets':2,'seconds':time.perf_counter()-start,'protected':{k:int(v['protected'].sum()) for k,v in result.items()}}),flush=True)
    return result

def evaluate_candidate(*,runtime,label,groups,tok,recipe,head,copy,out):
    result={};root=Path(out)/'guard_metrics'
    for name in ('legacy','school'):
        g=groups[name]
        ce,m=cached_metrics(runtime,label+'_'+name,g['prefixes'],g['targets'],tok,recipe,head,copy,write_root=root,fresh=True)
        p=g['protected'];r=g['reserve'];w=g['weight'];old=g['margin']
        result[name]=dict(correct=int((m>0).sum()),gained_indices=np.flatnonzero((old<=0)&(m>0)).tolist(),
            lost_indices=np.flatnonzero(p&(m<=0)).tolist(),reserve_fail_indices=np.flatnonzero(p&(m<r)).tolist(),
            ce=float(np.average(ce,weights=w)),parent_ce=float(np.average(g['ce'],weights=w)),
            ce_gain=float(np.average(g['ce']-ce,weights=w)))
        result[name]['pass_guard']=not result[name]['lost_indices'] and not result[name]['reserve_fail_indices']
    result['dual_protection']=all(result[x]['pass_guard'] for x in ('legacy','school'))
    result['candidate_accepted']=False
    print('GUARD_FRESH_CANDIDATE',json.dumps(result),flush=True)
    return result
