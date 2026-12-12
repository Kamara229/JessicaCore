"""A10.7: exact native 2^3 intervention on the rejected A10.5 update.
The frozen A7.3/A9.13 control is never changed. No gradient or promotion.
Results characterize these particular deltas, not entire architectures.
"""
import json
import numpy as np
from .native_route_learning import sha,train_values
from .native_text_bridge import TextRuntime
from .native_a64_relation_plan import pair_rank

BLOCKS=((0,'core','BANK.c3pk'),(2,'gt','GT.bin'),(5,'nra','NRA_GRAPH.bin'))

def effects(values):
    assert set(values)==set(range(8))
    # Mobius coefficients: main effects and interactions at the frozen control.
    result={}
    for mask in range(1,8):
        result[mask]=float(values[mask]-values[0]-sum(v for k,v in result.items() if k&mask==k))
    assert np.isclose(sum(result.values()),values[7]-values[0],rtol=0,atol=1e-9)
    return {label(k):v for k,v in result.items()}

def label(mask):
    return '+'.join(name for bit,(_,name,_) in enumerate(BLOCKS) if mask&(1<<bit)) or 'control'

def self_test():
    values={m:3.+2.*bool(m&1)-bool(m&2)+.5*bool(m&4)+4.*(m&3==3) for m in range(8)}
    assert effects(values)=={'core':2.,'gt':-1.,'core+gt':4.,'nra':.5,'core+nra':0.,'gt+nra':0.,'core+gt+nra':0.}

def diagnose(plans,recipe,tokenizer,head,copy,prefixes,samples,pairs,normal,role,out,c,v,reserve,immutable):
    self_test()
    inputs=out.parent.parent/'inputs'
    source=inputs/'a105'
    prior=json.loads((source/'A105_REPORT.json').read_text())
    failed=json.loads((inputs/'a106'/'A106_REPORT.json').read_text())
    original=[sha(p) for p in plans]
    weights=np.asarray([s[3] for s in samples])
    before=pair_rank(c,v,pairs,weights)
    for r,stage in ((prior,'A10.5'),(failed,'A10.6')):
        assert r['stage']==stage and r['gates']['immutable'] and not r['candidate_accepted']
        assert r['parent_run']==46509263403 and r['role_run']==46547581249
        assert r['role_sha']==sha(role) and r['head_sha']==sha(head)
        assert r['parent_plan_shas']==original and r['paired_train']['before']==before
        assert r['fit']['target_pair']==[1200,1204]
    assert prior['fit']['selected']=='comp_7_16' and not prior['gates']['global_ce']
    assert failed['fit']['selected'] is None and failed['plan_shas']==original
    assert prior['gates']['token_retention'] and prior['gates']['staged_margin_progress']
    changes={}
    for i,name,suffix in BLOCKS:
        path=source/('A105_'+suffix)
        assert sha(path)==prior['plan_shas'][i]!=original[i]
        assert path.stat().st_size==plans[i].stat().st_size
        changes[i]=path
    assert [i for i in range(len(plans)) if prior['plan_shas'][i]!=original[i]]==[0,2,5]
    frozen={**immutable,**{path:sha(path) for path in changes.values()}}
    for p in (source/'A105_REPORT.json',inputs/'a106'/'A106_REPORT.json'):
        frozen[p]=sha(p)
    anchor=v>0
    target=np.asarray([1200,1204]);assert any(np.array_equal(target,p) for p in pairs)
    focus=np.zeros(len(samples),dtype=bool);focus[pairs.ravel()]=True
    groups={'target':np.isin(np.arange(len(samples)),target),'pair_tokens':focus,'other_tokens':~focus,'protected':anchor}
    rows=[];ce_values={};margin_values={}
    for mask in range(8):
        name=label(mask)
        trial=list(plans)
        for bit,(i,_,_) in enumerate(BLOCKS):
            if mask&(1<<bit):trial[i]=changes[i]
        if mask:
            nc,nm=train_values(TextRuntime(normal,trial,out,{'C3_A910_ROLE_PLAN':str(role)}),
                'a107_mask_'+str(mask),prefixes,samples,tokenizer,recipe,head,copy)
        else:nc,nm=c,v
        assert np.isfinite(nc).all() and np.isfinite(nm).all()
        q=pair_rank(nc,nm,pairs,weights)
        lost=np.where(anchor&(nm<=0))[0].tolist()
        fail=np.where(anchor&(nm<reserve))[0].tolist()
        if mask==7:
            assert [sha(p) for p in trial]==prior['plan_shas']
            assert q==prior['paired_train']['after']
            assert nm[target].tolist()==prior['progress_gate']['target_after']
            assert int((nm>0).sum())==prior['native_train']['correct_after']
            assert len(lost)==prior['native_train']['lost'] and len(fail)==prior['native_train']['reserve_fail']
        row=dict(mask=mask,blocks=name,metrics=q,correct=int((nm>0).sum()),
            target_margins=nm[target].tolist(),lost_indices=lost,reserve_fail_indices=fail,
            weighted_ce_delta={k:float(np.average((nc-c)[g],weights=weights[g])) for k,g in groups.items() if g.any()},
            global_ce_delta=float(q['global_ce']-before['global_ce']))
        rows.append(row)
        ce_values[mask]=q['global_ce'];margin_values[mask]=float(nm[target[1]])
        print('A107_INTERVENTION',json.dumps(row,allow_nan=False),flush=True)
    assert all(sha(p)==digest for p,digest in frozen.items())
    result=dict(stage='A10.7',source_run=46757944997,failed_run=46762200121,parent_run=46509263403,
        role_run=46547581249,role_sha=sha(role),parent_plan_shas=original,
        source_plan_shas=prior['plan_shas'],target=target.tolist(),rows=rows,
        factorial_ce=effects(ce_values),factorial_wrong_margin=effects(margin_values),
        immutable=True,candidate_accepted=False,research_promotion_eligible=False,
        limitations='Fixed A10.5 deltas only; TRAIN exact native teacher-forced intervention; no retraining, holdout or generation claim.')
    raw=json.dumps(result,allow_nan=False)
    (out/'A107_REPORT.json').write_text(raw+'\n')
    print('A107_REPORT',raw,flush=True)

if __name__=='__main__':
    self_test()
