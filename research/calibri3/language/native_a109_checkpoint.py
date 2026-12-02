"""A10.9: verify the approved A10.8 research checkpoint, not a promotion."""
import json
import numpy as np
from .native_route_learning import sha,train_values
from .native_text_bridge import TextRuntime
from .native_a64_relation_plan import pair_rank
from .native_a105_progress_gate import progress_gate
from .native_language_pilot import totals

def extend_reserve(origin,current,reserve):
    origin,current,reserve=map(np.asarray,(origin,current,reserve))
    assert origin.shape==current.shape==reserve.shape
    assert np.all(current[origin>0]>0) and np.all(current[origin>0]>=reserve[origin>0])
    result=np.maximum(reserve,np.where(current>0,np.minimum(current*.5,.02),0.))
    assert np.all(result>=reserve) and np.all(current[current>0]>=result[current>0])
    return result

def load_checkpoint(plans,recipe,tokenizer,head,copy,prefixes,samples,pairs,normal,role,out,c,v,reserve,focus_pair,immutable):
    directory=out.parent.parent/'inputs'/'a108'
    path=directory/'A108_REPORT.json'
    bank=directory/'A108_BANK.c3pk'
    proof=json.loads(path.read_text())
    root=(list(plans),c.copy(),v.copy())
    assert proof['stage']=='A10.8' and proof['parent_run']==46509263403 and proof['role_run']==46547581249
    assert proof['role_sha']==sha(role) and proof['head_sha']==sha(head)
    assert proof['parent_plan_shas']==[sha(p) for p in plans]
    assert proof['fit']['selected']=='core_4_8' and proof['fit']['target_pair']==list(focus_pair)
    assert proof['staged_research_only'] and not proof['candidate_accepted'] and not proof['research_promotion_eligible']
    assert {k for k,x in proof['gates'].items() if not x}=={'pair_accuracy_gain','focused_pair_crossing'}
    assert proof['bpp']<=.7 and proof['fit']['full_samples']==len(samples)==1232
    assert bank.stat().st_size==plans[0].stat().st_size
    current=[bank,*plans[1:]]
    assert [sha(p) for p in current]==proof['plan_shas']
    assert sha(bank)!=sha(plans[0])
    weights=np.asarray([s[3] for s in samples])
    nc,nm=train_values(TextRuntime(normal,current,out,{'C3_A910_ROLE_PLAN':str(role)}),
        'a109_checkpoint',prefixes,samples,tokenizer,recipe,head,copy)
    assert pair_rank(c,v,pairs,weights)==proof['paired_train']['before']
    assert pair_rank(nc,nm,pairs,weights)==proof['paired_train']['after']
    assert progress_gate(v,v,nm,pairs,reserve,focus_pair)==proof['progress_gate']
    assert proof['progress_gate']['research_step_eligible'] and not proof['progress_gate']['target_complete']
    assert int((nm>0).sum())==proof['native_train']['correct_after']
    assert not proof['native_train']['lost'] and not proof['native_train']['reserve_fail']
    assert proof['paired_train']['after']['global_ce']<proof['paired_train']['before']['global_ce']
    for mode in ('sequential','parallel'):
        p=directory/(mode+'_candidate.json')
        assert totals(json.loads(p.read_text()))==proof['after'][mode]
        immutable[p]=sha(p)
    immutable[path]=sha(path);immutable[bank]=sha(bank)
    print('A109_CHECKPOINT_VERIFIED',proof['paired_train']['after'],flush=True)
    return current,nc,nm,extend_reserve(v,nm,reserve),root,proof,directory

def self_test():
    a=np.array([.1,-.2,.03])
    b=np.array([.09,.1,.02])
    r=np.array([.02,0,.015])
    assert np.allclose(extend_reserve(a,b,r),[.02,.02,.015])
    try:extend_reserve(a,np.array([-.1,.1,.02]),r)
    except AssertionError:pass
    else:raise AssertionError('original token loss allowed')
    print('A109_CHECKPOINT_SELF_TEST_OK',flush=True)

if __name__=='__main__':
    self_test()
