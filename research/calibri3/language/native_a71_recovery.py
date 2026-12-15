"""Revalidate the surviving A7.1 candidate from run 46498056381.
No new training: original training and generation completed, JSON encoding
alone failed. Bind the exact artifacts and independently score them again."""
import json,shutil,time
import numpy as np
from .native_route_learning import sha,train_values
from .native_text_bridge import TextRuntime
from .native_a64_relation_plan import pair_rank,layout
from .native_late_weights import records

EXPECTED={0:('A71_BANK.c3pk','e63e153e60c8e9a5b89135f076d3b01233ca2ade10a2c0b2f6846616cec04ed7','ACCEPTED_A63_BANK.c3pk'),
          2:('A71_GT.bin','2d183aedd3898d97700dd1cd6ca19fd01f8f57e47142e2969c2d7613f31dec45','ACCEPTED_GT.bin'),
          5:('A71_NRA_GRAPH.bin','c520504f860be04c609852f24d313b77d156b6a3935d1a293c76daae08dae111','ACCEPTED_NRA.bin')}

def recover(plans,recipe,tokenizer,head,copy,prefixes,samples,pairs,fast,out,workers,base_ce,base_m,reserve,*,source):
    start=time.perf_counter();candidate=list(plans)
    assert sha(source/'ACCEPTED_HEAD.bin')==sha(head)
    for i,(name,digest,parent) in EXPECTED.items():
        assert sha(source/parent)==sha(plans[i])
        assert sha(source/name)==digest
        dest=out/name;shutil.copyfile(source/name,dest)
        assert sha(dest)==digest and dest.stat().st_size==plans[i].stat().st_size
        candidate[i]=dest
    a,b=plans[0].read_bytes(),candidate[0].read_bytes()
    diff=[i for i,(x,y) in enumerate(zip(a,b)) if x!=y]
    assert len(diff)==1
    rec=records(a)
    matrix=next(i for i,row in enumerate(rec) if row[3]<=diff[0]<row[4])
    assert matrix in (393,396,399,402,405,408)
    x,y=plans[2].read_bytes(),candidate[2].read_bytes()
    assert x[82016:]==y[82016:]
    gt_indices=np.flatnonzero(np.frombuffer(x[:82016],dtype='<f4')!=np.frombuffer(y[:82016],dtype='<f4')).tolist()
    assert gt_indices==list(range(20486,20491))+list(range(20498,20503))
    x,y=plans[5].read_bytes(),candidate[5].read_bytes()
    size,offsets=layout(out);assert len(x)==len(y)==size
    changed=np.frombuffer(x,dtype='<u4')!=np.frombuffer(y,dtype='<u4')
    allowed=np.zeros(len(changed),dtype=bool)
    for pos,n in offsets.values():allowed[pos//4:(pos+n)//4]=True
    assert not (changed&~allowed).any() and int(changed.sum())==10320
    assert np.isfinite(np.frombuffer(y,dtype='<f4')).all()
    ce,m=train_values(TextRuntime(fast,candidate,out),'a71_recovered_full',prefixes,samples,tokenizer,recipe,head,copy)
    weights=np.asarray([s[3] for s in samples])
    # Original log proves joint gradients; this run revalidates the
    # serialized physical candidate rather than computing gradients again.
    fit={'recovered_from_run':46498056381,'recovered_artifact_id':15418371229,
         'selected':'recovered_selected_candidate','gradient':{'joint_loss':True,'source':'original A71_GRADIENT log','native_max_abs':0.0001678466796875,'native_top1_equal':True,'margin_sign_equal':True,'seconds':33.68744070799994},
         'before':pair_rank(base_ce,base_m,pairs,weights),'after':pair_rank(ce,m,pairs,weights),
         'physical_update':{'matrix':matrix,'packed_bytes_changed':len(diff),'gt_indices':gt_indices,'nra_changed':int(changed.sum())},
         'fit_seconds':time.perf_counter()-start,'training_repeated':False}
    print('A71_RECOVERY',json.dumps(fit,allow_nan=False),flush=True)
    return candidate,fit,ce,m
