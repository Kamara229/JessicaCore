"""A10.2: bounded physical move pool with explicit protective alternatives."""
import torch
from .native_a71_joint_gradient import FIELDS,split_guard
from .native_margin_feasible_moves import delta
from .native_a102_compensating_search import compensated_sets

@torch.no_grad()
def propose_sets(dg,gg,guards,state):
    n=len(FIELDS)+1
    mats,ids,layers=state['matrices'],state['ids'],state['layer_ids']
    assert len(mats)==len(ids)==len(layers)==len(dg)-n
    split=[(max(0.,s),split_guard(v,dg)) for s,v in guards]
    assert split
    buckets={}
    for j,(m,k,layer) in enumerate(zip(mats,ids,layers)):
        z=n+j
        score=delta(m,dg[z]);cost=delta(m,gg[z])
        margins=[delta(m,v[z]) for _,v in split]
        assert torch.isfinite(score).all() and torch.isfinite(cost).all()
        valid=torch.ones_like(score,dtype=torch.bool)
        valid.scatter_(-1,m.codes.long()[...,None],False)
        risk=torch.zeros_like(score)
        safe=valid&(score<0)
        for (slack,_),change in zip(split,margins):
            assert torch.isfinite(change).all()
            risk+=torch.relu(-change-.25*slack)/(slack+.001)
            safe &= change>=-.25*slack
        ranks=[('descent',(score+2.*torch.relu(cost)+.001*risk).masked_fill(~(valid&(score<0)),torch.inf),3),
               ('safe',(score+2.*torch.relu(cost)).masked_fill(~safe,torch.inf),3),
               ('guard',(cost+.1*torch.relu(score)).masked_fill(~(valid&(cost<0)),torch.inf),2)]
        for i,change in enumerate(margins):
            # Unlike the old all-negative pool, protective moves can have
            # positive language-loss cost; the beam evaluates the joint sum.
            ranks.append((f'margin_{i}',(-change+.1*torch.relu(score)+.1*torch.relu(cost)).masked_fill(~(valid&(change>0)),torch.inf),1))
        for kind,rank,limit in ranks:
            for _ in range(limit):
                value,idx=rank.flatten().min(0)
                if not torch.isfinite(value):break
                group,code=divmod(int(idx),score.shape[-1])
                rank[group//m.codes.shape[1]].fill_(torch.inf)
                row=dict(matrix_index=j,matrix=k,group=group,new_code=code,layer=layer,
                    predicted=float(score.flatten()[idx]),guard_cost=float(cost.flatten()[idx]),
                    individual_margin_delta=[float(v.flatten()[idx]) for v in margins])
                buckets.setdefault((layer,kind),[]).append((float(value),row))
    # Preserve different protection directions while bounding beam size.
    # Descent/safe: 8 per layer; guard/margin: 2 per layer per category.
    selected={}
    for (layer,kind),rows in sorted(buckets.items()):
        limit=8 if kind in ('descent','safe') else 2
        for _,r in sorted(rows,key=lambda x:(x[0],x[1]['matrix'],x[1]['group'],x[1]['new_code']))[:limit]:
            selected[(r['matrix'],r['group'],r['new_code'])]=r
    pool=list(selected.values())
    result=compensated_sets(pool,[s for s,_ in split],budgets=(4,8,16,32),width=12)
    print('A102_MOVE_POOL',{'unique_moves':len(pool),'protective_positive_loss':sum(r['predicted']>0 for r in pool),
        'candidates':{k:len(v) for k,v in result.items()}},flush=True)
    return result
