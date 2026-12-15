"""A10.2: compensating packed-code search with a semantic-margin objective.

Allow protective moves with positive objective cost when the complete
transaction improves the objective. Native validation remains mandatory.
No dense master weights or change to the serialized format.
"""
import numpy as np


def compensated_sets(moves, slack, budgets=(4, 8, 16, 32), width=16):
    assert width >= 2 and budgets and min(budgets)>0
    slack=np.maximum(np.asarray(slack,dtype=np.float64),0.)
    assert slack.ndim==1 and len(slack)>0 and np.isfinite(slack).all()
    if not moves:return {}
    keys=[(m['matrix'],m['group']) for m in moves]
    loss=np.asarray([m['predicted'] for m in moves],dtype=np.float64)
    cost=np.asarray([m['guard_cost'] for m in moves],dtype=np.float64)
    dm=np.asarray([m['individual_margin_delta'] for m in moves],dtype=np.float64)
    assert dm.shape==(len(moves),len(slack))
    assert all(np.isfinite(v).all() for v in (loss,cost,dm))
    def rank(row,mode):
        ids,_,l,c,d=row
        risk=np.maximum(-d-.25*slack,0.)/(slack+.001)
        objective=l+2.*max(c,0.)
        if mode==0:return (objective+.001*float(risk.sum()),ids)
        if mode==1:return (int((risk>0).sum()),float(risk.max()),float(risk.sum()),objective,ids)
        return (max(c,0.),float(risk.sum()),objective,ids)
    beam=[((),frozenset(),0.,0.,np.zeros_like(slack))]
    result={}
    for count in range(1,min(max(budgets),len(set(keys)))+1):
        pool={}
        for ids,used,_,_,_ in beam:
            for j,key in enumerate(keys):
                if key in used:continue
                ix=tuple(sorted((*ids,j)))
                if ix in pool:continue
                pos=list(ix)
                pool[ix]=(ix,used|{key},float(loss[pos].sum()),
                          float(cost[pos].sum()),dm[pos].sum(axis=0))
        if not pool:break
        fronts=[sorted(pool.values(),key=lambda row:rank(row,mode))[:width] for mode in range(3)]
        beam=list({row[0]:row for front in fronts for row in front}.values())
        if count in budgets:
            # Keep feasible candidates separately; approximate infeasible
            # descent is useful only as a control for exact native screens.
            feasible=[r for r in beam if r[2]<0 and r[3]<=0 and
                      np.all(r[4]>=-.25*slack)]
            winners=[]
            if feasible:winners.append(min(feasible,key=lambda r:rank(r,0)))
            for front in fronts[:2]:
                eligible=[r for r in front if r[2]<0]
                if eligible:winners.append(eligible[0])
            result[count]=[[moves[i] for i in r[0]]
                           for r in {r[0]:r for r in winners}.values()]
    return result


def self_test():
    def move(group,loss,margin,cost):
        return dict(matrix=1,group=group,new_code=1,predicted=loss,
                    guard_cost=cost,individual_margin_delta=margin)
    moves=[move(0,-2.,[-1.,0.],.2),
           move(1,.2,[1.,0.],-.3),
           move(2,-.01,[0.,0.],0.),
           move(3,-.02,[0.,0.],0.)]
    result=compensated_sets(moves,[.01,.01],budgets=(2,))
    assert result==compensated_sets(moves,[.01,.01],budgets=(2,))
    best=result[2][0]
    assert [r['group'] for r in best]==[0,1]
    assert sum(r['predicted'] for r in best)<0
    assert sum(r['guard_cost'] for r in best)<0
    for rows in result[2]:
        assert len({(r['matrix'],r['group']) for r in rows})==2
    print('A102_COMPENSATION_SELF_TEST_OK')


if __name__=='__main__':
    self_test()
