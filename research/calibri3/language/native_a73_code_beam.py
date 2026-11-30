"""A7.3: deterministic multi-code beam with cumulative protected-margin risk.
Only TRAIN gradients enter ranking; actual native guards remain authoritative.
A candidate may contain one move per physical matrix, not duplicate edits."""
import numpy as np

def beam_moves(moves,slack,budgets=(1,2,4,8,16),width=24):
    if not moves:return {}
    slack=np.maximum(np.asarray(slack,dtype='f8'),0.)
    assert all(len(m['individual_margin_delta'])==len(slack) for m in moves)
    delta=np.asarray([m['individual_margin_delta'] for m in moves],dtype='f8')
    loss=np.asarray([m['predicted'] for m in moves],dtype='f8')
    cost=np.asarray([m['guard_cost'] for m in moves],dtype='f8')
    mats=[m['matrix'] for m in moves];layers=[m['layer'] for m in moves]
    assert np.isfinite(delta).all() and np.isfinite(loss).all() and np.isfinite(cost).all()
    # Joint slack matters: individually weak proposals can compensate one
    # another. Score the actual sum rather than adding individual risks.
    def safety(d):
        deficit=np.maximum(-d-.25*slack,0.)/(slack+.001)
        return int((deficit>0).sum()),float(deficit.sum())
    def score(l,c,d,ls):
        risk=float((np.maximum(-d-.25*slack,0.)/(slack+.001)).sum())
        return float(l+2*max(c,0.)+.001*risk),-len(ls)
    beam=[((),frozenset(),frozenset(),0.,0.,np.zeros_like(slack))]
    result={}
    for count in range(1,min(max(budgets),len(set(mats)))+1):
        next_rows={}
        for ix,used,ls,l,c,d in beam:
            for j in range(len(moves)):
                if mats[j] in used:continue
                key=tuple(sorted((*ix,j)))
                if key in next_rows:continue
                row=(key,used|{mats[j]},ls|{layers[j]},l+loss[j],c+cost[j],d+delta[j])
                next_rows[key]=row
        if not next_rows:break
        rows=list(next_rows.values())
        objective=sorted(rows,key=lambda row:(*score(*row[3:],row[2]),row[0]))[:width//2]
        safe=sorted(rows,key=lambda row:(*safety(row[5]),*score(*row[3:],row[2]),row[0]))[:width//2]
        beam=list({row[0]:row for row in objective+safe}.values())
        if count in budgets:
            # Compare best predicted move set with a layer-diverse variant.
            diverse=min(beam,key=lambda row:(-len(row[2]),*score(*row[3:],row[2]),row[0]))
            result[count]=([moves[i] for i in beam[0][0]],[moves[i] for i in diverse[0]],[moves[i] for i in safe[0][0]])
    return result

def self_test():
    def m(mat,l,loss,d):
        return dict(matrix=mat,layer=l,predicted=loss,guard_cost=0.,individual_margin_delta=[d])
    moves=[m(1,7,-.02,-.1),m(2,8,-.01,.1),m(3,9,-.009,0.),m(1,7,-.001,0.)]
    res=beam_moves(moves,[.01],budgets=(1,2,3))
    assert set(res)=={1,2,3}
    assert [v['matrix'] for v in res[2][0]]==[1,2]
    for k,pair in res.items():
        for rows in pair:
            assert len({v['matrix'] for v in rows})==len(rows)==k
    assert res==beam_moves(moves,[.01],budgets=(1,2,3))
    print('A73_BEAM_SELF_TEST_OK')

if __name__=='__main__':self_test()
