"""A6.2b: individual margin constraints for physical code proposals.
Aggregate protected CE may improve while an individual correct token flips.
Intersect feasible code changes with each vulnerable token's local margin
constraint before ranking. Native exact screens remain authoritative."""
import torch

def delta(m,g):
    centers=m.centers.detach().half().float()
    v=(g.reshape(*m.codes.shape,8)*m.actual_scales().detach()[:,None,None])@centers.T
    return v-v.gather(-1,m.codes[...,None])

@torch.no_grad()
def feasible_moves(m,loss_grad,guard_grad,margin_constraints,j,matrix_id,limit=3):
    score=delta(m,loss_grad);cost=delta(m,guard_grad)
    ok=(score<0)&(cost<=0)
    # Reserve 75% of each currently available margin slack for nonlinear error.
    # This is a conservative TRAIN filter, not an exact guarantee.
    for slack,gradient in margin_constraints:
        change=delta(m,gradient)
        ok &= change>=-0.25*slack
    score=score.masked_fill(~ok,float('inf'))
    rows=[]
    for _ in range(limit):
        v,idx=score.flatten().min(0)
        if not torch.isfinite(v):break
        group,code=divmod(int(idx),score.shape[-1]);row=group//m.codes.shape[1]
        rows.append({'matrix_index':j,'matrix':matrix_id,'group':group,'new_code':code,
                     'predicted':float(v),'guard_cost':float(cost.reshape(-1,cost.shape[-1])[group,code])})
        # Distinct output rows rather than repeated versions of one brittle move.
        score[row].fill_(float('inf'))
    return rows

def select_sets(moves):
    # At most 16 single candidates plus four joint candidates.
    # Diversify by output row across matrices, then fill by predicted loss.
    def diverse(g,n):
        out=[];seen=set()
        for x in sorted(g,key=lambda x:(x['predicted'],x['matrix'],x['group'],x['new_code'])):
            row=x['group']//192
            if row in seen:continue
            seen.add(row);out.append(x)
            if len(out)==n:break
        return out
    a,b=[diverse(g,8) for g in moves]
    sets=[]
    for i in range(min(4,len(a),len(b))):sets.append((f'joint{i+1}',[a[i],b[i]]))
    for l,g in enumerate((a,b)):
        sets.extend((f'layer{l+11}_{i+1}',[x]) for i,x in enumerate(g))
    return sets
