"""A6.3 research preparation: 24 physical FFN-down matrices, L9 through L12.
The native tail7 boundary preserves all early routed GT and NRA states.
L7/L8 are frozen; gradients through L9-L12 target the first semantic token
while the individual vulnerable-token constraints are unchanged."""
from .native_a62_two_layer_grad import propose

def select_four(moves):
    assert len(moves)==4
    def diverse(group,n=3):
        seen=set();out=[]
        for x in sorted(group,key=lambda v:(v['predicted'],v['matrix'],v['group'],v['new_code'])):
            row=x['group']//192
            if row in seen:continue
            seen.add(row);out.append(x)
            if len(out)==n:break
        return out
    a,b,c,d=[diverse(x) for x in moves]
    groups=(a,b,c,d);sets=[]
    for i in range(min(2,*map(len,groups))):
        sets.append((f'joint4_{i+1}',[g[i] for g in groups]))
    # Include independently adaptable upper and lower pairs.
    for name,p,q in (('lower',a,b),('upper',c,d),('cross',a,d)):
        for i in range(min(2,len(p),len(q))):
            sets.append((f'joint_{name}_{i+1}',[p[i],q[i]]))
    for l,g in enumerate(groups,9):
        for i,x in enumerate(g[:2]):sets.append((f'layer{l}_{i+1}',[x]))
    assert len(sets)<=16
    assert len({name for name,_ in sets})==len(sets)
    assert all(len({x['matrix'] for x in g})==len(g) for _,g in sets)
    return sets

def propose_four(plans,recipe,warm,copy,ps,ss,boundary,native,out,focus=()):
    return propose(plans,recipe,warm,copy,ps,ss,boundary,native,out,
                   start_layer=8,boundary_layer=6,focus=focus,selector=select_four)
