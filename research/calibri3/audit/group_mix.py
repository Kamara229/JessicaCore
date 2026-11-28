"""Read-only counterfactual mixing of exactly four existing parameter groups."""
from itertools import combinations
from math import factorial
import torch
from safetensors.torch import load,save

GROUPS=("head","l6","core","GT")
def subsets():
    return [tuple(s) for n in range(5) for s in combinations(GROUPS,n)]

def validate(parent,child):
    assert parent.keys()==child.keys()
    changed={g:0 for g in GROUPS}
    for k,v in parent.items():
        u=child[k]
        assert v.shape==u.shape and v.dtype==u.dtype
        assert torch.isfinite(v).all() and torch.isfinite(u).all()
        g=k.split(".")[0]
        if g not in GROUPS:assert torch.equal(v,u),k
        else:changed[g]+=int((v!=u).sum())
    assert all(changed.values())
    return changed

def mix(parent,child,groups):
    assert set(groups)<=set(GROUPS)
    return save({k:child[k] if k.split(".")[0] in groups else v for k,v in parent.items()})

def effects(values):
    """Exact four-player Shapley allocation for a discrete replay loss."""
    assert set(values)=={frozenset(s) for s in subsets()}
    result={}
    for g in GROUPS:
        result[g]=sum(factorial(len(s))*factorial(3-len(s))/factorial(4)*
                      (values[s|{g}]-values[s]) for s in values if g not in s)
    assert abs(sum(result.values())-(values[frozenset(GROUPS)]-values[frozenset()]))<1e-8
    return result

def self_test():
    p={g+".x":torch.tensor([1.],dtype=torch.float16) for g in GROUPS}
    c={k:v+1 for k,v in p.items()}
    assert validate(p,c)==dict.fromkeys(GROUPS,1)
    m=load(mix(p,c,("l6",)))
    assert all(float(v)==(2 if k.startswith("l6.") else 1) for k,v in m.items())
    vals={frozenset(s):len(s)+2*int({"head","core"}<=set(s)) for s in subsets()}
    assert effects(vals)=={"head":2.,"l6":1.,"core":2.,"GT":1.}
if __name__=="__main__":self_test()
