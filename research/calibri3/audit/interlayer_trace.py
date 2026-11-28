"""Scale only the already-bounded composite middle injection; trace real H320."""
from contextlib import contextmanager
from types import MethodType
import torch

DOSES=(0.,.25,.5,.75,1.)

@contextmanager
def trace_injection(st,balance,dose):
    assert dose in DOSES
    model=st[0];original=balance.bounded
    had="bounded" in balance.__dict__;old=balance.__dict__.get("bounded")
    traces=[];pending=[]
    def last(x):
        return x.detach().float().reshape(-1,320)[-1].cpu().clone()
    def bounded(self,h,delta,i):
        capped=original(h,delta,i)
        if i==0:
            assert not pending
            pending.append({"pre6":last(h),"post6":last(h+capped)})
            return capped
        assert i==1 and len(pending)==1
        item=pending[0]
        assert torch.equal(item["post6"],last(h))
        # At dose 1 preserve the exact existing path without extra arithmetic.
        applied=capped if dose==1. else capped*dose
        item.update(raw_child=last(delta),bounded_child=last(capped),applied_child=last(applied),
                    predicted_l7=last(h+applied))
        return applied
    def before7(m,args):
        assert len(pending)==1 and "applied_child" in pending[0]
        item=pending.pop()
        item["actual_l7"]=last(args[0])
        assert all(torch.isfinite(x).all() for x in item.values())
        traces.append(item)
    balance.bounded=MethodType(bounded,balance)
    handle=model.model.layers[6].register_forward_pre_hook(before7)
    try:
        yield traces
        assert not pending and traces
    finally:
        handle.remove()
        if had:balance.bounded=old
        else:del balance.bounded

def first_prefixes(records,traces):
    result={};pos=0
    for r in records:
        n=len(r["ids"])
        calls=n if r["mode"]=="sequential" else (n+1)//2
        assert calls>0 and pos+calls<=len(traces)
        key=(r["mode"],r["q"]);assert key not in result
        result[key]=traces[pos]
        pos+=calls
    assert pos==len(traces),(pos,len(traces))
    return result

def compare_vectors(reference,actual):
    assert reference.keys()==actual.keys()
    metrics={}
    for key in reference:
        a,b=reference[key],actual[key]
        d={}
        for field in a:
            x,y=a[field],b[field]
            d[field]={"reference_norm":float(x.norm()),"actual_norm":float(y.norm()),
                      "delta_l2":float((y-x).norm()),
                      "relative_l2":float((y-x).norm()/x.norm().clamp_min(1e-8))}
        metrics[key]=d
    return metrics
