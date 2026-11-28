"""Synthetic compact CPU pipeline, including rejection despite lower loss."""
import hashlib
import torch
from .compact import compact_source
from .accumulate import SparseGradient,CaptureOperator
from .guarded_trial import guarded_edit
from .test_packed_edit import pack
from .packed_edit import merge_packed

class Source:
    def __init__(self,k):
        self.shape=(2,16);self.codes=torch.zeros(4,dtype=torch.long)
        self.centroids=torch.arange(k,dtype=torch.float32)[:,None].expand(k,8).clone()
        self.base_scales=torch.ones(2);self.log_scales=torch.zeros(2)
    def fields(self):return self.centroids,self.base_scales*self.log_scales.exp()
    def clear(self):pass

def run():
    torch.set_num_threads(2)
    parent=hashlib.sha256(b"synthetic-parent").hexdigest()
    x=torch.zeros(1,16);x[0,0]=1
    protected=torch.zeros_like(x);protected[0,8]=1
    results=[]
    for k in (8,16,32):
        source=Source(k);a=source.codes.clone().view(2,2)
        # Target row 0 only; two distinct causal-loss graphs for evidence.
        acc=SparseGradient(source,torch.arange(4),width=k)
        cap=CaptureOperator(acc,compact_source)
        for v in (x,2*x):
            y=cap(v,source)
            cap.consume((y[0,0]-v[0,0]).square()+y[0,1].square())
        ix,new,_=acc.rank(1)
        assert len(ix)==1 and int(ix[0])==0 and int(new[0])==k-1
        # First-order rank may overshoot, so test the exact improving code 1.
        def evaluator(p):
            def measure():
                y=compact_source(x,source);r=compact_source(p,source)
                return (y[0,0]-1).square()+y[0,1].square(), ((int(r[0,0]),2),)
            return measure
        edit=torch.tensor([1],dtype=torch.long);gold=((0,2),)
        bad,packet=guarded_edit(source,ix,edit,k,parent,lambda:None,evaluator(x),gold)
        assert not bad["accepted"] and not bad["replay_preserved"] and bad["trial"]<bad["before"]
        assert packet is None and torch.equal(source.codes,a.reshape(-1))
        good,packet=guarded_edit(source,ix,edit,k,parent,lambda:None,evaluator(protected),gold)
        assert good["accepted"] and good["trial"]==0 and good["replay_preserved"]
        bits=k.bit_length()-1
        b=source.codes.view(2,2)
        assert merge_packed(packet,parent,pack(a,bits),(2,2),bits)==pack(b,bits)
        assert len(pack(a,bits))==len(pack(b,bits))
        results.append({"K":k,"evidence_graphs":2,"rejected_forgetting":bad,"accepted":good,
                        "packed_bytes":len(pack(b,bits))})
    print("V010_GUARDED_SYNTHETIC",results,flush=True)
if __name__=="__main__":run()
