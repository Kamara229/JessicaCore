"""Synthetic TRAIN-only ranking with deliberately overshooting proposals."""
import hashlib
import torch
from .accumulate import SparseGradient,CaptureOperator
from .compact import compact_source
from .ranked_edits import alternatives,search
from .test_guarded_trial import Source
from .test_packed_edit import pack
from .packed_edit import merge_packed

def run():
    torch.set_num_threads(2)
    parent=hashlib.sha256(b"ranked-synthetic").hexdigest()
    x=torch.zeros(1,16);x[0,0]=1
    keep=torch.zeros_like(x);keep[0,8]=1
    gold=((0,2),)
    for k in (8,16,32):
        source=Source(k);original=source.codes.clone().view(2,2)
        # Put a moderate alternative near the top despite a stronger
        # first-order estimate for an overshooting alternative.
        source.centroids[1:]=10.
        source.centroids[1]=1.
        acc=SparseGradient(source,torch.arange(4),width=k)
        cap=CaptureOperator(acc,compact_source)
        for v in (x,2*x):
            y=cap(v,source)
            cap.consume((y[0,0]-v[0,0]).square()+y[0,1].square())
        # Only test K8 full alternatives within a small budget; for other K
        # deliberately cap trials so failure is expected, then use separate
        # source where exactly one overshooting alternative exists.
        def evaluate():
            y=compact_source(x,source);r=compact_source(keep,source)
            return (y[0,0]-1).square()+y[0,1].square(),((int(r[0,0]),2),)
        first=alternatives(acc,1)
        assert len(first)==1 and first[0][2]!=1
        failure,packet=search(acc,parent,lambda:None,evaluate,gold,max_trials=1)
        assert packet is None and not failure["accepted"] and torch.equal(source.codes,original.reshape(-1))
        # Fresh gradient evidence after rollback; never reuse a stale stamp.
        # Make only code 2 an overshoot and all remaining alternatives neutral.
        source.centroids[2:]=0.;source.centroids[2]=10.
        acc=SparseGradient(source,torch.arange(4),width=k)
        cap=CaptureOperator(acc,compact_source)
        for v in (x,2*x):
            y=cap(v,source);cap.consume((y[0,0]-v[0,0]).square()+y[0,1].square())
        result,packet=search(acc,parent,lambda:None,evaluate,gold,max_trials=2)
        assert result["accepted"] and len(result["attempts"])==2
        assert not result["attempts"][0]["accepted"] and result["attempts"][1]["code"]==1
        assert result["attempts"][1]["trial"]==0.
        bits=k.bit_length()-1
        assert merge_packed(packet,parent,pack(original,bits),(2,2),bits)==pack(source.codes.view(2,2),bits)
        print("V010_RANKED_SYNTHETIC",k,result,flush=True)
if __name__=="__main__":run()
