"""Calibrate optional second-token use on TRAIN/replay only.

Include odd as well as even gold-prefix positions because adaptive emission
can shift the block boundary. A confidence gate is empirical, not a proof of
equivalence to sequential decoding.
"""
import numpy as np
import torch

def calibrate(data,prefixes,samples,head):
    first={i:k for i,s,k,w in samples if s==0}
    stats=[]
    with torch.no_grad():
        for i,s,k,w in samples:
            if s!=1:continue
            x=torch.from_numpy(np.array(data[i,:640])).reshape(2,320)
            z=torch.from_numpy(np.array(data[i,640:])).reshape(2,53248)
            for j in (0,1):z[j].index_add_(0,head.ids,head.heads[j](x[j]))
            top=z[1].topk(2)
            stats.append((float(top.values[0]-top.values[1]),int(top.indices[0])==k and int(z[0].argmax())==first[i],w>=4))
    a=np.asarray(stats,dtype=np.float64);assert len(a)>0
    # 98% joint accuracy for language accepted proposals and 100% replay.
    # No holdout labels or generated outputs participate in selection.
    candidates=np.unique(np.r_[0.,a[:,0],1e6])
    feasible=[]
    for t in candidates:
        take=a[:,0]>=t;lang=take&(a[:,2]==0);rp=take&(a[:,2]==1)
        n=int(lang.sum());r=int(rp.sum())
        if n>=8 and a[lang,1].mean()>=.98 and (not r or a[rp,1].min()==1):
            feasible.append((n,float(t)))
    threshold=max(feasible,key=lambda x:(x[0],-x[1]))[1] if feasible else 1e6
    threshold=float(np.float32(threshold))
    chosen=a[:,0]>=threshold
    info={}
    for name,r in (("TRAIN",0),("REPLAY",1)):
        part=a[:,2]==r;t=part&chosen
        info[name]={"positions":int(part.sum()),"accepted":int(t.sum()),"joint_correct":int(a[t,1].sum()),"coverage":float(t.sum()/max(1,part.sum()))}
    return threshold,{"threshold":threshold,"feasible":bool(feasible),"calibration":info,"all_positions":True,"no_held_labels":True}
