"""Training-only separation of conflicting supervised targets in the native slot space."""
import torch
from torch.nn import functional as F

def separation_loss(h,part,lookup,samples,margin=.15):
    terms=[]
    for slot in (0,1):
        rows=[(pos,samples[j][2]) for pos,i in enumerate(part) for j in lookup[i] if samples[j][1]==slot]
        for k,(a,x) in enumerate(rows):
            for b,y in rows[k+1:]:
                if a==b or x==y:continue
                # Layer normalization matches the existing readout's input.
                u=F.layer_norm(h[a,slot],(h.shape[-1],))
                v=F.layer_norm(h[b,slot],(h.shape[-1],))
                distance=((u-v).square().mean()+1e-8).sqrt()
                terms.append(F.relu(margin-distance))
    return torch.stack(terms).mean() if terms else h.sum()*0.
