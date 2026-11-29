"""Train the single shared native rank32 Green Tunnel plan.
No per-layer copies of encoder/decoder; retain original float32 sidecar
layout, and preserve the unused first mix logit exactly."""
import functools
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .native_late_weights import f32

class TrainableTunnel(nn.Module):
    def __init__(self,path):
        super().__init__()
        self.raw=path.read_bytes();v=f32(self.raw)
        assert v.numel()==20504
        self.encoder=nn.Parameter(v[:10240].reshape(32,320).clone())
        self.decoder=nn.Parameter(v[10240:20480].reshape(320,32).clone())
        self.gates=nn.Parameter(v[20480:20492].clone())
        self.register_buffer("first_mix",v[20492:20493].clone())
        self.mix_logits=nn.Parameter(v[20493:].clone())
    def forward(self,h,carry,layer):
        enc=F.linear(F.layer_norm(h,(320,)),self.encoder).tanh()
        if layer==0:carry=enc
        else:
            mix=self.mix_logits[layer-1].sigmoid()
            carry=mix*carry+(1-mix)*enc
        return h+self.gates[layer].tanh()*F.linear(carry,self.decoder),carry
    @torch.no_grad()
    def save(self,path,require_changes=True):
        v=torch.cat((self.encoder.reshape(-1),self.decoder.reshape(-1),self.gates,self.first_mix,self.mix_logits))
        assert torch.isfinite(v).all()
        b=v.detach().cpu().numpy().astype("<f4").tobytes()
        assert len(b)==len(self.raw)
        a=np.frombuffer(self.raw,dtype="<u4");z=np.frombuffer(b,dtype="<u4")
        diff=a!=z
        assert not diff[20492]
        counts={"encoder":int(diff[:10240].sum()),"decoder":int(diff[10240:20480].sum()),"gates":int(diff[20480:20492].sum()),"mix_logits":int(diff[20493:].sum())}
        assert not require_changes or all(n>0 for n in counts.values())
        path.write_bytes(b)
        return {"changed_fields":counts,"plan_bytes":len(b),"unused_first_mix_unchanged":True}

def attach_tunnel(model,plan):
    model.gt=TrainableTunnel(plan)
    for j,l in enumerate(model.layers):
        # Bind call only; shared parameters are owned once by model.gt.
        for name in ("enc","dec","gain","mix"):delattr(l,name)
        l.tunnel=functools.partial(model.gt,layer=j)
