"""RISL training-only role-factorized auxiliary objective.

No deployed parameters. Labels are TRAIN annotations, never inference inputs.
Pairs must have the same ordered semantic roles; hard negatives differ in one
role. The caller must pass differentiable hidden states from the actual core
shadow, not detached diagnostic traces, for physical training.
"""
import torch
from torch import nn
from torch.nn import functional as F

class RoleInvariantLoss(nn.Module):
    def __init__(self,width=320,role_width=32,classes=(8,4,8)):
        super().__init__()
        self.projections=nn.ModuleList(nn.Linear(width,role_width,bias=False) for _ in classes)
        self.classifiers=nn.ModuleList(nn.Linear(role_width,n) for n in classes)
        self.classes=tuple(classes)
    def forward(self,a,b,labels):
        assert a.shape==b.shape and a.ndim==2 and a.shape[0]>=2
        assert labels.shape==(a.shape[0],len(self.classes)) and labels.dtype==torch.long
        identity=[];align=[];contrast=[]
        for j,(proj,head,n) in enumerate(zip(self.projections,self.classifiers,self.classes)):
            y=labels[:,j]
            assert bool(((y>=0)&(y<n)).all())
            za=proj(a);zb=proj(b)
            identity.append((F.cross_entropy(head(za),y)+F.cross_entropy(head(zb),y))*.5)
            za=F.normalize(za,dim=-1);zb=F.normalize(zb,dim=-1)
            align.append((1-(za*zb).sum(-1)).mean())
            # Other role values only, with the remaining roles fixed.
            other=torch.arange(labels.shape[1],device=labels.device)!=j
            hard=(y[:,None]!=y[None,:])&(labels[:,None,other]==labels[None,:,other]).all(-1)
            sim=za@zb.T
            pos=sim.diagonal()
            if bool(hard.any()):
                c=F.softplus(.2+sim-pos[:,None])
                d=F.softplus(.2+sim-pos[None,:])
                contrast.append((c[hard].mean()+d[hard].mean())*.5)
            else:contrast.append(sim.sum()*0.)
        return dict(role_identity=torch.stack(identity).mean(),
            paired_alignment=torch.stack(align).mean(),
            role_contrast=torch.stack(contrast).mean())

def selftest():
    torch.manual_seed(20261207)
    m=RoleInvariantLoss(width=12,role_width=4,classes=(2,2,2))
    # Every pair differs in exactly one role from some other event.
    labels=torch.tensor([[0,0,0],[1,0,0],[0,1,0],[0,0,1]])
    core=nn.Linear(9,12,bias=False)
    x=torch.randn(4,9);y=x+.3*torch.randn_like(x)
    terms=m(core(x),core(y),labels)
    loss=sum(terms.values());loss.backward()
    assert all(torch.isfinite(v) for v in terms.values())
    assert core.weight.grad is not None and float(core.weight.grad.norm())>0
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    print('RISL_SYNTHETIC_GRADIENT_SELFTEST_PASS', {k:float(v.detach()) for k,v in terms.items()})
if __name__=='__main__':selftest()
