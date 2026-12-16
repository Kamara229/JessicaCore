"""C4.2 training objectives. No inference-time EOS masking or extra weights."""
import torch as T
from torch.nn import functional as F

def objective(full, reduced, core, target, teacher=None, *, balance=.25, eos=.35, replay=.5):
    """All logits must correspond to the same prefix and output slot.
    reduced: differentiable forward with sparse HEAD disabled.
    teacher: detached full logits from immutable accepted checkpoint.
    """
    assert full.shape==reduced.shape==core.shape and full.shape[-1]==53248
    y=T.as_tensor(target,device=full.device,dtype=T.long).reshape(-1)
    full=full.reshape(-1,53248);reduced=reduced.reshape_as(full);core=core.reshape_as(full)
    assert len(y)==len(full)
    ce=F.cross_entropy(full,y)
    transfer=F.cross_entropy(reduced,y)+.25*F.cross_entropy(core,y)
    gold=full.gather(1,y[:,None]).squeeze(1)
    rival=full.masked_fill(F.one_hot(y,53248).bool(),-T.inf).max(-1).values
    termination=F.softplus(.7+T.where(y==2,rival-full[:,2],full[:,2]-gold)).mean()
    retention=full.new_zeros(())
    if teacher is not None:
        t=teacher.detach().reshape_as(full)
        retention=F.kl_div(F.log_softmax(full/2,-1),F.softmax(t/2,-1),reduction="batchmean")*4
    loss=ce+balance*transfer+eos*termination+replay*retention
    return loss,dict(ce=ce.detach(),transfer=transfer.detach(),termination=termination.detach(),retention=retention.detach())

def smoke():
    T.manual_seed(42)
    a,b,c=[T.randn(3,53248,requires_grad=True) for _ in range(3)]
    loss,parts=objective(a,b,c,[2,42,99],a.detach()+.1*T.randn_like(a))
    loss.backward()
    assert T.isfinite(loss) and all(x.grad is not None and T.isfinite(x.grad).all() and x.grad.norm()>0 for x in (a,b,c))
    print("C42_OBJECTIVE_SMOKE_OK",float(loss.detach()),{k:float(v) for k,v in parts.items()},flush=True)

if __name__=="__main__":smoke()
