"""Full TRAIN token guard and deterministic hard-example sampling (A1.4)."""
import torch

class ContextGuard:
    def __init__(self,margin,weights):
        self.anchor=margin>0
        self.reserve=torch.where(self.anchor,torch.minimum(margin*.5,torch.full_like(margin,.02)),torch.zeros_like(margin))
        self.weights=weights
    def objective(self,ce):
        return float((ce*self.weights).sum()/self.weights.sum())
    def accepts(self,ce,margin,old_ce,old_margin):
        if not bool(torch.isfinite(ce).all() and torch.isfinite(margin).all()):return False
        if bool(((self.anchor|(old_margin>0))&(margin<=0)).any()):return False
        if bool((self.anchor&(margin<self.reserve)).any()):return False
        return self.objective(old_ce)-self.objective(ce)>1e-7

def batch_pools(parent_margin,weights):
    replay=torch.where(weights>=4)[0]
    hard=torch.where((weights<4)&(parent_margin<=0))[0]
    easy=torch.where((weights<4)&(parent_margin>0))[0]
    assert len(replay) and len(hard) and len(easy)
    return replay,hard,easy

def sample_batch(pools,rng):
    def draw(pool,n):
        return pool[torch.randperm(len(pool),generator=rng)[:min(n,len(pool))]]
    a,b,c=[draw(p,n) for p,n in zip(pools,(8,12,8))]
    return a,torch.cat((a,b,c))
