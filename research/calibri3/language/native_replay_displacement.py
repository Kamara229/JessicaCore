"""Training-only first-order projection of the actual AdamW displacement.
Projection occurs AFTER AdamW preconditioning, not on the raw gradient.
Moments are retained from the unprojected update; rollback restores both.
This is a local continuous-parameter approximation, not a native guarantee.
"""
import torch

class ReplayDisplacement:
    def __init__(self,model,head,project):
        self.project=project
        self.groups={"head":list(head.parameters()),**model.groups()}
        for key,attr in (("FFN","ff"),("attention","att_compact")):
            old=self.groups.pop(key)
            layers={f"{key}_L{i+1}":[p for m in getattr(l,attr) for p in m.parameters()] for i,l in enumerate(model.layers)}
            assert {id(p) for p in old}=={id(p) for ps in layers.values() for p in ps}
            self.groups.update(layers)
        assert len({id(p) for ps in self.groups.values() for p in ps})==sum(map(len,self.groups.values()))
        self.replay=None
        self.before=None
        self.records=[]
    @torch.no_grad()
    def capture_replay(self):
        assert self.replay is None
        self.replay={k:[p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in ps] for k,ps in self.groups.items()}
    @torch.no_grad()
    def capture_before(self):
        assert self.replay is not None and self.before is None
        self.before={k:[p.detach().clone() for p in ps] for k,ps in self.groups.items()}
    @torch.no_grad()
    def finish(self):
        assert self.replay is not None and self.before is not None
        row={}
        for k,ps in self.groups.items():
            r=self.replay[k];b=self.before[k]
            rv=torch.cat([x.flatten().double() for x in r])
            dv=torch.cat([(p-x).flatten().double() for p,x in zip(ps,b)])
            dot=float(rv@dv);norm2=float(rv@rv);dn=float(dv.norm())
            if self.project and dot>0 and norm2>1e-30:
                factor=dot/norm2
                for p,g in zip(ps,r):p.sub_((g.double()*factor).to(p.dtype))
            after=torch.cat([(p-x).flatten().double() for p,x in zip(ps,b)])
            ad=float(rv@after)
            row[k]={"before_dot":dot,"after_dot":ad,"replay_norm":norm2**.5,"update_norm":dn,
                    "retained_norm":float(after.norm())/max(dn,1e-30),
                    "residual_relative":max(ad,0.)/max(norm2**.5*float(after.norm()),1e-30),
                    "projection_applied":self.project and dot>0 and norm2>1e-30}
        self.records.append(row)
        self.replay=None;self.before=None
        return row
    def summary(self):
        return {k:{"attempted_updates":len(self.records),
                   "positive_before":sum(r[k]["before_dot"]>0 for r in self.records),
                   "projected":sum(r[k]["projection_applied"] for r in self.records),
                   "positive_after":sum(r[k]["after_dot"]>0 for r in self.records),
                   "max_relative_residual":max((r[k]["residual_relative"] for r in self.records),default=0.),
                   "mean_retained_norm":sum(r[k]["retained_norm"] for r in self.records)/max(1,len(self.records))}
                for k in self.groups}
