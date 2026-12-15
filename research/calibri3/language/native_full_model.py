"""Full twelve-layer differentiable physical FFN architecture.
NRA/NPA and attention, embeddings, Green Tunnel and readout are frozen
but their derivatives are retained. Every forward starts from token IDs."""
import torch
from torch import nn
from .native_early_model import EarlyModel
from .native_six_tail_model import SixTailModel
from .native_nra_joint_torch import Joint

class FullModel(nn.Module):
    def __init__(self,plans,recipe):
        super().__init__()
        self.early=EarlyModel(plans,recipe)
        self.nra=Joint(plans)
        self.upper=SixTailModel(plans,recipe,[])
        self.raw=plans[0].read_bytes()
        assert len({i for l in self.layers for i in l.ff_ids})==216
        assert len([p for p in self.parameters() if p.requires_grad])==432
    @property
    def layers(self):
        return [*self.early.layers,*self.upper.layers]
    def forward(self,ids):
        early,carry,projected=self.early(ids)
        boundary,*_=self.nra(projected,early[-1])
        return self.upper(boundary,carry)
    @torch.no_grad()
    def save(self,path):
        # Shared compact export checks field boundaries and unchanged bank size.
        r=SixTailModel.save(self,path)
        r["changed_fields_L1_L12"]=r.pop("changed_fields_L7_L12")
        assert len(r["changed_fields_L1_L12"])==12
        return r
