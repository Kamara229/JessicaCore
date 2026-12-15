"""Isolated NRA3/NPA1 physical-plan training on frozen full core."""
from .native_full_model import FullModel
from .native_trainable_nra import PhysicalNRA

class NRAModel(FullModel):
    def __init__(self,plans,recipe):
        super().__init__(plans,recipe)
        for p in self.parameters():p.requires_grad_(False)
        self.physical_nra=PhysicalNRA(self,plans)
        groups=self.physical_nra.groups()
        assert sum(len(g) for g in groups.values())==len([p for p in self.parameters() if p.requires_grad])
