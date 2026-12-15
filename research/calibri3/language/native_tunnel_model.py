"""Isolated shared Green Tunnel training from original physical inputs."""
from .native_full_model import FullModel
from .native_trainable_tunnel import attach_tunnel

class TunnelModel(FullModel):
    def __init__(self,plans,recipe):
        super().__init__(plans,recipe)
        for p in self.parameters():p.requires_grad_(False)
        attach_tunnel(self,plans[2])
        assert sum(p.numel() for p in self.parameters() if p.requires_grad)==20503
        assert len([p for p in self.parameters() if p.requires_grad])==4
