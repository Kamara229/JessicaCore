"""Isolated compact tied embedding training; same weights at both ends."""
import torch
from torch.nn import functional as F
from .native_full_model import FullModel
from .native_trainable_embedding import TiedEmbedding

class EmbeddingModel(FullModel):
    def __init__(self,plans,recipe):
        super().__init__(plans,recipe)
        for p in self.parameters():p.requires_grad_(False)
        self.tied=TiedEmbedding(plans,recipe)
        # Independent immutable caches are retained only for initialization
        # parity; forward uses the one shared physical embedding.
        with torch.no_grad():
            old,new=self.tied.weights()
            assert torch.equal(old,self.early.embedding.training_tied_cache)
            assert torch.equal(new,self.early.embedding.new_rows)
        assert len([p for p in self.parameters() if p.requires_grad])==2
    def forward(self,ids):
        old,new=self.tied.weights()
        early,carry,projected=self.early.from_embeddings(torch.cat((old,new),0)[ids])
        boundary,*_=self.nra(projected,early[-1])
        h=self.upper.features(boundary,carry)
        r=self.upper.readout
        z=F.linear(h,old)+.25*F.linear(F.gelu(F.linear(F.layer_norm(h,(320,)),r.head_down)),r.head_up,r.head_bias)
        return h,torch.cat((z,F.linear(h,new)),-1)
