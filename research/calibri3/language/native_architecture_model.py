"""Joint training of all 409 compact matrix records, shared GT and NRA/NPA.
Frozen legacy residuals, norms, adapters and event diagnostics remain fixed."""
import numpy as np
import torch
from torch.nn import functional as F
from .native_joint_core_model import JointCoreModel
from .native_full_batch_model import FullBatchModel
from .native_trainable_tunnel import attach_tunnel
from .native_trainable_nra import PhysicalNRA
from .native_trainable_embedding import TiedEmbedding
from .native_late_weights import records

class ArchitectureModel(JointCoreModel):
    def __init__(self,plans,recipe):
        super().__init__(plans,recipe)
        attach_tunnel(self,plans[2])
        self.physical_nra=PhysicalNRA(self,plans)
        self.tied=TiedEmbedding(plans,recipe)
        ids=[i for l in self.layers for i in (*l.ff_ids,*l.att_ids)]+[self.tied.matrix_id]
        assert len(set(ids))==409
        with torch.no_grad():
            old,new=self.tied.weights()
            assert torch.equal(old,self.early.embedding.training_tied_cache)
            assert torch.equal(new,self.early.embedding.new_rows)
        groups=self.groups()
        assert sum(len(g) for g in groups.values())==len([p for p in self.parameters() if p.requires_grad])
    def groups(self):
        return {"FFN":[p for l in self.layers for m in l.ff for p in m.parameters()],
                "attention":[p for l in self.layers for m in l.att_compact for p in m.parameters()],
                "embedding":list(self.tied.parameters()),"GT":list(self.gt.parameters()),**self.physical_nra.groups()}
    def read(self,h,old,new):
        r=self.upper.readout
        z=F.linear(h,old)+.25*F.linear(F.gelu(F.linear(F.layer_norm(h,(320,)),r.head_down)),r.head_up,r.head_bias)
        return torch.cat((z,F.linear(h,new)),-1)
    def forward(self,ids):
        old,new=self.tied.weights()
        early,c,projected=self.early.from_embeddings(torch.cat((old,new),0)[ids])
        b,*_=self.nra(projected,early[-1])
        h=self.upper.features(b,c)
        return h,self.read(h,old,new)
    def batch_forward(self,ids):
        old,new=self.tied.weights()
        tokens=torch.nn.utils.rnn.pad_sequence(ids,batch_first=True)
        h=torch.cat((old,new),0)[tokens]
        x=FullBatchModel.batch_features(self,h,[len(i) for i in ids],tokens.device)
        return x,self.read(x,old,new)
    @torch.no_grad()
    def export(self,plans,out,require_changes=True):
        core=out/"CORE_ONLY_TEMP.c3pk";embed=out/"EMBED_ONLY_TEMP.c3pk"
        cr=super().save(core,require_changes);er=self.tied.save(embed,require_changes)
        r=records(self.raw)[self.tied.matrix_id];a,b=r[4],r[6]
        cb=bytearray(core.read_bytes());eb=embed.read_bytes()
        assert cb[a:b]==self.raw[a:b] and eb[:a]==self.raw[:a] and eb[b:]==self.raw[b:]
        cb[a:b]=eb[a:b]
        bank=out/"ARCHITECTURE_CANDIDATE.c3pk";bank.write_bytes(cb)
        core.unlink();embed.unlink()
        gt=out/"GT_CANDIDATE.bin";gr=self.gt.save(gt,require_changes)
        nra=[out/n for n in ("NRA_GRAPH_CANDIDATE.bin","NRA_JOINT_CANDIDATE.bin","NRA_BALANCE_CANDIDATE.bin")]
        nr=self.physical_nra.save(nra,require_changes)
        # Report per-export guards in context, rather than misleading
        # standalone component claims that the final bank is unchanged.
        cr.pop("outside_core_fields_unchanged");er.pop("other_matrices_unchanged");nr.pop("matrix_bank_unchanged")
        new=[bank,plans[1],gt,plans[3],plans[4],*nra]
        assert all(a.stat().st_size==b.stat().st_size for a,b in zip(plans,new))
        return new,{"core":cr,"embedding":er,"GT":gr,"NRA":nr,"bank_bytes":len(cb),"all_plan_lengths_unchanged":True}
