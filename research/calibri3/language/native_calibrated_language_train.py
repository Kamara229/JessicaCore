"""L5: calibrated transferable lexical attention, replay protection and regularization."""
import struct,json,time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .native_split_language_train import SlotHead

class MixtureHead(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.head=SlotHead(n)
        self.q=nn.Linear(320,32,bias=False)
        self.k=nn.Linear(320,32,bias=False)
        self.gate=nn.Linear(320,1)
        nn.init.zeros_(self.gate.weight);nn.init.constant_(self.gate.bias,-1.)
    def forward(self,x,context,positions,valid):
        scores=(self.q(F.dropout(x,.10,self.training))[:,None,:]*self.k(F.dropout(context,.10,self.training))).sum(-1)/(32**.5)
        prob=scores.masked_fill(~valid,-torch.inf).softmax(-1)
        mass=torch.zeros((len(x),self.head.up.out_features),dtype=x.dtype,device=x.device).scatter_add(1,positions,prob)
        gate=self.gate(x).clamp(-20.,20.)
        # SlotHead includes its own layer norm. x is pre-normalized here;
        # call the affine modules directly to avoid a second normalization.
        residual=self.head.up(F.dropout(F.gelu(self.head.down(x)),.15,self.training))
        return residual,mass,gate

def fit_calibrated(hf,backend,rows,base,context,prefixes,samples,vocab,head_path,copy_path):
    torch.set_num_threads(2);torch.manual_seed(20270208)
    start=time.perf_counter()
    # Train the second slot only at its actual two-token block starts.
    lookup={tuple(p):i for i,p in enumerate(prefixes)}
    second=set()
    for r in rows:
        assert r["split"] in ("TRAIN","REPLAY")
        chat=hf.apply_chat_template([{"role":"user","content":r["q"]}],tokenize=False,add_generation_prompt=True)
        p=backend.encode(chat,add_special_tokens=False).ids
        g=backend.encode(chat+r["answer"],add_special_tokens=False).ids[len(p):]+[2]
        for i in range(0,len(g)-1,2):second.add((lookup[tuple(p+g[:i])],g[i+1]))
    selected=[s for s in samples if s[1]==0 or (s[0],s[2]) in second]
    # Source IDs must be inside the explicit training partition. At inference
    # copy evidence also applies to IDs not seen during TRAIN.
    active={k for p in prefixes for k in p}|{s[2] for s in samples}
    for i,s,k,w in samples:
        v=base[i][640+s*vocab:640+(s+1)*vocab]
        assert np.isfinite(v).all()
        active.update(map(int,np.argpartition(v,-8)[-8:]))
    active=sorted(active);assert len(active)<=4096
    ix={k:i for i,k in enumerate(active)}
    inactive=np.ones(vocab,dtype=bool);inactive[active]=False
    t=max(map(len,prefixes));n=len(prefixes)
    ctx=torch.zeros((n,t,320));pos=torch.zeros((n,t),dtype=torch.long);valid=torch.zeros((n,t),dtype=torch.bool)
    for i,p in enumerate(prefixes):
        assert np.isfinite(context[i]).all() and np.array_equal(context[i][-1],base[i][:320])
        ctx[i,:len(p)]=F.layer_norm(torch.from_numpy(context[i].copy()),(320,))
        pos[i,:len(p)]=torch.tensor([ix[k] for k in p]);valid[i,:len(p)]=True
    heads=[];reports=[]
    for slot in (0,1):
        xs=[];bs=[];zs=[];ms=[];ys=[];ws=[];indices=[];coverage=[]
        for i,s,k,w in selected:
            if s!=slot:continue
            indices.append(i);xs.append(base[i][320*s:320*(s+1)].copy())
            v=base[i][640+s*vocab:640+(s+1)*vocab]
            bs.append(v[active].copy());other=v[inactive].copy()
            zs.append(float(torch.from_numpy(other).logsumexp(0)));ms.append(float(other.max()))
            ys.append(ix[k]);ws.append(w*4 if w>=4 else w);coverage.append(k in prefixes[i] and k>=17)
        x=F.layer_norm(torch.from_numpy(np.asarray(xs)),(320,));b=torch.from_numpy(np.asarray(bs))
        z=torch.tensor(zs);m=torch.tensor(ms);y=torch.tensor(ys);w=torch.tensor(ws);idx=torch.tensor(indices);cover=torch.tensor(coverage)
        head=MixtureHead(len(active))
        opt=torch.optim.AdamW(head.parameters(),lr=.002,weight_decay=.003)
        def objective(ids):
            delta,mass,gate=head(x[ids],ctx[idx[ids]],pos[idx[ids]],valid[idx[ids]])
            base_scores=b[ids]+delta
            logz=torch.logaddexp(base_scores.logsumexp(-1),z[ids])
            pointer=(logz[:,None]+gate+mass.clamp_min(1e-30).log()).masked_fill(mass==0,-torch.inf)
            scores=torch.logaddexp(base_scores,pointer)
            gold=scores.gather(1,y[ids,None])[:,0]
            ce=logz+F.softplus(gate[:,0])-gold
            # Auxiliary attention supervision only when the TRAIN target ID
            # actually occurs in the causal prefix, not for EOS/special IDs.
            cp=mass.gather(1,y[ids,None])[:,0].clamp_min(1e-9)
            # Explicitly train transferable copy probability and non-copy/EOS gate.
            # Targets come solely from actual TRAIN prefix occurrence, never DEV.
            gate_loss=F.binary_cross_entropy_with_logits(gate[:,0],cover[ids].float(),reduction="none")
            loss=ce-1.5*cover[ids].float()*cp.log()+.5*gate_loss
            return (loss*w[ids]).sum()/w[ids].sum(),scores,ce
        steps=0
        for epoch in range(160):
            for ids in torch.randperm(len(y)).split(32):
                opt.zero_grad(set_to_none=True);loss,_,_=objective(ids)
                assert torch.isfinite(loss);loss.backward()
                nn.utils.clip_grad_norm_(head.parameters(),5.);opt.step();steps+=1
            if (epoch+1)%20==0:
                head.eval()
                with torch.no_grad():
                    ce=sum(float((objective(ids)[2]*w[ids]).sum()) for ids in torch.arange(len(y)).split(32))/float(w.sum())
                print("CALIBRATED_TRAIN",json.dumps({"slot":slot,"epoch":epoch+1,"steps":steps,"weighted_full_ce":ce}),flush=True)
                head.train()
        head.eval()
        with torch.no_grad():
            for p in head.parameters():p.copy_(p.half().float())
            correct=0;ce_sum=0.
            for ids in torch.arange(len(y)).split(32):
                _,scores,ce=objective(ids)
                correct+=int(((scores.argmax(-1)==y[ids])&(scores.gather(1,y[ids,None])[:,0]>m[ids])).sum())
                ce_sum+=float((ce*w[ids]).sum())
        heads.append(head)
        reports.append({"slot":slot,"samples":len(y),"copyable_non_special_targets":int(cover.sum()),"steps":steps,
            "weighted_full_ce_after_fp16":ce_sum/float(w.sum()),"teacher_forced_correct":correct})
    def fp16(f,p):f.write(p.detach().numpy().astype("<f2").tobytes())
    with head_path.open("wb") as f:
        f.write(struct.pack("<4sII",b"C3L2",vocab,len(active)))
        for h in heads:
            fp16(f,h.head.down.weight)
            for i,k in enumerate(active):
                f.write(struct.pack("<H",k));fp16(f,h.head.up.weight[i]);fp16(f,h.head.up.bias[i:i+1])
    with copy_path.open("wb") as f:
        f.write(struct.pack("<4sI",b"C3P2",vocab))
        for h in heads:
            for p in (h.q.weight,h.k.weight,h.gate.weight,h.gate.bias):fp16(f,p)
    assert head_path.stat().st_size==12+4*(320*64+66*len(active))
    assert copy_path.stat().st_size==8+4*(2*32*320+320+1)
    report={"slots":reports,"active_rows":len(active),"head_bytes":head_path.stat().st_size,"copy_bytes":copy_path.stat().st_size,
        "seconds":time.perf_counter()-start,"frozen_core":True,"rejected_weights_loaded":False,
        "epochs":160,"replay_weight":32,"attention_aux_weight":1.5,"gate_BCE_weight":.5,"input_dropout":.10,"head_dropout":.15,"normalized_full_vocab_probability_mixture":True,"inactive_vocabulary_unmasked":True,"source_positions_unmasked_except_padding":True}
    print("CALIBRATED_FIT",json.dumps(report),flush=True)
    return report
