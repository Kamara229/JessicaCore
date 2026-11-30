"""A6.2: differentiate through L11 and L12 on real routed native boundaries.
Only temporary decoded views are used for proposing physical packed-code edits.
No optimizer owns or persists dense weights."""
import tempfile
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .native_late_model import LateModel
from .native_late_weights import records,f32
from .native_tail_layer import TailLayer,rms
from .native_full_ffn_model import ScaledMatrix
from .native_adaptive_codes import decode,reassign,export
from .native_c3p4_context_tail import ContextualLate
from .native_c3p4_readout import C3P4Readout
from .native_a61_joint_learning import check_tail_route

def late_trace(layer,h,carry):
    x=rms(h,layer.norm1,layer.eps)
    a,b,c,d=[layer.attention(x,j) for j in range(4)]
    h=h+.25*((a+d)+(b+c));x=rms(h,layer.norm2,layer.eps)
    return torch.cat((h,*[F.silu(layer.ff[3*j](x))*layer.ff[3*j+1](x) for j in range(6)],carry),-1)

def propose(plans,recipe,warm,copy,ps,ss,boundary,native,out):
    raw=plans[0].read_bytes();rec=records(raw);core=plans[1].read_bytes()
    gt=check_tail_route(plans[2].read_bytes());legacy=f32(plans[4].read_bytes())
    l11,l12=[TailLayer(raw,rec,core,legacy,f32(gt),l) for l in (10,11)]
    with tempfile.TemporaryDirectory(prefix='c3_a62_') as td:
        pg=Path(td)/'gt.bin';pg.write_bytes(gt)
        late=LateModel([*plans[:2],pg,*plans[3:]],recipe,[],False)
    late.down=nn.ModuleList([ScaledMatrix(raw,rec[i],False) for i in late.down_ids])
    ids=[l11.ff_ids[3*j+2] for j in range(6)]+list(late.down_ids)
    matrices=[l11.ff[3*j+2] for j in range(6)]+list(late.down)
    assert len(set(ids))==12
    for m in (l11,l12,late,warm):
        for param in m.parameters():param.requires_grad_(False)
    # Frozen dense buffers derived once per experiment, not saved.
    for m in [*l11.ff,*l12.ff,*late.down]:
        with torch.no_grad():z=decode(m)
        if any(m is x for x in matrices):z=z.detach().requires_grad_(True)
        m.forward=lambda x,z=z:F.linear(x,z)
        if any(m is x for x in matrices):m._a62_view=z;m.initial_codes=m.codes.clone()
    dense=[m._a62_view for m in matrices]
    with torch.no_grad():
        tied=torch.cat([late.embedding.slab(a,min(a+1024,49152)) for a in range(0,49152,1024)])
    def base(h):
        old=F.linear(h,tied)+.25*F.linear(F.gelu(F.linear(F.layer_norm(h,(320,)),late.head_down)),late.head_up,late.head_bias)
        return torch.cat((old,F.linear(h,late.new_rows)),-1)
    late.base=base
    model=ContextualLate(late,warm,C3P4Readout(copy.read_bytes()),shared=True)
    inputs=[tuple(torch.from_numpy(a.copy()) for a in row[2]) for row in boundary]
    by_prefix={i:[] for i in range(len(ps))}
    for j,(i,s,y,w) in enumerate(ss):by_prefix[i].append(j)
    assert all(by_prefix.values())
    wg=sum(s[3] for s in ss)
    pg=0.;native_m=[]
    for i,s,y,w in ss:
        z=native[i][1][s];v=float(z[y]);r=max(float(z[:y].max()) if y else -np.inf,float(z[y+1:].max()) if y+1<len(z) else -np.inf)
        native_m.append(v-r)
        if v>r:pg+=w
    assert pg>0
    dg=[torch.zeros_like(x) for x in dense];rg=[torch.zeros_like(x) for x in dense]
    err=0.;top=True;sign=True
    for begin in range(0,len(ps),4):
        ix=list(range(begin,min(begin+4,len(ps))))
        traces={}
        for i in ix:
            h,carry=l11(*inputs[i]);traces[i]=late_trace(l12,h,carry)
        js=[j for i in ix for j in by_prefix[i]]
        ii=[ss[j][0] for j in js];sl=torch.tensor([ss[j][1] for j in js])
        y=torch.tensor([ss[j][2] for j in js]);w=torch.tensor([ss[j][3] for j in js])
        z=model([traces[i] for i in ii],[ps[i] for i in ii],sl)[0]
        nz=torch.from_numpy(np.stack([native[i][1][int(s)] for i,s in zip(ii,sl)]))
        err=max(err,float((z.detach()-nz).abs().max()));top=top and bool(torch.equal(z.argmax(-1),nz.argmax(-1)))
        gold=z.gather(1,y[:,None])[:,0];margin=gold-z.scatter(1,y[:,None],-torch.inf).amax(-1)
        nm=torch.tensor([native_m[j] for j in js],dtype=margin.dtype);protect=nm>0
        sign=sign and bool(torch.equal(margin>0,protect))
        ce=z.logsumexp(-1)-gold
        reserve=torch.minimum(nm,torch.full_like(nm,2.))
        # TRAIN-only contrastive objective and independent protected gradient.
        penalty=F.relu(reserve-margin)*protect
        loss=((ce+penalty)*w).sum()/wg
        guard=((ce+penalty)*w*protect).sum()/pg
        g=torch.autograd.grad(guard,dense,retain_graph=True)
        d=torch.autograd.grad(loss,dense)
        for a,b in zip(rg,g):a.add_(b)
        for a,b in zip(dg,d):a.add_(b)
    assert top and sign and err<.002,(err,top,sign)
    assert all(torch.isfinite(x).all() for x in (*rg,*dg))
    assert all(float(x.abs().max())>0 for x in dg)
    moves=[[],[]]
    for j,(m,d,g) in enumerate(zip(matrices,dg,rg)):
        old=m.codes.clone()
        n,p,c=reassign(m,d,g,1)
        if n:
            at=torch.where(m.codes.flatten()!=old.flatten())[0];assert len(at)==1
            moves[j//6].append({'matrix_index':j,'matrix':ids[j],'group':int(at[0]),'new_code':int(m.codes.flatten()[at[0]]),'predicted':p,'guard_cost':c})
        m.codes.copy_(old)
    for group in moves:group.sort(key=lambda x:(x['predicted'],x['matrix']))
    # Try joint physical changes first; singles are separate fallback arms.
    sets=[]
    if all(moves):
        sets.append(('joint1',moves[0][:1]+moves[1][:1]))
        if len(moves[0])>1 and len(moves[1])>1:sets.append(('joint2',moves[0][:2]+moves[1][:2]))
    for l,g in enumerate(moves):
        if g:sets.append((f'layer{l+11}',g[:1]))
        if len(g)>1:sets.append((f'layer{l+11}_alt',g[1:2]))
    proposals=[]
    for label,chosen in sets:
        for x in chosen:
            m=matrices[x['matrix_index']];m.codes.flatten()[x['group']]=x['new_code']
        path=out/(label+'_BANK.c3pk')
        physical=export(raw,matrices,ids,path,True)
        assert sum(x['reassigned_groups'] for x in physical)==len(chosen)
        assert path.stat().st_size==len(raw)
        for m in matrices:m.codes.copy_(m.initial_codes)
        proposals.append((label,path,chosen))
    return proposals,{'max_logits_abs':err,'top1_equal':top,'margin_sign_equal':sign,'gradient_max':[float(x.abs().max()) for x in dg],
                      'matrix_ids':ids,'moves_per_layer':[len(x) for x in moves],'dense_master':False,'screen_prefixes':len(ps),'screen_samples':len(ss)}
