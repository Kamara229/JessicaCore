"""A11.53a.3: TRAIN-only gradient and physical no-op export preflight.
No optimizer, no candidate weight change, no DEV/EXAM evaluation.
"""
import hashlib,json,struct
from pathlib import Path
import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import AutoTokenizer
from .native_a1151b_lattice_repair import sha,school
from .native_language_train import curriculum
from .native_composition_corpus import dataset
from .native_augmented_composition_corpus import augmentation
from .native_balanced_binding_corpus import balanced
from .native_arch_language_train import Heads
from .native_route_audit import build_routes
from .native_route_learning import train_values
from .native_text_bridge import TextRuntime
from .native_c3p4_audit import extract
from research.calibri2.fusion_growth.g44_512_joint import suite

from .native_a1153a_layer_trace import build_trace
from .native_tail_layer import TailLayer,rms
from .native_late_model import LateModel
from .native_late_weights import records,f32
from .native_c3p4_readout import C3P4Readout
from .native_adaptive_codes import export
from torch.nn import functional as F

class RoutedTail(TailLayer):
    def __init__(self,raw,rec,core,legacy,gt,l,routes,shift):
        super().__init__(raw,rec,core,legacy,gt,l)
        self.register_buffer('route',torch.as_tensor(routes,dtype=torch.long))
        self.shift=shift
    def tunnel(self,h,carry):
        enc=F.linear(F.layer_norm(h,(320,)),self.enc).tanh()
        base=self.mix*carry+(1-self.mix)*enc
        rotated=self.mix*torch.roll(carry,-1,dims=-1)+(1-self.mix)*enc
        target=torch.where(self.route==1,enc,
            torch.where(self.route==2,carry,torch.where(self.route==3,rotated,base)))
        changed=base+(target-base)*(2.**(-self.shift)) if self.shift else target
        carry=torch.where(self.route!=0,changed,base)
        return h+self.gain*F.linear(carry,self.dec),carry

def route_selftest():
    # Verify all modes, both ABI shifts and the channel wrap independently.
    old=torch.arange(32,dtype=torch.float64)[None,:]/32
    enc=1-old;mix=.3;base=mix*old+(1-mix)*enc
    modes=torch.arange(32)%4
    for shift in (0,2,6):
        target=torch.where(modes==1,enc,torch.where(modes==2,old,
            torch.where(modes==3,mix*torch.roll(old,-1,-1)+(1-mix)*enc,base)))
        got=torch.where(modes!=0,base+(target-base)*2.**(-shift) if shift else target,base)
        expected=[]
        for j in range(32):
            a=float(base[0,j]);b=[a,float(enc[0,j]),float(old[0,j]),
                mix*float(old[0,(j+1)%32])+(1-mix)*float(enc[0,j])][j%4]
            expected.append(a+(b-a)*2.**(-shift) if shift and j%4 else b)
        assert torch.allclose(got,torch.tensor([expected],dtype=torch.float64),atol=1e-14,rtol=0)

def main():
    route_selftest()
    out=Path('gradient_results').resolve();out.mkdir(exist_ok=True)
    inputs=Path('inputs').resolve();root=inputs/'parent'/'continued'/'proposal_19_0'
    plans=[inputs/'a115'/'A115_BANK.c3pk',inputs/'prior'/'CORE_PLAN.bin',inputs/'a73'/'A73_GT.bin',root/'ADAPTER_CANDIDATE.bin',inputs/'prior'/'LEGACY_PLAN.bin',inputs/'a73'/'A73_NRA_GRAPH.bin',root/'NRA_JOINT_CANDIDATE.bin',root/'NRA_BALANCE_CANDIDATE.bin']
    original=inputs/'a62m'/'A62M_HEAD.bin';role=inputs/'a913'/'A913_ROLE.bin';cp=inputs/'c3p4'/'CONTEXT.bin';recipe=inputs/'vocab'/'VOCAB_RECIPE.bin';tok=inputs/'tokenizer'/'TOKENIZER_expanded.c3tk'
    ref=json.loads((inputs/'a115'/'A115_REPORT.json').read_text())
    assert ref['stage']=='A10.15' and ref['research_checkpoint_eligible'] and not ref['candidate_accepted']
    assert [sha(p) for p in plans]==ref['plan_shas'] and sha(plans[0])=='aa9934ea12f89517f05dd06b750acdf0a2c309a637c1674303dab44e25a0f77d'
    assert sha(original)==ref['head_sha'] and sha(role)==ref['role_sha']
    assert sha(cp)=='999034e244a3b543457c971481773dba8083f03b602e22663db8a273525ebdb2'
    assert sha(tok)=='8b5e08afc25b01567e31ae74bd8708d8e51d4cf7e4e2f5e38d33e2bdc6da1e49' and sha(recipe)=='cf1a626891996fe4376c6eedeca45769e7d8b9619910e8f8057573366b8c6783'
    immutable={p:sha(p) for p in [*plans,original,role,cp,recipe,tok]}
    torch.set_num_threads(2);torch.manual_seed(20261202)
    hf=AutoTokenizer.from_pretrained(inputs/'f08'/'tokenizer',local_files_only=True)
    backend=Tokenizer.from_file(str(inputs/'sweep'/'4096'/'candidate_tokenizer.json'))
    def enc(q,a):
        chat=hf.apply_chat_template([dict(role='user',content=q)],tokenize=False,add_generation_prompt=True)
        p=backend.encode(chat,add_special_tokens=False).ids
        f=backend.encode(chat+a,add_special_tokens=False).ids
        assert f[:len(p)]==p
        return p,tuple(f[len(p):])+(2,)
    inherited,_,_=suite(hf)
    replay=[dict(id=f'replay-{i}',q=r['q'],answer=r['answer'],cap=8,split='REPLAY',task='protected') for i,r in enumerate(inherited[:32])]
    tr,_,_=dataset();aug,_=augmentation();bt,_=balanced()
    oldrows=replay+tr+aug+bt
    prefixes,legacy=curriculum(hf,backend,oldrows);lookup={p:i for i,p in enumerate(prefixes)}
    second=set()
    for r in oldrows:
        p,g=enc(r['q'],r['answer'])
        for i in range(0,len(g)-1,2):second.add((lookup[tuple(p)+g[:i]],g[i+1]))
    legacy=[s for s in legacy if s[1]==0 or (s[0],s[2]) in second]
    assert len(prefixes)==846 and len(legacy)==1232
    data=school();train=data['TRAIN']
    def index(p):
        p=tuple(p)
        if p not in lookup:lookup[p]=len(prefixes);prefixes.append(p)
        return lookup[p]
    examples={};active=set();posall=[];contrasts=0
    for r in train:
        p,g=enc(r['q'],r['answer']);alts=[enc(r['q'],a)[1] for a in r['accepted']]
        pos=[];pairs=set()
        for k,y in enumerate(g):
            i=index(tuple(p)+g[:k]);assert i>=846
            pos.append((i,0,y,1.));active.add(y)
            if k%2==0 and k+1<len(g):pos.append((i,1,g[k+1],.5));active.add(g[k+1])
        for a in alts:active.update(a)
        for n in r['negatives']:
            _,wrong=enc(r['q'],n['text']);k=next(k for k in range(min(len(g),len(wrong))) if g[k]!=wrong[k])
            if any(k<len(a) and a[:k]==g[:k] and a[k]==wrong[k] for a in alts):continue
            pairs.add((lookup[tuple(p)+g[:k]],0,g[k],wrong[k],n['error']));active.add(wrong[k])
        examples[r['id']]=(pos,sorted(pairs));posall+=pos;contrasts+=len(pairs)
    assert len(prefixes)==3428 and len(posall)==3784 and contrasts==1360
    raw=original.read_bytes();magic,v,n=struct.unpack_from('<4sII',raw);assert (magic,v,n)==(b'C3L2',53248,162)
    off=12;slots=[]
    for s in range(2):
        down=raw[off:off+40960];off+=40960;rs={}
        for _ in range(n):
            key,=struct.unpack_from('<H',raw,off);rs[key]=raw[off+2:off+132];off+=132
        slots.append((down,rs))
    active=sorted(active|set(slots[0][1]));assert len(active)==206
    expanded=out/'BASE_HEAD.bin'
    expanded.write_bytes(struct.pack('<4sII',b'C3L2',v,len(active))+b''.join(d+b''.join(struct.pack('<H',k)+r.get(k,bytes(130)) for k in active) for d,r in slots))
    assert sha(expanded)=='3262f022a6a734b5044aa441c7ff3e8cd60500441eca3ac820d2e0d1a6c99a2c'
    model=Heads(active)
    with torch.no_grad():
        for h,(down,rs) in zip(model.heads,slots):
            h.down.weight.copy_(torch.from_numpy(np.frombuffer(down,dtype='<f2').astype('f4').reshape(64,320)))
            a=np.stack([np.frombuffer(rs.get(k,bytes(130)),dtype='<f2').astype('f4') for k in active])
            h.up.weight.copy_(torch.from_numpy(a[:,:64]));h.up.bias.copy_(torch.from_numpy(a[:,64]))
    model.save(out/'ROUNDTRIP.bin');assert sha(out/'ROUNDTRIP.bin')==sha(expanded)
    exe=build_routes(out,True,independent_roles=True)
    rt=TextRuntime(exe,plans,out,{'C3_A910_ROLE_PLAN':str(role),'OMP_NUM_THREADS':'2','OMP_DYNAMIC':'FALSE'})
    # Obtain native logits on a fixed spread of old/new prefixes; select
    # positive legacy anchors and hard school targets solely from TRAIN.
    def spread(samples,n):
        return [samples[i] for i in np.linspace(0,len(samples)-1,n,dtype=int)]
    pool=spread(legacy,32)+spread(posall,32)
    pi=sorted({x[0] for x in pool});ps=[prefixes[i] for i in pi]
    scores=extract(rt,'selection',ps,tok,recipe,original,'context_scores',cp)
    native={i:r[1] for i,r in zip(pi,scores)}
    def margin(s):
        i,k,y,w=s;v=native[i][k]
        return float(v[y]-np.delete(v,y).max())
    chosen={}
    for slot in (0,1):
        for label,source,accept in [('legacy',pool[:32],lambda m:m>0),
                                     ('school',pool[32:],lambda m:m<0)]:
            candidates=[s for s in source if s[1]==slot and accept(margin(s))]
            assert candidates,(label,slot)
            chosen[label,slot]=candidates[:min(4,len(candidates))]
    selected=[s for rows in chosen.values() for s in rows]
    pi=sorted({x[0] for x in selected});ps=[prefixes[i] for i in pi]
    trace=build_trace(out);trace_path=out/'LAYER_TRACE.bin'
    env={'C3_A910_ROLE_PLAN':str(role),'OMP_NUM_THREADS':'2','OMP_DYNAMIC':'FALSE'}
    tr=TextRuntime(trace,plans,out,{**env,'C3_A1153_TRACE':str(trace_path)})
    rows=extract(tr,'gradient_trace',ps,tok,recipe,original,'context_scores',cp)
    cached=extract(rt,'gradient_cached',ps,tok,recipe,original,'context_scores',cp)
    assert all(all(np.array_equal(a,b) for a,b in zip(x,y)) for x,y in zip(rows,cached))
    boundaries={}
    with trace_path.open('rb') as f:
        for i,p in zip(pi,ps):
            t,=struct.unpack('<I',f.read(4));assert t==len(p)
            a=np.frombuffer(f.read(12*5*t*352*4),dtype='<f4').reshape(12,5,t*352)
            b=a[5,4];boundaries[i]=(torch.from_numpy(b[:t*320].copy().reshape(t,320)),
                                    torch.from_numpy(b[t*320:].copy().reshape(t,32)))
        assert not f.read(1)
    raw=plans[0].read_bytes();rec=records(raw);core=plans[1].read_bytes()
    gt_raw=plans[2].read_bytes()
    # Reproduce route_load and route_at ABI including nonzero C3R1/C3R2.
    n_gt=4*(2*32*320+24)
    assert len(gt_raw) in (n_gt,n_gt+100)
    shift=0;routes=np.zeros((11,32),dtype=np.int64)
    if len(gt_raw)>n_gt:
        header=gt_raw[n_gt:n_gt+12]
        assert header[:4] in (b'C3R1',b'C3R2') and header[4]==11
        shift=header[5]
        assert header[6:8]==bytes(2) and header[8:]==struct.pack('<I',32)
        assert (shift==0 if header[:4]==b'C3R1' else 2<=shift<=6)
        routes=np.array([(gt_raw[n_gt+12+(i>>2)]>>((i&3)*2))&3 for i in range(352)]).reshape(11,32)
    gt=f32(gt_raw[:n_gt]);legacy_raw=f32(plans[4].read_bytes())
    layers=[RoutedTail(raw,rec,core,legacy_raw,gt,l,routes[l-1],shift) for l in range(6,12)]
    # LateModel is used exclusively as frozen readout. Its unused L12
    # tail is not executed. The prefix of GT serves only its constructor.
    # All actual tail forwards use RoutedTail with the original routing.
    gt_base=out/'READOUT_GT_ABI_ONLY.bin';gt_base.write_bytes(gt_raw[:n_gt])
    late=LateModel([*plans[:2],gt_base,*plans[3:]],recipe,[],False)
    gt_base.unlink()
    route_metadata=dict(bytes=len(gt_raw),shift=shift,nonzero=int(np.count_nonzero(routes)),
        upper_nonzero=[int(np.count_nonzero(routes[l-1])) for l in range(6,12)])
    print('A1153A3_GT_ABI',json.dumps(route_metadata),flush=True)
    for p in late.parameters():p.requires_grad_(False)
    pointer=C3P4Readout(cp.read_bytes())
    native_rows=dict(zip(pi,rows))
    # Tied readout frozen; only physical FFN centers/scales and compact head
    # receive gradients. Full causal sequence recomputed from native post-NRA L6.
    def forward(i):
        h,c=boundaries[i]
        for layer in layers:h,c=layer(h,c)
        context=rms(h,late.final_norm,late.eps)
        last=context[-1:]
        second=last+F.linear(F.gelu(F.linear(F.layer_norm(last,(320,)),late.slot_down)),late.slot_up)
        q=torch.cat((last,second),0)
        base=late.base(q)
        logits=base+0 # no mutation of frozen base
        for slot in (0,1):
            z=logits[slot:slot+1].index_add(1,model.ids,model.heads[slot](q[slot:slot+1]))
            ids=torch.tensor(prefixes[i],dtype=torch.long)[None,:]
            v=pointer(z,q[slot:slot+1],context[None,:,:],ids,torch.ones_like(ids,dtype=torch.bool),slot)
            if slot==0:first=v
            else:second_score=v
        return torch.cat((first,second_score)),q,context
    report=dict(stage='A11.53a.3',checkpoint='A10.15',status='parity_check',
        training_performed=False,candidate_accepted=False,exam_accessed=False,dev_scored=False,
        gt_routes=route_metadata,sample_counts={f'{a}_{b}':len(v) for (a,b),v in chosen.items()})
    def save():
        assert all(sha(p)==h for p,h in immutable.items())
        report['immutable']=True
        (out/'REPORT.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    errors=[]
    with torch.no_grad():
        for i in pi:
            z,q,c=forward(i);nh,nz,nc=native_rows[i]
            errors.append(dict(logits=float(np.max(np.abs(z.numpy()-nz))),
                hidden=float(np.max(np.abs(q.numpy()-nh))),
                context=float(np.max(np.abs(c.numpy()-nc))),
                top1=bool(np.array_equal(z.numpy().argmax(-1),nz.argmax(-1)))))
    report['parity']={k:max(x[k] for x in errors) for k in ('logits','hidden','context')}
    report['parity']['top1_equal']=all(x['top1'] for x in errors)
    report['parity_pass']=bool(report['parity']['top1_equal'] and max(report['parity'][k] for k in ('logits','hidden','context'))<.002)
    save();print('A1153A3_PARITY',json.dumps(report),flush=True)
    assert report['parity_pass'],report
    groups={f'L{l}':[p for m in layer.ff for p in (m.centers,m.log_gain)]
            for l,layer in zip(range(7,13),layers)}
    groups.update({f'head{slot}':list(head.parameters()) for slot,head in enumerate(model.heads)})
    params=[p for g in groups.values() for p in g]
    # Gradients measured separately for new CE and legacy margin protection.
    gradients={}
    for (label,slot),ss in chosen.items():
        accum=[torch.zeros_like(p) for p in params];losses=[]
        for i,s,y,w in ss:
            z,_,_=forward(i);v=z[s];gold=v[y]
            # For legacy minimize rival minus correct logit (margin loss).
            rival=v[torch.arange(v.numel())!=y].amax()
            loss=(v.logsumexp(0)-gold) if label=='school' else (rival-gold)
            g=torch.autograd.grad(loss,params,allow_unused=True)
            for a,b in zip(accum,g):
                if b is not None:
                    assert torch.isfinite(b).all();a.add_(b.detach()/len(ss))
            losses.append(float(loss.detach()))
        gradients[label,slot]=accum
        print('A1153A3_GRADIENT',label,slot,json.dumps(losses),flush=True)
    def flat(gs,a,b):return torch.cat([x.flatten().double() for x in gs[a:b]])
    def conflict(g,h):
        ng=float(g.norm());nh=float(h.norm());dot=float(g@h)
        return dict(school_norm=ng,legacy_norm=nh,dot=dot,
            cosine=dot/(ng*nh) if ng>0 and nh>0 else None)
    off=0;report['gradients']={}
    for k,g in groups.items():
        end=off+len(g)
        report['gradients'][k]={str(slot):conflict(flat(gradients['school',slot],off,end),
            flat(gradients['legacy',slot],off,end)) for slot in (0,1)}
        off=end
    # Prove exporter is bitwise no-op before any optimization. Original
    # model not edited. Exported file is temporary, not a candidate.
    matrices=[m for layer in layers for m in layer.ff]
    ids=[i for layer in layers for i in layer.ff_ids]
    assert len(set(ids))==len(ids)==108
    for m in matrices:m.initial_codes=m.codes.clone()
    target=out/'NOOP_BANK.c3pk'
    physical=export(raw,matrices,ids,target,False)
    report['physical_noop']={'matrix_count':len(physical),'same_sha':sha(target)==sha(plans[0]),
        'same_size':target.stat().st_size==len(raw)}
    assert report['physical_noop']['same_sha'];target.unlink()
    report.update(status='completed',interpretation='local gradient evidence only; no physical update or acquisition test')
    save();print('A1153A3_SUMMARY',json.dumps(report),flush=True)

if __name__=='__main__':main()
