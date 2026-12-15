"""A11.55i: isolated compact readout intervention on the attested F55 bank.
Diagnostic candidates only, no DEV/EXAM and no promotion.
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
    out=Path('readout55i_results').resolve();out.mkdir(exist_ok=True)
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
    # Reuse the actual physical B-stage candidate, not an FP32 shadow.
    a1015_plans=list(plans)
    parent=inputs/'b54'/'DIAGNOSTIC_BANK.c3pk'
    parent_report_path=inputs/'b54'/'REPORT.json'
    parent_report=json.loads(parent_report_path.read_text())
    assert parent_report['stage']=='A11.54b' and parent_report['status']=='completed'
    assert parent_report['immutable'] and not parent_report['candidate_accepted'] and not parent_report['dev_scored'] and not parent_report['exam_accessed']
    pa=parent_report['arms']['core_only']
    assert pa['full_guard']['dual_guard_pass']
    assert sha(parent)==pa['diagnostic_sha']=='cf02ef959156a3848474d5b11658e30ffde0bdc7a9e78724cf31146b9a277acc'
    immutable[parent]=sha(parent);immutable[parent_report_path]=sha(parent_report_path)
    assert parent.stat().st_size==plans[0].stat().st_size
    b_plans=[parent,*plans[1:]]
    fparent=inputs/'f54'/'DIAGNOSTIC_BANK.c3pk'
    freport=inputs/'f54'/'REPORT.json'
    parent_report=json.loads(freport.read_text())
    assert parent_report['stage']=='A11.54f' and parent_report['status']=='completed'
    assert parent_report['immutable'] and not parent_report['candidate_accepted'] and not parent_report['dev_scored'] and not parent_report['exam_accessed']
    pa=parent_report['arms']['core_only']
    assert pa['full_guard']['dual_guard_pass']
    assert sha(fparent)==pa['diagnostic_sha']=='ebfd5d106711f96598811c172ce27e4680595531cfdde9d176ea03426ac94547'
    assert fparent.stat().st_size==parent.stat().st_size
    immutable[fparent]=sha(fparent);immutable[freport]=sha(freport)
    f_plans=[fparent,*plans[1:]]
    parent=inputs/'h54'/'DIAGNOSTIC_BANK.c3pk'
    hr=inputs/'h54'/'REPORT.json';parent_report=json.loads(hr.read_text())
    assert parent_report['stage']=='A11.54h' and parent_report['status']=='completed'
    assert parent_report['immutable'] and not parent_report['candidate_accepted']
    assert not parent_report['dev_scored'] and not parent_report['exam_accessed']
    assert parent_report['arms']['core_only']['full_guard']['dual_guard_pass']
    assert sha(parent)==parent_report['arms']['core_only']['diagnostic_sha']=='f9d31c1a914a78e9f75c9c2e686667950e41240d8c9e3b5935e14c608f4ae586'
    assert parent.stat().st_size==fparent.stat().st_size
    immutable[parent]=sha(parent);immutable[hr]=sha(hr)
    h_plans=[parent,*plans[1:]]
    plans=list(h_plans)
    jp=inputs/'joint55'/'REPORT.json';jr=json.loads(jp.read_text())
    assert jr['stage']=='A11.55b' and jr['status']=='completed' and jr['selected_arm']=='joint'
    assert jr['immutable'] and not jr['candidate_accepted'] and not jr['exam_accessed'] and not jr['dev_scored']
    assert jr['arms']['joint']['full_legacy']['pass_guard'] and jr['arms']['joint']['full_school']['pass_guard']
    assert jr['diagnostic_shas']['unchanged_H_bank']==sha(parent)
    for idx,name,digest,allowed in [
        (2,'DIAGNOSTIC_GT.bin','d7d83e9e1a30b9392c10ae3464028e4330c89754787038cc0d003c76c028de0c',range(81920,82016)),
        (6,'DIAGNOSTIC_NRA_JOINT.bin','7ac8a4b5b3261914f9d293417bf8440ccd21682bf917e7ae9b8012c8c55bf205',range(h_plans[6].stat().st_size-12,h_plans[6].stat().st_size)),
        (7,'DIAGNOSTIC_NRA_BALANCE.bin','e897355d1b71941c98fbfe2a5b4435963539f2903a186e939fd91a608d6aef06',range(4))]:
        p=inputs/'joint55'/name
        assert sha(p)==jr['diagnostic_shas'][name]==digest
        a=h_plans[idx].read_bytes();b=p.read_bytes()
        assert len(a)==len(b) and all(x==y or i in allowed for i,(x,y) in enumerate(zip(a,b)))
        immutable[p]=sha(p);plans[idx]=p
    immutable[jp]=sha(jp)
    b55_plans=list(plans)
    fd=inputs/'f55';frp=fd/'REPORT.json';fr=json.loads(frp.read_text())
    assert fr['stage']=='A11.55f' and fr['status']=='completed' and fr['immutable']
    assert not fr['candidate_accepted'] and not fr['dev_scored'] and not fr['exam_accessed']
    fa=fr['arms']['core_only'];assert fa['full_guard']['dual_guard_pass']
    parent=fd/'DIAGNOSTIC_BANK.c3pk'
    assert sha(parent)==fa['diagnostic_sha']=='efd4ab9c67d339fce5b7d1957dcecb0492dbeaf8b0d3049ac9ed9554662bdbdd'
    a=plans[0].read_bytes();b=parent.read_bytes();rr=records(a)
    assert len(a)==len(b) and rr==records(b)
    mids0=[i for l in (7,9) for i in struct.unpack_from('<34I',plans[1].read_bytes(),12+l*(34+640)*4)[16:]]
    mask=np.zeros(len(a),dtype=bool)
    for i in mids0:
        _,_,_,start,cent,scale,end=rr[i]
        assert a[start:cent]==b[start:cent]
        mask[cent:end]=True
        assert np.isfinite(np.frombuffer(b[cent:end],'<f2')).all()
    assert not np.any((np.frombuffer(a,'u1')!=np.frombuffer(b,'u1'))&~mask)
    plans[0]=parent;immutable[parent]=sha(parent);immutable[frp]=sha(frp)
    for idx,name,digest,allowed in [
        (2,'DIAGNOSTIC_GT.bin','fb4ab75508d2927df98d81da59517dc3d7b0dfbf66ad87a663d3fdfbdb52deed',range(81920,82016)),
        (6,'DIAGNOSTIC_NRA_JOINT.bin','c78742be6f219858a40105e91d33f2dc1d434a8f203b83424a1ac23b8ef00ab6',range(plans[6].stat().st_size-12,plans[6].stat().st_size)),
        (7,'DIAGNOSTIC_NRA_BALANCE.bin','652d21dbf605a1ab35be3638484ff15f2b3011e810823baf92371044707c984b',range(4))]:
        p=fd/name
        assert sha(p)==fa['diagnostic_component_shas'][name]==digest
        a=plans[idx].read_bytes();b=p.read_bytes()
        assert len(a)==len(b) and all(x==y or i in allowed for i,(x,y) in enumerate(zip(a,b)))
        immutable[p]=sha(p);plans[idx]=p
    attest=inputs/'g55'/'REPORT.json';ar=json.loads(attest.read_text())
    assert ar['stage']=='A11.55g' and ar['attestation_pass'] and ar['immutable']
    assert ar['plan_shas']==[sha(p) for p in plans]
    immutable[attest]=sha(attest)
    assert ar['weak_anchor']['index']==1141 and ar['school']['gained_indices']==[1845,2283]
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
    # Full native legacy baseline before selecting guards. Reuse original
    # eight spread anchors and add twelve smallest-slack anchors per slot.
    oldce,oldm=train_values(rt,'full_legacy_baseline',prefixes[:846],legacy,tok,recipe,original,cp)
    oldw=np.array([s[3] for s in legacy]);oldmean=float(np.average(oldce,weights=oldw))
    assert int((oldm>0).sum())==1054 and abs(oldmean-.5834334850420149)<1e-5
    initial_rt=TextRuntime(exe,a1015_plans,out,{'C3_A910_ROLE_PLAN':str(role),'OMP_NUM_THREADS':'2','OMP_DYNAMIC':'FALSE'})
    initial_ce,initial_m=train_values(initial_rt,'initial_legacy',prefixes[:846],legacy,tok,recipe,original,cp)
    assert int((initial_m>0).sum())==1049
    assert np.all(oldm[initial_m>0]>=np.minimum(initial_m[initial_m>0]*.5,.02))
    legacy_reserve=np.maximum(np.minimum(oldm*.5,.02),np.where(initial_m>0,np.minimum(initial_m*.5,.02),0.))
    # Explicitly retain newly acquired targets from the previous round.
    b_rt=TextRuntime(exe,b_plans,out,{'C3_A910_ROLE_PLAN':str(role),'OMP_NUM_THREADS':'2','OMP_DYNAMIC':'FALSE'})
    bc,bm=train_values(b_rt,'b_legacy',prefixes[:846],legacy,tok,recipe,original,cp)
    assert int((bm>0).sum())==1052
    assert np.all(oldm[bm>0]>=np.minimum(bm[bm>0]*.5,.02))
    legacy_reserve=np.maximum(legacy_reserve,np.where(bm>0,np.minimum(bm*.5,.02),0.))
    history_runtimes=[]
    for label,pp,count in [('f',f_plans,1053),('h',h_plans,1054),('b55',b55_plans,1054)]:
        rr=TextRuntime(exe,pp,out,{'C3_A910_ROLE_PLAN':str(role),'OMP_NUM_THREADS':'2','OMP_DYNAMIC':'FALSE'})
        hc,hm=train_values(rr,label+'_legacy',prefixes[:846],legacy,tok,recipe,original,cp)
        assert int((hm>0).sum())==count
        assert np.all(oldm[hm>0]>=np.minimum(hm[hm>0]*.5,.02))
        legacy_reserve=np.maximum(legacy_reserve,np.where(hm>0,np.minimum(hm*.5,.02),0.))
        history_runtimes.append((label,rr))
    new_legacy_ids=np.flatnonzero((initial_m<=0)&(oldm>0)).tolist()
    weak_indices={}
    for slot in (0,1):
        ids=[j for j,t in enumerate(legacy) if t[1]==slot and oldm[j]>0]
        ids.sort(key=lambda j:(oldm[j]-legacy_reserve[j],j))
        weak_indices[slot]=sorted(set(ids[:12])|{j for j in new_legacy_ids if legacy[j][1]==slot})
        chosen['legacy',slot]=list(dict.fromkeys([*chosen['legacy',slot],*[tuple(legacy[j]) for j in weak_indices[slot]]]))
    # Full school baseline: target near-boundary errors, not only severe CE.
    # Choose from both slots, prioritizing first token for half of targets.
    full_school=train_values(rt,'full_school_baseline',prefixes[846:],
        [(i-846,k,y,w) for i,k,y,w in posall],tok,recipe,original,cp)
    c0,m0=full_school;pw=np.array([s[3] for s in posall])
    assert int((m0>0).sum())==1186
    assert abs(float(np.average(c0,weights=pw))-8.020240756265775)<1e-5
    ci,mi=train_values(initial_rt,'initial_school',prefixes[846:],
        [(i-846,k,y,w) for i,k,y,w in posall],tok,recipe,original,cp)
    assert int((mi>0).sum())==1173
    assert np.all(m0[mi>0]>=np.minimum(mi[mi>0]*.5,.02))
    school_reserve=np.maximum(np.minimum(m0*.5,.02),np.where(mi>0,np.minimum(mi*.5,.02),0.))
    bsc,bsm=train_values(b_rt,'b_school',prefixes[846:],
        [(i-846,k,y,w) for i,k,y,w in posall],tok,recipe,original,cp)
    assert int((bsm>0).sum())==1180
    assert np.all(m0[bsm>0]>=np.minimum(bsm[bsm>0]*.5,.02))
    school_reserve=np.maximum(school_reserve,np.where(bsm>0,np.minimum(bsm*.5,.02),0.))
    for (label,rr),count in zip(history_runtimes,(1182,1183,1184)):
        hc,hm=train_values(rr,label+'_school',prefixes[846:],
            [(i-846,k,y,w) for i,k,y,w in posall],tok,recipe,original,cp)
        assert int((hm>0).sum())==count
        assert np.all(m0[hm>0]>=np.minimum(hm[hm>0]*.5,.02))
        school_reserve=np.maximum(school_reserve,np.where(hm>0,np.minimum(hm*.5,.02),0.))
    new_school_ids=np.flatnonzero((mi<=0)&(m0>0)).tolist()

    # A55h reduced the canonical error 1959 only from -.6747 to -.4886;
    # larger core steps were infeasible. Test a new causal direction:
    # two physical slot0 readout rows, keeping the whole F55 core, GT,
    # NRA3 and all slot1 parameters fixed. Any newly required rows use
    # the existing C3L2 ABI, with zero initialization and exact budget.
    focus=[1944,1957,1959,1960,1965];target=1959
    assert all(m0[j]<0 for j in focus)
    edit_ids=[52541,50583]
    assert posall[target][:3]==(2183,0,52541)
    original_ids=sorted(slots[0][1])
    assert original_ids==sorted(slots[1][1])
    ids=sorted(set(original_ids)|set(edit_ids))
    added=sorted(set(ids)-set(original_ids))
    def write_head(path,delta):
        assert delta.shape==(2,65) and np.isfinite(delta).all()
        with path.open('wb') as f:
            f.write(struct.pack('<4sII',b'C3L2',53248,len(ids)))
            for slot,(down,rs) in enumerate(slots):
                f.write(down)
                for k in ids:
                    f.write(struct.pack('<H',k))
                    a=rs.get(k,bytes(130))
                    if slot==0 and k in edit_ids:
                        x=np.frombuffer(a,'<f2').astype(np.float64)+delta[edit_ids.index(k)]
                        a=x.astype('<f2').tobytes()
                        assert np.isfinite(np.frombuffer(a,'<f2')).all()
                    f.write(a)
        assert path.stat().st_size==original.stat().st_size+264*len(added)
    zero=out/'ZERO_HEAD.bin';write_head(zero,np.zeros((2,65)))
    # Exact zero-row ABI parity on both slots for a deterministic spread.
    pp=sorted(set([posall[j][0] for j in focus]+list(range(0,len(prefixes),97))))
    za=extract(rt,'zero_original',[prefixes[i] for i in pp],tok,recipe,original,'context_scores',cp)
    zb=extract(rt,'zero_extended',[prefixes[i] for i in pp],tok,recipe,zero,'context_scores',cp)
    assert all(all(np.array_equal(a,b) for a,b in zip(x,y)) for x,y in zip(za,zb))
    gt_base=out/'READOUT_GT_ABI_ONLY.bin'
    gt_base.write_bytes(plans[2].read_bytes()[:81920+96])
    late=LateModel([*plans[:2],gt_base,*plans[3:]],recipe,[],False)
    gt_base.unlink()
    for p in (*late.parameters(),*model.parameters()):p.requires_grad_(False)
    pointer=C3P4Readout(cp.read_bytes())
    # With all causal states frozen, the exact C3P4 context branch is
    # differentiable analytically: dz_i/ds_r =
    # alpha_i * 1(i=r) + (1-alpha_i)*softmax(pre)_r.
    # This is not a surrogate model or a changed inference runtime.
    # Compute full-vocabulary parity for every TRAIN/REPLAY slot0 prefix.
    samples=legacy+posall
    margins=np.r_[oldm,m0];reserves=np.r_[legacy_reserve,school_reserve]
    weights=np.array([t[3] for t in samples])
    by_prefix={}
    for j,(i,k,y,w) in enumerate(samples):
        if k==0:by_prefix.setdefault(i,[]).append(j)
    ix=sorted(by_prefix);vocab=53248
    ce_grad=np.zeros((2,130));guard_rows=[];guard_rhs=[]
    focus_rows={};focus_gaps={};parity=0.;top1=True;fd_error=None
    native_margin_error=0.;native_ce_error=0.
    with torch.no_grad():
        for start in range(0,len(ix),64):
            batch=ix[start:start+64]
            rows=extract(rt,'readout_full_'+str(start),[prefixes[i] for i in batch],tok,recipe,original,'context_scores',cp)
            hs=torch.from_numpy(np.stack([row[0][0] for row in rows]))
            feature=F.gelu(model.heads[0].down(F.layer_norm(hs,(320,))))
            pres=late.base(hs).index_add(1,model.ids,model.heads[0].up(feature))
            for b,(i,row) in enumerate(zip(batch,rows)):
                pre=pres[b:b+1]
                h=hs[b:b+1]
                context=torch.from_numpy(row[2].copy())[None,:,:]
                ip=torch.tensor(prefixes[i],dtype=torch.long)[None,:]
                valid=torch.ones_like(ip,dtype=torch.bool)
                post=pointer(pre,h,context,ip,valid,0)[0].numpy().astype(np.float64)
                native=row[1][0].astype(np.float64)
                parity=max(parity,float(np.max(np.abs(post-native))))
                top1=top1 and int(post.argmax())==int(native.argmax())
                p=pre[0].numpy().astype(np.float64)
                alpha=np.clip(np.exp(p-post),0.,1.)
                q=np.exp(p-np.logaddexp.reduce(p))
                final_q=np.exp(post-np.logaddexp.reduce(post))
                feat=np.r_[feature[b].numpy().astype(np.float64),1.]
                # Two row derivatives before multiplication by 65 features.
                D=(1-alpha[:,None])*q[edit_ids][None,:]
                for r,t in enumerate(edit_ids):D[t,r]+=alpha[t]
                ceD=final_q@D
                if i==2183:
                    eps=.001
                    pert=pre.clone();pert[0,edit_ids[0]]+=eps
                    perturbed=pointer(pert,h,context,ip,valid,0)[0].numpy()
                    fd_error=float(np.max(np.abs((perturbed-post)/eps-D[:,0])))
                    # FP32 finite differences are noisy; full parity and
                    # native candidate evaluation remain mandatory.
                    assert fd_error<.04
                for j in by_prefix[i]:
                    _,_,y,w=samples[j];wrong=post.copy();wrong[y]=-np.inf
                    rivals=np.argsort(-wrong,kind='stable')[:16]
                    gap=post[y]-post[rivals]
                    native_margin_error=max(native_margin_error,abs(float(gap.min())-float(margins[j])))
                    ce=float(np.logaddexp.reduce(post)-post[y])
                    exact_ce=oldce[j] if j<len(legacy) else c0[j-len(legacy)]
                    native_ce_error=max(native_ce_error,abs(ce-float(exact_ce)))
                    ce_grad[int(j>=len(legacy))]+=w*((ceD-D[y])[:,None]*feat[None,:]).ravel()
                    J=((D[y]-D[rivals])[:,:,None]*feat[None,None,:]).reshape(16,130)
                    if margins[j]>0:
                        # Account for differential reconstruction/rounding
                        # by using actual native reserves and a local buffer.
                        slack=max(0.,float(margins[j]-reserves[j]))
                        buffer=min(.001,slack*.5)
                        # Align shadow gaps to the exact native margin.
                        gap+=float(margins[j])-float(gap.min())
                        guard_rows.append(-J)
                        guard_rhs.append(gap-reserves[j]-buffer)
                    if j>=len(legacy) and j-len(legacy) in focus:
                        jj=j-len(legacy);gap+=float(margins[j])-float(gap.min())
                        focus_rows[jj]=J;focus_gaps[jj]=gap
            print('A1155I_PARITY_PROGRESS',start+len(batch),len(ix),parity,flush=True)
    assert parity<.002 and top1 and native_margin_error<.002 and native_ce_error<.002
    assert fd_error is not None and set(focus_rows)==set(focus)
    ce_grad[0]/=oldw.sum();ce_grad[1]/=pw.sum()
    G=np.concatenate(guard_rows);gr=np.concatenate(guard_rhs)
    assert np.isfinite(G).all() and np.isfinite(gr).all()
    assert np.all(gr>=-1e-8)
    # Maximize the weakest of the nearest canonical target's 16 gaps.
    # Keep all other four canonical margins nondecreasing, all protected
    # slot0 margins above cumulative reserve, and both weighted CE
    # directional derivatives nonpositive. Slot1 is physically unchanged.
    from scipy.optimize import linprog
    A=[np.c_[G,np.zeros(len(G))],np.c_[ce_grad,np.zeros(2)]]
    rhs=[gr,np.zeros(2)]
    for j in focus:
        J=focus_rows[j];gap=focus_gaps[j]
        if j==target:
            A.append(np.c_[-J,np.ones(16)]);rhs.append(gap)
        else:
            A.append(np.c_[-J,np.zeros(16)]);rhs.append(gap-m0[j])
    A=np.vstack(A);rhs=np.concatenate(rhs)
    objective=np.r_[.02*(ce_grad[0]+ce_grad[1]),-1.]
    report=dict(stage='A11.55i',status='screening',training_performed=True,
        candidate_accepted=False,dev_scored=False,exam_accessed=False,
        frozen_plan_shas=[sha(p) for p in plans],edited_slot=0,edited_rows=edit_ids,
        added_rows=added,added_bytes=264*len(added),head_down_frozen=True,
        zero_head_native_parity=True,full_slot0_parity=parity,top1_equal=top1,
        finite_difference_error=fd_error,native_margin_error=native_margin_error,
        native_ce_error=native_ce_error,protected_gap_constraints=len(G),
        focus_indices=focus,trials=[])
    def save():
        assert all(sha(p)==h for p,h in immutable.items())
        report['immutable']=True
        (out/'REPORT.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    save()
    print('A1155I_PARITY',json.dumps(report),flush=True)
    denom=json.loads((inputs/'vocab'/'VOCAB_REPORT.json').read_text())['fixed_denominator']
    def bpp(hp):return 8*sum(p.stat().st_size for p in [*plans,role,cp,recipe,tok,exe,hp])/denom
    candidates=[]
    for radius in (.002,.005,.01,.02,.05,.10):
        fit=linprog(objective,A_ub=A,b_ub=rhs,bounds=[(-radius,radius)]*130+[(None,None)],method='highs')
        row=dict(radius=radius,feasible=bool(fit.success))
        report['trials'].append(row)
        if fit.success:
            hp=out/('HEAD_'+str(radius)+'.bin');write_head(hp,fit.x[:130].reshape(2,65))
            assert bpp(hp)<=.7
            row.update(predicted_target_margin=float(fit.x[-1]),head_sha=sha(hp),bpp=bpp(hp))
            candidates.append((float(fit.x[-1]),hp,row))
        save();print('A1155I_LP',json.dumps(row),flush=True)
    # Actual native full-vocabulary evaluation is the only acceptance test.
    # Evaluate from highest predicted margin, with no change to guard
    # thresholds and no use of DEV or EXAM.
    candidates.sort(key=lambda t:t[0],reverse=True)
    chosen_candidate=None;seen=set()
    for pred,hp,row in candidates:
        if sha(hp) in seen:continue
        seen.add(sha(hp))
        lc,lm=train_values(rt,'i_legacy_'+str(row['radius']),prefixes[:846],legacy,tok,recipe,hp,cp)
        sc,sm=train_values(rt,'i_school_'+str(row['radius']),prefixes[846:],[(i-846,k,y,w) for i,k,y,w in posall],tok,recipe,hp,cp)
        def guard(c,m,bc,bm,r,w):
            k=bm>0
            return dict(correct=int((m>0).sum()),gained=int(((bm<=0)&(m>0)).sum()),
                lost=int((m[k]<=0).sum()),reserve_fail=int((m[k]<r[k]).sum()),
                ce=float(np.average(c,weights=w)),parent_ce=float(np.average(bc,weights=w)))
        lg=guard(lc,lm,oldce,oldm,legacy_reserve,oldw)
        sg=guard(sc,sm,c0,m0,school_reserve,pw)
        # A slot0-only edit may not alter any slot1 output.
        slot1l=np.array([t[1]==1 for t in legacy]);slot1s=np.array([t[1]==1 for t in posall])
        assert np.array_equal(lm[slot1l],oldm[slot1l]) and np.array_equal(sm[slot1s],m0[slot1s])
        safe=all(v['lost']==0 and v['reserve_fail']==0 and v['ce']<=v['parent_ce']+1e-8 for v in (lg,sg))
        row.update(legacy=lg,school=sg,focus_margins={str(j):float(sm[j]) for j in focus},
            focus_gain=[j for j in focus if sm[j]>0],weak_margin=float(lm[1141]),
            full_guard=bool(safe),slot1_unchanged=True)
        save();print('A1155I_FULL',json.dumps(row),flush=True)
        if safe and sm[target]>0 and all(sm[j]>=m0[j] for j in focus):
            chosen_candidate=(hp,row);break
    if chosen_candidate:
        import shutil
        hp,row=chosen_candidate
        dest=out/'DIAGNOSTIC_HEAD.bin';shutil.copyfile(hp,dest)
        report.update(diagnostic_sha=sha(dest),selected=row,bpp=bpp(dest),status='diagnostic_only')
        chosen_ids=set(parent_report['selected_sequences'])
        diagnostic_ids=set(parent_report['diagnostic_ids'])
        report['generation']={}
        for scope,group in [('selected',[r for r in train if r['id'] in chosen_ids]),('unselected',[r for r in train if r['id'] in diagnostic_ids])]:
            genrows=[dict(r,task='school_L2') for r in group]
            report['generation'][scope]={}
            for mode in ('sequential','parallel'):
                report['generation'][scope][mode]={}
                for label,hpath in [('baseline',original),('candidate',dest)]:
                    result,stats=rt.generate(scope+'_'+mode+'_'+label,genrows,tok,recipe,hpath,hf,backend,mode,cp)
                    report['generation'][scope][mode][label]=dict(exact=sum(bool(g['EOS'] and g['answer'] in r['accepted']) for g,r in zip(result,genrows)),total=len(result),stats=stats,rows=result)
                    save()
    else:report['status']='rejected'
    report['completed']=True
    save();print('A1155I_SUMMARY',json.dumps(report),flush=True)

if __name__=='__main__':main()
