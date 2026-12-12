"""A11.55h.1: exact H55 intermediate reproduction and full native acceptance.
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
    out=Path('h55_acceptance_results').resolve();out.mkdir(exist_ok=True)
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
    # User explicitly chose the locally safe H55 intermediate even
    # without a new canonical top1. Reproduce the exact trial, not a
    # different optimized candidate, and verify all native guards first.
    hp_report=inputs/'h55'/'REPORT.json'
    hr=json.loads(hp_report.read_text())
    assert hr['stage']=='A11.55h' and hr['status']=='completed' and hr['immutable']
    assert not hr['candidate_accepted'] and not hr['dev_scored'] and not hr['exam_accessed']
    assert hr['arms']['core_only']['status']=='no_screened_candidate'
    htrial=next(t for t in hr['arms']['core_only']['trials'] if t['step']==.30)
    repair=next(t for t in htrial['repairs'] if t['radius']==.02)
    assert htrial['bank_sha']=='2d273a59965580ae5a77d99a452bc0c2c4aa8a33f8572481baeb8aa0a2f187b0'
    assert repair['component_shas']=={'2':'c619027ed6d574f83a1f58da3b1f2f7da94c142543d9fc5e36cd86e0dc21e420','6':'74a4580f0c76a75067ce7349573623fa9164dfda8f84d5581d027b089607ad03','7':'a4087051ae546c0a53399e4ad463243fb6082f9790cf786dd2f0fcfd27bd6e5e'}
    assert repair['guard_fail']==0 and repair['school_gain']==0 and repair['weak_margin']>=.025
    immutable[hp_report]=sha(hp_report)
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
    # Oracle diagnostic: correct first one or two tokens do not recover
    # a complete canonical continuation. Optimize every erroneous token
    # in small paired complete sequences, not only their initial tokens.
    target_index={(i,k,y):j for j,(i,k,y,w) in enumerate(posall)}
    pairs={}
    for r in train:
        if r['level']==2:
            key=tuple(r['roles'][x] for x in ('subject','action','object'))
            pairs.setdefault(key,[]).append(r)
    assert len(pairs)==132 and all(len(v)==2 for v in pairs.values())
    def row_indices(r):
        p,g=enc(r['q'],r['answer'])
        return [target_index[lookup[tuple(p)+g[:k]],0,y] for k,y in enumerate(g)]
    def difficulty(rows):
        ids=[j for r in rows for j in row_indices(r)]
        bad=[j for j in ids if m0[j]<=0]
        return (sum(max(0.,-float(m0[j])) for j in bad),len(bad),rows[0]['id'])
    ranked=sorted(pairs.values(),key=difficulty)
    # Keep the six original targets fixed; focus the new gradient on
    # the easiest remaining semantic pair rather than diluting the update.
    previous_ids=set(parent_report['selected_sequences'])
    selected_rows=[r for r in train if r['id'] in previous_ids]
    assert len(selected_rows)==6
    focused=min([v for v in pairs.values() if all(r['id'] in previous_ids for r in v)],key=difficulty)
    focus_ids={r['id'] for r in focused}
    chosen.pop(('school',0));chosen.pop(('school',1))
    chosen['school',0]=[]
    selected_new=[];selected_school_guard={}
    extra_guard=set(new_school_ids)|{1050}
    sequence_ids={}
    for r in selected_rows:
        ids=row_indices(r);sequence_ids[r['id']]=ids
        for j in ids:
            if m0[j]<=0 and r['id'] in focus_ids:
                selected_new.append(j)
                chosen['school',0].append(posall[j])
            elif m0[j]>0:extra_guard.add(j)
    # A55g measured the five canonical errors. Prioritize the nearest
    # genuine sequence boundary (1959, "альчик" versus "ама"), not
    # unrelated near-boundary tokens. All four other errors remain in
    # the multi-rival constraints as non-regression objectives.
    focus_target_indices=list(selected_new)
    assert set(focus_target_indices)=={1944,1957,1959,1960,1965}
    assert int(max(selected_new,key=lambda j:m0[j]))==1959
    acquisition_indices={1959}
    target_priorities=[12. if j==1959 else 1. for j in selected_new]
    for slot in (0,1):
        good=[j for j,t in enumerate(posall) if t[1]==slot and m0[j]>0]
        good.sort(key=lambda j:(m0[j]-school_reserve[j],j))
        ids=sorted(set(good[:12])|{j for j in extra_guard if posall[j][1]==slot})
        selected_school_guard[slot]=ids
        chosen['school_guard',slot]=[posall[j] for j in ids]
    # Held-back matched templates with other compositions, from TRAIN only.
    diagnostic_rows=[r for r in train if r['id'] in set(parent_report['diagnostic_ids'])]
    assert len(diagnostic_rows)==24
    # C-stage candidates passed all legacy margins but failed aggregate CE.
    # Deterministic weighted replay sample, separate from margin anchors.
    replay_ids=list(range(len(legacy)))
    replay_samples=[legacy[j] for j in replay_ids]
    selected=[s for rows in chosen.values() for s in rows]+replay_samples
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
    print('A1155H_ACCEPT_GT_ABI',json.dumps(route_metadata),flush=True)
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
    report=dict(stage='A11.55h.1',checkpoint='A10.15',status='parity_check',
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
    save();print('A1155H_ACCEPT_PARITY',json.dumps(report),flush=True)
    assert report['parity_pass'],report
    # A11.53a.3: L8/L10 were the strongest aligned groups across both
    # slots. This is a deliberately small pilot, not a global layer ranking.
    groups={'core':[p for l in (8,10) for m in layers[l-7].ff
                    for p in (m.centers,m.log_gain)],
            'head':list(model.parameters())}
    matrices=[m for l in (8,10) for m in layers[l-7].ff]
    mids=[i for l in (8,10) for i in layers[l-7].ff_ids]
    assert len(set(mids))==len(mids)==36
    for m in matrices:m.initial_codes=m.codes.clone()
    params=groups['core']+groups['head'];cut=len(groups['core'])
    sizes=[p.numel() for p in params]
    offsets=np.cumsum([0]+sizes).tolist()
    basevec=torch.cat([p.detach().flatten().double() for p in params])
    @torch.no_grad()
    def assign(v):
        for p,a,b in zip(params,offsets,offsets[1:]):p.copy_(v[a:b].reshape_as(p))
    def grad(loss):
        gs=torch.autograd.grad(loss,params,allow_unused=True)
        return torch.cat([(torch.zeros_like(p) if g is None else g).detach().flatten().double()
            for p,g in zip(params,gs)])
    school_samples=[s for (label,slot),ss in chosen.items() if label=='school' for s in ss]
    anchors=[s for (label,slot),ss in chosen.items() if label in ('legacy','school_guard') for s in ss]
    # At sampled school prefixes, use validated contrast pairs only.
    # (Canonical and accepted alternatives were screened during corpus construction.)
    pairmap={}
    for pos,pairs in examples.values():
        for i,k,y,bad,tag in pairs:pairmap.setdefault((i,k,y),set()).add(bad)
    gs=[];guards=[];contrast_count=0
    for i,k,y,w in school_samples:
        z,_,_=forward(i);v=z[k];gold=v[y]
        rival=v[torch.arange(v.numel())!=y].amax()
        loss=F.softplus(.1+rival-gold)+.1*(v.logsumexp(0)-gold)
        negatives=sorted(pairmap.get((i,k,y),()))
        if negatives:
            loss=loss+.25*F.softplus(v[negatives]-gold).mean()
            contrast_count+=len(negatives)
        vgrad=grad(loss)
        # Equalize examples rather than letting one very large gradient dominate.
        gs.append(vgrad/max(float(vgrad[:offsets[cut]].norm()),1e-12))
    for i,k,y,w in anchors:
        z,_,_=forward(i);v=z[k]
        guards.append(grad(v[torch.arange(v.numel())!=y].amax()-v[y]))
    assert school_samples==[posall[j] for j in selected_new]
    priorities=torch.tensor(target_priorities,dtype=torch.float64)
    g=(torch.stack(gs)*priorities[:,None]).sum(0)/priorities.sum()
    ce_grad=torch.zeros_like(g)
    for j,(i,k,y,w) in enumerate(replay_samples):
        z,_,_=forward(i);v=z[k]
        ce_grad+=grad(w*(v.logsumexp(0)-v[y]))
        if j%128==0:print('A1155H_ACCEPT_CE_PROGRESS',j,len(replay_samples),flush=True)
    ce_grad/=sum(t[3] for t in replay_samples)
    # Force descent on replay CE with a small negative directional target
    # by blending the normalized replay objective with the school objective.
    core_end=offsets[cut]
    ce_unit=ce_grad/max(float(ce_grad[:core_end].norm()),1e-12)
    # Deliberately reinforce the almost saturated inherited anchor.
    # This is a new learning objective, not a relaxation of protection.
    weak=tuple(legacy[1141]);assert weak[:3]==(781,1,49273)
    weak_id=anchors.index(weak)
    wg=guards[weak_id]
    weak_unit=wg/max(float(wg[:core_end].norm()),1e-12)
    g=g+.35*float(g[:core_end].norm())*ce_unit+.70*float(g[:core_end].norm())*weak_unit
    guards.append(ce_grad)
    report['replay_ce_sample_ids']=replay_ids
    assert torch.isfinite(g).all() and all(torch.isfinite(a).all() for a in guards)
    # Exact native baseline metrics; same original physical bank and head.
    def native_metrics(runtime,hp,ss,name):
        ix=sorted({x[0] for x in ss});lookup={i:j for j,i in enumerate(ix)}
        return train_values(runtime,name,[prefixes[i] for i in ix],
            [(lookup[i],k,y,w) for i,k,y,w in ss],tok,recipe,hp,cp)
    sc0,sm0=native_metrics(rt,original,school_samples,'pilot_school_baseline')
    ac0,am0=native_metrics(rt,original,anchors,'pilot_anchor_baseline')
    assert np.all(am0>0)
    legacy_index={tuple(t):j for j,t in enumerate(legacy)}
    school_index={tuple(t):j for j,t in enumerate(posall)}
    reserve=np.array([legacy_reserve[legacy_index[tuple(t)]] if t[0]<846 else school_reserve[school_index[tuple(t)]] for t in anchors])
    assert np.all(am0>=reserve)
    denom=json.loads((inputs/'vocab'/'VOCAB_REPORT.json').read_text())['fixed_denominator']
    report.update(status='pilot',training_performed=True,design='user-authorized intermediate H55 with exact serialized reproduction and full six-generation retention',
        core_layers=[8,10],focus_target_indices=focus_target_indices,acquisition_indices=sorted(acquisition_indices),target_priorities=target_priorities,target_parent_margins=[float(m0[j]) for j in selected_new],parent_sha=sha(parent),fixed_component_shas=fa['diagnostic_component_shas'],focus_ids=sorted(focus_ids),new_legacy_ids=new_legacy_ids,new_school_ids=new_school_ids,selected_sequences=sequence_ids,diagnostic_ids=[r['id'] for r in diagnostic_rows],weak_legacy_indices=weak_indices,new_indices=selected_new,school_guard_indices=selected_school_guard,contrasts=contrast_count,school_samples=len(school_samples),
        guard_samples=len(anchors),baseline=dict(legacy_correct=1054,legacy_ce=oldmean,
        pilot_school_correct=int((sm0>0).sum()),pilot_school_ce=float(sc0.mean())),
        arms={})
    save()
    # Full-school comparison baseline from the previously verified immutable
    # A11.53a.1 run; recompute before scoring any full-guard-passing trial.
    def physical_counts(bank):
        buf=bank.read_bytes();c=0;z=0
        for i in mids:
            _,_,_,start,cent,scale,end=rec[i]
            assert raw[start:cent]==buf[start:cent]
            c+=int(np.count_nonzero(np.frombuffer(raw[cent:scale],'<u2')!=np.frombuffer(buf[cent:scale],'<u2')))
            z+=int(np.count_nonzero(np.frombuffer(raw[scale:end],'<u2')!=np.frombuffer(buf[scale:end],'<u2')))
        return c,z
    for arm in ('core_only',):
        enabled=torch.ones_like(g,dtype=torch.bool)
        if arm=='head_only':enabled[:offsets[cut]]=False
        if arm=='core_only':enabled[offsets[cut]:]=False
        # Dual of projection onto intersection of halfspaces.
        # Row normalization prevents a large gradient norm from dominating.
        from scipy.optimize import nnls
        constraints=[a*enabled for a in guards]
        nonzero=[a/a.norm() for a in constraints if float(a.norm())>1e-12]
        unconstrained=(-g*enabled).numpy()
        if nonzero:
            A=torch.stack(nonzero).numpy()
            lam,residual=nnls(A.T.copy(order='F'),unconstrained,maxiter=3000)
            direction=torch.from_numpy(unconstrained-A.T@lam)
            normalized_violation=float(np.max(A@direction.numpy()))
        else:
            direction=torch.from_numpy(unconstrained.copy());normalized_violation=0.
        norm=float(direction.norm())
        entry=dict(projected_norm=norm,school_directional_derivative=float(g@direction),
            max_guard_directional_derivative=max(float(a@direction) for a in constraints),
            normalized_guard_violation=normalized_violation,trials=[],status='screening')
        report['arms'][arm]=entry
        if norm<=1e-12 or float(g@direction)>=0 or normalized_violation>1e-7:
            entry['status']='no_descent_direction';save();continue
        entry['replay_ce_directional_derivative']=float(ce_grad@direction)
        if float(ce_grad@direction)>=-1e-8:
            entry['status']='no_strict_ce_descent';save();continue
        direction/=norm
        shortlist=[]
        # Reproduce the failed B3 trials from identical source weights.
        # Then correct the actual native margin deficits, not just the
        # continuous projected direction. Retain the strongest verified
        # repair, never relax the fixed reserve.
        Araw=torch.stack(constraints[:-1])
        norms=Araw.norm(dim=1)
        assert bool((norms>0).all())
        An=Araw/norms[:,None]
        replay_base,_=native_metrics(rt,original,replay_samples,'full_replay_ce_baseline')
        replay_w=np.array([t[3] for t in replay_samples])
        assert abs(float(np.average(replay_base,weights=replay_w))-oldmean)<1e-8
        # A55c repeatedly failed at prefix 781/slot1 with an almost
        # saturated inherited reserve. Correct jointly in the actual native
        # physical core trial, not only in the differentiable core shadow.
        from scipy.optimize import linprog
        controls=[(2,(20480+l)*4) for l in range(12)]
        controls += [(2,(20492+l)*4) for l in range(1,12)]
        controls += [(6,plans[6].stat().st_size-12+4*j) for j in range(3)]
        controls += [(7,0)]
        assert len(controls)==27
        assert plans[2].stat().st_size==82116 and plans[7].stat().st_size==4
        def control_plans(base,delta,tag):
            ps=list(base)
            for idx in (2,6,7):
                original_bytes=base[idx].read_bytes();buf=bytearray(original_bytes)
                allowed=set()
                for j,(k,off) in enumerate(controls):
                    if k!=idx:continue
                    x=struct.unpack_from('<f',buf,off)[0]
                    struct.pack_into('<f',buf,off,x+float(delta[j]))
                    allowed.update(range(off,off+4))
                assert len(buf)==len(original_bytes)
                assert all(a==b or i in allowed for i,(a,b) in enumerate(zip(original_bytes,buf)))
                if buf!=original_bytes:
                    p=out/(tag+f'_p{idx}.bin');p.write_bytes(buf);ps[idx]=p
            return ps
        samples=anchors+school_samples
        n=len(anchors);nt=len(samples)
        # Native margins are minima of gold-minus-rival logit gaps.
        # A central derivative of the minimum can be misleading when
        # rivals exchange rank. Explicitly constrain the top 16 rivals
        # individually and validate all vocabulary entries in execution.
        ix=sorted({t[0] for t in samples});idxmap={i:j for j,i in enumerate(ix)}
        gold=np.asarray([t[2] for t in samples],dtype=np.int64)
        def logits(ps,label):
            runtime=TextRuntime(exe,ps,out,env)
            rows=extract(runtime,label,[prefixes[i] for i in ix],tok,recipe,original,'context_scores',cp)
            z=np.stack([rows[idxmap[i]][1][k] for i,k,y,w in samples]).astype(np.float64)
            assert z.shape==(nt,53248) and np.isfinite(z).all()
            return z
        ii=np.arange(nt)
        def metrics(z):
            g=z[ii,gold]
            ce=np.logaddexp.reduce(z,axis=1)-g
            wrong=z.copy();wrong[ii,gold]=-np.inf
            rivals=wrong.argmax(1)
            return ce,g-wrong[ii,rivals],rivals
        for step in (.30,):
            assign(basevec+step*direction)
            tag=f'{arm}_{step:g}'
            bp=out/(tag+'.c3pk');hp=original
            export(raw,matrices,mids,bp,False)
            c,z=physical_counts(bp)
            assert sha(bp)==htrial['bank_sha'], 'H55 physical reproduction mismatch'
            base=[bp,*plans[1:]]
            bpp=8*sum(p.stat().st_size for p in [*base,role,cp,recipe,tok,exe,hp])/denom
            assert bpp<=.7 and bp.stat().st_size==len(raw)
            zz=logits(base,tag+'_uncorrected');ce0,ma0,r0=metrics(zz)
            check_ce,check_ma=native_metrics(TextRuntime(exe,base,out,env),hp,samples,tag+'_parity')
            assert np.allclose(check_ma,ma0,atol=.002,rtol=0) and np.allclose(check_ce,ce0,atol=.002,rtol=0)
            wrong=zz.copy();wrong[ii,gold]=-np.inf
            rival_ids=np.argsort(-wrong,axis=1,kind='stable')[:,:16]
            assert np.all(rival_ids[:,0]==r0)
            def gaps(z):
                return z[ii,gold][:,None]-z[ii[:,None],rival_ids]
            gap0=gaps(zz)
            row=dict(step=step,bpp=bpp,center_edits=c,scale_edits=z,bank_sha=sha(bp),
                initial_guard_fail=int((ma0[:n]<reserve).sum()),initial_school_ce=float(ce0[n:].mean()),
                initial_school_gains=int(((sm0<=0)&(ma0[n:]>0)).sum()),
                repairs=[],jacobian=[],rival_ids=rival_ids.tolist(),
                base_gaps=gap0.tolist(),base_margins=ma0.tolist())
            entry['trials'].append(row);save()
            print('A1155H_ACCEPT_CORE',json.dumps({k:v for k,v in row.items() if k not in ('repairs','jacobian','rival_ids','base_gaps','base_margins')}),flush=True)
            eps=.002;J=[];C=[];JM=[];switches=0
            for j in range(len(controls)):
                delta=np.zeros(len(controls));delta[j]=eps
                plus=control_plans(base,delta,tag+f'_j{j}_plus')
                minus=control_plans(base,-delta,tag+f'_j{j}_minus')
                zp=logits(plus,tag+f'_j{j}_plus');zm=logits(minus,tag+f'_j{j}_minus')
                cpv,mp,rp=metrics(zp);cmv,mm,rm=metrics(zm)
                idx,off=controls[j]
                xp=struct.unpack_from('<f',plus[idx].read_bytes(),off)[0]
                xm=struct.unpack_from('<f',minus[idx].read_bytes(),off)[0]
                assert xp>xm
                gp,gm=gaps(zp),gaps(zm)
                J.append((gp-gm)/(xp-xm));C.append((cpv-cmv)/(xp-xm));JM.append((mp-mm)/(xp-xm))
                sw=int(((rp!=r0)|(rm!=r0)).sum());switches+=sw
                row['jacobian'].append(dict(control=j,rival_switches=sw,
                    outside_top16=int((~(rival_ids==rp[:,None]).any(1)).sum()+(~(rival_ids==rm[:,None]).any(1)).sum()),
                    max_gap_asymmetry=float(np.max(np.abs(gp+gm-2*gap0))),
                    max_margin_asymmetry=float(np.max(np.abs(mp+mm-2*ma0)))))
                save();print('A1155H_ACCEPT_JACOBIAN',step,j,json.dumps(row['jacobian'][-1]),flush=True)
            J=np.stack(J,axis=2);C=np.stack(C,axis=1);JM=np.stack(JM,axis=1)
            assert J.shape==(nt,16,27) and np.isfinite(J).all() and np.isfinite(C).all()
            row['rival_switches']=switches
            row['gap_jacobian']=J.tolist();row['ce_jacobian']=C.tolist()
            scale=np.minimum(.5,1/np.maximum(1.,np.max(np.abs(J),axis=(0,1))))
            # Tighten the local planning buffer for nonlinear error;
            # native full reserves themselves remain exactly unchanged.
            buffer=np.minimum(.001,np.maximum(am0-reserve,0.)*.5)
            target_scale=np.maximum(.05,-sm0)
            # Require extra safety headroom on the recurrent blocker.
            # Original cumulative reserves remain mandatory everywhere.
            planned_reserve=reserve.copy()
            planned_reserve[weak_id]=max(planned_reserve[weak_id],.025)
            ga=(-J[:n]*scale).reshape(n*16,27)
            ta=(-J[n:]*scale/target_scale[:,None,None]).reshape(-1,27)
            A=np.vstack([np.c_[ga,np.zeros(n*16)],
                np.c_[ta,np.ones(len(school_samples)*16)],
                np.r_[C[n:].mean(0)*scale,0.][None,:]])
            rhs=np.r_[(gap0[:n]-planned_reserve[:,None]-buffer[:,None]).ravel(),
                ((gap0[n:]-sm0[:,None])/target_scale[:,None]).ravel(),
                float(sc0.mean()-ce0[n:].mean())]
            # Keep all normalized target margins non-decreasing and
            # emphasize actual boundary crossing through the CE gradients
            # of the highest priority near-boundary positions.
            priority=np.asarray(target_priorities,dtype=np.float64)
            objective=np.r_[.30*np.average(C[n:],axis=0,weights=priority)*scale,-1.]
            for radius in (.02,):
                fit=linprog(objective,A_ub=A,b_ub=rhs,bounds=[(-radius,radius)]*27+[(None,None)],method='highs')
                if not fit.success:
                    row['repairs'].append(dict(radius=radius,status='infeasible',message=fit.message));save();continue
                # Independently recompute the LP; use the archived H55
                # physical delta to reproduce its precise serialized bytes.
                row['recomputed_delta']= (fit.x[:27]*scale).tolist()
                delta=np.asarray(repair['delta'],dtype=np.float64)
                assert delta.shape==(27,) and np.isfinite(delta).all()
                ps=control_plans(base,delta,tag+'_joint_'+str(radius))
                assert {str(i):sha(ps[i]) for i in (2,6,7)}==repair['component_shas']
                zv=logits(ps,tag+'_joint_'+str(radius));cv,mv,rv=metrics(zv)
                assert np.allclose(mv[n:],repair['target_margins'],atol=.002,rtol=0)
                assert abs(float(mv[weak_id])-repair['weak_margin'])<.002
                # Preserve the precisely reproduced trial separately from
                # any accepted checkpoint, including on guard failure.
                import shutil
                shutil.copyfile(bp,out/'REPRODUCED_BANK.c3pk')
                for idx,name in [(2,'REPRODUCED_GT.bin'),(6,'REPRODUCED_NRA_JOINT.bin'),(7,'REPRODUCED_NRA_BALANCE.bin')]:
                    shutil.copyfile(ps[idx],out/name)
                report['reproduced_shas']={p.name:sha(p) for p in sorted(out.glob('REPRODUCED_*'))}
                report['reproduced_trial_only']=True
                save()
                prediction=(gap0+J@delta).min(1)
                failures=np.flatnonzero(mv[:n]<reserve)
                gain=int(((sm0<=0)&(mv[n:]>0)).sum())
                res=dict(radius=radius,delta=delta.tolist(),guard_fail=int(len(failures)),
                    failed_anchors=[dict(index=int(j),prefix=int(anchors[j][0]),slot=int(anchors[j][1]),target=int(anchors[j][2]),rival_before=int(r0[j]),rival_after=int(rv[j]),margin=float(mv[j]),reserve=float(reserve[j]),predicted=float(prediction[j])) for j in failures],
                    school_gain=gain,school_ce=float(cv[n:].mean()),target_margins=mv[n:].tolist(),weak_margin=float(mv[weak_id]),
                    min_normalized_target_progress=float(np.min((mv[n:]-sm0)/target_scale)),
                    min_slack=float(np.min(mv[:n]-reserve)),predicted_min_progress=float(fit.x[-1]),
                    max_prediction_error=float(np.max(np.abs(mv-prediction))),
                    old_margin_model_error=float(np.max(np.abs(mv-ma0-JM@delta))),
                    max_fixed_gap_prediction_error=float(np.max(np.abs(gaps(zv)-gap0-J@delta))),
                    rival_switches=int((rv!=r0).sum()),
                    outside_top16=int((~(rival_ids==rv[:,None]).any(1)).sum()),
                    component_shas={str(i):sha(ps[i]) for i in (2,6,7)})
                row['repairs'].append(res);save();print('A1155H_ACCEPT_JOINT',json.dumps(res),flush=True)
                if not len(failures) and float(cv[n:].mean())<float(sc0.mean()) and res['min_normalized_target_progress']>=0 and mv[weak_id]>=.025 and gain>=0 and mv[n+selected_new.index(1959)]>sm0[selected_new.index(1959)]+.10 and (c or z):
                    shortlist.append(((gain,res['min_normalized_target_progress'],-res['school_ce']),bp,hp,
                        dict(step=step,repair=radius),ps))
        assign(basevec)
        if not shortlist:
            entry['status']='no_screened_candidate';save();continue
        # The previous pilot checked only the locally best trial. Here
        # every locally feasible physical trial may receive the exact full
        # guard, descending by local gain/CE, stopping at first safe one.
        # Repeated serialized hashes are never re-evaluated.
        shortlist.sort(key=lambda x:x[0],reverse=True)
        seen=set();entry['full_guard_trials']=[];best=None
        anchor=oldm>0;rv=legacy_reserve[anchor]
        anchor_ids=np.flatnonzero(anchor)
        for _,bp,hp,screen,ps in shortlist:
            key=(sha(bp),sha(hp),*[sha(ps[i]) for i in (2,6,7)])
            if key in seen:continue
            seen.add(key)
            runtime=TextRuntime(exe,ps,out,env)
            ce,ma=native_metrics(runtime,hp,legacy,arm+'_full_guard_'+str(screen['step'])+'_r'+str(screen['repair']))
            nce=float(np.average(ce,weights=oldw))
            lost=int((ma[anchor]<=0).sum());fail=int((ma[anchor]<rv).sum())
            ok=lost==0 and fail==0 and nce<=oldmean+1e-8
            result=dict(selected_step=screen['step'],repair=screen['repair'],lost=lost,reserve_fail=fail,
                legacy_ce=nce,pass_guard=bool(ok),correct=int((ma>0).sum()),
                bad_indices=anchor_ids[ma[anchor]<rv].tolist(),
                lost_indices=anchor_ids[ma[anchor]<=0].tolist())
            entry['full_guard_trials'].append(result)
            save();print('A1155H_ACCEPT_GUARD',arm,json.dumps(result),flush=True)
            # Score both full sets even when legacy protection fails.
            cc,mm=native_metrics(runtime,hp,posall,arm+'_full_school_'+str(screen['step'])+'_r'+str(screen['repair']))
            protect=m0>0;sr=school_reserve[protect]
            school_result=dict(correct=int((mm>0).sum()),
                gained=int(((m0<=0)&(mm>0)).sum()),lost=int(((m0>0)&(mm<=0)).sum()),
                reserve_fail=int((mm[protect]<sr).sum()),
                lost_indices=np.flatnonzero(protect&(mm<=0)).tolist(),
                ce=float(np.average(cc,weights=pw)),ce_gain=float(np.average(c0-cc,weights=pw)))
            result['school']=school_result
            result['focus_gained_indices']=[j for j in focus_target_indices if mm[j]>0]
            result['weak_margin']=float(ma[1141])
            result['focus_margins']={str(j):float(mm[j]) for j in focus_target_indices}
            safe=ok and school_result['lost']==0 and school_result['reserve_fail']==0 and school_result['ce_gain']>0 and result['weak_margin']>=.025 and all(mm[j]>=m0[j] for j in focus_target_indices) and mm[1959]>m0[1959]+.10
            result['dual_guard_pass']=bool(safe)
            save();print('A1155H_ACCEPT_SCHOOL',arm,json.dumps(school_result),flush=True)
            if safe:
                result['selected_remaining_errors']=sum(int(mm[j]<=0) for ids in sequence_ids.values() for j in ids)
                result['focused_remaining_errors']=sum(int(mm[j]<=0) for rid,ids in sequence_ids.items() if rid in focus_ids for j in ids)
                entry['full_guard']=result;entry['full_school']=school_result;best=(bp,hp,ps);break
        if best is None:
            entry['status']='rejected_dual_guard';save();continue
        bp,hp,ps=best;runtime=TextRuntime(exe,ps,out,env)
        # Persist only a dual-guard-passing diagnostic artifact; no promotion.
        import shutil
        shutil.copyfile(bp,out/'DIAGNOSTIC_BANK.c3pk')
        entry['diagnostic_sha']=sha(out/'DIAGNOSTIC_BANK.c3pk')
        for idx,name in [(2,'DIAGNOSTIC_GT.bin'),(6,'DIAGNOSTIC_NRA_JOINT.bin'),(7,'DIAGNOSTIC_NRA_BALANCE.bin')]:
            shutil.copyfile(ps[idx],out/name)
            entry.setdefault('diagnostic_component_shas',{})[name]=sha(out/name)
            assert (out/name).stat().st_size==plans[idx].stat().st_size
        entry['status']='diagnostic_only';save()
        # Direct greedy generation for the selected sequences and for
        # 24 unselected TRAIN compositions. Report exact accepted strings,
        # not just teacher-forced token improvements.
        entry['generation']={}
        for scope,group in [('selected',selected_rows),('unselected',diagnostic_rows)]:
            genrows=[dict(r,task='school_L2') for r in group]
            entry['generation'][scope]={}
            for mode in ('sequential','parallel'):
                entry['generation'][scope][mode]={}
                for name,runtime1 in [('baseline',rt),('candidate',runtime)]:
                    result,stats=runtime1.generate(scope+'_'+mode+'_'+name,genrows,tok,recipe,hp,hf,backend,mode,cp)
                    entry['generation'][scope][mode][name]={'exact':sum(bool(g['EOS'] and g['answer'] in r['accepted'])
                        for g,r in zip(result,genrows)),'total':len(result),'stats':stats,'rows':result}
                    save()
        print('A1155H_ACCEPT_GENERATION',json.dumps({scope:{mode:{name:{'exact':v['exact'],'total':v['total']} for name,v in vals.items()} for mode,vals in modes.items()} for scope,modes in entry['generation'].items()}),flush=True)
    assign(basevec)
    report.update(status='completed',candidate_accepted=False,
        interpretation='Exact H55 intermediate: canonical margin improvement and reinforced reserve required; full dual guards mandatory; zero new top1 permitted by user; no production promotion')
    save();print('A1155H_ACCEPT_SUMMARY',json.dumps(report),flush=True)

if __name__=='__main__':main()
