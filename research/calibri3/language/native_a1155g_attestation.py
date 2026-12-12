"""A11.55g: independent physical and full native re-attestation of F55.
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
    out=Path('attestation55g_results').resolve();out.mkdir(exist_ok=True)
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
    assert int((oldm>0).sum())==1054 and abs(oldmean-.5847180618866019)<1e-5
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
    for label,pp,count in [('f',f_plans,1053),('h',h_plans,1054)]:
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
    assert int((m0>0).sum())==1184
    assert abs(float(np.average(c0,weights=pw))-8.036247658781939)<1e-5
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
    for (label,rr),count in zip(history_runtimes,(1182,1183)):
        hc,hm=train_values(rr,label+'_school',prefixes[846:],
            [(i-846,k,y,w) for i,k,y,w in posall],tok,recipe,original,cp)
        assert int((hm>0).sum())==count
        assert np.all(m0[hm>0]>=np.minimum(hm[hm>0]*.5,.02))
        school_reserve=np.maximum(school_reserve,np.where(hm>0,np.minimum(hm*.5,.02),0.))
    new_school_ids=np.flatnonzero((mi<=0)&(m0>0)).tolist()

    # A new read-only job: reconstruct the physical candidate from pinned
    # artifacts; never use the trainer's cached logits or candidate metrics
    # as measurement data.  The report is only an attestation reference.
    candidate_dir=inputs/'f55'
    report_path=candidate_dir/'REPORT.json'
    fr=json.loads(report_path.read_text())
    assert fr['stage']=='A11.55f' and fr['status']=='completed'
    assert fr['immutable'] and not fr['candidate_accepted']
    assert not fr['dev_scored'] and not fr['exam_accessed']
    arm=fr['arms']['core_only'];assert arm['full_guard']['dual_guard_pass']
    fp=list(plans)
    bank=candidate_dir/'DIAGNOSTIC_BANK.c3pk'
    assert sha(bank)==arm['diagnostic_sha']=='efd4ab9c67d339fce5b7d1957dcecb0492dbeaf8b0d3049ac9ed9554662bdbdd'
    fp[0]=bank;immutable[bank]=sha(bank);immutable[report_path]=sha(report_path)
    raw=plans[0].read_bytes();cand=bank.read_bytes();rec=records(raw)
    assert len(raw)==len(cand) and rec==records(cand)
    core=plans[1].read_bytes()
    mids=[i for l in (7,9) for i in struct.unpack_from('<34I',core,12+l*(34+640)*4)[16:]]
    assert len(set(mids))==36
    allowed=np.zeros(len(raw),dtype=bool)
    center_edits=scale_edits=0
    for i in mids:
        _,_,_,start,cent,scale,end=rec[i]
        assert raw[start:cent]==cand[start:cent]
        allowed[cent:end]=True
        center_edits+=int(np.count_nonzero(np.frombuffer(raw[cent:scale],'<u2')!=np.frombuffer(cand[cent:scale],'<u2')))
        scale_edits+=int(np.count_nonzero(np.frombuffer(raw[scale:end],'<u2')!=np.frombuffer(cand[scale:end],'<u2')))
        assert np.isfinite(np.frombuffer(cand[cent:end],'<f2')).all()
    diff=np.frombuffer(raw,'u1')!=np.frombuffer(cand,'u1')
    assert np.any(diff) and not np.any(diff&~allowed)
    physical={'bank_bytes':len(raw),'changed_bank_bytes':int(diff.sum()),'center_edits':center_edits,'scale_edits':scale_edits,'allowed_matrix_ids':mids,'packed_codes_unchanged':True}
    for idx,name,digest,allowed_bytes in [
        (2,'DIAGNOSTIC_GT.bin','fb4ab75508d2927df98d81da59517dc3d7b0dfbf66ad87a663d3fdfbdb52deed',range(81920,82016)),
        (6,'DIAGNOSTIC_NRA_JOINT.bin','c78742be6f219858a40105e91d33f2dc1d434a8f203b83424a1ac23b8ef00ab6',range(plans[6].stat().st_size-12,plans[6].stat().st_size)),
        (7,'DIAGNOSTIC_NRA_BALANCE.bin','652d21dbf605a1ab35be3638484ff15f2b3011e810823baf92371044707c984b',range(4))]:
        p=candidate_dir/name
        assert sha(p)==arm['diagnostic_component_shas'][name]==digest
        a=plans[idx].read_bytes();b=p.read_bytes()
        assert len(a)==len(b) and all(x==y or i in allowed_bytes for i,(x,y) in enumerate(zip(a,b)))
        assert np.isfinite(np.frombuffer(b[allowed_bytes.start:allowed_bytes.stop],'<f4')).all()
        physical[name]={'bytes':len(b),'changed_bytes':sum(x!=y for x,y in zip(a,b)),'sha':digest}
        immutable[p]=sha(p);fp[idx]=p
    env={'C3_A910_ROLE_PLAN':str(role),'OMP_NUM_THREADS':'2','OMP_DYNAMIC':'FALSE'}
    f_rt=TextRuntime(exe,fp,out,env)
    denom=json.loads((inputs/'vocab'/'VOCAB_REPORT.json').read_text())['fixed_denominator']
    def bpp(pp):return 8*sum(p.stat().st_size for p in [*pp,role,cp,recipe,tok,exe,original])/denom
    assert bpp(fp)==bpp(plans) and bpp(fp)<=.7
    report=dict(stage='A11.55g',status='physical_verified',training_performed=False,candidate_accepted=False,dev_scored=False,exam_accessed=False,physical=physical,source_run=47686586429,plan_shas=[sha(p) for p in fp],bpp=bpp(fp),parent_bpp=bpp(plans),executable_sha=sha(exe),executable_bytes=exe.stat().st_size,fixed_denominator=denom)
    def save():
        assert all(sha(p)==h for p,h in immutable.items())
        report['immutable']=True
        (out/'REPORT.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    save();print('A1155G_PHYSICAL',json.dumps(report),flush=True)
    fc,fm=train_values(f_rt,'f55_full_legacy',prefixes[:846],legacy,tok,recipe,original,cp)
    sc,sm=train_values(f_rt,'f55_full_school',prefixes[846:],[(i-846,k,y,w) for i,k,y,w in posall],tok,recipe,original,cp)
    def guard(c,m,cbase,mbase,reserve,weights):
        # Every previously positive position and the maximum historical
        # reserve must survive. No tolerance on the margin itself.
        protect=mbase>0
        assert np.all(reserve[~protect]<=0)
        return dict(correct=int((m>0).sum()),gained=int(((mbase<=0)&(m>0)).sum()),
            lost=int((m[protect]<=0).sum()),reserve_fail=int((m[protect]<reserve[protect]).sum()),
            ce=float(np.average(c,weights=weights)),parent_ce=float(np.average(cbase,weights=weights)),
            gained_indices=np.flatnonzero((mbase<=0)&(m>0)).tolist(),
            min_reserve_slack=float(np.min(m[protect]-reserve[protect])))
    lg=guard(fc,fm,oldce,oldm,legacy_reserve,oldw)
    sg=guard(sc,sm,c0,m0,school_reserve,pw)
    report.update(legacy=lg,school=sg,history=['A10.15','A11.54b','A11.54f','A11.54h','A11.55b'])
    save();print('A1155G_GUARDS',json.dumps({'legacy':lg,'school':sg}),flush=True)
    assert lg['correct']==1054 and sg['correct']==1186 and sg['gained']==2
    assert abs(lg['ce']-.5834334850420149)<1e-5 and abs(sg['ce']-8.020240756265775)<1e-5
    assert all(v['lost']==0 and v['reserve_fail']==0 and v['ce']<=v['parent_ce']+1e-8 for v in (lg,sg))
    # Decode the five actual remaining errors and their full-vocabulary
    # rival gaps; measure both archived parent and newly verified candidate.
    focus=[1944,1957,1959,1960,1965]
    assert all(sm[j]<=0 for j in focus)
    target_index={(i,k,y):j for j,(i,k,y,w) in enumerate(posall)}
    context={}
    for row in train:
        p,g=enc(row['q'],row['answer'])
        for k,y in enumerate(g):
            j=target_index[lookup[tuple(p)+g[:k]],0,y]
            if j in focus:
                context[j]=dict(id=row['id'],q=row['q'],answer=row['answer'],canonical_prefix=backend.decode(list(g[:k]),skip_special_tokens=False),position=k)
    assert set(context)==set(focus)
    indices=sorted({posall[j][0] for j in focus})
    xs=[prefixes[i] for i in indices]
    errors=[]
    for label,runtime,expected in [('B55',rt,m0),('F55',f_rt,sm)]:
        zs=extract(runtime,'focus_'+label,xs,tok,recipe,original,'context_scores',cp)
        by_prefix={i:r[1] for i,r in zip(indices,zs)}
        for j in focus:
            i,k,y,w=posall[j];z=by_prefix[i][k];a=z.copy();a[y]=-np.inf
            rivals=np.argsort(-a,kind='stable')[:16]
            gap=float(z[y]-z[rivals[0]])
            assert abs(gap-float(expected[j]))<.002
            errors.append(dict(model=label,index=j,prefix=i,slot=k,gold=int(y),gold_text=backend.decode([y],skip_special_tokens=False),
                rank=1+int((a>z[y]).sum()),margin=gap,context=context[j],
                rivals=[dict(id=int(t),text=backend.decode([int(t)],skip_special_tokens=False),gap=float(z[y]-z[t])) for t in rivals]))
    report['focus_errors']=errors
    # The most restrictive inherited reserve is recorded to guide the next
    # targeted training step, not weakened in this job.
    ids=[j for j,t in enumerate(legacy) if t[0]==781 and t[1]==1 and t[2]==49273]
    assert len(ids)==1
    j=ids[0]
    report['weak_anchor']=dict(index=j,prefix=781,slot=1,target=49273,parent_margin=float(oldm[j]),candidate_margin=float(fm[j]),historical_reserve=float(legacy_reserve[j]))
    report.update(status='completed',attestation_pass=True)
    save();print('A1155G_FOCUS',json.dumps({'errors':errors,'weak_anchor':report['weak_anchor']},ensure_ascii=False),flush=True)
    print('A1155G_SUMMARY',json.dumps(report,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
