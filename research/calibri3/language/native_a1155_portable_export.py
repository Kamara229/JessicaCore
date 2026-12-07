"""A11.55 portable native benchmark export: F55 and exact TRAIN/REPLAY fixtures.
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
    out=Path('portable55_results').resolve();out.mkdir(exist_ok=True)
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

    # A portable, read-only snapshot for running the exact same native
    # workload on another CPU environment. No training and no DEV/EXAM.
    import shutil,tarfile,platform,subprocess
    from .native_route_audit import SOURCES,patch_base_routes
    bundle=out/'bundle';bundle.mkdir(exist_ok=True)
    src=bundle/'src';src.mkdir(exist_ok=True)
    origin=Path(__file__).resolve().parent
    sources=SOURCES+('native_a910_independent_roles.c',)
    for p in origin.glob('*.h'):shutil.copy2(p,src/p.name)
    for name in sources:shutil.copy2(origin/name,src/name)
    patch_base_routes(src)
    names=['BANK.c3pk','CORE.bin','GT.bin','ADAPTER.bin','LEGACY.bin','NRA_GRAPH.bin','NRA_JOINT.bin','NRA_BALANCE.bin']
    paths=dict(zip(names,plans))
    paths.update(ROLE=role,HEAD=original,CONTEXT=cp,RECIPE=recipe,TOKENIZER=tok)
    for name,p in paths.items():shutil.copy2(p,bundle/name)
    groups={'legacy':{'prefixes':prefixes[:846],'targets':legacy},
        'school':{'prefixes':prefixes[846:],'targets':[(i-846,k,y,w) for i,k,y,w in posall]}}
    # Preserve exact prefix order, both slot targets, and weights.
    (bundle/'fixtures.json').write_text(json.dumps(groups,separators=(',',':')))
    flags=['-O3','-march=native','-ffp-contract=off','-fopenmp','-DC3_BATCH','-DC3_CONTEXT=256','-DC3_PREFIX_CACHE','-DC3_FULL_CACHE','-DCALIBRI_A910_INDEPENDENT_ROLES']
    runner=origin/'portable55_runner.py'
    shutil.copy2(runner,bundle/'run.py')
    manifest=dict(stage='A11.55-portable',source_run=47758411170,
        plan_names=names,sources=list(sources),flags=flags,
        expected={'legacy':{'correct':1054,'ce':.5834334850420149,'prefixes':846,'targets':1232},
        'school':{'correct':1186,'ce':8.020240756265775,'prefixes':2582,'targets':3784}},
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        compiler=subprocess.check_output(['cc','--version'],text=True).splitlines()[0],
        platform=platform.platform(),dev_scored=False,exam_accessed=False,training_performed=False,
        sha256={str(p.relative_to(bundle)):sha(p) for p in sorted(bundle.rglob('*')) if p.is_file()})
    (bundle/'manifest.json').write_text(json.dumps(manifest,indent=2))
    assert all(sha(p)==h for p,h in immutable.items())
    # Archive only required native source, frozen physical plans and
    # pre-tokenized training fixtures, not the repository or secrets.
    with tarfile.open(out/'PORTABLE_F55.tar.gz','w:gz') as f:f.add(bundle,arcname='portable_f55')
    print('PORTABLE55_READY',json.dumps({'bytes':(out/'PORTABLE_F55.tar.gz').stat().st_size,'sha256':sha(out/'PORTABLE_F55.tar.gz'),'groups':manifest['expected']}),flush=True)

if __name__=='__main__':main()
