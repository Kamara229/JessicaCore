"""A11.55a: native finite-difference sensitivity of physical GT/NRA controls.
First re-attest A11.54h against the entire cumulative chain. No training,
no promotion, no DEV scoring, no EXAM, no changes to immutable source plans.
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

from .native_late_weights import records as bank_records

def main():
    out=Path('component_probe_results').resolve();out.mkdir(exist_ok=True)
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
    chain=[('A10.15',plans[0],1049,1173,.6071520544005382,8.204240399846253)]
    for folder,stage,digest,lc,sc,lce,sce in [
        ('b54','A11.54b','cf02ef959156a3848474d5b11658e30ffde0bdc7a9e78724cf31146b9a277acc',1052,1180,.5988633328276822,8.089490888253861),
        ('f54','A11.54f','ebfd5d106711f96598811c172ce27e4680595531cfdde9d176ea03426ac94547',1053,1182,.5890149365141172,8.053728056840919),
        ('h54','A11.54h','f9d31c1a914a78e9f75c9c2e686667950e41240d8c9e3b5935e14c608f4ae586',1054,1183,.5847475922630878,8.036819328164537)]:
        path=inputs/folder/'DIAGNOSTIC_BANK.c3pk';rp=inputs/folder/'REPORT.json'
        rr=json.loads(rp.read_text());a=rr['arms']['core_only']
        assert rr['stage']==stage and rr['status']=='completed' and rr['immutable']
        assert not rr['candidate_accepted'] and not rr['exam_accessed'] and not rr['dev_scored']
        assert a['full_guard']['dual_guard_pass'] and a['diagnostic_sha']==sha(path)==digest
        immutable[path]=sha(path);immutable[rp]=sha(rp)
        chain.append((stage,path,lc,sc,lce,sce))
    raw=plans[0].read_bytes();rec=bank_records(raw);core=plans[1].read_bytes()
    mids=[i for l in (7,9) for i in struct.unpack_from('<34I',core,12+l*(34+640)*4)[16:]]
    assert len(set(mids))==36
    allowed=np.zeros(len(raw),dtype=bool)
    for i in mids:
        _,_,_,start,cent,scale,end=rec[i];allowed[cent:end]=True
    physical={}
    previous=raw
    for stage,path,*_ in chain[1:]:
        cur=path.read_bytes();assert len(cur)==len(raw) and rec==bank_records(cur)
        diff=np.frombuffer(raw,'u1')!=np.frombuffer(cur,'u1')
        assert not np.any(diff&~allowed)
        for i in mids:
            _,_,_,start,cent,scale,end=rec[i]
            assert raw[start:cent]==cur[start:cent]
            assert np.isfinite(np.frombuffer(cur[cent:end],'<f2')).all()
        physical[stage]=dict(sha=sha(path),bytes_changed_vs_original=int(diff.sum()),
            bytes_changed_vs_parent=int((np.frombuffer(previous,'u1')!=np.frombuffer(cur,'u1')).sum()))
        previous=cur
    exe=build_routes(out,True,independent_roles=True)
    env={'C3_A910_ROLE_PLAN':str(role),'OMP_NUM_THREADS':'2','OMP_DYNAMIC':'FALSE'}
    denominator=json.loads((inputs/'vocab'/'VOCAB_REPORT.json').read_text())['fixed_denominator']
    bpp=8*sum(p.stat().st_size for p in [*plans,role,cp,recipe,tok,exe,original])/denominator
    assert bpp<=.7
    report=dict(stage='A11.55a',checkpoint='A11.54h',status='attestation',
        candidate_accepted=False,training_performed=False,dev_scored=False,exam_accessed=False,
        bpp=bpp,physical=physical,executable_sha=sha(exe),retention={},probes=[])
    def save():
        assert all(sha(p)==v for p,v in immutable.items())
        report['immutable']=True
        tmp=out/'REPORT.tmp';tmp.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False));tmp.replace(out/'REPORT.json')
    save()
    def score(rt,label,ps,ss):
        # Keep bounded memory and preserve the original order of targets.
        by={}
        for j,(i,k,y,w) in enumerate(ss):by.setdefault(i,[]).append((j,k,y,w))
        result=[None]*len(ss);ix=sorted(by)
        for start in range(0,len(ix),128):
            chunk=ix[start:start+128]
            rows=extract(rt,label+'_'+str(start),[ps[i] for i in chunk],tok,recipe,original,'context_scores',cp)
            for i,row in zip(chunk,rows):
                for j,k,y,w in by[i]:
                    z=row[1][k];gold=float(z[y]);pred=int(z.argmax())
                    rival=max(float(z[:y].max()) if y else -np.inf,float(z[y+1:].max()) if y+1<len(z) else -np.inf)
                    result[j]=dict(prefix=i,slot=k,target=y,weight=w,pred=pred,
                        rank=1+int((z>gold).sum()),margin=gold-rival,
                        ce=float(np.logaddexp.reduce(z.astype(np.float64)))-gold)
            del rows
        assert all(r is not None for r in result)
        return result
    # Recompute every protected target under the same runtime.
    reserves={};previous_ce={};hmetrics={}
    for stage,path,lc,sc,lce,sce in chain:
        rt=TextRuntime(exe,[path,*plans[1:]],out,env)
        report['retention'][stage]={}
        for label,ss,expected,expected_ce in [('legacy',legacy,lc,lce),('school',posall,sc,sce)]:
            v=score(rt,stage+'_'+label,prefixes,ss)
            m=np.array([r['margin'] for r in v]);ce=float(np.average([r['ce'] for r in v],weights=[r['weight'] for r in v]))
            reserve=np.where(m>0,np.minimum(m*.5,.02),0.)
            prev=reserves.get(label,np.zeros(len(m)))
            protected=prev>0
            d=dict(total=len(m),correct=int((m>0).sum()),ce=ce,prior_protected=int(protected.sum()),
                lost=int((protected&(m<=0)).sum()),reserve_fail=int((protected&(m<prev)).sum()))
            d['pass']=bool(d['correct']==expected and abs(ce-expected_ce)<1e-5 and d['lost']==d['reserve_fail']==0
                and ce<=previous_ce.get(label,float('inf'))+1e-8)
            report['retention'][stage][label]=d;save()
            print('A1155A_ATTEST',stage,label,json.dumps(d),flush=True)
            assert d['pass'],d
            reserves[label]=np.maximum(prev,reserve);previous_ce[label]=ce
            if stage=='A11.54h':hmetrics[label]=v
    # Fixed local targets: six previously stagnant focus tokens, eight
    # wrong first tokens across TRAIN levels and eight slot1 errors.
    # No held-out DEV prompts or EXAM are used.
    baseplans=[chain[-1][1],*plans[1:]]
    rt=TextRuntime(exe,baseplans,out,env)
    sm=np.array([r['margin'] for r in hmetrics['school']])
    lm=np.array([r['margin'] for r in hmetrics['legacy']])
    focus=[1944,1945,1957,1959,1960,1965]
    assert all(sm[j]<=0 for j in focus)
    first_lookup={lookup[tuple(enc(r['q'],r['answer'])[0])]:r['level'] for r in train}
    first=[]
    for level in (1,2):
        eligible=[j for j,(i,k,y,w) in enumerate(posall) if k==0 and first_lookup.get(i)==level and sm[j]<=0 and y!=2 and j not in focus]
        first+=sorted(eligible,key=lambda j:(-sm[j],j))[:4]
    second=sorted([j for j,t in enumerate(posall) if t[1]==1 and t[2]!=2 and sm[j]<=0],key=lambda j:(-sm[j],j))[:8]
    targets=focus+first+second;assert len(set(targets))==22
    anchors=[]
    for label,ss,m in [('legacy',legacy,lm),('school',posall,sm)]:
        for slot in (0,1):
            good=[j for j,t in enumerate(ss) if t[1]==slot and m[j]>0]
            good.sort(key=lambda j:(m[j]-reserves[label][j],j))
            anchors.extend((label,j,ss[j]) for j in good[:6])
    samples=[posall[j] for j in targets]+[t for _,_,t in anchors]
    n=len(targets)
    def native_metrics(runtime,label):
        ix=sorted({x[0] for x in samples});index={i:j for j,i in enumerate(ix)}
        ce,m=train_values(runtime,label,[prefixes[i] for i in ix],
            [(index[i],k,y,w) for i,k,y,w in samples],tok,recipe,original,cp)
        return ce,m
    c0,m0=native_metrics(rt,'probe_baseline')
    expected=[sm[j] for j in targets]+[(lm if label=='legacy' else sm)[j] for label,j,t in anchors]
    assert np.allclose(m0,expected,atol=.002,rtol=0)
    reserve=np.array([reserves[label][j] for label,j,t in anchors])
    assert np.all(m0[n:]>=reserve)
    report.update(status='component_sensitivity',target_indices=targets,focus=focus,
        anchors=[dict(set=label,index=j,reserve=float(reserves[label][j])) for label,j,t in anchors],
        baseline_margins=m0.tolist(),baseline_ce=c0.tolist(),epsilon=.01)
    save()
    # Physical ABI: GT 20480 matrix floats + 12 gates + 12 mix logits
    # then immutable routing suffix. NRA joint ends in three gate floats,
    # separate balance plan holds one float. Probe these compact controls
    # without changing graph, core, routes, or head.
    gt=baseplans[2].read_bytes();joint=baseplans[6].read_bytes();balance=baseplans[7].read_bytes()
    assert len(gt)==82116 and gt[82016:82020] in (b'C3R1',b'C3R2')
    assert len(joint)%4==0 and len(joint)>12 and len(balance)==4
    directions=[(f'GT_gate_L{l+1}',2,(20480+l)*4) for l in range(12)]
    directions += [(f'GT_mix_L{l+1}',2,(20492+l)*4) for l in range(1,12)]
    directions += [(f'NRA_gate_{j}',6,len(joint)-12+4*j) for j in range(3)]
    directions += [('NRA_balance',7,0)]
    eps=.01
    for name,pidx,off in directions:
        base=baseplans[pidx].read_bytes()
        x=struct.unpack_from('<f',base,off)[0];assert np.isfinite(x)
        evaluated={}
        for sign in (-1,1):
            buf=bytearray(base);struct.pack_into('<f',buf,off,x+sign*eps)
            path=out/(name+('_minus' if sign<0 else '_plus')+'.bin');path.write_bytes(buf)
            assert len(buf)==len(base) and buf[:off]==base[:off] and buf[off+4:]==base[off+4:]
            ps=list(baseplans);ps[pidx]=path
            c,m=native_metrics(TextRuntime(exe,ps,out,env),path.stem)
            evaluated[sign]=(c,m,float(struct.unpack_from('<f',buf,off)[0]))
            path.unlink()
        cm,mm,xm=evaluated[-1];cp1,mp,xp=evaluated[1]
        dc=(cp1-cm)/(xp-xm);dm=(mp-mm)/(xp-xm)
        dd=dict(name=name,plan_index=pidx,offset=off,base=x,
            focus_mean_ce_derivative=float(dc[:6].mean()),
            first_mean_ce_derivative=float(dc[6:14].mean()),
            slot1_mean_ce_derivative=float(dc[14:n].mean()),
            target_mean_ce_derivative=float(dc[:n].mean()),
            max_anchor_margin_derivative=float(np.max(np.abs(dm[n:]))),
            margin_derivatives=dm.tolist(),ce_derivatives=dc.tolist(),
            plus_guard_fail=int((mp[n:]<reserve).sum()),minus_guard_fail=int((mm[n:]<reserve).sum()),
            plus_target_gain=int(((m0[:n]<=0)&(mp[:n]>0)).sum()),
            minus_target_gain=int(((m0[:n]<=0)&(mm[:n]>0)).sum()),
            max_central_asymmetry=float(np.max(np.abs(mp+mm-2*m0))))
        report['probes'].append(dd);save()
        print('A1155A_PROBE',json.dumps({k:v for k,v in dd.items() if not isinstance(v,list)}),flush=True)
    report.update(status='completed',interpretation='local native sensitivity only; not a trained or validated improvement; no candidate retained')
    save();print('A1155A_SUMMARY',json.dumps({k:v for k,v in report.items() if k not in ('probes','baseline_ce','baseline_margins','anchors')},ensure_ascii=False),flush=True)

if __name__=='__main__':main()
