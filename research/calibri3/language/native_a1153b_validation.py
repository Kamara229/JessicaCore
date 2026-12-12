"""A11.53b.4: independent, read-only validation of one preselected B3R bank.
No optimization, no candidate selection using DEV, EXAM remains unopened.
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
    out=Path('validation_results').resolve();out.mkdir(exist_ok=True)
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
    candidate=inputs/'b3r'/'DIAGNOSTIC_BANK.c3pk'
    source=json.loads((inputs/'b3r'/'REPORT.json').read_text())
    assert source['stage']=='A11.53b.3R' and source['status']=='completed'
    assert source['immutable'] and not source['candidate_accepted'] and not source['dev_scored'] and not source['exam_accessed']
    arm=source['arms']['core_only'];guard=arm['full_guard'];sg=arm['full_school']
    assert guard['dual_guard_pass'] and guard['pass_guard'] and guard['lost']==guard['reserve_fail']==0
    assert sg['gained']>0 and sg['lost']==sg['reserve_fail']==0 and sg['ce_gain']>=0
    assert sha(candidate)==arm['diagnostic_sha']=='00ecc16211568ea9940b22624c5a1926b512ff8eb9fb12bbfa0ac4a7c774001a'
    immutable[candidate]=sha(candidate);immutable[inputs/'b3r'/'REPORT.json']=sha(inputs/'b3r'/'REPORT.json')
    # Independently verify the serialized byte scope, including all packed
    # indices and all record headers; only centroids/scales at L8/L10 may differ.
    raw=plans[0].read_bytes();cand=candidate.read_bytes();rec=bank_records(raw)
    assert len(raw)==len(cand) and rec==bank_records(cand)
    core=plans[1].read_bytes()
    mids=[i for l in (7,9) for i in struct.unpack_from('<34I',core,12+l*(34+640)*4)[16:]]
    assert len(set(mids))==36
    allowed=np.zeros(len(raw),dtype=bool)
    center_edits=scale_edits=0
    for i in mids:
        _,_,_,start,cent,scale,end=rec[i]
        assert raw[start:cent]==cand[start:cent]
        allowed[cent:end]=True
        a=np.frombuffer(raw[cent:scale],'<u2');b=np.frombuffer(cand[cent:scale],'<u2')
        center_edits+=int(np.count_nonzero(a!=b))
        a=np.frombuffer(raw[scale:end],'<u2');b=np.frombuffer(cand[scale:end],'<u2')
        scale_edits+=int(np.count_nonzero(a!=b))
        assert np.isfinite(np.frombuffer(cand[cent:end],'<f2')).all()
    diff=np.frombuffer(raw,'u1')!=np.frombuffer(cand,'u1')
    assert np.any(diff) and not np.any(diff&~allowed)
    exe=build_routes(out,True,independent_roles=True)
    env={'C3_A910_ROLE_PLAN':str(role),'OMP_NUM_THREADS':'2','OMP_DYNAMIC':'FALSE'}
    runtimes={'baseline':TextRuntime(exe,plans,out,env),
              'candidate':TextRuntime(exe,[candidate,*plans[1:]],out,env)}
    denominator=json.loads((inputs/'vocab'/'VOCAB_REPORT.json').read_text())['fixed_denominator']
    bpp=8*sum(p.stat().st_size for p in [*plans,role,cp,recipe,tok,exe,original])/denominator
    assert bpp<=.7
    report=dict(stage='A11.53b.4',checkpoint='A10.15',source_run=47508982540,
        candidate_sha=sha(candidate),training_performed=False,candidate_accepted=False,
        exam_accessed=False,dev_scored=False,status='retention_check',bpp=bpp,
        executable_sha=sha(exe),physical=dict(center_edits=center_edits,scale_edits=scale_edits,
        bank_bytes_changed=int(diff.sum()),bank_size=len(raw),packed_indices_unchanged=True),
        input_shas={str(p.relative_to(inputs)):v for p,v in immutable.items()})
    def save():
        assert all(sha(p)==v for p,v in immutable.items())
        report['immutable']=True
        tmp=out/'REPORT.tmp';tmp.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False));tmp.replace(out/'REPORT.json')
    save()
    # Independent paired full native verification before accessing DEV.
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
    def aggregate(a,b):
        ma=np.array([r['margin'] for r in a]);mb=np.array([r['margin'] for r in b])
        ca=np.array([r['ce'] for r in a]);cb=np.array([r['ce'] for r in b]);w=np.array([r['weight'] for r in a])
        good=ma>0;rv=np.minimum(ma[good]*.5,.02)
        return dict(total=len(a),baseline_correct=int(good.sum()),candidate_correct=int((mb>0).sum()),
            gained=int(((ma<=0)&(mb>0)).sum()),lost=int((good&(mb<=0)).sum()),
            reserve_fail=int((mb[good]<rv).sum()),baseline_ce=float(np.average(ca,weights=w)),
            candidate_ce=float(np.average(cb,weights=w)))
    report['retention']={}
    for name,ss in [('legacy',legacy),('school',posall)]:
        a=score(runtimes['baseline'],'baseline_'+name,prefixes,ss)
        b=score(runtimes['candidate'],'candidate_'+name,prefixes,ss)
        d=aggregate(a,b);report['retention'][name]=d
        expected=(1049,1050,.6071520544005382,.6027112486259673) if name=='legacy' else (1173,1179,8.204240399846253,8.134669037936783)
        d['pass']=bool(d['baseline_correct']==expected[0] and d['candidate_correct']==expected[1]
            and d['lost']==d['reserve_fail']==0 and d['candidate_ce']<=d['baseline_ce']
            and abs(d['baseline_ce']-expected[2])<1e-5 and abs(d['candidate_ce']-expected[3])<1e-5)
        save();print('A1153B4_RETENTION',name,json.dumps(d),flush=True)
        assert d['pass'],d
    # This is the first evaluation of the preregistered DEV split.
    dev=data['DEV'];dev_sha=hashlib.sha256((json.dumps(dev,ensure_ascii=False,sort_keys=True,indent=2)+'\n').encode()).hexdigest()
    assert len(dev)==48 and dev_sha=='8da06868e8188c81eb116a6b17d838809c3e06187b38b5f21fb68476b29234de'
    ps=[];indexmap={};ss=[];meta=[]
    for r in dev:
        p,g=enc(r['q'],r['answer'])
        for k,y in enumerate(g):
            key=tuple(p)+g[:k]
            assert key not in lookup
            if key not in indexmap:indexmap[key]=len(ps);ps.append(key)
            i=indexmap[key]
            ss.append((i,0,y,1.));meta.append(dict(id=r['id'],level=r['level'],position=k,first=k==0))
            if k%2==0 and k+1<len(g):
                ss.append((i,1,g[k+1],.5));meta.append(dict(id=r['id'],level=r['level'],position=k+1,first=False))
    report.update(dev_scored=True,status='dev_evaluation',dev_sha=dev_sha,dev_examples=len(dev));save()
    a=score(runtimes['baseline'],'baseline_dev',ps,ss)
    b=score(runtimes['candidate'],'candidate_dev',ps,ss)
    def detailed(rows):
        return dict(total=len(rows),positive=sum(r['margin']>0 for r in rows),
            top1=sum(r['pred']==r['target'] for r in rows),
            mean_rank=float(np.mean([r['rank'] for r in rows])),
            median_margin=float(np.median([r['margin'] for r in rows])),
            ce=float(np.average([r['ce'] for r in rows],weights=[r['weight'] for r in rows])),
            wrong_eos=sum(r['pred']==2 and r['target']!=2 for r in rows),
            missed_eos=sum(r['pred']!=2 and r['target']==2 for r in rows))
    report['dev_teacher_forced']={}
    for label,idx in [('all',list(range(len(ss)))),('first_slot0',[j for j,m in enumerate(meta) if m['first']])]+[
        (f'L{l}_slot{s}',[j for j,m in enumerate(meta) if m['level']==l and ss[j][1]==s])
        for l in (1,2) for s in (0,1)]:
        if idx:
            aa=[a[j] for j in idx];bb=[b[j] for j in idx]
            report['dev_teacher_forced'][label]=dict(baseline=detailed(aa),candidate=detailed(bb),paired=aggregate(aa,bb))
    (out/'DEV_TOKENS.json').write_text(json.dumps([dict(m,baseline=x,candidate=y) for m,x,y in zip(meta,a,b)],ensure_ascii=False,allow_nan=False))
    save();print('A1153B4_DEV',json.dumps(report['dev_teacher_forced'],ensure_ascii=False),flush=True)
    report['generation']={}
    genrows=[dict(r,task=f'school_L{r["level"]}') for r in dev]
    for name,rt in runtimes.items():
        report['generation'][name]={}
        for mode in ('sequential','parallel'):
            outputs,stats=rt.generate(name+'_'+mode,genrows,tok,recipe,original,hf,backend,mode,cp)
            details=[]
            for r,g in zip(genrows,outputs):
                alternatives=[list(enc(r['q'],v)[1]) for v in r['accepted']];actual=g['ids']
                def divergence(e):
                    return next((i for i,(x,y) in enumerate(zip(e,actual)) if x!=y),min(len(e),len(actual)) if e!=actual else None)
                ds=[divergence(e) for e in alternatives]
                details.append(dict(g,level=r['level'],accepted_exact=bool(g['EOS'] and g['answer'] in r['accepted']),
                    first_wrong_token=None if None in ds else max(ds),
                    premature_eos_on_valid_prefix=bool(g['EOS'] and any(e[:len(actual)-1]==actual[:-1] and len(e)>len(actual) for e in alternatives)),
                    cap_hit=len(actual)==r['cap'] and not g['EOS']))
            summary=dict(total=len(details),canonical_exact=sum(x['exact_EOS'] for x in details),
                accepted_exact=sum(x['accepted_exact'] for x in details),
                cap_hits=sum(x['cap_hit'] for x in details),eos=sum(x['EOS'] for x in details),
                premature_eos=sum(x['premature_eos_on_valid_prefix'] for x in details),stats=stats,
                by_level={str(l):dict(total=sum(x['level']==l for x in details),
                    exact=sum(x['level']==l and x['accepted_exact'] for x in details)) for l in (1,2)})
            report['generation'][name][mode]=summary
            (out/(name+'_'+mode+'.json')).write_text(json.dumps(details,ensure_ascii=False,allow_nan=False))
            save();print('A1153B4_GENERATION',name,mode,json.dumps(summary),flush=True)
    report.update(status='completed',candidate_accepted=False,
        interpretation='small held-out synthetic corpus; no promotion; independent broader generalization still required')
    save();print('A1153B4_SUMMARY',json.dumps(report,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
