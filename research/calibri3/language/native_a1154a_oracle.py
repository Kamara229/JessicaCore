"""A11.54aD: read-only TRAIN error-position and oracle-prefix diagnostic.
No optimizer or candidate weights. Old DEV and EXAM not scored.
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


def main():
    out=Path('oracle_results').resolve();out.mkdir(exist_ok=True)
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
    exe=build_routes(out,True,independent_roles=True)
    env={'C3_A910_ROLE_PLAN':str(role),'OMP_NUM_THREADS':'2','OMP_DYNAMIC':'FALSE'}
    rt=TextRuntime(exe,plans,out,env)
    report=dict(stage='A11.54aD',checkpoint='A10.15',status='running',
        training_performed=False,candidate_accepted=False,dev_scored=False,exam_accessed=False)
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
    vals=score(rt,'train',prefixes,posall)
    weights=np.array([r['weight'] for r in vals])
    assert sum(r['margin']>0 for r in vals)==1173
    assert abs(float(np.average([r['ce'] for r in vals],weights=weights))-8.204240399846253)<1e-8
    indexed={}
    for t,v in zip(posall,vals):
        i,k,y,w=t
        key=(i,k,y)
        if key in indexed:assert indexed[key]['pred']==v['pred'] and indexed[key]['margin']==v['margin']
        indexed[key]=v
    details=[]
    for row in train:
        p,g=enc(row['q'],row['answer'])
        # Correct greedy suffix from an oracle canonical prefix is exactly
        # equivalent to all canonical teacher-forced decisions being correct
        # on that suffix (deterministic greedy, no sampling or tie ambiguity).
        seq=[indexed[lookup[tuple(p)+g[:k]],0,y] for k,y in enumerate(g)]
        ok=[v['margin']>0 for v in seq]
        def suffix(k,parallel=False):
            if k>=len(g):return False
            if not parallel:return all(ok[k:])
            # Parallel block starts are trained/scored only at even positions.
            # Odd oracle-prefix lengths are not evaluated in parallel mode.
            if k%2:return None
            for j in range(k,len(g),2):
                if not ok[j]:return False
                if g[j]==2:return True
                if j+1<len(g):
                    v=indexed[lookup[tuple(p)+g[:j]],1,g[j+1]]
                    if v['margin']<=0:return False
            return True
        # Do not count a forced whole answer with only EOS left as
        # recovered substantive generation. At least one non-EOS token
        # must remain in the suffix.
        ks=list(range(max(0,len(g)-1)))
        possible=[k for k in ks if suffix(k)]
        even=[k for k in ks if k%2==0 and suffix(k,True)]
        errors=[j for j,x in enumerate(ok) if not x]
        details.append(dict(id=row['id'],level=row['level'],answer=row['answer'],q=row['q'],
            roles=row.get('roles'),ids=list(g),tokens=[backend.decode([y],skip_special_tokens=False) for y in g],
            positions=[dict(v,position=k) for k,v in enumerate(seq)],
            first_correct=ok[0],exact_sequential=all(ok),exact_parallel=bool(suffix(0,True)),
            first_error=errors[0] if errors else None,errors=len(errors),
            oracle_one=bool(len(g)>2 and suffix(1)),oracle_two=bool(len(g)>3 and suffix(2)),
            oracle_two_parallel=bool(len(g)>3 and suffix(2,True)),
            min_oracle_prefix=min(possible) if possible else None,
            min_oracle_parallel=min(even) if even else None,
            eos_correct=ok[-1]))
    def summary(rows):
        return dict(total=len(rows),first_correct=sum(r['first_correct'] for r in rows),
            exact_sequential=sum(r['exact_sequential'] for r in rows),
            exact_parallel=sum(r['exact_parallel'] for r in rows),
            oracle_one_eligible=sum(len(r['ids'])>2 for r in rows),
            oracle_one_recovered=sum(r['oracle_one'] for r in rows),
            oracle_two_eligible=sum(len(r['ids'])>3 for r in rows),
            oracle_two_recovered=sum(r['oracle_two'] for r in rows),
            oracle_two_parallel_recovered=sum(r['oracle_two_parallel'] for r in rows),
            substantive_suffix_recoverable=sum(r['min_oracle_prefix'] is not None for r in rows),
            eos_correct=sum(r['eos_correct'] for r in rows),
            mean_errors=float(np.mean([r['errors'] for r in rows])),
            median_first_margin=float(np.median([r['positions'][0]['margin'] for r in rows])))
    report['by_level']={label:summary(rows) for label,rows in [('all',details),('L1',[r for r in details if r['level']==1]),('L2',[r for r in details if r['level']==2])]}
    # Matched L2 training templates express the same subject/action/object.
    pairs={}
    for row in details:
        if row['level']==2:
            k=tuple(row['roles'][x] for x in ('subject','action','object'))
            pairs.setdefault(k,[]).append(row)
    assert all(len(v)==2 for v in pairs.values())
    report['template_consistency']=dict(pairs=len(pairs),
        both_first_correct=sum(all(r['first_correct'] for r in v) for v in pairs.values()),
        exactly_one_first_correct=sum(sum(r['first_correct'] for r in v)==1 for v in pairs.values()),
        neither_first_correct=sum(not any(r['first_correct'] for r in v) for v in pairs.values()),
        same_first_prediction=sum(v[0]['positions'][0]['pred']==v[1]['positions'][0]['pred'] for v in pairs.values()),
        mean_abs_first_margin_delta=float(np.mean([abs(v[0]['positions'][0]['margin']-v[1]['positions'][0]['margin']) for v in pairs.values()])))
    report.update(status='completed',interpretation='canonical greedy conditional recovery, not semantic or independent generalization evidence')
    (out/'CASES.json').write_text(json.dumps(details,ensure_ascii=False,allow_nan=False))
    save();print('A1154AD_SUMMARY',json.dumps(report,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
