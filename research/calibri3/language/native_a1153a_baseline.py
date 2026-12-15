"""A11.53a.1: immutable native baseline slot and generation diagnosis.
Baseline reconstruction copied from A11.51b (blob f6d6c7117bf627fa46875634b31ac94b6598936f).
No training, no DEV scoring, no EXAM, no promotion.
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
    out=Path('school_results').resolve();out.mkdir(exist_ok=True)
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
    old_ce,old_m=train_values(rt,'legacy_reference',prefixes[:846],legacy,tok,recipe,original,cp)
    w=np.array([s[3] for s in legacy]);legacy_ce=float(np.average(old_ce,weights=w))
    assert int((old_m>0).sum())==1049 and abs(legacy_ce-0.6071520544005382)<1e-8
    denom=json.loads((inputs/'vocab'/'VOCAB_REPORT.json').read_text())['fixed_denominator']
    bpp=8*sum(p.stat().st_size for p in [*plans,role,cp,recipe,tok,exe,expanded])/denom;assert bpp<=.7
    report=dict(stage='A11.53a.1', checkpoint='A10.15', status='running',
        training_performed=False, candidate_accepted=False, exam_accessed=False,
        dev_scored=False, legacy_correct=int((old_m>0).sum()), legacy_total=len(legacy),
        legacy_ce=legacy_ce, bpp_expanded=bpp,
        bpp_original=8*sum(p.stat().st_size for p in [*plans,role,cp,recipe,tok,exe,original])/denom,
        input_shas={str(p.relative_to(inputs)):h for p,h in immutable.items()},
        layer_attribution='not measured: current trace builder excludes independent roles')
    def save():
        assert all(sha(p)==h for p,h in immutable.items())
        tmp=out/'REPORT.tmp'
        tmp.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False))
        tmp.replace(out/'REPORT.json')
    save()
    # Zero-expanded training head is not the physical baseline. Check parity
    # on a fixed spread of prefixes; all reported primary measurements use original.
    ix=np.linspace(0,len(prefixes)-1,24,dtype=int).tolist()
    ps=[prefixes[i] for i in ix]
    a=extract(rt,'physical_head',ps,tok,recipe,original,'context_scores',cp)
    b=extract(rt,'expanded_head',ps,tok,recipe,expanded,'context_scores',cp)
    report['expanded_parity']={'prefixes':len(ps),
        'max_logit_abs':max(float(np.max(np.abs(x[1]-y[1]))) for x,y in zip(a,b)),
        'top1_equal':all(np.array_equal(x[1].argmax(-1),y[1].argmax(-1)) for x,y in zip(a,b))}
    del a,b
    save()
    # Full TRAIN token metrics, batched native scores, no cached surrogate.
    byprefix={}
    for i,slot,y,w in posall:
        byprefix.setdefault(i,[]).append((slot,y,w))
    records=[]
    indices=sorted(byprefix)
    for begin in range(0,len(indices),128):
        chunk=indices[begin:begin+128]
        rows=extract(rt,f'school_{begin}',[prefixes[i] for i in chunk],tok,recipe,original,'context_scores',cp)
        for i,row in zip(chunk,rows):
            for slot,y,w in byprefix[i]:
                z=row[1][slot];gold=float(z[y]);pred=int(z.argmax())
                other=max(float(z[:y].max()) if y else -np.inf,float(z[y+1:].max()) if y+1<len(z) else -np.inf)
                records.append(dict(prefix=i,slot=slot,target=y,weight=w,pred=pred,
                    rank=1+int((z>gold).sum()),margin=gold-other,
                    ce=float(np.logaddexp.reduce(z.astype(np.float64)))-gold))
        del rows
    assert len(records)==len(posall)
    def summarize(rows):
        return dict(total=len(rows),positive=sum(r['margin']>0 for r in rows),
            top1=sum(r['pred']==r['target'] for r in rows),
            mean_rank=float(np.mean([r['rank'] for r in rows])),
            median_margin=float(np.median([r['margin'] for r in rows])),
            ce=float(np.average([r['ce'] for r in rows],weights=[r['weight'] for r in rows])),
            wrong_eos=sum(r['pred']==2 and r['target']!=2 for r in rows),
            missed_eos=sum(r['target']==2 and r['pred']!=2 for r in rows))
    report['school_teacher_forced']={'all':summarize(records),
        **{f'slot_{s}':summarize([r for r in records if r['slot']==s]) for s in (0,1)}}
    report['legacy_slots']={str(s):dict(total=sum(t[1]==s for t in legacy),
        positive=sum(int(t[1]==s and m>0) for t,m in zip(legacy,old_m))) for s in (0,1)}
    (out/'TOKEN_METRICS.json').write_text(json.dumps(records,ensure_ascii=False,allow_nan=False))
    save()
    print('A1153A1_TOKEN_SUMMARY',json.dumps({'school':report['school_teacher_forced'],'legacy':report['legacy_slots'],'bpp':report['bpp_original'],'expanded_parity':report['expanded_parity']},allow_nan=False),flush=True)
    # Deterministic TRAIN-only subset, stratified by level. No target-dependent selection.
    genrows=[]
    for level in (1,2):
        subset=[r for r in train if r['level']==level]
        for j in np.linspace(0,len(subset)-1,12,dtype=int):
            genrows.append(dict(subset[j],task=f'school_L{level}'))
    report['generation']={}
    for mode in ('sequential','parallel'):
        outputs,stats=rt.generate('school_'+mode,genrows,tok,recipe,original,hf,backend,mode,cp)
        details=[]
        for r,g in zip(genrows,outputs):
            expected=list(enc(r['q'],r['answer'])[1]);actual=g['ids']
            alternatives=[list(enc(r['q'],v)[1]) for v in r['accepted']]
            def divergence(e):
                return next((i for i,(x,y) in enumerate(zip(e,actual)) if x!=y),
                    min(len(e),len(actual)) if e!=actual else None)
            ds=[divergence(e) for e in alternatives]
            first=None if None in ds else max(ds)
            premature=bool(g['EOS'] and not any(e==actual for e in alternatives)
                and any(e[:len(actual)-1]==actual[:-1] and len(e)>len(actual) for e in alternatives))
            details.append(dict(g,accepted_exact=bool(g['EOS'] and g['answer'] in r['accepted']),
                first_wrong_token=first,premature_eos_on_valid_prefix=premature,
                canonical_target=expected))
        report['generation'][mode]=dict(total=len(details),
            exact=sum(x['accepted_exact'] for x in details),
            premature_eos=sum(x['premature_eos_on_valid_prefix'] for x in details),
            stats=stats,rows=details)
        save()
        print('A1153A1_GENERATION',mode,json.dumps(report['generation'][mode],ensure_ascii=False,allow_nan=False),flush=True)
    report.update(status='completed',immutable=True,
        next_gate='independent-role trace parity and upper-core gradient/physical export preflight')
    save()
    print('A1153A1_SUMMARY',json.dumps({k:v for k,v in report.items() if k!='generation'},ensure_ascii=False),flush=True)

if __name__=='__main__':main()
