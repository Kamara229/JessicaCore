"""A11.53a.2: isolate full-prefix layer traces with independent roles.
No weights updated. Trace output is diagnostic, not proof of causality.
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

import os,shutil,subprocess
from .native_route_source import SOURCES,patch_base_routes,replace_once
from .native_route_audit import compare

def build_trace(out):
    root=Path(__file__).resolve().parent
    scratch=out/'trace_src';scratch.mkdir()
    sources=(*SOURCES,'native_a910_independent_roles.c')
    for p in root.glob('*.h'):shutil.copy2(p,scratch/p.name)
    for name in sources:shutil.copy2(root/name,scratch/name)
    patch_base_routes(scratch)
    p=scratch/'native_architecture.c'
    replace_once(p,'static int forward(C3Runtime', '''static int a1153_capture(FILE *f,const float *h,const float *carry,size_t t){
    if(!f)return 0;
    return fwrite(h,sizeof(float),t*H,f)!=t*H ||
           fwrite(carry,sizeof(float),t*GT_RANK,f)!=t*GT_RANK;
}
static int forward(C3Runtime''')
    replace_once(p,'    int rc=2;if(!h||!carry||!logits)goto done;', '''    FILE *trace_file=NULL;
    int rc=2;if(!h||!carry||!logits)goto done;
    const char *trace_path=getenv("C3_A1153_TRACE");
    if(trace_path){
        trace_file=fopen(trace_path,"ab");
        uint32_t n=(uint32_t)t;
        if(!trace_file||fwrite(&n,sizeof n,1,trace_file)!=1)goto done;
    }''')
    for anchor in (
        '        }else if(core_layer(&r->bank,&r->core.layer[l],h,t,r->core.epsilon,r->core.theta))goto done;',
        '        legacy_donor(&r->legacy,h,t,l);',
        '        if(tunnel_layer(&r->tunnel,h,carry,t,l))goto done;',
        '        if(l==5)c3_l6(&r->adapters,h,t);',
        '        if(nra_observe(&r->nra,h,t,l))goto done;'):
        replace_once(p,anchor,anchor+'\n        if(a1153_capture(trace_file,h,carry,t))goto done;')
    replace_once(p,'done:free(h);','done:if(trace_file&&fclose(trace_file))rc=3;free(h);')
    exe=out/'native_a1153_trace_plain'
    subprocess.run(['cc','-O3','-march=native','-ffp-contract=off','-fopenmp',
        '-DC3_BATCH','-DC3_CONTEXT=256','-DCALIBRI_A910_INDEPENDENT_ROLES',
        '-I',str(scratch),*[str(scratch/n) for n in sources],'-lm','-lpcre2-8','-lz','-o',str(exe)],check=True)
    return exe

def main():
    out=Path('trace_results').resolve();out.mkdir(exist_ok=True)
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
    # Matched school TRAIN prefixes: first prediction and first continuation
    # per example across both levels. Selection is independent of observed error.
    cases=[]
    for level in (1,2):
        subset=[r for r in train if r['level']==level]
        for j in np.linspace(0,len(subset)-1,8,dtype=int):
            r=subset[j];p,g=enc(r['q'],r['answer'])
            for k in range(min(2,len(g))):
                cases.append(dict(id=r['id'],level=level,position=k,
                    prefix=list(p)+list(g[:k]),target=int(g[k]),
                    target_slot1=int(g[k+1]) if k+1<len(g) else None))
    ps=[r['prefix'] for r in cases]
    plain=build_routes(out,False,independent_roles=True)
    trace=build_trace(out)
    env={'C3_A910_ROLE_PLAN':str(role),'OMP_NUM_THREADS':'2','OMP_DYNAMIC':'FALSE'}
    trace_path=out/'LAYER_TRACE.bin'
    assert not trace_path.exists()
    cached_rows=extract(rt,'cached',ps,tok,recipe,original,'context_scores',cp)
    plain_rows=extract(TextRuntime(plain,plans,out,env),'plain',ps,tok,recipe,original,'context_scores',cp)
    trace_rows=extract(TextRuntime(trace,plans,out,{**env,'C3_A1153_TRACE':str(trace_path)}),
        'trace',ps,tok,recipe,original,'context_scores',cp)
    instrument=compare(plain_rows,trace_rows)
    cache=compare(cached_rows,trace_rows)
    parity=bool(instrument['bitwise_equal'] and cache['top1_equal'] and
        max(cache[k] for k in ('max_logits_abs','max_hidden_abs','max_context_abs'))<.002)
    stages=('core','donor','tunnel','legacy_expand_adapter','nra')
    report=dict(stage='A11.53a.2',status='parity_checked',checkpoint='A10.15',
        candidate_accepted=False,training_performed=False,exam_accessed=False,dev_scored=False,
        cases=len(cases),instrument_parity=instrument,cached_parity=cache,
        parity_pass=parity,trace_stages=stages,trace_layers=12)
    def save():
        assert all(sha(p)==h for p,h in immutable.items())
        report['immutable']=True
        (out/'REPORT.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False))
    save()
    assert parity,report
    # Binary trace: per prefix uint32 length, then 12 x 5 records
    # of complete [t,320] hidden and [t,32] tunnel carry, in execution order.
    summaries=[]
    with trace_path.open('rb') as f:
        for case,row in zip(cases,trace_rows):
            t,=struct.unpack('<I',f.read(4));assert t==len(case['prefix'])
            previous=None;layers=[]
            for l in range(12):
                data={}
                for stage in stages:
                    h=np.frombuffer(f.read(t*320*4),dtype='<f4').reshape(t,320)
                    z=np.frombuffer(f.read(t*32*4),dtype='<f4').reshape(t,32)
                    assert np.isfinite(h).all() and np.isfinite(z).all()
                    data[stage]=(h,z)
                def delta(a,b):
                    d=(a.astype(np.float64)-b.astype(np.float64))
                    return float(np.linalg.norm(d[-1]))
                metrics={stage:float(np.linalg.norm(h[-1].astype(np.float64))) for stage,(h,z) in data.items()}
                metrics.update(donor_delta=delta(data['core'][0],data['donor'][0]),
                    gt_delta=delta(data['donor'][0],data['tunnel'][0]),
                    nra_delta=delta(data['legacy_expand_adapter'][0],data['nra'][0]),
                    carry_norm=float(np.linalg.norm(data['nra'][1][-1].astype(np.float64))))
                if previous is not None:metrics['core_delta']=delta(previous,data['core'][0])
                previous=data['nra'][0]
                layers.append(metrics)
            def target_metric(slot,target):
                if target is None:return None
                scores=row[1][slot];gold=float(scores[target]);wrong=np.delete(scores,target)
                return dict(pred=int(scores.argmax()),rank=1+int((scores>gold).sum()),
                    margin=gold-float(wrong.max()))
            summaries.append(dict(case,slot0=target_metric(0,case['target']),
                slot1=target_metric(1,case['target_slot1']),layers=layers))
        assert not f.read(1)
    report['layer_means']=[{key:float(np.mean([r['layers'][i][key] for r in summaries]))
        for key in summaries[0]['layers'][i]} for i in range(12)]
    report['trace_sha256']=sha(trace_path)
    report['trace_bytes']=trace_path.stat().st_size
    report['status']='completed'
    report['interpretation']='stage deltas are descriptive; no causal attribution or gradient proof'
    (out/'CASES.json').write_text(json.dumps(summaries,ensure_ascii=False,indent=2,allow_nan=False))
    save()
    print('A1153A2_SUMMARY',json.dumps(report,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
