"""A11.51: constrained physical update on four archived rejected heads.
Core/GT/NRA3/NPA1/role remain frozen. No EXAM, no promotion."""
import copy, hashlib, json, os, random, struct, time
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from torch.nn import functional as F
from tokenizers import Tokenizer
from transformers import AutoTokenizer
from .native_language_train import curriculum
from .native_composition_corpus import dataset
from .native_augmented_composition_corpus import augmentation
from .native_balanced_binding_corpus import balanced
from .native_arch_language_train import Heads
from .native_route_audit import build_routes
from .native_route_learning import train_values
from .native_text_bridge import TextRuntime
from .native_c3p4_readout import C3P4Readout
from research.calibri2.fusion_growth.g44_512_joint import suite

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
SUB=('Мама','Папа','Анна','Олег','Девочка','Мальчик','Учитель','Врач')
OBJ=('книгу','сумку','чашку','коробку','ручку','тетрадь','игрушку','газету')
VERB=('берёт','несёт','держит','видит')
def group(s,o):
    n=(s+o)%8
    return 'TRAIN' if n<6 else ('DEV' if n==6 else 'EXAM')
def sent(s,o,v):return f'{SUB[s]} {VERB[v]} {OBJ[o]}.'
def school():
    rows={k:[] for k in ('TRAIN','DEV')}
    def add(split,level,key,query,positives,negatives,roles=None):
        rows[split].append(dict(id=key,split=split,level=level,q=query,answer=positives[0],accepted=positives,negatives=negatives if split=='TRAIN' else [],roles=roles,cap=40))
    vocab=[(x,'человек') for x in SUB]+[(x,'предмет') for x in OBJ]+[(x,'действие') for x in VERB]
    for i,(word,kind) in enumerate(vocab):
        for split,template in zip(rows,('Определи категорию слова «{}»: человек, предмет или действие. Ответь одним словом.','К какой группе относится «{}»? Выбери: предмет, действие, человек.')):
            add(split,1,f'L1-{split}-{i}',template.format(word),[kind],[dict(text=k,error='category') for k in ('человек','предмет','действие') if k!=kind])
    for s,a in enumerate(SUB):
        for o,c in enumerate(OBJ):
            if s<4 and o<4:continue
            split=group(s,o)
            if split=='EXAM':continue
            for v,b in enumerate(VERB):
                good=sent(s,o,v);alt=f'{c.capitalize()} {b} {a.lower() if s in (0,1,4,5,6,7) else a}.'
                neg=[]
                for tag,values in (() if split!='TRAIN' else (('subject',[(j,o,v) for j in range(len(SUB)) if j!=s]),('object',[(s,j,v) for j in range(len(OBJ)) if j!=o]),('action',[(s,o,j) for j in range(len(VERB)) if j!=v]))):
                    j,k,l=next(t for t in values if group(t[0],t[1])==split and not (t[0]<4 and t[1]<4))
                    neg.append(dict(text=sent(j,k,l),error=tag))
                neg.append(dict(text=f'{a} {b}.',error='missing_object'))
                neg.append(dict(text=good[:-1],error='punctuation'))
                templates={'TRAIN':('Кто: {a}. Действие: {b}. Объект: {c}. Напиши одно полное предложение с точкой.','Объект: {c}; кто: {a}; действие: {b}. Вырази эту мысль одним предложением с точкой.'),'DEV':('Объедини в предложение слова: {b}, {c}, {a}. Сохрани смысл и поставь точку.',)}
                for n,t in enumerate(templates[split]):
                    add(split,2,f'L2-{split}-{s}-{o}-{v}-{n}',t.format(a=a,b=b,c=c),[good,alt],neg,dict(subject=a,action=b,object=c))
    for k,h in [('TRAIN','e0f762428568384871ee0a4b0ee37103e3f34331ef4c28f13309533bed1fc0ac'),('DEV','8da06868e8188c81eb116a6b17d838809c3e06187b38b5f21fb68476b29234de')]:
        raw=(json.dumps(rows[k],ensure_ascii=False,sort_keys=True,indent=2)+'\n').encode()
        assert hashlib.sha256(raw).hexdigest()==h
    assert len(rows['TRAIN'])==284 and len(rows['DEV'])==48
    return rows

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
    old_ce,old_m=train_values(rt,'legacy_reference',prefixes[:846],legacy,tok,recipe,expanded,cp)
    w=np.array([s[3] for s in legacy]);legacy_ce=float(np.average(old_ce,weights=w))
    assert int((old_m>0).sum())==1049 and abs(legacy_ce-0.6071520544005382)<1e-8
    denom=json.loads((inputs/'vocab'/'VOCAB_REPORT.json').read_text())['fixed_denominator']
    bpp=8*sum(p.stat().st_size for p in [*plans,role,cp,recipe,tok,exe,expanded])/denom;assert bpp<=.7
    report=dict(stage='A11.49',checkpoint='A10.15',scope='frozen core, trainable compact C3L2 head only',legacy_correct=1049,legacy_ce=legacy_ce,bpp=bpp,training_performed=False,exam_accessed=False,candidate_accepted=False,arms={k:[] for k in 'ABCD'},status='capturing TRAIN-only cache',matched_rounds=0)
    def save():
        tmp=out/'REPORT.tmp';tmp.write_text(json.dumps(report,ensure_ascii=False,indent=2));tmp.replace(out/'REPORT.json')
    save()
    base,contexts,cachepath,stats=rt.context_features(prefixes,tok,recipe,53248)
    readout=C3P4Readout(cp.read_bytes())
    def scores(m,part,slot):
        ii=[int(t[0]) for t in part];lengths=[len(prefixes[i]) for i in ii];t=max(lengths)
        h=torch.from_numpy(np.stack([base[i][320*slot:320*(slot+1)] for i in ii]))
        z=torch.from_numpy(np.stack([base[i][640+slot*53248:640+(slot+1)*53248] for i in ii]))
        ctx=torch.zeros(len(ii),t,320);ids=torch.zeros(len(ii),t,dtype=torch.long)
        for j,i in enumerate(ii):
            ctx[j,:lengths[j]]=torch.from_numpy(np.array(contexts[i],copy=True));ids[j,:lengths[j]]=torch.tensor(prefixes[i])
        valid=torch.arange(t)[None,:]<torch.tensor(lengths)[:,None]
        return readout(z.index_add(1,m.ids,m.heads[slot](h)),h,ctx,ids,valid,slot)
    @torch.no_grad()
    def metrics(m,rows):
        ce=np.empty(len(rows));ma=np.empty(len(rows))
        for slot in (0,1):
            js=[j for j,s in enumerate(rows) if s[1]==slot]
            for k in range(0,len(js),32):
                jj=js[k:k+32];part=[rows[j] for j in jj];z=scores(m,part,slot);y=torch.tensor([s[2] for s in part]);gold=z.gather(1,y[:,None])[:,0]
                ce[jj]=(z.double().logsumexp(1)-gold.double()).numpy();ma[jj]=(gold-z.scatter(1,y[:,None],-torch.inf).amax(1)).numpy()
        return ce,ma
    c,m=metrics(model,legacy)
    assert np.max(np.abs(m-old_m))<.002 and np.max(np.abs(c-old_ce))<.002
    # Reuse exact archived rejected physical heads; no new epoch or DEV fit.
    from scipy.optimize import minimize
    report.update(stage='A11.51',status='projection',training_performed=False,
        projection_only=True,candidate_accepted=False,diagnoses={},matched_rounds=0)
    anchored=old_m>0
    reserve=np.where(anchored,np.minimum(old_m*.5,.02),0.)
    native_slack=old_m-reserve
    # Account for the measured baseline surrogate error. The final gate
    # remains full native, without the A11.49 artificial +.001 floor.
    base_cached_m=m.copy()
    guard_cushion=np.where(anchored,np.minimum(.0002,native_slack*.25),0.)
    assert np.all(native_slack[anchored]>0)
    prior_dir=inputs/'a1150'
    def unique(name):
        p=list(prior_dir.rglob(name));assert len(p)==1,(name,p)
        return p[0]
    prior=json.loads(unique('REPORT.json').read_text())
    assert prior['stage']=='A11.50' and prior['status']=='completed' and prior['immutable']
    hashes={'A':'8a5879db863e8bc65e741e38551f1aae51c6aeb32c7cdb1e41480d8193016bb5',
            'B':'177978f5e70e31c0ea5cc96ffda733bc02abc63c4373a41c0ad7354a8b6c60ff',
            'C':'767ceac376496ae5a3d469073a40e514f45cd48c22fde2e6bebfed1b1b2db9e9',
            'D':'76bfdd266d62aaa9f60c413daa9832ba2cc85bec2c00a5281dba03ae114d2345'}
    def read_head(path):
        raw=path.read_bytes();assert struct.unpack_from('<4sII',raw)==(b'C3L2',53248,206)
        dst=copy.deepcopy(model);off=12
        with torch.no_grad():
            for h in dst.heads:
                h.down.weight.copy_(torch.from_numpy(np.frombuffer(raw[off:off+40960],dtype='<f2').astype('f4').reshape(64,320)));off+=40960
                for j,k in enumerate(active):
                    assert struct.unpack_from('<H',raw,off)[0]==k
                    a=np.frombuffer(raw[off+2:off+132],dtype='<f2').astype('f4');off+=132
                    h.up.weight[j].copy_(torch.from_numpy(a[:64]));h.up.bias[j].copy_(torch.tensor(a[64]))
        assert off==len(raw)
        return dst
    names=tuple(model.named_parameters())
    def vec(mod):
        return np.concatenate([p.detach().numpy().reshape(-1).astype('f8') for p in mod.parameters()])
    rootvec=vec(model)
    def materialize(delta):
        mod=copy.deepcopy(model);off=0
        with torch.no_grad():
            for p in mod.parameters():
                n=p.numel()
                p.copy_(torch.from_numpy((rootvec[off:off+n]+delta[off:off+n]).astype('f4').reshape(tuple(p.shape))).half().float())
                off+=n
        assert off==len(delta)
        return mod
    jac_cache={}
    def jacobian(j):
        if j in jac_cache:return jac_cache[j]
        i,slot,y,_=legacy[j]
        z=scores(model,[legacy[j]],slot)[0]
        other=z.detach().clone();other[y]=-torch.inf;rival=int(other.argmax())
        gg=torch.autograd.grad(z[y]-z[rival],tuple(p for _,p in names),allow_unused=True)
        for (name,p),v in zip(names,gg):
            assert name.startswith(('heads.0.','heads.1.'))
            assert (v is None)==(not name.startswith(f'heads.{slot}.')),name
            if v is not None:assert torch.isfinite(v).all()
        ans=np.concatenate([(torch.zeros_like(p) if v is None else v).detach().numpy().reshape(-1).astype('f8') for (_,p),v in zip(names,gg)])
        jac_cache[j]=ans
        return ans
    def project_step(delta,jac,slack):
        # Same normalized dual projection as the synthetic A11.51 proof.
        j=np.asarray(jac,dtype=np.float64);s=np.asarray(slack,dtype=np.float64)
        assert j.shape==(len(s),len(delta)) and np.isfinite(j).all() and np.isfinite(s).all() and (s>=0).all()
        lengths=np.linalg.norm(j,axis=1);keep=lengths>0
        a=j[keep]/lengths[keep,None];b=-s[keep]/lengths[keep]
        if not len(a) or np.min(a@delta-b)>=-1e-9:return delta.copy(),dict(status='unchanged',active=0)
        gram=a@a.T;q=a@delta-b
        def objective(lam):
            v=gram@lam
            return float(.5*lam@v+q@lam),v+q
        res=minimize(objective,np.zeros(len(a)),jac=True,method='L-BFGS-B',bounds=[(0,None)]*len(a),
             options={'maxiter':3000,'ftol':1e-15,'gtol':1e-11,'maxls':50})
        lam=res.x.copy();residual=gram@lam+q
        for _ in range(3000):
            if np.min(residual)>=-1e-11 and np.max(np.abs(residual[lam>1e-9]),initial=0.)<=1e-11:break
            for k in range(len(lam)):
                change=max(-lam[k],-residual[k]/gram[k,k]);lam[k]+=change;residual+=gram[:,k]*change
        d=delta+a.T@lam;radius=np.linalg.norm(delta);norm=np.linalg.norm(d)
        if norm>radius and norm>0:d*=radius/norm
        v=a@d-b
        if not np.isfinite(d).all() or np.min(v)<-1e-9 or float(d@delta)<=0:
            return None,dict(status='no_certified_step',min_normalized_slack=float(np.min(v)))
        return d,dict(status='projected',active=int((lam>1e-9).sum()),iterations=int(res.nit),relative_norm=float(np.linalg.norm(d)/radius),min_normalized_slack=float(np.min(v)))
    school_samples=[(i-846,slot,y,weight) for i,slot,y,weight in posall]
    school_prefixes=prefixes[846:]
    pw=np.array([x[3] for x in posall])
    sc0,sm0=train_values(rt,'A1151_school_baseline',school_prefixes,school_samples,tok,recipe,expanded,cp)
    school_ce0=float(np.average(sc0,weights=pw));school_correct0=int((sm0>0).sum())
    report['baseline']={'native_legacy_ce':legacy_ce,'native_legacy_correct':1049,
        'native_school_ce':school_ce0,'native_school_correct':school_correct0,
        'school_samples':len(school_samples),'school_prefixes':len(school_prefixes),
        'protected_sample_index':458,'protected_floor':float(reserve[458]),
        'protected_baseline_margin':float(old_m[458]),'max_baseline_margin_error':float(np.max(np.abs(m-old_m)))}
    save()
    for arm in 'ABCD':
        p=unique(f'{arm}_REJECTED_DIAGNOSTIC_HEAD.bin')
        assert sha(p)==hashes[arm]==prior['diagnoses'][arm]['head_sha']
        assert prior['diagnoses'][arm]['reproduces_archived_screen'] and prior['diagnoses'][arm]['native_reserve_fail']==1
        oldtrial=read_head(p);delta=vec(oldtrial)-rootvec
        c0,mm0=metrics(oldtrial,legacy)
        pred=old_m+(mm0-base_cached_m)
        violated=np.flatnonzero(anchored&(pred<reserve+guard_cushion))
        assert 458 in violated
        # A proposed physical displacement is corrected, not a raw gradient.
        # Iteratively add actual cached violations and tighten only constraints
        # that still fail after fp16 rounding. Parent remains untouched.
        constraints={int(j):float(native_slack[j]-guard_cushion[j]) for j in violated}
        entry=dict(source_sha=sha(p),source_norm=float(np.linalg.norm(delta)),attempts=[],
             native_guard_pass=False,school_gain_verified=False,status='searching')
        report['diagnoses'][arm]=entry;save()
        for attempt in range(8):
            idx=sorted(constraints)
            if len(idx)>64:entry['stop_reason']='active-set limit';break
            jac=np.stack([jacobian(j) for j in idx])
            d,info=project_step(delta,jac,[constraints[j] for j in idx])
            if d is None:entry['attempts'].append(dict(attempt=attempt,**info));break
            cand=materialize(d);physical=vec(cand)-rootvec
            cc,mm=metrics(cand,legacy);pred=old_m+(mm-base_cached_m)
            bad=np.flatnonzero(anchored&(pred<reserve+guard_cushion))
            ce=float(np.average(cc,weights=w))
            ar=dict(attempt=attempt,active_indices=idx,projection=info,
                physical_norm=float(np.linalg.norm(physical)),physical_delta_change=float(np.linalg.norm(physical-delta)),
                physical_alignment=float(physical@delta/(np.linalg.norm(physical)*np.linalg.norm(delta))) if np.linalg.norm(physical)>0 else None,
                linearized_margin_458=float(old_m[458]+jacobian(458)@physical),
                predicted_margin_458=float(pred[458]),cached_legacy_ce=ce,cached_violations=[int(j) for j in bad])
            entry['attempts'].append(ar);save()
            if len(bad):
                for j in bad:
                    j=int(j);deficit=float(reserve[j]+guard_cushion[j]-pred[j])
                    cap=float(native_slack[j]-guard_cushion[j])
                    constraints[j]=max(0.,min(cap,constraints.get(j,cap)-deficit-.0001))
                continue
            if not np.linalg.norm(physical):entry['stop_reason']='rounded zero';break
            if ce>legacy_ce+.00001:entry['stop_reason']='cached old CE regression';break
            path=out/f'{arm}_projected_{attempt}_DIAGNOSTIC_HEAD.bin';cand.save(path)
            nc,nm=train_values(rt,f'A1151_{arm}_{attempt}_legacy',prefixes[:846],legacy,tok,recipe,path,cp)
            nce=float(np.average(nc,weights=w));lost=anchored&(nm<=0);fail=anchored&(nm<reserve)
            ok=not lost.any() and not fail.any() and nce<=legacy_ce+1e-8
            ar.update(head_sha=sha(path),native_legacy_ce=nce,native_correct=int((nm>0).sum()),
                native_lost=int(lost.sum()),native_reserve_fail=int(fail.sum()),native_margin_458=float(nm[458]),
                native_guard_pass=bool(ok),native_bad_indices=np.flatnonzero(fail|lost).tolist())
            save()
            if not ok:
                if nce>legacy_ce+1e-8:entry['stop_reason']='native old CE regression';break
                for j in np.flatnonzero(fail|lost):
                    j=int(j);cap=float(native_slack[j]-guard_cushion[j])
                    constraints[j]=max(0.,min(cap,constraints.get(j,cap)-float(reserve[j]-nm[j])-.0002))
                continue
            entry.update(native_guard_pass=True,head_sha=sha(path),head_file=path.name,native_legacy_ce=nce,
                native_margin_458=float(nm[458]),native_legacy_correct=int((nm>0).sum()),status='school_check')
            save()
            sc,sm=train_values(rt,f'A1151_{arm}_{attempt}_school',school_prefixes,school_samples,tok,recipe,path,cp)
            sce=float(np.average(sc,weights=pw));correct=int((sm>0).sum())
            entry.update(native_school_ce=sce,native_school_ce_gain=school_ce0-sce,native_school_correct=correct,
                school_gain_verified=bool(sce<school_ce0-1e-7 and correct>=school_correct0),
                native_school_lost=int(((sm0>0)&(sm<=0)).sum()),
                native_school_gained=int(((sm0<=0)&(sm>0)).sum()),status='diagnostic_complete')
            save();break
        assert all(sha(p)==h for p,h in immutable.items())
        if entry['status']=='searching':entry['status']='no_certified_projection'
        save();print('A1151_DIAG',arm,json.dumps(entry,ensure_ascii=False),flush=True)
    report.update(status='completed',immutable=True,candidate_accepted=False,exam_accessed=False,
        native_guard_pass_count=sum(x['native_guard_pass'] for x in report['diagnoses'].values()),
        school_gain_verified_count=sum(x['school_gain_verified'] for x in report['diagnoses'].values()))
    save()
if __name__=='__main__':main()
