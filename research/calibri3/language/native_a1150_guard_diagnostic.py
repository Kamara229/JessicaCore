"""A11.50: exact rejected-epoch replay and native margin diagnosis.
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
    one=[r['id'] for r in train if r['level']==1];two=[r['id'] for r in train if r['level']==2]
    rng=random.Random(20261202);rng.shuffle(one);rng.shuffle(two)
    ordered=one*4+two+one*2;mixed=ordered.copy();rng.shuffle(mixed)
    assert Counter(mixed)==Counter(ordered) and len(ordered)==384
    states={k:copy.deepcopy(model) for k in 'ABCD'}
    margins={k:old_m.copy() for k in states};reserves={k:np.where(old_m>0,np.minimum(old_m*.5,.02),0.) for k in states}
    school_ce0,school_m0=metrics(model,posall);pw=np.array([s[3] for s in posall])
    best={k:float(np.average(school_ce0,weights=pw)) for k in states}
    report['school_train_ce_before']=best['A'];report['status']='training';report['cache_bytes']=cachepath.stat().st_size;save()
    deadline=float(os.environ['C3_JOB_START'])+335*60
    replay_order=list(range(len(legacy)));random.Random(20261203).shuffle(replay_order)
    def train_epoch(m,arm,lr,reserve):
        opt=torch.optim.AdamW(m.parameters(),lr=lr,weight_decay=0)
        order=ordered if arm in 'CD' else mixed;total=0.
        for bi in range(24):
            ids=order[16*bi:16*(bi+1)];pp=[s for rid in ids for s in examples[rid][0]]
            jj=replay_order[len(legacy)*bi//24:len(legacy)*(bi+1)//24];rr=[legacy[j] for j in jj]
            pairs=[p for rid in ids for p in examples[rid][1]] if arm in 'BD' else []
            allrows=[(*s,False,0.) for s in pp]+[(*s,True,float(reserve[j])) for j,s in zip(jj,rr)]
            norm=sum(s[3] for s in allrows);opt.zero_grad(set_to_none=True)
            for slot in (0,1):
                aa=[r for r in allrows if r[1]==slot]
                for i in range(0,len(aa),32):
                    part=aa[i:i+32];z=scores(m,part,slot);y=torch.tensor([r[2] for r in part]);ww=torch.tensor([r[3] for r in part]);gold=z.gather(1,y[:,None])[:,0]
                    rival=z.scatter(1,y[:,None],-torch.inf).amax(1)
                    floor=torch.tensor([r[5] for r in part]);protect=torch.tensor([r[4] and r[5]>0 for r in part])
                    loss=((F.cross_entropy(z,y,reduction='none')+4.*F.relu(floor+.005-(gold-rival))*protect)*ww).sum()/norm
                    assert torch.isfinite(loss);loss.backward();total+=float(loss.detach())
            for i in range(0,len(pairs),32):
                part=pairs[i:i+32];z=scores(m,part,0);a=torch.tensor([r[2] for r in part]);b=torch.tensor([r[3] for r in part])
                loss=.25*F.relu(1.-z.gather(1,a[:,None])[:,0]+z.gather(1,b[:,None])[:,0]).sum()/max(1,len(pairs))
                assert torch.isfinite(loss);loss.backward();total+=float(loss.detach())
            torch.nn.utils.clip_grad_norm_(m.parameters(),5.,error_if_nonfinite=True);opt.step()
        return total/24
    # Reconstruct the sixth rejected epoch from the unchanged parent.
    # This is a bounded diagnostic replay, not an accepted training continuation.
    from .native_c3p4_audit import extract
    report.update(stage='A11.50',status='diagnostic replay',training_performed=False,
        diagnostic_replay_only=True,candidate_accepted=False,diagnoses={},matched_rounds=0)
    reserve=reserves['A']
    anchored=old_m>0
    report['baseline']={
        'cached_native_max_margin_error':float(np.max(np.abs(m-old_m))),
        'cached_native_max_ce_error':float(np.max(np.abs(c-old_ce))),
        'native_correct':int(anchored.sum()),
        'native_min_protected_margin':float(old_m[anchored].min()),
        'baseline_fails_cached_extra_buffer':int((anchored&(m<reserve+.001)).sum()),
        'baseline_fails_actual_native_floor':int((anchored&(old_m<reserve)).sum())}
    def describe(j):
        i,slot,y,weight=legacy[j]
        return dict(sample_index=int(j),prefix_index=int(i),slot=int(slot),target_id=int(y),
            target=backend.decode([int(y)],skip_special_tokens=False),weight=float(weight),
            prefix=backend.decode(list(prefixes[i]),skip_special_tokens=False),
            native_baseline_margin=float(old_m[j]),cached_baseline_margin=float(m[j]),
            required_floor=float(reserve[j]),extra_screen_floor=float(reserve[j]+.001))
    def grad_margin(mod,j):
        i,slot,y,weight=legacy[j]
        z=scores(mod,[legacy[j]],slot)[0]
        other=z.detach().clone();other[y]=-torch.inf
        rival=int(other.argmax())
        # A slot-specific graph deliberately has no dependency on the other
        # slot's parameters. Materialize only structurally inactive gradients.
        params=tuple(mod.named_parameters())
        g=torch.autograd.grad(z[y]-z[rival],tuple(p for _,p in params),allow_unused=True)
        for (name,p),v in zip(params,g):
            assert name.startswith(('heads.0.','heads.1.')),name
            assert (v is None)==(not name.startswith(f'heads.{slot}.')),name
            if v is not None:assert torch.isfinite(v).all(),name
        return tuple(torch.zeros_like(p) if v is None else v for (_,p),v in zip(params,g)),rival
    def vec(gg):
        return torch.cat([x.detach().reshape(-1).double() for x in gg])
    save()
    expected={'A':.6067972341826173,'B':.6068091342539778,'C':.6068488381523776,'D':.6068521787280624}
    for arm in 'ABCD':
        trial=copy.deepcopy(model)
        lr=.001*(.5**5)
        loss=train_epoch(trial,arm,lr,reserve)
        cand=copy.deepcopy(model)
        with torch.no_grad():
            for p,a,b in zip(cand.parameters(),model.parameters(),trial.parameters()):
                p.copy_((a+(b-a)*.03125).half().float())
        cc,cm=metrics(cand,legacy);lc=float(np.average(cc,weights=w))
        cached_lost=anchored&(cm<=0)
        cached_fail=anchored&(cm<reserve+.001)
        no_buffer_fail=anchored&(cm<reserve)
        replay_match=bool(abs(lc-expected[arm])<1e-6 and int(cached_lost.sum())==0 and int(cached_fail.sum())==1)
        path=out/f'{arm}_REJECTED_DIAGNOSTIC_HEAD.bin';cand.save(path)
        # Native authority: evaluate every legacy sample, even if surrogate
        # rejected it. Never install/promote these heads.
        nc,nm=train_values(rt,f'A1150_{arm}_native',prefixes[:846],legacy,tok,recipe,path,cp)
        nce=float(np.average(nc,weights=w))
        nlost=anchored&(nm<=0);nf=anchored&(nm<reserve)
        sc,sm=metrics(cand,posall);school_ce=float(np.average(sc,weights=pw))
        # Persist native measurements BEFORE optional gradient diagnostics.
        report['diagnoses'][arm]=dict(status='native_checked_gradient_pending',
            reproduces_archived_screen=replay_match,head_sha=sha(path),
            cached_lost=int(cached_lost.sum()),cached_extra_fail=int(cached_fail.sum()),
            cached_unbuffered_fail=int(no_buffer_fail.sum()),native_lost=int(nlost.sum()),
            native_reserve_fail=int(nf.sum()),native_correct=int((nm>0).sum()),
            native_legacy_ce=nce,native_guard_pass=bool(not nlost.any() and not nf.any() and nce<=legacy_ce+1e-8),
            school_cached_ce_before=best['A'],school_cached_ce_after=school_ce,
            blockers=[dict(describe(j),native_candidate_margin=float(nm[j]),cached_candidate_margin=float(cm[j]))
                for j in np.flatnonzero(cached_fail|nf|nlost)])
        report['training_performed']=True
        save()
        # Capture blockers and physical update direction. School gradient
        # is evaluated on one fixed, deterministic TRAIN-only probe batch.
        selected=np.flatnonzero(cached_fail|nf|nlost)
        probe=posall[:32]
        school_terms=[]
        for slot in (0,1):
            part=[x for x in probe if x[1]==slot]
            if not part:continue
            z=scores(model,part,slot);y=torch.tensor([x[2] for x in part])
            ww=torch.tensor([x[3] for x in part])
            school_terms.append((F.cross_entropy(z,y,reduction='none')*ww).sum())
        names=tuple(model.named_parameters())
        probe_slots={x[1] for x in probe}
        raw_grad=torch.autograd.grad(sum(school_terms)/sum(x[3] for x in probe),tuple(p for _,p in names),allow_unused=True)
        for (name,p),v in zip(names,raw_grad):
            assert name.startswith(('heads.0.','heads.1.')),name
            assert (v is None)==(int(name.split('.')[1]) not in probe_slots),name
            if v is not None:assert torch.isfinite(v).all(),name
        school_grad=tuple(torch.zeros_like(p) if v is None else v for (_,p),v in zip(names,raw_grad))
        delta=[b.detach()-a.detach() for a,b in zip(model.parameters(),cand.parameters())]
        dv=vec(delta);sg=vec(school_grad)
        details=[]
        for j in selected[:64]:
            row=describe(j);g,rival=grad_margin(model,j);gv=vec(g)
            norm=float(gv.norm()*sg.norm())
            row.update(cached_candidate_margin=float(cm[j]),native_candidate_margin=float(nm[j]),
                candidate_error=float(cm[j]-nm[j]),cached_extra_fail=bool(cached_fail[j]),
                actual_native_fail=bool(nf[j]),cached_unbuffered_fail=bool(no_buffer_fail[j]),
                baseline_cached_rival_id=rival,baseline_cached_rival=backend.decode([rival],skip_special_tokens=False),
                linearized_margin_change=float(gv@dv),
                actual_margin_change=float(nm[j]-old_m[j]),
                school_probe_gradient_cosine=float(gv@sg)/norm if norm else None,
                group_linearized_contributions=[float((a.detach().double()*b.detach().double()).sum()) for a,b in zip(g,delta)])
            details.append(row)
        result=dict(reproduces_archived_screen=replay_match,lr=lr,alpha=.03125,diagnostic_steps=24,
            train_loss=loss,head_sha=sha(path),cached_legacy_ce=lc,native_legacy_ce=nce,
            cached_lost=int(cached_lost.sum()),cached_extra_fail=int(cached_fail.sum()),
            cached_unbuffered_fail=int(no_buffer_fail.sum()),native_lost=int(nlost.sum()),
            native_reserve_fail=int(nf.sum()),native_correct=int((nm>0).sum()),
            native_guard_pass=bool(not nlost.any() and not nf.any() and nce<=legacy_ce+1e-8),
            max_candidate_margin_error=float(np.max(np.abs(cm-nm))),
            school_cached_ce_before=best['A'],school_cached_ce_after=school_ce,
            school_cached_correct_before=int((school_m0>0).sum()),school_cached_correct_after=int((sm>0).sum()),
            blockers_total=len(selected),blockers=details,gradient_parameter_names=[n for n,p in model.named_parameters()])
        report['diagnoses'][arm]=result;report['training_performed']=True
        assert all(sha(p)==h for p,h in immutable.items())
        save();print('A1150_DIAG',arm,json.dumps(result,ensure_ascii=False),flush=True)
    report.update(status='completed',immutable=True,candidate_accepted=False,
        diagnostic_steps=96,exam_accessed=False)
    save()
if __name__=='__main__':main()
