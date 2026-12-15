"""A11.49: six-hour guarded head-only 2x2 school-course pilot.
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
    data=school();train=data['TRAIN'];dev=data['DEV']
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
    epoch=0
    while time.time()<deadline-35*60:
        epoch+=1
        for arm in 'ABCD':
            if time.time()>deadline-12*60:break
            old=states[arm];trial=copy.deepcopy(old)
            lr=.001*(.5**min(6,sum(not r['committed'] for r in report['arms'][arm])))
            trainloss=train_epoch(trial,arm,lr,reserves[arm]);report['training_performed']=True
            entry=dict(epoch=epoch,steps=24,train_loss=trainloss,lr=lr,committed=False,attempts=[])
            for alpha in (1.,.5,.25,.125,.0625,.03125):
                cand=copy.deepcopy(old)
                with torch.no_grad():
                    for p,a,b in zip(cand.parameters(),old.parameters(),trial.parameters()):p.copy_((a+(b-a)*alpha).half().float())
                c,mm=metrics(cand,legacy);lc=float(np.average(c,weights=w))
                lost=int(((margins[arm]>0)&(mm<=0)).sum());fail=int(((reserves[arm]>0)&(mm<reserves[arm]+.001)).sum())
                entry['attempts'].append(dict(alpha=alpha,cached_lost=lost,cached_reserve_fail=fail,cached_legacy_ce=lc))
                if lost or fail or lc>legacy_ce+.00001:continue
                sc,sm=metrics(cand,posall);val=float(np.average(sc,weights=pw))
                if val>=best[arm]-1e-7:continue
                path=out/f'{arm}_round{epoch}_trial.bin';cand.save(path)
                nc,nm=train_values(rt,f'{arm}_{epoch}_native',prefixes[:846],legacy,tok,recipe,path,cp)
                nce=float(np.average(nc,weights=w))
                ok=not ((margins[arm]>0)&(nm<=0)).any() and not ((reserves[arm]>0)&(nm<reserves[arm])).any() and nce<=legacy_ce+1e-8
                entry['attempts'][-1].update(native_guard=bool(ok),native_ce=nce,native_correct=int((nm>0).sum()),school_train_ce=val)
                if not ok:path.unlink();continue
                states[arm]=cand;margins[arm]=nm;reserves[arm]=np.maximum(reserves[arm],np.where(nm>0,np.minimum(nm*.5,.02),0.));best[arm]=val
                target=out/f'{arm}_round{epoch}_GUARDED_HEAD.bin';path.rename(target)
                entry.update(committed=True,school_train_ce=val,native_correct=int((nm>0).sum()),native_ce=nce,sha256=sha(target),file=target.name);break
            report['arms'][arm].append(entry)
            assert all(sha(p)==h for p,h in immutable.items())
            save();print('A1149_ROUND',arm,json.dumps(entry),flush=True)
        report['matched_rounds']=min(len(x) for x in report['arms'].values());save()
        if report['matched_rounds']>=6 and all(not any(r['committed'] for r in hist[-6:]) for hist in report['arms'].values()):
            report['stop_reason']='six matched rounds without guarded progress';break
    report['status']='final native evaluation';save()
    for arm in 'ABCD':
        hist=[x for x in report['arms'][arm] if x['epoch']<=report['matched_rounds'] and x['committed']]
        path=out/hist[-1]['file'] if hist else expanded;summary={}
        for mode in ('sequential','parallel'):
            rows=[dict(r,task='school_class_'+str(r['level'])) for r in dev]
            ans,st=rt.generate(f'{arm}_{mode}_dev',rows,tok,recipe,path,hf,backend,mode,copy=cp)
            score={str(k):sum(x['EOS'] and x['answer'] in r['accepted'] for x,r in zip(ans,dev) if r['level']==k) for k in (1,2)}
            gen,rs=rt.generate(f'{arm}_{mode}_replay',replay,tok,recipe,path,hf,backend,mode,copy=cp)
            summary[mode]=dict(dev=score,eos=sum(x['EOS'] for x in ans),replay=sum(x['exact_EOS'] for x in gen),stats=st)
            (out/f'{arm}_{mode}_DEV.json').write_text(json.dumps(ans,ensure_ascii=False,indent=2))
        report.setdefault('final',{})[arm]=dict(head_sha=sha(path),results=summary);save()
    assert all(sha(p)==h for p,h in immutable.items())
    report.update(status='completed',immutable=True,stop_reason=report.get('stop_reason','six-hour job budget'),candidate_accepted=False);save()
if __name__=='__main__':main()
