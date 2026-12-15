"""A11.55b: constrained native GT/NRA control optimization with frozen H core.
Re-attest cumulative retention; no promotion, DEV scoring or EXAM.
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
    out=Path('component_search_results').resolve();out.mkdir(exist_ok=True)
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
    report=dict(stage='A11.55b',checkpoint='A11.54h',status='attestation',
        candidate_accepted=False,training_performed=True,dev_scored=False,exam_accessed=False,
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
            print('A1155B_ATTEST',stage,label,json.dumps(d),flush=True)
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
    # Reuse the attested native finite differences from the pinned A11.55a
    # run. All decisions use TRAIN only; the H bank remains immutable.
    from scipy.optimize import linprog
    probe_path=inputs/'probe55'/'REPORT.json'
    source=json.loads(probe_path.read_text())
    assert source['stage']=='A11.55a' and source['status']=='completed'
    assert source['immutable'] and not source['candidate_accepted'] and not source['dev_scored'] and not source['exam_accessed']
    assert source['physical']['A11.54h']['sha']==sha(baseplans[0])
    assert source['target_indices']==targets
    assert source['anchors']==report['anchors']
    assert np.allclose(source['baseline_margins'],m0,atol=.002,rtol=0)
    assert np.allclose(source['baseline_ce'],c0,atol=.002,rtol=0)
    immutable[probe_path]=sha(probe_path)
    probes=source['probes'];assert len(probes)==27
    J=np.asarray([p['margin_derivatives'] for p in probes],dtype=np.float64).T
    C=np.asarray([p['ce_derivatives'] for p in probes],dtype=np.float64).T
    assert J.shape==C.shape==(len(samples),27) and np.isfinite(J).all() and np.isfinite(C).all()
    # Joint linearized search in a small box. Equal weights for focus,
    # first-token and slot1 groups; penalize worsening each target group.
    group_slices=[slice(0,6),slice(6,14),slice(14,n)]
    group_ce=np.stack([C[z].mean(0) for z in group_slices])
    group_margin=np.stack([J[z].mean(0) for z in group_slices])
    # Normalize coordinates by their strongest measured effect; this
    # prevents one high-sensitivity early GT gate from dominating the box.
    scale=1/np.maximum(1.,np.max(np.abs(J),axis=0))
    scale=np.minimum(scale,.5)
    objective=(group_ce.mean(0)-.25*group_margin.mean(0))*scale
    A=np.vstack([-J[n:]*scale,group_ce*scale])
    # Keep a buffer equal to a quarter of existing positive guard slack.
    # No relaxation of native reserves; zero update remains feasible.
    slack=m0[n:]-reserve
    assert np.all(slack>=0)
    rhs=np.r_[.75*slack,np.zeros(3)]
    report.update(status='constrained_component_search',probe_source_sha=sha(probe_path),
        source_run=47625689284,arms={},search_scale=scale.tolist())
    save()
    def physical_trial(delta,tag):
        ps=list(baseplans)
        for pidx in (2,6,7):
            base=baseplans[pidx].read_bytes();buf=bytearray(base)
            allowed=set()
            for j,p in enumerate(probes):
                if p['plan_index']!=pidx:continue
                off=p['offset'];x=struct.unpack_from('<f',base,off)[0]
                assert x==p['base']
                struct.pack_into('<f',buf,off,x+float(delta[j]))
                allowed.update(range(off,off+4))
            assert len(buf)==len(base) and all(a==b or i in allowed for i,(a,b) in enumerate(zip(base,buf)))
            if buf!=base:
                path=out/(tag+f'_plan{pidx}.bin');path.write_bytes(buf);ps[pidx]=path
        return ps
    def paired_full(label,ss,runtime,tag):
        vals=score(runtime,tag+'_'+label,prefixes,ss)
        old=hmetrics[label]
        ma=np.asarray([v['margin'] for v in old]);mb=np.asarray([v['margin'] for v in vals])
        weights=np.asarray([v['weight'] for v in old])
        ce=float(np.average([v['ce'] for v in vals],weights=weights))
        base_ce=float(np.average([v['ce'] for v in old],weights=weights))
        protected=ma>0
        bad=np.flatnonzero(protected&(mb<reserves[label]))
        return dict(total=len(ss),correct=int((mb>0).sum()),
            gained=int(((ma<=0)&(mb>0)).sum()),lost=int((protected&(mb<=0)).sum()),
            reserve_fail=int(len(bad)),bad_indices=bad.tolist(),ce=ce,baseline_ce=base_ce,
            pass_guard=bool(not len(bad) and ce<=base_ce+1e-8)),mb
    eligible=[]
    for arm,indices in [('GT_only',list(range(23))),('NRA_only',list(range(23,27))),('joint',list(range(27)))]:
        entry=dict(trials=[],status='screening');report['arms'][arm]=entry
        shortlist=[]
        for radius in (.002,.005,.01,.02):
            bounds=[(-radius,radius) if j in indices else (0.,0.) for j in range(27)]
            fit=linprog(objective,A_ub=A,b_ub=rhs,bounds=bounds,method='highs')
            if not fit.success:
                entry['trials'].append(dict(radius=radius,status='solver_failed',message=fit.message));save();continue
            delta=fit.x*scale
            tag=arm+'_'+str(radius)
            ps=physical_trial(delta,tag)
            runtime=TextRuntime(exe,ps,out,env)
            c,m=native_metrics(runtime,tag)
            fail=int((m[n:]<reserve).sum())
            group_gains=[float((c0[z]-c[z]).mean()) for z in group_slices]
            gain=int(((m0[:n]<=0)&(m[:n]>0)).sum())
            row=dict(radius=radius,delta=delta.tolist(),objective=float(fit.fun),guard_fail=fail,
                target_gain=gain,group_ce_gains=group_gains,target_ce_gain=float((c0[:n]-c[:n]).mean()),
                min_guard_slack=float(np.min(m[n:]-reserve)),
                max_margin_prediction_error=float(np.max(np.abs(m-m0-J@delta))),
                changed_plans=[j for j in (2,6,7) if ps[j]!=baseplans[j]])
            entry['trials'].append(row);save()
            print('A1155B_TRIAL',arm,json.dumps({k:v for k,v in row.items() if k!='delta'}),flush=True)
            if fail==0 and row['changed_plans'] and min(group_gains)>=-1e-6 and row['target_ce_gain']>0:
                shortlist.append(((gain,row['target_ce_gain']),ps,row,tag))
        if not shortlist:
            entry['status']='no_local_candidate';save();continue
        # One preselected locally strongest candidate per arm. Full
        # retention/CE and positive school gain are mandatory.
        _,ps,row,tag=max(shortlist,key=lambda x:x[0])
        runtime=TextRuntime(exe,ps,out,env)
        old,om=paired_full('legacy',legacy,runtime,tag)
        entry['full_legacy']=old;entry['selected_radius']=row['radius'];save()
        print('A1155B_LEGACY',arm,json.dumps(old),flush=True)
        if not old['pass_guard']:
            entry['status']='rejected_legacy';save();continue
        new,nm=paired_full('school',posall,runtime,tag)
        new['focus_remaining_errors']=sum(int(nm[j]<=0) for j in focus)
        entry['full_school']=new;save()
        print('A1155B_SCHOOL',arm,json.dumps(new),flush=True)
        if not new['pass_guard'] or new['gained']<=0:
            entry['status']='rejected_school';save();continue
        assert all(p.stat().st_size==b.stat().st_size for p,b in zip(ps,baseplans))
        entry['status']='dual_guard_pass';eligible.append(((new['gained'],old['gained'],-new['ce']),arm,ps))
        save()
    if eligible:
        import shutil
        _,arm,ps=max(eligible,key=lambda v:v[0])
        report['selected_arm']=arm;report['diagnostic_shas']={}
        for idx,name in [(2,'DIAGNOSTIC_GT.bin'),(6,'DIAGNOSTIC_NRA_JOINT.bin'),(7,'DIAGNOSTIC_NRA_BALANCE.bin')]:
            shutil.copyfile(ps[idx],out/name);report['diagnostic_shas'][name]=sha(out/name)
        report['diagnostic_shas']['unchanged_H_bank']=sha(baseplans[0])
        # Exact native generation on the six H-stage targets and 24
        # previously fixed diagnostic TRAIN rows.
        h=json.loads((inputs/'h54'/'REPORT.json').read_text())
        rows_by_id={r['id']:r for r in train}
        groups={'selected':[rows_by_id[x] for x in h['selected_sequences']],
                'unselected':[rows_by_id[x] for x in h['diagnostic_ids']]}
        report['generation']={}
        for group,rows in groups.items():
            genrows=[dict(r,task='school_L2') for r in rows]
            report['generation'][group]={}
            for mode in ('sequential','parallel'):
                report['generation'][group][mode]={}
                for name,p in [('baseline',baseplans),('candidate',ps)]:
                    result,stats=TextRuntime(exe,p,out,env).generate(group+'_'+mode+'_'+name,genrows,tok,recipe,original,hf,backend,mode,cp)
                    report['generation'][group][mode][name]=dict(total=len(result),
                        exact=sum(bool(g['EOS'] and g['answer'] in r['accepted']) for g,r in zip(result,genrows)),stats=stats,rows=result)
                    save()
        print('A1155B_GENERATION',json.dumps({g:{m:{k:{'exact':v['exact'],'total':v['total']} for k,v in a.items()} for m,a in b.items()} for g,b in report['generation'].items()}),flush=True)
    else:report['selected_arm']=None
    report.update(status='completed',interpretation='constrained native GT/NRA gate pilot, H core frozen; no promotion or DEV scoring')
    save();print('A1155B_SUMMARY',json.dumps({k:v for k,v in report.items() if k not in ('generation','baseline_ce','baseline_margins','anchors')},ensure_ascii=False),flush=True)

if __name__=='__main__':main()
