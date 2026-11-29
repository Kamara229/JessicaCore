"""Research-only transactions: verify actual native generation on the proposed
physical files, otherwise restore parameters AND AdamW state. Never use heldout
language labels to select a checkpoint. Accepted means replay-safe locally,
not model promotion or complete J7."""
import copy,hashlib,shutil,time
import numpy as np
import torch
from torch.nn import functional as F
from .native_architecture_model import ArchitectureModel
from .native_step_decode_cache import StepDecodeCache
from .native_replay_displacement import ReplayDisplacement
from .native_text_bridge import TextRuntime
from .native_training_evaluation import evaluate_modes
from .native_language_pilot import totals

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def same_state(a,b):
    if torch.is_tensor(a):return torch.is_tensor(b) and torch.equal(a,b)
    if isinstance(a,dict):return isinstance(b,dict) and a.keys()==b.keys() and all(same_state(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):return type(a)==type(b) and len(a)==len(b) and all(same_state(x,y) for x,y in zip(a,b))
    return a==b

def transaction_fit(plans,recipe,prefixes,samples,lookup,warm,warm_path,rt,replay,tk,hf,backend,out,force_fault=False,paired=None,contrast_weight=0.,reuse_decode=False,displacement=None,model_factory=ArchitectureModel,full_coverage=False,representation_weight=0.,language_margin=0.,skill_rows=None,skill_required=None,core_lr_scale=1.,head_lr_scale=1.,skill_prefixes=None):
    model=model_factory(plans,recipe)
    head=copy.deepcopy(warm)
    decode_cache=StepDecodeCache(model) if reuse_decode else None
    assert displacement in (None,'observe','project')
    monitor=ReplayDisplacement(model,head,displacement=='project') if displacement else None
    timings={"update_seconds":0.,"decode_seconds":0.,"vjp_seconds":0.,"validation_seconds":0.,"export_seconds":0.}
    cache_bytes=0
    groups=model.groups()
    optgroups=[{"params":list(head.parameters()),"lr":1e-4*head_lr_scale}]
    for name,ps in groups.items():
        optgroups.append({"params":ps,"lr":(3e-6 if name=="embedding" else 1e-5)*core_lr_scale})
    opt=torch.optim.AdamW(optgroups,weight_decay=0.,foreach=False)
    params=[p for group in optgroups for p in group["params"]]
    ids=[torch.tensor(p) for p in prefixes]
    skill_prefixes=set(skill_prefixes or ())
    rp=[i for i in range(len(ids)) if i in skill_prefixes or any(samples[j][3]>=4 for j in lookup[i])]
    lang=[i for i in range(len(ids)) if i not in skill_prefixes and all(samples[j][3]<4 for j in lookup[i])]
    assert len(rp)>=4 and len(lang)>=4 and len(rp)+len(lang)==len(ids)
    rng=np.random.default_rng(20270211)
    def schedule(pool,n):
        a=[]
        while len(a)<n:a.extend(rng.permutation(pool).tolist())
        return a[:n]
    # Each step sees 4 protected and 4 language prefixes, length sorted
    # inside each microbatch; retry identical examples.
    assert not full_coverage or paired is None
    blocks=(max(len(rp),len(lang))+15)//16 if full_coverage else 4
    n=16*blocks
    r=schedule(rp,n);l=schedule(lang,n)
    batches=[r[i:i+4]+l[i:i+4] for i in range(0,n,4)]
    if full_coverage:assert set(r)==set(rp) and set(l)==set(lang)
    committed_prefixes=set()
    pair_batches=None
    if paired is not None:
        order=schedule(list(range(len(paired))),32)
        pair_batches=[[paired[k] for k in order[i:i+2]] for i in range(0,32,2)]
        batches=[b[:4]+[i for a,c,_,_ in ps for i in (a,c)] for b,ps in zip(batches,pair_batches)]
    def update(batch,ps=None):
        nonlocal cache_bytes
        started=time.perf_counter()
        def weight(j):
            w=samples[j][3]
            return 2*w if w>=4 else (4*w if samples[j][0] in skill_prefixes else w)
        denom=sum(weight(j) for i in batch for j in lookup[i])
        opt.zero_grad(set_to_none=True)
        loss_value=0.
        if decode_cache:
            t=time.perf_counter();cache_bytes=decode_cache.begin();timings["decode_seconds"]+=time.perf_counter()-t
        for part_index,part in enumerate((batch[:4],batch[4:])):
            part=sorted(part,key=lambda i:len(ids[i]))
            h,z=model.batch_forward([ids[i] for i in part]);z=head(h,z)
            terms=[]
            for pos,i in enumerate(part):
                for j in lookup[i]:
                    _,s,k,w=samples[j];v=z[pos,s];y=torch.tensor([k])
                    ce=F.cross_entropy(v[None],y)
                    rival=v.scatter(0,y,-torch.inf).amax()
                    terms.append((ce+(1. if w>=4 else language_margin)*F.relu((3. if w>=4 else 2.)+rival-v[k]))*weight(j))
            loss=torch.stack(terms).sum()/denom
            if part_index==1 and representation_weight:
                from .native_representation_separation import separation_loss
                loss=loss+representation_weight*separation_loss(h,part,lookup,samples)
            if ps is not None and part_index==1 and contrast_weight:
                pos={i:j for j,i in enumerate(part)}
                margins=[]
                for a,b,x,y in ps:
                    za,zb=z[pos[a],0],z[pos[b],0]
                    margins.extend((F.relu(2.+za[y]-za[x]),F.relu(2.+zb[x]-zb[y])))
                loss=loss+contrast_weight*torch.stack(margins).mean()
            assert torch.isfinite(loss);loss.backward();loss_value+=float(loss.detach())
            if monitor and part_index==0:
                if decode_cache:
                    t=time.perf_counter();decode_cache.checkpoint_replay();timings["vjp_seconds"]+=time.perf_counter()-t
                monitor.capture_replay()
        if decode_cache:
            t=time.perf_counter();decode_cache.finish();timings["vjp_seconds"]+=time.perf_counter()-t
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in params)
        torch.nn.utils.clip_grad_norm_(params,5.,error_if_nonfinite=True)
        if monitor:monitor.capture_before()
        opt.step()
        if monitor:monitor.finish()
        timings["update_seconds"]+=time.perf_counter()-started
        return loss_value
    accepted_plans=list(plans);accepted_head=warm_path
    logs=[];accepted=0;rolled_back=0;start=time.perf_counter()
    modes=("sequential","parallel")
    for block in range(blocks):
        before=[p.detach().clone() for p in params];state=copy.deepcopy(opt.state_dict())
        base_lrs=[g["lr"] for g in opt.param_groups]
        reference_hashes=[sha(p) for p in [*accepted_plans,accepted_head]]
        for retry in range(3):
            lrs=[lr*(.25**retry) for lr in base_lrs]
            for g,lr in zip(opt.param_groups,lrs):g["lr"]=lr
            losses=[update(batches[j],None if pair_batches is None else pair_batches[j]) for j in range(4*block,4*(block+1))]
            injected=force_fault and block==1 and retry==0
            if injected:
                # Deliberately corrupt the research-only proposal after real
                # optimizer updates; never write accepted files.
                with torch.no_grad():
                    for slot in head.heads:
                        slot.up.bias[head.active.index(2)]+=1000.
            proposal=out/f"proposal_{block}_{retry}";proposal.mkdir()
            t=time.perf_counter()
            cand,physical=model.export(plans,proposal,require_changes=False)
            hp=proposal/"HEAD.bin";head.save(hp)
            timings["export_seconds"]+=time.perf_counter()-t
            changed=any(sha(a)!=sha(b) for a,b in zip(cand,accepted_plans))
            candidate=TextRuntime(rt.exe,cand,out)
            t=time.perf_counter()
            evaluated,ev=evaluate_modes(candidate,f"tx_{block}_{retry}",replay,tk,recipe,hp,hf,backend)
            missed={}
            if skill_rows is not None:
                from .native_skill_retention import retained
                checked,_=evaluate_modes(candidate,f"skill_{block}_{retry}",skill_rows,tk,recipe,hp,hf,backend)
                missed=retained(checked,skill_required)
            timings["validation_seconds"]+=time.perf_counter()-t
            scores={m:totals(evaluated[m][0])["REPLAY"] for m in modes}
            passed=all(scores[m]["exact_EOS"]==32 and scores[m]["invalid_utf8"]==0 for m in modes) and not any(missed.values())
            if injected:assert not passed and changed and bool(state["state"]), "fault must trigger genuine native rejection after a committed block"
            rec={"block":block,"retry":retry,"fault_injected":injected,"lrs":lrs,"losses":losses,"replay":scores,
                 "skill_missed":missed,"physical_core_changed_vs_previous":changed,"replay_pass":passed,"committed":passed and changed,"eval":ev}
            if passed and changed:
                accepted+=1;accepted_plans=cand;accepted_head=hp
                committed_prefixes.update(i for b in batches[4*block:4*(block+1)] for i in b)
                rec["committed_plan_shas"]=[sha(p) for p in cand];rec["head_sha"]=sha(hp)
                logs.append(rec);print("TX_ATTEMPT",rec,flush=True)
                break
            with torch.no_grad():
                for p,b in zip(params,before):p.copy_(b)
            opt.load_state_dict(copy.deepcopy(state));opt.zero_grad(set_to_none=True)
            assert all(torch.equal(p,b) for p,b in zip(params,before))
            assert same_state(opt.state_dict(),state)
            rec["optimizer_state_exact"]=True
            assert [sha(p) for p in [*accepted_plans,accepted_head]]==reference_hashes
            shutil.rmtree(proposal)
            assert not proposal.exists()
            rolled_back+=1;rec["rollback_verified"]=True
            logs.append(rec);print("TX_ATTEMPT",rec,flush=True)
        else:
            # If no acceptable proposal, shrink future LR and continue with
            # next TRAIN block from the last committed parameters.
            for g,lr in zip(opt.param_groups,base_lrs):g["lr"]=lr*.25
    if force_fault:
        faults=[r for r in logs if r["fault_injected"]]
        assert len(faults)==1 and faults[0]["rollback_verified"] and faults[0]["optimizer_state_exact"]
        assert any(r["block"]==1 and r["retry"]>0 and r["committed"] for r in logs),"retry did not recover"
    return accepted_plans,accepted_head,{"scheduled_blocks":blocks,"representation_weight":representation_weight,"language_margin":language_margin,"committed_prefixes":len(committed_prefixes),"committed_language_prefixes":len(committed_prefixes.intersection(lang)),"language_prefixes":len(lang),"committed_replay_prefixes":len(committed_prefixes.intersection(rp)),"replay_prefixes":len(rp),"fault_test":force_fault,"displacement":displacement,"displacement_summary":monitor.summary() if monitor else None,"displacement_records":monitor.records if monitor else None,"decode_reuse":reuse_decode,"cache_bytes":cache_bytes,"timings":timings,"accepted_blocks":accepted,"rolled_back_attempts":rolled_back,"attempts":logs,"seconds":time.perf_counter()-start,"trainable_scalars":sum(p.numel() for p in params)}
