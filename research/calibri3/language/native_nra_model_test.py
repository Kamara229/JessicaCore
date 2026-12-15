"""Isolated shared Green Tunnel training, native physical reload."""
import argparse,hashlib,json,struct,time
import torch
from torch.nn import functional as F
from .native_nra_model import NRAModel
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
from transformers import AutoTokenizer
from .baseline import C_SHA
from .native_core_test import BANK_SHA
from .corpus import corpus
from .native_text_bridge import TextRuntime,build
from .native_language_train import curriculum
from .native_late_train import extract
from .native_late_model import WIDTH
from research.calibri2.fusion_growth.g44_512_joint import suite

def run(f08,c,bank,prior,onpath,sweep,vocab,tokenizer,batch,out):
    out.mkdir(parents=True,exist_ok=False)
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    assert sha(c/"v009_candidate.safetensors")==C_SHA
    matrix=bank/"V009C_MATRIX_BANK.c3pk";assert sha(matrix)==BANK_SHA
    plans=[matrix,*[prior/k for k in ("CORE_PLAN.bin","GT_PLAN.bin","ADAPTER_PLAN.bin","LEGACY_PLAN.bin")],
        *[onpath/k for k in ("NRA_GRAPH_PLAN.bin","NRA_JOINT_PLAN.bin","NRA_BALANCE.bin")]]
    br=json.loads((batch/"BATCH_REPORT.json").read_text());assert br["research_gate_pass"] and br["parent_sha"]==C_SHA
    hf=AutoTokenizer.from_pretrained(f08/"tokenizer",local_files_only=True)
    backend=Tokenizer.from_file(str(sweep/"4096"/"candidate_tokenizer.json"))
    recipe=vocab/"VOCAB_RECIPE.bin";newtok=tokenizer/"TOKENIZER_expanded.c3tk"
    hashes={str(p):sha(p) for p in [*plans,recipe,newtok]}
    inherited,_,_=suite(hf)
    replay=[{"id":f"replay-{i}","q":r["q"],"answer":r["answer"],"cap":8,"split":"REPLAY","task":"protected"} for i,r in enumerate(inherited[:32])]
    rows=replay+corpus()["TRAIN"][:32]
    prefixes,samples=curriculum(hf,backend,rows)
    # Select real causal prefixes across the TRAIN-only corpus, not DEV.
    pick=sorted(set([0,1,2,3,5,7,*np.linspace(0,len(prefixes)-1,12,dtype=int).tolist()]))
    chosen=[prefixes[i] for i in pick]
    rt=TextRuntime(build(out,batch=True,prefix_cache=True,full_cache=True),plans,out)
    baseline,base_path,base_stats=rt.features(chosen,newtok,recipe,53248)
    refs=[np.array(r) for r in baseline]
    del baseline;base_path.unlink()
    assert base_stats["core_forwards"]==len(chosen)
    inputs=[torch.tensor(p) for p in chosen]
    torch.set_num_threads(2);torch.manual_seed(20270208)
    model=NRAModel(plans,recipe)
    def compare(references):
        errs=[]
        with torch.no_grad():
            for ids,r in zip(inputs,references):
                x,z=model(ids)
                a=torch.from_numpy(r[:640].reshape(2,320));b=torch.from_numpy(r[640:].reshape(2,53248))
                e=[float((x-a).abs().max()),float((z-b).abs().max())]
                assert max(e)<.002 and torch.equal(z.argmax(-1),b.argmax(-1)),e
                errs.append(e)
        return np.max(errs,axis=0).tolist()
    pre=compare(refs)
    train=[p for p in model.parameters() if p.requires_grad]
    groups=model.physical_nra.groups();assert len(train)==sum(len(g) for g in groups.values())
    opt=torch.optim.AdamW(train,lr=.0003,weight_decay=0.)
    lookup={}
    # Only the true first/second next-token targets in TRAIN/replay prefixes.
    for i,s,k,w in samples:lookup.setdefault(i,[]).append((s,k,w))
    assert all(i in lookup for i in pick)
    # Same eight input prefixes at every optimizer step, measure a paired
    # teacher-forced loss before and after; no DEV selection.
    batch=[0,1,4,7,9,12,14,16]
    def objective():
        terms=[];weights=[]
        for j in batch:
            _,z=model(inputs[j])
            for s,k,w in lookup[pick[j]]:
                v=z[s:s+1];y=torch.tensor([k])
                ce=F.cross_entropy(v,y)
                rival=v.scatter(1,y[:,None],-torch.inf).amax()
                terms.append((ce+.5*float(w>=4)*F.relu(2.+rival-v[0,k]))*w)
                weights.append(w)
        return torch.stack(terms).sum()/sum(weights)
    with torch.no_grad():initial=float(objective())
    losses=[];nra_grad={k:0. for k in groups};start=time.perf_counter()
    for step in range(4):
        opt.zero_grad(set_to_none=True)
        loss=objective();assert torch.isfinite(loss);loss.backward()
        for name,params in groups.items():
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in params),name
            nra_grad[name]=max(nra_grad[name],max(float(p.grad.abs().max()) for p in params))
        torch.nn.utils.clip_grad_norm_(train,5.,error_if_nonfinite=True)
        opt.step();losses.append(float(loss.detach()))
        print("NRA12_STEP",step+1,losses[-1],flush=True)
    elapsed=time.perf_counter()-start
    assert all(x>0 for x in nra_grad.values())
    outputs=[out/n for n in ("NRA_GRAPH_CANDIDATE.bin","NRA_JOINT_CANDIDATE.bin","NRA_BALANCE_CANDIDATE.bin")]
    physical=model.physical_nra.save(outputs)
    newplans=[*plans[:5],*outputs]
    assert sha(newplans[0])==BANK_SHA
    del opt,train,model
    model=NRAModel(newplans,recipe)
    with torch.no_grad():final=float(objective())
    candidate=TextRuntime(rt.exe,newplans,out)
    cand,candpath,poststats=candidate.features(chosen,newtok,recipe,53248)
    postrefs=[np.array(r) for r in cand]
    del cand;candpath.unlink()
    post=compare(postrefs)
    unchanged=all(sha(Path(p))==h for p,h in hashes.items())
    # Native generation smoke test on protected answers, no accepted candidate.
    from .native_training_evaluation import evaluate_modes
    from .native_language_pilot import totals
    baseline_replay,base_ev=evaluate_modes(rt,"original_nra12",replay,newtok,recipe,"-",hf,backend)
    baseline_scores={mode:totals(rows) for mode,(rows,st) in baseline_replay.items()}
    evaluated,ev=evaluate_modes(candidate,"nra12",replay,newtok,recipe,"-",hf,backend)
    scores={}
    for mode,(rows,st) in evaluated.items():
        scores[mode]=totals(rows)
        (out/(mode+"_REPLAY.json")).write_text(json.dumps(rows,ensure_ascii=False,indent=2))
    report={"parent_sha":C_SHA,"bank_sha":BANK_SHA,"candidate_NRA_shas":[sha(p) for p in outputs],"candidate_bank_sha":sha(newplans[0]),"prefixes":len(chosen),"before_maxabs_hidden_logits":pre,"after_maxabs_hidden_logits":post,"NRA_gradient_max":nra_grad,"physical":physical,"steps":4,"fit_prefixes":len(batch),"trainable_scalars":sum(p.numel() for p in model.parameters() if p.requires_grad),"loss_before":initial,"loss_after_physical_reload":final,"losses":losses,"fit_seconds":elapsed,"native_reload_stats":poststats,"baseline_replay_scores":baseline_scores,"baseline_replay_eval":base_ev,"replay_scores":scores,"replay_eval":ev,"physical_inputs_unchanged":unchanged,"technical_gate_pass":unchanged,"replay_gate_pass":all(scores[m]["REPLAY"]["exact_EOS"]==32 for m in ("sequential","parallel")),"candidate_accepted":False,"limitations":"Four repeated-batch optimizer steps from actual token IDs training only existing NRA projector, graph, structured binding, NPA planner and injection gates/balance; event diagnostic head remains frozen because it does not feed the language logits. All FFN, attention, GT, embeddings and readout frozen. Native FP32 plan layout unchanged. Original and candidate native replay compared. No cached trainable states, no new heads, 8 TRAIN/replay prefixes per step; teacher-forced loss and replay32 smoke test only. No DEV, fresh holdout, J7, generalization or automatic promotion."}
    (out/"NRA12_REPORT.json").write_text(json.dumps(report,indent=2))
    print("NRA12_REPORT",json.dumps(report),flush=True)
    assert unchanged

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("f08","c","bank","prior","onpath","sweep","vocab","tokenizer","batch","out"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();run(a.f08,a.c,a.bank,a.prior,a.onpath,a.sweep,a.vocab,a.tokenizer,a.batch,a.out)
