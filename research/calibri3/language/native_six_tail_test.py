"""Validate full-sequence L10 output/GT carry boundary for future L11-L12 learning."""
import argparse,hashlib,json,struct,time
import torch
from torch.nn import functional as F
from .native_six_tail_model import SixTailModel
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
    req=out/"PREFIXES.bin";dest=out/"TAIL7.bin"
    with req.open("wb") as f:
        f.write(struct.pack("<I",len(chosen)))
        for p in chosen:f.write(struct.pack("<"+"I"*(len(p)+1),len(p),*p))
    stats=rt.call("TAIL7",newtok,recipe,"-","tail7",req,dest)
    raw=np.fromfile(dest,dtype="<f4",offset=4)
    with dest.open("rb") as f:assert struct.unpack("<I",f.read(4))[0]==len(chosen)
    baseline,base_path,base_stats=rt.features(chosen,newtok,recipe,53248)
    off=0;entries=[];states=[];refs=[]
    for j,p in enumerate(chosen):
        n=640+2*53248
        scores=raw[off:off+n];off+=n
        boundary=raw[off:off+len(p)*352];off+=len(p)*352
        assert np.array_equal(scores,baseline[j]),j
        assert np.isfinite(boundary).all() and np.any(boundary[:len(p)*320]) and np.any(boundary[len(p)*320:])
        states.append((torch.from_numpy(boundary[:len(p)*320].copy()).reshape(-1,320),torch.from_numpy(boundary[len(p)*320:].copy()).reshape(-1,32)))
        refs.append(scores.copy())
        entries.append({"index":int(pick[j]),"tokens":len(p),"boundary_bytes":int(boundary.nbytes),"logit_and_hidden_max_abs":0.0,"boundary_sha":hashlib.sha256(boundary.tobytes()).hexdigest()})
    assert off==raw.size and stats["core_forwards"]==len(chosen) and base_stats["core_forwards"]==len(chosen)
    assert all(sha(Path(p))==h for p,h in hashes.items())
    torch.set_num_threads(2);torch.manual_seed(20270208)
    model=SixTailModel(plans,recipe,[])
    def compare(references):
        errs=[]
        with torch.no_grad():
            for (h,c),r in zip(states,references):
                x,z=model(h,c)
                a=torch.from_numpy(r[:640].reshape(2,320));b=torch.from_numpy(r[640:].reshape(2,53248))
                e=[float((x-a).abs().max()),float((z-b).abs().max())]
                assert max(e)<.002 and torch.equal(z.argmax(-1),b.argmax(-1)),e
                errs.append(e)
        return np.max(errs,axis=0).tolist()
    pre=compare(refs)
    train=[p for p in model.parameters() if p.requires_grad]
    assert len(train)==216
    opt=torch.optim.AdamW(train,lr=.0003,weight_decay=0.)
    lookup={}
    for i,s,k,w in samples:lookup.setdefault(i,[]).append((s,k,w))
    assert all(i in lookup for i in pick)
    losses=[];layer_grad=[0.]*6;start=time.perf_counter()
    for step in range(4):
        opt.zero_grad(set_to_none=True);losses_step=[]
        for j in (step%len(states),(step+8)%len(states)):
            _,z=model(*states[j])
            for s,k,w in lookup[pick[j]]:
                losses_step.append(F.cross_entropy(z[s:s+1],torch.tensor([k]))*w)
        loss=torch.stack(losses_step).mean();assert torch.isfinite(loss)
        loss.backward()
        for j,l in enumerate(model.layers):
            g=[p.grad for p in l.parameters() if p.requires_grad]
            assert all(v is not None and torch.isfinite(v).all() for v in g)
            layer_grad[j]=max(layer_grad[j],max(float(v.abs().max()) for v in g))
        torch.nn.utils.clip_grad_norm_(train,5.,error_if_nonfinite=True)
        opt.step();losses.append(float(loss.detach()))
    elapsed=time.perf_counter()-start
    assert all(x>0 for x in layer_grad)
    bankout=out/"TAIL7_CANDIDATE.c3pk";physical=model.save(bankout)
    # Reload exact rounded physical fields into differentiable model and native executable.
    newplans=[bankout,*plans[1:]]
    del model
    model=SixTailModel(newplans,recipe,[])
    candidate=TextRuntime(rt.exe,newplans,out)
    canddest=out/"TAIL7_RELOAD.bin"
    poststats=candidate.call("TAIL7_RELOAD",newtok,recipe,"-","tail7",req,canddest)
    cand=np.fromfile(canddest,dtype="<f4",offset=4)
    off=0;postrefs=[]
    for j,p in enumerate(chosen):
        n=640+2*53248;postrefs.append(cand[off:off+n].copy());off+=n
        b=cand[off:off+len(p)*352];off+=len(p)*352
        h,c=states[j]
        assert np.array_equal(b,np.concatenate((h.numpy().reshape(-1),c.numpy().reshape(-1)))),j
    assert off==cand.size
    post=compare(postrefs)
    unchanged=all(sha(Path(p))==h for p,h in hashes.items())
    report={"parent_sha":C_SHA,"bank_sha":BANK_SHA,"candidate_bank_sha":sha(bankout),"entries":entries,"before_maxabs_hidden_logits":pre,"after_maxabs_hidden_logits":post,"gradient_max_L7_L12":layer_grad,"physical":physical,"steps":4,"losses":losses,"fit_seconds":elapsed,"native_reload_stats":poststats,"physical_inputs_unchanged":unchanged,"research_gate_pass":unchanged,"candidate_accepted":False,"limitations":"Four training steps on selected TRAIN-only causal prefixes, all six FFN layers physically updated, frozen attention matrices/GT/L10 donor/readout propagate gradients; boundary after L6 includes native NRA and L6 adapter. No head learning, no generalization or protected generation gate; diagnostic only; no automatic promotion or J7."}
    (out/"TAIL7_LEARNING_REPORT.json").write_text(json.dumps(report,indent=2))
    print("TAIL7_LEARNING_REPORT",json.dumps(report),flush=True)
    assert unchanged
    del baseline;base_path.unlink()

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("f08","c","bank","prior","onpath","sweep","vocab","tokenizer","batch","out"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();run(a.f08,a.c,a.bank,a.prior,a.onpath,a.sweep,a.vocab,a.tokenizer,a.batch,a.out)
