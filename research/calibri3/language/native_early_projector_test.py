"""Validate full-sequence L10 output/GT carry boundary for future L11-L12 learning."""
import argparse,hashlib,json,struct,time
import torch
from torch.nn import functional as F
from .native_early_model import EarlyModel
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
    pick=sorted(set([0,1,2,3,5,7,*np.linspace(0,len(prefixes)-1,12,dtype=int).tolist()]))
    chosen=[prefixes[i] for i in pick]
    rt=TextRuntime(build(out,batch=True,prefix_cache=True,full_cache=True),plans,out)
    req=out/"EARLY_PREFIXES.bin";dest=out/"EARLY_STATES.bin"
    with req.open("wb") as f:
        f.write(struct.pack("<I",len(chosen)))
        for p in chosen:f.write(struct.pack("<"+"I"*(len(p)+1),len(p),*p))
    stats=rt.call("EARLY6",newtok,recipe,"-","early6",req,dest)
    raw=np.fromfile(dest,dtype="<f4",offset=4)
    with dest.open("rb") as f:assert struct.unpack("<I",f.read(4))[0]==len(chosen)
    torch.set_num_threads(2);torch.manual_seed(20270208)
    model=EarlyModel(plans,recipe)
    errors=[];off=0
    with torch.no_grad():
        for p in chosen:
            t=len(p);off+=640+2*53248
            boundary=raw[off:off+t*352];off+=t*352
            reference=torch.from_numpy(raw[off:off+12*t*320].copy()).reshape(12,t,320);off+=12*t*320
            early,c,projected=model(torch.tensor(p))
            e={"early_maxabs":float((early-reference[:6]).abs().max()),"carry_maxabs":float((c-torch.from_numpy(boundary[t*320:].copy()).reshape(t,32)).abs().max()),"projected_maxabs":float((projected-reference).abs().max())}
            assert max(e.values())<.002,e
            errors.append(e)
    assert off==raw.size
    # A deterministic VJP probe, not a language objective or weight update.
    # It proves gradients flow through virtual NRA slots into every early FFN.
    early,c,projected=model(torch.tensor(chosen[-1]))
    rng=torch.Generator().manual_seed(20270209)
    v=torch.randn(projected[6:].shape,generator=rng)
    loss=(projected[6:]*v).mean();loss.backward()
    grads=[]
    for l in model.layers:
        g=[p.grad for p in l.parameters() if p.requires_grad]
        assert len(g)==36 and all(x is not None and torch.isfinite(x).all() for x in g)
        grads.append(max(float(x.abs().max()) for x in g))
    assert all(x>0 for x in grads)
    unchanged=all(sha(Path(p))==h for p,h in hashes.items())
    report={"parent_sha":C_SHA,"bank_sha":BANK_SHA,"prefixes":len(chosen),"max_errors":{k:max(e[k] for e in errors) for k in errors[0]},"early_grad_max":grads,"physical_inputs_unchanged":unchanged,"research_gate_pass":unchanged,"candidate_accepted":False,"limitations":"Native parity for L1-L6, L6 adapter, carry and frozen NRA virtual-state projector. VJP probe only, no optimizer step, no physical candidate, no differentiable graph/structured reasoning/NPA/injection yet. No language or J7 claim."}
    (out/"EARLY_PROJECTOR_REPORT.json").write_text(json.dumps(report,indent=2))
    print("EARLY_PROJECTOR_REPORT",json.dumps(report),flush=True)
    assert unchanged

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("f08","c","bank","prior","onpath","sweep","vocab","tokenizer","batch","out"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();run(a.f08,a.c,a.bank,a.prior,a.onpath,a.sweep,a.vocab,a.tokenizer,a.batch,a.out)
