"""Validate full-sequence L10 output/GT carry boundary for future L11-L12 learning."""
import argparse,hashlib,json,struct,time
import torch
from torch.nn import functional as F
from .native_early_model import EarlyModel
from .native_nra_joint_torch import Joint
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
    joint=Joint(plans)
    errors=[];off=0
    def check(x,y):
        e=float((x-torch.from_numpy(y.copy()).reshape(x.shape)).abs().max())
        assert e<.002,e
        return e
    with torch.no_grad():
        for p in chosen:
            t=len(p);off+=640+2*53248
            boundary=raw[off:off+t*352];off+=t*352
            reference=raw[off:off+12*t*320];off+=12*t*320
            g0=raw[off:off+38*t];off+=38*t
            g1=raw[off:off+38*t];off+=38*t
            j=raw[off:off+1394];off+=1394
            applied_ref=raw[off:off+320];off+=320
            early,c,projected=model(torch.tensor(p))
            b,r,a,g,g2,comp,actions,trace,event=joint(projected,early[-1])
            def flatten(g):return torch.cat([x.reshape(-1) for x in g])
            e={"projector":check(projected,reference),"graph1":check(flatten(g),g0),"graph2":check(flatten(g2),g1),
               "components":check(comp,j[:960]),"raw":check(r,j[960:1280]),"actions":check(actions,j[1280:1292]),
               "trace":check(trace,j[1292:1388]),"event":check(event,j[1388:1394]),
               "applied":check(a,applied_ref),"post_NRA_boundary":check(b,boundary[:t*320]),"carry":check(c,boundary[t*320:])}
            errors.append(e)
    assert off==raw.size
    early,c,projected=model(torch.tensor(chosen[-1]))
    b,r,a,*_=joint(projected,early[-1])
    v=torch.randn(a.shape,generator=torch.Generator().manual_seed(20270209))
    (a*v).mean().backward()
    grads=[]
    for l in model.layers:
        g=[p.grad for p in l.parameters() if p.requires_grad]
        assert len(g)==36 and all(x is not None and torch.isfinite(x).all() for x in g)
        grads.append(max(float(x.abs().max()) for x in g))
    assert all(x>0 for x in grads)
    unchanged=all(sha(Path(p))==h for p,h in hashes.items())
    report={"parent_sha":C_SHA,"bank_sha":BANK_SHA,"prefixes":len(chosen),"max_errors":{k:max(e[k] for e in errors) for k in errors[0]},"early_grad_max_from_applied_NRA":grads,"physical_inputs_unchanged":unchanged,"research_gate_pass":unchanged,"candidate_accepted":False,"limitations":"Full differentiable frozen NRA3/NPA1 route, both graphs and actual native applied injection, deterministic VJP solely from applied delta through all early six FFN layers. No optimizer update, full 12-layer loss or quality claim. Native plans fixed."}
    (out/"NRA_JOINT_GRAD_REPORT.json").write_text(json.dumps(report,indent=2))
    print("NRA_JOINT_GRAD_REPORT",json.dumps(report),flush=True)
    assert unchanged

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("f08","c","bank","prior","onpath","sweep","vocab","tokenizer","batch","out"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();run(a.f08,a.c,a.bank,a.prior,a.onpath,a.sweep,a.vocab,a.tokenizer,a.batch,a.out)
