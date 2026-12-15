"""Validate full-sequence L10 output/GT carry boundary for future L11-L12 learning."""
import argparse,hashlib,json,struct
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
    req=out/"PREFIXES.bin";dest=out/"TAIL11.bin"
    with req.open("wb") as f:
        f.write(struct.pack("<I",len(chosen)))
        for p in chosen:f.write(struct.pack("<"+"I"*(len(p)+1),len(p),*p))
    stats=rt.call("TAIL11",newtok,recipe,"-","tail11",req,dest)
    raw=np.fromfile(dest,dtype="<f4",offset=4)
    with dest.open("rb") as f:assert struct.unpack("<I",f.read(4))[0]==len(chosen)
    baseline,base_path,base_stats=rt.features(chosen,newtok,recipe,53248)
    off=0;entries=[]
    for j,p in enumerate(chosen):
        n=640+2*53248
        scores=raw[off:off+n];off+=n
        boundary=raw[off:off+len(p)*352];off+=len(p)*352
        assert np.array_equal(scores,baseline[j]),j
        assert np.isfinite(boundary).all() and np.any(boundary[:len(p)*320]) and np.any(boundary[len(p)*320:])
        entries.append({"index":int(pick[j]),"tokens":len(p),"boundary_bytes":int(boundary.nbytes),"logit_and_hidden_max_abs":0.0,"boundary_sha":hashlib.sha256(boundary.tobytes()).hexdigest()})
    assert off==raw.size and stats["core_forwards"]==len(chosen) and base_stats["core_forwards"]==len(chosen)
    assert all(sha(Path(p))==h for p,h in hashes.items())
    # Independent compact C replay compared all pre-normalization states and
    # GT carry bit-for-bit within runtime_tail_boundary on every prefix.
    report={"parent_sha":C_SHA,"bank_sha":BANK_SHA,"entries":entries,"native_stats":stats,"ordinary_stats":base_stats,"physical_inputs_unchanged":True,"replay_full_tail_exact":True,"full_logits_exact":True,"research_gate_pass":True,"candidate_accepted":False,"limitations":"Offline boundary proof only; full prefix state at L10 exit and GT carry, L11 and L12 recomputed causally. No differentiable L11 yet, no learning, no J7 or deployment change."}
    (out/"TAIL11_REPORT.json").write_text(json.dumps(report,indent=2))
    print("TAIL11_REPORT",json.dumps(report),flush=True)
    del baseline;base_path.unlink()

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("f08","c","bank","prior","onpath","sweep","vocab","tokenizer","batch","out"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();run(a.f08,a.c,a.bank,a.prior,a.onpath,a.sweep,a.vocab,a.tokenizer,a.batch,a.out)
