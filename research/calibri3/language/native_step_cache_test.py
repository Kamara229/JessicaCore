"""Isolated shared Green Tunnel training, native physical reload."""
import argparse,hashlib,json,struct,time
import torch
from torch.nn import functional as F
from .native_step_cache_worker import worker
import multiprocessing as mp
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
    lookup={}
    for i,s,k,w in samples:lookup.setdefault(i,[]).append((s,k,w))
    assert len(chosen)==17
    chosen=chosen[:16];refs=refs[:16]
    targets=[lookup[i] for i in pick[:16]]
    assert len(set(map(len,chosen)))>1
    arms={}
    # Spawn isolated processes to measure independent peak resident memory.
    for name,size,bucket,reuse in (("bucket4",4,True,False),("bucket8",8,True,False),("cache4",4,True,True),("cache8",8,True,True)):
        proc=mp.get_context("spawn").Process(target=worker,args=(plans,recipe,chosen,targets,refs,out,name,size,bucket,reuse))
        proc.start();proc.join()
        assert proc.exitcode==0,(name,proc.exitcode)
        arms[name]=json.loads((out/(name+".json")).read_text())
    base=arms["bucket8"];g=np.load(out/"bucket8_GRAD.npy")
    comparison={}
    for name,arm in arms.items():
        assert arm["real_prefix_tokens"]==base["real_prefix_tokens"] and arm["supervised_slots"]==base["supervised_slots"]
        h=np.load(out/(name+"_GRAD.npy"))
        comparison[name]={"speedup":arm["slots_per_second"]/base["slots_per_second"],
             "gradient_relative_l2":float(np.linalg.norm(g-h)/max(np.linalg.norm(g),1e-12)),
             "max_step_loss_abs":max(abs(a-b) for a,b in zip(arm["losses"],base["losses"]))}
    parity=all(c["gradient_relative_l2"]<.002 and c["max_step_loss_abs"]<.05 for c in comparison.values())
    best=max(comparison,key=lambda k:comparison[k]["speedup"])
    unchanged=all(sha(Path(p))==h for p,h in hashes.items())
    report={"parent_sha":C_SHA,"bank_sha":BANK_SHA,"arms":arms,"comparison":comparison,"fastest_arm":best,
            "parity_gate":parity,"speed_gate":comparison[best]["speedup"]>=1.2,"physical_inputs_unchanged":unchanged,
            "candidate_accepted":False,"limitations":"Full409+GT/NRA/NPA architecture, 16 real causal TRAIN/replay prefixes per optimizer step, identical target exposures and loss normalization, four repeated updates, length-sorted microbatch4/8; optional step-scoped decoded matrix/embedding reuse with accumulated adjoints and exact compact VJP; optimizer never owns derived dense leaves. Cache build and VJP included in timings. Same CPU host, 2 threads, independent process peak RSS includes native model reconstruction and all training buffers. No weight export, no quality or J7 claim."}
    (out/"STEP_CACHE_REPORT.json").write_text(json.dumps(report,indent=2))
    print("STEP_CACHE_REPORT",json.dumps(report),flush=True)
    assert unchanged

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("f08","c","bank","prior","onpath","sweep","vocab","tokenizer","batch","out"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();run(a.f08,a.c,a.bank,a.prior,a.onpath,a.sweep,a.vocab,a.tokenizer,a.batch,a.out)
