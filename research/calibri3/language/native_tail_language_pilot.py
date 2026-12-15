"""Validate full-sequence L10 output/GT carry boundary for future L11-L12 learning."""
import argparse,hashlib,json,struct,time
import torch
from torch.nn import functional as F
from .native_tail_language_model import TailLanguageModel
from .native_tail_language_train import fit,compare
from .native_language_corpus_l5 import dataset
from .native_training_evaluation import evaluate_modes
from .native_language_pilot import totals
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
    # Keep exactly even block starts for slot2 as in L7.
    lookup={p:i for i,p in enumerate(prefixes)}
    second=set()
    for r in rows:
        chat=hf.apply_chat_template([{"role":"user","content":r["q"]}],tokenize=False,add_generation_prompt=True)
        p=backend.encode(chat,add_special_tokens=False).ids
        g=backend.encode(chat+r["answer"],add_special_tokens=False).ids[len(p):]+[2]
        for i in range(0,len(g)-1,2):second.add((lookup[tuple(p+g[:i])],g[i+1]))
    samples=[s for s in samples if s[1]==0 or (s[0],s[2]) in second]
    assert len(rows)==64 and len(prefixes)==268
    exe=build(out,batch=True,prefix_cache=True,full_cache=True);rt=TextRuntime(exe,plans,out)
    def extract(rt,prefixes,name):
        req=out/(name+"_req.bin");dest=out/(name+"_trace.bin")
        with req.open("wb") as f:
            f.write(struct.pack("<I",len(prefixes)))
            for p in prefixes:f.write(struct.pack("<"+"I"*(len(p)+1),len(p),*p))
        stats=rt.call(name,newtok,recipe,"-","tail11",req,dest)
        raw=np.fromfile(dest,dtype="<f4",offset=4);off=0;states=[];refs=[]
        with dest.open("rb") as f:assert struct.unpack("<I",f.read(4))[0]==len(prefixes)
        for p in prefixes:
            n=640+2*53248;refs.append(raw[off:off+n].copy());off+=n
            a=raw[off:off+len(p)*352];off+=len(p)*352
            states.append((torch.from_numpy(a[:len(p)*320].copy()).reshape(-1,320),torch.from_numpy(a[len(p)*320:].copy()).reshape(-1,32)))
        assert off==raw.size and stats["core_forwards"]==len(prefixes)
        req.unlink();dest.unlink()
        return states,refs,stats
    states,refs,extract_stats=extract(rt,prefixes,"TRAIN_FULL_TAIL")
    active={s[2] for s in samples}
    for i,s,k,w in samples:
        z=refs[i][640+s*53248:640+(s+1)*53248]
        active.update(map(int,np.argpartition(z,-8)[-8:]))
    active=sorted(active);assert len(active)<=4096
    _,_,dev,_,fresh=dataset()
    evaluation=replay+[{**r,"cap":24} for r in rows[32:]+dev+fresh]
    assert len(evaluation)==160
    vr=json.loads((vocab/"VOCAB_REPORT.json").read_text())
    arms={}
    for joint in (False,True):
        bp,hp,report=fit(plans,recipe,states,refs,samples,active,out,joint)
        name=report["name"];cand=[bp,*plans[1:]]
        candidate=TextRuntime(exe,cand,out)
        probe=[0,31,64,len(states)-1]
        ps,pr,stats=extract(candidate,[prefixes[j] for j in probe],name+"_reload")
        for i,j in enumerate(probe):
            assert all(torch.equal(a,b) for a,b in zip(ps[i],states[j]))
        reloaded=TailLanguageModel(cand,recipe,active,joint)
        report["post_physical_parity"]=compare(reloaded,ps,pr,range(len(probe)))
        del reloaded
        generated,ev=evaluate_modes(candidate,name,evaluation,newtok,recipe,hp,hf,backend)
        scores={}
        for mode,(records,st) in generated.items():
            scores[mode]=totals(records)
            (out/(name+"_"+mode+"_GENERATIONS.json")).write_text(json.dumps(records,ensure_ascii=False,indent=2))
        package=sum(p.stat().st_size for p in cand)+recipe.stat().st_size+newtok.stat().st_size+exe.stat().st_size+hp.stat().st_size
        arms[name]={"fit":report,"scores":scores,"evaluation":ev,"bank_sha":sha(bp),"head_sha":sha(hp),"bpp":8*package/vr["fixed_denominator"]}
        print("TAIL_LANGUAGE_ARM",json.dumps(arms[name]),flush=True)
    a,b=arms["L12_only"],arms["joint"]
    modes=("sequential","parallel")
    gates={"replay32":all(b["scores"][m]["REPLAY"]["exact_EOS"]==32 for m in modes),
      "train_non_regression":all(b["scores"][m]["TRAIN"]["exact_EOS"]>=a["scores"][m]["TRAIN"]["exact_EOS"] for m in modes),
      "dev_gain":all(b["scores"][m]["DEV"]["exact_EOS"]>a["scores"][m]["DEV"]["exact_EOS"] for m in modes),
      "holdout_non_regression":all(b["scores"][m]["FRESH_L5"]["exact_EOS"]>=a["scores"][m]["FRESH_L5"]["exact_EOS"] for m in modes),
      "bpp":b["bpp"]<=.7,"immutable_inputs":all(sha(Path(p))==h for p,h in hashes.items())}
    report={"parent_sha":C_SHA,"arms":arms,"gates":gates,"research_gate_pass":all(gates.values()),"candidate_accepted":False,"feature_stats":extract_stats,"limitations":"Matched eight-epoch small pilot, 32 language TRAIN and32 replay, same prefix batches, fresh V009c in both arms, no rejected bank inherited. Only L11 FFN trainability differs. Frozen attention, GT, tied readout; both train new slot heads. Full vocabulary objective and real native generation. DEV and repeated holdout only, no new blind set or J7."}
    (out/"TAIL_LANGUAGE_REPORT.json").write_text(json.dumps(report,indent=2))
    print("TAIL_LANGUAGE_REPORT",json.dumps(report),flush=True)
    assert gates["immutable_inputs"]

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("f08","c","bank","prior","onpath","sweep","vocab","tokenizer","batch","out"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();run(a.f08,a.c,a.bank,a.prior,a.onpath,a.sweep,a.vocab,a.tokenizer,a.batch,a.out)
