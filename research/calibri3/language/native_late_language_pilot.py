"""L6 physical core-learning experiment: matched head-only and joint arms.
Real C packed runtime extracts TRAIN traces; optimizer never sees DEV features.
Both arms serialized to native physical packets and independently decoded."""
import argparse,json,hashlib,gc
from pathlib import Path
import torch
import numpy as np
from tokenizers import Tokenizer
from transformers import AutoTokenizer
from .baseline import C_SHA
from .native_core_test import BANK_SHA
from .native_language_corpus_l5 import dataset
from .native_text_bridge import TextRuntime,build
from .native_language_train import curriculum
from .native_late_train import extract,train_arm,parity
from .native_late_model import WIDTH
from .native_language_pilot import totals
from research.calibri2.fusion_growth.g44_512_joint import suite

def run(f08,c,bank,prior,onpath,sweep,vocab,tokenizer,batch,l5,out):
    torch.set_num_threads(2)
    out.mkdir(parents=True,exist_ok=False)
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    assert sha(c/"v009_candidate.safetensors")==C_SHA
    matrix=bank/"V009C_MATRIX_BANK.c3pk";assert sha(matrix)==BANK_SHA
    plans=[matrix,*[prior/k for k in ("CORE_PLAN.bin","GT_PLAN.bin","ADAPTER_PLAN.bin","LEGACY_PLAN.bin")],
        *[onpath/k for k in ("NRA_GRAPH_PLAN.bin","NRA_JOINT_PLAN.bin","NRA_BALANCE.bin")]]
    old=json.loads((onpath/"NATIVE_ONPATH_REPORT.json").read_text())
    assert old["parent_sha"]==C_SHA and old["bank_sha"]==BANK_SHA and sum(p.stat().st_size for p in plans)==old["native_model_data_bytes"]
    br=json.loads((batch/"BATCH_REPORT.json").read_text());assert br["parent_sha"]==C_SHA and br["research_gate_pass"]
    previous=json.loads((l5/"L5_REPORT.json").read_text())
    assert previous["parent_sha"]==C_SHA and not previous["research_gate_pass"]
    assert previous["candidate_sha"]=="72ffbc33d43d9b69eafa2e4b2216c0fbadf286647d83b9936a90024a285dc1f5"
    vr=json.loads((vocab/"VOCAB_REPORT.json").read_text())
    tr=json.loads((tokenizer/"TOKENIZER_NATIVE_REPORT.json").read_text())
    assert vr["parent_sha"]==tr["parent_sha"]==C_SHA and vr["extra"]==tr["n"]==4096
    assert all(r["requests"]==r["id_parity"]==r["decode_parity"] for r in tr["rows"])
    recipe=vocab/"VOCAB_RECIPE.bin";newtok=tokenizer/"TOKENIZER_expanded.c3tk"
    hf=AutoTokenizer.from_pretrained(f08/"tokenizer",local_files_only=True)
    backend=Tokenizer.from_file(str(sweep/"4096"/"candidate_tokenizer.json"))
    assert backend.get_vocab_size()==53248 and hf.eos_token_id==2
    inherited,_,_=suite(hf)
    replay=[{"id":f"replay-{i}","q":r["q"],"answer":r["answer"],"cap":8,"split":"REPLAY","task":"protected"} for i,r in enumerate(inherited[:32])]
    _,old_train,dev,fresh,new=dataset()
    # Fixed original128 TRAIN for matched diagnostic, all64 DEV and32 prior fresh.
    train=replay+old_train;rows=replay+[{**r,"cap":24} for r in old_train+dev+new]
    assert len(train)==160 and len(rows)==256
    exe=build(out,batch=True);runtime=TextRuntime(exe,plans,out)
    hashes={str(p):sha(p) for p in [*plans,recipe,newtok]}
    prefixes,samples=curriculum(hf,backend,train)
    assert len(prefixes)==886 and len(samples)==1612
    lookup={tuple(p):i for i,p in enumerate(prefixes)}
    secondary=set()
    for r in train:
        chat=hf.apply_chat_template([{"role":"user","content":r["q"]}],tokenize=False,add_generation_prompt=True)
        p=backend.encode(chat,add_special_tokens=False).ids
        g=backend.encode(chat+r["answer"],add_special_tokens=False).ids[len(p):]+[2]
        for i in range(0,len(g)-1,2):secondary.add((lookup[tuple(p+g[:i])],g[i+1]))
    selected=[s for s in samples if s[1]==0 or (s[0],s[2]) in secondary]
    assert len(selected)==1292
    data,path,feature_stats=extract(runtime,prefixes,newtok,recipe,"TRAIN_L12")
    active={s[2] for s in selected}
    for i,s,k,w in selected:
        v=data[i,640+s*53248:640+(s+1)*53248]
        assert np.isfinite(v).all()
        active.update(map(int,np.argpartition(v,-8)[-8:]))
    active=sorted(active);assert len(active)<=4096
    arms={}
    for core in (False,True):
        model,bp,gt,head,fit=train_arm(plans,recipe,data,selected,active,out,core)
        arm=fit["arm"]
        cand=[bp,plans[1],gt,*plans[3:]]
        candidate_runtime=TextRuntime(exe,cand,out)
        # Fresh native process loading physical updated bank, no learned head
        # in feature mode. Verify unchanged trace boundary + native logits.
        probe_ids=[0,31,64,len(prefixes)-1]
        probe,probe_path,probe_stats=extract(candidate_runtime,[prefixes[i] for i in probe_ids],newtok,recipe,arm+"_physical")
        assert np.array_equal(np.array(probe[:,-WIDTH:]),np.array(data[probe_ids,-WIDTH:]))
        after=parity(model,probe,list(range(len(probe_ids))))
        del probe;probe_path.unlink()
        del model;gc.collect()
        scores={};stats={}
        for mode in ("sequential","parallel"):
            generated,stats[mode]=candidate_runtime.generate(arm+"_"+mode,rows,newtok,recipe,head,hf,backend,mode)
            scores[mode]=totals(generated)
            (out/(arm+"_"+mode+"_GENERATIONS.json")).write_text(json.dumps(generated,ensure_ascii=False,indent=2))
            print("L6_GENERATION",arm,mode,json.dumps(scores[mode]),flush=True)
        package=sum(p.stat().st_size for p in cand)+recipe.stat().st_size+newtok.stat().st_size+exe.stat().st_size+head.stat().st_size
        arms[arm]={"fit":fit,"after_physical_parity":after,"probe_stats":probe_stats,"scores":scores,"stats":stats,
            "bank_sha":sha(bp),"GT_sha":sha(gt),"head_sha":sha(head),"package_bytes":package,"bpp":8*package/vr["fixed_denominator"]}
        (out/"PARTIAL_L6.json").write_text(json.dumps(arms,indent=2))
    del data;path.unlink()
    a,b=arms["head_only"],arms["joint"]
    gates={"core_changes":b["fit"]["physical"]["centroid_fields_changed"]>0 and b["bank_sha"]!=BANK_SHA,
      "replay32":all(b["scores"][m]["REPLAY"]["exact_EOS"]==32 for m in ("sequential","parallel")),
      "TRAIN_non_regression":all(b["scores"][m]["TRAIN"]["exact_EOS"]>=a["scores"][m]["TRAIN"]["exact_EOS"] for m in ("sequential","parallel")),
      "DEV_gain":all(b["scores"][m]["DEV"]["exact_EOS"]>a["scores"][m]["DEV"]["exact_EOS"] for m in ("sequential","parallel")),
      "prior_holdout_gain":all(b["scores"][m]["FRESH_L5"]["exact_EOS"]>=a["scores"][m]["FRESH_L5"]["exact_EOS"] for m in ("sequential","parallel")),
      "bpp":b["bpp"]<=.7,"immutable_inputs":all(sha(Path(p))==h for p,h in hashes.items())}
    report={"parent_sha":C_SHA,"rejected_L5_sha":previous["candidate_sha"],"arms":arms,"feature_stats":feature_stats,
       "gates":gates,"research_gate_pass":all(gates.values()),"candidate_accepted":False,"DEV_fit_rows":0,
       "limitations":"Matched head-only vs train six physical L12 FFN-down codebooks and L12 Green Tunnel gate, identical heads and objective, no rejected checkpoints. Earlier 11 layers, L12 attention/up/gate, NRA and legacy fixed; not full-core end-to-end training. Exact cached native trace is valid for these selected operators only. Offline Torch optimizer, bounded frozen tied readout slabs, no trainable dense master, physical FP16 centroid export and native re-load. Original128 TRAIN plus32 replay;64 DEV and32 prior holdout never fit, not fresh blind test. No lexical pointer in either matched arm. Not directly comparable to L5 expanded corpus; no full J7, KV cache, system-library-inclusive bpp or auto-promotion."}
    (out/"L6_REPORT.json").write_text(json.dumps(report,indent=2))
    print("L6_REPORT",json.dumps(report),flush=True)
    assert gates["immutable_inputs"]

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("f08","c","bank","prior","onpath","sweep","vocab","tokenizer","batch","l5","out"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();run(a.f08,a.c,a.bank,a.prior,a.onpath,a.sweep,a.vocab,a.tokenizer,a.batch,a.l5,a.out)
