"""Accelerated L7 repeat: same physical base, objective, schedule and tests."""
import argparse,json,hashlib,gc,time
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
from .native_fast_ffn_train import extract,train_arm,parity
from .native_training_evaluation import evaluate_modes
from .native_late_model import WIDTH
from .native_language_pilot import totals
from research.calibri2.fusion_growth.g44_512_joint import suite

def run(f08,c,bank,prior,onpath,sweep,vocab,tokenizer,batch,l6,speed,out):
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
    speed_report=json.loads((speed/"TRAIN_SPEED_REPORT.json").read_text())
    assert speed_report["parent_sha"]==C_SHA and speed_report["bank_sha"]==BANK_SHA and speed_report["research_gate_pass"]
    wall_start=time.perf_counter()
    previous=json.loads((l6/"L6_REPORT.json").read_text())
    assert previous["parent_sha"]==C_SHA and not previous["research_gate_pass"]
    assert previous["arms"]["joint"]["bank_sha"]=="021d49ac4900e3ae06f9b6248a43c302afcce78a282a8e129ae2d33db8b5a5b2"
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
    exe=build(out,batch=True,prefix_cache=True,full_cache=True);runtime=TextRuntime(exe,plans,out)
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
        assert np.array_equal(np.array(probe[:,-WIDTH:-WIDTH+320]),np.array(data[probe_ids,-WIDTH:-WIDTH+320]))
        assert np.array_equal(np.array(probe[:,-32:]),np.array(data[probe_ids,-32:]))
        after=parity(model,probe,list(range(len(probe_ids))))
        del probe;probe_path.unlink()
        del model;gc.collect()
        scores={};stats={}
        evaluated,eval_stats=evaluate_modes(candidate_runtime,arm,rows,newtok,recipe,head,hf,backend)
        for mode in ("sequential","parallel"):
            generated,stats[mode]=evaluated[mode]
            scores[mode]=totals(generated)
            (out/(arm+"_"+mode+"_GENERATIONS.json")).write_text(json.dumps(generated,ensure_ascii=False,indent=2))
            print("FAST_L7_GENERATION",arm,mode,json.dumps(scores[mode]),flush=True)
        package=sum(p.stat().st_size for p in cand)+recipe.stat().st_size+newtok.stat().st_size+exe.stat().st_size+head.stat().st_size
        arms[arm]={"fit":fit,"after_physical_parity":after,"probe_stats":probe_stats,"scores":scores,"stats":stats,"evaluation":eval_stats,
            "bank_sha":sha(bp),"GT_sha":sha(gt),"head_sha":sha(head),"package_bytes":package,"bpp":8*package/vr["fixed_denominator"]}
        (out/"PARTIAL_FAST_L7.json").write_text(json.dumps(arms,indent=2))
    del data;path.unlink()
    a,b=arms["head_only"],arms["joint"]
    gates={"core_changes":b["fit"]["physical"]["scale_fields_changed"]>0 and b["fit"]["physical"]["centroid_fields_changed"]>0 and b["bank_sha"]!=BANK_SHA,
      "replay32":all(b["scores"][m]["REPLAY"]["exact_EOS"]==32 for m in ("sequential","parallel")),
      "TRAIN_non_regression":all(b["scores"][m]["TRAIN"]["exact_EOS"]>=a["scores"][m]["TRAIN"]["exact_EOS"] for m in ("sequential","parallel")),
      "DEV_gain":all(b["scores"][m]["DEV"]["exact_EOS"]>a["scores"][m]["DEV"]["exact_EOS"] for m in ("sequential","parallel")),
      "prior_holdout_gain":all(b["scores"][m]["FRESH_L5"]["exact_EOS"]>=a["scores"][m]["FRESH_L5"]["exact_EOS"] for m in ("sequential","parallel")),
      "bpp":b["bpp"]<=.7,"immutable_inputs":all(sha(Path(p))==h for p,h in hashes.items())}
    report={"parent_sha":C_SHA,"rejected_L6_bank_sha":previous["arms"]["joint"]["bank_sha"],"arms":arms,"feature_stats":feature_stats,
       "gates":gates,"research_gate_pass":all(gates.values()),"candidate_accepted":False,"DEV_fit_rows":0,"wall_seconds":time.perf_counter()-wall_start,"matched_speed_gate":speed_report["gates"],
       "limitations":"Repeat L7 from immutable V009c/T4096, same TRAIN/replay samples, initialization,96 epochs,batch32, optimizer and replay margin. Training-only derived tied cache and transient BLAS matrix views; frozen-head exact inactive vocabulary aggregation. Parallel native evaluation on independent CPUs where available, unchanged full tests and compact export. Numerical equivalence of initial loss/gradients tested previously; complete trajectories need not be bit-exact. Earlier11 layers, attention and NRA frozen. No rejected L6/L7 weights loaded, no fresh blind set, full J7 or GPU benchmark. Compare end-to-end against original L7 after both runs complete; no automatic promotion."}
    (out/"FAST_L7_REPORT.json").write_text(json.dumps(report,indent=2))
    print("FAST_L7_REPORT",json.dumps(report),flush=True)
    assert gates["immutable_inputs"]

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("f08","c","bank","prior","onpath","sweep","vocab","tokenizer","batch","l6","speed","out"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();run(a.f08,a.c,a.bank,a.prior,a.onpath,a.sweep,a.vocab,a.tokenizer,a.batch,a.l6,a.speed,a.out)
