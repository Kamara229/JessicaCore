"""Isolated shared Green Tunnel training, native physical reload."""
import argparse,hashlib,json,struct,time
import torch
from torch.nn import functional as F
from .native_architecture_model import ArchitectureModel
from .native_arch_language_train import prepare,warmup
from .native_second_slot_train import fit_second,diagnostics
from .native_adaptive_calibration import calibrate
from .native_language_corpus_l5 import dataset
from .native_language_corpus_l4 import render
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
    # Predeclared balanced subset of 16 whole TRAIN facts, never fit DEV.
    train=[r for i,r in enumerate(corpus()["TRAIN"]) if (i//4)%2==0]
    assert len(train)==64
    rows=replay+train
    prefixes,samples=curriculum(hf,backend,rows)
    all_samples=list(samples)
    lookup={p:i for i,p in enumerate(prefixes)}
    second=set()
    for r in rows:
        chat=hf.apply_chat_template([{"role":"user","content":r["q"]}],tokenize=False,add_generation_prompt=True)
        p=backend.encode(chat,add_special_tokens=False).ids
        g=backend.encode(chat+r["answer"],add_special_tokens=False).ids[len(p):]+[2]
        for i in range(0,len(g)-1,2):second.add((lookup[tuple(p+g[:i])],g[i+1]))
    samples=[s for s in samples if s[1]==0 or (s[0],s[2]) in second]
    rt=TextRuntime(build(out,batch=True,prefix_cache=True,full_cache=True),plans,out)
    torch.set_num_threads(2)
    data,path,stats=rt.features(prefixes,newtok,recipe,53248)
    active,cache,lookup=prepare(data,samples)
    assert len(lookup)==len(prefixes)
    warm,hp,warmfit=warmup(active,cache,out)
    def evaluate(runtime,name,head,rows):
        result,ev=evaluate_modes(runtime,name,rows,newtok,recipe,head,hf,backend)
        scores={}
        for mode,(gen,st) in result.items():
            scores[mode]=totals(gen)
            (out/(name+"_"+mode+".json")).write_text(json.dumps(gen,ensure_ascii=False,indent=2))
        return scores,ev
    warm_scores,warm_eval=evaluate(rt,"warm_replay",hp,replay)
    modes=("sequential","parallel")
    protected=all(warm_scores[m]["REPLAY"]["exact_EOS"]==32 for m in modes)
    report={"parent_sha":C_SHA,"bank_sha":BANK_SHA,"train_rows":len(train),"replay_rows":32,"prefixes":len(prefixes),"supervised_slots":len(samples),"active_rows":len(active),"warmup":warmfit,"warmup_scores":warm_scores,"warmup_eval":warm_eval,"warmup_gate":protected,"candidate_accepted":False}
    if protected:
        _,_,dev,_,prior_fresh=dataset()
        fresh=render((("Мама","режет","огурец"),("Папа","несёт","чемодан"),("Бабушка","вышивает","салфетку"),("Девочка","лепит","кувшин"),("Повар","чистит","картофель"),("Учитель","открывает","журнал"),("Миша","находит","камешек"),("Анна","покупает","блокнот")),"FRESH_ARCH")
        assert len(fresh)==32 and not {r["answer"] for r in fresh}&{r["answer"] for r in train+dev+prior_fresh}
        evaluation=replay+[{**r,"cap":24} for r in train+dev+prior_fresh+fresh]
        refined,rp,fit=fit_second(warm,cache,samples,out)
        threshold,cal=calibrate(data,prefixes,all_samples,refined)
        arms={};records={}
        for mode in ("sequential","parallel","adaptive"):
            gen,st=rt.generate("adaptive_test_"+mode,evaluation,newtok,recipe,rp,hf,backend,mode,adaptive_margin=threshold if mode=="adaptive" else None)
            records[mode]=gen
            (out/(mode+"_GENERATIONS.json")).write_text(json.dumps(gen,ensure_ascii=False,indent=2))
            arms[mode]={"scores":totals(gen),"stats":st,"calls":sum(r["calls"] for r in gen)}
        a,b=records["sequential"],records["adaptive"]
        parity={};calls={}
        for x,y in zip(a,b):
            k=x["split"];v=parity.setdefault(k,{"n":0,"identical_ids":0})
            v["n"]+=1;v["identical_ids"]+=int(x["ids"]==y["ids"])
            z=calls.setdefault(k,{"sequential":0,"adaptive":0,"emitted":0})
            z["sequential"]+=x["calls"];z["adaptive"]+=y["calls"];z["emitted"]+=len(y["ids"])
        denom=json.loads((vocab/"VOCAB_REPORT.json").read_text())["fixed_denominator"]
        size=sum(p.stat().st_size for p in plans)+recipe.stat().st_size+newtok.stat().st_size+rt.exe.stat().st_size+rp.stat().st_size
        bpp=8*size/denom
        gates={"replay32":all(arms[m]["scores"]["REPLAY"]["exact_EOS"]==32 for m in arms),
               "calibration_feasible":cal["feasible"],
               "exact_sequential_ids":all(v["n"]==v["identical_ids"] for v in parity.values()),
               "language_call_reduction":calls["TRAIN"]["adaptive"]<=.9*calls["TRAIN"]["sequential"],
               "bpp":bpp<=.7}
        report.update({"second_fit":fit,"calibration":cal,"arms":arms,"parity":parity,"calls_by_split":calls,"bpp":bpp,"gates":gates,"research_gate_pass":all(gates.values())})
    else:report.update({"research_gate_pass":False,"stopped":"warmup failed protection gate; no core continuation"})
    del data;path.unlink()
    report["immutable_inputs"]=all(sha(Path(p))==h for p,h in hashes.items())
    report["limitations"]="Fresh original V009c, recreate protected warm and independent calibrated second head. Optional new native adaptive command accepts second token only at TRAIN-calibrated margin threshold, otherwise emits first only. All gold TRAIN/replay positions including odd positions calibrate; no held labels for gate selection. Actual generation compares greedy IDs, calls and quality. No guarantee of equivalence, no added weights, ordinary sequential/parallel ABI unchanged, no full J7 or promotion."
    (out/"ADAPTIVE_REPORT.json").write_text(json.dumps(report,indent=2))
    print("ADAPTIVE_REPORT",json.dumps(report),flush=True)
    assert report["immutable_inputs"]

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("f08","c","bank","prior","onpath","sweep","vocab","tokenizer","batch","out"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();run(a.f08,a.c,a.bank,a.prior,a.onpath,a.sweep,a.vocab,a.tokenizer,a.batch,a.out)
