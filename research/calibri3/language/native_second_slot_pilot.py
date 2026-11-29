"""Isolated shared Green Tunnel training, native physical reload."""
import argparse,hashlib,json,struct,time
import torch
from torch.nn import functional as F
from .native_architecture_model import ArchitectureModel
from .native_arch_language_train import prepare,warmup
from .native_second_slot_train import fit_second,diagnostics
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
    del data;path.unlink()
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
        arms={}
        for name,head in (("warm",hp),("second_calibrated",rp)):
            scores,ev=evaluate(rt,name,head,evaluation)
            denom=json.loads((vocab/"VOCAB_REPORT.json").read_text())["fixed_denominator"]
            size=sum(p.stat().st_size for p in plans)+recipe.stat().st_size+newtok.stat().st_size+rt.exe.stat().st_size+head.stat().st_size
            arms[name]={"scores":scores,"eval":ev,"bpp":8*size/denom,"head_sha":sha(head)}
        a,b=arms["warm"],arms["second_calibrated"]
        count=lambda arm,m,s:arm["scores"][m][s]["exact_EOS"]
        gates={"replay32":all(count(b,m,"REPLAY")==32 for m in modes),
               "sequential_identical":all(a["scores"]["sequential"][k]==b["scores"]["sequential"][k] for k in a["scores"]["sequential"]),
               "parallel_train_gain":count(b,"parallel","TRAIN")>count(a,"parallel","TRAIN"),
               "parallel_DEV_non_regression":count(b,"parallel","DEV")>=count(a,"parallel","DEV"),
               "parallel_fresh_non_regression":all(count(b,"parallel",k)>=count(a,"parallel",k) for k in ("FRESH_L5","FRESH_ARCH")),
               "bpp":b["bpp"]<=.7}
        seq_a=json.loads((out/"warm_sequential.json").read_text())
        seq_b=json.loads((out/"second_calibrated_sequential.json").read_text())
        gates["sequential_identical"] &= seq_a==seq_b
        report.update({"second_fit":fit,"arms":arms,"gates":gates,"research_gate_pass":all(gates.values())})
    else:report.update({"research_gate_pass":False,"stopped":"warmup failed protection gate; no core continuation"})
    report["immutable_inputs"]=all(sha(Path(p))==h for p,h in hashes.items())
    report["limitations"]="Fresh original V009c, same TRAIN64/replay32 warmup, secondary slot only calibrated 160 epochs at actual parallel block starts. Full vocabulary CE plus margin for all targets, balanced language and replay weight, primary head and core unchanged. Native sequential output equality and parallel TRAIN improvement required; held DEV and fresh sets are existing regression sets, no held labels used for training. No full J7, new blind benchmark or promotion."
    (out/"SECOND_SLOT_REPORT.json").write_text(json.dumps(report,indent=2))
    print("SECOND_SLOT_REPORT",json.dumps(report),flush=True)
    assert report["immutable_inputs"]

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("f08","c","bank","prior","onpath","sweep","vocab","tokenizer","batch","out"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();run(a.f08,a.c,a.bank,a.prior,a.onpath,a.sweep,a.vocab,a.tokenizer,a.batch,a.out)
