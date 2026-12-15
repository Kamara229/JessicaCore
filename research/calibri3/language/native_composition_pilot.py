"""Isolated shared Green Tunnel training, native physical reload."""
import argparse,hashlib,json,struct,time
import torch
from torch.nn import functional as F
from .native_architecture_model import ArchitectureModel
from .native_arch_language_train import prepare,warmup,continue_fit
from .native_composition_corpus import dataset,pair_metrics,coverage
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
    train,held,para=dataset()
    audit=coverage(hf,backend,train,held+para)
    assert all(x["unseen_target_tokens"]==0 for x in audit.values()),audit
    assert len(train)==52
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
        scores={};pairs={}
        for mode,(gen,st) in result.items():
            scores[mode]=totals(gen)
            pairs[mode]=pair_metrics(gen,rows)
            (out/(name+"_"+mode+".json")).write_text(json.dumps(gen,ensure_ascii=False,indent=2))
        return scores,{**ev,"contrast_pairs":pairs}
    warm_scores,warm_eval=evaluate(rt,"warm_replay",hp,replay)
    modes=("sequential","parallel")
    protected=all(warm_scores[m]["REPLAY"]["exact_EOS"]==32 for m in modes)
    report={"parent_sha":C_SHA,"bank_sha":BANK_SHA,"train_rows":len(train),"coverage":audit,"held_rows":len(held),"paraphrase_rows":len(para),"replay_rows":32,"prefixes":len(prefixes),"supervised_slots":len(samples),"active_rows":len(active),"warmup":warmfit,"warmup_scores":warm_scores,"warmup_eval":warm_eval,"warmup_gate":protected,"candidate_accepted":False}
    if protected:
        evaluation=replay+train+held+para
        arms={}
        for joint in (False,True):
            name="joint" if joint else "head_only"
            cand,head,fit=continue_fit(plans,recipe,prefixes,samples,cache,lookup,warm,out,joint)
            candidate=TextRuntime(rt.exe,cand,out)
            scores,ev=evaluate(candidate,name,head,evaluation)
            denom=json.loads((vocab/"VOCAB_REPORT.json").read_text())["fixed_denominator"]
            size=sum(p.stat().st_size for p in cand)+recipe.stat().st_size+newtok.stat().st_size+rt.exe.stat().st_size+head.stat().st_size
            arms[name]={"fit":fit,"scores":scores,"eval":ev,"bpp":8*size/denom,"plan_shas":[sha(p) for p in cand],"head_sha":sha(head)}
            print("COMPOSITION_ARM",name,json.dumps(arms[name]),flush=True)
        a,b=arms["head_only"],arms["joint"]
        count=lambda arm,m,s:arm["scores"][m][s]["exact_EOS"]
        gates={"replay32":all(count(b,m,"REPLAY")==32 for m in modes),"train_non_regression":all(count(b,m,"TRAIN")>=count(a,m,"TRAIN") for m in modes),"composition_gain":all(count(b,m,"COMPOSE")>count(a,m,"COMPOSE") for m in modes),"paraphrase_non_regression":all(count(b,m,"PARAPHRASE")>=count(a,m,"PARAPHRASE") for m in modes),"contrast_pair_gain":all(b["eval"]["contrast_pairs"][m]["COMPOSE"]["both_exact_EOS"]>a["eval"]["contrast_pairs"][m]["COMPOSE"]["both_exact_EOS"] for m in modes),"bpp":b["bpp"]<=.7}
        report.update({"arms":arms,"gates":gates,"research_gate_pass":all(gates.values())})
    else:report.update({"research_gate_pass":False,"stopped":"warmup failed protection gate; no core continuation"})
    report["immutable_inputs"]=all(sha(Path(p))==h for p,h in hashes.items())
    report["limitations"]="Original V009c only, newly trained rank64 slot heads, 160-epoch cached TRAIN/replay warmup; require 32/32 native replay in both modes before matched two-epoch continuation. All409 physical matrices and GT/NRA/NPA in joint arm; head-only arm same initial head and same prefix batches, exact full vocabulary loss, smaller component LRs, no rejected weights. Frozen legacy adapters/norms/event head. No full J7, no automatic promotion. Controlled held-out subject/object pairs across both verbs, held-out question paraphrases, known target token vocabulary and same-context contrast pairs. Not an external blind benchmark or free conversation."
    (out/"ARCH_LANGUAGE_REPORT.json").write_text(json.dumps(report,indent=2))
    print("ARCH_LANGUAGE_REPORT",json.dumps(report),flush=True)
    assert report["immutable_inputs"]

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("f08","c","bank","prior","onpath","sweep","vocab","tokenizer","batch","out"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();run(a.f08,a.c,a.bank,a.prior,a.onpath,a.sweep,a.vocab,a.tokenizer,a.batch,a.out)
