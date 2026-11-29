"""Isolated shared Green Tunnel training, native physical reload."""
import argparse,hashlib,json,struct,time
import torch
from torch.nn import functional as F
from .native_architecture_model import ArchitectureModel
from .native_arch_language_train import prepare,warmup
from .native_gradient_conflict import audit as conflict_audit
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
        result=conflict_audit(plans,recipe,prefixes,samples,lookup,warm)
        report.update({"gradient_conflict":result,"research_gate_pass":result["parameters_unchanged"]})
    else:report.update({"research_gate_pass":False,"stopped":"warmup failed protection gate; no core continuation"})
    report["immutable_inputs"]=all(sha(Path(p))==h for p,h in hashes.items())
    report["limitations"]="Read-only gradient audit after fresh protected warmup on TRAIN52/replay32. Six disjoint batches of four replay and four language prefixes, separately normalized full-vocabulary losses. Per-layer FFN/attention and component gradient dot/cosine, equal-weight SGD first-order derivative and analytical language-gradient projection, not AdamW actual update or a guarantee of preserving answers. No optimizer steps, no exported candidate, no full J7 or promotion."
    (out/"GRADIENT_CONFLICT_REPORT.json").write_text(json.dumps(report,indent=2))
    print("GRADIENT_CONFLICT_REPORT",json.dumps(report),flush=True)
    assert report["immutable_inputs"]

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("f08","c","bank","prior","onpath","sweep","vocab","tokenizer","batch","out"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();run(a.f08,a.c,a.bank,a.prior,a.onpath,a.sweep,a.vocab,a.tokenizer,a.batch,a.out)
