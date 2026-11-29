"""First variable-length language learning on the T4096 research candidate.
Original V009c remains immutable. Native text generation before/after,
full-vocabulary CE on actual native causal TRAIN states, 32 protected replay.
No DEV fitting, no gold tokens in generation requests, no automatic promotion."""
import argparse,json,hashlib
from pathlib import Path
from collections import defaultdict
import torch
from tokenizers import Tokenizer
from transformers import AutoTokenizer
from .baseline import C_SHA
from .native_core_test import BANK_SHA
from .corpus import corpus
from .native_text_bridge import TextRuntime,build
from .native_language_train import curriculum,fit
from research.calibri2.fusion_growth.g44_512_joint import suite

def totals(rows):
    t=defaultdict(lambda:{"n":0,"exact_EOS":0,"EOS":0,"empty":0,"invalid_utf8":0})
    for r in rows:
        for key in (r["split"],r["split"]+"/"+r["task"]):
            a=t[key];a["n"]+=1
            a["exact_EOS"]+=int(r["exact_EOS"]);a["EOS"]+=int(r["EOS"])
            a["empty"]+=int(not r["answer"]);a["invalid_utf8"]+=int("\ufffd" in r["answer"])
    return dict(t)

def run(f08,c,bank,prior,onpath,sweep,vocab,tokenizer,oldseq,oldpar,out):
    torch.set_num_threads(2)
    out.mkdir(parents=True,exist_ok=False)
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    assert sha(c/"v009_candidate.safetensors")==C_SHA
    matrix=bank/"V009C_MATRIX_BANK.c3pk";assert sha(matrix)==BANK_SHA
    old=json.loads((onpath/"NATIVE_ONPATH_REPORT.json").read_text())
    assert old["parent_sha"]==C_SHA and old["bank_sha"]==BANK_SHA
    plans=[matrix,*[prior/k for k in ("CORE_PLAN.bin","GT_PLAN.bin","ADAPTER_PLAN.bin","LEGACY_PLAN.bin")],
        *[onpath/k for k in ("NRA_GRAPH_PLAN.bin","NRA_JOINT_PLAN.bin","NRA_BALANCE.bin")]]
    assert sum(p.stat().st_size for p in plans)==old["native_model_data_bytes"]
    vr=json.loads((vocab/"VOCAB_REPORT.json").read_text())
    tr=json.loads((tokenizer/"TOKENIZER_NATIVE_REPORT.json").read_text())
    assert vr["parent_sha"]==tr["parent_sha"]==C_SHA and vr["extra"]==tr["n"]==4096
    assert all(r["requests"]==r["id_parity"]==r["decode_parity"] for r in tr["rows"])
    recipe=vocab/"VOCAB_RECIPE.bin";assert recipe.stat().st_size==vr["recipe_bytes"]
    oldtok=tokenizer/"TOKENIZER_old.c3tk";newtok=tokenizer/"TOKENIZER_expanded.c3tk"
    hf=AutoTokenizer.from_pretrained(f08/"tokenizer",local_files_only=True)
    backend=Tokenizer.from_file(str(sweep/"4096"/"candidate_tokenizer.json"))
    assert backend.get_vocab_size()==53248 and hf.eos_token_id==2
    inherited,_,_=suite(hf)
    replay=[{"id":f"replay-{i}","q":r["q"],"answer":r["answer"],"cap":8,"split":"REPLAY","task":"protected"}
            for i,r in enumerate(inherited[:32])]
    splits=corpus()
    train=replay+splits["TRAIN"]
    rows=replay+[{**r,"cap":24} for r in splits["TRAIN"][:16]+splits["DEV"][:16]]
    assert len(train)==160 and len(rows)==64
    runtime=TextRuntime(build(out),plans,out)
    all_results={};all_stats={}
    input_hashes={str(p):sha(p) for p in [*plans,recipe,oldtok,newtok]}
    def evaluate(arm,tk,rec,head,tok):
        for mode in ("sequential","parallel"):
            name=arm+"_"+mode
            result,stats=runtime.generate(name,rows,tk,rec,head,hf,tok,mode)
            all_results[name]=totals(result);all_stats[name]=stats
            (out/(name+"_GENERATIONS.json")).write_text(json.dumps(result,ensure_ascii=False,indent=2))
            print("TEXT_EVAL",name,json.dumps(all_results[name]),flush=True)
            if arm=="original":
                prior=oldseq if mode=="sequential" else oldpar
                old_rows=json.loads((prior/"GENERATIONS.json").read_text())
                assert len(old_rows)==64
                assert all((a["id"],a["q"],a["ids"],a["answer"])==(b["id"],b["q"],b["ids"],b["answer"]) for a,b in zip(result,old_rows))
            (out/"PARTIAL.json").write_text(json.dumps({"results":all_results,"stats":all_stats},indent=2))
    evaluate("original",oldtok,"-","-",hf.backend_tokenizer)
    evaluate("expanded_before",newtok,recipe,"-",backend)
    prefixes,samples=curriculum(hf,backend,train)
    assert len(prefixes)>len(train)
    print("LANGUAGE_CURRICULUM",json.dumps({"train":128,"replay":32,"dev_fit":0,"prefixes":len(prefixes),"slots":len(samples)}),flush=True)
    data,path,feature_stats=runtime.features(prefixes,newtok,recipe,53248)
    candidate=out/"T4096_LANGUAGE_CANDIDATE.bin"
    fit_report=fit(data,samples,53248,candidate)
    del data;path.unlink()
    evaluate("expanded_after",newtok,recipe,candidate,backend)
    base_bytes=sum(p.stat().st_size for p in plans)+recipe.stat().st_size+newtok.stat().st_size+runtime.exe.stat().st_size
    total=base_bytes+candidate.stat().st_size
    bpp=8*total/vr["fixed_denominator"]
    gates={"replay32_both_modes":all(all_results["expanded_after_"+m]["REPLAY"]["exact_EOS"]==32 for m in ("sequential","parallel")),
        "language_TRAIN_gain_both_modes":all(all_results["expanded_after_"+m]["TRAIN"]["exact_EOS"]>all_results["expanded_before_"+m]["TRAIN"]["exact_EOS"] for m in ("sequential","parallel")),
        "bpp":bpp<=.7,
        "immutable_parent_inputs":all(sha(Path(p))==h for p,h in input_hashes.items())}
    report={"parent_sha":C_SHA,"candidate_sha":sha(candidate),"base_package_bytes":base_bytes,
        "candidate_package_bytes":total,"package_bpp":bpp,"training":fit_report,"feature_stats":feature_stats,
        "results":all_results,"stats":all_stats,"gates":gates,"research_gate_pass":all(gates.values()),
        "candidate_accepted":False,"training_rows":128,"replay_rows":32,"DEV_fit_rows":0,
        "limitations":"First frozen-core variable-length Russian training, native hidden features and offline Torch rank32 head optimizer only. Actual FP16 sidecar used for text generation on native CPU. Sparse correction is additive, all vocabulary scores remain eligible; no FP32 full weight master. 16 TRAIN and 16 DEV generation probes per mode, 32 inherited TRAIN replay; not full J7. T4096 provisional candidate, no promotion even if gate passes. Package includes model plans, recipe, compact tokenizer, one executable, learned sidecar; excludes OS shared libs (PCRE2/zlib/libc/OpenMP). Full-prefix recomputation, cap256, no KV cache. No universal Unicode guarantee."}
    (out/"LANGUAGE_LEARNING_REPORT.json").write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print("LANGUAGE_LEARNING_REPORT",json.dumps(report,ensure_ascii=False),flush=True)
    assert gates["immutable_parent_inputs"]
    # A rejected learning result is evidence, not infrastructure failure.
    # Its artifact is never used automatically as a parent.

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("f08","c","bank","prior","onpath","sweep","vocab","tokenizer","oldseq","oldpar","out"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();run(a.f08,a.c,a.bank,a.prior,a.onpath,a.sweep,a.vocab,a.tokenizer,a.oldseq,a.oldpar,a.out)
