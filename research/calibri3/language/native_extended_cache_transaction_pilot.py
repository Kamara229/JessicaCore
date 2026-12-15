"""Isolated shared Green Tunnel training, native physical reload."""
import argparse,hashlib,json,struct,time
import torch
from torch.nn import functional as F
from .native_extended_architecture import ExtendedArchitecture
from .native_arch_language_train import prepare,warmup
from .native_transaction_train import transaction_fit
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
        for name,reuse in (("direct_projected",False),("cached_projected",True)):
            work=out/name;work.mkdir()
            local=TextRuntime(rt.exe,plans,work)
            cand,head,fit=transaction_fit(plans,recipe,prefixes,samples,lookup,warm,hp,local,replay,newtok,hf,backend,work,displacement='project',reuse_decode=reuse,model_factory=ExtendedArchitecture)
            runtime=TextRuntime(rt.exe,cand,work)
            scores,ev=evaluate(runtime,name,head,evaluation)
            denom=json.loads((vocab/"VOCAB_REPORT.json").read_text())["fixed_denominator"]
            size=sum(p.stat().st_size for p in cand)+recipe.stat().st_size+newtok.stat().st_size+rt.exe.stat().st_size+head.stat().st_size
            assert fit["trainable_scalars"]==854984+sum(p.numel() for p in warm.parameters())
            physical_adapter_delta=sum(x!=y for x,y in zip(plans[3].read_bytes(),cand[3].read_bytes()))
            arms[name]={"physical_adapter_changed_bytes":physical_adapter_delta,"scores":scores,"eval":ev,"fit":fit,"bpp":8*size/denom,"plan_shas":[sha(p) for p in cand],"head_sha":sha(head)}
        a,b=arms["direct_projected"],arms["cached_projected"]
        count=lambda arm,m,s:arm["scores"][m][s]["exact_EOS"]
        summary=b["fit"]["displacement_summary"]
        corrections=sum(x["projected"] for x in summary.values())
        # FP32 subtraction may leave small positive residuals. Report them,
        # require the direction to be approximately non-ascent, not exact.
        corrected=[x for r in b["fit"]["displacement_records"] for x in r.values() if x["projection_applied"]]
        residual=max((x["residual_relative"] for x in corrected),default=0.)
        aa,bb=a["fit"]["attempts"],b["fit"]["attempts"]
        schedule_equal=[(x["block"],x["retry"],x["committed"],x["lrs"]) for x in aa]==[(x["block"],x["retry"],x["committed"],x["lrs"]) for x in bb]
        drift=max((abs(x-y) for u,v in zip(aa,bb) for x,y in zip(u["losses"],v["losses"])),default=0.) if schedule_equal else None
        update_speed=a["fit"]["timings"]["update_seconds"]/max(b["fit"]["timings"]["update_seconds"],1e-9)
        total_speed=a["fit"]["seconds"]/max(b["fit"]["seconds"],1e-9)
        gates={"same_schedule":schedule_equal,"loss_parity":drift is not None and drift<.05,
               "generation_identical":all(json.loads((out/("direct_projected_"+m+".json")).read_text())==json.loads((out/("cached_projected_"+m+".json")).read_text()) for m in modes),
               "update_speed":update_speed>=1.1,"total_speed":total_speed>=1.05,
               "correction_exercised":corrections>0,"projection_residual":residual<.02,
               "physical_commits":b["fit"]["accepted_blocks"]>0,
               "adapter_physical_change":b["physical_adapter_changed_bytes"]>0,
               "replay32":all(count(b,m,"REPLAY")==32 for m in modes),
               "train_non_regression":all(count(b,m,"TRAIN")>=count(a,m,"TRAIN") for m in modes),
               "composition_non_regression":all(count(b,m,"COMPOSE")>=count(a,m,"COMPOSE") for m in modes),
               "paraphrase_non_regression":all(count(b,m,"PARAPHRASE")>=count(a,m,"PARAPHRASE") for m in modes),
               "bpp":b["bpp"]<=.7}
        report.update({"arms":arms,"max_loss_drift":drift,"update_speedup":update_speed,"total_speedup":total_speed,"corrections":corrections,"max_projected_relative_residual":residual,
                       "gates":gates,"research_gate_pass":all(gates.values())})
    else:report.update({"research_gate_pass":False,"stopped":"warmup failed protection gate; no core continuation"})
    report["immutable_inputs"]=all(sha(Path(p))==h for p,h in hashes.items())
    report["limitations"]="Fresh V009c and protected TRAIN52/replay32 warmup. Extended 854984 physical scalars plus warm head; matched extended observe versus extended projected AdamW. Earlier rejected extended packet is not used. No decode cache in either arm. Matched16 scheduled updates, both arms project actual AdamW displacement per disjoint component/layer group against gradient from same replay microbatch, not raw gradient surgery. Retain AdamW moments from unprojected update, exact rollback still applies. Continuous FP32 first-order constraint cannot guarantee native FP16 or unseen replay behavior; native replay32 before every commit. No extra inference fields, no full J7, no generalization acceptance or promotion."
    (out/"EXTENDED_CACHE_TX_REPORT.json").write_text(json.dumps(report,indent=2))
    print("EXTENDED_CACHE_TX_REPORT",json.dumps(report),flush=True)
    assert report["immutable_inputs"]

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("f08","c","bank","prior","onpath","sweep","vocab","tokenizer","batch","out"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();run(a.f08,a.c,a.bank,a.prior,a.onpath,a.sweep,a.vocab,a.tokenizer,a.batch,a.out)
