"""Exact 2^4 CPU group ablation: no training or candidate selection."""
import argparse,json
from pathlib import Path
import torch
from safetensors.torch import load
from .group_mix import GROUPS,subsets,validate,mix,effects
from .metrics import summarize
from ..lineage import load_parent,PARENT
from ..training.curriculum import suite
from ..training.evaluate_checkpoint import load_packet,score
from research.calibri2.fusion_growth.g30_l6_parallel_preflight import digest

REJECTED="821bf26066eefd92b12cfa990c9b6e91f1b5f8890a9375c7c3017f626b874e83"

def run(g05,f08,parent,rejected,audit,out):
    torch.set_num_threads(2)
    out.mkdir(parents=True,exist_ok=False)
    diag=json.loads((audit/"report.json").read_text())
    assert diag["parent_sha"]==PARENT and diag["rejected_sha"]==REJECTED and diag["parent_restored"]
    restored,l6,slot,balance,tok,raw,bpp=load_parent(g05,f08,parent)
    st=restored[0]
    assert len(st[0].model.layers)==12 and digest(raw)==PARENT and bpp<=.7
    child=(rejected/"v009_candidate.safetensors").read_bytes()
    assert digest(child)==REJECTED
    p,c=load(raw),load(child)
    changes=validate(p,c)
    assert changes=={"head":5735,"l6":5107,"core":369,"GT":11},changes
    train,_,_=suite(tok)
    rows=train[:32];results=[]
    for groups in subsets()+[()]:
        packet=raw if not groups else child if groups==GROUPS else mix(p,c,groups)
        load_packet(st,l6,slot,balance,packet)
        totals,records=score(st,l6,slot,balance,tok,{"replay":rows})
        item={"groups":groups,"sha":digest(packet),"totals":totals["replay"],
              "classes":summarize(rows,records["replay"]),"records":records["replay"]}
        results.append(item)
        (out/"arms.json").write_text(json.dumps(results,ensure_ascii=False,indent=2))
        print("GROUP_AUDIT",json.dumps({k:v for k,v in item.items() if k!="records"},ensure_ascii=False),flush=True)
    assert results[0]==results[-1]
    assert all(x["exact_EOS"]==32 for x in results[0]["totals"].values())
    assert all(x["exact_EOS"]==23 for x in results[-2]["totals"].values())
    attribution={}
    for mode in ("sequential","parallel"):
        vals={frozenset(x["groups"]):32-x["totals"][mode]["exact_EOS"] for x in results[:-1]}
        attribution[mode]=effects(vals)
    report={"parent_sha":PARENT,"rejected_sha":REJECTED,"changed_fp16":changes,
            "arms":len(results)-1,"restored_parent":True,"loss_shapley":attribution,
            "training_steps":0,"selected_checkpoint":None,"candidate_accepted":False,"output_gate":0,
            "limitations":"Counterfactual final-state group mixing on inherited TRAIN32 only. Shapley allocates observed loss for this finite set, not the causal training trajectory. No DEV, J7, promotion or saved hybrid weights."}
    (out/"GROUP_REPORT.json").write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print("GROUP_REPORT",json.dumps(report,ensure_ascii=False),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for n in ("g05","f08","parent","rejected","audit","out"):
        p.add_argument("--"+n,type=Path,required=True)
    a=p.parse_args();run(a.g05,a.f08,a.parent,a.rejected,a.audit,a.out)
