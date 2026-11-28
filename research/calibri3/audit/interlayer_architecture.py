"""Physical factorial L6/head/child-dose diagnosis, no optimization or promotion."""
import argparse,json
from pathlib import Path
import torch
from safetensors.torch import load
from .group_mix import mix,validate
from .metrics import summarize
from .interlayer_trace import DOSES,trace_injection,first_prefixes,compare_vectors
from ..lineage import load_parent,PARENT
from ..training.curriculum import suite
from ..training.evaluate_checkpoint import load_packet,score
from research.calibri2.fusion_growth.g30_l6_parallel_preflight import digest

REJECTED="821bf26066eefd92b12cfa990c9b6e91f1b5f8890a9375c7c3017f626b874e83"

def run(g05,f08,parent,rejected,group,out):
    torch.set_num_threads(2)
    out.mkdir(parents=True,exist_ok=False)
    prior=json.loads((group/"GROUP_REPORT.json").read_text())
    assert prior["parent_sha"]==PARENT and prior["rejected_sha"]==REJECTED and prior["restored_parent"]
    restored,l6,slot,balance,tok,raw,bpp=load_parent(g05,f08,parent)
    st=restored[0];child=st[5]
    assert len(st[0].model.layers)==12 and digest(raw)==PARENT and bpp<=.7
    rejected_raw=(rejected/"v009_candidate.safetensors").read_bytes()
    assert digest(rejected_raw)==REJECTED
    p,c=load(raw),load(rejected_raw);validate(p,c)
    frozen_child={k:v.detach().cpu().clone() for k,v in child.state_dict().items()
                  if not k.startswith("language_head.")}
    assert frozen_child
    train,_,_=suite(tok);rows=train[:32]
    schedule=[(False,False,1.)]+[(h,l,d) for h in (False,True) for l in (False,True)
               for d in DOSES if (h,l,d)!=(False,False,1.)]+[(False,False,1.)]
    results=[];vectors={};ref=None
    for head_changed,l6_changed,dose in schedule:
        groups=tuple(k for k,v in (("head",head_changed),("l6",l6_changed)) if v)
        packet=mix(p,c,groups) if groups else raw
        load_packet(st,l6,slot,balance,packet)
        with trace_injection(st,balance,dose) as trace:
            totals,records=score(st,l6,slot,balance,tok,{"replay":rows})
        assert all(torch.equal(v,child.state_dict()[k].detach().cpu()) for k,v in frozen_child.items())
        first=first_prefixes(records["replay"],trace)
        if dose==0.:assert all(not bool(t["applied_child"].count_nonzero()) for t in first.values())
        if ref is None:ref=first
        shifts=compare_vectors(ref,first)
        item={"head_changed":head_changed,"l6_changed":l6_changed,"dose":dose,"packet_sha":digest(packet),
              "totals":totals["replay"],"classes":summarize(rows,records["replay"]),
              "records":records["replay"],"decoder_calls":len(trace)}
        results.append(item);vectors[(head_changed,l6_changed,dose)]=first
        (out/"arms.json").write_text(json.dumps(results,ensure_ascii=False,indent=2))
        (out/f"trace_{len(results):02}.json").write_text(json.dumps(
            [{"mode":m,"q":q,"vs_parent_active":x} for (m,q),x in shifts.items()],ensure_ascii=False))
        print("INTERLAYER_ARM",json.dumps({k:v for k,v in item.items() if k!="records"},ensure_ascii=False),flush=True)
    assert results[0]==results[-1]
    by={(x["head_changed"],x["l6_changed"],x["dose"]):x for x in results[:-1]}
    assert len(by)==20
    for (h,l),expected in { (False,False):32,(True,False):32,(False,True):30,(True,True):25}.items():
        assert all(v["exact_EOS"]==expected for v in by[h,l,1.]["totals"].values())
    interactions={}
    for mode in ("sequential","parallel"):
        for h in (False,True):
            a=lambda l,d:by[h,l,d]["totals"][mode]["exact_EOS"]
            # Positive means the active composite injection amplifies the loss
            # caused by changing L6, relative to that same loss at dose zero.
            interactions[f"{mode}/head_changed={h}"]={
              "l6_loss_by_dose":{str(d):a(False,d)-a(True,d) for d in DOSES},
              "active_minus_zero_l6_loss":(a(False,1.)-a(True,1.))-(a(False,0.)-a(True,0.))}
    comparisons=[]
    for h in (False,True):
        for d in DOSES:
            shifts=compare_vectors(vectors[h,False,d],vectors[h,True,d])
            comparisons.append({"head_changed":h,"dose":d,"l6_change_by_prompt":[
              {"mode":m,"q":q,"fields":v} for (m,q),v in shifts.items()]})
    (out/"matched_traces.json").write_text(json.dumps(comparisons,ensure_ascii=False))
    report={"parent_sha":PARENT,"rejected_sha":REJECTED,"arms":20,"restored_parent":True,
            "matched_interactions":interactions,"child_non_head_unchanged":True,
            "training_steps":0,"selected_checkpoint":None,"candidate_accepted":False,"output_gate":0,
            "limitations":"Composite interlayer injection includes NRA3/NPA1/core-related components; scaling after cap is not isolated NRA3 or language-head removal. Endpoint effects on inherited TRAIN32 only, not a training-causal proof. No DEV/J7 or candidate promotion."}
    (out/"INTERLAYER_REPORT.json").write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print("INTERLAYER_REPORT",json.dumps(report,ensure_ascii=False),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for n in ("g05","f08","parent","rejected","group","out"):p.add_argument("--"+n,type=Path,required=True)
    a=p.parse_args();run(a.g05,a.f08,a.parent,a.rejected,a.group,a.out)
