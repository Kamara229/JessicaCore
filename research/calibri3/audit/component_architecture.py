"""Real CPU gate-mask and projector audit, fixed parent/rejected endpoint mixtures."""
import argparse,json
from pathlib import Path
import torch
from safetensors.torch import load
from .group_mix import mix,validate
from .metrics import summarize
from .component_scope import MASKS,FULL,components,factorial_effects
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
    rej=(rejected/"v009_candidate.safetensors").read_bytes();assert digest(rej)==REJECTED
    p,c=load(raw),load(rej);validate(p,c)
    frozen={k:v.detach().cpu().clone() for k,v in child.state_dict().items() if not k.startswith("language_head.")}
    assert frozen
    train,_,_=suite(tok);rows=train[:32]
    anchor=(False,False,FULL,True)
    schedule=[anchor]+[(h,l,m,True) for h in (False,True) for l in (False,True)
                       for m in MASKS if (h,l,m,True)!=anchor]
    schedule += [(h,l,FULL,False) for h in (False,True) for l in (False,True)]+[anchor]
    results=[]
    for h,l,mask,projection in schedule:
        groups=tuple(k for k,v in (("head",h),("l6",l)) if v)
        packet=mix(p,c,groups) if groups else raw
        load_packet(st,l6,slot,balance,packet)
        with components(child,mask,projection):
            totals,records=score(st,l6,slot,balance,tok,{"replay":rows})
        assert all(torch.equal(v,child.state_dict()[k].detach().cpu()) for k,v in frozen.items())
        item={"head_changed":h,"l6_changed":l,"mask":mask,"projection":projection,
              "packet_sha":digest(packet),"totals":totals["replay"],
              "classes":summarize(rows,records["replay"]),"records":records["replay"]}
        results.append(item)
        (out/"arms.json").write_text(json.dumps(results,ensure_ascii=False,indent=2))
        print("COMPONENT_ARM",json.dumps({k:v for k,v in item.items() if k!="records"},ensure_ascii=False),flush=True)
    assert results[0]==results[-1]
    by={(x["head_changed"],x["l6_changed"],x["mask"],x["projection"]):x for x in results[:-1]}
    assert len(by)==36
    for (h,l),expected in { (False,False):32,(True,False):32,(False,True):30,(True,True):25}.items():
        assert all(v["exact_EOS"]==expected for v in by[h,l,FULL,True]["totals"].values())
    effects={}
    for mode in ("sequential","parallel"):
        for h in (False,True):
            def accuracy(l,m,projection=True):
                return by[h,l,m,projection]["totals"][mode]["exact_EOS"]
            loss={m:accuracy(False,m)-accuracy(True,m) for m in MASKS}
            effects[f"{mode}/head_changed={h}"]={
                "l6_loss_by_mask":{"".join(map(str,m)):v for m,v in loss.items()},
                "marginal_component_effect_on_l6_loss":factorial_effects(loss),
                "projection_off_l6_loss":accuracy(False,FULL,False)-accuracy(True,FULL,False),
                "projection_on_l6_loss":loss[FULL],
                "projection_on_minus_off_l6_loss":loss[FULL]-(accuracy(False,FULL,False)-accuracy(True,FULL,False))}
    report={"parent_sha":PARENT,"rejected_sha":REJECTED,"arms":36,"restored_parent":True,
            "effects":effects,"training_steps":0,"selected_checkpoint":None,
            "candidate_accepted":False,"output_gate":0,
            "limitations":"Output-gate mask ablation, not removal of all internal computations or a pure isolated NRA3 module. Nonlinear cap remains active; effects include interactions. Projector off tests learned virtual-slot correction only. TRAIN32 endpoint diagnosis, no training, DEV, J7 or promotion."}
    (out/"COMPONENT_REPORT.json").write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print("COMPONENT_REPORT",json.dumps(report,ensure_ascii=False),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for n in ("g05","f08","parent","rejected","group","out"):p.add_argument("--"+n,type=Path,required=True)
    a=p.parse_args();run(a.g05,a.f08,a.parent,a.rejected,a.group,a.out)
