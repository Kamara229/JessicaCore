"""Recovery from V008, with weighted V009b as historical control; TRAIN only."""
import argparse,json,os
from pathlib import Path
import torch
from .lineage import load_parent,PARENT
from .device import move
from .training.curriculum import suite
from .training.learn import train_epoch
from .training.evaluate_checkpoint import load_packet,score
from .audit.metrics import summarize
from .training.interlayer_alignment import restore_existing
from safetensors.torch import load
from research.calibri2.fusion_growth.g30_l6_parallel_preflight import install,digest,G05

def run(g05,f08,parent,audit,rejected,weighted,component,out):
    assert torch.backends.mps.is_available() and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK")=="0"
    torch.set_num_threads(2);torch.manual_seed(20270208)
    out.mkdir(parents=True,exist_ok=False)
    diag=json.loads((audit/"report.json").read_text())
    hist=json.loads((rejected/"V009_REPORT.json").read_text())
    weighted_report=json.loads((weighted/"V009B_REPORT.json").read_text())
    diagnostic=json.loads((component/"COMPONENT_REPORT.json").read_text())
    assert weighted_report["parent_sha"]==diagnostic["parent_sha"]==PARENT
    assert weighted_report["candidate_sha"]=="164456b50b7e9694e3166decb7b6e03ee88bec5291d8e064903241ac04ba14ef"
    assert not weighted_report["train_only_gate"] and diagnostic["restored_parent"] and diagnostic["arms"]==36
    assert diagnostic["effects"]["sequential/head_changed=True"]["marginal_component_effect_on_l6_loss"]["structured_NRA3"]==5.0
    assert diag["parent_sha"]==hist["parent_sha"]==PARENT and diag["parent_restored"]
    assert diag["rejected_sha"]==hist["candidate_sha"]=="821bf26066eefd92b12cfa990c9b6e91f1b5f8890a9375c7c3017f626b874e83"
    assert hist["local_learning_gate"] is False
    restored,l6,slot,balance,tok,raw,bpp=load_parent(g05,f08,parent)
    st=restored[0];assert len(st[0].model.layers)==12 and bpp<=.7
    train,_,_=suite(tok)
    before,base=score(st,l6,slot,balance,tok,{"replay":train[:32]})
    assert all(v["exact_EOS"]==32 for v in before["replay"].values())
    move(restored,l6,slot,balance,"mps")
    with install(st,6,l6):
        final,training=train_epoch(restored,l6,slot,balance,train,raw,out,replay_weight=8,align_interlayer=True)
    move(restored,l6,slot,balance,"cpu")
    load_packet(st,l6,slot,balance,final)
    restore_existing(st,load(final))
    after,records=score(st,l6,slot,balance,tok,{"train":train,"replay":train[:32]})
    (out/"TRAIN_EVAL.json").write_text(json.dumps(records,ensure_ascii=False))
    bpp+=8*(len(final)-len(raw))/G05
    classes=summarize(train[:32],records["replay"])
    class_train={m:{c:sum(r["answer"]==r["expected"] and r["ids"][-1]==2 for r in records["train"] if r["mode"]==m and r["expected"]==c) for c in ("а","м")} for m in ("sequential","parallel")}
    gates={"replay":all(v["exact_EOS"]==32 for v in after["replay"].values()),
           "train_improved":all(after["train"][m]["exact_EOS"]>weighted_report["after"]["train"][m]["exact_EOS"] for m in ("sequential","parallel")),
           "train_mastered":all(v["exact_EOS"]==512 for v in after["train"].values()),
           "bpp":bpp<=.7,"physical":all(v["changed_fp16_values"]>0 for v in training["groups"].values())}
    assert training["align_interlayer"] and training["gate_gradient_max"]>0
    assert set(training["groups"])=={"head","l6","core","GT","interlayer"}
    assert training["unique_train"]==512 and training["exposures"]==576 and training["updates"]==32
    report={"parent_sha":PARENT,"candidate_sha":digest(final),"known_payload_bpp":bpp,"training":training,
            "historical_v009b":{"train":weighted_report["after"]["train"],"replay":weighted_report["after"]["replay"]},
            "after":after,"replay_classes":classes,"train_classes":class_train,"gates":gates,
            "train_only_gate":all(gates.values()),"candidate_accepted":False,"output_gate":0,
            "limitations":"Historical control, not same-run paired control. TRAIN only, no DEV scoring or J7 certification. No automatic promotion."}
    (out/"V009F_REPORT.json").write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print("V009F_REPORT",json.dumps(report,ensure_ascii=False),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for n in ("g05","f08","parent","audit","rejected","weighted","component","out"):p.add_argument("--"+n,type=Path,required=True)
    a=p.parse_args();run(a.g05,a.f08,a.parent,a.audit,a.rejected,a.weighted,a.component,a.out)
