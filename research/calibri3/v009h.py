"""V009h: train specifically on the errors of the exact V009c parent.
No rejected V009g weights, no DEV-based selection."""
import argparse,json,os
from pathlib import Path
import torch
from safetensors.torch import load
from .lineage import load_parent,PARENT
from .device import move
from .training.curriculum import suite
from .training.learn import train_epoch
from .training.evaluate_checkpoint import load_packet,score
from .training.epoch_guard import compare,correct_ids,MODES
from research.calibri2.fusion_growth.g30_l6_parallel_preflight import install,digest,G05
from .v009g import C_SHA

def run(g05,f08,parent,c,g,out):
    assert torch.backends.mps.is_available() and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK")=="0"
    torch.set_num_threads(2);torch.manual_seed(20270208)
    out.mkdir(parents=True,exist_ok=False)
    cr=json.loads((c/"V009C_REPORT.json").read_text())
    gr=json.loads((g/"V009G_REPORT.json").read_text())
    assert cr["parent_sha"]==gr["ancestor_sha"]==PARENT
    assert cr["candidate_sha"]==gr["experimental_parent_sha"]==gr["last_safe_sha"]==C_SHA
    assert gr["retained_epochs"]==0 and gr["attempted_updates"]==96
    restored,l6,slot,balance,tok,raw,bpp=load_parent(g05,f08,parent)
    st=restored[0];assert len(st[0].model.layers)==12
    working=(c/"v009_candidate.safetensors").read_bytes()
    assert digest(working)==C_SHA
    train,old,fresh=suite(tok)
    load_packet(st,l6,slot,balance,working)
    before,records=score(st,l6,slot,balance,tok,{"train":train,"replay":train[:32]})
    assert before==cr["after"]
    correct=correct_ids(records["train"],"sequential")
    assert correct==correct_ids(records["train"],"parallel") and len(correct)==340
    errors={r["q"] for r in train}-correct
    assert len(errors)==172 and not errors & {r["q"] for r in train[:32]}
    error_classes={a:sum(r["q"] in errors and r["answer"]==a for r in train) for a in ("а","м")}
    assert error_classes=={"а":39,"м":133}
    (out/"ERRORS.json").write_text(json.dumps(sorted(errors),ensure_ascii=False))
    move(restored,l6,slot,balance,"mps")
    with install(st,6,l6):
        final,training=train_epoch(restored,l6,slot,balance,train,working,out,
            replay_weight=8,freeze_l6=True,errors=errors)
    move(restored,l6,slot,balance,"cpu")
    load_packet(st,l6,slot,balance,final)
    after,items=score(st,l6,slot,balance,tok,{"train":train,"replay":train[:32]})
    fields,pfields=load(final),load(working)
    assert set(fields)==set(pfields)
    assert all(torch.equal(fields[k],pfields[k]) for k in fields if k.startswith(("l6.","slot.","balance.")))
    assert training["l6_frozen"] and training["targeted_errors"]==172
    rate=bpp+8*(len(final)-len(raw))/G05
    physical=set(training["groups"])=={"head","core","GT"} and all(v["changed_fp16_values"]>0 for v in training["groups"].values())
    guard=compare(before,after,records,items,rate,physical)
    guard["gates"]["no_previously_correct_lost"]=all(v["lost"]==0 for v in guard["per_mode"].values())
    guard["gates"]["newly_correct"]=all(v["gained"]>0 for v in guard["per_mode"].values())
    guard["continue"]=all(guard["gates"].values())
    (out/"TRAIN_EVAL.json").write_text(json.dumps(items,ensure_ascii=False))
    retained=final if guard["continue"] else working
    load_packet(st,l6,slot,balance,retained)
    (out/"last_safe.safetensors").write_bytes(retained)
    heldout,heldout_records=score(st,l6,slot,balance,tok,{"old":old,"fresh":fresh})
    (out/"HELDOUT.json").write_text(json.dumps(heldout_records,ensure_ascii=False))
    report={"parent_sha":C_SHA,"candidate_sha":digest(final),"last_safe_sha":digest(retained),
            "error_classes":error_classes,"training":{k:v for k,v in training.items() if k!="curve"},
            "before":before,"after":after,"guard":guard,"candidate_bpp":rate,"heldout":heldout,
            "candidate_accepted":False,"output_gate":0,
            "limitations":"Single targeted TRAIN epoch, not a matched factorial control. Error prompts weight4, ordinary correct prompts weight1, dedicated protected replay weight8. Freeze L6 residual and all three interlayer gates, not entire core L6. Strict preservation of all 340 previously correct TRAIN cases and replay32 for experimental continuation. No J7 certification or production promotion."}
    (out/"V009H_REPORT.json").write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print("V009H_REPORT",json.dumps(report,ensure_ascii=False),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for n in ("g05","f08","parent","c","g","out"):p.add_argument("--"+n,type=Path,required=True)
    a=p.parse_args();run(a.g05,a.f08,a.parent,a.c,a.g,a.out)
