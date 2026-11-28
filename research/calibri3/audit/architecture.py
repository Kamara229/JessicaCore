"""Read-only V009 diagnosis; never selects a checkpoint or updates weights."""
import argparse
import json
from pathlib import Path
import torch
from safetensors.torch import load
from .metrics import summarize
from ..lineage import load_parent, PARENT
from ..training.curriculum import suite
from ..training.evaluate_checkpoint import load_packet, score
from research.calibri2.fusion_growth.g30_l6_parallel_preflight import digest

CANDIDATE = "821bf26066eefd92b12cfa990c9b6e91f1b5f8890a9375c7c3017f626b874e83"

def run(g05, f08, parent, rejected, out):
    torch.set_num_threads(2)
    out.mkdir(parents=True, exist_ok=False)
    meta = json.loads((rejected / "V009_REPORT.json").read_text())
    assert meta["parent_sha"] == PARENT and meta["candidate_sha"] == CANDIDATE
    assert meta["local_learning_gate"] is False and meta["candidate_accepted"] is False
    final = (rejected / "v009_candidate.safetensors").read_bytes()
    assert digest(final) == CANDIDATE
    restored,l6,slot,balance,tok,raw,bpp = load_parent(g05,f08,parent)
    assert digest(raw) == PARENT and bpp <= .7
    st = restored[0]
    assert len(st[0].model.layers) == 12
    train,_,_ = suite(tok)
    rows = train[:32]
    old_fields = load(raw)
    timeline = []
    for step in (0,4,8,12,16,20,24,28,32,0):
        packet = raw if step == 0 else (rejected / f"step_{step}.safetensors").read_bytes()
        if step == 32:
            assert digest(packet) == CANDIDATE
        fields = load(packet)
        assert fields.keys() == old_fields.keys()
        assert all(fields[k].shape == v.shape and fields[k].dtype == v.dtype for k,v in old_fields.items())
        assert all(torch.equal(fields[k],v) for k,v in old_fields.items() if k.startswith(("slot.","balance.")))
        load_packet(st,l6,slot,balance,packet)
        totals,records = score(st,l6,slot,balance,tok,{"replay":rows})
        item = {"step":step,"packet_sha":digest(packet),"totals":totals["replay"],
                "classes":summarize(rows,records["replay"])}
        timeline.append(item)
        print("V009_AUDIT",json.dumps(item,ensure_ascii=False),flush=True)
        (out/"timeline.json").write_text(json.dumps(timeline,ensure_ascii=False,indent=2))
    assert timeline[0] == timeline[-1], "parent replay not restored exactly"
    assert all(v["exact_EOS"] == 32 for v in timeline[0]["totals"].values())
    assert all(v["exact_EOS"] == 23 for v in timeline[-2]["totals"].values())
    report = {"parent_sha":PARENT,"rejected_sha":CANDIDATE,"timeline":timeline,
              "parent_restored":True,"candidate_accepted":False,"selected_checkpoint":None,
              "training_steps":0,"output_gate":0,
              "scope":"32 inherited TRAIN replay prompts only; no DEV/FRESH scoring or selection"}
    (out/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print("V009_AUDIT_COMPLETE",flush=True)

if __name__ == "__main__":
    p=argparse.ArgumentParser()
    for n in ("g05","f08","parent","rejected","out"):
        p.add_argument("--"+n,type=Path,required=True)
    a=p.parse_args()
    run(a.g05,a.f08,a.parent,a.rejected,a.out)
