"""Read-only language baseline: physical tokenizer and V008/V009c comparison."""
import argparse,json
from pathlib import Path
from collections import Counter
import torch
from safetensors.torch import load
from .corpus import corpus
from .token_plan import encode,schedule
from .native_eval import evaluate
from ..lineage import load_parent,PARENT
from research.calibri2.fusion_growth.g30_l6_parallel_preflight import digest
from research.calibri2.fusion_growth.f21_native_cpu_integration import prompt_features,strict_chat_source_ids
from v176.operators import clear

C_SHA="619380b287306e88d81136eb674543333a12232513f6cdba188cd478bf04c236"

def apply_packet(st,l6,slot,balance,raw):
    _,sources,_,full,_,child,_=st;fields=load(raw)
    for prefix,mod in (("l6.",l6),("slot.",slot),("head.",child.language_head)):
        mod.load_state_dict({k[len(prefix):]:v for k,v in fields.items() if k.startswith(prefix)},strict=True)
    with torch.no_grad():
        for k,v in fields.items():
            if k.startswith("core."):sources[k[5:]].centroids.copy_(v.float())
        full.gates.copy_(fields["GT.gates"].float())
        balance.logits.copy_(fields["balance.logits"].float())
    clear(sources)

def run(g05,f08,parent,c,out):
    torch.set_num_threads(2);torch.manual_seed(20270208)
    out.mkdir(parents=True,exist_ok=False)
    restored,l6,slot,balance,tok,raw,bpp=load_parent(g05,f08,parent)
    st=restored[0];assert len(st[0].model.layers)==12 and digest(raw)==PARENT
    cr=json.loads((c/"V009C_REPORT.json").read_text())
    packet=(c/"v009_candidate.safetensors").read_bytes()
    assert digest(packet)==cr["candidate_sha"]==C_SHA and cr["parent_sha"]==PARENT
    assert cr["gates"]["replay"] and cr["training"]["l6_frozen"]
    a,b=load(raw),load(packet)
    assert set(a)==set(b)
    assert all(a[k].shape==b[k].shape and a[k].dtype==b[k].dtype for k in a)
    assert all(torch.equal(a[k],b[k]) for k in a if k.startswith(("l6.","slot.","balance.")))
    splits={k:encode(tok,v,strict_chat_source_ids,prompt_features) for k,v in corpus().items()}
    token_stats={}
    for k,rows in splits.items():
        batches,denom=schedule(rows)
        token_stats[k]={"n":len(rows),"prefix_lengths":dict(Counter(len(r["p"]) for r in rows)),
            "target_lengths":dict(Counter(len(r["g"]) for r in rows)),
            "primary_positions":sum(len(r["g"]) for r in rows),"batches":len(batches),
            "weighted_denominator":denom}
    (out/"TOKEN_STATS.json").write_text(json.dumps(token_stats,indent=2))
    print("LANGUAGE_TOKEN_STATS",json.dumps(token_stats),flush=True)
    # Fixed before generation; first four facts per split, four task types each.
    rows=splits["TRAIN"][:16]+splits["DEV"][:16]
    assert all(len(r["g"])<=24 for r in rows)
    results={}
    for name,blob in (("V008",raw),("V009c",packet)):
        apply_packet(st,l6,slot,balance,blob)
        totals,records=evaluate(st,l6,slot,balance,tok,rows)
        (out/(name+"_GENERATIONS.json")).write_text(json.dumps(records,ensure_ascii=False,indent=2))
        results[name]=totals
        print("LANGUAGE_BASELINE",name,json.dumps(totals),flush=True)
        print("LANGUAGE_EXAMPLES",name,json.dumps(records[:8],ensure_ascii=False),flush=True)
    apply_packet(st,l6,slot,balance,raw)
    report={"parent_sha":PARENT,"experimental_sha":C_SHA,"tokenizer_verified":True,
            "token_stats":token_stats,"results":results,"generation_rows_per_model":32,
            "modes":2,"training_steps":0,"candidate_accepted":False,"output_gate":0,
            "limitations":"Read-only fixed baseline subset: 16 TRAIN and 16 DEV prompts (four facts each), gold only for scoring, 24-token cap. No optimization, no inference masks or candidate selection. Exact-match tasks do not demonstrate open-ended conversation."}
    (out/"LANGUAGE_BASELINE_REPORT.json").write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print("LANGUAGE_BASELINE_REPORT",json.dumps(report,ensure_ascii=False),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for n in ("g05","f08","parent","c","out"):p.add_argument("--"+n,type=Path,required=True)
    a=p.parse_args();run(a.g05,a.f08,a.parent,a.c,a.out)
