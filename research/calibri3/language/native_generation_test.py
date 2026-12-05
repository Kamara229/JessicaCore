"""Native resident V009c generation: inherited 32 replay + fixed Russian pilot.
Gold and prior answers never enter the C process; compare real generated IDs.
Original external tokenizer only; no model training or historical616 certification."""
import argparse,hashlib,json,struct,subprocess,time
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
from ..lineage import load_parent
from .baseline import apply_packet,C_SHA
from .memory_audit import inventory
from .native_core_test import BANK_SHA
from .context_preflight import source
from .corpus import corpus
from .native_inference import native_no_grad
from .runtime_architecture import runtime_scope
from research.calibri2.fusion_growth.g30_l6_parallel_preflight import digest
from research.calibri2.fusion_growth.f21_native_cpu_integration import prompt_features
from research.calibri2.fusion_growth.g44_512_joint import suite

@torch.no_grad()
def run(g05,f08,parent,c,bank,prior,onpath,replay,out,mode):
    torch.set_num_threads(2);torch.manual_seed(20270208)
    out.mkdir(parents=True,exist_ok=False)
    restored,l6,slot,balance,tok,raw,bpp=load_parent(g05,f08,parent)
    st=restored[0]
    packet=(c/"v009_candidate.safetensors").read_bytes()
    assert digest(packet)==C_SHA;apply_packet(st,l6,slot,balance,packet)
    inv,params,sources=inventory(restored,(l6,slot,balance));versions={i:p._version for i,p in params.items()}
    assert len(sources)==409 and tok.eos_token_id==2
    previous=json.loads((onpath/"NATIVE_ONPATH_REPORT.json").read_text())
    assert previous["parent_sha"]==C_SHA and previous["bank_sha"]==BANK_SHA and previous["slot_top_ids"]==previous["reference_top_ids"]
    matrix=bank/"V009C_MATRIX_BANK.c3pk"
    assert hashlib.sha256(matrix.read_bytes()).hexdigest()==BANK_SHA
    plans=[matrix,*[prior/n for n in ("CORE_PLAN.bin","GT_PLAN.bin","ADAPTER_PLAN.bin","LEGACY_PLAN.bin")],
            *[onpath/n for n in ("NRA_GRAPH_PLAN.bin","NRA_JOINT_PLAN.bin","NRA_BALANCE.bin")]]
    assert sum(p.stat().st_size for p in plans)==previous["native_model_data_bytes"]
    assert (onpath/"NRA_BALANCE.bin").read_bytes()==struct.pack("<f",float(balance.logits[1]))
    train,_,_=suite(tok);old=json.loads((replay/"REPLAY.json").read_text())
    assert len(old)==32
    rows=[]
    for i,(r,v) in enumerate(zip(train[:32],old)):
        assert r["q"]==v["q"]
        rows.append({"id":f"replay-{i}","split":"REPLAY","task":"protected","q":r["q"],"answer":r["answer"],
                     "p":list(r["p"]),"cap":8,"features":r["features"],"prior":v["ids"][mode]})
    # Four fixed facts per split, all four tasks. No target-length-dependent generation limits.
    for split,subset in corpus().items():
        for r in subset[:16]:
            p=source(tok,r["q"])
            rows.append({**r,"p":p,"cap":24,"features":prompt_features(tok,r["q"])})
    assert len(rows)==64
    assert all(2<=len(r["p"])<=256-r["cap"] for r in rows)
    req=out/"REQUESTS.bin"
    with req.open("wb") as f:
        f.write(struct.pack("<4sI",b"C3RQ",len(rows)))
        for r in rows:
            p=r["p"];f.write(struct.pack("<"+"I"*(3+len(p)),len(p),r["cap"],int(mode=="parallel"),*p))
    root=Path(__file__).parent;exe=out/"native_generation"
    subprocess.run(["cc","-O3","-march=native","-ffp-contract=off","-fopenmp",
        *[str(root/n) for n in ("native_generation_main.c","native_architecture.c","native_core.c","native_bank.c","packed_kernel.c",
         "native_tunnel.c","native_adapters.c","native_legacy.c","native_nra_project.c","native_nra_graph.c",
         "native_nra_structured.c","native_npa.c","native_nra_joint.c","native_nra_onpath.c","native_vocab.c","native_language_head.c","native_copy_head.c")],"-lm","-o",str(exe)],check=True)
    dest=out/"RESPONSES.bin";start=time.perf_counter()
    proc=subprocess.run([str(x.resolve()) for x in (exe,*plans,req,dest)],check=True,capture_output=True,text=True)
    native_seconds=time.perf_counter()-start
    print(proc.stdout,flush=True)
    stats=json.loads(proc.stdout.split("NATIVE_GENERATION ",1)[1].splitlines()[0])
    b=dest.read_bytes();assert b[:4]==b"C3RS"
    data=np.frombuffer(b[4:],dtype="<u4");assert int(data[0])==len(rows)
    off=1;actual=[]
    for r in rows:
        n,calls=map(int,data[off:off+2]);off+=2
        assert 1<=n<=r["cap"]
        ids=data[off:off+n].tolist();off+=n
        assert 2 not in ids[:-1] and all(0<=i<49152 for i in ids)
        assert n==r["cap"] or ids[-1]==2
        actual.append((ids,calls))
    assert off==len(data) and sum(c for _,c in actual)==stats["core_forwards"] and stats["model_loads"]==1
    records=[];totals=defaultdict(lambda:{"n":0,"exact_EOS":0,"EOS":0,"id_parity":0,"calls":0,"invalid_utf8":0,"empty":0})
    start=time.perf_counter()
    for r,(ids,calls) in zip(rows,actual):
        expected=[];ref_calls=0
        while len(expected)<r["cap"]:
            with runtime_scope(st,l6,balance):
                a,b=native_no_grad(st,r["p"]+expected,r["features"],slot)
            ref_calls+=1
            for k in ([int(a.argmax()),int(b.argmax())] if mode=="parallel" else [int(a.argmax())]):
                if len(expected)==r["cap"]:break
                expected.append(k)
                if k==2:break
            if expected[-1]==2:break
        answer=tok.decode(ids,skip_special_tokens=True).strip()
        rec={k:r[k] for k in ("id","split","task","q","answer")}
        rec["expected"]=rec.pop("answer")
        rec.update({"answer":answer,"ids":ids,"reference_ids":expected,"calls":calls,"reference_calls":ref_calls,
            "id_parity":ids==expected and calls==ref_calls,"EOS":ids[-1]==2,
            "exact_EOS":ids[-1]==2 and answer==r["answer"],"invalid_utf8":"\ufffd" in answer,"empty":not answer})
        if r["split"]=="REPLAY":rec["prior_parity"]=ids==r["prior"]
        records.append(rec)
        for key in (r["split"],r["split"]+"/"+r["task"]):
            t=totals[key];t["n"]+=1
            for k in ("exact_EOS","EOS","id_parity","calls","invalid_utf8","empty"):t[k]+=int(rec[k])
    reference_seconds=time.perf_counter()-start
    protected=all(r["exact_EOS"] and r["prior_parity"] for r in records if r["split"]=="REPLAY")
    report={**stats,"mode":mode,"parent_sha":C_SHA,"bank_sha":BANK_SHA,
        "native_seconds":native_seconds,"reference_seconds":reference_seconds,"totals":dict(totals),
        "native_model_data_bytes":previous["native_model_data_bytes"],"native_executable_bytes":exe.stat().st_size,
        "replay32_protected":protected,"all_generated_ids_match_reference":all(r["id_parity"] for r in records),
        "weights_unchanged":all(p._version==versions[i] for i,p in params.items()),
        "training_steps":0,"candidate_accepted":False,
        "limitations":"Standalone C token-ID generation, resident model loaded once, no trace I/O during inference. External original tokenizer, context cap256, full-prefix recomputation, no KV cache. 32 inherited TRAIN replay, fixed 16 authored TRAIN and 16 DEV language baseline, not full J7 616 or open-ended language ability. No training; exact FP32 auxiliary export. Whole native package bpp including tokenizer/runtime not certified. Times single runs, reference computes both slots even in sequential mode."}
    (out/"GENERATIONS.json").write_text(json.dumps(records,ensure_ascii=False,indent=2))
    (out/"NATIVE_GENERATION_REPORT.json").write_text(json.dumps(report,indent=2))
    print("NATIVE_GENERATION_REPORT",json.dumps(report,ensure_ascii=False),flush=True)
    print("LANGUAGE_EXAMPLES",json.dumps([r for r in records if r["split"]!="REPLAY"][:8],ensure_ascii=False),flush=True)
    assert report["weights_unchanged"] and protected and report["all_generated_ids_match_reference"]

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for n in ("g05","f08","parent","c","bank","prior","onpath","replay","out"):p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--mode",choices=("sequential","parallel"),required=True)
    a=p.parse_args();run(a.g05,a.f08,a.parent,a.c,a.bank,a.prior,a.onpath,a.replay,a.out,a.mode)
