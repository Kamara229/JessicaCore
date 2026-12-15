"""Long-context native Packed Batch 8 audit on the physical V009c parent.
Compare complete vocabulary vectors with the independently accepted packed
Torch reference from run 46256900565, using identical actual Russian prefixes.
No learning, no context-quality claim, no changed model fields."""
import argparse,hashlib,json,statistics
from pathlib import Path
import numpy as np
from transformers import AutoTokenizer
from safetensors.torch import load_file
from .baseline import C_SHA
from .native_core_test import BANK_SHA
from .memory_audit import prompt
from .native_text_bridge import TextRuntime,build

def run(f08,c,bank,prior,onpath,tokenizer,batch,reference,out,target):
    out.mkdir(parents=True,exist_ok=False)
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    assert sha(c/"v009_candidate.safetensors")==C_SHA
    matrix=bank/"V009C_MATRIX_BANK.c3pk";assert sha(matrix)==BANK_SHA
    plans=[matrix,*[prior/k for k in ("CORE_PLAN.bin","GT_PLAN.bin","ADAPTER_PLAN.bin","LEGACY_PLAN.bin")],
        *[onpath/k for k in ("NRA_GRAPH_PLAN.bin","NRA_JOINT_PLAN.bin","NRA_BALANCE.bin")]]
    previous=json.loads((onpath/"NATIVE_ONPATH_REPORT.json").read_text())
    assert previous["parent_sha"]==C_SHA and sum(p.stat().st_size for p in plans)==previous["native_model_data_bytes"]
    accepted=json.loads((batch/"BATCH_REPORT.json").read_text())
    assert accepted["parent_sha"]==C_SHA and accepted["bank_sha"]==BANK_SHA and accepted["research_gate_pass"]
    old=json.loads((reference/"PACKED_RUNTIME_REPORT.json").read_text())
    assert old["target"]==target and old["parent_sha"]==C_SHA and old["weights_unchanged"] and old["replay32_exact_both_modes"]
    ref=load_file(str(reference/"LOGITS.safetensors"))
    tk=tokenizer/"TOKENIZER_old.c3tk"
    tr=json.loads((tokenizer/"TOKENIZER_NATIVE_REPORT.json").read_text())
    assert tr["parent_sha"]==C_SHA and tr["rows"][0]["arm"]=="old"
    assert tr["rows"][0]["id_parity"]==tr["rows"][0]["requests"]
    hashes={str(p):sha(p) for p in [*plans,tk]}
    hf=AutoTokenizer.from_pretrained(f08/"tokenizer",local_files_only=True)
    q,p=prompt(hf,target);assert len(p)==target
    runtime=TextRuntime(build(out,batch=True,context=target),plans,out)
    trials=[];first=None
    for rep in range(3):
        data,path,stats=runtime.features([p],tk,"-",49152)
        assert stats["core_forwards"]==1
        a=np.array(data[0]);del data;path.unlink()
        assert np.isfinite(a).all()
        if first is None:first=a.copy()
        assert np.array_equal(first,a)
        logits=[a[640+i*49152:640+(i+1)*49152] for i in range(2)]
        errors=[float(np.max(np.abs(z-ref[str(i)].numpy().reshape(-1)))) for i,z in enumerate(logits)]
        ids=[int(z.argmax()) for z in logits];ref_ids=[int(ref[str(i)].argmax()) for i in range(2)]
        trial={**stats,"max_abs":max(errors),"slot_top_ids":ids,"reference_top_ids":ref_ids}
        trials.append(trial)
        print("LONG_NATIVE_TRIAL",json.dumps(trial),flush=True)
        assert max(errors)<.002 and ids==ref_ids
    seconds=statistics.median(r["seconds"] for r in trials)
    peak=max(r["peak_rss_kib"] for r in trials)*1024
    package=sum(p.stat().st_size for p in plans)+tk.stat().st_size+runtime.exe.stat().st_size
    # Historical comparisons are indicative only: different runner instances,
    # packed Torch timing excludes loader; native includes process startup.
    budget={1024:80,2048:128,4096:192}[target]*1024*1024
    report={"parent_sha":C_SHA,"target":target,"trials":trials,"native_peak_bytes":peak,
        "native_median_seconds":seconds,"historical_torch_peak_bytes":old["peak_bytes"],
        "historical_torch_seconds":old["seconds"],"ram_ratio":old["peak_bytes"]/peak,
        "native_package_bytes":package,"native_package_bpp":8*package/133701440,
        "within_ram_target":peak<=budget,"all_logits_parity":True,"deterministic":True,
        "weights_unchanged":all(sha(Path(p))==h for p,h in hashes.items()),
        "training_steps":0,"candidate_accepted":False,
        "limitations":"Actual full-prefix native Packed Batch 8, original vocabulary, external prefix IDs from identical historical prompt. Tokenizer resident in same process but encoding not timed; native includes startup and feature output. Three runs, historical Torch comparison not same-run speed benchmark. Repeated-text probes measure compute capacity, not retrieval or long-context language skill. No KV cache, no J7 certification, no learned T4096 candidate; OS shared libs excluded from package. Default context256 unchanged."}
    (out/"NATIVE_LONG_CONTEXT_REPORT.json").write_text(json.dumps(report,indent=2))
    print("NATIVE_LONG_CONTEXT_REPORT",json.dumps(report),flush=True)
    assert report["weights_unchanged"] and report["native_package_bpp"]<=.7

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("f08","c","bank","prior","onpath","tokenizer","batch","reference","out"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--target",type=int,choices=(1024,2048,4096),required=True)
    a=p.parse_args();run(a.f08,a.c,a.bank,a.prior,a.onpath,a.tokenizer,a.batch,a.reference,a.out,a.target)
