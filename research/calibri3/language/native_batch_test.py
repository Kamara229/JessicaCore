"""Matched native packed eight-position CPU prefill gate, immutable V009c.
Separate from running language pilot: no training, no candidate weights consumed.
Compare scalar and batch full-vocabulary logits, hidden states and generated text."""
import argparse,hashlib,json,statistics
from pathlib import Path
import numpy as np
from transformers import AutoTokenizer
from tokenizers import Tokenizer
from .baseline import C_SHA
from .native_core_test import BANK_SHA
from .memory_audit import prompt
from .native_text_bridge import TextRuntime,build
from .corpus import corpus
from research.calibri2.fusion_growth.g44_512_joint import suite

def run(f08,c,bank,prior,onpath,sweep,vocab,tokenizer,oldseq,oldpar,out):
    out.mkdir(parents=True,exist_ok=False)
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    assert sha(c/"v009_candidate.safetensors")==C_SHA
    matrix=bank/"V009C_MATRIX_BANK.c3pk";assert sha(matrix)==BANK_SHA
    plans=[matrix,*[prior/k for k in ("CORE_PLAN.bin","GT_PLAN.bin","ADAPTER_PLAN.bin","LEGACY_PLAN.bin")],
        *[onpath/k for k in ("NRA_GRAPH_PLAN.bin","NRA_JOINT_PLAN.bin","NRA_BALANCE.bin")]]
    previous=json.loads((onpath/"NATIVE_ONPATH_REPORT.json").read_text())
    assert previous["parent_sha"]==C_SHA and sum(p.stat().st_size for p in plans)==previous["native_model_data_bytes"]
    oldtok=tokenizer/"TOKENIZER_old.c3tk";newtok=tokenizer/"TOKENIZER_expanded.c3tk";recipe=vocab/"VOCAB_RECIPE.bin"
    hashes={str(p):sha(p) for p in [*plans,oldtok,newtok,recipe]}
    hf=AutoTokenizer.from_pretrained(f08/"tokenizer",local_files_only=True)
    backend=Tokenizer.from_file(str(sweep/"4096"/"candidate_tokenizer.json"))
    scalar=TextRuntime(build(out),plans,out)
    batch=TextRuntime(build(out,batch=True),plans,out)
    runtimes={"scalar":scalar,"batch":batch}
    old_prefixes=[]
    for target in (64,128,256):
        _,p=prompt(hf,target);assert len(p)==target
        old_prefixes.extend([p[:-1],p])
    expanded=[]
    for r in corpus()["TRAIN"][:8]:
        chat=hf.apply_chat_template([{"role":"user","content":r["q"]}],tokenize=False,add_generation_prompt=True)
        expanded.append(backend.encode(chat,add_special_tokens=False).ids)
    assert all(2<=len(p)<=256 for p in expanded) and any(max(p)>=49152 for p in expanded)
    benchmarks={}
    for name,prefixes,tk,rec,width in (("old",old_prefixes,oldtok,"-",49152),("expanded",expanded,newtok,recipe,53248)):
        times={"scalar":[],"batch":[]};peaks={"scalar":[],"batch":[]};error=0.;equal=True;reference=None
        for rep in range(3):
            for arm in (("scalar","batch") if rep%2==0 else ("batch","scalar")):
                data,path,stats=runtimes[arm].features(prefixes,tk,rec,width)
                values=np.array(data);del data;path.unlink()
                assert np.isfinite(values).all()
                if reference is None:reference=values.copy()
                error=max(error,float(np.max(np.abs(reference-values))))
                equal=equal and np.array_equal(reference,values)
                times[arm].append(stats["seconds"]);peaks[arm].append(stats["peak_rss_kib"])
        speed=statistics.median(times["scalar"])/statistics.median(times["batch"])
        benchmarks[name]={"lengths":[len(p) for p in prefixes],"times":times,"peaks_kib":peaks,
            "speedup":speed,"max_abs":error,"all_features_and_logits_exact":equal}
        print("BATCH_BENCHMARK",name,json.dumps(benchmarks[name]),flush=True)
        assert equal,(name,error)
    train,_,_=suite(hf)
    rows=[{"id":f"replay-{i}","q":r["q"],"answer":r["answer"],"cap":8,"split":"REPLAY","task":"protected"} for i,r in enumerate(train[:32])]
    splits=corpus()
    rows+= [{**r,"cap":24} for r in splits["TRAIN"][:16]+splits["DEV"][:16]]
    generation={}
    for mode,history in (("sequential",oldseq),("parallel",oldpar)):
        ref=json.loads((history/"GENERATIONS.json").read_text())
        results={}
        for arm,rt in runtimes.items():
            res,stats=rt.generate(arm+"_"+mode,rows,oldtok,"-","-",hf,hf.backend_tokenizer,mode)
            assert len(res)==len(ref)==64
            assert all((a["id"],a["q"],a["ids"],a["answer"],a["calls"])==(b["id"],b["q"],b["ids"],b["answer"],b["calls"]) for a,b in zip(res,ref))
            assert sum(r["exact_EOS"] for r in res if r["split"]=="REPLAY")==32
            results[arm]=stats
        generation[mode]={"arms":results,"speedup":results["scalar"]["seconds"]/results["batch"]["seconds"],"exact_64":True,"replay32":True}
        print("BATCH_GENERATION",mode,json.dumps(generation[mode]),flush=True)
    unchanged=all(sha(Path(p))==h for p,h in hashes.items())
    gates={"exact":all(r["all_features_and_logits_exact"] for r in benchmarks.values()),
           "speedup":all(r["speedup"]>=1.2 for r in benchmarks.values()),
           "ram":all(max(r["peaks_kib"]["batch"])<=max(r["peaks_kib"]["scalar"])+1024 for r in benchmarks.values()),
           "immutable_inputs":unchanged}
    report={"parent_sha":C_SHA,"bank_sha":BANK_SHA,"benchmarks":benchmarks,"generation":generation,"gates":gates,
        "research_gate_pass":all(gates.values()),"training_steps":0,"candidate_accepted":False,
        "max_tile_lut_bytes":192*32*8*4,"ffn_tile_bytes":2*8*1536*4,
        "limitations":"Matched scalar vs optional C3_BATCH compile path, physical V009c only; no language pilot result consumed, no new weights, no KV cache. HWM includes native tokenizer and offline feature output buffers for feature probes. Speed gate based on medians of three matched batch runs, 64 old-tokenizer generations per mode once per arm. Expanded prompts feature parity only. No full J7 or universal device speed certification."}
    (out/"BATCH_REPORT.json").write_text(json.dumps(report,indent=2))
    print("NATIVE_BATCH_REPORT",json.dumps(report),flush=True)
    assert unchanged

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("f08","c","bank","prior","onpath","sweep","vocab","tokenizer","oldseq","oldpar","out"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();run(a.f08,a.c,a.bank,a.prior,a.onpath,a.sweep,a.vocab,a.tokenizer,a.oldseq,a.oldpar,a.out)
