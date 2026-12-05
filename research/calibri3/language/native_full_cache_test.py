"""Full twelve-layer KV reuse compared with verified early-six cache.
Always invalidate former and current final positions above NRA.
Verify all context vectors as well as both full readouts."""
import argparse,hashlib,json,statistics
from pathlib import Path
import numpy as np
from transformers import AutoTokenizer
from tokenizers import Tokenizer
from .baseline import C_SHA
from .native_core_test import BANK_SHA
from .native_text_bridge import TextRuntime,build
from .memory_audit import prompt
from .corpus import corpus
from research.calibri2.fusion_growth.g44_512_joint import suite

def expected_counts(prefixes):
    prev=[];reused=computed=resets=0
    for p in prefixes:
        n=0
        while n<min(len(prev),len(p)) and prev[n]==p[n]:n+=1
        reused+=n;computed+=len(p)-n;resets+=n<len(prev);prev=p
    return {"reused":reused,"computed":computed,"resets":resets}

def upper_counts(prefixes):
    prev=[];reused=computed=0
    for p in prefixes:
        n=0
        while n+1<min(len(prev),len(p)) and prev[n]==p[n]:n+=1
        reused+=n;computed+=len(p)-n;prev=p
    return {"reused":reused,"computed":computed}

def run(f08,c,bank,prior,onpath,sweep,vocab,tokenizer,batch,prefix,out):
    out.mkdir(parents=True,exist_ok=False)
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    assert sha(c/"v009_candidate.safetensors")==C_SHA
    matrix=bank/"V009C_MATRIX_BANK.c3pk";assert sha(matrix)==BANK_SHA
    plans=[matrix,*[prior/k for k in ("CORE_PLAN.bin","GT_PLAN.bin","ADAPTER_PLAN.bin","LEGACY_PLAN.bin")],
        *[onpath/k for k in ("NRA_GRAPH_PLAN.bin","NRA_JOINT_PLAN.bin","NRA_BALANCE.bin")]]
    br=json.loads((batch/"BATCH_REPORT.json").read_text())
    assert br["parent_sha"]==C_SHA and br["research_gate_pass"]
    pr=json.loads((prefix/"PREFIX_CACHE_REPORT.json").read_text())
    assert pr["parent_sha"]==C_SHA and pr["bank_sha"]==BANK_SHA and pr["research_gate_pass"]
    hf=AutoTokenizer.from_pretrained(f08/"tokenizer",local_files_only=True)
    backend=Tokenizer.from_file(str(sweep/"4096"/"candidate_tokenizer.json"))
    oldtok=tokenizer/"TOKENIZER_old.c3tk";newtok=tokenizer/"TOKENIZER_expanded.c3tk";recipe=vocab/"VOCAB_RECIPE.bin"
    hashes={str(p):sha(p) for p in [*plans,oldtok,newtok,recipe]}
    base=TextRuntime(build(out,batch=True,prefix_cache=True),plans,out)
    cached=TextRuntime(build(out,batch=True,prefix_cache=True,full_cache=True),plans,out)
    _,p=prompt(hf,128);_,q=prompt(hf,256)
    p=list(p);q=list(q)
    # Arbitrary causal extensions (not gold or generated answers). Include
    # growth, unchanged prefix, truncation and a changed interior token.
    def sequence(p,q):
        alt=p.copy();alt[len(p)//2]=(alt[len(p)//2]+1)%49152
        return [p[:32],p[:63],p[:64],p[:65],p,p,p[:-1],alt,alt+[6511,2],q,q[:-2],q,p]
    old=sequence(p,q)
    def chat(q):return backend.encode(hf.apply_chat_template([{"role":"user","content":q}],tokenize=False,add_generation_prompt=True),add_special_tokens=False).ids
    rr=corpus()["TRAIN"][:8];pp=chat(rr[0]["q"]);qq=chat(rr[7]["q"])
    expanded=[pp,pp+[6511],pp+[6511,2],pp,qq,qq+[6511],qq+[6511,2],qq,pp]
    assert any(max(p)>=49152 for p in expanded)
    report={}
    for label,prefixes,tk,rec,width in (("old",old,oldtok,"-",49152),("expanded",expanded,newtok,recipe,53248)):
        expected=expected_counts(prefixes);expected_upper=upper_counts(prefixes);assert expected["reused"]>0 and expected["resets"]>0
        seconds={"base":[],"cache":[]};ram={"base":[],"cache":[]};reference=None;err=0.
        for rep in range(3):
            for name,rt in ([("base",base),("cache",cached)] if rep%2==0 else [("cache",cached),("base",base)]):
                data,ctx,path,stats=rt.context_features(prefixes,tk,rec,width)
                values=np.concatenate([np.concatenate((a,b.reshape(-1))) for a,b in zip(data,ctx)])
                del data,ctx;path.unlink()
                if reference is None:reference=values
                assert np.isfinite(values).all()
                err=max(err,float(np.max(np.abs(reference-values))))
                assert np.array_equal(reference,values),(label,rep,name,err)
                seconds[name].append(stats["seconds"]);ram[name].append(stats["peak_rss_kib"])
                if name=="cache":
                    upper=stats["upper_cache"]
                    assert all(upper[k]==v for k,v in expected_upper.items())
                    assert upper["resident_bytes"]==upper["capacity"]*13568
                    assert upper["capacity"]<=256
                    counts=stats["prefix_cache"]
                    assert all(counts[k]==v for k,v in expected.items())
                    assert counts["resident_bytes"]==counts["capacity"]*20100
                    assert counts["capacity"]<=256
        report[label]={"lengths":[len(p) for p in prefixes],"exact_hidden_and_logits":True,"max_abs":err,
            "seconds":seconds,"peak_kib":ram,"counts":expected,"upper_counts":expected_upper,"speedup":statistics.median(seconds["base"])/statistics.median(seconds["cache"])}
        print("FULL_CACHE_BENCHMARK",label,json.dumps(report[label]),flush=True)
    train,_,_=suite(hf)
    rows=[{"id":f"replay-{i}","q":r["q"],"answer":r["answer"],"cap":8,"split":"REPLAY","task":"protected"} for i,r in enumerate(train[:32])]
    rows += [{**r,"cap":24} for r in corpus()["TRAIN"][:16]+corpus()["DEV"][:16]]
    generation={}
    for mode in ("sequential","parallel"):
        a,sa=base.generate("base_"+mode,rows,oldtok,"-","-",hf,hf.backend_tokenizer,mode)
        b,sb=cached.generate("cache_"+mode,rows,oldtok,"-","-",hf,hf.backend_tokenizer,mode)
        assert a==b and sum(r["exact_EOS"] for r in b if r["split"]=="REPLAY")==32
        assert sb["prefix_cache"]["reused"]>0 and sb["upper_cache"]["reused"]>0
        generation[mode]={"base":sa,"cache":sb,"exact64":True,"replay32":True,"speedup":sa["seconds"]/sb["seconds"]}
        print("FULL_CACHE_GENERATION",mode,json.dumps(generation[mode]),flush=True)
    unchanged=all(sha(Path(p))==h for p,h in hashes.items())
    gates={"bit_exact":True,"immutable_inputs":unchanged,
        "median_speedup_old":report["old"]["speedup"]>=1.1,
        "short_context_cache_RAM":all(max(v["peak_kib"]["cache"])<=max(v["peak_kib"]["base"])+5*1024 for v in report.values())}
    final={"parent_sha":C_SHA,"bank_sha":BANK_SHA,"benchmarks":report,"generation":generation,"gates":gates,
        "research_gate_pass":all(gates.values()),"cache_bytes_per_capacity_token":33668,"cached_layers":12,
        "candidate_accepted":False,"training_steps":0,
        "limitations":"Optional exact FP32 KV reuse all12 layers, full NRA graph always refreshed, former/current last positions above L6 always recomputed. Cached final context rows before RMSNorm checked in both vocabularies including full normalized context parity. Late training trace request falls back to uncached upper layers. Extra 13568 bytes per capacity token over early cache, cap256 in this experiment. No quantized KV or long-context cache certification. 64 old generations per mode, not J7. No learned weights changed."}
    (out/"FULL_CACHE_REPORT.json").write_text(json.dumps(final,indent=2))
    print("FULL_CACHE_REPORT",json.dumps(final),flush=True)
    assert unchanged

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("f08","c","bank","prior","onpath","sweep","vocab","tokenizer","batch","prefix","out"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();run(a.f08,a.c,a.bank,a.prior,a.onpath,a.sweep,a.vocab,a.tokenizer,a.batch,a.prefix,a.out)
