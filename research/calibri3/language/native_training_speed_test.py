"""TRAIN-only acceleration gate. Compare identical L12 objectives and gradients,
then separately measure larger batches. Full accepted inference path untouched."""
import argparse,hashlib,json,os,subprocess,sys
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
from transformers import AutoTokenizer
from .baseline import C_SHA
from .native_core_test import BANK_SHA
from .corpus import corpus
from .native_text_bridge import TextRuntime,build
from .native_language_train import curriculum
from .native_late_train import extract
from research.calibri2.fusion_growth.g44_512_joint import suite

def run(f08,c,bank,prior,onpath,sweep,vocab,tokenizer,batch,out):
    out.mkdir(parents=True,exist_ok=False)
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    assert sha(c/"v009_candidate.safetensors")==C_SHA
    matrix=bank/"V009C_MATRIX_BANK.c3pk";assert sha(matrix)==BANK_SHA
    plans=[matrix,*[prior/k for k in ("CORE_PLAN.bin","GT_PLAN.bin","ADAPTER_PLAN.bin","LEGACY_PLAN.bin")],
        *[onpath/k for k in ("NRA_GRAPH_PLAN.bin","NRA_JOINT_PLAN.bin","NRA_BALANCE.bin")]]
    br=json.loads((batch/"BATCH_REPORT.json").read_text());assert br["research_gate_pass"] and br["parent_sha"]==C_SHA
    hf=AutoTokenizer.from_pretrained(f08/"tokenizer",local_files_only=True)
    backend=Tokenizer.from_file(str(sweep/"4096"/"candidate_tokenizer.json"))
    recipe=vocab/"VOCAB_RECIPE.bin";newtok=tokenizer/"TOKENIZER_expanded.c3tk"
    hashes={str(p):sha(p) for p in [*plans,recipe,newtok]}
    inherited,_,_=suite(hf)
    replay=[{"id":f"replay-{i}","q":r["q"],"answer":r["answer"],"cap":8,"split":"REPLAY","task":"protected"} for i,r in enumerate(inherited[:32])]
    rows=replay+corpus()["TRAIN"][:32]
    prefixes,samples=curriculum(hf,backend,rows)
    lookup={p:i for i,p in enumerate(prefixes)}
    second=set()
    for r in rows:
        chat=hf.apply_chat_template([{"role":"user","content":r["q"]}],tokenize=False,add_generation_prompt=True)
        p=backend.encode(chat,add_special_tokens=False).ids
        g=backend.encode(chat+r["answer"],add_special_tokens=False).ids[len(p):]+[2]
        for i in range(0,len(g)-1,2):second.add((lookup[tuple(p+g[:i])],g[i+1]))
    selected=[s for s in samples if s[1]==0 or (s[0],s[2]) in second]
    assert len(prefixes)>64 and len(selected)>=128
    rt=TextRuntime(build(out,batch=True,prefix_cache=True,full_cache=True),plans,out)
    data,path,feature_stats=extract(rt,prefixes,newtok,recipe,"TRAIN_SPEED")
    active={s[2] for s in selected}
    for i,s,k,w in selected:
        v=data[i,640+s*53248:640+(s+1)*53248]
        active.update(map(int,np.argpartition(v,-8)[-8:]))
    active=sorted(active);assert len(active)<=4096
    del data
    meta=out/"TRAIN_SPEED_META.json";meta.write_text(json.dumps({"prefixes":len(prefixes),"samples":selected,"active":active}))
    configs=[("reference",2,32),("readout_cache",2,32),("fast",2,32),
        ("head_reference",2,32),("head_cached",2,32),("fast",2,128)]
    cpu=len(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else os.cpu_count()
    mem=int(next(s.split()[1] for s in Path("/proc/meminfo").read_text().splitlines() if s.startswith("MemAvailable:")))
    if cpu>=4 and mem>=4*1024*1024:configs.append(("fast",4,128))
    reports={};grads={}
    for arm,threads,bsize in configs:
        label=f"{arm}_t{threads}_b{bsize}";dest=out/label
        subprocess.run([sys.executable,"-m","research.calibri3.language.native_training_speed_worker",
            "--plans",*map(str,plans),"--recipe",str(recipe),"--trace",str(path),"--meta",str(meta),
            "--out",str(dest),"--arm",arm,"--threads",str(threads),"--batch",str(bsize)],check=True)
        reports[label]=json.loads((dest/"REPORT.json").read_text())
        grads[label]=np.load(dest/"initial_grad.npy")
    comparisons={}
    for label,r in reports.items():
        ref="head_reference_t2_b32" if label.startswith("head_") else "reference_t2_b32"
        a,b=grads[ref],grads[label];assert a.shape==b.shape
        rel=float(np.linalg.norm(a-b)/max(np.linalg.norm(a),1e-12))
        loss=abs(r["initial_loss"]-reports[ref]["initial_loss"])
        comparisons[label]={"reference":ref,"initial_gradient_relative_l2":rel,"initial_loss_abs":loss,
            "throughput_ratio":r["samples_per_second"]/reports[ref]["samples_per_second"],
            "same_batch":r["batch"]==reports[ref]["batch"],"same_trainable_scalars":r["trainable_scalars"]==reports[ref]["trainable_scalars"]}
        assert rel<.002 and loss<.002 and comparisons[label]["same_trainable_scalars"],comparisons[label]
    path.unlink()
    unchanged=all(sha(Path(p))==h for p,h in hashes.items())
    gates={"parity":True,"immutable_inputs":unchanged,
        "same_batch_joint_speed":comparisons["fast_t2_b32"]["throughput_ratio"]>=1.2,
        "same_batch_head_speed":comparisons["head_cached_t2_b32"]["throughput_ratio"]>=1.2}
    result={"parent_sha":C_SHA,"bank_sha":BANK_SHA,"feature_stats":feature_stats,"samples":len(selected),
        "available_cpu":cpu,"available_ram_kib":mem,"workers":reports,"comparisons":comparisons,"gates":gates,
        "research_gate_pass":all(gates.values()),"candidate_accepted":False,"runtime_changed":False,
        "limitations":"32 measured optimizer steps per isolated worker on TRAIN-only 32 language and32 replay rows, not full L7 training or accuracy certification. Same initial gradient and loss within tolerance, not bit-exact trajectory; 128 batch throughput does not prove equal convergence. Derived read-only tied matrix cache and temporary differentiable BLAS matrices allowed in training RAM only, optimizer owns original compact fields. No dense trainable master, no new weights exported, no inference size changes. CPU only on this runner, GPU separate validation required. Setup cost and peak RSS reported independently."}
    (out/"TRAIN_SPEED_REPORT.json").write_text(json.dumps(result,indent=2))
    print("TRAIN_SPEED_REPORT",json.dumps(result),flush=True)
    assert unchanged

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("f08","c","bank","prior","onpath","sweep","vocab","tokenizer","batch","out"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();run(a.f08,a.c,a.bank,a.prior,a.onpath,a.sweep,a.vocab,a.tokenizer,a.batch,a.out)
