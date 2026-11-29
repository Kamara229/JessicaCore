"""Primary-slot continuation from the accepted full-batch secondary head."""
import argparse,hashlib,json,struct,time
import torch
from torch.nn import functional as F
from .native_extended_architecture import ExtendedArchitecture
from .native_arch_language_train import Heads
from .native_transaction_train import transaction_fit
from .native_composition_corpus import dataset,pair_metrics,coverage
from .native_training_evaluation import evaluate_modes
from .native_language_pilot import totals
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
from .native_late_model import WIDTH
from research.calibri2.fusion_growth.g44_512_joint import suite

def run(f08,c,bank,prior,onpath,sweep,vocab,tokenizer,batch,parent,secondary,out):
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
    train,held,para=dataset()
    audit=coverage(hf,backend,train,held+para)
    assert all(x["unseen_target_tokens"]==0 for x in audit.values()),audit
    assert len(train)==52
    rows=replay+train
    prefixes,samples=curriculum(hf,backend,rows)
    lookup={p:i for i,p in enumerate(prefixes)}
    second=set()
    for r in rows:
        chat=hf.apply_chat_template([{"role":"user","content":r["q"]}],tokenize=False,add_generation_prompt=True)
        p=backend.encode(chat,add_special_tokens=False).ids
        g=backend.encode(chat+r["answer"],add_special_tokens=False).ids[len(p):]+[2]
        for i in range(0,len(g)-1,2):second.add((lookup[tuple(p+g[:i])],g[i+1]))
    samples=[s for s in samples if s[1]==0 or (s[0],s[2]) in second]
    prior_report=json.loads((parent/"FULL_COVERAGE_REPORT.json").read_text())
    assert prior_report["research_gate_pass"] and prior_report["immutable_inputs"]
    assert prior_report["fit"]["committed_prefixes"]==378
    root=parent/"continued"/"proposal_19_0"
    plans=[root/"ARCHITECTURE_CANDIDATE.c3pk",plans[1],root/"GT_CANDIDATE.bin",
           root/"ADAPTER_CANDIDATE.bin",plans[4],*[root/k for k in
           ("NRA_GRAPH_CANDIDATE.bin","NRA_JOINT_CANDIDATE.bin","NRA_BALANCE_CANDIDATE.bin")]]
    hp=root/"HEAD.bin"
    assert [sha(p) for p in plans]==prior_report["plan_shas"]
    assert sha(hp)==prior_report["head_sha"]=="30d1aaa69ce3e47fde29bc597e1a5de6311ba53b27b5a20ed5c7ae6b37461387"
    secondary_report=json.loads((secondary/"SECONDARY_FULLBATCH_REPORT.json").read_text())
    assert secondary_report["research_gate_pass"] and secondary_report["immutable_inputs"]
    assert secondary_report["parent_run"]==46318540510 and secondary_report["parent_head_sha"]=="e8c3e1ed9c3d74df5a860e5c7e1baafe2d46c9aa8ffe45f53ce4f7e65dc0054d" and secondary_report["plan_shas"]==[sha(p) for p in plans]
    old_hp=hp;hp=secondary/"SECONDARY_HEAD.bin"
    assert sha(hp)==secondary_report["head_sha"]=="13c7b1196281af0f93c456bc848cb7a40121f23e551208ba3932cbcff495845e"
    hashes.update({str(p):sha(p) for p in [*plans,hp,old_hp]})
    raw=hp.read_bytes();magic,v,n=struct.unpack_from("<4sII",raw)
    assert magic==b"C3L2" and v==53248 and n==162 and len(raw)==12+4*(320*64+66*n)
    offset=12;arrays=[];active=None
    for slot in range(2):
        down=np.frombuffer(raw,dtype="<f2",count=320*64,offset=offset).astype(np.float32).reshape(64,320)
        offset+=320*64*2;ids=[];up=[];bias=[]
        for i in range(n):
            ids.append(struct.unpack_from("<H",raw,offset)[0]);offset+=2
            vals=np.frombuffer(raw,dtype="<f2",count=65,offset=offset).astype(np.float32);offset+=130
            up.append(vals[:64]);bias.append(vals[64])
        if active is None:active=ids
        else:assert active==ids
        arrays.append((down,np.asarray(up),np.asarray(bias)))
    assert offset==len(raw) and {s[2] for s in samples}<=set(active)
    warm=Heads(active)
    with torch.no_grad():
        for slot,(a,b,c) in zip(warm.heads,arrays):
            slot.down.weight.copy_(torch.from_numpy(a));slot.up.weight.copy_(torch.from_numpy(b));slot.up.bias.copy_(torch.from_numpy(c))
    test=out/"ROUNDTRIP_HEAD.bin";warm.save(test);assert test.read_bytes()==raw
    from .native_primary_fullbatch_train import fit_primary
    torch.set_num_threads(2)
    rt=TextRuntime(build(out,batch=True,prefix_cache=True,full_cache=True),plans,out)
    evaluation=rows+held+para
    actual,ev=evaluate_modes(rt,"parent",evaluation,newtok,recipe,hp,hf,backend)
    before={m:totals(x[0]) for m,x in actual.items()}
    assert before==secondary_report["after"]
    features,path,stats=rt.features(prefixes,newtok,recipe,53248)
    candidate=out/"PRIMARY_HEAD.bin"
    fit=fit_primary(warm,features,samples,rows,prefixes,hf,backend,candidate)
    del features
    path.unlink()
    blob=candidate.read_bytes()
    boundary=12+(len(raw)-12)//2
    assert len(blob)==len(raw) and blob[boundary:]==raw[boundary:]
    after,ev2=evaluate_modes(rt,"secondary",evaluation,newtok,recipe,candidate,hf,backend)
    scores={m:totals(x[0]) for m,x in after.items()}
    for label,results in (("before",actual),("after",after)):
        for mode,(gen,_) in results.items():
            (out/(label+"_"+mode+".json")).write_text(json.dumps(gen,ensure_ascii=False,indent=2))
    denom=json.loads((vocab/"VOCAB_REPORT.json").read_text())["fixed_denominator"]
    size=sum(p.stat().st_size for p in plans)+recipe.stat().st_size+newtok.stat().st_size+rt.exe.stat().st_size+candidate.stat().st_size
    bpp=8*size/denom
    gates={"primary_bytes_exact":blob[:boundary]==raw[:boundary],"secondary_changed":blob[boundary:]!=raw[boundary:],
           "sequential_train_improvement":scores["sequential"]["TRAIN"]["exact_EOS"]>before["sequential"]["TRAIN"]["exact_EOS"],
           "replay32":all(scores[m]["REPLAY"]["exact_EOS"]==32 for m in scores),
           "parallel_train_nonregression":scores["parallel"]["TRAIN"]["exact_EOS"]>=before["parallel"]["TRAIN"]["exact_EOS"],
           "bpp":bpp<=.7,"teacher_forced_improvement":fit["after"]["TRAIN"]["correct"]>fit["before"]["TRAIN"]["correct"]}
    report={"parent_run":46319097853,"parent_head_sha":sha(hp),"head_sha":sha(candidate),
            "plan_shas":[sha(p) for p in plans],"before":before,"after":scores,"fit":fit,
            "native_eval":ev,"final_eval":ev2,"feature_stats":stats,"bpp":bpp,"gates":gates,
            "research_gate_pass":all(gates.values()),
            "immutable_inputs":all(sha(Path(p))==h for p,h in hashes.items()),"candidate_accepted":False,
            "limitations":"Only existing slot0 head fields trained, TRAIN-only exact sequence selection, no heldout selection, no full J7. Parent core and slot1 bytes unchanged."}
    (out/"PRIMARY_FULLBATCH_REPORT.json").write_text(json.dumps(report,indent=2))
    print("PRIMARY_FULLBATCH_REPORT",json.dumps(report),flush=True)
    assert report["immutable_inputs"]

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("f08","c","bank","prior","onpath","sweep","vocab","tokenizer","batch","parent","secondary","out"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();run(a.f08,a.c,a.bank,a.prior,a.onpath,a.sweep,a.vocab,a.tokenizer,a.batch,a.parent,a.secondary,a.out)
