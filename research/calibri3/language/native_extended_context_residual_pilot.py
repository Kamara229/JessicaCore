"""C3P4 secondary context generative residual on frozen accepted C3P2."""
import argparse,hashlib,json,struct,time
import torch
from torch.nn import functional as F
from .native_extended_architecture import ExtendedArchitecture
from .native_arch_language_train import Heads
from .native_context_residual_train import fit_context_residual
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

def run(f08,c,bank,prior,onpath,sweep,vocab,tokenizer,batch,parent,secondary,pointer,out):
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
    from .native_augmented_composition_corpus import augmentation
    aug,fresh=augmentation()
    rows=replay+train+aug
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
    secondary_report=json.loads((secondary/"SECONDARY_SEQUENCE_REPORT.json").read_text())
    assert secondary_report["research_gate_pass"] and secondary_report["immutable_inputs"]
    assert secondary_report["parent_run"]==46320102596 and secondary_report["parent_head_sha"]=="cec2c461063bcf0b585a9635f46bcb68035b212552dcbf1d056cc948d4405033" and secondary_report["plan_shas"]==[sha(p) for p in plans]
    old_hp=hp;hp=secondary/"SECONDARY_HEAD.bin"
    assert sha(hp)==secondary_report["head_sha"]=="5288e043640556f44bf68b38e2ee99b9f0e792025d9a3f631f62a298562bccfc"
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
    lookup={}
    for j,s in enumerate(samples):lookup.setdefault(s[0],[]).append(j)
    assert len(lookup)==len(prefixes)
    torch.set_num_threads(2)
    rt=TextRuntime(build(out,batch=True,prefix_cache=True,full_cache=True),plans,out)
    evaluation=replay+train+held+para+[{**r,"split":"AUG"} for r in aug]+fresh
    pointer_report=json.loads((pointer/"POINTER_RETENTION_REPORT.json").read_text())
    copy_path=pointer/"CONTEXT.bin"
    assert pointer_report["research_gate_pass"] and pointer_report["immutable_inputs"]
    assert pointer_report["head_sha"]==sha(hp) and pointer_report["plan_shas"]==[sha(p) for p in plans]
    assert sha(copy_path)==pointer_report["copy_sha"]=="c3a933bba7a53e421153f255997b6666c1cc6c89cf9a938ebf805b4ba45481e5"
    hashes[str(copy_path)]=sha(copy_path)
    actual={m:rt.generate("parent_"+m,evaluation,newtok,recipe,hp,hf,backend,m,copy=copy_path) for m in ("sequential","parallel")}
    ev={m:x[1] for m,x in actual.items()}
    before={m:totals(x[0]) for m,x in actual.items()}
    assert before==pointer_report["after"]
    from .native_skill_retention import retained
    required={m:{r["id"] for r in gen if r["split"] in ("TRAIN","AUG","REPLAY") and r["exact_EOS"]} for m,(gen,_) in actual.items()}
    base,context,feature_path,feature_stats=rt.context_features(prefixes,newtok,recipe,53248)
    candidate=hp
    new_copy=out/"CONTEXT.bin"
    fit=fit_context_residual(warm,base,context,prefixes,samples,rows,hf,backend,copy_path,new_copy)
    del base,context
    feature_path.unlink()
    after={m:rt.generate("continued_"+m,evaluation,newtok,recipe,candidate,hf,backend,m,copy=new_copy) for m in ("sequential","parallel")}
    ev2={m:x[1] for m,x in after.items()}
    cand=plans
    scores={m:totals(x[0]) for m,x in after.items()}
    for label,results in (("before",actual),("after",after)):
        for mode,(gen,_) in results.items():
            (out/(label+"_"+mode+".json")).write_text(json.dumps(gen,ensure_ascii=False,indent=2))
    denom=json.loads((vocab/"VOCAB_REPORT.json").read_text())["fixed_denominator"]
    size=sum(p.stat().st_size for p in cand)+recipe.stat().st_size+newtok.stat().st_size+rt.exe.stat().st_size+candidate.stat().st_size+new_copy.stat().st_size
    bpp=8*size/denom
    gates={"physical_core_unchanged":[sha(p) for p in cand]==prior_report["plan_shas"],
           "heads_unchanged":sha(candidate)==secondary_report["head_sha"],
           "accepted_pointer_unchanged":new_copy.read_bytes()[4:copy_path.stat().st_size]==copy_path.read_bytes()[4:],
           "pointer_changed":sha(new_copy)!=sha(copy_path),
           "sequential_exact_parity":actual["sequential"][0]==after["sequential"][0],
           "mastered_rows_retained":not any(retained(after,required).values()),
           "replay32":all(scores[m]["REPLAY"]["exact_EOS"]==32 for m in scores),
           "old_train_preserved":all(scores[m]["TRAIN"]["exact_EOS"]>=before[m]["TRAIN"]["exact_EOS"] for m in scores),
           "aug_train_improvement":scores["parallel"]["AUG"]["exact_EOS"]>before["parallel"]["AUG"]["exact_EOS"],
           "held_nonregression":all(scores[m][k]["exact_EOS"]>=before[m][k]["exact_EOS"] for m in scores for k in ("COMPOSE","PARAPHRASE","FRESH")),
           "fresh_improvement":scores["parallel"]["FRESH"]["exact_EOS"]>before["parallel"]["FRESH"]["exact_EOS"],
           "bpp":bpp<=.7}
    report={"parent_run":46327853530,"parent_head_sha":sha(hp),"head_sha":sha(candidate),"copy_sha":sha(new_copy),"feature_stats":feature_stats,
            "plan_shas":[sha(p) for p in cand],"before":before,"after":scores,"fit":fit,
            "native_eval":ev,"final_eval":ev2,"bpp":bpp,"gates":gates,
            "research_gate_pass":all(gates.values()),
            "immutable_inputs":all(sha(Path(p))==h for p,h in hashes.items()),"candidate_accepted":False,
            "limitations":"Accepted physical core, both heads and primary pointer frozen. Only secondary contextual generative residual trained on TRAIN; both original pointer slots unchanged. Independent native retention and heldout gates; no full J7."}
    (out/"CONTEXT_RESIDUAL_REPORT.json").write_text(json.dumps(report,indent=2))
    print("CONTEXT_RESIDUAL_REPORT",json.dumps(report),flush=True)
    assert report["immutable_inputs"]

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("f08","c","bank","prior","onpath","sweep","vocab","tokenizer","batch","parent","secondary","pointer","out"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();run(a.f08,a.c,a.bank,a.prior,a.onpath,a.sweep,a.vocab,a.tokenizer,a.batch,a.parent,a.secondary,a.pointer,a.out)
