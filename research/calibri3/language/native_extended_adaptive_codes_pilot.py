"""C3P4 research-parent adaptive code reassignment screening, matched arms."""
import argparse,hashlib,json,struct,time
import torch
from torch.nn import functional as F
from .native_extended_architecture import ExtendedArchitecture
from .native_arch_language_train import Heads
from .native_adaptive_code_train import fit
from .native_balanced_binding_corpus import balanced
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

def run(f08,c,bank,prior,onpath,sweep,vocab,tokenizer,batch,parent,secondary,pointer,c3p4,a14,a24,a31,a41,a61,a62b,a62h,a62m,a63,a64,a65,a71,a73,a74c,out):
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
    balanced_train,balanced_test=balanced()
    rows=replay+train+aug+balanced_train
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
    evaluation=replay+train+held+para+[{**r,"split":"AUG"} for r in aug]+fresh+[{**r,"split":"BIND_TRAIN"} for r in balanced_train]+balanced_test
    pointer_report=json.loads((pointer/"POINTER_RETENTION_REPORT.json").read_text())
    copy_path=pointer/"CONTEXT.bin"
    assert pointer_report["research_gate_pass"] and pointer_report["immutable_inputs"]
    assert pointer_report["head_sha"]==sha(hp) and pointer_report["plan_shas"]==[sha(p) for p in plans]
    assert sha(copy_path)==pointer_report["copy_sha"]=="c3a933bba7a53e421153f255997b6666c1cc6c89cf9a938ebf805b4ba45481e5"
    hashes[str(copy_path)]=sha(copy_path)
    c4_report=json.loads((c3p4/"CONTEXT_RESIDUAL_REPORT.json").read_text())
    c4=c3p4/"CONTEXT.bin"
    assert c4_report["immutable_inputs"] and c4_report["fit"]["selected_epoch"]==0
    assert c4_report["head_sha"]==sha(hp) and c4_report["plan_shas"]==[sha(p) for p in plans]
    assert sha(c4)==c4_report["copy_sha"]=="999034e244a3b543457c971481773dba8083f03b602e22663db8a273525ebdb2"
    assert c4.read_bytes()[:4]==b"C3P4" and c4.read_bytes()[4:copy_path.stat().st_size]==copy_path.read_bytes()[4:]
    hashes[str(c4)]=sha(c4)
    from .native_a910_real_parity import run_a910
    denom=json.loads((vocab/"VOCAB_REPORT.json").read_text())["fixed_denominator"]
    run_a910(plans,recipe,newtok,hp,c4,prefixes,samples,evaluation,hf,backend,warm,a14,a24,a31,a41,a61,a62b,a62h,a62m,a63,a64,a65,a71,a73,a74c,out,denom)
    assert all(sha(Path(p))==h for p,h in hashes.items())
    return
    from .native_skill_retention import retained
    modes=("sequential","parallel")
    actual={m:rt.generate("parent_"+m,evaluation,newtok,recipe,hp,hf,backend,m,copy=c4) for m in modes}
    before={m:totals(x[0]) for m,x in actual.items()}
    assert all({k:v for k,v in before[m].items() if not k.startswith("BIND_")}==c4_report["after"][m] for m in modes)
    required={m:{r["id"] for r in gen if r["split"] in ("TRAIN","AUG","REPLAY","BIND_TRAIN") and r["exact_EOS"]} for m,(gen,_) in actual.items()}
    from .native_c3p4_adaptive_train import prepare,fit_context
    prepared,stats=prepare(rt,plans,recipe,newtok,hp,c4,prefixes,samples,out)
    denom=json.loads((vocab/"VOCAB_REPORT.json").read_text())["fixed_denominator"]
    arms={}
    for label,adaptive in (("fixed",False),("adaptive",True)):
        bank_path=out/(label+"_BANK.c3pk")
        f=fit_context(plans,recipe,prepared,warm,c4,bank_path,adaptive)
        cand=[bank_path,*plans[1:]]
        native=TextRuntime(rt.exe,cand,out)
        gen={m:native.generate(label+"_"+m,evaluation,newtok,recipe,hp,hf,backend,m,copy=c4) for m in modes}
        scores={m:totals(x[0]) for m,x in gen.items()}
        for m,(r,_) in gen.items():(out/(label+"_"+m+".json")).write_text(json.dumps(r,ensure_ascii=False,indent=2))
        bpp=8*(sum(p.stat().st_size for p in cand)+recipe.stat().st_size+newtok.stat().st_size+rt.exe.stat().st_size+hp.stat().st_size+c4.stat().st_size)/denom
        missed=retained(gen,required)
        arms[label]={"fit":f,"after":scores,"missed":missed,"bpp":bpp,"bank_sha":sha(bank_path),
                     "native_eval":{m:x[1] for m,x in gen.items()}}
    del prepared
    a=arms["adaptive"];f=arms["fixed"]
    count=lambda arm,m,k:arm["after"][m][k]["exact_EOS"]
    gates={"physical_reassignments":sum(x["reassigned_groups"] for x in a["fit"]["physical"])>0,
           "fixed_indices_control":sum(x["reassigned_groups"] for x in f["fit"]["physical"])==0,
           "same_bank_length":all((out/(k+"_BANK.c3pk")).stat().st_size==plans[0].stat().st_size for k in arms),
           "replay32":all(count(a,m,"REPLAY")==32 for m in modes),
           "mastered_rows_retained":not any(a["missed"].values()),
           "old_held_nonregression":all(count(a,m,k)>=before[m][k]["exact_EOS"] for m in modes for k in ("COMPOSE","PARAPHRASE","FRESH")),
           "new_binding_gain":sum(count(a,m,"BIND_TEST") for m in modes)>sum(before[m]["BIND_TEST"]["exact_EOS"] for m in modes),
           "adaptive_beats_fixed":sum(count(a,m,"BIND_TEST") for m in modes)>sum(count(f,m,"BIND_TEST") for m in modes),
           "bpp":a["bpp"]<=.7}
    report={"stage":"A1.4","parity_run":46355144397,"parent_run":46331990131,"parent_research_basis_user_approved":True,"parent_quality_gate_pass":c4_report["research_gate_pass"],
            "parent_copy_sha":sha(c4),"parent_head_sha":sha(hp),"parent_plan_shas":[sha(p) for p in plans],
            "before":before,"arms":arms,"trace_stats":stats,"gates":gates,"research_gate_pass":all(gates.values()),
            "immutable_inputs":all(sha(Path(p))==h for p,h in hashes.items()),"candidate_accepted":False,
            "limitations":"L12 six FFN down records only; matched continuous control; full-context C3P4 gradients; all 846 TRAIN prefixes protected by transactional token guard; deterministic hard-example sampling. Native generation evaluates complete C3P4 on full 244 rows. Full J7 not yet run."}
    (out/"A14_CONTEXT_ADAPTIVE_REPORT.json").write_text(json.dumps(report,indent=2))
    print("ADAPTIVE_CODES_REPORT",json.dumps(report),flush=True)
    assert report["immutable_inputs"]

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("f08","c","bank","prior","onpath","sweep","vocab","tokenizer","batch","parent","secondary","pointer","c3p4","a14","a24","a31","a41","a61","a62b","a62h","a62m","a63","a64","a65","a71","a73","a74c","out"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();run(a.f08,a.c,a.bank,a.prior,a.onpath,a.sweep,a.vocab,a.tokenizer,a.batch,a.parent,a.secondary,a.pointer,a.c3p4,a.a14,a.a24,a.a31,a.a41,a.a61,a.a62b,a.a62h,a.a62m,a.a63,a.a64,a.a65,a.a71,a.a73,a.a74c,a.out)
