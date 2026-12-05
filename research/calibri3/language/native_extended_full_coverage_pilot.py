"""Isolated shared Green Tunnel training, native physical reload."""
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

def run(f08,c,bank,prior,onpath,sweep,vocab,tokenizer,batch,parent,out):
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
    # Restore the accepted physical research parent, not the rejected cache arm.
    prior_report=json.loads((parent/"EXTENDED_TX_REPORT.json").read_text())
    assert prior_report["research_gate_pass"] and prior_report["immutable_inputs"]
    arm=prior_report["arms"]["projected_adamw"]
    assert arm["fit"]["accepted_blocks"]==4
    root=parent/"projected_adamw"/"proposal_3_0"
    plans=[root/"ARCHITECTURE_CANDIDATE.c3pk",plans[1],root/"GT_CANDIDATE.bin",
           root/"ADAPTER_CANDIDATE.bin",plans[4],*[root/k for k in
           ("NRA_GRAPH_CANDIDATE.bin","NRA_JOINT_CANDIDATE.bin","NRA_BALANCE_CANDIDATE.bin")]]
    hp=root/"HEAD.bin"
    assert [sha(p) for p in plans]==arm["plan_shas"]
    assert sha(hp)==arm["head_sha"]=="d9e0fb1ceb564b75b188c5ac7a388c78ba44bb3e21abac70e68d7bf950b2d636"
    hashes.update({str(p):sha(p) for p in [*plans,hp]})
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
    assert len(lookup)==len(prefixes)==378
    torch.set_num_threads(2)
    rt=TextRuntime(build(out,batch=True,prefix_cache=True,full_cache=True),plans,out)
    def evaluate(runtime,name,head,rows):
        result,ev=evaluate_modes(runtime,name,rows,newtok,recipe,head,hf,backend)
        scores={}
        for mode,(gen,st) in result.items():
            scores[mode]=totals(gen)
            (out/(name+"_"+mode+".json")).write_text(json.dumps(gen,ensure_ascii=False,indent=2))
        return scores,ev
    evaluation=replay+train+held+para
    before,ev=evaluate(rt,"parent",hp,evaluation)
    modes=("sequential","parallel")
    assert before==arm["scores"],"parent native scores not reproduced"
    work=out/"continued";work.mkdir()
    cand,head,fit=transaction_fit(plans,recipe,prefixes,samples,lookup,warm,hp,rt,replay,newtok,hf,backend,work,
                                  displacement="project",model_factory=ExtendedArchitecture,full_coverage=True)
    scores,ev2=evaluate(TextRuntime(rt.exe,cand,work),"continued",head,evaluation)
    denom=json.loads((vocab/"VOCAB_REPORT.json").read_text())["fixed_denominator"]
    size=sum(p.stat().st_size for p in cand)+recipe.stat().st_size+newtok.stat().st_size+rt.exe.stat().st_size+head.stat().st_size
    bpp=8*size/denom
    count=lambda d,m,s:d[m][s]["exact_EOS"]
    gates={"replay32":all(count(scores,m,"REPLAY")==32 for m in modes),
           "full_committed_coverage":fit["committed_prefixes"]==len(prefixes),
           "physical_commits":fit["accepted_blocks"]>0,
           "train_non_regression":all(count(scores,m,"TRAIN")>=count(before,m,"TRAIN") for m in modes),
           "train_improvement":any(count(scores,m,"TRAIN")>count(before,m,"TRAIN") for m in modes),
           "bpp":bpp<=.7}
    report={"parent_run":46314734838,"parent_head_sha":sha(hp),"before":before,"after":scores,"fit":fit,
            "parent_eval":ev,"final_eval":ev2,"bpp":bpp,"gates":gates,"research_gate_pass":all(gates.values()),
            "immutable_inputs":all(sha(Path(p))==h for p,h in hashes.items()),
            "candidate_accepted":False,"plan_shas":[sha(p) for p in cand],"head_sha":sha(head),
            "limitations":"Fixed physical parent; fresh optimizer because prior moments were not saved. One complete TRAIN/replay prefix schedule; heldout diagnostic only, no checkpoint selection or full J7."}
    (out/"FULL_COVERAGE_REPORT.json").write_text(json.dumps(report,indent=2))
    print("FULL_COVERAGE_REPORT",json.dumps(report),flush=True)
    assert report["immutable_inputs"]

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("f08","c","bank","prior","onpath","sweep","vocab","tokenizer","batch","parent","out"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();run(a.f08,a.c,a.bank,a.prior,a.onpath,a.sweep,a.vocab,a.tokenizer,a.batch,a.parent,a.out)
