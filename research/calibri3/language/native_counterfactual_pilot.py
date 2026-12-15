"""Isolated shared Green Tunnel training, native physical reload."""
import argparse,hashlib,json,struct,time
import torch
from torch.nn import functional as F
from .native_architecture_model import ArchitectureModel
from .native_arch_language_train import prepare,warmup
from .native_counterfactual_corpus import counterfactual_dataset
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
    base,augment,held,para,mixed,order=counterfactual_dataset()
    eval_rows=replay+base+[{**r,"split":"AUGMENT"} for r in augment]+held+para+mixed+order
    audit=coverage(hf,backend,base,held+para+mixed+order)
    assert all(x["unseen_target_tokens"]==0 for x in audit.values()),audit
    rt=TextRuntime(build(out,batch=True,prefix_cache=True,full_cache=True),plans,out)
    torch.set_num_threads(2)
    arms={}
    for name,train in (("original",base),("counterfactual",base+augment)):
        work=out/name;work.mkdir()
        local=TextRuntime(rt.exe,plans,work)
        rows=replay+train
        prefixes,samples=curriculum(hf,backend,rows)
        lookup={p:i for i,p in enumerate(prefixes)};second=set()
        for r in rows:
            chat=hf.apply_chat_template([{"role":"user","content":r["q"]}],tokenize=False,add_generation_prompt=True)
            p=backend.encode(chat,add_special_tokens=False).ids
            g=backend.encode(chat+r["answer"],add_special_tokens=False).ids[len(p):]+[2]
            for i in range(0,len(g)-1,2):second.add((lookup[tuple(p+g[:i])],g[i+1]))
        samples=[s for s in samples if s[1]==0 or (s[0],s[2]) in second]
        data,path,stats=local.features(prefixes,newtok,recipe,53248)
        active,cache,lookup=prepare(data,samples)
        del data;path.unlink()
        warm,hp,fit=warmup(active,cache,work)
        result,ev=evaluate_modes(local,name,eval_rows,newtok,recipe,hp,hf,backend)
        scores={};pairs={}
        for mode,(gen,st) in result.items():
            scores[mode]=totals(gen);pairs[mode]=pair_metrics(gen,eval_rows)
            (work/(mode+".json")).write_text(json.dumps(gen,ensure_ascii=False,indent=2))
        denom=json.loads((vocab/"VOCAB_REPORT.json").read_text())["fixed_denominator"]
        size=sum(p.stat().st_size for p in plans)+recipe.stat().st_size+newtok.stat().st_size+rt.exe.stat().st_size+hp.stat().st_size
        arms[name]={"scores":scores,"pairs":pairs,"fit":fit,"features":stats,"eval":ev,"bpp":8*size/denom,"head_sha":sha(hp),"training_rows":len(train),"prefixes":len(prefixes),"supervised_slots":len(samples)}
        print("COUNTERFACTUAL_ARM",name,json.dumps(arms[name]),flush=True)
    a,b=arms["original"],arms["counterfactual"]
    modes=("sequential","parallel")
    count=lambda arm,m,s:arm["scores"][m][s]["exact_EOS"]
    gates={"replay32":all(count(b,m,"REPLAY")==32 for m in modes),
           "base_train_non_regression":all(count(b,m,"TRAIN")>=count(a,m,"TRAIN") for m in modes),
           "mixed_pair_gain":all(b["pairs"][m]["MIXED"]["both_exact_EOS"]>a["pairs"][m]["MIXED"]["both_exact_EOS"] for m in modes),
           "compose_non_regression":all(count(b,m,"COMPOSE")>=count(a,m,"COMPOSE") for m in modes),
           "paraphrase_non_regression":all(count(b,m,"PARAPHRASE")>=count(a,m,"PARAPHRASE") for m in modes),
           "bpp":b["bpp"]<=.7}
    unchanged=all(sha(Path(p))==h for p,h in hashes.items())
    report={"parent_sha":C_SHA,"bank_sha":BANK_SHA,"arms":arms,"coverage":audit,"gates":gates,"research_gate_pass":all(gates.values()),"physical_inputs_unchanged":unchanged,"candidate_accepted":False,
            "limitations":"Compare original52 vs expanded140 TRAIN rows, same fresh V009c and 32 replay, same warmup code and160 epochs, not matched total token exposures or active-row sets. Frozen core diagnostic of counterfactual data coverage, not full core training. All diagonal subject/object associations excluded from TRAIN contexts. Mixed64 and reordered8 new prompts authored before run; existing COMPOSE/PARAPHRASE are regression sets. No full J7 or model promotion."}
    (out/"COUNTERFACTUAL_REPORT.json").write_text(json.dumps(report,indent=2))
    print("COUNTERFACTUAL_REPORT",json.dumps(report),flush=True)
    assert unchanged

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("f08","c","bank","prior","onpath","sweep","vocab","tokenizer","batch","out"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();run(a.f08,a.c,a.bank,a.prior,a.onpath,a.sweep,a.vocab,a.tokenizer,a.batch,a.out)
