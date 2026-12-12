"""L3 physical contextual lexical attention experiment, immutable V009c.
Rejected L1/L2 learned fields never loaded; all full-corpus scores reported."""
import argparse,json,hashlib
from pathlib import Path
import torch
from tokenizers import Tokenizer
from transformers import AutoTokenizer
from .baseline import C_SHA
from .native_core_test import BANK_SHA
from .corpus import corpus
from .native_text_bridge import TextRuntime,build
from .native_language_train import curriculum
from .native_context_language_train import fit_context
from .native_language_pilot import totals
from research.calibri2.fusion_growth.g44_512_joint import suite

def run(f08,c,bank,prior,onpath,sweep,vocab,tokenizer,batch,l2,out):
    torch.set_num_threads(2)
    out.mkdir(parents=True,exist_ok=False)
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    assert sha(c/"v009_candidate.safetensors")==C_SHA
    matrix=bank/"V009C_MATRIX_BANK.c3pk";assert sha(matrix)==BANK_SHA
    plans=[matrix,*[prior/k for k in ("CORE_PLAN.bin","GT_PLAN.bin","ADAPTER_PLAN.bin","LEGACY_PLAN.bin")],
        *[onpath/k for k in ("NRA_GRAPH_PLAN.bin","NRA_JOINT_PLAN.bin","NRA_BALANCE.bin")]]
    old=json.loads((onpath/"NATIVE_ONPATH_REPORT.json").read_text())
    assert old["parent_sha"]==C_SHA and old["bank_sha"]==BANK_SHA and sum(p.stat().st_size for p in plans)==old["native_model_data_bytes"]
    br=json.loads((batch/"BATCH_REPORT.json").read_text());assert br["parent_sha"]==C_SHA and br["research_gate_pass"]
    lr=json.loads((l2/"L2_REPORT.json").read_text())
    assert lr["parent_sha"]==C_SHA and not lr["research_gate_pass"]
    assert lr["candidate_sha"]=="0708ec655534e9f381155870dd4b67b434de1761c18cf7845c3fb44708e8cde0"
    vr=json.loads((vocab/"VOCAB_REPORT.json").read_text())
    tr=json.loads((tokenizer/"TOKENIZER_NATIVE_REPORT.json").read_text())
    assert vr["parent_sha"]==tr["parent_sha"]==C_SHA and vr["extra"]==tr["n"]==4096
    assert all(r["requests"]==r["id_parity"]==r["decode_parity"] for r in tr["rows"])
    recipe=vocab/"VOCAB_RECIPE.bin";newtok=tokenizer/"TOKENIZER_expanded.c3tk"
    hf=AutoTokenizer.from_pretrained(f08/"tokenizer",local_files_only=True)
    backend=Tokenizer.from_file(str(sweep/"4096"/"candidate_tokenizer.json"))
    assert backend.get_vocab_size()==53248 and hf.eos_token_id==2
    inherited,_,_=suite(hf)
    replay=[{"id":f"replay-{i}","q":r["q"],"answer":r["answer"],"cap":8,"split":"REPLAY","task":"protected"} for i,r in enumerate(inherited[:32])]
    splits=corpus();train=replay+splits["TRAIN"]
    rows=replay+[{**r,"cap":24} for r in splits["TRAIN"]+splits["DEV"]]
    matched={r["id"] for r in replay+splits["TRAIN"][:16]+splits["DEV"][:16]}
    assert len(train)==160 and len(rows)==224 and len(matched)==64
    runtime=TextRuntime(build(out,batch=True),plans,out)
    hashes={str(p):sha(p) for p in [*plans,recipe,newtok]}
    prefixes,samples=curriculum(hf,backend,train)
    assert len(prefixes)==886 and len(samples)==1612
    data,context,path,feature_stats=runtime.context_features(prefixes,newtok,recipe,53248)
    candidate=out/"T4096_L3_HEAD.bin";copy=out/"T4096_L3_CONTEXT.bin"
    training=fit_context(hf,backend,train,data,context,prefixes,samples,53248,candidate,copy)
    del data,context;path.unlink()
    results={};stats={};matched_results={}
    for mode in ("sequential","parallel"):
        generated,stats[mode]=runtime.generate("L3_"+mode,rows,newtok,recipe,candidate,hf,backend,mode,copy=copy)
        results[mode]=totals(generated)
        matched_results[mode]=totals([r for r in generated if r["id"] in matched])
        (out/(mode+"_GENERATIONS.json")).write_text(json.dumps(generated,ensure_ascii=False,indent=2))
        print("L3_GENERATION",mode,json.dumps({"all":results[mode],"matched":matched_results[mode]}),flush=True)
    total=sum(p.stat().st_size for p in plans)+recipe.stat().st_size+newtok.stat().st_size+runtime.exe.stat().st_size+candidate.stat().st_size+copy.stat().st_size
    bpp=8*total/vr["fixed_denominator"]
    gates={"replay32_both_modes":all(results[m]["REPLAY"]["exact_EOS"]==32 for m in stats),
       "full_TRAIN_non_regression_both_modes":all(results[m]["TRAIN"]["exact_EOS"]>=lr["results"][m]["TRAIN"]["exact_EOS"] for m in stats),
       "parallel_TRAIN_gain":results["parallel"]["TRAIN"]["exact_EOS"]>lr["results"]["parallel"]["TRAIN"]["exact_EOS"],
       "DEV_gain_both_modes":all(results[m]["DEV"]["exact_EOS"]>0 for m in stats),
       "bpp":bpp<=.7,"immutable_inputs":all(sha(Path(p))==h for p,h in hashes.items())}
    report={"parent_sha":C_SHA,"candidate_sha":sha(candidate),"L2_rejected_sha":lr["candidate_sha"],"copy_sha":sha(copy),
       "training":training,"feature_stats":feature_stats,"results":results,"matched_results":matched_results,
       "stats":stats,"package_bytes":total,"bpp":bpp,"gates":gates,"research_gate_pass":all(gates.values()),
       "candidate_accepted":False,"DEV_fit_rows":0,
       "limitations":"Fresh L3 from immutable V009c/T4096 recipes, no L1/L2 weights loaded. Independent rank64 output residuals and learned query/key/gain lexical attention over actual final normalized prefix states. Source attention includes every token position; no answer parsing or output masking, unseen input IDs can receive neural evidence. 128 TRAIN+32 replay fit, 64 DEV evaluation only, repeated DEV is not fresh test. Head and contextual attention trained, core frozen. No J7 or KV cache; system libraries excluded from bpp. No auto-promotion."}
    (out/"L3_REPORT.json").write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print("L3_REPORT",json.dumps(report,ensure_ascii=False),flush=True)
    assert gates["immutable_inputs"]

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("f08","c","bank","prior","onpath","sweep","vocab","tokenizer","batch","l2","out"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();run(a.f08,a.c,a.bank,a.prior,a.onpath,a.sweep,a.vocab,a.tokenizer,a.batch,a.l2,a.out)
