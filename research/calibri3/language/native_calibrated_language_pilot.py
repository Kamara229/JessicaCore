"""L5 calibrated mixture, same TRAIN corpus and additional untouched holdout."""
import argparse,json,hashlib
from pathlib import Path
import torch
from tokenizers import Tokenizer
from transformers import AutoTokenizer
from .baseline import C_SHA
from .native_core_test import BANK_SHA
from .native_language_corpus_l5 import dataset,audit
from .native_text_bridge import TextRuntime,build
from .native_language_train import curriculum
from .native_calibrated_language_train import fit_calibrated
from .native_language_pilot import totals
from research.calibri2.fusion_growth.g44_512_joint import suite

def run(f08,c,bank,prior,onpath,sweep,vocab,tokenizer,batch,l3,out):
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
    lr=json.loads((l3/"L3_REPORT.json").read_text())
    assert lr["parent_sha"]==C_SHA and not lr["research_gate_pass"]
    assert lr["candidate_sha"]=="c16b07c0b2bbca85b919c1167c3f9155c59bf61bd35d33ffbdf0c97f537fd3d3"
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
    expanded,old_train,dev,fresh,new=dataset();train=replay+expanded
    rows=replay+[{**r,"cap":24} for r in expanded+dev+fresh+new]
    matched={r["id"] for r in replay+old_train+dev}
    assert len(train)==288 and len(rows)==416 and len(matched)==224
    runtime=TextRuntime(build(out,batch=True),plans,out)
    hashes={str(p):sha(p) for p in [*plans,recipe,newtok]}
    prefixes,samples=curriculum(hf,backend,train)
    assert len(prefixes)>886 and len(samples)>1612 and len(prefixes)<10000
    data,context,path,feature_stats=runtime.context_features(prefixes,newtok,recipe,53248)
    candidate=out/"T4096_L5_HEAD.bin";copy=out/"T4096_L5_CONTEXT.bin"
    training=fit_calibrated(hf,backend,train,data,context,prefixes,samples,53248,candidate,copy)
    del data,context;path.unlink()
    results={};stats={};matched_results={}
    for mode in ("sequential","parallel"):
        generated,stats[mode]=runtime.generate("L5_"+mode,rows,newtok,recipe,candidate,hf,backend,mode,copy=copy)
        results[mode]=totals(generated)
        matched_results[mode]=totals([r for r in generated if r["id"] in matched])
        (out/(mode+"_GENERATIONS.json")).write_text(json.dumps(generated,ensure_ascii=False,indent=2))
        print("L5_GENERATION",mode,json.dumps({"all":results[mode],"matched":matched_results[mode]}),flush=True)
    total=sum(p.stat().st_size for p in plans)+recipe.stat().st_size+newtok.stat().st_size+runtime.exe.stat().st_size+candidate.stat().st_size+copy.stat().st_size
    bpp=8*total/vr["fixed_denominator"]
    gates={"replay32_both_modes":all(results[m]["REPLAY"]["exact_EOS"]==32 for m in stats),
       "full_TRAIN_non_regression_both_modes":all(matched_results[m]["TRAIN"]["exact_EOS"]>=lr["results"][m]["TRAIN"]["exact_EOS"] for m in stats),
       "parallel_TRAIN_gain":matched_results["parallel"]["TRAIN"]["exact_EOS"]>lr["results"]["parallel"]["TRAIN"]["exact_EOS"],
       "DEV_gain_both_modes":all(results[m]["DEV"]["exact_EOS"]>0 for m in stats),
       "fresh_gain_both_modes":all(results[m]["FRESH"]["exact_EOS"]>0 for m in stats),
       "new_holdout_both_modes":all(results[m]["FRESH_L5"]["exact_EOS"]>0 for m in stats),
       "L4_full_TRAIN_non_regression":results["sequential"]["TRAIN"]["exact_EOS"]>=232 and results["parallel"]["TRAIN"]["exact_EOS"]>=185,
       "no_invalid_utf8":all(results[m][k]["invalid_utf8"]==0 for m in stats for k in ("TRAIN","DEV","FRESH","FRESH_L5","REPLAY")),
       "bpp":bpp<=.7,"immutable_inputs":all(sha(Path(p))==h for p,h in hashes.items())}
    report={"parent_sha":C_SHA,"candidate_sha":sha(candidate),"L3_rejected_sha":lr["candidate_sha"],"copy_sha":sha(copy),
       "L4_logged_comparator":{"run":46286117095,"artifact_available":False,"TRAIN":[232,185],"REPLAY":[32,29],"DEV":[4,1],"FRESH":[0,1]},
       "token_coverage":audit(hf,backend,dev+fresh+new,train),
       "training":training,"feature_stats":feature_stats,"results":results,"matched_results":matched_results,
       "stats":stats,"package_bytes":total,"bpp":bpp,"gates":gates,"research_gate_pass":all(gates.values()),
       "candidate_accepted":False,"DEV_fit_rows":0,
       "limitations":"Fresh L5 from immutable V009c/T4096, no rejected L1-L4 weights loaded. Same 256 TRAIN and32 replay as L4, calibrated gate BCE, stronger copy supervision, dropout and fourfold replay weight increase. Joint objective changes, not isolated causal effects. 64 repeated DEV,32 prior FRESH and32 new FRESH_L5 never fit. L4 numerical comparator from completed logs because artifact upload failed. Core frozen; no J7, KV cache or system-library-inclusive bpp. No auto-promotion."}
    (out/"L5_REPORT.json").write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print("L5_REPORT",json.dumps(report,ensure_ascii=False),flush=True)
    assert gates["immutable_inputs"]

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("f08","c","bank","prior","onpath","sweep","vocab","tokenizer","batch","l3","out"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();run(a.f08,a.c,a.bank,a.prior,a.onpath,a.sweep,a.vocab,a.tokenizer,a.batch,a.l3,a.out)
