"""L2 physical split-slot experiment. Rejected L1 weights never loaded.
Matched old probes plus complete TRAIN/DEV evaluation, one immutable base."""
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
from .native_split_language_train import fit_split
from .native_language_pilot import totals
from research.calibri2.fusion_growth.g44_512_joint import suite

def run(f08,c,bank,prior,onpath,sweep,vocab,tokenizer,batch,l1,out):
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
    lr=json.loads((l1/"LANGUAGE_LEARNING_REPORT.json").read_text())
    assert lr["parent_sha"]==C_SHA and not lr["research_gate_pass"]
    assert lr["candidate_sha"]=="8038d029a147dfdcd15b587242329b71d187b1ee9105fa52985b75de52036e01"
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
    data,path,feature_stats=runtime.features(prefixes,newtok,recipe,53248)
    candidate=out/"T4096_L2_SPLIT.bin"
    training=fit_split(hf,backend,train,data,prefixes,samples,53248,candidate)
    del data;path.unlink()
    results={};stats={};matched_results={}
    for mode in ("sequential","parallel"):
        generated,stats[mode]=runtime.generate("L2_"+mode,rows,newtok,recipe,candidate,hf,backend,mode)
        results[mode]=totals(generated)
        matched_results[mode]=totals([r for r in generated if r["id"] in matched])
        (out/(mode+"_GENERATIONS.json")).write_text(json.dumps(generated,ensure_ascii=False,indent=2))
        print("L2_GENERATION",mode,json.dumps({"all":results[mode],"matched":matched_results[mode]}),flush=True)
    total=sum(p.stat().st_size for p in plans)+recipe.stat().st_size+newtok.stat().st_size+runtime.exe.stat().st_size+candidate.stat().st_size
    bpp=8*total/vr["fixed_denominator"]
    gates={"replay32_both_modes":all(results[m]["REPLAY"]["exact_EOS"]==32 for m in stats),
       "matched_TRAIN_gain_over_L1_both_modes":all(matched_results[m]["TRAIN"]["exact_EOS"]>lr["results"]["expanded_after_"+m]["TRAIN"]["exact_EOS"] for m in stats),
       "DEV_gain_both_modes":all(results[m]["DEV"]["exact_EOS"]>0 for m in stats),
       "bpp":bpp<=.7,"immutable_inputs":all(sha(Path(p))==h for p,h in hashes.items())}
    report={"parent_sha":C_SHA,"candidate_sha":sha(candidate),"L1_rejected_sha":lr["candidate_sha"],
       "training":training,"feature_stats":feature_stats,"results":results,"matched_results":matched_results,
       "stats":stats,"package_bytes":total,"bpp":bpp,"gates":gates,"research_gate_pass":all(gates.values()),
       "candidate_accepted":False,"DEV_fit_rows":0,
       "limitations":"Fresh C3L2 candidate from frozen V009c and physical T4096 initial recipes; rejected L1 checkpoint not inherited. Two independent rank64 heads, actual even block starts for second slot, full unmasked CE, native batch8 extraction and CPU generation. L1 report used only as comparator. Joint changes in rank, slot specialization and epochs; cannot attribute effect to one alone. 128 TRAIN, 64 DEV, 32 inherited replay each mode; matched subset also reported. Previously observed DEV subset is not fresh test. No full J7, no full-core learning, no KV cache, package excludes system libs. No promotion."}
    (out/"L2_REPORT.json").write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print("L2_REPORT",json.dumps(report,ensure_ascii=False),flush=True)
    assert gates["immutable_inputs"]

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("f08","c","bank","prior","onpath","sweep","vocab","tokenizer","batch","l1","out"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();run(a.f08,a.c,a.bank,a.prior,a.onpath,a.sweep,a.vocab,a.tokenizer,a.batch,a.l1,a.out)
