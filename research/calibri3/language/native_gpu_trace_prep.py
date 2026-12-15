"""Export actual native TRAIN-only traces for same-host CPU/MPS comparison."""
import argparse,hashlib,json,shutil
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
    np.save(out/"TRACES.npy",np.array(np.memmap(path,dtype="<f4",mode="r",offset=4,shape=(len(prefixes),640+2*53248+WIDTH))[:,-WIDTH:]))
    path.unlink()
    files=[*plans,recipe]
    for p in files:shutil.copyfile(p,out/p.name)
    assert all(sha(Path(p))==h for p,h in hashes.items())
    (out/"MANIFEST.json").write_text(json.dumps({"parent_sha":C_SHA,"bank_sha":BANK_SHA,"files":{p.name:sha(p) for p in [*files,out/"TRACES.npy",meta]},"feature_stats":feature_stats},indent=2))
    # Keep only portable input files; native executable and intermediates are not needed.
    for p in out.iterdir():
        if p.is_file() and p.name not in {q.name for q in files}|{"TRACES.npy","TRAIN_SPEED_META.json","MANIFEST.json"}:p.unlink()

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("f08","c","bank","prior","onpath","sweep","vocab","tokenizer","batch","out"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();run(a.f08,a.c,a.bank,a.prior,a.onpath,a.sweep,a.vocab,a.tokenizer,a.batch,a.out)
