"""Native open-vocabulary language evaluation with a fixed generation cap."""
from collections import defaultdict
import torch
from research.calibri2.fusion_growth.g30_l6_parallel_preflight import install,forward,block
from research.calibri2.fusion_growth.g41_balanced_joint import balance_scope
from ..weights.architecture import replace_selected

def evaluate(st,l6,slot,balance,tok,rows,cap=24):
    sources=st[1]
    chosen=[sources[f"model.layers.{i}.{k}.weight"] for i in (5,6)
            for k in ("self_attn.v_proj","self_attn.o_proj","mlp.down_proj")]
    records=[]
    with install(st,6,l6),balance_scope(st,l6,balance,"balanced"),replace_selected(chosen):
        for mode in ("sequential","parallel"):
            for r in rows:
                ids=[];calls=0;limit=min(cap,159-len(r["p"]))
                assert limit>=len(r["g"])
                while len(ids)<limit:
                    if mode=="sequential":
                        z=forward(st,r["p"]+ids,r["features"]).detach()
                        tokens=[int(z.argmax())]
                    else:
                        z,n=block(st,r["p"]+ids,r["features"],slot)
                        assert n==1
                        tokens=z.detach().argmax(-1)[0].tolist()
                    calls+=1
                    for t in tokens:
                        if len(ids)>=limit:break
                        ids.append(t)
                        if t==2:break
                    if ids[-1]==2:break
                a=tok.decode(ids,skip_special_tokens=True).strip()
                records.append({"id":r["id"],"split":r["split"],"task":r["task"],
                   "mode":mode,"q":r["q"],"expected":r["answer"],"answer":a,"ids":ids,
                   "gold_ids":r["g"],"exact_EOS":a==r["answer"] and ids[-1]==2,
                   "EOS":ids[-1]==2,"first_correct":ids[0]==r["g"][0],
                   "invalid":"\ufffd" in a,"empty":not a,"calls":calls})
    totals=defaultdict(lambda:dict(n=0,exact_EOS=0,EOS=0,first_correct=0,invalid=0,empty=0,calls=0))
    for r in records:
        for task in (r["task"],"all"):
            t=totals["/".join((r["split"],r["mode"],task))]
            t["n"]+=1
            for k in ("exact_EOS","EOS","first_correct","invalid","empty","calls"):t[k]+=int(r[k])
    return dict(totals),records
