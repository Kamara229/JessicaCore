"""Diagnostic read-only probes of Russian context binding in native states.

Fixed regularization, fit on TRAIN only; no probe is shipped with CALIBRI.
Object classification is deliberately easier than generation. A second probe
predicts which of the two source facts answers the question. Question-only
and bag-of-token controls help reveal shortcut learning.
"""
import numpy as np
from collections import defaultdict
from .native_composition_corpus import OBJ

def rows_for_probe(train,held,para):
    rows=[dict(r) for r in train+held+para if r["task"]=="contrast_context"]
    for r in rows:
        s=int(r["id"].split("-")[1])
        # The existing corpus sorts facts by subject index.
        r["position"]=int(s>(s+2)%4)
        r["object"]=OBJ.index(r["answer"])
    extra=[]
    for r in rows:
        if r["split"]!="COMPOSE":continue
        a,b,q=r["q"].split(". ",2)
        # The exact same question and facts, with fact order reversed.
        x={**r,"id":"REORDER-"+r["id"],"split":"REORDER","q":b+". "+a+". "+q,"position":1-r["position"],"original":r["id"]}
        extra.append(x)
    rows+=extra
    assert len(rows)==48 and len({r["q"] for r in rows})==48
    assert sum(r["split"]=="TRAIN" for r in rows)==24
    return rows

def prompt(hf,backend,q):
    chat=hf.apply_chat_template([{"role":"user","content":q}],tokenize=False,add_generation_prompt=True)
    return backend.encode(chat,add_special_tokens=False).ids

def extract(rt,rows,hf,backend,tk,recipe,out):
    import struct
    seq=[prompt(hf,backend,r["q"]) for r in rows]
    # Context removed; keep just the question, for shortcut control.
    qonly=[]
    for r in rows:
        q=r["q"].split(". ",2)[-1]
        qonly.append(prompt(hf,backend,q))
    ids=seq+qonly
    req=out/"PROBE_PREFIXES.bin";res=out/"PROBE_STATES.bin"
    with req.open("wb") as f:
        f.write(struct.pack("<I",len(ids)))
        for p in ids:f.write(struct.pack("<"+"I"*(len(p)+1),len(p),*p))
    stats=rt.call("BINDING_PROBE",tk,recipe,"-","joint6",req,res)
    with res.open("rb") as f:assert struct.unpack("<I",f.read(4))[0]==len(ids)
    raw=np.memmap(res,dtype="<f4",mode="r",offset=4)
    vectors=defaultdict(list);native=[];off=0
    for i,p in enumerate(ids):
        t=len(p);h=raw[off:off+640].reshape(2,320)
        logits=raw[off+640:off+640+53248]
        off+=640+2*53248
        boundary=raw[off:off+t*352];off+=t*352
        projected=raw[off:off+12*t*320].reshape(12,t,320);off+=12*t*320
        off+=2*38*t+1394+320
        assert np.isfinite(h).all() and np.isfinite(projected).all()
        if i<len(rows):
            for j in range(12):
                name=f"L{j+1}" if j<6 else f"NRA_virtual{j+1}"
                vectors[name].append(projected[j,-1].copy())
            vectors["post_NRA"].append(boundary[:t*320].reshape(t,320)[-1].copy())
            vectors["L12_final"].append(h[0].copy())
            vectors["slot2"].append(h[1].copy())
            native.append(int(logits.argmax()))
        else:vectors["question_only_L12"].append(h[0].copy())
    assert off==raw.size
    del raw;res.unlink();req.unlink()
    # Frozen bag-of-token baseline, vocabulary determined by TRAIN alone.
    train_ids=sorted({k for r,p in zip(rows,seq) if r["split"]=="TRAIN" for k in p})
    vocab={k:i for i,k in enumerate(train_ids)}
    bag=np.zeros((len(rows),len(vocab)),np.float64)
    for i,p in enumerate(seq):
        for k in p:
            if k in vocab:bag[i,vocab[k]]+=1
    vectors["bag_of_tokens"]=bag
    return {k:np.asarray(v,dtype=np.float64) for k,v in vectors.items()},native,stats

def evaluate_probes(rows,vectors):
    train=np.array([r["split"]=="TRAIN" for r in rows])
    splits=("TRAIN","COMPOSE","PARAPHRASE","REORDER")
    ids={r["id"]:i for i,r in enumerate(rows)}
    results={}
    for name,x in vectors.items():
        assert x.shape[0]==len(rows) and np.isfinite(x).all()
        # Fixed unit-normalized centered features and ridge lambda=0.1.
        # Center only on training rows. Dual solve works with n=24.
        x=x-x[train].mean(0)
        x=x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
        a=x[train];kernel=a@a.T+.1*np.eye(len(a))
        r={}
        for target,classes in (("object",4),("position",2)):
            y=np.array([row[target] for row in rows])
            mean=np.eye(classes)[y[train]].mean(0)
            coef=np.linalg.solve(kernel,np.eye(classes)[y[train]]-mean)
            pred=(x@a.T@coef+mean).argmax(-1)
            scores={}
            for split in splits:
                chosen=[i for i,row in enumerate(rows) if row["split"]==split]
                pairs=defaultdict(list)
                for i in chosen:pairs[rows[i]["pair"]].append(i)
                assert all(len(p)==2 for p in pairs.values())
                scores[split]={"n":len(chosen),"correct":int((pred[chosen]==y[chosen]).sum()),"pairs":len(pairs),"both_correct":sum(int(all(pred[i]==y[i] for i in p)) for p in pairs.values())}
            reorder=[i for i,row in enumerate(rows) if row["split"]=="REORDER"]
            scores["reorder_consistency"]=sum(int(pred[i]==(pred[ids[rows[i]["original"]]] if target=="object" else 1-pred[ids[rows[i]["original"]]])) for i in reorder)
            r[target]=scores
        results[name]=r
    return results
