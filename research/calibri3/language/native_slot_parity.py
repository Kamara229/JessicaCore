"""Audit TRAIN/replay only: native features versus differentiable full-model predictions."""
import collections
import numpy as np
import torch

@torch.no_grad()
def audit_slots(model,head,features,prefixes,samples,rows,actual,hf,backend):
    model.eval();head.eval()
    n=len(prefixes);vocab=53248
    native_top=np.empty((n,2),dtype=np.int64)
    torch_top=np.empty_like(native_top)
    native_margin=np.empty((n,2),dtype=np.float32)
    max_hidden=[0.,0.];max_logits=[0.,0.]
    for i in range(0,n,4):
        j=min(i+4,n)
        data=torch.from_numpy(np.array(features[i:j],copy=True))
        h=data[:,:640].reshape(-1,2,320)
        z=data[:,640:].reshape(-1,2,vocab)
        native=head(h,z)
        th,tz=model.batch_forward([torch.tensor(p) for p in prefixes[i:j]])
        trained=head(th,tz)
        vals,idx=native.topk(2,dim=-1)
        native_top[i:j]=idx[:,:,0].numpy()
        torch_top[i:j]=trained.argmax(-1).numpy()
        native_margin[i:j]=(vals[:,:,0]-vals[:,:,1]).numpy()
        for slot in range(2):
            max_hidden[slot]=max(max_hidden[slot],float((h[:,slot]-th[:,slot]).abs().max()))
            max_logits[slot]=max(max_logits[slot],float((native[:,slot]-trained[:,slot]).abs().max()))
    counts={}
    for i,s,k,w in samples:
        key=("REPLAY" if w>=4 else "TRAIN")+f"/slot{s}"
        a=counts.setdefault(key,collections.Counter())
        a["n"]+=1;a["native_correct"]+=int(native_top[i,s]==k)
        a["torch_correct"]+=int(torch_top[i,s]==k)
        a["argmax_disagreement"]+=int(native_top[i,s]!=torch_top[i,s])
    index={p:i for i,p in enumerate(prefixes)}
    divergences={}
    for mode,(gen,_) in actual.items():
        for r,g in zip(rows,gen):
            chat=hf.apply_chat_template([{"role":"user","content":r["q"]}],tokenize=False,add_generation_prompt=True)
            p=backend.encode(chat,add_special_tokens=False).ids
            gold=backend.encode(chat+r["answer"],add_special_tokens=False).ids[len(p):]+[2]
            pred=g["ids"]
            a=divergences.setdefault(r["split"]+"/"+mode,collections.Counter())
            a["rows"]+=1
            for k,y in enumerate(gold):
                base=k if mode=="sequential" else k-k%2
                slot=k-base
                i=index[tuple(p+gold[:base])]
                a["on_gold_prefix_checks"]+=1
                if k>=len(pred):
                    a["early_stop"]+=1;break
                a["native_feature_vs_actual_disagreement"]+=int(native_top[i,slot]!=pred[k])
                if pred[k]!=y:
                    a[f"first_error_slot{slot}"]+=1
                    if native_top[i,slot]==y:a["native_features_correct_at_error"]+=1
                    break
            else:
                a["all_gold_tokens_correct"]+=1
    return {"teacher_forced":counts,"first_error":divergences,
            "max_abs_hidden_difference":max_hidden,"max_abs_logits_difference":max_logits,
            "prefixes":n,"note":"Native features plus physical FP16 head via torch; verified argmax against actual native generation on gold prefixes. No heldout labels or weight updates."}
