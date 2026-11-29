"""Physical context capacity audit on exact V009c; no training or changed token IDs."""
import argparse,gc,json,resource,time
from pathlib import Path
import torch
from ..lineage import load_parent,PARENT
from .baseline import apply_packet,C_SHA
from ..weights.architecture import replace_selected
from ..training.last_head import last_position_head
from research.calibri2.fusion_growth.g30_l6_parallel_preflight import install,digest
from research.calibri2.fusion_growth.g35_full_mps_preflight import native
from research.calibri2.fusion_growth.g41_balanced_joint import balance_scope
from research.calibri2.fusion_growth.f21_native_cpu_integration import prompt_features

def source(tok,q):
    return list(tok.encode(tok.apply_chat_template([{"role":"user","content":q}],
                tokenize=False,add_generation_prompt=True),add_special_tokens=False))

def probe_text(tok,target):
    # Real Russian prompt, whole sentences, no token truncation or synthetic embeddings.
    prefix="Мама читает книгу. Папа моет машину. "
    suffix=" Напиши одно слово."
    lo,hi=0,target
    while lo<hi:
        m=(lo+hi+1)//2
        if len(source(tok,prefix*m+suffix))<=target:lo=m
        else:hi=m-1
    base=prefix*lo
    candidates=[base+"а "*n+suffix for n in range(40)]
    good=[(len(source(tok,q)),q) for q in candidates if len(source(tok,q))<=target]
    actual,q=max(good,key=lambda x:x[0])
    assert target-32<=actual<=target
    return q,source(tok,q)

def run(g05,f08,parent,c,out,targets):
    torch.set_num_threads(2);torch.manual_seed(20270208)
    out.mkdir(parents=True,exist_ok=False)
    restored,l6,slot,balance,tok,raw,bpp=load_parent(g05,f08,parent)
    st=restored[0];model=st[0]
    packet=(c/"v009_candidate.safetensors").read_bytes()
    assert digest(packet)==C_SHA
    apply_packet(st,l6,slot,balance,packet)
    assert len(model.model.layers)==12
    config=model.config.to_dict()
    maxpos=config.get("max_position_embeddings")
    print("CONTEXT_CONFIG",json.dumps({k:config.get(k) for k in ("max_position_embeddings","rope_theta","rope_scaling","sliding_window","hidden_size","num_hidden_layers","vocab_size")}),flush=True)
    sources=st[1];chosen=[sources[f"model.layers.{i}.{k}.weight"] for i in (5,6)
            for k in ("self_attn.v_proj","self_attn.o_proj","mlp.down_proj")]
    watched={id(p):p for m in (model,st[2],st[3],st[4],st[5],l6,slot,balance) for p in m.parameters()}
    for s in sources.values():
        for p in s.parameters():watched[id(p)]=p
    versions={i:p._version for i,p in watched.items()}
    rows=[]
    def call(q,p,last):
        f=prompt_features(tok,q)
        assert f.shape==(512,) and torch.isfinite(f).all()
        from contextlib import nullcontext
        start=time.perf_counter()
        with install(st,6,l6),balance_scope(st,l6,balance,"balanced"),replace_selected(chosen),(last_position_head(model) if last else nullcontext()):
            a,b=native(st,p,f,slot)
            out=[x.detach().cpu().clone() for x in (a,b)]
            assert all(x.shape==(1,49152) and torch.isfinite(x).all() for x in out)
            assert st[3].last_forward_coverage==tuple(range(12))
        return out,time.perf_counter()-start
    q,p=probe_text(tok,159)
    before,_=call(q,p,False)
    optimized,_=call(q,p,True)
    err=max(float((a-b).abs().max()) for a,b in zip(before,optimized))
    assert err<.002 and all(a.argmax()==b.argmax() for a,b in zip(before,optimized)),err
    for target in targets:
        row={"target":target}
        try:
            q1,p1=probe_text(tok,target)
            row["actual"]=len(p1)
            if maxpos is not None and len(p1)>maxpos:raise ValueError("exceeds configured positional capacity")
            logits,sec=call(q1,p1,True)
            row.update({"ok":True,"seconds":sec,"peak_rss_kib_linux":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    "slot_ids":[int(z.argmax()) for z in logits],
                    "eos_probabilities":[float(z.softmax(-1)[0,2]) for z in logits],
                    "all12_coverage":True,"finite_full_vocabulary":True})
        except Exception as e:
            row.update({"ok":False,"error_type":type(e).__name__,"error":str(e)})
        rows.append(row)
        print("CONTEXT_PROBE",json.dumps(row,ensure_ascii=False),flush=True)
        (out/"PARTIAL.json").write_text(json.dumps(rows,indent=2,ensure_ascii=False))
        gc.collect()
    after,_=call(q,p,True)
    assert all(torch.equal(a,b) for a,b in zip(optimized,after))
    assert all(p._version==versions[i] for i,p in watched.items())
    report={"parent_sha":C_SHA,"config_max_positions":maxpos,"tokenizer_max_length":tok.model_max_length,
            "short_full_vs_last_max_abs":err,"short_logits_unchanged":True,"weights_unchanged":True,"rows":rows,
            "training_steps":0,"candidate_accepted":False,
            "limitations":"CPU full-prefix two-slot forward with last-position readout; no long-context learning or retrieval accuracy test. Natural repeated Russian text; actual token lengths reported, not padded or truncated. Peak RSS is process high-water mark. No production limits changed."}
    (out/"CONTEXT_REPORT.json").write_text(json.dumps(report,indent=2,ensure_ascii=False))
    print("CONTEXT_REPORT",json.dumps(report,ensure_ascii=False),flush=True)
    assert all(r["ok"] for r in rows),rows

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for n in ("g05","f08","parent","c","out"):p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--targets",type=int,nargs="+",required=True)
    a=p.parse_args();run(a.g05,a.f08,a.parent,a.c,a.out,a.targets)
