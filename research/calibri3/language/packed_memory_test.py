"""Physical packed runtime audit, same V009c weights and accepted tiled runtime parent."""
import argparse,json,gc,resource,time
from pathlib import Path
import torch
from safetensors.torch import load_file,save_file
from ..lineage import load_parent
from .baseline import apply_packet,C_SHA
from .memory_audit import prompt,inventory,rss
from .native_inference import native_no_grad
from .runtime_architecture import PackedRuntime,runtime_scope
from research.calibri2.fusion_growth.g30_l6_parallel_preflight import digest
from research.calibri2.fusion_growth.f21_native_cpu_integration import prompt_features
from research.calibri2.fusion_growth.g44_512_joint import suite

def run(g05,f08,parent,c,out,target,reference):
    torch.set_num_threads(2);torch.manual_seed(20270208)
    out.mkdir(parents=True,exist_ok=False)
    restored,l6,slot,balance,tok,raw,bpp=load_parent(g05,f08,parent)
    st=restored[0]
    packet=(c/"v009_candidate.safetensors").read_bytes()
    assert digest(packet)==C_SHA;apply_packet(st,l6,slot,balance,packet)
    inv,params,sources=inventory(restored,(l6,slot,balance))
    versions={i:p._version for i,p in params.items()}
    before_pack=rss()
    engine=PackedRuntime(sources)
    gc.collect()
    after_pack=rss()
    report={"target":target,"parent_sha":C_SHA,"before_pack":before_pack,"after_pack":after_pack,
            "packed":engine.report(),"training_steps":0,"candidate_accepted":False}
    print("PACKED_INVENTORY",json.dumps(report),flush=True)
    (out/"PARTIAL.json").write_text(json.dumps(report,indent=2))
    def call(p,f):
        with runtime_scope(st,l6,balance):
            a,b=native_no_grad(st,p,f,slot)
            assert st[3].last_forward_coverage==tuple(range(12))
            assert all(x.shape==(1,49152) and torch.isfinite(x).all() for x in (a,b))
            return [x.detach().clone() for x in (a,b)]
    prev=json.loads((reference/"ATTENTION_RUNTIME_REPORT.json").read_text())
    assert prev["target"]==target and prev["parent_sha"]==C_SHA and prev["arm"]=="tiled"
    old=load_file(str(reference/"LOGITS.safetensors"))
    q,p=prompt(tok,target);assert len(p)==target
    f=prompt_features(tok,q)
    start=time.perf_counter();z=call(p,f);seconds=time.perf_counter()-start
    peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    errors=[float((old[str(i)]-x).abs().max()) for i,x in enumerate(z)]
    report.update({"seconds":seconds,"peak_bytes":peak,"after_forward":rss(),
        "old_peak_bytes":prev["peak_bytes"],"old_seconds":prev["seconds"],
        "full_logits_max_abs":max(errors),"argmax_equal":all(old[str(i)].argmax()==x.argmax() for i,x in enumerate(z)),
        "packed":engine.report()})
    print("PACKED_FORWARD",json.dumps(report),flush=True)
    (out/"PARTIAL.json").write_text(json.dumps(report,indent=2))
    assert max(errors)<.002 and report["argmax_equal"]
    assert len(engine.used)==409 and all(s.cached is None and s.codes.numel()==0 for s in sources)
    save_file({str(i):x.contiguous() for i,x in enumerate(z)},str(out/"LOGITS.safetensors"))
    old_replay=json.loads((reference/"REPLAY.json").read_text())
    train,_,_=suite(tok);assert len(old_replay)==32
    replay=[]
    for r,prior in zip(train[:32],old_replay):
        assert r["q"]==prior["q"]
        outputs={}
        for mode in ("sequential","parallel"):
            ids=[]
            while len(ids)<8 and (not ids or ids[-1]!=2):
                a,b=call(r["p"]+ids,r["features"])
                additions=[int(a.argmax())] if mode=="sequential" else [int(a.argmax()),int(b.argmax())]
                for k in additions:
                    if len(ids)==8:break
                    ids.append(k)
                    if k==2:break
            assert ids==prior["ids"][mode+"_tiled"],r["q"]
            assert ids[-1]==2 and tok.decode(ids,skip_special_tokens=True).strip()==r["answer"]
            outputs[mode]=ids
        replay.append({"q":r["q"],"ids":outputs})
    assert all(p._version==versions[i] for i,p in params.items())
    assert all(s.cached is None and s.codes.numel()==0 for s in sources)
    report.update({"replay32_exact_both_modes":True,"weights_unchanged":True,"packed":engine.report(),
        "limitations":"Legacy physical loader still temporarily expands int64 codes, then exact C pack/verify discards them; HWM includes initial load. Direct packed single-vector GEMV, prefill decodes bounded <=128-row FP32 slabs reused across all sources. No complete source matrix, no dense cache. Python/PyTorch and original FP32 parameter fields remain. No final native loader, bpp, J7 616, or standalone device certification. Historical single-run speed comparisons only."})
    (out/"REPLAY.json").write_text(json.dumps(replay,ensure_ascii=False))
    (out/"PACKED_RUNTIME_REPORT.json").write_text(json.dumps(report,indent=2))
    print("PACKED_RUNTIME",json.dumps(report),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for n in ("g05","f08","parent","c","out","reference"):p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--target",type=int,required=True)
    a=p.parse_args();run(a.g05,a.f08,a.parent,a.c,a.out,a.target,a.reference)
