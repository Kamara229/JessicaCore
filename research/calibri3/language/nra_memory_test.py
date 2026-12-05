"""Physical V009c NRA3 bounded runtime gate, no training."""
import argparse,json,gc,resource,time
from pathlib import Path
from contextlib import nullcontext
import torch
from safetensors.torch import load_file,save_file
from ..lineage import load_parent
from .baseline import apply_packet,C_SHA
from .memory_audit import prompt,inventory,rss
from .native_inference import native_no_grad
from .nra_runtime import tiled_nra
from ..weights.architecture import replace_selected
from ..training.last_head import last_position_head
from research.calibri2.fusion_growth.g30_l6_parallel_preflight import install,digest
from research.calibri2.fusion_growth.g41_balanced_joint import balance_scope
from research.calibri2.fusion_growth.f21_native_cpu_integration import prompt_features
from research.calibri2.fusion_growth.g44_512_joint import suite

def run(g05,f08,parent,c,out,target,arm,reference):
    torch.set_num_threads(2);torch.manual_seed(20270208)
    out.mkdir(parents=True,exist_ok=False)
    restored,l6,slot,balance,tok,raw,bpp=load_parent(g05,f08,parent)
    st=restored[0];model=st[0];sources=st[1]
    packet=(c/"v009_candidate.safetensors").read_bytes()
    assert digest(packet)==C_SHA;apply_packet(st,l6,slot,balance,packet)
    inv,params,all_sources=inventory(restored,(l6,slot,balance))
    versions={i:p._version for i,p in params.items()}
    chosen=[sources[f"model.layers.{i}.{k}.weight"] for i in (5,6)
            for k in ("self_attn.v_proj","self_attn.o_proj","mlp.down_proj")]
    def call(p,f,mode):
        with install(st,6,l6),balance_scope(st,l6,balance,"balanced"),replace_selected(chosen),last_position_head(model),(tiled_nra(st) if mode=="tiled" else nullcontext()):
            a,b=native_no_grad(st,p,f,slot)
            assert st[3].last_forward_coverage==tuple(range(12))
            assert all(x.shape==(1,49152) and torch.isfinite(x).all() for x in (a,b))
            return [x.detach().clone() for x in (a,b)]
    def compare(a,b):
        err=max(float((x-y).abs().max()) for x,y in zip(a,b))
        assert err<.002 and all(x.argmax()==y.argmax() for x,y in zip(a,b)),err
        return err
    q,p=prompt(tok,159);f=prompt_features(tok,q)
    short=compare(call(p,f,"full"),call(p,f,"tiled"))
    for s in all_sources:s.clear()
    gc.collect()
    q,p=prompt(tok,target);assert len(p)==target
    f=prompt_features(tok,q)
    before=rss();start=time.perf_counter()
    z=call(p,f,arm);elapsed=time.perf_counter()-start
    peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    save_file({str(i):x.contiguous() for i,x in enumerate(z)},str(out/"LOGITS.safetensors"))
    report={"arm":arm,"target":target,"parent_sha":C_SHA,"tile":64,"short_max_abs":short,
            "peak_bytes":peak,"rss_before":before,"rss_after":rss(),"seconds":elapsed,
            "slot_top_ids":[int(x.argmax()) for x in z],
            "full_arc_bytes_theoretical":8*target*target*4,"tile_arc_bytes_theoretical":8*min(target,64)*target*4}
    if reference is not None:
        old=load_file(str(reference/"LOGITS.safetensors"))
        prev=json.loads((reference/"MEMORY_REPORT.json").read_text())
        assert prev["parent_sha"]==C_SHA and prev["actual"]==target and prev["arm"]=="nograd"
        report["previous_full_logits_max_abs"]=compare([old["0"],old["1"]],z)
        report["previous_full_peak_bytes"]=prev["process_peak_bytes"]
        report["previous_full_seconds"]=prev["seconds"]
    # Protect the 32 inherited TRAIN prompts under both greedy modes.
    # The candidate is not trained, and no masks or gold input are used.
    train,_,_=suite(tok)
    replay=[]
    for r in train[:32]:
        outputs={}
        for mode in ("sequential","parallel"):
            for implementation in ("full","tiled"):
                ids=[]
                while len(ids)<8 and (not ids or ids[-1]!=2):
                    a,b=call(r["p"]+ids,r["features"],implementation)
                    additions=[int(a.argmax())] if mode=="sequential" else [int(a.argmax()),int(b.argmax())]
                    for k in additions:
                        if len(ids)==8:break
                        ids.append(k)
                        if k==2:break
                outputs[mode+"_"+implementation]=ids
            assert outputs[mode+"_full"]==outputs[mode+"_tiled"],r["q"]
            assert outputs[mode+"_tiled"][-1]==2 and tok.decode(outputs[mode+"_tiled"],skip_special_tokens=True).strip()==r["answer"],r["q"]
        replay.append({"q":r["q"],"ids":outputs})
    assert all(p._version==versions[i] for i,p in params.items())
    report.update({"replay32_exact_both_modes":True,"weights_unchanged":True,"training_steps":0,"candidate_accepted":False,
        "limitations":"Same V009c, old tokenizer, full-prefix two-slot math. Tiled inference only, all keys retained, not a new learned graph. Reference prior job HWM includes grad warmup; separate fresh full arm more directly comparable. Peak measured before replay. Not J7 616 or full native runtime certification."})
    (out/"REPLAY.json").write_text(json.dumps(replay,ensure_ascii=False))
    (out/"NRA_RUNTIME_REPORT.json").write_text(json.dumps(report,indent=2))
    print("NRA_RUNTIME",json.dumps(report),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for n in ("g05","f08","parent","c","out"):p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--target",type=int,required=True)
    p.add_argument("--arm",choices=("full","tiled"),required=True)
    p.add_argument("--reference",type=Path)
    a=p.parse_args();run(a.g05,a.f08,a.parent,a.c,a.out,a.target,a.arm,a.reference)
