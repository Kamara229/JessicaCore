"""Matched physical V009c CPU memory audit; original weights and math retained."""
import argparse,gc,hashlib,json,resource,time,threading
from collections import Counter
from pathlib import Path
import torch
from safetensors.torch import save
from ..lineage import load_parent
from .baseline import apply_packet,C_SHA
from .context_preflight import source
from .native_inference import native_no_grad
from ..weights.architecture import replace_selected
from ..training.last_head import last_position_head
from research.calibri2.fusion_growth.g30_l6_parallel_preflight import install,digest
from research.calibri2.fusion_growth.g35_full_mps_preflight import native
from research.calibri2.fusion_growth.g41_balanced_joint import balance_scope
from research.calibri2.fusion_growth.f21_native_cpu_integration import prompt_features
from v176.operators import TrainWeight,clear

def rss():
    d={}
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith(("VmRSS:","VmHWM:","RssAnon:","RssFile:")):
            k,v=line.split(":",1);d[k]=int(v.split()[0])*1024
    return d

def prompt(tok,n):
    # Avoid previous huge trial strings during binary search.
    prefix="Мама читает книгу. Папа моет машину. "
    suffix=" Напиши одно слово."
    lo,hi=0,n//max(1,len(tok.encode(prefix,add_special_tokens=False))-2)+2
    while lo<hi:
        m=(lo+hi+1)//2
        if len(source(tok,prefix*m+suffix))<=n:lo=m
        else:hi=m-1
    candidates=[prefix*lo+"а "*j+suffix for j in range(40)]
    p,q=max(((len(source(tok,q)),q) for q in candidates if len(source(tok,q))<=n),key=lambda x:x[0])
    assert n-32<=p<=n
    return q,source(tok,q)

def inventory(restored,extra):
    modules={};seen=set()
    def walk(obj):
        if id(obj) in seen:return
        seen.add(id(obj))
        if isinstance(obj,torch.nn.Module):
            for m in obj.modules():modules[id(m)]=m
        elif isinstance(obj,dict):
            for v in obj.values():walk(v)
        elif isinstance(obj,(tuple,list)):
            for v in obj:walk(v)
    walk(restored);walk(extra)
    buckets=Counter();storage=set();params={};sources=[]
    for m in modules.values():
        if isinstance(m,TrainWeight):sources.append(m)
        for kind,iterator in (("parameter",m.named_parameters(recurse=False)),("buffer",m.named_buffers(recurse=False))):
            for name,t in iterator:
                if t is None:continue
                if kind=="parameter":params[id(t)]=t
                s=t.untyped_storage();key=(str(t.device),s.data_ptr())
                if key in storage:continue
                storage.add(key)
                tag="packed_code_expanded_"+str(t.dtype) if isinstance(m,TrainWeight) and name=="codes" else kind+"_"+str(t.dtype)
                buckets[tag]+=s.nbytes()
    return {"registered_unique_storage_bytes":sum(buckets.values()),"breakdown":dict(buckets),
            "trainweight_modules":len(sources),
            "logical_trainweight_entries":sum(s.shape[0]*s.shape[1] for s in sources),
            "dense_FP32_equivalent_bytes":4*sum(s.shape[0]*s.shape[1] for s in sources),
            "cached_dense_bytes_at_inventory":sum(s.cached.numel()*s.cached.element_size() for s in sources if s.cached is not None)},params,sources

def run(g05,f08,parent,c,out,target,arm):
    torch.set_num_threads(2);torch.manual_seed(20270208)
    out.mkdir(parents=True,exist_ok=False)
    initial_rss=rss()
    restored,l6,slot,balance,tok,raw,bpp=load_parent(g05,f08,parent)
    st=restored[0];model=st[0];sources=st[1]
    packet=(c/"v009_candidate.safetensors").read_bytes()
    assert digest(packet)==C_SHA;apply_packet(st,l6,slot,balance,packet)
    assert len(model.model.layers)==12
    inv,params,all_sources=inventory(restored,(l6,slot,balance))
    versions={i:p._version for i,p in params.items()}
    config=model.config.to_dict()
    print("MEMORY_INVENTORY",json.dumps({"import_rss":initial_rss,"loaded_rss":rss(),
          "inventory":inv,"config":{k:config.get(k) for k in ("num_attention_heads","num_key_value_heads","hidden_size","max_position_embeddings","_attn_implementation")}}),flush=True)
    chosen=[sources[f"model.layers.{i}.{k}.weight"] for i in (5,6) for k in ("self_attn.v_proj","self_attn.o_proj","mlp.down_proj")]
    def call(q,p,fn):
        f=prompt_features(tok,q)
        with install(st,6,l6),balance_scope(st,l6,balance,"balanced"),replace_selected(chosen),last_position_head(model):
            a,b=fn(st,p,f,slot)
            assert st[3].last_forward_coverage==tuple(range(12))
            assert all(x.shape==(1,49152) and torch.isfinite(x).all() for x in (a,b))
            return [x.detach().clone() for x in (a,b)]
    q,p=prompt(tok,159)
    reference=call(q,p,native);test=call(q,p,native_no_grad)
    error=max(float((a-b).abs().max()) for a,b in zip(reference,test))
    assert error<.002 and all(a.argmax()==b.argmax() for a,b in zip(reference,test)),error
    print("INFERENCE_PARITY",json.dumps({"tokens":len(p),"max_abs":error,"bit_exact":all(torch.equal(a,b) for a,b in zip(reference,test))}),flush=True)
    for s in all_sources:s.clear()
    gc.collect()
    q1,p1=prompt(tok,target)
    stage=["start"];snapshots=[];hooks=[]
    def pre(name):
        def f(m,a):stage[0]=name
        return f
    def post(name):
        def f(m,a,o):
            snapshots.append({"stage":name,**rss()})
            stage[0]=name+"_after"
        return f
    for i,layer in enumerate(model.model.layers):
        for name,m in ((f"L{i+1}",layer),(f"L{i+1}.attention",layer.self_attn),(f"L{i+1}.FFN",layer.mlp)):
            hooks.extend((m.register_forward_pre_hook(pre(name)),m.register_forward_hook(post(name))))
    hooks.extend((st[5].register_forward_pre_hook(pre("NRA3")),st[5].register_forward_hook(post("NRA3"))))
    before=rss();stop=threading.Event();peak=[before["VmRSS"],"start"];saved=Counter()
    def sample():
        while not stop.wait(.005):
            m=rss()["VmRSS"]
            if m>peak[0]:peak[:]=[m,stage[0]]
    thread=threading.Thread(target=sample,daemon=True);thread.start()
    def pack(t):
        saved[stage[0]]+=t.numel()*t.element_size()
        return t.detach()
    from contextlib import nullcontext
    start=time.perf_counter()
    try:
        with (torch.autograd.graph.saved_tensors_hooks(pack,lambda x:x) if arm=="grad_trace" else nullcontext()):
            result=call(q1,p1,native_no_grad if arm=="nograd" else native)
    finally:
        stop.set();thread.join()
        for h in hooks:h.remove()
    seconds=time.perf_counter()-start;after=rss()
    # Save both full-vocab vectors for matched independent-arm numerical comparison.
    (out/"LOGITS.safetensors").write_bytes(save({str(i):z.contiguous() for i,z in enumerate(result)}))
    for s in all_sources:s.clear()
    gc.collect()
    assert all(p._version==versions[i] for i,p in params.items())
    final=call(*prompt(tok,159),native_no_grad)
    assert all(torch.equal(a,b) for a,b in zip(test,final))
    report={"arm":arm,"target":target,"actual":len(p1),"parent_sha":C_SHA,
            "short_parity_max_abs":error,"short_argmax_equal":True,"seconds":seconds,
            "rss_before":before,"rss_after":after,"sampled_forward_peak_bytes":peak[0],
            "sampled_peak_stage":peak[1],"process_peak_bytes":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            "inventory":inv,"stage_snapshots":snapshots,"autograd_saved_logical_bytes_by_stage":dict(saved),
            "slot_top_ids":[int(x.argmax()) for x in result],
            "weights_unchanged":True,"training_steps":0,"candidate_accepted":False,
            "limitations":"Fresh process per arm/context; short grad parity warmup precedes measurement. RSS is whole process; sampled peak may miss short allocations; HWM includes load and warmup. Saved tensor trace counts save events, not simultaneous unique memory. No new tokenizer or attention implementation, no cache policy change."}
    (out/"MEMORY_REPORT.json").write_text(json.dumps(report,indent=2))
    print("MEMORY_RESULT",json.dumps({k:v for k,v in report.items() if k!="stage_snapshots"}),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for n in ("g05","f08","parent","c","out"):p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--target",type=int,required=True)
    p.add_argument("--arm",choices=("grad","nograd","grad_trace"),required=True)
    a=p.parse_args();run(a.g05,a.f08,a.parent,a.c,a.out,a.target,a.arm)
