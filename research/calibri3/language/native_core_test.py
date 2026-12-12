"""Native core bridge: compare twelve raw physical decoder layers with offline Torch math.
All inference in the standalone child uses only packed bank, norm/route plan and BPE IDs.
GT, NRA, adapters, parallel slot and learned output correction are intentionally excluded
in BOTH reference and native core; this is not a language generation or full-model gate."""
import argparse,json,hashlib,struct,subprocess,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from ..lineage import load_parent
from .baseline import apply_packet,C_SHA
from .memory_audit import inventory,prompt
from research.calibri2.fusion_growth.g30_l6_parallel_preflight import digest
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb,repeat_kv

BANK_SHA="0106b85c1d1ccf5ec55649508736e708834776cbe8e4b526238aed90a31b84b7"

def fields(layer):
    att=layer.self_attn;triple=att.first;dual=triple.first
    at=[[getattr(a,k).source for k in ("q_proj","k_proj","v_proj","o_proj")]
        for a in (dual.original,dual.secondary,triple.third,att.fourth)]
    six=layer.mlp;quint=six.first;quad=quint.first;tri=quad.first;wide=tri.first;orig=wide.first
    ff=[[getattr(orig,k+"_proj").source for k in ("gate","up","down")]]
    for mod,name in ((wide,"second"),(tri,"third"),(quad,"fourth"),(quint,"fifth"),(six,"sixth")):
        ff.append([getattr(mod,name+"_"+k) for k in ("gate","up","down")])
    assert all([s.shape for s in a]==[(320,320),(64,320),(64,320),(320,320)] for a in at)
    assert all([s.shape for s in a]==[(1536,320),(1536,320),(320,1536)] for a in ff)
    return at,ff

def linear(x,s):
    c,a=s.fields()
    w=c[s.codes].reshape(s.shape)*a[:,None]
    return F.linear(x,w)

def norm(x,w,eps):
    return x*torch.rsqrt(x.square().mean(-1,keepdim=True)+eps)*w

@torch.no_grad()
def ref_core(model,p,parts,eps,after_layer=None):
    e=model.model.embed_tokens.source
    c,a=e.fields();codes=e.codes.reshape(e.shape[0],e.shape[1]//8)
    ids=torch.tensor(p,dtype=torch.long)
    h=c[codes[ids]].reshape(1,len(p),320)*a[ids][None,:,None]
    t=len(p);pos=torch.arange(t).unsqueeze(0)
    cos,sin=model.model.rotary_emb(h,pos)
    mask=torch.triu(torch.full((t,t),float("-inf")),diagonal=1)
    states=[h.clone()]
    for i,(layer,(at,ff)) in enumerate(zip(model.model.layers,parts)):
        x=norm(h,layer.input_layernorm.weight,eps)
        def att(a):
            q=linear(x,a[0]).reshape(1,t,5,64).transpose(1,2)
            k=linear(x,a[1]).reshape(1,t,1,64).transpose(1,2)
            v=linear(x,a[2]).reshape(1,t,1,64).transpose(1,2)
            q,k=apply_rotary_pos_emb(q,k,cos,sin)
            k=repeat_kv(k,5);v=repeat_kv(v,5)
            z=((q@k.transpose(-1,-2))/8+mask).softmax(-1)@v
            return linear(z.transpose(1,2).contiguous().reshape(1,t,320),a[3])
        aa,bb,cc,dd=[att(a) for a in at]
        h=h+.25*((aa+dd)+(bb+cc))
        x=norm(h,layer.post_attention_layernorm.weight,eps)
        a,b,c,d,e1,f=[linear(F.silu(linear(x,g))*linear(x,u),d) for g,u,d in ff]
        h=h+(.25*(a+f)+.25*b+.125*c+.0625*(d+e1))
        if after_layer is not None:h=after_layer(i,h)
        states.append(h.clone())
    logits=linear(norm(h[:,-1],model.model.norm.weight,eps),e)
    return [s.reshape(-1).numpy() for s in states]+[logits.reshape(-1).numpy()]

@torch.no_grad()
def run(g05,f08,parent,c,bank,out,target,gt=False,adapters=False,legacy=False):
    torch.set_num_threads(2);torch.manual_seed(20270208)
    out.mkdir(parents=True,exist_ok=False)
    restored,l6,slot,balance,tok,raw,bpp=load_parent(g05,f08,parent)
    st=restored[0];model=st[0];packet=(c/"v009_candidate.safetensors").read_bytes()
    assert digest(packet)==C_SHA;apply_packet(st,l6,slot,balance,packet)
    inv,params,sources=inventory(restored,(l6,slot,balance));versions={i:p._version for i,p in params.items()}
    assert len(sources)==409
    manifest=json.loads((bank/"MATRIX_MANIFEST.json").read_text())
    path=bank/"V009C_MATRIX_BANK.c3pk"
    assert hashlib.sha256(path.read_bytes()).hexdigest()==manifest["package_sha"]==BANK_SHA
    assert manifest["parent_sha"]==C_SHA
    names={}
    for name,m in model.named_modules(remove_duplicate=False):names.setdefault(id(m),[]).append(name)
    for i,(s,m) in enumerate(zip(sources,manifest["matrices"])):
        assert m["id"]==i and m["shape"]==list(s.shape) and m["module_paths"]==names.get(id(s),[])
    lookup={id(s):i for i,s in enumerate(sources)}
    cfg=model.config
    assert cfg.hidden_size==320 and cfg.num_attention_heads==5 and cfg.num_key_value_heads==1
    assert cfg.rope_theta==100000 and cfg.rope_scaling is None and cfg.hidden_act=="silu"
    eps=cfg.rms_norm_eps
    emb=model.model.embed_tokens.source
    assert emb is model.lm_head.source and emb.shape==(49152,320)
    parts=[fields(l) for l in model.model.layers]
    used={id(emb)}
    plan=out/"CORE_PLAN.bin"
    with plan.open("wb") as f:
        f.write(struct.pack("<Iff",lookup[id(emb)],eps,cfg.rope_theta))
        for l,(at,ff) in zip(model.model.layers,parts):
            all_s=[s for group in at+ff for s in group]
            assert len(all_s)==34
            used.update(id(s) for s in all_s)
            f.write(struct.pack("<34I",*[lookup[id(s)] for s in all_s]))
            for w in (l.input_layernorm.weight,l.post_attention_layernorm.weight):
                f.write(w.detach().numpy().astype("<f4").tobytes())
        f.write(model.model.norm.weight.detach().numpy().astype("<f4").tobytes())
    assert len(used)==409
    q,p=prompt(tok,target);assert len(p)==target
    input_path=out/"INPUT_IDS.bin";input_path.write_bytes(struct.pack("<"+"I"*(len(p)+1),len(p),*p))
    reference=ref_core(model,p,parts,eps)
    assert not adapters or gt
    assert not legacy or (gt and adapters)
    gt_fields={};extra_sources=[];extra_args=[];extra_flags=[]
    legacy_fields={};donors={}
    if legacy:
        from .native_legacy_export import export_legacy
        legacy_path=out/'LEGACY_PLAN.bin'
        donors,legacy_fields=export_legacy(st,legacy_path)
    if gt:
        full=st[3]
        assert (full.width,full.depth,full.rank)==(320,12,32)
        weights=(full.encoder,full.decoder,full.gates,full.mix_logits)
        assert [tuple(w.shape) for w in weights]==[(32,320),(320,32),(12,),(12,)]
        # Exact restored values, not additional rounding. Compact serialization later.
        gt_path=out/"GT_PLAN.bin"
        gt_path.write_bytes(b"".join(w.detach().cpu().numpy().astype("<f4").tobytes() for w in weights))
        assert gt_path.stat().st_size==4*(2*32*320+24)
        def after(i,h):
            if legacy and i in donors:h=h+donors[i](h)
            h=full._layer_hook(i)(None,None,h)
            if legacy:h=expansion._layer_hook(i)(None,None,h)
            if adapters and i==5:h=h+balance.bounded(h,l6(h)-h,0)
            return h
        full._begin(None,None)
        expansion=st[4];bridge=st[2]
        from contextlib import nullcontext
        from research.calibri2.fusion_growth.f21_native_cpu_integration import prompt_features
        with full.scope(True),(bridge.prompt_scope('S93',prompt_features(tok,q)) if legacy else nullcontext()):
            if legacy:
                expansion._begin(None,None);expansion._active=True
            try:
                extended=ref_core(model,p,parts,eps,after)
                full._end(None,None,extended[-1])
                assert full.last_forward_coverage==tuple(range(12))
                if legacy:assert expansion._visited==list(range(12))
            finally:
                full._carry=None
                if legacy:
                    expansion._active=False;expansion._visited=[]
        gt_fields={"tunnel_rank":32,"tunnel_coverage":list(full.last_forward_coverage),
                   "tunnel_plan_bytes":gt_path.stat().st_size,
                   "tunnel_carry_bytes":target*32*4,
                   "nonzero_gates":int(full.gates.count_nonzero()),
                   "max_logit_effect_vs_core_only":float(np.max(np.abs(reference[-1]-extended[-1])))}
        assert gt_fields["nonzero_gates"]>0 and gt_fields["max_logit_effect_vs_core_only"]>0
        reference=extended
        extra_sources=["native_tunnel.c"];extra_flags=["-DC3_GT"];extra_args=[gt_path]
    if adapters:
        from research.calibri2.fusion_growth.f06_integrated_recovery import scoped_reduced_native_head_gain
        head=st[5].language_head
        weights=(l6.down.weight,l6.up.weight,slot.down.weight,slot.up.weight,
                 head.down.weight,head.up.weight,head.output_bias,balance.logits[:1])
        assert [tuple(w.shape) for w in weights]==[(8,320),(320,8),(8,320),(320,8),(4,320),(49152,4),(49152,),(1,)]
        ad_path=out/"ADAPTER_PLAN.bin"
        with ad_path.open("wb") as f:
            for w in weights:
                v=w.detach().cpu()
                half=v.half()
                assert torch.equal(half.float(),v.float()),"FP16 export must be lossless"
                f.write(half.numpy().astype("<f2").tobytes())
        h=torch.from_numpy(reference[-2]).reshape(1,target,320)
        last=norm(h[:,-1:],model.model.norm.weight,eps)
        with scoped_reduced_native_head_gain(head):
            first=linear(last,emb)+head(last)
            second=slot(last)
            z2=linear(second,emb)+head(second)
        reference[-1]=first.reshape(-1).numpy()
        reference.append(z2.reshape(-1).numpy())
        gt_fields["adapter_plan_bytes"]=ad_path.stat().st_size
        gt_fields["parallel_slots"]=2
        extra_sources.append("native_adapters.c");extra_flags.append("-DC3_ADAPTERS");extra_args.append(ad_path)
    if legacy:
        gt_fields.update(legacy_fields)
        extra_sources.append("native_legacy.c");extra_flags.append("-DC3_LEGACY");extra_args.append(legacy_path)
    root=Path(__file__).parent;exe=out/"native_core"
    subprocess.run(["cc","-O3","-march=native","-ffp-contract=off","-fopenmp",*extra_flags,
        *[str(root/n) for n in ("native_core_main.c","native_core.c","native_bank.c","packed_kernel.c",*extra_sources)],"-lm","-o",str(exe)],check=True)
    result=out/"CORE_STATES.bin"
    start=time.perf_counter()
    proc=subprocess.run([str(x.resolve()) for x in (exe,path,plan,input_path,result,*extra_args)],check=True,capture_output=True,text=True)
    elapsed=time.perf_counter()-start
    print(proc.stdout.strip(),flush=True)
    stats=json.loads(proc.stdout.split("NATIVE_CORE ",1)[1].splitlines()[0])
    if adapters:
        slot_stats=json.loads(proc.stdout.split("NATIVE_SLOT ",1)[1].splitlines()[0])
        assert slot_stats["adapter_plan_bytes"]==gt_fields["adapter_plan_bytes"]
        stats["slot2_top_id"]=slot_stats["top_id"]
    actual=np.fromfile(result,dtype="<f4");offset=0;metrics=[]
    for i,ref in enumerate(reference):
        z=actual[offset:offset+len(ref)];offset+=len(ref)
        diff=(z-ref).astype(np.float64)
        metrics.append({"stage":("embedding" if i==0 else "logits" if i==13 else "slot2_logits" if i==14 else "L"+str(i)),
                        "max_abs":float(np.max(np.abs(diff))),"relative_l2":float(np.linalg.norm(diff)/max(1e-12,np.linalg.norm(ref.astype(np.float64))))})
    assert offset==len(actual)
    report={**stats,**gt_fields,"recurrent_tunnel":gt,"parent_sha":C_SHA,"bank_sha":BANK_SHA,"seconds":elapsed,"per_stage":metrics,
        "reference_top_id":int(reference[13].argmax()),"weights_unchanged":all(p._version==versions[i] for i,p in params.items()),
        "training_steps":0,"candidate_accepted":False,"limitations":"Core-only causal 12-layer forward, original 48 attention and 72 FFN banks, RMSNorm, RoPE and tied vocabulary head. No GT, NRA, L6 residual, balance hooks, language head, slot or tokenizer inside C. Actual IDs supplied; reference deliberately excludes same hooks. Not full V009c behavior or J7; state trace written only for offline verification; no incremental cache."}
    if gt:report["limitations"]="Core plus actual rank32 S126 recurrent Green Tunnel only. Other donor/route GT hooks, NRA3, L6 residual, balance, language head and slot omitted in both arms. Exact FP32 export of tunnel fields, no training or full V009c/J7 certification. External tokenizer supplies IDs; no incremental cache."
    if adapters:
        report["reference_slot2_top_id"]=int(reference[14].argmax())
        report["limitations"]="Native core + S126 recurrent GT + bounded L6 residual + learned rank4 head + rank8 slot2. Actual FP16 adapter sidecar, identical isolated reference. Other GT donor/route hooks, NRA3, its balance cap and native tokenizer absent. No full V009c or J7 certification. Two native full-vocab score vectors from one prefill, not autoregressive generation."
    if legacy:report["limitations"]="Native S93 core, original S87 donor blocks, rank32 GT, active48 S132 expansion, L6 cap, learned head and two slots. Verified zero S111 bridge, no NRA3 or its cap, native tokenizer absent. Exact FP32 legacy export of fixed/learned active fields increases package size; final bpp not certified. Isolated reference, no full V009c/J7 or autoregressive generation."
    (out/"NATIVE_CORE_REPORT.json").write_text(json.dumps(report,indent=2))
    print("NATIVE_CORE_REPORT",json.dumps(report),flush=True)
    assert stats["used_matrices"]==409 and report["weights_unchanged"]
    assert max(m["relative_l2"] for m in metrics)<.002 and stats["top_id"]==report["reference_top_id"]
    if adapters:assert stats['slot2_top_id']==report['reference_slot2_top_id']
    result.unlink()

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for n in ("g05","f08","parent","c","bank","out"):p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--target",type=int,required=True)
    p.add_argument("--gt",action="store_true")
    p.add_argument("--adapters",action="store_true")
    p.add_argument("--legacy",action="store_true")
    a=p.parse_args();run(a.g05,a.f08,a.parent,a.c,a.bank,a.out,a.target,a.gt,a.adapters,a.legacy)
