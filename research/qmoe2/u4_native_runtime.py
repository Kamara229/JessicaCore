"""N1: standalone packed QMoE2 runtime and isolated FP32 reference audit.
No original HF weights required in native mode. No full decoded 2D weights in native mode.
FP32 activations, sums and norms; BF16 tied vocabulary and selected escape groups.
"""
import argparse, ctypes as C, hashlib, json, os, re, resource, shutil, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM, GenerationConfig
from transformers.cache_utils import DynamicCache

MODEL="HuggingFaceTB/SmolLM2-135M-Instruct"
REV="02e84e7cc564d9c3ca090f978a4da4698ccaac29"
SOURCE=16677345394
torch.set_num_threads(2)
torch.manual_seed(0)
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):h.update(b)
    return h.hexdigest()
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2))
def rss():
    return {"peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "rss_kib":int(next(l.split()[1] for l in Path("/proc/self/status").read_text().splitlines() if l.startswith("VmRSS:")))}
def export(src,bundle,out):
    r=json.loads((src/"report.json").read_text())
    assert r["complete"] and r["chunk"]==4 and len(r["manifest"])==30 and r["parameters_unique"]==134515008
    assert r["effective_mixed_weight_bytes"]==162023108 and r["revision"]==REV
    bundle.mkdir(parents=True,exist_ok=False)
    m=r["manifest"]
    for l in m:
        p=src/l["file"];assert sha(p)==l["sha256"] and p.stat().st_size==l["bytes"]
        shutil.copyfile(p,bundle/p.name)
    # Export only untouched BF16 tensors. This is the one-time build, not runtime.
    model=AutoModelForCausalLM.from_pretrained(MODEL,revision=REV,torch_dtype=torch.bfloat16)
    assert model.model.embed_tokens.weight.data_ptr()==model.lm_head.weight.data_ptr()
    packed={f'model.layers.{l["layer"]-1}.{name}' for l in m for name in l["tensors"]}
    assert len(packed)==210
    side={}
    for name,p in model.named_parameters():
        if name in packed:continue
        assert p.dtype==torch.bfloat16
        side[name]=p.detach().contiguous().view(torch.uint16).numpy()
    assert sum(a.nbytes for a in side.values())+sum(l["dense_bytes"] for l in m)==2*134515008
    assert len([a for a in side.values() if a.ndim==2])==1
    np.savez(bundle/"side_bf16.npz",**side)
    model.config.save_pretrained(bundle)
    model.generation_config.save_pretrained(bundle)
    AutoTokenizer.from_pretrained(MODEL,revision=REV).save_pretrained(bundle)
    for name in ["n1_packed_kernel.c","n1_native_runtime.py"]:
        shutil.copyfile(Path(__file__).parent/name,bundle/name)
    meta={"format":"QMOE2-N1","model":MODEL,"revision":REV,"source_artifact":SOURCE,"parameters_unique":134515008,"layers":m,
          "source_effective_bytes":r["effective_mixed_weight_bytes"],"source_layer_sha256":r["final_layer_sha256"],"side_names":list(side),"side_raw_bytes":sum(a.nbytes for a in side.values()),
          "files":{p.name:sha(p) for p in bundle.iterdir() if p.is_file()}}
    dump(bundle/"manifest.json",meta)
    out.mkdir(exist_ok=True,parents=True)
    dump(out/"source_generation.json",r["final_generation"])
    print("EXPORTED",json.dumps({"packed_matrices":len(packed),"side_bytes":meta["side_raw_bytes"],"bundle_bytes":sum(p.stat().st_size for p in bundle.iterdir() if p.is_file())}),flush=True)

def arr(z,k,dtype):
    a=np.ascontiguousarray(z[k])
    assert a.dtype==np.dtype(dtype),(k,a.dtype,dtype)
    return a
def indexmap(n,high):
    assert high.ndim==1 and np.all(high>=0) and np.all(high<n) and len(np.unique(high))==len(high)
    mask=np.ones(n,dtype=bool);mask[high]=False
    mp=np.empty(n,np.int32);mp[mask]=np.arange(mask.sum(),dtype=np.int32);mp[high]=-np.arange(1,len(high)+1,dtype=np.int32)
    return mp
class Handle:
    def __init__(self,z,name,m,bits):
        self.rows,self.cols=m["shape"];self.g=m["group"];assert self.cols%self.g==0
        self.n=self.rows*self.cols//self.g
        self.sc=arr(z,name+".scale",np.float16).reshape(-1).view(np.uint16)
        self.hi=np.empty(0,np.uint8);self.mp=None
        if m.get("format")=="int4_int6_fp16":
            self.mode=46
            self.lo=arr(z,name+".packed",np.uint8).reshape(-1)
            h=np.flatnonzero(np.unpackbits(arr(z,name+".high_mask",np.uint8),bitorder="little")[:self.n]).astype(np.int32) if name+".high_mask" in z else arr(z,name+".high_idx",np.int32).reshape(-1)
            self.hi=arr(z,name+".high_packed",np.uint8).reshape(-1)
            self.mp=indexmap(self.n,h)
            assert self.hi.size==len(h)*self.g*3//4 and self.lo.size==(self.n-len(h))*self.g//2 and self.sc.size==self.n
            if len(h)==0:self.mode=4;self.mp=None
        elif m.get("format")=="int6_int8_fp16":
            self.mode=68
            self.lo=arr(z,name+".packed",np.uint8).reshape(-1)
            h=np.flatnonzero(np.unpackbits(arr(z,name+".high_mask",np.uint8),bitorder="little")[:self.n]).astype(np.int32) if name+".high_mask" in z else arr(z,name+".high_idx",np.int32).reshape(-1)
            self.hi=arr(z,name+".high_q",np.int8).reshape(-1).view(np.uint8)
            self.mp=indexmap(self.n,h)
            assert self.hi.size==len(h)*self.g and self.lo.size==(self.n-len(h))*self.g*3//4 and self.sc.size==self.n
            if len(h)==0:self.mode=6;self.mp=None
        elif m.get("format")=="int8_fp16_sparse_bf16":
            self.mode=16
            self.lo=arr(z,name+".q",np.int8).reshape(-1).view(np.uint8)
            h=arr(z,name+".escape_idx",np.int32).reshape(-1)
            self.hi=arr(z,name+".escape_bf16",np.uint16).reshape(-1)
            self.mp=indexmap(self.n,h)
            assert self.hi.size==len(h)*self.g and self.lo.size==(self.n-len(h))*self.g and self.sc.size==self.n-len(h)
            if len(h)==0:self.mode=8;self.mp=None
        else:
            bits=m.get("native_bits",bits)
            assert bits in (4,6,8);self.mode=bits
            self.lo=arr(z,name+(".packed" if bits in (4,6) else ".q"),np.uint8 if bits in (4,6) else np.int8).reshape(-1).view(np.uint8)
            assert self.lo.size==self.n*self.g*bits//8 and self.sc.size==self.n
        assert np.all(np.isfinite(self.sc.view(np.float16))) and np.all(self.sc.view(np.float16)>0)
    def resident_bytes(self):
        return sum(a.nbytes for a in (self.lo,self.hi,self.sc,self.mp) if a is not None)

def ptr(a):return C.c_void_p(a.ctypes.data) if a is not None else C.c_void_p()
class Kernel:
    def __init__(self,lib):
        self.lib=C.CDLL(str(lib.resolve()))
        P=C.c_void_p;S=C.c_size_t
        self.mm=self.lib.qmoe_mm;self.mm.argtypes=[P,P,P,P,P,P,S,S,S,S,C.c_int];self.mm.restype=C.c_int
        self.bf=self.lib.qmoe_bf16;self.bf.argtypes=[P,P,P,S,S,S];self.bf.restype=C.c_int
        self.calls={};self.head_calls=0
class PackedLinear(nn.Module):
    def __init__(self,h,k):
        super().__init__();self.h=h;self.k=k
        self.in_features=h.cols;self.out_features=h.rows
    def forward(self,x):
        h=self.h;assert x.device.type=="cpu" and x.dtype==torch.float32 and x.shape[-1]==h.cols
        a=x.detach().contiguous().numpy().reshape(-1,h.cols);y=np.empty((len(a),h.rows),np.float32)
        rc=self.k.mm(ptr(a),ptr(y),ptr(h.lo),ptr(h.hi),ptr(h.sc),ptr(h.mp),len(a),h.rows,h.cols,h.g,h.mode)
        if rc:raise RuntimeError(f"packed kernel status {rc}")
        self.k.calls[h.mode]=self.k.calls.get(h.mode,0)+1
        return torch.from_numpy(y).reshape(*x.shape[:-1],h.rows)
class GatherEmbedding(nn.Module):
    def __init__(self,w):
        super().__init__();self.register_buffer("weight",w)
        self.num_embeddings,self.embedding_dim=w.shape
    def forward(self,ids):return self.weight[ids].float()
class BFHead(nn.Module):
    def __init__(self,w,k):
        super().__init__();self.register_buffer("weight",w);self.k=k
    def forward(self,x):
        w=self.weight;rows,cols=w.shape
        a=x.detach().contiguous().numpy().reshape(-1,cols);y=np.empty((len(a),rows),np.float32)
        rc=self.k.bf(ptr(a),ptr(y),ptr(w.view(torch.uint16).numpy()),len(a),rows,cols)
        if rc:raise RuntimeError(f"BF16 head kernel status {rc}")
        self.k.head_calls+=1
        return torch.from_numpy(y).reshape(*x.shape[:-1],rows)
def unpack6(a):
    p=a.reshape(-1,3).astype(np.uint32)
    u=p[:,0]|(p[:,1]<<8)|(p[:,2]<<16)
    return (np.stack([(u>>k)&63 for k in (0,6,12,18)],axis=1).astype(np.int16)-31).astype(np.int8).reshape(-1)
def unpack4(a):
    p=a.reshape(-1)
    return (np.stack([p&15,p>>4],axis=1).astype(np.int16)-7).astype(np.int8).reshape(-1)
def dense_reference(h):
    # Explicitly forbidden in native execution; reference process ONLY.
    if h.mode==4:q=unpack4(h.lo).reshape(h.n,h.g).astype(np.float32)
    elif h.mode==6:q=unpack6(h.lo).reshape(h.n,h.g).astype(np.float32)
    elif h.mode==8:q=h.lo.view(np.int8).reshape(h.n,h.g).astype(np.float32)
    else:
        mask=h.mp>=0;q=np.empty((h.n,h.g),np.float32)
        if h.mode==16:
            q[mask]=h.lo.view(np.int8).reshape(-1,h.g).astype(np.float32)*h.sc.view(np.float16).astype(np.float32)[:,None]
            q[~mask]=torch.from_numpy(h.hi.copy()).view(torch.bfloat16).float().numpy().reshape(-1,h.g)
            return torch.from_numpy(q.reshape(h.rows,h.cols))
        if h.mode==46:
            q[mask]=unpack4(h.lo).reshape(-1,h.g)
            q[~mask]=unpack6(h.hi).reshape(-1,h.g)
        else:
            q[mask]=unpack6(h.lo).reshape(-1,h.g)
            q[~mask]=h.hi.view(np.int8).reshape(-1,h.g)
    q*=h.sc.view(np.float16).astype(np.float32)[:,None]
    return torch.from_numpy(q.reshape(h.rows,h.cols))

# Shared codebook-packed vocabulary: selected rows decoded for input only;
# output projection reads packed indices directly in C.
class VocabHandle:
    def __init__(self,z,m):
        self.rows,self.cols=m["shape"];self.g=m["group"];self.bits=m["bits"]
        self.ng=self.cols//self.g;self.gb=self.g*self.bits//8
        self.codes=np.ascontiguousarray(z["packed"],dtype=np.uint8).reshape(self.rows,self.ng,self.gb)
        self.sc=np.ascontiguousarray(z["scale"],dtype=np.float16).reshape(self.rows,self.ng)
        self.levels=np.ascontiguousarray(z["levels"],dtype=np.float16).astype(np.float32)
        assert self.cols%self.g==0 and self.g*self.bits%8==0 and len(self.levels)==2**self.bits
        assert np.isfinite(self.sc).all() and (self.sc>0).all() and np.isfinite(self.levels).all()
    def gather(self,ids):
        p=self.codes[ids]
        b=np.unpackbits(p,axis=-1,bitorder="little").reshape(*p.shape[:-1],self.g,self.bits)
        q=(b.astype(np.uint16)*(1<<np.arange(self.bits,dtype=np.uint16))).sum(-1)
        w=self.levels[q]*self.sc[ids].astype(np.float32)[...,None]
        return torch.from_numpy(w.reshape(*ids.shape,self.cols))
    def dense(self):
        return torch.cat([self.gather(np.arange(i,min(i+512,self.rows))) for i in range(0,self.rows,512)])
class CBEmbedding(nn.Module):
    def __init__(self,h):
        super().__init__();self.h=h;self.num_embeddings=h.rows;self.embedding_dim=h.cols
    def forward(self,ids):return self.h.gather(ids.detach().cpu().numpy())
class CBHead(nn.Module):
    def __init__(self,h,k):
        super().__init__();self.h=h;self.k=k
        P=C.c_void_p;S=C.c_size_t
        self.mm=k.lib.qmoe_cb_head
        self.mm.argtypes=[P,P,P,P,P,S,S,S,S,C.c_int];self.mm.restype=C.c_int
    def forward(self,x):
        h=self.h;a=x.detach().contiguous().numpy().reshape(-1,h.cols);y=np.empty((len(a),h.rows),np.float32)
        rc=self.mm(ptr(a),ptr(y),ptr(h.codes),ptr(h.sc.view(np.uint16)),ptr(h.levels),len(a),h.rows,h.cols,h.g,h.bits)
        if rc:raise RuntimeError(f"codebook head kernel status {rc}")
        self.k.head_calls+=1
        return torch.from_numpy(y).reshape(*x.shape[:-1],h.rows)

def load(bundle,lib,native):
    m=json.loads((bundle/"manifest.json").read_text())
    assert m["format"]=="QMOE2-N1" and m["source_artifact"]==SOURCE
    for name,h in m["files"].items():assert sha(bundle/name)==h
    config=AutoConfig.from_pretrained(bundle,local_files_only=True)
    # No pretrained or initialized dense matrix allocation: construct on meta.
    with torch.device("meta"):model=AutoModelForCausalLM.from_config(config)
    k=Kernel(lib) if native else None
    handles=[]
    for l in m["layers"]:
        layer=model.model.layers[l["layer"]-1]
        with np.load(bundle/l["file"],allow_pickle=False) as z:
            for name,t in l["tensors"].items():
                h=Handle(z,name,t,l["bits"])
                path=name.rsplit(".",1)[0];old=layer.get_submodule(path)
                assert tuple(old.weight.shape)==(h.rows,h.cols) and old.bias is None
                if native:
                    new=PackedLinear(h,k);handles.append(h)
                else:
                    new=nn.Linear(h.cols,h.rows,bias=False,device="meta")
                    new.weight=nn.Parameter(dense_reference(h),requires_grad=False)
                layer.set_submodule(path,new)
    with np.load(bundle/"side_bf16.npz",allow_pickle=False) as z:
        assert set(z.files)==set(m["side_names"])
        for name in z.files:
            w=torch.from_numpy(arr(z,name,np.uint16)).view(torch.bfloat16)
            if name=="model.embed_tokens.weight":
                if native:
                    model.model.embed_tokens=GatherEmbedding(w)
                    model.lm_head=BFHead(w,k)
                    assert model.model.embed_tokens.weight.data_ptr()==model.lm_head.weight.data_ptr()
                else:
                    p=nn.Parameter(w.float(),requires_grad=False)
                    model.model.embed_tokens.weight=p;model.lm_head.weight=p
            else:
                assert w.ndim==1
                path,attr=name.rsplit(".",1)
                setattr(model.get_submodule(path),attr,nn.Parameter(w.float(),requires_grad=False))
    vocab=None
    if "packed_vocab" in m:
        with np.load(bundle/m["packed_vocab"]["file"],allow_pickle=False) as z:
            vocab=VocabHandle(z,m["packed_vocab"])
        if native:
            model.model.embed_tokens=CBEmbedding(vocab);model.lm_head=CBHead(vocab,k)
            assert model.model.embed_tokens.h is model.lm_head.h
        else:
            p=nn.Parameter(vocab.dense(),requires_grad=False)
            model.model.embed_tokens.weight=p;model.lm_head.weight=p
            assert model.model.embed_tokens.weight.data_ptr()==model.lm_head.weight.data_ptr()
    for name,mod in list(model.named_modules()):
        if hasattr(mod,"inv_freq") and isinstance(mod.inv_freq,torch.Tensor) and mod.inv_freq.is_meta:
            model.set_submodule(name,type(mod)(config=config,device="cpu"))
    assert not any(t.is_meta for t in list(model.parameters())+list(model.buffers()))
    model.eval()
    if not native:
        def digest(t):return hashlib.sha256(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
        hashes=[hashlib.sha256("".join(digest(p) for p in l.parameters()).encode()).hexdigest() for l in model.model.layers]
        assert hashes==m["source_layer_sha256"],"Reference reconstruction differs from accepted ASC checkpoint"
    if native:
        assert len(handles)==210 and not any(p.ndim==2 for p in model.parameters())
        unique={b.data_ptr():b for b in model.buffers() if b.ndim==2}
        if vocab is None:assert len(unique)==1 and next(iter(unique.values())).dtype==torch.bfloat16
        else:assert not unique
    info={"packed_matrices":len(handles),"packed_resident_bytes":sum(h.resident_bytes() for h in handles),"fp32_2d_parameters":sum(p.numel() for p in model.parameters() if p.ndim==2 and p.dtype==torch.float32),"rss_after_load":rss()}
    info["packed_vocab_shared"]=vocab is not None
    if vocab is not None:info["vocab_bits"]=vocab.bits;info["vocab_payload_bytes"]=vocab.codes.nbytes+vocab.sc.nbytes+vocab.levels.nbytes
    return model,k,info

def encode(tok,p):return tok.apply_chat_template([{"role":"user","content":p}],tokenize=True,add_generation_prompt=True,return_tensors="pt")
@torch.inference_mode()
def generate(model,ids,cap,eos):
    cache=DynamicCache();tokens=[];x=ids;t0=time.perf_counter()
    for _ in range(cap):
        h=model.model(input_ids=x,past_key_values=cache,use_cache=True,attention_mask=torch.ones((1,ids.shape[1]+len(tokens)),dtype=torch.long)).last_hidden_state
        z=model.lm_head(h[:,-1:,:]);assert torch.isfinite(z).all()
        t=int(z.argmax(-1).item());tokens.append(t)
        if t in eos:break
        x=torch.tensor([[t]],dtype=torch.long)
    return tokens,time.perf_counter()-t0
FRESH=[
 ("n1_en1","What is 6 plus 8? Answer with the number.","14"),
 ("n1_en2","Which planet do humans live on?","Earth"),
 ("n1_en3","What is the opposite of cold?","hot"),
 ("n1_en4","Explain why clean water is important in two sentences.",None),
 ("n1_en5","Write a short story about a child who finds a lost key.",None),
 ("n1_en6","Give three steps for planting a seed.",None),
 ("n1_ru1","Сколько будет 6 плюс 8?","14"),
 ("n1_ru2","Расскажи короткую историю о птице.",None)]
def run(bundle,lib,out,native):
    mode="native" if native else "reference"
    model,k,info=load(bundle,lib,native)
    tok=AutoTokenizer.from_pretrained(bundle,local_files_only=True)
    gc=GenerationConfig.from_pretrained(bundle,local_files_only=True)
    eos=gc.eos_token_id if isinstance(gc.eos_token_id,list) else [gc.eos_token_id]
    old=json.loads((out/"source_generation.json").read_text());assert len(old)==59
    prompts=[(x["id"],x["prompt"],x["expected"],32 if i<14 or x["expected"] is not None else 96 if i<27 else 128) for i,x in enumerate(old)]
    prompts.extend((i,p,e,32 if e is not None else 128) for i,p,e in FRESH)
    generate(model,encode(tok,"Say hello."),8,eos)
    results=[];logits={}
    with torch.inference_mode():
        for i,p,e,cap in prompts:
            ids=encode(tok,p);tokens,secs=generate(model,ids,cap,eos)
            ans=tok.decode(tokens,skip_special_tokens=True)
            correct=None if e is None else bool(re.search(r"(?<!\w)"+re.escape(e.casefold())+r"(?!\w)",ans.casefold()))
            row={"id":i,"answer":ans,"tokens":tokens,"correct":correct,"seconds":secs}
            results.append(row)
            print("GEN",mode,json.dumps(row,ensure_ascii=False),flush=True)
        for i,p,e,cap in prompts[-8:]:
            ids=encode(tok,p)
            h=model.model(input_ids=ids,use_cache=False).last_hidden_state
            z=model.lm_head(h).float()
            logits[i]=z.numpy().copy()
    np.savez(out/(mode+"_logits.npz"),**logits)
    info.update({"mode":mode,"rows":results,"rss_end":rss(),"kernel_calls":k.calls if k else {},"head_calls":k.head_calls if k else 0,"tokens_per_second":sum(len(r["tokens"]) for r in results)/sum(r["seconds"] for r in results)})
    dump(out/(mode+".json"),info)
    print("RUNTIME",json.dumps({a:b for a,b in info.items() if a!="rows"}),flush=True)
def compare(out,bundle):
    a=json.loads((out/"reference.json").read_text());b=json.loads((out/"native.json").read_text());old=json.loads((out/"source_generation.json").read_text())
    pairs=list(zip(a["rows"],b["rows"]));assert len(pairs)==67
    exact=[x["id"] for x,y in pairs if x["tokens"]==y["tokens"]]
    regress=[x["id"] for x,y in pairs if x["correct"] is True and y["correct"] is not True]
    historical=[x["id"] for x,y in zip(old,b["rows"]) if x["tokens"]==y["tokens"]]
    historic_reg=[x["id"] for x,y in zip(old,b["rows"]) if x["correct"] is True and y["correct"] is not True]
    metrics=[]
    with np.load(out/"reference_logits.npz") as aa,np.load(out/"native_logits.npz") as bb:
        for i in aa.files:
            x=torch.from_numpy(aa[i]);y=torch.from_numpy(bb[i]);la=x.log_softmax(-1);lb=y.log_softmax(-1)
            metrics.append({"id":i,"mean_kl":float((la.exp()*(la-lb)).sum(-1).mean()),"max_abs_logit_error":float((x-y).abs().max()),"top1_agreement":float((x.argmax(-1)==y.argmax(-1)).float().mean())})
    result={"format":"N1","native_packed_matrices":b["packed_matrices"],"native_fp32_2d_parameters":b["fp32_2d_parameters"],"kernel_calls":b["kernel_calls"],"head_calls":b["head_calls"],"exact_vs_reference":len(exact),"total":len(pairs),"nonexact_ids":[x["id"] for x,y in pairs if x["id"] not in exact],"exact_vs_previous_59":len(historical),"regressions":regress,"historic_regressions":historic_reg,"logit_metrics":metrics,"reference_tok_s":a["tokens_per_second"],"native_tok_s":b["tokens_per_second"],"reference_rss":a["rss_end"],"native_rss":b["rss_end"],"bundle_bytes":sum(p.stat().st_size for p in bundle.iterdir() if p.is_file()),"native_packed_resident_bytes":b["packed_resident_bytes"]}
    result["accepted"]=len(exact)==len(pairs) and len(historical)==59 and not regress and not historic_reg and max(x["mean_kl"] for x in metrics)<1e-5 and b["fp32_2d_parameters"]==0 and set(b["kernel_calls"])=={"6","8","16","68"}
    dump(out/"comparison.json",result);print("N1_FINAL",json.dumps(result),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("mode",choices=["export","native","reference","compare","chat"])
    p.add_argument("--source",type=Path);p.add_argument("--bundle",type=Path,required=True);p.add_argument("--out",type=Path,default=Path("n1-report"));p.add_argument("--lib",type=Path,default=Path("n1_kernel.so"));p.add_argument("--prompt");p.add_argument("--max-tokens",type=int,default=128)
    a=p.parse_args()
    if a.mode=="export":export(a.source,a.bundle,a.out)
    elif a.mode=="compare":compare(a.out,a.bundle)
    elif a.mode=="chat":
        model,k,info=load(a.bundle,a.lib,True)
        tok=AutoTokenizer.from_pretrained(a.bundle,local_files_only=True)
        gc=GenerationConfig.from_pretrained(a.bundle,local_files_only=True);eos=gc.eos_token_id if isinstance(gc.eos_token_id,list) else [gc.eos_token_id]
        tokens,secs=generate(model,encode(tok,a.prompt),a.max_tokens,eos);print(tok.decode(tokens,skip_special_tokens=True))
    else:run(a.bundle,a.lib,a.out,a.mode=="native")
