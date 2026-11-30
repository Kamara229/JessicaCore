"""Native text-to-text ABI, offline extraction of actual causal TRAIN features."""
import json,struct,subprocess,time,os
from pathlib import Path
import numpy as np

def build(out,batch=False,context=256,prefix_cache=False,full_cache=False,role_contrast=False,independent_roles=False):
    assert not (role_contrast and independent_roles)
    assert 256<=context<=8192
    assert not full_cache or prefix_cache
    root=Path(__file__).parent;exe=out/("native_text_full_cache" if full_cache else "native_text_cached" if prefix_cache else "native_text_batch" if batch else "native_text")
    if role_contrast:exe=exe.with_name(exe.name+"_a9")
    if independent_roles:exe=exe.with_name(exe.name+"_a910")
    names=("native_text_main.c","native_architecture.c","native_core.c","native_bank.c","packed_kernel.c",
      "native_tunnel.c","native_adapters.c","native_legacy.c","native_nra_project.c","native_nra_graph.c",
      "native_nra_structured.c","native_npa.c","native_nra_joint.c","native_nra_onpath.c","native_vocab.c",
      "native_language_head.c","native_copy_head.c","native_tokenizer.c","native_prefix_cache.c","native_upper_cache.c")
    if role_contrast:names+=("native_a9_role_contrast.c",)
    if independent_roles:names+=("native_a910_independent_roles.c",)
    subprocess.run(["cc","-O3","-march=native","-ffp-contract=off","-fopenmp",*(["-DC3_BATCH"] if batch else []),*(["-DC3_PREFIX_CACHE"] if prefix_cache else []),*(["-DC3_FULL_CACHE"] if full_cache else []),f"-DC3_CONTEXT={context}",*(["-DCALIBRI_A9_ROLE_CONTRAST"] if role_contrast else []),*(["-DCALIBRI_A910_INDEPENDENT_ROLES"] if independent_roles else []),
        *[str(root/n) for n in names],"-lm","-lpcre2-8","-lz","-o",str(exe)],check=True)
    return exe

class TextRuntime:
    def __init__(self,exe,plans,out,extra_env=None):
        self.exe=exe;self.plans=plans;self.out=out;self.extra_env=extra_env
    def call(self,name,tokenizer,recipe,learned,command,request,response,copy=None):
        args=[self.exe,*self.plans,tokenizer,recipe,learned,command,request,response]
        if copy is not None:args.append(copy)
        start=time.perf_counter()
        p=subprocess.run([str(x.resolve()) if isinstance(x,Path) else x for x in args],
             check=True,capture_output=True,text=True,env=None if self.extra_env is None else {**os.environ,**self.extra_env})
        stats=json.loads(p.stdout.split("NATIVE_TEXT ",1)[1])
        stats["seconds"]=time.perf_counter()-start
        if "C3_EARLY_REPLAY " in p.stdout:stats["early_replayed"]=int(p.stdout.split("C3_EARLY_REPLAY ",1)[1].splitlines()[0])
        if "NATIVE_PREFIX " in p.stdout:stats["prefix_cache"]=json.loads(p.stdout.split("NATIVE_PREFIX ",1)[1].splitlines()[0])
        if "NATIVE_UPPER " in p.stdout:stats["upper_cache"]=json.loads(p.stdout.split("NATIVE_UPPER ",1)[1].splitlines()[0])
        assert stats["used_matrices"]==409 if "used_matrices" in stats else True
        assert stats["model_loads"]==stats["tokenizer_loads"]==1
        print("NATIVE_TEXT_RUN",name,json.dumps(stats),flush=True)
        return stats
    def generate(self,name,rows,tokenizer,recipe,learned,hf,backend,mode,copy=None,adaptive_margin=None):
        req=self.out/(name+"_req.bin");dest=self.out/(name+"_res.bin")
        with req.open("wb") as f:
            f.write(struct.pack("<I",len(rows)))
            if adaptive_margin is not None:
                assert mode=="adaptive" and np.isfinite(adaptive_margin) and adaptive_margin>=0
                f.write(struct.pack("<f",adaptive_margin))
            for r in rows:
                b=r["q"].encode();f.write(struct.pack("<III",len(b),r["cap"],int(mode in ("parallel","adaptive")))+b)
        stats=self.call(name,tokenizer,recipe,learned,"adaptive" if adaptive_margin is not None else "text",req,dest,copy)
        data=dest.read_bytes();off=0
        def u32():
            nonlocal off
            k=struct.unpack_from("<I",data,off)[0];off+=4;return k
        def ids(n):
            nonlocal off
            v=list(struct.unpack_from("<"+"I"*n,data,off));off+=4*n;return v
        assert u32()==len(rows)
        result=[]
        for r in rows:
            p=ids(u32());n,calls,nbytes=u32(),u32(),u32();g=ids(n)
            answer=data[off:off+nbytes].decode("utf8",errors="replace");off+=nbytes
            chat=hf.apply_chat_template([{"role":"user","content":r["q"]}],tokenize=False,add_generation_prompt=True)
            assert p==backend.encode(chat,add_special_tokens=False).ids
            assert answer==backend.decode(g,skip_special_tokens=True)
            assert 1<=n<=r["cap"] and 2 not in g[:-1] and (n==r["cap"] or g[-1]==2)
            if mode=="adaptive":assert (n+1)//2<=calls<=n
            else:assert calls==(n if mode=="sequential" else (n+1)//2)
            result.append({"id":r["id"],"split":r["split"],"task":r["task"],"q":r["q"],
                 "expected":r["answer"],"answer":answer.strip(),"ids":g,"prefix_tokens":len(p),
                 "calls":calls,"EOS":g[-1]==2,"exact_EOS":g[-1]==2 and answer.strip()==r["answer"]})
        assert off==len(data) and stats["core_forwards"]==sum(r["calls"] for r in result)
        req.unlink();dest.unlink()
        return result,stats
    def features(self,prefixes,tokenizer,recipe,vocab):
        req=self.out/"TRAIN_PREFIXES.bin";dest=self.out/"TRAIN_FEATURES.bin"
        with req.open("wb") as f:
            f.write(struct.pack("<I",len(prefixes)))
            for p in prefixes:f.write(struct.pack("<"+"I"*(len(p)+1),len(p),*p))
        stats=self.call("TRAIN_features",tokenizer,recipe,"-","features",req,dest)
        assert stats["core_forwards"]==len(prefixes) and stats["vocab"]==vocab
        with dest.open("rb") as f:assert struct.unpack("<I",f.read(4))[0]==len(prefixes)
        assert dest.stat().st_size==4+len(prefixes)*(640+2*vocab)*4
        data=np.memmap(dest,mode="r",dtype="<f4",offset=4,shape=(len(prefixes),640+2*vocab))
        req.unlink()
        return data,dest,stats

    def context_features(self,prefixes,tokenizer,recipe,vocab):
        req=self.out/"TRAIN_CONTEXT_PREFIXES.bin";dest=self.out/"TRAIN_CONTEXT.bin"
        with req.open("wb") as f:
            f.write(struct.pack("<I",len(prefixes)))
            for p in prefixes:f.write(struct.pack("<"+"I"*(len(p)+1),len(p),*p))
        stats=self.call("TRAIN_context",tokenizer,recipe,"-","context",req,dest)
        assert stats["core_forwards"]==len(prefixes) and stats["vocab"]==vocab
        with dest.open("rb") as f:assert struct.unpack("<I",f.read(4))[0]==len(prefixes)
        data=np.memmap(dest,mode="r",dtype="<f4",offset=4)
        base=[];context=[];off=0
        for p in prefixes:
            n=640+2*vocab;base.append(data[off:off+n]);off+=n
            context.append(data[off:off+len(p)*320].reshape(len(p),320));off+=len(p)*320
        assert off==data.size
        req.unlink()
        return base,context,dest,stats
