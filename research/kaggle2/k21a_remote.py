"""Kaggle 2.1 / A01: read-only AtomicChat v5 architecture and CPU research."""
import os, time, sys, json, shutil, subprocess, hashlib, tempfile, signal, urllib.request, collections
from pathlib import Path
from math import prod
deadline=time.monotonic()+__BENCHMARK_SECONDS__
repo="AtomicChat/Qwen4-35B-A3B-GGUF"
prefix="Qwen4-35B-A3B-AD-IQ1-Quality-v5"
files=[prefix+"-00001-of-00002.gguf",prefix+"-00002-of-00002.gguf"]
r={"nonce":__PROBE_NONCE_VALUE__,"experiment":"Kaggle 2.1 A01","source":repo,"cpu_only":not any(Path("/dev").glob("nvidia[0-9]*")),"system":{},"verified":False}
def checkpoint(stage,**fields):
    print("K2_CPU_PROGRESS "+json.dumps({"stage":stage,**fields},ensure_ascii=False),flush=True)
def remaining(reserve=60):
    left=int(deadline-time.monotonic())-reserve
    if left<=0:raise TimeoutError("research budget exhausted")
    return left
def readmem():
    result={}
    for name in ("memory.max","memory.current","memory.peak","memory.events"):
        p=Path("/sys/fs/cgroup")/name
        if p.is_file():result[name]=p.read_text().strip()
    return result
proc=None;phase="preflight"
try:
    assert r["cpu_only"]
    from huggingface_hub import HfApi
    import numpy as np
    r["system"]={"tmp_free_bytes":shutil.disk_usage("/tmp").free,"memory":readmem(),"cpu_threads":len(os.sched_getaffinity(0))}
    assert r["system"]["tmp_free_bytes"]>30_000_000_000
    info=HfApi().model_info(repo,revision="91379ee79ca18743a7345f79ef40b70574eca8cb",files_metadata=True,timeout=30)
    revision=info.sha
    entries=[x for x in info.siblings if x.rfilename in files]
    assert len(entries)==2 and all(e.size and e.lfs and e.lfs.sha256 for e in entries)
    total_bytes=sum(e.size for e in entries)
    assert 20_300_000_000<total_bytes<20_500_000_000
    manifest=[dict(path=e.rfilename,bytes=e.size,sha256=e.lfs.sha256) for e in entries]
    r.update(revision=revision,manifest=manifest,total_bytes=total_bytes)
    checkpoint("k21_manifest",revision=revision,files=manifest,total_bytes=total_bytes,system=r["system"])
    with tempfile.TemporaryDirectory(prefix="kaggle21-a01-",dir="/tmp") as tmp:
        root=Path(tmp);src=root/"llama";build=root/"build";modeldir=root/"model"
        env=os.environ.copy();env.update(OMP_NUM_THREADS="4",OPENBLAS_NUM_THREADS="4",MKL_NUM_THREADS="4",CUDA_VISIBLE_DEVICES="")
        phase="build";logpath=root/"build.log"
        with logpath.open("w") as log:
            try:
                subprocess.run(["git","clone","--depth","1","--branch","b13432","https://github.com/ggml-org/llama.cpp.git",str(src)],check=True,timeout=min(180,remaining()),stdout=log,stderr=log)
                commit=subprocess.check_output(["git","-C",str(src),"rev-parse","HEAD"],text=True).strip();assert commit.startswith("3410070")
                r["llama_commit"]=commit
                subprocess.run(["cmake","-S",str(src),"-B",str(build),"-DCMAKE_BUILD_TYPE=Release","-DGGML_NATIVE=ON","-DGGML_CUDA=OFF","-DGGML_VULKAN=OFF","-DGGML_BLAS=OFF","-DLLAMA_BUILD_TESTS=OFF","-DLLAMA_BUILD_EXAMPLES=OFF","-DLLAMA_BUILD_SERVER=ON"],check=True,timeout=min(180,remaining()),stdout=log,stderr=log)
                subprocess.run(["cmake","--build",str(build),"--target","llama-server","-j","4"],check=True,timeout=min(1800,remaining(1200)),stdout=log,stderr=log)
            except Exception:
                log.flush();checkpoint("k21_build_tail",lines=logpath.read_text(errors="replace").splitlines()[-12:]);raise
        server=build/"bin"/"llama-server";assert server.is_file()
        helptext=subprocess.run([str(server),"--help"],capture_output=True,text=True,timeout=30,check=True).stdout
        checkpoint("k21_runtime",commit=commit,server_ready=True)
        phase="gguf_dependency"
        # Install only the local reader in a private directory. Do not change NumPy.
        deps=root/"reader"
        subprocess.run([sys.executable,"-m","pip","install","--quiet","--no-deps","--target",str(deps),str(src/"gguf-py")],check=True,timeout=min(120,remaining()))
        sys.path.insert(0,str(deps))
        from gguf import GGUFReader
        phase="download"
        for e in manifest:
            code="from huggingface_hub import hf_hub_download;import sys;hf_hub_download(sys.argv[1],sys.argv[2],revision=sys.argv[3],local_dir=sys.argv[4])"
            for attempt in range(3):
                try:
                    subprocess.run([sys.executable,"-c",code,repo,e["path"],revision,str(modeldir)],env=env,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,check=True,timeout=remaining(900));break
                except subprocess.CalledProcessError:
                    if attempt==2:raise
                    time.sleep(15*(attempt+1))
            p=modeldir/e["path"];assert p.stat().st_size==e["bytes"]
            with p.open("rb") as f:
                assert f.read(4)==b"GGUF";f.seek(0)
                digest=hashlib.file_digest(f,"sha256").hexdigest();assert digest==e["sha256"]
            checkpoint("k21_shard_verified",file=e["path"],bytes=e["bytes"],sha256=digest)
        phase="architecture"
        groups={};inventory=[];fields={}
        for name in files:
            reader=GGUFReader(str(modeldir/name))
            for key,field in reader.fields.items():
                if key.startswith(("qwen4","qwen4exp","general.architecture","general.file_type")):
                    try:
                        val=field.contents()
                        if isinstance(val,np.ndarray):val=val.tolist()
                        if isinstance(val,np.generic):val=val.item()
                        if isinstance(val,(str,int,float,bool,list)) and len(str(val))<2000:fields[key]=val
                    except Exception:pass
            for t in reader.tensors:
                n=prod(int(i) for i in t.shape);b=int(t.n_bytes);q=t.tensor_type.name
                group="PLE" if "per_layer_token_embd" in t.name else "MoE" if "_exps." in t.name else "other"
                rec=dict(name=t.name,shape=[int(i) for i in t.shape],parameters=n,bytes=b,quant=q,group=group,bpp=8*b/n)
                inventory.append(rec)
                item=groups.setdefault(group,dict(parameters=0,bytes=0,tensors=0,types={}))
                item["parameters"]+=n;item["bytes"]+=b;item["tensors"]+=1
                qt=item["types"].setdefault(q,[0,0,0]);qt[0]+=n;qt[1]+=b;qt[2]+=1
            del reader
        assert groups.get("PLE",{}).get("tensors",0)>0 and groups.get("MoE",{}).get("tensors",0)>0
        n=sum(x["parameters"] for x in groups.values())
        for g in groups.values():g["bpp"]=8*g["bytes"]/g["parameters"]
        r.update(groups=groups,parameters=n,effective_bpp=8*total_bytes/n,metadata=fields)
        checkpoint("k21_inventory_summary",groups=groups,parameters=n,total_bytes=total_bytes,effective_bpp=r["effective_bpp"],metadata=fields)
        for start in range(0,len(inventory),50):
            checkpoint("k21_tensor_inventory",tensors=inventory[start:start+50])
        phase="cpu_generation";logpath=root/"server.log"
        args=[str(server),"-m",str(modeldir/files[0]),"-ngl","0","-c","2048","--parallel","1","-t","4","--no-warmup","--host","127.0.0.1","--port","18089","--jinja"]
        if "--fit" in helptext:args+=["--fit","off"]
        if "--reasoning-budget" in helptext:args+=["--reasoning-budget","80"]
        try:
            with logpath.open("w") as log:
                proc=subprocess.Popen(args,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                load=time.monotonic();ready=False
                while time.monotonic()-load<600 and remaining()>30:
                    if proc.poll() is not None:break
                    try:
                        with urllib.request.urlopen("http://127.0.0.1:18089/health",timeout=3) as x:ready=x.status==200
                    except Exception:pass
                    if ready:break
                    time.sleep(3)
                assert ready,"server failed to load"
                checkpoint("k21_model_ready",load_seconds=time.monotonic()-load,memory=readmem())
                tasks=[("math","17 * 23. Give only the integer.","391"),("logic","All glims are blue. No blue object is square. Can a glim be square? Answer yes or no only.","no"),("code","Python: print(sum(range(15))). Only the integer.","105"),("ru","В записи перечислены Ростов, Казань и Омск. Какой город указан вторым? Ответь одним словом.","Казань"),("math2","Three workers each make 12 devices. Five devices are defective. How many are good? Integer only.","31"),("code2","Python: print(len(set([2,2,7,9]))). Integer only.","3"),("logic2","If A is before B and B before C, can C be before A? Answer yes or no.","no"),("ru2","Какое число следует за 999? Ответь цифрами.","1000"),("context","There are 6 red books, 8 blue books and 3 green books. How many blue books? Integer only.","8"),("ru3","Напиши кратко, почему важно проверять исходные данные.",None)]
                out=[]
                for name,prompt,expected in tasks:
                    if remaining()<90:break
                    payload={"messages":[{"role":"user","content":prompt}],"temperature":0,"seed":12345,"max_tokens":160,"stream":False,"chat_template_kwargs":{"enable_thinking":False}}
                    start=time.monotonic()
                    try:
                        req=urllib.request.Request("http://127.0.0.1:18089/v1/chat/completions",data=json.dumps(payload).encode(),headers={"Content-Type":"application/json"})
                        with urllib.request.urlopen(req,timeout=min(300,remaining())) as resp:data=json.load(resp)
                        choice=data["choices"][0];answer=choice["message"].get("content") or "";tokens=data.get("usage",{}).get("completion_tokens",0);elapsed=time.monotonic()-start
                        rec=dict(id=name,expected=expected,answer=answer,complete=choice.get("finish_reason")=="stop" and bool(answer.strip()),correct=answer.strip(" .!?\\n\\t").casefold()==expected.casefold() if expected else None,tokens=tokens,seconds=elapsed,tokens_per_second=tokens/max(elapsed,.001))
                    except Exception as e:rec=dict(id=name,error=type(e).__name__,complete=False,correct=False)
                    out.append(rec);checkpoint("k21_generation",**rec)
                r["generation"]=out;r["memory_after"]=readmem()
                r["verified"]=len(out)>0 and any(x.get("complete") for x in out)
                checkpoint("k21_generation_summary",attempted=len(out),complete=sum(x.get("complete",False) for x in out),correct=sum(x.get("correct") is True for x in out),objective=sum(x.get("expected") is not None for x in out),memory=r["memory_after"],verified=r["verified"])
        finally:
            if proc and proc.poll() is None:
                os.killpg(proc.pid,signal.SIGTERM)
                try:proc.wait(timeout=15)
                except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait(timeout=10)
            if logpath.is_file():checkpoint("k21_runtime_tail",lines=logpath.read_text(errors="replace").splitlines()[-15:])
except Exception as e:
    import traceback
    r["error"]={"phase":phase,"type":type(e).__name__,"message":str(e)[:800],"traceback":traceback.format_exc(limit=5)}
    checkpoint("k21_error",**r["error"])
