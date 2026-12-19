"""Kamara 1.0 K3-002; per-phase CPU experiment. Parent checkpoints remain immutable."""
import os,sys,time,json,re,subprocess,tempfile,shutil,hashlib,signal,urllib.request,base64,zlib,gc,random
from pathlib import Path
from collections import Counter
from math import prod
phase=__K3_PHASE__
inputs=__K3_INPUTS__
seed=inputs["seed"]
r={"nonce":__PROBE_NONCE_VALUE__,"experiment":"Kamara 1.0 K3-002","phase":phase,"cpu_only":not any(Path("/dev").glob("nvidia[0-9]*")),"verified":False,"errors":[],"full_model_merged":False}
start=time.monotonic();deadline=start+__BENCHMARK_SECONDS__
def emit(stage,**kw): print("K2_CPU_PROGRESS "+json.dumps(dict(stage=stage,**kw),ensure_ascii=False),flush=True)
def budget(reserve=60):
    left=int(deadline-time.monotonic())-reserve
    if left<=0:raise TimeoutError("phase budget exhausted")
    return left
def enough(n):return deadline-time.monotonic()>n
def err(where,e):
    x=dict(phase=where,type=type(e).__name__,message=str(e)[:500]);r["errors"].append(x);emit("k3b_error",**x)
def norm(s):return str(s).strip().strip("*` .!?\n\t").casefold()
def grade(s,t):return norm(s)==norm(t)
def extract(s,expected):
    # Extract only an explicit final answer, never infer from the expected label.
    s=s.strip()
    if grade(s,expected):return s
    found=re.findall(r"\\boxed\{([^{}]+)\}",s)
    if found:return found[-1].strip()
    found=re.findall(r"(?im)^\s*(?:\*\*)?(?:final answer|answer|ответ)\s*[:：]\s*(?:\*\*)?(.+?)\s*$",s)
    if found:return found[-1].strip().strip("*")
    return None
def task(i,d,p,a):return dict(id=i,domain=d,prompt=p+" Answer with only the final answer.",expected=str(a))
def tasks():
    # Separate train/eval parameter ranges and frozen IDs. No held-out answer enters training.
    tr=[];ev=[]
    cities=["Пермь","Тула","Тверь","Омск","Казань","Уфа","Самара","Томск","Курск","Псков"]
    for i in range(100):
        a=31+i;b=3+i%17
        tr.append(task("m"+str(i),"math",f"What is {a} times {b} plus {i%9}?",a*b+i%9))
        x=f"dax{i}";y=f"miv{i}";z=f"tel{i}"
        tr.append(task("l"+str(i),"logic",f"All {x} are {y}. {'No' if i%2 else 'All'} {y} {'are' if i%2==0 else 'are'} {z}. Can a {x} be a {z}? yes/no.","no" if i%2 else "yes"))
        n=20+i;tr.append(task("c"+str(i),"code",f"Python: print(sum(range({n})) % {7+i%11}).",sum(range(n))%(7+i%11)))
        city=[cities[(i+j*3)%10] for j in range(3)];pos=(i//10)%3
        tr.append(task("r"+str(i),"ru",f"Запись {1000+i}: перечислены города {', '.join(city)}. Назови город номер {pos+1}.",city[pos]))
        n=31+i;tr.append(task("x"+str(i),"context",f"File alpha{i} has {n} rows, beta{i} has {2*n+3}, gamma{i} has {n+7}. How many rows in beta{i}?",2*n+3))
    for i in range(6):
        a=211+i*7;b=23+i
        ev.extend([task("em"+str(i),"math",f"What is {a} times {b} minus {i+11}?",a*b-i-11),
            task("el"+str(i),"logic",f"Every pex{i} is a flob{i}. {'No' if i%2 else 'All'} flob{i} are grom{i}. Can a pex{i} be a grom{i}? yes/no.","no" if i%2 else "yes"),
            task("ec"+str(i),"code",f"Python: print(sum(range({141+i})) % {19+i}).",sum(range(141+i))%(19+i)),
            task("er"+str(i),"ru",f"В записи {2500+i} указаны города Владивосток, {cities[i]}, Иркутск. Назови второй город.",cities[i]),
            task("ex"+str(i),"context",f"File delta{i} has {311+i} rows. File epsilon{i} has {479+i} rows. What is the number of rows in epsilon{i}?",479+i)])
    assert len(tr)==500 and len(ev)==30 and not {x["prompt"] for x in tr}&{x["prompt"] for x in ev}
    return tr,ev
train_tasks,holdout=tasks()
def run(cmd,limit=180,log=None,env=None):
    return subprocess.run(cmd,check=True,timeout=min(limit,budget()),stdout=log,stderr=log,env=env)
def setup_runtime(root,quant=False):
    src=root/"llama";build=root/"build"
    with (root/"build.log").open("w") as log:
        try:
            run(["git","clone","--depth","1","--branch","b13432","https://github.com/ggml-org/llama.cpp.git",str(src)],180,log)
            sha=subprocess.check_output(["git","-C",str(src),"rev-parse","HEAD"],text=True).strip();assert sha=="34100709e7d87e4131c0ba1a641a486540993a85"
            run(["cmake","-S",str(src),"-B",str(build),"-DCMAKE_BUILD_TYPE=Release","-DGGML_NATIVE=ON","-DGGML_CUDA=OFF","-DGGML_VULKAN=OFF","-DGGML_BLAS=OFF","-DLLAMA_BUILD_TESTS=OFF","-DLLAMA_BUILD_EXAMPLES=OFF","-DLLAMA_BUILD_SERVER=ON"],180,log)
            cmd=["cmake","--build",str(build),"--target","llama-server"]
            if quant:cmd+=["llama-quantize"]
            run(cmd+["-j","4"],2400,log)
        except Exception:
            log.flush();emit("k3b_build_tail",lines=(root/"build.log").read_text(errors="replace").splitlines()[-15:]);raise
    emit("k3b_runtime",commit=sha,quant=quant)
    return src,build/"bin"
def serve(bin,model,root,limit=120,thinking=False):
    args=[str(bin/"llama-server"),"-m",str(model),"-ngl","0","-c","1024","--parallel","1","-t","4","--no-warmup","--host","127.0.0.1","--port","18089","--jinja"]
    helptext=subprocess.run([str(bin/"llama-server"),"--help"],capture_output=True,text=True,timeout=30).stdout
    if "--fit" in helptext:args+=["--fit","off"]
    if "--reasoning-budget" in helptext:args+=["--reasoning-budget","128" if thinking else "32"]
    log=root/"server.log"
    with log.open("w") as f:p=subprocess.Popen(args,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
    t=time.monotonic()
    try:
        while time.monotonic()-t<limit and p.poll() is None:
            try:
                with urllib.request.urlopen("http://127.0.0.1:18089/health",timeout=3) as resp:
                    if resp.status==200:return p
            except Exception:pass
            time.sleep(2)
        raise RuntimeError("model did not become ready")
    except Exception:
        stop(p);emit("k3b_server_tail",lines=log.read_text(errors="replace").splitlines()[-8:]);raise
def stop(p):
    if p and p.poll() is None:
        os.killpg(p.pid,signal.SIGTERM)
        try:p.wait(timeout=15)
        except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
def answer(t,thinking=False):
    payload=dict(messages=[dict(role="user",content=t["prompt"])],temperature=0,seed=12345,max_tokens=256 if thinking else 64,chat_template_kwargs={"enable_thinking":thinking})
    req=urllib.request.Request("http://127.0.0.1:18089/v1/chat/completions",data=json.dumps(payload).encode(),headers={"Content-Type":"application/json"})
    with urllib.request.urlopen(req,timeout=min(240,budget())) as f:d=json.load(f)
    c=d["choices"][0];s=c["message"].get("content") or "";e=extract(s,t["expected"])
    return dict(id=t["id"],domain=t["domain"],prompt=t["prompt"],expected=t["expected"],answer=s,extracted=e,complete=c.get("finish_reason")=="stop",strict=grade(s,t["expected"]),correct=e is not None and grade(e,t["expected"]))
def load_student():
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer
    torch.set_num_threads(4);torch.manual_seed(12345)
    model_id="Qwen/Qwen2.5-0.5B-Instruct";rev=seed["student_revision"]
    tok=AutoTokenizer.from_pretrained(model_id,revision=rev,trust_remote_code=False)
    m=AutoModelForCausalLM.from_pretrained(model_id,revision=rev,torch_dtype=torch.float32,trust_remote_code=False).cpu().eval()
    return torch,tok,m
def prompt_ids(tok,torch,p):
    # Explicitly handle tensor, list and BatchEncoding across Transformers versions.
    x=tok.apply_chat_template([{"role":"user","content":p}],tokenize=True,add_generation_prompt=True,return_tensors="pt")
    if hasattr(x,"keys"):x=x["input_ids"]
    if not torch.is_tensor(x):x=torch.as_tensor(x,dtype=torch.long)
    if x.ndim==1:x=x.unsqueeze(0)
    assert x.ndim==2 and x.shape[0]==1
    return x
def encoded(a):
    import numpy as np
    raw=a.detach().cpu().numpy().astype("<f4").tobytes()
    return {"shape":list(a.shape),"dtype":"float32-le","sha256":hashlib.sha256(raw).hexdigest(),"zlib_base64":base64.b64encode(zlib.compress(raw)).decode()}
def decode(rec,torch):
    import numpy as np
    raw=zlib.decompress(base64.b64decode(rec["zlib_base64"],validate=True));assert len(raw)==prod(rec["shape"])*4 and hashlib.sha256(raw).hexdigest()==rec["sha256"]
    return torch.from_numpy(np.frombuffer(raw,dtype="<f4").copy().reshape(rec["shape"]))
def evaluate(model,tok,torch,items,select=None):
    model.eval();out=[]
    for t in items:
        if not enough(90):break
        if select:select(t)
        ids=prompt_ids(tok,torch,t["prompt"])
        with torch.no_grad():q=model.generate(ids,attention_mask=torch.ones_like(ids),do_sample=False,max_new_tokens=24,pad_token_id=tok.eos_token_id)
        s=tok.decode(q[0,ids.shape[1]:],skip_special_tokens=True);e=extract(s,t["expected"])
        out.append(dict(id=t["id"],domain=t.get("domain"),expected=t["expected"],answer=s,strict=grade(s,t["expected"]),correct=e is not None and grade(e,t["expected"])))
    return out
def metric(out):return dict(n=len(out),correct=sum(x["correct"] for x in out),strict=sum(x["strict"] for x in out))
def install_adapter(model,torch):
    class Adapter(torch.nn.Module):
        def __init__(self,base):
            super().__init__();self.base=base;self.a=torch.nn.Parameter(torch.randn(4,base.in_features)*.02);self.b=torch.nn.Parameter(torch.zeros(base.out_features,4))
        def forward(self,x):return self.base(x)+(x@self.a.T)@self.b.T
    for p in model.parameters():p.requires_grad_(False)
    mods={};att=model.model.layers[-1].self_attn
    for n in ("q_proj","v_proj"):
        mods[n]=Adapter(getattr(att,n));setattr(att,n,mods[n])
    return mods
def pack(mods):return {n+"."+k:encoded(getattr(m,k)) for n,m in mods.items() for k in ("a","b")}
def restore(mods,weights,torch):
    with torch.no_grad():
        for n,m in mods.items():
            for k in ("a","b"):getattr(m,k).copy_(decode(weights[n+"."+k],torch))
def fit(model,tok,torch,mods,data,epochs,tag,reserve):
    params=[p for m in mods.values() for p in (m.a,m.b)];opt=torch.optim.AdamW(params,lr=.001);losses=[];rng=random.Random(12345)
    model.train()
    for _ in range(epochs):
        rows=list(data);rng.shuffle(rows)
        for t in rows:
            if not enough(reserve):break
            p=prompt_ids(tok,torch,t["prompt"]);a=tok(t["answer"]+tok.eos_token,add_special_tokens=False,return_tensors="pt").input_ids
            ids=torch.cat((p,a),dim=1);labels=ids.clone();labels[:,:p.shape[1]]=-100
            opt.zero_grad();loss=model(input_ids=ids,labels=labels,attention_mask=torch.ones_like(ids),use_cache=False).loss
            assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(params,1.);opt.step();losses.append(float(loss.detach()))
            if len(losses)%12==0:emit("k3b_train_step",tag=tag,step=len(losses),loss=losses[-1])
    model.eval();return dict(steps=len(losses),losses=losses,updated=bool(losses) and any(bool(m.b.detach().abs().max()>0) for m in mods.values()))
try:
    assert r["cpu_only"]
    os.environ.update(CUDA_VISIBLE_DEVICES="",OMP_NUM_THREADS="4",OPENBLAS_NUM_THREADS="4",MKL_NUM_THREADS="4")
    if phase in ("recovery","train"):
        torch,tok,model=load_student()
        items=seed["heldout"] if phase=="recovery" else holdout
        r["before"]=evaluate(model,tok,torch,items);emit("k3b_baseline",**metric(r["before"]))
        mods=install_adapter(model,torch);initial=pack(mods)
        data=seed["dataset"] if phase=="recovery" else seed["dataset"]+inputs["expanded"]["dataset"]
        assert not {x["prompt"] for x in data}&{x["prompt"] for x in items}
        r["dataset_rows"]=len(data);r["sources"]=dict(Counter(x["source"] for x in data))
        if phase=="train":restore(mods,inputs["recovery"]["weights"],torch)
        before_weights=pack(mods)
        r["combined_fit"]=fit(model,tok,torch,mods,data,3 if phase=="recovery" else 2,"combined",600 if phase=="recovery" else 1500)
        combined=pack(mods);r["combined_fit"]["updated"]=r["combined_fit"]["updated"] and any(combined[k]["sha256"]!=before_weights[k]["sha256"] for k in combined);r["after"]=evaluate(model,tok,torch,items);emit("k3b_combined_after",**metric(r["after"]),steps=r["combined_fit"]["steps"])
        r["checkpoint"]={"student_revision":seed["student_revision"],"weights":combined,"training_steps":r["combined_fit"]["steps"],"rank":4}
        if phase=="train":
            # Train two experimental adapters from same combined state; route by prompt rather than oracle domain.
            specialists={}
            for name,domains in (("technical",{"math","code","logic"}),("language",{"ru","context"})):
                valid=[x for x in data if x.get("domain") in domains]
                if not valid or not enough(1200):continue
                restore(mods,combined,torch)
                f=fit(model,tok,torch,mods,valid[:120],1,name,700)
                if f["steps"]:specialists[name]=pack(mods);r[name+"_fit"]=f
            if len(specialists)==2 and enough(300):
                def route(t):
                    p=t["prompt"];k="language" if re.search("[А-Яа-яЁё]|file ",p,re.I) else "technical"
                    restore(mods,specialists[k],torch)
                r["routed"]=evaluate(model,tok,torch,items,route);emit("k3b_routed",**metric(r["routed"]))
                r["specialists"]=specialists
            restore(mods,combined,torch)
        r["verified"]=r["combined_fit"]["updated"] and len(r["after"])==len(items)
    elif phase=="expand":
        from huggingface_hub import HfApi
        api=HfApi();dataset=[];attempts=[]
        with tempfile.TemporaryDirectory(prefix="kamara-expand-",dir="/tmp") as tmp:
            root=Path(tmp);src,bin=setup_runtime(root)
            specs=[("coder","Qwen/Qwen2.5-Coder-7B-Instruct-GGUF","13fb94bfda8c8cf22497dc57b78f391a9acb426a","qwen2.5-coder-7b-instruct-q4_k_m.gguf"),("reason","unsloth/DeepSeek-R1-Distill-Qwen-7B-GGUF","097680e4eed7a83b3df6b0bb5e5134099cadf1b0","DeepSeek-R1-Distill-Qwen-7B-Q4_K_M.gguf")]
            for key,repo,rev,filename in specs:
                p=None;md=root/key;md.mkdir()
                try:
                    info=api.model_info(repo,revision=rev,files_metadata=True,timeout=40)
                    entry=next(x for x in info.siblings if x.rfilename==filename);assert entry.lfs and entry.size
                    run([sys.executable,"-c","from huggingface_hub import hf_hub_download;import sys;hf_hub_download(sys.argv[1],sys.argv[2],revision=sys.argv[3],local_dir=sys.argv[4])",repo,filename,rev,str(md)],1200)
                    fp=md/filename;assert fp.stat().st_size==entry.size
                    with fp.open("rb") as f:assert hashlib.file_digest(f,"sha256").hexdigest()==entry.lfs.sha256
                    emit("k3b_donor_ready",key=key,bytes=entry.size)
                    p=serve(bin,fp,root,thinking=key=="reason")
                    # Coder covers all 500 with 100 reserved for DeepSeek; DeepSeek also retries rejected cases.
                    accepted={x["id"] for x in dataset}
                    scheduled=[t for i,t in enumerate(train_tasks) if (key=="coder" and i%5!=1) or (key=="reason" and t["id"] not in accepted)]
                    reserve=3300 if key=="coder" else 300
                    for t in scheduled:
                        if not enough(reserve):break
                        try:
                            rec=answer(t,key=="reason");rec["source"]=key
                            if rec["correct"] and rec["complete"]:
                                dataset.append(dict(id=t["id"],domain=t["domain"],prompt=t["prompt"],answer=rec["extracted"],source=key))
                            attempts.append(dict(id=t["id"],source=key,complete=rec["complete"],correct=rec["correct"],strict=rec["strict"]))
                        except Exception as e:attempts.append(dict(id=t["id"],source=key,error=type(e).__name__))
                        if len(attempts)%25==0:emit("k3b_expand_progress",attempted=len(attempts),accepted=len(dataset),sources=dict(Counter(x["source"] for x in dataset)))
                except Exception as e:err(key,e)
                finally:stop(p);shutil.rmtree(md,ignore_errors=True)
        assert len({x["id"] for x in dataset})==len(dataset)
        r.update(dataset=dataset,attempts=attempts,accepted=len(dataset),sources=dict(Counter(x["source"] for x in dataset)),verified=len(dataset)>=18)
        emit("k3b_expand_final",accepted=len(dataset),sources=r["sources"],attempted=len(attempts))
    elif phase=="quant":
        torch,tok,model=load_student();weights=inputs["trained"]["weights"];att=model.model.layers[-1].self_attn
        with torch.no_grad():
            for n in ("q_proj","v_proj"):
                a=decode(weights[n+".a"],torch);b=decode(weights[n+".b"],torch)
                getattr(att,n).weight.add_(b@a)
        r["adapter_merged_into_student"]=True
        with tempfile.TemporaryDirectory(prefix="kamara-quant-",dir="/tmp") as tmp:
            root=Path(tmp);hf=root/"hf";model.save_pretrained(hf,safe_serialization=True);tok.save_pretrained(hf)
            n=sum(p.numel() for p in model.parameters());r["parameters"]=n
            del model;gc.collect()
            src,bin=setup_runtime(root,quant=True)
            deps=root/"reader";run([sys.executable,"-m","pip","install","--quiet","--no-deps","--target",str(deps),str(src/"gguf-py")],180)
            env=os.environ.copy();env["PYTHONPATH"]=str(deps)+os.pathsep+env.get("PYTHONPATH","")
            base=root/"base.gguf";run([sys.executable,str(src/"convert_hf_to_gguf.py"),str(hf),"--outfile",str(base),"--outtype","f16"],900,env=env)
            r["quantization"]=[]
            for kind in ("F16","Q8_0","Q4_K_M","Q3_K_M","Q2_K","IQ2_XXS"):
                if not enough(420):break
                p=None;fp=base if kind=="F16" else root/(kind+".gguf")
                try:
                    if kind!="F16":run([str(bin/"llama-quantize"),str(base),str(fp),kind,"4"],900)
                    size=fp.stat().st_size
                    # Count tensors physically stored in the actual file, including tied embeddings as stored.
                    sys.path.insert(0,str(deps))
                    from gguf import GGUFReader
                    reader=GGUFReader(str(fp));physical=sum(prod(int(x) for x in t.shape) for t in reader.tensors);del reader
                    p=serve(bin,fp,root)
                    out=[]
                    for t in holdout:
                        if not enough(120):break
                        try:out.append(answer(t))
                        except Exception as e:out.append(dict(id=t["id"],correct=False,strict=False,error=type(e).__name__))
                    rec=dict(kind=kind,bytes=size,parameters=physical,bpp=8*size/physical,results=out,**metric(out));r["quantization"].append(rec)
                    emit("k3b_quant_result",kind=kind,bytes=size,bpp=rec["bpp"],n=rec["n"],correct=rec["correct"],strict=rec["strict"])
                except Exception as e:err(kind,e)
                finally:
                    stop(p)
                    if fp!=base and fp.exists():fp.unlink()
            baseline=next((x for x in r["quantization"] if x["kind"]=="F16"),None)
            r["verified"]=bool(baseline and baseline["n"]==len(holdout) and any(x["kind"]!="F16" and x["n"]==len(holdout) for x in r["quantization"]))
    else:raise ValueError("unknown phase")
except Exception as e:err(phase,e)
r["elapsed_seconds"]=round(time.monotonic()-start,1)
emit("k3b_final",phase=phase,verified=r["verified"],elapsed_seconds=r["elapsed_seconds"],errors=r["errors"])
