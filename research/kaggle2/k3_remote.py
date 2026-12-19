"""Kamara 1.0 K3-001. Independent CPU pilot, no parent weight changes."""
import os,sys,time,json,re,subprocess,tempfile,shutil,hashlib,signal,urllib.request,base64,zlib,gc
from pathlib import Path
from math import prod
from collections import Counter
r={"nonce":__PROBE_NONCE_VALUE__,"experiment":"Kamara 1.0 / K3-001","cpu_only":not any(Path("/dev").glob("nvidia[0-9]*")),"models":{},"errors":[],"pilot":{},"full_model_merged":False}
start=time.monotonic(); deadline=start+__BENCHMARK_SECONDS__
def emit(stage,**kw):
    print("K2_CPU_PROGRESS "+json.dumps(dict(stage=stage,**kw),ensure_ascii=False),flush=True)
def budget(until=deadline,reserve=30):
    n=int(min(until,deadline)-time.monotonic())-reserve
    if n<=0: raise TimeoutError("phase budget exhausted")
    return n
def error(phase,e):
    x=dict(phase=phase,type=type(e).__name__,message=str(e)[:500]);r["errors"].append(x);emit("k3_error",**x)
def task(id,domain,prompt,answer):
    return dict(id=id,domain=domain,prompt=prompt+" Answer with only the final answer.",expected=str(answer))
# Frozen disjoint sets: no held-out item is used to train or choose training labels.
train=[task("t"+str(i),"math",f"What is {a} times {b}?",a*b) for i,(a,b) in enumerate([(7,13),(12,17),(14,9),(16,11),(18,7),(23,4)])]
train+= [task("tc"+str(i),"code",f"Python: print(sum(range({n}))).",sum(range(n))) for i,n in enumerate([8,11,13,16])]
train += [task("tl"+str(i),"logic",p,a) for i,(p,a) in enumerate([("All dax are red. No red thing is big. Can a dax be big? yes/no.","no"),("A precedes B and B precedes C. Is A before C? yes/no.","yes"),("No cats are birds. Is a cat a bird? yes/no.","no"),("All X are Y and all Y are Z. Are all X Z? yes/no.","yes")])]
train += [task("tr"+str(i),"ru",p,a) for i,(p,a) in enumerate([("В списке Пермь, Тула, Саратов. Назови второй город.","Тула"),("Какое число следует за 399?","400"),("Сколько букв в слове дом?","3"),("Назови первый месяц года.","январь")])]
held=[task("h1","math","What is 29 times 13?",377),task("h2","math","A box has 42 parts; 9 are defective. How many good parts?",33),task("h3","math","What is 144 divided by 12?",12),task("h4","logic","All glims are blue. No blue object is square. Can a glim be square? yes/no.","no"),task("h5","logic","P precedes Q and Q precedes R. Is P before R? yes/no.","yes"),task("h6","code","Python: print(sum(range(15))).",105),task("h7","code","Python: print(len(set([2,2,7,9]))).",3),task("h8","code","Python: print(2**5+3).",35),task("h9","ru","В записи перечислены Ростов, Казань и Омск. Какой город указан вторым?","Казань"),task("h10","ru","Какое число следует за 999?",1000),task("h11","context","There are 6 red books, 8 blue books and 3 green books. How many blue books?",8),task("h12","context","A file named alpha contains 7 rows. File beta contains 19 rows. How many rows in beta?",19)]
def norm(s):return str(s).strip().strip("*` .!?\n\t").casefold()
def grade(s,t):return norm(s)==norm(t["expected"])
def request(port,payload,timeout):
    req=urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",data=json.dumps(payload).encode(),headers={"Content-Type":"application/json"})
    with urllib.request.urlopen(req,timeout=timeout) as x:return json.load(x)
specs=[
 ("k20","unsloth/Qwen3.8-Flash-Next-GGUF","f5d175de2cf7f720d45d6064019a81fcf056e986","ud-iq1_s",90),
 ("k21","AtomicChat/Qwen4-35B-A3B-GGUF","91379ee79ca18743a7345f79ef40b70574eca8cb","ad-iq1-quality-v5",45),
 ("reason","unsloth/DeepSeek-R1-Distill-Qwen-7B-GGUF",None,"q4_k_m",40),
 ("coder","Qwen/Qwen2.5-Coder-7B-Instruct-GGUF",None,"q4_k_m",35)]
try:
    assert r["cpu_only"]
    import numpy as np
    from huggingface_hub import HfApi
    api=HfApi()
    env=os.environ.copy();env.update(OMP_NUM_THREADS="4",OPENBLAS_NUM_THREADS="4",MKL_NUM_THREADS="4",CUDA_VISIBLE_DEVICES="")
    r["protocol"]={"train_ids":[x["id"] for x in train],"heldout_ids":[x["id"] for x in held],"scoring":"strict normalized exact match","pilot":"CPU last-layer LoRA on Qwen2.5-0.5B-Instruct; not full hybrid","budget_seconds":__BENCHMARK_SECONDS__}
    with tempfile.TemporaryDirectory(prefix="kamara-k3-",dir="/tmp") as tmp:
        root=Path(tmp);src=root/"llama";build=root/"build"
        assert shutil.disk_usage(root).free>100_000_000_000
        # The known successful K21 runtime, avoiding eager mmap prefetch where supported.
        with (root/"build.log").open("w") as log:
            try:
                subprocess.run(["git","clone","--depth","1","--branch","b13432","https://github.com/ggml-org/llama.cpp.git",str(src)],check=True,stdout=log,stderr=log,timeout=180)
                commit=subprocess.check_output(["git","-C",str(src),"rev-parse","HEAD"],text=True).strip();assert commit=="34100709e7d87e4131c0ba1a641a486540993a85"
                mm=src/"src/llama-mmap.cpp";s=mm.read_text()
                for old,new in (("if (numa) { prefetch = 0; }","prefetch = 0;"),("POSIX_FADV_SEQUENTIAL","POSIX_FADV_NORMAL")):
                    s=s.replace(old,new)
                mm.write_text(s)
                subprocess.run(["cmake","-S",str(src),"-B",str(build),"-DCMAKE_BUILD_TYPE=Release","-DGGML_NATIVE=ON","-DGGML_CUDA=OFF","-DGGML_VULKAN=OFF","-DGGML_BLAS=OFF","-DLLAMA_BUILD_TESTS=OFF","-DLLAMA_BUILD_EXAMPLES=OFF","-DLLAMA_BUILD_SERVER=ON"],check=True,stdout=log,stderr=log,timeout=180)
                subprocess.run(["cmake","--build",str(build),"--target","llama-server","-j","4"],check=True,stdout=log,stderr=log,timeout=min(1800,budget()),env=env)
            except Exception:
                log.flush();emit("k3_build_tail",lines=(root/"build.log").read_text(errors="replace").splitlines()[-12:]);raise
        server=build/"bin"/"llama-server";helptext=subprocess.run([str(server),"--help"],capture_output=True,text=True,timeout=30,check=True)
        helptext=helptext.stdout+helptext.stderr
        deps=root/"reader";subprocess.run([sys.executable,"-m","pip","install","--quiet","--no-deps","--target",str(deps),str(src/"gguf-py")],check=True,timeout=180)
        sys.path.insert(0,str(deps));from gguf import GGUFReader
        r["runtime_commit"]=commit;emit("k3_runtime",commit=commit)
        maps={}
        # Sequential runs; leave at least 45 minutes for the actual training pilot.
        for key,repo,rev,pattern,mins in specs:
            end=min(deadline-2700,time.monotonic()+mins*60); proc=None;record={"repo":repo,"eval":[],"train":[]};r["models"][key]=record
            modeldir=root/key;modeldir.mkdir()
            try:
                info=api.model_info(repo,revision=rev,files_metadata=True,timeout=40)
                record["revision"]=info.sha;record["license"]=getattr(info.card_data,"license",None)
                entries=[x for x in info.siblings if x.rfilename.lower().endswith(".gguf") and pattern in x.rfilename.lower() and "mtp" not in x.rfilename.lower()]
                assert entries and all(x.size and x.lfs and x.lfs.sha256 for x in entries)
                assert len(entries)<=5
                record["file_bytes"]=sum(x.size for x in entries)
                if key=="k20":assert record["file_bytes"]==66379180698
                if key=="k21":assert record["file_bytes"]==20363514336
                emit("k3_manifest",key=key,repo=repo,revision=info.sha,bytes=record["file_bytes"],license=record["license"])
                for x in sorted(entries,key=lambda x:x.rfilename):
                    code="from huggingface_hub import hf_hub_download;import sys;hf_hub_download(sys.argv[1],sys.argv[2],revision=sys.argv[3],local_dir=sys.argv[4])"
                    subprocess.run([sys.executable,"-c",code,repo,x.rfilename,info.sha,str(modeldir)],env=env,check=True,timeout=budget(end,180),stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
                    p=modeldir/x.rfilename;assert p.stat().st_size==x.size
                    with p.open("rb") as f:assert hashlib.file_digest(f,"sha256").hexdigest()==x.lfs.sha256
                    emit("k3_shard",key=key,path=x.rfilename,bytes=x.size)
                tensors={};groups={};meta={}
                for x in entries:
                    reader=GGUFReader(str(modeldir/x.rfilename))
                    for f in ("general.architecture","tokenizer.ggml.model","tokenizer.ggml.pre"):
                        try:
                            v=reader.fields[f].contents()
                            if isinstance(v,str):meta[f]=v
                        except Exception:pass
                    for t in reader.tensors:
                        shape=tuple(map(int,t.shape));n=prod(shape);b=int(t.n_bytes)
                        tensors[t.name]=(shape,t.tensor_type.name)
                        g="PLE" if "per_layer_token_embd" in t.name else "MoE" if "_exps." in t.name else "other"
                        a=groups.setdefault(g,[0,0,0]);a[0]+=n;a[1]+=b;a[2]+=1
                    del reader
                maps[key]=tensors;record.update(groups=groups,metadata=meta,parameters=sum(a[0] for a in groups.values()),tensors=len(tensors))
                record["bpp"]=8*record["file_bytes"]/record["parameters"];emit("k3_inventory",key=key,groups=groups,parameters=record["parameters"],bpp=record["bpp"],meta=meta)
                first=modeldir/sorted(x.rfilename for x in entries)[0]
                args=[str(server),"-m",str(first),"-ngl","0","-c","512","--parallel","1","-t","4","--no-warmup","--host","127.0.0.1","--port","18089","--jinja"]
                if "--fit" in helptext:args+=["--fit","off"]
                if "--load-mode" in helptext:args+=["--load-mode","mmap"]
                if "--cache-ram" in helptext:args+=["--cache-ram","0"]
                if "--reasoning-budget" in helptext:args+=["--reasoning-budget","48"]
                with (root/(key+".log")).open("w") as log:
                    proc=subprocess.Popen(args,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                    ready=False;limit=time.monotonic()+min(600,budget(end))
                    while time.monotonic()<limit and proc.poll() is None:
                        try:
                            with urllib.request.urlopen("http://127.0.0.1:18089/health",timeout=3) as resp:ready=resp.status==200
                        except Exception:pass
                        if ready:break
                        time.sleep(3)
                    assert ready,"server not ready";emit("k3_model_ready",key=key)
                    for split,tasks in (("eval",held),("train",train)):
                        for t in tasks:
                            if budget(end)<100:break
                            tick=time.monotonic()
                            try:
                                data=request(18089,{"messages":[{"role":"user","content":t["prompt"]}],"temperature":0,"max_tokens":96,"seed":12345,"chat_template_kwargs":{"enable_thinking":False}},min(360,budget(end)))
                                choice=data["choices"][0];answer=choice["message"].get("content") or ""
                                rec=dict(t,answer=answer,correct=grade(answer,t),complete=choice.get("finish_reason")=="stop",seconds=round(time.monotonic()-tick,2))
                            except Exception as e:rec=dict(t,answer="",correct=False,complete=False,error=type(e).__name__)
                            record[split].append(rec);emit("k3_answer",key=key,split=split,id=t["id"],correct=rec["correct"],complete=rec["complete"],seconds=rec.get("seconds"))
                            if proc.poll() is not None:break
                record["passed"]=sum(x["correct"] and x["complete"] for x in record["eval"]);emit("k3_model_summary",key=key,passed=record["passed"],attempted=len(record["eval"]),train_accepted=sum(x["correct"] and x["complete"] for x in record["train"]))
            except Exception as e:
                error(key,e)
            finally:
                if proc and proc.poll() is None:
                    os.killpg(proc.pid,signal.SIGTERM)
                    try:proc.wait(timeout=15)
                    except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait(timeout=10)
                p=root/(key+".log")
                if p.exists():emit("k3_tail",key=key,lines=p.read_text(errors="replace").splitlines()[-5:])
                shutil.rmtree(modeldir,ignore_errors=True);gc.collect()
        compat={}
        if "k20" in maps:
            for k,mp in maps.items():
                if k=="k20":continue
                names=set(maps["k20"])&set(mp)
                compat[k]={"same_name":len(names),"same_shape":sum(maps["k20"][n][0]==mp[n][0] for n in names),"same_shape_type":sum(maps["k20"][n]==mp[n] for n in names),"direct_merge_validated":False}
        r["compatibility"]=compat;emit("k3_compatibility",results=compat)
        # Select donors using calibration split ONLY; held-out data remains evaluation.
        candidates=[]
        for k in ("reason","coder"):
            v=r["models"].get(k,{})
            if v.get("train"):
                good=[x for x in v["train"] if x["correct"] and x["complete"]]
                candidates.append((len(good)/len(train),k,good))
        candidates.sort(reverse=True);r["donor_ranking"]=[dict(key=k,calibration_accuracy=s) for s,k,g in candidates]
        data=[];seen=set();sources=Counter()
        # Round-robin teacher labels. Both real sources required for multi-teacher claim.
        teacherkeys=["k20"]+[k for _,k,_ in candidates]
        for t in train:
            valid=[(k,x) for k in teacherkeys for x in r["models"].get(k,{}).get("train",[]) if x["id"]==t["id"] and x["correct"] and x["complete"]]
            if valid:
                k,x=min(valid,key=lambda z:sources[z[0]])
                data.append(dict(prompt=x["prompt"],answer=x["answer"],source=k,id=x["id"]));sources[k]+=1
        r["pilot"].update(training_rows=len(data),sources=dict(sources),dataset=data,multi_teacher=len(sources)>=2)
        emit("k3_training_data",rows=len(data),sources=dict(sources))
        if len(data)<4 or len(sources)<2:raise RuntimeError("not enough validated multi-teacher rows")
        import torch
        from transformers import AutoModelForCausalLM,AutoTokenizer
        torch.set_num_threads(4);torch.manual_seed(12345)
        student="Qwen/Qwen2.5-0.5B-Instruct";revision=api.model_info(student,timeout=40).sha
        tok=AutoTokenizer.from_pretrained(student,revision=revision,trust_remote_code=False)
        model=AutoModelForCausalLM.from_pretrained(student,revision=revision,torch_dtype=torch.float32,trust_remote_code=False).cpu().eval()
        r["pilot"].update(student=student,revision=revision)
        def prompt_ids(p):
            return tok.apply_chat_template([{"role":"user","content":p}],tokenize=True,add_generation_prompt=True,return_tensors="pt")
        def evaluate():
            out=[]
            for t in held:
                if budget()<100:break
                ids=prompt_ids(t["prompt"])
                with torch.no_grad(): result=model.generate(ids,attention_mask=torch.ones_like(ids),do_sample=False,max_new_tokens=24,pad_token_id=tok.eos_token_id)
                answer=tok.decode(result[0,ids.shape[1]:],skip_special_tokens=True)
                out.append(dict(id=t["id"],expected=t["expected"],answer=answer,correct=grade(answer,t)))
            return out
        r["pilot"]["before"]=evaluate();emit("k3_student_before",correct=sum(x["correct"] for x in r["pilot"]["before"]),n=len(r["pilot"]["before"]))
        class Adapter(torch.nn.Module):
            def __init__(self,base,rank=4):
                super().__init__();self.base=base;self.a=torch.nn.Parameter(torch.randn(rank,base.in_features)*.02);self.b=torch.nn.Parameter(torch.zeros(base.out_features,rank))
            def forward(self,x):return self.base(x)+(x@self.a.T)@self.b.T
        for p in model.parameters():p.requires_grad_(False)
        attention=model.model.layers[-1].self_attn;mods={}
        for name in ("q_proj","v_proj"):
            mods[name]=Adapter(getattr(attention,name));setattr(attention,name,mods[name])
        params=[p for m in mods.values() for p in (m.a,m.b)]
        opt=torch.optim.AdamW(params,lr=0.001);losses=[]
        model.train()
        for epoch in range(3):
            for row in data:
                if budget()<300:break
                p=prompt_ids(row["prompt"]);a=tok(row["answer"]+tok.eos_token,add_special_tokens=False,return_tensors="pt").input_ids
                ids=torch.cat((p,a),dim=1);labels=ids.clone();labels[:,:p.shape[1]]=-100
                opt.zero_grad();loss=model(input_ids=ids,labels=labels,attention_mask=torch.ones_like(ids),use_cache=False).loss
                loss.backward();torch.nn.utils.clip_grad_norm_(params,1.0);opt.step();losses.append(float(loss.detach()))
                if len(losses)%6==0:emit("k3_train_step",step=len(losses),loss=losses[-1])
        model.eval();r["pilot"]["after"]=evaluate()
        adapter={}
        for name,m in mods.items():
            for n,p in (("a",m.a),("b",m.b)):
                a=p.detach().numpy().astype("<f4");raw=a.tobytes();adapter[name+"."+n]={"shape":list(a.shape),"dtype":"float32-le","sha256":hashlib.sha256(raw).hexdigest(),"zlib_base64":base64.b64encode(zlib.compress(raw)).decode()}
        r["pilot"].update(losses=losses,trained_parameters=sum(p.numel() for p in params),weight_update=any(bool(m.b.detach().abs().max()>0) for m in mods.values()),adapter=adapter)
        emit("k3_student_after",correct=sum(x["correct"] for x in r["pilot"]["after"]),n=len(r["pilot"]["after"]),steps=len(losses),updated=r["pilot"]["weight_update"])
except Exception as e:
    error("pilot_or_runtime",e)
r["elapsed_seconds"]=round(time.monotonic()-start,1)
r["verified"]=bool(r["pilot"].get("weight_update") and r["pilot"].get("after") and r["pilot"].get("multi_teacher"))
r["partial_verified"]=any(x.get("eval") for x in r["models"].values())
emit("k3_final",verified=r["verified"],partial_verified=r["partial_verified"],elapsed_seconds=r["elapsed_seconds"],errors=r["errors"],full_model_merged=False)
