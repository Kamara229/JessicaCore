"""Kamara Large K3-004: immutable source GGUF, one-layer routing surgery, independent reconstruction."""
import os,sys,time,json,re,subprocess,tempfile,shutil,hashlib,signal,urllib.request,random,math,base64,gc
from pathlib import Path
from math import prod
from collections import Counter
phase=__LARGE_PHASE__;inputs=__LARGE_INPUTS__
r={"nonce":__PROBE_NONCE_VALUE__,"experiment":"Kamara Large K3-004","phase":phase,"cpu_only":not any(Path("/dev").glob("nvidia[0-9]*")),"verified":False,"errors":[],"full_model_merged":False}
start=time.monotonic();deadline=start+__BENCHMARK_SECONDS__
repo="unsloth/Qwen3.8-Flash-Next-GGUF";rev="f5d175de2cf7f720d45d6064019a81fcf056e986"
def emit(stage,**kw):print("K2_CPU_PROGRESS "+json.dumps(dict(stage=stage,**kw),ensure_ascii=False),flush=True)
def enough(n):return deadline-time.monotonic()>n
def budget(reserve=60):
    n=int(deadline-time.monotonic())-reserve
    if n<=0:raise TimeoutError("phase budget exhausted")
    return n
def err(where,e):
    x=dict(phase=where,type=type(e).__name__,message=str(e)[:500]);r["errors"].append(x);emit("k3large_error",**x)
def tasks(split,n):
    rng=random.Random(31004 if split=="cal" else 41004);out=[]
    for i in range(n):
        a,b,c=rng.randrange(17,89),rng.randrange(4,23),rng.randrange(1,13);d=i%5
        if d==0:p=f"A warehouse has {a} crates with {b} items each. {c} items are removed. How many remain?";v=a*b-c;domain="math"
        elif d==1:p=f"Every dax{i} is a rin{i}. {'No' if i%2 else 'Every'} rin{i} is a zol{i}. Can a dax{i} be a zol{i}? yes/no.";v="no" if i%2 else "yes";domain="logic"
        elif d==2:p=f"Python: print(sum(x*x for x in range({b})) % {c+2}). What is printed?";v=sum(x*x for x in range(b))%(c+2);domain="code"
        elif d==3:p=f"В записи {a}: перечислены города Тула, Казань, Омск, Ростов. Назови город номер {i%4+1}.";v=["Тула","Казань","Омск","Ростов"][i%4];domain="ru"
        else:p=f"Log {a}: file amber has {a} rows, blue has {a+b} rows, coral has {a+b+c} rows. How many more rows in coral than amber?";v=b+c;domain="context"
        # Unique disjoint split tags do not reveal expected answers.
        out.append(dict(id=split+"-"+str(i),domain=domain,prompt=f"Task {split}-{i}. {p} Answer only with the final answer.",expected=str(v)))
    return out
def patch_runtime(src):
    p=src/"src/models/qwen4exp.cpp";s=p.read_text()
    marker="ggml_tensor * llama_model_qwen4exp::graph::build_layer_ffn(ggml_tensor * cur, const int il) {"
    assert s.count(marker)==1
    extra="""
    int64_t kamara_n_used = n_expert_used;
    const char * kl = std::getenv("KAMARA_ROUTER_LAYER");
    const char * kk = std::getenv("KAMARA_ROUTER_K");
    if (kl && kk && il == std::atoi(kl)) {
        const int chosen = std::atoi(kk);
        GGML_ASSERT(chosen >= 1 && chosen <= n_expert && chosen <= n_expert_used + 2);
        kamara_n_used = chosen;
        static std::atomic<bool> kamara_logged(false);
        if (!kamara_logged.exchange(true)) {
            std::fprintf(stderr, "KAMARA_ROUTER_ACTIVE layer=%d k=%d baseline=%lld\\n", il, chosen, (long long)n_expert_used);
        }
    }
"""
    s=s.replace(marker,marker+extra,1)
    i=s.index(marker);j=s.index("cb(moe_out, \"ffn_moe_out\"",i)
    body=s[i:j];assert body.count("n_expert, n_expert_used,")==1
    s=s[:i]+body.replace("n_expert, n_expert_used,","n_expert, kamara_n_used,",1)+s[j:]
    p.write_text("#include <cstdlib>\n#include <cstdio>\n#include <atomic>\n"+s)
    return hashlib.sha256(p.read_bytes()).hexdigest()
def run(cmd,limit,log=None,env=None):
    return subprocess.run(cmd,check=True,timeout=min(limit,budget()),stdout=log,stderr=log,env=env)
def score(xs):return sum(x.get("correct",False) and x.get("complete",False) for x in xs)
def norm(s):return str(s).strip().strip("*` .!?\n\t\"'").casefold()
def grade(s,t):
    if norm(s)==norm(t):return True
    m=re.findall(r"(?im)^\s*(?:\*\*)?(?:final answer|answer|ответ)\s*[:：]\s*(?:\*\*)?(.+?)\s*$",s)
    return bool(m and norm(m[-1])==norm(t))
def probs(choice):
    # OpenAI-style top-logprobs; use only actually returned data.
    lp=choice.get("logprobs")
    if not isinstance(lp,dict):return []
    content=lp.get("content")
    if not isinstance(content,list):return []
    out=[]
    for x in content[:12]:
        if not isinstance(x,dict):break
        top=x.get("top_logprobs",[])
        if isinstance(top,list):
            out.append(dict(token=x.get("token"),top=[dict(token=y.get("token"),logprob=y.get("logprob")) for y in top if isinstance(y,dict) and isinstance(y.get("logprob"),(int,float))]))
    return out
def log_agreement(a,b):
    # Distribution comparison only on shared generated-prefix positions.
    js=[]
    for x,y in zip(a,b):
        if not x["top"] or not y["top"]:break
        p={z["token"]:math.exp(z["logprob"]) for z in x["top"] if z["token"] is not None};q={z["token"]:math.exp(z["logprob"]) for z in y["top"] if z["token"] is not None}
        # Only compare common reported token mass, aggregate everything else as a separate bin.
        keys=set(p)&set(q)
        if keys:
            pp=[p[k] for k in sorted(keys)];qq=[q[k] for k in sorted(keys)]
            pp.append(max(0.,1-sum(pp)));qq.append(max(0.,1-sum(qq)))
            z=0.
            for u,v in zip(pp,qq):
                m=(u+v)/2
                if u>0:z+=.5*u*math.log(u/m)
                if v>0:z+=.5*v*math.log(v/m)
            js.append(z)
        if x["token"]!=y["token"]:break
    return js
try:
    assert r["cpu_only"]
    os.environ.update(OMP_NUM_THREADS="4",OPENBLAS_NUM_THREADS="4",MKL_NUM_THREADS="4")
    import numpy as np
    from huggingface_hub import HfApi
    api=HfApi();env=os.environ.copy();env.update(OMP_NUM_THREADS="4",OPENBLAS_NUM_THREADS="4",MKL_NUM_THREADS="4",CUDA_VISIBLE_DEVICES="")
    with tempfile.TemporaryDirectory(prefix="kamara-large-",dir="/tmp") as tmp:
        root=Path(tmp);src=root/"llama";build=root/"build";md=root/"model"
        assert shutil.disk_usage(root).free>80_000_000_000
        with (root/"build.log").open("w") as log:
            try:
                run(["git","clone","--depth","1","--branch","b12966","https://github.com/ggml-org/llama.cpp.git",str(src)],180,log)
                commit=subprocess.check_output(["git","-C",str(src),"rev-parse","HEAD"],text=True).strip();assert commit=="9a811bab3c4242226acfcdff4b75e64d590a1e0f"
                mm=src/"src/llama-mmap.cpp";s=mm.read_text()
                for old,new in (("if (numa) { prefetch = 0; }","prefetch = 0;"),("POSIX_FADV_SEQUENTIAL","POSIX_FADV_NORMAL")):
                    assert old in s;s=s.replace(old,new)
                mm.write_text(s);r["runtime_patch_sha256"]=patch_runtime(src)
                run(["cmake","-S",str(src),"-B",str(build),"-DCMAKE_BUILD_TYPE=Release","-DGGML_NATIVE=ON","-DGGML_CUDA=OFF","-DGGML_VULKAN=OFF","-DGGML_BLAS=OFF","-DLLAMA_BUILD_TESTS=OFF","-DLLAMA_BUILD_EXAMPLES=OFF","-DLLAMA_BUILD_SERVER=ON"],180,log)
                run(["cmake","--build",str(build),"--target","llama-server","-j","4"],2400,log,env)
            except Exception:
                log.flush();emit("k3large_build_tail",lines=(root/"build.log").read_text(errors="replace").splitlines()[-12:]);raise
        server=build/"bin"/"llama-server"
        help_run=subprocess.run([str(server),"--help"],capture_output=True,text=True,timeout=30,check=True);h=help_run.stdout+help_run.stderr
        assert "--load-mode" in h
        deps=root/"reader";run([sys.executable,"-m","pip","install","--quiet","--no-deps","--target",str(deps),str(src/"gguf-py")],180)
        sys.path.insert(0,str(deps));from gguf import GGUFReader
        info=api.model_info(repo,revision=rev,files_metadata=True,timeout=40);assert info.sha==rev
        entries=sorted([x for x in info.siblings if x.rfilename.lower().endswith(".gguf") and "ud-iq1_s" in x.rfilename.lower() and "mtp" not in x.rfilename.lower()],key=lambda x:x.rfilename)
        assert len(entries)==3 and sum(x.size for x in entries)==66379180698
        manifest=[]
        for x in entries:
            assert x.lfs and x.lfs.sha256
            code="from huggingface_hub import hf_hub_download;import sys;hf_hub_download(sys.argv[1],sys.argv[2],revision=sys.argv[3],local_dir=sys.argv[4])"
            run([sys.executable,"-c",code,repo,x.rfilename,rev,str(md)],3600,env=env)
            p=md/x.rfilename;assert p.stat().st_size==x.size
            with p.open("rb") as f:assert hashlib.file_digest(f,"sha256").hexdigest()==x.lfs.sha256
            manifest.append(dict(path=x.rfilename,bytes=x.size,sha256=x.lfs.sha256));emit("k3large_shard",path=x.rfilename,bytes=x.size)
        r["manifest"]=manifest;r["runtime_commit"]=commit
        maps={};gates={};groups={};meta={}
        for x in entries:
            path=md/x.rfilename;reader=GGUFReader(str(path))
            for key,field in reader.fields.items():
                if key in ("general.architecture","qwen4exp.block_count","qwen4exp.expert_count","qwen4exp.expert_used_count","qwen4exp.embedding_length"):
                    try:
                        v=field.contents();meta[key]=v.item() if isinstance(v,np.generic) else v
                    except Exception:pass
            for t in reader.tensors:
                shape=list(map(int,t.shape));n=prod(shape);b=int(t.n_bytes);q=t.tensor_type.name
                maps[t.name]=dict(shape=shape,quant=q,parameters=n,bytes=b)
                g="PLE" if "per_layer_token_embd" in t.name else "MoE" if "_exps." in t.name else "other";v=groups.setdefault(g,[0,0,0]);v[0]+=n;v[1]+=b;v[2]+=1
                m=re.fullmatch(r"blk\.(\d+)\.ffn_gate_inp\.weight",t.name)
                if m and q in ("F32","F16") and len(shape)==2:gates[int(m[1])]=dict(file=str(path),offset=int(t.data_offset),bytes=b,shape=shape,quant=q,name=t.name)
            del reader
        total=sum(v[0] for v in groups.values());assert total==176943899520
        assert meta.get("general.architecture")=="qwen4exp"
        ne=int(meta["qwen4exp.expert_count"]);nk=int(meta["qwen4exp.expert_used_count"]);assert ne>nk>=2
        r["inventory"]={"groups":groups,"parameters":total,"metadata":meta,"tensor_count":len(maps)}
        atomic=inputs["atomic"]["tensors"];matched=[t["name"] for t in atomic if t["name"] in maps and t["shape"]==maps[t["name"]]["shape"]]
        r["external_compatibility"]={"source_run":inputs["atomic"]["source_run"],"compared":len(atomic),"same_name_shape":matched,"direct_external_graft":False}
        emit("k3large_inventory",groups=groups,metadata=meta,compatible=len(matched),router_candidates=len(gates))
        # Select a central router and adjacent compatible donor router from the pretrained large model.
        pairs=[(a,b) for a in gates for b in gates if abs(a-b)==1 and gates[a]["shape"]==gates[b]["shape"] and gates[a]["quant"]==gates[b]["quant"]]
        assert pairs,"no compatible pretrained router pair"
        target,donor=min(pairs,key=lambda ab:(abs(ab[0]-int(meta["qwen4exp.block_count"])//2),ab[0],ab[1]))
        def load_gate(g):
            with open(g["file"],"rb") as f:f.seek(g["offset"]);raw=f.read(g["bytes"])
            dtype="<f4" if g["quant"]=="F32" else "<f2"
            return raw,np.frombuffer(raw,dtype=dtype).reshape(tuple(reversed(g["shape"]))).astype(np.float32)
        old,A=load_gate(gates[target]);_,B=load_gate(gates[donor]);assert A.shape==B.shape and A.shape[0]==ne
        An=A/np.maximum(np.linalg.norm(A,axis=1,keepdims=True),1e-12);Bn=B/np.maximum(np.linalg.norm(B,axis=1,keepdims=True),1e-12)
        sim=An@Bn.T
        from scipy.optimize import linear_sum_assignment
        ii,jj=linear_sum_assignment(-sim);assert len(ii)==ne and np.array_equal(ii,np.arange(ne))
        # Conservative aligned gate transfer. Donor rows are rescaled to target norms before blending.
        D=B[jj];D=D*np.linalg.norm(A,axis=1,keepdims=True)/np.maximum(np.linalg.norm(D,axis=1,keepdims=True),1e-12)
        alpha=.05;new=(1-alpha)*A+alpha*D
        dtype="<f4" if gates[target]["quant"]=="F32" else "<f2";newbytes=new.astype(dtype).tobytes();assert len(newbytes)==len(old) and newbytes!=old
        recipe={"target":target,"donor":donor,"alpha":alpha,"baseline_k":nk,"candidate_k":min(ne,nk+2),"match_mean":float(sim[ii,jj].mean()),"match_min":float(sim[ii,jj].min()),"old_sha256":hashlib.sha256(old).hexdigest(),"new_sha256":hashlib.sha256(newbytes).hexdigest(),"row_permutation":jj.tolist(),"base_revision":rev,"runtime_patch_sha256":r["runtime_patch_sha256"]}
        if phase=="verify":
            assert all(recipe[k]==inputs["checkpoint"]["recipe"][k] for k in recipe if k not in ("match_mean","match_min")),"recipe reconstruction mismatch"
        r["recipe"]=recipe;emit("k3large_recipe",**{k:v for k,v in recipe.items() if k!="row_permutation"})
        first=md/entries[0].rfilename
        args=[str(server),"-m",str(first),"--load-mode","mmap","--n-gpu-layers","0","--ctx-size","512","--parallel","1","--batch-size","32","--ubatch-size","16","--threads","4","--no-warmup","--host","127.0.0.1","--port","18089"]
        for flag,values in (("--fit",["off"]),("--threads-batch",["4"]),("--no-kv-offload",[]),("--reasoning-budget",["48"]),("--reasoning-format",["deepseek"]),("--cache-ram",["0"])):
            if flag in h:args += [flag]+values
        if "--reasoning" in h:args+=["--reasoning","on"]
        def write_gate(raw):
            g=gates[target]
            with open(g["file"],"r+b") as f:f.seek(g["offset"]);f.write(raw);f.flush();os.fsync(f.fileno())
            assert load_gate(g)[0]==raw
        def suite(label,items,k=None,blend=False,reserve=120):
            p=None;log=root/(label+".log");out=[];t0=time.monotonic();configured=False
            try:
                if blend:write_gate(newbytes)
                e=env.copy()
                if k is not None:e.update(KAMARA_ROUTER_LAYER=str(target),KAMARA_ROUTER_K=str(k))
                with log.open("w") as f:
                    p=subprocess.Popen(args,env=e,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
                    ready=False;limit=time.monotonic()+min(900,budget())
                    while time.monotonic()<limit and p.poll() is None:
                        try:
                            with urllib.request.urlopen("http://127.0.0.1:18089/health",timeout=3) as z:ready=z.status==200
                        except Exception:pass
                        if ready:break
                        time.sleep(3)
                    assert ready,"server load failed"
                    emit("k3large_ready",label=label,load_seconds=time.monotonic()-t0)
                    for t in items:
                        if not enough(reserve):break
                        begin=time.monotonic()
                        try:
                            payload=dict(messages=[dict(role="user",content=t["prompt"])],temperature=0,seed=12345,max_tokens=96,stream=False,chat_template_kwargs={"enable_thinking":False},logprobs=True,top_logprobs=5)
                            req=urllib.request.Request("http://127.0.0.1:18089/v1/chat/completions",data=json.dumps(payload).encode(),headers={"Content-Type":"application/json"})
                            with urllib.request.urlopen(req,timeout=min(420,budget(reserve))) as z:ans=json.load(z)
                            choice=ans["choices"][0];s=choice["message"].get("content") or ""
                            rec=dict(t,answer=s,complete=choice.get("finish_reason")=="stop",correct=grade(s,t["expected"]),logprobs=probs(choice),seconds=round(time.monotonic()-begin,3),tokens=ans.get("usage",{}).get("completion_tokens",0))
                        except Exception as ex:rec=dict(t,answer="",complete=False,correct=False,error=type(ex).__name__,seconds=round(time.monotonic()-begin,3),logprobs=[])
                        out.append(rec);emit("k3large_answer",label=label,id=t["id"],correct=rec["correct"],complete=rec["complete"],seconds=rec["seconds"])
                        if p.poll() is not None:break
                marker=f"KAMARA_ROUTER_ACTIVE layer={target} k={k}"
                configured=(k is None) or marker in log.read_text(errors="replace")
                if not configured:raise RuntimeError("runtime router marker absent")
            except Exception as ex:err(label,ex)
            finally:
                if p and p.poll() is None:
                    os.killpg(p.pid,signal.SIGTERM)
                    try:p.wait(timeout=15)
                    except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
                if blend:write_gate(old)
                if log.exists():emit("k3large_tail",label=label,lines=log.read_text(errors="replace").splitlines()[-6:])
            return dict(label=label,k=k,blend=blend,runtime_verified=configured,n=len(out),completed=sum(x["complete"] for x in out),correct=score(out),seconds=sum(x["seconds"] for x in out),results=out)
        variants=[("baseline",None,False),("topk_plus2",recipe["candidate_k"],False),("aligned_router",nk,True),("combined",recipe["candidate_k"],True)]
        if phase=="search":
            items=tasks("cal",12);r["runs"]=[]
            for label,k,blend in variants:
                if not enough(1800):break
                r["runs"].append(suite(label,items,k,blend,reserve=600))
            base=r["runs"][0];assert base["label"]=="baseline" and base["runtime_verified"] and base["completed"]>=10
            qualified=[x for x in r["runs"][1:] if x["runtime_verified"] and x["n"]==base["n"]==12 and x["completed"]>=10]
            assert qualified,"no complete architectural candidate"
            for x in qualified:
                vals=[j for a,b in zip(base["results"],x["results"]) for j in log_agreement(a["logprobs"],b["logprobs"])]
                x["matched_prefix_js_mean"]=sum(vals)/len(vals) if vals else None;x["matched_prefix_positions"]=len(vals)
            # Select without accessing final test. Prefer retained accuracy, then lower divergence, then speed.
            best=max(qualified,key=lambda x:(x["correct"],-(x["matched_prefix_js_mean"] if x["matched_prefix_js_mean"] is not None else 1.),-x["seconds"]))
            r["checkpoint"]={"recipe":recipe,"selected":best["label"],"calibration_correct":best["correct"],"baseline_correct":base["correct"]}
            r["verified"]=True;emit("k3large_selected",selected=best["label"],correct=best["correct"],baseline=base["correct"])
        elif phase=="verify":
            items=tasks("final",24);selected=inputs["checkpoint"]["selected"];v=next(x for x in variants if x[0]==selected)
            r["runs"]=[suite("baseline",items,None,False,reserve=1200),suite(*[v[0],items,v[1],v[2]],reserve=180)]
            a,b=r["runs"];vals=[j for x,y in zip(a["results"],b["results"]) for j in log_agreement(x["logprobs"],y["logprobs"])]
            r["matched_prefix_js_mean"]=sum(vals)/len(vals) if vals else None;r["matched_prefix_positions"]=len(vals)
            r["verified"]=a["n"]==b["n"]==24 and a["completed"]>=22 and b["completed"]>=22 and a["runtime_verified"] and b["runtime_verified"]
            r["reconstructed"]=True;r["quality_delta"]=b["correct"]-a["correct"];r["selected"]=selected
        else:raise ValueError("unknown phase")
        assert load_gate(gates[target])[0]==old
        # The modified byte range is restored, and every temporary local shard is rehashed before cleanup.
        verified=[]
        for x in manifest:
            with (md/x["path"]).open("rb") as f:sha=hashlib.file_digest(f,"sha256").hexdigest()
            verified.append(sha==x["sha256"])
        r["original_shards_restored"]=all(verified);r["verified"]=r["verified"] and r["original_shards_restored"]
except Exception as e:err(phase,e)
r["elapsed_seconds"]=round(time.monotonic()-start,1)
emit("k3large_final",phase=phase,verified=r["verified"],elapsed_seconds=r["elapsed_seconds"],errors=r["errors"])
