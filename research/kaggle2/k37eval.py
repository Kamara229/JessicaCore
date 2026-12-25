"""Locked tests, calibrated expert traces, isolated partial-slice A/B."""
class K37Trace(dict):
    def __init__(self):
        super().__init__()
        self.counts=Counter()

def read37(path):
    out=K37Trace()
    if not path.is_file():return out
    with path.open("rb") as f:
        while True:
            hdr=f.read(16)
            if not hdr:break
            layer,proj,e,n=struct.unpack("<4i",hdr)
            assert layer in (0,4,18,31,47) and 0<=proj<3 and 0<=e<512 and 0<=n<=4096
            key=(layer,("down","gate","up")[proj],e)
            out.counts[key]+=1
            if n:
                v=np.frombuffer(f.read(n*4),dtype="<f4")
                assert len(v)==n and np.isfinite(v).all()
                if np.any(v):out.setdefault(key,[]).append(v)
    return out

def ask37(task,timeout):
    payload=dict(messages=[dict(role="user",content=task["prompt"])],temperature=0,seed=12345,
                  max_tokens=224 if "tests" in task else 56,stream=False,
                  chat_template_kwargs={"enable_thinking":False})
    req=urllib.request.Request("http://127.0.0.1:18089/v1/chat/completions",data=json.dumps(payload).encode(),
                               headers={"Content-Type":"application/json"})
    with urllib.request.urlopen(req,timeout=timeout) as z:ans=json.load(z)
    ch=ans["choices"][0];s=ch["message"].get("content") or ""
    a=dict(answer=s,complete=ch.get("finish_reason")=="stop",tokens=ans.get("usage",{}).get("completion_tokens",0))
    a.update(evaluate37(task,s));a["correct"]=bool(a["correct"] and a["complete"])
    return a

def suite37(label,selected,limit,archive=None,trace=None,slices=None):
    args=[str(server),"-m",str(md/entries[0].rfilename),"--load-mode","mmap","--n-gpu-layers","0","--ctx-size","1024",
          "--parallel","1","--batch-size","32","--ubatch-size","16","--threads","4","--no-warmup","--host","127.0.0.1","--port","18089"]
    for flag,values in (("--fit",["off"]),("--threads-batch",["4"]),("--no-kv-offload",[]),("--reasoning-budget",["64"]),
                        ("--reasoning-format",["deepseek"]),("--cache-ram",["0"]),("--reasoning",["on"])):
        if flag in h:args+=[flag]+values
    until=min(time.monotonic()+limit,deadline-430)
    out=[];peak=0;attempts=0;events=[];misses=hits=swaps=0;configured=True
    while len(out)<len(selected) and time.monotonic()<until-60 and attempts<2:
        p=None;attempts+=1;log=root/(label+str(attempts)+".log")
        e=env.copy();e.update(KAMARA_ROUTER_LAYER="24",KAMARA_ROUTER_K="12")
        for k in ("K35_ARCHIVE","K35_TRACE","K37_TRACE","K37_SLICES"):e.pop(k,None)
        if archive:e["K35_ARCHIVE"]=str(archive)
        if trace:e["K37_TRACE"]=str(trace)
        if slices:e["K37_SLICES"]=str(slices)
        try:
            with log.open("w") as f:
                p=subprocess.Popen(args,env=e,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
                start_wait=time.monotonic()
                while True:
                    if p.poll() is not None or time.monotonic()>=min(until-45,start_wait+780):raise RuntimeError("llama-server not ready")
                    try:
                        with urllib.request.urlopen("http://127.0.0.1:18089/health",timeout=4) as z:
                            if z.status==200:break
                    except OSError:pass
                    time.sleep(3)
                emit("k37_server",label=label,attempt=attempts,n=len(selected))
                for task in selected[len(out):]:
                    t0=time.monotonic()
                    if t0>=until-45:break
                    a=ask37(task,min(620,max(5,int(until-t0))))
                    a.update(id=task["id"],domain=task["domain"],seconds=round(time.monotonic()-t0,3))
                    out.append(a)
                    # Persist the complete result per task in the runner's JSONL, never inject answers into logs.
                    emit("k37_result",label=label,id=a["id"],correct=a["correct"],complete=a["complete"],
                         seconds=a["seconds"],tokens=a["tokens"],passed=a.get("passed"),total=a.get("total"),index=len(out))
                    try:
                        rss=re.search(r'VmHWM:\s*(\d+)',Path("/proc/%d/status"%p.pid).read_text())
                        if rss:peak=max(peak,int(rss[1]))
                    except OSError:pass
            break
        except Exception as ex:
            events.append(type(ex).__name__)
            emit("k37_server_retry",label=label,attempt=attempts,reason=events[-1],completed=len(out))
        finally:
            if p and p.poll() is None:
                try:os.killpg(p.pid,signal.SIGTERM);p.wait(timeout=12)
                except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait(timeout=8)
                except ProcessLookupError:pass
            lines=log.read_text(errors="replace") if log.exists() else ""
            if "KAMARA_ROUTER_ACTIVE layer=24 k=12" not in lines and out:configured=False
            reports=re.findall(r"K37_PLE requests=(\d+) hits=(\d+) misses=(\d+)",lines)
            if reports:
                requests0,hits0,misses0=map(int,reports[-1]);hits+=hits0;misses+=misses0
                configured &= requests0==hits0 and misses0==0
            routed=re.findall(r"K37_SWAP touched=(\d+)",lines)
            swaps+=max([int(x) for x in routed] or [0])
            if events and len(out)<len(selected):emit("k37_server_diagnostic",label=label,tail=[s[-210:] for s in lines.splitlines()[-5:]])
    verified=bool(configured and len(out)==len(selected) and (not archive or hits>0 and misses==0) and (not slices or swaps>0))
    seconds=sum(x["seconds"] for x in out)
    record=dict(label=label,results=out,planned=len(selected),completed=sum(x["complete"] for x in out),
                correct=sum(x["correct"] for x in out),runtime_verified=verified,
                ple_hits_observed=hits,ple_misses=misses,moe_swaps_observed=swaps,server_events=events,
                peak_rss_kib=peak,answer_seconds=seconds,output_tokens_per_second=sum(x["tokens"] for x in out)/max(seconds,1e-6))
    r["runs"].append(record)
    emit("k37_suite",**{k:v for k,v in record.items() if k!="results"})
    return record

def compare37(a,b):
    aa={x["id"]:x for x in a["results"]};bb={x["id"]:x for x in b["results"]}
    common=sorted(set(aa)&set(bb))
    full=bool(a["runtime_verified"] and b["runtime_verified"] and len(common)==a["planned"]==b["planned"])
    loss=[k for k in common if aa[k]["correct"] and not bb[k]["correct"]]
    gains=[k for k in common if bb[k]["correct"] and not aa[k]["correct"]]
    categories=sorted(set(aa[k]["domain"] for k in common))
    return dict(full=full,n=len(common),lost=loss,gained=gains,regression_free=bool(full and not loss),
                quality_passed=bool(full and not loss and a["completed"]==b["completed"]==len(common) and a["correct"]>0),
                by_domain={d:[sum(x[k]["correct"] for k in common if x[k]["domain"]==d) for x in (aa,bb)] for d in categories})

def collect37():
    # Calibration, selection and closed test prompts have disjoint IDs.
    path=root/"k37_calibration.bin"
    probe=suite37("activation", [t for t in TASKS if t["id"] in ("semantics-1","write-1","write-2","fix-1","fix-2")],
                  min(1400,budget(3300)),trace=path)
    a=read37(path)
    r["activation"]=dict(keys=len(a),events=sum(a.counts.values()),blocks=sorted(set(k[0] for k in a)),
                         prompts=probe["completed"],source="ggml_cpu_mul_mat_id")
    emit("k37_activation",**r["activation"])
    return a

def check37():
    rows=[]
    for item in manifest:
        with (md/item["path"]).open("rb") as f:rows.append(hashlib.file_digest(f,"sha256").hexdigest()==item["sha256"])
    r["original_shards_restored"]=len(rows)==3 and all(rows)
    return r["original_shards_restored"]

