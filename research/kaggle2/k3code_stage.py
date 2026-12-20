# Appended after immutable model loading in k3large_stage.py.
        assert ne==512 and nk==10 and int(meta["qwen4exp.block_count"])==48
        target=24;candidate_k=12
        r["diagnostic"]="coding-only";r["architecture"]={"baseline_k":nk,"candidate_k":candidate_k,"target":target}
        first=md/entries[0].rfilename
        args=[str(server),"-m",str(first),"--load-mode","mmap","--n-gpu-layers","0","--ctx-size","1024","--parallel","1","--batch-size","32","--ubatch-size","16","--threads","4","--no-warmup","--host","127.0.0.1","--port","18089"]
        for flag,values in (("--fit",["off"]),("--threads-batch",["4"]),("--no-kv-offload",[]),("--reasoning-budget",["64"]),("--reasoning-format",["deepseek"]),("--cache-ram",["0"])):
            if flag in h:args += [flag]+values
        assert "--reasoning" in h and "--reasoning-budget" in h
        args+=["--reasoning","on"]
        def ask(task,thinking,timeout):
            payload=dict(messages=[dict(role="user",content=task["prompt"])],temperature=0,seed=12345,max_tokens=224 if "tests" in task else 112,stream=False,chat_template_kwargs={"enable_thinking":thinking})
            req=urllib.request.Request("http://127.0.0.1:18089/v1/chat/completions",data=json.dumps(payload).encode(),headers={"Content-Type":"application/json"})
            with urllib.request.urlopen(req,timeout=timeout) as z:ans=json.load(z)
            choice=ans["choices"][0];msg=choice["message"];s=msg.get("content") or ""
            return dict(answer=s,complete=choice.get("finish_reason")=="stop",finish=choice.get("finish_reason"),thinking_confirmed=bool((msg.get("reasoning_content") or "").strip()),tokens=ans.get("usage",{}).get("completion_tokens",0))
        def suite(label,k,until):
            p=None;log=root/(label+".log");out=[];t0=time.monotonic();configured=False
            try:
                e=env.copy();e.pop("KAMARA_ROUTER_LAYER",None);e.pop("KAMARA_ROUTER_K",None)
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
                    # Warmup excluded from scoring and timing.
                    ask({"prompt":"What is 1+1? Answer with one integer."},False,min(300,budget()))
                    emit("k3code_ready",label=label)
                    # Interleave both thinking flags for each prompt; distribute domains across order.
                    indices=[0,3,6,9,1,4,7,10,2,5,8,11]
                    for i in indices:
                        if time.monotonic()>until-120 or p.poll() is not None:break
                        task=TASKS[i]
                        for thinking in (bool(i%2),not bool(i%2)):
                            if time.monotonic()>until-60 or p.poll() is not None:break
                            begin=time.monotonic()
                            try:
                                rec=ask(task,thinking,min(600,max(10,int(until-time.monotonic()-30))))
                                rec.update(evaluate(task,rec["answer"]))
                                rec["correct"]=rec["correct"] and rec["complete"]
                            except Exception as ex:rec=dict(complete=False,correct=False,error=type(ex).__name__,thinking_confirmed=False)
                            rec.update(id=task["id"],domain=task["domain"],thinking=thinking,seconds=round(time.monotonic()-begin,3))
                            out.append(rec);emit("k3code_answer",label=label,**{j:rec[j] for j in ("id","domain","thinking","complete","correct","seconds","thinking_confirmed")})
                marker=f"KAMARA_ROUTER_ACTIVE layer={target} k={k}"
                configured=(k is None) or marker in log.read_text(errors="replace")
            except Exception as ex:err(label,ex)
            finally:
                if p and p.poll() is None:
                    os.killpg(p.pid,signal.SIGTERM)
                    try:p.wait(timeout=15)
                    except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
                if log.exists():emit("k3code_tail",label=label,lines=log.read_text(errors="replace").splitlines()[-6:])
            return dict(label=label,runtime_verified=configured,results=out)
        until=time.monotonic()+(deadline-time.monotonic()-300)/2
        r["runs"]=[suite("Qwen",None,until),suite("Kamara",candidate_k,deadline-240)]
        def summarize(run):
            summary={}
            for thinking in (False,True):
                for domain in ("trace","semantics","synthesis","repair"):
                    a=[x for x in run["results"] if x["thinking"]==thinking and x["domain"]==domain]
                    summary[f"{thinking}:{domain}"]=dict(attempted=len(a),completed=sum(bool(x["complete"]) for x in a),correct=sum(bool(x["correct"]) for x in a),thinking_confirmed=sum(bool(x["thinking_confirmed"]) for x in a))
            return summary
        for a in r["runs"]:a["summary"]=summarize(a)
        # Evidence of shard integrity, not a new checkpoint.
        verified=[]
        for x in manifest:
            with (md/x["path"]).open("rb") as f:sha=hashlib.file_digest(f,"sha256").hexdigest()
            verified.append(sha==x["sha256"])
        r["original_shards_restored"]=all(verified)
        r["verified"]=r["original_shards_restored"] and all(a["runtime_verified"] and len(a["results"])>0 for a in r["runs"])
        r["complete_matrix"]=all(len(a["results"])==2*len(TASKS) for a in r["runs"])
except Exception as e:err(phase,e)
r["elapsed_seconds"]=round(time.monotonic()-start,1)
emit("k3code_final",verified=r["verified"],complete_matrix=r.get("complete_matrix"),elapsed_seconds=r["elapsed_seconds"],errors=r["errors"])
