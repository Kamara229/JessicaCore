# Appended after immutable model loading in k3large_stage.py.
        assert ne==512 and nk==10 and int(meta["qwen4exp.block_count"])==48
        target=24;candidate_k=12
        r["diagnostic"]="paired-2bpp";r["architecture"]={"baseline_k":nk,"candidate_k":candidate_k,"target":target}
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
                    cmd=args.copy();cmd[2]=str(first if label=="reference" else alternate)
                    p=subprocess.Popen(cmd,env=e,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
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
                    indices=list(range(len(TASKS)))
                    for i in indices:
                        if time.monotonic()>until-120 or p.poll() is not None:break
                        task=TASKS[i]
                        for thinking in ((False,True) if i<12 else (False,)):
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
        from gguf import GGMLQuantizationType
        from gguf.quants import dequantize
        shard=md/entries[2].rfilename
        book=np.zeros((1,18),np.uint8)
        book[:,:2]=np.array([1],dtype='<f2').view('u1')
        book[:,2:]=np.arange(16,dtype=np.uint8)
        levels=dequantize(book,GGMLQuantizationType.IQ4_NL).reshape(-1)[:16].astype('f4')
        reader=GGUFReader(str(shard))
        t=next(t for t in reader.tensors if t.name=="per_layer_token_embd.weight")
        assert t.tensor_type==GGMLQuantizationType.IQ4_NL and int(t.n_bytes)==28800138240
        offset=int(t.data_offset);size=int(t.n_bytes)
        assert 0<=shard.stat().st_size-offset-size<1024
        del t,reader
        field=None  # Release the final GGUF metadata mmap before removing the scratch copy.
        gc.collect()
        alt=root/"candidate";alt.mkdir()
        for x in entries[:2]:os.link(md/x.rfilename,alt/Path(x.rfilename).name)
        alternate=alt/first.name
        assert shutil.disk_usage(root).free>8_000_000_000
        archive=root/"ple.k5"
        sha=pack_ple(shard,offset,size,archive,levels,emit)
        header=json.dumps(dict(codec="K5-IQ4NL-512-v1",offset=offset,size=size,sha256=sha,unchanged=manifest[:2],router_layer=target,k=candidate_k),sort_keys=True).encode()
        (root/"manifest.k5").write_bytes(header)
        original=sum(x.size for x in entries)
        packed=original-shard.stat().st_size+archive.stat().st_size+len(header)
        r["storage"]=dict(bytes=packed,original=original,bpp=8*packed/total,sha256=sha,manifest=header.decode(),decoded_runtime_bytes=original,temporary=True)
        emit("physical_archive",**r["storage"])
        TASKS.extend(tasks("blind",20))
        r["runs"]=[]
        for label in ("reference","compressed"):
            if label=="compressed":
                assert r["runs"][0]["runtime_verified"] and len(r["runs"][0]["results"])==44
                # Only release the disposable, pinned download inside this session.
                gc.collect()
                assert shard.resolve().is_relative_to(root.resolve()) and not shard.is_symlink()
                assert shard.stat().st_nlink==1 and shard.name.endswith("-00003-of-00003.gguf")
                with shard.open("rb") as f:assert hashlib.file_digest(f,"sha256").hexdigest()==manifest[2]["sha256"]
                with archive.open("rb") as f:assert hashlib.file_digest(f,"sha256").hexdigest()==r["storage"]["sha256"]
                expected_size=shard.stat().st_size
                shard.unlink()
                emit("released_temp_ple",free=shutil.disk_usage(root).free)
                assert shutil.disk_usage(root).free>expected_size+1_000_000_000
                r["decoded_sha256"]=unpack_ple(archive,alt/shard.name,offset,size,expected_size,levels,emit)
                emit("decode_verified",sha256=r["decoded_sha256"])
            until=deadline-420 if label=="compressed" else time.monotonic()+(deadline-time.monotonic()-1500)/2
            result=suite(label,candidate_k,until)
            r["runs"].append(result)
            emit("suite_done",label=label,count=len(result["results"]),correct=score(result["results"]))
        expected={(t["id"],flag) for i,t in enumerate(TASKS) for flag in ((False,True) if i<12 else (False,))}
        ref,cand=[{(x["id"],x["thinking"]):x for x in z["results"]} for z in r["runs"]]
        r["complete_matrix"]=all(set(z)==expected and all(x["complete"] and x["thinking_confirmed"]==x["thinking"] for x in z.values()) for z in (ref,cand))
        r["regressions"]=[k for k in sorted(ref) if ref[k]["correct"] and not cand.get(k,{}).get("correct")]
        r["scores"]={z["label"]:score(z["results"]) for z in r["runs"]}
        # Evidence of shard integrity, not a new checkpoint.
        verified=[]
        for x in manifest[:2]:
            with (md/x["path"]).open("rb") as f:sha=hashlib.file_digest(f,"sha256").hexdigest()
            verified.append(sha==x["sha256"])
        r["unchanged_shards_verified"]=all(verified) and bool(r.get("decoded_sha256"))
        r["verified"]=r["unchanged_shards_verified"] and r["complete_matrix"] and not r["errors"] and all(z["runtime_verified"] for z in r["runs"])
        r["pilot_pass"]=r["verified"] and packed*8<=2*total and not r["regressions"]
        emit("paired_gate",scores=r["scores"],regressions=r["regressions"],pilot_pass=r["pilot_pass"])
except Exception as e:
    import traceback
    emit("failure_chain",details=traceback.format_exc()[-2500:])
    err(phase,e)
r["elapsed_seconds"]=round(time.monotonic()-start,1)
emit("k5_final",verified=r["verified"],elapsed_seconds=r["elapsed_seconds"],errors=r["errors"])
