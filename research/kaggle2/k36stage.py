        assert ne==512 and nk==10 and int(meta["qwen4exp.block_count"])==48
        r["experiment"]="Kamara K3-006 compression";r["full_model_packed"]=False
        from gguf import GGMLQuantizationType
        from gguf.quants import dequantize
        shard=md/entries[2].rfilename;reader=GGUFReader(str(shard))
        t=next(t for t in reader.tensors if t.name=="per_layer_token_embd.weight")
        nr=int(t.shape[1]);offset=int(t.data_offset)
        assert list(t.shape)==[160,320001536] and t.tensor_type==GGMLQuantizationType.IQ4_NL and t.n_bytes==nr*90
        del t,reader
        def read_rows(ids):
            a=np.empty((len(ids),90),np.uint8)
            with shard.open("rb") as f:
                for i,j in enumerate(ids):
                    f.seek(offset+int(j)*90);raw=f.read(90);assert len(raw)==90;a[i]=np.frombuffer(raw,np.uint8)
            return dequantize(a,GGMLQuantizationType.IQ4_NL).reshape(-1,160).astype(np.float32)
        # Separate deterministic training and holdout row blocks for codec quality.
        rng=np.random.default_rng(35005 if phase=="search" else 45005)
        starts=np.sort(rng.choice(np.arange(10000,nr-16000,16384),6,replace=False))
        train_ids=np.arange(starts[0],starts[0]+8192,dtype=np.uint32)
        hold_ids=np.concatenate([np.arange(j,j+4096,dtype=np.uint32) for j in starts[1:]])
        xtr=read_rows(train_ids);xh=read_rows(hold_ids)
        if phase=="verify":
            raw=base64.b64decode(inputs["book_b64"],validate=True)
            assert hashlib.sha256(raw).hexdigest()==inputs["book_sha256"]
            book=np.frombuffer(raw,"<f2").reshape(32,4)
        else:book=train_zip(xtr,4,5)
        pack=get_encoder(root,ENCODER)
        archive=root/"ple.k36";assert shutil.disk_usage(root).free>9500000000
        trial=pack(xh,book);decoded=unpack_dense(trial,book)
        rmse=float(np.linalg.norm(xh-decoded)/np.linalg.norm(xh))
        assert np.isfinite(rmse) and rmse<0.8
        emit("k36_holdout",relative_rmse=rmse)
        digest=hashlib.sha256();chunk=65536
        with shard.open("rb") as f,archive.open("wb") as w:
            f.seek(offset);buf=header(nr,book);w.write(buf);digest.update(buf)
            for i in range(0,nr,chunk):
                budget(1800)
                count=min(chunk,nr-i)
                a=np.frombuffer(f.read(count*90),np.uint8).reshape(count,90)
                x=dequantize(a,GGMLQuantizationType.IQ4_NL).reshape(count,160)
                buf=pack(x,book).tobytes();w.write(buf);digest.update(buf)
                if i%(chunk*128)==0:emit("k36_pack",rows=i+count,bytes=w.tell(),elapsed=int(time.monotonic()-start))
        assert archive.stat().st_size==280+27*nr
        with archive.open("rb") as f:assert hashlib.file_digest(f,"sha256").digest()==digest.digest()
        r["dense"]=dict(rows=nr,bytes=archive.stat().st_size,sha256=digest.hexdigest(),holdout_rmse=rmse,original_ple_bytes=nr*90,projected_model_bytes=66379180698-nr*90+archive.stat().st_size)
        emit("k36_dense",**r["dense"])
        if phase=="verify":
            r["same_archive"]=inputs["archive_sha256"]==digest.hexdigest()
        # Count exact compressed bytes for every expert block, including record headers.
        # The audit is streamed, not a loadable full-model package.
        if phase=="verify":
            import zstandard as zstd
            from gguf.constants import GGML_QUANT_SIZES
            c=zstd.ZstdCompressor(level=3);dc=zstd.ZstdDecompressor()
            r["moe"]=[];mfile=md/entries[1].rfilename;rr=GGUFReader(str(mfile))
            with mfile.open("rb") as f:
                for t in rr.tensors:
                    if "_exps.weight" not in t.name:continue
                    if not enough(4200):break
                    _,bs=GGML_QUANT_SIZES[t.tensor_type];left=int(t.n_bytes);assert left%bs==0
                    size=64+len(t.name.encode());f.seek(int(t.data_offset))
                    while left:
                        n=min(left,bs*65536);raw=f.read(n);assert len(raw)==n
                        planes=np.frombuffer(raw,np.uint8).reshape(-1,bs).T.copy().tobytes()
                        enc=c.compress(planes)
                        assert np.frombuffer(dc.decompress(enc),np.uint8).reshape(bs,-1).T.copy().tobytes()==raw
                        size+=min(len(enc),n)+17;left-=n
                    r["moe"].append(dict(name=t.name,source=int(t.n_bytes),packed=size))
                    if len(r["moe"])%12==0:emit("k36_moe",tensors=len(r["moe"]))
            del rr
            saved=sum(t["source"]-t["packed"] for t in r["moe"])
            r["moe_covered"]=sum(t["source"] for t in r["moe"])
            r["moe_complete"]=r["moe_covered"]==groups["MoE"][1]
            r["projected_with_moe"]=r["dense"]["projected_model_bytes"]-saved
            emit("k36_projection",covered=r["moe_covered"],complete=r["moe_complete"],projected_bytes=r["projected_with_moe"])
        # Actual inference with Kamara layer-24 topK=12 throughout.
        first=md/entries[0].rfilename
        args=[str(server),"-m",str(first),"--load-mode","mmap","--n-gpu-layers","0","--ctx-size","1024","--parallel","1","--batch-size","32","--ubatch-size","16","--threads","4","--no-warmup","--host","127.0.0.1","--port","18089"]
        for flag,values in (("--fit",["off"]),("--threads-batch",["4"]),("--no-kv-offload",[]),("--reasoning-budget",["64"]),("--reasoning-format",["deepseek"]),("--cache-ram",["0"])):
            if flag in h:args += [flag]+values
        if "--reasoning" in h:args+=["--reasoning","on"]
        def ask(task,timeout):
            payload=dict(messages=[dict(role="user",content=task["prompt"])],temperature=0,seed=12345,max_tokens=160 if "tests" in task else 48,stream=False,chat_template_kwargs={"enable_thinking":False})
            req=urllib.request.Request("http://127.0.0.1:18089/v1/chat/completions",data=json.dumps(payload).encode(),headers={"Content-Type":"application/json"})
            with urllib.request.urlopen(req,timeout=timeout) as z:ans=json.load(z)
            ch=ans["choices"][0];s=ch["message"].get("content") or ""
            a=dict(answer=s,complete=ch.get("finish_reason")=="stop",tokens=ans.get("usage",{}).get("completion_tokens",0));a.update(evaluate(task,s));a["correct"]=a["correct"] and a["complete"];return a
        if phase=="search":
            selected_tasks=[dict(t) for t in TASKS if t["id"] in ("semantics-1","semantics-2","write-1","write-2","fix-1","fix-2")]
            selected_tasks+= [dict(id="logic-a",domain="logic",prompt="All green cubes are empty. No empty cube contains a key. Can a green cube contain a key? Answer yes or no.",expected="no"),dict(id="ru-a",domain="ru",prompt="В строке указаны Тула, Казань, Омск. Какой город второй? Только название.",expected="Казань")]
        else:
            selected_tasks=[
              dict(id="new-write-1",domain="synthesis",prompt="Write Python solve(xs) returning the sum of all negative odd integers in xs. Return only the function, no imports.",tests=[([[-3,2,-5,-4]],-8),([[]],0),([[2,-2]],0),([[-1,-1]],-2)]),
              dict(id="new-write-2",domain="synthesis",prompt="Write Python solve(xs) returning a new list of the squares of all negative numbers, preserving order. Return only function.",tests=[([[-2,3,-4]],[4,16]),([[]],[]),([[1,0]],[])]),
              dict(id="new-fix-1",domain="repair",prompt="Fix Python function to return largest integer of a nonempty list including negative-only lists. Return only function.\ndef solve(xs):\n    best=0\n    for x in xs:\n        if x>best: best=x\n    return best",tests=[([[-4,-3]],-3),([[5,1]],5),([[0]],0)]),
              dict(id="new-fix-2",domain="repair",prompt="Fix function so it counts strings of length at least 3. Return only function.\ndef solve(xs):\n    return sum(len(x)>3 for x in xs)",tests=[([["a","abc","abcd"]],2),([[]],0),([["xxx"]],1)]),
              dict(id="new-sem-1",domain="semantics",prompt="Python: print(len(set([2,3,2,4]))). Only the integer.",expected="3"),
              dict(id="new-sem-2",domain="semantics",prompt="Python: print([1,2,3,4][1:3]). Answer exactly as Python prints.",expected="[2, 3]"),
              dict(id="new-logic",domain="logic",prompt="Every raven is a bird. No bird is a stone. Can a raven be a stone? yes or no.",expected="no"),
              dict(id="new-ru",domain="ru",prompt="Назови третий город в списке: Пермь, Тула, Омск, Москва. Только название.",expected="Омск"),
              dict(id="new-math",domain="math",prompt="What is 17 times 8 minus 5? Only the integer.",expected="131"),
              dict(id="new-context",domain="context",prompt="Log: red=8, blue=17, green=22. Which color has 17? Only color.",expected="blue")]
        if phase=="verify":
            selected_tasks.extend([dict(t) for t in TASKS if t["id"] in ("write-3","fix-3")])
        trace=root/"ple_ids.bin"
        def suite(label,archive=None,limit=2400):
            p=None;log=root/(label+".log");out=[];t0=time.monotonic();configured=False;hits=misses=0
            try:
                e=env.copy();e.update(KAMARA_ROUTER_LAYER="24",KAMARA_ROUTER_K="12")
                e.pop("K35_ARCHIVE",None);e.pop("K35_TRACE",None)
                if archive is None:e["K35_TRACE"]=str(trace)
                else:e["K35_ARCHIVE"]=str(archive)
                with log.open("w") as f:
                    p=subprocess.Popen(args,env=e,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
                    ready=False;until=min(time.monotonic()+limit,deadline-240)
                    while time.monotonic()<min(t0+900,until) and p.poll() is None:
                        try:
                            with urllib.request.urlopen("http://127.0.0.1:18089/health",timeout=3) as z:ready=z.status==200
                        except Exception:pass
                        if ready:break
                        time.sleep(3)
                    assert ready
                    for task in selected_tasks:
                        if time.monotonic()>until-90 or p.poll() is not None:break
                        b=time.monotonic()
                        try:a=ask(task,min(600,max(5,int(until-time.monotonic()-30))))
                        except Exception as ex:a=dict(answer="",complete=False,correct=False,error=type(ex).__name__)
                        a.update(id=task["id"],domain=task["domain"],seconds=round(time.monotonic()-b,3));out.append(a)
                        emit("k35_answer",label=label,id=a["id"],correct=a["correct"],complete=a["complete"],seconds=a["seconds"])
                configured="KAMARA_ROUTER_ACTIVE layer=24 k=12" in log.read_text(errors="replace")
            except Exception as ex:err(label,ex)
            finally:
                if p and p.poll() is None:
                    os.killpg(p.pid,signal.SIGTERM)
                    try:p.wait(timeout=15)
                    except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
                if log.exists():
                    lines=log.read_text(errors="replace");pairs=re.findall(r"K35_PLE hits=(\d+) misses=(\d+)",lines)
                    if pairs:hits=max(int(a) for a,b in pairs);misses=max(int(b) for a,b in pairs)
                    emit("k35_runtime",label=label,hits=hits,misses=misses,configured=configured)
            return dict(label=label,results=out,correct=sum(x["correct"] for x in out),completed=sum(x["complete"] for x in out),runtime_verified=configured,hits=hits,misses=misses,coverage=hits/max(1,hits+misses),original_fallback=False)
        r["runs"]=[]
        base=suite("baseline",limit=min(3000,budget(900)));r["runs"].append(base)
        assert base["runtime_verified"] and base["completed"]==len(selected_tasks) and trace.is_file()
        candidate=suite("dense-ple",archive,limit=min(3600,budget(300)));r["runs"].append(candidate)
        r["verified"]=bool(candidate["runtime_verified"] and candidate["hits"]>0 and candidate["misses"]==0 and len(candidate["results"])==len(selected_tasks))
        r["regressions"]=[b["id"] for b,c in zip(base["results"],candidate["results"]) if b["correct"] and not c["correct"]]
        r["quality_passed"]=r["verified"] and not r["regressions"] and candidate["completed"]==len(selected_tasks)
        raw=book.tobytes()
        r["checkpoint"]={"book_b64":base64.b64encode(raw).decode(),"book_sha256":hashlib.sha256(raw).hexdigest(),"archive_sha256":digest.hexdigest(),"quality_passed":r["quality_passed"]}
        emit("k36_quality",baseline=base["correct"],candidate=candidate["correct"],regressions=r["regressions"],passed=r["quality_passed"])
        checks=[]
        for x in manifest:
            with (md/x["path"]).open("rb") as f:sha=hashlib.file_digest(f,"sha256").hexdigest()
            checks.append(sha==x["sha256"])
        r["original_shards_restored"]=all(checks);r["verified"]=r["verified"] and r["original_shards_restored"]
except Exception as e:err(phase,e)
r["elapsed_seconds"]=round(time.monotonic()-start,1)
emit("k36_final",phase=phase,verified=r["verified"],elapsed_seconds=r["elapsed_seconds"],errors=r["errors"])

