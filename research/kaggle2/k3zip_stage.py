        assert ne==512 and nk==10 and int(meta["qwen4exp.block_count"])==48
        r["experiment"]="Kamara K3-005 compression";r["full_model_packed"]=False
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
        opts=[(2,6),(2,5),(4,8),(4,6),(4,5),(8,8)]
        if phase=="verify":opts=[tuple(inputs["selected"])]
        r["samples"]=[];books={}
        for d,bits in opts:
            if not enough(1500):break
            if phase=="verify":
                raw=base64.b64decode(inputs["book_b64"],validate=True)
                assert hashlib.sha256(raw).hexdigest()==inputs["book_sha256"]
                book=np.frombuffer(raw,"<f2").reshape(2**bits,d)
            else:book=train_zip(xtr,d,bits)
            books[(d,bits)]=book
            a=zip_pack(root/f"hold-{d}-{bits}.k35",hold_ids,xh,book,bits)
            a.update(training_rows=len(train_ids) if phase=="search" else 0,holdout_rows=len(hold_ids),source_rows=nr,reused_codebook=phase=="verify")
            r["samples"].append(a);emit("k35_ple_sample",**a)
        assert books
        # Exact byte-plane/entropy audit of representative MoE ranges by real quant type.
        import zstandard as zstd
        c=zstd.ZstdCompressor(level=7);dc=zstd.ZstdDecompressor()
        r["moe_samples"]=[]
        # Sample several tensors distributed across layers; no extrapolated saving counted as achieved.
        moe_path=md/entries[1].rfilename;rr=GGUFReader(str(moe_path))
        selected=[t for t in rr.tensors if "_exps.weight" in t.name]
        wanted=[selected[i] for i in sorted(set(np.linspace(0,len(selected)-1,12,dtype=int)))]
        from gguf.constants import GGML_QUANT_SIZES
        with moe_path.open("rb") as f:
            for t in wanted:
                _,bs=GGML_QUANT_SIZES[t.tensor_type]
                n=int(t.n_bytes);step=min(n//bs,262144)*bs
                archive=root/("moe-"+t.name+".k35x")
                src_hash=hashlib.sha256();dec_hash=hashlib.sha256()
                with archive.open("wb") as w:
                    w.write(struct.pack("<4sII",b"K35X",bs,3))
                    for pos in (0,(n//(2*bs))*bs,max(0,n-step)):
                        pos=min(pos,n-step);pos=(pos//bs)*bs;f.seek(int(t.data_offset)+pos);raw=f.read(step);assert len(raw)==step
                        planes=np.frombuffer(raw,np.uint8).reshape(-1,bs).T.copy().tobytes();enc=c.compress(planes)
                        mode=int(len(enc)<len(raw));payload=enc if mode else raw
                        w.write(struct.pack("<BIIQ",mode,len(payload),len(raw),pos));w.write(payload)
                        dec=np.frombuffer(dc.decompress(payload),np.uint8).reshape(bs,-1).T.copy().tobytes() if mode else payload
                        assert dec==raw;src_hash.update(raw);dec_hash.update(dec)
                    w.write(src_hash.digest())
                # Independently re-read actual persisted archive.
                with archive.open("rb") as z:
                    assert struct.unpack("<4sII",z.read(12))==(b"K35X",bs,3);sha=hashlib.sha256()
                    for _ in range(3):
                        mode,ln,rawlen,pos=struct.unpack("<BIIQ",z.read(17));data=z.read(ln)
                        raw=np.frombuffer(dc.decompress(data),np.uint8).reshape(bs,-1).T.copy().tobytes() if mode else data
                        assert len(raw)==rawlen;sha.update(raw)
                    assert z.read(32)==sha.digest()==src_hash.digest() and not z.read(1)
                a=dict(name=t.name,quant=t.tensor_type.name,source_bytes=3*step,archive_bytes=archive.stat().st_size,exact=True)
                r["moe_samples"].append(a);emit("k35_moe_sample",**a)
        totals={}
        for a in r["moe_samples"]:
            v=totals.setdefault(a["quant"],[0,0]);v[0]+=a["source_bytes"];v[1]+=a["archive_bytes"]
        r["moe_entropy_ratios"]={k:v[1]/v[0] for k,v in totals.items()}
        del rr,wanted,selected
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
            return dict(label=label,results=out,correct=sum(x["correct"] for x in out),completed=sum(x["complete"] for x in out),runtime_verified=configured,hits=hits,misses=misses,coverage=hits/max(1,hits+misses),original_fallback=archive is not None)
        r["runs"]=[]
        base=suite("baseline",limit=min(3000,budget(900)));r["runs"].append(base)
        assert base["runtime_verified"] and base["completed"]==len(selected_tasks) and trace.is_file()
        ids=np.unique(np.fromfile(trace,dtype="<u4"));assert len(ids)>0 and ids[-1]<nr
        xa=read_rows(ids);r["trace_unique_rows"]=len(ids);emit("k35_trace",unique_rows=len(ids))
        # Compare three levels including extreme target in search; independently verify selected format later.
        testopts=[(2,5),(4,8),(4,5)] if phase=="search" else opts
        testopts=[v for v in testopts if v in books]
        for j,(d,bits) in enumerate(testopts):
            if not enough(420):break
            book=books[(d,bits)];archive=root/f"live-{d}-{bits}.k35"
            rec=zip_pack(archive,ids,xa,book,bits);emit("k35_live_archive",**rec)
            a=suite(f"ple-{d}-{bits}",archive,limit=max(240,min(3000,budget(240)//(len(testopts)-j))))
            a.update(codec=[d,bits],archive=rec);r["runs"].append(a)
        # No claim of whole-model or native MoE compression. Select only qualified paired trial.
        eligible=[a for a in r["runs"][1:] if a["runtime_verified"] and a["completed"]==len(selected_tasks) and a["hits"]>0 and a["coverage"]>=.90]
        quality=[a for a in eligible if a["correct"]>=base["correct"] and all(not b["correct"] or c["correct"] for b,c in zip(base["results"],a["results"]))]
        r["qualified_candidates"]=len(quality)
        if eligible:
            chosen=min(quality,key=lambda a:a["archive"]["dense_payload_bpp"]) if quality else max(eligible,key=lambda a:(a["correct"],a["coverage"]))
            r["selected"]=chosen["codec"];r["selected_preserves_test_answers"]=chosen in quality
            raw=books[tuple(r["selected"])].tobytes()
            r["checkpoint"]={"selected":r["selected"],"quality_passed":r["selected_preserves_test_answers"],"book_b64":base64.b64encode(raw).decode(),"book_sha256":hashlib.sha256(raw).hexdigest()}
            emit("k35_selected",selected=r["selected"],quality_passed=r["selected_preserves_test_answers"],book_sha256=r["checkpoint"]["book_sha256"])
        r["verified"]=bool(eligible)
        checks=[]
        for x in manifest:
            with (md/x["path"]).open("rb") as f:sha=hashlib.file_digest(f,"sha256").hexdigest()
            checks.append(sha==x["sha256"])
        r["original_shards_restored"]=all(checks);r["verified"]=r["verified"] and r["original_shards_restored"]
except Exception as e:err(phase,e)
r["elapsed_seconds"]=round(time.monotonic()-start,1)
emit("k35_final",phase=phase,verified=r["verified"],elapsed_seconds=r["elapsed_seconds"],errors=r["errors"])
