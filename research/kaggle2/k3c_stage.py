# Appended to known K3-002 runtime helpers after isolated protocol definitions.
r.update(experiment="Kamara 1.0 K3-003",phase=phase)
curriculum_rows,validation,final_test=protocol()
def verified_old():
    d=seed["dataset"]+inputs["previous_data"]["dataset"]
    assert len(d)==371
    return d
def keyed_layout(model,extended=False):
    att=model.model.layers[-1].self_attn
    out={n:(att,n) for n in ("q_proj","v_proj")}
    if extended:
        att2=model.model.layers[-2].self_attn
        out.update({"prev."+n:(att2,n) for n in ("q_proj","v_proj")})
        out["mlp.down_proj"]=(model.model.layers[-1].mlp,"down_proj")
    return out
def install(model,torch,rank,extended=False):
    class Adapter(torch.nn.Module):
        def __init__(self,base):
            super().__init__();self.base=base;self.a=torch.nn.Parameter(torch.randn(rank,base.in_features)*.02);self.b=torch.nn.Parameter(torch.zeros(base.out_features,rank))
        def forward(self,x):return self.base(x)+(x@self.a.T)@self.b.T
    for p in model.parameters():p.requires_grad_(False)
    mods={}
    for name,(parent,field) in keyed_layout(model,extended).items():
        old=getattr(parent,field);assert not hasattr(old,"base")
        mods[name]=Adapter(old);setattr(parent,field,mods[name])
    return mods
def uninstall(model,mods,extended=False):
    for n,(p,f) in keyed_layout(model,extended).items():setattr(p,f,mods[n].base)
def initialize(mods,weights,torch):
    # Preserve old rank-4 deltas exactly, widen with zero B; new modules start at identity.
    with torch.no_grad():
        for n,m in mods.items():
            m.a.normal_(0,.02);m.b.zero_()
            if n+".a" in weights:
                a=decode(weights[n+".a"],torch);b=decode(weights[n+".b"],torch)
                rank=a.shape[0];assert rank<=m.a.shape[0] and a.shape[1]==m.a.shape[1] and b.shape[0]==m.b.shape[0]
                m.a[:rank].copy_(a);m.b[:,:rank].copy_(b)
def merge_checkpoint(model,torch,weights,extended):
    with torch.no_grad():
        for n,(parent,field) in keyed_layout(model,extended).items():
            if n+".a" in weights:getattr(parent,field).weight.add_(decode(weights[n+".b"],torch)@decode(weights[n+".a"],torch))
def fit_batch(model,tok,torch,mods,data,epochs,tag,until,reserve=120):
    params=[p for m in mods.values() for p in (m.a,m.b)];opt=torch.optim.AdamW(params,lr=.0008);rng=random.Random(31003)
    # Pre-tokenize data only once per fit; padding masked from loss.
    rows=[]
    for t in data:
        if time.monotonic()>until-reserve:break
        p=prompt_ids(tok,torch,t["prompt"])[0];a=tok(t["answer"]+tok.eos_token,add_special_tokens=False,return_tensors="pt").input_ids[0]
        ids=torch.cat((p,a));labels=ids.clone();labels[:len(p)]=-100
        if len(ids)<=256:rows.append((ids,labels))
    losses=[];seen=0;model.train()
    for _ in range(epochs):
        order=list(range(len(rows)));rng.shuffle(order)
        for i in range(0,len(order),4):
            if time.monotonic()>until-reserve or not enough(reserve):break
            examples=[rows[j] for j in order[i:i+4]];length=max(len(x[0]) for x in examples)
            ids=torch.full((len(examples),length),tok.eos_token_id,dtype=torch.long);labels=torch.full_like(ids,-100);mask=torch.zeros_like(ids)
            for k,(x,y) in enumerate(examples):ids[k,:len(x)]=x;labels[k,:len(y)]=y;mask[k,:len(x)]=1
            opt.zero_grad();loss=model(input_ids=ids,labels=labels,attention_mask=mask,use_cache=False).loss
            assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(params,1.);opt.step()
            losses.append(float(loss.detach()));seen+=len(examples)
            if len(losses)%50==0:emit("k3c_fit",tag=tag,steps=len(losses),examples=seen,loss=losses[-1])
    model.eval()
    return dict(steps=len(losses),examples=seen,loss_first=losses[:5],loss_last=losses[-5:])
def record(tag,model,tok,torch,items,select=None):
    out=evaluate(model,tok,torch,items,select);emit("k3c_eval",tag=tag,**metric(out));return out
def training_rows():
    old=verified_old();new=[dict(x) for x in curriculum_rows]
    donors=inputs.get("audit",{}).get("verified_donors",[])
    # Donor answers are used only if verified by independent executable gold labels.
    dmap={x["id"]:x for x in donors}
    for x in new:
        if x["id"] in dmap:x.update(answer=dmap[x["id"]]["answer"],source=dmap[x["id"]]["source"])
    out=old+new
    assert not {x["prompt"] for x in out}&{x["prompt"] for x in validation+final_test}
    return out
def checkpoint(weights,rank,extended,stats):
    return dict(student_revision=seed["student_revision"],weights=weights,rank=rank,extended=extended,stats=stats)
try:
    assert r["cpu_only"]
    os.environ.update(CUDA_VISIBLE_DEVICES="",OMP_NUM_THREADS="4",OPENBLAS_NUM_THREADS="4",MKL_NUM_THREADS="4")
    if phase=="audit":
        old=verified_old();prior=inputs["prior"];assert prior["rank"]==4 and prior["student_revision"]==seed["student_revision"]
        torch,tok,model=load_student();mods=install(model,torch,4);initialize(mods,prior["weights"],torch)
        r["reproduction"]=record("previous_combined",model,tok,torch,holdout)
        r["baseline_validation"]=record("previous_combined_validation",model,tok,torch,validation)
        # Reproduce K3-002 routed baseline on new final test; only used for final comparison, never training selection.
        r["baseline_final"]=record("previous_combined_final",model,tok,torch,final_test)
        oldspec=inputs.get("prior_specialists",{})
        if "technical" in oldspec and "language" in oldspec:
            def oldroute(t):initialize(mods,oldspec["language" if re.search("[А-Яа-яЁё]|file ",t["prompt"],re.I) else "technical"],torch)
            r["baseline_routed_final"]=record("previous_routed_final",model,tok,torch,final_test,oldroute)
        del model,mods,tok;gc.collect()
        r["curriculum"]={"synthetic":len(curriculum_rows),"prior":len(old),"validation":len(validation),"final":len(final_test),"domains":dict(Counter(x["domain"] for x in curriculum_rows))}
        r["verified_donors"]=[];r["donor_attempts"]=[]
        from huggingface_hub import HfApi
        api=HfApi()
        with tempfile.TemporaryDirectory(prefix="kamara-k3c-audit-",dir="/tmp") as tmp:
            root=Path(tmp)
            try:
                src,bin=setup_runtime(root)
                specs=[("coder","Qwen/Qwen2.5-Coder-7B-Instruct-GGUF","13fb94bfda8c8cf22497dc57b78f391a9acb426a","qwen2.5-coder-7b-instruct-q4_k_m.gguf","code",60),("reason","unsloth/DeepSeek-R1-Distill-Qwen-7B-GGUF","097680e4eed7a83b3df6b0bb5e5134099cadf1b0","DeepSeek-R1-Distill-Qwen-7B-Q4_K_M.gguf","math",60)]
                for key,repo,rev,filename,domain,limit in specs:
                    proc=None;md=root/key;md.mkdir()
                    try:
                        info=api.model_info(repo,revision=rev,files_metadata=True,timeout=40);entry=next(x for x in info.siblings if x.rfilename==filename)
                        run([sys.executable,"-c","from huggingface_hub import hf_hub_download;import sys;hf_hub_download(sys.argv[1],sys.argv[2],revision=sys.argv[3],local_dir=sys.argv[4])",repo,filename,rev,str(md)],1200)
                        fp=md/filename;assert fp.stat().st_size==entry.size
                        with fp.open("rb") as f:assert hashlib.file_digest(f,"sha256").hexdigest()==entry.lfs.sha256
                        proc=serve(bin,fp,root,thinking=key=="reason")
                        for t in [x for x in curriculum_rows if x["domain"]==domain][:limit]:
                            if not enough(600 if key=="reason" else 3300):break
                            try:
                                v=answer(t,key=="reason");r["donor_attempts"].append(dict(id=t["id"],source=key,correct=v["correct"],complete=v["complete"]))
                                if v["correct"] and v["complete"]:r["verified_donors"].append(dict(id=t["id"],answer=v["extracted"],source=key))
                            except Exception as e:r["donor_attempts"].append(dict(id=t["id"],source=key,error=type(e).__name__))
                            if len(r["donor_attempts"])%15==0:emit("k3c_donors",attempted=len(r["donor_attempts"]),accepted=len(r["verified_donors"]))
                    except Exception as e:err(key,e)
                    finally:stop(proc);shutil.rmtree(md,ignore_errors=True)
            except Exception as e:err("donor_runtime",e)
        r["verified"]=len(r["reproduction"])==len(holdout) and len(r["baseline_final"])==100
    elif phase=="train":
        torch,tok,model=load_student();prior=inputs["prior"]["weights"];data=training_rows()
        rng=random.Random(31);sample=list(data);rng.shuffle(sample);sample=sample[:1200]
        r["dataset_rows"]=len(data);r["sources"]=dict(Counter(x["source"] for x in data));r["candidates"]=[]
        winner=None
        for rank in (4,8,16):
            if not enough(2400):break
            mods=install(model,torch,rank);initialize(mods,prior,torch)
            initial=pack(mods);fit_result=fit_batch(model,tok,torch,mods,sample,1,"rank"+str(rank),min(deadline-1200,time.monotonic()+2400))
            weights=pack(mods);updated=any(weights[k]["sha256"]!=initial[k]["sha256"] for k in weights)
            out=record("rank"+str(rank),model,tok,torch,validation);score=metric(out)
            rec=dict(rank=rank,fit=fit_result,updated=updated,validation=score,results=out);r["candidates"].append(rec)
            if updated and score["n"]==len(validation) and (winner is None or score["correct"]>winner[0]):winner=(score["correct"],rank,weights)
            uninstall(model,mods)
        assert winner is not None
        best_score,rank,weights=winner
        # Broader training on last two attention layers and the last MLP projection.
        mods=install(model,torch,rank,extended=True);initialize(mods,weights,torch);before=pack(mods)
        f=fit_batch(model,tok,torch,mods,data,2,"expanded_layers",deadline-300,reserve=600)
        ext=pack(mods);out=record("expanded_layers",model,tok,torch,validation);score=metric(out)
        changed=any(ext[k]["sha256"]!=before[k]["sha256"] for k in ext)
        r["expanded_fit"]=dict(f,updated=changed,validation=score)
        r["expanded_validation"]=out
        if changed and score["n"]==len(validation) and score["correct"]>=best_score:
            r["checkpoint"]=checkpoint(ext,rank,True,f);r["selected"]="expanded"
        else:r["checkpoint"]=checkpoint(weights,rank,False,{"validation_correct":best_score});r["selected"]="rank_only"
        r["verified"]=True
        emit("k3c_selected",rank=rank,selected=r["selected"],validation=max(best_score,score["correct"] if changed and score["n"]==len(validation) else 0))
    elif phase=="route":
        torch,tok,model=load_student();trained=inputs["trained"];data=training_rows()
        merge_checkpoint(model,torch,trained["weights"],trained["extended"])
        r["combined_final"]=record("combined_final",model,tok,torch,final_test)
        r["combined_validation"]=record("combined_validation",model,tok,torch,validation)
        banks={}
        for d in DOMAINS:
            if not enough(960):break
            mods=install(model,torch,4);rows=[x for x in data if x.get("domain")==d];random.Random(31003).shuffle(rows)
            before=pack(mods);f=fit_batch(model,tok,torch,mods,rows[:300],1,"specialist_"+d,min(deadline-600,time.monotonic()+1000),reserve=150)
            after=pack(mods);f["updated"]=any(before[k]["sha256"]!=after[k]["sha256"] for k in before)
            r.setdefault("specialist_fit",{})[d]=f
            if f["updated"]:banks[d]=after
            uninstall(model,mods)
        assert len(banks)==5,"incomplete specialist bank"
        # Supervised prompt router is trained only on training split and uses text features at inference.
        X=torch.tensor([features(x["prompt"]) for x in curriculum_rows]);Y=torch.tensor([DOMAINS.index(x["domain"]) for x in curriculum_rows])
        classifier=torch.nn.Linear(X.shape[1],len(DOMAINS));opt=torch.optim.AdamW(classifier.parameters(),lr=.04)
        for epoch in range(120):
            opt.zero_grad();loss=torch.nn.functional.cross_entropy(classifier(X),Y);loss.backward();opt.step()
        r["router"]={"domains":list(DOMAINS),"features":X.shape[1],"weights":classifier.weight.detach().tolist(),"bias":classifier.bias.detach().tolist(),"training_loss":float(loss.detach())}
        def choices(t):
            with torch.no_grad():return torch.softmax(classifier(torch.tensor(features(t["prompt"]))),dim=0).topk(2)
        r["router_validation_accuracy"]=sum(DOMAINS[int(choices(t).indices[0])]==t["domain"] for t in validation)/len(validation)
        r["router_final_accuracy"]=sum(DOMAINS[int(choices(t).indices[0])]==t["domain"] for t in final_test)/len(final_test)
        mods=install(model,torch,8)
        def select(t,two=False):
            top=choices(t);idxs=top.indices.tolist()[:2 if two else 1];vals=top.values.tolist()[:len(idxs)];scale=sum(vals)
            with torch.no_grad():
                for n,m in mods.items():
                    m.a.zero_();m.b.zero_()
                    for i,(idx,v) in enumerate(zip(idxs,vals)):
                        w=banks[DOMAINS[idx]];m.a[i*4:(i+1)*4].copy_(decode(w[n+".a"],torch));m.b[:,i*4:(i+1)*4].copy_(decode(w[n+".b"],torch)*(v/scale))
        r["routed_top1"]=record("routed_top1",model,tok,torch,final_test,lambda t:select(t,False))
        r["routed_top2"]=record("routed_top2",model,tok,torch,final_test,lambda t:select(t,True))
        r["specialists"]=banks
        r["verified"]=len(r["routed_top1"])==100 and len(r["routed_top2"])==100
        emit("k3c_router",validation_accuracy=r["router_validation_accuracy"],final_accuracy=r["router_final_accuracy"],specialists=len(banks))
    elif phase=="quant":
        torch,tok,model=load_student();trained=inputs["trained"]
        merge_checkpoint(model,torch,trained["weights"],trained["extended"]);r["adapter_merged_into_student"]=True
        with tempfile.TemporaryDirectory(prefix="kamara-k3c-quant-",dir="/tmp") as tmp:
            root=Path(tmp);hf=root/"hf";model.save_pretrained(hf,safe_serialization=True);tok.save_pretrained(hf);del model;gc.collect()
            src,bin=setup_runtime(root,quant=True)
            deps=root/"reader";run([sys.executable,"-m","pip","install","--quiet","--no-deps","--target",str(deps),str(src/"gguf-py")],180)
            env=os.environ.copy();env["PYTHONPATH"]=str(deps)+os.pathsep+env.get("PYTHONPATH","")
            base=root/"base.gguf";run([sys.executable,str(src/"convert_hf_to_gguf.py"),str(hf),"--outfile",str(base),"--outtype","f16"],900,env=env)
            corpus=root/"calibration.txt";corpus.write_text("\n\n".join(x["prompt"]+"\n"+x["answer"] for x in curriculum_rows[::8]),encoding="utf-8")
            matrix=root/"imatrix.gguf";r["imatrix_verified"]=False
            try:
                with (root/"imatrix.log").open("w") as log:
                    run(["cmake","--build",str(root/"build"),"--target","llama-imatrix","-j","4"],900,log)
                    run([str(bin/"llama-imatrix"),"-m",str(base),"-f",str(corpus),"-o",str(matrix),"-c","512","--chunks","16","-t","4"],1800,log)
                assert matrix.exists() and matrix.stat().st_size>100
                r["imatrix_verified"]=True;emit("k3c_imatrix",bytes=matrix.stat().st_size)
            except Exception as e:
                err("imatrix",e);emit("k3c_imatrix_tail",lines=(root/"imatrix.log").read_text(errors="replace").splitlines()[-12:])
            helptext=subprocess.run([str(bin/"llama-quantize"),"--help"],capture_output=True,text=True,timeout=30)
            h=helptext.stdout+helptext.stderr
            variants=[("F16","F16",[]),("Q8_0","Q8_0",[]),("Q4_K_M","Q4_K_M",[]),("Q3_K_M","Q3_K_M",[]),("Q2_K","Q2_K",[])]
            if r["imatrix_verified"]:
                variants.append(("IQ2_XXS","IQ2_XXS",["--imatrix",str(matrix)]))
                if "--token-embedding-type" in h:variants.append(("IQ2_XXS_embed_Q2_K","IQ2_XXS",["--imatrix",str(matrix),"--token-embedding-type","Q2_K"]))
            elif "--token-embedding-type" in h:variants.append(("Q2_K_embed_Q2_K","Q2_K",["--token-embedding-type","Q2_K"]))
            r["quantization"]=[];r["quantization_scope"]="merged common adapter only; routed banks not included"
            sys.path.insert(0,str(deps));from gguf import GGUFReader
            for label,kind,flags in variants:
                if not enough(360):break
                p=None;fp=base if label=="F16" else root/(label+".gguf")
                try:
                    if label!="F16":
                        with (root/"quant.log").open("w") as log:run([str(bin/"llama-quantize"),*flags,str(base),str(fp),kind,"4"],900,log)
                    reader=GGUFReader(str(fp));physical=sum(prod(int(x) for x in t.shape) for t in reader.tensors)
                    groups={}
                    for t in reader.tensors:
                        g="embedding" if "token_embd" in t.name else "output" if t.name=="output.weight" else "other";v=groups.setdefault(g,[0,0]);v[0]+=prod(int(x) for x in t.shape);v[1]+=int(t.n_bytes)
                    del reader
                    p=serve(bin,fp,root);out=[]
                    for t in final_test:
                        if not enough(120):break
                        try:out.append(answer(t))
                        except Exception as e:out.append(dict(id=t["id"],correct=False,strict=False,error=type(e).__name__))
                    rec=dict(kind=label,bytes=fp.stat().st_size,parameters=physical,bpp=8*fp.stat().st_size/physical,groups=groups,results=out,**metric(out))
                    r["quantization"].append(rec);emit("k3c_quant",kind=label,bytes=rec["bytes"],bpp=rec["bpp"],n=rec["n"],correct=rec["correct"])
                except Exception as e:
                    err(label,e)
                    if (root/"quant.log").exists():emit("k3c_quant_tail",kind=label,lines=(root/"quant.log").read_text(errors="replace").splitlines()[-12:])
                finally:
                    stop(p)
                    if fp!=base and fp.exists():fp.unlink()
            baseline=next((x for x in r["quantization"] if x["kind"]=="F16"),None)
            r["verified"]=bool(baseline and baseline["n"]==100 and any(x["kind"]!="F16" and x["n"]==100 for x in r["quantization"]))
    else:raise ValueError("unknown phase")
except Exception as e:err(phase,e)
r["elapsed_seconds"]=round(time.monotonic()-start,1)
emit("k3c_final",phase=phase,verified=r["verified"],elapsed_seconds=r["elapsed_seconds"],errors=r["errors"])
