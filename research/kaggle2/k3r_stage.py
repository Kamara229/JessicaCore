"""Kamara 1.0 K3-003R: structural transplantation and knowledge preservation, no specialist post-training yet."""
r.update(experiment="Kamara 1.0 K3-003R",phase=phase)
import copy
from huggingface_hub import HfApi
train_curr,valset,testset=protocol()
def merge_prior(model,torch):
    p=inputs["prior"];assert p["student_revision"]==seed["student_revision"]
    att=model.model.layers[-1].self_attn
    with torch.no_grad():
        for n in ("q_proj","v_proj"):
            getattr(att,n).weight.add_(decode(p["weights"][n+".b"],torch)@decode(p["weights"][n+".a"],torch))
def sha_module(m):
    h=hashlib.sha256()
    for n,v in sorted(m.state_dict().items()):h.update(n.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
def load_coder(torch,tok,revision=None):
    from transformers import AutoModelForCausalLM,AutoTokenizer
    id="Qwen/Qwen2.5-Coder-0.5B-Instruct"
    rev=revision or HfApi().model_info(id,timeout=30).sha
    ct=AutoTokenizer.from_pretrained(id,revision=rev,trust_remote_code=False)
    assert ct.get_vocab()==tok.get_vocab(),"tokenizer vocabulary not identical"
    probes=["Hello, world!", "print(2+3)", "Привет, мир!", "数值与文本"]
    assert all(ct.encode(x)==tok.encode(x) for x in probes)
    m=AutoModelForCausalLM.from_pretrained(id,revision=rev,torch_dtype=torch.float32,trust_remote_code=False).cpu().eval()
    return m,rev
def graft(model,coder,torch,mode="soft"):
    """Actual MLP structural replacement: two independently pretrained experts, token-level gate."""
    a=model.model.layers[-1].mlp;b=coder.model.layers[-1].mlp
    assert {k:tuple(v.shape) for k,v in a.state_dict().items()}=={k:tuple(v.shape) for k,v in b.state_dict().items()}
    assert model.config.hidden_size==coder.config.hidden_size and model.config.vocab_size==coder.config.vocab_size
    base_sha=sha_module(a);donor_sha=sha_module(b);assert base_sha!=donor_sha
    class SparseFFN(torch.nn.Module):
        def __init__(self,a,b):
            super().__init__();self.base=a;self.donor=copy.deepcopy(b);d=model.config.hidden_size;self.gate=torch.nn.Linear(d,2);self.a=torch.nn.Parameter(torch.randn(8,d)*.02);self.b=torch.nn.Parameter(torch.zeros(d,8));self.mode=mode;self.calls=[0,0];self.last_probs=None
            with torch.no_grad():self.gate.weight.zero_();self.gate.bias.copy_(torch.tensor([2.,-2.]))
        def forward(self,x):
            shape=x.shape;y=x.reshape(-1,shape[-1]);p=torch.softmax(self.gate(y),dim=-1);self.last_probs=p
            if self.mode=="base":return self.base(x)
            idx=p.argmax(dim=-1)
            if not self.training:
                self.calls[0]+=int((idx==0).sum());self.calls[1]+=int((idx==1).sum())
            if self.mode=="hard":
                out=torch.empty_like(y);a=(idx==0);b=~a
                if a.any():out[a]=self.base(y[a])
                if b.any():
                    z=y[b];out[b]=self.donor(z+(z@self.a.T)@self.b.T)
            else:out=p[:,0,None]*self.base(y)+p[:,1,None]*self.donor(y+(y@self.a.T)@self.b.T)
            return out.reshape(shape)
    for p in model.parameters():p.requires_grad_(False)
    for p in coder.parameters():p.requires_grad_(False)
    new=SparseFFN(a,b);model.model.layers[-1].mlp=new
    meta={"layer":len(model.model.layers)-1,"base_mlp_sha256":base_sha,"donor_mlp_sha256":donor_sha,"base_shapes":{k:list(v.shape) for k,v in a.state_dict().items()},"expert_count":2,"bridge_rank":8,"parameters":sum(p.numel() for p in model.parameters()),"active_experts_hard":1}
    return new,meta
def tensors(m):return {"gate.weight":m.gate.weight,"gate.bias":m.gate.bias,"bridge.a":m.a,"bridge.b":m.b}
def restore_arch(m,weights,torch):
    with torch.no_grad():
        for n,t in tensors(m).items():t.copy_(decode(weights[n],torch))
def measure(model,mod,tok,torch,items,tag,mode):
    mod.mode=mode;mod.calls=[0,0]
    out=evaluate(model,tok,torch,items);emit("k3r_eval",tag=tag,mode=mode,**metric(out),routes=mod.calls)
    return dict(results=out,metrics=metric(out),routes=list(mod.calls))
def transfer_fit(model,mod,ref,coder,tok,torch,rows):
    # No general SFT: existing parent/teacher distributions and hidden state targets dominate.
    opt=torch.optim.AdamW(list(tensors(mod).values()),lr=.001)
    rng=random.Random(31004);rows=list(rows);rng.shuffle(rows);stats=[];n=0;counts=Counter()
    for epoch in range(3):
        for row in rows:
            if not enough(1500):break
            p=prompt_ids(tok,torch,row["prompt"]);a=tok(row["answer"]+tok.eos_token,add_special_tokens=False,return_tensors="pt").input_ids
            ids=torch.cat((p,a),dim=1)
            if ids.shape[1]>256:continue
            teacher=coder if (row.get("domain") in ("code","math") or row.get("source")=="coder") else ref
            target="coder" if teacher is coder else "base"
            with torch.no_grad():
                t=teacher(input_ids=ids,output_hidden_states=True,use_cache=False)
                # Compare answer positions. Same vocabulary and tokenizer are verified.
                tl=t.logits[:,p.shape[1]-1:-1,:].float()
                tp=torch.softmax(tl/2,dim=-1);probs,indices=tp.topk(32,dim=-1);th=t.hidden_states[-1].detach()
                del t,tp,tl
            mod.mode="soft";model.train();opt.zero_grad()
            o=model(input_ids=ids,output_hidden_states=True,use_cache=False)
            sl=o.logits[:,p.shape[1]-1:-1,:].float();logp=torch.log_softmax(sl/2,dim=-1);selected=logp.gather(-1,indices)
            tail_t=(1-probs.sum(-1)).clamp_min(1e-8);tail_s=(1-selected.exp().sum(-1)).clamp_min(1e-8)
            kl=((probs*(probs.clamp_min(1e-8).log()-selected)).sum(-1)+tail_t*(tail_t.log()-tail_s.log())).mean()*4
            # Hidden-state MSE to the same teacher after token alignment, normalized by scale.
            hs=torch.nn.functional.mse_loss(o.hidden_states[-1].float(),th.float())/(th.float().square().mean()+1e-6)
            y=ids[:,p.shape[1]:]
            ce=torch.nn.functional.cross_entropy(sl.reshape(-1,sl.shape[-1]),y.reshape(-1))
            desired=1 if target=="coder" else 0
            route=-mod.last_probs[:,desired].clamp_min(1e-6).log().mean()
            loss=kl+.15*hs+.15*ce+.02*route
            assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(list(tensors(mod).values()),1.);opt.step()
            n+=1;counts[target]+=1
            if n%25==0:
                x=dict(step=n,loss=float(loss.detach()),kl=float(kl.detach()),hidden=float(hs.detach()),ce=float(ce.detach()),teacher_counts=dict(counts));stats.append(x);emit("k3r_transfer_step",**x)
        if not enough(1500):break
    model.eval();return dict(steps=n,teachers=dict(counts),history=stats)
try:
    assert r["cpu_only"]
    os.environ.update(CUDA_VISIBLE_DEVICES="",OMP_NUM_THREADS="4",OPENBLAS_NUM_THREADS="4",MKL_NUM_THREADS="4")
    torch,tok,model=load_student();merge_prior(model,torch)
    cp=inputs.get("architecture")
    coder,rev=load_coder(torch,tok,cp["coder_revision"] if cp else None)
    if phase=="transfer":
        # Reference retains K3-002 knowledge; the independent coder is both a weight donor and a teacher.
        ref=copy.deepcopy(model).eval()
        for p in ref.parameters():p.requires_grad_(False)
        mod,meta=graft(model,coder,torch)
        r["architecture"]=meta;r["coder_revision"]=rev;r["vocab_identical"]=True
        r["base_validation"]=measure(model,mod,tok,torch,valset,"base_validation","base")
        r["uncalibrated_validation"]=measure(model,mod,tok,torch,valset,"uncalibrated","soft")
        prev=seed["dataset"]+inputs["previous_data"]["dataset"];assert len(prev)==371
        # Use previously verified donor completions plus 250 diverse calibration rows, not skill expansion.
        rng=random.Random(31);cal=list(train_curr);rng.shuffle(cal);cal=cal[:250]
        rows=prev+cal;assert not {x["prompt"] for x in rows}&{x["prompt"] for x in valset+testset}
        r["rows"]=len(rows);r["sources"]=dict(Counter(x["source"] for x in rows))
        initial={k:encoded(v) for k,v in tensors(mod).items()};r["transfer"]=transfer_fit(model,mod,ref,coder,tok,torch,rows)
        weights={k:encoded(v) for k,v in tensors(mod).items()}
        changed=any(weights[k]["sha256"]!=initial[k]["sha256"] for k in weights)
        r["soft_validation"]=measure(model,mod,tok,torch,valset,"soft_after_transfer","soft")
        r["hard_validation"]=measure(model,mod,tok,torch,valset,"hard_after_transfer","hard")
        selected=max(("soft","hard"),key=lambda k:r[k+"_validation"]["metrics"]["correct"])
        r["checkpoint"]={"weights":weights,"architecture":meta,"coder_revision":rev,"student_revision":seed["student_revision"],"prior_run":50540233321,"selected_mode":selected}
        r["parameter_updates_verified"]=changed;r["verified"]=changed and r["transfer"]["steps"]>0 and len(r["transfer"]["teachers"])==2 and all(r[k+"_validation"]["metrics"]["n"]==50 for k in ("soft","hard"))
        emit("k3r_transfer_final",steps=r["transfer"]["steps"],selected=selected,verified=r["verified"])
    elif phase=="verify":
        mod,meta=graft(model,coder,torch)
        assert meta==cp["architecture"],"reconstructed model manifest mismatch"
        restore_arch(mod,cp["weights"],torch)
        # No teacher process remains in memory at inference. The donor expert is physically embedded in Kamara.
        del coder;gc.collect()
        r["architecture"]=meta;r["coder_revision"]=rev;r["reconstructed"]=True
        r["base_final"]=measure(model,mod,tok,torch,testset,"base_final","base")
        r["soft_final"]=measure(model,mod,tok,torch,testset,"soft_final","soft")
        r["hard_final"]=measure(model,mod,tok,torch,testset,"hard_final","hard")
        r["selected_mode"]=cp["selected_mode"]
        r["verified"]=all(r[k+"_final"]["metrics"]["n"]==100 for k in ("base","soft","hard")) and r["hard_final"]["routes"][1]>0
        r["standalone_inference"]=True
        r["structural_graft_verified"]=True
        r["note"]="Compact architectural prototype; no claim of large-model merger or 2 bpp yet."
    else:raise ValueError("unknown phase")
except Exception as e:err(phase,e)
r["elapsed_seconds"]=round(time.monotonic()-start,1)
emit("k3r_final",phase=phase,verified=r["verified"],elapsed_seconds=r["elapsed_seconds"],errors=r["errors"])
