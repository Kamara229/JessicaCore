"""Two-layer GPU preflight, actual native full-prefix TRAIN boundaries.
Reuse the validated grouped-gradient operator without changing physical ABI."""
import argparse,hashlib,json,os,time,statistics,gc
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from .baseline import C_SHA
from .native_core_test import BANK_SHA
from .native_full_batch_model import FullBatchModel
import struct
from .native_grouped_gradient import grouped

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def load(root,tail):
    m=json.loads((root/"MANIFEST.json").read_text())
    assert m["parent_sha"]==C_SHA and m["bank_sha"]==BANK_SHA
    assert all(sha(root/n)==v for n,v in m["files"].items())
    names=("V009C_MATRIX_BANK.c3pk","CORE_PLAN.bin","GT_PLAN.bin","ADAPTER_PLAN.bin","LEGACY_PLAN.bin","NRA_GRAPH_PLAN.bin","NRA_JOINT_PLAN.bin","NRA_BALANCE.bin")
    plans=[root/n for n in names];assert sha(plans[0])==BANK_SHA
    report=json.loads((tail/"NRA_JOINT_GRAD_REPORT.json").read_text())
    assert report["research_gate_pass"] and report["parent_sha"]==C_SHA and report["bank_sha"]==BANK_SHA
    meta=json.loads((root/"TRAIN_SPEED_META.json").read_text());assert meta["prefixes"]==268
    lookup={}
    for i,s,k,w in meta["samples"]:lookup.setdefault(i,[]).append((s,k,w))
    pick=sorted(set([0,1,2,3,5,7,*np.linspace(0,meta["prefixes"]-1,12,dtype=int).tolist()]))
    states=[];targets=[];refs=[]
    a=np.fromfile(tail/"EARLY_STATES.bin",dtype="<f4",offset=4);off=0
    with (tail/"EARLY_PREFIXES.bin").open("rb") as f:
        count=struct.unpack("<I",f.read(4))[0];assert count==len(pick)==17
        for i in pick:
            t=struct.unpack("<I",f.read(4))[0]
            states.append(torch.tensor(struct.unpack("<"+"I"*t,f.read(4*t))))
            targets.append(lookup[i])
            n=640+2*53248;refs.append(a[off:off+n].copy())
            off+=n+t*352+12*t*320+2*38*t+1394+320
        assert not f.read(1)
    assert off==a.size
    return plans,root/"VOCAB_RECIPE.bin",None,states,targets,refs

def run_arm(inputs,device,use_grouped,batched):
    plans,recipe,active,states,targets,refs=inputs
    torch.manual_seed(20270208);torch.set_num_threads(2)
    sync=torch.mps.synchronize if device=="mps" else lambda:None
    t=time.perf_counter()
    model=FullBatchModel(plans,recipe)
    if use_grouped:
        for l in model.layers:
            for m in l.ff:
                a=F.one_hot(m.codes.reshape(-1),num_classes=m.centers.shape[0]).T.contiguous().float()
                m.register_buffer("training_incidence",a,persistent=False);m.forward=grouped.__get__(m,type(m))
    model.to(device);states=[a.to(device) for a in states]
    core=[p for l in model.layers for p in l.parameters() if p.requires_grad]
    ps=core
    assert len(core)==432 and all(p.device.type==device for p in ps)
    opt=torch.optim.AdamW([{"params":core,"lr":.0003}],weight_decay=0.,foreach=False)
    incidence=sum(b.numel()*b.element_size() for n,b in model.named_buffers() if n.endswith("training_incidence"))
    with torch.no_grad():
        h,z=model(states[0]);r=refs[0]
        native_error=float((z.cpu()-torch.from_numpy(r[640:].reshape(2,53248))).abs().max())
        assert native_error<.002
        _,bz=model.batch_base(states[:4])
        batch_native_error=max(float((bz[j].cpu()-torch.from_numpy(refs[j][640:].reshape(2,53248))).abs().max()) for j in range(4))
        assert batch_native_error<.002,batch_native_error
    def loss(batch):
        terms=[];weights=[]
        zs=model.batch_base([states[j] for j in batch])[1] if batched else None
        for i,j in enumerate(batch):
            z=zs[i] if batched else model(states[j])[1];assert z.device.type==device
            for s,k,w in targets[j]:
                v=z[s:s+1];y=torch.tensor([k],device=device)
                ce=F.cross_entropy(v,y);rival=v.scatter(1,y[:,None],-torch.inf).amax()
                terms.append((ce+.5*float(w>=4)*F.relu(2.+rival-v[0,k]))*w);weights.append(w)
        return torch.stack(terms).sum()/sum(weights)
    sync();setup=time.perf_counter()-t
    opt.zero_grad(set_to_none=True);l=loss([0,4,8,12]);l.backward();sync()
    grad=torch.cat([p.grad.detach().reshape(-1) for p in ps]).cpu().numpy();assert np.isfinite(grad).all()
    initial=float(l.detach().cpu())
    times=[];losses=[];slots=0;tokens=0;peak=0
    for step in range(4):
        batch=[step,step+4,step+8,step+12];sync();t=time.perf_counter()
        opt.zero_grad(set_to_none=True);l=loss(batch);l.backward()
        torch.nn.utils.clip_grad_norm_(ps,5.,error_if_nonfinite=True);opt.step();sync()
        times.append(time.perf_counter()-t);losses.append(float(l.detach().cpu()))
        slots+=sum(len(targets[j]) for j in batch);tokens+=sum(states[j].shape[0] for j in batch)
        if device=="mps":peak=max(peak,torch.mps.driver_allocated_memory())
    assert np.isfinite(losses).all()
    r={"device":device,"grouped":use_grouped,"steps":4,"batched":batched,"batch_native_error":batch_native_error,"setup_seconds":setup,"fit_seconds":sum(times),"median_step_seconds":statistics.median(times),"slots_per_second":slots/sum(times),"prefix_tokens_per_second":tokens/sum(times),"initial_loss":initial,"losses":losses,"native_logit_maxabs":native_error,"trainable_scalars":sum(p.numel() for p in ps),"incidence_bytes":incidence,"sampled_driver_bytes":peak}
    return r,grad

def run(root,tail,out):
    out.mkdir(parents=True,exist_ok=False)
    assert os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK")=="0" and torch.backends.mps.is_available()
    inputs=load(root,tail)
    immutable=[*inputs[0],inputs[1],root/"MANIFEST.json",root/"TRAIN_SPEED_META.json",tail/"EARLY_STATES.bin",tail/"EARLY_PREFIXES.bin",tail/"NRA_JOINT_GRAD_REPORT.json"]
    hashes={p:sha(p) for p in immutable}
    reports={};comparisons={};ref,g=run_arm(inputs,"cpu",False,False);reports["cpu_serial"]=ref
    for name,device,use_grouped,batched in (("cpu_batched","cpu",False,True),("mps_serial_grouped","mps",True,False),("mps_batched_grouped","mps",True,True)):
        r,h=run_arm(inputs,device,use_grouped,batched);reports[name]=r
        comparisons[name]={"gradient_rel_l2":float(np.linalg.norm(g-h)/max(np.linalg.norm(g),1e-12)),"initial_loss_abs":abs(ref["initial_loss"]-r["initial_loss"]),"max_step_loss_abs":max(abs(a-b) for a,b in zip(ref["losses"],r["losses"])),"speed_vs_cpu":r["slots_per_second"]/ref["slots_per_second"],"same_scalars":r["trainable_scalars"]==ref["trainable_scalars"]}
        print("FULL_BATCH_ARM",name,json.dumps({"report":r,"comparison":comparisons[name]}),flush=True)
        gc.collect();torch.mps.empty_cache()
    ratio=reports["mps_batched_grouped"]["slots_per_second"]/reports["mps_serial_grouped"]["slots_per_second"]
    gates={"immutable":all(sha(p)==h for p,h in hashes.items()),"parity":all(c["gradient_rel_l2"]<.002 and c["initial_loss_abs"]<.002 and c["max_step_loss_abs"]<.05 and c["same_scalars"] for c in comparisons.values()),"batched_vs_mps_serial":ratio>=1.2,"batched_vs_cpu_serial":comparisons["mps_batched_grouped"]["speed_vs_cpu"]>=1.2}
    report={"parent_sha":C_SHA,"reports":reports,"comparisons":comparisons,"mps_batched_vs_serial":ratio,"gates":gates,"research_gate_pass":all(gates.values()),"candidate_accepted":False,"limitations":"Four matched steps, four full causal prefixes per step, same host. L1-L12 FFN trained, frozen slot heads and complete NRA/NPA path; vectorized independent causal attention, right padding, exact same objective; padding compute included, frozen attention/GT, no exported weights or native generation certification. Uses original V009c bank only, never diagnostic updated bank. GPU fallback disabled. Training memory only."}
    (out/"FULL_BATCH_REPORT.json").write_text(json.dumps(report,indent=2));print("FULL_BATCH_REPORT",json.dumps(report),flush=True)
    assert gates["immutable"]

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("input","tail","out"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();run(a.input,a.tail,a.out)
