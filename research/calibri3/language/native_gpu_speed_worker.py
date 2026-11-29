"""Physical compact L12 training: same Mac, CPU versus actual MPS.
No fallback, no deployment edits, no learned checkpoint export."""
import argparse,hashlib,json,os,platform,statistics,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from .baseline import C_SHA
from .native_core_test import BANK_SHA
from .native_training_acceleration import FastFullFFN

def run_arm(root,m,device,bsize):
    torch.manual_seed(20270208);torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    sync=torch.mps.synchronize if device=="mps" else lambda:None
    names=("V009C_MATRIX_BANK.c3pk","CORE_PLAN.bin","GT_PLAN.bin","ADAPTER_PLAN.bin","LEGACY_PLAN.bin","NRA_GRAPH_PLAN.bin","NRA_JOINT_PLAN.bin","NRA_BALANCE.bin")
    t=time.perf_counter()
    model=FastFullFFN([root/n for n in names],root/"VOCAB_RECIPE.bin",m["active"],True).to(device)
    traces=torch.from_numpy(np.load(root/"TRACES.npy")).to(device)
    idx,slot,y,w=[torch.tensor([s[i] for s in m["samples"]],device=device) for i in range(4)]
    opt=torch.optim.AdamW([{"params":model.heads.parameters(),"lr":.005},{"params":model.core_parameters(),"lr":.001}],weight_decay=0.,foreach=False)
    ps=[p for p in model.parameters() if p.requires_grad]
    assert all(p.device.type==device for p in ps) and model.training_tied_cache.device.type==device
    def loss(b):
        z=model(traces[idx[b]],slot[b])
        assert z.device.type==device
        ce=F.cross_entropy(z,y[b],reduction="none")
        gold=z.gather(1,y[b,None])[:,0];rival=z.scatter(1,y[b,None],-torch.inf).amax(-1)
        return ((ce+.5*(w[b]>=4).float()*F.relu(2.+rival-gold))*w[b]).sum()/w[b].sum()
    sync();setup=time.perf_counter()-t
    rng=torch.Generator().manual_seed(20270209)
    probe=torch.randperm(len(y),generator=rng)[:32].to(device)
    opt.zero_grad(set_to_none=True);l=loss(probe);l.backward();sync()
    grad=torch.cat([p.grad.detach().reshape(-1) for p in ps]).cpu().numpy()
    assert np.isfinite(grad).all()
    initial=float(l.detach().cpu())
    for _ in range(2):
        opt.zero_grad(set_to_none=True);loss(probe).backward();sync()
    rng=torch.Generator().manual_seed(20270210);times=[];losses=[];peak=0
    for _ in range(32):
        b=torch.randperm(len(y),generator=rng)[:bsize].to(device);sync();t=time.perf_counter()
        opt.zero_grad(set_to_none=True);l=loss(b);l.backward()
        torch.nn.utils.clip_grad_norm_(ps,5.,error_if_nonfinite=True);opt.step();sync()
        times.append(time.perf_counter()-t);losses.append(float(l.detach().cpu()))
        if device=="mps":peak=max(peak,torch.mps.driver_allocated_memory())
    assert np.isfinite(losses).all()
    return {"device":device,"batch":bsize,"setup_seconds":setup,"median_step_seconds":statistics.median(times),"step_seconds":sum(times),"samples_per_second":32*bsize/sum(times),"initial_loss":initial,"losses":losses,"trainable_scalars":sum(p.numel() for p in ps),"sampled_mps_driver_bytes":peak},grad

def run(root,out):
    out.mkdir(parents=True,exist_ok=False)
    manifest=json.loads((root/"MANIFEST.json").read_text())
    assert manifest["parent_sha"]==C_SHA and manifest["bank_sha"]==BANK_SHA
    def verify():return all(hashlib.sha256((root/n).read_bytes()).hexdigest()==v for n,v in manifest["files"].items())
    assert verify() and hashlib.sha256((root/"V009C_MATRIX_BANK.c3pk").read_bytes()).hexdigest()==BANK_SHA
    assert os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK")=="0"
    info={"platform":platform.platform(),"torch":torch.__version__,"mps_built":torch.backends.mps.is_built(),"mps_available":torch.backends.mps.is_available(),"fallback_disabled":True}
    (out/"DEVICE.json").write_text(json.dumps(info,indent=2));print("GPU_DEVICE",info,flush=True)
    assert info["mps_available"],"No actual MPS device"
    m=json.loads((root/"TRAIN_SPEED_META.json").read_text())
    reports={};comparisons={}
    for b in (32,128):
        a,g=run_arm(root,m,"cpu",b);c,h=run_arm(root,m,"mps",b)
        rel=float(np.linalg.norm(g-h)/max(np.linalg.norm(g),1e-12))
        comparisons[str(b)]={"initial_grad_rel_l2":rel,"initial_loss_abs":abs(a["initial_loss"]-c["initial_loss"]),"speedup":c["samples_per_second"]/a["samples_per_second"],"max_step_loss_abs":max(abs(x-y) for x,y in zip(a["losses"],c["losses"])),"same_trainable_scalars":a["trainable_scalars"]==c["trainable_scalars"]}
        reports[str(b)]={"cpu":a,"mps":c}
        print("GPU_COMPARISON",b,json.dumps(comparisons[str(b)]),flush=True)
        torch.mps.empty_cache()
    gates={"immutable_inputs":verify(),"initial_parity":all(x["initial_grad_rel_l2"]<.002 and x["initial_loss_abs"]<.002 and x["same_trainable_scalars"] for x in comparisons.values()),"trajectory_diagnostic":all(x["max_step_loss_abs"]<.05 for x in comparisons.values()),"same_batch32_speed":comparisons["32"]["speedup"]>=1.2}
    result={"device":info,"parent_sha":C_SHA,"reports":reports,"comparisons":comparisons,"gates":gates,"research_gate_pass":all(gates.values()),"candidate_accepted":False,"limitations":"32 steps per arm, real TRAIN-only boundary traces, earlier layers frozen. Same-host CPU vs MPS FP32 computation on compact trainable fields, no dense master. Batch128 is a separate throughput experiment, not convergence equivalence. Driver bytes sampled, not full process peak. No exported candidate, no runtime changes."}
    (out/"GPU_REPORT.json").write_text(json.dumps(result,indent=2));print("GPU_REPORT",json.dumps(result),flush=True)
    assert gates["immutable_inputs"]

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--input",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args();run(a.input,a.out)
