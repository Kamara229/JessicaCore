"""End-to-end physical V009c one-pass native inference parity.
Actual original Torch forward, no isolated hand-reconstructed reference.
All native computations from token IDs through both full-vocabulary vectors.
Tokenizer still external; no autoregressive or J7 certification in this gate."""
import argparse,json,hashlib,struct,subprocess,time
from pathlib import Path
import numpy as np
import torch
from safetensors.torch import save_file
from ..lineage import load_parent
from .baseline import apply_packet,C_SHA
from .memory_audit import prompt,inventory
from .native_core_test import BANK_SHA
from .native_nra_graph_test import export
from .native_nra_joint_export import export_joint
from .native_inference import native_no_grad
from .runtime_architecture import runtime_scope
from research.calibri2.fusion_growth.g30_l6_parallel_preflight import digest
from research.calibri2.fusion_growth.f21_native_cpu_integration import prompt_features

def metric(z,v):
    assert z.shape==v.shape and np.isfinite(z).all() and np.isfinite(v).all()
    d=(z-v).astype(np.float64)
    return {"max_abs":float(np.max(np.abs(d))),"relative_l2":float(np.linalg.norm(d)/max(1e-12,np.linalg.norm(v.astype(np.float64))))}

@torch.no_grad()
def run(g05,f08,parent,c,bank,prior,joint,out,target):
    torch.set_num_threads(2);torch.manual_seed(20270208)
    out.mkdir(parents=True,exist_ok=False)
    restored,l6,slot,balance,tok,raw,bpp=load_parent(g05,f08,parent)
    st=restored[0];model=st[0];child=st[5]
    packet=(c/"v009_candidate.safetensors").read_bytes()
    assert digest(packet)==C_SHA;apply_packet(st,l6,slot,balance,packet)
    inv,params,sources=inventory(restored,(l6,slot,balance))
    versions={i:p._version for i,p in params.items()}
    assert len(sources)==409
    old=json.loads((prior/"NATIVE_CORE_REPORT.json").read_text())
    j=json.loads((joint/"NATIVE_NRA_GRAPH_REPORT.json").read_text())
    assert old["parent_sha"]==j["parent_sha"]==C_SHA and old["bank_sha"]==BANK_SHA
    assert old["tokens"]==j["tokens"]==target and j["joint"] is True
    matrix=bank/"V009C_MATRIX_BANK.c3pk"
    assert hashlib.sha256(matrix.read_bytes()).hexdigest()==BANK_SHA
    graph_path=out/"NRA_GRAPH_PLAN.bin";joint_path=out/"NRA_JOINT_PLAN.bin"
    proj=child.child;mid=proj.child
    banks=[model.model.g03_expanded_regions["causal"],model.model.g05_expanded_regions["causal"]]
    export(proj,mid.shadow.unified.nra3_neural_weights,graph_path,banks)
    export_joint(st,mid,joint_path)
    assert graph_path.read_bytes()==(joint/graph_path.name).read_bytes()
    assert joint_path.read_bytes()==(joint/joint_path.name).read_bytes()
    balance_path=out/"NRA_BALANCE.bin"
    balance_path.write_bytes(struct.pack("<f",float(balance.logits[1])))
    q,p=prompt(tok,target);assert len(p)==target
    assert (prior/"INPUT_IDS.bin").read_bytes()==struct.pack("<"+"I"*(target+1),target,*p)
    capture={}
    def raw_hook(m,a,o):
        assert "raw" not in capture
        capture["raw"]=o.detach().clone().reshape(-1)
    def capped_hook(m,a,o):
        assert "applied" not in capture
        capture["applied"]=o.detach().clone().reshape(-1)
    def l7_hook(m,a):
        capture["L7_input"]=a[0].detach().clone().reshape(-1)
    hraw=child.register_forward_hook(raw_hook)
    try:
        with runtime_scope(st,l6,balance):
            hc=child.register_forward_hook(capped_hook)
            hh=model.model.layers[6].register_forward_pre_hook(l7_hook)
            try:
                begin=time.perf_counter()
                ref=native_no_grad(st,p,prompt_features(tok,q),slot)
                reference_seconds=time.perf_counter()-begin
            finally:hc.remove();hh.remove()
    finally:hraw.remove()
    assert set(capture)=={"raw","applied","L7_input"}
    assert capture["raw"].shape==capture["applied"].shape==(320,)
    assert capture["L7_input"].shape==(target*320,)
    assert float(capture["applied"].norm())>0
    root=Path(__file__).parent;exe=out/"native_core"
    subprocess.run(["cc","-O3","-march=native","-ffp-contract=off","-fopenmp",
        "-DC3_GT","-DC3_ADAPTERS","-DC3_LEGACY","-DC3_NRA_ONPATH",
        *[str(root/n) for n in ("native_core_main.c","native_core.c","native_bank.c","packed_kernel.c",
          "native_tunnel.c","native_adapters.c","native_legacy.c","native_nra_project.c","native_nra_graph.c",
          "native_nra_structured.c","native_npa.c","native_nra_joint.c","native_nra_onpath.c")],
        "-lm","-o",str(exe)],check=True)
    result=out/"CORE_STATES.bin"
    start=time.perf_counter()
    proc=subprocess.run([str(x.resolve()) for x in (exe,matrix,prior/"CORE_PLAN.bin",prior/"INPUT_IDS.bin",result,
        prior/"GT_PLAN.bin",prior/"ADAPTER_PLAN.bin",prior/"LEGACY_PLAN.bin",graph_path,joint_path,balance_path)],
        check=True,capture_output=True,text=True)
    seconds=time.perf_counter()-start
    print(proc.stdout,flush=True)
    def stats(key):return json.loads(proc.stdout.split(key+" ",1)[1].splitlines()[0])
    native=stats("NATIVE_CORE");s2=stats("NATIVE_SLOT");onpath=stats("NATIVE_ONPATH")
    assert native["used_matrices"]==409 and native["layers"]==12 and onpath["calls"]==1 and onpath["captured"]==6 and onpath["early_workspace_released"]
    data=np.fromfile(result,dtype="<f4");assert len(data)==13*target*320+2*49152+640
    offset=13*target*320
    zs=[data[offset+i*49152:offset+(i+1)*49152] for i in range(2)]
    metrics={"slot1":metric(zs[0],ref[0].reshape(-1).numpy()),
             "slot2":metric(zs[1],ref[1].reshape(-1).numpy()),
             "L7_input":metric(data[6*target*320:7*target*320],capture["L7_input"].numpy()),
             "raw":metric(data[-640:-320],capture["raw"].numpy()),
             "applied":metric(data[-320:],capture["applied"].numpy())}
    top=[int(z.argmax()) for z in zs];ref_top=[int(x.argmax()) for x in ref]
    assert top==[native["top_id"],s2["top_id"]]
    report={**native,**onpath,"slot_top_ids":top,"reference_top_ids":ref_top,
        "metrics":metrics,"parent_sha":C_SHA,"bank_sha":BANK_SHA,"seconds":seconds,
        "reference_seconds":reference_seconds,"native_model_data_bytes":sum(x.stat().st_size for x in (
            matrix,prior/"CORE_PLAN.bin",prior/"GT_PLAN.bin",prior/"ADAPTER_PLAN.bin",prior/"LEGACY_PLAN.bin",graph_path,joint_path,balance_path)),
        "native_executable_bytes":exe.stat().st_size,"nra_applied_norm":float(capture["applied"].norm()),
        "previous_no_nra_peak_kib":old["peak_rss_kib"],"weights_unchanged":all(p._version==versions[i] for i,p in params.items()),
        "training_steps":0,"candidate_accepted":False,
        "limitations":"Single full-prefix S93 physical V009c forward including native NRA3/NPA1 on-path after bounded L6. Compares actual original hooked Torch model, not isolated core. External BPE token IDs, no native tokenizer, no KV cache or autoregressive generation, no J7. FP32 auxiliary fields exact export, all-in bpp not certified. Single-run time and process HWM include trace I/O."}
    (out/"NATIVE_ONPATH_REPORT.json").write_text(json.dumps(report,indent=2))
    print("NATIVE_ONPATH_REPORT",json.dumps(report),flush=True)
    assert report["weights_unchanged"] and top==ref_top
    assert all(m["max_abs"]<.002 and m["relative_l2"]<.002 for m in metrics.values()),metrics
    save_file({str(i):torch.from_numpy(z.copy()).reshape(1,-1) for i,z in enumerate(zs)},str(out/"LOGITS.safetensors"))
    result.unlink()

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for n in ("g05","f08","parent","c","bank","prior","joint","out"):p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--target",type=int,required=True)
    a=p.parse_args();run(a.g05,a.f08,a.parent,a.c,a.bank,a.prior,a.joint,a.out,a.target)
