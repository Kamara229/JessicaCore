"""Physical V009c native NRA3 graph stage. Real early hidden states from prior native core.
Compare to tiled reference and original full graph on same states. No injection or training."""
import argparse,json,hashlib,subprocess,time
from pathlib import Path
import numpy as np
import torch
from ..lineage import load_parent
from .baseline import apply_packet,C_SHA
from .native_core_test import BANK_SHA
from .nra_graph_tiled import last_graph
from research.calibri2.fusion_growth.g30_l6_parallel_preflight import digest

def export(proj,g,path,banks):
    assert sum(p.numel() for p in g.parameters())==53751
    assert proj.projection_enabled
    mini=list(g.mini_areas.values());assert len(mini)==8
    assert len(banks)==2 and len(proj.up._forward_hooks)==2
    assert all(b.down.weight.shape==(16,8) and b.up.weight.shape==(320,16) for b in banks)
    fields=[proj.down.weight,proj.up.weight,proj.mix_logits,proj.slot_gain,
        *[b.down.weight for b in banks],*[b.up.weight for b in banks],
        g.layer_router_logits,g.shared_hidden_projector.weight,g.combine_streams.weight,
        g.role_query.weight,g.role_key.weight,g.role_bilinear,g.role_attention_mix,
        g.event_memory_slots,g.memory_query.weight,g.event_state_head.weight,g.event_state_head.bias]
    for i,k in ((0,"weight"),(0,"bias"),(2,"weight"),(2,"bias")):
        fields.extend(getattr(m[i],k) for m in mini)
    fields.extend([g.morphology_fuse.weight,g.morph_to_nra2_miniareas.weight,g.morph_role_q.weight,
        g.morph_role_k.weight,g.morph_role_bilinear,g.source_relative_distance.weight,g.morph_role_scale])
    for m in (g.morph_upos,g.morph_case,g.morph_number,g.morph_voice):fields.extend((m.weight,m.bias))
    fields.extend([g.role_morph_affinity,g.role_morph_affinity_gate,g.structural_predicate_query.weight,
        g.structural_argument_key.weight,g.structural_role_bilinear,g.structural_native_BPE_distance.weight,
        g.structural_trust_gate])
    assert sum(w.numel() for w in fields)==5162+2*(16*8+320*16)+53751-33-8
    with path.open("wb") as f:
        for w in fields:
            assert torch.isfinite(w).all()
            f.write(w.detach().cpu().numpy().astype("<f4").tobytes())
    return path.stat().st_size

@torch.no_grad()
def run(g05,f08,parent,c,bank,prior,out,target,joint=False):
    torch.set_num_threads(2);torch.manual_seed(20270208)
    out.mkdir(parents=True,exist_ok=False)
    restored,l6,slot,balance,tok,raw,bpp=load_parent(g05,f08,parent)
    st=restored[0]
    packet=(c/"v009_candidate.safetensors").read_bytes()
    assert digest(packet)==C_SHA;apply_packet(st,l6,slot,balance,packet)
    proj=st[5].child;g=proj.child.shadow.unified.nra3_neural_weights
    versions={id(p):p._version for p in proj.parameters()}
    banks=[st[0].model.g03_expanded_regions["causal"],st[0].model.g05_expanded_regions["causal"]]
    plan=out/"NRA_GRAPH_PLAN.bin";nbytes=export(proj,g,plan,banks)
    root=Path(__file__).parent
    previous=json.loads((prior/"NATIVE_CORE_REPORT.json").read_text())
    assert previous["parent_sha"]==C_SHA and previous["bank_sha"]==BANK_SHA and previous["tokens"]==target
    bank_path=bank/"V009C_MATRIX_BANK.c3pk"
    assert hashlib.sha256(bank_path.read_bytes()).hexdigest()==BANK_SHA
    # Rebuild accepted-for-subsystem core on same runner; no foreign executable ABI.
    core=out/"native_core"
    subprocess.run(["cc","-O3","-march=native","-ffp-contract=off","-fopenmp","-DC3_GT","-DC3_ADAPTERS","-DC3_LEGACY",
      *[str(root/n) for n in ("native_core_main.c","native_core.c","native_bank.c","packed_kernel.c","native_tunnel.c","native_adapters.c","native_legacy.c")],"-lm","-o",str(core)],check=True)
    trace=out/"EARLY_TRACE.bin"
    proc=subprocess.run([str(x.resolve()) for x in (core,bank_path,prior/"CORE_PLAN.bin",prior/"INPUT_IDS.bin",trace,
       prior/"GT_PLAN.bin",prior/"ADAPTER_PLAN.bin",prior/"LEGACY_PLAN.bin")],check=True,capture_output=True,text=True)
    print(proc.stdout,flush=True)
    data=np.fromfile(trace,dtype="<f4")
    assert len(data)==13*target*320+2*49152
    early=torch.from_numpy(data[target*320:7*target*320].copy()).reshape(1,6,target,320)
    original=torch.cat((early,early[:,5:6].expand(-1,6,-1,-1)),dim=1)
    # Diagnose exact omission that invalidated first native port: two existing
    # causal expansion hooks. Verify explicitly without changing original hooks.
    from torch.nn import functional as F
    mixed=torch.einsum('ij,bjth->bith',proj.mix_logits.softmax(-1),early)
    compressed=F.gelu(proj.down(F.layer_norm(mixed,(320,))))
    base=F.linear(compressed,proj.up.weight)
    expanded=base
    for b in banks:expanded=expanded+b(compressed)
    gain=.05*proj.slot_gain.tanh().view(1,6,1,1)
    without_extra=torch.cat((early,original[:,6:]+gain*base),dim=1)
    explicit=torch.cat((early,original[:,6:]+gain*expanded),dim=1)
    h=proj.representation(original,contextual=True)
    explicit_error=float((explicit-h).abs().max())
    omitted_error=float((without_extra-h).abs().max())
    print('NRA_CAUSAL_HOOK_AUDIT',json.dumps({'explicit_error':explicit_error,'omitted_error':omitted_error,'banks':2}),flush=True)
    assert explicit_error<1e-6 and omitted_error>.002
    valid=torch.ones((1,target),dtype=torch.bool)
    ref=last_graph(g,h,valid)
    full=g(h,valid)
    refs=[h,ref.event_state_logits,ref.mini_area_logits,ref.memory_slot_attention,ref.last_arcs]
    original_refs=[h,full.event_state_logits,full.mini_area_logits,full.memory_slot_attention,full.role_arc_logits[:,:,-1,:]]
    old_delta=max(float((a-b).abs().max()) for a,b in zip(refs,original_refs))
    assert old_delta<.002,old_delta
    extra_sources=[];extra_flags=[];extra_args=[];joint_fields={}
    names=["projected","states","minis","memory","last_arcs"]
    if joint:
        from .native_nra_joint_export import export_joint,joint_reference
        mid=proj.child; joint_path=out/"NRA_JOINT_PLAN.bin"
        joint_fields["joint_plan_bytes"]=export_joint(st,mid,joint_path)
        extra_refs,err=joint_reference(mid,h,valid)
        refs.extend(extra_refs);names.extend(["components","midlayer_delta","actions","planning_trace","next_event"])
        joint_fields["original_vs_tiled_components_max_abs"]=err
        extra_sources=["native_nra_structured.c","native_npa.c","native_nra_joint.c"]
        extra_flags=["-DC3_NRA_JOINT"];extra_args=[str(joint_path.resolve())]
    exe=out/"native_nra_graph"
    subprocess.run(["cc","-O3","-ffp-contract=off",*extra_flags,*[str(root/n) for n in ("native_nra_graph_main.c","native_nra_project.c","native_nra_graph.c",*extra_sources)],"-lm","-o",str(exe)],check=True)
    dest=out/"GRAPH_OUTPUT.bin";start=time.perf_counter()
    proc=subprocess.run([str(exe.resolve()),str(target),str(plan.resolve()),str(trace.resolve()),str(dest.resolve()),*extra_args],check=True,capture_output=True,text=True)
    elapsed=time.perf_counter()-start
    print(proc.stdout.strip(),flush=True)
    stats=json.loads(proc.stdout.split("NATIVE_NRA_GRAPH ",1)[1].splitlines()[0])
    if joint:
        js=json.loads(proc.stdout.split("NATIVE_NRA_JOINT ",1)[1].splitlines()[0])
        assert js["plan_bytes"]==joint_fields["joint_plan_bytes"] and js["output_bytes"]==(960+320+12+96+6)*4
    assert stats["projector_bytes"]+stats["graph_plan_bytes"]==nbytes
    actual=np.fromfile(dest,dtype="<f4");offset=0;metrics={}
    for name,ref in zip(names,refs):
        v=ref.reshape(-1).numpy();z=actual[offset:offset+len(v)];offset+=len(v)
        d=(z-v).astype(np.float64)
        metrics[name]={"max_abs":float(np.max(np.abs(d))),"relative_l2":float(np.linalg.norm(d)/max(1e-12,np.linalg.norm(v.astype(np.float64))))}
    assert offset==len(actual)
    report={**stats,**joint_fields,"joint":joint,"seconds":elapsed,"parent_sha":C_SHA,"source":"native_core_actual_L1_L6",
        "native_graph_plan_bytes":nbytes,"causal_expansion_banks":2,"explicit_hook_max_abs":explicit_error,"omitted_hook_max_abs":omitted_error,"graph_reference_max_abs":old_delta,"metrics":metrics,
        "weights_unchanged":all(p._version==versions[id(p)] for p in proj.parameters()),
        "training_steps":0,"candidate_accepted":False,
        "limitations":"Isolated native causal projector plus event graph including morphology and structural last-row corrections. Native graph reads trace of real early layers, not yet in-process L6 injection. NPA1, structured interface, core-growth and midlayer gates remain to port. Exact FP32 export; no final bpp or J7. Peak RSS is graph-only process, not total model. No generation or quality claim."}
    if joint:report["limitations"]="Isolated native joint NRA3/NPA1 computes all three existing gated components from actual L1-L6 trace, including G03/G05 causal, semantic, binding and planning banks. No actual on-path injection yet, graph-only process memory, exact FP32 export, no full generation, J7 or bpp certification."
    (out/"NATIVE_NRA_GRAPH_REPORT.json").write_text(json.dumps(report,indent=2))
    print("NATIVE_NRA_GRAPH_REPORT",json.dumps(report),flush=True)
    assert report["weights_unchanged"]
    assert all(m["max_abs"]<.002 and m["relative_l2"]<.002 for m in metrics.values()),metrics
    trace.unlink();dest.unlink()

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for n in ("g05","f08","parent","c","bank","prior","out"):p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--target",type=int,required=True)
    p.add_argument("--joint",action="store_true")
    a=p.parse_args();run(a.g05,a.f08,a.parent,a.c,a.bank,a.prior,a.out,a.target,a.joint)
