"""Physical tied recipe exporter and exact native expanded ABI gate.
No training; new rank4 correction is exactly zero as in migration parent.
All old IDs stay fixed; measure old prompt segmentation and new segmentation separately."""
import argparse,json,hashlib,struct,subprocess,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import load_file
from tokenizers import Tokenizer
from ..lineage import load_parent
from .baseline import apply_packet,C_SHA
from .memory_audit import inventory
from .native_core_test import BANK_SHA
from .native_inference import native_no_grad
from .runtime_architecture import runtime_scope
from .vocab_migration import appended_embedding
from .context_preflight import source
from .corpus import corpus
from research.calibri2.fusion_growth.g30_l6_parallel_preflight import digest,G05
from research.calibri2.fusion_growth.f21_native_cpu_integration import prompt_features
from research.calibri2.fusion_growth.g44_512_joint import suite
from contextlib import nullcontext

@torch.no_grad()
def recipe(path,weight,mapping,physical):
    c,s=weight.fields()
    assert weight.shape==(49152,320)
    codes=weight.codes.reshape(49152,40)
    target=physical.numpy().view(np.uint16)
    patches=0
    with path.open("wb") as f:
        f.write(struct.pack("<4sII",b"C3VX",1,len(mapping)))
        for i,item in enumerate(mapping):
            assert item["id"]==49152+i
            ids=item["legacy_ids"];assert 1<=len(ids)<=128 and all(0<=k<49152 for k in ids)
            x=torch.tensor(ids,dtype=torch.long)
            values=(c[codes[x]].reshape(len(ids),320)*s[x,None]).numpy()
            # C sums binary32 products sequentially in binary64 then rounds
            # once to binary32 and half. Preserve any physical Torch mean ties.
            mean=np.zeros(320,np.float64)
            for v in values:mean+=v.astype(np.float64)
            pred=(mean/len(ids)).astype(np.float32).astype(np.float16).view(np.uint16)
            ix=np.flatnonzero(pred!=target[i]).tolist()
            patches+=len(ix)
            f.write(struct.pack("<HH",len(ids),len(ix)))
            f.write(struct.pack("<"+"H"*len(ids),*ids))
            for j in ix:f.write(struct.pack("<HH",j,int(target[i,j])))
    return patches

@torch.no_grad()
def run(g05,f08,parent,c,bank,prior,onpath,sweep,migration,out,n):
    torch.set_num_threads(2);torch.manual_seed(20270208)
    out.mkdir(parents=True,exist_ok=False)
    restored,l6,slot,balance,tok,raw,bpp=load_parent(g05,f08,parent)
    st=restored[0];model=st[0]
    packet=(c/"v009_candidate.safetensors").read_bytes()
    assert digest(packet)==C_SHA;apply_packet(st,l6,slot,balance,packet)
    inv,params,sources=inventory(restored,(l6,slot,balance));versions={i:p._version for i,p in params.items()}
    assert len(sources)==409 and tok.eos_token_id==2
    previous=json.loads((onpath/"NATIVE_ONPATH_REPORT.json").read_text())
    assert previous["parent_sha"]==C_SHA and previous["bank_sha"]==BANK_SHA
    matrix=bank/"V009C_MATRIX_BANK.c3pk";assert hashlib.sha256(matrix.read_bytes()).hexdigest()==BANK_SHA
    plans=[matrix,*[prior/k for k in ("CORE_PLAN.bin","GT_PLAN.bin","ADAPTER_PLAN.bin","LEGACY_PLAN.bin")],
        *[onpath/k for k in ("NRA_GRAPH_PLAN.bin","NRA_JOINT_PLAN.bin","NRA_BALANCE.bin")]]
    assert sum(p.stat().st_size for p in plans)==previous["native_model_data_bytes"]
    d=sweep/str(n);mapping=json.loads((d/"NEW_ID_MAP.json").read_text())
    migration_report=json.loads((migration/"MIGRATION_REPORT.json").read_text())
    assert migration_report["parent_sha"]==C_SHA
    fields=load_file(str(migration/f"T{n}_INITIAL.safetensors"))
    physical=fields["shared_rows"];assert physical.dtype==torch.float16 and physical.shape==(n,320)
    assert fields["correction_up"].shape==(n,4) and fields["correction_bias"].shape==(n,)
    assert not torch.count_nonzero(fields["correction_up"]) and not torch.count_nonzero(fields["correction_bias"])
    assert len(mapping)==n
    weight=model.model.embed_tokens.source
    assert weight is model.lm_head.source
    assert all(tok.backend_tokenizer.decode(x["legacy_ids"])==x["text"] for x in mapping)
    path=out/"VOCAB_RECIPE.bin";patches=recipe(path,weight,mapping,physical)
    rows=physical.float()
    new=Tokenizer.from_file(str(d/"candidate_tokenizer.json"))
    assert new.get_vocab_size()==49152+n
    assert all(new.token_to_id(k)==i for k,i in tok.get_vocab().items())
    tr,_,_=suite(tok)
    inputs=[]
    for i,r in enumerate(tr[:32]):
        inputs.append({"id":f"replay-{i}","q":r["q"],"p":list(r["p"]),"features":r["features"],"expected":r["answer"],"split":"REPLAY"})
    for split,rr in corpus().items():
        for r in rr[:4]:inputs.append({**r,"p":source(tok,r["q"]),"features":prompt_features(tok,r["q"])})
    requests=[]
    for r in inputs:
        chat=tok.apply_chat_template([{"role":"user","content":r["q"]}],tokenize=False,add_generation_prompt=True)
        p2=new.encode(chat,add_special_tokens=False).ids
        assert new.decode(p2)==tok.backend_tokenizer.decode(r["p"])
        assert all(2<=len(p)<=256 for p in (r["p"],p2))
        requests.extend([(r,"base",r["p"],0),(r,"expanded_old_ids",r["p"],1),(r,"expanded_new_ids",p2,1)])
    req=out/"REQUESTS.bin"
    with req.open("wb") as f:
        f.write(struct.pack("<I",len(requests)))
        for _,_,p,mode in requests:f.write(struct.pack("<"+"I"*(len(p)+2),len(p),mode,*p))
    root=Path(__file__).parent;exe=out/"native_vocab"
    common=("native_architecture.c","native_core.c","native_bank.c","packed_kernel.c","native_tunnel.c","native_adapters.c","native_legacy.c","native_nra_project.c","native_nra_graph.c","native_nra_structured.c","native_npa.c","native_nra_joint.c","native_nra_onpath.c","native_vocab.c","native_language_head.c","native_copy_head.c")
    def build(dest,main):
        subprocess.run(["cc","-O3","-march=native","-ffp-contract=off","-fopenmp",
            *[str(root/k) for k in (main,*common)],"-lm","-o",str(dest)],check=True)
    build(exe,"native_vocab_main.c")
    # Charge the actual resident generation executable, not the offline tester.
    gen=out/"native_generation";build(gen,"native_generation_main.c")
    dest=out/"OUTPUT.bin";start=time.perf_counter()
    proc=subprocess.run([str(x.resolve()) for x in (exe,*plans,path,req,dest)],check=True,capture_output=True,text=True)
    elapsed=time.perf_counter()-start
    print(proc.stdout,flush=True)
    stats=json.loads(proc.stdout.split("NATIVE_VOCAB ",1)[1].splitlines()[0])
    actual=np.fromfile(dest,dtype="<f4");reconstructed=actual[:n*320].reshape(n,320)
    assert np.array_equal(reconstructed.astype(np.float16).view(np.uint16),physical.numpy().view(np.uint16))
    assert np.array_equal(reconstructed,rows.numpy())
    offset=n*320;records=[];base=None;max_error=0.;base_unchanged=0.;new_ids=0
    reference_start=time.perf_counter()
    for r,arm,p,mode in requests:
        width=49152+n*mode
        native=[actual[offset+i*width:offset+(i+1)*width] for i in range(2)];offset+=2*width
        captured=[]
        h=model.lm_head.register_forward_pre_hook(lambda m,a:captured.append(a[0][:,-1:,:].detach().clone()))
        try:
            with runtime_scope(st,l6,balance),(appended_embedding(model.model.embed_tokens,rows) if mode else nullcontext()):
                zz=native_no_grad(st,p,r["features"],slot)
        finally:h.remove()
        assert len(captured)==2
        refs=[torch.cat((z,F.linear(x[:,0,:],rows)),dim=-1) if mode else z for z,x in zip(zz,captured)]
        errors=[float(np.max(np.abs(a-z.reshape(-1).numpy()))) for a,z in zip(native,refs)]
        top=[int(a.argmax()) for a in native];rtop=[int(z.argmax()) for z in refs]
        max_error=max(max_error,*errors)
        assert max(errors)<.002 and top==rtop,(r["id"],arm,errors,top,rtop)
        if arm=="base":base=[a.copy() for a in native]
        if arm=="expanded_old_ids":
            assert all(np.array_equal(a[:49152],b) for a,b in zip(native,base))
            base_unchanged+=1
        new_ids+=sum(i>=49152 for i in p)
        records.append({"id":r["id"],"split":r["split"],"arm":arm,"tokens":len(p),"top":top,"reference_top":rtop,"max_abs":max(errors),
            "slot1_matches_original":top[0]==int(base[0].argmax()),"slot2_matches_original":top[1]==int(base[1].argmax())})
    assert offset==len(actual) and base_unchanged==len(inputs) and new_ids>0
    tokenizer_bytes=(sweep/"original_tokenizer.zip").stat().st_size+(d/"MERGE_DELTA.zlib").stat().st_size
    # Exact raw model packet + lossless tokenizer archive/delta + recipe and C binary.
    # Archive restoration/tokenizer engine not yet native; their runtime not charged here.
    package_bytes=sum(p.stat().st_size for p in plans)+tokenizer_bytes+path.stat().st_size+gen.stat().st_size
    replay={arm:sum(r["slot1_matches_original"] and r["slot2_matches_original"] for r in records if r["split"]=="REPLAY" and r["arm"]==arm)
        for arm in ("expanded_old_ids","expanded_new_ids")}
    report={**stats,"parent_sha":C_SHA,"native_seconds":elapsed,"reference_seconds":time.perf_counter()-reference_start,
        "physical_rows_bit_exact":True,"patches":patches,"dense_fp16_initial_row_bytes":physical.numel()*2,
        "native_max_abs":max_error,"old_logits_bit_exact_rows":base_unchanged,"replay32_first_block_both_slots_unchanged":replay,
        "tokenizer_archive_and_delta_bytes":tokenizer_bytes,"package_bytes":package_bytes,"fixed_denominator":G05,
        "provisional_package_bpp":8*package_bytes/G05,"within_point7_before_tokenizer_engine":8*package_bytes/G05<=.7,
        "weights_unchanged":all(p._version==versions[i] for i,p in params.items()),"training_steps":0,"candidate_accepted":False,
        "limitations":"Initial tied rows reconstructed exactly from original packed rows and sparse half corrections, no resident dense appended table. Full old+new unmasked logits both slots, 32 replay and 8 pilot first-block probes under original and upgraded segmentation; not full replay generation or J7. New rank4 correction zero. Tokenizer archive and merge delta counted, but native tokenizer code and dependencies not yet included. Offline row/score dump HWM includes verification buffers. No learned override or final bpp certification."}
    (out/"VOCAB_REPORT.json").write_text(json.dumps(report,indent=2))
    (out/"VOCAB_PROBES.json").write_text(json.dumps(records,indent=2))
    print("NATIVE_VOCAB_REPORT",json.dumps(report),flush=True)
    assert report["weights_unchanged"]
    dest.unlink()

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("g05","f08","parent","c","bank","prior","onpath","sweep","migration","out"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--n",type=int,choices=(512,1024,2048,4096),required=True)
    a=p.parse_args();run(a.g05,a.f08,a.parent,a.c,a.bank,a.prior,a.onpath,a.sweep,a.migration,a.out,a.n)
