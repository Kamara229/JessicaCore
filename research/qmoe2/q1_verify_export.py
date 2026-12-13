"""Q1 recovery: validate physical training artifact, diagnose layer digest order.
Never rewrite weights. Refuse an unexplained checksum mismatch.
"""
import json,sys,hashlib,shutil
from pathlib import Path
import numpy as np
import torch
from transformers import AutoConfig,AutoModelForCausalLM
import n1_native_runtime as N
import q1_scale_training as Q

def read(p):return json.loads(p.read_text())
def layerhash(d,order):return hashlib.sha256("".join(d[k] for k in order).encode()).hexdigest()
def main(parent,src,dest,out):
    p=read(parent/"manifest.json");c=read(src/"manifest.json");tr=read(out/"training.json")
    assert tr["active_optimizer_seconds"]>=7200 and tr["best_step"]==6745
    assert N.sha(parent/"manifest.json")==tr["parent_manifest_sha256"]
    assert c["parent_layer_sha256"]==p["source_layer_sha256"]
    assert sorted(x["layer"] for x in p["layers"])==list(range(1,31))
    assert [x["layer"] for x in p["layers"]]==[x["layer"] for x in c["layers"]]
    for folder,m in [(parent,p),(src,c)]:
        for name,h in m["files"].items():assert N.sha(folder/name)==h,(folder,name)
    assert c["source_effective_bytes"]==p["source_effective_bytes"]==162023108
    assert c["parameters_unique"]==p["parameters_unique"]==134515008
    assert c["side_names"]==p["side_names"] and c["side_raw_bytes"]==p["side_raw_bytes"]
    layerfiles={x["file"] for x in p["layers"]}
    assert set(p["files"])==set(c["files"])
    for name in set(p["files"])-layerfiles:assert p["files"][name]==c["files"][name],name
    # Use exactly the attested N1 loader, including its original full layer-hash assertion.
    # This proves the trusted parent first, independently of our manual traversal.
    model,_,info=N.load(parent,parent/"n1_kernel.so",False)
    assert info["fp32_2d_parameters"]==134479872
    print("Q1_PARENT_RUNTIME_HASH_OK",flush=True)
    oldorder=["self_attn.q_proj.weight","self_attn.k_proj.weight","self_attn.v_proj.weight","self_attn.o_proj.weight","mlp.gate_proj.weight","mlp.up_proj.weight","mlp.down_proj.weight","input_layernorm.weight","post_attention_layernorm.weight"]
    parent_hashes=[None]*30;new_hashes=[None]*30;old_hashes=[];changed=0;total=0;records=[];manual_parent_hashes=[None]*30
    with np.load(parent/"side_bf16.npz",allow_pickle=False) as side:
        for pos,(lp,lc) in enumerate(zip(p["layers"],c["layers"])):
            i=lp["layer"]
            assert {k:v for k,v in lp.items() if k!="sha256"}=={k:v for k,v in lc.items() if k!="sha256"}
            layer=model.model.layers[i-1]
            params=dict(layer.named_parameters())
            order=list(params)
            trusted={name:Q.digest(w) for name,w in params.items()}
            assert set(order)==set(oldorder)
            dp={};dc={}
            with np.load(parent/lp["file"],allow_pickle=False) as a,np.load(src/lc["file"],allow_pickle=False) as b:
                assert a.files==b.files
                assert (parent/lp["file"]).stat().st_size==(src/lc["file"]).stat().st_size==lp["bytes"]
                for k in a.files:
                    u,v=a[k],b[k]
                    assert u.shape==v.shape and u.dtype==v.dtype
                    if k.endswith(".scale"):
                        assert np.isfinite(v).all() and (v>0).all()
                        ratio=v.astype(np.float32)/u.astype(np.float32)
                        assert ratio.min()>=.748 and ratio.max()<=1.252,(i,k,ratio.min(),ratio.max())
                        changed+=int(np.count_nonzero(u!=v));total+=u.size
                    else:assert np.array_equal(u,v),(i,k)
                for name,t in lp["tensors"].items():
                    parent_w=N.dense_reference(N.Handle(a,name,t,lp["bits"]))
                    candidate_w=N.dense_reference(N.Handle(b,name,t,lp["bits"]))
                    dp[name]=Q.digest(parent_w)
                    dc[name]=Q.digest(candidate_w)
                    assert torch.equal(params[name],parent_w),(i,name,"parent runtime vs direct decode")
                    with torch.no_grad():params[name].copy_(candidate_w)
                    assert Q.digest(params[name])==dc[name],(i,name,"candidate copy")
            for name in set(order)-set(dp):
                w=torch.from_numpy(side[f"model.layers.{i-1}.{name}"].copy()).view(torch.bfloat16).float()
                dp[name]=dc[name]=Q.digest(w)
                assert torch.equal(params[name],w),(i,name,"norm mismatch")
            ph=layerhash(trusted,order)
            manual_parent_hashes[i-1]=layerhash(dp,order)
            actual={name:Q.digest(w) for name,w in layer.named_parameters()}
            ch=layerhash(actual,order);oh=layerhash(dc,oldorder)
            # All tensors must numerically equal decoded source; any manual byte-hash
            # discrepancy is recorded rather than conflated with a changed payload.
            mismatches=[name for name in order if trusted[name]!=dp[name]]
            assert all(actual[name]==dc[name] for name in lp["tensors"])
            parent_hashes[i-1]=ph;new_hashes[i-1]=ch;old_hashes.append(oh)
            print("Q1_LAYER_HASH",json.dumps({"layer":i,"parent_runtime_matches":ph==p["source_layer_sha256"][i-1],"manual_parent_byte_mismatches":mismatches,"candidate_runtime_matches":ch==c["source_layer_sha256"][pos]}),flush=True)
            records.append({"layer":i,"actual_order":order,"stored_candidate_hash":c["source_layer_sha256"][pos],"computed_candidate_hash":ch,"old_order_hash":oh})
    report={"changed_scales":changed,"total_scales":total,"parent_hashes_match":parent_hashes==p["source_layer_sha256"],"manual_parent_hashes_match":manual_parent_hashes==p["source_layer_sha256"],"old_candidate_hashes_match":old_hashes==c["source_layer_sha256"],"new_candidate_hashes_match":new_hashes==c["source_layer_sha256"],"records":records}
    N.dump(out/"hash_diagnosis.json",report)
    print("Q1_HASH_DIAG",json.dumps({k:v for k,v in report.items() if k!="records"}),flush=True)
    assert changed==tr["export"]["changed_scales"]==c["q1"]["changed_scales"]
    assert total==tr["export"]["total_scales"]==c["q1"]["total_scales"]
    assert parent_hashes==manual_parent_hashes==p["source_layer_sha256"],"Cannot reproduce trusted parent hash"
    assert old_hashes==c["source_layer_sha256"] or new_hashes==c["source_layer_sha256"],"Unexplained candidate hash mismatch; refuse correction"
    shutil.copytree(src,dest)
    c["q1_previous_layer_sha256"]=c["source_layer_sha256"]
    c["source_layer_sha256"]=new_hashes
    c["q1_hash_recovery"]={"method":"verified physical payload; reorder layer hashes from archive manifest order to numerical layer order","original_manifest_sha256":N.sha(src/"manifest.json"),"weights_modified":False}
    N.dump(dest/"manifest.json",c)
    # Never skip the ordinary candidate loader assertion. Release temporary reference first.
    del model,layer,params
    import gc;gc.collect()
    verified,_,_=N.load(dest,dest/"n1_kernel.so",False)
    assert [hashlib.sha256("".join(Q.digest(w) for w in layer.parameters()).encode()).hexdigest() for layer in verified.model.layers]==new_hashes
    print("Q1_HASH_REPAIRED",json.dumps({"layers":len(new_hashes),"weights_modified":False,"manifest_sha256":N.sha(dest/"manifest.json")}),flush=True)
if __name__=="__main__":main(*(Path(x) for x in sys.argv[1:]))
