"""Owner-authorized continuation from the exact V009c physical checkpoint.
Three additional epoch attempts with V009f objective; strict rollback.
"""
import argparse,json,os,gc
from pathlib import Path
import torch
from safetensors.torch import load
from .lineage import load_parent,PARENT
from .device import move
from .training.curriculum import suite
from .training.learn import train_epoch
from .training.evaluate_checkpoint import load_packet,score
from .training.interlayer_alignment import KEY,existing_gates,restore_existing
from .training.epoch_guard import compare,MODES
from research.calibri2.fusion_growth.g30_l6_parallel_preflight import install,digest,G05
from v176.operators import clear

C_SHA="619380b287306e88d81136eb674543333a12232513f6cdba188cd478bf04c236"
F_SHA="9bf391a01fc39ca31c952ec09d8ce032736a20d67ce511a00755e5579291e665"

def run(g05,f08,parent,c,f,out):
    assert torch.backends.mps.is_available() and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK")=="0"
    torch.set_num_threads(2);torch.manual_seed(20270208)
    out.mkdir(parents=True,exist_ok=False)
    cr=json.loads((c/"V009C_REPORT.json").read_text())
    fr=json.loads((f/"V009F_REPORT.json").read_text())
    assert cr["parent_sha"]==fr["parent_sha"]==PARENT
    assert cr["candidate_sha"]==C_SHA and fr["candidate_sha"]==F_SHA
    assert cr["gates"]["replay"] and cr["training"]["l6_frozen"] and not fr["train_only_gate"]
    restored,l6,slot,balance,tok,raw,bpp=load_parent(g05,f08,parent)
    st=restored[0];assert len(st[0].model.layers)==12
    working=(c/"v009_candidate.safetensors").read_bytes()
    assert digest(working)==C_SHA
    p0,p1=load(raw),load(working)
    assert set(p0)==set(p1) and all(p0[k].shape==p1[k].shape and p0[k].dtype==p1[k].dtype for k in p0)
    assert all(torch.equal(p0[k],p1[k]) for k in p0 if k.startswith(("l6.","slot.","balance.")))
    initial_gates=existing_gates(st).detach().cpu().clone()
    def reload_packet(packet):
        load_packet(st,l6,slot,balance,packet)
        fields=load(packet)
        if KEY in fields:restore_existing(st,fields)
        else:
            with torch.no_grad():existing_gates(st).copy_(initial_gates.to(existing_gates(st)))
            clear(st[1])
    def payload_rate(packet):return bpp+8*(len(packet)-len(raw))/G05
    train,old,fresh=suite(tok)
    reload_packet(working)
    before,records=score(st,l6,slot,balance,tok,{"train":train,"replay":train[:32]})
    assert before==cr["after"]
    # Held-out baseline is recorded but never used by the epoch guard.
    heldout_before,heldout_records=score(st,l6,slot,balance,tok,{"old":old,"fresh":fresh})
    (out/"BASELINE.json").write_text(json.dumps({"train":before,"heldout":heldout_before,
        "records":records,"heldout_records":heldout_records},ensure_ascii=False))
    (out/"last_safe.safetensors").write_bytes(working)
    epochs=[];lr_scale=1.;accepted=0
    for attempt in range(1,4):
        folder=out/f"epoch_{attempt}";folder.mkdir()
        start_sha=digest(working)
        move(restored,l6,slot,balance,"mps")
        with install(st,6,l6):
            final,training=train_epoch(restored,l6,slot,balance,train,working,folder,
                replay_weight=8,align_interlayer=True,lr_scale=lr_scale)
        move(restored,l6,slot,balance,"cpu")
        gc.collect();torch.mps.empty_cache()
        reload_packet(final)
        after,items=score(st,l6,slot,balance,tok,{"train":train,"replay":train[:32]})
        physical=(training["gate_gradient_max"]>0 and
            set(training["groups"])=={"head","l6","core","GT","interlayer"} and
            all(v["changed_fp16_values"]>0 for v in training["groups"].values()))
        guard=compare(before,after,records,items,payload_rate(final),physical)
        entry={"attempt":attempt,"start_sha":start_sha,"candidate_sha":digest(final),
               "lr_scale":lr_scale,"training":{k:v for k,v in training.items() if k!="curve"},
               "after":after,"bpp":payload_rate(final),"guard":guard}
        (folder/"TRAIN_EVAL.json").write_text(json.dumps(items,ensure_ascii=False))
        if guard["continue"]:
            working=final;before=after;records=items;accepted+=1
            (out/"last_safe.safetensors").write_bytes(working)
        else:
            reload_packet(working)
            restored_scores,_=score(st,l6,slot,balance,tok,{"replay":train[:32]})
            assert restored_scores["replay"]==before["replay"]
            lr_scale=max(.25,lr_scale*.5)
        entry["retained_sha"]=digest(working)
        epochs.append(entry)
        (out/"EPOCHS.json").write_text(json.dumps(epochs,ensure_ascii=False,indent=2))
        print("V009G_EPOCH",json.dumps(entry,ensure_ascii=False),flush=True)
    reload_packet(working)
    final_heldout,final_records=score(st,l6,slot,balance,tok,{"old":old,"fresh":fresh})
    (out/"HELDOUT_FINAL.json").write_text(json.dumps(final_records,ensure_ascii=False))
    report={"ancestor_sha":PARENT,"experimental_parent_sha":C_SHA,"last_safe_sha":digest(working),
            "attempted_epochs":len(epochs),"retained_epochs":accepted,
            "attempted_updates":sum(e["training"]["updates"] for e in epochs),
            "retained_updates":32*accepted,"epochs":epochs,"final_train":before,
            "heldout_before":heldout_before,"heldout_after":final_heldout,
            "known_payload_bpp":payload_rate(working),"train_mastered":all(before["train"][m]["exact_EOS"]==512 for m in MODES),
            "candidate_accepted":False,"output_gate":0,
            "limitations":"Three epoch attempts; failed epochs rolled back, LR halved for subsequent attempts. Fresh AdamW per epoch after physical FP16 reload. Same TRAIN512, not new knowledge domains. Held-out diagnostics not used for decisions. Protected replay32 only, prior correct TRAIN items may change, J7 not certified. V009c is owner-authorized provisional research parent, not production."}
    (out/"V009G_REPORT.json").write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print("V009G_REPORT",json.dumps({k:v for k,v in report.items() if k!="epochs"},ensure_ascii=False),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for n in ("g05","f08","parent","c","f","out"):p.add_argument("--"+n,type=Path,required=True)
    a=p.parse_args();run(a.g05,a.f08,a.parent,a.c,a.f,a.out)
