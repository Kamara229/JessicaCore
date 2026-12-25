        assert ne==512 and nk==10 and int(meta["qwen4exp.block_count"])==48
        r.update(experiment="Kamara K3-007",full_model_packed=False,runs=[],quality_passed=False,
                 tests_sha256=hashlib.sha256(json.dumps(TASKS37,sort_keys=True).encode()).hexdigest(),
                 total_target_bytes=12164893092,intermediate_cap=44235974880)
        r["other_by_type"]={}
        for name,item in maps.items():
            if "per_layer_token_embd" in name or "_exps." in name:continue
            label=re.sub(r"^blk\.\d+\.","",name)+"#"+item["quant"]
            g=r["other_by_type"].setdefault(label,[0,0,0])
            g[0]+=1;g[1]+=item["parameters"];g[2]+=item["bytes"]
        emit("k37_inventory",groups=groups,phase=phase,tests=r["tests_sha256"])
        assert sum(x[0] for x in r["other_by_type"].values())==1079
        seed=inputs["seed"]
        raw=base64.b64decode(seed["book_b64"],validate=True)
        assert hashlib.sha256(raw).hexdigest()==seed["book_sha256"]=="ae954c1cd30c468a72475706fbe289ace431a082523ee2624ffdaa7f4c0aae81"
        book=np.frombuffer(raw,"<f2").reshape(32,4)
        shard=md/entries[2].rfilename
        assert len(TASKS37)==48 and len({x["id"] for x in TASKS37})==48
        parent=inputs.get("pilot") or {}
        r["parent_present"]=bool(parent)
        if parent:assert parent["tests_sha256"]==r["tests_sha256"]
        r["checkpoint"]={"tests_sha256":r["tests_sha256"],"phase":phase}
        if phase in ("pilot","ple"):
            try:
                archive,ple=ple37(root,shard,GGUFReader(str(shard)),book,phase=="ple")
                r["ple"]=ple
                r["checkpoint"]["scale_sha256"]=ple["scale_sha256"]
                r["ple_scale_reproduced"]=not parent.get("scale_sha256") or parent["scale_sha256"]==ple["scale_sha256"]
                # Parent is a reference measurement. Never infer autonomous packaging.
                moe_bytes=parent.get("moe_bytes") or 31606591642
                r["projection_moe_source"]="pilot" if parent.get("moe_bytes") else "K3-006R verify 160250664198"
                size=ple["projected_model_bytes"]-groups["MoE"][1]+moe_bytes
                r.update(projected_bytes=size,projected_bpp=8*size/total,projected_under_2bpp=size<=44235974880)
                emit("k37_estimate",source=r["projection_moe_source"],bytes=size,bpp=8*size/total,physical_ple=ple["full"])
            except Exception as ex:
                if phase=="ple":raise
                err("ple_sample",ex)
        if phase=="ple":
            r["parent_reproduced"]=ple.get("k36_sha256")==seed["archive_sha256"]
            assert archive and ple["full"] and ple["bytes"]==8320040728
            base=suite37("base-ple",TASKS37,budget(540)//2)
            cand=suite37("ple26",TASKS37,budget(480),archive=archive)
            r["comparison"]=cmp=compare37(base,cand)
            r["quality_passed"]=cmp["quality_passed"]
            r["verified"]=bool(cmp["full"] and r["parent_reproduced"] and r["ple_scale_reproduced"])
            r["candidate_pass"]=r["verified"] and r["quality_passed"] and r["projected_under_2bpp"]
            r["checkpoint"].update(sha256=ple["sha256"],comparison=cmp)
            emit("k37_comparison",**cmp)
        else:
            act=collect37()
            reserve=3600 if phase=="pilot" else min(8800,budget(600)*2//3)
            moe=moe37(root,build,md/entries[1].rfilename,act,max(60,budget(reserve)),skip_audit=phase=="moe",frozen=parent.get("selected") if phase=="moe" else None)
            r["moe"]=moe
            del act
            gc.collect()
            pilot=moe["pilot"];scan=moe["scan"]
            r["pilot_complete"]=bool(pilot["complete"] and pilot["slices"]==180 and
                  pilot.get("traced_experts",0)==60 and len(r["activation"]["blocks"])==5)
            if phase=="pilot" and scan.get("complete"):
                r["checkpoint"]["moe_bytes"]=scan["planes_bytes"]
            live=root/"moe37"
            modes=pilot["modes"]
            r["checkpoint"]["signatures"]={k:v["manifest_sha256"] for k,v in modes.items()}
            r["checkpoint"]["selected"]=moe["selected"]
            if phase=="pilot":
                diags=[t for t in TASKS if t["id"] in ("semantics-2","semantics-3","write-3","fix-3")]
                diags.append(dict(id="logic-pilot",domain="semantics",prompt="Can a triangle have exactly four sides? Answer yes or no.",expected="no",rule="yesno"))
                base=suite37("base-small",diags,min(1450,budget(600)//4))
                r["diagnostics"]={}
                for idx,name in enumerate(("ref","c3","v6")):
                    if not any((live/name).glob("*.bin")) or not enough(850):continue
                    q=suite37("diag-"+name,diags,min(1400,budget(520)//(3-idx)),slices=live/name)
                    r["diagnostics"][name]=compare37(base,q)
                def rank37(name):
                    m=r["diagnostics"].get(name,{})
                    return (not m.get("full",False),len(m.get("lost",[])),not m.get("quality_passed",False),
                       modes[name]["errors"].get("joint",{}).get("p95",1e30) or 1e30,modes[name]["bytes"])
                chosen=min(("c3","v6"),key=rank37)
                r["checkpoint"]["chosen"]=chosen
                r["quality_passed"]=r["diagnostics"].get(chosen,{}).get("quality_passed",False)
                r["verified"]=bool(r["pilot_complete"] and scan["complete"] and
                    all(r["diagnostics"].get(s,{}).get("full",False) for s in ("c3","v6")))
                emit("k37_decision",selected=chosen,diagnostics=r["diagnostics"],pilot_complete=r["pilot_complete"])
            else:
                chosen=parent.get("chosen","c3")
                assert chosen in ("c3","v6")
                r["chosen"]=chosen
                r["mode_frozen_from_pilot"]=bool(parent.get("chosen"))
                r["pilot_manifest_matches"]=parent.get("signatures",{}).get(chosen)==modes[chosen]["manifest_sha256"]
                r["pilot_experts_match"]=all(
                    [z[0] for z in parent.get("selected",{}).get(k,{}).get("expert_tier_calls",[])]==
                    [z[0] for z in v["expert_tier_calls"]] for k,v in moe["selected"].items())
                assert any((live/chosen).glob("*.bin")), "No partial MoE intervention files"
                r["scope"]="reconstructed selected expert slices only; original PLE; no executable size claim"
                base=suite37("base-moe",TASKS37,budget(540)//2)
                cand=suite37("slice-"+chosen,TASKS37,budget(480),slices=live/chosen)
                r["comparison"]=cmp=compare37(base,cand)
                r["quality_passed"]=cmp["quality_passed"]
                r["verified"]=bool(cmp["full"] and r["pilot_complete"])
                r["candidate_pass"]=bool(r["quality_passed"] and r["verified"] and r["pilot_manifest_matches"])
                r["checkpoint"].update(chosen=chosen,comparison=cmp)
                emit("k37_comparison",**cmp)
        r["verified"]=check37() and r["verified"] and not r["errors"]
except Exception as ex:
    import traceback
    r["verified"]=False
    err(phase,ex)
    r["error_lines"]=[(v.name,v.lineno) for v in traceback.extract_tb(ex.__traceback__)[-5:]]
    emit("k37_exception",frames=r["error_lines"])
finally:
    _stop37.set()
r["elapsed_seconds"]=round(time.monotonic()-start,1)
r["candidate_pass"]=bool(r["verified"] and r.get("candidate_pass",False))
emit("k37_end",phase=phase,verified=r["verified"],quality=r.get("quality_passed"),elapsed=r["elapsed_seconds"])

