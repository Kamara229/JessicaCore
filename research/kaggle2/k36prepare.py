from pathlib import Path
import sys,os,json
phase=sys.argv[1];assert phase in ("search","verify")
inputs={}
if phase=="verify":inputs=json.loads((Path(os.environ["GITHUB_WORKSPACE"])/"k3zip-input/cpu-checkpoint.json").read_text())
src=Path("k3large_stage.py").read_text().split('        atomic=inputs["atomic"]["tensors"]',1)[0]
pos=src.index('try:\n    assert r["cpu_only"]')
hook=Path("k36hook.cpp").read_text()
patch='''def patch_zip(src):
    p=src/"ggml/src/ggml-cpu/ops.cpp";s=p.read_text()
    anchor="static void ggml_compute_forward_get_rows_q("
    assert s.count(anchor)==1
    s=s.replace(anchor,HOOK+"\\n"+anchor)
    needle="""        dequantize_row_q(
                (const void *) ((char *) src0->data + i01*nb01 + i11*nb02 + i12*nb03),
                     (float *) ((char *)  dst->data + i10*nb1  + i11*nb2  + i12*nb3), nc);"""
    assert s.count(needle)==1
    replacement="""        const bool k35_ple_row=nc==160 && i11==0 && i12==0 && src0->type==GGML_TYPE_IQ4_NL &&
            (std::strstr(src0->name,"per_layer_token_embd") || ggml_nbytes(src0)==28800138240ULL);
        const char * k35_t=std::getenv("K35_TRACE");
        if(k35_ple_row && k35_t) k35_trace(k35_t,(uint32_t)i01);
        const char * k35_path=std::getenv("K35_ARCHIVE");
        const bool k35_hit=k35_ple_row && k35_path && k35_read(k35_path,(uint32_t)i01,(float *)((char *)dst->data+i10*nb1+i11*nb2+i12*nb3));
        if(!k35_hit) """+needle.strip()
    s=s.replace(needle,replacement);p.write_text(s)
    return hashlib.sha256(p.read_bytes()).hexdigest()
'''.replace("HOOK",repr(hook))
src=src[:pos]+Path("k36dense.py").read_text()+"\nENCODER="+repr(Path("k36encode.cpp").read_text())+"\n"+Path("k3code_tasks.py").read_text()+"\n"+Path("k3zip_codec.py").read_text()+"\n"+patch+"\n"+src[pos:]+Path("k36stage.py").read_text()
src=src.replace('r["runtime_patch_sha256"]=patch_runtime(src)','r["runtime_patch_sha256"]=patch_runtime(src);r["ple_patch_sha256"]=patch_zip(src)')
src=src.replace('splitlines()[-12:]','splitlines()[-60:]')
src=src.replace("__LARGE_PHASE__",repr(phase)).replace("__LARGE_INPUTS__",repr(inputs))
compile(src,"k36payload","exec");Path("k36payload.py").write_text(src)
p=Path("k023r_session.py");s=p.read_text()
s=s.replace('"kaggle2-k023r-"','"kamara-k3-006-"').replace('with_name("k023r_remote.py")','with_name("k36payload.py")')
i=s.index('        print("JUPYTER_PROBE_REPORT"')
s=s[:i]+'''        from pathlib import Path
        checkpoint=report.pop("checkpoint",None)
        if checkpoint:
            Path("cpu-checkpoint.json").write_text(json.dumps(checkpoint,indent=2))
            report["checkpoint_saved"]=True
'''+s[i:]
a=s.index('        if not report.get("cpu_only")');b=s.index('    except Exception as e:',a)
s=s[:a]+'''        if report.get("cpu_only") and report.get("verified") and report.get("original_shards_restored"):
            if report["phase"]=="search" and not report.get("checkpoint_saved"):
                return "KAMARA_CHECKPOINT_INCOMPLETE"
            return "CAPABILITY_BENCHMARK_RECORDED"
        return "KAMARA_K3_006_INCOMPLETE"
'''+s[b:]
compile(s,str(p),"exec");p.write_text(s)

