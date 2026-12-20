from pathlib import Path
import json,os,sys
phase=sys.argv[1];assert phase in ("transfer","verify")
root=Path(os.environ["GITHUB_WORKSPACE"])
def read(p):return json.loads((root/p).read_text())
inputs={"seed":json.loads(Path("k3b_seed.json").read_text()),"prior":read("k3r-input/previous-train/cpu-checkpoint.json")}
if phase=="transfer":inputs["previous_data"]=read("k3r-input/previous-data/cpu-dataset.json")
else:inputs["architecture"]=read("k3r-input/transfer/cpu-checkpoint.json")
prefix=Path("k3b_remote.py").read_text().split('try:\n    assert r["cpu_only"]',1)[0]
src=prefix+"\n"+Path("k3c_protocol.py").read_text()+"\n"+Path("k3r_stage.py").read_text()
src=src.replace("__K3_PHASE__",repr(phase)).replace("__K3_INPUTS__",repr(inputs))
compile(src,"k3r_payload","exec");Path("k3r_payload.py").write_text(src)
p=Path("k023r_session.py");s=p.read_text()
assert '"kaggle2-k023r-"' in s and 'with_name("k023r_remote.py")' in s
s=s.replace('"kaggle2-k023r-"','"kamara-k3-003r-"').replace('with_name("k023r_remote.py")','with_name("k3r_payload.py")')
i=s.index('        print("JUPYTER_PROBE_REPORT"')
s=s[:i]+'''        import base64,zlib,hashlib,math
        from pathlib import Path
        checkpoint=report.pop("checkpoint",None)
        if checkpoint:
            for t in checkpoint["weights"].values():
                raw=zlib.decompress(base64.b64decode(t["zlib_base64"],validate=True))
                assert len(raw)==math.prod(t["shape"])*4 and hashlib.sha256(raw).hexdigest()==t["sha256"]
            Path("cpu-checkpoint.json").write_text(json.dumps(checkpoint,indent=2))
            report["checkpoint_verified"]=True
'''+s[i:]
a=s.index('        if not report.get("cpu_only")');b=s.index('    except Exception as e:',a)
s=s[:a]+'''        if report.get("cpu_only") and report.get("verified"):
            if report["phase"]=="transfer" and not report.get("checkpoint_verified"):
                return "KAMARA_CHECKPOINT_INCOMPLETE"
            return "CAPABILITY_BENCHMARK_RECORDED"
        return "KAMARA_K3_003R_INCOMPLETE"
'''+s[b:]
compile(s,str(p),"exec");p.write_text(s)
