from pathlib import Path
import json,os,sys,ast
phase=sys.argv[1]
assert phase in ("audit","train","route","quant")
root=Path(os.environ["GITHUB_WORKSPACE"])
def read(p):return json.loads((root/p).read_text())
seed=json.loads(Path("k3b_seed.json").read_text())
inputs={"seed":seed}
if phase in ("audit","train","route"):
    inputs["previous_data"]=read("k3c-input/previous-data/cpu-dataset.json")
if phase in ("audit","train"):
    inputs["prior"]=read("k3c-input/previous-train/cpu-checkpoint.json")
if phase=="audit":inputs["prior_specialists"]=read("k3c-input/previous-train/cpu-specialists.json")
if phase in ("train","route"):
    x=read("k3c-input/audit/cpu-report.json");assert x["verified"]
    inputs["audit"]={"verified_donors":x["verified_donors"]}
if phase in ("route","quant"):inputs["trained"]=read("k3c-input/train/cpu-checkpoint.json")
prefix=Path("k3b_remote.py").read_text().split('try:\n    assert r["cpu_only"]',1)[0]
assert 'def restore(' in prefix and 'def setup_runtime(' in prefix
src=prefix+"\n"+Path("k3c_protocol.py").read_text()+"\n"+Path("k3c_stage.py").read_text()
src=src.replace("__K3_PHASE__",repr(phase)).replace("__K3_INPUTS__",repr(inputs))
compile(src,"k3c_payload","exec");Path("k3c_payload.py").write_text(src)
p=Path("k023r_session.py");s=p.read_text()
assert '"kaggle2-k023r-"' in s and 'with_name("k023r_remote.py")' in s
s=s.replace('"kaggle2-k023r-"','"kamara-k3-003-"').replace('with_name("k023r_remote.py")','with_name("k3c_payload.py")')
marker='        print("JUPYTER_PROBE_REPORT"';i=s.index(marker)
s=s[:i]+'''        import base64,zlib,hashlib,math
        from pathlib import Path
        def verify_weights(weights):
            assert weights
            for t in weights.values():
                raw=zlib.decompress(base64.b64decode(t["zlib_base64"],validate=True))
                assert len(raw)==math.prod(t["shape"])*4 and hashlib.sha256(raw).hexdigest()==t["sha256"]
        checkpoint=report.pop("checkpoint",None)
        if checkpoint:
            verify_weights(checkpoint["weights"])
            Path("cpu-checkpoint.json").write_text(json.dumps(checkpoint,indent=2))
            report["checkpoint_verified"]=True
        specialists=report.pop("specialists",None)
        if specialists:
            for weights in specialists.values():verify_weights(weights)
            Path("cpu-specialists.json").write_text(json.dumps(specialists,indent=2))
            report["specialists_verified"]=True
        if report.get("router"):
            Path("cpu-router.json").write_text(json.dumps(report["router"],indent=2))
'''+s[i:]
a=s.index('        if not report.get("cpu_only")');b=s.index('    except Exception as e:',a)
s=s[:a]+'''        if report.get("cpu_only") and report.get("verified"):
            if report["phase"]=="train" and not report.get("checkpoint_verified"):
                return "KAMARA_CHECKPOINT_INCOMPLETE"
            if report["phase"]=="route" and not report.get("specialists_verified"):
                return "KAMARA_SPECIALISTS_INCOMPLETE"
            return "CAPABILITY_BENCHMARK_RECORDED"
        return "KAMARA_K3_003_PHASE_INCOMPLETE"
'''+s[b:]
compile(s,str(p),"exec");p.write_text(s)
