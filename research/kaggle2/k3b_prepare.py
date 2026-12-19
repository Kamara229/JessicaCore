"""Prepare isolated session code and stage inputs without modifying the source control copy."""
from pathlib import Path
import json,os,sys,ast
phase=sys.argv[1]
assert phase in ("recovery","expand","train","quant")
root=Path(os.environ.get("GITHUB_WORKSPACE",Path.cwd()))
seed=json.loads(Path("k3b_seed.json").read_text())
inputs={"seed":seed}
if phase=="train":
    inputs["recovery"]=json.loads((root/"k3b-input/recovery/cpu-checkpoint.json").read_text())
    inputs["expanded"]=json.loads((root/"k3b-input/expand/cpu-dataset.json").read_text())
if phase=="quant":inputs["trained"]=json.loads((root/"k3b-input/train/cpu-checkpoint.json").read_text())
src=Path("k3b_remote.py").read_text().replace("__K3_PHASE__",repr(phase)).replace("__K3_INPUTS__",repr(inputs))
compile(src,"k3b_remote","exec");Path("k3b_payload.py").write_text(src)
p=Path("k023r_session.py");s=p.read_text()
assert '"kaggle2-k023r-"' in s and 'with_name("k023r_remote.py")' in s
s=s.replace('"kaggle2-k023r-"','"kamara-k3-002-"').replace('with_name("k023r_remote.py")','with_name("k3b_payload.py")')
marker='        print("JUPYTER_PROBE_REPORT"';i=s.index(marker)
s=s[:i]+'''        import base64,zlib,hashlib,math
        from pathlib import Path
        checkpoint=report.pop("checkpoint",None)
        if checkpoint:
            for name,t in checkpoint["weights"].items():
                raw=zlib.decompress(base64.b64decode(t["zlib_base64"],validate=True))
                assert len(raw)==math.prod(t["shape"])*4 and hashlib.sha256(raw).hexdigest()==t["sha256"]
            Path("cpu-checkpoint.json").write_text(json.dumps(checkpoint,indent=2))
            report["checkpoint_verified"]=True
        specialists=report.pop("specialists",None)
        if specialists:
            for weights in specialists.values():
                for t in weights.values():
                    raw=zlib.decompress(base64.b64decode(t["zlib_base64"],validate=True))
                    assert len(raw)==math.prod(t["shape"])*4 and hashlib.sha256(raw).hexdigest()==t["sha256"]
            Path("cpu-specialists.json").write_text(json.dumps(specialists,indent=2))
            report["specialists_verified"]=True
        dataset=report.pop("dataset",None)
        if dataset is not None:
            Path("cpu-dataset.json").write_text(json.dumps({"dataset":dataset},ensure_ascii=False,indent=2))
            report["dataset_saved"]=len(dataset)
'''+s[i:]
a=s.index('        if not report.get("cpu_only")');b=s.index('    except Exception as e:',a)
s=s[:a]+'''        if report.get("cpu_only") and report.get("verified"):
            if report["phase"] in ("recovery","train") and not report.get("checkpoint_verified"):
                return "KAMARA_CHECKPOINT_INCOMPLETE"
            if report["phase"]=="expand" and not report.get("dataset_saved"):
                return "KAMARA_DATASET_INCOMPLETE"
            return "CAPABILITY_BENCHMARK_RECORDED"
        return "KAMARA_K3_002_PHASE_INCOMPLETE"
'''+s[b:]
compile(s,str(p),"exec");p.write_text(s)
