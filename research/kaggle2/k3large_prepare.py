from pathlib import Path
import json,os,sys
phase=sys.argv[1];assert phase in ("search","verify")
root=Path(os.environ["GITHUB_WORKSPACE"])
inputs={"atomic":json.loads(Path("k3large_atomic_inventory.json").read_text())}
if phase=="verify":inputs["checkpoint"]=json.loads((root/"k3large-input/search/cpu-checkpoint.json").read_text())
src=Path("k3large_stage.py").read_text().replace("__LARGE_PHASE__",repr(phase)).replace("__LARGE_INPUTS__",repr(inputs))
compile(src,"k3large_payload","exec");Path("k3large_payload.py").write_text(src)
p=Path("k023r_session.py");s=p.read_text()
assert '"kaggle2-k023r-"' in s and 'with_name("k023r_remote.py")' in s
s=s.replace('"kaggle2-k023r-"','"kamara-k3-004-"').replace('with_name("k023r_remote.py")','with_name("k3large_payload.py")')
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
        return "KAMARA_K3_004_INCOMPLETE"
'''+s[b:]
compile(s,str(p),"exec");p.write_text(s)
