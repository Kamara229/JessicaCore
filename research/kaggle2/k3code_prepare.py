from pathlib import Path
src=Path("k3large_stage.py").read_text().split('        atomic=inputs["atomic"]["tensors"]',1)[0]
assert 'r["inventory"]' in src
# Definitions must precede the remote try block, not be imported from the runner filesystem.
pos=src.index('try:\n    assert r["cpu_only"]')
src=src[:pos]+Path("k3code_tasks.py").read_text()+"\n"+src[pos:]+Path("k3code_stage.py").read_text()
src=src.replace("__LARGE_PHASE__",repr("coding-diagnostic")).replace("__LARGE_INPUTS__",repr({}))
compile(src,"k3code_payload","exec");Path("k3code_payload.py").write_text(src)
p=Path("k023r_session.py");s=p.read_text()
s=s.replace('"kaggle2-k023r-"','"kamara-code-audit-"').replace('with_name("k023r_remote.py")','with_name("k3code_payload.py")')
a=s.index('        if not report.get("cpu_only")');b=s.index('    except Exception as e:',a)
s=s[:a]+'''        if report.get("cpu_only") and report.get("verified") and report.get("original_shards_restored"):
            return "CAPABILITY_BENCHMARK_RECORDED"
        return "KAMARA_CODE_DIAGNOSTIC_INCOMPLETE"
'''+s[b:]
compile(s,str(p),"exec");p.write_text(s)
