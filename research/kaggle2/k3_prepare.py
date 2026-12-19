from pathlib import Path
p=Path("k023r_session.py");s=p.read_text()
assert '"kaggle2-k023r-"' in s and 'with_name("k023r_remote.py")' in s
s=s.replace('"kaggle2-k023r-"','"kamara-k3-001-"').replace('with_name("k023r_remote.py")','with_name("k3_remote.py")')
marker='        print("JUPYTER_PROBE_REPORT"'
i=s.index(marker)
s=s[:i]+'''        import base64, zlib, hashlib, math
        adapter=report.get("pilot",{}).pop("adapter",None)
        if adapter:
            for name,t in adapter.items():
                raw=zlib.decompress(base64.b64decode(t["zlib_base64"],validate=True))
                assert len(raw)==math.prod(t["shape"])*4
                assert hashlib.sha256(raw).hexdigest()==t["sha256"]
            from pathlib import Path
            Path("cpu-adapter.json").write_text(json.dumps({"student":report["pilot"]["student"],"revision":report["pilot"]["revision"],"rank":4,"target":"last self_attn q_proj/v_proj","scale":1,"weights":adapter},indent=2))
            report["pilot"]["adapter_artifact_verified"]=True
'''+s[i:]
a=s.index('        if not report.get("cpu_only")');b=s.index('    except Exception as e:',a)
s=s[:a]+'''        if report.get("cpu_only") and report.get("verified") and report.get("pilot",{}).get("adapter_artifact_verified"):return "CAPABILITY_BENCHMARK_RECORDED"
        return "KAMARA_PILOT_INCOMPLETE"
'''+s[b:]
compile(s,str(p),"exec");p.write_text(s)
