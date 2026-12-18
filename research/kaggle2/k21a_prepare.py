from pathlib import Path
p=Path("k023r_session.py");s=p.read_text()
s=s.replace('"kaggle2-k023r-"','"kaggle21-a01-"').replace('with_name("k023r_remote.py")','with_name("k21a_remote.py")')
a=s.index('        if not report.get("cpu_only")');b=s.index('    except Exception as e:',a)
s=s[:a]+'''        if report.get("cpu_only") and report.get("verified"):return "CAPABILITY_BENCHMARK_RECORDED"
        return "KAGGLE21_VERIFICATION_INCOMPLETE"
'''+s[b:]
compile(s,str(p),"exec");p.write_text(s)
