"""Construct a private K3-007 payload from the pinned K3-006 setup and K2 client."""
import os, sys, json, hashlib, base64
from pathlib import Path
here=Path(__file__).resolve().parent
def read(f):return (here/f).read_text()
def replace(s,a,b):
    if s.count(a)!=1:raise ValueError("missing or ambiguous seam: "+a[:74])
    return s.replace(a,b,1)
def build(phase,parent=None):
    assert phase in ("pilot","ple","moe")
    seed=json.loads(read("k37seed.json"))
    assert seed["quality_passed"] and len(base64.b64decode(seed["book_b64"]))==256
    if parent:
        assert parent["phase"]=="pilot" and parent.get("tests_sha256")
    src=read("k3large_stage.py").split('        atomic=inputs["atomic"]["tensors"]',1)[0]
    pos=src.index('try:\n    assert r["cpu_only"]')
    # Reuse only the source of the checked-in GGML patch generator, not its launcher.
    p=read("k36prepare.py")
    gen=p[p.index("patch='''def patch_zip"):p.index("src=src[:pos]")]
    ns={"hook":read("k37ple.cpp")}
    exec(compile(gen,"ple_patch_builder","exec"),ns)
    patch=ns["patch"]
    patch=replace(patch,'if(!k35_hit)', 'if (k35_path && k35_ple_row) { GGML_ASSERT(k35_hit); } else')
    patch+='\nTRACE37='+repr(read("k37trace.c"))+'\n'+r'''
def patch_moe37(src):
    path=src/"ggml/src/ggml-cpu/ggml-cpu.c"
    body=path.read_text()
    anchor="static void ggml_compute_forward_mul_mat_id_scale("
    assert body.count(anchor)==1
    a=body.index(anchor)
    b=body.index("{",a)+1
    body=body[:a]+TRACE37+"\n"+body[a:b]+"\n    kamara37_mmid(params,dst);\n"+body[b:]
    path.write_text(body)
    return hashlib.sha256(body.encode()).hexdigest()
'''
    extras="\n".join([read("k36dense.py"),"ENCODER="+repr(read("k36encode.cpp")),read("k3zip_codec.py"),
        read("k3code_tasks.py"),read("k37tasks.py"),read("k37ple.py"),read("k37moe.py"),read("k37eval.py"),patch])
    watch=r'''
import threading
_stop37=threading.Event()
def pulse37():
    while not _stop37.wait(120):
        emit("k37_heartbeat",phase=phase,elapsed=int(time.monotonic()-start),
             remaining=int(deadline-time.monotonic()),free_mb=shutil.disk_usage("/tmp").free//1000000)
threading.Thread(target=pulse37,daemon=True).start()
emit("k37_start",phase=phase,seconds=int(deadline-start))
def fetch37(cmd,env):
    for attempt in range(3):
        try:return run(cmd,3600,env=env)
        except (subprocess.CalledProcessError,subprocess.TimeoutExpired) as ex:
            if attempt==2 or not enough(2100):raise
            emit("k37_download_retry",attempt=attempt+1,reason=type(ex).__name__)
            time.sleep(25*(attempt+1))
'''
    src=src[:pos]+extras+"\n"+watch+"\n"+src[pos:]+read("k37stage.py")
    src=replace(src,'r["runtime_patch_sha256"]=patch_runtime(src)',
                'r["runtime_patch_sha256"]=patch_runtime(src);r["ple_patch_sha256"]=patch_zip(src) if phase=="ple" else None;r["mmid_patch_sha256"]=patch_moe37(src) if phase!="ple" else None')
    src=replace(src,'run([sys.executable,"-c",code,repo,x.rfilename,rev,str(md)],3600,env=env)',
                'fetch37([sys.executable,"-c",code,repo,x.rfilename,rev,str(md)],env)')
    src=replace(src,'splitlines()[-12:]','splitlines()[-55:]')
    src=replace(src,'env.update(OMP_NUM_THREADS=', 'env.update(HF_HUB_DOWNLOAD_TIMEOUT="180",OMP_NUM_THREADS=')
    src=replace(src,'__LARGE_PHASE__',repr(phase))
    src=replace(src,'__LARGE_INPUTS__',repr(dict(seed=seed,pilot=parent)))
    src=replace(src,'Kamara Large K3-004','Kamara K3-007') if src.count("Kamara Large K3-004")==1 else src.replace("Kamara Large K3-004","Kamara K3-007")
    compile(src,"k37payload","exec")
    return src

def client37():
    s=read("k023r_session.py")
    s=replace(s,'        code=code.replace("__K2_NATIVE__"', '        if "__K2_NATIVE__" in code:code=code.replace("__K2_NATIVE__"')
    s=replace(s,'"kaggle2-k023r-"','"kamara-k3-007-"')
    s=replace(s,'with_name("k023r_remote.py")','with_name("k37payload.py")')
    s=replace(s,'last_ping=time.monotonic()\n            while', '''last_ping=last_event=time.monotonic()
            last_report=last_ping
            while''')
    s=replace(s,'                try:\n                    data=ws.recv()', '''                if expected=="execute_reply" and time.monotonic()-last_report>=120:
                    quiet=int(time.monotonic()-last_event)
                    print("K37_WATCH",json.dumps(dict(quiet_seconds=quiet,remaining=int(until-time.monotonic()))),flush=True)
                    last_report=time.monotonic()
                    if quiet>2700:
                        print("K37_STALLED",flush=True)
                        return None
                try:
                    data=ws.recv()''')
    s=replace(s,'                                print("K2_CPU_PROGRESS"', '''                                last_event=time.monotonic()
                                print("K2_CPU_PROGRESS"''')
    s=replace(s,'        print("JUPYTER_PROBE_REPORT"', '''        from pathlib import Path
        checkpoint=report.pop("checkpoint",None)
        if checkpoint:
            Path("cpu-checkpoint.json").write_text(json.dumps(checkpoint,indent=2))
            report["checkpoint_saved"]=True
        print("JUPYTER_PROBE_REPORT"''')
    a=s.index('        if not report.get("cpu_only")')
    b=s.index('    except Exception as e:',a)
    s=s[:a]+'''        if report.get("cpu_only") and report.get("verified") and report.get("original_shards_restored") and checkpoint:
            return "CAPABILITY_BENCHMARK_RECORDED"
        return "KAMARA_K3_007_INCOMPLETE"
'''+s[b:]
    compile(s,"k37session","exec")
    return s
if __name__=="__main__":
    directory=Path(os.environ.get("GITHUB_WORKSPACE","."))/"pilot-input"
    found=list(directory.glob("kamara-k3-007-pilot-*/cpu-checkpoint.json"))
    f=max(found,key=lambda p:int(p.parent.name.split("-")[-1])) if found else directory/"cpu-checkpoint.json"
    phase=sys.argv[1]
    parent=json.loads(f.read_text()) if f.exists() and phase!="pilot" else None
    payload=build(phase,parent)
    (here/"k37payload.py").write_text(payload)
    (here/"k37session.py").write_text(client37())
    print("K37_READY",phase,len(payload),hashlib.sha256(payload.encode()).hexdigest(),bool(parent),flush=True)
