"""Single-flight watchdog. Retry only after confirmed teardown or before creation."""
import os,sys,time,subprocess,shutil,json,threading
from pathlib import Path
base=Path(__file__).resolve().parent
def release_slot():
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"],"a") as f:print("safe=true",file=f)
phase=sys.argv[1]
assert phase in ("pilot","ple","moe")
deadline=min(float(os.environ['K37_STOP'])-180,time.time()+267*60)
os.environ["PYTHONUNBUFFERED"]="1"

def copy_attempt(i):
    folder=Path("attempt-"+str(i));folder.mkdir(exist_ok=True)
    for file in Path.cwd().glob('cpu-*.json*'):
        shutil.copy2(file,folder/file.name)
def launch(i):
    env=os.environ.copy()
    mins=int((deadline-time.time())//60)
    if mins<30:
        release_slot()
        raise SystemExit("K37_INSUFFICIENT_BUDGET")
    env.update(K2_PROFILE=phase+"-t"+str(i)+"-r"+env.get("GITHUB_RUN_ATTEMPT","1"),
               K2_MINUTES=str(mins),K2_SMOKE="false")
    p=subprocess.Popen([sys.executable,"-u",str(base/"k37session.py")],env=env,stdout=subprocess.PIPE,
                      stderr=subprocess.STDOUT,text=True,errors="replace")
    state={"last_control":time.monotonic(),"last_work":time.monotonic(),"last_stage":"starting","phase":phase,
           "attempt":i,"session_requested":False,"cancelled":False,"completed":False,"terminal":False,
           "possible_transport_error":False}
    def relay():
        for line in p.stdout:
            if "PRIVATE_NOTEBOOK_SLUG" in line:state["session_requested"]=True
            if "SESSION_CANCEL_ACCEPTED" in line:state["cancelled"]=True
            if "CAPABILITY_BENCHMARK_RECORDED" in line:state["completed"]=True
            if any(x in line for x in ["forbidden","unauthorized","quota","phone","OTHER_BATCH_ACTIVE","CLEANUP_UNCONFIRMED","KAMARA_K3_007_INCOMPLETE"]):
                state["terminal"]=True
            if any(x in line for x in ["HTTP 5","429","timed out","Timeout","Connection","TEMPORARY","REMOTE_PROBE_NO_REPLY","K37_STALLED","KERNEL_NOT_READY","JUPYTER_CONNECTION_OR_EXECUTION_FAILED","OWNED_LIST_FAILED","OWNED_BATCH_STATE_UNVERIFIED","ACCOUNT_UNRESOLVED"]):
                state["possible_transport_error"]=True
            if line.startswith("K2_CPU_PROGRESS "):
                try:
                    rec=json.loads(line[len("K2_CPU_PROGRESS "):])
                    state["last_stage"]=rec.get('stage','')
                    if state["last_stage"]!="k37_heartbeat":state["last_work"]=time.monotonic()
                except ValueError:pass
            state["last_control"]=time.monotonic()
            # Avoid GitHub Actions log line length limits. The full report is a local artifact.
            print(line[:14000].rstrip(),flush=True)
    t=threading.Thread(target=relay,daemon=True);t.start()
    while True:
        try:p.wait(timeout=120);break
        except subprocess.TimeoutExpired:
            t1=time.monotonic()
            info=dict(state,runner_timestamp=int(time.time()),remaining=int(deadline-time.time()),
                      quiet=int(t1-state["last_control"]),since_progress=int(t1-state["last_work"]))
            print("K37_CONTROL",json.dumps(info),flush=True)
            with open("cpu-health.jsonl","a") as f:f.write(json.dumps(info)+"\n")
            if info["quiet"]>600 or info["since_progress"]>2700:
                print("::warning::K3-007 slow operation, checking session health")
            if time.time()>deadline+60 or info["quiet"]>3000:
                p.terminate()
                try:p.wait(timeout=75)
                except subprocess.TimeoutExpired:p.kill();p.wait()
                break
    t.join(timeout=10)
    copy_attempt(i)
    ok=not p.returncode and state["completed"] and state["cancelled"]
    retry=(not ok and not state["terminal"] and not state["completed"] and
           (state["cancelled"] or not state["session_requested"]) and state["possible_transport_error"])
    return ok,retry,(state["cancelled"] or not state["session_requested"])
for attempt in (1,2):
    ok,retry,safe=launch(attempt)
    if ok:break
    if not retry or attempt==2 or deadline-time.time()<3900:
        if safe:release_slot()
        raise SystemExit("K37_SESSION_INCOMPLETE")
    print("K37_SAFE_RETRY",phase,flush=True)
    time.sleep(45)
    for name in ("cpu-report.json","cpu-checkpoint.json"):Path(name).unlink(missing_ok=True)
release_slot()
report=json.loads(Path("cpu-report.json").read_text())
assert report["phase"]==phase and report["verified"] and report["original_shards_restored"]
print("K37_TECHNICAL_OK",phase,"quality",report.get("quality_passed"),"pass",report.get("candidate_pass"))
if not report.get("quality_passed"):print("::warning::Candidate did not pass quality criteria. Retain baseline.")

