"""K3-008. Strictly serial CPU sessions. No second trial of a held-out response."""
import json, os, re, shutil, subprocess, sys, threading, time
from pathlib import Path

root=Path(__file__).resolve().parent

def event(st,line):
    # Parse only client-owned control messages, never inference data.
    if line.startswith("K2_CPU_PROGRESS "):
        try:stage=json.loads(line[len("K2_CPU_PROGRESS "):]).get("stage","")
        except (ValueError,AttributeError):return
        st["last_stage"]=stage
        if stage not in ("k37_heartbeat","k38_heartbeat"):st["last_work"]=time.monotonic()
        if stage in ("k38_checkpoint","k38_result"):st["frozen"]=True
        return
    if line=="K38_NO_SESSION_REQUESTED":st["no_request"]=True
    if line=="K38_SESSION_REQUESTING":st["requested"]=True
    if line=="K38_KERNEL_CLOSED":st["closed"]=True
    if line.startswith("K38_CLEANUP "):
        try:
            record=json.loads(line.split(" ",1)[1])
            st["cancelled"]=record["ids"]>0 and record["ids"]==record["accepted"]
        except (ValueError,KeyError,TypeError):st["terminal"]=True
    if line=="INTERACTIVE_RESULT CAPABILITY_BENCHMARK_RECORDED cleanup_accepted True":
        st["complete"]=True
    if re.search(r"forbidden|unauthorized|quota|permission|phone|invalid|unsupported|not allowed|RATE_LIMITED|OTHER_BATCH_ACTIVE|CLEANUP_UNCONFIRMED|KAMARA_K3_008_INCOMPLETE|TIME_LIMIT_OR_CANCELLATION|CANCEL_ERROR|CANCEL_REJECTED|EXECUTE_REPLY_ERROR|\b(401|403|429)\b",line,re.I):
        st["terminal"]=True
    if (re.search(r"^JUPYTER_(?:KERNELSPECS|CREATE_KERNEL)_HTTP 5\d\d$",line) or
        re.search(r"^(?:SAVE_ERROR|INTERACTIVE_API_ERROR|OWNED_LIST_ERROR).*['\"](?:http|signals)['\"]: (?:5\d\d|\[.*['\"]50[0234]['\"])",line) or
        re.search(r"^JUPYTER_ERROR_TYPE (?:ConnectionResetError|ConnectionError|WebSocketConnectionClosedException|ReadTimeout|ConnectTimeout)$",line)):
        st["transport"]=True

def safe(st):
    return ((st["no_request"] and not st["requested"]) or
            (st["requested"] and st["closed"] and st["cancelled"]))

def retryable(st):
    return (safe(st) and st["transport"] and not st["terminal"] and
            not st["frozen"] and not st["complete"])

def record(st,deadline):
    now=time.monotonic()
    info=dict(st,runner_timestamp=int(time.time()),remaining=int(deadline-time.time()),
              quiet=int(now-st["last_control"]),since_progress=int(now-st["last_work"]))
    print("K38_CONTROL",json.dumps(info),flush=True)
    with open("cpu-health.jsonl","a") as fd:fd.write(json.dumps(info)+"\n")
    if info["quiet"]>600 or info["since_progress"]>2700:
        print("::warning::K3-008 slow stage, checking heartbeat",flush=True)
    return info

def launch(phase,i,deadline):
    env=os.environ.copy()
    mins=int((deadline-time.time())//60)
    if mins<30:raise SystemExit("K38_INSUFFICIENT_BUDGET")
    env.update(K2_PROFILE=phase+"-t"+str(i)+"-r"+env.get("GITHUB_RUN_ATTEMPT","1"),
               K2_MINUTES=str(mins),K2_SMOKE="false",PYTHONUNBUFFERED="1")
    p=subprocess.Popen([sys.executable,"-u",str(root/"k38session.py")],env=env,stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT,text=True,errors="replace")
    st=dict(last_control=time.monotonic(),last_work=time.monotonic(),last_stage="starting",
            phase=phase,attempt=i,requested=False,no_request=False,closed=False,cancelled=False,
            complete=False,terminal=False,transport=False,frozen=False)
    def relay():
        for s in p.stdout:
            event(st,s.rstrip())
            st["last_control"]=time.monotonic()
            print(s[:10000].rstrip(),flush=True)
    worker=threading.Thread(target=relay,daemon=True)
    worker.start()
    while p.poll() is None:
        try:p.wait(timeout=max(0.2,min(120,deadline-time.time())))
        except subprocess.TimeoutExpired:
            info=record(st,deadline)
            if time.time()>=deadline or info["quiet"]>3000:
                st["terminal"]=True
                p.terminate()
                try:p.wait(timeout=90)
                except subprocess.TimeoutExpired:p.kill();p.wait()
                break
    worker.join(timeout=10)
    if worker.is_alive():raise SystemExit("K38_UNCONFIRMED_CLIENT")
    record(st,deadline)
    folder=Path("attempt-"+str(i));folder.mkdir(exist_ok=True)
    for f in Path.cwd().glob("cpu-*.json*"):
        shutil.copy2(f,folder/f.name)
    return (not p.returncode and st["complete"] and st["closed"] and st["cancelled"]),st

def main(phase):
    assert phase in ("learn","verify")
    stop=min(float(os.environ["K38_STOP"]),float(os.environ["K38_PHASE_STOP"]),time.time()+267*60)
    deadline=stop-120
    prior=os.environ.get("K38_RETRY_USED","false" if phase=="learn" else "unknown")
    may_retry=prior=="false" and os.environ.get("GITHUB_RUN_ATTEMPT","1")=="1"
    ok,st=launch(phase,1,deadline)
    used=prior=="true"
    # Rebuilding PLE26 takes about 70 min before the first example. No late restart.
    if not ok and may_retry and retryable(st) and deadline-time.time()>5700 and not Path("cpu-checkpoint.json").exists():
        print("K38_SAFE_RETRY",phase,flush=True)
        time.sleep(45)
        used=True
        ok,st=launch(phase,2,deadline)
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"],"a") as out:
            print("safe="+str(safe(st)).lower(),file=out)
            print("retry_used="+str(used).lower(),file=out)
    if not ok:raise SystemExit("K38_SESSION_INCOMPLETE")
    report=json.loads(Path("cpu-report.json").read_text())
    assert report["phase"]==phase and report["verified"] and report["original_shards_restored"]
    assert report["checkpoint_saved"] and Path("cpu-checkpoint.json").is_file()
    print("K38_TECHNICAL_OK",phase,"quality",report.get("quality_passed"))

if __name__=="__main__":main(sys.argv[1])
