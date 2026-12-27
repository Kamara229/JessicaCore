"""K3-CAL. Strictly serial CPU sessions. No second trial of a held-out response."""
import json, os, re, shutil, subprocess, sys, threading, time
from pathlib import Path

root=Path(__file__).resolve().parent

def event(st,line):
    # Parse only client-owned control messages, never inference data.
    if line.startswith("K2_CPU_PROGRESS "):
        try:stage=json.loads(line[len("K2_CPU_PROGRESS "):]).get("stage","")
        except (ValueError,AttributeError):return
        st["last_stage"]=stage
        if stage not in ("k37_heartbeat","k3cal_heartbeat"):st["last_work"]=time.monotonic()
        if stage in ("k3cal_feature","k3cal_checkpoint","k3cal_result","k37_result"):st["frozen"]=True
        return
    if line=="K3CAL_NO_SESSION_REQUESTED":st["no_request"]=True
    if line=="K3CAL_SESSION_REQUESTING":st["requested"]=True
    if line=="K3CAL_KERNEL_CLOSED":st["closed"]=True
    if line.startswith("K3CAL_CLEANUP "):
        try:
            record=json.loads(line.split(" ",1)[1])
            st["cancelled"]=record["ids"]>0 and record["ids"]==record["accepted"]
        except (ValueError,KeyError,TypeError):st["terminal"]=True
    if line=="INTERACTIVE_RESULT CAPABILITY_BENCHMARK_RECORDED cleanup_accepted True":
        st["complete"]=True
    # Match error tags or explicit HTTP statuses. Counters, timestamps, completed
    # notebook audits and generic progress may contain identical digit sequences.
    if line.startswith(("SAVE_REJECTED","INTERACTIVE_REJECTED","RATE_LIMITED","OTHER_BATCH_ACTIVE",
            "OWNED_BATCH_STATE_UNVERIFIED","CLEANUP_UNCONFIRMED","K3CAL_TIME_LIMIT_OR_CANCELLATION",
            "CANCEL_ERROR","CANCEL_REJECTED","EXECUTE_REPLY_ERROR","JUPYTER_KERNEL_DELETE_UNCONFIRMED",
            "INTERACTIVE_RESULT KAMARA_K3_CAL_INCOMPLETE")):
        st["terminal"]=True
    if re.fullmatch(r"JUPYTER_\w+_HTTP (?:401|403|429)",line):
        st["terminal"]=True
    if line.startswith(("SAVE_ERROR ","INTERACTIVE_API_ERROR ","OWNED_LIST_ERROR ")):
        try:
            import ast
            payload=ast.literal_eval(line.split(" ",1)[1])
            if not isinstance(payload,dict):raise ValueError("invalid error")
            signals=set(payload.get("signals") or [])
            http=payload.get("http")
            if signals.intersection({"forbidden","unauthorized","quota","permission","phone","invalid",
                                     "unsupported","not allowed","401","403","429"}) or http in (401,403,429):
                st["terminal"]=True
            if (http in (500,502,503,504) or signals.intersection({"500","502","503","504"})
                    or payload.get("type") in ("ConnectionResetError","ConnectTimeout","ReadTimeout")):
                st["transport"]=True
        except (ValueError,SyntaxError,TypeError):
            st["terminal"]=True
    if (re.fullmatch(r"JUPYTER_(?:KERNELSPECS|CREATE_KERNEL)_HTTP (?:500|502|503|504)",line) or
        re.fullmatch(r"JUPYTER_ERROR_TYPE (?:ConnectionResetError|ConnectionError|WebSocketConnectionClosedException|ReadTimeout|ConnectTimeout)",line)):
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
    print("K3CAL_CONTROL",json.dumps(info),flush=True)
    with open("cpu-health.jsonl","a") as fd:fd.write(json.dumps(info)+"\n")
    if info["quiet"]>600 or info["since_progress"]>2700:
        print("::warning::K3-CAL slow stage, checking heartbeat",flush=True)
    return info

def launch(phase,i,deadline):
    env=os.environ.copy()
    mins=int((deadline-time.time())//60)
    if mins<(135 if phase=="learn" else 100):raise SystemExit("K3CAL_INSUFFICIENT_BUDGET")
    env.update(K2_PROFILE=phase+"-t"+str(i)+"-r"+env.get("GITHUB_RUN_ATTEMPT","1"),
               K2_MINUTES=str(mins),K2_SMOKE="false",PYTHONUNBUFFERED="1")
    p=subprocess.Popen([sys.executable,"-u",str(root/"k3cal_session.py")],env=env,stdout=subprocess.PIPE,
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
                try:p.wait(timeout=105)
                except subprocess.TimeoutExpired:p.kill();p.wait()
                break
    worker.join(timeout=10)
    if worker.is_alive():raise SystemExit("K3CAL_UNCONFIRMED_CLIENT")
    record(st,deadline)
    folder=Path("attempt-"+str(i));folder.mkdir(exist_ok=True)
    for f in Path.cwd().glob("cpu-*.json*"):
        shutil.copy2(f,folder/f.name)
    return (not p.returncode and st["complete"] and st["closed"] and st["cancelled"]),st

def main(phase):
    assert phase in ("learn","verify")
    stop=min(float(os.environ["K3CAL_STOP"]),float(os.environ["K3CAL_PHASE_STOP"]),time.time()+267*60)
    deadline=stop-120
    prior=os.environ.get("K3CAL_RETRY_USED","false" if phase=="learn" else "unknown")
    may_retry=prior=="false" and os.environ.get("GITHUB_RUN_ATTEMPT","1")=="1"
    ok,st=launch(phase,1,deadline)
    used=prior=="true"
    # Rebuilding PLE26 takes about 70 min before the first example. No late restart.
    if not ok and may_retry and retryable(st) and deadline-time.time()> (9000 if phase=="learn" else 6600) and not Path("cpu-checkpoint.json").exists():
        print("K3CAL_SAFE_RETRY",phase,flush=True)
        time.sleep(45)
        used=True
        ok,st=launch(phase,2,deadline)
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"],"a") as out:
            print("safe="+str(safe(st)).lower(),file=out)
            print("retry_used="+str(used).lower(),file=out)
    if not ok:raise SystemExit("K3CAL_SESSION_INCOMPLETE")
    report=json.loads(Path("cpu-report.json").read_text())
    assert report["phase"]==phase and report["verified"] and report["original_shards_restored"]
    assert report["checkpoint_saved"] and Path("cpu-checkpoint.json").is_file()
    print("K3CAL_TECHNICAL_OK",phase,"quality",report.get("quality_passed"))

if __name__=="__main__":main(sys.argv[1])
