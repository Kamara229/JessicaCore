"""Expose Kaggle acknowledgments as live Actions steps without starting another kernel."""
from pathlib import Path
import os,sys,json,time,subprocess
root=Path(__file__).resolve().parent
phase,mode=sys.argv[1:]
assert phase in ("learn","verify") and mode in ("start","inventory","server","hook","calibrated","paired","finish","worker")
log=Path(".k3cal.log")
status=Path(".k3cal.exit")
safety=Path(".k3cal.safe").resolve()
if mode=="worker":
    # Never pass the runner's command files across step boundaries.
    env=os.environ.copy()
    env["GITHUB_OUTPUT"]=str(safety)
    code=subprocess.call([sys.executable,"-u",str(root/"k3cal_guard.py"),phase],env=env)
    tmp=Path(".k3cal.tmp")
    tmp.write_text(str(code))
    tmp.replace(status)
    raise SystemExit(code)
if mode=="start":
    assert not status.exists() and not log.exists()
    with log.open("w") as out:
        proc=subprocess.Popen([sys.executable,"-u",str(Path(__file__).resolve()),phase,"worker"],
            stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
    Path(".k3cal.pid").write_text(str(proc.pid))
pid=int(Path(".k3cal.pid").read_text())
def alive():
    if mode=="start" and proc.poll() is not None:return False
    try:return Path("/proc/%d/stat"%pid).read_text().rsplit(")",1)[1].split()[0]!="Z"
    except OSError:return False
offset=Path(".k3cal.offset")
target={"start":"k3cal_start","inventory":"k3cal_inventory","server":"k3cal_server",
        "hook":"k3cal_hook","calibrated":"k3cal_checkpoint","paired":"k3cal_pair","finish":None}[mode]
with log.open("rb") as data:
    if offset.exists():data.seek(int(offset.read_text()))
    while True:
        line=data.readline()
        if line:
            if not line.endswith(b"\n") and not status.exists() and alive():
                data.seek(-len(line),1)
                time.sleep(.2)
                continue
            value=line.decode(errors="replace").rstrip()
            print(value,flush=True)
            if target and value.startswith("K2_CPU_PROGRESS "):
                try:current=json.loads(value.split(" ",1)[1])["stage"]
                except (ValueError,KeyError):continue
                if current==target:
                    offset.write_text(str(data.tell()))
                    print("K3CAL_REMOTE_CONFIRMED",current,flush=True)
                    break
            continue
        if status.exists() or not alive():
            offset.write_text(str(data.tell()))
            if mode=="finish":
                if safety.exists():
                    for field in safety.read_text().splitlines():
                        if field in ("safe=true","safe=false","retry_used=true","retry_used=false"):
                            with open(os.environ["GITHUB_OUTPUT"],"a") as f:print(field,file=f)
                if not status.exists():raise SystemExit("K3CAL_WORKER_DISCONNECTED")
                raise SystemExit(int(status.read_text()))
            raise SystemExit("K3CAL_ENDED_BEFORE_"+target)
        time.sleep(4)
