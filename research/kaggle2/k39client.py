"""Build the K3-009 transport from the reviewed CPU-only K3-007 client."""
from k37prepare import client37, replace

def client39():
    s=client37().replace("k37payload.py","k39payload.py").replace("kamara-k3-007-", "kamara-k3-009-")
    s=s.replace("K37_", "K39_").replace("KAMARA_K3_007_INCOMPLETE","KAMARA_K3_009_INCOMPLETE")
    s=replace(s,"workflow_started=time.monotonic()",'''workflow_started=time.monotonic()
import signal, atexit
from pathlib import Path
def save39(path,item):
    path=Path(path)
    temp=path.with_suffix(".tmp")
    temp.write_text(json.dumps(item,ensure_ascii=False,allow_nan=False,indent=2))
    temp.replace(path)
def progress39(item):
    if not isinstance(item,dict):return
    if item.get("stage")=="k39_checkpoint":
        check=item.get("checkpoint")
        if isinstance(check,dict) and check:
            save39("cpu-checkpoint.json",check)
        item={"stage":"k39_checkpoint","saved":bool(check)}
    clean=json.dumps(item,ensure_ascii=False)
    with Path("cpu-progress.jsonl").open("a") as fd:
        fd.write(clean+"\\n")
    print("K2_CPU_PROGRESS",clean,flush=True)
requested39=False
@atexit.register
def exit39():
    if not requested39:print("K39_NO_SESSION_REQUESTED",flush=True)
def stop39(*_):
    signal.signal(signal.SIGTERM,signal.SIG_IGN)
    raise SystemExit("K39_TIME_LIMIT_OR_CANCELLATION")
signal.signal(signal.SIGTERM,stop39)
''')
    # A session request may not succeed even though the private notebook save did.
    s=replace(s,"        op=client.kernels.kernels_api_client.create_kernel_session(req)",'''        if time.monotonic()-workflow_started > int(os.environ["K2_MINUTES"])*60-1500:
            raise SystemExit("K39_INSUFFICIENT_SESSION_TIME")
        requested39=True
        print("K39_SESSION_REQUESTING",flush=True)
        op=client.kernels.kernels_api_client.create_kernel_session(req)''')
    s=replace(s,'        def receive(mid, expected, seconds):','''        partial39=""
        def receive(mid, expected, seconds):
            nonlocal partial39''')
    start=s.index('                    for line in str(ev.get(')
    stop=s.index('                if kind==expected:',start)
    s=s[:start]+'''                    text39=partial39+str(ev.get("content",{}).get("text",""))
                    pieces=text39.split("\\n")
                    partial39=pieces.pop()
                    if len(partial39)>8_000_000:
                        raise ValueError("stream record too long")
                    for line in pieces:
                        if line.startswith("K2_CPU_PROGRESS "):
                            try:parsed=json.loads(line[len("K2_CPU_PROGRESS "):])
                            except ValueError:continue
                            last_event=time.monotonic()
                            progress39(parsed)
'''+s[stop:]
    start=s.index('        if checkpoint:\n')
    stop=s.index('        if report.get("cpu_only")',start)
    s=s[:start]+'''        if checkpoint:
            save39("cpu-checkpoint.json",checkpoint)
            report["checkpoint_saved"]=True
        save39("cpu-report.json",report)
        summary={k:report.get(k) for k in ("phase","verified","quality_passed","original_shards_restored","checkpoint_saved","elapsed_seconds")}
        print("JUPYTER_PROBE_REPORT",json.dumps(summary),flush=True)
'''+s[stop:]
    s=replace(s,'                print("JUPYTER_KERNEL_DELETE_HTTP",rr.status_code,flush=True)', '''                print("JUPYTER_KERNEL_DELETE_HTTP",rr.status_code,flush=True)
                if rr.status_code==204:
                    print("K39_KERNEL_CLOSED",flush=True)
                elif rr.status_code in (200,202,404):
                    probe=http.get(base+"/api/kernels",headers=headers,timeout=10,allow_redirects=False)
                    if probe.status_code==200 and probe.json()==[]:
                        print("K39_KERNEL_CLOSED",flush=True)''')
    s=replace(s,'    for sid in ids:', '    accepted39=0\n    for sid in ids:')
    s=replace(s,'                cancelled=True','                accepted39+=1')
    s=replace(s,'    if op is not None and not cancelled','''    cancelled=bool(ids) and accepted39==len(ids)
    print("K39_CLEANUP",json.dumps(dict(requested=requested39,ids=len(ids),accepted=accepted39)),flush=True)
    if op is not None and not cancelled''')
    compile(s,'k39session.py','exec')
    return s

if __name__=="__main__":
    from pathlib import Path
    Path(__file__).with_name("k39session.py").write_text(client39())
