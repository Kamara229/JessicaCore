import json, os, re, subprocess, time, sys
workflow_started=time.monotonic()
from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.kernels.types.kernels_api_service import (
    ApiSaveKernelRequest, ApiCreateKernelSessionRequest, ApiCancelKernelSessionRequest)
from kagglesdk.kernels.types.kernels_enums import KernelExecutionType
def safe_error(e):
    msg=str(e).lower()
    resp=getattr(e,"response",None)
    return {"type":type(e).__name__,"http":getattr(resp,"status_code",None),
            "signals":[k for k in ("forbidden","unauthorized","permission","phone","verification","quota","accelerator","internet","not found","unsupported","invalid","not allowed") if k in msg]}
def cli(*args):
    for delay in (30,60,120,None):
        p=subprocess.run(["kaggle",*args],capture_output=True,text=True,timeout=60)
        if not p.returncode or not re.search(r"(?i)\b429\b|too many requests",p.stdout+" "+p.stderr):return p
        if delay is None or time.monotonic()-workflow_started+delay>600:
            sys.exit("RATE_LIMITED: no new session started")
        print("RATE_LIMIT_BACKOFF",delay,flush=True)
        time.sleep(delay)
c=cli("config","view")
m=re.search(r"(?im)^\s*(?:-\s*)?username\s*:\s*([a-z0-9][a-z0-9_-]*)\s*$",c.stdout)
if c.returncode or not m: sys.exit("ACCOUNT_UNRESOLVED")
owner=m.group(1)
print("::add-mask::"+owner)
# K2-010 already received successful deletion acknowledgement.
# Verify absence independently using the authenticated owner's listing,
# and check statuses of all notebooks returned before requesting L4.
import csv, io
old_slug="kaggle2-k008b-batch-49122776829"
old_handle=owner+"/"+old_slug
def diag(p):
    msg=(p.stdout+"\n"+p.stderr).lower()
    return {"exit":p.returncode,"signals":[k for k in ("404","not found","does not exist","no kernel","not exist","not accessible","permission","forbidden","unauthorized","401","403","429","500","503","error","unrecognized arguments","traceback") if k in msg]}
p=cli("kernels","status",old_handle)
print("REMOVED_BATCH_STATUS",json.dumps(diag(p)),flush=True)
help_result=cli("kernels","list","--help")
if help_result.returncode or not all(flag in help_result.stdout for flag in ("--mine","--csv","--page")):
    print("LIST_FLAGS",json.dumps({"mine":"--mine" in help_result.stdout,"csv":"--csv" in help_result.stdout,"page":"--page" in help_result.stdout}),flush=True)
    sys.exit("OWNED_LIST_UNAVAILABLE")
refs=set()
for page in range(1,51):
    ls=cli("kernels","list","--mine","--csv","--page",str(page))
    if ls.returncode:
        print("OWNED_LIST_ERROR",json.dumps(diag(ls)),flush=True); sys.exit("OWNED_LIST_FAILED")
    rows=list(csv.DictReader(io.StringIO(ls.stdout.lstrip("\ufeff"))))
    if not rows:
        print("OWNED_LIST_END",page,flush=True); break
    found=set()
    for row in rows:
        ref=row.get("ref") or row.get("slug") or row.get("kernelRef")
        if not isinstance(ref,str) or not re.fullmatch(r"[a-zA-Z0-9_-]+/[a-zA-Z0-9_-]+",ref):
            print("OWNED_LIST_SCHEMA",list(row.keys()),flush=True); sys.exit("OWNED_LIST_SCHEMA_UNKNOWN")
        if ref.split("/")[0].lower()==owner.lower(): found.add(ref)
    print("OWNED_LIST_PAGE",json.dumps({"page":page,"rows":len(rows),"owned":len(found)}),flush=True)
    if not found or found.issubset(refs): sys.exit("OWNED_LIST_PAGINATION_UNVERIFIED")
    refs.update(found)
else: sys.exit("OWNED_LIST_LIMIT")
if old_handle in refs: sys.exit("DELETED_BATCH_STILL_LISTED")
print("DELETED_BATCH_ABSENT_FROM_OWNED_LIST",flush=True)
# Check status of each listed notebook; QUICK_SAVE-only notebooks may
# report no batch version. Do not equate unrelated API errors with idle.
active=[]; uncertain=[]; no_batch=0
for ref in sorted(refs):
    time.sleep(1.0)
    st=cli("kernels","status",ref)
    msg=st.stdout+"\n"+st.stderr
    m=re.search(r"(?i)KernelWorkerStatus\.([A-Z_]+)",msg)
    if not m: m=re.search(r"(?i)\b(?:status|has status)\s*[:\"']*\s*(complete|running|queued|pending|error|cancelled|canceled|failed|cancel_acknowledged|cancel_requested)\b",msg)
    state=m.group(1).upper() if m else "UNKNOWN"
    if st.returncode==0 and state in ("COMPLETE","ERROR","CANCELLED","CANCELED","FAILED","CANCEL_ACKNOWLEDGED"): continue
    if st.returncode==0 and state in ("RUNNING","QUEUED","PENDING","CANCEL_REQUESTED","INITIALIZING"): active.append(state); continue
    if st.returncode==0 and state in ("NOT_STARTED","NONE","UNSPECIFIED","NOT_RUN","DRAFT","INACTIVE"): no_batch+=1; continue
    if re.search(r"(?i)no (?:kernel )?(?:run|version|execution|session)|not (?:yet )?(?:run|executed)|has not been run",msg) and not re.search(r"(?i)401|403|429|forbidden|unauthorized",msg): no_batch+=1; continue
    # Historical QUICK_SAVE notebooks from our own experiments are
    # not batch submissions; still stop on unrecognized errors.
    uncertain.append({"state":state,**diag(st)})
print("OWNED_BATCH_AUDIT",json.dumps({"owned":len(refs),"active":active,"no_batch":no_batch,"unknown":uncertain[:10],"unknown_count":len(uncertain)}),flush=True)
if active: sys.exit("OTHER_BATCH_ACTIVE")
if uncertain: sys.exit("OWNED_BATCH_STATE_UNVERIFIED")
print("OWNED_BATCH_QUEUE_CLEAR",flush=True)

slug="kaggle2-k023r-"+os.environ["K2_PROFILE"]+"-"+os.environ["GITHUB_RUN_ID"]
handle=owner+"/"+slug
print("PRIVATE_NOTEBOOK_SLUG",slug,flush=True)
api=KaggleApi()
api.authenticate()
request=ApiSaveKernelRequest()
request.slug=handle
request.new_title=slug.replace("-"," ")
request.language="python"
request.kernel_type="notebook"
request.is_private=True
request.enable_gpu=False
request.enable_internet=True
request.machine_shape="None"
request.kernel_execution_type=KernelExecutionType.QUICK_SAVE
request.text=json.dumps({"nbformat":4,"nbformat_minor":5,"metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"}},"cells":[{"id":"probe","cell_type":"code","execution_count":None,"metadata":{},"outputs":[],"source":"import torch\nprint(torch.cuda.is_available())"}]})
try:
    with api.build_kaggle_client() as client:
        saved=client.kernels.kernels_api_client.save_kernel(request)
except Exception as e:
    print("SAVE_ERROR",safe_error(e),flush=True)
    sys.exit(1)
if saved.error:
    print("SAVE_REJECTED",safe_error(ValueError(saved.error)),flush=True)
    sys.exit(1)
print("QUICK_SAVE_OK",saved.version_number,flush=True)
req=ApiCreateKernelSessionRequest()
req.slug=handle
req.language="python"
req.kernel_type="notebook"
req.machine_shape="None"
req.enable_internet=True
def session_ids(v):
    if isinstance(v,dict):
        for k,x in v.items():
            if k.replace("_","").lower() in ("kernelsessionid","sessionid") and str(x).isdigit() and int(x)>0:
                yield int(x)
            elif isinstance(x,(dict,list)):
                yield from session_ids(x)
    elif isinstance(v,list):
        for x in v: yield from session_ids(x)
def safe_fields(v):
    # Never print operation payloads, endpoints or connection credentials.
    if not isinstance(v,dict): return {}
    allowed={"machineshape","accelerator","status","state","enableinternet","enablegpu"}
    return {k:x for k,x in v.items() if k.replace("_","").lower() in allowed and (isinstance(x,bool) or (isinstance(x,str) and re.fullmatch(r"[a-zA-Z0-9_ -]{1,60}",x)))}
import requests, websocket, uuid, datetime
from urllib.parse import urlsplit, urlunsplit, parse_qsl
def urls(v):
    if isinstance(v,dict):
        for k,x in v.items():
            if k.replace("_","").lower() in ("jupyterurl","tokenizedjupyterurl","vscodecompatibleurl","jupyterserverurl","colabcompatibleurl") and isinstance(x,str):
                yield x
            elif isinstance(x,(dict,list)):
                yield from urls(x)
    elif isinstance(v,list):
        for x in v: yield from urls(x)
def allowed_url(raw):
    p=urlsplit(raw)
    host=p.hostname or ""
    if p.scheme!="https" or p.username or p.password or p.port not in (None,443) or p.fragment:
        return False
    if not host.endswith(".jupyter-proxy.kaggle.net"):
        return False
    return bool(re.fullmatch(r"/k/[0-9]+/[A-Za-z0-9_.~-]+/proxy/?",p.path))
def execute_probe(candidates):
    valid=[u for u in candidates if allowed_url(u)]
    print("JUPYTER_ENDPOINT_AVAILABLE",bool(valid),flush=True)
    if not valid:
        return "JUPYTER_ENDPOINT_UNAVAILABLE"
    raw=valid[0]
    p=urlsplit(raw)
    base=urlunsplit((p.scheme,p.netloc,p.path.rstrip("/"),"",""))
    params=dict(parse_qsl(p.query,keep_blank_values=True))
    # Credentials stay in process memory; never print URLs, headers or exceptions.
    token=params.get("token")
    if token:
        headers={"Authorization":"token "+token}
    else:
        headers={"Authorization":"Bearer "+os.environ["KAGGLE_API_TOKEN"]}
    http=requests.Session()
    http.trust_env=False
    kid=None
    ws=None
    nonce=uuid.uuid4().hex
    try:
        rr=http.get(base+"/api/kernelspecs",headers=headers,timeout=20,allow_redirects=False)
        print("JUPYTER_KERNELSPECS_HTTP",rr.status_code,flush=True)
        if rr.status_code!=200:
            return "JUPYTER_AUTH_OR_ENDPOINT_FAILED"
        specs=rr.json().get("kernelspecs",{})
        name="python3" if "python3" in specs else rr.json().get("default")
        if not isinstance(name,str) or name not in specs:
            return "NO_PYTHON_KERNEL"
        rr=http.post(base+"/api/kernels",headers=headers,json={"name":name},timeout=30,allow_redirects=False)
        print("JUPYTER_CREATE_KERNEL_HTTP",rr.status_code,flush=True)
        if rr.status_code not in (200,201):
            return "JUPYTER_KERNEL_CREATE_FAILED"
        kid=rr.json().get("id")
        if not isinstance(kid,str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,100}",kid):
            kid=None
            return "KERNEL_ID_INVALID"
        session=uuid.uuid4().hex
        channel="wss://"+p.netloc+p.path.rstrip("/")+"/api/kernels/"+kid+"/channels?session_id="+session
        ws=websocket.create_connection(channel,header=[k+": "+v for k,v in headers.items()],timeout=15,redirect_limit=0)
        print("WEBSOCKET_CONNECTED",flush=True)
        import struct
        def send(kind,content):
            mid=uuid.uuid4().hex
            msg={"header":{"msg_id":mid,"username":"runtime","session":session,"date":datetime.datetime.now(datetime.timezone.utc).isoformat(),"msg_type":kind,"version":"5.3"},"parent_header":{},"metadata":{},"content":content,"channel":"shell","buffers":[]}
            ws.send(json.dumps(msg))
            return mid
        def receive(mid, expected, seconds):
            until=time.monotonic()+seconds
            counts={}
            last_ping=time.monotonic()
            while time.monotonic()<until:
                try:
                    data=ws.recv()
                except websocket.WebSocketTimeoutException:
                    if time.monotonic()-last_ping>25:
                        ws.ping();last_ping=time.monotonic()
                    continue
                if isinstance(data,bytes):
                    try:
                        n,off=struct.unpack_from("!II",data)
                        if not 1<=n<=1000 or not 8<=off<len(data): continue
                        end=struct.unpack_from("!I",data,8)[0] if n>1 else len(data)
                        data=data[off:end].decode("utf-8")
                    except (ValueError,UnicodeError,struct.error): continue
                try: ev=json.loads(data)
                except (ValueError,TypeError): continue
                if not isinstance(ev,dict): continue
                kind=ev.get("msg_type",ev.get("header",{}).get("msg_type"))
                if not isinstance(kind,str) or not re.fullmatch(r"[a-z_]{1,60}",kind): continue
                counts[kind]=counts.get(kind,0)+1
                if ev.get("parent_header",{}).get("msg_id")!=mid: continue
                if kind=="stream":
                    for line in str(ev.get("content",{}).get("text","")).splitlines():
                        if line.startswith("K2_CPU_PROGRESS "):
                            try:
                                parsed=json.loads(line[len("K2_CPU_PROGRESS "):])
                                print("K2_CPU_PROGRESS",json.dumps(parsed,ensure_ascii=False),flush=True)
                                from pathlib import Path
                                with Path("cpu-progress.jsonl").open("a") as out:out.write(json.dumps(parsed,ensure_ascii=False)+"\n")
                            except (ValueError,OSError):pass
                if kind==expected:
                    print("JUPYTER_REPLY",kind,"frames",counts,flush=True)
                    return ev.get("content",{})
            print("JUPYTER_REPLY_TIMEOUT",expected,"frames",counts,flush=True)
            return None
        def execute(code,expr,seconds):
            mid=send("execute_request",{"code":code,"silent":False,"store_history":False,"user_expressions":{"answer":expr},"allow_stdin":False,"stop_on_error":True})
            result=receive(mid,"execute_reply",seconds)
            if result is None: return None
            if result.get("status")!="ok":
                print("EXECUTE_REPLY_ERROR",str(result.get("ename","unknown"))[:50],flush=True)
                return None
            ans=result.get("user_expressions",{}).get("answer",{})
            return ans.get("data",{}).get("text/plain") if ans.get("status")=="ok" else None
        ws.settimeout(4)
        ready=False
        for _ in range(3):
            if receive(send("kernel_info_request",{}),"kernel_info_reply",20) is not None:
                ready=True
                break
        if not ready: return "KERNEL_NOT_READY"
        if execute("","2+2",30)!="4": return "ARITHMETIC_NOT_VERIFIED"
        print("REMOTE_ARITHMETIC_VERIFIED",flush=True)
        from pathlib import Path
        code=Path(__file__).with_name("k023r_remote.py").read_text()
        code=code.replace("__K2_NATIVE__",repr(Path(__file__).with_name("k023r_native.py").read_text())).replace("__K2_SMOKE__",repr(os.environ.get("K2_SMOKE")=="true"))
        import ast
        seconds=int(os.environ["K2_MINUTES"])*60-240-int(time.monotonic()-workflow_started)
        if seconds<1200:return "INSUFFICIENT_SESSION_TIME"
        code=code.replace("__PROBE_NONCE_VALUE__",repr(nonce)).replace("__BENCHMARK_SECONDS__",str(seconds)).replace("__K2_PROFILE__",repr(os.environ["K2_PROFILE"]))
        compile(code,"gpu_runtime_probe","exec")
        value=execute(code,"json.dumps(r)",seconds+60)
        if value is None: return "REMOTE_PROBE_NO_REPLY"
        report=json.loads(ast.literal_eval(value))
        if report.pop("nonce",None)!=nonce: return "PROBE_NONCE_MISMATCH"
        print("JUPYTER_PROBE_REPORT",json.dumps(report,ensure_ascii=False),flush=True)
        from pathlib import Path
        Path("cpu-report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2))
        if not report.get("cpu_only"): return "CPU_ONLY_NOT_VERIFIED"
        if not all(report.get("network",{}).get(h,{}).get("http") for h in ("huggingface.co","github.com","pypi.org")): return "NETWORK_NOT_VERIFIED"
        if not report.get("model",{}).get("iq1_total_bytes"): return "MODEL_MANIFEST_UNVERIFIED"
        if not report.get("runtime",{}).get("cpu_engine_verified") or not report.get("runtime",{}).get("first_shard_verified"): return "RUNTIME_OR_SHARD_NOT_VERIFIED"
        benchmark=report.get("benchmark",{})
        if report.get("runtime",{}).get("error_type"):return "REMOTE_PHASE_FAILED"
        if not benchmark.get("attempted_total"):return "CAPABILITY_BENCHMARK_NO_RESULTS"
        if os.environ["K2_PROFILE"] in ("runtime","multi","physical") and not report.get("native_validation",{}).get("inference_from_archive_verified"):return "NATIVE_ARCHIVE_INFERENCE_NOT_VERIFIED"
        native=report.get("native_validation",{})
        if os.environ["K2_PROFILE"] in ("multi","runtime") and native.get("accepted_checks")!=native.get("expected_checks",-1):return "INCOMPLETE_ARCHIVE_CHECKS"
        if os.environ["K2_PROFILE"]=="physical" and not report.get("physical_storage",{}).get("physical_storage_gate_passed"):return "PHYSICAL_STORAGE_GATE_NOT_VERIFIED"
        if os.environ["K2_PROFILE"]=="activation" and not report.get("real_activation",{}).get("trace_confirmed"):return "REAL_NGRAM_TRACE_NOT_VERIFIED"
        if os.environ["K2_PROFILE"]=="activation" and (report.get("real_activation",{}).get("actual_gather_outputs",0)<1024 or benchmark.get("complete_total")!=benchmark.get("planned_count")):return "PLE_COVERAGE_GATE_NOT_PASSED"
        if os.environ["K2_PROFILE"]=="thinking" and (benchmark.get("complete_total")!=benchmark.get("planned_count") or benchmark.get("correct_total")!=benchmark.get("planned_count")):return "THINKING_QUALITY_GATE_NOT_PASSED"
        return "CAPABILITY_BENCHMARK_RECORDED"
    except Exception as e:
        print("JUPYTER_ERROR_TYPE",type(e).__name__,flush=True)
        return "JUPYTER_CONNECTION_OR_EXECUTION_FAILED"
    finally:
        if ws:
            try: ws.close()
            except Exception: pass
        if kid:
            try:
                rr=http.delete(base+"/api/kernels/"+kid,headers=headers,timeout=15,allow_redirects=False)
                print("JUPYTER_KERNEL_DELETE_HTTP",rr.status_code,flush=True)
            except Exception:
                print("JUPYTER_KERNEL_DELETE_UNCONFIRMED",flush=True)
        http.close()
ids=set()
endpoints=[]
op=None
cancelled=False
result="UNCONFIRMED"
try:
    with api.build_kaggle_client() as client:
        op=client.kernels.kernels_api_client.create_kernel_session(req)
        for i in range(113):
            ids.update(session_ids(op.metadata))
            ids.update(session_ids(op.response))
            endpoints.extend(urls(op.metadata))
            endpoints.extend(urls(op.response))
            print("INTERACTIVE_OPERATION",{"poll":i,"done":op.done,"session_id_present":bool(ids),"metadata":safe_fields(op.metadata),"response":safe_fields(op.response)},flush=True)
            if op.error:
                print("INTERACTIVE_REJECTED",{"code":op.error.code,"detail":safe_error(ValueError(op.error.message))},flush=True)
                result="REJECTED"
                break
            if op.done:
                result=execute_probe(endpoints) if op.response else "DONE_WITHOUT_RESPONSE"
                break
            if not op.name:
                result="NO_OPERATION_NAME"
                break
            time.sleep(8)
            op=client.common.operations_client.get_operation(name=op.name)
        else:
            result="OPERATION_POLL_LIMIT"
except Exception as e:
    print("INTERACTIVE_API_ERROR",safe_error(e),flush=True)
    result="API_ERROR"
finally:
    for sid in ids:
        try:
            cancel=ApiCancelKernelSessionRequest()
            cancel.kernel_session_id=sid
            with api.build_kaggle_client() as client:
                response=client.kernels.kernels_api_client.cancel_kernel_session(cancel)
            if response.error_message:
                print("CANCEL_REJECTED",safe_error(ValueError(response.error_message)),flush=True)
            else:
                cancelled=True
                print("SESSION_CANCEL_ACCEPTED",flush=True)
        except Exception as e:
            print("CANCEL_ERROR",safe_error(e),flush=True)
    if op is not None and not cancelled and result not in ("REJECTED",):
        print("CLEANUP_UNCONFIRMED_CHECK_PRIVATE_NOTEBOOK",slug,flush=True)
print("INTERACTIVE_RESULT",result,"cleanup_accepted",cancelled,flush=True)
if result!="CAPABILITY_BENCHMARK_RECORDED" or not cancelled:
    sys.exit(1)
