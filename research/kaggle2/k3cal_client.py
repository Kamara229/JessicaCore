"""Launch the CAL payload through the checked private CPU transport."""
from k39client import client39
from k37prepare import replace

def client_cal():
    s=client39().replace('k39payload.py','k3cal_payload.py').replace('kamara-k3-009-','kamara-k3-cal-')
    s=s.replace('K39_','K3CAL_').replace('k39_checkpoint','k3cal_checkpoint').replace('KAMARA_K3_009_', 'KAMARA_K3_CAL_')
    # K3-009 combine was running at 21:17:51Z on Dec 26. Its one cancel
    # request was accepted. Do not depend on the missing Jupyter delete reply:
    # require both expiry of its 12-hour CPU session and a fresh idle audit.
    s=replace(s,'active=[]; uncertain=[]; no_batch=0','''prior_handle=owner+"/kamara-k3-009-combine-t1-r1-51995292735"
if time.time()<__PREVIOUS_DEADLINE__:
    sys.exit("PREVIOUS_CPU_WINDOW_OPEN")
refs.add(prior_handle)
active=[]; uncertain=[]; no_batch=0''')
    import datetime
    cutoff=datetime.datetime(2026,12,27,9,20,tzinfo=datetime.timezone.utc)
    s=s.replace('__PREVIOUS_DEADLINE__',str(int(cutoff.timestamp())))
    s=replace(s,'    state=m.group(1).upper() if m else "UNKNOWN"', '''    state=m.group(1).upper() if m else "UNKNOWN"
    if ref==prior_handle:
        print("K3CAL_PRIOR_STATUS",state,"outside_previous_window",True,flush=True)
        if st.returncode or state not in ("COMPLETE","ERROR","CANCELLED","CANCELED","FAILED","CANCEL_ACKNOWLEDGED","INACTIVE"):
            sys.exit("PREVIOUS_STATUS_UNCONFIRMED")''')
    # Preserve the entire session cancellation protocol. If DELETE times out,
    # query the authenticated Jupyter list, never start a second kernel here.
    i=s.index('        if kid:\n            try:\n                rr=http.delete')
    j=s.index('        http.close()',i)
    s=s[:i]+'''        if kid:
            confirmed=False
            try:
                rr=http.delete(base+"/api/kernels/"+kid,headers=headers,timeout=15,allow_redirects=False)
                print("JUPYTER_KERNEL_DELETE_HTTP",rr.status_code,flush=True)
                confirmed=rr.status_code==204
            except Exception as exc:
                print("K3CAL_DELETE_ERROR",type(exc).__name__,flush=True)
            if not confirmed:
                for pause in (1,5,12):
                    time.sleep(pause)
                    try:
                        probe=http.get(base+"/api/kernels",headers=headers,timeout=8,allow_redirects=False)
                        print("K3CAL_CLOSURE_CHECK_HTTP",probe.status_code,flush=True)
                        if probe.status_code in (401,403,429):break
                        if probe.status_code==200:
                            records=probe.json()
                            if isinstance(records,list) and all(isinstance(x,dict) and isinstance(x.get("id"),str) and x["id"] for x in records):
                                if kid not in {x["id"] for x in records}:
                                    confirmed=True
                                    break
                    except Exception as exc:
                        print("K3CAL_CLOSURE_QUERY_ERROR",type(exc).__name__,flush=True)
            print("K3CAL_KERNEL_CLOSED" if confirmed else "JUPYTER_KERNEL_DELETE_UNCONFIRMED",flush=True)
'''+s[j:]
    compile(s,'k3cal_session','exec')
    return s
