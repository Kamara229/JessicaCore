"""Generate one measurement of two immutable private datasets on a fresh CPU."""
import hashlib
from k37prepare import here, read, replace
import k3mod_prepare as prior
from k3mod_saved import CORE
from k3pool_wire import PLE


def payload():
    p = prior.payload()
    mount = replace(read('k3pool_mount.inc'), '__CORE_SLUG__', repr(CORE))
    mount = replace(mount, '__PLE_SLUG__', repr(PLE))
    p = prior.section(p, 'def mod_inputs():', 'def mod_check_file(', mount)
    p = prior.section(p, 'def emit(stage,**kw):', '\n', '''import threading
pool_events=[]
pool_finished=False
pool_lock=threading.Lock()
def emit(stage,**kw):
    with pool_lock:
        row=json.dumps(dict(stage=stage,pool_seq=len(pool_events)+1,**kw),ensure_ascii=False)
        pool_events.append(row)
        print("K2_CPU_PROGRESS "+row,flush=True)''')
    p = replace(p, "        stream_sample('initial_sha256')", """        emit('pool_engine_ready',commit=commit)
        stream_sample('initial_sha256')""")
    p = replace(p,'def ram_start(label, until):',read('k3pool_layers.py')+'\n\ndef ram_start(label, until):')
    p = replace(p,'r["mmid_patch_sha256"]=patch_moe37(src)',
                'r["mmid_patch_sha256"]=patch_moe37(src)\n                r["trace_sha256"]=pool_patch(src)')
    p = prior.section(p,'    ready = min(until-60,time.monotonic()+600)', 'def ram_stop():',
                      """    return pool_wait(ram_server,root/(label+'.log'),until,r,emit,ram_probe)


""")
    line="            emit('ram_result',label=label,**row)"
    p = replace(p,line,line+"""
            if idx==3:
                emit('pool_speed_end',tokens=[x.get('tokens') for x in run['rows'][1:4]])""")
    p += '\npool_finished=True\n'
    compile(p, 'pool-probe', 'exec')
    return p


def transport():
    s = replace(prior.transport(False), 'slug="kamara-k3-mod-"', 'slug="kamara-k3-pool-"')
    s = prior.section(s, 'from k3mod_drive import mod_plan,assemble', 'request=ApiSaveKernelRequest()', '''from k3pool_wire import inputs, Events, measure, session_updates
try:
    plan=inputs(api,owner)
except Exception as exc:
    print("K3POOL_INPUT_ERROR",type(exc).__name__,flush=True)
    sys.exit("K3POOL_UNVERIFIED_INPUTS")
''')
    # Require the previous PLE session to be inactive at both audit points.
    s = replace(s, 'refs.add(bundle_handle)', '''refs.add(bundle_handle)
ple_handle=owner+"/kamara-k3-mod-assemble-t1-r1-52424687800"
refs.add(ple_handle)''')
    audit = 'active=[]; uncertain=[]; no_batch=0'
    extra = s[s.index('def mod_previous_assembly('):s.index(audit)]
    extra = extra.replace('mod_previous_assembly','pool_previous_ple').replace('bundle_handle','ple_handle')
    s = replace(s,audit,extra.replace('PREVIOUS_ASSEMBLY','PREVIOUS_PLE')+audit)
    s = replace(s,'    if ref==bundle_handle:', '''    if ref==ple_handle:
        pool_previous_ple(1)
        continue
    if ref==bundle_handle:''')
    s = replace(s,'mod_previous_assembly(2)','mod_previous_assembly(2)\ntime.sleep(1)\npool_previous_ple(2)')
    s = replace(s,'refs.add(ple_handle)', '''refs.add(ple_handle)
prior_pool=owner+"/kamara-k3-pool-modular-t1-r1-52457945345"
refs.add(prior_pool)''')
    check = extra.replace('pool_previous_ple','pool_previous_attempt').replace('ple_handle','prior_pool')
    s = replace(s,audit,check.replace('PREVIOUS_ASSEMBLY','PREVIOUS_POOL')+audit)
    s = replace(s,'    if ref==ple_handle:', '''    if ref==prior_pool:
        pool_previous_attempt(1)
        continue
    if ref==ple_handle:''')
    s = replace(s,'pool_previous_ple(2)','pool_previous_ple(2)\ntime.sleep(1)\npool_previous_attempt(2)')
    s = replace(s,'    with Path("cpu-progress.jsonl").open("a") as fd:', '''    if item.get("stage") in ("pool_layer","pool_boot"):
        with Path("cpu-layers.jsonl").open("a") as layer_log:
            print(clean,file=layer_log)
    with Path("cpu-progress.jsonl").open("a") as fd:''')
    s = replace(s,'        for i in range(113):','''        deadline=workflow_started+int(os.environ["K2_MINUTES"])*60
        acknowledged=False
        for i,op in enumerate(session_updates(op,client.common.operations_client.get_operation,deadline)):''')
    s = replace(s,'''            endpoints.extend(urls(op.metadata))
            endpoints.extend(urls(op.response))''','''            endpoints=list(urls(op.response))+list(urls(op.metadata))+endpoints
            if ids and not op.error and not acknowledged:
                acknowledged=True
                progress39(dict(stage="pool_requested",private_inputs=True,session_id_received=True))''')
    s = prior.section(s,'            time.sleep(8)\n            op=client.common.operations_client.get_operation',
                      'except Exception as e:\n    print("INTERACTIVE_API_ERROR"', '''        else:
            result="POOL_ALLOCATION_DEADLINE"
''')
    start = s.index('        ws=websocket.create_connection(')
    opener = s[start:s.index('\n',start)]
    s = replace(s,opener,'''        events=Events(progress39)
        def reconnect():
            nonlocal ws
            if ws is not None:
                try: ws.close(timeout=2)
                except Exception: pass
    '''+opener+'''
            ws.settimeout(4)
        reconnect()''')
    s = replace(s,'if time.monotonic()-last_ping>25:', 'if time.monotonic()-last_ping>12:')
    s = replace(s,'                    data=ws.recv()', '''                    data=ws.recv()
                    if not data: raise ConnectionResetError("channel closed")''')
    # Continue consuming the original execution's progress after reconnect.
    s = replace(s,'        partial39=""','        partial39=""\n        run_mid=None')
    s = replace(s,'                if ev.get("parent_header",{}).get("msg_id")!=mid: continue',
                '''                parent_id=ev.get("parent_header",{}).get("msg_id")
                if parent_id!=mid and not (kind=="stream" and run_mid and parent_id==run_mid): continue''')
    s = replace(s,'                            progress39(parsed)','                            events.accept(parsed)')
    s = replace(s,'        def execute(code,expr,seconds):','''        def execute(code,expr,seconds):
            nonlocal run_mid,partial39
            partial39=""''')
    s = replace(s,'            result=receive(mid,"execute_reply",seconds)', '''            if code: run_mid=mid
            result=receive(mid,"execute_reply",seconds)''')
    s = prior.section(s,'        value=execute(code,"json.dumps(r)",seconds+60)','        if report.pop("nonce",None)!=nonce:', '''        report=measure(execute,reconnect,code,nonce,seconds+60,events,
            (websocket.WebSocketConnectionClosedException,websocket.WebSocketTimeoutException,ConnectionError,OSError))
        if report is None:return "REMOTE_PROBE_NO_REPLY"
''')
    compile(s,'pool-client','exec')
    return s


def runner():
    s = replace(prior.runner(),'phase in ("assemble","modular")','phase=="modular"')
    s = prior.section(s,'if phase=="assemble":','elif mode=="start":')
    s = replace(s,'elif mode=="start":','if mode=="start":')
    s = replace(s,'"start","inventory"','"start","cpu","mount","engine","boot","speed","inventory"')
    s = replace(s,'"start":"ram_start"', '''"start":"pool_requested","cpu":"ram_start",
        "mount":"mod_inputs","engine":"pool_engine_ready","boot":"pool_boot","speed":"pool_speed_end"''')
    s = replace(s,'if mode=="start":\n    target="mod_inputs"\n','')
    compile(s,'pool-steps','exec')
    return s


if __name__=='__main__':
    source=payload()
    (here/'k3cal_payload.py').write_text(source)
    (here/'k3cal_session.py').write_text(transport())
    (here/'k3pool_steps.py').write_text(runner())
    print('K3POOL_READ_ONLY',len(source),hashlib.sha256(source.encode()).hexdigest())
