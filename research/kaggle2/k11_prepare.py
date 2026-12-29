"""One private CPU session. No builder for PLE or any base weights."""
import ast
import hashlib
import k3local_prepare as local
from k37prepare import here, read, replace
from k3lean_cache import patch_cache
from k3lean_compare import REFERENCE
from k3lean_prepare import patch_fetch, section, TELEMETRY


def client_helpers():
    src=read('k38runtime.py')
    return (src[src.index('def post38('):src.index('def setup38(')] +
            src[src.index('def tokens38('):src.index('def capture38(')])


def pool_cache(p):
    p=patch_fetch(patch_cache(p))
    # Retain direct positional reads on local storage. Reduce retention
    # before the measured session ceiling and permit more scratch headroom.
    line,=[x for x in p.splitlines() if x.startswith('K3_DISPATCH=')]
    c=ast.literal_eval(line.split('=',1)[1])
    c=replace(c,'budget=15200000000ULL','budget=14500000000ULL')
    c=replace(c,'fit<112) fit=112','fit<96) fit=96')
    c=replace(c,'bytes<14600000000ULL','bytes<14000000000ULL')
    c=replace(c,'kl_target=112;','kl_target=96;')
    p=replace(p,line,'K3_DISPATCH='+repr(c))
    # Mark one-pass traffic on our private scratch descriptors only.
    p=replace(p,"        writer = _PleFile(stack, out, True)", """        if hasattr(os,'POSIX_FADV_NOREUSE'):
            try:
                os.posix_fadvise(out.fileno(),0,0,os.POSIX_FADV_NOREUSE)
            except OSError:
                pass
        writer = _PleFile(stack, out, True)""")
    p=replace(p,'if end-begin >= 64<<20 or end==size:', 'if end-begin >= 32<<20 or end==size:')
    p=replace(p,"e.update(KAMARA_ROUTER_LAYER=", "e.update(K11_DIR=str(root),K3_LEAN_IO='16',KAMARA_ROUTER_LAYER=")
    p=replace(p,"        run['local_io']=local_io(logs)","""        run['local_io']=local_io(logs)
        run['read_queue']=lean_counts(logs)
        emit('k11_queue',variant=variant,**run['read_queue'])""")
    p=replace(p,"            samples.append(ram_probe(pid))","""            samples.append(ram_probe(pid))
            if len(samples)%240==0:
                lean_tick(label,task,samples[-1])""")
    return p


def payload():
    p=pool_cache(local.payload())
    data='\n'.join([read('k3cal_data.py'),client_helpers(),read('k11_fit.py'),read('k11_cycle.py'),
                    read('k11_gate.py'),'K11_REFERENCE='+repr(REFERENCE),TELEMETRY])
    seam='import threading\n_stop37='
    p=replace(p,seam,data+'\n\n'+seam)
    p=replace(p,'    s=_mod_graph(s)','    s=_mod_graph(s)\n    k11_cpp='+repr(read('k11_recur.inc'))+r'''
    hook = '    ggml_tensor * cur = head_mix.cur;'
    if s.count(hook)!=1:
        raise ValueError('unexpected Qwen final mixer')
    s=k11_cpp+'\n'+s.replace(hook,hook+'\n    cur = ggml_map_custom1(ctx0, cur, k11_apply, 1, nullptr);')''')
    p=replace(p,'def io_arm(label, until, suite):','def io_arm(label, until, suite, variant):')
    p=replace(p,'    run = dict(label=label, rows=[], runtime_ok=False)',
              '    run = dict(label=label, variant=variant, rows=[], runtime_ok=False)')
    p=replace(p,"        run['local_mapped']=local_mappings(","""        run['startup']=r['pool_startup']
        run['local_mapped']=local_mappings(""")
    p=replace(p,"        emit('ram_server',label=label,", "        emit('ram_server',variant=variant,label=label,")
    p=replace(p,"                stream_sample({0:'warmup'", "                stream_sample(variant+'_'+{0:'warmup'")
    p=replace(p,"            row=ram_ask(pid,task,until,label)","""            ctl38('O' if variant=='baseline' else 'A')
            row=ram_ask(pid,task,until,label)
            row['recurrence']=k11_counts(variant)""")
    p=replace(p,"            emit('ram_result',label=label,**row)","""            emit('ram_result',variant=variant,label=label,**row)
            if idx in (0,1,2,3):
                emit('k11_'+variant+'_'+('warmup' if idx==0 else 'speed'+str(idx)),
                     id=task['id'],tokens=row['tokens'],recurrence=row['recurrence'])""")
    p=replace(p,"            try:\n                arm=io_arm('pool',deadline-900,suite)", """            try:
                k11_cycle()""")
    p=section(p,"                r['checkpoint']['evidence']={'pool':arm['witness']}",
              '            except Exception as problem:', '')
    p=replace(p,"                err('pool',problem)",'''                import traceback
                emit('k11_error',kind=type(problem).__name__,
                     frames=[(v.name,v.lineno) for v in traceback.extract_tb(problem.__traceback__)[-6:]])
                err('pool',problem)''')
    p=section(p,"    arm = r['arms'][0]\n    g = stream_gate", '"""Verify a prebuilt K37A',
              """    if len(r['arms'])!=2:
        return
    g=k11_gate(r,suite,stream_gate,K11_REFERENCE)
    r['comparisons']['pool']=g
    r['checkpoint']['comparisons']['pool']=g
    r.update(verified=g['technical'],quality_passed=g['quality_passed'],goal_met=g['goal_met'],
             whole_session_goal_met=g['goal_met'],packed_expert_decode=all(a['runtime_ok'] for a in r['arms']))
    emit('ram_comparison',**{k:v for k,v in g.items() if k not in ('baseline','adaptive')})
    emit('k3cal_checkpoint',checkpoint=r['checkpoint'])""")
    compile(p,'k11-probe','exec')
    return p


def transport():
    s=replace(local.transport(),'slug="kamara-k3-local-"','slug="kamara-11-local-"')
    s=replace(s,'prior_pool=owner+"/kamara-k3-pool-modular-t1-r1-52496207526"',
              'prior_pool=owner+"/kamara-k3-lean-modular-t1-r1-52548294925"')
    s=replace(s,'startswith("local_")','startswith(("local_","k11_"))')
    compile(s,'k11-session','exec')
    return s


MILESTONES = dict(start='pool_requested',cpu='ram_start',mount='mod_inputs',volume='local_begin',
    copy='local_ready',engine='pool_engine_ready',inventory='ram_inventory',boot='pool_boot',
    server='k11_calibration_ready',features='k11_minimum_fit',fit='k11_trained',
    offwarm='k11_baseline_warmup',offspeed='k11_baseline_speed3',off='k11_baseline_done',
    onwarm='k11_adaptive_warmup',first='k11_adaptive_speed1',second='k11_adaptive_speed2',
    third='k11_adaptive_speed3',on='k11_adaptive_done',paired='ram_comparison',finish=None)


def runner():
    s=replace(local.runner(),'k3mod_guard.py','k11_guard.py')
    s=section(s,'assert phase=="modular"','log=Path(', 'assert phase=="modular" and mode in '+
              repr(tuple(MILESTONES)+('worker',)))
    s=section(s,'target={"start":','with log.open("rb")','target='+repr(MILESTONES)+'[mode]')
    compile(s,'k11-steps','exec')
    return s


if __name__=='__main__':
    source=payload()
    (here/'k3cal_payload.py').write_text(source)
    (here/'k3cal_session.py').write_text(transport())
    (here/'k11_steps.py').write_text(runner())
    print('K11_LOCAL_POOL',len(source),hashlib.sha256(source.encode()).hexdigest())
