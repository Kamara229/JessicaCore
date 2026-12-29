"""Prepare one serialized benchmark with instrumentation. Base modules are read-only."""
import hashlib
import json
from pathlib import Path

import k11_prepare as prior
from k37prepare import here, read, replace
from k11p_after import RUN, SHA, JOB


def payload(fit=64):
    if type(fit) is not int or fit not in range(32,65,4):
        raise ValueError('invalid calibration size')
    p=prior.payload()
    seam='import threading\n_stop37='
    extra='\n'.join([read('k11p_expert.py'),read('k11p_native.py'),
                     'K11P_NATIVE='+repr(read('k11p_native.inc')),
                     read('k11p_server.py'),read('k11p_trace.py')])
    p=replace(p,seam,extra+'\n'+seam)
    p=replace(p,"('train',LEARN_CAL,train)",f"('train',LEARN_CAL[:{fit}],train)")
    # Profile the requested 1.1 arm even if the session runs out of time.
    # Preserve the positional contract of the independently replayed gate.
    p=replace(p,"    for variant,mode in [('baseline','O'),('adaptive','A')]:",
              """    r['profile_order']=['adaptive','baseline']
    for variant,mode in [('adaptive','A'),('baseline','O')]:""")
    p=replace(p,"    g=k11_gate(r,suite,stream_gate,K11_REFERENCE)",
              """    r['arms'].sort(key=lambda a: a['variant']!='baseline')
    g=k11_gate(r,suite,stream_gate,K11_REFERENCE)""")
    patch='                r["trace_sha256"]=pool_patch(src)'
    p=replace(p,patch,patch+"""
                r["expert_profile_sha256"]=k11p_expert_patch(src)
                r["graph_profile_sha256"]=k11p_patch(src)
                r["server_profile_sha256"]=k11p_patch_server(src)
                r["profile_hardware"]=k11p_hardware()
                emit('k11p_hardware',**r["profile_hardware"])""")
    ask='            row=ram_ask(pid,task,until,label)'
    p=replace(p,ask,"""            global k11p_variant
            k11p_variant=variant
            k11p_clear(root)
"""+ask)
    tick="                lean_tick(label,task,samples[-1])"
    p=replace(p,tick,tick+"\n                k11p_partial(root,task,emit)")
    failed="        emit('local_request_failed',id=task['id'],kind=type(exc).__name__,"
    p=replace(p,failed,"        k11p_partial(root,task,emit)\n"+failed)
    mark="            row['recurrence']=k11_counts(variant)"
    p=replace(p,mark,mark+"\n            k11p_collect(root,r,variant,row,emit)")
    compile(p,'k11p-probe','exec')
    return p


def wire():
    # Keep the original single submission and journal recovery. Compress both
    # on transmission, including the same-kernel reconnect response.
    s=read('k3pool_wire.py')
    if s.count('json.dumps([r,pool_events])')!=2:
        raise ValueError('unexpected remote transport')
    s=s.replace('json.dumps([r,pool_events])','k11p_pack(r,pool_events)')
    s=replace(s,'    pair = json.loads(ast.literal_eval(value)) if value else None',"""    import zlib,base64
    packet=ast.literal_eval(value) if value else None
    pair=json.loads(zlib.decompress(base64.b64decode(packet,validate=True))) if packet and packet!='null' else None""")
    compile(s,'k11p-wire','exec')
    return s


def transport(no_session=False):
    s=replace(prior.transport(),'slug="kamara-11-local-"','slug="kamara-11-profile-"')
    s=replace(s,'from k3pool_wire import inputs, Events, measure, session_updates',
                'from k11p_generated_wire import inputs, Events, measure, session_updates')
    if not no_session:
        s=replace(s,'prior_pool=owner+"/kamara-k3-lean-modular-t1-r1-52548294925"',
                  f'prior_pool=owner+"/kamara-11-local-modular-t1-r1-{RUN}"')
    compile(s,'k11p-session','exec')
    return s


if __name__=='__main__':
    info=json.loads(Path('cpu-prior.json').read_text())
    if ((info['run'],info['job'],info['sha'])!=(RUN,JOB,SHA) or
        (info['closed'],info['no_session'],info['proof']) not in
            [(True,False,'artifact'),(True,False,'log'),(False,True,'no_session')]):
        raise SystemExit('K11P_RELEASE_REQUIRED')
    source=payload(info['training'].get('fit',64))
    (here/'k3cal_payload.py').write_text(source)
    (here/'k11p_generated_wire.py').write_text(wire())
    (here/'k3cal_session.py').write_text(transport(info['no_session']))
    (here/'k11_steps.py').write_text(prior.runner())
    print('K11P_LOCAL_POOL',len(source),hashlib.sha256(source.encode()).hexdigest())
