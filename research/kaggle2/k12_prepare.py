"""Prepare one private Local Pool OFF server with a fixed packed-byte budget."""
import hashlib
import json
from pathlib import Path

import k11p_prepare
import k12_limit
import k12_pool
import k12_storage
from k12_prior import IDENTITY, RUN
from k37prepare import here, read, replace
from k3lean_prepare import section


CYCLE = """
def k12_cycle():
    end = deadline-900
    if end-time.monotonic()<2400:
        raise TimeoutError('insufficient single-server budget')
    r.update(adapter=False,experiment='Kamara 1.2 Local Pool',promotion=False,profile_order=['baseline'])
    r['checkpoint']['evidence']={}
    stream_sample('baseline_startup')
    ctl38('O')
    emit('k12_start',remaining_s=round(end-time.monotonic(),1),recurrence=False)
    arm=io_arm('pool',end,suite,'baseline')
    r['checkpoint']['evidence']['baseline']=arm['witness']
    emit('k3cal_checkpoint',checkpoint=r['checkpoint'])
    if not arm['runtime_ok'] or (root/'head').exists():
        raise ValueError('missing packed evidence or unexpected adapter')
    emit('k12_done',rows=len(arm['rows']),elapsed_s=arm['elapsed_s'])
"""

MILESTONES = dict(start='pool_requested',cpu='ram_start',mount='mod_inputs',volume='local_begin',
                  copy='local_ready',engine='pool_engine_ready',inventory='ram_inventory',
                  boot='pool_boot',server='ram_server',warmup='k11_baseline_warmup',
                  first='k11_baseline_speed1',second='k11_baseline_speed2',third='k11_baseline_speed3',
                  controls='k12_done',check='ram_comparison',finish=None)


def payload():
    p=k11p_prepare.payload()
    p=k12_limit.patch(k12_pool.patch(k12_storage.patch(p)))
    # Use the same instrumented OFF graph as the archived baseline. Strip
    # training, the adapter writer and the other arm from the submitted code.
    p=section(p,'"""Four equally weighted curricula.', 'def ctl38(mode):','')
    p=section(p,'def tokens38(text,chat=False):','def k11_counts(variant):','')
    p=section(p,'def k11_cycle():','K11_REFERENCE=',CYCLE+'\n'+read('k12_gate.py'))
    p=replace(p,"            ctl38('O' if variant=='baseline' else 'A')","            ctl38('O')")
    p=replace(p,'                k11_cycle()', '                k12_cycle()')
    p=section(p,"    if len(r['arms'])!=2:", "    r['comparisons']['pool']=g",
              "    g=k12_gate(r,suite,stream_gate,K11_REFERENCE)")
    # Include high-water samples also captured between regular monitor ticks.
    p=replace(p,"    peaks = [io_session['peak_bytes']]", """    peaks = [io_session['peak_bytes']]
    for group in r.get('cache_watch',{}).get('stages',{}).values():
        peaks.append(group.get('peak',{}).get('current') or 0)""")
    p=replace(p,"    mod_validate(manifest)", """    mod_validate(manifest)
    if [(x['bytes'],x['sha256']) for x in manifest['parts']+[manifest['ple']]]!=K12_MODULES:
        raise ValueError('module pins differ from the OFF reference')""")
    compile(p,'k12-local-cpu','exec')
    return p


def transport():
    s=replace(k11p_prepare.transport(),'slug="kamara-11-profile-"','slug="kamara-12-pool-"')
    s=replace(s,'prior_pool=owner+"/kamara-11-local-modular-t1-r1-52558576325"',
              f'prior_pool=owner+"/kamara-11-profile-modular-t1-r1-{RUN}"')
    s=replace(s,'startswith(("local_","k11_"))','startswith(("local_","k11_","k12_"))')
    compile(s,'k12-session','exec')
    return s


def runner():
    s=replace(k11p_prepare.prior.runner(),'k11_guard.py','k12_guard.py')
    s=section(s,'assert phase=="modular"','log=Path(','assert phase=="modular" and mode in '+
              repr(tuple(MILESTONES)+('worker',)))
    s=section(s,'target={','with log.open("rb")','target='+repr(MILESTONES)+'[mode]')
    compile(s,'k12-steps','exec')
    return s


def prepared(prior):
    if not (prior.get('verified') is True and prior.get('closed') is True
            and all(prior.get(k)==v for k,v in IDENTITY.items())):
        raise ValueError('K12_RELEASE_REQUIRED')


if __name__=='__main__':
    prepared(json.loads(Path('cpu-prior.json').read_text()))
    source=payload()
    (here/'k3cal_payload.py').write_text(source)
    (here/'k11p_generated_wire.py').write_text(k11p_prepare.wire())
    (here/'k3cal_session.py').write_text(transport())
    (here/'k12_steps.py').write_text(runner())
    print('K12_LOCAL_POOL',len(source),hashlib.sha256(source.encode()).hexdigest())
