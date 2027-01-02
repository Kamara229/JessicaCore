"""Run exact K16 and K17 arithmetic on the same independently selected disk."""
import hashlib
import json
from pathlib import Path

import k11p_prepare
import k17_prepare as base
import k19_storage
from k14_prepare import phase_config
from k19_prior import RUN, prepared
from k37prepare import here, replace
from k3lean_prepare import section

NAME='Kamara 1.9 Local Expert CPU'
MILESTONES=dict(base.MILESTONES,placement='local_k19_placement')


def payload(replay=''):
    p=k19_storage.patch(base.payload(replay))
    if p.count(base.NAME)!=2:
        raise ValueError('K19 assembly')
    p=p.replace(base.NAME,NAME)
    # Unchanged exact packed arithmetic. Disable the unvalidated shadow
    # observer on both arms. The 1.8 core consumed more bytes on this trace.
    p=replace(p,"env.update(K17_BANK='1',K17_PLE='1',K17_PREDICT='1')",
                "env.update(K17_BANK='1',K17_PLE='1',K17_PREDICT='0')")
    p=replace(p,"shadow=[row['predict17'] for row in (out['cold'],out['warm'],out['suffix'],*out['controls16'])]",
                "shadow=[]")
    p=replace(p,"with k14_server('A','control16',until,width=K15_WIDTH,blocks=True) as (pid,config):",
        """with k14_server('A','control16',until,width=K15_WIDTH,blocks=True) as (pid,config):
            out['startup_s']=r['pool_startup']['elapsed_s']""")
    p=replace(p,"        emit('k16_control',arm=arm", """        row.update(k15_read_stats())
        emit('k16_control',arm=arm""")
    # Preserve a small intermediate measurement even if a later mode cannot
    # finish. Never use it in place of the full 30-task gate.
    p=replace(p,'                    k12_cycle()',"""                    k12_cycle()
                    rows19=r['arms'][0]['rows']
                    emit('k19_long_sample',scored=False,
                         timings=[{k:x.get(k) for k in ('id','tokens','finish','predicted_ms')}
                                  for x in rows19[1:4]],controls=len(rows19[4:]),
                         current_bytes=_k12_mem()['current'])""")
    compile(p,'k19-private-cpu','exec')
    return p


def transport(replay=False):
    t=base.transport(replay)
    if replay:
        t=replace(t,'slug="kamara-17-check-"','slug="kamara-19-check-"')
        t=replace(t,'prior_pool=owner+"/kamara-17-cpu-modular-t1-r1-"',
                    'prior_pool=owner+"/kamara-19-cpu-modular-t1-r1-"')
    else:
        t=replace(t,'slug="kamara-17-cpu-"','slug="kamara-19-cpu-"')
        t=replace(t,'prior_pool=owner+"/kamara-16-cpu-modular-t1-r1-53063506985"',
                   f'prior_pool=owner+"/kamara-18-cpu-modular-t1-r1-{RUN}"')
    t=replace(t,'"k16_","k17_"))','"k16_","k17_","k19_"))')
    t=replace(t,'K17_DIAGNOSTIC_ONLY_NO_GOAL','K19_DIAGNOSTIC_ONLY_NO_GOAL')
    compile(t,'k19-transport','exec')
    return t


def runner():
    s=replace(base.runner(),'k17_guard.py','k19_guard.py')
    s=section(s,'assert phase=="modular"','log=Path(', 'assert phase=="modular" and mode in '+
                repr(tuple(MILESTONES)+('worker',)))
    s=section(s,'target={','with log.open("rb")','target='+repr(MILESTONES)+'[mode]')
    compile(s,'k19-steps','exec')
    return s


if __name__=='__main__':
    prepared(json.loads(Path('cpu-prior.json').read_text()))
    replay=phase_config()
    source=payload(replay)
    (here/'k3cal_payload.py').write_text(source)
    (here/'k11p_generated_wire.py').write_text(k11p_prepare.wire())
    (here/'k3cal_session.py').write_text(transport(bool(replay)))
    (here/'k19_steps.py').write_text(runner())
    print('K19_LOCAL_EXPERT_CPU',replay or 'compare',len(source),hashlib.sha256(source.encode()).hexdigest())
