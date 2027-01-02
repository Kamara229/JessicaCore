"""Paired K17/K18 on one private CPU. Identical queries and pinned read-only inputs."""
import hashlib
import json
from pathlib import Path
import k11p_prepare
import k17_prepare as base
import k18_core
import k18_study
import k18_compute
from k14_prepare import phase_config
from k18_prior import RUN,prepared,SHADOW_POLICY
from k37prepare import here,replace
from k3lean_prepare import section

NAME='Kamara 1.8 Shared Expert Core'
MILESTONES=dict(base.MILESTONES,study='k18_study_done',common='k18_common')


def payload(replay=''):
    p=base.payload(replay)
    for module in (k18_study,k18_core,k18_compute):
        p=module.patch(p)
    if p.count(base.NAME)!=2:
        raise ValueError('K18 assembly')
    p=p.replace(base.NAME,NAME)
    # Avoid backing the dense file twice on hosts that have enough private
    # shared memory. Both processes use exactly the same placement.
    p=replace(p,"    r['k141_placement'].update(hybrid=bool(hybrid)", """    shared18=_k14_shm_ok(parts[0]['bytes'])
    if shared18:
        hybrid=True
    r['k18_shadow_policy']='disabled_unreconciled_observer'
    r['k141_placement']['dense_shm_eligible18']=shared18
    r['k141_placement'].update(hybrid=bool(hybrid)""")
    p=replace(p,"    if hybrid and _k14_shm_ok(parts[0]['bytes']):","    if shared18:")
    p=replace(p,"    for k in ('K17_BANK','K17_PLE','K17_PREDICT'):",
              """    env.update(K17_BANK='1',K17_PLE='1',K17_PREDICT='0')
    for k in ('K18_CORE','K18_COMPUTE'):""")
    p=replace(p,"    tag='k16_ref_' if env.get('K17_BANK')", "    tag='k16_ref_' if env.get('K18_CORE')")
    p=replace(p,"                env.update(K17_BANK='1',K17_PLE='1',K17_PREDICT='1')",
              "                env.update(K18_CORE='1',K18_COMPUTE='1')")
    p=replace(p,"                env.pop('K17_PREDICT',None)",
              """                env.pop('K17_PREDICT',None)
                env.pop('K18_COMPUTE',None)""")
    p=replace(p,'victim17=k17_stats(log),ple17=k17_ple_stats(log))',
              '''victim17=k17_stats(log),ple17=k17_ple_stats(log),core18=k18_stats(log),
                compute18=k18_compute_stats(log))''')
    p=replace(p,"        run['victim17']=k17_stats(logs)",
              """        run['core18']=k18_stats(logs)
        run['compute18']=k18_compute_stats(logs)
        run['victim17']=k17_stats(logs)""")
    p=replace(p,"with k14_server('A','control16',until,width=K15_WIDTH,blocks=True) as (pid,config):",
        """with k14_server('A','control16',until,width=K15_WIDTH,blocks=True) as (pid,config):
            out['startup_s']=r['pool_startup']['elapsed_s']""")
    p=replace(p,"        emit('k16_control',arm=arm", """        row.update(k15_read_stats())
        emit('k16_control',arm=arm""")
    p=replace(p,"shadow=[row['predict17'] for row in (out['cold'],out['warm'],out['suffix'],*out['controls16'])]", "shadow=[]")
    p=replace(p,"    emit('k17_hybrid',bank=", """    proof=out['final']
    k18_check(proof['core18'])
    k18_compute_check(proof['compute18'],full=True)
    emit('k18_common',core=proof['core18'],unmatched=proof['compute18']['unmatched'],tiles=proof['compute18']['by_format'],scored=False)
    emit('k17_hybrid',bank=""")
    p=replace(p,"    emit(tag+stage,tile16=", """    if env.get('K18_CORE')=='1':
        emit('k18_progress',part=stage,core=row['core18'],tiles=row['compute18']['by_format'])
    emit(tag+stage,tile16=""")
    compile(p,'k18-private-cpu','exec')
    return p


def transport(replay=False):
    t=base.transport(replay)
    if replay:
        t=replace(t,'slug="kamara-17-check-"','slug="kamara-18-check-"')
        t=replace(t,'prior_pool=owner+"/kamara-17-cpu-modular-t1-r1-"',
                    'prior_pool=owner+"/kamara-18-cpu-modular-t1-r1-"')
    else:
        t=replace(t,'slug="kamara-17-cpu-"','slug="kamara-18-cpu-"')
        t=replace(t,'prior_pool=owner+"/kamara-16-cpu-modular-t1-r1-53063506985"',
                   f'prior_pool=owner+"/kamara-17-cpu-modular-t1-r1-{RUN}"')
    t=replace(t,'"k16_","k17_"))','"k16_","k17_","k18_"))')
    t=replace(t,'K17_DIAGNOSTIC_ONLY_NO_GOAL','K18_DIAGNOSTIC_ONLY_NO_GOAL')
    compile(t,'k18-transport','exec')
    return t


def runner():
    s=replace(base.runner(),'k17_guard.py','k18_guard.py')
    s=section(s,'assert phase=="modular"','log=Path(', 'assert phase=="modular" and mode in '+
                repr(tuple(MILESTONES)+('worker',)))
    s=section(s,'target={','with log.open("rb")','target='+repr(MILESTONES)+'[mode]')
    compile(s,'k18-steps','exec')
    return s


if __name__=='__main__':
    prepared(json.loads(Path('cpu-prior.json').read_text()))
    replay=phase_config()
    source=payload(replay)
    (here/'k3cal_payload.py').write_text(source)
    (here/'k11p_generated_wire.py').write_text(k11p_prepare.wire())
    (here/'k3cal_session.py').write_text(transport(bool(replay)))
    (here/'k18_steps.py').write_text(runner())
    print('K18_SHARED_CORE_CPU',replay or 'compare',len(source),hashlib.sha256(source.encode()).hexdigest())
