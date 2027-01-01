"""Kamara 1.6. A single private CPU allocation, automatic conditional replay."""
import hashlib
import json
from pathlib import Path

import k11p_prepare
import k15_prepare
import k16_pool
import k16_compute
import k16_codec
import k16_ple
import k16_queue
import k16_cycle
from k16_prior import RUN, prepared
from k14_prepare import phase_config
from k37prepare import here, replace
from k3lean_prepare import section

NAME='Kamara 1.6 Packed CPU'
MILESTONES=dict(k15_prepare.MILESTONES,codec='k16_codec_done',reference='k16_reference_done',
                pair='k16_pair',refcold='k16_ref_cold',refsuffix='k16_ref_suffix')


def payload(replay=''):
    p=k15_prepare.payload(replay)
    for module in (k16_pool,k16_compute,k16_queue,k16_ple,k16_codec,k16_cycle):
        p=module.patch(p)
    if p.count('Kamara 1.5 Resident Pool')!=2:
        raise ValueError('K16 payload mismatch')
    p=p.replace('Kamara 1.5 Resident Pool',NAME)
    compile(p,'k16-private-cpu','exec')
    return p


def transport(replay=False):
    t=k15_prepare.transport(replay)
    if replay:
        t=replace(t,'slug="kamara-15-check-"','slug="kamara-16-check-"')
        t=replace(t,'prior_pool=owner+"/kamara-15-cpu-modular-t1-r1-"',
                    'prior_pool=owner+"/kamara-16-cpu-modular-t1-r1-"')
    else:
        t=replace(t,'slug="kamara-15-cpu-"','slug="kamara-16-cpu-"')
        t=replace(t,'prior_pool=owner+"/kamara-141-cpu-modular-t1-r1-53034769752"',
                   f'prior_pool=owner+"/kamara-15-cpu-modular-t1-r1-{RUN}"')
    t=replace(t,'"k141_","k15_"))','"k141_","k15_","k16_"))')
    t=replace(t,'K15_DIAGNOSTIC_ONLY_NO_GOAL','K16_DIAGNOSTIC_ONLY_NO_GOAL')
    compile(t,'k16-transport','exec')
    return t


def runner():
    s=replace(k15_prepare.runner(),'k15_guard.py','k16_guard.py')
    s=section(s,'assert phase=="modular"','log=Path(','assert phase=="modular" and mode in '+
              repr(tuple(MILESTONES)+('worker',)))
    s=section(s,'target={','with log.open("rb")','target='+repr(MILESTONES)+'[mode]')
    compile(s,'k16-steps','exec')
    return s


if __name__=='__main__':
    prepared(json.loads(Path('cpu-prior.json').read_text()))
    replay=phase_config()
    source=payload(replay)
    (here/'k3cal_payload.py').write_text(source)
    (here/'k11p_generated_wire.py').write_text(k11p_prepare.wire())
    (here/'k3cal_session.py').write_text(transport(bool(replay)))
    (here/'k16_steps.py').write_text(runner())
    print('K16_PACKED_CPU',replay or 'compare',len(source),hashlib.sha256(source.encode()).hexdigest())
