"""Kamara 1.4.1 CPU-only, one live allocation at a time."""
import hashlib
import json
from pathlib import Path

import k11p_prepare
import k14_prepare
import k141_reads
import k141_probe
import k141_placement
import k141_screen
from k141_prior import prepared, RUN
from k14_prepare import phase_config
from k37prepare import here, replace
from k3lean_prepare import section

MILESTONES = dict(k14_prepare.MILESTONES, screen='k141_screen_done')


def payload(replay=''):
    p = k14_prepare.payload(replay)
    for module in (k141_reads, k141_probe, k141_placement, k141_screen):
        p = module.patch(p)
    p = replace(p,'Kamara 1.4 Local Pool','Kamara 1.4.1 Local Pool')
    p = replace(p,'"experiment":"Kamara K3-MOD"','"experiment":"Kamara 1.4.1 Local Pool"')
    compile(p, 'k141-private-cpu', 'exec')
    return p


def transport(replay=False):
    t = k14_prepare.transport(replay)
    if replay:
        t = replace(t, 'slug="kamara-14-check-"','slug="kamara-141-check-"')
        t = replace(t, 'prior_pool=owner+"/kamara-14-cpu-modular-t1-r1-"',
                       'prior_pool=owner+"/kamara-141-cpu-modular-t1-r1-"')
    else:
        t = replace(t, 'slug="kamara-14-cpu-"','slug="kamara-141-cpu-"')
        t = replace(t, 'prior_pool=owner+"/kamara-13-cpu-modular-t1-r1-52747575301"',
                       f'prior_pool=owner+"/kamara-14-cpu-modular-t1-r1-{RUN}"')
    t = replace(t, '"k13_","k14_"))','"k13_","k14_","k141_"))')
    compile(t, 'k141-session', 'exec')
    return t


def runner():
    s = replace(k14_prepare.runner(), 'k14_guard.py', 'k141_guard.py')
    s = section(s, 'assert phase=="modular"', 'log=Path(', 'assert phase=="modular" and mode in '+
                repr(tuple(MILESTONES)+('worker',)))
    s = section(s, 'target={', 'with log.open("rb")', 'target='+repr(MILESTONES)+'[mode]')
    compile(s, 'k141-steps', 'exec')
    return s


if __name__ == '__main__':
    prepared(json.loads(Path('cpu-prior.json').read_text()))
    replay = phase_config()
    source = payload(replay)
    (here/'k3cal_payload.py').write_text(source)
    (here/'k11p_generated_wire.py').write_text(k11p_prepare.wire())
    (here/'k3cal_session.py').write_text(transport(bool(replay)))
    (here/'k141_steps.py').write_text(runner())
    print('K141_LOCAL_POOL', replay or 'compare', len(source), hashlib.sha256(source.encode()).hexdigest())
