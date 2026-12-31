"""Assemble an OFF-only single-session payload from the pinned 1.3 modules."""
import hashlib
import json
import os
from pathlib import Path

import k11p_prepare
import k13_prepare
import k14_storage
import k14_compute
import k14_cycle
from k14_prior import prepared, RUN
from k37prepare import here, replace
from k3lean_prepare import section

MILESTONES = dict(k13_prepare.MILESTONES, speeds='k14_speed_done',
                  quality='k14_controls_done', variants='k14_cycle_done')


def payload(replay=''):
    if replay not in ('', 'B', 'C', 'D', 'E'):
        raise ValueError('invalid requested mode')
    p = k14_storage.patch(k13_prepare.payload())
    p = k14_compute.patch(p)
    p = k14_cycle.patch(p, replay)
    compile(p, 'k14-private-cpu', 'exec')
    return p


def transport(replay=False):
    old = 'prior_pool=owner+"/kamara-12-pool-modular-t1-r1-52738207294"'
    source = 'prior_pool=owner+"/kamara-14-cpu-modular-t1-r1-"+os.environ["GITHUB_RUN_ID"]' if replay else (
        f'prior_pool=owner+"/kamara-13-cpu-modular-t1-r1-{RUN}"')
    t = replace(k13_prepare.transport(), old, source)
    t = replace(t, 'slug="kamara-13-cpu-"', 'slug="kamara-14-check-"' if replay else 'slug="kamara-14-cpu-"')
    t = replace(t, '"k12_","k13_"))', '"k12_","k13_","k14_"))')
    compile(t, 'k14-session', 'exec')
    return t


def runner():
    s = replace(k13_prepare.runner(), 'k13_guard.py', 'k14_guard.py')
    s = section(s, 'assert phase=="modular"', 'log=Path(', 'assert phase=="modular" and mode in '+
                repr(tuple(MILESTONES)+('worker',)))
    s = section(s, 'target={', 'with log.open("rb")', 'target='+repr(MILESTONES)+'[mode]')
    compile(s, 'k14-steps', 'exec')
    return s


def phase_config():
    replay = os.environ.get('K14_REPLAY', '')
    if replay:
        first = json.loads(Path('first/cpu-decision.json').read_text())
        if not (replay in ('B','C','D','E') and first['request_replay'] == replay and
                first['run_id'] == os.environ['GITHUB_RUN_ID'] and first['sha'] == os.environ['GITHUB_SHA']
                and first['closed'] and first['verified'] and first['pass_memory'] and not first['replay']):
            raise ValueError('K14_UNSAFE_REPLAY')
    return replay


if __name__ == '__main__':
    prepared(json.loads(Path('cpu-prior.json').read_text()))
    replay = phase_config()
    source = payload(replay)
    (here/'k3cal_payload.py').write_text(source)
    (here/'k11p_generated_wire.py').write_text(k11p_prepare.wire())
    (here/'k3cal_session.py').write_text(transport(bool(replay)))
    (here/'k14_steps.py').write_text(runner())
    print('K14_LOCAL_POOL', replay or 'compare', len(source), hashlib.sha256(source.encode()).hexdigest())
