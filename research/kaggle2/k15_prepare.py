"""Kamara 1.5 CPU-only, one live allocation at a time."""
import hashlib
import json
from pathlib import Path

import k11p_prepare
import k141_prepare
import k15_resident
import k15_blocks
import k15_draft
import k15_cycle
from k15_prior import RUN, prepared
from k14_prepare import phase_config
from k37prepare import here, replace
from k3lean_prepare import section


MILESTONES = dict(start='pool_requested', cpu='ram_start', mount='mod_inputs',
                  volume='local_begin', copy='local_ready', engine='pool_engine_ready',
                  inventory='ram_inventory', boot='pool_boot', cold='k15_cold',
                  warm='k15_warm', blocks='k15_blocks_done', suffix='k15_suffix',
                  draft='k15_live_done', route='k15_route', check='ram_end', finish=None)


def payload(replay=''):
    p = k141_prepare.payload(replay)
    for module in (k15_resident,k15_blocks,k15_draft,k15_cycle):
        p = module.patch(p)
    if p.count('Kamara 1.4.1 Local Pool')!=2:
        raise ValueError('payload identity')
    p = p.replace('Kamara 1.4.1 Local Pool','Kamara 1.5 Resident Pool')
    compile(p, 'k15-private-cpu', 'exec')
    return p


def transport(replay=False):
    t = k141_prepare.transport(replay)
    if replay:
        t = replace(t, 'slug="kamara-141-check-"','slug="kamara-15-check-"')
        t = replace(t, 'prior_pool=owner+"/kamara-141-cpu-modular-t1-r1-"',
                       'prior_pool=owner+"/kamara-15-cpu-modular-t1-r1-"')
    else:
        t = replace(t, 'slug="kamara-141-cpu-"','slug="kamara-15-cpu-"')
        t = replace(t, 'prior_pool=owner+"/kamara-14-cpu-modular-t1-r1-52975064348"',
                       f'prior_pool=owner+"/kamara-141-cpu-modular-t1-r1-{RUN}"')
    t = replace(t, '"k14_","k141_"))','"k14_","k141_","k15_"))')
    # A recorded experiment can stop for performance. The runner independently
    # verifies all diagnostics and closure. Its full benchmark flags stay false.
    marker='        return "KAMARA_K3_CAL_INCOMPLETE"'
    t = replace(t,marker,'''        if (report.get("cpu_only") and report.get("modules_unchanged") and checkpoint
                and report.get("cycle15",{}).get("route")=="diagnostic_only"
                and not report.get("errors") and report.get("session_under_16gb")):
            print("K15_DIAGNOSTIC_ONLY_NO_GOAL",flush=True)
            return "CAPABILITY_BENCHMARK_RECORDED"
'''+marker)
    compile(t, 'k15-session', 'exec')
    return t


def runner():
    s = replace(k141_prepare.runner(), 'k141_guard.py', 'k15_guard.py')
    s = section(s, 'assert phase=="modular"', 'log=Path(', 'assert phase=="modular" and mode in '+
                repr(tuple(MILESTONES)+('worker',)))
    s = section(s, 'target={', 'with log.open("rb")', 'target='+repr(MILESTONES)+'[mode]')
    compile(s, 'k15-steps', 'exec')
    return s


if __name__ == '__main__':
    prepared(json.loads(Path('cpu-prior.json').read_text()))
    replay = phase_config()
    source = payload(replay)
    (here/'k3cal_payload.py').write_text(source)
    (here/'k11p_generated_wire.py').write_text(k11p_prepare.wire())
    (here/'k3cal_session.py').write_text(transport(bool(replay)))
    (here/'k15_steps.py').write_text(runner())
    print('K15_RESIDENT_POOL', replay or 'compare', len(source), hashlib.sha256(source.encode()).hexdigest())
