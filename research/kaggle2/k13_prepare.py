"""One private CPU session. Use the pinned OFF arm before any optional probes."""
import hashlib
import json
from pathlib import Path

import k11p_prepare
import k12_prepare
import k13_kernel
import k13_spec
import k13_storage
from k13_prior import IDENTITY, RUN
from k37prepare import here, read, replace
from k3lean_prepare import section

MILESTONES=dict(k12_prepare.MILESTONES,extras='k13_extra_done',blocks='k13_blocks_done',
                draft='k13_diagnostics_done')


def payload():
    p=k13_spec.patch(k13_storage.patch(k13_kernel.patch(k12_prepare.payload())))
    seam='import threading\n_stop37='
    p=replace(p,seam,read('k13_blocks.py')+'\n'+read('k13_cycle.py')+'\n'+seam)
    seam='                r["server_profile_sha256"]=k11p_patch_server(src)'
    p=replace(p,seam,seam+'\n                r["block_patch_sha256"]=k13_patch_blocks(src)')
    p=replace(p,'Kamara 1.2 Local Pool','Kamara 1.3 Local Pool')
    p=replace(p,'                k12_cycle()', '                k12_cycle()\n                k13_diagnostics()')
    p=replace(p,'    g=k12_gate(r,suite,stream_gate,K11_REFERENCE)',
              '    g=k13_extended(r,k12_gate(r,suite,stream_gate,K11_REFERENCE))')
    compile(p,'k13-local-cpu','exec')
    return p


def transport():
    s=replace(k12_prepare.transport(),'slug="kamara-12-pool-"','slug="kamara-13-cpu-"')
    s=replace(s,'prior_pool=owner+"/kamara-11-profile-modular-t1-r1-52564005036"',
              f'prior_pool=owner+"/kamara-12-pool-modular-t1-r1-{RUN}"')
    s=replace(s,'startswith(("local_","k11_","k12_"))','startswith(("local_","k11_","k12_","k13_"))')
    compile(s,'k13-session','exec')
    return s


def runner():
    s=replace(k12_prepare.runner(),'k12_guard.py','k13_guard.py')
    s=section(s,'assert phase=="modular"','log=Path(','assert phase=="modular" and mode in '+
              repr(tuple(MILESTONES)+('worker',)))
    s=section(s,'target={','with log.open("rb")','target='+repr(MILESTONES)+'[mode]')
    compile(s,'k13-steps','exec')
    return s


def prepared(prior):
    if not (prior.get('verified') is True and prior.get('closed') is True
            and all(prior.get(k)==v for k,v in IDENTITY.items())):
        raise ValueError('K13_RELEASE_REQUIRED')


if __name__=='__main__':
    prepared(json.loads(Path('cpu-prior.json').read_text()))
    source=payload()
    (here/'k3cal_payload.py').write_text(source)
    (here/'k11p_generated_wire.py').write_text(k11p_prepare.wire())
    (here/'k3cal_session.py').write_text(transport())
    (here/'k13_steps.py').write_text(runner())
    print('K13_LOCAL_POOL',len(source),hashlib.sha256(source.encode()).hexdigest())
