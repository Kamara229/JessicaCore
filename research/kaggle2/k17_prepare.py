"""One private Kamara 1.7 allocation. Run the 1.6 and Calibri paths in order."""
import hashlib
import json
from pathlib import Path

import k11p_prepare
import k16_prepare as base
import k16_calibri
import k17_bank
import k17_ple
import k17_victim
import k17_predict
from k14_prepare import phase_config
from k17_prior import RUN,prepared,CONTROLS
from k37prepare import here,replace,read

NAME='Kamara 1.7 Calibri CPU'
MILESTONES=base.MILESTONES


def payload(replay=''):
    p=base.payload(replay)
    for module in (k17_ple,k16_calibri,k17_bank,k17_victim,k17_predict):
        p=module.patch(p)
    if p.count(base.NAME)!=2:
        raise ValueError('K17 assembly')
    p=p.replace(base.NAME,NAME)
    # The reference now includes the entire 1.6 pool/ISA/queue/PLE choice.
    p=replace(p,"    for k in ('K16_POOL','K16_COMPUTE','K16_PLE'):",
              """    env.update(K16_POOL='1',K16_COMPUTE='1',K16_PLE='1')
    for k in ('K17_BANK','K17_PLE','K17_PREDICT'):""")
    p=replace(p,"    tag='k16_ref_' if env.get('K16_POOL')!='1' else 'k15_'",
              "    tag='k16_ref_' if env.get('K17_BANK')!='1' else 'k15_'")
    p=replace(p,"                env.update(K16_POOL='1',K16_COMPUTE='1',K16_PLE='1')",
              "                env.update(K17_BANK='1',K17_PLE='1',K17_PREDICT='1')")
    p=replace(p,"                if k15_cycle():","""                qualify17=k15_cycle()
                env.pop('K17_PREDICT',None)
                if qualify17:""")
    p=replace(p,'tile16=k16_tiles(log),layout16=k16_pool_stats(log),gather16=k16_ple_stats(log))',
              '''tile16=k16_tiles(log),layout16=k16_pool_stats(log),gather16=k16_ple_stats(log),
                victim17=k17_stats(log),ple17=k17_ple_stats(log))''')
    p=replace(p,"        run['scheduler15']=k15_witness(logs)",
              """        run['victim17']=k17_stats(logs)
        run['ple17']=k17_ple_stats(logs)
        run['scheduler15']=k15_witness(logs)""")
    # The same per-position routing trace as in 1.6 is produced by both
    # servers. Compare independently generated positions, excluding prefill.
    p=replace(p,'    return k15_greedy_row(result,elapsed,events,n)',
              """    ids,row=k15_greedy_row(result,elapsed,events,n)
    path=root/'k14-route.bin'
    data=path.read_bytes()
    if len(data)%8 or len(data)<8*(n-1):
        raise ValueError('short K17 router witness')
    row['routes17']=hashlib.sha256(data[-8*(n-1):]).hexdigest()
    path.unlink()
    return ids,row""")
    p=replace(p,'def k15_greedy_request(prompt,until,n):',"""def k15_greedy_request(prompt,until,n):
    (root/'k14-route.bin').unlink(missing_ok=True)""")
    p=replace(p,"for x in ('token_sha256','output_sha256'))\n        left,right=",
              "for x in ('token_sha256','output_sha256','routes17'))\n        left,right=")
    p=replace(p,"        add(key,a,b,'decode')","""        if (a['token_sha256'],a['output_sha256'])!=K17_CONTROLS[key]:
            raise ValueError('K17 control changed from frozen 1.6')
        add(key,a,b,'decode')""")
    p=replace(p,"    out['final']=k15_read_stats()", """    out['final']=k15_read_stats()
    emit('k17_hybrid',bank=out['final']['victim17'],ple=out['final']['ple17'],
         shadow=[row['predict17'] for row in (out['cold'],out['warm'],out['suffix'],*out['controls16'])])""")
    p=replace(p,"K16_TASKS=(('ru',",'K17_CONTROLS='+repr(CONTROLS)+"\nK16_TASKS=(('ru',")
    compile(p,'k17-private','exec')
    return p


def transport(replay=False):
    t=base.transport(replay)
    if replay:
        t=replace(t,'slug="kamara-16-check-"','slug="kamara-17-check-"')
        t=replace(t,'prior_pool=owner+"/kamara-16-cpu-modular-t1-r1-"',
                    'prior_pool=owner+"/kamara-17-cpu-modular-t1-r1-"')
    else:
        t=replace(t,'slug="kamara-16-cpu-"','slug="kamara-17-cpu-"')
        t=replace(t,'prior_pool=owner+"/kamara-15-cpu-modular-t1-r1-53046282278"',
                   f'prior_pool=owner+"/kamara-16-cpu-modular-t1-r1-{RUN}"')
    t=replace(t,'"k15_","k16_"))','"k15_","k16_","k17_"))')
    t=replace(t,'K16_DIAGNOSTIC_ONLY_NO_GOAL','K17_DIAGNOSTIC_ONLY_NO_GOAL')
    compile(t,'k17-transport','exec')
    return t


def runner():
    return replace(base.runner(),'k16_guard.py','k17_guard.py')


if __name__=='__main__':
    prepared(json.loads(Path('cpu-prior.json').read_text()))
    replay=phase_config()
    source=payload(replay)
    (here/'k3cal_payload.py').write_text(source)
    (here/'k11p_generated_wire.py').write_text(k11p_prepare.wire())
    (here/'k3cal_session.py').write_text(transport(bool(replay)))
    (here/'k17_steps.py').write_text(runner())
    print('K17_CALIBRI_CPU',replay or 'compare',len(source),hashlib.sha256(source.encode()).hexdigest())
