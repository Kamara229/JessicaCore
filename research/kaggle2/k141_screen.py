"""Bound the first real forward pass, independently from the scored run."""
import re
from k37prepare import read, replace


def patch(p):
    # Reuse the pinned direct completion API and its timer, with no draft
    # tokens. Keep the 1.3 rollback test (32 tokens) byte-for-byte unchanged.
    sample=p[p.index('def k13_spec_row('):p.index('def k13_speculate(')]
    sample=sample.replace('k13_spec_', 'k141_short_').replace('speculative pilot','I/O screen')
    sample=re.sub(r'\b32\b','9',sample).replace('31000/ms','8000/ms')
    sample=replace(sample,"seconds=min(480,", "seconds=min(600,")
    sample=replace(sample,'    finally:\n        timer.cancel()',"""    except Exception:
        k11p_partial(root,dict(id='k141-short'),emit)
        raise
    finally:
        timer.cancel()""")
    if 'n_predict=9' not in sample or '8000/ms' not in sample:
        raise ValueError('unsupported API')
    marker='import threading\n_stop37='
    source=read('k141_screen.py').split('\n# RUNTIME\n',1)[1]
    p=replace(p,marker,sample+source+'\n\n'+marker)
    p=replace(p,"                k12_cycle()", """                k141_screen()
                k12_cycle()""")
    # The 10% relative rule must not hide a candidate meeting the absolute
    # throughput target on every trial after an improvement to storage alone.
    p=replace(p,"item['median_tps']>=1.1*base['median_tps'] and item['median_wall_s']<=base['median_wall_s']",
              """(item['min_tps']>=10 or (item['median_tps']>=1.1*base['median_tps']
             and item['median_wall_s']<=base['median_wall_s']))""")
    compile(p,'k141-screen','exec')
    return p


# RUNTIME
def k141_rate(steps):
    if len(steps)!=8 or any(type(x.get('interval_ns'))!=int or x['interval_ns']<=0 for x in steps):
        raise ValueError('missing screen intervals')
    ms=[x['interval_ns']/1e6 for x in steps]
    total=sum(ms)/8
    tail=statistics.median(ms[4:])
    # Cold starts can be anomalous. Veto only if BOTH estimates are
    # slower than 0.4 token/s. A short sample can never pass the goal.
    return dict(mean_ms=total,tail_median_ms=tail,proceed=min(total,tail)<=2500,
                rank_ms=.5*(total+tail))


def k141_pick(rows):
    if len(rows) not in (1,2):
        raise ValueError('missing short decode')
    if len({(x['token_sha256'],x['output_sha256']) for x in rows})!=1:
        raise ValueError('short decode changed across I/O policies')
    for row in rows:
        if (row['tokens']!=9 or row['drafted'] or row['accepted'] or row['max_decode_batch']!=1
            or row['recurrence']['hist']!=[9,0,0,0,0] or row['recurrence']['changed']
            or row['recurrence']['peak_relative'] or not row['process']['matched']
            or not row['native']['verified'] or len(row['token_sha256'])!=64
            or not row['ple'] or not 0<row['observed_peak']<=16_000_000_000
            or k141_rate(row['steps'])!=row['rate'] or k11p_stats(row['steps'])!=row['decode']):
            raise ValueError('incomplete short forward pass')
    return min(range(len(rows)),key=lambda i:(not rows[i]['rate']['proceed'],rows[i]['rate']['rank_ms']))


def k141_measure(idx,policy,until):
    _k14_safe('screen')
    with k14_server('A','screen_'+str(idx),until) as (pid,config):
        ids,row=k141_short_request('Once upon',until)
        row.update(process=config,recurrence=k11_counts('baseline'),policy=policy)
        graphs=[json.loads(line) for line in (root/'k11-graphs.jsonl').read_text().splitlines()]
        events=[list(map(int,line.split())) for line in (root/'k11-server.txt').read_text().splitlines()]
        pre,steps,_=k11p_clock(graphs,events,len(ids))
        row.update(prefill=pre,steps=steps,decode=k11p_stats(steps),rate=k141_rate(steps))
        k14_budget(until,20)
    logs=(root/'pool.log').read_text(errors='replace')
    local=local_io(logs)
    native=(k141_witness(logs,local,policy) if _k13_moe is not None
            else dict(verified=bool(local.get('bytes')),source_bytes=local.get('bytes')))
    row.update(native=native,ple=_k141_ple_stats(logs),
               observed_peak=max(io_session['peak_bytes'],io_session.get('kernel_peak_bytes') or 0))
    emit('k141_short',idx=idx,**{k:row[k] for k in ('policy','rate','native','ple','observed_peak',
            'decode','wall_s','token_sha256','server_first_sample_ms')})
    return row


def k141_screen():
    conf=r['hybrid']
    policy={k:conf[k] for k in ('mode','admit','cache','score_ms_110mb','cold_ms_110mb',
                                'blind_ms_110mb') if k in conf}
    if not conf['selected']:
        policy=dict(mode='local',admit=0)
    out=r['screen141']=dict(rows=[],proceed=False,selected=None)
    rows=out['rows']
    until=deadline-900
    rows.append(k141_measure(0,policy,until))
    k141_pick(rows)
    # Use a distinct verified access mode and start a fresh process. Never
    # claim paired speed improvement from two warm-cache probes.
    alternate=conf.get('alternate')
    if alternate and rows[0]['rate']['mean_ms']>1500:
        if alternate['mode']==policy['mode'] or not alternate['blind_ms_110mb']>0:
            raise ValueError('unverified fallback')
        conf.update(alternate)
        rows.append(k141_measure(1,alternate,until))
    choice=k141_pick(rows)
    winner=rows[choice]
    if conf['selected']:
        conf.update(winner['policy'])
    out.update(selected=choice,proceed=winner['rate']['proceed'],policy=winner['policy'])
    emit('k141_screen_done',selected=choice,proceed=out['proceed'],policy=out['policy'],
         rate=winner['rate'],short_tps=winner['decode']['interval_tps'],scored=False)
    if not out['proceed']:
        raise RuntimeError('K141_SLOW_DIAGNOSTIC_ONLY')
