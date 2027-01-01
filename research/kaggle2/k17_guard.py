"""One allocation, independent immutable-workload validation and mandatory release."""
import json
import os
from pathlib import Path
import sys
import time

from k3cal_guard import launch
from k3lean_compare import REFERENCE, SUITE
from k12_gate import k12_gate, K12_MODULES
from k13_report import evidence, summarize
from k17_prepare import payload, phase_config, NAME
from k17_prior import prepared,check_arm
import k17_bank
from k14_guard import check_pair


def layout_check(r,row):
    q=row['layout16']
    assert q['verified'] and q['on']==1 and q['workers']==r.get('queue16',{}).get('workers',16)
    assert 0<q['dense']<=q['charge']<=6_361_055_232 and q['checks']==144
    assert q['saved_payload_padding']==q['charge']-q['dense']
    assert q['copies']>=q['records']>0 and q['bytes']>=q['dense']
    g=row['gather16']
    # Unmatched GGML shapes use the old scalar implementation. Only a
    # positive native witness can be used to claim parallel PLE execution.
    assert not g['enabled'] or (g['verified'] and g['rows']>=g['parallel_rows']>=0)
    t=row['tile16']
    assert t['checked_mask']==7 and t['rows']>=3 and t['used_mask']==r['compute16']['mask']


def check_calibri(rows):
    q,xxs,small=rows
    assert k17_bank.check(xxs) and k17_bank.check(small)
    item=q['calibri']
    assert q['format']=='Q2_0' and q['heldout']==item['records']==12
    assert item['deployed'] is False and item['scored'] is False
    assert item['raw_bytes']==q['raw_bytes']==5529600 and item['header_bytes']==356
    widths=item['widths']
    assert set(widths)=={'4','5','6','7','7+2','8'}
    assert all(type(v)==int and v>=0 for v in widths.values()) and sum(widths.values())==12
    assert widths['8']==item['raw_fallback']==12-item['verified_records']
    assert item['verified_outputs']==10240*item['verified_records']
    expected=356+item['escape_bytes']+sum(n*25600*(2+2*int(k[0])) for k,n in widths.items())
    assert 0<=item['escape_bytes'] and expected==item['packed_bytes']<=5529600+356
    assert expected<=item['page_bytes']<=expected+4095*13 and item['page_bytes']%4096==0
    assert item['smaller_bytes']==(expected<5529600)
    for k in ('reference_ns','lookup_ns','vector_ns'):
        if item['verified_records']:
            assert item[k]>0
        else:
            assert item[k] is None
    return True


def check_live(row,ns):
    victim=row['victim17']
    assert victim['enabled'] and victim['verified'] and ns['k17_stats_check'](victim)
    ple=row['ple17']
    assert ple['enabled'] and ple['verified'] and ple['bytes']==131072
    assert ple['rows']>0 and ple['checked']==min(ple['rows'],32)


def check_shadow(row,ns):
    z=row['predict17']
    assert ns['k17_predict_check'](z,row['tokens'])
    steps=row['steps'][-z['steps']:]
    assert z['misses']==sum(step['misses'] for step in steps)
    assert z['first']==sum(step['misses']-step['reloads'] for step in steps)
    assert z['opportunities']==sum(step['misses']+step['hits'] for step in steps)


def verify_diagnostic(r, checkpoint, prior, ns):
    out,blocks,live=r['cycle15'],r['blocks15'],r['draft15']
    assert r['phase']==checkpoint['phase']=='modular' and r['experiment']==NAME
    assert out['complete'] and out['scored'] is False and not r['errors'] and not r['promotion']
    assert all(r[k] is True for k in ('cpu_only','shards_ok','modules_unchanged','source_unchanged',
                 'local_removed','session_under_16gb','checkpoint_saved'))
    assert r['suite_sha256']==checkpoint['suite']==SUITE
    assert r['ple_sha256']==checkpoint['ple_sha256']==K12_MODULES[-1][1]
    assert not r['ple_rebuilt'] and not r['source_ple_loaded'] and not r['adapter'] and 'training' not in r
    assert r['local_copy']['verified'] and not r['k14_storage'].get('stop')
    assert [(x['bytes'],x['sha256']) for x in r['disk_checks']]==K12_MODULES*2
    assert [(x['bytes'],x['source_sha256']) for x in r['local_copy']['files']]==K12_MODULES
    assert r['module_bytes']==sum(x[0] for x in K12_MODULES)
    assert len(out['mapped'])==3 and all(out['mapped'].values())
    session=r['session_cgroup']
    assert session['includes_setup'] and not session['missing'] and session['samples']>0
    assert session['kernel_peak_bytes'] and 0<max(session['peak_bytes'],session['kernel_peak_bytes'])==r['session_peak_bytes']<=16_000_000_000
    assert {'startup','build','initial_sha256','inventory','server_start','k15_cold','k15_warm',
            'k15_suffix','k16_codec','k16_reference_done','k16_reference_ru','k16_reference_code',
            'k16_candidate_ru','k16_candidate_code','final_sha256','cleanup'}<=set(session['stages'])
    assert out['policy']==dict(mode='direct' if r['hybrid']['selected'] else 'local',admit=0)
    if r['hybrid']['selected']:
        assert r['hybrid']['mode']=='direct' and r['hybrid']['admit']==0
        for blind in (False,True):
            trial,=[v for v in r['hybrid']['trial'] if v['blind']==blind]
            assert trial['mode']=='direct' and trial['admit']==0 and not trial['error']
            assert trial['score'] and trial['score']==ns['_k141_score'](trial['rows'],0,blind)
    assert out['cold']['token_sha256']==prior['last_screen']['token_sha256']
    assert out['cold']['output_sha256']==prior['last_screen']['output_sha256']
    assert blocks['seed_sha256']==out['warm']['token_sha256'] and blocks['scored'] is False
    assert ns['k15_block_choice'](blocks['rows'])==(True,blocks['selected']) and blocks['complete']
    for row in blocks['rows']:
        assert len(row['coverage'])*row['width']==8 and not row['scored']
        assert all(g['projections']==144 and g['verify_ns']>0 for g in row['coverage'])
        assert row['ideal_ms_per_position']==sum(x['verify_ns'] for x in row['coverage'])/8e6+sum(
            x['select_ns'] for x in row['coverage'])/8e6
        if row['exact']:
            assert row['token_sha256']==blocks['expected_sha256'] and row['final_sample_matches']
    if out['route']=='full':
        ns['k15_validate_draft'](out['prime'],ns['K15_WIDTH'])
        assert not out['prime']['live'] and out['prime']['token_sha256']==live['rows'][0]['token_sha256']
        for paired in (live,out['natural']):
            assert paired==ns['k15_draft_summary'](*paired['rows'],ns['K15_WIDTH'])
        assert out['natural']['rows'][0]['token_sha256']==out['cold']['token_sha256']
        assert out['rollback']['scored'] is False
        if out['rollback']['verified']:
            assert out['rollback']['rejected']>0 and out['rollback']['exact']
            assert out['rollback']['token_sha256']==live['rows'][0]['token_sha256']
    else:
        assert live['skipped'] and out['rollback']['skipped'] and not out['rollback']['verified']
    old=r['reference16']
    assert old['complete'] and not old['scored'] and old['mapped']==out['mapped']
    assert ns['k16_codec_check'](r['codec16'])
    assert check_calibri(r['codec16']['rows'])
    check_arm(out,blocks)
    check_arm(old,old['blocks'])
    for row in (out['cold'],out['warm'],out['suffix'],*out['controls16']):
        check_shadow(row,ns)
    for row in (old['cold'],old['warm'],old['suffix'],*old['controls16']):
        assert 'predict17' not in row
    assert ns['k16_compute_check'](r['compute16'],r['kernel_trial']['mask'])
    if r['hybrid']['selected']:
        assert ns['k16_queue_check'](r['queue16'])
    else:
        assert 'queue16' not in r
    ns['k16_compare_anchor'](out,blocks)
    ns['k16_compare_anchor'](old,old['blocks'])
    assert ns['k15_block_choice'](old['blocks']['rows'])==(True,old['blocks']['selected'])
    assert ns['k16_pair'](old,out)==r['paired16'] and r['paired16']['exact']
    for key in ('cold','warm','suffix'):
        base=old[key]
        layout_check(r,base)
        assert not base['victim17']['enabled'] and not base['ple17']['enabled']
        layout_check(r,out[key])
        check_live(out[key],ns)
    check_live(out['final'],ns)
    assert out['final']['ple17']['checked']==32
    layout_check(r,out['final'])
    assert out['final']['scheduler']['verified'] and out['final']['scheduler']['enabled']
    assert out['final']['native']['verified'] and out['final']['ple']
    total=0
    prev={}
    for stage in ('cold','warm','suffix','final'):
        row=out[stage]
        sc=row['scheduler']
        assert sc['issued_bytes']==sc['used_bytes']+sc['wasted_bytes'] and not sc['pending_bytes']
        observed=row['native']['source_bytes']
        assert total<=observed and sc['issued_bytes']<=observed
        assert all(sc[k]>=prev.get(k,0) for k in ('issued_bytes','used_bytes','wasted_bytes'))
        if stage!='final':
            accounted=row['prefill']['expert_bytes']+sum(x['actual_io_bytes'] for x in row['steps'])
            # Startup graphs and known-position experiments run before
            # cold and suffix respectively. Nothing else runs before warm.
            assert observed-total>=accounted>=0
            if stage=='warm':
                assert observed-total==accounted
        total,prev=observed,sc
        if r['hybrid']['selected']:
            assert row['native']['mode']=='direct' and not row['native']['cache_write']
    assert out['assessment']==ns['k15_route'](out,blocks,live)
    assert out['route']==out['assessment']['route']
    return out['route']


def verify(r, checkpoint, prior, replay, ns):
    assert r['phase'] == checkpoint['phase'] == 'modular' and r['verified'] and r['cpu_only']
    assert r['checkpoint_saved'] and r['suite_sha256'] == checkpoint['suite'] == SUITE
    assert r['ple_sha256'] == checkpoint['ple_sha256'] and r['comparisons'] == checkpoint['comparisons']
    assert list(r['comparisons']) == ['pool'] and len(r['arms']) == 1
    arm, = r['arms']
    assert checkpoint['evidence']['baseline'] == arm['witness']
    assert arm['cache_policy']['name'] == 'layer_reuse' and 0 < arm['witness']['io']['peak'] <= 6_361_055_232
    for row in arm['rows']:
        stats = row['pool_budget']
        assert stats['single']+stats['batch'] == row['expert']['reload_bytes']
        assert len(stats['planned_cells_per_projection']) == 48
    assert arm['rows'][-1]['pool_budget']['updates'] > 0
    stages = r['session_cgroup']['stages']
    assert all(k in stages for k in ('startup','scratch_probe','local_copy','build','initial_sha256',
               'inventory','server_start','baseline_startup','baseline_warmup','baseline_speed',
               'baseline_controls','baseline_extra','baseline_logic','final_sha256','cleanup'))
    layout_check(r,arm)
    check_live(arm,ns)
    assert arm['scheduler15']['enabled'] and arm['scheduler15']['verified']
    assert arm['k141_ple']['requests'] and arm['k141_ple']['bytes']==8<<20
    if r['hybrid']['selected']:
        assert arm['hybrid_io']['verified']
    suite = ns['ram_suite']()+[ns['EXAM_CAL'][i] for i in (4,21,6,7)]
    suite[-1] = dict(suite[-1], limit=1536)
    base = k12_gate(r,suite,ns['stream_gate'],REFERENCE)
    gate = ns['k14_gate'](r, ns['k13_extended'](r,base))
    assert r['promotion'] is False and r['experiment'] == NAME
    assert r['local_copy']['strategy'] == ('hybrid' if r['hybrid']['selected'] else 'local')
    assert r['k14_storage']['strategy'] == r['local_copy']['strategy'] and not r['k14_storage'].get('stop')
    assert not (arm['kernel_used_mask'] & ~r['kernel_trial']['mask'])
    assert gate == r['comparisons']['pool'] and gate['technical'] and gate['k14_complete']
    assert gate['goal_met'] == r['goal_met'] == r['whole_session_goal_met']
    assert gate['quality_passed'] == r['quality_passed']
    anchored = check_pair(ns,r,suite,prior,replay)
    return gate, anchored


if __name__ == '__main__':
    phase, = sys.argv[1:]
    if phase != 'modular' or os.environ.get('GITHUB_RUN_ATTEMPT') != '1' or not __debug__:
        raise SystemExit('K17_FIRST_ATTEMPT_ONLY')
    prior = evidence('cpu-prior.json')
    prepared(prior)
    replay = phase_config()
    if (Path(__file__).parent/'k3cal_payload.py').read_text() != payload(replay):
        raise SystemExit('K17_PAYLOAD_CHANGED')
    ok,state = launch(phase,1,time.time()+294*60)
    closed = state['closed'] and state['cancelled']
    status = dict(kernel_closed=state['closed'],cancel_accepted=state['cancelled'],closed=closed,
                  verified=False,goal_met=False,quality_passed=False)
    try:
        if not ok or not closed or state['terminal']:
            raise SystemExit('K17_SESSION_OR_CLEANUP_INCOMPLETE')
        report = evidence('cpu-report.json')
        checkpoint=evidence('cpu-checkpoint.json')
        ns=dict(__PROBE_NONCE_VALUE__='verify',__BENCHMARK_SECONDS__=1)
        exec(payload(replay).split('import threading\n_stop37=')[0],ns)
        route=verify_diagnostic(report,checkpoint,prior,ns)
        status.update(diagnostic_verified=True,route=route)
        if route=='diagnostic_only':
            assert not report['arms'] and not report['verified'] and not report['goal_met']
            assert not report['quality_passed'] and not report['comparisons']
            raise SystemExit(0)
        gate, anchored = verify(report,checkpoint,prior,replay,ns)
        Path('cpu-paired.json').write_text(json.dumps(gate,indent=2,allow_nan=False))
        profile,_ = summarize(report,prior,dict(status,verified=True),[])
        if not profile['profile_verified']:
            raise SystemExit('K17_INVALID_TIMELINE')
        status.update(verified=True,extra_reference=anchored,quality_passed=gate['quality_passed'] and anchored)
    finally:
        Path('cpu-closure.json').write_text(json.dumps(status,indent=2))
        print('K17_VERIFICATION',json.dumps(status))
