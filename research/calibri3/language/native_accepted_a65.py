"""Resolve accepted A6.5 graph, without changing packed core or GT."""
import json
from pathlib import Path
import numpy as np
from .native_accepted_a64 import load_a64
from .native_route_learning import sha

def load_a65(plans,head,copy,warm,a14,a24,a31,a41,a61,a62b,a62h,a62m,a63,a64,a65):
    plans,head,prior,prev,run,ancestor,old_head=load_a64(plans,head,copy,warm,a14,a24,a31,a41,a61,a62b,a62h,a62m,a63,a64)
    man=json.loads(Path(__file__).with_name('accepted_research_baseline.json').read_text())
    assert man['accepted_version'] in ('A6.5','A7.1')
    a=man['gradient_artifact'];report=json.loads((a65/a['report']).read_text());graph=a65/a['file']
    assert report['stage']=='A6.5' and report['accepted_parent']=='A6.4' and report['parent_run']==run
    assert report['research_promotion_eligible'] and all(report['gates'].values())
    assert sha(graph)==a['sha256']==report['graph_sha']
    assert sha(plans[5])==a['parent_sha256']==report['parent_graph_sha']
    assert sha(plans[0])==a['bank_sha256']==report['bank_sha']
    assert sha(head)==report['head_sha'] and sha(plans[2])==report['gt_sha']
    assert report['before']==prev['after'] and not any(report['missed'].values())
    assert report['native_train']['weighted_ce_before']==prev['native_train']['weighted_ce_after']
    assert report['native_train']['weighted_ce_after']==man['gradient_metrics']['weighted_ce_after']
    assert report['native_train']['lost']==report['native_train']['reserve_fail']==0
    assert report['legacy_margin']=={'deficit_before':0,'deficit_after':0,'repaired':0}
    assert graph.stat().st_size==plans[5].stat().st_size
    x=np.frombuffer(graph.read_bytes(),dtype='<f4');y=np.frombuffer(plans[5].read_bytes(),dtype='<f4')
    assert np.isfinite(x).all()
    assert np.count_nonzero(x!=y)==report['fit']['changed_coefficients']==10225
    g=report['fit']['gradient']
    assert g['native_top1_equal'] and g['margin_sign_equal'] and g['native_max_abs']<.002
    assert sum(v['coefficients'] for v in g['fields'].values())==10320
    assert all(v['max_abs_gradient']>0 for v in g['fields'].values())
    return [*plans[:5],graph,*plans[6:]],head,prior,report,a['run_id'],ancestor,old_head
