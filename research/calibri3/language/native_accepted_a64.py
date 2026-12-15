"""Load A6.4 only after exact lineage and physical graph validation."""
import json
from pathlib import Path
import numpy as np
from .native_accepted_a63 import load_a63
from .native_route_learning import sha

def load_a64(plans,head,copy,warm,a14,a24,a31,a41,a61,a62b,a62h,a62m,a63,a64):
    plans,head,prior,prev,run,ancestor,old_head=load_a63(plans,head,copy,warm,a14,a24,a31,a41,a61,a62b,a62h,a62m,a63)
    man=json.loads(Path(__file__).with_name('accepted_research_baseline.json').read_text())
    assert man['accepted_version'] in ('A6.4','A6.5','A7.1')
    a=man['relation_artifact'];report=json.loads((a64/a['report']).read_text());graph=a64/a['file']
    assert report['stage']=='A6.4' and report['accepted_parent']=='A6.3' and report['parent_run']==run
    assert report['research_promotion_eligible'] and all(report['gates'].values())
    assert sha(graph)==a['sha256']==report['graph_sha']
    assert sha(plans[5])==a['parent_sha256']==report['parent_graph_sha']
    assert sha(plans[0])==a['bank_sha256']==report['bank_sha']
    assert sha(head)==report['head_sha'] and sha(plans[2])==report['gt_sha']
    assert report['before']==prev['after'] and not any(report['missed'].values())
    assert report['native_train']['weighted_ce_before']==prev['native_train']['weighted_ce_after']
    assert report['native_train']['weighted_ce_after']<report['native_train']['weighted_ce_before']
    assert report['native_train']['lost']==report['native_train']['reserve_fail']==0
    assert report['legacy_margin']=={'deficit_before':0,'deficit_after':0,'repaired':0}
    assert graph.stat().st_size==plans[5].stat().st_size
    x=np.frombuffer(graph.read_bytes(),dtype='<f4');y=np.frombuffer(plans[5].read_bytes(),dtype='<f4')
    assert np.count_nonzero(x!=y)==report['fit']['changed_coefficients']==1
    return [*plans[:5],graph,*plans[6:]],head,prior,report,a['run_id'],ancestor,old_head
