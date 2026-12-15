"""Verified A6.3 checkpoint and exact A6.2b ancestral margin reference."""
import json
from .native_a63_parent import load_parent
from .native_route_learning import sha

def load_a63(plans,head,copy,warm,a14,a24,a31,a41,a61,a62b,a62h,a62m,a63):
    old_head=head
    plans,head,prior,prev,version,source,run=load_parent(plans,head,copy,warm,a14,a24,a31,a41,a61,a62b,a62h,a62m)
    assert version=='A6.2m'
    from pathlib import Path
    man=json.loads(Path(__file__).with_name('accepted_research_baseline.json').read_text())
    assert man['accepted_version'] in ('A6.3','A6.4','A6.5','A7.1')
    a=man['four_layer_artifact'];report=json.loads((a63/a['report']).read_text());bank=a63/a['file']
    assert report['stage']=='A6.3' and report['accepted_parent']==version and report['parent_run']==run
    assert report['research_promotion_eligible'] and all(report['gates'].values())
    assert sha(plans[0])==a['parent_sha256']==report['parent_bank_sha']
    assert sha(bank)==a['sha256']==report['bank_sha']
    assert sha(head)==a['head_sha256']==report['head_sha']
    assert sha(plans[2])==report['gt_sha'] and sha(plans[5])==report['graph_sha']
    assert report['before']==prev['after'] and not any(report['missed'].values())
    assert report['native_train']['weighted_ce_before']==prev['native_train']['weighted_ce_after']
    assert report['native_train']['weighted_ce_after']<report['native_train']['weighted_ce_before']
    assert report['native_train']['lost']==report['native_train']['reserve_fail']==0
    assert report['legacy_margin']=={'deficit_before':1,'deficit_after':0,'repaired':1}
    assert report['layers_changed']==[9,10,11,12] and len(report['physical_moves'])==4
    assert bank.stat().st_size==plans[0].stat().st_size
    return [bank,*plans[1:]],head,prior,report,a['run_id'],plans,old_head
