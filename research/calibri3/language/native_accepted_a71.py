"""Resolve verified A7.1 joint physical checkpoint."""
import json
from pathlib import Path
from .native_accepted_a65 import load_a65
from .native_route_learning import sha

def load_a71(plans,head,copy,warm,a14,a24,a31,a41,a61,a62b,a62h,a62m,a63,a64,a65,a71):
    plans,head,prior,prev,run,ancestor,old_head=load_a65(plans,head,copy,warm,a14,a24,a31,a41,a61,a62b,a62h,a62m,a63,a64,a65)
    man=json.loads(Path(__file__).with_name('accepted_research_baseline.json').read_text())
    assert man['accepted_version']=='A7.1'
    a=man['joint_three_artifact'];report=json.loads((a71/a['report']).read_text())
    assert report['stage']=='A7.1' and report['accepted_parent']=='A6.5' and report['parent_run']==run
    assert report['research_promotion_eligible'] and len(report['gates'])==19 and all(report['gates'].values())
    result=list(plans)
    for i,k in ((0,'bank'),(2,'gt'),(5,'graph')):
        path=a71/a[k+'_file']
        assert sha(path)==a[k+'_sha256']==report[k+'_sha']
        assert sha(plans[i])==report['parent_'+k+'_sha']
        assert path.stat().st_size==plans[i].stat().st_size
        result[i]=path
    assert report['head_sha']==sha(head)
    assert report['before']==prev['after'] and not any(report['missed'].values())
    assert report['native_train']['weighted_ce_before']==prev['native_train']['weighted_ce_after']
    assert report['native_train']['weighted_ce_after']==man['joint_three_metrics']['weighted_ce_after']
    assert report['native_train']['lost']==report['native_train']['reserve_fail']==0
    assert report['legacy_margin']=={'deficit_before':0,'deficit_after':0,'repaired':0}
    assert report['fit']['recovered_from_run']==a['original_run']
    assert report['fit']['physical_update']['nra_changed']==10320
    assert report['fit']['physical_update']['packed_bytes_changed']==1
    assert len(report['fit']['physical_update']['gt_indices'])==10
    return result,head,prior,report,a['run_id'],ancestor,old_head
