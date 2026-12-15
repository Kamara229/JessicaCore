"""Verified A6.2b bank and sibling A6.2h head, not yet merged."""
import json
from .native_accepted_a61_bank import load_a61_bank
from .native_route_learning import sha

def load_a62(plans,head,copy,a14,a24,a31,a41,a61,a62b,a62h):
    plans,head,prior,prev,manifest=load_a61_bank(plans,head,copy,a14,a24,a31,a41,a61)
    assert manifest['accepted_version'] in ('A6.2b','A6.2m','A6.3','A6.4','A6.5','A7.1')
    ba=manifest['two_layer_artifact'];ha=manifest['head_merge_candidate']
    b=json.loads((a62b/ba['report']).read_text());h=json.loads((a62h/ha['report']).read_text())
    bank=a62b/ba['file'];hp=a62h/ha['file']
    for report,stage in ((b,'A6.2b'),(h,'A6.2h')):
        assert report['stage']==stage and report['accepted_parent']=='A6.1-bank'
        assert report['research_promotion_eligible'] and all(report['gates'].values())
        assert report['parent_run']==manifest['joint_artifact']['run_id']
        assert report['parent_bank_sha']==sha(plans[0]) and report['gt_sha']==sha(plans[2]) and report['graph_sha']==sha(plans[5])
        assert report['before']==prev['after']
        fit=report['native_train'];assert fit['weighted_ce_before']==prev['native_train']['weighted_ce_after']
        assert fit['weighted_ce_after']<fit['weighted_ce_before'] and fit['lost']==fit['reserve_fail']==0
    assert sha(bank)==b['bank_sha']==ba['sha256'] and sha(head)==b['head_sha']
    assert sha(hp)==h['head_sha']==ha['sha256'] and sha(head)==h['parent_head_sha']==ha['parent_sha256']
    assert h['bank_sha']==sha(plans[0])==ba['parent_sha256']==ha['parent_bank_sha256']
    assert bank.stat().st_size==plans[0].stat().st_size and hp.stat().st_size==head.stat().st_size
    assert b['layers_changed']==[11,12] and len(b['physical_moves'])==2
    return [bank,*plans[1:]],head,hp,prior,b,h,manifest
