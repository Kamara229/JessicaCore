"""Cumulative research checkpoint A6.1-bank.
A1.4, A2.4, A3.1 and A4.1 lineage checks are retained; the original
language head remains unchanged because every joint continuous update
was rejected. No release promotion or weakening of quality guards."""
import json
from .native_gt_adaptive_learning import load_parent
from .native_route_learning import sha

def load_a61_bank(plans,head,copy,a14,a24,a31,a41,a61):
    plans,prior,nra,manifest=load_parent(plans,head,copy,a14,a24,a31)
    assert manifest['accepted_version'] in ('A6.1-bank','A6.2b','A6.2m','A6.3','A6.4','A6.5','A7.1')
    ga=manifest['gt_artifact'];ja=manifest['joint_artifact']
    gt=a41/ga['file'];gt_report=json.loads((a41/ga['report']).read_text())
    assert gt_report['stage']=='A4.1' and gt_report['research_promotion_eligible'] and all(gt_report['gates'].values())
    assert sha(gt)==ga['sha256']==gt_report['gt_sha']
    assert sha(plans[2])==gt_report['parent_gt_sha'] and sha(plans[5])==gt_report['parent_graph_sha']
    assert sha(plans[0])==gt_report['parent_bank_sha']
    assert gt.read_bytes()[-100:]==plans[2].read_bytes()[-100:]
    report=json.loads((a61/ja['report']).read_text());bank=a61/ja['file'];hp=a61/ja['head_file']
    assert report['stage']=='A6.1-FAST7' and report['accepted_parent']=='A4.1'
    assert report['parent_run']==ga['run_id']
    assert {k for k,v in report['gates'].items() if not v}=={'physical_head_change'}
    assert sha(bank)==ja['sha256']==report['bank_sha']
    assert sha(plans[0])==ja['parent_sha256']==report['parent_bank_sha']
    assert sha(head)==sha(hp)==ja['head_sha256']==report['parent_head_sha']==report['head_sha']
    assert sha(gt)==report['gt_sha'] and sha(plans[5])==report['graph_sha']
    assert bank.stat().st_size==plans[0].stat().st_size
    assert report['before']==gt_report['after'] and not any(report['missed'].values())
    fit=report['native_train'];assert fit['weighted_ce_after']<fit['weighted_ce_before'] and fit['lost']==fit['reserve_fail']==0
    assert abs(fit['weighted_ce_before']-gt_report['fit']['weighted_ce_after'])<1e-9
    assert report['bpp']<=.7 and report['gates']['immutable_inputs']
    assert sum(x['reassigned_groups'] for x in report['fit']['physical'])==1
    return [bank,plans[1],gt,*plans[3:]],head,prior,report,manifest
