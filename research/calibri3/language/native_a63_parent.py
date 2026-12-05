"""Resolve only the explicitly accepted A6.2 checkpoint; a sibling head is
not usable as parent until its merged native verification has been accepted."""
import json,struct
import numpy as np
import torch
from .native_accepted_a62 import load_a62
from .native_route_learning import sha

@torch.no_grad()
def restore_head(warm,head):
    raw=head.read_bytes();magic,v,n=struct.unpack_from('<4sII',raw)
    assert magic==b'C3L2' and v==53248 and n==len(warm.active)
    off=12
    for slot in warm.heads:
        a=np.frombuffer(raw,dtype='<f2',count=320*64,offset=off).astype(np.float32).reshape(64,320);off+=320*64*2
        slot.down.weight.copy_(torch.from_numpy(a))
        for i,k in enumerate(warm.active):
            assert struct.unpack_from('<H',raw,off)[0]==k;off+=2
            x=np.frombuffer(raw,dtype='<f2',count=65,offset=off).astype(np.float32);off+=130
            slot.up.weight[i].copy_(torch.from_numpy(x[:64]));slot.up.bias[i:i+1].copy_(torch.from_numpy(x[64:]))
    assert off==len(raw)

def load_parent(plans,head,copy,warm,a14,a24,a31,a41,a61,a62b,a62h,a62m):
    plans,head,sibling,prior,b,h,manifest=load_a62(plans,head,copy,a14,a24,a31,a41,a61,a62b,a62h)
    version=manifest['accepted_version']
    if version=='A6.2b':
        source=a62b;report=b;run=manifest['two_layer_artifact']['run_id']
    else:
        assert version in ('A6.2m','A6.3','A6.4','A6.5','A7.1') and a62m is not None
        version='A6.2m'
        a=manifest['merged_artifact'];report=json.loads((a62m/a['report']).read_text())
        hp=a62m/a['file'];assert sha(hp)==a['sha256']==sha(sibling)==report['head_sha']
        assert report['stage']=='A6.2m' and report['accepted_parent']=='A6.2b'
        assert not report['research_promotion_eligible']
        assert {k for k,v in report['gates'].items() if not v}=={'native_train_tokens_retained'}
        assert manifest['merged_metrics']['waived_experiment_specific_gate']=='native_train_tokens_retained'
        assert report['parent_bank_sha']==report['bank_sha']==sha(plans[0])
        assert report['parent_head_sha']==sha(head) and report['gt_sha']==sha(plans[2]) and report['graph_sha']==sha(plans[5])
        assert report['before']==b['after'] and report['native_train']['weighted_ce_before']==b['native_train']['weighted_ce_after']
        assert report['native_train']['lost']==0 and report['native_train']['reserve_fail']==1
        assert report['native_train']['correct_before']==report['native_train']['correct_after']==1049
        assert report['native_train']['weighted_ce_after']==manifest['merged_metrics']['weighted_ce_after']
        assert not any(report['missed'].values())
        head=hp;source=a62m;run=a['run_id']
    restore_head(warm,head)
    # Verify a byte-for-byte serialization of the restored physical decoder.
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory(prefix='c3_restore_') as td:
        check=Path(td)/'HEAD.bin'
        warm.save(check)
        assert sha(check)==sha(head),'restored decoder differs from accepted FP16 bytes'
    print('A63_HEAD_ROUNDTRIP',sha(head),flush=True)
    return plans,head,prior,report,version,source,run
