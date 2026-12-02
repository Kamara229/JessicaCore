"""A10.11: replay verified A10.10 transactions and reconstruct cumulative protection."""
import json
import numpy as np
from .native_late_weights import records
from .native_a109_checkpoint import extend_reserve
from .native_a105_progress_gate import progress_gate
from .native_route_learning import sha,train_values
from .native_text_bridge import TextRuntime
from .native_a64_relation_plan import pair_rank
from .native_language_pilot import totals

def rewrite_codes(raw,moves):
    rec=records(raw);buf=bytearray(raw)
    seen=set()
    for mv in moves:
        i,g,code=mv['matrix'],mv['group'],mv['new_code']
        o,cols,b,start,cent,scale,end=rec[i]
        assert (i,g) not in seen and 0<=g<o*cols//8 and 0<=code<(1<<b)
        seen.add((i,g))
        bit=g*b
        old=sum(((buf[start+(bit+j)//8]>>((bit+j)%8))&1)<<j for j in range(b))
        assert old!=code
        for j in range(b):
            pos=start+(bit+j)//8;mask=1<<((bit+j)%8)
            assert pos<cent
            buf[pos]=(buf[pos]&~mask)|(((code>>j)&1)*mask)
    return bytes(buf)

def resume(current,nc,nm,reserve,root,root_reserve,source109,previous,required,immutable,
           recipe,tokenizer,head,copy,prefixes,samples,pairs,normal,role,out,focus_pair,stage='A110'):
    assert stage in ('A110','A111')
    expected_stage='A10.10' if stage=='A110' else 'A10.11'
    expected_run=46795335011 if stage=='A110' else 46806922943
    source=out.parent.parent/'inputs'/stage.lower()
    report_path=source/(stage+'_REPORT.json');bank=source/(stage+'_BANK.c3pk')
    proof=json.loads(report_path.read_text())
    assert proof['stage']==expected_stage and proof['source_run']==expected_run
    assert proof['parent_run']==46509263403 and proof['role_run']==46547581249
    assert proof['role_sha']==sha(role) and proof['head_sha']==sha(head)
    assert proof['root_plan_shas']==[sha(p) for p in root[0]]
    assert proof['parent_plan_shas']==[sha(p) for p in current]
    assert proof['research_checkpoint_eligible'] and proof['immutable'] and not proof['candidate_accepted']
    assert proof['committed_transactions']==2 and proof['focus_pair']==list(focus_pair)
    weights=np.asarray([s[3] for s in samples])
    assert proof['paired_train']['before']==pair_rank(nc,nm,pairs,weights)
    assert proof['before']==source109['after']
    for number,row in enumerate(proof['transactions'],1):
        assert number==row['step'] and row['committed'] and all(row['gates'].values())
        choice=next(p for p in row['fit']['proposals'] if p['label']==row['fit']['selected'])
        raw=rewrite_codes(current[0].read_bytes(),choice['moves'])
        path=out/f'{stage}_verified_replay_{number}.c3pk'
        path.write_bytes(raw)
        trial=[path,*current[1:]]
        assert [sha(p) for p in trial]==row['plan_shas']
        tc,tm=train_values(TextRuntime(normal,trial,out,{'C3_A910_ROLE_PLAN':str(role)}),
            f'{stage.lower()}_verified_replay_{number}',prefixes,samples,tokenizer,recipe,head,copy)
        assert pair_rank(nc,nm,pairs,weights)==row['before']
        assert pair_rank(tc,tm,pairs,weights)==row['after']
        assert progress_gate(root[2],nm,tm,pairs,reserve,focus_pair)==row['progress']
        reserve=extend_reserve(nm,tm,reserve)
        nc,nm=tc,tm;current=trial
        immutable[path]=sha(path)
    assert [sha(p) for p in current]==proof['plan_shas']
    assert sha(current[0])==sha(bank)
    assert pair_rank(nc,nm,pairs,weights)==proof['paired_train']['after']
    assert progress_gate(root[2],root[2],nm,pairs,root_reserve,focus_pair)==proof['cumulative_progress']
    assert int((nm>0).sum())==proof['native_train']['correct_after']
    assert proof['native_train']['lost']==proof['native_train']['reserve_fail']==0
    for mode in ('sequential','parallel'):
        p=source/(mode+'_candidate.json')
        previous[mode]=json.loads(p.read_text())
        assert totals(previous[mode])==proof['after'][mode]
        required[mode].update(x['id'] for x in previous[mode] if x['split'] in ('TRAIN','AUG','REPLAY','BIND_TRAIN') and x['exact_EOS'])
        immutable[p]=sha(p)
    immutable[report_path]=sha(report_path);immutable[bank]=sha(bank)
    print(stage+'_REPLAY_VERIFIED',proof['paired_train']['after'],flush=True)
    return [bank,*current[1:]],nc,nm,reserve,previous,required

