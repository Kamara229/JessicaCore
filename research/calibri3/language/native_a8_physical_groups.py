"""A8: propose physically packed, core-only multi-group updates.

GT, NRA, head and codebook values are frozen. Candidate ranking is TRAIN-only;
exact native screening is required and is not performed in this module.
"""
import numpy as np
import torch
from .native_a71_joint_gradient import split_guard, FIELDS
from .native_margin_feasible_moves import delta
from .native_a74_physical_audit import records
from .native_a8_group_search import group_sets


def patch_bank(raw, moves):
    rec = records(raw)
    expected = bytearray(raw)
    mask = bytearray(len(raw))
    seen = set()
    actual = []
    for move in moves:
        i, g, code, layer = (move[k] for k in ('matrix','group','new_code','layer'))
        assert 7 <= layer <= 12
        assert i in range(223 + 34*(layer-7), 239 + 34*(layer-7), 3)
        assert (i,g) not in seen
        seen.add((i,g))
        start, bits, groups = rec[i]
        assert 0 <= g < groups and 0 <= code < 1 << bits
        old = 0
        for bit in range(bits):
            pos = g*bits + bit
            byte, shift = start + pos//8, pos%8
            old |= ((raw[byte] >> shift) & 1) << bit
            mask[byte] |= 1 << shift
            expected[byte] = (expected[byte] & ~(1 << shift)) | (((code >> bit) & 1) << shift)
        assert old != code
        actual.append({**move, 'old_code':old})
    assert len(expected) == len(raw) and records(expected) == rec
    # Vectorized proof that no bits outside the nominated groups changed.
    a,b,c = (np.frombuffer(v,dtype=np.uint8) for v in (raw,expected,mask))
    assert not np.any(np.bitwise_and(np.bitwise_xor(a,b),np.bitwise_not(c)))
    for m in actual:
        start,bits,_ = rec[m['matrix']]
        g=m['group']
        assert sum(((expected[start+(g*bits+j)//8]>>((g*bits+j)%8))&1)<<j
                   for j in range(bits)) == m['new_code']
    return bytes(expected), actual


@torch.no_grad()
def propose_groups(plans,out,dg,gg,guards,state):
    n=len(FIELDS)+1
    mats,ids,layers=state['matrices'],state['ids'],state['layer_ids']
    assert len(mats)==len(ids)==len(layers)==len(dg)-n
    split=[(s,split_guard(v,dg)) for s,v in guards]
    pool=[]
    for j,(m,k,layer) in enumerate(zip(mats,ids,layers)):
        z=n+j
        score=delta(m,dg[z]);cost=delta(m,gg[z])
        margins=[delta(m,v[z]) for _,v in split]
        risk=torch.zeros_like(score)
        safe=score<0
        for (s,_),change in zip(split,margins):
            s=max(0.,s)
            risk+=torch.relu(-change-.25*s)/(s+.001)
            safe &= change>=-.25*s
        ranks=[(score+2.*torch.relu(cost)+.001*risk).masked_fill(score>=0,torch.inf),
               (score+2.*torch.relu(cost)).masked_fill(~safe,torch.inf)]
        seen=set()
        for rank in ranks:
            for _ in range(4):
                value,idx=rank.flatten().min(0)
                if not torch.isfinite(value):break
                g,code=divmod(int(idx),score.shape[-1])
                rank[g//m.codes.shape[1]].fill_(torch.inf)
                if (g,code) in seen:continue
                seen.add((g,code))
                pool.append(dict(matrix=k,group=g,new_code=code,layer=layer,
                    predicted=float(score.flatten()[idx]),guard_cost=float(cost.flatten()[idx]),
                    individual_margin_delta=[float(v.flatten()[idx]) for v in margins]))
    # Keep a bounded, layer-balanced pool. More than one group per matrix
    # remains eligible, including compensating changes.
    def key(m):
        return (m['predicted']+2.*max(0.,m['guard_cost']),m['matrix'],m['group'],m['new_code'])
    selected=[]
    for layer in sorted(set(layers)):
        selected.extend(sorted((m for m in pool if m['layer']==layer),key=key)[:24])
    sets=group_sets(selected,[s for s,_ in split],budgets=(4,8,16,32))
    raw=plans[0].read_bytes();jobs=[]
    for budget,variants in sorted(sets.items()):
        for variant,moves in enumerate(variants):
            data,actual=patch_bank(raw,moves)
            assert len(actual)==budget
            label=f'a8_group_{budget}_{variant}'
            path=out/(label+'_BANK.c3pk')
            path.write_bytes(data)
            jobs.append((label,[path,*plans[1:]],{
                'moves':actual,'groups':budget,
                'matrices':len({m['matrix'] for m in actual}),
                'layers_changed':sorted({m['layer'] for m in actual}),
                'predicted_loss':sum(m['predicted'] for m in actual),
                'predicted_guard_cost':sum(m['guard_cost'] for m in actual)}))
    print('A8_GROUP_POOL',{'raw':len(pool),'bounded':len(selected),'candidates':len(jobs)},flush=True)
    return jobs
