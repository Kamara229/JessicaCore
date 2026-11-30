"""FAST-8: deterministic full TRAIN guard scheduling; no omitted samples."""
from collections import defaultdict
import torch

def guard_batches(prefix_ids,lengths,max_samples=32,max_positions=1536):
    groups=defaultdict(list)
    if max_samples<1 or max_positions<2:raise ValueError('invalid budget')
    for i,p in enumerate(prefix_ids):
        p=int(p)
        if p<0 or p>=len(lengths) or not 2<=int(lengths[p])<=max_positions:
            raise ValueError('invalid prefix or position budget')
        groups[p].append(i)
    if not groups or any(len(g)>max_samples for g in groups.values()):
        raise ValueError('empty guard or oversized group')
    batches=[];batch=[];positions=0
    for p in sorted(groups,key=lambda p:(int(lengths[p]),p)):
        g=groups[p];n=int(lengths[p])
        if batch and (len(batch)+len(g)>max_samples or positions+n>max_positions):
            batches.append(torch.tensor(batch,dtype=torch.long));batch=[];positions=0
        batch.extend(g);positions+=n
    if batch:batches.append(torch.tensor(batch,dtype=torch.long))
    assert sorted(i for b in batches for i in b.tolist())==list(range(len(prefix_ids)))
    return batches

def cost(batches,prefix_ids,lengths):
    unique_positions=padded_positions=0
    for b in batches:
        ids=[int(prefix_ids[i]) for i in b.tolist()]
        unique_positions+=sum(int(lengths[p]) for p in set(ids))
        padded_positions+=len(ids)*max(int(lengths[p]) for p in ids)
    return {'batches':len(batches),'unique_positions':unique_positions,'padded_positions':padded_positions}
