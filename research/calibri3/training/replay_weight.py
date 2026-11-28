"""Weight rehearsal exposures, not prompt identities; no extra forward calls."""
import torch

def annotate(batch, weight):
    assert len(batch)==18 and weight in (1,8)
    assert {r["answer"] for r in batch[-2:]}=={"а","м"}
    assert all(len(r["g"])==2 for r in batch)
    rows=[dict(r,replay_weight=(weight if i>=16 else 1)) for i,r in enumerate(batch)]
    return rows,2*sum(r["replay_weight"] for r in rows)

def weighted_sum(loss, rows):
    assert loss.ndim==1 and loss.shape[0]==len(rows)
    weights=loss.new_tensor([r["replay_weight"] for r in rows])
    return (loss*weights).sum()

def self_test():
    pair=[{"answer":"а","g":[1,2]},{"answer":"м","g":[3,2]}]
    batch=pair*9
    rows,denom=annotate(batch,8)
    assert denom==64 and rows[0]["replay_weight"]==1 and rows[16]["replay_weight"]==8
    x=torch.ones(18,requires_grad=True)
    (weighted_sum(x,rows)/denom).backward()
    assert torch.equal(x.grad,torch.tensor([1/64]*16+[8/64]*2))
    assert all("replay_weight" not in r for r in batch)

if __name__=="__main__":self_test()
