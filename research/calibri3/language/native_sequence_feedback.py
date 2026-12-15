"""TRAIN-only sequence-feedback objective for a future guarded Calibri pilot.

No runtime dependency or decoder rules. Each path is evaluated under its own
prefixes; no gold continuation is forced after a contradictory generated
prefix. Accepted alternative sentences must never be treated as negatives.
"""
import torch
from torch.nn import functional as F

def path_logprob(logits,ids):
    """One causal next-token distribution per continuation token, including EOS."""
    assert logits.ndim==2 and ids.ndim==1 and len(ids)>0 and logits.shape[0]==len(ids)
    assert ids.dtype==torch.long
    return F.log_softmax(logits,dim=-1).gather(1,ids[:,None]).squeeze(1)

def sequence_feedback(good_logits,good_ids,bad_logits,bad_ids,*,margin=.1):
    """Pairwise length-normalized preference + positive NLL.
    Caller certifies that bad_ids represent an actually rejected TRAIN answer,
    not an accepted alternative. Separate paths share only their real prefix.
    """
    assert int(good_ids[-1])==2 and not torch.any(good_ids[:-1]==2)
    assert not torch.any(bad_ids[:-1]==2)
    assert not torch.equal(good_ids,bad_ids)
    g=path_logprob(good_logits,good_ids); b=path_logprob(bad_logits,bad_ids)
    k=0
    while k<min(len(good_ids),len(bad_ids)) and int(good_ids[k])==int(bad_ids[k]):k+=1
    assert k<len(good_ids) and k<len(bad_ids), 'skip truncated shared-prefix samples'
    # The first wrong token is compared at the same causal prefix.
    first=F.softplus(margin+good_logits[k,bad_ids[k]]-good_logits[k,good_ids[k]])
    # Actual generated suffix is scored along its own trajectory.
    preference=F.softplus(margin+b[k:].mean()-g[k:].mean())
    return {'positive_nll':-g.mean(),'first_error':first,'sequence_preference':preference}

def paired_prompt_loss(logits_a,logits_b,ids,*,margin=.1):
    """Both prompt forms target the same canonical sentence.
    No equality constraint on unrelated vocabulary probabilities.
    """
    la=-path_logprob(logits_a,ids).mean();lb=-path_logprob(logits_b,ids).mean()
    return (la+lb)*.5

def selftest():
    good=torch.tensor([5,6,2]);bad=torch.tensor([5,7,2])
    a=torch.zeros(3,10,requires_grad=True);b=torch.zeros(3,10,requires_grad=True)
    terms=sequence_feedback(a,good,b,bad)
    assert all(torch.isfinite(v) for v in terms.values())
    (terms['positive_nll']+terms['first_error']+terms['sequence_preference']).backward()
    assert a.grad[1,6]<0 and a.grad[1,7]>0 and b.grad[1,7]>0
    c=torch.zeros(3,10,requires_grad=True);d=torch.zeros(3,10,requires_grad=True)
    paired_prompt_loss(c,d,good).backward()
    assert c.grad[0,5]<0 and d.grad[0,5]<0
    print('SEQUENCE_FEEDBACK_SELFTEST_PASS')

if __name__=='__main__':selftest()
