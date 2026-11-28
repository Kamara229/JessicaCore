"""TRAIN-only sparse code reassignment. No dense weight gradient or new books."""
from contextlib import contextmanager
import torch


def propose(x, dy, centers, scales, codes, coordinates, budget):
    """First-order loss delta for sampled (output row, input group) coordinates.

    x and dy must be paired at the same linear operation, with dy from the
    actual TRAIN loss. This ranks proposals, not guaranteed loss improvements.
    Pass only the physical active K8/K16/K32 book.
    """
    o,g=codes.shape
    assert x.shape[-1]==g*8 and dy.shape[-1]==o and x.shape[:-1]==dy.shape[:-1]
    assert coordinates.ndim==1 and coordinates.numel()==coordinates.unique().numel()
    assert coordinates.numel()>0 and int(coordinates.min())>=0 and int(coordinates.max())<o*g
    assert 0<budget<=coordinates.numel() and centers.ndim==2 and centers.shape[1]==8
    assert scales.shape==(o,)
    with torch.no_grad():
        x=x.detach().float().reshape(-1,g,8);dy=dy.detach().float().reshape(-1,o)
        r=coordinates//g;j=coordinates%g
        current=codes[r,j]
        assert int(current.min())>=0 and int(current.max())<len(centers)
        gradient=torch.einsum('nc,ncd->cd',dy[:,r],x[:,j,:])*scales[r,None]
        score=gradient@centers.float().T
        delta=score-score.gather(1,current[:,None])
        delta.scatter_(1,current[:,None],float('inf'))
        best,choice=delta.min(1)
        values,ix=best.topk(budget,largest=False)
        keep=torch.isfinite(values)&(values<0)
        ix=ix[keep]
        return coordinates[ix],choice[ix],values[keep]


@contextmanager
def trial_codes(source,indices,replacements,clear_all,active_width=8):
    """Restore exact codes unless caller explicitly commits after TRAIN checks.

    No mutation through .data: version counters must invalidate cached plans.
    """
    codes=source.codes.reshape(-1)
    assert codes.is_contiguous() and indices.numel()==replacements.numel()
    assert indices.numel()==indices.unique().numel()
    assert active_width in (8,16,32) and active_width<=len(source.centroids)
    if indices.numel():
        assert int(indices.min())>=0 and int(indices.max())<codes.numel()
        assert int(replacements.min())>=0 and int(replacements.max())<active_width
    old=codes[indices].clone();state={'commit':False}
    try:
        with torch.no_grad():codes[indices]=replacements
        source.clear();clear_all()
        yield state
    except BaseException:
        state['commit']=False
        raise
    finally:
        if not state['commit']:
            with torch.no_grad():codes[indices]=old
        source.clear();clear_all()
