import torch
from torch.nn import functional as F
from .accumulate import SparseGradient,CaptureOperator
from .discrete import propose,trial_codes

def run():
    torch.manual_seed(77);torch.set_num_threads(2)
    class Source:
        def __init__(self):
            self.shape=(16,64);self.codes=torch.randint(8,(128,));self.centroids=torch.randn(8,8)
            self.base_scales=torch.rand(16)+.5;self.log_scales=torch.zeros(16)
        def fields(self):return self.centroids,self.base_scales*self.log_scales.exp()
        def clear(self):pass
    src=Source();coords=torch.arange(128);x=torch.randn(17,64);dy=torch.randn(17,16)
    acc=SparseGradient(src,coords,token_chunk=3)
    for a,b in zip(x.split([4,7,6]),dy.split([4,7,6])):acc.add(a,b)
    got=acc.rank(32);ref=propose(x,dy,*src.fields(),src.codes.reshape(16,8),coords,32)
    assert torch.equal(got[0],ref[0]) and torch.equal(got[1],ref[1])
    torch.testing.assert_close(got[2],ref[2],atol=2e-5,rtol=2e-5)
    def op(a,s):
        c,scale=s.fields();return F.linear(a,c[s.codes].reshape(s.shape)*scale[:,None])
    # Construct multiple calls through a frozen source.
    collector=SparseGradient(src,coords,token_chunk=4);cap=CaptureOperator(collector,op)
    y1=cap(x[:7],src);y2=cap(x[7:],src)
    assert cap.consume((y1*dy[:7]).sum()+(y2*dy[7:]).sum())==2 and not cap.pending
    torch.testing.assert_close(collector.grad,acc.grad,atol=2e-5,rtol=2e-5)
    # Reject reuse of a gradient after either code or centroid update.
    for tensor in (src.codes,src.centroids):
        stale=SparseGradient(src,coords);stale.add(x,dy)
        with torch.no_grad():tensor.view(-1)[0]+=0
        try:stale.rank(1)
        except RuntimeError:pass
        else:raise AssertionError('stale gradients accepted')
    print({'coordinates':len(coords),'microbatches':acc.calls,'tokens':acc.tokens,'ranked':len(got[0]),'max_score_error':float((got[2]-ref[2]).abs().max()),'capture_calls':collector.calls,'stale_rejections':2})
if __name__=='__main__':run()
