"""Fail-closed full CORE parity and gradient preflight."""
import numpy as np
import torch as T
import calibri41_arch_base as b
from calibri42_full_shadow import Shadow
from calibri42_objective import objective

def preflight(bank,head):
    probe=Shadow((),bank,first_layer=0)
    mids=tuple(sorted({layer[0][16] for layer in probe.layers}))
    del probe
    net=Shadow(mids,bank,first_layer=0)
    assert net.serialize(b.coordvec(net))==bank.read_bytes()
    ids,d,z,gu,beta=b.load(head)
    assert ids==b.IDSX
    weights=[x.detach().clone().requires_grad_() for x in (d,z,gu,beta)]
    rows=b.DES[1][:8]
    prefixes=[list(r[0]) for r in rows]
    native=b.native_read(bank,prefixes,head)
    errors=[]
    for p,(_,nz,_) in zip(prefixes,native):
        b.bind(net,*weights)
        with T.no_grad(): q=net.forward_full(p)[0].numpy()
        errors.append(float(np.max(np.abs(q-nz))))
        assert np.array_equal(q.argmax(-1),nz.argmax(-1)),("argmax mismatch",errors)
    assert max(errors)<=.001,("full CORE native parity",errors)
    p,s,y,_,_=rows[0]
    b.bind(net,*weights)
    full,q,_,_=net.forward_full(list(p))
    core=T.cat((T.nn.functional.linear(q,net.tied)+.25*T.nn.functional.linear(T.nn.functional.gelu(T.nn.functional.linear(b.js.ln(q),net.hd)),net.hu,net.hb),T.nn.functional.linear(q,net.new)),1)
    net.disable_sparse=True
    try: reduced=net.forward_full(list(p))[0]
    finally: net.disable_sparse=False
    loss,_=objective(full[s:s+1],reduced[s:s+1],core[s:s+1],[y])
    loss.backward()
    norms=[float(x.grad.norm()) if x.grad is not None else 0. for x in net.params]
    assert np.isfinite(norms).all() and all(sum(norms[i:i+2])>0 for i in range(0,len(norms),2))
    print("C42_FULL_PREFLIGHT_OK",max(errors),norms,flush=True)
    return net,weights
