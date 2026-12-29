"""A recurrent residual on the 2560-wide frozen final mixer, CPU NumPy only."""
import hashlib
import struct
import numpy as np


def k11_states(x, weights, fixed=None):
    """Return actual finite-depth states. Gates use only the original hidden row."""
    center, gate, left, shared, right, low, high, eps, cap = weights
    c = x-center
    u = c @ left
    scores = c @ gate
    budget = np.where(scores < low, 0, np.where(scores < high, 2, 4))
    if fixed is not None:
        budget[:] = fixed
    z = np.zeros_like(u)
    used = np.zeros(len(c), dtype=int)
    for t in range(4):
        act = t < budget
        dz = .5*(np.tanh(u + z @ shared)-z)
        z[act] += dz[act]
        used[act] += 1
        if fixed is None:
            budget[np.linalg.norm(dz, axis=1) <= eps] = 0
    delta = z @ right
    scale = np.maximum(1., np.linalg.norm(delta, axis=1, keepdims=True)/cap)
    return delta/scale, used


def k11_encode(weights):
    center, gate, left, shared, right, lo, hi, eps, cap = weights
    d, k = left.shape
    if (d,k) != (2560,32) or not lo < hi or not 0 < eps < 1 or cap != .02:
        raise ValueError('invalid recurrent dimensions or bounds')
    parts = [struct.pack('<4i4f',1101,d,k,4,lo,hi,eps,cap)]
    for v, shape in zip(weights[:5],[(d,), (d,), (d,k), (k,k), (k,d)]):
        if v.shape != shape or not np.isfinite(v).all():
            raise ValueError('invalid recurrent tensor')
        parts.append(np.ascontiguousarray(v, dtype='<f4').tobytes())
    return b''.join(parts)


def k11_examples(rows):
    ids, domains, h, contrasts = zip(*rows)
    if len(set(ids)) != len(ids) or len(set(domains)) != 4 or any(
            domains.count(t)*4 != len(ids) for t in set(domains)):
        raise ValueError('unbalanced recurrent data')
    h = np.asarray(h, dtype=np.float64)
    contrasts = np.asarray(contrasts, dtype=np.float64)
    if h.shape != (len(rows),2560) or contrasts.shape != h.shape:
        raise ValueError('invalid feature dimensions')
    norm = np.linalg.norm(h, axis=1, keepdims=True)
    if not (np.isfinite(h).all() and np.isfinite(contrasts).all() and (norm>0).all()):
        raise ValueError('invalid feature values')
    # A frozen output row difference gives a two-token margin, not a generated answer.
    return h/norm, contrasts*norm, np.sum(h*contrasts,axis=1)


def k11_loss_grad(x, contrasts, margins, params):
    """Backpropagate the same nonlinear cell at depths 1, 2 and 4."""
    left, shared, right = params
    u = x @ left
    z = np.zeros_like(u)
    history = []
    loss = 0.
    for t in range(4):
        q = np.tanh(u+z@shared)
        old, z = z, .5*(z+q)
        weight = (.2,.3,0.,.5)[t]/len(x)
        margin = margins + np.sum((z@right)*contrasts,axis=1)
        loss += weight*np.logaddexp(0.,-margin).sum()
        dm = -weight*np.exp(-np.logaddexp(0.,margin))
        history.append((old,q,z,dm[:,None]*contrasts))
    du = np.zeros_like(u)
    dz = np.zeros_like(u)
    dr = np.zeros_like(right)
    ds = np.zeros_like(shared)
    for old, q, z, out in reversed(history):
        dr += z.T @ out
        dz += out @ right.T
        da = .5*dz*(1-q*q)
        du += da
        ds += old.T @ da
        dz = .5*dz + da @ shared.T
    return float(loss), [x.T @ du, ds, dr]


def k11_fit(train, dev):
    if len(train)<32 or len(dev)!=16 or {v[0] for v in train} & {v[0] for v in dev}:
        raise ValueError('invalid train/dev split')
    x, y, margin = k11_examples(train)
    test, directions, start_margin = k11_examples(dev)
    center = x.mean(axis=0)
    c = x-center
    # Ridge gate predicts difficulty from the train-only contrastive margin.
    # A low margin means more refinement. Dev is never used to fit features.
    kernel = c @ c.T
    lam = max(.001, .35*np.trace(kernel)/len(c))
    difficulty = np.exp(-np.logaddexp(0.,margin/2.))
    gate = c.T @ np.linalg.solve(kernel+np.eye(len(c))*lam, difficulty-difficulty.mean())
    norm = np.linalg.norm(gate)
    if norm < 1.e-10:
        raise ValueError('no gate supervision')
    gate /= norm
    lo, hi = np.quantile(c@gate,[.20,.65])
    if not hi-lo > 1.e-8:
        raise ValueError('degenerate depth predictions')
    rng = np.random.default_rng(1101)
    # Begin with a zero residual. Limit the shared operator norm to keep
    # iterations contractive. The runtime also bounds the final relative L2.
    params = [rng.normal(0,.35,(2560,32)), .25*np.eye(32), np.zeros((32,2560))]
    before = params[1].copy()
    avg, sq = [[np.zeros_like(p) for p in params] for _ in range(2)]
    for epoch in range(1,33):
        loss, grads = k11_loss_grad(c,y,margin,params)
        if epoch==1:
            initial = loss
        for p, grad, a, b, lr in zip(params,grads,avg,sq,[.003,.004,.00008]):
            a *= .9
            a += .1*grad
            b *= .99
            b += .01*grad**2
            p -= lr*(a/(1-.9**epoch))/(np.sqrt(b/(1-.99**epoch))+1.e-8)
        params[1] /= max(1., np.linalg.norm(params[1],2)/.8)
        params[2] /= max(1., np.linalg.norm(params[2])/.035)
    if np.allclose(before,params[1]) or not np.isfinite(loss):
        raise ValueError('shared weights not trained')
    left, shared, right = params
    def evaluate(w,fixed=None):
        delta, used = k11_states(test,w,fixed)
        m = start_margin+np.sum(delta*directions,axis=1)
        return dict(loss=float(np.logaddexp(0,-m).mean()), wins=int((m>0).sum()),
                    lost=int(((start_margin>0)&(m<=0)).sum()),
                    hist=np.bincount(used,minlength=5).tolist(),
                    changes=int((np.abs(m-start_margin)>1.e-7).sum()))
    best = None
    for scale in (.20,.50,1.):
        w = (center,gate,left,shared,right*scale,lo,hi,.06,.02)
        # Evaluate the serialized float32 values using the native recurrence.
        w = tuple(a.astype('<f4').astype(float) for a in w[:5])+tuple(float(np.float32(a)) for a in w[5:8])+(.02,)
        result = evaluate(w)
        key = (result['lost'],-result['wins'],result['loss'],scale)
        if best is None or key<best[0]:
            best = key,w,result
    key, w, selected = best
    fixed = {str(t):evaluate(w,t) for t in (0,1,2,4)}
    base = fixed['0']
    passed = (selected['changes']>0 and not selected['lost'] and selected['wins']>=base['wins']
              and selected['loss'] < base['loss']-1.e-6)
    blob = k11_encode(w)
    return blob, dict(sha256=hashlib.sha256(blob).hexdigest(),bytes=len(blob),fit=len(train),dev=len(dev),
                      width=32,steps=4,epochs=epoch,scale=key[-1],initial_train_loss=initial,
                      final_train_loss=k11_loss_grad(c,y,margin,params)[0],
                      fixed_dev=fixed,adaptive_dev=selected,dev_passed=passed,
                      metric='two-token preference on held-out hidden states',max_relative=.02)
