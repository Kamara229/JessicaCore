"""Lossless native metric cache; never substitutes a different model or workload.

Reuse only from immutable, pinned research artifacts. The lookup binds every
physical input, executable, linked libraries, scoring code, numeric environment,
ordered prefixes, target slots, tokens and weights. No pruning or approximation.
"""
import hashlib,inspect,json,os,platform,subprocess
from pathlib import Path
import numpy as np
from .native_route_learning import train_values
from .native_c3p4_audit import extract
from .native_text_bridge import TextRuntime

def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def canonical(v):
    return json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()

def hash_json(v):
    return hashlib.sha256(canonical(v)).hexdigest()

def identity(rt,prefixes,targets,tok,recipe,head,copy):
    env={**os.environ,**(rt.extra_env or {})}
    role=env.get('C3_A910_ROLE_PLAN')
    assert role and Path(role).is_file()
    # Do not silently use cached scores when native execution options change.
    native_env={k:v for k,v in env.items() if k.startswith(('C3_','OMP_','MKL_','OPENBLAS_','NPY_')) and k!='C3_A910_ROLE_PLAN'}
    libs={}
    for line in subprocess.check_output(['ldd',str(rt.exe)],text=True).splitlines():
        assert 'not found' not in line
        words=line.split()
        paths=[Path(v) for v in words if v.startswith('/') and Path(v).is_file()]
        for p in paths:libs[p.name]=digest(p)
    assert libs
    import numpy.core._multiarray_umath as numeric
    impl=Path(numeric.__file__)
    # NumPy 2 can expose a Python compatibility shim; use the actual extension.
    if impl.suffix=='.py':
        import numpy._core._multiarray_umath as numeric
        impl=Path(numeric.__file__)
    feat=getattr(numeric,'__cpu_features__',{})
    cpu={k:bool(v) for k,v in feat.items()}
    return dict(schema=1,plans=[digest(p) for p in rt.plans],role=digest(role),
        tokenizer=digest(tok),recipe=digest(recipe),head=digest(head),copy=digest(copy),
        executable=digest(rt.exe),linked_libraries=libs,env=native_env,
        platform=platform.machine(),numpy=np.__version__,numeric_extension=digest(impl),
        numeric_cpu_features=cpu,
        metric_code=hashlib.sha256(''.join(inspect.getsource(f) for f in (train_values,extract,TextRuntime.call)).encode()).hexdigest(),
        ordered_fixture=hash_json({'prefixes':[list(map(int,p)) for p in prefixes],
            'targets':[[int(i),int(k),int(y),float(w)] for i,k,y,w in targets]}),
        prefixes=len(prefixes),targets=len(targets))

def validate_arrays(ce,margin,n):
    assert ce.dtype==margin.dtype==np.dtype('float64')
    assert ce.shape==margin.shape==(n,)
    assert np.isfinite(ce).all() and np.isfinite(margin).all()

def write_entry(root,identity,ce,margin,label):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    key=hash_json(identity);n=identity['targets']
    validate_arrays(ce,margin,n)
    data=root/(key+'.npz');meta=root/(key+'.json')
    tmp=root/(key+'.tmp.npz')
    np.savez(tmp,ce=ce,margin=margin)
    os.replace(tmp,data)
    record=dict(key=key,identity=identity,data_sha256=digest(data),label=label,
        source_run=os.environ.get('GITHUB_RUN_ID','local'),source_commit=os.environ.get('GITHUB_SHA','local'),
        correct=int((margin>0).sum()))
    mt=root/(key+'.tmp.json');mt.write_bytes(canonical(record));os.replace(mt,meta)
    return record

def load_entry(root,identity):
    key=hash_json(identity);root=Path(root)
    meta=root/(key+'.json');data=root/(key+'.npz')
    if not meta.is_file() or not data.is_file():return None
    r=json.loads(meta.read_text())
    assert r['key']==key and r['identity']==identity and r['data_sha256']==digest(data)
    with np.load(data,allow_pickle=False) as z:
        assert set(z.files)=={'ce','margin'}
        ce=z['ce'];margin=z['margin']
    validate_arrays(ce,margin,identity['targets'])
    assert int((margin>0).sum())==r['correct']
    return ce,margin

def cached_metrics(rt,label,prefixes,targets,tok,recipe,head,copy,*,read_roots=(),write_root=None,fresh=False):
    keydata=identity(rt,prefixes,targets,tok,recipe,head,copy);key=hash_json(keydata)
    if not fresh:
        for root in read_roots:
            try:hit=load_entry(root,keydata)
            except (AssertionError,ValueError,OSError,KeyError) as e:
                print('GUARD_CACHE_INVALID',label,key,type(e).__name__,flush=True);continue
            if hit is not None:
                print('GUARD_CACHE_HIT',label,key,flush=True)
                return hit
    print('GUARD_CACHE_FRESH',label,key,flush=True)
    ce,ma=train_values(rt,label,prefixes,targets,tok,recipe,head,copy)
    validate_arrays(ce,ma,len(targets))
    if write_root is not None:
        record=write_entry(write_root,keydata,ce,ma,label)
        check=load_entry(write_root,keydata)
        assert np.array_equal(ce,check[0]) and np.array_equal(ma,check[1])
        print('GUARD_CACHE_SAVED',json.dumps(record,sort_keys=True),flush=True)
    return ce,ma

def cumulative_reserve(history):
    """Same max of min(positive margin/2, .02) as historical guard."""
    history=[np.asarray(m,dtype=np.float64) for m in history]
    assert history and all(m.shape==history[0].shape and np.isfinite(m).all() for m in history)
    return np.maximum.reduce([np.where(m>0,np.minimum(m*.5,.02),0.) for m in history])

def selftest():
    from tempfile import TemporaryDirectory
    a=np.array([.01,.04,-1.,.07]);b=np.array([.005,.06,.02,-.1])
    c=np.array([.3,.4,.5,.6],dtype=np.float64)
    with TemporaryDirectory() as d:
        key={'schema':1,'targets':4,'fixture':'test'}
        r=write_entry(d,key,c,a,'selftest')
        v=load_entry(d,key);assert np.array_equal(v[0],c) and np.array_equal(v[1],a)
        assert load_entry(d,{**key,'fixture':'other'}) is None
        p=Path(d)/(r['key']+'.npz');p.write_bytes(p.read_bytes()+b'x')
        try:load_entry(d,key)
        except AssertionError:pass
        else:raise AssertionError('corruption accepted')
    assert np.array_equal(cumulative_reserve([a,b]),np.array([.005,.02,.01,.02]))
    print('GUARD_CACHE_SELFTEST_PASS',flush=True)

if __name__=='__main__':selftest()
