"""A2.2: verify real C3P4 native CPU with compact interlayer route plan.
Compile isolated research executables; production sources and weights untouched.
All nonzero routes are diagnostic perturbations, not trained candidates."""
import hashlib,json,shutil,struct,subprocess
from pathlib import Path
import numpy as np
from .native_c3p4_audit import SOURCES,build_audit,extract
from .native_text_bridge import TextRuntime
from .native_route_source import replace_once,patch_base_routes

def route_bytes(routes,shift=0):
    a=np.asarray(routes)
    assert a.shape==(11,32) and np.issubdtype(a.dtype,np.integer) and np.all((a>=0)&(a<=3))
    v=a.astype(np.uint8).reshape(-1,4)
    p=(v[:,0]|v[:,1]<<2|v[:,2]<<4|v[:,3]<<6).tobytes()
    assert len(p)==88
    assert shift==0 or 2<=shift<=6
    return (struct.pack('<4sII',b'C3R1',11,32) if shift==0 else struct.pack('<4sBBBBI',b'C3R2',11,shift,0,0,32))+p

def build_routes(out,cached,training_fast=False,early_cache=False,trace_capture=False,role_contrast=False,independent_roles=False,early_role_proof=False):
    assert not early_role_proof or (early_cache and cached and training_fast and independent_roles and not trace_capture)
    assert not (role_contrast and independent_roles)
    assert not early_cache or cached
    assert not trace_capture or (cached and not early_cache)
    assert not ((role_contrast or independent_roles) and (early_cache or trace_capture)) or early_role_proof, 'A9 uses full native route, except isolated A112 parity proof'
    sources=SOURCES+('native_a9_role_contrast.c',) if role_contrast else SOURCES
    if independent_roles:sources+=('native_a910_independent_roles.c',)
    root=Path(__file__).resolve().parent
    scratch=out/('route_trace_src' if trace_capture else 'route_early_src' if early_cache else 'route_fast_src' if training_fast else 'route_cached_src' if cached else 'route_plain_src');scratch.mkdir()
    for path in root.glob('*.h'):shutil.copy2(path,scratch/path.name)
    for name in sources:shutil.copy2(root/name,scratch/name)
    try:
        patch_base_routes(scratch)
        if training_fast:
            p=scratch/'packed_kernel.c'
            replace_once(p,'int pack_codes(', '#include "native_train_index_cache.h"\nint pack_codes(')
            s=p.read_text()
            anchor='size_t groups=cols/8,k=1u<<bits;'
            assert s.count(anchor)==2
            s=s.replace(anchor,anchor+'\n    const uint8_t *decoded=train_index_get(p,n,rows*groups,bits);')
            anchor='code_at(p,n,r*groups+g,bits)'
            assert s.count(anchor)==2
            s=s.replace(anchor,'(decoded?decoded[r*groups+g]:code_at(p,n,r*groups+g,bits))')
            assert s.count(' num_threads(2)')==2
            p.write_text(s.replace(' num_threads(2)',''))
        if early_cache:
            from .native_early_cache_build import patch_early
            patch_early(scratch)
        if trace_capture:
            from .native_trace_capture_build import patch_trace
            patch_trace(scratch)
        exe=out/('native_route_trace' if trace_capture else 'native_route_early' if early_cache else 'native_route_fast' if training_fast else 'native_route_cached' if cached else 'native_route_plain')
        flags=['-DC3_PREFIX_CACHE','-DC3_FULL_CACHE'] if cached else []
        if role_contrast:
            flags.append('-DCALIBRI_A9_ROLE_CONTRAST')
            exe=exe.with_name(exe.name+'_a9')
        if independent_roles:
            flags.append('-DCALIBRI_A910_INDEPENDENT_ROLES')
            exe=exe.with_name(exe.name+'_a910')
        subprocess.run(['cc','-O3','-march=native','-ffp-contract=off','-fopenmp','-DC3_BATCH','-DC3_CONTEXT=256',*flags,'-I',str(scratch),*[str(scratch/n) for n in sources],'-lm','-lpcre2-8','-lz','-o',str(exe)],check=True)
        return exe
    finally:shutil.rmtree(scratch)

def compare(a,b):
    assert len(a)==len(b)
    return {'max_logits_abs':max(float(np.max(np.abs(x[1]-y[1]))) for x,y in zip(a,b)),
            'max_hidden_abs':max(float(np.max(np.abs(x[0]-y[0]))) for x,y in zip(a,b)),
            'max_context_abs':max(float(np.max(np.abs(x[2]-y[2]))) for x,y in zip(a,b)),
            'top1_equal':all(np.array_equal(x[1].argmax(-1),y[1].argmax(-1)) for x,y in zip(a,b)),
            'bitwise_equal':all(all(np.array_equal(u,v) for u,v in zip(x,y)) for x,y in zip(a,b))}

def run_route_audit(plans,recipe,tokenizer,head,copy,prefixes,out,denom):
    out=out.resolve()
    hashes={p:hashlib.sha256(p.read_bytes()).hexdigest() for p in (*plans,recipe,tokenizer,head,copy)}
    original=plans[2].read_bytes()
    assert len(original)==4*(2*32*320+24)
    z=np.zeros((11,32),dtype=np.uint8);a=z.copy()
    # At least one changed route in every transition; all three nonzero modes.
    for layer in range(11):
        for j in range(3):a[layer,(layer*3+j)%32]=j+1
    zero=out/'GT_ZERO_ROUTES.bin';zero.write_bytes(original+route_bytes(z))
    altered=out/'GT_DIAGNOSTIC_ROUTES.bin';altered.write_bytes(original+route_bytes(a))
    assert zero.stat().st_size==altered.stat().st_size==len(original)+100
    original_exe=build_audit(out)
    cached=build_routes(out,True);plain=build_routes(out,False)
    # Consecutive TRAIN prefixes exercise cache reuse, spread samples add diversity.
    n=len(prefixes);ix=list(dict.fromkeys(list(range(min(12,n)))+[i*(n-1)//11 for i in range(12)]))
    ps=[prefixes[i] for i in ix]
    def get(exe,gt,label):
        return extract(TextRuntime(exe,[*plans[:2],gt,*plans[3:]],out),label,ps,tokenizer,recipe,head,'context_scores',copy)
    parent=get(original_exe,plans[2],'a2_parent')
    legacy=get(cached,plans[2],'a2_legacy')
    zeros=get(cached,zero,'a2_zero')
    modified=get(cached,altered,'a2_changed_cached')
    full=get(plain,altered,'a2_changed_plain')
    old=compare(parent,legacy);zero_check=compare(parent,zeros)
    cache_check=compare(modified,full);change=compare(parent,modified)
    # Reject malformed physical plan rather than silently fall back.
    bad=out/'GT_BAD_ROUTES.bin';bad.write_bytes(original+route_bytes(a)[:-1])
    rejected=False
    try:get(cached,bad,'a2_bad')
    except subprocess.CalledProcessError:rejected=True
    finally:
        bad.unlink()
        for p in (out/'a2_bad_req.bin',out/'a2_bad_res.bin'):
            if p.exists():p.unlink()
    size=sum(p.stat().st_size for p in plans)+100+recipe.stat().st_size+tokenizer.stat().st_size+head.stat().st_size+copy.stat().st_size+cached.stat().st_size
    bpp=8*size/denom
    gates={'legacy_bitwise':old['bitwise_equal'],'zero_bitwise':zero_check['bitwise_equal'],
           'cached_plain_top1':cache_check['top1_equal'],
           'cached_plain_numeric':max(cache_check[k] for k in ('max_logits_abs','max_hidden_abs','max_context_abs'))<.002,
           'routes_affect_scores':change['max_logits_abs']>1e-5,
           'malformed_rejected':rejected,'bpp':bpp<=.7,
           'immutable_inputs':all(hashlib.sha256(p.read_bytes()).hexdigest()==h for p,h in hashes.items())}
    report={'stage':'A2.2','prefixes':len(ps),'both_slots':True,'route_count':352,'changed_routes':int((a!=0).sum()),
            'transitions':11,'route_bytes':100,'legacy':old,'zero':zero_check,'cache':cache_check,'diagnostic_change':change,
            'bpp':bpp,'gates':gates,'research_gate_pass':all(gates.values()),'candidate_accepted':False,
            'limitations':'Fixed diagnostic routes only, no learning or J7. Cache starts empty for each immutable plan.'}
    (out/'A22_ROUTE_REPORT.json').write_text(json.dumps(report,indent=2))
    print('A22_ROUTE_REPORT',json.dumps(report),flush=True)
    assert report['research_gate_pass'],report
