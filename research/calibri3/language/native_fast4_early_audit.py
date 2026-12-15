"""FAST-4: exact pre-NRA reuse on accepted cumulative A3.1 weights.
No candidate training; benchmark both original and learned NRA graph with the
same pre-NRA cache. Temporary large scratch files never enter artifacts."""
import json,struct,tempfile,shutil,time
from pathlib import Path
from .native_route_learning import load_accepted,sha
from .native_route_audit import build_routes,compare
from .native_c3p4_audit import extract
from .native_text_bridge import TextRuntime
from .native_early_cache_key import key,seal,verify,expected_size,digest

def run_fast4(plans,recipe,tokenizer,head,copy,prefixes,a14,a24,a31,out):
    out=out.resolve()
    plans,prior,manifest=load_accepted(plans,head,copy,a14)
    assert manifest['accepted_version']=='A3.1'
    ra=manifest['route_artifact'];na=manifest['nra_artifact']
    prev=json.loads((a24/ra['report']).read_text());nra=json.loads((a31/na['report']).read_text())
    gt=a24/ra['file'];graph=a31/na['file']
    assert prev['stage']=='A2.4' and all(prev['gates'].values())
    assert nra['stage']=='A3.1' and nra['research_promotion_eligible'] and all(nra['gates'].values())
    assert sha(gt)==ra['sha256']==prev['gt_sha']==nra['parent_gt_sha']
    assert sha(plans[0])==nra['parent_bank_sha']
    assert sha(plans[5])==nra['parent_graph_sha']==na['parent_sha256']
    assert sha(graph)==nra['graph_sha']==na['sha256']
    assert gt.read_bytes()[:-100]==plans[2].read_bytes()
    old=[*plans[:2],gt,*plans[3:]]
    current=[*old[:5],graph,*old[6:]]
    hashes={p:sha(p) for p in (*old,graph,recipe,tokenizer,head,copy)}
    for src,name in ((current[0],'ACCEPTED_A14_BANK.c3pk'),(gt,'ACCEPTED_A24_GT.bin'),(graph,'ACCEPTED_A31_NRA.bin')):
        shutil.copyfile(src,out/name);assert sha(out/name)==sha(src)
    normal=build_routes(out,True);exe=build_routes(out,True,early_cache=True)
    ps=prefixes[:24]
    a=extract(TextRuntime(normal,current,out),'f4_normal',ps,tokenizer,recipe,head,'context_scores',copy)
    b=extract(TextRuntime(exe,current,out),'f4_unmodified',ps,tokenizer,recipe,head,'context_scores',copy)
    build_parity=compare(a,b);assert build_parity['bitwise_equal']
    # Large scratch files stored outside artifact output; OS may retain pages
    # in RAM, no assumed tmpfs capacity or inference memory budget change.
    start=time.perf_counter()
    with tempfile.TemporaryDirectory(prefix='c3_fast4_') as tmp:
        tmp=Path(tmp);cache=tmp/'early.bin';req=tmp/'prefixes.bin';res=tmp/'scores.bin'
        with req.open('wb') as f:
            f.write(struct.pack('<I',len(prefixes)))
            for ids in prefixes:f.write(struct.pack('<'+'I'*(len(ids)+1),len(ids),*ids))
        k=key(exe,old,recipe,tokenizer,prefixes)
        assert k==key(exe,current,recipe,tokenizer,prefixes)
        def run(label,pl,mode=None):
            env={} if mode is None else {'C3_EARLY_'+mode:str(cache)}
            if mode=='READ':assert verify(cache,key(exe,pl,recipe,tokenizer,prefixes),prefixes)
            stats=TextRuntime(exe,pl,out,env).call(label,tokenizer,recipe,head,'context_scores',req,res,copy)
            assert stats['core_forwards']==len(prefixes)
            if mode=='READ':assert stats['early_replayed']==len(prefixes) and stats['prefix_cache']['computed']==0
            assert res.stat().st_size==4+4*sum(640+2*53248+320*len(p) for p in prefixes)
            h=digest(res);res.unlink()
            return h,stats
        h0,capture=run('fast4_capture_old',old,'WRITE')
        meta=seal(cache,k,prefixes)
        h1,fresh=run('fast4_fresh_A31',current)
        h2,replay=run('fast4_replay_A31',current,'READ')
        h3,old_replay=run('fast4_replay_old',old,'READ')
        assert h0==h3 and h1==h2
        report={'stage':'FAST-4','accepted_parent':'A3.1','prefixes':len(prefixes),'both_slots':True,
                'cache_bytes':meta['size'],'cache_sha':meta['sha256'],'build_parity':build_parity,
                'full_exact_old':h0==h3,'full_exact_A31':h1==h2,
                'capture':capture,'fresh':fresh,'replay':replay,'old_replay':old_replay,
                'speedup_per_reuse':fresh['seconds']/replay['seconds'],
                'wall_seconds':time.perf_counter()-start,'immutable_inputs':all(sha(p)==h for p,h in hashes.items()),
                'limitations':'Training-only temporary FP32 activations; no model promotion or J7. File page cache/RAM residency not measured.'}
    assert report['immutable_inputs']
    (out/'FAST4_EARLY_CACHE_REPORT.json').write_text(json.dumps(report,indent=2))
    print('FAST4_EARLY_CACHE_REPORT',json.dumps(report),flush=True)
