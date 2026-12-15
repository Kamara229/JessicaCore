"""Standalone full native F55 benchmark. Requires NumPy and C toolchain only.
The source is the patched native route source, with identical compiler flags.
No training, no evaluation-set access, no changes to input weights."""
import hashlib,json,os,struct,subprocess,time,platform
from pathlib import Path
import numpy as np

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def main():
    root=Path(__file__).resolve().parent
    m=json.loads((root/'manifest.json').read_text())
    assert all(sha(root/p)==h for p,h in m['sha256'].items())
    assert not m['dev_scored'] and not m['exam_accessed']
    out=root/'benchmark';out.mkdir(exist_ok=True)
    exe=out/'native_route_cached_a910'
    cmd=['cc',*m['flags'],'-I',str(root/'src'),*[str(root/'src'/n) for n in m['sources']],'-lm','-lpcre2-8','-lz','-o',str(exe)]
    start=time.perf_counter();subprocess.run(cmd,check=True)
    build_seconds=time.perf_counter()-start
    groups=json.loads((root/'fixtures.json').read_text())
    env={**os.environ,'C3_A910_ROLE_PLAN':str(root/'ROLE'),'OMP_NUM_THREADS':'2','OMP_DYNAMIC':'FALSE','OPENBLAS_NUM_THREADS':'2','MKL_NUM_THREADS':'2'}
    report={'stage':m['stage'],'platform':platform.platform(),'compiler':subprocess.check_output(['cc','--version'],text=True).splitlines()[0],'executable_sha':sha(exe),'executable_bytes':exe.stat().st_size,'compile_seconds':build_seconds,'groups':{},'source_commit':m['source_commit']}
    for label in ('legacy','school'):
        g=groups[label];ps=g['prefixes'];ss=g['targets'];expected=m['expected'][label]
        assert len(ps)==expected['prefixes'] and len(ss)==expected['targets']
        req=out/(label+'_req.bin');res=out/(label+'_res.bin')
        with req.open('wb') as f:
            f.write(struct.pack('<I',len(ps)))
            for p in ps:f.write(struct.pack('<'+'I'*(len(p)+1),len(p),*p))
        start=time.perf_counter()
        proc=subprocess.run([str(exe),*[str(root/n) for n in m['plan_names']],str(root/'TOKENIZER'),str(root/'RECIPE'),str(root/'HEAD'),'context_scores',str(req),str(res),str(root/'CONTEXT')],check=True,capture_output=True,text=True,env=env)
        secs=time.perf_counter()-start
        stats=json.loads(proc.stdout.split('NATIVE_TEXT ',1)[1])
        assert stats['core_forwards']==len(ps)
        assert stats['model_loads']==stats['tokenizer_loads']==1
        with res.open('rb') as f:assert struct.unpack('<I',f.read(4))[0]==len(ps)
        widths=[640+2*53248+320*len(p) for p in ps]
        assert res.stat().st_size==4+4*sum(widths)
        # Read unchanged complete logits for all prefixes; no vocabulary
        # pruning and no sample reduction. Memory mapping is only file IO.
        data=np.memmap(res,dtype='<f4',mode='r',offset=4)
        offsets=np.r_[0,np.cumsum(widths,dtype=np.int64)]
        ce=[];margins=[]
        for i,k,y,w in ss:
            off=int(offsets[i])+640+k*53248
            v=data[off:off+53248]
            gold=float(v[y]);rival=max(float(v[:y].max()) if y else -np.inf,float(v[y+1:].max()) if y+1<len(v) else -np.inf)
            ce.append(float(np.logaddexp.reduce(v.astype(np.float64)))-gold);margins.append(gold-rival)
        del v,data
        ce=np.array(ce);margins=np.array(margins);w=np.asarray([s[3] for s in ss])
        result={'seconds_native':secs,'prefixes_per_second':len(ps)/secs,'correct':int((margins>0).sum()),'weighted_ce':float(np.average(ce,weights=w)),'expected':expected,'native_stats':stats,'targets':len(ss),'prefixes':len(ps)}
        result['matches_reference_counts_and_ce']=result['correct']==expected['correct'] and abs(result['weighted_ce']-expected['ce'])<.00001
        np.savez(out/(label+'_metrics.npz'),ce=ce,margin=margins)
        res.unlink();req.unlink()
        report['groups'][label]=result
        (out/'REPORT.json').write_text(json.dumps(report,indent=2))
        print('PORTABLE55_RESULT',label,json.dumps(result),flush=True)
    assert all(sha(root/p)==h for p,h in m['sha256'].items())
    report['immutable']=True
    report['full_reference_match']=all(r['matches_reference_counts_and_ce'] for r in report['groups'].values())
    (out/'REPORT.json').write_text(json.dumps(report,indent=2))
    print('PORTABLE55_SUMMARY',json.dumps(report),flush=True)
    assert report['full_reference_match']

if __name__=='__main__':main()
