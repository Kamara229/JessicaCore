"""Resumable native guard: one immutable, JSON-serializable batch at a time.
Use portable F55, six pinned historical archives, physical trial patch.
Persist each output and patch to the research branch before the next batch.
"""
import argparse, hashlib, io, json, os, struct, subprocess, time, zipfile
from pathlib import Path
import numpy as np
from portable_risl_state import restore, F55
STAGES=('a1015','b54','f54','h54','b55','f55')
EXPECTED={
'a1015':('8b782446cf4849c3d6240eee58de78edf347df4399f606bc344944b5f1460a27','29e0e9a93646f5df959abca410bbbe6023f818a544f207b28ed20cb0760f24b3'),
'b54':('99d30aaf618e25985531dd0296cd5a99bd9eac298cecff8f1bed9f30669a88df','711156b1835fdfdd8a01f9bf1ea599c5ee781787c36904ad0173b5c0a2823aec'),
'f54':('a5803391972fe21d5c4fb4785b42c7d308fec0f9d29bc9939989d2c0f3fe7360','59b5e5c527df542c64e90e297a51977750ec402105582c1a0a37aa64a93b8007'),
'h54':('6acc90e3c412299b642dbda94c5e289ae64a31d9de4f769cc64bd6eee5f354d4','5a9854a8ac39e35e2ee74cfaf7d873f02582053eb514b20fa5f53b5383c27856'),
'b55':('1eff5b2e977b9916111c7cff6f4ee64b36feb579cf7096028cb6ff0972b5d0a7','466deef69eebe5a828b1fec1fd7d4f5a681f78b937e12882c5f117523abaa409'),
'f55':('ef1b4adec41861f4ea6cb53b1df4cd466ad1b290c11741328b528f739022816f','7112b83af0432cdf6ca2a1803e429413e6774e8ba4875562e19ccd67f26f61a7')}
RESERVE=('5aaab042918680d1ea4b5078c226c6c5f7b0925115f29ad8065a9c7c600a1ddc','a97aed7a3d712d16ccfbd1a2c41395e8e5c26304d1f4c0434940f49d29cbcda3')
LABELS=('legacy','school')
def sha(x): return hashlib.sha256(x).hexdigest()
def verify(root,m):
    assert all(sha((root/p).read_bytes())==h for p,h in m['sha256'].items())
    assert m['sha256']['BANK.c3pk']==F55 and not m['dev_scored'] and not m['exam_accessed']
def history(root):
    allm=[[],[]]; last=[None,None]
    for stage in STAGES:
        with zipfile.ZipFile(root/f'guard-{stage}.zip') as z:
            entries={sha(z.read(n)):z.read(n) for n in z.namelist() if n.endswith('.npz')}
            assert set(entries)==set(EXPECTED[stage])
            for k,n in enumerate((1232,3784)):
                with np.load(io.BytesIO(entries[EXPECTED[stage][k]]),allow_pickle=False) as a:
                    ce=a['ce']; ma=a['margin']; assert ce.shape==ma.shape==(n,) and np.isfinite(ce).all() and np.isfinite(ma).all()
                    allm[k].append(ma); last[k]=(ce,ma)
    out=[]
    for k in range(2):
        stack=np.stack(allm[k]); protected=(stack>0).any(0)
        reserve=np.max(np.where(stack>0,np.minimum(.5*stack,.02),0.),axis=0)
        assert sha(reserve.astype('<f8').tobytes())==RESERVE[k]
        ce,ma=last[k]; assert np.all(ma[protected]>=reserve[protected])
        out.append((ce,ma,reserve,protected))
    assert sum(int(x[3].sum()) for x in out)==2240
    return out

def order(fixtures,ledger):
    rows=[]
    for k,l in enumerate(LABELS):
        g=fixtures[l]; slack=np.full(len(g['prefixes']),np.inf)
        _,ma,reserve,protected=ledger[k]
        for j,(i,s,y,w) in enumerate(g['targets']):
            if protected[j]: slack[i]=min(slack[i],ma[j]-reserve[j])
        rows.extend((k,i,float(v)) for i,v in enumerate(slack))
    rows.sort(key=lambda x:(x[2],x[0],x[1])); first=rows[:48]
    tail=sorted(rows[48:],key=lambda x:(fixtures[LABELS[x[0]]]['prefixes'][x[1]],x[0],x[1]))
    return [(k,i) for k,i,v in first+tail]

def native(root,m,exe,bank,prefixes,targets,out):
    req=out/'request.bin'; res=out/'response.bin'; res.unlink(missing_ok=True)
    with req.open('wb') as f:
        f.write(struct.pack('<I',len(prefixes)))
        for p in prefixes: f.write(struct.pack('<'+'I'*(len(p)+1),len(p),*p))
    env={**os.environ,'C3_A910_ROLE_PLAN':str(root/'ROLE'),'OMP_NUM_THREADS':'2','OMP_DYNAMIC':'FALSE','OPENBLAS_NUM_THREADS':'2','MKL_NUM_THREADS':'2'}
    start=time.perf_counter()
    run=subprocess.run([str(exe),str(bank),*[str(root/n) for n in m['plan_names'][1:]],str(root/'TOKENIZER'),str(root/'RECIPE'),str(root/'HEAD'),'context_scores',str(req),str(res),str(root/'CONTEXT')],env=env,check=True,capture_output=True,text=True,timeout=180)
    elapsed=time.perf_counter()-start; stats=json.loads(run.stdout.split('NATIVE_TEXT ',1)[1]); assert stats['core_forwards']==len(prefixes) and stats['model_loads']==stats['tokenizer_loads']==1
    widths=[640+2*53248+320*len(p) for p in prefixes]; assert res.stat().st_size==4+4*sum(widths)
    with res.open('rb') as f: assert struct.unpack('<I',f.read(4))[0]==len(prefixes)
    data=np.memmap(res,dtype='<f4',mode='r',offset=4); offsets=np.r_[0,np.cumsum(widths,dtype=np.int64)]; ce=[]; margin=[]
    for _,_,i,s,y,w in targets:
        off=int(offsets[i])+640+s*53248; v=data[off:off+53248]; assert np.isfinite(v).all(); gold=float(v[y]); rival=max(float(v[:y].max()) if y else -np.inf,float(v[y+1:].max()) if y+1<len(v) else -np.inf)
        ce.append(float(np.logaddexp.reduce(v.astype(np.float64)))-gold); margin.append(gold-rival)
    del v,data; req.unlink(); res.unlink()
    return np.array(ce),np.array(margin),elapsed

def main():
    p=argparse.ArgumentParser(); p.add_argument('root',type=Path); p.add_argument('archives',type=Path); p.add_argument('out',type=Path); p.add_argument('batch',type=int); p.add_argument('--patch',type=Path); p.add_argument('--size',type=int,default=48); a=p.parse_args()
    root=a.root.resolve(); out=a.out.resolve(); out.mkdir(parents=True,exist_ok=True); m=json.loads((root/'manifest.json').read_text()); verify(root,m); ledger=history(a.archives); fixtures=json.loads((root/'fixtures.json').read_text())
    rows=order(fixtures,ledger); assert len(rows)==len(set(rows))==3428 and a.batch>=0 and 1<=a.size<=48
    keys=rows[a.batch*a.size:(a.batch+1)*a.size]; assert keys; lookup={key:i for i,key in enumerate(keys)}; prefixes=[fixtures[LABELS[k]]['prefixes'][i] for k,i in keys]; targets=[]
    for k,l in enumerate(LABELS):
        targets.extend((k,j,lookup[k,i],s,y,w) for j,(i,s,y,w) in enumerate(fixtures[l]['targets']) if (k,i) in lookup)
    assert targets; parent=root/'BANK.c3pk'; trial=parent
    if a.patch:
        trial=out/'trial.c3pk'; trial.write_bytes(restore(parent.read_bytes(),json.loads(a.patch.read_text())))
    exe=out/'native'; subprocess.run(['cc',*m['flags'],'-I',str(root/'src'),*[str(root/'src'/n) for n in m['sources']],'-lm','-lpcre2-8','-lz','-o',str(exe)],check=True,timeout=90)
    pc,pm,pt=native(root,m,exe,parent,prefixes,targets,out)
    archive=np.array([ledger[k][1][j] for k,j,*_ in targets]); assert np.array_equal(pm,archive),'fresh parent margin differs from pinned archive; investigate environment before resume'
    tc,tm,tt=native(root,m,exe,trial,prefixes,targets,out) if a.patch else (pc.copy(),pm.copy(),0.)
    result=[]
    for t,pce,pma,ce,ma in zip(targets,pc,pm,tc,tm):
        k,j,*_=t; reserve=float(ledger[k][2][j]); protect=bool(ledger[k][3][j]); assert not protect or pma>=reserve
        result.append({'group':LABELS[k],'index':j,'parent_ce':float(pce),'parent_margin':float(pma),'ce':float(ce),'margin':float(ma),'reserve':reserve,'protected':protect})
    verify(root,m); doc={'schema':1,'stage':'native_guard_batch','parent_sha':F55,'trial_sha':sha(trial.read_bytes()),'batch':a.batch,'size':a.size,'keys':keys,'order_sha':sha(json.dumps(rows,separators=(',',':')).encode()),'executable_sha':sha(exe.read_bytes()),'parent_seconds':pt,'trial_seconds':tt,'rows':result,'protected':sum(r['protected'] for r in result),'lost':sum(r['protected'] and r['margin']<=0 for r in result),'reserve_fail':sum(r['protected'] and r['margin']<r['reserve'] for r in result),'candidate_accepted':False,'dev_scored':False,'exam_accessed':False}
    target=out/f'batch_{a.batch:03d}.json'; tmp=target.with_suffix('.tmp'); tmp.write_text(json.dumps(doc,separators=(',',':'),allow_nan=False)+'\n'); tmp.replace(target); print(json.dumps({k:v for k,v in doc.items() if k not in ('rows','keys')},indent=2))
if __name__=='__main__':main()
