"""Recover the 30-prompt RISL L8 expert-input preflight from the portable F55 export.
Usage: python portable_risl_codebook_capture.py PORTABLE_F55_DIRECTORY OUTPUT_DIRECTORY
Requires cc/OpenMP/pcre2/zlib/numpy. No tokenizer Python dependencies or training.
"""
import argparse,hashlib,json,os,shutil,struct,subprocess,time
from pathlib import Path
import numpy as np
IDS=[76,85,94,104,232,241,250,260,380,389,398,408,418,427,454,463,472,482,628,638,1242,1250,1258,1267,1308,1317,1326,1336,1760,1769]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def replace(s,a,b,n=1):
    assert s.count(a)==n,a
    return s.replace(a,b,1)
def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('root',type=Path);parser.add_argument('out',type=Path);args=parser.parse_args()
    root=args.root.resolve();out=args.out.resolve();assert root!=out and root not in out.parents;out.mkdir(parents=True,exist_ok=True)
    m=json.loads((root/'manifest.json').read_text());assert m['stage']=='A11.55-portable' and not m['dev_scored'] and not m['exam_accessed']
    assert all(sha(root/n)==v for n,v in m['sha256'].items())
    assert sha(root/'BANK.c3pk')=='efd4ab9c67d339fce5b7d1957dcecb0492dbeaf8b0d3049ac9ed9554662bdbdd'
    f=json.loads((root/'fixtures.json').read_text())['school'];ps=[f['prefixes'][i] for i in IDS]
    req=out/'request.bin';req.write_bytes(struct.pack('<I',len(ps))+b''.join(struct.pack('<'+'I'*(len(p)+1),len(p),*p) for p in ps))
    src=out/'src';shutil.copytree(root/'src',src,dirs_exist_ok=True);p=src/'native_architecture.c';s=p.read_text()
    s=replace(s,'        if(l==11&&late){','''        if(l==7&&getenv("RISL_CAPTURE")){
            float capture[H+6*FF];
            if(core_layer_trace(&r->bank,&r->core.layer[l],h,t,r->core.epsilon,r->core.theta,capture))goto done;
            FILE *g=fopen(getenv("RISL_GATE_CAPTURE"),"ab");if(!g)goto done;
            int err=fwrite(capture+H,sizeof(float),6*FF,g)!=6*FF;
            if(fclose(g)||err)goto done;
            FILE *f=fopen(getenv("RISL_CAPTURE"),"ab");if(!f)goto done;
            err=fwrite(h+(t-1)*H,sizeof(float),H,f)!=H || fwrite(carry+(t-1)*GT_RANK,sizeof(float),GT_RANK,f)!=GT_RANK;
            if(fclose(f)||err)goto done;
        }else if(l==11&&late){''');p.write_text(s)
    p=src/'native_core.c';s=p.read_text().replace('#include <math.h>','#include <math.h>\n#include <stdio.h>')
    anchor='    /* h still holds residual; use bounded extra temporary for e/f. */'
    s=replace(s,anchor,'''    FILE *risl=NULL;
    if(trace&&getenv("RISL_CAPTURE")){
        risl=fopen(getenv("RISL_CAPTURE"),"ab");if(!risl)goto done;
        if(fwrite(a+(t-1)*H,sizeof(float),H,risl)!=H || fwrite(bb+(t-1)*H,sizeof(float),H,risl)!=H || fwrite(c+(t-1)*H,sizeof(float),H,risl)!=H || fwrite(de+(t-1)*H,sizeof(float),H,risl)!=H){fclose(risl);goto done;}
    }
'''+anchor,2)
    anchor='    for(size_t i=0;i<n;i++)de[i]+=tmp[i];';s=replace(s,anchor,'''    if(risl&&fwrite(tmp+(t-1)*H,sizeof(float),H,risl)!=H){fclose(risl);free(tmp);goto done;}
'''+anchor,2)
    anchor='    for(size_t i=0;i<n;i++)h[i]+=((0.25f*(a[i]+tmp[i])+0.25f*bb[i])+0.125f*c[i])+0.0625f*de[i];';s=replace(s,anchor,'''    if(risl){int err=fwrite(tmp+(t-1)*H,sizeof(float),H,risl)!=H;if(fclose(risl)||err){free(tmp);goto done;}}
'''+anchor,2);p.write_text(s)
    exe=out/'native_capture';cached=out/'native_cached'
    def build(exe,source,flags):subprocess.run(['cc',*flags,'-I',str(source),*[str(source/n) for n in m['sources']],'-lm','-lpcre2-8','-lz','-o',str(exe)],check=True,timeout=90)
    build(exe,src,[v for v in m['flags'] if v not in ('-DC3_PREFIX_CACHE','-DC3_FULL_CACHE')]);build(cached,root/'src',m['flags'])
    cap=out/'CAPTURE.tmp';gates=out/'GATES.tmp';scores=out/'SCORES.tmp';baseline=out/'BASELINE.tmp'
    for p in (cap,gates,scores,baseline):p.unlink(missing_ok=True)
    env={**os.environ,'C3_A910_ROLE_PLAN':str(root/'ROLE'),'OMP_NUM_THREADS':'2','OMP_DYNAMIC':'FALSE'}
    for k in ('C3_A1153_TRACE','RISL_CAPTURE','RISL_GATE_CAPTURE'):env.pop(k,None)
    def run(e,dest,extra):
        t=time.perf_counter();subprocess.run([str(e),*[str(root/p) for p in m['plan_names']],str(root/'TOKENIZER'),str(root/'RECIPE'),str(root/'HEAD'),'context_scores',str(req),str(dest),str(root/'CONTEXT')],env={**env,**extra},check=True,timeout=150,capture_output=True,text=True);return time.perf_counter()-t
    sec=run(exe,scores,{'RISL_CAPTURE':str(cap),'RISL_GATE_CAPTURE':str(gates)});base_sec=run(cached,baseline,{})
    assert gates.stat().st_size==30*6*1536*4 and cap.stat().st_size==30*(6*320+352)*4
    assert np.isfinite(np.fromfile(gates,'<f4')).all() and np.isfinite(np.fromfile(cap,'<f4')).all()
    assert sha(scores)==sha(baseline),'capture changed native outputs'
    assert all(sha(root/n)==v for n,v in m['sha256'].items())
    for p,n in [(cap,'CAPTURE.bin'),(gates,'GATES.bin'),(scores,'CAPTURE_SCORES.bin'),(baseline,'BASELINE.bin')]:p.replace(out/n)
    r={'stage':'RISL-L8-codebook-input-capture','parent_sha':sha(root/'BANK.c3pk'),'rows':30,'prefix_ids':IDS,'gate_sha256':sha(out/'GATES.bin'),'capture_sha256':sha(out/'CAPTURE.bin'),'scores_sha256':sha(out/'BASELINE.bin'),'native_seconds':sec,'reference_seconds':base_sec,'bitwise_native_parity':True,'training_performed':False,'candidate_accepted':False,'dev_scored':False,'exam_accessed':False}
    p=out/'CAPTURE_REPORT.tmp';p.write_text(json.dumps(r,indent=2));p.replace(out/'CAPTURE_REPORT.json');print(json.dumps(r,indent=2))
if __name__=='__main__':main()
