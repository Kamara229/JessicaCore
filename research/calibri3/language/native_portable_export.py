"""Create self-contained A6.1-bank inference snapshot with portable C sources.
No training dependencies. All inherited plan hashes must match accepted reports."""
import argparse,hashlib,json,shutil,struct,subprocess,tempfile,time,os
from pathlib import Path
from .native_route_source import stage_sources,SOURCES

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def verify(exe,out):
    modes=('sequential','parallel')
    plans=['BANK.c3pk','CORE_PLAN.bin','GT_PLAN.bin','ADAPTER_PLAN.bin','LEGACY_PLAN.bin','NRA_GRAPH_PLAN.bin','NRA_JOINT_PLAN.bin','NRA_BALANCE.bin']
    results={}
    with tempfile.TemporaryDirectory() as td:
        req=Path(td)/'req';res=Path(td)/'res'
        for mode in modes:
            rows=json.loads((out/(mode+'_candidate.json')).read_text())
            assert len(rows)==244
            with req.open('wb') as f:
                f.write(struct.pack('<I',len(rows)))
                for r in rows:
                    b=r['q'].encode();f.write(struct.pack('<III',len(b),len(r['ids']),int(mode=='parallel'))+b)
            t=time.perf_counter()
            cmd=[exe,*[out/n for n in plans],out/'TOKENIZER.c3tk',out/'VOCAB_RECIPE.bin',out/'HEAD.bin','text',req,res,out/'CONTEXT.bin']
            proc=subprocess.run([str(x) for x in cmd],check=True,capture_output=True,text=True,env={**os.environ,'OMP_NUM_THREADS':'2','OMP_DYNAMIC':'FALSE'})
            stat=json.loads(proc.stdout.split('NATIVE_TEXT ',1)[1]);stat['seconds']=time.perf_counter()-t
            missed=[]
            with res.open('rb') as f:
                assert struct.unpack('<I',f.read(4))[0]==len(rows)
                for r in rows:
                    n,=struct.unpack('<I',f.read(4));f.read(n*4)
                    n,calls,size=struct.unpack('<III',f.read(12));ids=list(struct.unpack('<'+'I'*n,f.read(n*4)));ans=f.read(size).decode().strip()
                    if ids!=r['ids'] or calls!=r['calls'] or ans!=r['answer']:missed.append(r['id'])
                assert not f.read(1)
            results[mode]={'rows':len(rows),'mismatches':missed,'stats':stat}
    return results

def run(inputs,out):
    out=out.resolve();out.mkdir(parents=True,exist_ok=False)
    a=inputs/'a61';parent=inputs/'parent'/'continued'/'proposal_19_0';legacy=inputs/'prior';c4=inputs/'c3p4'
    report=json.loads((a/'A61_FAST7_JOINT_REPORT.json').read_text())
    original=json.loads((c4/'CONTEXT_RESIDUAL_REPORT.json').read_text())
    assert report['stage']=='A6.1-FAST7' and {k for k,v in report['gates'].items() if not v}=={'physical_head_change'}
    expected={'BANK.c3pk':report['bank_sha'],'GT_PLAN.bin':report['gt_sha'],'NRA_GRAPH_PLAN.bin':report['graph_sha'],
              'HEAD.bin':report['head_sha'],'CONTEXT.bin':original['copy_sha']}
    assert report['bank_sha']=='14f1b3873c27484c9b6ce6f883b554d07bfc53a766f93f703f74a665189d4d2c'
    for i,n in ((1,'CORE_PLAN.bin'),(3,'ADAPTER_PLAN.bin'),(4,'LEGACY_PLAN.bin'),(6,'NRA_JOINT_PLAN.bin'),(7,'NRA_BALANCE.bin')):expected[n]=original['plan_shas'][i]
    expected['TOKENIZER.c3tk']='8b5e08afc25b01567e31ae74bd8708d8e51d4cf7e4e2f5e38d33e2bdc6da1e49'
    expected['VOCAB_RECIPE.bin']='cf1a626891996fe4376c6eedeca45769e7d8b9619910e8f8057573366b8c6783'
    source={'BANK.c3pk':a/'A61_BANK.c3pk','CORE_PLAN.bin':legacy/'CORE_PLAN.bin','GT_PLAN.bin':a/'ACCEPTED_A41_GT.bin',
            'ADAPTER_PLAN.bin':parent/'ADAPTER_CANDIDATE.bin','LEGACY_PLAN.bin':legacy/'LEGACY_PLAN.bin','NRA_GRAPH_PLAN.bin':a/'ACCEPTED_A31_NRA.bin',
            'NRA_JOINT_PLAN.bin':parent/'NRA_JOINT_CANDIDATE.bin','NRA_BALANCE.bin':parent/'NRA_BALANCE_CANDIDATE.bin',
            'TOKENIZER.c3tk':inputs/'tokenizer'/'TOKENIZER_expanded.c3tk','VOCAB_RECIPE.bin':inputs/'vocab'/'VOCAB_RECIPE.bin',
            'HEAD.bin':a/'A61_HEAD.bin','CONTEXT.bin':c4/'CONTEXT.bin'}
    for n in ('A61_FAST7_JOINT_REPORT.json','sequential_candidate.json','parallel_candidate.json'):source[n]=a/n
    for n,p in source.items():
        shutil.copyfile(p,out/n)
        if n in expected:assert sha(out/n)==expected[n],n
    stage_sources(out/'src')
    cmd=' '.join('src/'+n for n in SOURCES)
    build='#!/bin/sh\nset -eu\ncd "$(dirname "$0")"\n${CC:-cc} -O3 -march=x86-64 -mtune=generic -ffp-contract=off -fopenmp -DC3_BATCH -DC3_PREFIX_CACHE -DC3_FULL_CACHE -DC3_CONTEXT=256 -Isrc '+cmd+' -lm -lpcre2-8 -lz -o native_portable\n'
    (out/'build.sh').write_text(build);(out/'build.sh').chmod(0o755)
    subprocess.run(['sh',str(out/'build.sh')],check=True)
    results=verify(out/'native_portable',out)
    result={'stage':'PORTABLE-A61','checkpoint':'A6.1-bank','source_run':46457725412,'rows':488,
            'exact_reference_reproduction':all(not x['mismatches'] for x in results.values()),'modes':results,
            'compiler':subprocess.check_output(['cc','--version'],text=True).splitlines()[0],
            'libc':subprocess.check_output(['ldd','--version'],text=True).splitlines()[0],
            'flags':'-march=x86-64 -mtune=generic -ffp-contract=off','immutable_weights':all(sha(out/n)==h for n,h in expected.items())}
    (out/'PORTABILITY_REPORT.json').write_text(json.dumps(result,indent=2))
    (out/'README.txt').write_text('CALIBRI 3.0 A6.1-bank research inference checkpoint. Build on Linux x86-64 with sh build.sh (C compiler, OpenMP, libpcre2-dev, zlib1g-dev). No torch or Python required for inference. Binary ABI: see source native_text_main.c. Exact reference reproduction is documented in PORTABILITY_REPORT.json. This archive is not the full training dataset or a production release.\n')
    files={str(p.relative_to(out)):{'sha256':sha(p),'bytes':p.stat().st_size} for p in sorted(out.rglob('*')) if p.is_file()}
    (out/'MANIFEST.json').write_text(json.dumps({'checkpoint':'A6.1-bank','files':files},indent=2))
    print('PORTABLE_A61_REPORT',json.dumps(result),flush=True)
    assert result['immutable_weights'] and result['exact_reference_reproduction']
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--inputs',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();run(a.inputs,a.out)
