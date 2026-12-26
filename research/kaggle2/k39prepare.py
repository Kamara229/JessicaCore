"""Compose three private CPU runs using the locked K37 source and K38 exam."""
from k37prepare import read,replace,build,here
from k39client import client39
from pathlib import Path
import os,sys,json,hashlib
PREV={'diagnose':None,'combine':'diagnose','expand':'combine'}

def build39(phase,prior=None):
    if PREV[phase]:
        assert prior and prior['phase']==PREV[phase] and prior['verified'] is True
        assert set(prior['signatures'])=={'c3','better'}
        assert type(prior['decision']['allow_expansion']) is bool
    else:assert prior is None
    frozen=json.loads(read('k39frozen.json'))
    src=build('ple').split('        assert ne==512 and nk==10 and int(meta["qwen4exp.block_count"])==48')[0]
    src=replace(src,"phase='ple';inputs=",'phase='+repr(phase)+';inputs=')
    src=replace(src,'r["ple_patch_sha256"]=patch_zip(src) if phase=="ple" else None;r["mmid_patch_sha256"]=patch_moe37(src) if phase!="ple" else None',
               'r["ple_patch_sha256"]=patch_zip(src);r["mmid_patch_sha256"]=patch_moe37(src)')
    src=replace(src,'emit("k37_start"', 'emit("k39_start"')
    src=replace(src,'emit("k37_heartbeat"', 'emit("k39_heartbeat"')
    code='\n'.join(['prior39='+repr(prior),'frozen39='+repr(frozen),read('k38exam.py'),
                   read('k39codec.py'),read('k39eval.py'),read('k39study.py')])
    src=replace(src,'import threading\n_stop37=',code+'\nimport threading\n_stop37=')
    src=replace(src,'candidates=_p37_pilots(root,xtr,xh,n)','candidates={}')
    src+=read('k39stage.inc')
    src=src.replace('Kamara K3-007','Kamara K3-009')
    compile(src,'k39payload','exec')
    return src

if __name__=='__main__':
    phase=sys.argv[1];prior=None
    if PREV[phase]:
        root=Path(os.environ.get('GITHUB_WORKSPACE','.'))/'prior-input'
        found=list(root.glob('kamara-k3-009-'+PREV[phase]+'-*/cpu-checkpoint.json'))
        if not found:raise RuntimeError('missing prior checkpoint')
        prior=json.loads(max(found,key=lambda f:int(f.parent.name.split('-')[-1])).read_text())
    src=build39(phase,prior)
    (here/'k39payload.py').write_text(src)
    (here/'k39session.py').write_text(client39())
    print('K39_READY',phase,len(src),hashlib.sha256(src.encode()).hexdigest())
