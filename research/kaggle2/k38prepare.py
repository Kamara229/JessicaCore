"""Assemble the same PLE26 runtime in two strictly separate CPU sessions."""
from k37prepare import read,replace,build as ple_build,here
from k38client import client38
from pathlib import Path
import os,sys,json,hashlib,base64

def build38(phase,checkpoint=None):
    assert phase in ('learn','verify')
    if phase=='verify':
        assert checkpoint and checkpoint["phase"]=="learn"
        packed=base64.b64decode(checkpoint['adapter_b64'],validate=True)
        assert hashlib.sha256(packed).hexdigest()==checkpoint['adapter_sha256']
    # Preserve the PLE26 build, including PLE routing, regardless of the phase name.
    s=ple_build("ple").split('        assert ne==512 and nk==10 and int(meta["qwen4exp.block_count"])==48')[0]
    s=replace(s,'phase=\'ple\';inputs=', 'phase='+repr(phase)+';inputs=')
    s=replace(s,'r["ple_patch_sha256"]=patch_zip(src) if phase=="ple" else None;r["mmid_patch_sha256"]=patch_moe37(src) if phase!="ple" else None','r["ple_patch_sha256"]=patch_zip(src);r["head_patch_sha256"]=patch38(src)')
    s=replace(s,'emit("k37_start"', 'emit("k38_start"')
    s=replace(s,'emit("k37_heartbeat"', 'emit("k38_heartbeat"')
    code='\n'.join(['HEAD38='+repr(read('k38head.cpp')),'ATTACH38='+repr(read('k38attach.txt')),
                   'previous38='+repr(checkpoint)]+[read('k38'+file+'.py') for file in
                       ('learnset','exam','fit','runtime','train')])
    s=replace(s,'import threading\n_stop37=',code+'\nimport threading\n_stop37=')
    # Only reproduce PLE26. Do not rerun any compression candidate search.
    s=replace(s,'_p37_pilots(root,xtr,xh,n)','{}') if '_p37_pilots(root,xtr,xh,n)' in s else s
    s+=read('k38stage.inc')
    s=s.replace('Kamara K3-007','Kamara K3-008')
    compile(s,"k38payload","exec")
    return s

if __name__=='__main__':
    phase=sys.argv[1]
    ck=None
    if phase=='verify':
        loc=Path(os.environ.get('GITHUB_WORKSPACE','.'))/'learn-input'
        found=list(loc.glob('kamara-k3-008-learn-*/cpu-checkpoint.json'))
        assert found,'No saved learn checkpoint'
        ck=json.loads(max(found,key=lambda p:int(p.parent.name.split('-')[-1])).read_text())
    src=build38(phase,ck)
    (here/'k38payload.py').write_text(src)
    (here/'k38session.py').write_text(client38())
    print('K38_READY',phase,len(src),hashlib.sha256(src.encode()).hexdigest())
