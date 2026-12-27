"""Kamara K3-CAL. Rebuild the fixed PLE26 reference with original experts."""
import os,sys,json,hashlib,base64
from k37prepare import here,read,replace,build
from k3cal_client import client_cal
from pathlib import Path

def head_cal():
    s=read('k38head.cpp').replace('K3-008','K3-CAL')
    for a,b in [('3801','3816'),('k<=256','k<=512'),('left(4*d), right(4*k)','left(16*d), right(16*k)'),
                ('z[4]','z[16]'),('i<4;','i<16;'),('j*4+i','j*16+i'),('j<4;','j<16;'),('t*4+j','t*16+j')]:
        s=replace(s,a,b)
    return s

def runtime_cal():
    s=read('k38runtime.py')
    s=replace(s,'("--reasoning-budget","64"),("--reasoning-format","deepseek"),("--cache-ram","0"),("--reasoning","on")',
                '("--cache-ram","0"),("--reasoning","off")')
    s=replace(s,"encode38(n,[token],np.zeros(d),np.zeros((d,4)),np.zeros((1,4)))",
                "encode_cal(n,[token],np.zeros(d),np.zeros((d,16)),np.zeros((1,16)))")
    return s.replace("'k38_server'","'k3cal_server'").replace("'k38_hook'","'k3cal_hook'")

def payload(phase,checkpoint=None):
    assert phase in ('learn','verify')
    if phase=='verify':
        assert checkpoint and checkpoint['phase']=='learn' and checkpoint['active']
        raw=base64.b64decode(checkpoint['adapter_b64'],validate=True)
        assert raw and hashlib.sha256(raw).hexdigest()==checkpoint['adapter_sha256']
    else: assert checkpoint is None
    p=build('ple').split('        assert ne==512 and nk==10 and int(meta["qwen4exp.block_count"])==48')[0]
    p=replace(p,"phase='ple';inputs=",'phase='+repr(phase)+';inputs=')
    p=replace(p,'r["ple_patch_sha256"]=patch_zip(src) if phase=="ple" else None;r["mmid_patch_sha256"]=patch_moe37(src) if phase!="ple" else None',
               'r["ple_patch_sha256"]=patch_zip(src);r["head_patch_sha256"]=patch38(src)')
    p=replace(p,'candidates=_p37_pilots(root,xtr,xh,n)','candidates={}')
    # Keep the same AST and sandbox restrictions. Report cause without exposing candidate source.
    p=replace(p,"        print('{"+'"error":"policy"'+"}')",
              '''        print(json.dumps(dict(error="policy",rule=sys._getframe(1).f_lineno,
                              node=type(globals().get("n")).__name__)))''')
    p=replace(p,'            return reject(result["error"])',
        '''            issue=reject(result["error"])
            if result["error"]=="policy":
                issue.update(rule=result.get("rule"),node=result.get("node"))
            return issue''')
    code='\n'.join(['HEAD38='+repr(head_cal()),'ATTACH38='+repr(read('k38attach.txt')),
          'prior_cal='+repr(checkpoint),read('k38exam.py'),'def digest38(obj):'+read('k38fit.py').split('def digest38(obj):')[1],read('k3cal_fit.py'),
          read('k3cal_data.py'),read('k3cal_exam.py'),runtime_cal(),read('k3ram_probe.py'),read('k3cal_train.py')])
    p=replace(p,'import threading\n_stop37=',code+'\nimport threading\n_stop37=')
    p=p.replace('k37_heartbeat','k3cal_heartbeat').replace('k37_start','k3cal_start')
    stage=read('k38stage.inc').replace('Kamara K3-008','Kamara K3-CAL').replace('cycle38()','cycle_cal()')
    stage=stage.replace('k38_', 'k3cal_').replace("err('k38',ex)","err('k3cal',ex)")
    stage=replace(stage,"and r['shards_ok'] and r.get('results')",
        "and r['shards_ok'] and r.get('active') and r.get('results') and not r['request_errors'] and r.get('live_adapter')")
    p=p.replace('Kamara K3-007','Kamara K3-CAL')+stage
    compile(p,'k3cal_payload','exec')
    return p

if __name__=='__main__':
    phase=sys.argv[1];ck=None
    if phase=='verify':
        loc=Path(os.environ.get('GITHUB_WORKSPACE','.'))/'learn-input'
        files=list(loc.glob('kamara-k3-cal-learn-*/cpu-checkpoint.json'))
        assert len(files)==1
        ck=json.loads(files[0].read_text())
    p=payload(phase,ck)
    (here/'k3cal_payload.py').write_text(p)
    (here/'k3cal_session.py').write_text(client_cal())
    print('K3CAL_READY',phase,len(p),hashlib.sha256(p.encode()).hexdigest())
