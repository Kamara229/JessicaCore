"""Build a single fresh Kaggle CPU run against the frozen K3-IO Pool control."""
import hashlib
from k37prepare import here, read, replace
import k3io_prepare as prior
from k3stream_ple import patch_stream_ple
from k3stream_cache import patch_stream_cache


def transport():
    s=replace(prior.transport(),'slug="kamara-k3-io-"','slug="kamara-k3-stream-"')
    s=replace(s,'refs.add(reuse_handle)','''refs.add(reuse_handle)
io_handle=owner+"/kamara-k3-io-io-t1-r1-52350541103"
refs.add(io_handle)''')
    section=s[s.index('def io_previous_reuse('):s.index('active=[]; uncertain=[]; no_batch=0')]
    checker=section.replace('io_previous_reuse','stream_previous_io').replace('reuse_handle','io_handle')
    checker=checker.replace('IO_PREVIOUS_REUSE_STATUS','STREAM_PREVIOUS_IO_STATUS').replace(
            'PREVIOUS_REUSE_STATUS_UNCONFIRMED','PREVIOUS_IO_STATUS_UNCONFIRMED')
    s=replace(s,section,section+checker)
    s=replace(s,'    if ref==reuse_handle:', '''    if ref==io_handle:
        stream_previous_io(1)
        continue
    if ref==reuse_handle:''')
    s=replace(s,'io_previous_reuse(2)','io_previous_reuse(2)\ntime.sleep(1)\nstream_previous_io(2)')
    compile(s,'k3stream_session','exec')
    return s


def runner():
    s=replace(prior.runner(),'phase=="io"','phase=="stream"')
    s=replace(s,'k3io_guard.py','k3stream_guard.py')
    compile(s,'k3stream_steps','exec')
    return s


def payload():
    p=patch_stream_cache(patch_stream_ple(prior.payload()))
    p=replace(p,"phase='io';inputs=","phase='stream';inputs=")
    p=p.replace('Kamara K3-IO','Kamara K3-STREAM')
    p=replace(p,read('k3io_gate.py'),read('k3stream_gate.py'))
    p=replace(p,"'--ctx-size','1024'","'--ctx-size','2048'")
    p=replace(p,'160, 160, 160, 768]','160, 160, 160, 1536]')
    p=replace(p,'or n == limits[i])','or n == (768 if arm is base and i == 15 else limits[i]))')
    p=replace(p,'suite[-1]=dict(suite[-1],limit=768)','suite[-1]=dict(suite[-1],limit=1536)')
    p=replace(p,"2400 if task['limit']==768 else 1200","3600 if task['limit']==1536 else 1200")
    p=replace(p,"first_difference_char=compare_text(label,task['id'],answer)",
              "historical_prefix_match=stream_prefix(answer) if task['id']=='cal-logic-02' else None")
    p=replace(p,'REFERENCE_TEXT = {}','')
    p=replace(p,p[p.index('def compare_text('):p.index('IO_FIELDS = ')],'')
    p=replace(p,p[p.index('# K3-REUSE 52240767040'):p.index('def ram_advise(')],'')
    p=replace(p,'        for idx,task in enumerate(suite):\n            row=ram_ask', '''        for idx,task in enumerate(suite):
            if idx in (0,1,4,12,15):
                stream_sample({0:'warmup',1:'speed',4:'controls',12:'extra',15:'logic'}[idx])
                stream_cold_ranges(idx)
            row=ram_ask''')
    p=replace(p,read('k3io_stage.inc'),read('k3stream_stage.inc'))
    pos=p.index('import threading\n_stop37=')
    p=p[:pos]+'\n'.join(read('k3stream_'+name+'.py') for name in ('storage','transfer','session'))+'\n'+p[pos:]
    p=replace(p,p[p.index('io_session=dict(peak_bytes=0'):p.index('def pulse37():')],'stream_initialize()\n')
    p=replace(p,p[p.index('def fetch37(cmd,env):'):p.index('try:\n    assert r["cpu_only"]')],'')
    p=replace(p,p[p.index('    _stop37.set()\n    io_thread.join(5)\n    r['):p.index("r['elapsed_seconds']=")],
              """    try:
        stream_finish()
    except Exception as issue:
        r.update(verified=False,goal_met=False,whole_session_goal_met=False)
        err('stream_finish',issue)
""")
    p=replace(p,'    with tempfile.TemporaryDirectory(prefix="kamara-large-",dir="/tmp") as tmp:',
              """    stream_sample('scratch_probe')
    scratch=choose_stream_root()
    stream_sample('build')
    with tempfile.TemporaryDirectory(prefix="kamara-stream-",dir=scratch) as tmp:""")
    p=replace(p,'        assert shutil.disk_usage(root).free>80_000_000_000','''        assert shutil.disk_usage(root).free>80_000_000_000
        env.update(TMPDIR=str(root),PIP_NO_CACHE_DIR='1')''')
    p=replace(p,'"llama-server","-j","4"','"llama-server","-j","3"')
    p=replace(p,'"pip","install","--quiet","--no-deps"', '"pip","install","--no-cache-dir","--quiet","--no-deps"')
    p=replace(p,'        info=api.model_info(','''        # Keep the linked runtime, discard this private checkout and object files.
        shutil.rmtree(src)
        for path in build.rglob('*.o'):
            if path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(build.resolve()):
                path.unlink()
        subprocess.run([str(server),'--help'],capture_output=True,timeout=30,check=True,env=env)
        stream_sample('metadata')
        info=api.model_info(''')
    p=replace(p,p[p.index('        manifest=[]\n        for x in entries:'):p.index('            p=md/x.rfilename;assert')],
              """        stream_sample('download')
        stream_download(entries,md)
        stream_sample('initial_sha256')
        manifest=[]
        for x in entries:
""")
    p=replace(p,'        maps={};gates={};groups={};meta={}\n        for x in entries:',
              """        stream_sample('inventory')
        maps={};gates={};groups={};meta={};cold_ranges={}
        for number,x in enumerate(entries,1):""")
    key=';v=groups.setdefault(g,[0,0,0]);v[0]+=n;v[1]+=b;v[2]+=1'
    p=replace(p,key,key+"""
                if g in ('MoE','PLE'):
                    cold_ranges.setdefault('gguf'+str(number),[]).append((int(t.data_offset),int(t.data_offset)+b))""")
    p=replace(p,'            archive,ple=ple37(','''            stream_sample('ple')
            archive,ple=ple37(''')
    compile(p,'k3stream_payload','exec')
    return p


if __name__=='__main__':
    p=payload()
    (here/'k3cal_payload.py').write_text(p)
    (here/'k3cal_session.py').write_text(transport())
    (here/'k3stream_steps.py').write_text(runner())
    print('STREAM_READY',len(p),hashlib.sha256(p.encode()).hexdigest())
