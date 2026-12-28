"""Assemble one private, three-way Kaggle CPU test on the pinned K3-REUSE model."""
import hashlib
from k37prepare import here, read, replace
import k3reuse_prepare as prior


def cache_source():
    source=read('k3reuse_cache.inc')
    source=replace(source,"(*mode=='1'||*mode=='2')","(*mode>='1' && *mode<='4')")
    key='static bool k3_cache_touch('
    source=replace(source,key,read('k3io_cache.inc')+'\n'+key)
    key='    const int mode = k3_mode();'
    return replace(source,key,key+'\n    if (mode>=3) return kio_plan(slot,active,mode);')


def transport():
    s=replace(prior.transport(),'slug="kamara-k3-reuse-"','slug="kamara-k3-io-"')
    s=replace(s,'refs.add(direct_handle)','''refs.add(direct_handle)
reuse_handle=owner+"/kamara-k3-reuse-reuse-t1-r1-52240767040"
refs.add(reuse_handle)''')
    # Reuse the double status check as well as the full owned-notebook audit.
    section=s[s.index('def reuse_previous_direct('):s.index('active=[]; uncertain=[]; no_batch=0')]
    checker=section.replace('reuse_previous_direct','io_previous_reuse').replace('direct_handle','reuse_handle')
    checker=checker.replace('REUSE_PREVIOUS_DIRECT_STATUS','IO_PREVIOUS_REUSE_STATUS').replace(
            'PREVIOUS_DIRECT_STATUS_UNCONFIRMED','PREVIOUS_REUSE_STATUS_UNCONFIRMED')
    s=replace(s,section,section+checker)
    s=replace(s,'    if ref==direct_handle:', '''    if ref==reuse_handle:
        io_previous_reuse(1)
        continue
    if ref==direct_handle:''')
    s=replace(s,'reuse_previous_direct(2)','reuse_previous_direct(2)\ntime.sleep(1)\nio_previous_reuse(2)')
    compile(s,'k3io_session','exec')
    return s


def runner():
    s=replace(prior.runner(),'phase=="reuse"','phase=="io"')
    s=replace(s,'k3reuse_guard.py','k3io_guard.py')
    compile(s,'k3io_steps','exec')
    return s


def payload():
    p=prior.payload()
    p=replace(p,"phase='reuse';inputs=","phase='io';inputs=")
    p=p.replace('Kamara K3-REUSE','Kamara K3-IO')
    hooks=read('k3reuse_dispatch.inc')
    p=replace(p,repr(read('k3reuse_cache.inc')+'\n'+hooks),repr(cache_source()+'\n'+hooks))
    for path in ('patch.py','measure.py','stage.inc'):
        p=replace(p,read('k3reuse_'+path),read('k3io_'+path))
    p=replace(p,read('k3reuse_gate.py'),read('k3reuse_gate.py')+'\n'+read('k3io_gate.py')+'\n'+read('k3io_setup.py'))
    p=replace(p,"K3_REUSE={'base':'0','reuse':'1','packed':'2'}[label]",
              "K3_REUSE={'packed':'2','pool':'3','adaptive':'4'}[label]")
    p=replace(p,'160, 160, 160, 512]','160, 160, 160, 768]')
    p=replace(p,'suite[-1]=dict(suite[-1],limit=512)','suite[-1]=dict(suite[-1],limit=768)')
    p=replace(p,"1500 if task['limit']==512 else 960","2400 if task['limit']==768 else 1200")
    p=replace(p,'    first = finish = timing = None','    first = finish = timing = prompt_count = None')
    p=replace(p,"        timing = obj.get('timings') or timing","""        timing = obj.get('timings') or timing
        prompt_count = (obj.get('usage') or {}).get('prompt_tokens') or prompt_count""")
    p=replace(p,'decode_tps=rate, tokens=count, predicted_ms=ms,',"""decode_tps=rate, tokens=count, predicted_ms=ms,
                        prompt_tokens=prompt_count or stats.get('prompt_n'),""")
    p=replace(p,'fetch37([sys.executable,"-c",code,repo,x.rfilename,rev,str(md)],env)',
              'io_download([sys.executable,"-c",code,repo,x.rfilename,rev,str(md)],env)')
    p=p.replace('hashlib.file_digest(f,"sha256")','io_file_digest(f,"sha256")')
    # Limit the archive writer's dirty window. Only this run's owned files
    # are advised. All original data and both PLE hashes remain mandatory.
    p=replace(p,'                ram_advise(f,begin,offset+(i+count)*90)', '''                ram_advise(f,begin,offset+(i+count)*90)
                if (i+count)%(chunk*512)==0 or i+count==n:
                    w.flush()
                    os.fdatasync(w.fileno())
                    ram_advise(w, max(0,w.tell()-256*1024**2),w.tell())''')
    p=replace(p,"_stop37=threading.Event()",'''_stop37=threading.Event()
io_session=dict(peak_bytes=0,samples=0)
io_thread=threading.Thread(target=io_monitor,daemon=True)
io_thread.start()''')
    p=replace(p,"    _stop37.set()",'''    _stop37.set()
    io_thread.join(5)
    r['session_cgroup']=dict(io_session,includes_control=True,includes_setup=True)
    r['session_under_16gb']=bool(io_session['samples'] and io_session['peak_bytes']<=16000000000)
    r['inference_goal_met']=bool(r.get('goal_met'))
    r['whole_session_goal_met']=r['inference_goal_met'] and r['session_under_16gb']
    emit('io_session',**r['session_cgroup'],under_limit=r['session_under_16gb'],
         inference_goal=r['inference_goal_met'],whole_session_goal=r['whole_session_goal_met'])''')
    compile(p,'k3io_payload','exec')
    return p


if __name__=='__main__':
    p=payload()
    (here/'k3cal_payload.py').write_text(p)
    (here/'k3cal_session.py').write_text(transport())
    (here/'k3io_steps.py').write_text(runner())
    print("IO_READY",len(p),hashlib.sha256(p.encode()).hexdigest())
