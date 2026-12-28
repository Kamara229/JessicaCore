"""One private CPU experiment. No changes to GGUF, routing decisions or prompt text."""
import hashlib
from k37prepare import here, read, replace
import k3direct_prepare as parent
from k3reuse_session import transport


def payload():
    p=parent.payload()
    p=replace(p,"phase='direct';inputs=","phase='reuse';inputs=")
    p=p.replace('Kamara K3-DIRECT','Kamara K3-REUSE')
    old=read('k3direct_cache.inc')+'\n'+read('k3direct_dispatch.inc')
    new=read('k3reuse_cache.inc')+'\n'+read('k3reuse_dispatch.inc')
    p=replace(p,repr(old),repr(new))
    for section in ('patch.py','gate.py','measure.py','stage.inc'):
        p=replace(p,read('k3direct_'+section),read('k3reuse_'+section))
    p=replace(p,"K3_DIRECT={'base':'0','direct':'1','bounded':'2'}[label]",
              "K3_REUSE={'base':'0','reuse':'1','packed':'2'}[label]")
    p=replace(p,"    e = env.copy()\n    for key in ('K35_TRACE'",
              "    e = env.copy()\n    for key in ('GGML_CPU_TILED_MM_FORCE','GGML_CPU_TILED_MM','K35_TRACE'")
    # Stock reduction on multi-token batches in every arm. In the two
    # optimized arms suppress reads of unused original PLE data and speculative
    # archive pages. All three still use the identical K37A row decoder.
    p=replace(p,'    p.write_text("#include <cstdlib>', '''    old_prefetch="const bool prefetch = model.can_prefetch.count(ple);"
    assert s.count(old_prefetch)==1
    s=s.replace(old_prefetch,'const char *mode_k3 = std::getenv("K3_REUSE"); const bool prefetch = (!mode_k3 || *mode_k3 == 48 || !std::getenv("K35_ARCHIVE")) && model.can_prefetch.count(ple);')
    p.write_text("#include <cstdlib>''')
    p=replace(p,'if (data == MAP_FAILED || std::memcmp(data, "K37A", 4) ||',
              r'const char *mode_k3 = std::getenv("K3_REUSE");\n        if (data != MAP_FAILED && mode_k3 && *mode_k3 != 48) (void)madvise((void *)data,length,MADV_RANDOM);\n        if (data == MAP_FAILED || std::memcmp(data, "K37A", 4) ||')
    p=replace(p,'            del reader\n','            t=field=None; del reader\n')
    p=replace(p,'def ram_ask(pid, task, until):','def ram_ask(pid, task, until, label):')
    p=replace(p,'    row.update(id=task[\'id\'], memory=after, samples=len(samples))',
              """    row.update(id=task['id'], memory=after, samples=len(samples),
               first_difference_char=compare_text(label,task['id'],answer))""")
    p=replace(p,'seconds = min(960,int(until-time.monotonic()))',
              "seconds = min(1500 if task['limit']==512 else 960,int(until-time.monotonic()))")
    p=replace(p,'        r[\'suite_sha256\']=hashlib.sha256',"""        assert suite[-1]['id']=='cal-logic-02'
        suite[-1]=dict(suite[-1],limit=512)
        r['suite_sha256']=hashlib.sha256""")
    p=replace(p,'emit("ram_start",phase=phase,seconds=int(deadline-start))','')
    p=replace(p,'    assert r["cpu_only"]\n','''    assert r["cpu_only"]
    emit("ram_start",phase=phase,cpu_only=True,seconds=int(deadline-start))
''')
    p=replace(p,"    e = env.copy()\n    for key in ('GGML_CPU_TILED_MM_FORCE'",
              """    e = env.copy()
    e.pop('K3_GROUP_USAGE',None)
    cg=group_usage_path()
    if cg:
        e['K3_GROUP_USAGE']=str(cg)
    for key in ('GGML_CPU_TILED_MM_FORCE'""")
    p=p[:p.index('def ram_compare(')]+p[p.index('def ram_start('):]
    p=p[:p.index('def ram_reset(')]+p[p.index('import threading\n_stop37='):]
    compile(p,'k3reuse_payload','exec')
    return p


def runner():
    s=replace(parent.runner(),'phase=="direct"','phase=="reuse"')
    s=replace(s,'k3direct_guard.py','k3reuse_guard.py')
    compile(s,'k3reuse_steps','exec')
    return s


if __name__=='__main__':
    p=payload()
    (here/'k3cal_payload.py').write_text(p)
    (here/'k3cal_session.py').write_text(transport())
    (here/'k3reuse_steps.py').write_text(runner())
    print("REUSE_READY",len(p),hashlib.sha256(p.encode()).hexdigest())
