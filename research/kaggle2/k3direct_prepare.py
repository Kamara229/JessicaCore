"""K3-DIRECT. Generate an isolated three-arm CPU benchmark from the K3-RAM harness."""
import hashlib
from k37prepare import here, read, replace
import k3ram_prepare as ram


def payload():
    p=ram.payload()
    a=p.index('\nTRACE37=')
    b=p.index('"""K3-008 locked exam.',a)
    dispatch=read('k3direct_cache.inc')+'\n'+read('k3direct_dispatch.inc')
    kernels=read('k3direct_q2.inc')+'\n'+read('k3direct_iq.inc')
    p=(p[:a]+'\nK3_DISPATCH='+repr(dispatch)+'\nK3_KERNELS='+repr(kernels)+'\n'+
       read('k3direct_patch.py')+'\n'+p[b:])
    p=replace(p,"phase='ram';inputs=", "phase='direct';inputs=")
    p=p.replace('Kamara K3-RAM','Kamara K3-DIRECT')
    p=replace(p,'while not done.wait(2):','while not done.wait(.25):')
    p=replace(p,'    samples = []\n    done = threading.Event()', '    samples = [before]\n    done = threading.Event()')
    p=replace(p,'    samples.append(after)', '''    samples.append(after)
    for src,dest in [('rss_kib','peak_sampled_rss_kib'),('cgroup_current_bytes','peak_sampled_cgroup_bytes')]:
        counters=[x.get(src) for x in samples]
        row[dest]=max(counters) if all(counters) else None''')
    p=replace(p, "K3RAM_FAST=str(int(label!='base')),K3RAM_TRIM=str(int(label=='trim'))",
              "K3RAM_FAST='0', K3_DIRECT={'base':'0','direct':'1','bounded':'2'}[label]")
    a=p.index('def ram_arm(')
    b=p.index('def ram_advise(',a)
    p=p[:a]+read('k3direct_gate.py')+'\n'+read('k3direct_measure.py')+'\n'+p[b:]
    p=replace(p,'        suite=ram_suite()',"""        r['direct_info']=direct_inventory(maps)
        suite=ram_suite()+[EXAM_CAL[i] for i in (4,21,6,7)]""")
    a=p.index("            for label in ('base','trim','fast'):")
    b=p.index('except Exception as ex:\n    import traceback',a)
    p=p[:a]+read('k3direct_stage.inc')+'\n'+p[b:]
    compile(p,'k3direct_payload','exec')
    return p


def transport():
    s=replace(ram.transport(),'slug="kamara-k3-ram-"','slug="kamara-k3-direct-"')
    s=replace(s,'refs.add(cal_handle)', '''refs.add(cal_handle)
ram_handle=owner+"/kamara-k3-ram-ram-t1-r1-52156787016"
refs.add(ram_handle)''')
    s=replace(s,'    if ref==cal_handle:', '''    if ref==ram_handle:
        print("DIRECT_PREVIOUS_RAM_STATUS",state,flush=True)
        if st.returncode or state not in ("COMPLETE","CANCELLED","CANCELED","CANCEL_ACKNOWLEDGED","INACTIVE"):
            sys.exit("PREVIOUS_RAM_STATUS_UNCONFIRMED")
    if ref==cal_handle:''')
    compile(s,'k3direct_session','exec')
    return s


def runner():
    s=replace(ram.runner(),'phase=="ram"','phase=="direct"')
    s=replace(s,'k3ram_guard.py','k3direct_guard.py')
    compile(s,'k3direct_steps','exec')
    return s


if __name__=='__main__':
    p=payload()
    (here/'k3cal_payload.py').write_text(p)
    (here/'k3cal_session.py').write_text(transport())
    (here/'k3direct_steps.py').write_text(runner())
    print("DIRECT_READY",len(p),hashlib.sha256(p.encode()).hexdigest())
