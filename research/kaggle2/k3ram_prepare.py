"""Materialize a single, CPU-only comparison. The original model shards are read only."""
import hashlib
from k37prepare import build, here, read, replace
from k3cal_client import client_cal


def dual_ple():
    original = (read('k37ple.cpp').split('static void k35_trace(')[0]
                .replace('k37_ple','k37_ref').replace('k35_read','k35_original'))
    fast = read('k3ram_ple.cpp').replace('k35_read','k35_fast')
    return original + '\n' + fast + r"""
static bool k35_read(const char *path, uint32_t id, float *out) {
    static const bool use_fast = [](){
        const char *p = std::getenv("K3RAM_FAST");
        bool enabled = p && !std::strcmp(p,"1");
        std::fprintf(stderr,"K3RAM_DECODER %s\n", enabled ? "fast" : "base");
        return enabled;
    }();
    return use_fast ? k35_fast(path,id,out) : k35_original(path,id,out);
}
"""


def payload():
    p = build('ple').split('        assert ne==512 and nk==10 and int(meta["qwen4exp.block_count"])==48')[0]
    for unused in ('k3zip_codec.py','k3code_tasks.py','k37moe.py'):
        p = replace(p,read(unused),'')
    p = replace(p,read('k37eval.py'),"def check37():"+read('k37eval.py').split("def check37():",1)[1])
    p = replace(p,"phase='ple';inputs=","phase='ram';inputs=")
    p = replace(p,'r["ple_patch_sha256"]=patch_zip(src) if phase=="ple" else None;r["mmid_patch_sha256"]=patch_moe37(src) if phase!="ple" else None',
                'r["ple_patch_sha256"]=patch_zip(src);r["mmid_patch_sha256"]=patch_moe37(src)')
    p = replace(p,repr(read('k37ple.cpp')),repr(dual_ple()))
    p = replace(p,repr(read('k37trace.c')),repr(read('k3ram_moe.c')))
    p = replace(p,'kamara37_mmid(params,dst);','ram_moe(params,dst);')
    # Environment is immutable within each server. Rows and experts remain on demand.
    for var in ('k35_t','k35_path'):
        p = replace(p,'const char * '+var+'=std::getenv','static const char * const '+var+'=std::getenv')
    # Stream through smaller buffers, retaining the K37A header and both reference hashes.
    p = replace(p,'candidates=_p37_pilots(root,xtr,xh,n)','candidates={}')
    p = replace(p,'pack, decode, chunk=65536','pack, decode, chunk=16384')
    p = replace(p,'parent.update(old.tobytes())','parent.update(memoryview(old))')
    p = replace(p,'buf = _p37_compact(old,levels).tobytes()','buf = memoryview(_p37_compact(old,levels)).cast("B")')
    p = replace(p,'i%(chunk*128)==0','i%(chunk*512)==0')
    p = replace(p,'digest.update(buf)\n            if i%',
                '''digest.update(buf)
            del x, old, buf
            if (i+count)%(chunk*64)==0 or i+count==n:
                # Private, verified source shard. Only hint away fully consumed PLE pages.
                window = chunk*64
                begin = offset + (i//window)*window*90
                ram_advise(f,begin,offset+(i+count)*90)
            if i%''')
    # Remove all slice intervention and calibration code from the active execution path.
    insert = '\n'.join([read('k38exam.py'),read('k3cal_exam.py'),read('k3ram_probe.py'),read('k3ram_bench.py')])
    p = replace(p,'import threading\n_stop37=',insert+'\nimport threading\n_stop37=')
    p = p.replace('Kamara K3-007','Kamara K3-RAM').replace('k37_start','ram_start')
    p += read('k3ram_stage.inc')
    compile(p,'ram_payload','exec')
    return p


def transport():
    # Reuse the private, one-session transport. Require a fresh status for the previous notebook.
    s = client_cal().replace('kamara-k3-cal-','kamara-k3-ram-')
    s = replace(s,'refs.add(prior_handle)', '''refs.add(prior_handle)
cal_handle=owner+"/kamara-k3-cal-learn-t1-r1-52089757414"
refs.add(cal_handle)''')
    s = replace(s,'    if ref==prior_handle:', '''    if ref==cal_handle:
        print("RAM_PREVIOUS_CAL_STATUS",state,flush=True)
        if st.returncode or state not in ("COMPLETE","CANCELLED","CANCELED","INACTIVE"):
            sys.exit("PREVIOUS_CAL_STATUS_UNCONFIRMED")
    if ref==prior_handle:''')
    # A status for an earlier session must never be mistaken for success of this run.
    s = replace(s,'outside_previous_window','checked_previous_notebook')
    s = replace(s,'timeout=15,allow_redirects=False)\n                print("JUPYTER_KERNEL_DELETE_HTTP"',
                'timeout=35,allow_redirects=False)\n                print("JUPYTER_KERNEL_DELETE_HTTP"')
    compile(s,'ram_session','exec')
    return s


def runner():
    # The wrapper exposes milestones from one job, preserving worker cleanup.
    s=read('k3cal_runner.py')
    s=replace(s,'phase in ("learn","verify")','phase=="ram"')
    s=replace(s,'k3cal_guard.py','k3ram_guard.py')
    for a,b in [('k3cal_start','ram_start'),('k3cal_inventory','ram_inventory'),
                ('k3cal_server','ram_server'),('k3cal_hook','ram_result'),
                ('k3cal_checkpoint','ram_arm'),('k3cal_pair','ram_comparison')]:
        s=replace(s,a,b)
    return s


if __name__ == '__main__':
    p = payload()
    (here/'k3cal_payload.py').write_text(p)
    (here/'k3cal_session.py').write_text(transport())
    (here/'k3ram_steps.py').write_text(runner())
    print('RAM_READY',len(p),hashlib.sha256(p.encode()).hexdigest())
