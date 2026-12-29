"""One CPU run with bounded, locally resident packed experts and no disk replica."""
import ast
import hashlib
from k37prepare import here, read, replace
from k3lean_cache import patch_cache
import k3local_prepare as prior


def patch_fetch(p):
    line, = [x for x in p.splitlines() if x.startswith('K3_DISPATCH=')]
    c=ast.literal_eval(line.split('=',1)[1])
    seam='static bool kio_plan('
    c=replace(c,seam,'static void lean_plan(int slot, const uint8_t active[512]);\n'+seam)
    c=replace(c,'    kl_plan();','    kl_plan();\n    lean_plan(slot,active);')
    c=replace(c,'static void k3_fill(',read('k3lean_fetch.inc')+'\nstatic void k3_fill(')
    c=replace(c,'''        if (!kl_vector(s,begin,end)) {
            for (int i=begin;i<end;++i) {''','''        bool partial=false;
        for (int i=begin;i<end;++i) if (lean_ready[i]) partial=true;
        if (partial || !kl_vector(s,begin,end)) {
            for (int i=begin;i<end;++i) {
                if (lean_ready[i]) continue;''')
    seam='    if (kio_calls%144) return;'
    c=replace(c,seam,seam+r'''
    fprintf(stderr,"K3_LEAN workers=%d batches=%" PRIu64 " issued=%" PRIu64
            " used=%" PRIu64 " discarded=%" PRIu64 " discard_bytes=%" PRIu64 "\n",
            lean_workers,lean_batches,lean_issued,lean_used,lean_skipped,lean_discard_bytes);''')
    p=replace(p,line,'K3_DISPATCH='+repr(c))
    compile(p,'lean-io','exec')
    return p


def section(p, begin, end, body):
    start=p.index(begin)
    old=p[start:p.index(end,start+len(begin))]
    return replace(p,old,body.rstrip()+'\n\n')


TELEMETRY=r'''
LEAN_KEYS=('workers','batches','issued','used','discarded','discard_bytes')
LEAN_PATTERN=re.compile('K3_LEAN '+' '.join(k+r'=(\d+)' for k in LEAN_KEYS))

def lean_counts(log):
    found=LEAN_PATTERN.findall(log)
    return dict(zip(LEAN_KEYS,map(int,found[-1]))) if found else {}

def lean_tick(label, task, sample):
    try:
        with (root/(label+'.log')).open('rb') as f:
            f.seek(max(0,os.fstat(f.fileno()).st_size-16384))
            recent=f.read().decode(errors='replace')
        state=snapshot_reuse(recent)
        emit('lean_wait',id=task['id'],current=sample.get('cgroup_current_bytes'),
             file=sample.get('cgroup_file_bytes'),io=local_io(recent),queue=lean_counts(recent),
             reload_bytes=state.get('reload_bytes'),single=state.get('single'))
    except OSError:
        pass
'''


def payload():
    p=patch_fetch(patch_cache(prior.payload()))
    # No local model files or path aliases. Preserve the source-identity
    # check and remove the entire legacy replica writer from this notebook.
    stamp=p[p.index('def local_stamp(st):'):p.index('def local_copy_file(')]
    p=replace(p,read('k3local_storage.py'),stamp+read('k3lean_storage.py')+'\n'+TELEMETRY)
    p=section(p,'def io_residency():','import platform',"""def io_residency():
    return lean_residency(md,archive,document)""")
    p=replace(p,'with contextlib.ExitStack() as local_stack, tempfile.TemporaryDirectory(',
              'with tempfile.TemporaryDirectory(')
    p=replace(p,'md,archive,source_stamps=local_stage(local_stack,md,archive,document)',
              'source_stamps=lean_stage(md,archive,document)')
    p=replace(p,"advice=dict(inputs='read_only',private_scratch_weights=True,local_only=True)",
              """lean_warm(md,archive,document,source_stamps)
            advice=dict(inputs='read_only',private_scratch_weights=False,replica_bytes=0,
                        resident='ram_pool',dense='sequential',workers=16)""")
    p=replace(p,"run['local_mapped']=local_mappings(", "run['source_mappings']=lean_mappings(")
    p=replace(p,"arm.get('local_mapped')", "arm.get('source_mappings')")
    p=replace(p,"and r.get('local_removed')","and r.get('scratch_removed')")
    p=replace(p,"r['local_removed']=not md.exists() and not archive.parent.exists()",
              "r['scratch_removed']=not root.exists()")
    p=replace(p,"removed=r['local_removed']","removed=r['scratch_removed'],replica_bytes=0")
    p=replace(p,"if not r['local_removed']:","if not r['scratch_removed']:")
    p=replace(p,"e.update(KAMARA_ROUTER_LAYER=", "e.update(K3_LEAN_IO='16',KAMARA_ROUTER_LAYER=")
    p=replace(p,"        run['local_startup_io']=last_local","""        run['local_startup_io']=last_local
        last_queue=lean_counts((root/(label+'.log')).read_text(errors='replace'))
        run['startup_queue']=last_queue""")
    p=replace(p,"            now_local=local_io(log)","""            now_local=local_io(log)
            queue=lean_counts(log)
            if not queue or queue['used']>queue['issued']:
                raise ValueError('invalid read queue evidence')
            row['queue']={k:queue[k]-last_queue.get(k,0) for k in LEAN_KEYS[1:]}
            row['queue']['workers']=queue['workers']
            last_queue=queue""")
    p=replace(p,"        run['local_io']=local_io(logs)","""        run['local_io']=local_io(logs)
        run['read_queue']=lean_counts(logs)
        emit('lean_reads',**run['read_queue'])""")
    # Long-form logic is last. Give it all remaining time after preserving
    # the independent 900 s readback / release reserve in io_arm.
    p=replace(p,"min(3600 if task['limit']==1536 else 2400,int(until-time.monotonic()))",
              "min(18000 if task['id']=='cal-logic-02' else 2400,int(until-time.monotonic()))")
    p=replace(p,"            samples.append(ram_probe(pid))","""            samples.append(ram_probe(pid))
            if len(samples)%240==0:
                lean_tick(label,task,samples[-1])""")
    p=replace(p,"            if idx in (0,3,len(suite)-1):","""            if idx==1:
                emit('lean_first',tokens=row.get('tokens'))
            if idx==2:
                emit('lean_second',tokens=row.get('tokens'))
            if idx in (0,3,len(suite)-1):""")
    compile(p,'lean-pool-probe','exec')
    return p


def transport():
    s=replace(prior.transport(),'slug="kamara-k3-local-"','slug="kamara-k3-lean-"')
    s=replace(s,'prior_pool=owner+"/kamara-k3-pool-modular-t1-r1-52496207526"',
              'prior_pool=owner+"/kamara-k3-local-modular-t1-r1-52528227066"')
    s=replace(s,'startswith("local_")','startswith(("local_","lean_"))')
    compile(s,'lean-pool-session','exec')
    return s


def runner():
    s=replace(prior.runner(),'"volume","copy","engine"','"storage","dense","first","second","engine"')
    s=replace(s,'"volume":"local_begin","copy":"local_ready"',
              '"storage":"lean_storage","dense":"lean_ready","first":"lean_first","second":"lean_second"')
    compile(s,'lean-pool-steps','exec')
    return s


if __name__=='__main__':
    source=payload()
    (here/'k3cal_payload.py').write_text(source)
    (here/'k3cal_session.py').write_text(transport())
    (here/'k3lean_steps.py').write_text(runner())
    print('K3LEAN_RESIDENT_POOL',len(source),hashlib.sha256(source.encode()).hexdigest())
