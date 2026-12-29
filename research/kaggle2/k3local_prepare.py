"""One CPU-only run using verified local replicas of the saved Pool modules."""
import ast
import hashlib
from k37prepare import here, read, replace
from k3local_reads import patch_local_reads
import k3pool_prepare as prior


def local_limit(src):
    # Same LRU ranking and packed representations as Pool. Bound physical
    # residency by actual cgroup usage, including cache and staging overhead.
    src = replace(src,'static unsigned kio_target = 146;', '''static unsigned kio_target = 146;
static unsigned kl_target=140;''')
    src = replace(src,'// "pool" retains a fixed LRU window.', '// "pool" retains up to 140 LRU cells.')
    src = replace(src,'    if (mode==3) return 140;',r'''    if (mode==3) {
        if (kio_calls%144==0) {
            const char *path=getenv("K3_GROUP_USAGE");
            FILE *f=path ? fopen(path,"r") : NULL;
            uint64_t bytes=0;
            if (f && fscanf(f,"%" SCNu64,&bytes)==1 && bytes>0) {
                const uint64_t budget=15200000000ULL;
                uint64_t other=bytes>kio_resident ? bytes-kio_resident : 0;
                unsigned fit=other<budget ? (unsigned)((budget-other)/66900000) : 0;
                // One extra slice across 144 projections costs ~66 MB.
                // Never drain the working set to chase unreclaimable cache.
                if (fit<112) fit=112;
                if (fit>140) fit=140;
                if (fit<kl_target) { kl_target=fit; ++kio_shrinks; }
                else if (kl_target<fit && bytes<14600000000ULL) ++kl_target;
            } else {
                ++k3_advice_errors;
                kl_target=112;
            }
            if (f) fclose(f);
        }
        return kl_target;
    }''')
    src = replace(src,'k3_mode()==3 ? 140 : kio_target','k3_mode()==3 ? kl_target : kio_target')
    # Hot cells may outlive a shrink and later be replaced at a different
    # index. Release exactly the evicted pages left unused by the new plan.
    src = replace(src,'taken[KIO_MAX]={0};','taken[KIO_MAX]={0}, vacated[KIO_MAX]={0};')
    src = replace(src,'c->cell_of[i]=0;', 'vacated[key]=1;\n            c->cell_of[i]=0;')
    src = replace(src,'if (limit<c->limit || c->used>limit)', 'if (mode==3 || limit<c->limit || c->used>limit)')
    return replace(src,'if (!taken[i] && madvise','if (vacated[i] && !taken[i] && madvise')


def payload():
    p = patch_local_reads(prior.payload())
    line, = [x for x in p.splitlines() if x.startswith('K3_DISPATCH=')]
    p = replace(p,line,'K3_DISPATCH='+repr(local_limit(ast.literal_eval(line.split('=',1)[1]))))
    seam = 'import threading\n_stop37='
    p = replace(p,seam,read('k3local_storage.py')+'\n\n'+seam)
    p = replace(p,'''    stream_sample('build')
    with tempfile.TemporaryDirectory(prefix="kamara-stream-",dir=scratch) as tmp:''',
                '''    with contextlib.ExitStack() as local_stack, tempfile.TemporaryDirectory(prefix="kamara-stream-",dir=scratch) as tmp:
        md,archive,source_stamps=local_stage(local_stack,md,archive,document)
        stream_sample('build')''')
    p = replace(p,"private_scratch_weights=False","private_scratch_weights=True,local_only=True")
    p = replace(p,"""    # Never turn residency of a shared mount into a measured private RAM value.
    return {name:None for name in ('gguf1','gguf2','gguf3','ple26')}""","""    # These are private, unshared file replicas. Do not deduct resident
    # pages from the overall memory measurement.
    result = {}
    paths = [md/x['name'] for x in document['parts']] + [archive]
    for key,path in zip(('gguf1','gguf2','gguf3','ple26'),paths):
        with path.open('rb',buffering=0) as handle:
            result[key] = _io_resident(handle,os.fstat(handle.fileno()).st_size)
    return result""")
    p = replace(p, "            if idx==3:\n                emit('pool_speed_end',", """            if idx in (0,3,len(suite)-1):
                emit('local_cache',id=task['id'],resident=io_residency(),memory=_io_group(),io=now_local)
            if idx==3:
                emit('pool_speed_end',""")
    p = replace(p,"        run['file_residency_at_start']=io_residency()", """        run['local_mapped']=local_mappings(pid,md,archive,document,source_stamps)
        run['file_residency_at_start']=io_residency()""")
    p = replace(p,"            r['shards_ok']=mod_check_after()", """            r['shards_ok']=mod_check_after()
            r['source_unchanged']=all(local_stamp(path.lstat())==saved for path,saved in source_stamps.items())
            if not r['source_unchanged']:
                raise ValueError('immutable input changed')""")
    p = replace(p,"            stream_sample('cleanup')","""            stream_sample('cleanup')
    r['local_removed']=not md.exists() and not archive.parent.exists()
    emit('local_cleanup',removed=r['local_removed'],source_unchanged=r['source_unchanged'])
    if not r['local_removed']:
        raise RuntimeError('scratch cleanup incomplete')""")
    p = replace(p,"    intact = bool(r.get('shards_ok')", """    intact = bool(r.get('local_copy',{}).get('verified') and r.get('local_removed')
                  and r.get('source_unchanged') and arm.get('local_mapped') and arm.get('local_io',{}).get('calls')
                  and r.get('shards_ok')""")
    p = replace(p,"else 1200,int(until-time.monotonic())","else 2400,int(until-time.monotonic())")
    p = replace(p,'            try:\n                ram_server.terminate()',"""            emit('local_request_timeout',id=task['id'],limit_s=seconds)
            try:
                ram_server.terminate()""")
    p = replace(p,"            raise ValueError('inference error')","""            problem = obj['error'] if isinstance(obj['error'],dict) else {}
            code = problem.get('code')
            emit('local_sse_error',code=code if type(code) is int else None,
                 fragments=len(out),first_s=round(first-stamp,4) if first is not None else None)
            raise ValueError('inference error')""")
    p = replace(p,'            answer, row = ram_parse(reply,stamp)',"""            answer, row = ram_parse(reply,stamp)
    except Exception as exc:
        emit('local_request_failed',id=task['id'],kind=type(exc).__name__,
             elapsed_s=round(time.monotonic()-stamp,3),limit_s=seconds,
             peak_bytes=max(x.get('cgroup_current_bytes') or 0 for x in samples))
        raise""")
    compile(p,'local-pool-probe','exec')
    return p


def transport():
    s = replace(prior.transport(),'slug="kamara-k3-pool-"','slug="kamara-k3-local-"')
    s = replace(s,'prior_pool=owner+"/kamara-k3-pool-modular-t1-r1-52457945345"',
                'prior_pool=owner+"/kamara-k3-pool-modular-t1-r1-52496207526"')
    event = '    if item.get("stage") in ("pool_layer","pool_boot"):'
    s = replace(s,event,'''    if str(item.get("stage","")).startswith("local_"):
        with Path("cpu-local.jsonl").open("a") as out:
            print(clean,file=out)
'''+event)
    compile(s,'local-pool-session','exec')
    return s


def runner():
    s = replace(prior.runner(),'"start","cpu","mount","engine"','"start","cpu","mount","volume","copy","engine"')
    s = replace(s,'"mount":"mod_inputs","engine":"pool_engine_ready"',
                '"mount":"mod_inputs","volume":"local_begin","copy":"local_ready","engine":"pool_engine_ready"')
    compile(s,'local-pool-steps','exec')
    return s


if __name__=='__main__':
    source=payload()
    (here/'k3cal_payload.py').write_text(source)
    (here/'k3cal_session.py').write_text(transport())
    (here/'k3local_steps.py').write_text(runner())
    print('K3LOCAL_PRIVATE_REPLICAS',len(source),hashlib.sha256(source.encode()).hexdigest())
