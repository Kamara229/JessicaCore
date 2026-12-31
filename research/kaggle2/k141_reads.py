"""Kamara 1.4.1 aligned expert reads. Run after k14_prepare.payload()."""
import ast

from k37prepare import read, replace


def patch(payload):
    dispatch, = [x for x in payload.splitlines() if x.startswith('K3_DISPATCH=')]
    old_cache, = [x for x in payload.splitlines() if x.startswith('K13_CACHE_C=')]
    kernel = read('k141_reads.inc')
    c = ast.literal_eval(dispatch.split('=',1)[1])
    i = c.index('// Secondary storage for single aligned reads.')
    j = c.index('static ssize_t kl_pread(',i)
    c = replace(c,c[i:j],kernel+'\n')
    c = replace(c,'    if (kio_dfd<0) atomic_store(&kio_no_direct,1);',
                '''    if (k141_enabled) {
        int bound=k141_bind(kio_dfd);
        GGML_ASSERT(bound>0);
    }
    if (kio_dfd<0) atomic_store(&kio_no_direct,1);''')
    c = replace(c,'got=preadv(kio_dfd,v,n,pos);','got=k141_source(kio_dfd,NULL,0,v,n,pos);')
    c = replace(c,'n=preadv(fd,v,count,offset);',
                'n=direct ? k141_source(fd,NULL,0,v,count,offset) : preadv(fd,v,count,offset);')
    # K3_IO counts completed logical slices, including scratch hits. The
    # native witness below accounts for actual source and scratch transfers.
    site = 'atomic_fetch_add(&kio_direct_reads,'
    if c.count(site)!=3:
        raise ValueError('unexpected scalar/vector counters')
    c = c.replace(site,'atomic_fetch_add(k141_mode==K141_BUFFERED ? &kio_buffered_reads : &kio_direct_reads,')
    i = c.index('    if (k13_fd>=0 || atomic_load(&k13_errors))')
    j = c.index('    if (k3_mode()==3)',i)
    c = replace(c,c[i:j],r'''    if (k141_enabled)
        fprintf(stderr,"K13_HYBRID hits=%" PRIu64 " read=%" PRIu64 " write=%" PRIu64
                " errors=%" PRIu64 " conflicts=%" PRIu64 " mode=%d admit=%d source=%" PRIu64
                " advised=%" PRIu64 " candidates=%" PRIu64 "\n",
                atomic_load(&k13_hits),atomic_load(&k13_read),atomic_load(&k13_write),
                atomic_load(&k13_errors),atomic_load(&k13_conflicts),k141_mode,k141_admit,
                atomic_load(&k141_source_bytes),atomic_load(&k141_released),atomic_load(&k141_candidates));
''')
    p = replace(payload,dispatch,'K3_DISPATCH='+repr(c))
    p = replace(p,old_cache,'K13_CACHE_C='+repr('static _Atomic int k14_pressure;\n'+kernel))
    p = replace(p,'void cache_start(void) { k13_open(); }',
                '''void cache_start(void) { k13_open(); }
int cache_bind(int fd) { return k141_bind(fd); }''')
    p = replace(p,"    e.pop('K13_CACHE',None)", """    e.pop('K13_CACHE',None)
    e.pop('K141_MODE',None)
    e.pop('K141_ADMIT',None)""")
    site = "        e['K13_CACHE']=str(_k14_disk/'.k13-cache')"
    p = replace(p,site,site+"""
        mode,admit=k141_policy(r['hybrid'])
        e.update(K141_MODE=mode,K141_ADMIT=str(admit))""")
    p = replace(p,'def local_io(logs):',read('k141_reads.py').split('\n# RUNTIME\n',1)[1]+'\n\ndef local_io(logs):')
    i = p.index("            rows=re.findall(r'K13_HYBRID hits=")
    j = p.index("        run['read_queue']=lean_counts(logs)",i)
    p = replace(p,p[i:j],"""            stats=k141_witness(logs,run['local_io'],r['hybrid'])
            run['hybrid_io']=stats
            emit('local_hybrid_io',**stats)
            if not stats['verified']:
                packed=False
""")
    compile(p,'k141-reads','exec')
    return p


# RUNTIME
def k141_policy(policy):
    mode=policy.get('mode','direct')
    admit=policy.get('admit',1)
    if mode not in ('direct','buffered') or admit not in (0,1):
        raise ValueError('invalid selected read policy')
    return mode,int(admit)


def k141_witness(logs,local,policy):
    mode,admit=k141_policy(policy)
    rows=re.findall(r'K13_HYBRID hits=(\d+) read=(\d+) write=(\d+) errors=(\d+) conflicts=(\d+) '
                    r'mode=(\d+) admit=(\d+) source=(\d+) advised=(\d+) candidates=(\d+)',logs)
    if not rows:
        return dict(verified=False,errors=1,reason='missing_native_read_witness')
    hits,cached,written,errors,busy,observed,enabled,source,advised,candidates=map(int,rows[-1])
    actual={1:'direct',2:'buffered'}.get(observed,'unknown')
    verified=bool(actual==mode and enabled==admit and not errors and source>0
                  and source+cached==local.get('bytes') and advised==(source if mode=='buffered' else 0)
                  and (admit or not (cached or hits or written or candidates or busy))
                  and (not hits or written>0) and (not written or candidates>0)
                  and (hits==0)==(cached==0))
    return dict(hits=hits,cache_read=cached,cache_write=written,errors=errors,conflicts=busy,
                mode=actual,admit=enabled,source_bytes=source,advised_bytes=advised,
                candidates=candidates,verified=verified)
