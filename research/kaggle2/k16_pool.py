"""Dense expert records in RAM. Page alignment is a transport property only."""
import ast
from k37prepare import replace,read


def patch(p):
    line,=[v for v in p.splitlines() if v.startswith('K3_DISPATCH=')]
    c=ast.literal_eval(line.split('=',1)[1])
    c=replace(c,'LEAN_MAX=16,','LEAN_MAX=32,')
    c=replace(c,'static size_t kl_scratch_bytes;',r'''static size_t kl_scratch_bytes;
static int k16_pack;
static uint64_t k16_dense, k16_peak, k16_slots;
static _Atomic uint64_t k16_copies, k16_bytes;
static uint64_t k16_staging_max;
// Discard pages strictly owned by this slot. A boundary page may still
// contain a live part of the preceding or following expert.
static int k16_release(unsigned char *p, size_t n) {
    uintptr_t begin=((uintptr_t)p+4095)&~(uintptr_t)4095;
    uintptr_t end=((uintptr_t)p+n)&~(uintptr_t)4095;
    return begin>=end ? 0 : madvise((void *)begin,end-begin,MADV_DONTNEED);
}''')
    c=replace(c,'        kio_scratch=kio_alloc','''        const char *layout=getenv("K16_POOL");
        k16_pack=layout && !strcmp(layout,"1");
        kio_scratch=kio_alloc''')
    c=replace(c,'        c->arena=kio_alloc(c->cell*KIO_MAX);','''        if (k16_pack) GGML_ASSERT(stride%32==0);
        c->arena=kio_alloc((k16_pack ? stride : c->cell)*KIO_MAX);''')
    c=replace(c,'        unsigned char *p=c->arena+key*c->cell;', '''        unsigned char *p=c->arena+key*(k16_pack ? stride : c->cell);''')
    c=replace(c,'            if (keep[i]) kio_address[i]=p+skip;', '''            unsigned char *record=k16_pack ? p : p+skip;
            if (keep[i]) kio_address[i]=record;''')
    c=replace(c,'                memcpy(kio_address[i],p+skip,stride);','                memcpy(kio_address[i],record,stride);')
    c=replace(c,'            p=c->arena+key*c->cell;', '''            p=k16_pack ? kio_scratch+(size_t)scratch++*c->cell : c->arena+key*c->cell;''')
    c=replace(c,'        kio_address[i]=p+skip;', '''        kio_address[i]=(k16_pack && keep[i]) ? c->arena+key*stride : p+skip;''')
    c=replace(c,'    const size_t live=(size_t)scratch*c->cell;', '''    GGML_ASSERT(scratch<=512);
    const size_t live=(size_t)scratch*c->cell;
    if (live>k16_staging_max) k16_staging_max=live;''')
    c=replace(c,'vacated[i] && !taken[i] && madvise(c->arena+i*c->cell,c->cell,MADV_DONTNEED)',
              '''vacated[i] && !taken[i] && (k16_pack ?
                k16_release(c->arena+i*stride,stride) :
                madvise(c->arena+i*c->cell,c->cell,MADV_DONTNEED))''')
    # Preserve the old, more conservative admission charge. No enlargement
    # of the active set on the strength of accounting changes.
    c=replace(c,'    kio_resident-=c->used*c->cell;', '''    k16_dense-=c->used*stride;
    k16_slots-=c->used;
    kio_resident-=c->used*c->cell;''')
    c=replace(c,'    kio_resident+=c->used*c->cell;', '''    kio_resident+=c->used*c->cell;
    k16_slots+=c->used;
    k16_dense+=c->used*stride;
    if (k16_dense>k16_peak) k16_peak=k16_dense;''')
    # k3_fill is partitioned by a disjoint job index. kio_address becomes
    # visible to consumers only after the existing GGML barrier.
    anchor='        // Validate a whole cold slice per tensor against its original mapping'
    c=replace(c,anchor,'''        if (k16_pack) {
            for (int i=begin;i<end;++i) {
                const struct kio_req *req=kio_q+i;
                unsigned char *target=kio_address[req->id];
                if (target==req->buf+req->skip) continue;
                GGML_ASSERT(kio_slots[slot].cell_of[req->id] && ((uintptr_t)target%32)==0);
                memcpy(target,req->buf+req->skip,s->stride);
                atomic_fetch_add(&k16_copies,1);
                atomic_fetch_add(&k16_bytes,s->stride);
            }
        }
'''+anchor)
    c=replace(c,'!memcmp(src,r.buf+r.skip,s->stride)','!memcmp(src,kio_address[r.id],s->stride)')
    c=replace(c,'    k15_report();',r'''    k15_report();
    GGML_ASSERT(k16_dense<=kio_resident);
    fprintf(stderr,"K16_PACK on=%d workers=%d records=%" PRIu64 " dense=%" PRIu64
            " charge=%" PRIu64 " peak_dense=%" PRIu64 " staging_max=%" PRIu64
            " copies=%" PRIu64 " bytes=%" PRIu64 " checks=%" PRIu64 "\n",
            k16_pack,lean_workers,k16_slots,k16_dense,kio_resident,k16_peak,k16_staging_max,
            atomic_load(&k16_copies),atomic_load(&k16_bytes),atomic_load(&kio_checks));''')
    p=replace(p,line,'K3_DISPATCH='+repr(c))
    p=replace(p,"K3_LEAN_IO='16',","K3_LEAN_IO=str(r.get('queue16',{}).get('workers',16)) if env.get('K16_POOL')=='1' else '16',")
    marker='import threading\n_stop37='
    return replace(p,marker,read('k16_pool.py').split('\n# RUNTIME\n',1)[1]+'\n\n'+marker)


# RUNTIME
def k16_pool_stats(log):
    keys='on workers records dense charge peak_dense staging_max copies bytes checks'.split()
    matches=re.findall('K16_PACK '+' '.join(key+r'=(\d+)' for key in keys),log)
    if not matches:
        return dict(verified=False)
    snap=dict(zip(keys,map(int,matches[-1])))
    snap.update(saved_payload_padding=snap['charge']-snap['dense'],
                verified=bool(snap['on']==1 and 0<snap['workers']<=32 and
                        0<snap['dense']<=snap['charge']<=6_361_055_232 and
                        snap['dense']<=snap['peak_dense']<=6_361_055_232 and
                        snap['bytes']>=snap['dense'] and snap['copies']>=snap['records']>0 and
                        0<snap['staging_max']<=512*544*1024 and snap['checks']>0))
    return snap
