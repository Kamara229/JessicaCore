"""Change only which packed slices the local Pool keeps between dispatches."""

import ast

from k37prepare import replace


SCORES = r"""        if (mode==3) {
            // Each projection has its own histories, including non-residents.
            // Age once per dispatch. A prompt-only singleton is weaker than
            // a decode access. Several occurrences in a prompt still matter.
            const unsigned weight=decode ? (active[i] ? 16u : 0u) :
                                  (active[i]<2 ? active[i] : 4u*active[i]);
            c->recent[i]=c->recent[i]*15/16+64*weight;
            c->frequent[i]=c->frequent[i]*127/128+8*weight;
        } else if (mode==4) {"""

PRIORITY = r"""            unsigned priority=c->recent[i]+c->frequent[i];
            // Histories are bounded by 16384 each. Admit current decode
            // routes first; retain the existing last-touch tie breaker.
            if (mode==3 && decode && active[i]) priority+=65536u;"""

CELL = r"""        // Only the alignments actually present in this tensor matter.
        // Reserve a full aligned read even for the slice ending at EOF.
        for (size_t i=0;i<512;++i) {
            const size_t skip=(s->offset+(off_t)(i*stride))%page;
            const size_t length=(skip+stride+page-1)/page*page;
            if (length>c->cell) c->cell=length;
        }
        if (!c->cell || c->cell>KIO_WIDTH) return false;"""

TRIM = r"""    // The previous operation has passed its GGML barrier. All live
    // scratch destinations (including copied hits) form one packed prefix.
    const size_t live=(size_t)scratch*c->cell;
    if (kl_scratch_bytes>live &&
        madvise(kio_scratch+live,kl_scratch_bytes-live,MADV_DONTNEED))
        ++k3_advice_errors;
    else kl_scratch_bytes=live;
    kl_plan();"""


def patch_dispatch(src):
    src=replace(src,'kio_plan(int slot, const uint8_t active[512], int mode)',
                'kio_plan(int slot, const uint8_t active[512], int mode, bool decode)')
    src=replace(src,'return kio_plan(slot,active,mode);',
                'return kio_plan(slot,active,mode,ids->ne[1]==1);')
    src=replace(src,'        if (mode==4) {',SCORES)
    src=replace(src,'            unsigned priority=mode==3 ? c->last[i] : c->recent[i]+c->frequent[i];',
                PRIORITY)
    src=replace(src,'        c->cell=((stride+2*page-2)/page)*page;',CELL)
    src=replace(src,'static unsigned kl_target=140;',
                'static unsigned kl_target=140;\nstatic size_t kl_scratch_bytes;')
    src=replace(src,'scratch++*KIO_WIDTH+skip','scratch++*c->cell+skip')
    src=replace(src,'scratch++*KIO_WIDTH;','scratch++*c->cell;')
    # A partial direct read may lack part of the slice even after the
    # vector retry. Refill from its beginning with the existing buffered
    # loop. Keep the direct-only witness honest and count retry traffic.
    src=replace(src,'if (n<0 && (errno==EINVAL || errno==ENOTSUP || errno==EOPNOTSUPP)) {',
                '''if (n>=0 && (size_t)n<r.skip+s->stride) {
                        atomic_fetch_add(&kl_fallbacks,1);
                        atomic_store(&kio_no_direct,1);
                        n=-1;
                    } else if (n<0 && (errno==EINVAL || errno==ENOTSUP || errno==EOPNOTSUPP)) {''')
    return replace(src,'    kl_plan();',TRIM)


def patch_cache(p: str) -> str:
    """Keep the 112–140 cgroup controller, read queue and arithmetic unchanged."""
    line,=[x for x in p.splitlines() if x.startswith('K3_DISPATCH=')]
    src=patch_dispatch(ast.literal_eval(line.split('=',1)[1]))
    p=replace(p,line,'K3_DISPATCH='+repr(src))
    p=replace(p,"        run['local_startup_io']=last_local",
              """        run['local_startup_io']=last_local
        run['cache_policy']=dict(name='decayed_frequency',decode_first=True,
                                 recent_decay='15/16',frequent_decay='127/128',
                                 compact_scratch=True)""")
    compile(p,'lean-cache','exec')
    return p
