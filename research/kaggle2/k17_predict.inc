// Worker zero, before any mutation of this projection's cache. Pure shadow
// state. Never hand a proposal to the reader, router, sampler or cache.
struct k17_history {
    uint16_t score[512], previous[12], proposed[12];
    unsigned count;
};
static struct k17_history k17_hist[144];
static struct {
    unsigned ready, opportunities, misses, first, recurrent_hits, last_hits;
    unsigned recurrent_found, last_found;
    uint64_t bytes, recurrent_bytes, last_bytes;
} k17_stats;

static int k17_shadow(void) {
    static int enabled=-1;
    if (enabled<0) {
        const char *on=getenv("K17_PREDICT");
        enabled=on && !strcmp(on,"1");
    }
    return enabled;
}

static int k17_missing(int slot,unsigned id) {
    if (kio_slots[slot].cell_of[id]) return 0;
#ifdef K17_SECOND
    if (k17_has(slot,id)) return 0;
#endif
    return 1;
}

static void k17_observe(int slot,const uint8_t active[512],bool decode) {
    if (!k17_shadow()) return;
    struct k17_history *h=k17_hist+slot;
    // Multi-position prefill resets all projections, including a pruned final layer. No learning from the
    // teacher-forced block diagnostic can cross the next such boundary.
    if (!decode) { memset(k17_hist,0,sizeof k17_hist); return; }
    const struct k3_cache_slot *s=k3_slots+slot;
    // Scores were frozen at the end of the previous call to this slot.
    if (h->count) {
        ++k17_stats.ready;
        k17_stats.opportunities+=h->count;
        for (unsigned j=0;j<h->count;++j) {
            unsigned x=h->proposed[j], y=h->previous[j];
            if (active[x]) {
                ++k17_stats.recurrent_hits;
                if (k17_missing(slot,x)) {
                    ++k17_stats.recurrent_found;
                    k17_stats.recurrent_bytes+=s->stride;
                }
            }
            if (active[y]) {
                ++k17_stats.last_hits;
                if (k17_missing(slot,y)) {
                    ++k17_stats.last_found;
                    k17_stats.last_bytes+=s->stride;
                }
            }
        }
    }
    unsigned count=0;
    for (unsigned i=0;i<512;++i) {
        h->score[i]=(uint16_t)((3u*h->score[i])/4u+(active[i] ? 256u : 0u));
        if (!active[i]) continue;
        if (k17_missing(slot,i)) {
            ++k17_stats.misses;
            k17_stats.first+=!s->seen[i];
            k17_stats.bytes+=s->stride;
        }
        if (count<12) h->previous[count]=(uint16_t)i;
        ++count;
    }
    // Keep the same proposal count as the preceding real route. Equal
    // scores favor lower IDs. No decoder can see another slot's state.
    h->count=count<=12 ? count : 0;
    if (!h->count) return;
    unsigned used=0;
    for (unsigned i=0;i<512;++i) {
        unsigned score=h->score[i];
        if (!score) continue;
        unsigned j=used;
        if (j==h->count) {
            if (score<=h->score[h->proposed[j-1]]) continue;
            --j;
        } else ++used;
        while (j && score>h->score[h->proposed[j-1]]) {
            h->proposed[j]=h->proposed[j-1];
            --j;
        }
        h->proposed[j]=(uint16_t)i;
    }
}

static void k17_snapshot(void) {
    if (!k17_shadow()) return;
    fprintf(stderr,"K17_SHADOW %u %u %u %u %u %u %u %u %" PRIu64 " %" PRIu64 " %" PRIu64 "\n",
            k17_stats.ready,k17_stats.opportunities,k17_stats.misses,k17_stats.first,
            k17_stats.recurrent_hits,k17_stats.last_hits,k17_stats.recurrent_found,k17_stats.last_found,
            k17_stats.bytes,k17_stats.recurrent_bytes,k17_stats.last_bytes);
    memset(&k17_stats,0,sizeof(k17_stats));
}
