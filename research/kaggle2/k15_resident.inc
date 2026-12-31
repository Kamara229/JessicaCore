// Sole planner, immutable GGUF, one server process. Use existing reader
// threads. First projection releases its compute workers as soon as its
// own requests finish. Other destinations are disjoint private buffers.
static int k15_on, k15_needs, k15_waiting, k15_async;
static uint64_t k15_issued, k15_used, k15_lost, k15_overlaps, k15_short;
static uint64_t k15_forecasts, k15_consumed, k15_forecast_bytes, k15_joins;
static int k15_first[48];  // previous first projection + 1 in each layer
static struct lean_item k15_future;
static unsigned char *k15_buffer;

static void k15_start(void) {
    const char *enabled=getenv("K15_LOOKAHEAD");
    k15_on=enabled && !strcmp(enabled,"1") && lean_workers>1 &&
        kio_dfd>=0 && (!k141_enabled || (k141_mode==K141_DIRECT && !k141_admit));
    if (k15_on) k15_buffer=kio_alloc(KIO_WIDTH);
}

// Publication after this drain is the only access to sibling and forecast
// contents by the planner. Never use a thread's pending bytes on a mismatch.
static void k15_drain(void) {
    if (!k15_async) return;
    pthread_mutex_lock(&lean_lock);
    if (lean_pending) ++k15_joins;
    while (lean_pending) pthread_cond_wait(&lean_finish,&lean_lock);
    pthread_mutex_unlock(&lean_lock);
    k15_async=0;
}

static void k15_expire(void) {
    k15_lost+=k15_future.bytes;
    k15_future.bytes=0;
}

static int k15_take(int slot, struct lean_item *it) {
    struct kio_req *d=&it->r, *q=&k15_future.r;
    if (!k15_future.bytes || slot!=k15_future.slot || d->id!=q->id ||
        d->offset!=q->offset || d->skip!=q->skip || d->length!=q->length) return 0;
    memcpy(d->buf+d->skip,q->buf+q->skip,k3_slots[slot].stride);
    it->bytes=k15_future.bytes;
    k15_used+=it->bytes;
    ++k15_consumed;
    k15_future.bytes=0;
    return 1;
}

// A single optional next-layer job in an otherwise unused reader slot.
// Restrict to a historically repeated, now nonresident expert. Never
// displace a resident or reroute the model. Stop after poor precision.
// This path is intentionally idle during unseen cold-start routes.
static void k15_predict(int layer,int *count) {
    if (!k15_buffer || !*count || *count>=lean_workers || *count>=LEAN_TOTAL ||
        layer>=47 || !k15_first[layer+1] || !lean_matched[layer+1] ||
        atomic_load(&k14_pressure) || (k15_forecasts>=8 && 4*k15_consumed<k15_forecasts)) return;
    const int slot=k15_first[layer+1]-1;
    const struct k3_cache_slot *s=k3_slots+slot;
    const struct kio_slot *c=kio_slots+slot;
    if (!s->base || !c->arena || s->page!=4096) return;
    int id=-1;
    unsigned best=0;
    for (int i=0;i<512;++i) {
        if (c->cell_of[i] || !s->retired[i] || !s->seen[i]) continue;
        const unsigned score=c->frequent[i]+c->recent[i];
        if (score>best) { best=score; id=i; }
    }
    if (id<0) return;
    const off_t off=s->offset+(off_t)((size_t)id*s->stride);
    const size_t skip=off%s->page, length=(skip+s->stride+s->page-1)/s->page*s->page;
    if (length>KIO_WIDTH) return;
    k15_future=(struct lean_item){{k15_buffer,off-(off_t)skip,length,skip,id},slot,0};
    struct lean_span *job=lean_spans+(*count)++;
    job->n=1;
    job->items[0]=&k15_future;
    ++k15_forecasts;
}

static void k15_report(void) {
    k15_drain();
    k15_expire();
    if (k15_on) {
        for (int j=0;j<lean_n;++j) if (lean_next[j].bytes) {
            k15_lost+=lean_next[j].bytes;
            ++lean_skipped;
            lean_discard_bytes+=lean_next[j].bytes;
            lean_next[j].bytes=0;
        }
    }
    GGML_ASSERT(k15_issued>=k15_used+k15_lost);
    fprintf(stderr,"K15_RESIDENT enabled=%d issued_bytes=%" PRIu64 " used_bytes=%" PRIu64
            " wasted_bytes=%" PRIu64 " pending_bytes=%" PRIu64 " overlaps=%" PRIu64
            " joins=%" PRIu64 " forecasts=%" PRIu64 " consumed=%" PRIu64
            " forecast_bytes=%" PRIu64 " short_jobs=%" PRIu64 "\n",
            k15_on,k15_issued,k15_used,k15_lost,k15_issued-k15_used-k15_lost,
            k15_overlaps,k15_joins,k15_forecasts,k15_consumed,k15_forecast_bytes,k15_short);
}
