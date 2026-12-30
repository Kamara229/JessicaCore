"""Local Pool: allocate a fixed packed-byte budget by observed reuse.

K11-96 retained 6,361,055,232 B at peak for the pinned 144 projections.
Run 52564005036 saw 51.5% decode misses in layer 0 vs ~5.2% in 15 and 31.
Miss rate alone needn't predict benefit. Measure *avoided* logical loads at
several capacities online. No saved expert identities or request-specific data.
"""
import ast

from k37prepare import replace

BUDGET = 6_361_055_232

POLICY = r"""
// Sole planner, same ranking and routes as K11. Each uint16 holds nine
// membership bits. No extra weight copies, prefetches or model calls.
enum { K12_LEVELS=9, K12_MIN=48, K12_STEP=16, K12_BASE=3 };
#define K12_CAP UINT64_C(6361055232)
static uint64_t k12_capacity=K12_CAP;
static uint16_t k12_mask[144][512];
static uint64_t k12_hits[48][K12_LEVELS];
static uint64_t k12_actual[2], k12_shadow[2];
static unsigned k12_single, k12_updated, k12_updates, k12_layers[48];

static unsigned k12_size(unsigned tier) {
    return K12_MIN + K12_STEP*tier;
}

static void k12_rebalance(void) {
    uint64_t cell[48]={0}, total=0;
    unsigned tier[48]={0};
    for (int s=0;s<144;++s) {
        if (!kio_slots[s].cell) return;
        cell[s/3]+=kio_slots[s].cell;
        total+=kio_slots[s].cell;
    }
    const uint64_t budget=total*96<K12_CAP ? total*96 : K12_CAP;
    GGML_ASSERT(total*K12_MIN<=budget && k12_size(K12_LEVELS-1)<=KIO_MAX);
    k12_capacity=budget;
    uint64_t spare=budget-total*K12_MIN;
    // Greedy increments by discounted saved payload bytes per arena byte.
    // Look past a flat tier to handle non-concave measured hit curves.
    // A weak diminishing prior (one hit per projection per tier difference)
    // breaks ties toward uniform capacity when evidence is sparse.
    for (;;) {
        int layer=-1;
        double best=-1;
        for (int l=0;l<48;++l) {
            unsigned a=tier[l];
            for (unsigned b=a+1;b<K12_LEVELS;++b) {
                const uint64_t cost=cell[l]*K12_STEP*(b-a);
                if (cost>spare) break;
                const double saved=(double)k12_hits[l][b]-(double)k12_hits[l][a];
                const double value=saved/cost+(2*K12_LEVELS-a-b)/(2.0*K12_STEP);
                if (value>best) { best=value; layer=l; }
            }
        }
        if (layer<0) break;
        spare-=cell[layer]*K12_STEP;
        ++tier[layer];
    }
    for (int l=0;l<48;++l) {
        k12_layers[l]=k12_size(tier[l]);
        for (unsigned t=0;t<K12_LEVELS;++t)
            k12_hits[l][t]=k12_hits[l][t]*3/4;
    }
    ++k12_updates;
    k12_updated=k12_single;
}

static unsigned k12_limit(int slot, bool decode) {
    if (kio_calls%144==0 && k12_single-k12_updated>=32) k12_rebalance();
    if (decode && slot==0) ++k12_single;
    const struct kio_slot *c=kio_slots+slot;
    const unsigned want=k12_updates ? k12_layers[slot/3] : 96;
    // Donors may occur later in graph order. Grow only from bytes already
    // available; no transient double allocation during a redistribution.
    GGML_ASSERT(kio_resident<=k12_capacity && c->cell>0);
    uint64_t room=(k12_capacity-kio_resident)/c->cell+c->used;
    return room<want ? (unsigned)room : want;
}

// Rank the union once. Filter independently: a shadow-only expert cannot
// enter the real pool, nor can one shadow warm another. No ghost pointers.
static unsigned k12_filter(int slot, bool decode, const uint8_t active[512],
                           struct kio_key *order, unsigned n) {
    unsigned used[K12_LEVELS]={0}, live=0;
    const struct kio_slot *c=kio_slots+slot;
    const struct k3_cache_slot *s=k3_slots+slot;
    for (unsigned j=0;j<n;++j) {
        const unsigned id=order[j].id;
        const unsigned prev=k12_mask[slot][id];
        if (active[id] || c->cell_of[id]) order[live++]=order[j];
        if (active[id] && s->seen[id]) {
            if (!(prev & (1u<<K12_BASE))) k12_shadow[decode]+=s->stride;
            if (!c->cell_of[id]) k12_actual[decode]+=s->stride;
            if (decode) for (unsigned t=0;t<K12_LEVELS;++t)
                if (prev & (1u<<t)) k12_hits[slot/3][t]+=s->stride;
        }
        unsigned next=0;
        for (unsigned t=0;t<K12_LEVELS;++t) {
            if ((active[id] || (prev & (1u<<t))) && used[t]<k12_size(t)) {
                ++used[t];
                next|=1u<<t;
            }
        }
        k12_mask[slot][id]=(uint16_t)next;
    }
    return live;
}
"""

REPORT = r"""
    if (k3_mode()==3) {
        GGML_ASSERT(kio_max_resident<=k12_capacity && k12_actual[0]+k12_actual[1]==k3_reload_bytes);
        char layers[48*4+1];
        size_t off=0;
        for (int l=0;l<48;++l) {
            int n=snprintf(layers+off,sizeof layers-off,"%s%u",l ? "," : "",k12_updates ? k12_layers[l] : 96);
            GGML_ASSERT(n>0 && (size_t)n<sizeof layers-off);
            off+=(size_t)n;
        }
        fprintf(stderr,"K12_POOL single=%" PRIu64 " batch=%" PRIu64
                " shadow96_single=%" PRIu64 " shadow96_batch=%" PRIu64 " updates=%u layers=%s\n",
                k12_actual[1],k12_actual[0],k12_shadow[1],k12_shadow[0],k12_updates,layers);
    }
"""

SUMMARY = r"""
K12_FIELDS=('single','batch','shadow96_single','shadow96_batch')
K12_PATTERN=re.compile('K12_POOL '+' '.join(k+r'=(\d+)' for k in K12_FIELDS)+
                       r' updates=(\d+) layers=([0-9,]+)\n')

def k12_state(log, previous, witness):
    values=K12_PATTERN.findall(log)
    if not values:
        raise ValueError('missing K12 pool witness')
    *totals,updates,levels=values[-1]
    current=dict(zip(K12_FIELDS,map(int,totals)))
    delta={k:current[k]-previous.get(k,0) for k in K12_FIELDS}
    limits=list(map(int,levels.split(',')))
    if (len(limits)!=48 or any(n not in range(48,177,16) for n in limits)
        or min(delta.values())<0 or current['single']+current['batch']!=witness.get('reload_bytes')):
        raise ValueError('inconsistent K12 pool witness')
    return current, dict(delta,updates=int(updates),planned_cells_per_projection=limits)

"""


def patch(payload: str) -> str:
    line, = [x for x in payload.splitlines() if x.startswith('K3_DISPATCH=')]
    c=ast.literal_eval(line.split('=',1)[1])
    c=replace(c,'static unsigned kl_target=140;',
              'static const unsigned kl_target=96; // Byte-equivalent average, not a per-layer limit.')
    a=c.index('// "pool" retains')
    b=c.index('    if (kio_calls%144==0) {\n        const char *path=',a)
    c=replace(c,c[a:b],POLICY+'''
static unsigned kio_limit(int mode, int slot, bool decode) {
    if (mode==3) return k12_limit(slot,decode);
''')
    c=replace(c,'const unsigned limit=kio_limit(mode);','const unsigned limit=kio_limit(mode,slot,decode);')
    c=replace(c,'        if (active[i] || c->cell_of[i]) {',
                '        if (active[i] || c->cell_of[i] || (mode==3 && k12_mask[slot][i])) {')
    seam='    qsort(order,n,sizeof *order,kio_order);'
    c=replace(c,seam,seam+'\n    if (mode==3) n=k12_filter(slot,decode,active,order,n);')
    # A contraction may leave holes below hot high-numbered slots.
    # Release evicted pages before lean_plan touches new destinations.
    issue='    kl_plan();\n    lean_plan(slot,active);\n'
    c=replace(c,issue,'')
    seam='    kio_resident-=c->used*c->cell;'
    c=replace(c,seam,issue+seam)
    seam='    if (kio_calls%144) return;'
    c=replace(c,seam,seam+REPORT)
    p=replace(payload,line,'K3_DISPATCH='+repr(c))
    p=replace(p,'def snapshot_io(logs):',SUMMARY+'def snapshot_io(logs):')
    p=replace(p,"        run['cache_policy']=dict(name='decayed_frequency',decode_first=True,",
              """        pool_previous={}
        run['cache_policy']=dict(name='layer_reuse',decode_first=True,
                                 arena_cap_bytes=6361055232,reference_slots=96,
                                 target='byte_equivalent_average',
                                 shadow='metadata_only_logical_reload_bytes',
                                 single='one input token, may include a prompt tail',""")
    seam="            row['route_prefix_hash64']=str(stat['routes'])"
    p=replace(p,seam,seam+"""
            pool_previous,row['pool_budget']=k12_state(log,pool_previous,stat)
            if counters['peak']>6361055232:
                raise ValueError('K12 pool budget exceeded')""")
    compile(p,'k12-pool','exec')
    return p
