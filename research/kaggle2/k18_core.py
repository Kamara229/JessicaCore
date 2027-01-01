"""Exact resident peer groups for every GGUF expert tensor. Single-owner, no future traces."""
import ast
from k37prepare import read,replace


def patch(p):
    line,=[v for v in p.splitlines() if v.startswith('K3_DISPATCH=')]
    c=ast.literal_eval(line.partition('=')[2])
    insertion='// Exact victim bank.'
    c=replace(c,insertion,read('k18_core.inc')+read('k18_spill.inc')+'\n'+insertion)
    c=replace(c,'        kio_scratch=kio_alloc','''        const char *shared=getenv("K18_CORE");
        k18_enabled=k17_enabled && shared && !strcmp(shared,"1");
        kio_scratch=kio_alloc''')
    # Each tensor's first request always uses the regular, independently
    # checked loader. Charge a separate cold contiguous read to its planner.
    c=replace(c,'    kl_plan();','''    if (k18_enabled && c->tick==1) k18_build(slot,s);
    kl_plan();''')
    c=replace(c,'if (!active[i]) k17_keep(','if (!active[i] && !k18_has(slot,i)) k17_keep(')
    c=replace(c,'if (k17_has(slot,id)) return 0;', 'if (k17_has(slot,id) || k18_has(slot,id)) return 0;')
    c=replace(c,'|| k17_has(other,i))','|| k17_has(other,i) || k18_has(other,i))')
    c=replace(c,'|| k17_has(slot,i) || !s->retired','|| k17_has(slot,i) || k18_has(slot,i) || !s->retired')
    marker='        if (repeat && k17_restore(slot,i,kio_address[i],stride)) {'
    c=replace(c,marker,'''        if (k18_has(slot,i)) {
            GGML_ASSERT(mode==3 && !k17_has(slot,i));
            k18_apply(slot,i,kio_address[i],stride,repeat);
            if (repeat) {
                GGML_ASSERT(k12_actual[decode]>=stride);
                k12_actual[decode]-=stride;
            }
            ++k3_hits;
            if (keep[i]) { ++k16_copies; k16_bytes+=stride; }
            continue;
        }
'''+marker)
    c=replace(c,'    unsigned tag, len;', '    unsigned tag, len, delta18;')
    c=replace(c,'        if (len) {\n            k17_unpack_record',r"""        if (e->tag && e->delta18) {
            GGML_ASSERT(k18_spill.live);
            --k18_spill.live;
        }
        const size_t offer=k18_offer(slot,data,n,len ? len : n);
        e->delta18=offer!=0;
        if (offer) {
            len=offer;
            memcpy(e->buf,k18_candidate,len);
            GGML_ASSERT(!memcmp(e->buf,k18_candidate,len));
        } else if (len) {
            k17_unpack_record""")
    c=replace(c,'    if (e->len==n) memcpy(dst,e->buf,n);',"""    if (e->delta18) {
        GGML_ASSERT(k18_spill.live);
        k18_correct(slot,e->buf,e->len,dst,n);
        --k18_spill.live;
        ++k18_spill.restored;
        k18_spill.restored_bytes+=n;
    } else if (e->len==n) memcpy(dst,e->buf,n);""")
    c=replace(c,'    k17_report();',r"""    k17_report();
    if (k18_enabled) fprintf(stderr,"K18_SPILL %" PRIu64 " %" PRIu64 " %" PRIu64
        " %" PRIu64 " %" PRIu64 " %" PRIu64 " %" PRIu64 "\n",
        k18_spill.offers,k18_spill.attempts,k18_spill.kept,k18_spill.live,k18_spill.narrower,
        k18_spill.restored,k18_spill.restored_bytes);""")
    c=replace(c,'    k17_report();','    k17_report();\n    k18_report();')
    p=replace(p,line,'K3_DISPATCH='+repr(c))
    # Report both novel expert requests and misses. A first request can
    # now hit a previously loaded peer. Never subtract preloads from cost.
    p=replace(p,"                and e['misses'] == e['first'] + e['reloads']",
              """                and count(e.get('first_hot18',0))
                and e.get('first_hot18',0)<=min(e['first'],e['hits'])
                and e['misses'] + e.get('first_hot18',0) == e['first'] + e['reloads']""")
    p=replace(p,"                and info['first']+info['reloads']==info['misses']",
              """                and info['first']+info['reloads']==info['misses']+k18_stats(logs).get('first',0)
                and k18_stats(logs).get('first',0)<=min(info['first'],info['hits'])""")
    p=replace(p,"            row['route_prefix_hash64']=str(stat['routes'])",
              """            stat['first_hot18']=k18_stats(log).get('first',0)
            row['expert']['first_hot18']=stat['first_hot18']-previous.get('first_hot18',0)
            row['route_prefix_hash64']=str(stat['routes'])""")
    p=replace(p,"    return dict(row,enabled=True,verified=k17_stats_check(row))",
              """    row['core_live']=k18_stats(log).get('extra_live',0)
    return dict(row,enabled=True,verified=k17_stats_check(row))""")
    p=replace(p,"s['live']*409600<=s['pages']",
              """0<=s.get('core_live',0)<=s['live']
                and s['live']*409600-s.get('core_live',0)*(409600-52800)<=s['pages']""")
    marker='import threading\n_stop37='
    return replace(p,marker,read('k18_core.py').split('\n# RUNTIME\n',1)[1]+'\n\n'+marker)


# RUNTIME
_K18_FIELDS=('groups q xxs small records verified sparse raw stored pages loaded first repeats '
             'corrections restored nonzero read_ns build_ns apply_ns directory').split()


_K18_AUX='extra_offers extra_attempts extra_kept extra_live extra_saved extra_hits extra_bytes'.split()


def k18_stats(log):
    import re
    events=re.findall('K18_CORE '+' '.join([r'(\d+)']*len(_K18_FIELDS))+r'\n',log)
    if not events:
        return dict(enabled=False)
    aux=re.findall('K18_SPILL '+r' '.join([r'(\d+)']*7)+r'\n',log)
    if len(events)!=len(aux):
        raise ValueError('K18 incomplete paired bank counters')
    return dict(zip(_K18_FIELDS,map(int,events[-1])),enabled=True,**dict(zip(_K18_AUX,map(int,aux[-1]))))


def k18_check(s,full=True):
    if s.get('enabled') is not True or any(type(s.get(k))!=int or s[k]<0 for k in _K18_FIELDS+_K18_AUX):
        raise ValueError('K18 peer bank missing')
    counts=(s['q'],s['xxs'],s['small'])
    raw=sum(n*t for n,t in zip(counts,(460800,422400,524800)))*8
    n,h=s['groups'],s['first']+s['repeats']
    if not (0<n==sum(counts)<=144 and s['records']==s['verified']==8*n
            and raw==s['raw']<=s['loaded']<=raw+8191*n
            and 0<s['directory']<=65536 and s['pages']%4096==0
            and raw//8<=s['stored']<=raw and s['stored']<=s['pages']<=s['stored']+4095*n
            and s['pages']<=523_000_000 and s['sparse']<=7*n
            and s['nonzero']<=raw*7//8 and (s['stored']<raw)==bool(s['sparse'])
            and s['first']<=8*n and s['corrections']<=h
            and 422400*h<=s['restored']<=524800*h and bool(s['apply_ns'])==bool(h)
            and min(s['read_ns'],s['build_ns'])>0):
        raise ValueError('K18 peer accounting')
    if not (s['extra_hits']+s['extra_live']<=s['extra_kept']<=s['extra_attempts']<=s['extra_offers']
            and s['extra_live']<=16*n and s['extra_kept']<=s['extra_saved']<=s['extra_kept']*459200
            and 422400*s['extra_hits']<=s['extra_bytes']<=524800*s['extra_hits']):
        raise ValueError('K18 spill accounting')
    if full and counts!=(48,71,25):
        raise ValueError('K18 tensor coverage')
    return True
