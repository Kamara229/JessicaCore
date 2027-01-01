"""Exact cold tier for evictions. Keep normal reads and logical hit accounting disjoint."""
import ast
from k37prepare import read,replace


def patch(p):
    line,=[v for v in p.splitlines() if v.startswith('K3_DISPATCH=')]
    c=ast.literal_eval(line.split('=',1)[1])
    marker='static void lean_plan(int slot, const uint8_t active[512]);'
    c=replace(c,marker,read('k17_victim.inc')+'\n'+marker)
    c=replace(c,'        kio_scratch=kio_alloc','''        const char *second=getenv("K17_BANK");
        k17_enabled=k16_pack && mode==3 && second && !strcmp(second,"1");
        kio_scratch=kio_alloc''')
    c=replace(c,'            vacated[key]=1;', '''            if (!active[i]) k17_keep(slot,i,p,active,stride);
            vacated[key]=1;''')
    count="""        ++k3_misses;
        if (repeat) { ++k3_reload; k3_reload_bytes+=stride; }
"""
    c=replace(c,count,'')
    ins='        kio_q[kio_n++]=(struct kio_req){p,off-(off_t)skip,length,skip,(int)i};'
    c=replace(c,ins,'''        if (repeat && k17_restore(slot,i,kio_address[i],stride)) {
            GGML_ASSERT(mode==3 && k12_actual[decode]>=stride);
            k12_actual[decode]-=stride;
            ++k3_hits;
            if (keep[i]) { ++k16_copies; k16_bytes+=stride; }
            continue;
        }
'''+count+ins)
    c=replace(c,'if (!active[i] || kio_slots[other].cell_of[i])',
              'if (!active[i] || kio_slots[other].cell_of[i] || k17_has(other,i))')
    c=replace(c,'if (c->cell_of[i] || !s->retired[i]','if (c->cell_of[i] || k17_has(slot,i) || !s->retired[i]')
    c=replace(c,'    k15_report();','    k15_report();\n    k17_report();')
    p=replace(p,line,'K3_DISPATCH='+repr(c))
    marker='import threading\n_stop37='
    return replace(p,marker,read('k17_victim.py').split('\n# RUNTIME\n',1)[1]+'\n\n'+marker)


# RUNTIME
def k17_stats(log):
    import re
    keys='records trials packed checked raw_bytes saved_bytes hits packed_hits hit_bytes live pages peak_pages'.split()
    values=re.findall('K17_VICTIM '+' '.join([r'(\d+)']*len(keys))+r'\n',log)
    if not values:
        return dict(enabled=False,verified=False)
    row=dict(zip(keys,map(int,values[-1])))
    return dict(row,enabled=True,verified=k17_stats_check(row))


def k17_stats_check(s):
    n,h=s['records'],s['hits']
    return bool(0<=s['packed_hits']<=min(h,s['packed']) and h<=n==s['checked']
                and 0<=s['packed']<=s['trials']<=n and 0<=s['live']<=min(n-h,144*16)
                and s['packed']<=s['saved_bytes']<=s['packed']*51200
                and 422400*n<=s['raw_bytes']<=524800*n and 422400*h<=s['hit_bytes']<=524800*h
                and s['live']*409600<=s['pages']<=s['peak_pages']<=16*144*528384
                and s['pages']%4096==s['peak_pages']%4096==0)
