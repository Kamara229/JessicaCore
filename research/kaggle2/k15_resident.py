"""Kamara 1.5 asynchronous sibling dispatch and bounded next-layer lookahead."""
import ast
from k37prepare import read,replace


def patch(payload):
    line, = [x for x in payload.splitlines() if x.startswith('K3_DISPATCH=')]
    c=ast.literal_eval(line.split('=',1)[1])
    marker='static void lean_read(struct lean_span *span) {'
    c=replace(c,marker,read('k15_resident.inc')+'\n'+marker)
    c=replace(c,'struct lean_span {','struct lean_span {\n    size_t transferred;')
    c=replace(c,'    if (got<0 || (size_t)got<min_bytes) {',
              '''    span->transferred=got>0 ? (size_t)got : 0;
    if (got<0 || (size_t)got<min_bytes) {''')
    c=replace(c,'        if (--lean_pending==0) pthread_cond_signal(&lean_finish);',
              '''        const int active=span-lean_spans<k15_needs;
        if (active) --k15_waiting;
        else if (k15_on) {
            k15_issued+=span->transferred;
            if (span->items[0]==&k15_future) k15_forecast_bytes+=span->transferred;
            if (!span->items[0]->bytes) {
                ++k15_short;
                k15_lost+=span->transferred;
            }
        }
        --lean_pending;
        if (!lean_pending || (active && !k15_waiting)) pthread_cond_signal(&lean_finish);''')
    c=replace(c,'    pthread_attr_destroy(&attr);\n}\n\nstatic void lean_enqueue',
              '    pthread_attr_destroy(&attr);\n    k15_start();\n}\n\nstatic void lean_enqueue')
    # Mark only actual repeats, never speculative IDs, as future candidates.
    c=replace(c,'        if (repeat) ++k3_repeats;', '        if (repeat) { ++k3_repeats; s->retired[i]=1; }')
    c=replace(c,'    memset(lean_ready,0,sizeof lean_ready);',
              '    k15_drain();\n    memset(lean_ready,0,sizeof lean_ready);')
    c=replace(c,'            ++lean_skipped;\n            lean_discard_bytes+=lean_next[i].bytes;',
              '''            ++lean_skipped;
            if (k15_on) k15_lost+=lean_next[i].bytes;
            lean_discard_bytes+=lean_next[i].bytes;''')
    c=replace(c,'            next->bytes=0;', '''            if (k15_on) k15_used+=next->bytes;
            next->bytes=0;''')
    c=replace(c,'        } else lean_enqueue(cur,&count);',
              '        } else if (!k15_take(slot,cur)) lean_enqueue(cur,&count);')
    c=replace(c,'    if (first && lean_matched[layer]) {',
              '''    const int needs=count;
    if (first) {
        k15_expire();
        k15_first[layer]=slot+1;
    }
    if (first && lean_matched[layer]) {''')
    c=replace(c,'    if (previous>lean_n && madvise(',
              '''    if (first && k15_on) k15_predict(layer,&count);
    if (previous>lean_n && madvise(''')
    c=replace(c,'        lean_cursor=0;', '''        k15_needs=k15_waiting=needs;
        lean_cursor=0;''')
    c=replace(c,'        while (lean_pending) pthread_cond_wait(&lean_finish,&lean_lock);',
              '''        const int early=k15_on && !atomic_load(&k14_pressure) && kio_calls%144;
        while (early ? k15_waiting : lean_pending) pthread_cond_wait(&lean_finish,&lean_lock);
        if (lean_pending) {
            ++k15_overlaps;
            k15_async=1;
        }''')
    c=replace(c,'    if (kio_calls%144) return;', '    if (kio_calls%144) return;\n    k15_report();')
    p=replace(payload,line,'K3_DISPATCH='+repr(c))
    # A read can complete between two MoE calls. Attribute all completed
    # bytes to the first worker-zero snapshot that sees them, exactly once.
    p=replace(p,'static uint64_t k11e_lean, k11e_wait, k11e_scale_wait;',
              '''static uint64_t k11e_lean, k11e_wait, k11e_scale_wait;
static uint64_t k15_last_calls, k15_last_bytes;''')
    p=replace(p,'        e_calls=atomic_load(&kl_calls);\n        e_bytes=atomic_load(&kl_bytes);',
              '        e_calls=k15_last_calls;\n        e_bytes=k15_last_bytes;')
    p=replace(p,'        const uint64_t values[K11E_COUNT]={',
              '''        k15_last_calls=atomic_load(&kl_calls);
        k15_last_bytes=atomic_load(&kl_bytes);
        const uint64_t values[K11E_COUNT]={''')
    p=replace(p,'            atomic_load(&kl_calls)-e_calls,','            k15_last_calls-e_calls,')
    p=replace(p,'            atomic_load(&kl_bytes)-e_bytes,','            k15_last_bytes-e_bytes,')
    p=replace(p,'def local_io(logs):',read('k15_resident.py').split('\n# RUNTIME\n',1)[1]+'\n\ndef local_io(logs):')
    compile(p,'k15-resident','exec')
    return p


# RUNTIME
def k15_witness(logs):
    fields='enabled issued_bytes used_bytes wasted_bytes pending_bytes overlaps joins forecasts consumed forecast_bytes short_jobs'.split()
    matches=re.findall('K15_RESIDENT '+' '.join(key+r'=(\d+)' for key in fields),logs)
    if not matches:
        return dict(verified=False,enabled=False,reason='missing_K15_RESIDENT')
    row=dict(zip(fields,map(int,matches[-1])))
    issued=row['issued_bytes']
    valid=(row['enabled'] in (0,1) and not row['pending_bytes'] and
           issued==row['used_bytes']+row['wasted_bytes'] and row['forecast_bytes']<=issued
           and row['consumed']<=row['forecasts'] and row['joins']<=row['overlaps']
           and (row['enabled'] or not any(row.values())))
    row.update(enabled=bool(row['enabled']),verified=bool(valid))
    return row
