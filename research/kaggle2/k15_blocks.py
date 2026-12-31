"""Known continuation, same immutable pool. Block costs never count as generation."""
from k37prepare import read, replace


def patch(p):
    marker='namespace k13block {'
    p=replace(p,marker,marker+r'''
// No secondary control during the frozen K13 test. K15 exercises a
// separate short prefix in the same private single-slot server as its seed.
static int split() {
    const char *root = std::getenv("K11_DIR");
    if (!root || !std::getenv("K13_BLOCKS")) return 32;
    FILE *f = std::fopen((std::string(root)+"/k15-prefix").c_str(),"r");
    if (!f) return 32;
    int n = 0;
    char extra;
    const int count = std::fscanf(f,"%3d %c",&n,&extra);
    std::fclose(f);
    return count == 1 && n >= 1 && n <= 16 ? n : 32;
}
''')
    mark='const int k13_width = k13block::width();'
    p=replace(p,mark,mark+'''
                    const int k15_split = k13_width ? k13block::split() : 32;''')
    for op in ('>=','==','>'):
        p=replace(p,'k13_pos'+op+'32','k13_pos'+op+'k15_split')
    p=replace(p,'batch.tokens[off].pos[0]>=32 && k13block::width()',
                'k13block::width() && batch.tokens[off].pos[0]>=k13block::split()')
    marker='import threading\n_stop37='
    source=read('k15_blocks.py').split('\n# RUNTIME\n',1)[1]
    p=replace(p,marker,source+'\n\n'+marker)
    compile(p,'k15-block-diagnostic','exec')
    return p


# RUNTIME
def k15_digest(seq):
    return hashlib.sha256(json.dumps(seq).encode()).hexdigest()


def k15_block_stats(width,split,expected,records,graphs,events):
    # The prefix emitted id[0]. Force id[0:8] and verify all eight logits
    # against id[1:9]. Account for argmax, never count the known continuation.
    if (width not in (1,2,4,8) or not 1<=split<=16 or len(expected)!=8 or len(records)*width!=8
            or len(events)!=len(records)+2 or any(len(e)!=9 or e[2]>e[3] for e in events)
            or events[0][:2]!=[0,split] or events[-1][:2]!=[2,1]
            or any(a[3]>b[2] for a,b in zip(events,events[1:]))
            or any(a['end_ns']>b['start_ns'] for a,b in zip(graphs,graphs[1:]))):
        raise ValueError('incomplete block trace')
    pos=0
    values=[]
    rows=[]
    for i,call in enumerate(events[:-1]):
        start=pos
        while pos<len(graphs) and graphs[pos]['end_ns']<=call[3]:
            pos+=1
        group=graphs[start:pos]
        ops,e=k11p_totals(group)
        if (not group or group[0]['start_ns']<call[2] or e['projections']!=144
                or sum(g['experts'] for g in group)!=144 or (i and not any(g['output']>0 for g in group))
                or max(g['batch'] for g in group)!=call[1] or sum(ops.values())>call[3]-call[2]
                or not 0<e['hits']+e['misses']<=1446*call[1]):
            raise ValueError('incomplete graph coverage')
        if not i:
            prefix_ms=(call[3]-call[2])/1e6
            prefix_bytes=e['bytes']
            continue
        offset,n,begin,done,end,*out=records[i-1]
        if (call[:4]!=[0,width,begin,done] or offset!=split+(i-1)*width or n!=width
                or not 0<begin<done<=end<=events[i+1][2] or len(out)!=width or min(out)<0):
            raise ValueError('incorrect block boundaries')
        values.extend(out)
        rows.append(dict(graphs=len(group),projections=e['projections'],verify_ns=done-begin,
                         select_ns=end-done,issued=e['bytes'],reload=e['reload_bytes'],
                         hits=e['hits'],misses=e['misses'],packed_ns=e['compute_ns'],
                         io_ns=e['lean_plan_ns']+e['fill_ns']+e['fill_wait_ns'],
                         attention_ns=ops['attention'],ple_ns=ops['ple'],sync_ns=ops['sync']))
    if pos!=len(graphs):
        raise ValueError('unused graph')
    def per(field):
        return sum(x[field] for x in rows)/8e6
    wrong=[i+1 for i,(a,b) in enumerate(zip(values,expected)) if a!=b]
    cost=per('verify_ns')+per('select_ns')
    return dict(width=width,positions=8,blocks=len(rows),verified=True,exact=not wrong,
                prefix_ms=prefix_ms,prefix_bytes=prefix_bytes,scored=False,coverage=rows,
                no_expert_reads=all(x['issued']==0 and x['misses']==0 for x in rows),
                first_mismatch=wrong[0] if wrong else None,mismatched_positions=len(wrong),
                token_sha256=k15_digest(values),verify_ms_per_position=per('verify_ns'),
                selection_ms_per_position=per('select_ns'),ideal_ms_per_position=cost,
                packed_ms=per('packed_ns'),io_ms=per('io_ns'),attention_ms=per('attention_ns'),
                ple_ms=per('ple_ns'),sync_ms=per('sync_ns'),read_MB_per_position=per('issued'),
                reload_MB_per_position=per('reload'),required_tokens_per_block_at_10=cost*width/100)


def k15_block_choice(rows):
    if (sorted(x['width'] for x in rows)!=[1,2,4,8] or not all(
            x.get('verified') and x.get('positions')==8 and 0<x.get('ideal_ms_per_position',0)<1e6
            for x in rows)):
        return False,0
    base,=[x for x in rows if x['width']==1]
    if not base['exact']:
        return True,0
    options=[x for x in rows if x['width']>1 and x['exact']
             and x['token_sha256']==base['token_sha256'] and x['routes_sha256']==base['routes_sha256']
             and x['ideal_ms_per_position']<.95*base['ideal_ms_per_position']]
    return True,min(options,key=lambda x:x['ideal_ms_per_position'])['width'] if options else 0


def k15_block_once(width,prefix,ids,until):
    ctl38('O')
    k11p_clear(root)
    control=root/'k13-width'
    split=root/'k15-prefix'
    scratch=root/'k13-argmax'
    route=root/'k14-route.bin'
    try:
        for path in (control,split,scratch,route):
            path.unlink(missing_ok=True)
        split.write_text(str(len(prefix)))
        control.write_text(str(width))
        body=dict(prompt=prefix+ids[:-1],temperature=0,seed=12345,n_predict=1,
                  return_tokens=True,stream=False,ignore_eos=True,cache_prompt=False)
        start=time.monotonic()
        result=k13_http('completion',body,until)
        wall=time.monotonic()-start
        times=result['timings']
        last=result.get('tokens')
        if (result.get('truncated') is not False or result.get('stop_type')!='limit'
                or times.get('cache_n')!=0 or times.get('predicted_n')!=1
                or times.get('draft_n',0) or not isinstance(last,list)
                or len(last)!=1 or type(last[0])!=int or last[0]<0):
            raise ValueError('unexpected completion state')
        records=[list(map(int,line.split())) for line in scratch.read_text().splitlines()]
        graphs=[json.loads(line) for line in (root/'k11-graphs.jsonl').read_text().splitlines()]
        events=[list(map(int,line.split())) for line in (root/'k11-server.txt').read_text().splitlines()]
        data=route.read_bytes()
        # On the prefix only the last logit is requested. Some graphs
        # prune its final expert projection to that row. All eight measured
        # positions explicitly request logits and must have full routes.
        if len(data) not in ((len(prefix)+8)*8,9*8):
            raise ValueError('incomplete route trace')
        item=k15_block_stats(width,len(prefix),ids[1:],records,graphs,events)
        off=k11_counts('baseline')
        if off['changed'] or off['peak_relative']:
            raise ValueError('recurrence active')
        item.update(wall_s=wall,recurrence=off,routes_sha256=hashlib.sha256(data[-8*8:]).hexdigest(),
                    final_sample_matches=(last[0]==records[-1][-1]==ids[-1]))
        item['exact'] &= item['final_sample_matches']
        return item
    finally:
        for path in (control,split,scratch,route):
            path.unlink(missing_ok=True)


def k15_blocks(prompt,ids,until):
    out=r['blocks15']=dict(scored=False,complete=False,selected=0,rows=[],
        scope='Teacher-forced continuation over the same eight known positions, excluding prefix.')
    try:
        if len(ids)!=9 or any(type(i)!=int or i<0 for i in ids):
            raise ValueError('expected nine reference tokens')
        prefix=k13_http('tokenize',dict(content=prompt,add_special=True,parse_special=True),until)['tokens']
        if not 1<=len(prefix)<=16 or any(type(i)!=int or i<0 for i in prefix):
            raise ValueError('invalid short prefix')
        out.update(prefix_tokens=len(prefix),prefix_sha256=k15_digest(prefix),
                   seed_sha256=k15_digest(ids),expected_sha256=k15_digest(ids[1:]))
        for width in (1,8,2,4):
            k14_budget(until,60)
            _k14_safe('k15_block')
            stream_sample('k15_block_'+str(width))
            try:
                item=k15_block_once(width,prefix,ids,until)
            except (ValueError,KeyError,IndexError,TypeError,OSError) as exc:
                item=dict(width=width,verified=False,exact=False,scored=False,error=type(exc).__name__)
                if isinstance(exc,ValueError):
                    item['reason']=str(exc) if str(exc) in (
                        'incomplete block trace','incomplete graph coverage','incorrect block boundaries',
                        'unused graph','incomplete route trace','unexpected completion state',
                        'recurrence active') else 'invalid evidence'
            out['rows'].append(item)
            emit('k15_block',**{k:v for k,v in item.items() if k!='coverage'})
            if ram_server.poll() is not None or not item['verified']:
                break
        out['complete'],out['selected']=k15_block_choice(out['rows'])
    finally:
        emit('k15_blocks_done',complete=out['complete'],selected=out['selected'],scored=False)
    return out
