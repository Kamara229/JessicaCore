"""All-logit verification cost on a private, greedy continuation. Never scored as generation."""
import hashlib
import json
import statistics


K13_BLOCK_HELPER = r'''
namespace k13block {
static int width() {
    static const bool enabled = std::getenv("K13_BLOCKS") != nullptr;
    if (!enabled) return 0;
    const char * root = std::getenv("K11_DIR");
    if (!root) return 0;
    FILE * f = std::fopen((std::string(root)+"/k13-width").c_str(),"r");
    if (!f) return 0;
    int n = 0;
    const int read_n = std::fscanf(f,"%d",&n);
    std::fclose(f);
    return read_n==1 && (n==1 || n==2 || n==4 || n==8 || n==16) ? n : 0;
}
// Only in the block probe, on the same machine as the model. The file is
// removed after each check. No logits or token IDs enter reports or logs.
static void record(llama_context * ctx, const llama_vocab * vocab, int start, int count, long long begin, long long done) {
    const int n_vocab = llama_vocab_n_tokens(vocab);
    if (count<1 || count>16 || n_vocab<1) return;
    int best[16] = {};
    const long long select_begin = k11timing::now();
    for (int j=0;j<count;++j) {
        const float * v = llama_get_logits_ith(ctx,j);
        if (!v) return;
        best[j] = (int)(std::max_element(v,v+n_vocab)-v);
        // Same EOG suppression as the reference request with ignore_eos.
        if (llama_vocab_is_eog(vocab,best[j])) {
            int pick = -1;
            for (int i=0;i<n_vocab;++i)
                if ((pick<0 || v[i]>v[pick]) && !llama_vocab_is_eog(vocab,i)) pick=i;
            if (pick<0) return;
            best[j] = pick;
        }
    }
    const long long end = done + (k11timing::now()-select_begin);
    FILE * f = std::fopen((std::string(std::getenv("K11_DIR"))+"/k13-argmax").c_str(),"a");
    if (!f) return;
    std::fprintf(f,"%d %d %lld %lld %lld",start,count,begin,done,end);
    for (int j=0;j<count;++j) std::fprintf(f," %d",best[j]);
    std::fprintf(f,"\n");
    std::fclose(f);
}
}
'''


def k13_patch_blocks(src):
    path=src/'tools/server/server-context.cpp'
    body=path.read_text()
    def sub(a,b):
        nonlocal body
        if body.count(a)!=1:
            raise ValueError('unexpected block timing anchor '+a[:48])
        body=body.replace(a,b)
    marker='constexpr int HTTP_POLLING_SECONDS = 1;'
    sub(marker,K13_BLOCK_HELPER+'\n'+marker)
    marker='static common_speculative_output_limits server_output_limits(const common_params & params) {'
    sub(marker,marker+'''
    if (std::getenv("K13_BLOCKS")) return { params.n_batch, params.n_batch };''')
    # One private server, --parallel 1. First 32 prompt tokens build the
    # prefix normally. Then force a separate, synchronous batch for each B.
    marker='                    bool do_checkpoint = params_base.n_ctx_checkpoints > 0;'
    sub(marker,'''                    const int k13_width = k13block::width();
                    bool do_checkpoint = !k13_width && params_base.n_ctx_checkpoints > 0;''')
    marker='''                        slot.set_batch_decision(batch, slot.prompt.n_tokens());
                        slot.prompt.tokens.push_back(cur_tok);'''
    sub(marker,marker+'''
                        if (k13_width) {
                            const auto k13_pos = slot.prompt.n_tokens();
                            if (k13_pos>=32) batch.set_output(batch.size()-1,true);
                            if (k13_pos==32 || (k13_pos>32 && batch.size()>=k13_width)) break;
                        }''')
    marker='                          (int)batch.view.size(), k11p_begin, k11timing::now());'
    call='        k11timing::record(ret ? -1 : batch.tokens[off].is_prompt ? 0 : 1,'
    sub(call,'        const auto k13_done = k11timing::now();\n'+call)
    sub(marker,marker.replace('k11timing::now()', 'k13_done')+'''
        if (!ret && batch.tokens[off].is_prompt && batch.tokens[off].pos[0]>=32 && k13block::width()) {
            k13block::record(ctx_tgt,vocab,batch.tokens[off].pos[0],
                             (int)batch.view.size(),k11p_begin,k13_done);
        }''')
    path.write_text(body)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def k13_analyze_blocks(width,expected,records,graphs):
    # Count a matched prefix once, not as additional decoded tokens. For
    # widths above one, teacher forcing is an optimistic full-acceptance case.
    if width not in (1,2,4,8,16) or len(expected)!=64 or len(records)*width!=64:
        raise ValueError('incomplete block coverage')
    times=[]
    rows=[]
    got=[]
    previous=0
    for j,record in enumerate(records):
        start,n,begin,done,end,*out=record
        if (n!=width or start!=32+j*width or len(out)!=width or
                not previous<begin<done<=end or min(out)<0):
            raise ValueError('invalid block boundaries')
        previous=end
        group=[g for g in graphs if begin<=g['start_ns'] and g['end_ns']<=done]
        ops,e=k11p_totals(group)
        if (not group or e['projections']!=144 or sum(g['experts'] for g in group)!=144
                or not any(g['output']>0 for g in group) or max(g['batch'] for g in group)!=width
                or not 0<e['hits']+e['misses']<=1446*width or sum(ops.values())>done-begin):
            raise ValueError('invalid block CPU graph')
        times.append((end-begin)/1e6)
        rows.append(dict(verify_ns=done-begin,select_ns=end-done,unique=e['hits']+e['misses'],
                         issued=e['bytes'],reload=e['reload_bytes'],compute_ns=e['compute_ns'],
                         io_ns=e['lean_plan_ns']+e['fill_ns']+e['fill_wait_ns'],attention_ns=ops['attention']))
        got.extend(out)
    def per(k):
        return sum(x[k] for x in rows)/64
    mismatch=[i+1 for i,(a,b) in enumerate(zip(got,expected)) if a!=b]
    avg=sum(times)/64
    return dict(width=width,blocks=len(records),positions=64,verified=True,exact=not mismatch,
                mismatched_positions=len(mismatch),first_mismatch=mismatch[0] if mismatch else None,
                verify_ms_per_position=per('verify_ns')/1e6,selection_ms_per_position=per('select_ns')/1e6,
                ideal_ms_per_position=avg,median_block_ms=statistics.median(times),max_block_ms=max(times),
                attention_ms=per('attention_ns')/1e6,packed_ms=per('compute_ns')/1e6,io_ms=per('io_ns')/1e6,
                unique_projections_per_position=per('unique'),reuse_fraction=1-per('unique')/1446,
                read_MB_per_position=per('issued')/1e6,reload_MB_per_position=per('reload')/1e6,
                required_tokens_per_block_at_10=avg*width/100,required_drafts_at_10=max(0.,avg*width/100-1))


def k13_choose_block(measures):
    valid={x['width']:x for x in measures if x.get('verified') and x.get('exact') and
           x.get('positions')==64 and 0<x.get('ideal_ms_per_position',0)<1e6}
    if 1 not in valid:
        return 0
    # A real draft needs margin to cover errors, replay and control overhead.
    # A pilot can improve on greedy without being close to 10 tokens/s.
    options=[b for b,x in valid.items() if b>1 and
             x['ideal_ms_per_position']<.95*valid[1]['ideal_ms_per_position']]
    return min(options,key=lambda b:valid[b]['ideal_ms_per_position']) if options else 0


def k13_http(endpoint,data,until):
    left=min(720,int(until-time.monotonic()))
    if left<30:
        raise TimeoutError('K13 diagnostic deadline')
    q=urllib.request.Request('http://127.0.0.1:18089/'+endpoint,
                             data=json.dumps(data).encode(),headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(q,timeout=left) as response:
        return json.load(response)


def k13_blocks(until):
    records=r['block_trials']=[]
    prompt="""def running_totals(values):
    # Return the successive prefix sums as a Python list.
    result = []
    total = 0
    for value in values:
        total += value
        result.append(total)
    return result

def running_products(values):
"""
    prefix=k13_http('tokenize',dict(content=prompt,add_special=True,parse_special=True),until)['tokens'][:32]
    def complete(tokens,n):
        ctl38('O')
        k11p_clear(root)
        body=dict(prompt=tokens,temperature=0,seed=12345,n_predict=n,return_tokens=True,
                  stream=False,ignore_eos=True,cache_prompt=False)
        task=k13_http('completion',body,until)
        ans=task.get('tokens') or []
        if (len(ans)!=n or not all(type(i) is int and i>=0 for i in ans)
                or task.get('timings',{}).get('predicted_n')!=n):
            raise ValueError('missing diagnostic continuation')
        return ans
    if len(prefix)!=32:
        raise ValueError('short diagnostic prefix')
    stream_sample('block_seed')
    control=root/'k13-width'
    try:
        control.write_text('1')
        known=complete(prefix,65)
    finally:
        control.unlink(missing_ok=True)
    # Interleave small and large widths to reduce monotonic order bias.
    scratch=root/'k13-argmax'
    for width in (1,8,2,16,4):
        stream_sample('block_'+str(width))
        try:
            scratch.unlink(missing_ok=True)
            control.write_text(str(width))
            complete(prefix+known[:-1],1)
            lines=[list(map(int,line.split())) for line in scratch.read_text().splitlines()]
            graphs=[json.loads(line) for line in (root/'k11-graphs.jsonl').read_text().splitlines()]
            item=k13_analyze_blocks(width,known[1:],lines,graphs)
        except Exception as ex:
            item=dict(width=width,verified=False,error=type(ex).__name__,
                      reason=str(ex)[:96] if type(ex) is ValueError else 'missing or interrupted block')
        finally:
            control.unlink(missing_ok=True)
            scratch.unlink(missing_ok=True)
        records.append(item)
        emit('k13_block',**item)
        if ram_server.poll() is not None:
            break
    return k13_choose_block(records)
