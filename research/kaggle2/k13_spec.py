"""Conditional causal n-gram pilot. Only the final rollback fixture overrides one draft."""
from k37prepare import read, replace


def patch(p):
    runtime=read('k13_spec.py').split('\n# K13_SPEC_RUNTIME\n',1)[1]
    seam='import threading\n_stop37='
    p=replace(p,seam,runtime+'\n'+seam)
    seam='                r["server_profile_sha256"]=k11p_patch_server(src)'
    p=replace(p,seam,seam+'\n                r["spec_patch_sha256"]=k13_spec_patch_server(src)')
    seam="    e.pop('K3_GROUP_USAGE',None)"
    p=replace(p,seam,seam+"""
    e.pop('K13_REJECTION_DIR',None)
    if k13_spec_width:
        args.extend(k13_spec_flags(k13_spec_width))
        e['K13_REJECTION_DIR']=str(root)""")
    compile(p,'k13-speculation','exec')
    return p


# K13_SPEC_RUNTIME
k13_spec_width=0

# Force rejection ONLY when a genuine draft exists. This preserves llama.cpp's
# active drafter index, output limits, checkpoint policy and sampler. The file
# is an ephemeral private test fixture, absent from all performance runs.
K13_TEST_DRAFT=r"""
            if (const char * dir = std::getenv("K13_REJECTION_DIR")) {
                const std::string fixture = std::string(dir) + "/k13-reject.once";
                if (!draft.empty() && draft.size() <= 15 && !slot.spec_is_replay) {
                    std::ifstream in(fixture);
                    const size_t offset = (size_t) slot.stats.n_gen;
                    if (in && offset + draft.size() + 6 <= 32) {
                        std::vector<int> reference(32);
                        for (auto & v : reference) in >> v;
                        if (in && std::remove(fixture.c_str()) == 0) {
                            const size_t wrong = draft.size()/2;
                            for (size_t i=0; i<wrong; ++i) draft[i] = reference[offset+i];
                            draft[wrong] = reference[offset+wrong] == 0 ? 1 : 0;
                            std::ofstream(std::string(dir)+"/k13-reject.audit")
                                << offset << " " << draft.size() << " " << wrong << "\n";
                        }
                    }
                }
            }
"""

K13_TEST_RESULT=r"""
                if (const char * dir = std::getenv("K13_REJECTION_DIR")) {
                    const std::string audit = std::string(dir)+"/k13-reject.audit";
                    if (!slot.spec_is_replay && std::filesystem::exists(audit)) {
                        std::ofstream(audit,std::ios::app)
                            << slot.stats.n_gen << " " << n_draft << " " << n_rollback
                            << " " << (int) use_ckpt_tgt << "\n";
                    }
                }
"""


def k13_spec_patch_server(src):
    path=src/'tools/server/server-context.cpp'
    s=path.read_text()
    for anchor,code in [('            slot.stats.n_draft_tokens += draft.size();',K13_TEST_DRAFT),
                        ('                // check for partial draft acceptance',K13_TEST_RESULT)]:
        if s.count(anchor)!=1 or code in s:
            raise ValueError('unexpected speculative server ABI')
        s=s.replace(anchor,code+'\n'+anchor)
    path.write_text(s)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def k13_spec_flags(width):
    if type(width) is not int or width not in (2,4,8,16):
        raise ValueError('invalid block width')
    # Last accepted token occupies the first row. b12966 simple lookup
    # discards matches shorter than size_n, including when size_m<size_n.
    return ['--spec-type','ngram-simple','--spec-ngram-simple-size-n',str(min(3,width-1)),
            '--spec-ngram-simple-size-m',str(width-1)]


def k13_rejection_check(path,width):
    entries=[list(map(int,row.split())) for row in path.read_text().splitlines()]
    if len(entries)<2:
        raise ValueError('missing rejection proof')
    start,n,wrong=entries[0]
    pos,size,rolled,ckpt=entries[1]
    if not (1<=start and start+n+6<=32 and 0<n<width and wrong==n//2 and
            pos==start and n==size and rolled==n-wrong and ckpt in (0,1)):
        raise ValueError('unexpected rollback')
    return dict(start=start,draft=n,accepted_before_error=wrong,rejected=rolled,
                checkpoint=bool(ckpt),tokens_after_correction=32-start-wrong-1)


def k13_spec_row(result,elapsed,events):
    ids=result.get('tokens')
    times=result.get('timings') or {}
    ms=times.get('predicted_ms')
    drafted=times.get('draft_n',0)
    accepted=times.get('draft_n_accepted',0)
    if (not isinstance(ids,list) or len(ids)!=32 or not all(type(i) is int and i>=0 for i in ids)
        or times.get('predicted_n')!=32 or result.get('tokens_predicted')!=32
        or result.get('truncated') is not False or result.get('stop_type')!='limit'
        or times.get('cache_n')!=0 or not (type(ms) in (int,float) and math.isfinite(ms) and ms>0)
        or type(accepted) is not int or type(drafted) is not int or not 0<=accepted<=drafted
        or accepted>=32 or not events or events[0][0]!=0):
        raise ValueError('incomplete speculative pilot')
    first,=[e for e in events if e[:2]==[2,1]]
    if first[3]<=events[0][2]:
        raise ValueError('incomplete first-sample clock')
    return ids,dict(tokens=len(ids),token_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                    output_sha256=hashlib.sha256(result['content'].encode()).hexdigest(),
                    prompt_ms=times.get('prompt_ms'),server_first_sample_ms=(first[3]-events[0][2])/1e6,
                    server_decode_ms=ms,server_decode_tps=31000/ms,wall_s=elapsed,
                    end_to_end_tps=32/elapsed,drafted=drafted,accepted=accepted,
                    acceptance=accepted/drafted if drafted else None,
                    max_decode_batch=max([0]+[e[1] for e in events if e[0]==1]))


def k13_spec_request(prompt,until):
    seconds=min(480,int(until-time.monotonic())-30)
    if seconds<45:
        raise TimeoutError('speculative pilot deadline')
    ctl38('O')
    k11p_clear(root)
    body=dict(prompt=prompt,n_predict=32,ignore_eos=True,return_tokens=True,cache_prompt=False,
              stream=False,temperature=0,seed=12345)
    client=http.client.HTTPConnection('127.0.0.1',18089,timeout=seconds)
    proc=ram_server
    def expire():
        if proc.poll() is None:
            proc.terminate()
    timer=threading.Timer(seconds,expire)
    timer.daemon=True
    begin=time.monotonic()
    timer.start()
    try:
        client.request('POST','/completion',json.dumps(body),headers={'Content-Type':'application/json'})
        with client.getresponse() as reply:
            if reply.status!=200:
                raise ValueError('pilot HTTP '+str(reply.status))
            result=json.load(reply)
        elapsed=time.monotonic()-begin
    finally:
        timer.cancel()
        timer.join(5)
        client.close()
    events=[list(map(int,row.split())) for row in (root/'k11-server.txt').read_text().splitlines()]
    return k13_spec_row(result,elapsed,events)


def k13_speculate(width,until):
    """One independent pilot after the ordinary server has shut down. No promotion."""
    global k13_spec_width
    out=r['speculation']=dict(width=width,verified=False,attempted=False,rows=[],promotion=False,
                              scope='Two held-out 32-token completions. Forced rollback excluded from speed.')
    fixtures=[('code',''.join('result.append(data[%d])\n'%i for i in range(7))+'result.append('),
              ('prose','A city built beside a tidal river must plan for the next flood. Its first priority is'),
              ('rollback','amber cobalt silver navy orange violet\n'*6+'amber cobalt')]
    reference={}
    original=r.get('pool_startup')
    sent=root/'k13-reject.once'
    audit=root/'k13-reject.audit'
    log=root/'pool.log'
    saved=root/'k13-pre-pilot.log'
    backed=False
    running=False
    try:
        if ram_server is not None and ram_server.poll() is None:
            raise RuntimeError('server already running')
        if any(flag not in h for flag in k13_spec_flags(width)[::2]) or 'ngram-simple' not in h:
            out['skip']='ngram_not_supported'
            return out
        if until-time.monotonic()<900:
            out['skip']='time_budget'
            return out
        if log.exists():
            log.replace(saved)
            backed=True
        sent.unlink(missing_ok=True)
        audit.unlink(missing_ok=True)
        out['attempted']=True
        for mode in ('greedy','ngram'):
            k13_spec_width=width if mode=='ngram' else 0
            stream_sample('pilot_'+mode)
            ctl38('O')
            running=True
            ram_start('pool',min(until,time.monotonic()+480))
            for name,prompt in fixtures:
                out['pilot_stage']=mode+'_'+name
                if mode=='ngram' and name=='rollback':
                    with sent.open('x') as f:
                        os.fchmod(f.fileno(),0o600)
                        f.write(' '.join(map(str,reference[name][0])))
                ids,stats=k13_spec_request(prompt,until)
                if mode=='greedy':
                    if stats['drafted'] or stats['max_decode_batch']!=1:
                        raise ValueError('unexpected speculative reference')
                    reference[name]=(ids,stats['output_sha256'])
                exact=(ids,stats['output_sha256'])==reference[name]
                pilot=dict(mode=mode,case=name,exact=exact,**stats)
                out['rows'].append(pilot)
                emit('k13_spec_row',**pilot)
                if not exact or stats['max_decode_batch']>width:
                    raise ValueError('pilot sequence or batch mismatch')
                if mode=='ngram' and name=='rollback':
                    if sent.exists() or not stats['drafted'] or stats['drafted']==stats['accepted']:
                        raise ValueError('no forced rejection')
                    out['rollback']=k13_rejection_check(audit,width)
            ram_stop()
            running=False
        actual=[row for row in out['rows'] if row['mode']=='ngram' and row['case']!='rollback']
        drafted=sum(x['drafted'] for x in actual)
        accepted=sum(x['accepted'] for x in actual)
        out.update(real_drafted=drafted,real_accepted=accepted,acceptance=accepted/drafted if drafted else None)
        if not drafted or max(x['max_decode_batch'] for x in actual)<=1:
            raise ValueError('no causal draft')
        out.update(verified=True,pilot_stage='done')
    except Exception as exc:
        out.update(verified=False,error=type(exc).__name__)
        if type(exc) is ValueError and str(exc) in ('no forced rejection','no causal draft',
                'unexpected rollback','unexpected speculative reference','incomplete speculative pilot',
                'pilot sequence or batch mismatch','missing rejection proof'):
            out['reason']=str(exc)
    finally:
        k13_spec_width=0
        if running:
            ram_stop()
        sent.unlink(missing_ok=True)
        audit.unlink(missing_ok=True)
        if backed:
            saved.replace(log)
        if original is None:
            r.pop('pool_startup',None)
        else:
            r['pool_startup']=original
        emit('k13_spec_result',**{k:v for k,v in out.items() if k!='rows'})
    return out
