def train38(until):
    d,nv=r['hook']['d'],r['hook']['vocab']
    def example(t):
        good,bad=[tokens38(t[k]) for k in ('good','bad')]
        for i,(a,b) in enumerate(zip(good,bad)):
            if a!=b: break
        else:
            # If one answer is a token prefix of the other, compare their end delimiters.
            good,bad=[tokens38(t[k]+'\n') for k in ('good','bad')]
            i=next(j for j,(x,y) in enumerate(zip(good,bad)) if x!=y)
            a,b=good[i],bad[i]
        _,x,y=capture38(prefix38(t['prompt'])+good[:i])
        assert (len(x),len(y))==(d,nv) and np.isfinite(y[[a,b]]).all()
        emit('k38_feature',id=t['id'],domain=t['domain'],remaining=int(until-time.monotonic()))
        return (x,a,b,float(y[a]-y[b]))
    # Capture the dev data separately, never include it in the ridge fit.
    valid=[];train=[]
    for t in DEV38:
        if time.monotonic()>until-45: raise TimeoutError('dev features incomplete')
        valid.append(example(t))
    for i in range(0,len(LEARN38),4):
        if time.monotonic()>until-75:break
        rows=[]
        for t in LEARN38[i:i+4]:
            if time.monotonic()>until-25:break
            rows.append(example(t))
        if len(rows)!=4:break
        train.extend(rows)
        emit('k38_balanced',fit=len(train),dev=len(valid))
    if len(train)<8:raise TimeoutError('insufficient balanced features')
    raw,report=fit38(train,valid,nv)
    report.update(fit=len(train),dev=len(valid),per_domain=len(train)//4,bytes=len(raw),
                  label='first-divergent-token contrast, not solved tasks')
    return raw,report

def answer38(t,arm,legacy,until):
    mode='A' if arm=='adapted' else 'O'
    ctl38(mode)
    stamp=time.monotonic()
    item=dict(id=t['id'],domain=t['domain'],arm=arm,legacy=legacy,complete=False,
              correct=False,passed=0,total=0,tokens=0,rss_kib=0)
    try:
        body=chat38(t['prompt'])
        body.update(max_tokens=(224 if 'tests' in t else 56) if legacy else t['limit'],cache_prompt=False)
        result=post38('v1/chat/completions',body,max(1,min(620,int(until-stamp))))
        ch=result['choices'][0]
        ans=ch['message'].get('content') or ''
        item.update(tokens=result.get('usage',{}).get('completion_tokens',0),
                    answer_sha256=digest38(ans.encode()),complete=ch.get('finish_reason')=='stop')
        if arm=='adapted':
            vals=np.fromfile(root/'counter','<f4')
            if not len(vals) or not np.isfinite(vals).all(): raise RuntimeError('head counter missing')
            item.update(applied=len(vals),peak_delta=float(vals.max()))
        if item['complete']:
            grade=(evaluate37 if legacy else grade38)(t,ans)
            for k in ('correct','passed','total','failure','executed','syntax_ok','helper_called'):
                if k in grade:item[k]=grade[k]
            if not item['correct'] and not item.get('failure'):item['failure']='wrong_result'
        else:item['failure']='unfinished_generation'
        if item.get('failure') in ('worker_limit_or_failure','timeout','worker_error','incomplete'):
            item['complete']=False
    except Exception as ex:
        item.update(complete=False,correct=False,failure=type(ex).__name__)
        r['request_errors'].append(dict(id=t['id'],arm=arm,error=type(ex).__name__))
    item['seconds']=round(time.monotonic()-stamp,3)
    try:
        item['rss_kib']=int(re.search(r'VmRSS:\s*(\d+)',Path('/proc/%d/status'%process38.pid).read_text())[1])
    except (OSError,TypeError):pass
    r['results'].append(item)
    emit('k38_result',**item)
    return item

def exam38(until,active):
    group=EXAM38[:12] if phase=='learn' else EXAM38[12:]
    for i,t in enumerate(group):
        remaining=until-time.monotonic()
        if remaining < (2 if active else 1)*max(60,30+1.65*t['limit']):break
        order=['base','adapted'] if active else ['base']
        if (i+i//4+int(phase=='verify'))%2: order.reverse()
        for arm in order:
            if time.monotonic()>=until-25: return
            item=answer38(t,arm,False,until)
            if process38.poll() is not None or len(r['request_errors'])>=2:
                raise RuntimeError('server unresponsive')
    emit('k38_exam_end',records=len(r['results']),phase=phase)

def legacy38(until,active):
    groups={'synthesis':[2,5,8,11],'repair':[5,1,6,12],'semantics':[3,2,5,10],'composition':[1,3,4,6]}
    seq=[f'k37-{d}-{values[i]:02}' for i in range(4) for d,values in groups.items()]
    tasks={t['id']:t for t in TASKS37}
    bad={'k37-synthesis-11','k37-repair-01','k37-semantics-03','k37-semantics-05','k37-semantics-10'}
    trusted=True
    for id_ in seq[:4]:
        if until-time.monotonic()<150:return
        a=answer38(tasks[id_],'base',True,until)
        trusted &= a['complete'] and a['correct']==(id_ not in bad)
    r['legacy_baseline_matches']=trusted
    emit('k38_sentinels',match=trusted)
    for i,id_ in enumerate(seq):
        if until-time.monotonic()<135:break
        if i>=4 and (not trusted or not active):
            answer38(tasks[id_],'base',True,until)
        if active and until-time.monotonic()>90:
            answer38(tasks[id_],'adapted',True,until)

def cycle38():
    r.update(results=[],request_errors=[],training={},active=False,quality_passed=False)
    identity=dict(ple=ple['sha256'],native=r['head_patch_sha256'],runtime=r['runtime_commit'],
                  tasks=digest38([LEARN38,DEV38,EXAM38,TASKS37]),original=digest38(manifest))
    raw=b'';training={'chosen':0.,'fit':0,'dev':0}
    try:
        if phase=='verify':
            assert previous38['identity']==identity
            raw=base64.b64decode(previous38['adapter_b64'],validate=True)
            assert digest38(raw)==previous38['adapter_sha256']
            training=previous38['training']
        if phase=='learn' or raw:
            d,n=smoke38()
            if phase=='learn':
                raw,training=train38(min(time.monotonic()+3300,deadline-3750))
            if raw and training['chosen']>0:
                assert struct.unpack_from('<4i',raw)[1:3]==(d,n)
                deployed=scaled38(raw,training['chosen'])
                (root/'head').write_bytes(deployed)
                assert (root/'head').read_bytes()==deployed
                r.update(active=True,deployed_sha256=digest38(deployed))
    except Exception as e:
        if phase=='verify' and (previous38.get('active') or raw):raise
        if phase=='verify' and previous38['identity']!=identity:raise
        import traceback
        info={'error':type(e).__name__,'line':traceback.extract_tb(e.__traceback__)[-1].lineno}
        r['calibration_issue']=info
        emit('k38_calibration_issue',**info)
        if process38.poll() is not None:
            shutdown38();setup38()
    if phase=='verify':
        assert r['active']==previous38['active'] and r.get('deployed_sha256')==previous38.get('deployed_sha256')
    ctl38('O')
    r.update(training=training,adapter_sha256=digest38(raw))
    checkpoint=dict(phase=phase,identity=identity,adapter_b64=base64.b64encode(raw).decode(),
                    adapter_sha256=digest38(raw),active=r['active'],training=training,
                    deployed_sha256=r.get('deployed_sha256'))
    r['checkpoint']=checkpoint
    emit('k38_training',training=training,active=r['active'],sha256=digest38(raw))
    emit('k38_checkpoint',checkpoint=checkpoint)
    end=deadline-475
    exam38(end if phase=='learn' else max(end-3000,min(end-1050,time.monotonic()+4200)),r['active'])
    if phase=='verify':legacy38(end,r['active'])
    ctl38('O')
