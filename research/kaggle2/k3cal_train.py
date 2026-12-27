"""Balanced calibration and separate blind, paired, first-attempt evaluation."""
def cal_features(t):
    # Give the server only the teaching prompt and preceding reference tokens.
    good,bad=(tokens38(t[k]) for k in ('good','bad'))
    diffs=[i for i,(a,b) in enumerate(zip(good,bad)) if a!=b]
    if not diffs:
        good,bad=(tokens38(t[k]+'\n') for k in ('good','bad'))
        diffs=[i for i,(a,b) in enumerate(zip(good,bad)) if a!=b]
    assert diffs, 'no distinct token'
    prefix=prefix38(t['prompt'])
    pos=diffs[0]
    points=[pos]
    if len(good)>pos+1:
        points.append(min(len(good)-1,pos+2))
    elif pos>0:
        points.append(0)
    examples=[]
    for i in points:
        _,x,logit=capture38(prefix+good[:i])
        assert (len(x),len(logit))==(r['hook']['d'],r['hook']['vocab'])
        a=good[i]
        if i==pos:b=bad[i]
        else:
            # Learn a second decision against the strongest alternative for
            # multi-token answers, not a second copy of the same first error.
            scores=logit.copy()
            scores[a]=-np.inf
            b=int(np.argmax(scores))
        assert a!=b and np.isfinite(logit[[a,b]]).all()
        examples.append((x,a,b,float(logit[a]-logit[b]),t['domain'],t['id']))
    return examples

def train_cal(until):
    dev=[];train=[]
    for t in DEV_CAL:
        if time.monotonic()>until-50:raise TimeoutError('incomplete dev features')
        dev.extend(cal_features(t))
        emit('k3cal_feature',id=t['id'],domain=t['domain'],split='dev')
    for i in range(0,len(LEARN_CAL),4):
        if time.monotonic()>until-165:break
        group=[]
        for t in LEARN_CAL[i:i+4]:
            if time.monotonic()>until-60:break
            group.append(cal_features(t))
        if len(group)<4:break
        for rows in group:train.extend(rows)
        emit('k3cal_balanced',fit=i+4,dev=len(DEV_CAL),features=len(train),
             remaining=int(until-time.monotonic()))
    n=len({v[-1] for v in train})
    if n<32:raise TimeoutError('not enough balanced training examples')
    raw,info=fit_cal(train,dev,r['hook']['vocab'])
    info.update(fit=n,dev=len(DEV_CAL),per_domain=n//4)
    return raw,info

def cal_answer(task,arm,until):
    legacy=task['id'].startswith('k37-')
    mode='A' if arm=='adapted' else 'O'
    ctl38(mode)
    stamp=time.monotonic()
    item=dict(id=task['id'],domain=task['domain'],arm=arm,legacy=legacy,complete=False,
              correct=False,passed=0,total=0,tokens=0,rss_kib=0,limit=task['limit'])
    try:
        body=chat38(task['prompt'])
        body.update(max_tokens=task['limit'],cache_prompt=False)
        result=post38('v1/chat/completions',body,max(1,min(900,int(until-stamp))))
        ch=result['choices'][0]; ans=ch['message'].get('content') or ''
        item.update(tokens=result.get('usage',{}).get('completion_tokens',0),
                    answer_sha256=digest38(ans.encode()),finish=ch.get('finish_reason'),
                    complete=ch.get('finish_reason')=='stop')
        if arm=='adapted':
            vals=np.fromfile(root/'counter','<f4')
            if not len(vals) or not np.isfinite(vals).all() or vals.max()<=0:
                raise RuntimeError('no live residual')
            item.update(applied=len(vals),peak_delta=float(vals.max()))
            r['live_adapter']=True
        elif (root/'counter').exists():raise RuntimeError('adapter leaked to control')
        if item['complete']:
            grade=(evaluate37 if legacy or task.get('kind')=='python' else grade38)(task,ans)
            for k in ('correct','passed','total','failure','rule','node','executed','syntax_ok','helper_called'):
                if k in grade:item[k]=grade[k]
            if not item['correct']:item.setdefault('failure','wrong_result')
        else:item['failure']='unfinished_generation'
        if item.get('failure') in ('worker_limit_or_failure','timeout','worker_error','incomplete'):
            item['complete']=False
    except Exception as ex:
        item.update(complete=False,correct=False,failure=type(ex).__name__)
        r['request_errors'].append(dict(id=task['id'],arm=arm,error=type(ex).__name__))
    item['seconds']=round(time.monotonic()-stamp,3)
    try:
        item['rss_kib']=int(re.search(r'VmHWM:\s*(\d+)',Path('/proc/%d/status'%process38.pid).read_text())[1])
    except (OSError,TypeError):pass
    r['results'].append(item)
    emit('k3cal_result',**item)
    return item

def cal_bank():
    previous={t['id']:dict(t,limit=224) for t in EXAM38}
    legacy={t['id']:dict(t,limit=224 if 'tests' in t else 96) for t in TASKS37}
    required=[legacy['k37-repair-12'],legacy['k37-repair-05']]+[
        previous[k] for k in ['k38-logic-01','k38-engineering-06','k38-logic-06']]
    skip={q['id'] for q in required}
    old=[q for q in previous.values() if q['id'] not in skip]
    oldcode=[legacy['k37-'+k] for k in ('semantics-03','synthesis-11','repair-01','composition-01',
        'semantics-05','synthesis-02','repair-06','composition-03','semantics-10','synthesis-05',
        'composition-04','semantics-02','synthesis-08','composition-06')]
    # Both sessions evaluate a disjoint set. The five priority controls are
    # evaluated in verify before any optional historical comparisons there.
    return dict(learn=EXAM_CAL[:12]+old[::2],verify=EXAM_CAL[12:]+required+old[1::2]+oldcode)

def cal_exam(until,tasks):
    for i,task in enumerate(tasks):
        if until-time.monotonic()<max(300,task['limit']*2.0):break
        order=['base','adapted']
        if (i+i//4+int(phase=='verify'))%2:order.reverse()
        for arm in order:
            if until-time.monotonic()<35:return
            item=cal_answer(task,arm,until)
            if process38.poll() is not None or r['request_errors']:
                raise RuntimeError('failed inference request, no second answer')
        emit('k3cal_pair',id=task['id'],phase=phase,paired=all(a['complete'] for a in r['results'][-2:]))
    emit('k3cal_exam_end',records=len(r['results']),phase=phase)

def cycle_cal():
    r.update(results=[],request_errors=[],training={},active=False,live_adapter=False,
             quality_passed=False,promotion=False,model_replaced=False,reasoning='off')
    bank=cal_bank()
    identity=dict(ple=ple['sha256'],native=r['head_patch_sha256'],runtime=r['runtime_commit'],
                  tasks=digest38([LEARN_CAL,DEV_CAL,bank,TASKS37]),original=digest38(manifest),
                  route=r['runtime_patch_sha256'],ple_patch=r['ple_patch_sha256'],reasoning='off')
    d,n=smoke38()
    if phase=='learn':
        raw,training=train_cal(min(time.monotonic()+4050,deadline-3250))
    else:
        assert prior_cal['identity']==identity and prior_cal['active']
        raw=base64.b64decode(prior_cal['adapter_b64'],validate=True)
        assert digest38(raw)==prior_cal['adapter_sha256']
        training=prior_cal['training']
    magic,dd,nv,k=struct.unpack_from('<4i',raw)
    assert (magic,dd,nv)==(3816,d,n) and 0<k<=512 and len(raw)==16+68*(d+k)
    assert training['chosen']>0 and training['already_scaled']
    (root/'head').write_bytes(raw)
    assert (root/'head').read_bytes()==raw
    ctl38('O')
    r.update(training=training,active=True,adapter_sha256=digest38(raw))
    checkpoint=dict(phase=phase,identity=identity,adapter_b64=base64.b64encode(raw).decode(),
                    adapter_sha256=digest38(raw),active=True,training=training)
    r['checkpoint']=checkpoint
    emit('k3cal_training',fit=training['fit'],dev=training['dev'],dev_passed=training['dev_passed'],
         features=training['features'],rank=training['rank'],scale=training['chosen'],sha256=digest38(raw))
    emit('k3cal_checkpoint',checkpoint=checkpoint)
    cal_exam(deadline-535,bank[phase])
    ctl38('O')
