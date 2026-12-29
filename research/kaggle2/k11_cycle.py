"""Private runtime helpers. Only aggregate evidence and fingerprints leave the kernel."""


def k11_projector():
    # GGUFReader returns a read-only mmap. Only unpack the two selected output
    # rows per teacher-forced decision. Never materialize the projection table.
    from gguf.quants import dequantize
    reader = GGUFReader(str(md/entries[0].rfilename))
    tensors = {t.name:t for t in reader.tensors}
    w = tensors.get('output.weight')
    if w is None:
        w = tensors['token_embd.weight']
    if len(w.shape)!=2 or int(w.shape[0])!=2560 or len(w.data)!=int(w.shape[1]):
        raise ValueError('unexpected output table layout')
    emit('k11_projector',table=w.name,quant=w.tensor_type.name,width=int(w.shape[0]))
    def direction(token):
        if type(token) is not int or not 0<=token<len(w.data):
            raise ValueError('invalid calibration token')
        block = w.data[token:token+1].copy()
        if w.tensor_type.name in ('F16','F32'):
            v = block.astype(np.float32)
        else:
            v = dequantize(block,w.tensor_type)
        v = np.asarray(v,dtype=np.float32).reshape(-1)
        if v.shape!=(2560,) or not np.isfinite(v).all():
            raise ValueError('bad frozen projection row')
        return v
    return direction


def k11_feature(task, direction, end):
    for suffix in ('','\n'):
        good, bad = [tokens38(task[k]+suffix) for k in ('good','bad')]
        pos = next((i for i,(x,y) in enumerate(zip(good,bad)) if x!=y),None)
        if pos is not None:
            break
    if pos is None:
        raise ValueError('indistinguishable calibration tokens')
    contrast = direction(good[pos])-direction(bad[pos])
    prefix = prefix38(task['prompt'])
    if not isinstance(prefix,list) or not prefix or not all(type(x) is int for x in prefix):
        raise ValueError('invalid template token list')
    timeout = min(600,int(end-time.monotonic()))
    if timeout<15:
        raise TimeoutError('calibration budget')
    # The differentiating token and the competing answer are never in the prefix.
    one38(prefix+good[:pos],'T',timeout)
    captured = root/'capture'
    h = np.fromfile(captured,'<f4')
    captured.unlink()
    if len(h)!=2560 or not np.isfinite(h).all() or np.linalg.norm(h)==0:
        raise ValueError('invalid hidden state')
    return task['id'],task['domain'],h,contrast


def k11_calibrate(until):
    train, dev = [], []
    norm_prompt = lambda t:' '.join(t['prompt'].casefold().split())
    prompts = {norm_prompt(t) for t in LEARN_CAL+DEV_CAL}
    if len(prompts)!=80 or prompts.intersection(map(norm_prompt,suite)):
        raise ValueError('overlapping calibration and benchmark')
    stream_sample('calibration')
    ctl38('T')
    try:
        pid = ram_start('pool',until)
        r['calibration_startup']=r['pool_startup']
        local_mappings(pid,md,archive,document,source_stamps)
        emit('k11_calibration_ready',**ram_probe(pid))
        direction = k11_projector()
        for split,data,rows in [('dev',DEV_CAL,dev),('train',LEARN_CAL,train)]:
            for i in range(0,len(data),4):
                if split=='train' and len(rows)>=32 and until-time.monotonic()<600:
                    break
                for task in data[i:i+4]:
                    rows.append(k11_feature(task,direction,until))
                    emit('k11_feature',id=task['id'],split=split,completed=len(rows))
                if split=='train' and len(rows)==32:
                    emit('k11_minimum_fit',fit=len(rows),dev=len(dev))
        del direction
        r['calibration_io']=local_io((root/'pool.log').read_text(errors='replace'))
    finally:
        ram_stop()
        ctl38('O')
    stream_sample('fit')
    blob,info = k11_fit(train,dev)
    info['data_sha256']=hashlib.sha256(json.dumps(
        [LEARN_CAL[:len(train)],DEV_CAL],sort_keys=True).encode()).hexdigest()
    info['stored_in_session_only']=True
    with (root/'head').open('xb') as f:
        f.write(blob)
    (root/'head').chmod(0o400)
    r['training']=info
    r['checkpoint']['training']=info
    emit('k11_trained',**info)
    emit('k3cal_checkpoint',checkpoint=r['checkpoint'])


def k11_counts(variant):
    a = np.fromfile(root/'counter','<f4').reshape(-1,3)
    if not len(a) or not np.isfinite(a).all() or a.min()<0:
        raise ValueError('missing recurrent measurements')
    n = a[:,0].astype(int)
    if (n>4).any() or (n!=a[:,0]).any() or (a[:,1]>.0201).any() or (a[n==0,1]!=0).any():
        raise ValueError('invalid recurrent residual')
    if variant=='baseline' and n.any():
        raise ValueError('residual active during bypass')
    return dict(hist=np.bincount(n,minlength=5).tolist(),changed=int((a[:,1]>0).sum()),
                peak_relative=float(a[:,1].max()),compute_us=float(a[:,2].sum(dtype=float)))


def k11_cycle():
    # Each arm starts with an empty expert cache, fresh KV and routing counters.
    # Both use the same CPU allocation and immutable local files.
    end = deadline-900
    available = end-time.monotonic()
    if available<4500:
        raise TimeoutError('insufficient paired benchmark budget')
    r.update(adapter=True,experiment='Kamara 1.1 Local Pool',promotion=False)
    r['checkpoint']['evidence']={}
    k11_calibrate(min(end-3600,time.monotonic()+min(7200,available*.46)))
    for variant,mode in [('baseline','O'),('adaptive','A')]:
        if hashlib.sha256((root/'head').read_bytes()).hexdigest()!=r['training']['sha256']:
            raise ValueError('adapter fingerprint changed')
        stream_sample(variant+'_startup')
        ctl38(mode)
        emit('k11_start',variant=variant,remaining_s=round(end-time.monotonic(),1))
        arm = io_arm('pool',end,suite,variant)
        r['checkpoint']['evidence'][variant] = arm['witness']
        emit('k3cal_checkpoint',checkpoint=r['checkpoint'])
        if not arm['runtime_ok']:
            raise ValueError('missing packed runtime evidence for '+variant)
        emit('k11_'+variant+'_done',rows=len(arm['rows']),elapsed_s=arm['elapsed_s'])
    ctl38('O')
    if hashlib.sha256((root/'head').read_bytes()).hexdigest()!=r['training']['sha256']:
        raise ValueError('adapter fingerprint changed after generation')
