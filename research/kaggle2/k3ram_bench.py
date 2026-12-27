"""K3-RAM. Included in a CPU notebook by k3ram_prepare.py. All comparisons are paired."""
import http.client
import statistics
import threading

RAM_PROMPTS = (
    'Реализуй на Python 3 класс LRU-кеша без сторонних библиотек. '
    'Добавь типизацию, документацию, обработку ошибок и шесть тестов unittest. Верни полный код.',
    'Write a standalone Python 3 program to import a CSV into SQLite, validate records, '
    'rollback on errors and print a summary. Include a CLI and six example tests. Return the full code.',
    'Составь подробный план из 25 шагов для команды из трёх инженеров, '
    'проверяющих совместимость чертежей двух сборок. Для каждого шага укажи '
    'исполнителя, зависимость, единицы измерения и критерий приёмки.'
)


def ram_suite():
    # Warmup is excluded. Fixed historical tasks, with the same caps in each arm.
    return ([dict(id='warmup', prompt='Перечисли числа от 1 до 100 через запятую.', limit=32)] +
            [dict(id='speed-'+str(i), prompt=p, limit=128) for i,p in enumerate(RAM_PROMPTS,1)] +
            EXAM_CAL[:4] + [dict(t,limit=224) for t in EXAM38[4:8]])


def ram_parse(stream, stamp, clock=time.monotonic):
    first = finish = timing = None
    out = []
    for raw in stream:
        if not raw.startswith(b'data:'):
            continue
        data = raw[5:].strip()
        if data == b'[DONE]':
            break
        obj = json.loads(data)
        if 'error' in obj:
            raise ValueError('inference error')
        timing = obj.get('timings') or timing
        for ch in obj.get('choices', []):
            delta = ch.get('delta') or {}
            if delta.get('reasoning_content') or delta.get('reasoning'):
                raise ValueError('unexpected reasoning')
            if delta.get('content'):
                if first is None:
                    first = clock()
                out.append(delta['content'])
            finish = ch.get('finish_reason') or finish
    else:
        raise ValueError('incomplete stream')
    if first is None or finish not in ('length','stop'):
        raise ValueError('missing completion')
    answer = ''.join(out)
    wall = clock()-stamp
    stats = timing or {}
    count, ms = stats.get('predicted_n'), stats.get('predicted_ms')
    valid = (type(count) is int and count > 0 and type(ms) in (float,int)
             and math.isfinite(ms) and ms > 0)
    rate = count*1000/ms if valid else None
    return answer, dict(ttft_s=round(first-stamp,4), wall_s=round(wall,4),
                        decode_tps=rate, tokens=count, predicted_ms=ms, prompt_ms=stats.get('prompt_ms'),
                        end_to_end_tps=count/wall if valid else None, finish=finish,
                        answer_sha256=hashlib.sha256(answer.encode()).hexdigest())


def ram_ask(pid, task, until):
    before = ram_probe(pid)
    samples = []
    done = threading.Event()
    def sample():
        while not done.wait(2):
            samples.append(ram_probe(pid))
    watcher = threading.Thread(target=sample,daemon=True)
    params = dict(messages=[dict(role='user',content=task['prompt'])],
                  temperature=0,seed=12345,max_tokens=task['limit'],cache_prompt=False,
                  stream=True,stream_options=dict(include_usage=True),
                  chat_template_kwargs=dict(enable_thinking=False))
    seconds = min(960,int(until-time.monotonic()))
    if seconds < 20:
        raise TimeoutError('arm limit')
    client = http.client.HTTPConnection('127.0.0.1',18089,timeout=seconds)
    # Socket timeout alone would reset on each chunk.
    def expire():
        if not done.is_set() and ram_server.pid==pid and ram_server.poll() is None:
            try:
                ram_server.terminate()
            except ProcessLookupError:
                pass
    timer = threading.Timer(seconds, expire)
    timer.daemon=True
    watcher.start()
    timer.start()
    stamp = time.monotonic()
    try:
        client.request('POST','/v1/chat/completions',json.dumps(params),
                       headers={'Content-Type':'application/json'})
        with client.getresponse() as reply:
            if reply.status != 200:
                raise ValueError('HTTP '+str(reply.status))
            answer, row = ram_parse(reply,stamp)
    finally:
        done.set()
        timer.cancel()
        client.close()
        watcher.join(5)
        timer.join(5)
    after = ram_probe(pid)
    samples.append(after)
    row.update(id=task['id'], memory=after, samples=len(samples))
    for k in ('rss_kib','cgroup_current_bytes','cgroup_file_bytes','cgroup_anon_bytes'):
        vals = sorted(s[k] for s in samples if s.get(k) is not None)
        row['p95_'+k] = vals[math.ceil(.95*len(vals))-1] if vals else None
    for k in ('read_bytes','major_faults','minor_faults'):
        row['delta_'+k] = after[k]-before[k] if before.get(k) is not None and after.get(k) is not None else None
    if 'domain' in task:
        grade = grade38(task,answer) if row['finish']=='stop' else dict(correct=False,failure='length')
        row.update(domain=task['domain'],correct=grade['correct'],passed=grade.get('passed'),
                   total=grade.get('total'),failure=grade.get('failure'))
    return row


def ram_compare(base, trial, suite):
    ref, alt = (a['rows'][1:] for a in (base,trial))
    expected = [t['id'] for t in suite[1:]]
    paired = all([x['id'] for x in rows]==expected for rows in (ref,alt))
    if not paired:
        return dict(paired=False, goal_met=False, quality_passed=False, candidate=False)
    changed = [x['id'] for x,y in zip(ref,alt) if
               (x['answer_sha256'],x['finish'],x['tokens'])!=(y['answer_sha256'],y['finish'],y['tokens'])]
    losses = [x['id'] for x,y in zip(ref,alt) if x.get('correct') and not y.get('correct')]
    def summarize(rows):
        speed = rows[:3]
        valid = all(x['tokens']==128 and x['decode_tps'] and x['decode_tps']>0 for x in speed)
        def maximum(key):
            entries = [x.get(key) for x in rows]
            return max(entries) if all(v is not None for v in entries) else None
        peaks = [x['memory']['peak_rss_kib'] for x in rows]
        return dict(min_decode_tps=min(x['decode_tps'] for x in speed) if valid else None,
                    median_decode_tps=statistics.median(x['decode_tps'] for x in speed) if valid else None,
                    max_ttft_s=max(x['ttft_s'] for x in speed),
                    peak_rss_kib=max(peaks) if all(peaks) else None,
                    max_request_p95_rss_kib=maximum('p95_rss_kib'),
                    max_request_p95_cgroup_bytes=maximum('p95_cgroup_current_bytes'),
                    correct={d:sum(x['correct'] for x in rows if x.get('domain')==d)
                             for d in ('code','data','engineering','logic')},
                    truncated=[x['id'] for x in rows if 'domain' in x and x['finish']!='stop'])
    a,b = summarize(ref),summarize(alt)
    measured = all(all(s[k] for k in ('peak_rss_kib','max_request_p95_rss_kib','min_decode_tps')) for s in (a,b))
    technical = bool(measured and base['runtime_ok'] and trial['runtime_ok'])
    quality = bool(technical and not losses and not changed and not a['truncated'] and not b['truncated']
                   and all(x.get('failure') not in ('timeout','worker_limit_or_failure','worker_error','incomplete')
                           for x in ref+alt))
    memory = bool(technical and b['peak_rss_kib']*1024 <= 20_000_000_000 and
                  b['max_request_p95_rss_kib']*1024 <= 16_000_000_000)
    faster = bool(technical and b['median_decode_tps']>=a['median_decode_tps'])
    lower = bool(technical and b['peak_rss_kib']<a['peak_rss_kib'] and
                 b['max_request_p95_rss_kib']<a['max_request_p95_rss_kib'])
    return dict(paired=paired,technical=technical,base=a,trial=b,changed=changed,losses=losses,
                quality_passed=quality, memory_target=memory, lower_rss=lower,
                candidate=bool(quality and lower and faster),
                goal_met=bool(quality and memory and b['min_decode_tps']>=10))


def ram_start(label, until):
    global ram_server
    args = [str(server),'-m',str(md/entries[0].rfilename),'--load-mode','mmap','--n-gpu-layers','0',
            '--ctx-size','1024','--parallel','1','--batch-size','32','--ubatch-size','16',
            '--threads','4','--no-warmup','--host','127.0.0.1','--port','18089']
    for flag,value in [('--fit','off'),('--threads-batch','4'),('--no-kv-offload',None),
                       ('--cache-ram','0'),('--reasoning','off')]:
        if flag in h:
            args.extend([flag,value] if value else [flag])
    e = env.copy()
    for key in ('K35_TRACE','K37_TRACE','K37_SLICES','K38_DIR'):
        e.pop(key,None)
    e.update(KAMARA_ROUTER_LAYER='24',KAMARA_ROUTER_K='12',K35_ARCHIVE=str(archive),
             K3RAM_FAST=str(int(label!='base')),K3RAM_TRIM=str(int(label=='trim')))
    with (root/(label+'.log')).open('w') as log:
        ram_server = subprocess.Popen(args,env=e,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    ready = min(until-60,time.monotonic()+600)
    while time.monotonic()<ready and ram_server.poll() is None:
        try:
            with urllib.request.urlopen('http://127.0.0.1:18089/health',timeout=4) as z:
                if z.status==200 and ram_server.poll() is None:
                    return ram_server.pid
        except OSError:
            pass
        time.sleep(2)
    raise RuntimeError('server startup')


def ram_stop():
    if ram_server is not None and ram_server.poll() is None:
        try:
            os.killpg(ram_server.pid, signal.SIGTERM)
            ram_server.wait(timeout=15)
        except subprocess.TimeoutExpired:
            os.killpg(ram_server.pid, signal.SIGKILL)
            ram_server.wait(timeout=10)
        except ProcessLookupError:
            ram_server.wait(timeout=5)


def ram_arm(label, until, suite):
    run = dict(label=label, rows=[],runtime_ok=False)
    r['arms'].append(run)
    stamp = time.monotonic()
    try:
        pid = ram_start(label,until)
        emit('ram_server', label=label, **ram_probe(pid), **ram_maps(pid,archive))
        for idx,task in enumerate(suite):
            row = ram_ask(pid,task,until)
            run['rows'].append(row)
            if idx in (0,3,len(suite)-1):
                row.update(ram_maps(pid,archive))
            emit('ram_result', label=label, **row)
            if ram_server.poll() is not None:
                raise RuntimeError('server stopped')
    finally:
        ram_stop()
    logs = (root/(label+'.log')).read_text(errors='replace')
    hits = re.findall(r'K37_PLE requests=(\d+) hits=(\d+) misses=(\d+)',logs)
    trims = re.findall(r'K3RAM_TRIM sweeps=(\d+) ranges=(\d+) errors=(\d+) skipped=(\d+)',logs)
    trim_ok = bool(trims and int(trims[-1][1])>0 and int(trims[-1][2])==0) if label=='trim' else not trims
    run.update(ple=hits[-1] if hits else None,trim=trims[-1] if trims else None,
               elapsed_s=round(time.monotonic()-stamp,2),
               runtime_ok=bool(hits and all(int(q)==int(v)>0 and int(m)==0 for q,v,m in hits)
                   and ('K3RAM_DECODER '+('base' if label=='base' else 'fast')) in logs
                   and 'KAMARA_ROUTER_ACTIVE layer=24 k=12' in logs and trim_ok))
    emit('ram_arm', **{k:v for k,v in run.items() if k!='rows'})
    return run


def ram_advise(handle, begin, end):
    if not hasattr(os, 'posix_fadvise') or not hasattr(os,'POSIX_FADV_DONTNEED'):
        return False
    page = os.sysconf('SC_PAGE_SIZE')
    start_at = (begin+page-1)//page*page
    size = end//page*page-start_at
    if size<=0:
        return False
    try:
        os.posix_fadvise(handle.fileno(),start_at,size,os.POSIX_FADV_DONTNEED)
        return True
    except OSError:
        return False


def ram_reset():
    # All files belong to this session. Give each arm the same cold start advice.
    # The kernel may ignore advice, so also log actual faults and read volume.
    files = [md/x.rfilename for x in entries]+[archive]
    flags = []
    for path in files:
        with path.open('rb') as f:
            flags.append(ram_advise(f,0,path.stat().st_size))
    return flags
