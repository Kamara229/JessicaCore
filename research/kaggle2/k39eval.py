"""Bounded paired ablations. No answer key reaches the inference service."""
import urllib.error, signal, re, time, json, os, subprocess, hashlib
from pathlib import Path

def hash39(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()

def tasks39():
    legacy={q['id']:dict(q,legacy=True,limit=224 if 'tests' in q else 56) for q in TASKS37}
    bank={t['id']:dict(t,legacy=False,limit=max(t['limit'],96)) for t in EXAM38}
    def part(domain,*numbers):
        return [legacy[f'k37-{domain}-{i:02}'] for i in numbers]
    # Complete the timed out comparisons first, then positive and negative controls.
    old=part('composition',11,12)+part('repair',5,1)+part('semantics',3,5,10,2)+part('synthesis',2,11)
    # Keep the previous truncations at the front. Preserve the exact four-domain balance.
    short=[bank['k38-'+k] for k in ('logic-01','engineering-06','logic-06')]
    more=part('repair',6,12,2)+part('synthesis',5,8,4)+part('semantics',4,7,8,9)
    allskills=[]
    for i in (1,6,2,3,4,5):
        for d in ('logic','engineering','code','data'):
            allskills.append(bank[f'k38-{d}-{i:02}'])
    extra=part('synthesis',1,3,6)+part('repair',3,4,8)+part('semantics',1,6,11,12)+part('composition',1,3,4,6)
    return dict(diagnose=old+short,combine=short+old+more,expand=allskills,extra=extra)

def ask39(task,timeout):
    body=dict(messages=[dict(role="user",content=task["prompt"])],temperature=0,seed=12345,
              max_tokens=task["limit"],stream=False,chat_template_kwargs={"enable_thinking":False})
    req=urllib.request.Request("http://127.0.0.1:18089/v1/chat/completions",data=json.dumps(body).encode(),
                               headers={"Content-Type":"application/json"})
    with urllib.request.urlopen(req,timeout=timeout) as z:ans=json.load(z)
    ch=ans['choices'][0];s=ch['message'].get('content') or ''
    out=dict(answer_sha256=hashlib.sha256(s.encode()).hexdigest(),tokens=ans.get('usage',{}).get('completion_tokens',0),
             finish=ch.get('finish_reason'),complete=ch.get('finish_reason')=='stop',correct=False,passed=0,total=0)
    if out['complete']:
        score=(evaluate37 if task['legacy'] else grade38)(task,s)
        for k in ('correct','passed','total','failure','executed','syntax_ok','helper_called'):
            if k in score:out[k]=score[k]
        if out.get('failure') in ('worker_limit_or_failure','timeout','worker_error','incomplete'):
            out['complete']=False
        if not out['correct']:out.setdefault('failure','wrong_result')
    else:out['failure']='unfinished_generation'
    return out

def compare39(name,base,candidate,selected):
    ids=[t['id'] for t in selected]
    assert len(set(ids))==len(ids) and ids
    def index(run):
        return {x['id']:x for x in run['rows'] if x['complete']}
    aa,bb=index(base),index(candidate)
    common=[k for k in ids if k in aa and k in bb]
    lost=[k for k in common if aa[k]['correct'] and not bb[k]['correct']]
    gained=[k for k in common if not aa[k]['correct'] and bb[k]['correct']]
    original=sum(aa[k]['correct'] for k in common)
    live=base['runtime_verified'] and candidate['runtime_verified']
    return dict(name=name,ids=ids,base=base['arm'],variant=candidate['arm'],planned=len(ids),paired=len(common),
      gained=gained,lost=lost,base_correct=original,variant_correct=original+len(gained)-len(lost),
      missing=[k for k in ids if k not in common],runtime_verified=live,
      passed=bool(live and len(common)==len(ids) and original and not lost))

def run39(arm,selected,until,archive=None,slices=None):
    """Allow one local server recovery for a failed request, not a second answer."""
    args=[str(server),'-m',str(md/entries[0].rfilename),'--load-mode','mmap','--n-gpu-layers','0',
          '--ctx-size','1024','--parallel','1','--batch-size','32','--ubatch-size','16','--threads','4',
          '--no-warmup','--host','127.0.0.1','--port','18089']
    for flag,values in (("--fit",["off"]),("--threads-batch",["4"]),("--no-kv-offload",[]),("--reasoning-budget",["64"]),
                        ("--reasoning-format",["deepseek"]),("--cache-ram",["0"]),("--reasoning",["on"])):
        if flag in h:args+=[flag]+values
    e=env.copy();e.update(KAMARA_ROUTER_LAYER="24",KAMARA_ROUTER_K="12")
    for k in ("K35_ARCHIVE","K35_TRACE","K37_TRACE","K37_SLICES","K38_DIR"):e.pop(k,None)
    if archive:e["K35_ARCHIVE"]=str(archive)
    if slices:e["K37_SLICES"]=str(slices)
    until=min(until,deadline-480)
    obs=[];events=[];live=True;hits=misses=swaps=0
    for attempt in (1,2):
        if time.monotonic()>until-85 or len(obs)==len(selected):break
        log=root/(arm+str(len(r['servers']))+'-'+str(attempt)+'.log')
        p=None;initial=len(obs)
        try:
            with log.open('w') as f:
                p=subprocess.Popen(args,env=e,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
                start_wait=time.monotonic()
                while True:
                    if p.poll() is not None or time.monotonic()>=min(until-55,start_wait+540):
                        raise ConnectionError("server startup")
                    try:
                        with urllib.request.urlopen("http://127.0.0.1:18089/health",timeout=4) as z:
                            if z.status==200:break
                    except OSError:pass
                    time.sleep(2)
                emit('k39_server',phase=phase,arm=arm,n=len(selected),attempt=attempt)
                for t in selected[len(obs):]:
                    tick=time.monotonic()
                    if until-tick<max(55,min(230,t['limit']*0.90)):break
                    row=ask39(t,min(850,int(until-tick)))
                    row.update(id=t['id'],domain=t['domain'],arm=arm,legacy=t['legacy'],limit=t['limit'],
                               seconds=round(time.monotonic()-tick,3),rss_kib=0)
                    try:
                        raw=Path('/proc/%d/status'%p.pid).read_text()
                        row['rss_kib']=int(re.search(r'VmHWM:\s*(\d+)',raw)[1])
                    except (OSError,TypeError):pass
                    obs.append(row);r['results'].append(row)
                    emit('k39_result',**row)
            break
        except (OSError,ConnectionError,TimeoutError,urllib.error.URLError) as ex:
            events.append(type(ex).__name__)
            emit('k39_local_recovery',arm=arm,attempt=attempt,completed=len(obs),reason=events[-1])
        finally:
            if p and p.poll() is None:
                try:os.killpg(p.pid,signal.SIGTERM);p.wait(timeout=12)
                except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait(timeout=8)
                except ProcessLookupError:pass
            lines=log.read_text(errors='replace') if log.exists() else ''
            if len(obs)>initial:
                live &= 'KAMARA_ROUTER_ACTIVE layer=24 k=12' in lines
                reports=re.findall(r'K37_PLE requests=(\d+) hits=(\d+) misses=(\d+)',lines)
                if archive:
                    live &= bool(reports)
                    if reports:
                        q,v,m=map(int,reports[-1]);hits+=v;misses+=m
                        live &= q==v and m==0
                calls=re.findall(r'K37_SWAP touched=(\d+)',lines)
                swaps+=max([int(x) for x in calls] or [0])
    runtime_verified=bool(obs and live and (not archive or hits>0 and not misses) and (not slices or swaps>0))
    metrics=dict(arm=arm,planned=len(selected),observed=len(obs),runtime_verified=runtime_verified,
                 ple_hits=hits,ple_misses=misses,moe_swaps_observed=swaps,events=events)
    r['servers'].append(metrics);emit('k39_runtime',**metrics)
    return dict(**metrics,rows=obs)
