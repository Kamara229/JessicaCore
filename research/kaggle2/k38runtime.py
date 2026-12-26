"""Run a single CPU llama-server, with scoped, per-request adapter controls."""
import urllib.request,urllib.error,contextlib,resource
def patch38(src):
    path=src/"src/llama-context.cpp"
    body=path.read_text()
    marker="ggml_backend_tensor_get_async(backend_res, t_logits, logits_out, 0, n_outputs*n_vocab*sizeof(float));"
    assert body.count(marker)==1
    data=HEAD38+"\n"+body.replace(marker,marker+"\n"+ATTACH38)
    path.write_text(data)
    return digest38(data.encode())

def post38(path,body,timeout=45):
    q=urllib.request.Request("http://127.0.0.1:18089/"+path,
        data=json.dumps(body).encode(),headers={"Content-Type":"application/json"})
    with urllib.request.urlopen(q,timeout=max(1,min(timeout,budget(320)))) as response:
        return json.load(response)

def ctl38(mode):
    (root/'mode.tmp').write_text(mode)
    (root/'mode.tmp').replace(root/'mode')
    (root/'counter').unlink(missing_ok=True)
    (root/'capture').unlink(missing_ok=True)

def setup38():
    global process38
    args=[str(server),"-m",str(md/entries[0].rfilename),"--load-mode","mmap","--n-gpu-layers","0",
        "--ctx-size","1024","--parallel","1","--batch-size","32","--ubatch-size","16","--threads","4",
        "--no-warmup","--host","127.0.0.1","--port","18089"]
    for flag,arg in [("--fit","off"),("--threads-batch","4"),("--no-kv-offload",None),
                     ("--reasoning-budget","64"),("--reasoning-format","deepseek"),("--cache-ram","0"),("--reasoning","on")]:
        if flag in h: args+=[flag]+([arg] if arg else [])
    e=env.copy()
    for key in ("K35_TRACE","K37_TRACE","K37_SLICES"):e.pop(key,None)
    e.update(KAMARA_ROUTER_LAYER="24",KAMARA_ROUTER_K="12",K35_ARCHIVE=str(archive),K38_DIR=str(root))
    ctl38('O')
    with (root/"serve.log").open("a") as log:
        process38=subprocess.Popen(args,env=e,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    until=time.monotonic()+min(600,budget(480))
    while time.monotonic()<until and process38.poll() is None:
        try:
            with urllib.request.urlopen('http://127.0.0.1:18089/health',timeout=4) as z:
                if z.status==200:
                    emit('k38_server',phase=phase)
                    return
        except OSError:pass
        time.sleep(2)
    raise RuntimeError('inference server startup failed')

def shutdown38():
    if process38 is not None and process38.poll() is None:
        try:os.killpg(process38.pid,signal.SIGTERM);process38.wait(timeout=14)
        except subprocess.TimeoutExpired:os.killpg(process38.pid,signal.SIGKILL);process38.wait(timeout=6)
        except ProcessLookupError:pass

def tokens38(text,chat=False):
    return post38('tokenize',dict(content=text,add_special=chat,parse_special=chat))['tokens']
def chat38(prompt):
    return dict(messages=[dict(role="user",content=prompt)],temperature=0,seed=12345,stream=False,
                chat_template_kwargs={"enable_thinking":False})
def prefix38(prompt):
    template=post38("apply-template",chat38(prompt))["prompt"]
    return tokens38(template,True) if isinstance(template,str) else template
def one38(prefix,mode,timeout=150):
    ctl38(mode)
    result=post38("completion",dict(prompt=prefix,n_predict=1,return_tokens=True,temperature=0,
                  seed=12345,cache_prompt=False,stream=False),timeout)
    return (result.get('tokens') or [],result.get('content',''))
def capture38(prefix):
    output=one38(prefix,'T')
    data=(root/'capture').read_bytes()
    d,nv=struct.unpack_from('<2i',data)
    assert len(data)==8+4*(d+nv) and d>0 and nv>0
    x=np.frombuffer(data,'<f4',d,offset=8).copy()
    scores=np.frombuffer(data,'<f4',nv,offset=8+4*d)
    assert np.isfinite(x).all() and np.linalg.norm(x)>0 and np.isfinite(scores).any()
    return output,x,scores

def smoke38():
    prefix=prefix38("Output the single digit 7.")
    off=one38(prefix,'O')
    same,x,y=capture38(prefix)
    assert same==off, 'capturing altered output'
    d,n=len(x),len(y)
    target=next(z for z in ('8','9','4') if z!=off[1].strip() and len(tokens38(z))==1)
    token=tokens38(target)[0]
    (root/'head').write_bytes(encode38(n,[token],np.zeros(d),np.zeros((d,4)),np.zeros((1,4))))
    zero=one38(prefix,'Z')
    assert zero==off and (root/'counter').stat().st_size>0, 'zero control failed'
    forced=one38(prefix,'S')
    assert forced!=off and (forced[0]==[token] or forced[1].strip()==target), 'sampler hook failed'
    ctl38('O')
    r['hook']=dict(d=d,vocab=n,zero_equal=True,override_confirmed=True)
    emit('k38_hook',**r['hook'])
    return d,n
