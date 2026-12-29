# First session only. The deployed runner never contains this code.
def mod_small_file(name, content):
    path=mod_dir/name
    with path.open('xb') as out:
        out.write(content)
    return dict(name=name,bytes=len(content),sha256=hashlib.sha256(content).hexdigest())


def mod_download(index):
    import requests
    from huggingface_hub import hf_hub_url
    record=MOD_SOURCE[index]
    dest=mod_work/Path(record['path']).name
    url=hf_hub_url(repo_id=repo,filename=record['path'],revision=rev)
    if not url.startswith('https://huggingface.co/'):
        raise ValueError('unexpected source endpoint')
    with requests.Session() as client:
        stats=_stream_fetch(client.get,url,dest,record['bytes'],record['sha256'])
    mod_check_file(dest,dict(name=dest.name,**record))
    emit('mod_original_verified',number=index+1,**stats)
    return dest


def mod_reader():
    global GGUFReader
    if 'GGUFReader' in globals():
        return
    src=mod_work/'llama'
    run(['git','clone','--depth','1','--branch','b12966','https://github.com/ggml-org/llama.cpp.git',str(src)],240)
    assert subprocess.check_output(['git','-C',str(src),'rev-parse','HEAD'],text=True).strip()=='9a811bab3c4242226acfcdff4b75e64d590a1e0f'
    deps=mod_work/'reader'
    run([sys.executable,'-m','pip','install','--no-cache-dir','--quiet','--no-deps','--target',str(deps),str(src/'gguf-py')],180)
    sys.path.insert(0,str(deps))
    from gguf import GGUFReader


def mod_core_files():
    mod_reader()
    src=[mod_download(i) for i in (0,1)]
    out=split_modules(src,[mod_dir/name for name in MOD_NAMES[:2]],GGUFReader)
    for file in src:
        file.unlink()
    assert [x['name'] for x in out]==list(MOD_NAMES[:2])
    parts=out+[mod_marker]
    doc=dict(format=MOD_FORMAT,source=MOD_SOURCE,model='Kamara 1.0',source_repository=repo,
             revision=rev,source_terms='Retain upstream model license and terms. Private research use.',
             runtime='ggml-org/llama.cpp@9a811bab3c4242226acfcdff4b75e64d590a1e0f + Kamara K37A Pool',
             parameters=176943899520,parts=parts,pool=dict(mode=3,slots=140),
             roles=dict(core=MOD_NAMES[0],experts=MOD_NAMES[1],descriptor=MOD_NAMES[2]),
             ple=dict(name='ple.k37',bytes=MOD_PLE_BYTES,sha256=MOD_PLE_SHA256),
             total_bytes=sum(x['bytes'] for x in parts)+MOD_PLE_BYTES)
    mod_validate(doc)
    meta=mod_small_file('kamara-modules.json',json.dumps(doc,sort_keys=True,indent=2).encode())
    runner=mod_small_file('kamara-run.py',mod_standalone.encode())
    emit('mod_split_complete',total=doc['total_bytes'],manifest_sha256=meta['sha256'])
    return [mod_marker,meta,runner]+out


def mod_restore_once():
    global mod_recovery_started
    if mod_recovery_started:
        raise RuntimeError('second PLE restoration forbidden')
    mod_recovery_started=True
    budget(4200)
    mod_reader()
    absolute=mod_download(2)
    seed=inputs['seed']
    codebook=np.frombuffer(base64.b64decode(seed['book_b64'],validate=True),'<f2').reshape(32,4)
    archive,info=ple37(mod_dir,absolute,GGUFReader(str(absolute)),codebook,True)
    if (not info['full'] or info['sha256']!=MOD_PLE_SHA256 or info['bytes']!=MOD_PLE_BYTES
            or info['k36_sha256']!=MOD_K36_SHA256):
        raise ValueError('restore mismatch')
    verify_ple(archive,seed)
    absolute.unlink()
    emit('mod_ple_ready',bytes=MOD_PLE_BYTES,sha256=MOD_PLE_SHA256)
    return [dict(name='ple.k37',bytes=MOD_PLE_BYTES,sha256=MOD_PLE_SHA256)]


def mod_work_call(work):
    try:
        files=work()
        return dict(ok=True,files=files)
    except Exception as exc:
        import traceback
        # Avoid printing request objects, upload grants, or internet URLs.
        trace=[(x.name,x.lineno) for x in traceback.extract_tb(exc.__traceback__)[-6:]]
        msg=str(exc)
        emit('mod_error',kind=type(exc).__name__,frames=trace,
             reason=msg[:140] if type(exc) in (ValueError,RuntimeError,TimeoutError) and
                 re.fullmatch(r'[-a-zA-Z0-9_ :.,()/]+',msg) and 'http' not in msg else '')
        return dict(ok=False)


def mod_release():
    _stop37.set()
    mod_tmp.cleanup()
    return not mod_work.exists()


assert r['cpu_only']
os.environ.update(OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', MKL_NUM_THREADS='4', CUDA_VISIBLE_DEVICES='')
mod_recovery_started=False
mod_tmp=tempfile.TemporaryDirectory(prefix='kamara-assembly-',dir=choose_stream_root())
mod_work=Path(mod_tmp.name)
mod_dir=mod_work/'bundle'
mod_dir.mkdir(mode=0o700)
mod_marker=mod_small_file(MOD_NAMES[2],mod_descriptor_bytes())
emit('ram_start',phase='assemble',cpu_only=True,seconds=int(deadline-start))
