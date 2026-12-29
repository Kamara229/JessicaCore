"""Build an independent Pool runner and, separately, its one-time assembly client."""
import hashlib
import sys
from k37prepare import here, read, replace
import k3stream_prepare as prior
from k3mod_loader import patch_mod_loader
from k3mod_publish import upload_source


def section(p,a,b,new=''):
    i=p.index(a)
    j=p.index(b,i+len(a))
    return p[:i]+new+p[j:]


def common(p):
    insert='import threading\n_stop37='
    return replace(p,insert,read('k3mod_ple.py')+'\n'+read('k3mod_bundle.py')+'\n'+insert)


def payload():
    p=common(patch_mod_loader(prior.payload()))
    p=replace(p,"phase='stream';inputs=","phase='modular';inputs=")
    p=p.replace('Kamara K3-STREAM','Kamara K3-MOD')
    # Remove PLE encoding and original GGUF download logic from the shipped runtime.
    p=section(p,'def get_encoder(root,source):','TASKS37 = []')
    p=section(p,'def _p37_header(', 'import errno\n\n_PLE_WINDOW')
    p=section(p,'def _ple_source(', 'def patch_zip(src):')
    p=section(p,'def _stream_bounds(', 'def stream_prefix(')
    p=section(p,'def _io_handles(stack):', 'import platform', '''def io_residency():
    # Never turn residency of a shared mount into a measured private RAM value.
    return {name:None for name in ('gguf1','gguf2','gguf3','ple26')}


''')
    p=section(p,'def stream_cold_ranges(index):','def stream_finish():')
    p=replace(p,'                stream_cold_ranges(idx)\n','')
    p=replace(p,"'original_shards_restored'","'modules_unchanged'")
    p=replace(p,"len(r.get('disk_checks', [])) == 7","len(r.get('disk_checks', [])) == 8")
    p=replace(p,"    g['technical'] = g['technical'] and intact", """    # Additional K3-STREAM check for the previously extended logic item.
    last=arm['rows'][-1] if arm['rows'] else {}
    g['stream_last_exact']=(last.get('tokens')==1102 and last.get('finish')=='stop'
        and last.get('answer_sha256')=='09a823e3f46c3eebd9b496b39e12f7946f4522cef9e5f42e40f3052a1d48e186'
        and last.get('route_prefix_hash64')=='7686250874809014198')
    g['technical'] = g['technical'] and intact""")
    p=replace(p,'    from huggingface_hub import HfApi\n    api=HfApi();env=', '    env=')
    p=replace(p,'    scratch=choose_stream_root()',"""    scratch='/tmp'
    md,archive,document=mod_inputs()
    r.update(module_bytes=document['total_bytes'],manifest=document['parts'],ple_rebuilt=False,
             source_ple_loaded=False,origin='private_modules',modules_unchanged=False)
    emit('mod_inputs',total_bytes=r['module_bytes'],archive=MOD_PLE_BYTES,rebuild=False)""")
    p=replace(p,';md=root/"model"','')
    p=replace(p,'assert shutil.disk_usage(root).free>80_000_000_000',
              'assert shutil.disk_usage(root).free>4_000_000_000')
    p=section(p,"        stream_sample('metadata')","        stream_sample('inventory')","""        stream_sample('initial_sha256')
        r['runtime_commit']=commit
        entries=[]
        for record in document['parts']:
            mod_check_file(md/record['name'],record)
            entries.append(SimpleNamespace(rfilename=record['name'],size=record['bytes']))
        assert (md/entries[-1].rfilename).read_bytes()==mod_descriptor_bytes()
        seed=inputs['seed']
        ple=verify_ple(archive,seed)
        r['ple']=ple
        emit('mod_ple',**ple)
""")
    p=replace(p,';cold_ranges={}','')
    p=section(p,'                if g in (\'MoE\',\'PLE\'):', '                m=re.fullmatch(r"blk',"""                if g=='PLE':
                    assert number==3 and shape==[160,2] and b==180 and q=='IQ4_NL'
                    # Logical model counts exclude the descriptor's two marker rows.
                    v[0]+=MOD_PLE_ROWS*160-n
                    v[1]+=MOD_PLE_BYTES-b
                else:
                    assert number==(2 if g=='MoE' else 1)
""")
    p=section(p,"        seed=inputs['seed']\n        book=np.frombuffer", "        ram_server=None")
    p=section(p,"            stream_sample('ple')", "            r['ple_sha256']=",'''            assert groups['MoE']==[120795955200,33397145600,144]
            assert groups['other']==[4947698560,4170872320,1079]
            assert groups['PLE']==[51200245760,MOD_PLE_BYTES,1]
''')
    p=section(p,"            stream_sample('release_setup')", "            stream_sample('server_start')",
              """            advice=dict(inputs='read_only',private_scratch_weights=False)
""")
    p=replace(p,"and 'K3RAM_DECODER base' in logs","and 'K3MOD_ARCHIVE_ONLY' in logs and 'K3RAM_DECODER base' in logs")
    p=replace(p,"r['shards_ok']=check37()", "r['shards_ok']=mod_check_after()")
    p=replace(p,"    emit('ram_arm', **", """    run['archive_only']='K3MOD_ARCHIVE_ONLY' in logs
    emit('ram_arm', **""")
    assert not any(x in p for x in ('hf_hub_url','hf_hub_download','def ple37(','_p37_write','get_encoder('))
    compile(p,'modular-pool','exec')
    return p


def standalone():
    p=payload().replace('__PROBE_NONCE_VALUE__',"'standalone'").replace('__BENCHMARK_SECONDS__','18000')
    return ('# CPU Linux x86_64. Set KAMARA_MODULES and KAMARA_PLE for local input paths.\\n'.replace('\\n','\n')
            +p+"""
r.pop('nonce',None)
print('KAMARA_MODULAR_REPORT',json.dumps(r,allow_nan=False))
if not r['verified']:
    raise SystemExit(1)
""")


def assembly():
    p=common(patch_mod_loader(prior.payload()))
    p=replace(p,"phase='stream';inputs=","phase='assemble';inputs=")
    p=p[:p.index('try:\n    assert r["cpu_only"]')]
    p=replace(p,'\nstream_initialize()\n','\n')
    p+='\n'+read('k3mod_split.py')+'\n'+upload_source()
    p+='\nmod_standalone='+repr(standalone())+'\n'+read('k3mod_assemble.inc')
    compile(p,'modular-assembly','exec')
    return p


def transport(build):
    s=replace(prior.transport(),'slug="kamara-k3-stream-"','slug="kamara-k3-mod-"')
    s=replace(s,'refs.add(io_handle)','''refs.add(io_handle)
stream_handle=owner+"/kamara-k3-stream-stream-t1-r1-52383378582"
refs.add(stream_handle)''')
    a=s.index('def stream_previous_io(')
    b=s.index('active=[]; uncertain=[]; no_batch=0')
    check=s[a:b].replace('stream_previous_io','mod_previous_stream').replace('io_handle','stream_handle')
    check=check.replace('STREAM_PREVIOUS_IO_STATUS','MOD_PREVIOUS_STREAM_STATUS').replace(
        'PREVIOUS_IO_STATUS_UNCONFIRMED','PREVIOUS_STREAM_STATUS_UNCONFIRMED')
    s=s[:b]+check+s[b:]
    s=replace(s,'    if ref==io_handle:', '''    if ref==stream_handle:
        mod_previous_stream(1)
        continue
    if ref==io_handle:''')
    s=replace(s,'stream_previous_io(2)','stream_previous_io(2)\ntime.sleep(1)\nmod_previous_stream(2)')
    s=replace(s,'refs.add(stream_handle)', '''refs.add(stream_handle)
bundle_handle=owner+"/kamara-k3-mod-assemble-t1-r1-52413052852"
refs.add(bundle_handle)''')
    extra=check.replace('mod_previous_stream','mod_previous_assembly').replace('stream_handle','bundle_handle')
    extra=extra.replace('MOD_PREVIOUS_STREAM_STATUS','MOD_PREVIOUS_ASSEMBLY_STATUS').replace(
        'PREVIOUS_STREAM_STATUS_UNCONFIRMED','PREVIOUS_ASSEMBLY_STATUS_UNCONFIRMED')
    s=replace(s,'active=[]; uncertain=[]; no_batch=0',extra+'active=[]; uncertain=[]; no_batch=0')
    s=replace(s,'    if ref==stream_handle:', '''    if ref==bundle_handle:
        mod_previous_assembly(1)
        continue
    if ref==stream_handle:''')
    s=replace(s,'mod_previous_stream(2)','mod_previous_stream(2)\ntime.sleep(1)\nmod_previous_assembly(2)')
    s=replace(s,'request=ApiSaveKernelRequest()',"""from k3mod_drive import mod_plan,assemble
try:
    plan=mod_plan(api,owner,"""+str(build)+""")
except Exception as exc:
    print('K3MOD_INPUT_ERROR',type(exc).__name__,flush=True)
    sys.exit('K3MOD_UNVERIFIED_INPUTS')
request=ApiSaveKernelRequest()""")
    if build:
        s=section(s,'        value=execute(code,"json.dumps(r)",seconds+60)','    except Exception as e:\n        print("JUPYTER_ERROR_TYPE"',
                  '        return assemble(api,owner,plan,execute,code,nonce,seconds,save39,progress39)\n')
    else:
        s=replace(s,'request.is_private=True','request.is_private=True\nrequest.dataset_data_sources=sorted(set(plan.values()))')
        s=s.replace('original_shards_restored','modules_unchanged')
    compile(s,'modular-client','exec')
    return s


def runner():
    s=replace(prior.runner(),'phase=="stream"','phase in ("assemble","modular")')
    s=replace(s,'with log.open("rb") as data:', '''if phase=="assemble":
    target={"start":"mod_storage_ready","inventory":"mod_split_complete","server":"mod_core_ready",
            "hook":"mod_ple_ready","calibrated":"mod_package","finish":None}[mode]
elif mode=="start":
    target="mod_inputs"
with log.open("rb") as data:''')
    s=replace(s,'k3stream_guard.py','k3mod_guard.py')
    compile(s,'modular-steps','exec')
    return s


if __name__=='__main__':
    phase,=sys.argv[1:]
    assert phase in ('assemble','modular')
    build=phase=='assemble'
    source=assembly() if build else payload()
    (here/'k3cal_payload.py').write_text(source)
    (here/'k3cal_session.py').write_text(transport(build))
    (here/'k3mod_steps.py').write_text(runner())
    print('K3MOD_READY',phase,len(source),hashlib.sha256(source.encode()).hexdigest())
