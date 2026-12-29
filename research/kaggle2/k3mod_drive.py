"""Orchestrate the one-time private assembly using an authenticated runner only."""
import ast
import json
import os
from pathlib import Path
import re
import time
from k3mod_catalog import discover, GGUF
from k3mod_publish import probe_upload, publish, _private


def mod_plan(api, owner, build):
    if build:
        from k3mod_saved import saved_core
        core=saved_core(api,owner)
        found=discover(api,owner)
        if found['core'] not in (None,core):
            raise ValueError('unexpected core reference')
        found['core']=core
        return found
    refs={}
    for key in ('core','ple'):
        slug=os.environ['K3MOD_'+key.upper()]
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{1,60}',slug):
            raise ValueError('invalid module identifier')
        with api.build_kaggle_client() as client:
            if not _private(api,client,owner,slug):
                raise ValueError('private input not confirmed')
        refs[key]=owner+'/'+slug
    return refs


def assemble(api,owner,plan,execute,code,nonce,seconds,save,progress):
    run=os.environ['GITHUB_RUN_ID']
    assert run.isdecimal() and os.environ['GITHUB_RUN_ATTEMPT']=='1'
    until=time.monotonic()+seconds
    def invoke(name):
        limit=int(until-time.monotonic())-360
        if limit<900:
            raise TimeoutError('modular setup budget')
        ans=execute('_staged=mod_work_call('+name+')','json.dumps(_staged)',limit)
        if ans is None:
            raise RuntimeError('K3MOD_WORK_DISCONNECTED')
        record=json.loads(ast.literal_eval(ans))
        if record['ok'] is not True:
            raise RuntimeError('K3MOD_WORK_INCOMPLETE')
        return record['files']

    result=dict(phase='assemble',cpu_only=True,verified=False,errors=[],promotion=False,
                recovered=False,modules={},run=run,checkpoint_saved=False)
    def checkpoint():
        save('cpu-checkpoint.json',dict(phase='assemble',run=run,modules=result['modules']))
        result['checkpoint_saved']=True
        save('cpu-report.json',result)

    def stored(key,details,files):
        if details['verified'] is not True or not details['private']:
            raise RuntimeError('K3MOD_STORAGE_NOT_CONFIRMED')
        result['modules'][key]=dict(slug=details['slug'],private=True,files=files,existing=False)
        checkpoint()
        progress(dict(stage='mod_saved',module=key,bytes=details['bytes'],private=True))

    try:
        answer=execute(code,'json.dumps([r["nonce"],mod_marker])',180)
        if not answer:
            raise RuntimeError('K3MOD_ASSEMBLY_INIT')
        reply,marker=json.loads(ast.literal_eval(answer))
        assert nonce==reply and marker['name']==GGUF[2] and marker['bytes']==384
        for key,ref in plan.items():
            if ref:
                slug=ref.split('/')[1]
                with api.build_kaggle_client() as client:
                    if not _private(api,client,owner,slug):
                        raise RuntimeError('K3MOD_EXISTING_INPUT_NOT_PRIVATE')
                result['modules'][key]=dict(slug=slug,private=True,existing=True)
        if not plan['core']:
            probe=probe_upload(api,execute,marker)
            progress(dict(stage='mod_storage_ready',bytes=384))
            files=invoke('mod_core_files')
            if {x['name'] for x in files}!=set(GGUF)|{'kamara-modules.json','kamara-run.py'}:
                raise ValueError('unexpected package')
            details=publish(api,owner,execute,files,'kamara-10-pool-'+run,probe=probe)
            stored('core',details,files)
        else:
            progress(dict(stage='mod_storage_ready',existing=True))
            progress(dict(stage='mod_split_complete',existing=True))
        progress(dict(stage='mod_core_ready',verified=True))
        if not plan['ple']:
            if os.environ.get('K3MOD_RECOVER')!='once':
                raise RuntimeError('K3MOD_ARCHIVE_REQUIRED')
            if until-time.monotonic()<5400:
                raise RuntimeError('K3MOD_RECOVERY_BUDGET')
            result['recovered']=True
            checkpoint()
            progress(dict(stage='mod_recover_once',source=52383378582))
            files=invoke('mod_restore_once')
            if files != [dict(name='ple.k37',bytes=8320040728,
                     sha256='a4f89e182f93fdd5ef30309d7ab4e0ffb11238a0bebd0c44e3b34edd7e38b061')]:
                raise ValueError('PLE integrity')
            details=publish(api,owner,execute,files,'kamara-10-ple-k37a-'+run)
            stored('ple',details,files)
        else:
            progress(dict(stage='mod_ple_ready',existing=True))
        result['verified']=set(result['modules'])=={'core','ple'}
        checkpoint()
        progress(dict(stage='mod_package',verified=result['verified'],recovered=result['recovered']))
    except Exception as ex:
        where=str(ex)
        issue=where if re.fullmatch(r'(MODULE_|K3MOD_)[a-zA-Z0-9_]{1,100}',where) else type(ex).__name__
        result['errors'].append(issue)
        progress(dict(stage='mod_incomplete',error=issue))
        return 'KAMARA_K3_CAL_INCOMPLETE'
    finally:
        try:
            result['released']=execute('_released=mod_release()','_released',90)=='True'
        except Exception as ex:
            # Preserve the verified inventory even if the channel closed.
            # The outer finally still deletes the kernel and cancels the session.
            result['released']=False
            result['errors'].append('K3MOD_RELEASE_'+type(ex).__name__)
            progress(dict(stage='mod_release_unconfirmed',kind=type(ex).__name__))
        result['verified']=result['verified'] and result['released']
        checkpoint()
    return 'CAPABILITY_BENCHMARK_RECORDED' if result['verified'] else 'KAMARA_K3_CAL_INCOMPLETE'
