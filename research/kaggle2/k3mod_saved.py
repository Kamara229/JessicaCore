"""Inspect only the previously committed modular data, without opening a CPU session."""
import re
import subprocess
from k3mod_catalog import GGUF

CORE='kamara-10-pool-52413052852'
SIZES=dict(zip(GGUF,(4181885888,33397156384,384)))
SIZES.update({'kamara-modules.json':1912,'kamara-run.py':180265})


def brief(exc):
    res=getattr(exc,'response',None)
    msg=(str(exc)+' '+str(getattr(res,'text',''))[:750]).lower()
    return type(exc).__name__,getattr(res,'status_code',None),[k for k in ('permission','denied','not exist','not found','license','unavailable','not allowed','quota','authentication','unauthorized','removed','forbidden','maintenance','not authorized','processing','validation','rate limit','captcha','denied on resource','consent','invalid') if k in msg]


def current_owner():
    c=subprocess.run(['kaggle','config','view'],capture_output=True,text=True,timeout=40)
    m=re.search(r'(?im)^\s*(?:-\s*)?username\s*:\s*([a-z0-9][a-z0-9_-]*)\s*$',c.stdout)
    if c.returncode or not m:raise RuntimeError('unverified owner')
    return m.group(1)


def inspect_saved(api,owner):
    from kagglesdk.datasets.types.dataset_api_service import ApiGetDatasetRequest,ApiGetDatasetMetadataRequest
    handle=owner+'/'+CORE
    try:
        print('K3MOD_PREVIOUS_STATUS',api.dataset_status(handle),flush=True)
    except Exception as e:print('K3MOD_STATUS_FAILED',brief(e))
    try:
        rows=api.dataset_list(mine=True,sort_by='updated') or []
        print('K3MOD_COUNTS',len(rows),sum(d.ref.split('/')[0]==owner for d in rows),sum(bool(d.is_private) for d in rows),flush=True)
        rows=[d for d in rows if 'kamara' in str(d.title).lower() or 'kamara' in d.ref.split('/')[-1].lower() or 37500000000 < d.total_bytes < 37600000000]
        for d in rows:
            slug=d.ref.split('/')[-1]
            print('K3MOD_RECENT',d.is_private,d.ref.split('/')[0]==owner,
                  slug if re.fullmatch(r'[a-z0-9-]*kamara[a-z0-9-]*',slug) else 'other',
                  d.title==CORE,d.total_bytes)
            if d.title==CORE and d.is_private and d.ref.split('/')[0]==owner:
                handle=d.ref
        print('K3MOD_MATCHES',len(rows),[(d.ref==handle,d.is_private,d.total_bytes,
               d.ref.split('/')[-1] if re.fullmatch('kamara-10-.*52413052852',d.ref.split('/')[-1]) else '-') for d in rows if d.ref.split('/')[0]==owner])
    except Exception as e:print('K3MOD_MATCH_FAILED',brief(e))
    for meta in (False,True):
        try:
            req=ApiGetDatasetMetadataRequest() if meta else ApiGetDatasetRequest()
            req.owner_slug=owner
            req.dataset_slug=handle.split("/")[1]
            with api.build_kaggle_client() as client:
                c=client.datasets.dataset_api_client
                data=c.get_dataset_metadata(req).info if meta else c.get_dataset(req)
            print('K3MOD_DATASET',meta,type(data).__name__,getattr(data,'is_private',None),
                  getattr(data,'current_version_number',None),getattr(data,'total_bytes',None))
        except Exception as e:print('K3MOD_DATASET_FAILED',meta,brief(e))
    try:
        listing=api.dataset_list_files(handle)
        sizes={f.name:int(f.total_bytes) for f in listing.files}
        print('K3MOD_FILE_CHECK',len(sizes),sizes==SIZES,sorted(sizes.values()),[s for s in SIZES if s not in sizes])
        if sizes == SIZES:
            return True
    except Exception as e:print('K3MOD_FILES_FAILED',brief(e))


if __name__=='__main__':
    from kaggle.api.kaggle_api_extended import KaggleApi
    api=KaggleApi()
    api.authenticate()
    import time
    owner=current_owner()
    for delay in (90,120,180,240,300,360,0):
        if inspect_saved(api,owner):
            break
        if delay:
            print('K3MOD_WAIT_FOR_INDEX',delay,flush=True)
            time.sleep(delay)
    else:
        raise SystemExit('K3MOD_CONFIRMED_UPLOAD_NOT_YET_AVAILABLE')
