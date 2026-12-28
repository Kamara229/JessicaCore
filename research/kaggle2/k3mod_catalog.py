"""Read the owner's private input inventory. Do not print dataset or account names."""
import re

PLE_BYTES = 8320040728
GGUF = tuple('Kamara-1.0-%05d-of-00003.gguf'%i for i in (1,2,3))


def pages(fetch, field):
    token = None
    seen = set()
    for _ in range(50):
        reply = fetch(token)
        if reply is None or getattr(reply, 'error_message', ''):
            raise ValueError('K3MOD_CATALOG_UNAVAILABLE')
        yield from getattr(reply, field) or []
        token = getattr(reply,'next_page_token',None)
        if not token:
            return
        if token in seen:
            break
        seen.add(token)
    raise ValueError('K3MOD_CATALOG_INCOMPLETE')


def discover(api, owner=None):
    found = dict(core=[], ple=[])
    n = 0
    for data in pages(lambda token:api.dataset_list_with_response(
            mine=True, page=None, page_size=20, page_token=token), 'datasets'):
        n += 1
        ref = data.ref
        if not re.fullmatch(r'[\w-]+/[\w-]+', ref):
            raise ValueError('K3MOD_UNKNOWN_DATASET_REFERENCE')
        if owner and owner.casefold() != ref.split('/')[0].casefold():
            continue
        if not getattr(data,'is_private',False):
            continue
        sizes = {item.name:int(item.total_bytes) for item in pages(
            lambda token:api.dataset_list_files(ref,page_size=20,page_token=token),'files')}
        if (all(x in sizes for x in GGUF) and 'kamara-modules.json' in sizes
            and sizes[GGUF[2]]==384 and ref.split('/')[1].startswith('kamara-10-pool-')):
            found['core'].append(ref)
        if any(size == PLE_BYTES and name.rsplit('/',1)[-1].lower().endswith(('.k37','.k37a','.bin'))
               for name,size in sizes.items()):
            found['ple'].append(ref)
    print('K3MOD_CATALOG',dict(owned=n,modules=len(found['core']),ple=len(found['ple'])),flush=True)
    if any(len(v)>1 for v in found.values()):
        raise ValueError('K3MOD_AMBIGUOUS_MODULES')
    return {key:next(iter(refs),None) for key,refs in found.items()}


def sdk_check():
    from kagglesdk.blobs.types.blob_api_service import ApiStartBlobUploadRequest, ApiBlobType
    from kagglesdk.datasets.types.dataset_api_service import (
        ApiCreateDatasetRequest, ApiDatasetNewFile, ApiGetDatasetMetadataResponse, ApiDataset)
    from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest, ApiCreateKernelSessionRequest
    resp=ApiGetDatasetMetadataResponse()
    print('K3MOD_SDK_FIELDS',dict(list_privacy=hasattr(ApiDataset(),'is_private'),ref=hasattr(ApiDataset(),'ref'),
          metadata_privacy=hasattr(resp.info,'is_private'),info=type(resp.info).__name__,
          private_create=hasattr(ApiCreateDatasetRequest(),'is_private'),
          notebook_inputs=hasattr(ApiSaveKernelRequest(),'dataset_data_sources'),
          session_inputs=hasattr(ApiCreateKernelSessionRequest(),'dataset_data_sources')),flush=True)


if __name__=='__main__':
    from kaggle.api.kaggle_api_extended import KaggleApi
    client = KaggleApi()
    client.authenticate()
    sdk_check()
    try:
        discover(client)
    except Exception as exc:
        import traceback, subprocess
        print('K3MOD_QUERY_ERROR',type(exc).__name__,str(exc) if str(exc).startswith('K3MOD_') else 'sdk',
              [(f.name,f.lineno) for f in traceback.extract_tb(exc.__traceback__)[-7:]],flush=True)
        ls=subprocess.run(['kaggle','datasets','list','--mine','--csv'],capture_output=True,text=True,timeout=90)
        print('K3MOD_LIST_CHECK',ls.returncode,len(ls.stdout.splitlines()),
              'no datasets' in ls.stdout.lower(), 'ref,' in ls.stdout.lower(),
              [x for x in ('401','403','404','400','429','unrecognized','permission','error','no datasets') if x in ls.stderr.lower()],flush=True)
        raise SystemExit(1) from None
