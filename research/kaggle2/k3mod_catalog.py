"""Read the owner's private input inventory. Do not print dataset or account names."""
import re
import time

PLE_BYTES = 8320040728
GGUF = tuple('Kamara-1.0-%05d-of-00003.gguf'%i for i in (1,2,3))


def pages(fetch, field):
    token = None
    seen = set()
    for _ in range(50):
        for delay in (35,70,120,None):
            try:
                reply = fetch(token)
                break
            except Exception as exc:
                status = getattr(getattr(exc,'response',None),'status_code',None)
                if delay is None or status not in (429,500,502,503,504):
                    raise
                print('K3MOD_CATALOG_BACKOFF',status,delay,flush=True)
                time.sleep(delay)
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
    def matching():
        seen=set()
        for query in ('kamara','k37a','ple'):
            for obj in pages(lambda token:api.dataset_list_with_response(
                     mine=True,search=query,page_size=20,page_token=token),'datasets'):
                ref=obj.ref
                if ref not in seen:
                    seen.add(ref)
                    yield obj
            time.sleep(2)
    for data in matching():
        ref = data.ref
        if not ref or not re.fullmatch(r'[\w-]+/[\w-]+',ref):
            raise ValueError('K3MOD_UNKNOWN_DATASET_REFERENCE')
        if owner and owner.casefold() != ref.split('/')[0].casefold():
            continue
        if not data.is_private:
            continue
        n+=1
        time.sleep(2)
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
    from kagglesdk.datasets.types.dataset_types import DatasetInfo
    resp=ApiGetDatasetMetadataResponse()
    resp.info=DatasetInfo()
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
        import traceback
        print('K3MOD_QUERY_ERROR',type(exc).__name__,str(exc) if str(exc).startswith('K3MOD_') else 'sdk',
              [(f.name,f.lineno) for f in traceback.extract_tb(exc.__traceback__)[-6:]],flush=True)
        raise SystemExit(1) from None
