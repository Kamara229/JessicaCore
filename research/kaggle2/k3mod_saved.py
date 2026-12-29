"""Inspect only the previously committed modular data, without opening a CPU session."""
from k3mod_catalog import GGUF

CORE='kamara-10-pool-52413052852'
SIZES=dict(zip(GGUF,(4181885888,33397156384,384)))
SIZES.update({'kamara-modules.json':1912,'kamara-run.py':180265})


def saved_core(api, owner):
    from k3mod_publish import _confirm
    record = _confirm(api,owner,CORE,SIZES,timeout=450)
    assert record['verified'] and record['private']
    print('K3MOD_EXISTING_CORE_VERIFIED', record['bytes'], flush=True)
    return owner+'/'+CORE
