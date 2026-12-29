"""Shared, validated file layout for a read-only Pool bundle."""
import hashlib
import json
from pathlib import Path
import os
import re
from types import SimpleNamespace

MOD_NAMES = tuple('Kamara-1.0-%05d-of-00003.gguf'%i for i in (1,2,3))
MOD_FORMAT = 'Kamara-1.0-Pool-K37A-v1'
MOD_SOURCE = [{"path":"UD-IQ1_S/Qwen3.8-Flash-Next-UD-IQ1_S-00001-of-00003.gguf","bytes":10946618,"sha256":"df6ba2c00267aa4853231fdb203ba76b67b7eadcfb372df65842760b9efa1a8d"},{"path":"UD-IQ1_S/Qwen3.8-Flash-Next-UD-IQ1_S-00002-of-00003.gguf","bytes":37568095648,"sha256":"7101e65fb6084e65c9e2c678291d8b6b62dfcce89c422958633cf5585a68cbb6"},{"path":"UD-IQ1_S/Qwen3.8-Flash-Next-UD-IQ1_S-00003-of-00003.gguf","bytes":28800138432,"sha256":"05716382c280d999b81afff92b2d527fadbfd926ac225ffdc273f2d1d13331c6"}]


def mod_validate(document):
    if (document['format']!=MOD_FORMAT or document['source']!=MOD_SOURCE or
        document['ple'] != dict(name='ple.k37',bytes=MOD_PLE_BYTES,sha256=MOD_PLE_SHA256) or
        document['pool']!=dict(mode=3,slots=140) or document['parameters']!=176943899520):
        raise ValueError('invalid modular manifest')
    parts = document['parts']
    if tuple(x['name'] for x in parts)!=MOD_NAMES:
        raise ValueError('unexpected GGUF list')
    if not 4_170_872_320 < parts[0]['bytes'] < 4_200_000_000 or not 33_397_145_600 < parts[1]['bytes'] < 33_410_000_000:
        raise ValueError('unexpected module size')
    descriptor=mod_descriptor_bytes()
    if parts[2]!=dict(name=MOD_NAMES[2],bytes=len(descriptor),sha256=hashlib.sha256(descriptor).hexdigest()):
        raise ValueError('wrong PLE bridge')
    if not all(type(x['bytes']) is int and re.fullmatch('[a-f0-9]{64}',x['sha256']) for x in parts):
        raise ValueError('invalid module digest')
    if document['total_bytes']!=sum(x['bytes'] for x in parts)+MOD_PLE_BYTES:
        raise ValueError('invalid total')


def mod_inputs():
    # The measured session receives only the two private dataset mounts.
    # The standalone script can instead read these directories locally.
    if os.environ.get('KAMARA_MODULES'):
        folder=Path(os.environ['KAMARA_MODULES']).resolve(strict=True)
        meta=folder/'kamara-modules.json'
        ple=Path(os.environ.get('KAMARA_PLE',str(folder/'ple.k37'))).resolve(strict=True)
    else:
        root=Path('/kaggle/input')
        metas=[x for x in root.rglob('kamara-modules.json') if x.is_file()]
        candidates=[x for x in root.rglob('*') if x.suffix.lower() in ('.k37','.k37a','.bin') and
                    x.is_file() and x.stat().st_size==MOD_PLE_BYTES]
        if len(metas)!=1 or len(candidates)!=1:
            raise RuntimeError('private inputs absent or ambiguous (%d manifests, %d archives)'%(len(metas),len(candidates)))
        meta,ple=metas[0].resolve(strict=True),candidates[0].resolve(strict=True)
        if not all(p.is_relative_to(root) for p in (meta,ple)):
            raise ValueError('unexpected input mount')
    if not 0<meta.stat().st_size<=65536:
        raise ValueError('invalid manifest size')
    manifest=json.loads(meta.read_text())
    mod_validate(manifest)
    return meta.parent,ple,manifest


def mod_check_file(path, record):
    if path.is_symlink() or not path.is_file() or path.stat().st_size!=record['bytes']:
        raise ValueError('missing or unexpected module')
    with path.open('rb',buffering=0) as f:
        if io_file_digest(f,'sha256').hexdigest()!=record['sha256']:
            raise ValueError('module digest mismatch')
    emit('mod_readback',name=record['name'],bytes=record['bytes'])


def mod_check_after():
    for part in document['parts']:
        mod_check_file(md/part['name'],part)
    mod_check_file(archive,document['ple'])
    r['modules_unchanged']=True
    return True
