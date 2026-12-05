"""Bind exact pre-NRA cache to executable, immutable upstream plans and ordered prefixes."""
import hashlib,json,struct
from pathlib import Path
def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def key(exe,plans,recipe,tokenizer,prefixes):
    if len(plans)!=8:raise ValueError('expected eight native plans')
    h=hashlib.sha256(b'C3-EARLY-CACHE-v1\0')
    for p in (exe,*plans[:5],recipe,tokenizer):h.update(bytes.fromhex(digest(p)))
    h.update(struct.pack('<I',len(prefixes)))
    for ids in prefixes:
        if not 2<=len(ids)<=8192:raise ValueError('bad prefix length')
        h.update(struct.pack('<I',len(ids)));h.update(struct.pack('<'+'I'*len(ids),*ids))
    return h.hexdigest()
def expected_size(prefixes):
    return 20+sum(4+4*len(p)*(1+6*320+32) for p in prefixes)
def seal(path,k,prefixes):
    path=Path(path)
    if path.stat().st_size!=expected_size(prefixes):raise ValueError('bad cache length')
    meta={'key':k,'size':path.stat().st_size,'sha256':digest(path)}
    dst=path.with_suffix('.json');tmp=dst.with_suffix('.tmp')
    tmp.write_text(json.dumps(meta,sort_keys=True));tmp.replace(dst)
    return meta
def verify(path,k,prefixes):
    path=Path(path);m=json.loads(path.with_suffix('.json').read_text())
    if m!={'key':k,'size':expected_size(prefixes),'sha256':digest(path)} or path.stat().st_size!=m['size']:
        raise ValueError('stale or damaged pre-NRA cache')
    return True

def late_gt_key(exe,plans,recipe,tokenizer,prefixes):
    """Only late gate/mix values may vary; all other GT bytes are hashed.
    Six real early layers, zero-based 0..5, never read gates/mix of 6..11."""
    if len(plans)!=8:raise ValueError('expected eight native plans')
    raw=bytearray(Path(plans[2]).read_bytes())
    if len(raw)!=82116 or raw[82016:82020]!=b'C3R2':
        raise ValueError('expected A2.4 compact routed GT')
    for off in (81920,81968):
        raw[off+24:off+48]=bytes(24)
    h=hashlib.sha256(b'C3-EARLY-LATE-GT-v1\0')
    for p in (exe,plans[0],plans[1],plans[3],plans[4],recipe,tokenizer):
        h.update(bytes.fromhex(digest(p)))
    h.update(hashlib.sha256(raw).digest())
    h.update(struct.pack('<I',len(prefixes)))
    for ids in prefixes:
        if not 2<=len(ids)<=8192:raise ValueError('bad prefix length')
        h.update(struct.pack('<I',len(ids)));h.update(struct.pack('<'+'I'*len(ids),*ids))
    return h.hexdigest()
