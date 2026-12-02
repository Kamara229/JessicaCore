"""A10.12 preparation: conservative cache scope for upper FFN-down code edits.

This is only the dependency proof/key. Native replay is NOT enabled here.
Before use, the separate independent-role replay executable must match the
full native path bit for bit on actual TRAIN prefixes and edited banks.
"""
import hashlib
import struct
from .native_late_weights import records

def upper_code_spans(raw,core):
    """Only physical code bytes of FFN-down matrices in L7..L12 may vary."""
    rec=records(raw)
    stride=(34+640)*4
    assert len(core)==12+12*stride+320*4
    emb,=struct.unpack_from('<I',core)
    layers=[struct.unpack_from('<34I',core,12+i*stride) for i in range(12)]
    all_ids=[emb,*[k for layer in layers for k in layer]]
    assert len(all_ids)==409 and set(all_ids)==set(range(409))
    early={emb,*[k for layer in layers[:6] for k in layer]}
    down={layer[18+3*j] for layer in layers[6:] for j in range(6)}
    assert len(down)==36 and not (early&down)
    assert all(rec[k][:2]==(320,1536) for k in down)
    return sorted((rec[k][3],rec[k][4]) for k in down)

def masked_digest(raw,spans):
    """Hash all immutable bytes, including headers, centroids and scales."""
    h=hashlib.sha256(b'C3-A112-UPPER-CODES-v1\0')
    h.update(struct.pack('<Q',len(raw)))
    cursor=0
    for a,b in spans:
        assert cursor<=a<b<=len(raw)
        h.update(struct.pack('<QQ',a,b));h.update(raw[cursor:a])
        cursor=b
    h.update(raw[cursor:])
    return h.digest()

def scope_key(exe,plans,recipe,tokenizer,head,copy,role,prefixes):
    """Training cache key; conservatively bind every other input in full."""
    assert len(plans)==8
    raw=plans[0].read_bytes();core=plans[1].read_bytes()
    h=hashlib.sha256(b'C3-A112-EARLY-SCOPE-v1\0')
    h.update(masked_digest(raw,upper_code_spans(raw,core)))
    for p in (exe,*plans[1:],recipe,tokenizer,head,copy,role):
        h.update(hashlib.sha256(p.read_bytes()).digest())
    h.update(struct.pack('<I',len(prefixes)))
    for ids in prefixes:
        assert 2<=len(ids)<=8192
        h.update(struct.pack('<I',len(ids)));h.update(struct.pack('<'+'I'*len(ids),*ids))
    return h.hexdigest()

def verify_pair(parent,trial,core):
    """Fail closed if anything except those 36 packed code fields changed."""
    a,b=parent.read_bytes(),trial.read_bytes();c=core.read_bytes()
    assert len(a)==len(b)
    spans=upper_code_spans(a,c)
    assert spans==upper_code_spans(b,c)
    cursor=0
    for start,end in spans:
        assert a[cursor:start]==b[cursor:start]
        cursor=end
    assert a[cursor:]==b[cursor:]
    assert masked_digest(a,spans)==masked_digest(b,spans)
    return True

def self_test():
    raw=b'0123456789abcdef'
    spans=[(2,4),(8,11)]
    allowed=bytearray(raw);allowed[2]=0;allowed[10]=0
    assert masked_digest(raw,spans)==masked_digest(bytes(allowed),spans)
    for i in (0,4,7,11,15):
        bad=bytearray(allowed);bad[i]=0
        assert masked_digest(raw,spans)!=masked_digest(bytes(bad),spans)
    assert masked_digest(raw,spans)!=masked_digest(raw,[(2,5),(8,11)])
    print('A112_CACHE_SCOPE_SELF_TEST_OK',flush=True)

if __name__=='__main__':
    self_test()
