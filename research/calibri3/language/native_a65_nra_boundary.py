"""Read the exact pre-NRA six-layer states, preserving the routed GT carry.
Training-only; no new native production path."""
import struct,tempfile
from pathlib import Path
import numpy as np
from .native_early_cache_key import key,seal,verify
from .native_c3p4_audit import extract
from .native_route_audit import compare
from .native_text_bridge import TextRuntime

def capture(plans,recipe,tokenizer,head,copy,prefixes,fast,early,out):
    reference=extract(TextRuntime(fast,plans,out),'a65_reference',prefixes,tokenizer,recipe,head,'context_scores',copy)
    with tempfile.TemporaryDirectory(prefix='a65_boundary_',dir=out) as td:
        p=Path(td)/'early.bin'
        rt=TextRuntime(early,plans,out,{'C3_EARLY_WRITE':str(p)})
        rows=extract(rt,'a65_capture',prefixes,tokenizer,recipe,head,'context_scores',copy)
        assert compare(rows,reference)['bitwise_equal']
        k=key(early,plans,recipe,tokenizer,prefixes);meta=seal(p,k,prefixes)
        assert verify(p,k,prefixes)
        result=[]
        with p.open('rb') as f:
            assert struct.unpack('<5I',f.read(20))==(0x31434543,6,320,32,len(prefixes))
            for ids in prefixes:
                t=struct.unpack('<I',f.read(4))[0];assert t==len(ids)
                assert struct.unpack('<'+'I'*t,f.read(4*t))==tuple(ids)
                h=np.frombuffer(f.read(4*t*6*320),dtype='<f4').copy().reshape(6,t,320)
                carry=np.frombuffer(f.read(4*t*32),dtype='<f4').copy().reshape(t,32)
                assert np.isfinite(h).all() and np.isfinite(carry).all()
                result.append((h,carry))
            assert not f.read(1)
    return result,reference,meta
