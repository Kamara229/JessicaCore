"""CI01 edits to little-endian packed K8/K16/K32 index streams.
No dense weight materialization. The original archive is never overwritten.
"""
import hashlib
from .index_patch import HEADER,ENTRY


def read_code(data,index,bits):
    start=index*bits;q,shift=divmod(start,8)
    word=data[q] | ((data[q+1] if q+1<len(data) else 0)<<8)
    return (word>>shift)&((1<<bits)-1)


def merge_packed(packet,parent_sha,original,shape,bits):
    assert bits in (3,4,5) and len(shape)==2 and min(shape)>0
    n=shape[0]*shape[1];size=(n*bits+7)//8
    assert len(original)==size and len(packet)>=HEADER.size+32
    data,checksum=packet[:-32],packet[-32:]
    assert hashlib.sha256(data).digest()==checksum
    magic,parent,source,o,g,width,count=HEADER.unpack_from(data)
    assert magic==b'CI01' and parent==bytes.fromhex(parent_sha)
    assert (o,g)==tuple(shape) and width==1<<bits and count<=n
    assert len(data)==HEADER.size+count*ENTRY.size
    # Verify canonical uint8 code identity without reconstructing weight matrices.
    assert hashlib.sha256(bytes(read_code(original,i,bits) for i in range(n))).digest()==source
    assert n*bits%8==0 or original[-1]>>(n*bits%8)==0
    out=bytearray(original);last=-1
    for index,value in ENTRY.iter_unpack(data[HEADER.size:]):
        assert last<index<n and value<width and read_code(out,index,bits)!=value
        q,shift=divmod(index*bits,8);mask=(width-1)<<shift
        word=out[q] | ((out[q+1] if q+1<size else 0)<<8)
        word=(word&~mask)|(value<<shift)
        out[q]=word&255
        if q+1<size:out[q+1]=(word>>8)&255
        else:assert word<256
        last=index
    assert len(out)==size
    return bytes(out)
