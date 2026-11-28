"""Canonical sparse index patch; exact parent and original source identity.
Research sidecar, never a replacement for the native archive.
"""
import hashlib
import struct
import torch

HEADER=struct.Struct('<4s32s32sIIBI')
ENTRY=struct.Struct('<IB')

def code_digest(codes):
    flat=codes.detach().cpu().reshape(-1)
    assert flat.numel()>0 and int(flat.min())>=0 and int(flat.max())<32
    return hashlib.sha256(flat.to(torch.uint8).numpy().tobytes()).digest()

def encode_patch(parent_sha, original, revised, width):
    assert original.ndim==2 and original.shape==revised.shape
    assert width in (8,16,32)
    a=original.detach().cpu().reshape(-1);b=revised.detach().cpu().reshape(-1)
    assert int(a.min())>=0 and int(b.min())>=0 and int(a.max())<width and int(b.max())<width
    ix=torch.nonzero(a!=b).flatten().tolist()
    assert a.numel()<=2**32
    body=b''.join(ENTRY.pack(i,int(b[i])) for i in ix)
    header=HEADER.pack(b'CI01',bytes.fromhex(parent_sha),code_digest(original),*original.shape,width,len(ix))
    data=header+body
    return data+hashlib.sha256(data).digest()

def apply_patch(packet,parent_sha,original,expected_width):
    assert len(packet)>=HEADER.size+32
    data,checksum=packet[:-32],packet[-32:]
    assert hashlib.sha256(data).digest()==checksum,'corrupt patch'
    magic,parent,source,o,g,width,count=HEADER.unpack_from(data)
    assert magic==b'CI01' and parent==bytes.fromhex(parent_sha)
    assert original.shape==(o,g) and source==code_digest(original)
    assert width==expected_width and width in (8,16,32)
    assert len(data)==HEADER.size+count*ENTRY.size
    assert count<=o*g
    revised=original.detach().clone().contiguous();flat=revised.view(-1)
    last=-1
    for index,value in ENTRY.iter_unpack(data[HEADER.size:]):
        assert last<index<o*g and value<width and int(flat[index])!=value
        flat[index]=value;last=index
    return revised
