import hashlib
import numpy as np
import torch
from .index_patch import encode_patch
from .packed_edit import merge_packed,read_code

def pack(a,bits):
    ids=a.numpy().reshape(-1).astype(np.uint8)
    return np.packbits(((ids[:,None]>>np.arange(bits,dtype=np.uint8))&1).reshape(-1),bitorder='little').tobytes()

def run():
    torch.manual_seed(23);parent=hashlib.sha256(b'parent').hexdigest();cases=[]
    for bits in (3,4,5):
        for shape in ((1,1),(3,5),(320,40),(320,1152)):
            a=torch.randint(1<<bits,shape);b=a.clone();n=a.numel()
            ix=torch.unique(torch.cat((torch.tensor([0,n-1]),torch.randperm(n)[:64])))
            b.view(-1)[ix]=(b.view(-1)[ix]+1)%(1<<bits)
            raw=pack(a,bits);patch=encode_patch(parent,a,b,1<<bits)
            new=merge_packed(patch,parent,raw,shape,bits)
            assert new==pack(b,bits) and len(new)==len(raw)
            assert merge_packed(encode_patch(parent,b,a,1<<bits),parent,new,shape,bits)==raw
            assert merge_packed(encode_patch(parent,a,a,1<<bits),parent,raw,shape,bits)==raw
            bad=bytearray(raw);bad[0]^=1
            for args in ((patch,'00'*32,raw,shape,bits),(patch,parent,bytes(bad),shape,bits),(patch[:-1],parent,raw,shape,bits)):
                try:merge_packed(*args)
                except AssertionError:pass
                else:raise AssertionError('invalid merge accepted')
            cases.append({'bits':bits,'shape':shape,'edits':len(ix),'bytes_before':len(raw),'bytes_after':len(new)})
    print({'cases':len(cases),'exact_repack':True,'exact_reverse':True,'empty_patch':True,'invalid_rejections':3*len(cases),'largest':[r for r in cases if r['shape']==(320,1152)]})
if __name__=='__main__':run()
