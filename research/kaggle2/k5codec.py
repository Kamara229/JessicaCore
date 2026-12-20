import numpy as np
# IQ4_NL packs low half and high half in each byte. Derive levels from pinned gguf.
def encode(raw,levels):
    blocks=np.frombuffer(raw,np.uint8).reshape(-1,18)
    d=blocks[:,:2].copy().view('<f2').astype('f4')
    q=blocks[:,2:]
    x=(np.concatenate((levels[q&15],levels[q>>4]),axis=1)*d).reshape(-1,512)
    if not np.isfinite(x).all():raise ValueError("nonfinite source")
    scale=np.abs(x).mean(axis=1).astype('<f2')
    if not np.isfinite(scale).all():raise ValueError("scale overflow")
    signs=np.packbits(x>=0,axis=1,bitorder="little")
    return np.concatenate([scale.view('u1').reshape(-1,2),signs],axis=1).tobytes()
def decode(raw,levels):
    records=np.frombuffer(raw,np.uint8).reshape(-1,66)
    s=records[:,:2].copy().view('<f2').astype('f4')
    # Pick a nearly symmetric pair in IQ4_NL.
    neg,pos=2,14
    assert levels[neg]==-83 and levels[pos]==89
    d=(s/86).astype('<f2')
    bits=np.unpackbits(records[:,2:],axis=1,bitorder='little').reshape(-1,32)
    q=bits*(pos-neg)+neg
    out=np.empty((len(q),18),dtype='u1')
    out[:,:2].reshape(-1,16,2)[:]=d.view('u1')[:,None,:]
    out[:,2:]=q[:,:16]|(q[:,16:]<<4)
    return out.tobytes()
def pack_ple(path,offset,size,archive,decoded,levels,progress):
    import hashlib
    assert size%288==0 and offset+size<=path.stat().st_size
    step=288*4096
    with path.open('rb') as f,archive.open('xb') as a:
        a.write(f.read(offset))
        for i in range(0,size,step):
            raw=f.read(min(step,size-i))
            assert len(raw)==min(step,size-i)
            a.write(encode(raw,levels))
            if i%(step*1024)==0:progress('pack',fraction=i/size)
        tail=f.read();a.write(tail)
    assert archive.stat().st_size==path.stat().st_size-size+size//288*66
    with archive.open('rb') as a,decoded.open('xb') as g:
        g.write(a.read(offset))
        for i in range(0,size,step):
            buf=a.read(min(step,size-i)//288*66)
            block=decode(buf,levels)
            assert len(block)==min(step,size-i)
            g.write(block)
            if i%(step*1024)==0:progress('decode',fraction=i/size)
        g.write(a.read())
    assert path.stat().st_size==decoded.stat().st_size
    with archive.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
