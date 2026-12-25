import ctypes,struct,hashlib,subprocess
from pathlib import Path
import numpy as np
def get_encoder(root,source):
    cpp=root/"encode.cpp";cpp.write_text(source);lib=root/"encode.so"
    subprocess.run(["g++","-std=c++17","-O3","-ffast-math","-march=native","-fopenmp","-shared","-fPIC",str(cpp),"-o",str(lib)],check=True,timeout=90)
    fn=ctypes.CDLL(str(lib)).encode;fn.argtypes=[ctypes.c_int]+[ctypes.c_void_p]*4;fn.restype=None
    def pack(x,book):
        x=np.ascontiguousarray(x,np.float32);b=np.ascontiguousarray(book,np.float32)
        n=len(x);assert x.shape==(n,160) and b.shape==(32,4) and np.isfinite(x).all()
        sc=np.empty(n,np.float32);code=np.empty((n,25),np.uint8)
        fn(n,x.ctypes.data,b.ctypes.data,sc.ctypes.data,code.ctypes.data)
        half=sc.astype("<f2");assert np.isfinite(half).all()
        return np.column_stack((half.view(np.uint8).reshape(n,2),code))
    return pack
def unpack_dense(a,book):
    s=a[:,:2].copy().view("<f2").astype(np.float32)
    ix=np.unpackbits(a[:,2:],axis=1,bitorder="little").reshape(len(a),40,5)@(1<<np.arange(5))
    return book[ix].astype(np.float32).reshape(len(a),160)*s
def header(n,book):
    return struct.pack("<4s5I",b"K36D",160,4,5,n,32)+book.astype("<f2").tobytes()
