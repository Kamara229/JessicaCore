"""A9.10a: standalone C/Torch parity including learned query perturbations."""
import ctypes as C
import subprocess,tempfile
from pathlib import Path
import numpy as np
import torch
from .native_a99_independent_roles import IndependentRoles,self_test

def main():
    self_test()
    with tempfile.TemporaryDirectory() as d:
        so=Path(d)/'roles.so'
        subprocess.run(['cc','-O2','-std=c11','-shared','-fPIC',str(Path(__file__).with_name('native_a910_independent_roles.c')),'-lm','-o',str(so)],check=True)
        fn=C.CDLL(str(so)).a910_independent_roles
        ptr=np.ctypeslib.ndpointer(dtype=np.float32,flags='C_CONTIGUOUS')
        fn.argtypes=[ptr,ptr,ptr,C.c_size_t,ptr,ptr,ptr,ptr];fn.restype=C.c_int
        rng=np.random.default_rng(20261201)
        error=0.;cases=0
        for t in (2,3,17,128,512):
            for mode in ('random','collapsed_arcs','constant_values','large_offset'):
                x=rng.normal(size=(t,320)).astype('f4')
                v=rng.normal(size=(t,32)).astype('f4')
                a=(rng.normal(size=(8,t))*9).astype('f4')
                if mode=='collapsed_arcs':a.fill(0)
                if mode=='constant_values':v[:]=v[0]
                if mode=='large_offset':x+=100;v+=60
                for active in (False,True):
                    m=IndependentRoles()
                    with torch.no_grad():
                        if active:
                            m.gain.copy_(torch.from_numpy(rng.normal(size=8).astype('f4')))
                            m.query.add_(torch.from_numpy(rng.normal(size=(8,32)).astype('f4'))*.1)
                        expected=m(torch.from_numpy(x),torch.from_numpy(v),torch.from_numpy(a)).numpy()
                    out=np.zeros(32,dtype='f4')
                    assert fn(x,v,a,t,m.basis.numpy(),m.query.detach().numpy(),m.gain.detach().numpy(),out)==0
                    assert np.allclose(out,expected,rtol=2e-4,atol=5e-6),(t,mode,active,float(np.max(np.abs(out-expected))))
                    if not active or mode=='constant_values':assert not out.any()
                    error=max(error,float(np.max(np.abs(out-expected))));cases+=1
        print('A910_NATIVE_PARITY_OK',dict(cases=cases,max_abs=error))
if __name__=='__main__':main()
