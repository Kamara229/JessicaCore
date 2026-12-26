"""Offline C3 split, loss metrics, readback, selection and corruption tests."""
from pathlib import Path
import tempfile, json, unittest, types
from unittest.mock import patch
import numpy as np
here=Path(__file__).resolve().parent
m=types.ModuleType('codec39')
for name in ('k37moe.py','k39codec.py'):
    exec(compile((here/name).read_text(),name,'exec'),vars(m))
m.budget=lambda s: 1800
m.emit=lambda *a,**kw:json.dumps(kw,allow_nan=False)

class Test39(unittest.TestCase):
    def test_exact_size_and_loss(self):
        w=np.random.default_rng(391).normal(0,.025,(640,2560)).astype(np.float32)
        orig=m._m37_pack(w,3,8,3700000)
        packed=m._m39_pack(w,orig)
        self.assertEqual(m._m39_pack(w,orig),packed)
        self.assertEqual(len(orig)*180,15007680)
        self.assertEqual(len(packed),109100)
        self.assertLess(8*len(packed)/w.size,.55)
        restored=m._m39_unpack(packed)
        self.assertEqual(restored.shape,w.shape)
        self.assertLess(np.linalg.norm(w-restored),np.linalg.norm(w-m._m37_unpack(orig)))
        for b in [packed[:25],packed[:-1],packed[:99]+bytes([packed[99]^1])+packed[100:],b'x'+packed[1:]]:
            with self.assertRaises(ValueError):m._m39_unpack(b)
        z=np.zeros((8,64),np.float32)
        self.assertFalse(m._m39_unpack(m._m39_pack(z,m._m37_pack(z,3,8,1))).any())
    def test_select(self):
        x=np.ones(8,np.float32)
        traces={(b,p,e):[x]*(e+1) for b in m._M37_BLOCKS for e in range(30) for p in m._M37_PROJS}
        selected={str(b):dict(expert_tier_calls=m._m37_select(traces,b,512)[0]) for b in m._M37_BLOCKS}
        fixed,extra=m._m39_choose(traces,selected,True)
        self.assertEqual((len(fixed),len(extra)),(60,60))
        self.assertEqual(len({(b,e) for b,e,tier in fixed+extra}),120)
        self.assertEqual(m._m39_choose(traces,selected,False),(fixed,[]))
        self.assertEqual(extra[0],(0,25,'frequent'))
        with self.assertRaises(ValueError):m._m39_choose({},selected,True)
    def test_files(self):
        rng=np.random.default_rng(779)
        matrices={p:rng.normal(0,.08,(32,32)).astype(np.float32) for p in m._M37_PROJS}
        tensors={(0,p):p for p in matrices}
        traces={(0,'gate',j):rng.normal(size=(6,32)).astype(np.float32) for j in (7,8)}
        def read(f,p,e):return matrices[p]
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            result=m._m39_impl(root,read,None,tensors,traces,[(0,7,'frequent')],[(0,8,'middle')])
            json.dumps(result,allow_nan=False)
            for mode,r in result.items():
                folder=root/mode
                self.assertEqual(r['bytes'],sum(p.stat().st_size for p in folder.glob('*.packed')))
                self.assertEqual(r['joint']['n'],6*r['experts'])
                self.assertEqual(r['fp32_scratch_bytes'],sum(p.stat().st_size for p in folder.glob('*.bin')))
                self.assertEqual(r['experts'],2 if mode=='expanded' else 1)
                for p in folder.glob('*.packed'):
                    z=(m._m37_unpack if mode=='c3' else m._m39_unpack)(p.read_bytes())
                    self.assertEqual(z.tobytes(),p.with_suffix('.bin').read_bytes())
            for p in (root/'better').iterdir():
                self.assertEqual(p.read_bytes(),(root/'expanded'/p.name).read_bytes())
            with patch.object(m,'_m37_dequantizer',return_value=(read,{})):
                ref=m._m37_probe(root,root,None,tensors,traces,[(0,7,'frequent')],m.time.monotonic()+10)
            self.assertEqual(result['c3']['manifest_sha256'],ref['modes']['c3']['manifest_sha256'])
            self.assertEqual(result['c3']['joint'],ref['modes']['c3']['errors']['joint'])

if __name__=='__main__':unittest.main()
