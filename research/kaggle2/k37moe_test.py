"""Standalone CPU smoke tests; no models or network required."""
import hashlib, json, tempfile, time, unittest
from enum import IntEnum
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import k37moe as m

class QTest(IntEnum):
    TEST=37

class Traces(dict):
    pass

class TestMoe(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(71)
        m.emit=lambda *a,**kw: json.dumps(kw,allow_nan=False)
        m.budget=lambda reserve: 30

    def test_codecs(self):
        w=self.rng.standard_normal((32,128),dtype=np.float32)
        result={}
        for mode,(bits,d) in m._M37_MODES.items():
            raw=m._m37_pack(w,bits,d,17)
            result[mode]=raw
            self.assertEqual(raw,m._m37_pack(w,bits,d,17))
            self.assertEqual(len(raw),48+(1<<bits)*d*2+w.size//256+w.size//d*bits//8)
            rec=m._m37_unpack(raw)
            self.assertEqual(rec.shape,w.shape)
            self.assertLess(np.linalg.norm(w-rec),np.linalg.norm(w))
            with self.assertRaises(ValueError):
                m._m37_unpack(raw[:-1]+bytes([raw[-1]^4]))
            with self.assertRaises(ValueError):
                m._m37_unpack(raw[:-1])
        improved,_,middle=m._m37_refine(w,result["c3"])
        self.assertEqual(len(improved),len(result["v6"]))
        self.assertLessEqual(np.linalg.norm(w-middle),np.linalg.norm(w-m._m37_unpack(result["c3"])))
        self.assertLess(np.linalg.norm(w-m._m37_unwrap_refine(improved)),np.linalg.norm(w-middle))
        zero=np.zeros_like(w)
        self.assertFalse(m._m37_unpack(m._m37_pack(zero,6,16,13)).any())

    def test_route_counts(self):
        v=Traces({(4,"gate",i):[np.ones(32)] for i in range(24)})
        v.counts={k:k[-1]+1 for k in v}
        rows,missing=m._m37_select(v,4,512)
        self.assertEqual((len(rows),missing,len(set(r[0] for r in rows))),(12,488,12))
        self.assertEqual(rows[0],(23,"frequent",24))
        self.assertEqual(rows[-1],(0,"rare",1))
        self.assertEqual(m._m37_select({},4,512)[0][0][1],"unobserved")
        fixed={"4":{"expert_tier_calls":rows}}
        self.assertEqual(m._m37_select({},4,512,fixed)[0][0],(23,"frequent",0))
        fixed["4"]["expert_tier_calls"]=[rows[0],rows[0]]
        with self.assertRaises(ValueError):
            m._m37_select({},4,512,fixed)

    def test_planes(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);source=p/"shard"
            # Two tensors with eight equal-sized pages, larger than one compression chunk.
            data=self.rng.bytes(8193*8*2)
            source.write_bytes(b"START"+data+data)
            digest=hashlib.sha256(source.read_bytes()).digest()
            tensors=[(SimpleNamespace(shape=(1,1,1),n_bytes=len(data),data_offset=5+i*len(data),
                                   name="tensor"+str(i),tensor_type=QTest.TEST),2) for i in range(2)]
            r=m._m37_scan(source,tensors,p,time.monotonic()+20)
            self.assertEqual((r["unique"],r["fragments"],r["repeated_bytes_verified"]),(8,16,len(data)))
            self.assertEqual(r["net_raw_saved_bytes"],len(data)-(p/"sources.idx").stat().st_size)
            self.assertEqual(hashlib.sha256(source.read_bytes()).digest(),digest)
            self.assertFalse(r["complete"])

    def test_probe(self):
        w={k:self.rng.standard_normal(shape,dtype=np.float32)
           for k,shape in [("down",(64,32)),("gate",(32,64)),("up",(32,64))]}
        traces={(0,k,5):[np.ones(z.shape[1],np.float32)] for k,z in w.items()}
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            m,"_m37_dequantizer",return_value=(lambda f,t,e:w[t],{"TEST":"mock"})):
            root=Path(tmp)
            r=m._m37_probe(root,root,None,{(0,p):p for p in w},traces,[(0,5,"middle")],time.monotonic()+30)
            self.assertEqual(r["traced_experts"],1)
            self.assertTrue(r["refinement"]["bytes_equal_v6"])
            for mode in r["modes"].values():
                self.assertEqual(mode["errors"]["joint"]["n"],1)
            for key,z in w.items():
                self.assertEqual((root/"ref"/f"0_{key}_5.bin").read_bytes(),z.tobytes())
                for mode in ("v6","c3"):
                    self.assertEqual((root/mode/f"0_{key}_5.bin").stat().st_size,z.nbytes)
            json.dumps(r,allow_nan=False)

if __name__=="__main__":
    unittest.main()
