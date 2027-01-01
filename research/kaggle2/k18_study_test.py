"""Synthetic common-core evidence, generated CPU child and GGML weight semantics."""
import copy
import json
from pathlib import Path
import random
import tempfile
import time
import unittest

import numpy as np

import k17_prepare
import k18_study
from k13_kernel_test import SRC
from k3local_reads_test import declarations


class CoreStudy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p=k18_study.patch(k17_prepare.payload())
        cls.ns=declarations(p)
        cls.child=dict(__name__='test')
        exec(cls.ns['_K18_STUDY_CHILD'],cls.child)
        cls.tables=cls.ns['_k18_tables'](SRC)
        cls.grids=[np.asarray(cls.tables[0],np.uint8)]+[
            np.asarray(v,'<u8').view(np.uint8).reshape(-1,8) for v in cls.tables[1:]]
        cls.p=p

    def test_plan(self):
        self.assertLess(self.p.index('                k16_codec(maps,'),self.p.index('                k18_study(maps,'))
        self.assertLess(self.p.index('                k18_study(maps,'),self.p.index('                k16_reference(deadline'))
        pos=96
        maps={}
        for fmt,n,stride,_ in self.ns['_K18_LAYOUT']:
            for i in range(n):
                maps[f'blk.{i}.ffn_{fmt}_exps.weight']=dict(offset=pos,quant=fmt,bytes=stride*512)
                pos+=stride*512
        select=self.ns['_k18_plan']
        plan=select(maps,pos)
        self.assertEqual(len(plan),9)
        self.assertEqual(len(set(row[2] for row in plan)),9)
        for fmt,idx,base,n,block,ids in plan:
            self.assertEqual(len(set(ids)),15)
            self.assertTrue(set(ids[:7]).isdisjoint(ids[7:]))
            self.assertTrue(all(0<=x<512 for x in ids))
            self.assertEqual(n//block,25600 if fmt=='Q2_0' else 6400)
        with self.assertRaises(ValueError):
            select(maps,pos-1)
        next(iter(maps.values()))['offset']=plan[0][2]
        with self.assertRaises(ValueError):
            select(maps,pos)

    def test_dequantization(self):
        # Independent scalar reference following b12966 ggml-quants.c.
        rng=random.Random(7459)
        for block in (18,66,82):
            data=bytearray()
            expected=[]
            for scale in (.5,1.,-.25):
                raw=np.float16(scale).tobytes()+rng.randbytes(block-2)
                data.extend(raw)
                if block==18:
                    expected.extend(((v>>(2*i)&3)-1)*scale for v in raw[2:] for i in range(4))
                    continue
                for i in range(32):
                    if block==66:
                        pos=2+8*(i//4)
                        signs=int.from_bytes(raw[pos+4:pos+8],'little')
                        bits=self.tables[0][(signs>>(7*(i%4)))&127]
                        code=self.tables[1][raw[pos+i%4]]
                        mult=signs>>28
                    else:
                        bits=raw[34+i]
                        code=self.tables[2][raw[2+i]+(((raw[66+i//4]>>(2*(i%4)))&3)<<8)]
                        mult=(raw[74+i//4]>>(4*((i//2)%2)))&15
                    for j in range(8):
                        w=(code>>(8*j))&255
                        expected.append(scale*(.5+mult)*.25*w*(-1 if bits&(1<<j) else 1))
            got=self.child['floats18'](bytes(data),block,self.grids)
            np.testing.assert_array_equal(got,np.asarray(expected,np.float32))

    def test_sparse_and_noise(self):
        rng=random.Random(88)
        for width in (18,66,82):
            n=width*2048
            core=rng.randbytes(n)
            similar=bytes((x^1 if i%43==0 else x) for i,x in enumerate(core))
            noise=rng.randbytes(n)
            for mode in (0,1,2):
                base=core if mode else b''
                info=self.child['measure18']([similar]*4+[noise]*4,base,width,mode)
                self.assertTrue(info['exact'])
                self.assertEqual(info['raw_fallback'],4 if mode else 8)
                if mode:
                    self.assertLess(info['packed_bytes'],n*8)
            z=self.child['pack18'](similar,core,width,2)
            with self.assertRaises(ValueError):
                self.child['unpack18'](z[:-1],n,core,width,2)

    def test_end_to_end(self):
        # Compact direct-read fixture. Every record has its real size. Alternate
        # identical, unrelated and mostly shared expert weights in each format.
        ns=declarations(self.p)
        with tempfile.TemporaryDirectory() as td:
            src=Path(td)/'experts.gguf'
            rng=np.random.default_rng(20)
            groups=[]
            with src.open('wb') as f:
                f.write(bytes(128))
                for fmt,count,n,block in ns['_K18_LAYOUT']:
                    for j in range(3):
                        groups.append([fmt,(2*j+1)*count//6,f.tell(),n,block,list(range(15))])
                        common=rng.integers(0,256,(n//block,block),dtype=np.uint8)
                        common[:,:2]=[0,56]
                        for i in range(15):
                            a=common.copy()
                            if j==1:
                                a[:,2:]=rng.integers(0,256,(n//block,block-2),dtype=np.uint8)
                            if j==2:
                                a[i::15,2]^=23
                            f.write(a.tobytes())
                f.write(bytes(4096))
            trace=[]
            ns.update(r={},document=dict(parts=[{},dict(name=src.name)]),md=src.parent,
                      _k18_plan=lambda *a:groups,_k18_grids=self.tables,
                      _k13_path=lambda folder,name:folder/name,stream_sample=lambda phase:None,
                      _k14_safe=lambda phase:None,emit=lambda stage,**info:trace.append(stage))
            from unittest.mock import patch
            import subprocess
            for failure,err,msg in [
                (subprocess.TimeoutExpired('hidden',30),TimeoutError,'exceeded'),
                (subprocess.CalledProcessError(1,'hidden',stderr=b'ValueError: K18 directory'),RuntimeError,'K18 directory'),
                (subprocess.CalledProcessError(1,'hidden',stderr=b'OSError: hidden path'),RuntimeError,'OSError')]:
                with patch.object(subprocess,'run',side_effect=failure),self.assertRaisesRegex(err,msg) as caught:
                    ns['k18_study']({},time.monotonic()+180)
                self.assertNotIn('hidden',str(caught.exception))
            info=ns['k18_study']({},time.monotonic()+180)
        self.assertEqual(trace,['k18_study_done'])
        self.assertTrue(k18_study.k18_study_check(json.loads(json.dumps(info))))
        self.assertEqual(info['summary']['verified_records'],72)
        self.assertEqual(info['summary']['estimate_512_per_sampled_tensor']['raw_bytes'],512*3*(460800+422400+524800))
        for i,row in enumerate(info['rows']):
            n=row['raw_bytes']
            d=row['density']
            if i%3==0:
                self.assertEqual(d['core_sse'],0.)
                self.assertEqual(d['changed_bits'],0)
                self.assertEqual(d['changed_weights'],0)
                self.assertLess(row['xor']['packed_bytes'],n*.14)
            elif i%3==1:
                self.assertGreater(d['core_sse'],0.)
                self.assertGreater(d['changed_bits'],n*3)
                self.assertEqual(row['sparse']['raw_fallback'],8)
            else:
                self.assertGreater(d['changed_bits'],0)
                self.assertLess(row['xor']['packed_bytes'],n*.2)
        for key,val in [('raw_fallback',9),('page_bytes',4),('decode_ns',0),
                        ('verified',7),('exact',False),('core_bytes',0)]:
            bad=copy.deepcopy(info)
            bad['rows'][2]['xor'][key]=val
            with self.assertRaises(ValueError):
                k18_study.k18_study_check(bad)
        info['summary']['verified_records']-=1
        with self.assertRaises(ValueError):
            k18_study.k18_study_check(info)


if __name__=='__main__':
    unittest.main()
