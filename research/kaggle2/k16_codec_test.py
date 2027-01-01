"""Local native exactness, disjoint sampling, bounded O_DIRECT and ledger tests."""
import copy
import ctypes as ct
from pathlib import Path
import random
import subprocess
import tempfile
import time
import unittest

import k16_codec as codec


def emitted():
    ns={}
    exec(codec.patch('import threading\n_stop37=0'),ns)
    return ns


class Representation(unittest.TestCase):
    def test_strata(self):
        maps={}
        size=11776
        for quant,count,width in codec._K16_SHAPES:
            for i in range(count):
                maps[f'blk.{i}.ffn_{quant}_exps.weight']=dict(offset=size,quant=quant,bytes=512*width)
                size+=512*width
        groups=codec._k16_samples(maps,size)
        self.assertEqual(len(groups),3)
        begin=11776
        for group,(_,count,width) in zip(groups,codec._K16_SHAPES):
            self.assertEqual(sum(r[2] for r in group),4)
            self.assertEqual(len({(pos-begin)//(width*512) for pos,_,_ in group}),16)
            begin+=count*512*width
            self.assertEqual(len({pos for pos,_,_ in group}),16)
            self.assertTrue(all(g[1]==width for g in group))
        with self.assertRaises(ValueError):
            codec._k16_samples(maps,size-1)
        for entry in maps.values():
            entry['offset']=0
        with self.assertRaises(ValueError):
            codec._k16_samples(maps,size)

    def test_native(self):
        ns=emitted()
        mod=dict(__name__='probe')
        exec(ns['_K16_CODEC_CHILD'],mod)
        with tempfile.TemporaryDirectory() as td:
            so=Path(td)/'c.so'
            subprocess.run(['gcc','-O3','-Wall','-Werror','-shared','-fPIC','-std=c11','-x','c',
                            '-','-o',so],input=ns['_K16_C_SOURCE'].encode(),check=True)
            lib=mod['bind'](str(so))
            rng=random.Random(277)
            for fmt,width in enumerate((18,66,82)):
                n=width*700
                train=bytes(n)
                # Full-range nonzero fields alongside zeros, including both
                # grid planes in IQ2_S and the entire packed scale byte.
                values=rng.randbytes(80*width)+bytes(n-80*width)
                unseen=rng.randbytes(n)
                for mode in (1,2):
                    table=(ct.c_uint16*5120)()
                    length=lib.k16_fit(fmt,mode,train,n,table)
                    self.assertGreater(length,0)
                    self.assertFalse(lib.k16_load(fmt,mode,table,length-1))
                    self.assertTrue(lib.k16_load(fmt,mode,table,length))
                    enc=ct.create_string_buffer(n+8)
                    dec=ct.create_string_buffer(n)
                    for sample,fallback in ((values,False),(unseen,True),(train,False)):
                        size=lib.k16_pack(sample,n,enc)
                        self.assertEqual(enc[3]==bytes(1),fallback)
                        self.assertFalse(lib.k16_unpack(enc,size-1,dec,n))
                        self.assertFalse(lib.k16_unpack(enc,size,dec,n-1))
                        self.assertTrue(lib.k16_unpack(enc,size,dec,n)==n)
                        self.assertEqual(dec.raw,sample)
                        enc[2]=9
                        self.assertFalse(lib.k16_unpack(enc,size,dec,n))
                    self.assertFalse(lib.k16_pack(train,n-1,enc))

    def test_direct_and_ledger(self):
        # Compact only the synthetic file, retain full-sized expert records.
        ns=emitted()
        with tempfile.TemporaryDirectory() as td:
            src=Path(td)/'fixture.gguf'
            groups=[]
            rng=random.Random(151)
            with src.open('wb') as f:
                for _,_,stride in codec._K16_SHAPES:
                    rows=[]
                    for i in range(16):
                        f.write(bytes(32))
                        rows.append([f.tell(),stride,i%4==0])
                        f.write(rng.randbytes(stride//3))
                        f.write(bytes(stride-stride//3))
                    groups.append(rows)
                f.write(bytes(4096))
            calls=[]
            ns.update(r={},document=dict(parts=[{},dict(name='fixture.gguf')]),md=src.parent,
                      _k16_samples=lambda *a:groups,_k13_path=lambda folder,name:folder/name,
                      stream_sample=lambda stage:None,_k14_safe=lambda phase:None,
                      emit=lambda stage,**info:calls.append(stage))
            report=ns['k16_codec']({},time.monotonic()+120)
            self.assertTrue(codec.k16_codec_check(report))
            self.assertEqual(calls,['k16_codec_format']*3+['k16_codec_done'])
            for result in report['summary'].values():
                self.assertEqual(result['raw_bytes'],16896000)
                self.assertEqual(result['records'],36)
                self.assertGreater(result['read_saving'],0)
                self.assertGreater(result['decode_ms_per_record'],0)
            for field,value in (('exact',False),('aligned_codec_bytes',1),
                                ('model_bytes',0),('records',11),('decode_ns',0)):
                copy_report=copy.deepcopy(report)
                copy_report['rows'][2]['field_rans'][field]=value
                with self.assertRaises(ValueError):
                    codec.k16_codec_check(copy_report)
            report['summary']['byte_rans']['raw_bytes']+=1
            with self.assertRaises(ValueError):
                codec.k16_codec_check(report)


if __name__=='__main__':
    unittest.main()
