"""No model access. Test the optional K16 probe in actual generated code."""
import ast
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import unittest

import numpy as np

import k16_calibri as kc
import k16_prepare
from k13_kernel_test import SRC
from k3local_reads_test import declarations


def fixture(seed,bits,rate):
    rng=np.random.default_rng(seed)
    data=np.empty((25600,18),np.uint8)
    data[:,:2]=rng.uniform(-.1,.1,25600).astype('<f2').view(np.uint8).reshape(-1,2)
    symbols=rng.integers(0,(1<<bits)-1,(25600,16),dtype=np.uint8)
    edges=rng.random(symbols.shape)<rate
    symbols[edges]=rng.integers(0,256,edges.sum(),dtype=np.uint8)
    # A permutation ensures the dictionary is nontrivial.
    data[:,2:]=symbols*73+19
    return data.tobytes()


def independent_levels(seed):
    # Scenario selected to give field-rANS roughly the recorded Q2 byte rate.
    # The actual distribution of Kamara weights is not available in the log.
    rng=np.random.default_rng(seed)
    t=np.empty((25600,18),np.uint8)
    t[:,:2]=rng.uniform(.0001,.1,25600).astype('<f2').view(np.uint8).reshape(-1,2)
    q=np.searchsorted([.22,.68,.93],rng.random((25600,16,4))).astype(np.uint8)
    t[:,2:]=np.bitwise_or.reduce(q<<np.arange(0,8,2,dtype=np.uint8),axis=2)
    return t.tobytes()


class Calibri(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.root=Path(cls.tmp.name)
        cls.exe=cls.root/'kc-probe'
        base=k16_prepare.payload()
        assert 'kc-probe' not in base
        src=kc.patch(base)
        cls.ns=declarations(src)
        # Compile the exact injected native probe over K16's patched ggml.
        tree=cls.root/'llama'
        shutil.copytree(SRC/'ggml/include',tree/'ggml/include')
        shutil.copytree(SRC/'ggml/src',tree/'ggml/src',
                        ignore=shutil.ignore_patterns('ggml-cuda','ggml-metal','ggml-opencl',
                                                        'ggml-vulkan','ggml-sycl','ggml-webgpu'))
        cls.ns['patch_moe37'](tree)
        line,=[line.strip() for line in src.splitlines() if line.strip().startswith('kc_build(src,')]
        program=ast.literal_eval(ast.parse(line).body[0].value.args[2])
        cls.ns['kc_build'](tree,cls.exe,program)
        shutil.rmtree(tree)
        cls.train=[fixture(100+i,7-i,0) for i in range(4)]
        cls.test=[fixture(200+i,4+i%4,[.001,.025,.07][i//4]) for i in range(12)]

    def test_native_and_bounds(self):
        book=kc.kc_fit(self.train)
        for i,raw in enumerate(self.test):
            b,frame,n=kc.kc_pack(book,raw)
            self.assertEqual(b,4+i%4)
            self.assertGreater(n,0)
            self.assertEqual(len(frame),25600*(2+2*b)+n)
            self.assertTrue(all(kc.kc_native(self.exe,book,raw,b,frame)))
        for bad in [frame[:-1],frame+b'0',frame[:-1]+bytes([frame[-1]^1]),
                    frame[:1]+bytes([frame[1]^1])+frame[2:],frame[:100]]:
            with self.assertRaises(subprocess.CalledProcessError):
                kc.kc_native(self.exe,book,raw,b,bad)
        for bad in [raw[1:],b'\x00\x7c'+raw[2:]]:
            with self.assertRaises(ValueError):
                kc.kc_pack(book,bad)
        with self.assertRaises(ValueError):
            kc.kc_pack(bytes(256),raw)

    def test_unseen_and_fallback(self):
        u=fixture(765,7,1)
        r=kc.kc_study(self.train,[u]*12,self.exe)
        self.assertEqual(r['raw_fallback'],12)
        self.assertEqual(r['verified_outputs'],0)
        self.assertIsNone(r['lookup_ns'])
        self.assertFalse(r['smaller_bytes'])
        self.assertEqual(r['packed_bytes']-r['raw_bytes'],356)
        # Escapes are never silently mapped to the most similar vector.
        a=bytearray(self.train[-1])
        a[2:18]=bytes(range(240,256))
        book=kc.kc_fit(self.train)
        b,frame,n=kc.kc_pack(book,bytes(a))
        self.assertGreater(n,0)
        kc.kc_native(self.exe,book,bytes(a),b,frame)

    def test_split_dictionary(self):
        records=[independent_levels(700+i) for i in range(16)]
        book=kc.kc_fit(records[:4])
        raw=records[4]
        b,frame,n=kc.kc_pack(book,raw)
        self.assertEqual(b,9)
        self.assertEqual(len(frame),25600*16+n)
        for bad in [frame[:-1],frame+bytes(1),frame[:2]+b'\x7f'+frame[3:]]:
            with self.assertRaises(subprocess.CalledProcessError):
                kc.kc_native(self.exe,book,raw,b,bad)
        q2=self.run_codec(records[:4],records[4:])
        self.assertEqual(q2['calibri']['widths']['7+2'],12)

    def test_emitted_codec(self):
        q2=self.run_codec(self.train,self.test)
        self.assertEqual(q2['calibri']['widths'],{'4':3,'5':3,'6':3,'7':3,'8':0,'7+2':0})

    def run_codec(self,training,holdout):
        src=self.root/'synthetic.gguf'
        groups=[]
        train,test=iter(training),iter(holdout)
        with src.open('wb') as f:
            for fmt,(_,_,stride) in enumerate(self.ns['_K16_SHAPES']):
                rows=[]
                for i in range(16):
                    f.write(bytes(32))
                    rows.append([f.tell(),stride,i%4==0])
                    f.write((next(train) if i%4==0 else next(test)) if fmt==0 else bytes(stride))
                groups.append(rows)
            f.write(bytes(4096))
        ns=self.ns
        ns.update(r={},root=self.root,document=dict(parts=[{},dict(name=src.name)]),md=self.root,
                  _k16_samples=lambda *a:groups,_k13_path=lambda folder,name:folder/name,
                  stream_sample=lambda stage:None,_k14_safe=lambda phase:None,emit=lambda *a,**k:None)
        maps={f'blk.{i}.ffn_down_exps.weight':dict(quant='Q2_0',shape=[640,2560,512])
              for i in range(48)}
        with self.assertRaisesRegex(ValueError,'orientation'):
            ns['k16_codec']({},time.monotonic()+110)
        report=ns['k16_codec'](maps,time.monotonic()+110)
        self.assertTrue(ns['k16_codec_check'](report))
        q2=report['rows'][0]
        self.assertFalse(any('calibri' in x for x in report['rows'][1:]))
        v=q2['calibri']
        self.assertEqual(v['verified_records'],12)
        self.assertEqual(v['verified_outputs'],122880)
        self.assertEqual(v['raw_fallback'],0)
        self.assertTrue(v['smaller_bytes'])
        self.assertFalse(v['deployed'] or v['scored'])
        self.assertLess(v['packed_bytes'],v['page_bytes'])
        print('SYNTHETIC_Q2',json.dumps(v,sort_keys=True))
        print('SYNTHETIC_FIELD_RANS',json.dumps(q2['field_rans'],sort_keys=True))
        return q2


if __name__=='__main__':
    unittest.main()
