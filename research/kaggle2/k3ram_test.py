"""Offline tests use the exact notebook payload with synthetic data and HTTP events."""
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np

from k3ram_prepare import payload, runner, transport, dual_ple
from k3ram_ple_test import STUB, MAIN, fixture


def scope():
    p = payload()
    assert p.count('__PROBE_NONCE_VALUE__')==p.count('__BENCHMARK_SECONDS__')==1
    g=dict(__PROBE_NONCE_VALUE__='test',__BENCHMARK_SECONDS__=12000)
    exec(p.split('import threading\n_stop37=')[0],g)
    g['emit']=lambda *a,**k: None
    return g


class TestRam(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.g=scope()

    def test_transport(self):
        client=transport()
        compile(runner(),'steps','exec')
        self.assertEqual(client.count('create_kernel_session(req)'),1)
        for mark in ('is_private=True','enable_gpu=False','request.machine_shape="None"',
                     'OTHER_BATCH_ACTIVE','PREVIOUS_STATUS_UNCONFIRMED','K3CAL_KERNEL_CLOSED',
                     'kamara-k3-cal-learn-t1-r1-52089757414','K3CAL_CLEANUP'):
            self.assertIn(mark,client)
        self.assertIn('K3RAM_TRIM',self.g['TRACE37'])
        self.assertIn('ram_moe(params,dst);',payload())

    def test_decoder_dispatch(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            inp=root/'test.k37'
            data,expected=fixture()
            inp.write_bytes(data)
            src=root/'decoder.cpp'
            src.write_text(STUB+dual_ple()+MAIN)
            exe=root/'decode'
            subprocess.run(['g++','-O3','-pthread','-std=c++17',src,'-o',exe],check=True)
            for fast,mode in [('0',b'base'),('1',b'fast')]:
                result=subprocess.run([exe,inp,str(len(expected)//640),'4','1'],check=True,
                                      capture_output=True,env=dict(os.environ,K3RAM_FAST=fast),timeout=20)
                self.assertEqual(result.stdout,expected*4)
                self.assertIn(b'K3RAM_DECODER '+mode,result.stderr)

    def test_packing_fragment(self):
        # Both digests must agree across chunk boundaries, including a partial tail.
        g=self.g
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            n=16387
            book=np.ones((32,4),'<f2')
            levels=np.arange(256,dtype='<f2')
            old=np.zeros((n,27),np.uint8)
            old[:,2:]=np.random.default_rng(12).integers(0,256,size=(n,25),dtype=np.uint8)
            source=root/'fragment'
            source.write_bytes(bytes(n*90))
            cursor=iter([old[:16384],old[16384:]])
            path,h1,h2=g['_p37_write'](root,source,0,n,book,levels,lambda x,y:next(cursor),lambda raw,count:None)
            ref=g['_p37_header'](n,book,levels)+g['_p37_compact'](old,levels).tobytes()
            self.assertEqual(path.read_bytes(),ref)
            self.assertEqual(h1,hashlib.sha256(ref).hexdigest())
            self.assertEqual(h2,hashlib.sha256(g['header'](n,book)+old.tobytes()).hexdigest())

    def test_stream(self):
        parse=self.g['ram_parse']
        def event(obj):
            return b'data: '+json.dumps(obj).encode()+b'\n'
        packets=[event(dict(choices=[dict(delta=dict(content='привет'))])),
                 event(dict(choices=[dict(delta={},finish_reason='length')])),
                 event(dict(choices=[],timings=dict(predicted_n=128,predicted_ms=12800))),
                 b'data: [DONE]\n']
        answer,stats=parse(packets,0,iter([2,14.8]).__next__)
        self.assertEqual((answer,stats['ttft_s'],stats['decode_tps']),('привет',2,10))
        self.assertLess(stats['end_to_end_tps'],10)
        with self.assertRaises(ValueError):
            parse(packets[:-1],0)
        self.assertIsNone(parse(packets[:2]+packets[-1:],0)[1]['decode_tps'])

    def test_gates(self):
        suite=self.g['ram_suite']()
        self.assertEqual(len(suite),12)
        self.assertEqual(len({s['id'] for s in suite}),12)
        self.assertTrue(self.g['grade38'](suite[4],"def solve(xs):\n while xs and xs[-1]==0: xs.pop()\n return xs")['correct'])
        rows=[]
        for task in suite:
            row=dict(id=task['id'],memory=dict(peak_rss_kib=22000000),p95_rss_kib=20000000,
                     ttft_s=1,tokens=128,decode_tps=8,answer_sha256='ok',finish='stop')
            if 'domain' in task:
                row.update(domain=task['domain'],correct=True)
            rows.append(row)
        base=dict(rows=rows,runtime_ok=True)
        trial=copy.deepcopy(base)
        for row in trial['rows']:
            row.update(memory=dict(peak_rss_kib=19000000),p95_rss_kib=15000000,decode_tps=10)
        def compare():
            return self.g['ram_compare'](base,trial,suite)
        self.assertTrue(compare()['goal_met'] and compare()['candidate'])
        trial['rows'][2]['decode_tps']=9.99
        self.assertFalse(compare()['goal_met'])
        trial['rows'][2]['decode_tps']=10
        trial['rows'][5].update(correct=False,answer_sha256='changed')
        self.assertFalse(compare()['quality_passed'] or compare()['candidate'])
        self.assertEqual(compare()['losses'],[suite[5]['id']])
        trial['rows'][5].update(correct=True,answer_sha256='ok')
        trial['rows'][4]['finish']='length'
        self.assertFalse(compare()['quality_passed'])
        trial['rows'][2]['tokens']=127
        self.assertFalse(compare()['technical'])
        trial['rows'].pop()
        self.assertFalse(compare()['paired'])

if __name__=='__main__':
    unittest.main()
