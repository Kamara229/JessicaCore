"""Offline checks of native cold, mixed, repeated and unseen GGUF reads."""
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import k14_prepare
import k141_probe
import k141_reads
from k13_storage_test import fake_gguf
from k3local_reads_test import declarations


class Probe(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        code=k141_probe.patch(k141_reads.patch(k14_prepare.payload()))
        cls.ns=declarations(code)
        cls.ns.update(_io_group=lambda:dict(current=1,file=2),r={},emit=lambda *a,**kw:None)
        folder=tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.src=Path(folder.name)/cls.ns['MOD_NAMES'][1]
        cls.ple=Path(folder.name)/'archive'
        cls.ple.write_bytes(bytes(1<<17))
        header,size=fake_gguf(256,8)
        whole=hashlib.sha256(header)
        with cls.src.open('wb') as out:
            out.write(header)
            while out.tell()<size:
                block=hashlib.shake_128(str(out.tell()).encode()).digest(min(1<<20,size-out.tell()))
                out.write(block)
                whole.update(block)
        cls.rec=dict(name=cls.src.name,bytes=size,sha256=whole.hexdigest())
        cls.ns['k13_source'](cls.src,cls.rec)
        cls.ref=cls.ns['_k141_reference']

    def setUp(self):
        folder=tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root=Path(folder.name)
        self.events=[]
        self.ns.update(_k141_reference=copy.deepcopy(self.ref),
                       emit=lambda stage,**kw:self.events.append((stage,kw)))

    def run_pilot(self):
        return self.ns['k13_pilot'](self.root,self.src,self.ple)

    def test_digest_ranges(self):
        # Force many transfers to intersect sampled windows.
        with patch.dict(self.ns,_PLE_WINDOW=1<<16):
            plan=self.ns['_K141References'](self.rec['bytes'])
            with self.src.open('rb') as src:
                for pos in range(0,self.rec['bytes'],1<<16):
                    plan.consume(pos,src.read(1<<16))
                layers=plan.finish()
                self.assertEqual(self.ref[1],layers)
                for row in layers:
                    for off,n,digest in row:
                        src.seek(off)
                        self.assertEqual(digest,hashlib.sha256(src.read(n)).hexdigest())

    def test_disjoint_and_overlap(self):
        group=self.ns['_k141_groups']
        seen=set()
        for i in range(4):
            phases=dict(group(list(range(48)),i))
            cold,mixed,repeat,churn=map(set,phases.values())
            blind=set(dict(group(list(range(48)),i,True))['blind'])
            self.assertEqual(cold,repeat)
            self.assertEqual(len(cold&mixed),2)
            self.assertEqual(len((cold|mixed)&churn),2)
            self.assertFalse((cold|mixed|churn)&blind)
            new=cold|mixed|churn|blind
            self.assertEqual(len(new),12)
            self.assertFalse(new&seen)
            seen.update(new)
        self.assertEqual(seen,set(range(48)))

    def test_native_paths(self):
        result=self.run_pilot()
        self.assertTrue(result['selected'],result)
        self.assertNotEqual(result['mode'],result['alternate']['mode'])
        self.assertLessEqual(result['allocated'],result['cap_bytes'])
        self.assertLessEqual(result['blind_ms_110mb'],result['score_ms_110mb'])
        self.assertEqual(len(result['trial']),6)
        for i,item in enumerate(result['trial']):
            self.assertIsNone(item['error'],item)
            rows=item['rows']
            self.assertTrue(all(x['verified'] and x['blocks']==24 and x['p95_us']>0 for x in rows))
            self.assertEqual([x['phase'] for x in rows],
                             ['blind'] if i>=4 else ['cold','mixed','repeat','churn'])
            self.assertEqual(rows[0]['hits'],0)
            self.assertEqual(rows[0]['write_bytes'],0)
            if not item['admit']:
                self.assertFalse(sum(x['write_bytes']+x['hits'] for x in rows))
            elif i<4:
                self.assertGreater(rows[2]['hits'],0)
            if i<4:
                rows[2]['ms_110mb']*=1e4
                self.assertEqual(item['score'],self.ns['_k141_score'](rows,item['admit']))
        journal=json.dumps(self.events)
        self.assertNotIn(str(self.src),journal)
        self.assertNotIn(self.ref[1][0][0][2],journal)
        self.assertEqual((self.root/'.k13-cache').stat().st_mode&0o777,0o600)
        self.assertEqual(hashlib.sha256(self.src.read_bytes()).hexdigest(),self.rec['sha256'])

    def test_corrupt_read_veto(self):
        row=self.ns['_k141_reference'][1][0]
        row[0]=(*row[0][:2],'0'*64)
        result=self.run_pilot()
        self.assertFalse(result['selected'])
        self.assertEqual(result['reason'],'integrity_failure')
        self.assertEqual(list(self.root.iterdir()),[])

    def test_stalled_reads(self):
        with patch('subprocess.run',side_effect=[None]+4*[subprocess.TimeoutExpired('offline',55)]):
            result=self.run_pilot()
        self.assertFalse(result['selected'])
        self.assertEqual([x['error'] for x in result['trial']],['timeout']*4)
        self.assertEqual(list(self.root.iterdir()),[])

    def test_alternate_after_blind_timeout(self):
        def fake(so,src,cache,layers,idx,mode,admit,blind=False):
            return dict(idx=idx,mode=mode,admit=admit,rows=[dict(ms_110mb=10)],
                        score=None if blind and mode=='direct' else 10+idx)
        with patch.dict(self.ns,_k141_run=fake):
            result=self.run_pilot()
        self.assertTrue(result['selected'])
        self.assertIsNone(result['alternate'])
        self.assertEqual(result['mode'],'buffered')

    def test_bypass_preferred_when_close(self):
        choose=self.ns['_k141_choose']
        bypass=dict(admit=0,score=100)
        self.assertEqual(choose([bypass,dict(admit=1,score=91)]),bypass)
        self.assertEqual(choose([bypass,dict(admit=1,score=89)])['admit'],1)
        self.assertIsNone(choose([dict(admit=0,score=None)]))


if __name__=='__main__':
    unittest.main()
