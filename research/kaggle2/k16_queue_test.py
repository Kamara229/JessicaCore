"""Private K16 paired read checks using the generated CPU payload."""
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from k13_storage_test import fake_gguf
from k3local_reads_test import declarations
import k15_prepare
import k16_queue


class Queue(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ns=declarations(k16_queue.patch(k15_prepare.payload()))
        folder=tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.root=Path(folder.name)
        cls.src=cls.root/cls.ns['MOD_NAMES'][1]
        cls.ple=cls.root/'archive'
        cls.ple.write_bytes(bytes(1<<17))
        header,size=fake_gguf(256,8)
        whole=hashlib.sha256(header)
        with cls.src.open('wb') as out:
            out.write(header)
            while out.tell()<size:
                block=hashlib.shake_128(str(out.tell()).encode()).digest(min(1<<20,size-out.tell()))
                out.write(block)
                whole.update(block)
        cls.ns.update(_io_group=lambda:dict(current=1,file=2),r={},emit=lambda *a,**kw:None)
        cls.ns['k13_source'](cls.src,dict(name=cls.src.name,bytes=size,sha256=whole.hexdigest()))
        cls.ref=cls.ns['_k141_reference']

    def test_strata(self):
        n=self.ns
        ids=[j for p in n['_k16_queue_layers']() for j in p]
        self.assertEqual(len(set(ids)),30)
        old={i for b in (True,False) for _,v in n['_k141_groups'](list(range(48)),0,b) for i in v}
        self.assertFalse(old.intersection(ids))
        groups=n['_k16_queue_groups'](self.ref[1],self.ref[0][2])
        self.assertEqual([len(x) for x in groups],[30]*6)

    def test_aggregate_and_wins(self):
        n=self.ns
        def arm(w,ns):
            return dict(workers=w,reads=30,bytes=30<<12,ns=ns,
                        ready=min(w,30),peak=min(w,30),verified=True)
        def trial(times):
            pairs=[[arm(16,100),arm(32,ms)][::(-1 if i%2 else 1)] for i,ms in enumerate(times)]
            return n['_k16_queue_decide'](pairs)
        active=trial([90]*6)
        self.assertEqual(active['workers'],32)
        self.assertTrue(n['k16_queue_check'](active))
        self.assertEqual(trial([70,75,110,70,120,56])['workers'],16)
        self.assertEqual(trial([91]*6)['workers'],16)
        self.assertEqual(trial([77,73,71,66,1000,70])['workers'],16)
        self.assertEqual(trial([91,91,92,93,15,10])['workers'],16)
        for key,val in (('ns',0),('reads',0),('peak',18),('bytes',10),('verified',False),('workers',32)):
            bad=copy.deepcopy(active)
            bad['records'][0][0][key]=val
            with self.assertRaises(ValueError):
                n['k16_queue_check'](bad)
        with self.assertRaises(ValueError):
            n['k16_queue_check'](dict(active,workers=16))

    def test_readback(self):
        events=[]
        n=self.ns
        with tempfile.TemporaryDirectory() as work,patch.dict(n,_k141_reference=copy.deepcopy(self.ref),
                 r={},emit=lambda s,**v:events.append((s,v))):
            outcome=n['k13_pilot'](Path(work),self.src,self.ple)
            self.assertTrue(outcome['selected'],outcome.get('reason'))
            decision=n['r']['queue16']
            self.assertTrue(decision['verified'])
            self.assertEqual(decision['checked'],360)
            self.assertTrue(n['k16_queue_check'](decision))
            self.assertIn(('k16_queue',decision),events)
            journal=json.dumps(events)
            self.assertNotIn(str(self.src),journal)
            self.assertNotIn(self.ref[1][1][0][2],journal)

    def test_corruption_and_timeout(self):
        n=self.ns
        stamp,layers=copy.deepcopy(self.ref)
        ix=n['_k16_queue_layers']()[0][0]
        layers[ix][0]=(*layers[ix][0][:2],'0'*64)
        with self.assertRaisesRegex(ValueError,'digest mismatch'):
            n['_k16_queue_run'](self.src,stamp,layers)
        with patch('subprocess.run',side_effect=subprocess.TimeoutExpired('offline',100)):
            out=n['_k16_queue_run'](self.src,*self.ref)
        self.assertTrue(n['k16_queue_check'](out))
        self.assertEqual((out['reason'],out['workers'],out['verified']),('timeout',16,False))


if __name__=='__main__':
    unittest.main()
