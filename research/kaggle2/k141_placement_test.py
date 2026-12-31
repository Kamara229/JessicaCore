"""Private scratch and generated CPU row decoder tests. No network or weights."""
import contextlib
import hashlib
import os
from pathlib import Path
import random
import struct
import subprocess
import unittest
from unittest.mock import Mock, patch

import k14_prepare
import k141_placement
import k3local_test
from k3local_reads_test import declarations


class Placement(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = k14_prepare.payload()
        cls.code = k141_placement.patch(cls.base)
        cls.ns = declarations(cls.code)

    row = k3local_test.Local.row

    def setUp(self):
        k3local_test.Local.setUp(self)
        self.ns.update(_k12_limit=Mock(),_k14_shm_ok=lambda n:False,
                       _STREAM_DIRS=(('tmp',str(self.root)),),
                       local_probe=lambda *a:[self.row()])
        self.ns['k13_pilot'] = Mock(return_value=dict(selected=True,reason='hybrid'))

    def test_alias_guard(self):
        self.ns['_STREAM_DIRS'] = (('first',str(self.root)),('second',str(self.src)))
        self.ns['local_probe'] = Mock(return_value=[self.row(dev=self.root.stat().st_dev)])
        self.assertEqual(len(self.ns['_k141_choices'](1)),1)
        self.ns['local_probe'].assert_called_once()
        self.assertEqual(self.events[-1][1]['skip'],'alias')

    def test_hidden_backing_veto(self):
        size = 8<<20
        self.ns['_STREAM_PROBE_BYTES'] = size
        self.ns['_PLE_WINDOW'] = size//8
        self.ns['_k12_residency'] = lambda *a:0
        def observed(phase):
            observed.count += phase=='trial_settle'
            return dict(current=1,file=123+observed.count*(size//2))
        observed.count = 0
        self.ns['_k14_safe'] = observed
        src = self.src/self.doc['parts'][1]['name']
        trial = self.ns['_k141_trial'](src,self.row())
        self.assertEqual(trial['retained'],size)
        self.assertFalse(trial['eligible'])
        self.assertEqual(hashlib.sha256(src.read_bytes()).hexdigest(),self.doc['parts'][1]['sha256'])
        self.assertEqual([self.src],list(self.root.iterdir()))

    def test_selection_and_readback(self):
        self.ns['_STREAM_PROBE_BYTES'] = 8<<20
        self.ns['_PLE_WINDOW'] = 1<<20
        rec = self.doc['parts'][1]
        src = self.src/rec['name']
        src.write_bytes(src.read_bytes()[:8<<20])
        self.doc['total_bytes'] -= rec['bytes']-(8<<20)
        rec.update(bytes=8<<20,sha256=hashlib.sha256(src.read_bytes()).hexdigest())
        self.ns['local_probe'] = Mock(return_value=[self.row(cost=8<<20)])
        self.ns['_k141_trial'] = Mock(return_value=dict(eligible=True,retained=0,sync_bytes=4<<20))
        with contextlib.ExitStack() as stack:
            folder,archive,_ = self.ns['local_stage'](stack,self.src,self.ple,self.doc)
            self.assertEqual(self.ns['r']['k141_placement']['sync_bytes'],4<<20)
            # Direct I/O is optional. The independent probe may veto a
            # simulated direct trial on a buffered-only filesystem.
            if self.ns['r']['k14_storage']['probe']['direct_write']==8<<20:
                self.assertEqual(self.ns['r']['local_copy']['strategy'],'local')
                for rec in self.doc['parts']:
                    self.assertEqual(hashlib.sha256((folder/rec['name']).read_bytes()).hexdigest(),rec['sha256'])
                self.assertEqual(archive.read_bytes(),self.ple.read_bytes())
            else:
                self.assertEqual(self.ns['r']['local_copy']['strategy'],'hybrid')
        self.assertEqual([self.src],list(self.root.iterdir()))

    def test_hybrid_only_disk(self):
        plan = self.ns['_k141_plan']
        doc = dict(total_bytes=46<<30,ple=dict(bytes=8<<30),parts=[{},dict(bytes=33<<30)])
        a,b = plan([self.row(capacity=19<<30)],doc,None)
        self.assertTrue(a['hybrid_only'])
        self.assertEqual(a['parent'],b['parent'])
        self.assertEqual(self.ns['r']['k141_placement']['required_bytes'],6<<30)
        with self.assertRaises(OSError):
            plan([self.row(capacity=5<<30)],doc,None)

    def test_ple_stats(self):
        stats = self.ns['_k141_ple_stats']
        line = 'K141_PLE requests=128 cached=72 fetched=56 bytes=8388608\n'
        self.assertEqual(stats(line)['cached'],72)
        for malformed in ('',line.replace('56','57'),line.replace('8388608','0'),
                          line+line.replace('72','71').replace('56','57')):
            self.assertIsNone(stats(malformed))

    def test_generated_reference_parity(self):
        # Reference emitted by the previous cycle, including all 160 scalars.
        base = k141_placement._hook(self.base)
        slow = base[base.index('struct k37_ref'):base.index('static bool k35_original')]
        slow = slow.replace('k37_ref','oracle').replace('K37_PLE','ORACLE')
        hook = k141_placement._hook(self.code)
        cc = r'''
#include <cassert>
#include <thread>
#include <vector>
#include <cstring>
#include <cstdint>
static float half(uint16_t h) {
    _Float16 f;
    std::memcpy(&f,&h,2);
    return float(f);
}
#define GGML_FP16_TO_FP32(h) half(h)
''' + hook + slow + r'''
int main(int argc, char **argv) {
    assert(argc==4);
    oracle baseline;
    const unsigned ids[] = {0, 1, 17, 319999, 13,
        (unsigned)std::atoi(argv[2]), (unsigned)std::atoi(argv[3]), 255};
    float expected[8][160];
    for (unsigned k=0;k<8;++k)
        assert(baseline.row(argv[1],ids[k],expected[k]));
    std::vector<std::thread> workers;
    for (unsigned w=0;w<4;++w) workers.emplace_back([&,w](){
        float got[160];
        for (unsigned i=0;i<2048;++i) {
            unsigned k=(i+w)%8;
            assert(k35_read(argv[1],ids[k],got));
            assert(!std::memcmp(got,expected[k],sizeof(got)));
        }
    });
    for (auto &t:workers) t.join();
}
'''
        archive = self.root/'archive.k37'
        header = struct.pack('<4s5I','K37A'.encode(),160,4,5,320000,32)
        table = struct.pack('<384e',*[i/61 for i in range(-128,256)])
        archive.write_bytes(header+table+random.Random(42).randbytes(320000*26))
        binary = self.root/'check'
        subprocess.run(['c++','-std=c++17','-pthread','-O2','-x','c++','-','-o',binary],
                       check=True,input=cc,text=True,timeout=60)
        slots = {}
        for i in range(320000):
            slot = ((i*2654435761)&0xffffffff)>>14
            if slot in slots:
                break
            slots[slot] = i
        self.assertNotEqual(slots[slot],i)
        run = subprocess.run([binary,archive,str(slots[slot]),str(i)],capture_output=True,
                             text=True,check=True,timeout=15,env=dict(os.environ,K3RAM_FAST='0'))
        stats = self.ns['_k141_ple_stats'](run.stderr)
        self.assertEqual(stats['requests'],8192)
        self.assertGreater(stats['cached'],0)
        self.assertGreater(stats['fetched'],8)
        self.assertIn('K37_PLE requests=8192 hits=8192 misses=0',run.stderr)
        self.assertIn('K3RAM_DECODER base',run.stderr)


if __name__=='__main__':
    unittest.main()
