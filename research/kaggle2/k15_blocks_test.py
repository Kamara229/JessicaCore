"""Private server fixture. No model, network or future-token speed credit."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch

import k141_prepare
import k15_blocks
from k3local_reads_test import declarations


class Blocks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ns=declarations(k15_blocks.patch(k141_prepare.payload()))

    def setUp(self):
        folder=tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root=Path(folder.name)
        self.ids=list(range(45201,45210))
        self.prefix=[52202,52203]
        self.emitted=[]
        self.ns.update(root=self.root,r={},k13_http=self.request,k14_budget=Mock(),_k14_safe=Mock(),
                       stream_sample=Mock(),ram_server=Mock(poll=Mock(return_value=None)),
                       k11_counts=lambda mode:dict(changed=0,peak_relative=0,hist=[9,0,0,0,0]),
                       emit=lambda stage,**kw:self.emitted.append((stage,kw)))

    def trace(self,width):
        records=[]
        graphs=[]
        events=[]
        pos=1_000_000_000
        for i in range(-1,8//width):
            n=len(self.prefix) if i<0 else width
            end=pos+20_000_100
            events.append([0,n,pos,end,0,0,0,0,0])
            ops=dict.fromkeys(self.ns['K11P_OPS'],0)
            ops['moe']=20_000_000
            counts=dict.fromkeys(self.ns['K11E_FIELDS'],0)
            counts.update(hits=1440*n,projections=144,compute_ns=10_000_000)
            graphs.append(dict(start_ns=pos+50,end_ns=end-50,ns=sum(ops.values()),experts=144,
                               batch=n,output=int(i>=0),buckets=ops,k11e=list(counts.values())))
            if i>=0:
                off=width*i
                records.append([len(self.prefix)+off,width,pos,end,end+1000,*self.ids[1+off:1+off+width]])
            pos=end+2000
        events.append([2,1,pos,pos+1000,0,0,0,0,0])
        return records,graphs,events

    def request(self,name,params,until):
        if name=='tokenize':
            self.assertEqual(params,dict(content='Once upon',add_special=True,parse_special=True))
            return dict(tokens=self.prefix)
        self.assertEqual(name,'completion')
        self.assertEqual(params['prompt'],self.prefix+self.ids[:-1])
        self.assertFalse(params['cache_prompt'])
        self.assertEqual(params['n_predict'],1)
        self.assertEqual(int((self.root/'k15-prefix').read_text()),len(self.prefix))
        w=int((self.root/'k13-width').read_text())
        records,graphs,events=self.trace(w)
        def lines(filename,rows):
            (self.root/filename).write_text(''.join(' '.join(map(str,row))+'\n' for row in rows))
        lines('k13-argmax',records)
        lines('k11-server.txt',events)
        (self.root/'k11-graphs.jsonl').write_text(''.join(json.dumps(g)+'\n' for g in graphs))
        (self.root/'k14-route.bin').write_bytes(b'z'*8*(8+len(self.prefix)))
        return dict(tokens=[self.ids[-1]],truncated=False,stop_type='limit',timings=dict(predicted_n=1,cache_n=0))

    def test_short_prefix(self):
        result=self.ns['k15_blocks']('Once upon',self.ids,99999)
        self.assertTrue(result['complete'])
        self.assertEqual(result['selected'],8)
        self.assertFalse(result['scored'])
        expected=hashlib.sha256(json.dumps(self.ids[1:]).encode()).hexdigest()
        self.assertEqual(len(result['rows']),4)
        for item in result['rows']:
            self.assertTrue(item['exact'] and item['verified'] and item['no_expert_reads'])
            self.assertFalse(item['scored'])
            self.assertEqual(item['token_sha256'],expected)
            self.assertEqual(item['positions'],8)
            self.assertEqual(item['blocks']*item['width'],8)
            self.assertAlmostEqual(item['ideal_ms_per_position'],20.0011/item['width'])
            self.assertEqual(item['packed_ms'],10/item['width'])
        for key in ('k15-prefix','k13-width','k13-argmax','k14-route.bin'):
            self.assertFalse((self.root/key).exists())
        self.assertEqual(self.emitted[-1][0],'k15_blocks_done')
        self.assertNotIn('45203',repr((self.emitted,result)))
        self.assertNotIn('52203',repr((self.emitted,result)))

    def test_veto_drift(self):
        fn=self.ns['k15_block_stats']
        records,graphs,events=self.trace(2)
        records[1][-1]+=1
        item=fn(2,len(self.prefix),self.ids[1:],records,graphs,events)
        self.assertTrue(item['verified'])
        self.assertFalse(item['exact'])
        self.assertEqual(item['first_mismatch'],4)
        result=self.ns['k15_blocks']('Once upon',self.ids,99999)
        rows=result['rows']
        choose=self.ns['k15_block_choice']
        self.assertEqual(choose(rows[:-1]),(False,0))
        self.assertEqual(choose([dict(rows[0],exact=False)]+rows[1:]),(True,0))
        self.assertEqual(choose([rows[0]]+[dict(v,routes_sha256='0'*64) for v in rows[1:]]),(True,0))

    def test_malformed_trace(self):
        fn=self.ns['k15_block_stats']
        records,graphs,events=self.trace(4)
        for evidence in [(records[1:],graphs,events),(records,graphs[1:],events),
                         (records,[graphs[0],dict(graphs[1],experts=143),graphs[2]],events),
                         (records,[graphs[0],dict(graphs[1],output=0),graphs[2]],events),
                         (records,graphs,events[:-1]),(records,graphs,events[::-1])]:
            with self.assertRaises(ValueError):
                fn(4,len(self.prefix),self.ids[1:],*evidence)
        records[0][0]+=1
        with self.assertRaises(ValueError):
            fn(4,len(self.prefix),self.ids[1:],records,graphs,events)

    def test_http_failure_cleanup(self):
        with patch.dict(self.ns,k13_http=Mock(side_effect=[dict(tokens=self.prefix),TimeoutError()])):
            result=self.ns['k15_blocks']('Once upon',self.ids,99999)
        self.assertEqual(result['selected'],0)
        self.assertFalse(result['complete'])
        self.assertFalse((self.root/'k13-width').exists())
        self.assertFalse((self.root/'k15-prefix').exists())

    def test_native_split(self):
        source=self.ns['K13_BLOCK_HELPER'].split('// Only in the block probe')[0]
        src=self.root/'test.cpp'
        src.write_text('#include <cstdlib>\n#include <cstdio>\n#include <string>\n'+source+
                       '}\nint main() { std::printf("%d %d", k13block::width(),k13block::split()); }\n')
        binary=self.root/'test'
        subprocess.run(['g++','-std=c++17',src,'-o',binary],check=True,timeout=30)
        env=dict(os.environ,K13_BLOCKS='1',K11_DIR=str(self.root))
        (self.root/'k13-width').write_text('8')
        for control,want in [(None,32),('2',2),('16',16),('0',32),('17',32),('2x',32),('1234',32)]:
            if control is not None:
                (self.root/'k15-prefix').write_text(control)
            self.assertEqual(subprocess.check_output([binary],env=env,timeout=5),f'8 {want}'.encode())


if __name__=='__main__':
    unittest.main()
