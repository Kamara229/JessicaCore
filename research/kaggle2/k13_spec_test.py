"""Offline rejection, cleanup and exact-match tests for the optional pilot."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import unittest

import k12_prepare
import k13_spec
from k3local_reads_test import declarations

SRC=Path(os.environ.get('K3_LLAMA_SRC',Path(__file__).resolve().parents[2]/'upstream'))


class Pilot(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source=k13_spec.patch(k12_prepare.payload())
        cls.ns=declarations(cls.source)

    def test_native_seams_and_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            home=Path(tmp)
            path=Path('tools/server/server-context.cpp')
            (home/path.parent).mkdir(parents=True)
            shutil.copyfile(SRC/path,home/path)
            self.ns['k11p_patch_server'](home)
            self.ns['k13_spec_patch_server'](home)
            with self.assertRaises(ValueError):
                self.ns['k13_spec_patch_server'](home)
            src=(home/path).read_text()
            self.assertLess(src.index('k13-reject.once'),src.index('slot.stats.n_draft_tokens += draft.size();'))
            self.assertLess(src.index('const uint32_t n_rollback'),src.index('if (!slot.spec_is_replay && std::filesystem'))
            code="""
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>
struct Slot { struct { int n_gen=1; } stats; bool spec_is_replay=false; };
int main(){
    Slot slot;
    std::vector<int> draft{77,77,77};
"""+self.ns['K13_TEST_DRAFT']+"""
    assert(draft[0]==2 && draft[1]==0 && draft[2]==77);
    const size_t n_draft=draft.size(),n_rollback=2;
    const bool use_ckpt_tgt=true;
"""+self.ns['K13_TEST_RESULT']+"""
}
"""
            (home/'k13-reject.once').write_text(' '.join(map(str,range(1,33))))
            subprocess.run(['g++','-std=c++17','-Wall','-Wextra','-Werror','-x','c++','-','-o',home/'test'],
                           input=code.encode(),check=True)
            subprocess.run([home/'test'],env=dict(os.environ,K13_REJECTION_DIR=tmp),check=True)
            self.assertFalse((home/'k13-reject.once').exists())
            audit=home/'k13-reject.audit'
            self.assertEqual(self.ns['k13_rejection_check'](audit,4)['accepted_before_error'],1)
            audit.write_text('1 3 1\n1 3 0 0\n')
            with self.assertRaises(ValueError):
                self.ns['k13_rejection_check'](audit,4)

    def test_clock_and_tokens(self):
        ans=dict(tokens=list(range(32)),content='private response',stop_type='limit',tokens_predicted=32,
                 truncated=False,timings=dict(predicted_n=32,predicted_ms=3200,draft_n=10,
                                              draft_n_accepted=8,cache_n=0))
        trace=[[0,16,100,210],[2,1,220,230],[1,4,240,480]]
        parse=self.ns['k13_spec_row']
        ids,row=parse(ans,4.,trace)
        self.assertEqual(ids,list(range(32)))
        self.assertEqual((row['server_decode_tps'],row['max_decode_batch'],row['acceptance']),(9.6875,4,.8))
        self.assertNotIn('private response',json.dumps(row))
        for key,value in [('tokens',[0]),('tokens_predicted',31),('stop_type','eos'),('truncated',True)]:
            with self.assertRaises(ValueError):
                parse(dict(ans,**{key:value}),4.,trace)

    def simulate(self,kind):
        ns=dict(self.ns)
        # Rebind the fixture functions to per-test globals.
        exec(k13_spec.read('k13_spec.py').split('\n# K13_SPEC_RUNTIME\n',1)[1],ns)
        started=[]
        stopped=[]
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            log=root/'pool.log'
            log.write_text('original')
            report={'pool_startup':{'main':True}}
            def start(mode,until):
                started.append(ns['k13_spec_width'])
                log.write_text('new')
                report['pool_startup']={'main':False}
            def ask(prompt,until):
                ng=ns['k13_spec_width']>0
                fixture=root/'k13-reject.once'
                forced=fixture.exists()
                if forced and kind!='no_reject':
                    fixture.unlink()
                    (root/'k13-reject.audit').write_text('1 3 1\n1 3 2 0\n')
                n=3 if ng and (kind!='no_draft' or forced) else 0
                ids=[int(ng and kind=='mismatch')]*32
                return ids,dict(drafted=n,accepted=int(n>0),output_sha256='x',max_decode_batch=n+1)
            ns.update(emit=lambda stage,**kw:None,stream_sample=lambda phase:None,ram_server=None,
                      ram_start=start,ram_stop=lambda:stopped.append(True),ctl38=lambda mode:None,
                      root=root,r=report,k13_spec_request=ask,
                      h=' '.join(ns['k13_spec_flags'](4)) if kind!='unsupported' else '')
            out=ns['k13_speculate'](4,time.monotonic()+1500)
            self.assertEqual(out,report['speculation'])
            self.assertEqual(ns['k13_spec_width'],0)
            self.assertEqual(report['pool_startup'],{'main':True})
            self.assertEqual(log.read_text(),'original')
            self.assertEqual(list(root.iterdir()),[log])
            self.assertEqual(len(stopped),len(started))
            self.assertEqual(started,[] if kind=='unsupported' else [0,4])
            return out

    def test_pilot(self):
        out=self.simulate('normal')
        self.assertTrue(out['verified'])
        self.assertEqual((out['real_drafted'],out['real_accepted']),(6,2))
        for kind in ('unsupported','mismatch','no_reject','no_draft'):
            self.assertFalse(self.simulate(kind)['verified'],kind)

    def test_widths(self):
        flags=self.ns['k13_spec_flags']
        for b in (2,4,8,16):
            args=flags(b)
            self.assertEqual(args[-1],str(b-1))
            self.assertLessEqual(int(args[3]),int(args[5]))
            self.assertNotIn('synth',str(args))
        with self.assertRaises(ValueError):
            flags(3)


if __name__=='__main__':
    unittest.main()
