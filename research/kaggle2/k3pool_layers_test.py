"""Test the emitted Pool server hooks on the pinned engine without loading any weights."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import Mock

import k3pool_prepare as make
import k3pool_layers as trace


class Start(unittest.TestCase):
    def setUp(self):
        self.home=tempfile.TemporaryDirectory()
        self.addCleanup(self.home.cleanup)
        self.path=Path(self.home.name)/'pool.log'
        self.path.write_bytes(b'')
        self.proc=Mock(pid=9999999)
        self.proc.poll.return_value=None
        self.now=0
        self.report={}
        self.events=[]

    def wait(self,health,until=5000):
        def advance(t):
            self.now+=t
        def emit(stage,**fields):
            self.events.append((stage,fields))
        return trace.pool_wait(self.proc,self.path,until,self.report,emit,
            lambda pid:dict(rss_kib=500),lambda:self.now,advance,health)

    def test_after_old_limit(self):
        self.assertEqual(self.wait(lambda t:200 if self.now>=2398 else 503),self.proc.pid)
        self.assertEqual(self.now,2398)
        self.assertEqual(self.events[-1][1]['outcome'],'ready')
        self.assertEqual(self.events[-1][1]['rss_kib'],500)

    def test_timeout_and_pending(self):
        self.path.write_bytes(b'K3PL read 143 5300 10 0\nK3MOD_ARCHIVE_ONLY\n')
        with self.assertRaises(TimeoutError):
            self.wait(lambda t:503)
        self.assertEqual(self.now,2400)
        end=self.report['pool_startup']
        self.assertTrue(end['archive_seen'])
        self.assertEqual(end['pending'],[dict(layer=47,part='up',start_us=5300)])
        self.assertEqual(end['health'],503)
        self.assertEqual(end['outcome'],'timeout')
        self.assertIsNone(end['exit_before_cleanup'])
        self.assertTrue(all(b[1]['elapsed_s']-a[1]['elapsed_s']<=30
                            for a,b in zip(self.events,self.events[1:])))

    def test_failure_and_deadline(self):
        self.proc.poll.return_value=-9
        with self.assertRaisesRegex(RuntimeError,'code=-9'):
            self.wait(lambda t:200)
        self.assertEqual(self.now,0)
        self.proc.poll.return_value=None
        with self.assertRaises(TimeoutError):
            self.wait(lambda t:'ConnectionRefusedError',until=180)
        self.assertEqual(self.now,120)

    def test_layer_parser(self):
        data=trace.PoolLayers()
        data.consume(b'......K3PL bind 13 100 420 1\nK3PL bo')
        data.consume(b'und 13 150 420 1\nK3_IO prepared=57 direct=57 bytes=786 probe_bytes=512\n')
        for slot in (39,40,41):
            data.consume(('K3PL read %d 250 12 80\nK3PL filled %d 720 4 300\n'%(slot,slot)).encode())
        self.assertEqual(data.summary()['blocks_with_three_fills'],1)
        self.assertEqual(data.summary()['last_io']['bytes'],786)
        self.assertEqual(data.rows[13]['mapped_bytes'],420)
        self.assertEqual(data.rows[13]['bind_us'],50)
        self.assertEqual(data.rows[13]['first_fill']['down']['read_bytes'],220)
        self.assertEqual(data.rows[13]['first_fill']['up']['fill_us'],470)
        self.assertFalse(data.waiting)

    def test_pinned_engine(self):
        src=Path(os.environ.get('K3_LLAMA_SRC',Path(__file__).resolve().parents[2]/'upstream'))
        root=Path(self.home.name)
        for f in ('ggml/src/ggml-cpu/ggml-cpu.c','ggml/src/ggml-cpu/arch/x86/quants.c',
                  'src/llama-model-loader.cpp'):
            (root/f).parent.mkdir(exist_ok=True,parents=True)
            shutil.copyfile(src/f,root/f)
        p=make.payload()
        self.assertNotIn('time.monotonic()+600)',p)
        self.assertIn('return pool_wait(ram_server,',p)
        self.assertIn('cpu-layers.jsonl',make.transport())
        self.assertIn('52457945345',make.transport())
        ns=dict(__PROBE_NONCE_VALUE__='local',__BENCHMARK_SECONDS__=5000)
        exec(p.split('import threading\n_stop37=')[0],ns)
        self.assertEqual(ns['POOL_SERVER_SECONDS'],2400)
        ns['patch_moe37'](root)
        self.assertEqual(len(ns['pool_patch'](root)),2)
        cpu=src/'ggml/src/ggml-cpu'
        flags=['-I'+str(d) for d in (src/'ggml/include',src/'ggml/src',cpu,cpu/'arch/x86')]
        subprocess.run(['gcc','-D_GNU_SOURCE','-mavx2','-mf16c','-mfma','-pthread','-fsyntax-only',
                        *flags,root/'ggml/src/ggml-cpu/ggml-cpu.c'],check=True)
        prog=root/'test.cpp'
        prog.write_text('''#include <cstdio>
long long ggml_time_us() { return 10; }
const char *ggml_get_name(const char *name) { return name; }
int main(){
  const bool from_mapping=true;
  size_t n_size=20;
  const char *cur="blk.47.ffn_gate_exps.weight";
''' + ns['POOL_MAP_BEGIN'] + ns['POOL_MAP_END'] + '}\n')
        subprocess.run(['g++','-std=c++17','-Wall','-Werror',prog,'-o',root/'trace'],check=True)
        records=trace.PoolLayers()
        records.consume(subprocess.run([root/'trace'],capture_output=True,check=True).stderr)
        self.assertEqual(records.rows[47]['mapped_bytes'],20)


if __name__=='__main__':
    unittest.main()
