"""Validate generated runtime, single submission and safe progress boundaries offline."""
import ast
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import yaml
import k3lean_prepare as generate
from k3lean_compare import SUITE


class Lean(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p=generate.payload()
        cls.ns=dict(__BENCHMARK_SECONDS__=18000,__PROBE_NONCE_VALUE__='offline')
        exec(cls.p.split('import threading\n_stop37=')[0],cls.ns)

    def test_limits_and_suite(self):
        p=self.p
        for bad in ('local_copy_file(', 'local_stage(', 'mod_restore_once', 'KAGGLE_API_TOKEN',
                    'split_modules(', 'def mod_upload', 'get_encoder(', 'hf_hub_download',
                    'hf_hub_url', 'def ple37(', 'drop_caches'):
            self.assertNotIn(bad,p)
        self.assertEqual(self.ns['POOL_SERVER_SECONDS'],2400)
        self.assertEqual(p.count("io_arm('pool',deadline-900,suite)"),1)
        self.assertIn("len(r.get('disk_checks', [])) == 8",p)
        self.assertIn("b['min_decode_tps'] >= 10",p)
        self.assertIn('16_000_000_000',p)
        self.assertIn('and logic_ok',p)
        self.assertIn("K3_LEAN_IO='16'",p)
        self.assertIn('K3_LEAN workers=',self.ns['K3_DISPATCH'])
        self.assertLess(p.index('source_stamps=lean_stage('),p.index("stream_sample('build')"))
        self.assertLess(p.index('ple=verify_ple(archive,seed)'),p.index('lean_warm(md,archive,'))
        self.assertLess(p.index('lean_warm(md,archive,'),p.index("arm=io_arm('pool'"))
        self.assertLess(p.index("arm=io_arm('pool'"),p.index("r['shards_ok']=mod_check_after()"))
        start=p.index('        suite=ram_suite()')
        exec(p[start:p.index("        r['suite_sha256']",start)].replace('        ','',1).replace('\n        ','\n'),self.ns)
        suite=self.ns['suite']
        self.assertEqual(len(suite),16)
        self.assertEqual(hashlib.sha256(json.dumps(suite,sort_keys=True).encode()).hexdigest(),SUITE)

    def test_queue_telemetry(self):
        parse=self.ns['lean_counts']
        line='K3_LEAN workers=16 batches=7 issued=100 used=99 discarded=1 discard_bytes=425984'
        self.assertEqual(parse('unrelated'),{})
        self.assertEqual(parse(line+'\n'+line.replace('used=99','used=100'))['used'],100)
        self.assertEqual(parse(line)['discard_bytes'],425984)

    def test_one_session(self):
        s=generate.transport()
        self.assertIn('kamara-k3-local-modular-t1-r1-52528227066',s)
        self.assertEqual(s.count('create_kernel_session(req)'),1)
        self.assertIn('request.is_private=True',s)
        self.assertIn('request.enable_gpu=False',s)
        self.assertIn('K3CAL_KERNEL_CLOSED',s)
        self.assertLess(s.index('pool_previous_attempt(2)'),s.index('create_kernel_session(req)'))
        self.assertNotIn('assemble',generate.runner())

    def test_action_steps(self):
        # Replay only worker acknowledgements; never start an actual subprocess
        # that submits work. Each step must consume exactly its own milestone.
        y=Path(__file__).resolve().parents[2]/'.github/workflows/kamara-k3-pool-test.yml'
        steps=yaml.safe_load(y.read_text())['jobs']['compare']['steps']
        stages=['ram_start','mod_inputs','lean_storage','pool_engine_ready','ram_inventory',
                'lean_ready','pool_boot','ram_server','ram_result','lean_first','lean_second',
                'pool_speed_end','ram_arm','ram_comparison']
        names=[x['run'].split()[-1] for x in steps if 'k3lean_steps.py modular ' in x.get('run','')]
        self.assertEqual([names[0],names[-1]],['start','finish'])
        self.assertEqual(len(names),len(stages)+2)
        self.assertEqual(sum('KAGGLE_API_TOKEN' in x.get('env',{}) for x in steps),1)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            script=root/'steps.py'
            script.write_text(generate.runner())
            (root/'.k3cal.pid').write_text('1')
            (root/'.k3cal.exit').write_text('0')
            (root/'.k3cal.log').write_text(''.join('K2_CPU_PROGRESS '+json.dumps(dict(stage=x))+'\n' for x in stages))
            for mode,target in zip(names[1:-1],stages):
                out=subprocess.check_output([sys.executable,script,'modular',mode],cwd=root,timeout=5,text=True)
                self.assertIn('K3CAL_REMOTE_CONFIRMED '+target,out)


if __name__=='__main__':
    unittest.main()
