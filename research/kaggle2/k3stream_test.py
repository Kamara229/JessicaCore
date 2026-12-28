"""Offline integration and regression tests. No model, API or notebook calls."""
import hashlib
import json
import threading
import unittest

import k3io_test
from k3stream_prepare import payload, transport, runner
from k3stream_guard import verify


class Stream(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = payload()

    def setUp(self):
        g = self.g = dict(__PROBE_NONCE_VALUE__='test', __BENCHMARK_SECONDS__=10000)
        exec(self.p.split('import threading\n_stop37=')[0], g)
        self.events = []
        g.update(emit=lambda stage,**kwargs:self.events.append((stage,kwargs)),
                 _stop37=threading.Event(), group_usage_path=lambda:None,
                 _ram_group=lambda *a:(1_200_000_000, 32<<30, 600_000_000, 400_000_000))

    def test_wiring(self):
        p, s = self.p, transport()
        self.assertEqual(self.g['phase'], 'stream')
        self.assertEqual(s.count('create_kernel_session(req)'), 1)
        self.assertLess(s.index('stream_previous_io(1)'), s.index('stream_previous_io(2)'))
        self.assertLess(s.index('stream_previous_io(2)'), s.index('create_kernel_session(req)'))
        for marker in ('request.is_private=True', 'request.enable_gpu=False', 'req.machine_shape="None"',
                       'K3CAL_KERNEL_CLOSED', 'K3CAL_CLEANUP', 'kamara-k3-io-io-t1-r1-52350541103'):
            self.assertIn(marker, s)
        self.assertIn('k3stream_guard.py', runner())
        self.assertIn('phase=="stream"', runner())
        self.assertEqual(p.count("=io_arm("), 1)
        self.assertIn("io_arm('pool',deadline-900,suite)", p)
        for marker in ('hf_hub_download', 'drop_caches', 'memory.reclaim', 'compare_text(', 'io_compare('):
            self.assertNotIn(marker, p)
        self.assertIn('kio_next_read(nth)', p)
        self.assertEqual(p.count('io_file_digest(f,"sha256")'), 3)
        self.assertLess(p.index('stream_initialize()\ndef pulse37'), p.index('scratch=choose_stream_root()'))
        self.assertLess(p.index("r['shards_ok']=check37()"), p.rindex('stream_finish()'))

    def test_pinned_ggml(self):
        # Apply the exact generated source to the pinned runtime and compile.
        k3io_test.IO.test_pinned_ggml(self)

    def test_prefix(self):
        g = self.g
        g['STREAM_LOGIC_SHA256'] = hashlib.sha256('три😺'.encode()).hexdigest()
        self.assertTrue(g['stream_prefix']('три😺 кота'))
        self.assertFalse(g['stream_prefix'](' три😺 кота'))
        self.assertFalse(g['stream_prefix']('три'))

    def test_session_report_after_release(self):
        g = self.g
        suite = g['ram_suite']()+[g['EXAM_CAL'][i] for i in (4,21,6,7)]
        suite[-1] = dict(suite[-1], limit=1536)
        g['suite'] = suite
        digest = hashlib.sha256(json.dumps(suite, sort_keys=True).encode()).hexdigest()
        arm = g['stream_control']()
        # Synthetic second truncation at the new cap remains a quality failure.
        arm['rows'][-1].update(tokens=1536, predicted_ms=1_139_556.7, wall_s=1180,
                               historical_prefix_match=True, answer_sha256='a'*64)
        report = g['r']
        report.update(cpu_only=True, arms=[arm], comparisons={}, original_shards_restored=True,
                      shards_ok=True, disk_checks=[{}]*7, transfers={'a':{},'b':{},'c':{}},
                      promotion=False, suite_sha256=digest, ple_sha256='fixture',
                      checkpoint_saved=True, checkpoint=dict(phase='stream', suite=digest, ple_sha256='fixture',
                                                            comparisons={}, evidence={'pool':arm['witness']}))
        g['stream_initialize']()
        for stage in ('scratch_probe','build','metadata','download','initial_sha256','inventory','ple',
                      'release_setup','server_start','warmup','speed','controls','extra','logic','final_sha256','cleanup'):
            g['stream_sample'](stage)
        g['_ram_group'] = lambda *a:(35_000_000_000, 36<<30, 34_000_000_000, 400_000_000)
        g['stream_finish']()
        self.assertTrue(report['verified'])
        self.assertEqual(report['session_peak_bytes'], 35_000_000_000)
        self.assertFalse(report['whole_session_goal_met'])
        self.assertFalse(report['session_under_16gb'])
        self.assertEqual(report['session_cgroup']['at_stage'], 'cleanup')
        self.assertFalse(g['io_thread'].is_alive())
        copy = json.loads(json.dumps(report, allow_nan=False))
        result = verify(copy, copy['checkpoint'])
        self.assertEqual(result['trial']['speed_tokens'], [128]*3)
        self.assertFalse(result['quality_passed'])
        self.assertLess(len(json.dumps([v for k,v in self.events if k=='ram_comparison'])), 9800)
        copy['arms'][0]['rows'][2]['tokens'] = 64
        with self.assertRaises(AssertionError):
            verify(copy, copy['checkpoint'])

    def test_missing_samples(self):
        g = self.g
        g['_ram_group'] = lambda *a:(None,None,None,None)
        g['stream_initialize']()
        g['stream_finish']()
        self.assertFalse(g['r']['session_under_16gb'])
        self.assertFalse(g['r']['verified'])
        self.assertGreater(g['io_session']['missing'], 0)


if __name__=='__main__':
    unittest.main()
