"""Offline watcher tests. All cgroup writes and permission checks are simulated."""
import errno
import json
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
import threading
from unittest.mock import Mock, patch
import unittest

from k11p_prepare import payload
from k12_limit import patch as attach
from k3local_reads_test import declarations


class LimitTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.code = attach(payload())
        cls.ns = declarations(cls.code)

    def setUp(self):
        self.g = self.ns
        self.g.update(r={}, io_session={'phase': 'build'}, emit=Mock(),
                      _stop37=threading.Event(), ram_server=None)
        self.g['_io_resident'] = Mock(return_value=4 << 20)
        self.g['ram_advise'] = Mock(return_value=True)
        self.g['os'] = os
        self.g['_ram_read'] = Mock(return_value='')
        self.watch = self.g['K12Limit'](None)
        self.high = dict(current=15_000_000_000, file=10_000_000_000, inactive_file=4 << 30)

    def test_wiring_and_shutdown(self):
        code = self.code
        self.assertLess(code.index('_k12_limit.start()'), code.index('source_stamps=local_stage('))
        self.assertLess(code.index('_stop37.set()'), code.index('_k12_limit.finish()'))
        self.assertIn("high = max(io_session['peak_bytes'], io_session['kernel_peak_bytes'] or 0)",code)
        self.assertIn('under = not io_session[\'missing\'] and 0 < high <= 16_000_000_000',code)
        self.assertNotIn('drop_caches',code)
        self.g['_stop37'].set()
        self.watch.start()
        self.watch.finish()
        self.assertEqual(self.g['r']['cache_watch']['attempts'],0)
        self.assertFalse(self.watch.thread.is_alive())
        self.assertNotIn('/sys',json.dumps(self.g['r']))

    def test_no_root_no_unknown_group(self):
        for path, reason in (('/sys/fs/cgroup/memory.current','no_private_leaf'),
                             ('/sys/fs/cgroup/../memory.current','no_private_leaf'),
                             ('/fake/a/memory.current','no_private_leaf'),
                             ('/sys/fs/cgroup/leaf/memory.usage_in_bytes','no_v2')):
            w = self.g['K12Limit'](Path(path))
            self.assertEqual(w.info['scope'], reason)
            w.tick('build',self.high)
            self.assertEqual(w.info['attempts'],0)
        self.watch.usage = Path('/sys/fs/cgroup/leaf/memory.current')
        with patch.object(os,'geteuid',return_value=0):
            self.assertEqual(self.watch.scope(),'privileged_uid_excluded')

    def test_membership(self):
        w = self.watch
        w.usage = Path('/sys/fs/cgroup/leaf/memory.current')
        text = {'cgroup':'0::/leaf', 'cgroup.type':'domain','memory.swap.max':'0',
                'cgroup.stat':'nr_descendants 0\nnr_dying_descendants 0',
                'cgroup.procs':str(os.getpid())}
        self.g['_ram_read'] = lambda p: text.get(p.name,'')
        fake = Mock(wraps=os)
        fake.geteuid.return_value = 500
        fake.access.return_value = True
        fake.statvfs.return_value = SimpleNamespace(f_flag=0)
        fake.ST_RDONLY, fake.W_OK = os.ST_RDONLY, os.W_OK
        self.g['os'] = fake
        with patch.object(Path,'resolve',lambda p, **kw:p), patch.object(
                Path,'lstat',return_value=SimpleNamespace(st_uid=500,st_mode=0o600)):
            self.assertEqual(w.scope(),'delegated')
            text['cgroup.procs'] += '\n1'
            self.assertEqual(w.scope(),'not_exclusive')
            text['memory.swap.max'] = '1000'
            self.assertEqual(w.scope(),'swap_not_disabled')
            text['cgroup.stat'] = 'nr_descendants 1\nnr_dying_descendants 0'
            self.assertEqual(w.scope(),'not_leaf')
            text['cgroup'] = '0::/new-leaf'
            self.assertEqual(w.scope(),'membership_changed')
        fake.open.assert_not_called()

    def test_bounded_reclaim_and_failure(self):
        w = self.watch
        w.usage = Path('/sys/fs/cgroup/leaf/memory.current')
        w.info['scope'] = 'delegated'
        w.scope = Mock(return_value='delegated')
        fake = Mock(wraps=os)
        for name in ('O_WRONLY','O_CLOEXEC','O_NOFOLLOW'):
            setattr(fake,name,getattr(os,name))
        fake.fstat.return_value = SimpleNamespace(st_uid=500)
        fake.geteuid.return_value = 500
        fake.open.return_value = 77
        fake.close.return_value = None
        fake.write.side_effect = lambda fd,data: len(data)
        self.g['os'] = fake
        w.tick('build',dict(self.high,inactive_file=5000))
        w.tick('build',dict(current=None,file=None))
        fake.open.assert_not_called()
        w.tick('build',self.high)
        fake.write.assert_called_once_with(77,b'134217728 swappiness=0\n')
        fake.close.assert_called_once_with(77)
        w.scope.side_effect = ['delegated','not_exclusive']
        w.tick('build',self.high)
        self.assertEqual(fake.write.call_count,1)
        w.scope.side_effect = None
        fake.write.side_effect = OSError(errno.EINVAL,'unsupported')
        w.tick('build',self.high)
        w.tick('build',self.high)
        self.assertEqual(w.info['scope'],'rejected')
        self.assertEqual(fake.write.call_count,2)
        self.assertEqual(fake.close.call_count,3)
        self.assertEqual(w.info['accepted'],1)
        self.assertEqual(w.info['failures'],1)

    def test_avoid_live_mappings_and_foreign_files(self):
        w = self.watch
        with tempfile.TemporaryDirectory() as d:
            for name in self.g['MOD_NAMES'][:2] + ('ple.k37',):
                path = Path(d)/name
                path.write_bytes(b'x' * 8192)
                path.chmod(0o400)
                w.register(path,dict(name=name,bytes=8192))
            self.assertEqual(len(w.files),3)
            w.tick('baseline_speed',dict(current=4096,file=1024))
            self.g['ram_advise'].assert_not_called()
            w.tick('baseline_speed',self.high)
            w.tick('baseline_speed',self.high)
            self.g['ram_advise'].assert_called_once()
            self.assertEqual(list(w.next_trim),[Path(d)/self.g['MOD_NAMES'][1]])
            os.link(path,Path(d)/'alias')
            w.register(path,dict(name=name,bytes=8192))
            self.assertEqual(w.info['registration_errors'],1)
            w.tick('final_sha256',self.high)
            w.tick('final_sha256',self.high)
            self.assertEqual(self.g['ram_advise'].call_count,2)
            self.assertEqual(w.info['stages']['final_sha256']['advice_errors'],1)
            self.assertNotIn(d,json.dumps(w.info))


if __name__=='__main__':
    unittest.main()
