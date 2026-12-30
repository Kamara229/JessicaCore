"""Offline transfer tests. Synthetic bytes, no notebook, server or model."""
import contextlib
import errno
import os
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import k11p_prepare
import k12_storage
import k3local_test


class Storage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.code = k12_storage.patch(k11p_prepare.payload())
        cls.ns = dict(__PROBE_NONCE_VALUE__='offline', __BENCHMARK_SECONDS__=6000)
        exec(cls.code.split('import threading\n_stop37=')[0], cls.ns)

    # Reuse the four tiny files, unaligned tails, mapping and corruption tests.
    setUp = k3local_test.Local.setUp
    row = k3local_test.Local.row
    stage = k3local_test.Local.stage
    test_copy_and_mapping = k3local_test.Local.test_copy_and_mapping
    test_fails_closed = k3local_test.Local.test_fails_closed
    test_space_and_cache = k3local_test.Local.test_space_and_cache

    def test_probe_paths_not_recycled(self):
        files = []
        def probe(handle,n,direct):
            files.append(Path(os.readlink('/proc/self/fd/%d'%handle.fileno())))
            for file in files:
                self.assertTrue(file.is_file())
            return dict(delta=dict(current=n,file=n,resident=0))
        direct_open = os.open
        # Simulate direct capability even on a filesystem that lacks O_DIRECT.
        def opener(path, flags, *args, **kwargs):
            return direct_open(path,flags & ~os.O_DIRECT,*args,**kwargs)
        with patch.dict(self.ns,_stream_mount=lambda path:'ext4',_stream_transfer=probe), \
                patch('os.open',opener), patch('shutil.disk_usage',return_value=Mock(free=10**12)):
            rows = self.ns['local_probe']('tmp',str(self.root),1)
        self.assertEqual(len(set(files)),2)
        self.assertFalse(any(p.exists() for p in files))
        rows[0]['cost'] += 1<<20
        self.assertTrue(all(x['direct'] for x in self.ns['local_plan'](rows,35,8)))

    def test_single_window_and_two_readbacks(self):
        cls = self.ns['_PleFile']
        shared = []
        def record(obj,pos,count):
            if obj.writing:
                self.assertIs(obj.buf,shared[-1])
            else:
                shared[:] = [obj.buf]
            return transfer(obj,pos,count)
        transfer = cls.transfer
        with contextlib.ExitStack() as stack:
            with patch.object(cls,'transfer',record):
                md,archive,_ = self.stage(stack)
            self.ns.update(md=md,archive=archive,document=self.doc)
            records = self.doc['parts']+[self.doc['ple']]
            for x in records:
                self.ns['mod_check_file'](md/x['name'],x)
            self.assertTrue(self.ns['mod_check_after']())
            checks = self.ns['r']['disk_checks']
            self.assertEqual([x['pass_number'] for x in checks],[1]*4+[2]*4)
            self.assertEqual([x['sha256'] for x in checks],[x['sha256'] for x in records]*2)
            self.assertTrue(all(x['bytes']==x['direct_bytes']+x['buffered_bytes'] for x in checks))
            self.assertTrue(all('local_resident_bytes' in x for x in checks))
            windows = [x for stage,x in self.events if stage=='local_progress']
            self.assertEqual(len(windows),5)
            for item in windows:
                self.assertLessEqual(item['window_bytes'],8<<20)
                for key in ('before_read','after_read','after_write'):
                    self.assertEqual(item[key]['file'],2)
            self.assertEqual(len([1 for name,_ in self.events if name=='local_digest']),10)
            self.assertNotIn(str(self.root),repr(self.events))

    def test_buffered_fallback_and_io_error(self):
        with contextlib.ExitStack() as stack:
            with patch('os.preadv',side_effect=OSError(errno.EINVAL,'unaligned')), \
                    patch('os.pwritev',side_effect=OSError(errno.EOPNOTSUPP,'unsupported')):
                self.stage(stack)
            for item in self.ns['r']['local_copy']['files']:
                for key in ('read','write'):
                    self.assertEqual(item[key]['buffered_bytes'],item['bytes'])
        cls = self.ns['_PleFile']
        with patch.object(cls,'transfer',side_effect=OSError(errno.EIO,'disk')), \
                self.assertRaises(OSError),contextlib.ExitStack() as stack:
            self.stage(stack)
        self.assertFalse(self.ns['r']['local_copy']['verified'])
        self.assertEqual(list(self.root.iterdir()),[self.src])

    def test_digest_change_and_patch_guard(self):
        with contextlib.ExitStack() as stack:
            md,archive,_ = self.stage(stack)
            self.ns.update(md=md,archive=archive,document=self.doc)
            archive.chmod(0o600)
            archive.write_bytes(bytes(self.doc['ple']['bytes']))
            with self.assertRaisesRegex(ValueError,'digest mismatch'):
                self.ns['mod_check_after']()
        with self.assertRaises(ValueError):
            k12_storage.patch(self.code)


if __name__ == '__main__':
    unittest.main()
