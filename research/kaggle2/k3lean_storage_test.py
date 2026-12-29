"""Offline tests of the in-place storage helpers embedded in a Pool notebook."""
import contextlib
import hashlib
import mmap
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from k3lean_prepare import payload


class LeanStorage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        seam = 'import threading\n_stop37='
        code = payload()
        compile(code, 'lean-storage-notebook', 'exec')
        cls.ns = dict(__PROBE_NONCE_VALUE__='offline', __BENCHMARK_SECONDS__=6000)
        exec(code.split(seam)[0], cls.ns)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name) / 'private' / 'core'
        self.folder.mkdir(parents=True)
        self.ple = Path(tmp.name) / 'private' / 'side' / 'ple.k37'
        self.ple.parent.mkdir()
        self.paths = [self.folder / name for name in self.ns['MOD_NAMES']] + [self.ple]
        records = []
        for i, (path, size) in enumerate(zip(self.paths, (200003, 321047, 384, 164225))):
            data = bytes([65+i]) * size
            path.write_bytes(data)
            records.append(dict(name=path.name, bytes=size, sha256=hashlib.sha256(data).hexdigest()))
        doc = dict(parts=records[:3], ple=records[-1], total_bytes=sum(x['bytes'] for x in records))
        self.args = self.folder, self.ple, doc
        self.events = []
        self.logs = dict(r={'disk_checks': []}, _PLE_WINDOW=16384,
                         emit=lambda stage, **kw: self.events.append((stage, kw)),
                         stream_sample=Mock(), _io_group=lambda: dict(current=987654321, file=500000),
                         ram_advise=Mock(side_effect=AssertionError('must not evict warmed pages')))
        mocks = patch.dict(self.ns, self.logs)
        mocks.start()
        self.addCleanup(mocks.stop)

    def stage(self):
        return self.ns['lean_stage'](*self.args)

    def test_in_place(self):
        saved = {p:self.ns['local_stamp'](p.lstat()) for p in self.paths}
        with patch('os.preadv', wraps=os.preadv) as reads:
            stamps = self.stage()
            self.assertEqual(reads.call_count, 2)
            self.assertEqual(stamps, saved)
            state = self.ns['r']['local_copy']
            self.assertEqual(state['strategy'], 'ram_pool')
            self.assertFalse(state['verified'])
            self.assertEqual(state['direct_probe_bytes'],
                             {p.name:min(32*mmap.PAGESIZE, p.stat().st_size) for p in self.paths[1::2]})
            self.ns['lean_warm'](*self.args, stamps)
            self.assertEqual(reads.call_count, 2)
        self.assertEqual(state['bytes'], 0)
        self.assertTrue(state['verified'])
        self.assertEqual(state['warmed_bytes'], self.paths[0].stat().st_size)
        self.assertEqual(state['dense_sha256'], self.args[2]['parts'][0]['sha256'])
        self.assertEqual(self.ns['r']['disk_checks'], [])
        self.assertEqual([s for s,_ in self.events], ['lean_storage','lean_ready'])
        self.logs['stream_sample'].assert_called_once_with('dense_warm')
        self.assertEqual({p:self.ns['local_stamp'](p.lstat()) for p in self.paths}, saved)
        self.assertEqual(set(self.folder.iterdir()),set(self.paths[:3]))
        self.assertEqual(list(self.ple.parent.iterdir()),[self.ple])

    def test_direct_required(self):
        with patch('os.preadv', return_value=1), self.assertRaisesRegex(OSError, 'short direct'):
            self.stage()
        with patch('os.O_DIRECT', 0), self.assertRaisesRegex(RuntimeError, 'unavailable'):
            self.stage()
        self.assertFalse(self.ns['r']['local_copy']['verified'])
        self.assertEqual(self.events, [])

    def test_memory_limit(self):
        for usage in (16_000_000_000, 0, None):
            with patch.dict(self.ns, _io_group=lambda:dict(current=usage)), self.assertRaises((MemoryError, RuntimeError)):
                self.stage()
        stamps = self.stage()
        usage = Mock(side_effect=[dict(current=1000), dict(current=15_999_000_000)])
        with patch.dict(self.ns, _io_group=usage), self.assertRaises(MemoryError):
            self.ns['lean_warm'](*self.args, stamps)
        self.assertFalse(self.ns['r']['local_copy']['verified'])
        self.assertNotIn('lean_ready', [s for s,_ in self.events])

    def test_integrity_and_identity(self):
        stamps = self.stage()
        self.args[2]['parts'][0]['sha256'] = 'f' * 64
        with self.assertRaisesRegex(ValueError,'SHA256'):
            self.ns['lean_warm'](*self.args, stamps)
        self.assertFalse(self.ns['r']['local_copy']['verified'])
        moved = self.ple.with_suffix('.old')
        self.ple.rename(moved)
        self.ple.write_bytes(moved.read_bytes())
        with self.assertRaisesRegex(ValueError,'changed'):
            self.ns['lean_warm'](*self.args, stamps)
        self.ple.unlink()
        self.ple.symlink_to(moved)
        with self.assertRaises(ValueError):
            self.stage()
        self.ple.unlink()
        self.ple.write_bytes(b'x')
        with self.assertRaisesRegex(ValueError,'length'):
            self.stage()

    def test_original_mappings(self):
        stamps = self.stage()
        check = self.ns['lean_mappings']
        with contextlib.ExitStack() as stack:
            def bind(path):
                with path.open('rb') as f:
                    stack.enter_context(mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ))
            bind(self.paths[0])
            bind(self.paths[1])
            other = self.folder / 'ple.k37'
            other.write_bytes(self.ple.read_bytes())
            bind(other)
            with self.assertRaisesRegex(ValueError, 'missing original'):
                check(os.getpid(), *self.args, stamps)
            bind(self.ple)
            self.assertEqual(check(os.getpid(), *self.args, stamps),
                             {p.name:True for p in (self.paths[0], self.paths[1], self.ple)})
        with self.assertRaisesRegex(ValueError, 'identities'):
            check(os.getpid(), *self.args, {})

    def test_uncertain_residency(self):
        keys = ('gguf1', 'gguf2', 'gguf3', 'ple26')
        resident = Mock(return_value=4096)
        with patch.dict(self.ns, _stream_mount=lambda path:'fuse', _io_resident=resident):
            self.assertEqual(self.ns['lean_residency'](*self.args), dict.fromkeys(keys))
        resident.assert_not_called()
        with patch.dict(self.ns, _stream_mount=lambda path:'ext4', _io_resident=lambda f,n:n):
            self.assertEqual(self.ns['lean_residency'](*self.args), dict(zip(keys, [p.stat().st_size for p in self.paths])))
            os.link(self.ple, self.ple.with_suffix('.link'))
            self.assertIsNone(self.ns['lean_residency'](*self.args)['ple26'])


if __name__ == '__main__':
    unittest.main()
