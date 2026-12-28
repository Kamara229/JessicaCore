"""Local synthetic file tests. No model download or session creation."""
import ctypes
import errno
import json
import mmap
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import k3stream_storage as storage
from k3io_setup import _io_resident


def advise(f, begin, end):
    os.posix_fadvise(f.fileno(), begin, end - begin, os.POSIX_FADV_DONTNEED)
    return True


class Storage(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(dir='.')
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.events = []
        patcher = patch.multiple(storage, create=True,
            emit=lambda stage, **kw: self.events.append(dict(stage=stage, **kw)),
            _io_group=lambda: dict(current=1_000_000, file=500_000),
            _io_resident=_io_resident, ram_advise=advise)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_aligned_stream(self):
        calls = []
        def check(fn):
            def aligned(fd, vectors, offset):
                data, = vectors
                self.assertEqual(ctypes.addressof(ctypes.c_char.from_buffer(data)) % mmap.PAGESIZE, 0)
                self.assertEqual(offset % mmap.PAGESIZE, 0)
                self.assertEqual(len(data) % mmap.PAGESIZE, 0)
                result = fn(fd, vectors, offset)
                calls.append((fn.__name__, result))
                return result
            return aligned
        with patch.object(os, 'pwritev', check(os.pwritev)), patch.object(os, 'preadv', check(os.preadv)):
            info = storage._stream_probe(str(self.root))
        self.assertEqual(info['bytes'], 64 << 20)
        self.assertEqual(info['direct'], info['direct_errno'] is None)
        self.assertEqual(info['advice'], [True, True])
        self.assertEqual(info['delta']['current'], 0)
        self.assertEqual(sum(n for op, n in calls if op=='preadv'), 64 << 20)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_fallback_and_cleanup(self):
        real_open = os.open
        def unsupported(path, flags, *args, **kwargs):
            if flags & os.O_DIRECT:
                raise OSError(errno.EINVAL, 'unsupported')
            return real_open(path, flags, *args, **kwargs)
        with patch.object(storage, '_STREAM_PROBE_BYTES', 2<<20), patch.object(os, 'open', unsupported):
            info = storage._stream_probe(str(self.root))
        self.assertFalse(info['direct'])
        self.assertEqual(info['direct_errno'], errno.EINVAL)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_corruption_is_not_a_fallback(self):
        with patch.object(storage, '_STREAM_PROBE_BYTES', 2<<20), patch.object(os,'preadv',return_value=1<<20):
            with self.assertRaises(OSError) as caught:
                storage._stream_probe(str(self.root))
        self.assertEqual(caught.exception.errno, errno.EIO)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_selection(self):
        options = {}
        for label in ('low', 'high', 'unknown', 'buffered', 'small', 'error'):
            d = self.root / ('private-' + label)
            d.mkdir()
            options[label] = str(d)
        def probe(path):
            if path == options['error']:
                raise OSError(errno.EIO, 'private-user-path')
            if path == options['small']:
                self.fail('low-space path probed')
            current = {options['high']: 115, options['low']: 35, options['unknown']: None}.get(path, 0)
            return dict(direct=path!=options['buffered'], delta=dict(current=current,file=0,resident=0),
                        after=dict(resident=0))
        def capacity(path):
            return SimpleNamespace(free=80_000_000_000 if path==options['small'] else 110_000_000_000)
        with patch.object(storage, '_STREAM_DIRS', tuple(reversed(list(options.items())))), \
             patch.object(storage, '_stream_probe', probe), patch.object(storage, '_stream_mount', return_value='ext4'), \
             patch.object(storage.shutil, 'disk_usage', capacity), patch.object(os,'statvfs',return_value=SimpleNamespace(f_flag=0)):
            self.assertEqual(storage.choose_stream_root(), options['low'])
        self.assertEqual(self.events[-1]['candidate'], 'low')
        self.assertEqual(self.events[-1]['eligible'], 4)
        self.assertNotIn('private-', json.dumps(self.events))

    def test_no_volume(self):
        with patch.object(storage, '_STREAM_DIRS', (('tmp', str(self.root)),)), \
             patch.object(storage.shutil, 'disk_usage', return_value=SimpleNamespace(free=79_999_999_999)), \
             patch.object(storage, '_stream_probe') as probe:
            with self.assertRaisesRegex(RuntimeError,'no usable private scratch'):
                storage.choose_stream_root()
            probe.assert_not_called()
        self.assertEqual(self.events[0]['skip'], 'space')


if __name__ == '__main__':
    unittest.main()
