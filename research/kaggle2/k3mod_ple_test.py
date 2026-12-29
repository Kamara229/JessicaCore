"""Offline verification of the K37A intake path, using a small synthetic archive."""
import base64
import hashlib
import os
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

from k3stream_prepare import payload, read


def sha(data):
    return hashlib.sha256(data).hexdigest()


class ModPLE(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        g = dict(__PROBE_NONCE_VALUE__='test', __BENCHMARK_SECONDS__=300)
        exec(payload().split('import threading\n_stop37=')[0] + '\n' + read('k3mod_ple.py'), g)
        cls.g = g
        cls.seed = g['inputs']['seed']
        cls.n = 513
        book = base64.b64decode(cls.seed['book_b64'], validate=True)
        cls.scales = struct.pack('<256e', *range(256))
        cls.data = (struct.pack('<4s5I', b'K37A', 160, 4, 5, cls.n, 32)
                    + book + cls.scales + bytes(range(26))*cls.n)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)/'ple.k37'
        self.path.write_bytes(self.data)
        self.ns = patch.dict(self.g, emit=lambda *a, **kw: None, r={}, _PLE_WINDOW=8192)
        self.ns.start()
        self.addCleanup(self.ns.stop)

    def fixture(self):
        self.g.update(MOD_PLE_ROWS=self.n, MOD_PLE_BYTES=len(self.data),
                      MOD_PLE_SHA256=sha(self.data), MOD_SCALE_SHA256=sha(self.scales))

    def verify(self, **kw):
        return self.g['verify_ple'](self.path, dict(self.seed, **kw))

    def test_production_pins_reject_short_fixture(self):
        self.assertEqual(self.g['MOD_PLE_BYTES'], 8_320_040_728)
        self.assertEqual(self.g['MOD_PLE_ROWS'], 320_001_536)
        self.assertEqual(self.g['MOD_PLE_SHA256'],
                         'a4f89e182f93fdd5ef30309d7ab4e0ffb11238a0bebd0c44e3b34edd7e38b061')
        self.assertEqual(self.g['MOD_SCALE_SHA256'],
                         'cae83d99c6c770e3447dc0911ec90927e56820f6c9cb942cdfcb0dcf40acbb7b')
        with self.assertRaisesRegex(ValueError, 'size'):
            self.verify()
        self.assertFalse(self.g['r'])

    def test_bounded_digest_once_without_encoder(self):
        self.fixture()
        def forbidden(*a, **kw):
            raise AssertionError('encoder called')
        self.g.update(ple37=forbidden, _p37_write=forbidden, get_encoder=forbidden)
        stats = self.verify()
        self.assertTrue(stats['full'])
        self.assertFalse(stats['k36_recomputed'])
        self.assertEqual(stats['k36_sha256'], self.seed['archive_sha256'])
        self.assertEqual(stats['sha256'], sha(self.data))
        self.assertEqual(stats['bytes'], 792+stats['row_bytes']*stats['rows'])
        self.assertEqual([x['bytes'] for x in self.g['r']['disk_checks']], [len(self.data)])
        self.assertEqual(self.path.read_bytes(), self.data)

    def test_seed(self):
        self.fixture()
        for key, value in [('book_sha256','f'*64), ('archive_sha256','f'*64),
                           ('quality_passed', False), ('book_b64','AAAA')]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.verify(**{key:value})
        self.assertFalse(self.g['r'])

    def test_header_before_readback(self):
        self.fixture()
        for pos, data, expected in [(0, b'K36A', 'header'), (16, bytes(4), 'header'),
                                    (24, bytes(2), 'codebook'), (280, b'\x00\x7c', 'table'),
                                    (286, bytes(2), 'table'), (790, struct.pack('<e', 256), 'scale')]:
            with self.subTest(pos=pos), self.assertRaisesRegex(ValueError, expected):
                self.path.write_bytes(self.data[:pos]+data+self.data[pos+len(data):])
                self.verify()
        self.assertFalse(self.g['r'])

    def test_truncation_extra_and_corrupt_payload(self):
        self.fixture()
        for data in [self.data[:-1], self.data+b'!']:
            self.path.write_bytes(data)
            with self.assertRaisesRegex(ValueError, 'size'):
                self.verify()
        self.path.write_bytes(self.data[:-1]+b'!')
        with self.assertRaisesRegex(ValueError, 'digest'):
            self.verify()

    def test_missing_symlink_and_fifo(self):
        self.fixture()
        target = self.path.with_suffix('.original')
        self.path.rename(target)
        with self.assertRaises(FileNotFoundError):
            self.verify()
        self.path.symlink_to(target)
        with self.assertRaises(OSError):
            self.verify()
        self.path.unlink()
        os.mkfifo(self.path)
        with self.assertRaises(ValueError):
            self.verify()
        self.assertEqual(target.read_bytes(), self.data)

    def test_swapped_path(self):
        self.fixture()
        digest = self.g['io_file_digest']
        def swap(f, algorithm):
            result = digest(f, algorithm)
            self.path.unlink()
            self.path.write_bytes(self.data)
            return result
        self.g['io_file_digest'] = swap
        with self.assertRaisesRegex(ValueError, 'changed'):
            self.verify()


if __name__ == '__main__':
    unittest.main()
