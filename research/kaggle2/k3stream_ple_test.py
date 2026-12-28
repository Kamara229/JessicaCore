"""Offline checks of the generated PLE streaming path and the original codec."""
import ctypes
import errno
import hashlib
import mmap
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from k3io_prepare import payload
from k3stream_ple import patch_stream_ple


class StreamPLE(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cls.original = payload()
        cls.stream = patch_stream_ple(cls.original)

        def load(text):
            g = dict(__PROBE_NONCE_VALUE__="test", __BENCHMARK_SECONDS__=5000)
            exec(text.split("import threading\n_stop37=")[0], g)
            g.update(emit=lambda *args, **kw: None, _PLE_WINDOW=2*mmap.PAGESIZE)
            return g

        cls.g = load(cls.stream)
        base = load(cls.original)
        cls.n, cls.offset = 1003, mmap.PAGESIZE-27
        cls.shard = cls.root/"fixture.gguf"
        rng = np.random.default_rng(37007)
        cls.shard.write_bytes(rng.bytes(cls.offset+90*cls.n))
        cls.before = cls.shard.read_bytes()
        book = rng.normal(size=(32, 4)).astype("<f2")

        def decode(raw, count):
            a = np.frombuffer(raw, np.uint8).reshape(count, 90)
            return (np.repeat(a[:, :80], 2, axis=1).astype(np.float32)-127)/40

        thread_env = patch.dict(os.environ, OMP_NUM_THREADS="1")
        thread_env.start()
        cls.addClassCleanup(thread_env.stop)
        pack = base["get_encoder"](cls.root, base["ENCODER"])
        old = pack(decode(cls.before[cls.offset:], cls.n), book)
        levels = base["_p37_levels"](old)
        cls.args = cls.shard, cls.offset, cls.n, book, levels, pack, decode
        archive, cls.digest, cls.parent = base["_p37_write"](cls.root, *cls.args, chunk=127)
        cls.expected = archive.read_bytes()
        assert cls.parent == hashlib.sha256(base["header"](cls.n, book)+old.tobytes()).hexdigest()
        assert cls.digest == hashlib.sha256(cls.expected).hexdigest()

    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=self.root)
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.g["r"].pop("stream_ple", None)

    def tearDown(self):
        self.assertEqual(self.shard.read_bytes(), self.before)

    def write(self):
        archive, digest, parent = self.g["_p37_write"](self.out, *self.args, chunk=127)
        self.assertEqual(archive.read_bytes(), self.expected)
        self.assertEqual((digest, parent), (self.digest, self.parent))
        stats = self.g["r"]["stream_ple"]
        src, dst = stats["source"], stats["archive"]
        self.assertLess(src["direct_bytes"]+src["buffered_bytes"]-90*self.n, 2*mmap.PAGESIZE)
        self.assertEqual(dst["direct_bytes"]+dst["buffered_bytes"], len(self.expected))
        return src, dst

    def test_generated_payload(self):
        self.assertEqual(self.stream.count('io_file_digest(f,"sha256")'), 3)
        self.assertIn("assert ple['k36_sha256']==seed['archive_sha256']", self.stream)
        self.assertIn("a4f89e182f93fdd5ef30309d7ab4e0ffb11238a0bebd0c44e3b34edd7e38b061", self.stream)
        self.assertEqual(self.original.split("def ple37(", 1)[1], self.stream.split("def ple37(", 1)[1])
        with self.assertRaises(ValueError):
            patch_stream_ple(self.stream)
        with patch.dict(self.g, io_file_digest=hashlib.file_digest):
            src, dst = self.write()
        print("PLE fixture", src, dst)

    def test_unsupported_open(self):
        with patch.object(os, "open", side_effect=OSError(errno.EINVAL, "no direct")):
            src, dst = self.write()
        for stats in (src, dst):
            self.assertEqual(stats["direct_bytes"], 0)
            self.assertGreater(stats["buffered_bytes"], 0)
            self.assertEqual(stats["fallback"], "open:22")

    def simulated_io(self, fail_read=False, fail_write=False, short=False):
        # Exercise alignment and partial I/O even on filesystems without O_DIRECT.
        real_open, preadv, pwritev = os.open, os.preadv, os.pwritev
        seen = {False: [], True: []}

        def io(write):
            def transfer(fd, buffers, offset):
                view, = buffers
                self.assertEqual(ctypes.addressof(ctypes.c_char.from_buffer(view)) % mmap.PAGESIZE, 0)
                self.assertEqual(len(view) % mmap.PAGESIZE, 0)
                self.assertEqual(offset % mmap.PAGESIZE, 0)
                positions = seen[write]
                if positions:
                    self.assertEqual(positions[-1], offset)
                positions.append(offset+len(view))
                if (fail_write if write else fail_read) and len(positions) == 2:
                    if short:
                        return (pwritev if write else preadv)(fd, [view[:100]], offset)
                    raise OSError(errno.EINVAL, "unsupported operation")
                return (pwritev if write else preadv)(fd, buffers, offset)
            return transfer

        with patch.object(os, "open", lambda path, flags: real_open(path, flags & ~os.O_DIRECT)), \
             patch.object(os, "preadv", io(False)), patch.object(os, "pwritev", io(True)):
            return self.write()

    def test_aligned_windows(self):
        src, dst = self.simulated_io()
        self.assertEqual(src["buffered_bytes"], 0)
        self.assertEqual(dst["buffered_bytes"], len(self.expected) % mmap.PAGESIZE)
        self.assertIsNone(src["fallback"])
        self.assertIsNone(dst["fallback"])

    def test_input_fallback(self):
        src, dst = self.simulated_io(fail_read=True)
        self.assertEqual(src["fallback"], "operation:22")
        self.assertIsNone(dst["fallback"])

    def test_output_fallback(self):
        src, dst = self.simulated_io(fail_write=True)
        self.assertEqual(dst["fallback"], "operation:22")
        self.assertIsNone(src["fallback"])

    def test_short_transfer(self):
        src, dst = self.simulated_io(fail_read=True, fail_write=True, short=True)
        self.assertEqual((src["fallback"], dst["fallback"]), ("short", "short"))

    def test_budget(self):
        checks = []

        def cap(reserve):
            checks.append(reserve)
            if len(checks) == 3:
                raise TimeoutError("phase budget exhausted")

        with patch.dict(self.g, budget=cap), self.assertRaises(TimeoutError):
            self.write()
        self.assertEqual(checks, [1800]*3)
        self.assertNotIn("stream_ple", self.g["r"])

    def test_readback_required(self):
        with patch.dict(self.g, io_file_digest=lambda f, alg: hashlib.sha256(b"wrong")):
            with self.assertRaises(AssertionError):
                self.write()
        self.assertNotIn("stream_ple", self.g["r"])

    def test_no_clobber(self):
        (self.out/"ple.k37").symlink_to(self.shard)
        with self.assertRaises(FileExistsError):
            self.write()


if __name__ == "__main__":
    unittest.main()
