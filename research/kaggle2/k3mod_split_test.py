"""Synthetic tokenizer, F32 and Q2_0 shards. No network or model required."""
import hashlib
import io
import math
import os
from enum import IntEnum
from pathlib import Path
import struct
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from k3stream_prepare import payload, read


class Kind(IntEnum):
    F32 = 0
    Q2_0 = 42


def _string(value):
    raw = value.encode()
    return struct.pack('<Q', len(raw))+raw


def fixture(number, rows, align, tokens_only=False):
    kv = [_string('split.no')+struct.pack('<IH', 2, number),
          _string('split.count')+struct.pack('<IH', 2, 3),
          _string('split.tensors.count')+struct.pack('<Ii', 5, 5),
          _string('general.alignment')+struct.pack('<II', 4, align)]
    if number == 0:
        kv += [_string('general.architecture')+struct.pack('<I', 8)+_string('qwen4exp'),
               _string('tokenizer.ggml.model')+struct.pack('<I', 8)+_string('fixture-Я')]
    header = struct.pack('<4sIQQ', b'GGUF', 3, len(rows), len(kv))+b''.join(kv)
    data = b''
    for name, dims, kind, raw in rows:
        header += _string(name)+struct.pack('<I', len(dims))
        header += b''.join(struct.pack('<Q', d) for d in dims)+struct.pack('<IQ', kind, len(data))
        data += raw
        data += b'X'*(-len(data) % align)
    if tokens_only:
        return header
    return header+bytes(-len(header) % align)+data


def tiny_reader(path):
    """Independent parser for exactly the two tensor types in the fixture."""
    raw = Path(path).read_bytes()
    f = io.BytesIO(raw)
    def num(fmt):
        return struct.unpack('<'+fmt, f.read(struct.calcsize('<'+fmt)))[0]
    def string():
        return f.read(num('Q')).decode()
    f.seek(8)
    n, kv_count = num('Q'), num('Q')
    fields = {}
    for _ in range(kv_count):
        at = f.tell()
        key, kind = string(), num('I')
        value = string() if kind == 8 else num({2:'H', 4:'I', 5:'i'}[kind])
        fields[key] = SimpleNamespace(offset=at, parts=[SimpleNamespace(nbytes=f.tell()-at)],
                                      contents=lambda v=value:v)
    align = fields['general.alignment'].contents()
    tensors = []
    for _ in range(n):
        at, name = f.tell(), string()
        dims = [num('Q') for _ in range(num('I'))]
        kind, off = Kind(num('I')), num('Q')
        size = math.prod(dims)*4 if kind == Kind.F32 else math.prod(dims)//64*18
        tensors.append(SimpleNamespace(field=SimpleNamespace(offset=at), name=name, shape=dims,
                                       tensor_type=kind, data_offset=off, n_bytes=size))
    base = f.tell()+(-f.tell() % align)
    for tensor in tensors:
        tensor.data_offset += base
    return SimpleNamespace(data=memoryview(raw), tensors=tensors, fields=fields,
                           alignment=align, data_offset=base)


class SplitTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        g = dict(__PROBE_NONCE_VALUE__='test', __BENCHMARK_SECONDS__=300)
        exec(payload().split('import threading\n_stop37=')[0] + '\n' + read('k3mod_split.py'), g)
        cls.g = g
        cls.rows = [('root.weight', (5,), Kind.F32, b'a'*20),
                    ('blk.0.ffn_down_exps.weight', (64, 31, 32), Kind.Q2_0, bytes(range(18))*31*32),
                    ('blk.0.attn.weight', (64, 65), Kind.F32, b'abc!'*64*65),
                    ('blk.1.ffn_gate_exps.weight', (64, 3, 4), Kind.Q2_0, bytes(range(18))*12)]

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.src = [root/'one.gguf', root/'two.gguf']
        self.dst = [root/f'Kamara-1.0-{i:05}-of-00003.gguf' for i in (1,2)]
        self.ns = patch.dict(self.g, emit=lambda *a, **kw:None, r={}, _PLE_WINDOW=8192)
        self.ns.start()
        self.addCleanup(self.ns.stop)
        self.configure(0)

    def configure(self, cut):
        self.src[0].write_bytes(fixture(0, self.rows[:cut], 64, not cut))
        self.src[1].write_bytes(fixture(1, self.rows[cut:], 32))
        self.original = [p.read_bytes() for p in self.src]

    def install_fixture(self):
        self.g.update(_MOD_SOURCE_BYTES=tuple(map(len, self.original)),
                      _MOD_GROUPS=((2, 4165, 16660), (2, 64256, 18072)),
                      _MOD_EXPERT_TYPES={'Q2_0':2})

    def compare(self, reader):
        self.install_fixture()
        result = self.g['split_modules'](self.src, self.dst, reader)
        self.assertEqual([p.read_bytes() for p in self.src], self.original)
        for i, (path, info) in enumerate(zip(self.dst, result)):
            raw = path.read_bytes()
            self.assertEqual(info, dict(name=path.name, bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest()))
            part = tiny_reader(path)
            expected = self.rows[i::2]
            self.assertEqual([t.name for t in part.tensors], [row[0] for row in expected])
            for t, (_, dims, kind, block) in zip(part.tensors, expected):
                self.assertEqual((tuple(t.shape), t.tensor_type), (dims, kind))
                self.assertEqual(raw[t.data_offset:t.data_offset+t.n_bytes], block)
                self.assertEqual(t.data_offset % part.alignment, 0)
            if not i:
                self.assertEqual(part.fields['tokenizer.ggml.model'].contents(), 'fixture-Я')
        self.assertEqual(len(self.g['r']['disk_checks']), 2)

    def test_reject_wrong_source_size(self):
        with self.assertRaisesRegex(ValueError, 'sizes'):
            self.g['split_modules'](self.src, self.dst, tiny_reader)

    def test_empty_first(self):
        self.compare(tiny_reader)

    def test_two_populated_sources(self):
        self.configure(2)
        self.compare(tiny_reader)

    def test_pinned_reader(self):
        folder = Path(os.environ.get('K3_LLAMA_SRC', '.'))/'gguf-py'
        if folder.is_dir():
            sys.path.insert(0, str(folder))
            self.addCleanup(sys.path.pop, 0)
        if not folder.is_dir() and 'gguf' not in sys.modules:
            self.skipTest('set K3_LLAMA_SRC to the pinned llama.cpp tree')
        from gguf import GGUFReader
        self.compare(GGUFReader)

    def test_corruption_removes_only_output(self):
        self.install_fixture()
        self.g['io_file_digest'] = lambda *a:hashlib.sha256(b'corrupt')
        with self.assertRaisesRegex(ValueError, 'readback'):
            self.g['split_modules'](self.src, self.dst, tiny_reader)
        self.assertFalse(any(p.exists() for p in self.dst))
        self.assertEqual([p.read_bytes() for p in self.src], self.original)

    def test_never_overwrite(self):
        self.install_fixture()
        self.dst[1].write_bytes(b'protected')
        with self.assertRaises(FileExistsError):
            self.g['split_modules'](self.src, self.dst, tiny_reader)
        self.assertFalse(self.dst[0].exists())
        self.assertEqual(self.dst[1].read_bytes(), b'protected')

    def test_wrong_types(self):
        self.install_fixture()
        self.g['_MOD_EXPERT_TYPES'] = {'IQ2_S':2}
        with self.assertRaisesRegex(ValueError, 'expert types'):
            self.g['split_modules'](self.src, self.dst, tiny_reader)
        self.assertFalse(any(p.exists() for p in self.dst))


if __name__ == '__main__':
    unittest.main()
