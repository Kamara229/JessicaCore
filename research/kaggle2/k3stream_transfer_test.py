"""Synthetic GGUF responses only. No hub, credentials or external network."""
import contextlib
import hashlib
import io
import mmap
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from k3io_prepare import payload, read
from k3stream_ple import patch_stream_ple


WINDOW = 2*mmap.PAGESIZE
DATA = bytes(range(256))*(3*WINDOW//256)+b'partial page'
URL = 'https://huggingface.co/only/a/fixture'


def sha(data):
    return hashlib.sha256(data).hexdigest()


class Reply:
    def __init__(self, data=DATA, status=206, start=0, cut=None):
        self.status_code = status
        self.url = 'https://fixture.invalid/download?private=hidden'
        self.headers = {'Content-Length': str(len(data)-start)}
        if status == 206:
            self.headers['Content-Range'] = f'bytes {start}-{len(data)-1}/{len(data)}'
        self.raw = io.BytesIO(data[start:cut])

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.raw.close()


class Transfer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = patch_stream_ple(payload()).split('import threading\n_stop37=')[0]
        cls.code = compile(cls.source + '\n' + read('k3stream_transfer.py'), 'transfer', 'exec')

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.dest = self.root/'test.gguf'
        self.events = []
        self.calls = []
        self.g = dict(__PROBE_NONCE_VALUE__='test', __BENCHMARK_SECONDS__=6000)
        exec(self.code, self.g)
        self.g.update(_PLE_WINDOW=WINDOW, _io_group=lambda: {},
                      emit=lambda stage, **kw: self.events.append((stage, kw)))
        wait = patch.object(self.g['time'], 'sleep', lambda delay: None)
        wait.start()
        self.addCleanup(wait.stop)

    def fetch(self, *answers, dest=None, data=DATA, expected=None, cancelled=None):
        replies = iter(answers)

        def get(url, **kw):
            self.calls.append((url, kw))
            reply = next(replies)
            if isinstance(reply, Exception):
                raise reply
            return reply

        path = dest or self.dest
        report = self.g['_stream_fetch'](get, URL, path, len(data), expected or sha(data), cancelled)
        self.assertEqual(path.read_bytes(), data)
        self.assertEqual(report['bytes'], len(data))
        self.assertEqual(report['direct_bytes'] + report['buffered_bytes'], len(data))
        self.assertEqual(report['attempts'], len(answers))
        for a in answers:
            if isinstance(a, Reply):
                self.assertTrue(a.raw.closed)
        return report

    def test_partial_and_on_disk_digest(self):
        result = self.fetch(Reply())
        self.assertEqual(result['retries'], 0)
        url, request = self.calls[0]
        self.assertEqual(url, URL)
        self.assertTrue(request['stream'])
        self.assertEqual(request['headers'], {'Range': f'bytes=0-{len(DATA)-1}', 'Accept-Encoding':'identity'})
        with self.dest.open('rb') as f:
            self.assertEqual(self.g['io_file_digest'](f, 'sha256').hexdigest(), sha(DATA))
        proof = self.g['r']['disk_checks'][0]
        self.assertEqual(proof['direct_bytes']+proof['buffered_bytes'], len(DATA))

    def test_server_ignores_range(self):
        reply = Reply(status=200)
        del reply.headers['Content-Length']
        self.fetch(reply)

    def test_first_range_refused(self):
        for code in (400, 403, 416, 502, 206):
            with self.subTest(code=code):
                first = Reply(status=code)
                if code == 206:
                    first.headers['Content-Range'] = 'bytes 0-99/100'
                self.fetch(first, Reply(status=200), dest=self.root/str(code))
                self.assertIn('Range', self.calls[-2][1]['headers'])
                self.assertNotIn('Range', self.calls[-1][1]['headers'])

    def test_resume_after_short_body(self):
        first = Reply(cut=WINDOW+57)
        result = self.fetch(first, Reply(start=WINDOW))
        self.assertEqual(result['retries'], 1)
        self.assertEqual(self.calls[1][1]['headers']['Range'], f'bytes={WINDOW}-{len(DATA)-1}')
        self.assertEqual(self.events[0][1]['offset'], WINDOW)

    def test_resume_rejects_wrong_offset_or_full_body(self):
        for code in (206, 200):
            with self.subTest(code=code), self.assertRaises(ValueError):
                self.fetch(Reply(cut=WINDOW+17), Reply(status=code), dest=self.root/str(code))
            self.assertEqual((self.root/str(code)).read_bytes(), DATA[:WINDOW])

    def test_bad_response(self):
        for key, value in (('Content-Length', '2'), ('Content-Encoding', 'gzip'),
                           ('Content-Range', 'bytes 0-1/3'), ('url', 'http://fixture.invalid/')):
            reply = Reply()
            if key == 'url':
                reply.url = value
            else:
                reply.headers[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.g['_stream_bounds'](reply, 0, len(DATA)-1, len(DATA))
        with self.assertRaises(ValueError):
            self.fetch(Reply(status=403), Reply(data=b'wrong range'))
        self.assertEqual(self.dest.stat().st_size, 0)

    def test_digest_mismatch(self):
        with self.assertRaisesRegex(ValueError, 'digest mismatch'):
            self.fetch(Reply(), expected='0'*64)
        self.assertFalse(any(stage == 'stream_shard' for stage, _ in self.events))

    def test_transient_retry_redaction_and_stall_limit(self):
        self.fetch(TimeoutError('private=hidden'), Reply(status=503), Reply())
        self.assertEqual(len(self.calls), 3)
        self.calls.clear()
        with self.assertRaises(OSError) as err:
            self.fetch(*(TimeoutError('private=hidden') for _ in range(20)), dest=self.root/'stalled')
        self.assertLess(len(self.calls), 20)
        self.assertNotIn('hidden', str(self.events)+str(err.exception))

    def test_cancel_and_deadline(self):
        cancelled = threading.Event()
        cancelled.set()
        with self.assertRaises(InterruptedError):
            self.fetch(Reply(), cancelled=cancelled)
        self.assertFalse(self.dest.exists() and self.dest.stat().st_size)

        def expired(reserve):
            raise TimeoutError('budget exhausted')

        with patch.dict(self.g, budget=expired), self.assertRaises(TimeoutError):
            self.fetch(Reply(), dest=self.root/'expired')

    def test_no_overwrite(self):
        target = self.root/'original'
        target.write_bytes(b'preserve')
        self.dest.symlink_to(target)
        with self.assertRaises(FileExistsError):
            self.fetch(Reply())
        self.assertEqual(target.read_bytes(), b'preserve')
        self.assertFalse(self.calls)

    def catalog(self):
        data = {f'weights/s{i}.gguf': DATA + bytes([i]) for i in range(3)}
        entries = [SimpleNamespace(rfilename=k, size=len(v), lfs=SimpleNamespace(sha256=sha(v)))
                   for k, v in data.items()]
        return entries, data

    def download(self, entries, data, root, host='https://huggingface.co/'):
        def get(url, **kw):
            self.calls.append((url, kw))
            return Reply(data[url.removeprefix(host)])

        def hub_url(repo_id, filename, revision):
            self.assertEqual((repo_id, revision), (self.g['repo'], self.g['rev']))
            return host + filename

        hub = SimpleNamespace(hf_hub_url=hub_url)
        requests = SimpleNamespace(Session=lambda: contextlib.nullcontext(SimpleNamespace(get=get)))
        with patch.dict(sys.modules, huggingface_hub=hub, requests=requests):
            self.g['stream_download'](entries, root)

    def test_three_private_shards(self):
        entries, data = self.catalog()
        root = self.root/'model'
        self.download(entries, data, root)
        self.assertEqual(root.stat().st_mode & 0o077, 0)
        self.assertEqual(set(self.g['r']['transfers']), set(data))
        self.assertEqual(len(self.calls), 3)
        for name, buf in data.items():
            self.assertEqual((root/name).read_bytes(), buf)
        self.assertEqual(sum(stage == 'stream_shard' for stage, _ in self.events), 3)

    def test_unsafe_paths_and_metadata(self):
        for idx, bad in enumerate(('../other.gguf', str(self.root/'outside'), '.', 'weights/s1.gguf',
                                   'bad_hash', 'missing_lfs', 'empty')):
            entries, data = self.catalog()
            if bad == 'bad_hash':
                entries[0].lfs.sha256 = 'not-a-digest'
            elif bad == 'missing_lfs':
                entries[0].lfs = None
            elif bad == 'empty':
                entries[0].size = 0
            else:
                entries[0].rfilename = bad
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.download(entries, data, self.root/str(idx))
        self.assertFalse(self.calls)
        self.assertFalse((self.root/'outside').exists())
        self.assertFalse((self.root/'other.gguf').exists())

    def test_unexpected_provider(self):
        entries, data = self.catalog()
        with self.assertRaises(ValueError):
            self.download(entries, data, self.root/'model', host='https://huggingface.co.invalid/')
        self.assertFalse(self.calls)


if __name__ == '__main__':
    unittest.main()
