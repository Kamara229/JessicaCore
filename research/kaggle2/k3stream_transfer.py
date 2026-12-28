"""Private, bounded GGUF transport and independent on-disk checks."""
import concurrent.futures
import contextlib
import hashlib
import os
import re
import time
import threading
from pathlib import Path


def io_file_digest(f, algorithm):
    # The archive and shard paths are freshly created and owned by this run.
    # Reopen the exact inode for direct I/O. Use a separate window per worker.
    digest = hashlib.new(algorithm)
    size = os.fstat(f.fileno()).st_size
    with contextlib.ExitStack() as stack:
        reader = _PleFile(stack, f, False)
        for pos in range(0, size, _PLE_WINDOW):
            budget(60)
            count = min(size-pos, _PLE_WINDOW)
            reader.transfer(pos, count)
            with memoryview(reader.buf)[:count] as block:
                digest.update(block)
        if os.fstat(f.fileno()).st_size != size or reader.direct+reader.buffered != size:
            raise ValueError('short or changed file on digest pass')
        stats = dict(bytes=size, **reader.stats())
    r.setdefault('disk_checks', []).append(stats)
    emit('stream_readback', **stats)
    return digest


def _stream_bounds(reply, start, last, size):
    enc = reply.headers.get('Content-Encoding', 'identity').lower()
    if enc != 'identity' or not reply.url.startswith('https://'):
        raise ValueError('invalid GGUF transfer encoding or transport')
    if reply.status_code == 206:
        expected = f'bytes {start}-{last}/{size}'
        if reply.headers.get('Content-Range') != expected:
            raise ValueError('invalid GGUF byte range')
        end = last+1
    elif reply.status_code == 200 and start == 0 and 'Content-Range' not in reply.headers:
        # Some servers ignore the initial Range header and stream the whole file.
        end = size
    else:
        raise ValueError('unexpected GGUF response HTTP %d' % reply.status_code)
    length = reply.headers.get('Content-Length')
    if length is not None and int(length) != end-start:
        raise ValueError('invalid GGUF content length')
    return end


def _stream_fetch(get, url, dest, size, expected, cancelled=None):
    # Each worker consumes one immutable shard in order. No hub cache, chunk
    # store, second staging copy, unbounded queue, or token passed to the CDN.
    at = failures = requests_made = 0
    stalls = 0
    whole = False
    digest = hashlib.sha256()
    started = time.monotonic()
    with contextlib.ExitStack() as stack:
        f = stack.enter_context(dest.open('xb', buffering=0))
        writer = _PleFile(stack, f, True)
        while at < size:
            if cancelled is not None and cancelled.is_set():
                raise InterruptedError('another shard failed')
            budget(1800)
            origin = at
            last = min(size, at+(256 << 20))-1
            headers = {'Accept-Encoding':'identity', 'Range':f'bytes={at}-{last}'}
            if whole and at == 0:
                headers.pop("Range")
                last = size-1
            requests_made += 1
            issue = None
            try:
                reply = get(url, headers=headers, timeout=(15, 120), stream=True)
            except Exception as exc:
                # Exception strings can contain temporary CDN credentials.
                issue = type(exc).__name__
            if not issue:
                with reply:
                    if not whole and at == 0 and (reply.status_code in (400, 403, 416, 502) or
                            (reply.status_code == 206 and reply.headers.get('Content-Range') != f'bytes 0-{last}/{size}')):
                        whole = True
                        continue
                    if reply.status_code in (408, 429, 500, 502, 503, 504):
                        issue = 'HTTP%d' % reply.status_code
                    else:
                        end = _stream_bounds(reply, at, last, size)
                        while at < end:
                            budget(1800)
                            if cancelled is not None and cancelled.is_set():
                                raise InterruptedError('another shard failed')
                            count = min(end-at, _PLE_WINDOW)
                            try:
                                block = reply.raw.read(count)
                            except Exception as exc:
                                issue = type(exc).__name__
                                break
                            if len(block) != count:
                                issue = 'short_body'
                                break
                            digest.update(block)
                            writer.buf[:count] = block
                            del block
                            writer.transfer(at, count)
                            at += count
            if issue:
                failures += 1
                stalls = stalls+1 if origin == at else 0
                if stalls > 5 or failures > 18:
                    raise OSError('GGUF transfer failed: '+issue) from None
                emit('stream_retry', offset=at, reason=issue, attempt=failures)
                delay = min(60, 2**stalls)
                if cancelled is not None:
                    cancelled.wait(delay)
                else:
                    time.sleep(delay)
        os.fdatasync(f.fileno())
        if os.fstat(f.fileno()).st_size != size or digest.hexdigest() != expected:
            raise ValueError('GGUF stream digest mismatch')
        if writer.direct+writer.buffered != size:
            raise ValueError('GGUF write count mismatch')
        return dict(bytes=size, attempts=requests_made, retries=failures,
                    seconds=round(time.monotonic()-started, 3), **writer.stats())


def stream_download(entries, md):
    from huggingface_hub import hf_hub_url
    import requests
    md.mkdir(mode=0o700)
    if len(entries) != 3 or len(set(x.rfilename for x in entries)) != 3:
        raise ValueError('invalid shard list')
    for x in entries:
        path = Path(x.rfilename)
        if (not path.name or path.is_absolute() or '..' in path.parts or
                not x.lfs or not re.fullmatch('[0-9a-f]{64}', x.lfs.sha256) or x.size <= 0):
            raise ValueError('invalid shard metadata')
        (md/path).parent.mkdir(mode=0o700, parents=True, exist_ok=True)

    cancelled = threading.Event()

    def worker(x):
        url = hf_hub_url(repo_id=repo, filename=x.rfilename, revision=rev)
        if not url.startswith('https://huggingface.co/'):
            raise ValueError('unexpected repository endpoint')
        with requests.Session() as client:
            return _stream_fetch(client.get, url, md/x.rfilename, x.size, x.lfs.sha256, cancelled)

    r['transfers'] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as workers:
        jobs = {workers.submit(worker, x):x for x in entries}
        for future in concurrent.futures.as_completed(jobs):
            x = jobs[future]
            try:
                record = future.result()
            except Exception:
                cancelled.set()
                raise
            r['transfers'][x.rfilename] = record
            emit('stream_shard', path=x.rfilename, **record, cgroup=_io_group())
