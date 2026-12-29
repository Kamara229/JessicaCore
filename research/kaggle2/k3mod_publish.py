"""Stream verified modules into a new, owner-only Kaggle dataset.

The runner owns all SDK credentials, finalization tokens, and metadata checks.
The notebook only gets a short-lived GCS session URL for one exact object.
"""
import ast
import inspect
import json
import re
import time


def _mod_record(name, size, sha):
    import re
    if (not isinstance(name, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,190}', name)
            or type(size) is not int or size <= 0 or not isinstance(sha, str)
            or not re.fullmatch('[a-f0-9]{64}', sha)):
        raise ValueError('invalid module identity')
    return name, size, sha


def _mod_destination(url):
    from urllib.parse import urlsplit
    if not isinstance(url, str) or not url.isascii() or any(ord(c) <= 32 or c == '\\' for c in url):
        return False
    parsed = urlsplit(url)
    host = parsed.hostname or ''
    return (parsed.scheme == 'https' and not parsed.fragment and parsed.username is None
            and parsed.password is None and parsed.port in (None, 443)
            and (host == 'storage.googleapis.com' or host.endswith('.storage.googleapis.com')
                 or (host == 'www.googleapis.com' and parsed.path.startswith('/upload/storage/')))
            and bool(parsed.path and parsed.query))


def _mod_put(session, url, block, start, size):
    """Finish a single window, probing the committed offset on transient failure."""
    import re
    import time
    end = start + len(block)
    at = start
    probe = False
    for attempt in range(12):
        if attempt:
            time.sleep(min(15, 2 ** (attempt - 1)))
        body = b'' if probe else block[at-start:]
        bounds = 'bytes */%d' % size if probe else 'bytes %d-%d/%d' % (at, end-1, size)
        headers = {'Content-Length': str(len(body)), 'Content-Range': bounds}
        try:
            # No redirects, inherited HTTP auth or unbounded response bodies.
            with session.put(url, data=body, headers=headers, stream=True, allow_redirects=False,
                             timeout=(15, 120), auth=lambda req:req) as response:
                status = response.status_code
                recorded = response.headers.get('Range')
        except Exception:
            probe = True
            continue
        if status in (200, 201):
            return 0 if end == size else -1
        if status in (408, 429, 500, 502, 503, 504):
            probe = True
            continue
        if status != 308:
            return status
        match = re.fullmatch(r'bytes=0-(\d+)', recorded or '')
        if recorded is not None and not match:
            return -1
        saved = int(match.group(1))+1 if match else 0
        if not at <= saved <= end:
            return -1
        if saved == end and end < size:
            return 0
        at = saved
        probe = at == size
    return -2


def mod_upload(name, url, size, sha):
    """Send one file with bounded, aligned direct reads and a strict digest."""
    import contextlib
    import errno
    import hashlib
    import mmap
    import os
    import stat
    import time
    import requests
    try:
        _mod_record(name, size, sha)
        if not _mod_destination(url):
            return dict(ok=False, reason='destination')
        with contextlib.ExitStack() as stack:
            fd = os.open(mod_dir / name, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK)
            stack.callback(os.close, fd)
            before = os.fstat(fd)
            if not stat.S_ISREG(before.st_mode) or before.st_size != size:
                return dict(ok=False, reason='size')
            direct = None
            if hasattr(os, 'O_DIRECT') and hasattr(os, 'preadv'):
                try:
                    direct = os.open('/proc/self/fd/%d' % fd, os.O_RDONLY | os.O_DIRECT | os.O_CLOEXEC)
                except OSError:
                    pass
                else:
                    stack.callback(os.close, direct)
                    if not os.path.samestat(before, os.fstat(direct)):
                        return dict(ok=False, reason='inode')
            session = stack.enter_context(requests.Session())
            window = 32 << 20
            buf = stack.enter_context(mmap.mmap(-1, window))
            digest = hashlib.sha256()
            stamp = time.monotonic()
            buffered = 0
            for start in range(0, size, window):
                count = min(window, size-start)
                got = 0
                if direct is not None:
                    limit = (count+mmap.PAGESIZE-1)//mmap.PAGESIZE*mmap.PAGESIZE
                    try:
                        with memoryview(buf)[:limit] as dest:
                            got = os.preadv(direct, [dest], start)
                    except OSError as exc:
                        if exc.errno not in (errno.EINVAL, errno.EOPNOTSUPP, errno.ENOSYS, errno.EPERM):
                            raise
                    if got != count:
                        direct = None
                if direct is None:
                    block = os.pread(fd, count, start)
                    buffered += len(block)
                    try:
                        os.posix_fadvise(fd, start, count, os.POSIX_FADV_DONTNEED)
                    except (OSError, AttributeError):
                        pass
                else:
                    block = buf[:got]
                if len(block) != count:
                    return dict(ok=False, reason='short')
                digest.update(block)
                if start+count == size and digest.hexdigest() != sha:
                    return dict(ok=False, reason='digest')
                status = _mod_put(session, url, block, start, size)
                del block
                if status:
                    return dict(ok=False, reason='put', status=status)
                if time.monotonic()-stamp >= 60 and 'emit' in globals():
                    emit('mod_upload_progress', name=name, bytes=start+count, total=size)
                    stamp = time.monotonic()
            after = os.stat(mod_dir / name, follow_symlinks=False)
            if (not os.path.samestat(before, after) or before.st_mtime_ns != after.st_mtime_ns
                    or before.st_ctime_ns != after.st_ctime_ns or after.st_size != size):
                return dict(ok=False, reason='changed')
        return dict(ok=True, bytes=size, sha256=digest.hexdigest(), buffered=buffered)
    except Exception as exc:
        # Exception strings, HTTP bodies and headers can contain bearer URLs.
        return dict(ok=False, reason=type(exc).__name__)


def upload_source():
    return '\n'.join(inspect.getsource(fn) for fn in (_mod_record, _mod_destination, _mod_put, mod_upload))


class _Grant:
    __slots__ = ('identity', 'token')

    def __init__(self, identity, token):
        self.identity = identity
        self.token = token


def _identity(record):
    return _mod_record(record['name'], record['bytes'], record['sha256'])


def probe_upload(api, execute, record):
    """Stage a real module, including the small descriptor used for early validation."""
    from kagglesdk.blobs.types.blob_api_service import ApiStartBlobUploadRequest, ApiBlobType
    name, size, sha = identity = _identity(record)
    request = ApiStartBlobUploadRequest()
    request.type = ApiBlobType.DATASET
    request.name = name
    request.content_length = size
    request.last_modified_epoch_seconds = int(time.time())
    try:
        with api.build_kaggle_client() as client:
            staged = client.blobs.blob_api_client.start_blob_upload(request)
        if not staged.token or not _mod_destination(staged.create_url):
            raise ValueError('bad grant')
    except Exception as exc:
        raise RuntimeError('MODULE_GRANT_'+type(exc).__name__) from None
    # The private transport sets store_history=False and never logs code.
    # Keep the signed URL out of the notebook's global namespace.
    try:
        code = 'import json\n_mod_result = mod_upload(%r,%r,%d,%r)' % (name, staged.create_url, size, sha)
        answer = execute(code, 'json.dumps(_mod_result)', 5400 if size >= 1 << 30 else 360)
        result = json.loads(ast.literal_eval(answer))
    except Exception as exc:
        raise RuntimeError('MODULE_TRANSFER_'+type(exc).__name__) from None
    if result.get('ok') is not True or (result.get('bytes'), result.get('sha256')) != (size, sha):
        status = result.get('status')
        reason = result.get('reason')
        raise RuntimeError('MODULE_TRANSFER_FAILED_%s_%s' % (
            reason if reason in ('destination','digest','short','put','changed','size','inode') else 'unknown',
            status if type(status) is int else 0))
    print('K3MOD_STAGED', name, size, flush=True)
    return _Grant(identity, staged.token)


def _private(api, client, owner, slug):
    from kagglesdk.datasets.types.dataset_api_service import ApiGetDatasetMetadataRequest
    request = ApiGetDatasetMetadataRequest()
    request.owner_slug = owner
    request.dataset_slug = slug
    response = client.datasets.dataset_api_client.get_dataset_metadata(request)
    info = response.info if not response.error_message else None
    if getattr(info, 'dataset_slug', '') not in ('', slug):
        raise ValueError('unexpected dataset slug')
    private = getattr(info, 'is_private', None)
    if private is False:
        raise ValueError('missing private metadata')
    # An exact, owned match provides secondary confirmation when the list
    # index has caught up. Never infer privacy from the owner filter alone.
    try:
        found = [item for item in (api.dataset_list(mine=True, search=slug) or [])
                 if item and item.ref.lower() == (owner+'/'+slug).lower()]
    except Exception:
        found = []
    if found:
        if len(found) != 1 or found[0].is_private is not True:
            raise ValueError('private dataset listing mismatch')
        return True
    return private is True


def _confirm(api, owner, slug, expected, timeout=3000, pulse=None):
    handle = owner+'/'+slug
    until = time.monotonic()+timeout
    while time.monotonic() < until:
        try:
            state = api.dataset_status(handle).lower()
            if state in ('error','failed','failure','deleted'):
                raise ValueError('dataset processing failed')
            if state == 'ready':
                with api.build_kaggle_client() as client:
                    private = _private(api, client, owner, slug)
                listing = api.dataset_list_files(handle, page_size=50)
                sizes = {x.name:int(x.total_bytes) for x in listing.files}
                if (private and not listing.error_message and not listing.next_page_token and sizes == expected
                        and len(listing.files) == len(sizes)):
                    return dict(verified=True, slug=slug, private=True, files=sizes, bytes=sum(sizes.values()))
        except ValueError:
            raise
        except Exception as exc:
            status=getattr(getattr(exc,'response',None),'status_code',None)
            if status == 401:
                raise RuntimeError('MODULE_STORE_ACCESS') from None
            print('K3MOD_STORAGE_STATUS',type(exc).__name__,status,flush=True)
        print('K3MOD_AWAIT_PRIVATE_FILES', flush=True)
        # Storage processing can take minutes. Drain the Jupyter connection
        # between polls while the original workspace still needs cleanup.
        for _ in range(3):
            if time.monotonic() >= until:
                break
            time.sleep(min(15, max(0, until-time.monotonic())))
            if pulse is not None:
                pulse()
    raise TimeoutError('MODULE_METADATA_UNCONFIRMED')


def publish(api, owner, execute, files, slug, probe=None):
    """Create once. No update, version, public fallback or overwrite."""
    from kagglesdk.datasets.types.dataset_api_service import ApiCreateDatasetRequest, ApiDatasetNewFile
    if not re.fullmatch('[a-z0-9][a-z0-9-]{4,48}[a-z0-9]', slug):
        raise ValueError('invalid dataset slug')
    identities = [_identity(f) for f in files]
    expected = {name:size for name,size,sha in identities}
    if not files or len(expected) != len(files) or len(files)>50:
        raise ValueError('invalid file set')
    if probe is not None and (not isinstance(probe, _Grant) or probe.identity not in identities):
        raise ValueError('probe is not in module manifest')
    entries = []
    for f, identity in zip(files, identities):
        grant = probe if probe is not None and probe.identity == identity else probe_upload(api, execute, f)
        item = ApiDatasetNewFile()
        item.token = grant.token
        entries.append(item)
    request = ApiCreateDatasetRequest()
    request.owner_slug = owner
    request.slug = slug
    request.title = slug
    request.files = entries
    request.is_private = True
    try:
        with api.build_kaggle_client() as client:
            response = client.datasets.dataset_api_client.create_dataset(request)
    except Exception as exc:
        raise RuntimeError('MODULE_CREATE_'+type(exc).__name__) from None
    if response.error or response.status.lower() != 'ok':
        raise RuntimeError('MODULE_CREATE_REJECTED')
    # Respect a canonical slug returned by Kaggle instead of guessing the URL.
    from urllib.parse import urlsplit
    returned=getattr(response,'ref','') or ''
    url=urlsplit(getattr(response,'url','') or '')
    if url.hostname in ('kaggle.com','www.kaggle.com') and url.path.startswith('/datasets/'):
        returned=url.path[len('/datasets/'):].strip('/')
    if returned and '/' in returned:
        account,canonical=returned.split('/',1)
        if account.lower()!=owner.lower() or not re.fullmatch(r'[a-zA-Z0-9_-]{2,80}',canonical):
            raise RuntimeError('MODULE_OWNER_MISMATCH')
        slug=canonical
    print('K3MOD_PRIVATE_CREATED', slug, flush=True)
    def heartbeat():
        if execute('', '2+2', 15) != '4':
            raise RuntimeError('MODULE_CONTROL_DISCONNECTED')
    return _confirm(api, owner, slug, expected, pulse=heartbeat)
