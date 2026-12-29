"""Verify a prebuilt K37A before allowing Pool to start. No encoder or original PLE needed."""
import base64
import hashlib
import math
import os
from pathlib import Path
import stat
import struct


# Pinned to k37_dense, K3-STREAM run 52383378582, job 162029790570.
MOD_PLE_ROWS = 320_001_536
MOD_PLE_BYTES = 792 + 26 * MOD_PLE_ROWS
MOD_PLE_SHA256 = 'a4f89e182f93fdd5ef30309d7ab4e0ffb11238a0bebd0c44e3b34edd7e38b061'
MOD_BOOK_SHA256 = 'ae954c1cd30c468a72475706fbe289ace431a082523ee2624ffdaa7f4c0aae81'
MOD_SCALE_SHA256 = 'cae83d99c6c770e3447dc0911ec90927e56820f6c9cb942cdfcb0dcf40acbb7b'
MOD_K36_SHA256 = '050ac4313d70705a283d5ba831e17526b049d6401314826ca3cf8915a5e1bc69'


def _mod_ple_header(header, seed):
    if len(header) != 792 or header[:24] != struct.pack('<4s5I', b'K37A', 160, 4, 5, MOD_PLE_ROWS, 32):
        raise ValueError('invalid K37A header')
    if (seed.get('quality_passed') is not True or seed.get('archive_sha256') != MOD_K36_SHA256
            or seed.get('book_sha256') != MOD_BOOK_SHA256):
        raise ValueError('unexpected K36 seed')
    book = header[24:280]
    if (hashlib.sha256(book).hexdigest() != MOD_BOOK_SHA256
            or base64.b64decode(seed['book_b64'], validate=True) != book):
        raise ValueError('K37A codebook mismatch')
    values = struct.unpack_from('<384e', header, 24)
    levels = values[128:]
    if (not all(map(math.isfinite, values)) or levels[0] != 0
            or any(a > b for a, b in zip(levels, levels[1:]))):
        raise ValueError('invalid K37A table')
    if hashlib.sha256(header[280:]).hexdigest() != MOD_SCALE_SHA256:
        raise ValueError('K37A scale mismatch')


def verify_ple(archive, seed):
    """Validate the same inode used for the bounded disk digest in the notebook."""
    archive = Path(archive)
    def readonly(path, flags):
        return os.open(path, flags | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK)
    with open(archive, 'rb', buffering=0, opener=readonly) as f:
        before = os.fstat(f.fileno())
        if not stat.S_ISREG(before.st_mode) or before.st_size != MOD_PLE_BYTES:
            raise ValueError('invalid K37A file or size')
        _mod_ple_header(f.read(792), seed)
        f.seek(0)
        digest = io_file_digest(f, 'sha256').hexdigest()
        after = archive.lstat()
        if (not os.path.samestat(before, after) or before.st_size != after.st_size
                or before.st_mtime_ns != after.st_mtime_ns or before.st_ctime_ns != after.st_ctime_ns):
            raise ValueError('K37A changed during verification')
        if digest != MOD_PLE_SHA256:
            raise ValueError('K37A archive digest mismatch')
    # The K36 parent hash identifies provenance only. No K36 stream is reconstructed.
    return dict(format='K37A', rows=MOD_PLE_ROWS, row_bytes=26, header_bytes=792,
                bytes=before.st_size, sha256=digest, full=True, book_sha256=MOD_BOOK_SHA256,
                scale_sha256=MOD_SCALE_SHA256, k36_sha256=MOD_K36_SHA256, k36_recomputed=False,
                reference_run=52383378582)
