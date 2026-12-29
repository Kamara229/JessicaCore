"""Losslessly regroup two pinned GGUF parts into core and expert parts.

This code is inserted after K3-STREAM's direct I/O helpers. The caller
verifies both source hashes and supplies the PLE descriptor separately.
"""
import contextlib
import hashlib
import math
import os
from pathlib import Path
import stat
import struct
from collections import Counter


_MOD_SOURCE_BYTES = (10_946_618, 37_568_095_648)
# count, parameters, bytes
_MOD_GROUPS = ((1079, 4_947_698_560, 4_170_872_320), (144, 120_795_955_200, 33_397_145_600))
_MOD_EXPERT_TYPES = dict(Q2_0=48, IQ2_XXS=71, IQ2_S=25)


def _mod_index(path, number, GGUFReader):
    """Copy only metadata and primitive descriptors, never tensor data or memmaps."""
    reader = GGUFReader(str(path))
    total = 1 + sum(x[0] for x in _MOD_GROUPS)
    for key, expected in (('split.no', number), ('split.count', 3), ('split.tensors.count', total)):
        if key not in reader.fields or reader.fields[key].contents() != expected:
            raise ValueError('invalid split metadata: '+key)
    if number == 0 and reader.fields['general.architecture'].contents() != 'qwen4exp':
        raise ValueError('wrong model architecture')
    align = int(reader.alignment)
    if not 1 <= align <= 4096 or align & (align-1):
        raise ValueError('invalid tensor alignment')
    # The tokenizer-only source may have zero tensors and no end padding.
    # Get the end of the last KV field, not the aligned data_offset.
    last = next(reversed(reader.fields.values()))
    end = int(last.offset) + sum(int(part.nbytes) for part in last.parts)
    if not 24 <= end <= min(path.stat().st_size, 32 << 20):
        raise ValueError('invalid GGUF metadata size')
    prefix = reader.data[:end].tobytes()
    if struct.unpack_from('<4sIQ', prefix) != (b'GGUF', 3, len(reader.tensors)):
        raise ValueError('not a little-endian GGUF v3')
    if reader.tensors and end != int(reader.tensors[0].field.offset):
        raise ValueError('bad GGUF tensor directory offset')
    rows = []
    for t in reader.tensors:
        dims = tuple(map(int, t.shape))
        off, size = int(t.data_offset), int(t.n_bytes)
        if not (1 <= len(dims) <= 4 and min(dims) > 0 and size > 0 and
                off >= int(reader.data_offset) and off % align == 0 and off+size <= reader.data.nbytes):
            raise ValueError('invalid tensor range')
        rows.append((t.name, dims, int(t.tensor_type), t.tensor_type.name, off, size))
    rows.sort(key=lambda row:row[4])
    if any(a[4]+a[5] > b[4] for a,b in zip(rows, rows[1:])):
        raise ValueError('overlapping tensor data')
    return prefix, align, rows


def _mod_plan(prefix, align, tensors):
    # Preserve the original KV bytes verbatim, including their scalar types.
    base = bytearray(prefix)
    struct.pack_into('<Q', base, 8, len(tensors))
    header = bytearray(base)
    relative = 0
    for name, dims, dtype, _, _, n in tensors:
        raw = name.encode('utf-8')
        header.extend(struct.pack('<Q',len(raw)) + raw)
        header.extend(struct.pack('<I'+'Q'*len(dims)+'IQ', len(dims), *dims, dtype, relative))
        relative += n + (-n % align)
    header.extend(bytes(-len(header) % align))
    offset = len(header)
    output = []
    for name, dims, dtype, label, _, n in tensors:
        output.append((name, dims, dtype, label, offset, n))
        offset += n + (-n % align)
    return header, (bytes(base), align, output), offset


class _ModWriter:
    def __init__(self, stack, file, header, align):
        self.out = _PleFile(stack, file, True)
        self.align = align
        self.hash = hashlib.sha256()
        self.pos = 0
        self.append(header)

    def append(self, data):
        self.hash.update(data)
        self.pos = _ple_append(self.out, self.pos, data)

    def finish(self, size):
        if self.pos != size:
            raise ValueError('split output length mismatch')
        tail = size % _PLE_WINDOW
        if tail:
            self.out.transfer(size-tail, tail)
        os.fdatasync(self.out.file.fileno())
        if os.fstat(self.out.file.fileno()).st_size != size:
            raise ValueError('truncated module')


def _mod_route(source, index, writers):
    # One ordered scan. Direct reads are page aligned even if GGUF offsets
    # are not. Never copy inter-tensor padding from the source.
    if not index[2]:
        return
    with contextlib.ExitStack() as stack:
        file = stack.enter_context(source.open('rb', buffering=0))
        reader = _PleFile(stack, file, False)
        end = source.stat().st_size
        lo = hi = 0
        for name, _, _, _, pos, n in index[2]:
            out = writers[int('_exps.' in name)]
            remaining = n
            while remaining:
                if pos >= hi:
                    budget(60)
                    lo = pos - pos % _PLE_WINDOW
                    hi = min(end, lo+_PLE_WINDOW)
                    reader.transfer(lo, hi-lo)
                count = min(remaining, hi-pos)
                with memoryview(reader.buf)[pos-lo:pos-lo+count] as data:
                    out.append(data)
                pos += count
                remaining -= count
            out.append(bytes(-n % out.align))
        emit('mod_source_read', **reader.stats())


def split_modules(sources, outputs, GGUFReader):
    sources, outputs = tuple(map(Path, sources)), tuple(map(Path, outputs))
    if len(sources) != 2 or len(outputs) != 2:
        raise ValueError('expected two GGUF source and destination files')
    before = [path.lstat() for path in sources]
    if any(not stat.S_ISREG(info.st_mode) or info.st_size != expected
           for info, expected in zip(before, _MOD_SOURCE_BYTES)):
        raise ValueError('unexpected original GGUF sizes')
    indices = [_mod_index(path, i, GGUFReader) for i,path in enumerate(sources)]
    groups = [[], []]
    names = set()
    for _, _, rows in indices:
        for row in rows:
            name = row[0]
            if name in names or 'per_layer_token_embd' in name:
                raise ValueError('duplicated tensor or unexpected original PLE')
            names.add(name)
            groups[int('_exps.' in name)].append(row)
    for rows, spec in zip(groups, _MOD_GROUPS):
        if (len(rows), sum(math.prod(r[1]) for r in rows), sum(r[5] for r in rows)) != spec:
            raise ValueError('wrong GGUF tensor inventory')
    if Counter(r[3] for r in groups[1]) != _MOD_EXPERT_TYPES:
        raise ValueError('wrong expert types')
    plans = [_mod_plan(prefix, align, rows) for (prefix, align, _), rows in zip(indices, groups)]
    created = []
    try:
        with contextlib.ExitStack() as stack:
            writers = []
            for path, (header, (_, align, _), _) in zip(outputs, plans):
                file = stack.enter_context(path.open('xb', buffering=0))
                created.append((path, os.fstat(file.fileno())))
                writers.append(_ModWriter(stack, file, header, align))
            for source, index in zip(sources, indices):
                _mod_route(source, index, writers)
            for writer, (_, _, size) in zip(writers, plans):
                writer.finish(size)
        for source, old in zip(sources, before):
            new = source.lstat()
            if (not os.path.samestat(old, new) or old.st_size != new.st_size
                    or old.st_mtime_ns != new.st_mtime_ns or old.st_ctime_ns != new.st_ctime_ns):
                raise ValueError('GGUF changed during copy')
        result = []
        for i, ((path, inode), writer, (_, expected, size)) in enumerate(zip(created, writers, plans)):
            if not os.path.samestat(inode, path.lstat()) or _mod_index(path, i, GGUFReader) != expected:
                raise ValueError('GGUF module metadata or tensor directory mismatch')
            with path.open('rb', buffering=0) as file:
                digest = io_file_digest(file, 'sha256').hexdigest()
            if digest != writer.hash.hexdigest():
                raise ValueError('GGUF module readback mismatch')
            result.append(dict(name=path.name, bytes=size, sha256=digest))
            emit('mod_split', tensors=len(groups[i]), **result[-1], **writer.out.stats())
        return result
    except BaseException:
        for path, inode in created:
            if path.exists() and os.path.samestat(inode, path.lstat()):
                path.unlink()
        raise
