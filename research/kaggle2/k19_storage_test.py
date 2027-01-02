"""Tiny model-free staging tests against the assembled K17 payload."""
import contextlib
import errno
import hashlib
import mmap
import os
from pathlib import Path
import stat
import tempfile
import time
from types import SimpleNamespace
import unittest

import k17_prepare
import k19_storage


class Storage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p = k19_storage.patch(k17_prepare.payload())
        cls.functions = '\n'.join(p[p.index('def '+a+'('):p.index('def '+b+'(')] for a,b in
            [('local_stamp','local_copy_file'),('_k141_groups','_k141_score'),
             ('_k16_queue_layers','_k16_queue_groups'),('_k19_written','local_mappings')])

    def setUp(self):
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.root = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        self.disk = dict(parent=str(self.root),direct=True,label='tmp',capacity=10**9,sync32=32<<20,cost=0)
        self.r = dict(k14_storage={},k141_placement={})
        self.files = []
        for name,n in zip(('dense','moe','desc','ple'),(4096,8192+2592,32,256)):
            data = os.urandom(n)
            (self.root/name).write_bytes(data)
            self.files.append(dict(name=name,bytes=n,sha256=hashlib.sha256(data).hexdigest()))
        self.doc = dict(parts=self.files[:3],ple=self.files[3],total_bytes=sum(v['bytes'] for v in self.files))
        self.ns = dict(globals(),r=self.r,MOD_NAMES=('dense','moe','desc'),_PLE_WINDOW=8<<20,
            _STREAM_PROBE_BYTES=64<<20,_K14Switch=type('Switch',(Exception,),{}),
            _k141_choices=lambda n:[],_k141_plan=lambda *_:(self.disk,self.disk),
            _k14_safe=lambda _:dict(current=5_000_000_000),_k14_shm_ok=lambda _:True,
            _k14_probe=lambda *_:dict(hybrid=False,direct_write=1,bytes=1),
            _k12_limit=SimpleNamespace(register=lambda *_:None),
            tempfile=SimpleNamespace(TemporaryDirectory=lambda prefix,dir:tempfile.TemporaryDirectory(
                prefix=prefix,dir=self.root if dir=='/dev/shm' else dir)),
            shutil=SimpleNamespace(disk_usage=lambda _:SimpleNamespace(free=10**10)),
            _io_group=lambda:{},_k12_mem=lambda:{},emit=lambda *a,**kw:None,stream_sample=lambda _:None,
            k13_source=self.digest,local_copy_file=self.copy,k13_pilot=self.pilot)
        exec(self.functions,self.ns)
        self.direct = self.ns['_k19_probe']
        self.ns['_k19_probe'] = self.timings

    def digest(self,path,rec,private19=False):
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),rec['sha256'])
        if path.name=='moe':
            self.bound = path
        return dict(rec,copied=False,source_sha256=rec['sha256'],
                    read=dict(direct_bytes=rec['bytes'],fallback=None))

    def pilot(self,disk,moe,ple):
        self.assertEqual(moe,self.bound)
        self.assertEqual(ple,self.root/'ple')
        return dict(selected=True,mode='direct',admit=0)

    def copy(self,src,dest,rec,direct,stride):
        dest.write_bytes(src.read_bytes())
        tail = rec['bytes']%4096
        return dict(rec,source_sha256=rec['sha256'],write=dict(
            direct_bytes=rec['bytes']-tail,buffered_bytes=tail,fallback=None))

    def timings(self,*args,tmp=7):
        rows = [dict(source_ns=10,tmp_ns=tmp,first='tmp' if i%2 else 'source',bytes=6*4096)
                for i in range(6)]
        return dict(rounds=rows,reads=36,bytes=36*4096,verified=True,tmp_ns=tmp*6,source_ns=60)

    def stage(self,reason):
        md,ple,stamps = self.ns['local_stage'](self.stack,self.root,self.root/'ple',self.doc)
        self.assertTrue(k19_storage.check_placement(self.r))
        self.assertEqual(self.r['placement19']['reason'],reason)
        self.assertEqual(ple,self.root/'ple')
        self.assertEqual(len(stamps),4)
        self.assertTrue((md/'desc').is_file())
        self.assertFalse((md/'moe').exists())
        if reason!='faster':
            self.assertEqual(self.bound,self.root/'moe')
            self.assertFalse(list(self.root.rglob('.k19-*')))

    def test_verified_split_and_cleanup(self):
        self.stage('faster')
        self.assertEqual(self.bound.parent.parent,self.ns['_k14_disk'])
        self.r['placement19']['probe']['source_ns'] += 1
        with self.assertRaises(ValueError):
            k19_storage.check_placement(self.r)
        self.stack.close()
        self.assertFalse(self.bound.exists())

    def test_reject_slow_disk(self):
        self.ns['_k19_probe'] = lambda *_:self.timings(tmp=10)
        self.stage('slower')

    def test_space_veto(self):
        self.disk['capacity'] = 1
        self.stage('space')
        self.assertFalse(self.r['placement19']['attempted'])

    def test_partial_disk_full(self):
        def copy(src,dest,*args):
            if src.name=='moe':
                dest.write_bytes(b'partial')
                raise OSError(errno.ENOSPC,'full')
            return self.copy(src,dest,*args)
        self.ns['local_copy_file'] = copy
        self.stage('space')
        self.assertTrue(self.r['placement19']['attempted'])

    def test_memory_switch(self):
        def copy(src,dest,*args):
            if src.name=='moe':
                dest.write_bytes(b'partial')
                raise self.ns['_K14Switch']()
            return self.copy(src,dest,*args)
        self.ns['local_copy_file'] = copy
        self.stage('growth')

    def test_shmem_race(self):
        def copy(src,dest,*args):
            if src.name=='dense' and dest.parent!=self.ns['_k14_disk']:
                dest.write_bytes(b'partial')
                raise OSError(errno.ENOSPC,'full')
            return self.copy(src,dest,*args)
        self.ns['local_copy_file'] = copy
        self.stage('dense_disk')

    def test_integrity_failure_is_fatal(self):
        def corrupt(*args):
            raise ValueError('bad digest')
        self.ns['_k19_probe'] = corrupt
        with self.assertRaisesRegex(ValueError,'bad digest'):
            self.stage('slower')
        self.assertFalse(list(self.root.rglob('.k19-*')))

    def test_direct_probe_and_digest(self):
        if not hasattr(os,'O_DIRECT'):
            self.skipTest('requires O_DIRECT')
        src,dest = self.root/'src',self.root/'dest'
        data = os.urandom(48*6*4096)
        src.write_bytes(data)
        dest.write_bytes(data)
        def row(start):
            return [(off,4096,hashlib.sha256(data[off:off+4096]).hexdigest())
                    for off in range(start,start+6*4096,4096)]
        layers = [row(i*6*4096) for i in range(48)]
        stamp = self.ns['local_stamp']
        self.ns['_k141_reference'] = (stamp(dest.stat()),layers)
        try:
            measured = self.direct(src,dest,stamp(src.stat()))
        except OSError as e:
            if e.errno in (errno.EINVAL,errno.EOPNOTSUPP):
                self.skipTest('filesystem lacks direct reads')
            raise
        self.assertEqual(measured['bytes'],36*4096)
        self.assertTrue(measured['verified'])
        src.write_bytes(bytes(len(data)))
        with self.assertRaisesRegex(ValueError,'direct sample mismatch'):
            self.direct(src,dest,stamp(src.stat()))


if __name__=='__main__':
    unittest.main()
