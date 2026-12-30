"""Offline only. Bounded synthetic GGUFs exercise the actual native cache."""
import contextlib
import mmap
import os
import struct
import unittest
from unittest.mock import Mock, patch
import k11p_native_test
import k12_prepare
import k13_storage
import k3local_test
from k3local_reads_test import declarations


def fake_gguf(a,b):
    data = bytearray(struct.pack('<4sIQQ', b'GGUF',3,144,3))
    for key,val in ((b'split.no',1),(b'split.count',3),(b'split.tensors.count',700)):
        data += struct.pack('<Q',len(key))+key+struct.pack('<IH',2,val)
    off = 0
    for layer in range(48):
        for kind,q,width in (('down',42,72),('gate',16,66),('up',22,82) if layer<25 else ('up',16,66)):
            name = f'blk.{layer}.ffn_{kind}_exps.weight'.encode()
            data += struct.pack('<Q',len(name))+name+struct.pack('<IQQQIQ',3,a,b,512,q,off)
            off += a*b//256*width*512
    data += bytes(-len(data)%32)
    return data,len(data)+off


class Storage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.code=k13_storage.patch(k12_prepare.payload())
        cls.ns=declarations(cls.code)

    def setUp(self):
        k3local_test.Local.setUp(self)
        self.ns['_k12_limit']=Mock()

    row=k3local_test.Local.row
    def stage(self,stack,direct=True):
        self.ns.update(_STREAM_DIRS=(('tmp',str(self.root)),),local_probe=lambda *a:[self.row(direct)])
        return self.ns['local_stage'](stack,self.src,self.ple,self.doc)

    def test_fallback(self):
        with patch.dict(self.ns,k13_pilot=lambda *args:dict(selected=False)):
            k3local_test.Local.test_copy_and_mapping(self)
            self.assertEqual(self.ns['r']['local_copy']['copied_bytes'],self.doc['total_bytes'])

    def test_selected_paths_and_sha(self):
        with patch.dict(self.ns,k13_pilot=lambda *a:dict(selected=True)),contextlib.ExitStack() as stack:
            folder,archive,stamps=self.stage(stack)
            self.ns.update(md=folder,archive=archive,document=self.doc)
            items=self.doc['parts']+[self.doc['ple']]
            mapped=[self.ns['_k13_path'](folder,x['name']) for x in items[:3]]+[archive]
            self.assertEqual([p.parent for p in mapped],[folder,self.src,folder,self.src])
            self.assertEqual(self.ns['r']['local_copy']['copied_bytes'],8192+384)
            self.assertEqual(self.ns['_k12_limit'].register.call_count,2)
            self.assertFalse((folder/mapped[1].name).exists())
            for i,(path,x) in enumerate(zip(mapped,items)):
                self.ns['mod_check_file'](path,x)
                if i!=2:
                    with path.open('rb') as f:
                        stack.enter_context(mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ))
            self.assertTrue(all(self.ns['local_mappings'](os.getpid(),folder,archive,self.doc,stamps).values()))
            with (self.src/mapped[0].name).open('rb') as f,mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ):
                with self.assertRaisesRegex(ValueError,'mappings'):
                    self.ns['local_mappings'](os.getpid(),folder,archive,self.doc,stamps)
            self.assertTrue(self.ns['mod_check_after']())
            self.assertEqual([x['sha256'] for x in self.ns['r']['disk_checks']],[x['sha256'] for x in items]*2)
        self.assertFalse(folder.exists())
        self.assertTrue(archive.exists())

    def test_fail_closed(self):
        self.doc['parts'][1]['sha256']='0'*64
        with patch.dict(self.ns,k13_pilot=lambda *a:dict(selected=True)),contextlib.ExitStack() as stack:
            with self.assertRaisesRegex(ValueError,'SHA256'):
                self.stage(stack)
            self.assertFalse(self.ns['r']['local_copy']['verified'])

    def test_guard(self):
        choose=self.ns['k13_select']
        rows=[dict(phase=p,direct=True,ms_110mb=t,errors=0,hits=h)
              for p,t,h in [('source',140,0),('source_repeat',110,0),('cold',160,0),('repeat',70,143)]]
        rows.append(dict(phase='ple',ms=10))
        self.assertEqual(choose(rows,dict(current=100)),'hybrid')
        self.assertEqual(choose(rows,dict(current=7_000_000_000)),'headroom')
        rows[0]['direct']=False
        self.assertEqual(choose(rows,dict(current=100)),'no_direct_source')
        rows[0]['direct']=True
        rows[1]['ms_110mb']=40
        self.assertEqual(choose(rows,dict(current=100)),'no_speedup')
        rows[0]['ms_110mb']=270
        self.assertEqual(choose(rows,dict(current=100)),'slow_input')
        rows[2]['errors']=1
        self.assertEqual(choose(rows,dict(current=100)),'cache')
        self.assertEqual(choose([],dict(current=100)),'unsupported_or_incomplete')

    def test_layout_and_native(self):
        ns={'__name__':'offline'}
        exec(self.ns['K13_TRIAL'],ns)
        header,size=fake_gguf(2560,640)
        self.assertEqual(size-len(header),33397145600)
        rows=ns['trace'](header,size)
        self.assertEqual(len(rows),48)
        self.assertTrue(all(len(row)==6 for row in rows))
        header,size=fake_gguf(256,8)
        path=self.root/'tiny'
        path.write_bytes(header+os.urandom(size-len(header)))
        result=self.ns['k13_pilot'](self.root,path,self.ple)
        self.assertEqual([x['phase'] for x in result['trial']],['source','source_repeat','cold','repeat','ple'],result)
        source,warm,cold,repeat,ple=result['trial']
        self.assertEqual(source['source_bytes'],cold['source_bytes'])
        self.assertEqual(repeat['source_bytes']+repeat['cache_bytes'],source['source_bytes'])
        self.assertGreater(repeat['hits'],0)
        self.assertLessEqual(result['allocated'],result['cap_bytes'])
        self.assertEqual((self.root/'.k13-cache').exists(),result['selected'])
        self.assertNotIn(str(self.root),repr(self.events))

    def test_timeout(self):
        import subprocess
        with patch('subprocess.run',side_effect=[None,subprocess.TimeoutExpired('offline',90)]):
            result=self.ns['k13_pilot'](self.root,self.src,self.ple)
        self.assertFalse(result['selected'])
        self.assertFalse((self.root/'.k13-cache').exists())
        self.assertEqual(result['reason'],'timeout')

    def test_engine(self):
        src=self.code.replace('_k13_moe = None',"_k13_moe = Path('/input/offline.gguf')")
        with patch.object(k11p_native_test.k11_prepare,'payload',return_value=src):
            k11p_native_test.Native().test_generated_engine()


if __name__=='__main__':
    unittest.main()
