"""Offline checks for the generated storage paths. No remote requests or weights."""
import contextlib
import os
import unittest
from unittest.mock import Mock, patch

import k11p_native_test
import k12_pool_test
import k13_prepare
import k13_storage_test
import k14_storage
import k3local_test
from k3local_reads_test import declarations


class Storage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.code = k14_storage.patch(k13_prepare.payload())
        cls.ns = declarations(cls.code)

    def setUp(self):
        k3local_test.Local.setUp(self)
        self.ns.update(_k12_limit=Mock(),_k14_shm_ok=lambda n:False,
                       _STREAM_DIRS=(('tmp',str(self.root)),),
                       local_probe=lambda *a:[self.row()])
        self.ns['k13_pilot']=Mock(return_value=dict(selected=True,reason='hybrid'))

    row=k3local_test.Local.row

    def stage(self, stack, direct=True):
        self.ns['local_probe']=lambda *a:[self.row(direct)]
        return self.ns['local_stage'](stack,self.src,self.ple,self.doc)

    def test_local(self):
        k3local_test.Local.test_copy_and_mapping(self)
        probe=self.ns['r']['k14_storage']['probe']
        self.assertEqual(probe['bytes'],sum(x['bytes'] for x in probe['windows']))
        self.assertTrue(all('reread' in row for row in probe['windows']))
        self.assertFalse(probe['hybrid'])
        self.ns['k13_pilot'].assert_not_called()

    def test_hybrid_mapping(self):
        self.row=lambda direct:self.__class__.row(self,direct,cost=64<<20)
        k13_storage_test.Storage.test_selected_paths_and_sha(self)
        self.assertEqual(self.ns['r']['k14_storage']['strategy'],'hybrid')
        self.assertTrue(self.ns['r']['k14_storage']['probe']['hybrid'])

    @unittest.skipUnless(os.path.isdir('/dev/shm') and os.access('/dev/shm',os.W_OK),'no writable tmpfs')
    def test_shmem_core(self):
        self.ns['_k14_shm_ok']=lambda n:True
        self.ns['local_probe']=lambda *a:[self.row(cost=64<<20)]
        with contextlib.ExitStack() as stack:
            folder,archive,stamps=self.ns['local_stage'](stack,self.src,self.ple,self.doc)
            self.assertEqual(str(folder.parent),'/dev/shm')
            self.assertEqual(len(stamps),4)
            self.assertEqual(self.ns['r']['k14_storage']['dense'],'private_shmem')
            self.assertEqual(self.ns['r']['local_copy']['copied_bytes'],8192+384)
            self.ns.update(md=folder,archive=archive,document=self.doc)
            self.assertTrue(self.ns['mod_check_after']())
        self.assertFalse(folder.exists())
        self.assertTrue(archive.exists())

    def test_generated_hybrid_engine(self):
        source=self.code.replace('_k13_moe = None',"_k13_moe = Path('/input/offline.gguf')")
        with patch.object(k11p_native_test.k11_prepare,'payload',return_value=source):
            k11p_native_test.Native().test_generated_engine()

    def test_native_pressure_replay(self):
        values,report=k12_pool_test.replay(self.ns)
        self.assertEqual(report.count('K14_PRESSURE'),1)
        self.assertIn('shrinks=1 target=48',report)
        _,result=self.ns['k12_state'](report,{},dict(reload_bytes=sum(values[2:])))
        self.assertEqual(result['planned_cells_per_projection'],[48]*48)

    def test_bad_probe(self):
        self.ns['local_probe']=lambda *a:[self.row(cost=64<<20)]
        self.ns['k13_pilot']=Mock(return_value=dict(selected=False,reason='timeout'))
        with self.assertRaisesRegex(RuntimeError,'hybrid_timeout'),contextlib.ExitStack() as stack:
            self.ns['local_stage'](stack,self.src,self.ple,self.doc)
        self.assertIn('local_k14_stop',[x[0] for x in self.events])
        self.assertFalse(self.ns['r']['local_copy']['verified'])
        self.assertEqual(list(self.root.iterdir()),[self.src])

    def test_growth_discards_partial_replica(self):
        def force(rec,initial,end):
            if rec['name']==self.ns['MOD_NAMES'][1]:
                raise self.ns['_K14Switch']
        self.ns['_k14_window']=force
        with contextlib.ExitStack() as stack:
            local,_,_=self.stage(stack)
            self.assertEqual(self.ns['r']['local_copy']['strategy'],'hybrid')
            self.assertFalse((local/self.ns['MOD_NAMES'][1]).exists())
            self.assertTrue((self.src/self.ns['MOD_NAMES'][1]).exists())

    def test_pressure_latched(self):
        child=Mock()
        child.poll.return_value=None
        self.ns.update(ram_server=child,io_session={'phase':'baseline_startup'},
                       _io_group=lambda:dict(current=15_600_000_000,file=8_000_000_000))
        self.ns['_k14_observe']()
        self.ns['_k14_observe']()
        child.terminate.assert_called_once()
        self.ns['_io_group']=lambda:dict(current=1,file=1)
        with self.assertRaisesRegex(RuntimeError,'session_pressure'):
            self.ns['_k14_safe']('test')
        self.assertEqual(len([x for x in self.events if x[0]=='local_k14_stop']),1)

    def test_without_accounting(self):
        self.ns['_io_group']=lambda:dict(current=None,file=None)
        with self.assertRaisesRegex(RuntimeError,'missing_memory'):
            self.ns['_k14_safe']('test')

    def test_native_and_cache(self):
        # Compile the independent real block reader and verify the reduced
        # sample hits and byte identity. CPU engine compile runs in CI.
        self.ns['k13_pilot']=declarations(self.code)['k13_pilot']
        k13_storage_test.Storage.test_layout_and_native(self)

    def test_dispatch_latches(self):
        source=self.ns['K3_DISPATCH']
        self.assertIn('atomic_store(&k14_pressure,1)',source)
        self.assertIn('atomic_load(&k14_pressure) ? K12_MIN',source)
        self.assertNotIn("os.open(self.usage.parent/'memory.reclaim'",self.code)
        self.assertIn('k12_filter(slot,decode,active,order,n)',source)


if __name__=='__main__':
    unittest.main()
