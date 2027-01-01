"""Offline byte parity for the K16 generated b12966 gather using a sparse K37A."""
import hashlib
import os
from pathlib import Path
import shutil
import signal
import struct
import subprocess
import tempfile
import unittest

from k3local_reads_test import declarations
from k3mod_loader_test import SUPPORT, MAIN, STUB, fixture
from k15_prepare import payload
from k16_ple import patch,k16_ple_stats


class Gather(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ns=cls.ns=declarations(patch(payload()))
        tmp=tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        root=Path(tmp.name)
        src=Path(os.environ.get('K3_LLAMA_SRC',Path(__file__).resolve().parents[2]/'upstream'))
        name='ggml/src/ggml-cpu/ops.cpp'
        (root/name).parent.mkdir(parents=True)
        shutil.copyfile(src/name,root/name)
        assert ns['patch_zip'](root)==hashlib.sha256((root/name).read_bytes()).hexdigest()
        ops=(root/name).read_text()
        code=ops[ops.index('// Inserted in ggml-cpu/ops.cpp. K37A'):
                 ops.index('static void ggml_compute_forward_get_rows_f16(')]
        cls.marker=ns['mod_descriptor_bytes']()[192:372]
        fd=cls.fd=os.memfd_create('K16-fixture')
        cls.addClassCleanup(os.close,fd)
        buf,ref=fixture()
        struct.pack_into('<I',buf,16,320001536)
        os.pwrite(fd,buf,0)
        # Fill two colliding tags with distinct data, plus a page-split
        # row and the final addressable record in the production layout.
        slots={}
        for i in range(5000,350000):
            slot=((i*2654435761)&0xffffffff)>>14
            if slot in slots:
                break
            slots[slot]=i
        first=slots[slot]
        assert first!=i
        split=next(j for j in range(3500) if (792+26*j)%4096>4096-26)
        for k,pos in ((10,first),(15,i),(8,320001535)):
            os.pwrite(fd,buf[792+26*k:792+26*(k+1)],792+26*pos)
        ids=[0,1,2,3,2002,320001535,17,3500,first,i,first,i,split,0,split,320001535]
        expected=[0,1,2,3,2002,8,17,3500,10,15,10,15,split,0,split,8]
        cls.expected=b''.join(ref[640*j:640*(j+1)] for j in expected)
        main=MAIN.replace('src.data=ids;', 'src.type=GGML_TYPE_I32; out.type=GGML_TYPE_F32; src.data=ids;')
        main=main.replace('ids[8]={0,1,2,3,2002,320001535,17,3500}',
                          'ids[16]={'+','.join(map(str,ids))+'}')
        main=main.replace('8*160','16*160').replace('{8,1,1,1},{160,8,1,1}','{16,1,1,1},{160,16,1,1}')
        main=main.replace('mode==6?8:0','mode==6?16:0')
        main=main.replace('    std::vector<std::thread> pool;', '''    if (mode==7) {
        for(int iter=0;iter<128;++iter) {
            ggml_compute_params params={0,1};
            ggml_compute_forward_get_rows_q(&params,&out);
            std::fwrite(output,sizeof(output),1,stdout);
            std::memset(output,0,sizeof(output));
        }
        return 0;
    }
    std::vector<std::thread> pool;''')
        # Inject resource exhaustion only at the helper creation call site.
        code=code.replace('!pthread_create(&threads[helpers]',
            '!std::getenv("TEST_NO_THREADS") && !pthread_create(&threads[helpers]')
        cls.exe=root/'check'
        subprocess.run(['g++','-std=c++17','-pthread','-O2','-I'+str(src/'ggml/include'),
                        '-x','c++','-','-o',cls.exe],input=STUB+SUPPORT+code+main,text=True,
                       check=True,timeout=60)

    def invoke(self,mode=0,**kw):
        env=dict(os.environ,K35_ARCHIVE='/proc/self/fd/%d'%self.fd,K3RAM_FAST='0',K3_REUSE='3',
                 K16_PLE='1')
        env.update(kw)
        return subprocess.run([self.exe,str(mode)],env=env,input=self.marker,pass_fds=(self.fd,),
                              capture_output=True,timeout=15)

    def test_exact(self):
        for mode,count in ((0,1),(7,128)):
            run=self.invoke(mode)
            self.assertEqual(run.returncode,0,run.stderr[-400:])
            self.assertEqual(run.stdout,self.expected*count)
            logs=run.stderr.decode()
            stats=self.ns['k16_ple_stats'](logs)
            self.assertTrue(stats['verified'])
            self.assertEqual(stats['outer'],4 if mode==0 else 1)
            self.assertEqual(stats['rows'],count*16)
            self.assertEqual(stats['workers'],16)
            orig=self.ns['_k141_ple_stats'](logs)
            self.assertEqual(orig['bytes'],8<<20)
            self.assertEqual(orig['requests'],count*16)
            self.assertIn('K3MOD_ARCHIVE_ONLY',logs)
            self.assertEqual(self.invoke(mode,K16_PLE='0').stdout,run.stdout)

    def test_unavailable_threads(self):
        run=self.invoke(TEST_NO_THREADS='1')
        self.assertEqual(run.stdout,self.expected)
        stats=k16_ple_stats(run.stderr.decode())
        self.assertTrue(stats['verified'])
        self.assertEqual(stats['fallbacks'],1)
        self.assertFalse(stats['concurrent'])

    def test_ordinary_and_bad_inputs(self):
        run=self.invoke(6)
        self.assertEqual(run.stdout,struct.pack('<f',1.)*(160*16))
        self.assertNotIn(b'K16_PLE',run.stderr)
        for case in range(1,6):
            with self.subTest(case=case):
                self.assertEqual(self.invoke(case).returncode,-signal.SIGABRT)

    def test_bad_evidence(self):
        row='K16_PLE workers=16 batches=1 rows=16 parallel_rows=15 fallbacks=0 ns=100 peak=16 outer=4\n'
        self.assertTrue(k16_ple_stats(row)['concurrent'])
        for bad in ('',row+row,row.replace('15','17'),row.replace('peak=16','peak=20'),
                    row.replace('batches=1','batches=0')):
            self.assertFalse(k16_ple_stats(bad)['verified'])


if __name__=='__main__':
    unittest.main()
