"""Exercise K17's emitted b12966 decoder with K16's sparse archive harness."""
import os
import signal
import struct
import unittest
from unittest.mock import patch

import k16_ple_test as harness
from k16_prepare import payload
import k17_ple


class Lookup(harness.Gather):
    @classmethod
    def setUpClass(cls):
        # Add a fixture-only mode for all 8192 scale/centroid pairs.
        main=harness.MAIN.replace('    std::vector<std::thread> pool;', '''    if (mode==8) {
        for (int k=0;k<256;k+=16) {
            for (int j=0;j<16;j++) ids[j]=500000+k+j;
            ggml_compute_params params={0,1};
            ggml_compute_forward_get_rows_q(&params,&out);
            std::fwrite(output,sizeof(output),1,stdout);
        }
        return 0;
    }
    std::vector<std::thread> pool;''')
        def inject(p):
            s=k17_ple.patch(p)
            original='lut17->vector[s][i][j] = table[128+s]*table[4*i+j];'
            assert s.count(original)==1
            return s.replace(original,original+' if (std::getenv("TEST_CORRUPT")) '
                             'std::memset(lut17,0xff,sizeof(*lut17));')
        with patch.multiple(harness,patch=inject,payload=payload,MAIN=main):
            super().setUpClass()

    def invoke(self,mode=0,**kw):
        kw.setdefault('K17_PLE','1')
        return super().invoke(mode,**kw)

    def test_all_pairs(self):
        centres=struct.unpack('<128e',os.pread(self.fd,256,24))
        scales=struct.unpack('<256e',os.pread(self.fd,512,280))
        keys=[(i%32) for i in range(40)]
        word=sum(k<<(5*j) for j,k in enumerate(keys)).to_bytes(25,'little')
        data=b''.join(bytes([s])+word for s in range(256))
        os.pwrite(self.fd,data,792+500000*26)
        ref=b''.join(struct.pack('<160f',*(s*centres[k*4+j] for k in keys for j in range(4)))
                     for s in scales)
        self.assertIn(struct.pack('<I',0x80000000),ref[:640])
        for v in ('1','0','invalid'):
            run=self.invoke(8,K17_PLE=v)
            self.assertEqual(run.returncode,0,run.stderr[-500:])
            self.assertEqual(run.stdout,ref)
            on=v=='1'
            self.assertEqual(self.ns['k17_ple_stats'](run.stderr.decode()),
                dict(enabled=on,verified=on,rows=256 if on else 0,checked=32 if on else 0,
                     bytes=131072 if on else 0))

    def test_witness_and_refusal(self):
        for mode,kw,n in [(0,{},16),(7,{},2048),(0,dict(K16_PLE='0'),16),
                          (0,dict(TEST_NO_THREADS='1'),16)]:
            run=self.invoke(mode,**kw)
            self.assertEqual(run.returncode,0)
            self.assertEqual(run.stdout,self.expected*(n//16))
            self.assertEqual(k17_ple.k17_ple_stats(run.stderr.decode()),
                dict(enabled=True,verified=True,rows=n,checked=min(n,32),bytes=131072))
        bad=self.invoke(TEST_CORRUPT='1')
        self.assertEqual(bad.returncode,-signal.SIGABRT)
        self.assertIn(b'K17_PLE_MISMATCH',bad.stderr)
        row='K17_PLE rows=128 checked=32 bytes=131072\n'
        for logs in ('',row.replace('32','0'),row.replace('131072','1'),
                     row+'K17_PLE_MISMATCH',row+'K17_PLE rows=1 checked=1 bytes=131072'):
            self.assertFalse(self.ns['k17_ple_stats'](logs)['verified'])


if __name__=='__main__':
    unittest.main()
