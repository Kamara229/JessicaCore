"""Exercise the actual producer and consumer paths with overlapping reads."""
import os
from pathlib import Path
import tempfile
import subprocess
import unittest

from k3local_reads_test import fixture, declarations
from k141_reads_test import compile_test
from k15_prepare import payload
from k15_resident_test import BODY
import k16_pool


class Pool(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ns=declarations(k16_pool.patch(payload()))

    def test_exact(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            dispatch=self.ns['K3_DISPATCH'].split('// One CPU server per arm.')[0]
            (root/'assembled.inc').write_text(dispatch)
            body=BODY.replace('    kio_calls=144;', '''    int32_t all[512];
    for (int j=0;j<512;j++) all[j]=j;
    run(0,a,s0,all,32,16,6);
    run(1,b,s1,all,32,16,6);
    run(2,b,s1,all,32,16,6);
    for (int l=0;l<3;l++) {
        const struct kio_slot *q=kio_slots+l;
        for (int j=0;j<512;j++) if (q->cell_of[j]) {
            size_t stride=l?s1:s0;
            assert(!memcmp(q->arena+(q->cell_of[j]-1)*stride,(l?b:a)+j*stride,stride));
        }
    }
    assert(k16_dense<kio_resident && k16_bytes>=k16_dense);
    kio_calls=144;''')
            s=fixture().split('    int32_t hot[]')[0]+body
            s=s.replace('s0=2*page+94, s1=3*page-112','s0=2*page+512, s1=3*page-320')
            s=s.replace('assert(packed==c->arena+(c->cell_of[i]-1)*c->cell+skip);',
                     'assert(packed==c->arena+(c->cell_of[i]-1)*stride); (void)skip;')
            s=s.replace('static int force_short;', 'static int force_short; static off_t slow_offset;')
            s=s.replace('    return watch(pread(fd,buf,n,off));',
                        '    if (slow_offset && off>=slow_offset && !atomic_load(&k14_pressure)) usleep(30000);\n    return watch(pread(fd,buf,n,off));')
            s=s.replace(' && !atomic_load(&k14_pressure)) usleep',') usleep').replace(
                     '    atomic_store(&k14_pressure,1);','    slow_offset=0;\n    atomic_store(&k14_pressure,1);')
            s=s.replace('calls==read_calls && bytes==atomic_load(&kio_read_bytes)',
                        '(calls<=read_calls) && bytes==atomic_load(&kio_read_bytes)')
            compile_test(root,s)
            cache=root/'cache'
            cache.touch(mode=0o600)
            for i,workers in enumerate((16,32)):
                env=dict(os.environ,K3_LEAN_IO=str(workers),K13_CACHE=str(cache),
                         K141_MODE='direct',K141_ADMIT='0',K15_LOOKAHEAD='1',EXPECTED='1',K16_POOL='1')
                env.pop('SHORT_TEST',None)
                res=subprocess.run([root/'probe',root/f'run{i}.gguf',root/'memory.current','3','0'],
                                   env=env,capture_output=True,text=True,timeout=30)
                self.assertEqual(res.returncode,0,res.stderr)
                snap=self.ns['k16_pool_stats'](res.stderr)
                self.assertTrue(snap['verified'],res.stderr)
                self.assertGreater(snap['saved_payload_padding'],0)
                self.assertEqual(snap['workers'],workers)
                self.assertTrue(self.ns['k15_witness'](res.stderr)['verified'])

    def test_missing(self):
        self.assertFalse(self.ns['k16_pool_stats']('')['verified'])


if __name__=='__main__':
    unittest.main()
