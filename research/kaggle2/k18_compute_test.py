"""Check protected GGML expert mappings and both native IQ2 oracles."""
import json
import os
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch

import k3io_patch
import k3io_patch_test as fixture
from k37prepare import replace
from k13_kernel_test import SRC
from k3local_reads_test import declarations
import k17_prepare
import k18_compute


class Compute(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p=k18_compute.patch(k17_prepare.payload())
        cls.ns=declarations(cls.p)

    def test_stats(self):
        lines='K18_COMPUTE 1 1 10 9 10 20 30 40\nK18_COMPUTE 2 2 10 8 7 6 5 4\n'
        read=self.ns['k18_compute_stats']
        check=self.ns['k18_compute_check']
        info=read(lines)
        self.assertTrue(check(json.loads(json.dumps(info))))
        self.assertFalse(info['complete'])
        with self.assertRaises(ValueError):
            check(info,full=True)
        skipped=''.join(f'K18_DISTINCT {slot} {1 if j<71 else 2} 10\n'
                        for j,slot in enumerate(i for i in range(144) if i%3))
        empty=read(skipped)
        self.assertTrue(check(empty,full=True))
        self.assertEqual(empty['unmatched'],96)
        self.assertFalse(empty['verified'] or empty['complete'])
        with self.assertRaises(ValueError):
            read(lines+skipped)
        self.assertEqual(info['outputs'],320)
        self.assertEqual(info['by_format']['IQ2_XXS']['coefficients'],9*16*2560)
        self.assertEqual(info['by_format']['IQ2_S']['direct_ns'],12)
        self.assertEqual(info['by_format']['IQ2_S']['wins'],2)
        for data in (lines*2,lines[:-1],lines.replace('1 1 10','0 1 10'),
                     lines.replace('10 8','10 1000000'),lines.replace('6 5 4','6 0 4')):
            with self.assertRaises(ValueError):
                read(data)
        for data in (dict(info,outputs=100),dict(info,slots=4),dict(info,complete=True),
                     read(''),read(lines.split('\n')[0]+'\n')):
            with self.assertRaises(ValueError):
                check(data)
        fake=[[i,1 if k<71 else 2,10,100,2,3,2,3] for k,i in enumerate(i for i in range(144) if i%3)]
        stats=self.ns['k18_compute_summary'](fake)
        self.assertTrue(stats['complete'] and check(stats))

    def test_peers(self):
        # Exercise both extreme signed activations and a fully shared peer.
        # A protected backing mapping ensures the probe reads cached rows only.
        fn=self.ns['patch_moe37']
        support=replace(fixture.SUPPORT,'K=1024','K=2560')
        driver=replace(fixture.DRIVER,'for(int i=0;i<3;i++){check(types[i],1);check(types[i],TOKENS);}',
                      'check(types[atoi(getenv("K18_KIND"))],5); check(types[atoi(getenv("K18_KIND"))],1);')
        driver=replace(driver,'    memcpy(mapped,source,bytes);',r"""
    for (size_t b=0;b<tokens*xr;b+=xb) {
        block_q8_K *z=(block_q8_K *)(act+b);
        for (int j=0;j<256;++j) z->qs[j]=(int8_t)(j%7==0 ? -128 : j%11==0 ? 127 : rand()%256-128);
    }
    if (getenv("K18_IDENTICAL")) memcpy(source+wr*M*5,source+wr*M*3,wr*M);
    memcpy(mapped,source,bytes);""")
        driver=replace(driver,'assert(lookups==(cached ? NTH*(tokens==1 ? 2 : 3) : 0));',
            'assert(lookups==(cached ? NTH*(tokens==1 ? 2 : 3) : 0)+2*(mode==3 && tokens==1 && atoi(getenv("K18_COMPUTE"))==1));')
        driver=replace(driver,'    free(scratch); free(act);',r"""
    if (tokens==1 && atoi(getenv("K18_COMPUTE"))==1) {
        const uint8_t *slice[10];
        for (int j=0;j<10;j++) slice[j]=source+16*j*wr;
        assert(k18_live_probe(8,wt,10,slice,wr,act));
    }
    free(scratch); free(act);""")
        observed=[]
        run=subprocess.run
        def record(args,**kwargs):
            if Path(args[0]).name!='test':
                return run(args,**kwargs)
            for kind in (1,2):
                for trial in (0,1,2):
                    env=dict(os.environ,K18_COMPUTE=str(int(trial>0)),K18_KIND=str(kind))
                    if trial==2:
                        env['K18_IDENTICAL']='1'
                    result=run(args,stderr=subprocess.PIPE,text=True,env=env,**kwargs)
                    info=self.ns['k18_compute_stats'](result.stderr)
                    self.assertEqual(info['enabled'],trial>0)
                    if trial:
                        self.assertEqual(info['outputs'],192)
                        v=info['by_format'][('IQ2_XXS','IQ2_S')[kind-1]]
                        self.assertEqual(info['records'][0][3]==0,trial==2)
                        self.assertGreater(info['records'][1][3],0)
                        self.assertEqual(v['reused_blocks'],1600)
                    observed.append(info)
            return result
        with patch.dict(os.environ,K3_LLAMA_SRC=str(SRC)), \
             patch.multiple(fixture,SUPPORT=support,DRIVER=driver), \
             patch.object(fixture.subprocess,'run',record), \
             patch.dict(fn.__globals__,K3_DISPATCH=fixture.HOOKS), \
             patch.object(k3io_patch,'patch_moe37',fn):
            fixture.Dispatch.test_protected_mapping(self)
        self.assertEqual(len(observed),6)


if __name__=='__main__':
    unittest.main()
