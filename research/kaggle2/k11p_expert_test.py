"""No inference. Real packed dot kernels and four GGML workers on a toy dispatch."""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import k11_prepare
from k11p_expert import k11p_expert_patch, k11p_expert_detail, K11E_COLUMNS
import k3io_patch
import k3io_patch_test as fixture
from k3local_reads_test import declarations


# Stub only the file IO and the chosen route, preserving the dispatcher and
# reference-comparison oracle from the original protected-mapping harness.
STUB = r"""
#include <time.h>
#include <unistd.h>
static _Atomic uint64_t kl_calls,kl_bytes;
static uint64_t k3_hits,k3_misses,k3_reload,k3_reload_bytes,lean_used,lean_batches;
static int k3_kind[144];
static pthread_mutex_t lean_lock=PTHREAD_MUTEX_INITIALIZER;
static void lean_plan(int slot, const uint8_t active[512]);
static void lean_plan(int slot, const uint8_t active[512]) {
    if (active[0]) {
        ++lean_batches;
        pthread_mutex_lock(&lean_lock);
        usleep(20);
        atomic_fetch_add(&kl_calls,1);
        atomic_fetch_add(&kl_bytes,8192);
        ++k3_hits;
        k3_misses+=2;
        ++k3_reload;
        k3_reload_bytes+=4096;
        ++lean_used;
        pthread_mutex_unlock(&lean_lock);
    }
    // Only exact, fulfilled demands
}
"""


TICK = r"""
        if (cached) {
            assert(k11e[1]>=k11e[12] && k11e[12]>0);
            assert(k11e[3]>=k11e[13]+k11e_scale_wait && k11e[4]>0);
            assert((k11e_scale_wait>0)==(mode==4));
            assert(k11e[5]==1 && k11e[6]==8192);
            assert(k11e[7]==1 && k11e[8]==4096);
            assert(k11e[9]==1 && k11e[10]==2 && k11e[11]==1 && k11e[15]==1);
            uint64_t elapsed=k11e_now()-begin;
            uint64_t sum=k11e[0]+k11e[1]+k11e[2]+k11e[3]+k11e[4]+k11e[14];
            assert(sum>0 && sum<=elapsed);
        } else {
            for (int i=0;i<K11E_COUNT;++i) assert(k11e[i]==0);
        }
        k11e_detail();
        memset(k11e,0,sizeof(k11e));
"""


class Expert(unittest.TestCase):
    def test_generated_cpu(self):
        src=Path(os.environ.get('K3_LLAMA_SRC',Path(__file__).resolve().parents[2]/'upstream'))
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for f in ('ggml/src/ggml-cpu/ggml-cpu.c','ggml/src/ggml-cpu/arch/x86/quants.c',
                      'src/llama-model-loader.cpp'):
                (root/f).parent.mkdir(exist_ok=True,parents=True)
                shutil.copyfile(src/f,root/f)
            ns=declarations(k11_prepare.payload())
            ns['patch_moe37'](root)
            ns['pool_patch'](root)
            cpu=src/'ggml/src/ggml-cpu'
            flags=['-I'+str(d) for d in (src/'ggml/include',src/'ggml/src',cpu,cpu/'arch/x86')]
            path=root/'ggml/src/ggml-cpu/ggml-cpu.c'
            barriers=path.read_text().count('ggml_barrier(')
            self.assertEqual(k11p_expert_patch(root),hashlib.sha256(path.read_bytes()).hexdigest())
            self.assertEqual(path.read_text().count('ggml_barrier('),barriers)
            with self.assertRaises(ValueError):
                k11p_expert_patch(root)
            subprocess.run(['gcc','-D_GNU_SOURCE','-mavx2','-mf16c','-mfma','-pthread','-c',
                            *flags,path,'-o',root/'ggml-cpu.o'],check=True,timeout=60)

    def test_projection_clock_and_parity(self):
        src=Path(os.environ.get('K3_LLAMA_SRC',Path(__file__).resolve().parents[2]/'upstream'))
        hooks=STUB+fixture.HOOKS.replace('    ++ready;', '''
    uint8_t active[512]={1};
    lean_plan(slot,active);
    k3_kind[slot]=w.type==GGML_TYPE_Q2_0 ? 1 : w.type==GGML_TYPE_IQ2_XXS ? 2 : 3;
    ++ready;''')
        # Exercise both the optional scale barrier and the ordinary path.
        driver=fixture.DRIVER.replace('barriers==(cached ? 2 : 1)',
            'barriers==(cached ? 2 : 1)+(y.src[3]!=NULL)')
        driver=driver.replace('        pthread_t threads[NTH];','''
        float identity=1.0f;
        struct ggml_tensor scale={.type=GGML_TYPE_F32,.ne={1,1,1,1},.nb={4,4,4,4},.data=&identity};
        y.src[3]=mode==4 ? &scale : NULL;
        uint64_t begin=k11e_now();
        pthread_t threads[NTH];''')
        driver=driver.replace('        assert(reports==cached);',TICK+'\n        assert(reports==cached);')
        apply=k3io_patch.patch_moe37
        def inject(folder):
            apply(folder)
            return k11p_expert_patch(folder)
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ,K3_LLAMA_SRC=str(src),K11_DIR=tmp), \
                patch.multiple(fixture,HOOKS=hooks,DRIVER=driver), patch.object(k3io_patch,'patch_moe37',inject):
            fixture.Dispatch.test_protected_mapping(self)
            root=Path(tmp)
            selected=[True]*30
            report=k11p_expert_detail(root,selected,False)
            self.assertEqual(report['columns'],list(K11E_COLUMNS))
            self.assertEqual(report['layers'][2][0],12)
            self.assertEqual(report['layers'][2][5:],[12*4096,12,24])
            self.assertTrue(all(row[0]==4 for row in report['formats'].values()))
            self.assertEqual(k11p_expert_detail(root,[True]*5+[False]*25,False)['layers'][2][0],2)
            with self.assertRaises(ValueError):
                k11p_expert_detail(root,selected[:-1])
            name=root/'k11detail.bin'
            bits=bytearray(name.read_bytes())
            bits[0]^=1
            name.write_bytes(bits)
            with self.assertRaises(ValueError):
                k11p_expert_detail(root,selected)
            bits[0]^=1
            name.write_bytes(bits)
            self.assertEqual(k11p_expert_detail(root,selected),report)
            self.assertFalse(name.exists())


if __name__=='__main__':
    unittest.main()
