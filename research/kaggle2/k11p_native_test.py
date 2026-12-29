"""Synthetic graph clock checks and an integrated b12966 CPU compile, no model."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import k11_prepare
from k3local_reads_test import declarations
from k37prepare import read

SRC = Path(os.environ.get('K3_LLAMA_SRC', Path(__file__).resolve().parents[2]/'upstream'))

HARNESS = r"""
#include "ggml.h"
#include <assert.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

void ggml_abort(const char *file, int line, const char *fmt, ...) {
    fprintf(stderr,"%s:%d %s\n",file,line,fmt);
    abort();
}
#define K11E_COUNT 16
static uint64_t k11e[K11E_COUNT];
static int reports;
static void k11e_detail(void) { ++reports; }
#include "k11p_native.inc"

int main(void) {
    struct ggml_tensor weight={0}, ids={0}, node={0};
    ids.ne[1]=7;
    node.src[0]=&weight;
    node.src[2]=&ids;
    node.op=GGML_OP_MUL_MAT;
    strcpy(weight.name,"blk.4.ffn_gate_inp_shexp.weight");
    assert(k11p_category(&node)==K11P_SHARED);
    strcpy(weight.name,"blk.4.ffn_gate_inp.weight");
    assert(k11p_category(&node)==K11P_ROUTER);
    strcpy(weight.name,"blk.4.ple_key.weight");
    assert(k11p_category(&node)==K11P_PLE);
    strcpy(weight.name,"blk.4.attn_q.weight");
    assert(k11p_category(&node)==K11P_ATTN);
    strcpy(weight.name,"blk.4.ssm_beta.weight");
    assert(k11p_category(&node)==K11P_ATTN);
    weight.name[0]=0;
    node.op=GGML_OP_SOFT_MAX;
    strcpy(node.name,"ffn_moe_probs-1");
    assert(k11p_category(&node)==K11P_ROUTER);
    strcpy(node.name,"ffn_moe_out-1");
    assert(k11p_category(&node)==K11P_OTHER);
    node.name[0]=0;
    node.op=GGML_OP_GET_ROWS;
    node.op_params[0]=0x4137334b;
    assert(k11p_category(&node)==K11P_PLE);
    node.op=GGML_OP_MAP_CUSTOM1;
    assert(k11p_category(&node)==K11P_RECUR);
    node.op=GGML_OP_GATED_DELTA_NET;
    assert(k11p_category(&node)==K11P_ATTN);

    struct k11p_graph g={0};
    k11p_start(&g);
    assert(g.root);
    node.op=GGML_OP_MUL_MAT_ID;
    k11p_node(&g,&node,0,20);
    k11e[11]=1;
    k11p_sync(&g,5);
    k11p_sync(&g,2);
    node.op=GGML_OP_RMS_NORM;
    k11p_node(&g,&node,1,9);
    node.op=GGML_OP_MUL_MAT;
    k11p_node(&g,&node,0,21);
    strcpy(node.name,"result_output");
    k11p_node(&g,&node,0,19);
    k11p_finish(&g,g.begin+100);
    g=(struct k11p_graph){0};
    k11p_start(&g);
    k11p_finish(&g,g.begin+123);
    assert(reports==2);
    assert(unsetenv("K11_DIR")==0);
    g=(struct k11p_graph){0};
    k11p_start(&g);
    assert(!g.root && !g.begin);
}
"""


class Native(unittest.TestCase):
    def test_clock_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'test.c').write_text(HARNESS)
            (root/'k11p_native.inc').write_text(read('k11p_native.inc'))
            subprocess.run(['gcc','-std=c11','-D_GNU_SOURCE','-Wall','-Wextra','-Werror',
                            '-I'+str(SRC/'ggml/include'),root/'test.c','-o',root/'test'],check=True,timeout=60)
            subprocess.run([root/'test'],env=dict(os.environ,K11_DIR=tmp),check=True,timeout=10)
            first,empty=map(json.loads,(root/'k11-graphs.jsonl').read_text().splitlines())
            for row in (first,empty):
                self.assertEqual(row['ns'],row['end_ns']-row['start_ns'])
                self.assertEqual(row['ns'],sum(row['buckets'].values()))
            self.assertEqual([first[k] for k in ('nodes','fused','experts','batch','output',
                                                 'moe_wait_ns','other_mm_ns')],[4,1,1,7,1,5,21])
            self.assertEqual(first['k11e'][11],1)
            self.assertEqual(first['buckets'],dict(moe=20,attention=0,router=0,shared=0,output=19,
                                                   ple=0,norm=9,recur=0,other=21,sync=7,overhead=24))
            self.assertEqual(empty['buckets']['overhead'],123)
            self.assertEqual(empty['k11e'],[0]*16)

    def test_generated_engine(self):
        ns=declarations(k11_prepare.payload())
        ns['K11P_NATIVE']=read('k11p_native.inc')
        exec(read('k11p_expert.py'),ns)
        exec(read('k11p_native.py'),ns)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for f in ('ggml/src/ggml-cpu/ggml-cpu.c','ggml/src/ggml-cpu/arch/x86/quants.c',
                      'src/llama-model-loader.cpp'):
                (root/f).parent.mkdir(exist_ok=True,parents=True)
                shutil.copyfile(SRC/f,root/f)
            for name in ('patch_moe37','pool_patch','k11p_expert_patch'):
                ns[name](root)
            source=root/'ggml/src/ggml-cpu/ggml-cpu.c'
            before=source.read_text().count('ggml_barrier(')
            self.assertEqual(ns['k11p_patch'](root),hashlib.sha256(source.read_bytes()).hexdigest())
            self.assertEqual(source.read_text().count('ggml_barrier('),before)
            with self.assertRaises(ValueError):
                ns['k11p_patch'](root)
            cpu=SRC/'ggml/src/ggml-cpu'
            flags=['-I'+str(d) for d in (SRC/'ggml/include',SRC/'ggml/src',cpu,cpu/'arch/x86')]
            for extra in ([],['-DGGML_USE_OPENMP','-fopenmp']):
                subprocess.run(['gcc','-D_GNU_SOURCE','-mavx2','-mf16c','-mfma','-pthread','-c',
                                *extra,*flags,source,'-o',root/'ggml-cpu.o'],check=True,timeout=60)


if __name__=='__main__':
    unittest.main()
