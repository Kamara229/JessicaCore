"""Offline checks for the modular loader. No model, notebook or network."""
import hashlib
import os
from pathlib import Path
import shutil
import signal
import struct
import subprocess
import tempfile
import unittest
from k3stream_prepare import payload
from k3mod_loader import mod_descriptor_bytes, patch_mod_loader
from k3ram_ple_test import STUB, fixture


SUPPORT = r"""
#include "ggml.h"
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <sys/resource.h>
#define MIN(a,b) ((a)<(b)?(a):(b))
struct ggml_compute_params { int ith, nth; };
void ggml_abort(const char *, int, const char *, ...) { std::abort(); }
int64_t ggml_nrows(const ggml_tensor *t) { return t->ne[1]*t->ne[2]*t->ne[3]; }
int64_t ggml_nelements(const ggml_tensor *t) { return t->ne[0]*ggml_nrows(t); }
size_t ggml_type_size(ggml_type) { return 18; }
static std::atomic<int> ordinary_count{0};
static void ordinary_read(const void *,float *out,int64_t n) {
    ++ordinary_count;
    for (int i=0;i<n;++i) out[i]=1;
}
const ggml_type_traits *ggml_get_type_traits(ggml_type) {
    static const ggml_type_traits traits={"IQ4_NL",32,0,18,true,ordinary_read,nullptr};
    return &traits;
}
"""
MAIN = r"""
int main(int argc, char **argv) {
    const rlimit limit={0,0};
    setrlimit(RLIMIT_CORE,&limit);
    assert(argc==2);
    const int mode=std::atoi(argv[1]);
    uint8_t marker[180];
    assert(fread(marker,1,180,stdin)==180);
    int32_t ids[8]={0,1,2,3,2002,320001535,17,3500};
    float output[8*160]={};
    ggml_tensor t={}, src={}, out={};
    int64_t dims[3][4]={{160,2,1,1},{8,1,1,1},{160,8,1,1}};
    ggml_tensor *tensors[]={&t,&src,&out};
    for (int i=0;i<3;++i) std::memcpy(tensors[i]->ne,dims[i],sizeof(dims[i]));
    t.data=marker; t.nb[0]=18; t.nb[1]=90; t.type=GGML_TYPE_IQ4_NL;
    std::strcpy(t.name,"per_layer_token_embd.weight");
    src.data=ids; src.nb[0]=4;
    out.src[0]=&t; out.src[1]=&src; out.nb[1]=640; out.data=output;
    out.op_params[0]=0x4137334b;
    if (mode==1) ids[0]=320001536;
    if (mode==2) ids[0]=-1;
    if (mode==3) marker[0]='X';
    if (mode==4) out.op_params[0]=0;
    if (mode==5) unsetenv("K35_ARCHIVE");
    if (mode==6) {
        out.op_params[0]=0; marker[0]=0; t.name[0]=0;
        for(auto &id:ids) id%=2;
    }
    std::vector<std::thread> pool;
    for (int i=0;i<4;++i) pool.emplace_back([&,i]{
        ggml_compute_params params={i,4};
        ggml_compute_forward_get_rows_q(&params,&out);
    });
    for(auto &worker:pool) worker.join();
    assert(ordinary_count==(mode==6?8:0));
    std::fwrite(output,sizeof(output),1,stdout);
}
"""


class ModularLoader(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        repo = Path(__file__).resolve().parents[2]
        src = Path(os.environ.get('K3_LLAMA_SRC', repo/'upstream'))
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        root = Path(tmp.name)
        for f in ('src/models/qwen4exp.cpp','ggml/src/ggml-cpu/ops.cpp'):
            (root/f).parent.mkdir(parents=True)
            shutil.copyfile(src/f,root/f)
        ns = dict(__PROBE_NONCE_VALUE__='offline',__BENCHMARK_SECONDS__=1)
        exec(patch_mod_loader(payload()).split('import threading\n_stop37=')[0],ns)
        cls.descriptor = ns['mod_descriptor_bytes']()
        ns['patch_runtime'](root)
        ns['patch_zip'](root)
        cls.graph = (root/'src/models/qwen4exp.cpp').read_text()
        ops = (root/'ggml/src/ggml-cpu/ops.cpp').read_text()
        # Exercise the same patched GGML CPU kernel as the server. Stubs only
        # supply shape helpers and a counter for the ordinary IQ4_NL fallback.
        code = ops[ops.index('// Inserted in ggml-cpu/ops.cpp. K37A'):
                   ops.index('static void ggml_compute_forward_get_rows_f16(')]
        cc = root/'check.cpp'
        cls.exe = root/'check'
        cc.write_text(STUB+SUPPORT+code+MAIN)
        subprocess.run(['g++','-std=c++17','-O2','-pthread','-I'+str(src/'ggml/include'),
                        cc,'-o',cls.exe], check=True)
        # An anonymous sparse fixture occupies a few pages while still testing
        # the actual production offsets for the first and last K37A row.
        fd = cls.fd = os.memfd_create('k3mod-fixture')
        cls.addClassCleanup(os.close,fd)
        buf,ref = fixture()
        struct.pack_into('<I',buf,16,320001536)
        os.pwrite(fd,buf,0)
        os.pwrite(fd,buf[792+26*8:792+26*9],792+26*320001535)
        if os.fstat(fd).st_blocks*512 >= 1<<20:
            raise ValueError('unexpected fixture allocation')
        cls.expected = b''.join(ref[640*i:640*(i+1)] for i in [0,1,2,3,2002,8,17,3500])

    def invoke(self,mode=0,fd=None):
        if fd is None:
            fd=self.fd
        env=dict(os.environ, K35_ARCHIVE='/proc/self/fd/%d'%fd,K3RAM_FAST='0',K3_REUSE='3')
        return subprocess.run([self.exe,str(mode)], input=self.descriptor[192:372],env=env,
                              capture_output=True,pass_fds=(fd,),timeout=20)

    def test_gguf_index(self):
        raw=self.descriptor
        self.assertEqual(raw,mod_descriptor_bytes())
        self.assertEqual(hashlib.sha256(raw).hexdigest(),
                         'fbc0597f9f48a89caedc87e00829b90c2182234f21944af2397a011581fe864e')
        self.assertEqual(struct.unpack_from('<4sIQQ',raw),(b'GGUF',3,1,3))
        pos=24
        for key,val,fmt in [(b'split.no',(2,2),'<IH'),(b'split.count',(2,3),'<IH'),
                            (b'split.tensors.count',(5,1224),'<Ii'),
                            (b'per_layer_token_embd.weight',(2,160,2,20,0),'<IQQIQ')]:
            n=struct.unpack_from('<Q',raw,pos)[0]
            self.assertEqual(raw[pos+8:pos+8+n],key)
            pos+=8+n
            self.assertEqual(struct.unpack_from(fmt,raw,pos),val)
            pos+=struct.calcsize(fmt)
        self.assertEqual((pos+31)//32*32,192)
        self.assertEqual(len(raw),384)

    def test_graph(self):
        self.assertIn('emb->op_params[0] = 0x4137334b;',self.graph)
        self.assertIn('ple_rows = 2;',self.graph)
        self.assertIn('ple_rows > 320001536',self.graph)
        self.assertNotIn('llama_prefetch_rows(ple',self.graph)

    def test_ple_reads_and_ordinary_gather(self):
        run=self.invoke()
        self.assertEqual(run.returncode,0,run.stderr[-500:])
        self.assertEqual(run.stdout,self.expected)
        self.assertIn(b'K37_PLE requests=8 hits=8 misses=0',run.stderr)
        self.assertIn(b'K3MOD_ARCHIVE_ONLY',run.stderr)
        other=self.invoke(6)
        self.assertEqual(other.returncode,0,other.stderr[-500:])
        self.assertNotIn(b'K3MOD_ARCHIVE_ONLY',other.stderr)
        self.assertEqual(other.stdout,struct.pack('<f',1.)*(8*160))

    def test_abort_without_fallback(self):
        for mode in range(1,6):
            with self.subTest(mode=mode):
                self.assertEqual(self.invoke(mode).returncode,-signal.SIGABRT)
        with tempfile.TemporaryFile() as f:
            f.write(fixture()[0])
            f.flush()
            self.assertEqual(self.invoke(fd=f.fileno()).returncode,-signal.SIGABRT)


if __name__=='__main__':
    unittest.main()
