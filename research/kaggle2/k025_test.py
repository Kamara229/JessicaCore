from pathlib import Path
import tempfile, subprocess, numpy as np
from k025_codec import train_book,make_archive
root=Path(__file__).parent
rng=np.random.default_rng(42)
training=rng.normal(size=(512,160)).astype(np.float32)
rows=rng.normal(size=(520,160)).astype(np.float32)
ids=np.arange(100,1140,2,dtype=np.uint32)
with tempfile.TemporaryDirectory() as tmp:
    p=Path(tmp);cpp=p/"test.cpp"
    prep='''#include <cassert>
#include <cstdio>
#include <cstring>
#include <cstdint>
#define GGML_ASSERT(x) assert(x)
static float convert(uint16_t h){_Float16 v;std::memcpy(&v,&h,2);return (float)v;}
#define GGML_FP16_TO_FP32(x) convert(x)
'''
    tail='''int main(int argc,char **argv){k25_archive a(argv[1]);float out[160];for(uint32_t i=100;i<1140;i+=2){assert(a.row(i,out));assert(fwrite(out,4,160,stdout)==160);}assert(!a.row(101,out));}'''
    cpp.write_text(prep+(root/"k025_hook.cpp").read_text()+tail)
    subprocess.run(["g++","-std=c++17","-O2",str(cpp),"-ldl","-o",str(p/"test")],check=True)
    for g,b in ((40,8),(160,7)):
        archive=p/"sample";rec=make_archive(archive,ids,rows,train_book(training,g,b),g,b)
        arr=np.frombuffer(subprocess.check_output([str(p/"test"),str(archive)]),'<f4').reshape(rows.shape)
        cos=float(np.sum(rows.astype('f8')*arr)/np.sqrt(np.sum(rows.astype('f8')**2)*np.sum(arr.astype('f8')**2)))
        assert abs(cos-rec["cosine"])<1e-6
        print("K25_NATIVE_DECODE_TEST",g,b,rec)
