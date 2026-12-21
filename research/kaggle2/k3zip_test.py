from k3zip_codec import *
import tempfile
with tempfile.TemporaryDirectory() as d:
    p=Path(d)/"sample.k35";x=np.random.default_rng(42).normal(size=(120,160)).astype(np.float32)
    for dim,bits in ((2,6),(2,5),(4,8),(4,6),(4,5),(8,8)):
        book=train_zip(x,dim,bits)
        r=zip_pack(p,np.arange(120),x,book,bits)
        a=read_zip_row(p,42)
        assert np.isfinite(a).all() and len(a)==160 and r["bytes"]==p.stat().st_size
        assert r["dense_payload_bpp"]==8*(2+((160//dim)*bits+7)//8)/160
print("K35 archive encode/decode checks passed")

# Native parity test: intentionally do not preinclude <cstring> here.
import subprocess
with tempfile.TemporaryDirectory() as d:
    d=Path(d);x=np.random.default_rng(42).normal(size=(120,160)).astype(np.float32)
    b=train_zip(x,4,5);zip_pack(d/"a.k35",np.arange(120),x,b,5)
    prefix='#include <stdint.h>\n#include <string.h>\n#include <assert.h>\n#define GGML_ASSERT(x) assert(x)\nstatic float GGML_FP16_TO_FP32(uint16_t);\n'
    suffix='\nstatic float GGML_FP16_TO_FP32(uint16_t x){_Float16 y;std::memcpy(&y,&x,2);return y;}\nint main(int argc,char **argv){float out[160];assert(std::strstr("per_layer_token_embd","token"));assert(k35_read(argv[1],42,out));fwrite(out,4,160,stdout);return 0;}'
    (d/"t.cpp").write_text(prefix+Path(__file__).with_name("k3zip_hook.cpp").read_text()+suffix)
    subprocess.run(["g++","-std=c++17","-O2",str(d/"t.cpp"),"-o",str(d/"t")],check=True)
    y=np.frombuffer(subprocess.check_output([str(d/"t"),str(d/"a.k35")]),np.float32)
    assert np.array_equal(y,read_zip_row(d/"a.k35",42))
print("K35 C++ header and decoder parity passed")
