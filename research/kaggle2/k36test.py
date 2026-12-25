from k36dense import *
import tempfile
with tempfile.TemporaryDirectory() as d:
    p=Path(d);rng=np.random.default_rng(65)
    x=rng.normal(size=(128,160)).astype(np.float32);book=rng.normal(size=(32,4)).astype("<f2")
    pack=get_encoder(p,Path("k36encode.cpp").read_text());a=pack(x,book)
    y=unpack_dense(a,book);assert np.linalg.norm(x-y)<0.75*np.linalg.norm(x)
    (p/"packed").write_bytes(header(len(x),book)+a.tobytes())
    src='#include <stdint.h>\n#include <assert.h>\n#define GGML_ASSERT(x) assert(x)\nstatic float GGML_FP16_TO_FP32(uint16_t);\n'+Path("k36hook.cpp").read_text()+"""
static float GGML_FP16_TO_FP32(uint16_t x){_Float16 y;std::memcpy(&y,&x,2);return y;}
int main(int argc,char **argv){float v[160];for(int i=0;i<128;i++){assert(k35_read(argv[1],i,v));fwrite(v,4,160,stdout);}return 0;}
"""
    (p/"test.cpp").write_text(src);subprocess.run(["g++","-std=c++17",str(p/"test.cpp"),"-o",str(p/"test")],check=True)
    out=subprocess.check_output([str(p/"test"),str(p/"packed")]);assert out==y.tobytes()
    print("Dense native roundtrip passed")
