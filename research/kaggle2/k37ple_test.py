"""Synthetic codec, streaming, native decoder, counters and negative tests. No model downloads."""
import tempfile
import resource
from pathlib import Path

HERE = Path(__file__).resolve().parent
for module in ("k36dense.py", "k3zip_codec.py", "k37ple.py"):
    exec(compile((HERE/module).read_text(),module,"exec"))
ENCODER = (HERE/"k36encode.cpp").read_text()
def emit(*a,**kw): pass
def budget(seconds): return 3600

def no_core():
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))

with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp)
    rng=np.random.default_rng(37007)
    tr=rng.normal(size=(512,160)).astype(np.float32)
    x=rng.normal(size=(385,160)).astype(np.float32)
    x[0]=0
    x[2]*=2
    book=train_zip(tr,4,5)
    pack=get_encoder(root,ENCODER)
    levels=_p37_levels(pack(tr,book))
    old=pack(x,book)
    packed=_p37_compact(old,levels)
    assert packed.shape==(385,26) and np.array_equal(old[:,2:],packed[:,1:])
    y=_p37_unpack(packed,book,levels)
    assert _p37_metrics(x,y)["relative_rmse"]<.8
    assert np.array_equal(y,unpack_dense(np.column_stack((
        levels[packed[:,0]].view(np.uint8).reshape(-1,2),old[:,2:])),book))
    pilots=_p37_pilots(root,tr,x,len(x))
    assert set(pilots)=={"11","12","22"}
    for key,m in pilots.items():
        assert m["sample_payload_bytes"]==len(x)*int(key) and 0<m["relative_rmse"]<1
    shard=root/"fake"
    rows=np.zeros((len(x),90),np.uint8)
    rows[:,:2]=np.arange(len(x),dtype="<u2").view(np.uint8).reshape(-1,2)
    shard.write_bytes(b"ABC"+rows.tobytes())
    def decode(buf,count):
        idx=np.frombuffer(buf,np.uint8).reshape(count,90)[:,:2].copy().view("<u2").ravel()
        return x[idx]
    archive,digest,parent=_p37_write(root,shard,3,len(x),book,levels,pack,decode,chunk=127)
    assert parent==hashlib.sha256(header(len(x),book)+old.tobytes()).hexdigest()
    buf=archive.read_bytes()
    assert len(buf)==792+26*len(x) and buf[792:]==packed.tobytes()
    assert digest==hashlib.sha256(buf).hexdigest()
    source = '#include <cstdint>\nstatic float GGML_FP16_TO_FP32(uint16_t);\n'
    source+=(HERE/"k37ple.cpp").read_text()+"""
static float GGML_FP16_TO_FP32(uint16_t x){_Float16 y;std::memcpy(&y,&x,2);return y;}
int main(int argc,char **argv){
    if(argc!=4) return 3;
    float v[160];
    for(int i=0;i<std::atoi(argv[2]);i++){
        k35_trace(argv[3],i);
        if(!k35_read(argv[1],i,v))return 2;
        std::fwrite(v,4,160,stdout);
    }
    return 0;
}
"""
    (root/"test.cpp").write_text(source)
    subprocess.run(["g++","-std=c++17","-O3","-Wall","-Wextra",str(root/"test.cpp"),
                    "-o",str(root/"test")],check=True)
    def run_native(n):
        return subprocess.run([str(root/"test"),str(archive),str(n),str(root/"trace")],
                              capture_output=True,preexec_fn=no_core)
    p=run_native(len(x))
    assert p.returncode==0 and p.stdout==y.tobytes()
    assert p.stderr.decode().splitlines()==[
        f"K37_PLE requests={n} hits={n} misses=0" for n in (1,128,256,384,385)]
    assert (root/"trace").read_bytes()==np.arange(len(x),dtype="<u4").tobytes()
    for invalid,count in [(buf,len(x)+1),(buf[:-1],1),(b"bad!"+buf[4:],1),
                          (buf[:24]+b"\x00\x7c"+buf[26:],1)]:
        archive.write_bytes(invalid)
        p=run_native(count)
        assert p.returncode!=0 and b"misses=1" in p.stderr
    print("K37A stream, SHA, 385 native rows, counters, invalid inputs and 22/12/11 pilots passed")
