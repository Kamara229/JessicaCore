"""Offline physical export and native-only loader validation of every V009c packed matrix."""
import argparse,hashlib,json,struct,subprocess,time
from pathlib import Path
import numpy as np
import torch
from ..lineage import load_parent
from .baseline import apply_packet,C_SHA
from .memory_audit import inventory
from .packed_runtime import PackedRuntime
from research.calibri2.fusion_growth.g30_l6_parallel_preflight import digest

@torch.no_grad()
def run(g05,f08,parent,c,out):
    torch.set_num_threads(2);torch.manual_seed(20270208)
    out.mkdir(parents=True,exist_ok=False)
    restored,l6,slot,balance,tok,raw,bpp=load_parent(g05,f08,parent)
    st=restored[0];packet=(c/"v009_candidate.safetensors").read_bytes()
    assert digest(packet)==C_SHA;apply_packet(st,l6,slot,balance,packet)
    inv,params,sources=inventory(restored,(l6,slot,balance))
    versions={i:p._version for i,p in params.items()}
    assert len(sources)==409
    names={}
    for name,m in st[0].named_modules(remove_duplicate=False):
        names.setdefault(id(m),[]).append(name)
    # Reference from original physical indices, independent of packed C GEMV.
    refs=[];manifest=[]
    for i,s in enumerate(sources):
        r,d=s.shape
        x=((torch.arange(d,dtype=torch.int64)*17+i*13)%257-128).float()/128
        centers,scales=s.fields()
        codes=s.codes.reshape(r,d//8)
        result=[]
        for start in range(0,r,128):
            stop=min(start+128,r)
            rows=centers[codes[start:stop]].reshape(stop-start,d)*scales[start:stop,None]
            result.append(torch.mv(rows,x))
        refs.append(torch.cat(result).numpy())
        manifest.append({"id":i,"shape":[r,d],"module_paths":names.get(id(s),[])})
    engine=PackedRuntime(sources)
    package=out/"V009C_MATRIX_BANK.c3pk"
    with package.open("wb") as f:
        f.write(struct.pack("<4sII",b"C3PK",1,len(sources)))
        for i,s in enumerate(sources):
            packed,centers,scales,(r,d),bits=engine.fields[id(s)]
            centers=centers[:1<<bits]
            ch=centers.astype("<f2");sh=scales.astype("<f2")
            assert np.array_equal(ch.astype(np.float32),centers)
            assert np.array_equal(sh.astype(np.float32),scales)
            manifest[i].update({"bits":bits,"offset":f.tell(),"packed_bytes":packed.nbytes,
                                "fields_bytes":ch.nbytes+sh.nbytes})
            f.write(struct.pack("<IIII",r,d,bits,packed.nbytes))
            f.write(packed.tobytes());f.write(ch.tobytes());f.write(sh.tobytes())
    assert all(p._version==versions[i] for i,p in params.items())
    assert all(s.cached is None and not s.codes.numel() for s in sources)
    sha=hashlib.sha256(package.read_bytes()).hexdigest()
    (out/"MATRIX_MANIFEST.json").write_text(json.dumps({"parent_sha":C_SHA,"package_sha":sha,"matrices":manifest},indent=2))
    source=Path(__file__).parent
    executable=out/"native_matrix_loader"
    subprocess.run(["cc","-O3","-march=native","-ffp-contract=off","-fopenmp",
                    str(source/"native_loader.c"),str(source/"packed_kernel.c"),"-lm","-o",str(executable)],check=True)
    samples=[]
    for i in range(3):
        dest=out/"native_vectors.bin"
        start=time.perf_counter()
        result=subprocess.run([str(executable.resolve()),str(package.resolve()),str(dest.resolve())],
                              check=True,capture_output=True,text=True)
        seconds=time.perf_counter()-start
        print(result.stdout.strip(),flush=True)
        stats=json.loads(result.stdout.split("NATIVE_LOADER ",1)[1])
        actual=np.fromfile(dest,dtype="<f4")
        offset=0;errors=[]
        for ref in refs:
            y=actual[offset:offset+len(ref)];offset+=len(ref)
            diff=(y-ref).astype(np.float64)
            errors.append(float(np.linalg.norm(diff)/max(1e-12,np.linalg.norm(ref.astype(np.float64)))))
        assert offset==len(actual) and max(errors)<2e-5,max(errors)
        assert stats["package_bytes"]==package.stat().st_size and stats["packed_index_bytes"]==6512640
        samples.append({**stats,"seconds":seconds,"max_relative_l2":max(errors)})
        dest.unlink()
    report={"parent_sha":C_SHA,"package_sha":sha,"package_bytes":package.stat().st_size,
            "native_executable_bytes":executable.stat().st_size,"all_409_matrix_vectors_passed":True,
            "no_expanded_indices_in_native_process":True,"all_package_resident":True,
            "measurements":samples,"weights_unchanged":True,"training_steps":0,
            "candidate_accepted":False,
            "limitations":"Standalone native matrix bank only; no tokenizer, NRA3, Green Tunnel, transformer state, full forward or generation. Offline exporter uses legacy Python loader, native executable does not. FP16 fields expanded only for current matrix. Test vectors deterministic, not a quality or speed comparison against full runtime. Package bpp for full model not certified; no J7 616."}
    (out/"NATIVE_LOADER_REPORT.json").write_text(json.dumps(report,indent=2))
    print("NATIVE_LOADER_REPORT",json.dumps(report),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for n in ("g05","f08","parent","c","out"):p.add_argument("--"+n,type=Path,required=True)
    a=p.parse_args();run(a.g05,a.f08,a.parent,a.c,a.out)
