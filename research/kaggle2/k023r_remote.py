import json, socket, urllib.request, urllib.error, subprocess, shutil, os, time, sys
from pathlib import Path
import platform
cpuinfo=Path("/proc/cpuinfo").read_text()
flags=set(next((line.split(":",1)[1].split() for line in cpuinfo.splitlines() if line.startswith("flags")),[]))
cpu_model=next((line.split(":",1)[1].strip() for line in cpuinfo.splitlines() if line.startswith("model name")),"unknown")
affinity=len(os.sched_getaffinity(0))
quota=Path("/sys/fs/cgroup/cpu.max")
cores=affinity
if quota.is_file():
    q,p=quota.read_text().split()
    if q!="max": cores=max(1,min(affinity,int(q)//int(p)))
r={"cpu_only":True,"cpu":{"model":cpu_model,"affinity_cpus":affinity,"effective_threads":cores,"flags":sorted(flags.intersection({"avx","avx2","avx512f","avx512_vnni","avx_vnni","fma","bmi2","amx_int8"})),"architecture":platform.machine()},"gpu_device_nodes":len(list(Path("/dev").glob("nvidia[0-9]*")))}
r["cpu_only"]=r["gpu_device_nodes"]==0
experiment_deadline=time.monotonic()+__BENCHMARK_SECONDS__
r["network"]={}
for host in ("huggingface.co","github.com","pypi.org"):
    try:
        socket.getaddrinfo(host,443)
        with urllib.request.urlopen("https://"+host+"/",timeout=8) as response:
            r["network"][host]={"http":response.status}
    except urllib.error.HTTPError as e:
        r["network"][host]={"http":e.code}
    except Exception as e:
        r["network"][host]={"error_type":type(e).__name__}
r["storage_free"]={p:shutil.disk_usage(p).free for p in ("/tmp","/kaggle/working") if os.path.isdir(p)}
from pathlib import Path
r["ram"]={}
for line in Path("/proc/meminfo").read_text().splitlines():
    k,_,v=line.partition(":")
    if k in ("MemTotal","MemAvailable"): r["ram"][k]=int(v.split()[0])*1024
for p in ("/sys/fs/cgroup/memory.max","/sys/fs/cgroup/memory/memory.limit_in_bytes","/sys/fs/cgroup/memory.current"):
    if Path(p).is_file():
        v=Path(p).read_text().strip()
        r["ram"][p]=int(v) if v.isdigit() else v

r["tools"]={x:bool(shutil.which(x)) for x in ("cmake","git","nvcc","g++","nvidia-smi")}
r["model"]={}
try:
    from huggingface_hub import HfApi
    api=HfApi()
    base=api.model_info("Qwen/Qwen3.8-Flash-Next",timeout=15)
    quant=api.model_info("unsloth/Qwen3.8-Flash-Next-GGUF",revision="f5d175de2cf7f720d45d6064019a81fcf056e986",files_metadata=True,timeout=20)
    files=[{"path":x.rfilename,"bytes":x.size} for x in quant.siblings if x.rfilename.lower().endswith(".gguf") and "ud-iq1_s" in x.rfilename.lower() and "mtp" not in x.rfilename.lower()]
    r["model"]={"base_exists":True,"quant_revision":quant.sha,"base_revision":base.sha,"iq1_files":files,"iq1_total_bytes":sum(x["bytes"] for x in files) if files and all(isinstance(x["bytes"],int) for x in files) else None}
except Exception as e:
    r["model"]={"error_type":type(e).__name__}
import hashlib, tarfile, tempfile, time
r["runtime"]={}
if r["cpu_only"] and r.get("model",{}).get("iq1_total_bytes")==66379180698:
    try:
        from huggingface_hub import hf_hub_download
        # Build the same pinned revision, CPU native ISA, no GPU backends.
        with tempfile.TemporaryDirectory(prefix="qwen-k014-",dir="/tmp") as tmp:
            root=Path(tmp)
            r["runtime"]["stage"]="preflight"
            if shutil.disk_usage(root).free<80_000_000_000: raise RuntimeError("insufficient disk")
            if not r["cpu_only"]: raise RuntimeError("unexpected accelerator")
            # Small sequential I/O measurement; no drop_caches or host changes.
            probe=root/"io-probe"
            block=os.urandom(4*1024*1024)
            begin=time.monotonic()
            with probe.open("wb") as stream:
                for _ in range(32): stream.write(block)
                stream.flush(); os.fsync(stream.fileno())
            r["storage_write_mbps"]=round(134.217728/max(time.monotonic()-begin,0.001),2)
            probe.unlink()
            source=root/"llama-src"; build=root/"build"
            env=os.environ.copy()
            env.update({"CUDA_VISIBLE_DEVICES":"","OMP_NUM_THREADS":str(cores),"OPENBLAS_NUM_THREADS":str(cores),"MKL_NUM_THREADS":str(cores)})
            r["runtime"]["stage"]="build"
            buildlog=root/"build.log"
            with buildlog.open("wb") as log:
                subprocess.run(["git","clone","--depth","1","--branch","b12966","https://github.com/ggml-org/llama.cpp.git",str(source)],check=True,timeout=180,stdout=log,stderr=log)
                r["runtime"]["commit"]=subprocess.check_output(["git","-C",str(source),"rev-parse","HEAD"],text=True,timeout=20).strip()
                if r["runtime"]["commit"]!="9a811bab3c4242226acfcdff4b75e64d590a1e0f":
                    raise RuntimeError("unexpected llama.cpp revision")
                # Limit initial file-backed pressure on 30 GiB CPU workers.
                mm=source/"src/llama-mmap.cpp"
                body=mm.read_text()
                for old,new in (("if (numa) { prefetch = 0; }","prefetch = 0;"),
                                ("POSIX_FADV_SEQUENTIAL","POSIX_FADV_NORMAL")):
                    assert old in body
                    body=body.replace(old,new)
                mm.write_text(body)
                r["runtime"]["eager_prefetch"]=False
                if __K2_PROFILE__!="thinking":
                    patch_source=__K2_NATIVE__
                    patch_file=root/"native_patch.py";patch_file.write_text(patch_source)
                    subprocess.run([sys.executable,str(patch_file),str(source)],check=True,timeout=30,stdout=log,stderr=log)
                subprocess.run(["cmake","-S",str(source),"-B",str(build),"-DCMAKE_BUILD_TYPE=Release","-DGGML_NATIVE=ON","-DCMAKE_SHARED_LINKER_FLAGS=-ldl","-DGGML_CUDA=OFF","-DGGML_VULKAN=OFF","-DGGML_BLAS=OFF","-DLLAMA_BUILD_TESTS=OFF","-DLLAMA_BUILD_EXAMPLES=OFF","-DLLAMA_BUILD_SERVER=ON"],check=True,timeout=180,stdout=log,stderr=log)
                subprocess.run(["cmake","--build",str(build),"--target","llama-server","-j",str(min(cores,6))],check=True,timeout=1800,stdout=log,stderr=log)
            server=build/"bin"/"llama-server"
            if not server.is_file(): raise RuntimeError("server unavailable")
            def run(args):
                p=subprocess.run(args,env=env,capture_output=True,text=True,timeout=30)
                return p.returncode,(p.stdout+"\n"+p.stderr)
            rc,helptext=run([str(server),"--help"])
            r["runtime"]["help_exit"]=rc
            r["runtime"]["memory_flags"]={x:x in helptext for x in ("--mmap","--load-mode","--ngram-on-disk","--no-warmup","--fit","--no-kv-offload","--reasoning-budget","--threads-batch")}
            if rc or "--load-mode" not in helptext: raise RuntimeError("mmap unavailable")
            r["runtime"]["cpu_engine_verified"]=True
            phase="dependency_preflight"
            import importlib
            subprocess.run([sys.executable,"-m","pip","install","--quiet","zstandard",str(source/"gguf-py")],check=True,timeout=240)
            importlib.invalidate_caches()
            import gguf, zstandard, requests, numpy
            from gguf import GGUFReader
            print("K2_CPU_PROGRESS "+json.dumps({"stage":"dependency_preflight","gguf":True,"zstandard":True,"requests":True,"numpy":True,"pinned_llama_commit":r["runtime"]["commit"]}),flush=True)
            phase="download"
            first="UD-IQ1_S/Qwen3.8-Flash-Next-UD-IQ1_S-00001-of-00003.gguf"
            p=Path(hf_hub_download("unsloth/Qwen3.8-Flash-Next-GGUF",first,revision="f5d175de2cf7f720d45d6064019a81fcf056e986",local_dir=str(root/"model")))
            with p.open("rb") as fp: magic=fp.read(4)
            r["runtime"]["first_shard_bytes"]=p.stat().st_size
            r["runtime"]["first_shard_verified"]=magic==b"GGUF" and p.stat().st_size==10946618
            r["runtime"]["first_shard_sha256"]=hashlib.sha256(p.read_bytes()).hexdigest()
            r["inference"]={"stage":"download"}
            if not r["runtime"]["cpu_engine_verified"] or not r["runtime"]["first_shard_verified"]: raise RuntimeError("runtime not verified")
            if shutil.disk_usage(root).free < 75_000_000_000: raise RuntimeError("insufficient reported disk")
            if r["runtime"]["first_shard_sha256"]!="df6ba2c00267aa4853231fdb203ba76b67b7eadcfb372df65842760b9efa1a8d": raise RuntimeError("first shard digest mismatch")
            import sys
            revision="f5d175de2cf7f720d45d6064019a81fcf056e986"
            modeldir=root/"model"
            manifest=r["model"]["iq1_files"]
            start=time.monotonic()
            sparse_record=None
            def remaining_download():
                left=int(experiment_deadline-time.monotonic())-720
                if left<90:raise TimeoutError("download stopped: reserve 12 min for verification")
                return left
            # Complete the regular file before starting the long sparse stream.
            for entry in sorted(manifest,key=lambda e:__K2_PROFILE__=="physical" and "-00002-of-" in e["path"]):
                print("K2_CPU_PROGRESS "+json.dumps(dict(stage="shard",path=entry["path"],budget=remaining_download())),flush=True)
                fp=modeldir/entry["path"]
                if __K2_PROFILE__=="physical" and "-00002-of-" in entry["path"] and not fp.exists():
                    import requests, struct, hashlib
                    from gguf import GGUFReader
                    from urllib.parse import quote
                    ns={};exec("\"\"\"Build a sparse GGUF shard directly from a pinned HTTP byte stream.\n\nArchive writer is supplied by caller; it must verify each encoded block\nand return only after durable archive commit. No second full shard.\n\"\"\"\nimport hashlib, os, struct, tempfile\nfrom pathlib import Path\n\ndef build_sparse(source, destination, size, regions, archive_writer, chunk=8*1024*1024):\n    destination=Path(destination)\n    regions=sorted(regions)\n    assert size>0 and chunk>0\n    end=0\n    for offset,length,name in regions:\n        if offset<end or length<=0 or offset+length>size:\n            raise ValueError(\"invalid or overlapping tensor ranges\")\n        end=offset+length\n    destination.parent.mkdir(parents=True,exist_ok=True)\n    tmp=destination.with_name(destination.name+\".partial\")\n    if destination.exists(): raise FileExistsError(destination)\n    whole=hashlib.sha256(); outside=hashlib.sha256(); records=[]\n    pos=0\n    def consume(n, sink, digest):\n        nonlocal pos\n        while n:\n            data=source.read(min(chunk,n))\n            if not data: raise EOFError(\"short source at \"+str(pos))\n            if len(data)>n: raise ValueError(\"oversized read\")\n            whole.update(data);digest.update(data);sink(data)\n            pos+=len(data);n-=len(data)\n    try:\n        with tmp.open(\"xb\") as dst:\n            for offset,length,name in regions:\n                consume(offset-pos,dst.write,outside)\n                digest=hashlib.sha256()\n                with archive_writer(name,length) as writer:\n                    consume(length,writer.write,digest)\n                if writer.source_sha256!=digest.hexdigest() or not writer.byte_exact:\n                    raise ValueError(\"archive verification failed: \"+name)\n                dst.seek(length,os.SEEK_CUR)\n                records.append(dict(name=name,offset=offset,length=length,sha256=digest.hexdigest()))\n            consume(size-pos,dst.write,outside)\n            if source.read(1): raise ValueError(\"source longer than manifest\")\n            dst.truncate(size);dst.flush();os.fsync(dst.fileno())\n        check=hashlib.sha256()\n        with tmp.open(\"rb\") as f:\n            pos=0\n            for offset,length,name in regions+[(size,0,\"end\")]:\n                left=offset-pos\n                while left:\n                    data=f.read(min(chunk,left))\n                    if not data: raise EOFError(\"short sparse shard\")\n                    check.update(data);left-=len(data)\n                left=length\n                while left:\n                    data=f.read(min(chunk,left))\n                    if not data or any(data): raise ValueError(\"nonzero omitted range\")\n                    left-=len(data)\n                pos=offset+length\n        if check.digest()!=outside.digest(): raise ValueError(\"outside digest mismatch\")\n        if tmp.stat().st_size!=size: raise ValueError(\"logical size mismatch\")\n        os.replace(tmp,destination)\n        return dict(logical_bytes=size,allocated_bytes=destination.stat().st_blocks*512,source_sha256=whole.hexdigest(),outside_sha256=outside.hexdigest(),regions=records)\n    except BaseException:\n        try: tmp.unlink(missing_ok=True)\n        except OSError: pass\n        raise\n",ns);aw={};exec("import hashlib, struct, os\nfrom pathlib import Path\nimport zstandard as zstd\n\nclass ExpertArchive:\n    \"\"\"K22X compatible writer. Commit only after independent disk decode.\"\"\"\n    def __init__(self,path,size,block_bytes,step):\n        self.path=Path(path);self.tmp=self.path.with_suffix(\".partial\")\n        if size<=0 or step<=0 or step>1048576 or size%block_bytes or step%block_bytes:\n            raise ValueError(\"invalid archive geometry\")\n        self.size=size;self.bs=block_bytes;self.step=step\n        self.count=(size+step-1)//step;self.buf=bytearray();self.h=hashlib.sha256()\n        self.written=0;self.records=0;self.byte_exact=False\n    def __enter__(self):\n        self.f=self.tmp.open(\"xb\")\n        self.f.write(struct.pack(\"<4sQIII\",b\"K22X\",self.size,self.step,self.count,self.bs))\n        return self\n    def emit(self,raw):\n        plane=b\"\".join(raw[i::self.bs] for i in range(self.bs))\n        enc=zstd.ZstdCompressor(level=9).compress(plane)\n        mode=int(len(enc)<len(raw));data=enc if mode else raw\n        self.f.write(struct.pack(\"<BI\",mode,len(data)));self.f.write(data);self.records+=1\n    def write(self,data):\n        self.written+=len(data)\n        if self.written>self.size:raise ValueError(\"archive overflow\")\n        self.h.update(data)\n        for off in range(0,len(data),self.step):\n            self.buf.extend(data[off:off+self.step])\n            while len(self.buf)>=self.step:\n                self.emit(bytes(self.buf[:self.step]));del self.buf[:self.step]\n    def __exit__(self,typ,val,tb):\n        try:\n            if typ:return False\n            if self.buf:self.emit(bytes(self.buf))\n            if self.written!=self.size or self.records!=self.count:raise ValueError(\"short archive\")\n            self.f.write(self.h.digest());self.f.flush();os.fsync(self.f.fileno());self.f.close()\n            h=hashlib.sha256()\n            with self.tmp.open(\"rb\") as f:\n                assert struct.unpack(\"<4sQIII\",f.read(24))==(b\"K22X\",self.size,self.step,self.count,self.bs)\n                for i in range(self.count):\n                    mode,n=struct.unpack(\"<BI\",f.read(5));raw=f.read(n)\n                    expected=min(self.step,self.size-i*self.step)\n                    if mode==1:\n                        plane=zstd.ZstdDecompressor().decompress(raw,max_output_size=expected)\n                        raw=bytearray(expected);nb=expected//self.bs\n                        for j in range(self.bs):raw[j::self.bs]=plane[j*nb:(j+1)*nb]\n                    elif mode!=0:raise ValueError(\"bad mode\")\n                    if len(raw)!=expected:raise ValueError(\"bad block size\")\n                    h.update(raw)\n                if f.read(32)!=h.digest() or f.read(1) or h.digest()!=self.h.digest():raise ValueError(\"archive digest mismatch\")\n            self.source_sha256=h.hexdigest();os.replace(self.tmp,self.path);self.byte_exact=True\n        finally:\n            if not self.f.closed:self.f.close()\n            if not self.byte_exact:self.tmp.unlink(missing_ok=True)\n        return False\n",aw)
                    url="https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/resolve/"+revision+"/"+quote(entry["path"],safe="/")
                    phase="sparse_header_probe"
                    fp.parent.mkdir(parents=True,exist_ok=True)
                    probe=root/"header-probe.gguf"
                    with requests.get(url,headers={"Range":"bytes=0-1048575","Accept-Encoding":"identity"},stream=True,timeout=(30,120)) as resp:
                        assert resp.status_code==206 and resp.headers.get("Content-Range","").startswith("bytes 0-1048575/")
                        with probe.open("xb") as out:
                            header=resp.raw.read(1048576);assert len(header)==1048576
                            out.write(header);out.truncate(entry["bytes"])
                    rr=GGUFReader(str(probe));tt=next(t for t in rr.tensors if t.name=="blk.4.ffn_down_exps.weight")
                    off=int(tt.data_offset);length=int(tt.n_bytes);assert length==235929600
                    del tt,rr;probe.unlink()
                    archive=root/"matrix-0.k22x"
                    def factory(name,n):return aw["ExpertArchive"](archive,n,18,n//512)
                    phase="stream_sparse_download"
                    with requests.get(url,headers={"Accept-Encoding":"identity"},stream=True,timeout=(30,180)) as resp:
                        resp.raise_for_status()
                        assert resp.status_code==200
                        class BoundedStream:
                            def read(self,n):
                                remaining_download()
                                return resp.raw.read(n)
                        sparse_record=ns["build_sparse"](BoundedStream(),fp,entry["bytes"],[(off,length,"L4Down")],factory)
                    assert sparse_record["regions"][0]["sha256"]=="ed0d09809a6cdc93529a434f2dfa64b63bf6d63bb1094291f986470041584ebc"
                    sparse_record.update({"offset":off,"length":length,"archive":str(archive),"url":url,"archive_allocated":archive.stat().st_blocks*512,"net_allocated_saving":entry["bytes"]-fp.stat().st_blocks*512-archive.stat().st_blocks*512})
                if not fp.is_file():
                    download_code="from huggingface_hub import hf_hub_download; import sys; hf_hub_download('unsloth/Qwen3.8-Flash-Next-GGUF',sys.argv[1],revision=sys.argv[2],local_dir=sys.argv[3])"
                    with (root/"download.log").open("ab") as log:
                        for retry in range(3):
                            try:
                                subprocess.run([sys.executable,"-c",download_code,entry["path"],revision,str(modeldir)],stdout=log,stderr=log,check=True,timeout=remaining_download())
                                break
                            except subprocess.CalledProcessError:
                                if retry==2:raise
                                time.sleep(15*2**retry)
                if fp.stat().st_size!=entry["bytes"]: raise RuntimeError("shard size mismatch")
                with fp.open("rb") as stream:
                    if stream.read(4)!=b"GGUF": raise RuntimeError("invalid GGUF")
                r["inference"]["downloaded_bytes"]=r["inference"].get("downloaded_bytes",0)+fp.stat().st_size
            def collect_inventory(inventory,gg):
                for t in gg.tensors:
                    group="ple" if t.name=="per_layer_token_embd.weight" else "experts" if "_exps.weight" in t.name else "other"
                    item=inventory.setdefault(group,dict(parameters=0,tensor_bytes=0,count=0))
                    item["parameters"]+=int(numpy.prod(t.shape))
                    item["tensor_bytes"]+=int(t.n_bytes)
                    item["count"]+=1
            inventory={}
            for part in manifest:
                collect_inventory(inventory,GGUFReader(str(modeldir/part["path"])))
            total=sum(x["parameters"] for x in inventory.values())
            assert total==176943899520 and inventory["experts"]["count"]==144
            print("K2_CPU_PROGRESS "+json.dumps(dict(stage="inventory",groups=inventory,target_bytes=total//4,baseline_bytes=r["model"]["iq1_total_bytes"])),flush=True)
            r["inference"]["download_seconds"]=round(time.monotonic()-start,2)
            import signal, re, itertools, math
            r["inference"]["stage"]="benchmark"
            if server.name!="llama-server":raise RuntimeError("server unavailable")
            common=[str(server),"-m",str(modeldir/first),"--load-mode","mmap","--n-gpu-layers","0","--ctx-size","256","--parallel","1","--batch-size","32","--ubatch-size","16","--threads",str(cores),"--no-warmup","--host","127.0.0.1","--port","18089"]
            if "--fit" in helptext: common+=["--fit","off"]
            if "--threads-batch" in helptext: common+=["--threads-batch",str(cores)]
            if "--no-kv-offload" in helptext: common+=["--no-kv-offload"]
            # Only enable optional disk PLE when the pinned binary advertises it.
            # Handle explicit on/off syntax rather than assuming a boolean switch.
            flagline=next((l for l in helptext.splitlines() if "--ngram-on-disk" in l),"")
            if flagline and re.search(r"(?i)(on.off|on\|off|auto|MODE)",flagline):
                common+=["--ngram-on-disk","on"]
            elif flagline:
                common+=["--ngram-on-disk"]
            for flag in ("--reasoning","--reasoning-budget","--reasoning-format"):
                if flag not in helptext:raise RuntimeError("required reasoning flag unsupported: "+flag)
            common+=["--reasoning","on","--reasoning-budget","64","--reasoning-format","deepseek"]
            if "--cache-ram" in helptext:common+=["--cache-ram","0"]
            r["runtime"]["reasoning_help"]=[l.strip() for l in helptext.splitlines() if "--reasoning" in l or "--cache-ram" in l]
            r["runtime"]["flags"]=common[3:]
            r["runtime"]["ngram_disk_requested"]="--ngram-on-disk" in common
            import threading
            def read_metrics(pid):
                values={}
                for line in Path(f"/proc/{pid}/status").read_text().splitlines():
                    k,_,v=line.partition(":")
                    if k in ("VmRSS","VmHWM","RssAnon","RssFile","VmSwap"):
                        values[k+"_bytes"]=int(v.split()[0])*1024
                for key in ("memory.current","memory.peak"):
                    p=Path("/sys/fs/cgroup")/key
                    if p.is_file():
                        v=p.read_text().strip()
                        if v.isdigit(): values["cgroup_"+key+"_bytes"]=int(v)
                return values
            profile=__K2_PROFILE__
            from itertools import permutations
            if profile=="thinking":
                edges=[("A","D"),("B","D"),("B","E"),("C","E"),("D","F"),("E","F")]
                n=sum(all(p.index(x)<p.index(y) for x,y in edges) for p in permutations("ABCDEF"))
                fresh=[("A","C"),("B","C"),("A","D"),("C","E"),("D","E"),("E","F")]
                k=sum(all(p.index(x)<p.index(y) for x,y in fresh) for p in permutations("ABCDEF"))
                tasks=[(3,"schedule_recovery","logic","Six tasks A,B,C,D,E,F each occur once. A before D, B before D and E, C before E, D and E before F. Count valid linear orders. Only the integer.",str(n)),(3,"new_schedule","logic","Six tasks A,B,C,D,E,F each occur once. A before C and D, B before C, C and D before E, E before F. Count valid linear orders. Only the integer.",str(k))]
                assert n==16
                # Two independent exact oracles: permutation enumeration and subset DP.
                def subset_dp(edges):
                    pre=[0]*6
                    for a,b in edges:pre[ord(b)-65]|=1<<(ord(a)-65)
                    dp=[0]*64;dp[0]=1
                    for mask in range(64):
                        for j in range(6):
                            if not (mask>>j)&1 and pre[j]&mask==pre[j]:dp[mask|(1<<j)]+=dp[mask]
                    return dp[63]
                assert subset_dp(edges)==n and subset_dp(fresh)==k
            else:
                tasks=[(1,"ru","math","Вычисли 17+28. Ответь только числом.","45"),(1,"en","logic","All glims are blue. No blue object is square. Can a glim be square? Answer yes or no only.","no")]
                if profile=="activation":tasks.extend([(1,"text","context","В документе перечислены три города: Ростов, Казань и Омск. Какой город указан вторым? Ответь одним словом.","Казань"),(1,"code","code","What does len([3,5,8,13]) return? Only the integer.","4")])
            r["benchmark"]={"protocol":"K2-022R-v1","profile":profile,"model_modified":False,"tasks":[{"level":l,"id":i,"domain":d,"prompt":p,"expected":e} for l,i,d,p,e in tasks],"planned_count":len(tasks)}
            def checkpoint(label,data):
                print("K2_CPU_PROGRESS "+json.dumps({"stage":label,**data},ensure_ascii=False),flush=True)
            checkpoint("hardware",{"cpu":r["cpu"],"ram":r["ram"],"model_bytes":r["model"]["iq1_total_bytes"],"runtime_flags":r["runtime"]["flags"]})
            def grade(content,expected):
                clean=content.strip()
                if not clean or ("<think>" in clean and "</think>" not in clean):return False
                if "</think>" in clean:clean=clean.rsplit("</think>",1)[-1].strip()
                if not clean:return False
                if expected is None:return None
                return clean.casefold().strip(" \t\r\n.!?*\"'")==expected.casefold()
            def memory_events():
                p=Path("/sys/fs/cgroup/memory.events")
                return {k:int(v) for k,v in (line.split() for line in p.read_text().splitlines())} if p.is_file() else {}
            def generate_suite(label,selected,threads=cores,context=512,budget=64,answer_budget=96,extra_env=None,model_path=None):
                before=memory_events()
                limit=len(selected)
                attempt={"label":label,"tests":[],"stage":"load","threads":threads,"context":context,"prompt_count":limit,"reasoning_budget":budget,"answer_reserve":answer_budget}
                args=common.copy()
                if model_path is not None:args[args.index("-m")+1]=str(model_path)
                for flag,v in (("--threads",threads),("--threads-batch",threads),("--ctx-size",context),("--reasoning-budget",budget)):
                    if flag in args:args[args.index(flag)+1]=str(v)
                r["inference"].setdefault("attempts",[]).append(attempt)
                proc=None; logpath=root/(label+".log"); stop=threading.Event(); sampler=None; peaks={}
                def sample():
                    while not stop.is_set():
                        try:
                            for k,v in read_metrics(proc.pid).items(): peaks[k]=max(peaks.get(k,0),v)
                        except (OSError,ValueError): pass
                        stop.wait(1)
                try:
                    with logpath.open("wb") as log:
                        proc=subprocess.Popen(args,env={**env,**(extra_env or {})},stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                        sampler=threading.Thread(target=sample,daemon=True);sampler.start()
                        begin=time.monotonic()
                        while time.monotonic()-begin<900 and time.monotonic()+180<experiment_deadline:
                            if proc.poll() is not None: break
                            try:
                                with urllib.request.urlopen("http://127.0.0.1:18089/health",timeout=3) as response:
                                    if response.status==200:
                                        attempt["server_ready"]=True
                                        break
                            except Exception:
                                pass
                            time.sleep(3)
                        attempt["load_seconds"]=round(time.monotonic()-begin,2)
                        if not attempt.get("server_ready"): raise RuntimeError("server load failed")
                        attempt["stage"]="generate"
                        checkpoint("server_ready",{"label":label,"load_seconds":attempt["load_seconds"],"threads":threads,"context":context})
                        for level,test,domain,prompt,expected in selected:
                            if time.monotonic()+180>experiment_deadline:break
                            messages=[{"role":"system","content":("Use exact subset dynamic programming. Define F(S) for the set of already scheduled tasks, F(empty)=1; extend S by one task whose predecessors are all in S. Compute each reachable state once, sum counts for the full set, verify the final count. Give only the integer." if profile=="thinking" else "Solve carefully and give only the requested final answer.")},{"role":"user","content":prompt}]
                            payload={"messages":messages,"max_tokens":budget+answer_budget,"temperature":0,"seed":12345,"stream":False,"chat_template_kwargs":{"enable_thinking":True},"logprobs":True,"top_logprobs":5}
                            rec={"id":test,"level":level,"domain":domain,"prompt":prompt,"expected":expected,"reasoning_budget":budget,"answer_reserve":answer_budget}
                            start=time.monotonic()
                            try:
                                req=urllib.request.Request("http://127.0.0.1:18089/v1/chat/completions",data=json.dumps(payload).encode(),headers={"Content-Type":"application/json"})
                                with urllib.request.urlopen(req,timeout=min(4800,max(20,experiment_deadline-time.monotonic()-45))) as response:out=json.load(response)
                                choice=out["choices"][0];msg=choice.get("message",{});content=str(msg.get("content") or "")
                                n=out.get("usage",{}).get("completion_tokens",0);elapsed=time.monotonic()-start
                                rec.update({"content":content,"reasoning_content":msg.get("reasoning_content"),"tokens_predicted":n,"stop_type":choice.get("finish_reason"),"elapsed_seconds":round(elapsed,3),"tokens_per_second":n/max(elapsed,.001),"correct":grade(content,expected),"probabilities_sha256":hashlib.sha256(json.dumps(choice["logprobs"],sort_keys=True).encode()).hexdigest() if choice.get("logprobs") else None})
                            except urllib.error.HTTPError as e:rec.update({"http_error":e.code,"content":"","tokens_predicted":0,"correct":False})
                            except Exception as e:rec.update({"error_type":type(e).__name__,"content":"","tokens_predicted":0,"correct":False})
                            # Separate a strict-format score from substantive numeric correctness.
                            # Only accept a standalone value or an explicit final-answer marker.
                            content=rec.get("content","").strip()
                            rec["strict_correct"]=bool(rec.get("correct"))
                            clean=content.strip(" \t\r\n.!?*\"'")
                            if not rec["strict_correct"]:
                                match=re.search(r"(?im)(?:^|\n)\s*(?:\*\*)?(?:answer|final answer|ответ|итог)\s*:\s*([^\n]+)\s*$",content)
                                if match:clean=match.group(1).strip(" \t\r\n.!?*\"'")
                            rec["correct"]=rec["strict_correct"] or clean.casefold()==expected.casefold()
                            rec["elapsed_seconds"]=round(time.monotonic()-start,3)
                            reason=rec.pop("reasoning_content",None) or ""
                            rec["reasoning_chars"]=len(reason)
                            rec["reasoning_sha256"]=hashlib.sha256(reason.encode()).hexdigest() if reason else None
                            rec["thinking_confirmed"]=bool(reason.strip())
                            rec["final_answer_complete"]=bool(rec.get("content","").strip()) and rec.get("stop_type")=="stop"
                            attempt["tests"].append(rec)
                            checkpoint("generation",{"label":label,**rec})
                            if proc.poll() is not None or rec.get("error_type") in ("TimeoutError","socket.timeout"):break
                        attempt["stage"]="complete"
                        attempt["generation_ok"]=len(attempt["tests"])==limit and all(x.get("thinking_confirmed") and x.get("final_answer_complete") for x in attempt["tests"])
                        attempt["objective_correct"]=sum(x.get("correct") is True for x in attempt["tests"])
                        attempt["objective_total"]=sum(x["expected"] is not None for x in attempt["tests"])
                except Exception as e:
                    attempt["error_type"]=type(e).__name__
                finally:
                    stop.set()
                    if sampler: sampler.join(timeout=3)
                    attempt["peak_memory"]=peaks
                    attempt["exit_before_cleanup"]=proc.poll() if proc is not None else None
                    attempt["memory_events_delta"]={k:v-before.get(k,0) for k,v in memory_events().items()}
                    if proc and proc.poll() is None:
                        os.killpg(proc.pid,signal.SIGTERM)
                        try: proc.wait(timeout=15)
                        except subprocess.TimeoutExpired:
                            os.killpg(proc.pid,signal.SIGKILL); proc.wait(timeout=10)
                    if logpath.is_file():
                        with logpath.open("rb") as fp:
                            fp.seek(0 if logpath.stat().st_size<16*1024*1024 else max(0,logpath.stat().st_size-16*1024*1024))
                            lines=fp.read().decode("utf-8",errors="replace").splitlines()
                        if not attempt.get("server_ready"):
                            attempt["loader_tail"]=[line[:300] for line in lines[-12:] if "http" not in line.lower() and "token" not in line.lower()]
                        all_native=[line[:300] for line in lines if "K22_ARCHIVE_KERNEL" in line]
                        attempt["native_archive_markers"]=all_native[-20:]
                        attempt["native_matrix_ids"]=sorted({int(re.search(r"matrix=(\d+)",line).group(1)) for line in all_native if re.search(r"matrix=(\d+)",line)})
                        attempt["native_last_counter"]=all_native[-1] if all_native else None
                        attempt["ple_path_markers"]=[line[:250] for line in lines if "K22_NGRAM_PATH" in line or "K22_PLE_IDS" in line][-40:]
                        attempt["ngram_gather_markers"]=[line[:200] for line in lines if "K21_NGRAM_GATHER" in line][-20:]
                        attempt["diagnostic_tail"]=[line[:300] for line in lines if any(x in line.lower() for x in ("error","failed","out of memory","alloc","model size","mmap","fit_params"))][-15:]
                checkpoint("suite_summary",{("phase" if k=="stage" else k):v for k,v in attempt.items() if k!="tests"})
                return attempt
            primary=[]
            if profile in ("runtime","multi","physical"):
                import numpy as np,struct
                import zstandard as zstd
                from gguf import GGUFReader
                shard=next(modeldir/e["path"] for e in manifest if "-00002-of-" in e["path"])
                names=["blk.4.ffn_down_exps.weight","blk.6.ffn_down_exps.weight","blk.4.ffn_gate_exps.weight","blk.4.ffn_up_exps.weight","blk.6.ffn_gate_exps.weight","blk.6.ffn_up_exps.weight"]
                names+=["blk."+str(l)+".ffn_"+k+"_exps.weight" for l in (8,10) for k in ("down","gate","up")]
                sizes=[235929600,235929600,268697600,268697600,216268800,216268800]+[235929600,216268800,216268800]*2
                bsizes=[18,18,82,82,66,66]+[18,66,66]*2
                reader=GGUFReader(str(shard))
                targets=range(12) if profile=="multi" else range(1)
                archives={}
                for i in targets:
                    tensor=next(t for t in reader.tensors if t.name==names[i])
                    size=int(tensor.n_bytes);offset=int(tensor.data_offset);bs=bsizes[i]
                    assert size==sizes[i] and size%bs==0 and int(np.prod(tensor.shape))==838860800
                    # Align the compressed block with an entire expert.
                    step=size//512
                    assert step%bs==0 and 0<step<=1048576
                    if profile=="physical":
                        assert sparse_record and offset==sparse_record["offset"]
                        archive=Path(sparse_record["archive"])
                        archives[i]={"id":i,"name":names[i],"path":str(archive),"offset":offset,"source_bytes":size,"archive_bytes":archive.stat().st_size,"source_sha256":sparse_record["regions"][0]["sha256"],"byte_exact":True,"step":step}
                        checkpoint("native_archive_prepared",archives[i]);continue
                    archive=root/("matrix-"+str(i)+".k22x");h=hashlib.sha256();restored=hashlib.sha256()
                    c=zstd.ZstdCompressor(level=9);d=zstd.ZstdDecompressor()
                    with shard.open("rb") as src,archive.open("wb") as out:
                        src.seek(offset);count=(size+step-1)//step
                        out.write(struct.pack("<4sQIII",b"K22X",size,step,count,bs))
                        for j in range(count):
                            raw=src.read(min(step,size-j*step));assert len(raw)%bs==0 and raw
                            plane=np.frombuffer(raw,np.uint8).reshape(-1,bs).T.copy().tobytes()
                            enc=c.compress(plane);mode=int(len(enc)<len(raw));data=enc if mode else raw
                            rec=np.frombuffer(d.decompress(data),np.uint8).reshape(bs,-1).T.copy().tobytes() if mode else data
                            assert raw==rec;h.update(raw);restored.update(rec)
                            out.write(struct.pack("<BI",mode,len(data)));out.write(data)
                        assert h.digest()==restored.digest()
                        if i==0:assert h.hexdigest()=="ed0d09809a6cdc93529a434f2dfa64b63bf6d63bb1094291f986470041584ebc"
                        if i==1:assert h.hexdigest()=="a6021f46962f8fdbaaef5a4148aab70332cdffdb6287f7c1e3c972b3cad548d7"
                        out.write(h.digest())
                    archives[i]={"id":i,"name":names[i],"path":str(archive),"offset":offset,"source_bytes":size,"archive_bytes":archive.stat().st_size,"archive_bpp":8*archive.stat().st_size/838860800,"source_sha256":h.hexdigest(),"byte_exact":True,"step":step}
                    checkpoint("native_archive_prepared",archives[i])
                del tensor,reader
                def parity(base,alt,required,selected):
                    b0={x["id"]:x for x in base["tests"]};b1={x["id"]:x for x in alt["tests"]}
                    ids=sorted(b0.keys()&b1.keys())
                    same=[i for i in ids if all(b0[i].get(k)==b1[i].get(k) for k in ("content","reasoning_sha256","tokens_predicted","probabilities_sha256")) and b0[i].get("final_answer_complete") and b1[i].get("final_answer_complete") and b0[i].get("correct") is True and b1[i].get("correct") is True and b0[i].get("probabilities_sha256") is not None and b1[i].get("probabilities_sha256") is not None and b0[i].get("reasoning_sha256") is not None and b1[i].get("reasoning_sha256") is not None]
                    bt=sum(x.get("elapsed_seconds",0) for x in base["tests"] if x["id"] in ids)
                    at=sum(x.get("elapsed_seconds",0) for x in alt["tests"] if x["id"] in ids)
                    tokens=sum(x.get("tokens_predicted",0) for x in alt["tests"] if x["id"] in ids)
                    seen=set(alt.get("native_matrix_ids",[]))
                    return {"label":alt["label"],"required_matrices":required,"observed_matrices":sorted(seen),"paired":len(ids),"exact_generation_matches":len(same),"reference_seconds":bt,"archive_seconds":at,"reference_tokens_per_second":tokens/max(bt,.001),"archive_tokens_per_second":tokens/max(at,.001),"kernel_counter":alt.get("native_last_counter"),"accepted":bool(len(ids)==len(selected)==len(same) and set(required)<=seen)}
                def archive_env(ids,cache):
                    return {"K22_TARGET":"1","K22_CACHE_MIB":str(cache),**{"K22_A"+str(i):archives[i]["path"] for i in ids}}
                # For multi and physical: smaller deterministic probes
                # permit several independent server loads within budget.
                selected=tasks if profile in ("runtime","physical") and not __K2_SMOKE__ else tasks[:1]
                if profile=="physical":
                    # First execute directly from the sparse shard. Then restore
                    # only the omitted range in place for independent reference.
                    alt=generate_suite("archive_sparse",selected,context=512,budget=64,answer_budget=96,extra_env=archive_env([0],32))
                    primary.extend(alt["tests"])
                    physical={k:v for k,v in sparse_record.items() if k not in ("url","archive")}
                    checkpoint("physical_storage_measurement",physical)
                    phase="restore_reference_range"
                    off=sparse_record["offset"];length=sparse_record["length"]
                    h=hashlib.sha256()
                    with requests.get(sparse_record["url"],headers={"Range":f"bytes={off}-{off+length-1}","Accept-Encoding":"identity"},stream=True,timeout=(30,180)) as resp:
                        assert resp.status_code==206 and resp.headers.get("Content-Range","").startswith(f"bytes {off}-{off+length-1}/")
                        with shard.open("r+b") as dst:
                            dst.seek(off);left=length
                            while left:
                                data=resp.raw.read(min(left,8*1024*1024));assert data
                                dst.write(data);h.update(data);left-=len(data)
                            dst.flush();os.fsync(dst.fileno())
                    assert h.hexdigest()==archives[0]["source_sha256"]
                    with shard.open("rb") as verify: restored_sha=hashlib.file_digest(verify,"sha256").hexdigest()
                    assert restored_sha==sparse_record["source_sha256"]
                    physical["restored_full_shard_sha256"]=restored_sha
                    physical["net_allocated_saving"]=shard.stat().st_blocks*512-physical["allocated_bytes"]-physical["archive_allocated"]
                    phase="reference_generation"
                    base=generate_suite("reference_restored",selected,context=512,budget=64,answer_budget=96,extra_env={"K22_TARGET":"1"})
                    primary.extend(base["tests"]);v=parity(base,alt,[0],selected);checks=[v]
                    physical.update({"parity":v,"physical_storage_gate_passed":bool(v["accepted"] and physical["net_allocated_saving"]>0),"reference_restored_in_place":True})
                    r["physical_storage"]=physical;checkpoint("physical_storage_validation",physical)
                else:
                    base=generate_suite("reference",selected,context=512,budget=64,answer_budget=96,extra_env={"K22_TARGET":"1"})
                    primary.extend(base["tests"]);checks=[]
                    if base.get("generation_ok"):
                        if profile=="runtime":
                            for cache in ((32,) if __K2_SMOKE__ else (32,64,128,256)):
                                if time.monotonic()+540>experiment_deadline:break
                                alt=generate_suite("cache_"+str(cache),selected,context=512,budget=64,answer_budget=96,extra_env=archive_env([0],cache))
                                primary.extend(alt["tests"]);check=parity(base,alt,[0],selected);check["cache_mib"]=cache
                                checks.append(check);checkpoint("cache_validation",check)
                                if not check["accepted"]:break
                        elif profile=="multi":
                            # Sequential acceptance: do not advance after a failed gate.
                            for i in range(12):
                                if time.monotonic()+420>experiment_deadline:break
                                enabled=list(range(i+1))
                                alt=generate_suite("multi_"+str(i+1),selected,context=512,budget=64,answer_budget=96,extra_env=archive_env(enabled,128))
                                primary.extend(alt["tests"]);check=parity(base,alt,enabled,selected)
                                checks.append(check);checkpoint("multi_validation",check)
                                if not check["accepted"]:break
                expected_checks={"multi":12,"physical":1,"runtime":1 if __K2_SMOKE__ else 4}[profile]
                r["native_validation"]={"profile":profile,"checks":checks,"expected_checks":expected_checks,"accepted_checks":sum(x["accepted"] for x in checks),"inference_from_archive_verified":any(x["accepted"] for x in checks),"full_model_packed":False}
                checkpoint("native_validation",r["native_validation"])
            elif profile=="activation":
                import struct,base64,numpy as np
                trace=root/"ngram-trace.bin";ids_file=root/"ple-ids.bin"
                attempt=generate_suite("real_ple_trace",tasks,context=512,budget=64,answer_budget=96,extra_env={"K21_TRACE":str(trace),"K22_PLE_IDS":str(ids_file)})
                primary=attempt["tests"];rows=[]
                observed=np.fromfile(ids_file,dtype="<i4") if ids_file.is_file() else np.empty(0,dtype=np.int32)
                checkpoint("ple_row_ids",{"count":int(observed.size),"unique":int(np.unique(observed).size),"first_ids":observed[:32].tolist(),"markers":attempt.get("ple_path_markers",[])})
                if trace.is_file():
                    raw=trace.read_bytes();width=32+256*4
                    assert len(raw)%width==0
                    for off in range(0,len(raw),width):
                        row,byte_off,nc,at=struct.unpack_from("<QQQQ",raw,off);take=min(nc,256)
                        values=raw[off+32:off+32+take*4];v=np.frombuffer(values,dtype="<f4")
                        assert np.isfinite(v).all() and at+take<=nc
                        item={"row_id":row,"tensor_byte_offset":byte_off,"row_width":nc,"sample_start":at,"samples":take,"rms":float(np.sqrt(np.mean(v.astype(np.float64)**2))),"values_f32_b64":base64.b64encode(values).decode(),"evidence":"actual_CPU_get_rows_output"}
                        rows.append(item);checkpoint("ngram_real_row",item)
                # If the special lazy backend bypasses CPU gather,
                # reconstruct only actual requested rows from source.
                # These are observed-row weight values, NOT measured
                # downstream activations.
                if not rows and observed.size and time.monotonic()+180<experiment_deadline:
                    from gguf import GGUFReader,GGMLQuantizationType
                    from gguf.quants import dequantize
                    shard=next(modeldir/e["path"] for e in manifest if "-00003-of-" in e["path"])
                    reader=GGUFReader(str(shard));tensor=next(t for t in reader.tensors if t.name=="per_layer_token_embd.weight")
                    shape=[int(z) for z in tensor.shape];offset=int(tensor.data_offset);nc=shape[0]
                    assert len(shape)==2 and nc%32==0 and int(tensor.n_bytes)==28800138240
                    assert int(tensor.tensor_type)==int(GGMLQuantizationType.IQ4_NL)
                    rowbytes=nc//32*18
                    for row,count in sorted(zip(*np.unique(observed,return_counts=True)),key=lambda x:-x[1])[:256]:
                        row=int(row);assert 0<=row<shape[1]
                        take=min(nc,256)
                        with shard.open("rb") as inp:
                            inp.seek(offset+row*rowbytes);raw=inp.read(take//32*18)
                        v=dequantize(np.frombuffer(raw,np.uint8).reshape(1,-1),GGMLQuantizationType.IQ4_NL).reshape(-1).astype("<f4")
                        assert v.size==take and np.isfinite(v).all()
                        item={"row_id":row,"tensor_byte_offset":row*rowbytes,"row_width":nc,"sample_start":0,"samples":take,"frequency":int(count),"rms":float(np.sqrt(np.mean(v.astype(np.float64)**2))),"values_f32_b64":base64.b64encode(v.tobytes()).decode(),"evidence":"actual_runtime_requested_row_source_dequantized"}
                        rows.append(item);checkpoint("ngram_real_row",item)
                r["real_activation"]={"observed_requested_ids":int(observed.size),"unique_requested_ids":int(np.unique(observed).size),"observed_rows":len(rows),"unique_rows":len({x["row_id"] for x in rows}),"sample_values":sum(x["samples"] for x in rows),"trace_confirmed":bool(rows),"actual_gather_outputs":sum(x["evidence"]=="actual_CPU_get_rows_output" for x in rows),"source_dequantized_rows":sum(x["evidence"]=="actual_runtime_requested_row_source_dequantized" for x in rows),"gather_markers":attempt.get("ngram_gather_markers",[]),"path_markers":attempt.get("ple_path_markers",[]),"note":"Actual observed runtime row IDs; distinguish measured gather values from source reconstruction. No downstream activation or gradient claim."}
                checkpoint("ngram_trace_summary",r["real_activation"])
            else:
                attempt=generate_suite("thinking_recovery",tasks,context=4096,budget=1024,answer_budget=192)
                primary=attempt["tests"]
            r["benchmark"]["primary"]=primary
            r["benchmark"]["attempted_total"]=len(primary)
            r["benchmark"]["correct_total"]=sum(x.get("correct") is True and x.get("final_answer_complete") is True for x in primary)
            r["benchmark"]["complete_total"]=sum(x.get("final_answer_complete") is True for x in primary)
            r["inference"]["stage"]="complete"
            checkpoint("benchmark_summary",{k:v for k,v in r["benchmark"].items() if k not in ("tasks","primary")})
    except Exception as e:
        import traceback
        r["runtime"]["error_type"]=type(e).__name__
        r["runtime"]["error_message"]=str(e)[:800]
        r["runtime"]["error_errno"]=getattr(e,"errno",None)
        r["runtime"]["error_phase"]=locals().get("phase",r.get("inference",{}).get("stage","unknown"))
        r["runtime"]["traceback"]=traceback.format_exc(limit=6)[-4000:]
        # Retain completed attempts even if a later phase fails.
        r.setdefault("benchmark",{})["attempted_total"]=sum(len(x.get("tests",[])) for x in r.get("inference",{}).get("attempts",[]))
        print("K2_CPU_PROGRESS "+json.dumps({"stage":"corrective_error","error_type":type(e).__name__,"message":str(e)[:800],"errno":getattr(e,"errno",None),"phase":r["runtime"]["error_phase"],"traceback":r["runtime"]["traceback"]},ensure_ascii=False),flush=True)
r["nonce"]=__PROBE_NONCE_VALUE__
