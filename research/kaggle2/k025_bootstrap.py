"""Run experiment in a clean Python interpreter with isolated numerical packages."""
import tempfile, subprocess, sys, os, json, time
from pathlib import Path
def run_isolated(code, seconds):
    start=time.monotonic()
    with tempfile.TemporaryDirectory(prefix="k25-isolated-",dir="/tmp") as work:
        root=Path(work); deps=root/"deps"; result=root/"result.json"
        env=os.environ.copy()
        env.update({"PYTHONPATH":str(deps),"OPENBLAS_NUM_THREADS":"4","OMP_NUM_THREADS":"4","MKL_NUM_THREADS":"4"})
        pins=["numpy==2.2.6","scipy==1.15.3","scikit-learn==1.6.1","zstandard==0.23.0"]
        # Never change packages loaded by the current Jupyter kernel.
        subprocess.run([sys.executable,"-m","pip","install","--quiet","--only-binary=:all:","--target",str(deps),*pins],check=True,timeout=240)
        test="import numpy,scipy,sklearn,zstandard; from scipy.spatial import cKDTree; from sklearn.cluster import MiniBatchKMeans; import numpy as np; x=np.arange(20,dtype=np.float32).reshape(10,2); cKDTree(x).query(x); MiniBatchKMeans(n_clusters=2,n_init=1).fit(x); print(numpy.__version__,scipy.__version__,sklearn.__version__)"
        out=subprocess.check_output([sys.executable,"-c",test],env=env,text=True,timeout=60)
        print("K25_ISOLATED_DEPS_OK",out.strip(),flush=True)
        budget=int(seconds-(time.monotonic()-start))-20
        if budget<1200:raise RuntimeError("insufficient experiment time after dependency check")
        # Replace the one literal time budget injected by the caller.
        old="experiment_deadline=time.monotonic()+"+str(seconds)
        assert code.count(old)==1
        code=code.replace(old,"experiment_deadline=time.monotonic()+"+str(budget))
        script=root/"experiment.py"
        script.write_text(code+"\nfrom pathlib import Path\nPath("+repr(str(result))+").write_text(json.dumps(r))\n")
        with subprocess.Popen([sys.executable,"-u",str(script)],env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1) as proc:
            for line in proc.stdout:
                print(line,end="",flush=True)
            if proc.wait()!=0:raise RuntimeError("isolated experiment process failed")
        return json.loads(result.read_text())
