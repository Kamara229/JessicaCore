"""Exercise the generated workload, CPU hook, and isolated client without Kaggle."""
import tempfile, subprocess, struct, os, hashlib, base64, json
from pathlib import Path
import k37prepare as p
for phase in ("pilot","ple","moe"):
    source=p.build(phase,None if phase=="pilot" else {"phase":"pilot","tests_sha256":"test"})
    s=source.replace('__PROBE_NONCE_VALUE__',"'test'").replace('__BENCHMARK_SECONDS__','3600')
    compile(s,"payload","exec")
    g={}
    exec(s.split("import threading\n_stop37")[0],g)
    assert g["phase"]==phase and g["r"]["phase"]==phase and len(g["TASKS37"])==48
    assert g["evaluate37"](g["TASKS"][3],"3")["correct"]
    seed=g["inputs"]["seed"]
    assert hashlib.sha256(base64.b64decode(seed["book_b64"])).hexdigest()==seed["book_sha256"]
    a=dict(runtime_verified=True,results=[dict(id="x",domain="x",correct=True)],completed=1,planned=1,correct=1)
    b=dict(a,results=[dict(id="x",domain="x",correct=False)],correct=0)
    assert g["compare37"](a,a)["quality_passed"] and g["compare37"](a,b)["lost"]==["x"]
    assert not g["compare37"](a,dict(a,runtime_verified=False))["quality_passed"]
client=p.client37()
assert "K37_STALLED" in client and "SESSION_CANCEL_ACCEPTED" in client
assert "cpu-checkpoint.json" in client
prefix=r"""
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <errno.h>
#include <string.h>
#include <assert.h>
typedef uint16_t ggml_bf16_t;
#define GGML_ASSERT assert
enum { GGML_TYPE_I32, GGML_TYPE_F32, GGML_TYPE_BF16 };
struct ggml_compute_params { int ith; void *threadpool; };
struct ggml_tensor { struct ggml_tensor *src[3]; int type; int64_t ne[3]; size_t nb[3]; void *data; char name[64]; };
static void ggml_barrier(void *p){(void)p;}
static void ggml_cpu_bf16_to_fp32(const ggml_bf16_t *a, float *b, int n){(void)a;(void)b;(void)n;abort();}
"""
main=r"""
int main(void){
 struct ggml_compute_params p={0};
 float x0[]={1,2,3}, y[]={88,99};
 int32_t id[]={2};
 struct ggml_tensor w={.ne={3,2,512},.name="blk.4.ffn_up_exps.weight"};
 struct ggml_tensor x={.type=GGML_TYPE_F32,.ne={3,1,1},.nb={4,12,12},.data=x0};
 struct ggml_tensor ids={.type=GGML_TYPE_I32,.ne={1,1,1},.nb={4,4,4},.data=id};
 struct ggml_tensor dst={.src={&w,&x,&ids},.type=GGML_TYPE_F32,.ne={2,1,1},.nb={4,8,8},.data=y};
 kamara37_mmid(&p,&dst);
 assert(y[0]==88 && y[1]==99);
 setenv("K37_TRACE","trace.bin",1);setenv("K37_SLICES",".",1);
 kamara37_mmid(&p,&dst);
 assert(y[0]==14 && y[1]==32);
 return 0;
}
"""
with tempfile.TemporaryDirectory() as d:
    root=Path(d)
    path=root/"ggml/src/ggml-cpu/ggml-cpu.c"
    path.parent.mkdir(parents=True)
    path.write_text(prefix+"static void ggml_compute_forward_mul_mat_id_scale(const struct ggml_compute_params *params,struct ggml_tensor *dst){}\n"+main)
    g["patch_moe37"](root)
    (root/"4_up_2.bin").write_bytes(struct.pack("<6f",1,2,3,4,5,6))
    subprocess.run(["gcc","-std=gnu11",str(path),"-o","smoke"],cwd=d,check=True)
    subprocess.run(["./smoke"],cwd=d,check=True)
    tr=g["read37"](root/"trace.bin")
    assert tr[4,"up",2][0].tolist()==[1,2,3]
print("K37_INTEGRATION_OK")
