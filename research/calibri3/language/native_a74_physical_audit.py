"""A7.4b: verify actual physical A7.3 updates before causal ablations.
Only pinned artifacts are read. No model execution, training or promotion.
"""
import argparse
import hashlib
import json
import math
import struct
import subprocess
import tempfile
from pathlib import Path
from .native_a74_output_diagnosis import PIN, require

FIELDS = {"router":48,"role_mix":8,"morph_scale":8,"affinity_gate":8,
          "trust":8,"bilinear":2048,"struct_bilinear":8192}
GT = set(range(20486,20491)) | set(range(20498,20503))

def digest(data):
    return hashlib.sha256(data).hexdigest()

def records(raw):
    require(raw[:12] == struct.pack("<4sII",b"C3PK",1,409), "bank header")
    p=12
    result=[]
    for _ in range(409):
        o,i,b,n=struct.unpack_from("<IIII",raw,p)
        require(i%8==0 and 1<=b<=5 and n==(o*(i//8)*b+7)//8,"bank layout")
        start=p+16; end=start+n+(1<<b)*16+o*2
        result.append((start,b,o*(i//8)))
        p=end
    require(p==len(raw),"bank length")
    return result

def reconstruct_bank(old,new,moves):
    require(len(old)==len(new),"bank size")
    rec=records(old)
    require(records(new)==rec,"bank layout changed")
    expected=bytearray(old); seen=set(); details=[]
    for m in moves:
        index,group,value=m["matrix"],m["group"],m["new_code"]
        layer=m["layer"]
        require(7<=layer<=12 and index in range(223+34*(layer-7),239+34*(layer-7),3),"not an FFN-down matrix")
        require(index not in seen,"duplicate matrix")
        seen.add(index)
        start,b,n=rec[index]
        require(0<=group<n and 0<=value<1<<b,"bad code")
        pos=group*b
        previous=0
        for bit in range(b):
            byte=start+(pos+bit)//8; shift=(pos+bit)%8
            previous|=((expected[byte]>>shift)&1)<<bit
            expected[byte]=(expected[byte]&~(1<<shift))|(((value>>bit)&1)<<shift)
        require(previous!=value,"unchanged code")
        details.append({"matrix":index,"layer":layer,"group":group,"old_code":previous,"new_code":value})
    require(expected==new,"unreported packed bank change")
    return details

def graph_layout():
    root=Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory() as d:
        src=Path(d)/"layout.c";exe=Path(d)/"layout"
        lines=['#include "native_nra_graph.h"','#include <stdio.h>','int main(void){',
               'printf("%zu\\n",sizeof(NraProjector)+sizeof(NraGraphPlan));']
        for field in FIELDS:
            lines.append(f'printf("{field} %zu %zu\\n",sizeof(NraProjector)+offsetof(NraGraphPlan,{field}),sizeof(((NraGraphPlan*)0)->{field}));')
        src.write_text("\n".join(lines+["return 0;}"]))
        subprocess.run(["cc","-I",str(root),str(src),"-o",str(exe)],check=True)
        rows=subprocess.check_output([str(exe)],text=True).splitlines()
    offsets={}
    for line in rows[1:]:
        field,off,n=line.split();off,n=int(off),int(n)
        require(n==4*FIELDS[field] and off%4==0,"NRA field ABI")
        offsets[field]=(off,n)
    require(set(offsets)==set(FIELDS) and offsets["router"]==(62632,192),"NRA layout mismatch")
    return int(rows[0]),offsets

def float_changes(old,new,fields):
    require(len(old)==len(new),"sidecar size")
    rebuilt=bytearray(old); result={}
    for name,(offset,n) in fields.items():
        a=old[offset:offset+n];b=new[offset:offset+n]
        require(len(a)==len(b)==n and n%4==0,"bad range")
        va=struct.unpack("<"+"f"*(n//4),a);vb=struct.unpack("<"+"f"*(n//4),b)
        require(all(math.isfinite(x) for x in (*va,*vb)),"nonfinite parameter")
        result[name]={"changed":sum(x!=y for x,y in zip(va,vb)),
                      "max_abs_delta":max((abs(x-y) for x,y in zip(va,vb)),default=0.)}
        rebuilt[offset:offset+n]=b
    require(rebuilt==new,"unreported sidecar change")
    return result

def audit(a71,a73):
    p=json.loads((a71/"A71_REPORT.json").read_text())
    r=json.loads((a73/"A73_REPORT.json").read_text())
    require(r["stage"]=="A7.3" and r["parent_run"]==46502528681 and p["stage"]=="A7.1","ancestry")
    require(all(r[k]==v for k,v in PIN.items()) and all(r["gates"].values()),"candidate identity")
    require(r["before"]==p["after"],"generation ancestry")
    data={}
    for key,suffix in (("bank","BANK.c3pk"),("gt","GT.bin"),("graph","NRA_GRAPH.bin")):
        old=(a71/("A71_"+suffix)).read_bytes();new=(a73/("A73_"+suffix)).read_bytes()
        require(digest(old)==p[key+"_sha"]==r["parent_"+key+"_sha"],"parent hash")
        require(digest(new)==r[key+"_sha"],"candidate hash")
        data[key]=(old,new)
    selected=r["fit"]["selected_update"]
    moves=reconstruct_bank(*data["bank"],selected["moves"])
    require(len(moves)==4 and sorted({m["layer"] for m in moves})==selected["layers_changed"],"move count")
    gt=float_changes(*data["gt"],{str(i):(4*i,4) for i in sorted(GT)})
    size,fields=graph_layout()
    require(len(data["graph"][0])==size,"NRA size")
    nra=float_changes(*data["graph"],fields)
    require(sum(x["changed"] for x in gt.values())==selected["gt_changed"],"GT changes")
    require(sum(x["changed"] for x in nra.values())==selected["nra_changed"],"NRA changes")
    return {"stage":"A7.4b","source_run":46509263403,"parent_run":46502528681,
            "bank_moves":moves,"gt":gt,"nra":nra,"bpp":r["bpp"],
            "physical_scope_verified":True,"training_performed":False,"candidate_accepted":False,
            "limitations":"Verified bytes and reported scope only; causal semantic effects require matched native ablation."}

def main():
    p=argparse.ArgumentParser()
    for k in ("a71","a73","out"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args()
    require(not a.out.exists(),"output exists")
    r=audit(a.a71,a.a73)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    payload=json.dumps(r,allow_nan=False)
    a.out.write_text(payload+"\n")
    print("A74B_REPORT",payload,flush=True)

if __name__=="__main__":main()
