"""Offline exact L8 down-expert codebook shadow and derivative test.
Usage: python portable_risl_codebook_shadow.py PORTABLE_F55_DIRECTORY CAPTURE_DIRECTORY
No physical training; local synthetic objective only.
"""
import argparse,hashlib,json,struct,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('root',type=Path);parser.add_argument('out',type=Path);args=parser.parse_args();root=args.root.resolve();out=args.out.resolve()
    m=json.loads((root/'manifest.json').read_text());assert all(sha(root/n)==v for n,v in m['sha256'].items())
    report=json.loads((out/'CAPTURE_REPORT.json').read_text());assert report['bitwise_native_parity'] and sha(out/'GATES.bin')==report['gate_sha256'] and sha(out/'CAPTURE.bin')==report['capture_sha256']
    torch.set_num_threads(2);torch.manual_seed(20261207)
    gates=torch.tensor(np.fromfile(out/'GATES.bin','<f4').reshape(30,6,1536));native=torch.tensor(np.fromfile(out/'CAPTURE.bin','<f4').reshape(30,6*320+352)[:,:1920].copy().reshape(30,6,320));raw=(root/'BANK.c3pk').read_bytes();pos=12;recs=[]
    for i in range(409):
        r,c,b,n=struct.unpack_from('<4I',raw,pos);start=pos+16;cent=start+n;sc=cent+16*(1<<b);end=sc+2*r;recs.append((r,c,b,start,cent,sc,end));pos=end
    assert pos==len(raw);mids=struct.unpack_from('<34I',(root/'CORE.bin').read_bytes(),12+7*(34+640)*4)[16:][2::3]
    centers=[];scales=[];codes=[]
    for i in mids:
        r,c,b,start,cent,sc,end=recs[i];assert (r,c)==(320,1536);p=np.frombuffer(raw[start:cent]+b'\0','u1').astype(np.uint16);q=np.arange(r*(c//8))*b;k=((p[q//8]|(p[q//8+1]<<8))>>(q%8))&((1<<b)-1)
        codes.append(torch.tensor(k.astype(np.int64).reshape(r,c//8)));centers.append(torch.tensor(np.frombuffer(raw[cent:sc],'<f2').astype('f4').reshape(1<<b,8),requires_grad=True));scales.append(torch.tensor(np.frombuffer(raw[sc:end],'<f2').astype('f4'),requires_grad=True))
    def forward(cs,ss):return torch.stack([F.linear(gates[:,j],cs[j][codes[j]].reshape(320,1536)*ss[j][:,None]) for j in range(6)],1)
    t=time.perf_counter();pred=forward(centers,scales);err=float((pred-native).abs().max().detach());assert err<.002,err
    rng=torch.Generator().manual_seed(20261207);target=native+torch.randn(native.shape,generator=rng)*.01
    loss=(pred-target).square().mean();grads=torch.autograd.grad(loss,centers+scales);assert all(torch.isfinite(g).all() for g in grads)
    cd=[p.detach().double() for p in centers];sd=[p.detach().double() for p in scales];gd=gates.double();td=target.double();cd[0].requires_grad_(True)
    def loss64(c):
        pp=torch.stack([F.linear(gd[:,j],(c if j==0 else cd[j])[codes[j]].reshape(320,1536)*sd[j][:,None]) for j in range(6)],1);return (pp-td).square().mean()
    a=torch.autograd.grad(loss64(cd[0]),cd[0])[0];flat=int(a.abs().argmax());ii=np.unravel_index(flat,a.shape);step=1e-5;plus=cd[0].detach().clone();minus=plus.clone();plus[ii]+=step;minus[ii]-=step;fd=float((loss64(plus)-loss64(minus))/(2*step));analytic=float(a[ii]);assert abs(fd-analytic)<1e-8
    assert all(sha(root/n)==v for n,v in m['sha256'].items());r={'stage':'RISL-L8-codebook-shadow-preflight','parent_sha':sha(root/'BANK.c3pk'),'matrices':list(mids),'prompts':30,'native_expert_max_abs_error':err,'center_parameters':sum(v.numel() for v in centers),'scale_parameters':sum(v.numel() for v in scales),'center_gradient_norm':float(torch.cat([g.flatten() for g in grads[:6]]).norm()),'scale_gradient_norm':float(torch.cat([g.flatten() for g in grads[6:]]).norm()),'finite_difference':fd,'analytic':analytic,'abs_error':abs(fd-analytic),'seconds':time.perf_counter()-t,'synthetic_objective_only':True,'training_performed':False,'candidate_accepted':False,'dev_scored':False,'exam_accessed':False};p=out/'SHADOW_REPORT.tmp';p.write_text(json.dumps(r,indent=2));p.replace(out/'SHADOW_REPORT.json');print(json.dumps(r,indent=2))
if __name__=='__main__':main()
