"""Opt-in lossless Calibri codebook diagnostic for Kamara 1.6 Q2_0 records.

patch(k16_prepare.payload()) adds an unscored study to the isolated codec
process. No change to K16 by default, to server settings, or to model files.
"""
from k37prepare import read,replace


def patch(p):
    from k16_codec import _K16_CODEC_CHILD as body
    line='_K16_CODEC_CHILD=r"""'+body+'"""'
    build,child=read('k16_calibri.py').split('\n# BUILD\n')[1].split('\n# CHILD\n')
    body=replace(body,'def run(path,source,groups):',child+'\n\ndef run(path,source,groups):')
    body=replace(body,'                out.append(item)','''                if fmt==0:
                    item['calibri']=kc_study(train,test,sys.argv[3])
                out.append(item)''')
    compile(body,'calibri-codec-child','exec')
    p=replace(p,line,'_K16_CODEC_CHILD='+repr(body)+'\n'+build)
    p=replace(p,"                r['compute16']=k16_probe_cpu(src,r['kernel_trial']['mask'])",
              "                kc_build(src,root/'kc-probe',"+repr(read('k16_calibri.inc'))+")\n"+
              "                r['compute16']=k16_probe_cpu(src,r['kernel_trial']['mask'])")
    p=replace(p,'_K16_CODEC_CHILD,so,str(src)]',"_K16_CODEC_CHILD,so,str(src),str(root/'kc-probe')]")
    seam='    groups=_k16_samples(maps,src.stat().st_size)'
    p=replace(p,seam,"""    q2=[v for name,v in maps.items() if '_exps.' in name and v['quant']=='Q2_0']
    if len(q2)!=48 or any(v['shape']!=[640,2560,512] for v in q2):
        raise ValueError('unexpected Q2 projection orientation')
"""+seam)
    compile(p,'calibri-k16','exec')
    return p


# BUILD
def kc_build(src,exe,program,extra=()):
    import subprocess, tempfile
    from pathlib import Path
    features=set(next((s for s in Path('/proc/cpuinfo').read_text().splitlines()
                      if s.startswith('flags')),'').split())
    if not {'avx2','fma','f16c','bmi2'}<=features:
        raise RuntimeError('Q2 lookup probe requires AVX2, BMI2, F16C and FMA')
    cpu=src/'ggml/src/ggml-cpu'
    quants=(cpu/'arch/x86/quants.c').read_text()
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'kc.c'
        path.write_text(quants+'\n'+program)
        flags=['gcc','-O3','-std=gnu11','-march=haswell','-DNDEBUG','-D_GNU_SOURCE',
               '-fno-strict-aliasing','-ffunction-sections','-fdata-sections','-Wl,--gc-sections']
        flags+=['-I'+str(d) for d in (src/'ggml/include',src/'ggml/src',cpu,cpu/'arch/x86')]
        subprocess.run(flags+list(extra)+[path,'-o',exe,'-lm'],check=True,timeout=60,
                       capture_output=True)


# CHILD
import statistics,struct,subprocess
import numpy as np

_KC_SIZE=460800
_KC_BLOCKS=25600


def kc_fields(raw):
    if len(raw)!=_KC_SIZE:
        raise ValueError('Q2 record size')
    m=np.frombuffer(raw,np.uint8).reshape(_KC_BLOCKS,18)
    if np.any((m[:,1]&124)==124):
        raise ValueError('invalid Q2 scale')
    return m[:,:2],m[:,2:]


def kc_fit(train):
    hist=np.zeros(256,np.int64)
    for raw in train:
        hist+=np.bincount(kc_fields(raw)[1].ravel(),minlength=256)
    return np.argsort(-hist,kind='stable').astype(np.uint8).tobytes()


def kc_pack(book,raw):
    scale,symbols=kc_fields(raw)
    if len(book)!=256 or len(set(book))!=256:
        raise ValueError('Q2 dictionary')
    rank=np.argsort(np.frombuffer(book,np.uint8)).astype(np.uint8)[symbols]
    size,b=min([(_KC_SIZE,8)]+[((2+2*b)*_KC_BLOCKS+int(np.count_nonzero(rank>=(1<<b)-1)),b)
                               for b in range(4,8)])
    # One two-level dictionary. 84 short ranks, then 43 groups of four.
    # Only the latter need two more bits to recover the exact tuple.
    split_size=16*_KC_BLOCKS+(int(np.count_nonzero(rank>=84))+3)//4
    if split_size<size:
        size,b=split_size,9
    if size>=_KC_SIZE:
        return 8,raw,0
    if b==9:
        extra=rank[rank>=84]-84
        tail=np.packbits((extra[:,None]>>np.arange(2,dtype=np.uint8))&1,
                         bitorder='little').tobytes()
        x=np.where(rank<84,rank,84+((rank-84)>>2))
        width=7
    else:
        escape=(1<<b)-1
        tail=rank[rank>=escape].tobytes()
        x=np.minimum(rank,escape)
        width=b
    planes=(x[:,:,None]>>np.arange(width,dtype=np.uint8))&1
    primary=np.packbits(planes.reshape(_KC_BLOCKS,-1),axis=1,bitorder='little')
    frame=np.concatenate((scale,primary),axis=1).tobytes()+tail
    if len(frame)!=size:
        raise ValueError('code length')
    return b,frame,len(tail)


def kc_native(exe,book,raw,b,frame):
    job=subprocess.run([exe],input=book+raw+bytes([b])+frame,
                       capture_output=True,check=True,timeout=15)
    pairs=[tuple(map(int,line.split())) for line in job.stdout.splitlines()]
    if len(pairs)!=9 or any(len(p)!=3 or min(p)<=0 for p in pairs):
        raise ValueError('Q2 comparison clock')
    return [statistics.median(x) for x in zip(*pairs)]


def kc_study(train,test,exe):
    if (len(train),len(test))!=(4,12):
        raise ValueError('Q2 study requires the K16 disjoint sample')
    book=kc_fit(train)
    # Self-contained directory, offsets in 4 KiB pages, length and width.
    header=bytearray(b'KC01'+book)
    pages=escapes=fallback=payload=0
    measures=[]
    hist={str(b):0 for b in range(4,9)}|{'7+2':0}
    for raw in test:
        b,frame,n=kc_pack(book,raw)
        header.extend(struct.pack('<II',pages,(b<<28)|len(frame)))
        pages+=(len(frame)+4095)//4096
        hist['7+2' if b==9 else str(b)]+=1
        payload+=len(frame)
        escapes+=n
        if b==8:
            if frame!=raw:
                raise ValueError('Q2 raw mismatch')
            fallback+=1
        else:
            measures.append(kc_native(exe,book,raw,b,frame))
    raw_bytes=_KC_SIZE*len(test)
    total=payload+len(header)
    # Charge for the shared header, including when every record falls back.
    aligned=pages*4096+((len(header)+4095)//4096)*4096
    return dict(scope='Q2_0 only, synthetic Q8_0 inputs, single CPU thread, K3 reference',
                deployed=False,scored=False,records=len(test),raw_bytes=raw_bytes,
                packed_bytes=total,page_bytes=aligned,header_bytes=len(header),
                smaller_bytes=total<raw_bytes,raw_fallback=fallback,escape_bytes=escapes,
                widths=hist,verified_records=len(measures),verified_outputs=len(measures)*4*2560,
                reference_ns=sum(x[0] for x in measures) if measures else None,
                lookup_ns=sum(x[1] for x in measures) if measures else None,
                vector_ns=sum(x[2] for x in measures) if measures else None,
                lookup_table_bytes=20*8*256*4,vector_table_bytes=256*4)
