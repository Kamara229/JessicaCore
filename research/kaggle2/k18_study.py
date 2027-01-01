"""Within-tensor shared-core diagnostics. Only counters leave the CPU child."""
from k37prepare import read,replace


def patch(p):
    child,runtime=read('k18_study.py').split('\n# CHILD\n',1)[1].split('\n# RUNTIME\n')
    compile(child,'k18-core-study-child','exec')
    marker='import threading\n_stop37='
    p=replace(p,marker,'_K18_STUDY_CHILD='+repr(child)+'\n'+runtime+'\n\n'+marker)
    p=replace(p,'        shutil.rmtree(src)','        _k18_grids=_k18_tables(src)\n        shutil.rmtree(src)')
    run='                k16_codec(maps,deadline-900)'
    p=replace(p,run,run+'\n                k18_study(maps,deadline-900)')
    compile(p,'k18-core-study','exec')
    return p


# CHILD
import json,mmap,os,statistics,struct,sys,time,zlib
import numpy as np


def _u(raw):
    return np.frombuffer(raw,np.uint8)


def core18(train,block):
    # Seven peers. Majority by bit minimizes aggregate Hamming distance.
    # A true median FP16 scale always comes from one of the seven blocks.
    if len(train)!=7 or len(set(map(len,train)))!=1:
        raise ValueError('K18 calibration')
    votes=np.zeros(len(train[0])*8,np.uint8)
    scales=[]
    for raw in train:
        votes+=np.unpackbits(_u(raw))
        scales.append(_u(raw).reshape(-1,block)[:,:2].copy().view('<f2'))
    w=np.packbits(votes>=4).reshape(-1,block)
    s=np.sort(np.stack(scales),axis=0)[3]
    w[:,:2]=s.view(np.uint8)
    return w.tobytes()


def floats18(raw,block,grids):
    # The same group, grid and sign layouts as pinned b12966 ggml-quants.c.
    a=_u(raw).reshape(-1,block)
    d=a[:,:2].copy().view('<f2').astype(np.float32)
    if not np.all(np.isfinite(d)):
        raise ValueError('K18 nonfinite scale')
    if block==18:
        q=(a[:,2:,None]>>np.array([0,2,4,6],np.uint8))&3
        return ((q.reshape(-1,64).astype(np.float32)-1)*d).ravel()
    if block==66:
        # Every 32 weights carry four grid IDs and a 4-bit scale plus 4x7 sign bits.
        b=a[:,2:].reshape(-1,8)
        packed=b[:,4:].copy().view('<u4')
        tags=((packed>>np.array([0,7,14,21],np.uint32))&127).ravel()
        signs=grids[0][tags]
        codes=grids[1][b[:,:4].ravel()]
        mult=(packed>>28).reshape(-1,8).astype(np.float32)
        size=32
    elif block==82:
        high=a[:,66:74].reshape(-1,1)
        ids=a[:,2:34].astype(np.uint16)
        ids|=(((high>>np.array([0,2,4,6],np.uint8))&3).reshape(-1,32).astype(np.uint16)<<8)
        signs=a[:,34:66].ravel()
        codes=grids[2][ids.ravel()]
        mult=((a[:,74:].reshape(-1,1)>>np.array([0,4],np.uint8))&15).reshape(-1,16).astype(np.float32)
        size=16
    else:
        raise ValueError('K18 unknown block')
    parts=(.5+mult)*.25*d
    weights=codes.astype(np.float32)
    weights[(signs[:,None]&(1<<np.arange(8,dtype=np.uint8)))!=0]*=-1
    return (weights.reshape(-1,size)*parts.reshape(-1,1)).ravel()


def density18(train,test,core,block,grids):
    # These are offline weight errors with every correction omitted. The
    # separate FP32 mean is a diagnostic, never encoded or used for inference.
    w=floats18(core,block,grids)
    mean=np.zeros_like(w)
    for raw in train:
        mean+=floats18(raw,block,grids)
    mean/=len(train)
    energy=mean_sse=core_sse=0.
    changed=bits=weights=0
    for raw in test:
        diff=_u(raw)^_u(core)
        changed+=int(np.count_nonzero(diff))
        bits+=int(np.count_nonzero(np.unpackbits(diff)))
        v=floats18(raw,block,grids)
        weights+=int(np.count_nonzero(v!=w))
        energy+=float(np.sum(v*v,dtype=np.float64))
        core_sse+=float(np.sum((v-w)**2,dtype=np.float64))
        mean_sse+=float(np.sum((v-mean)**2,dtype=np.float64))
    return dict(changed_bytes=changed,changed_bits=bits,changed_weights=weights,
                energy=energy,core_sse=core_sse,mean_sse=mean_sse)


def pack18(raw,core,block,mode):
    a=_u(raw) if mode==0 else _u(raw)^_u(core)
    if mode==2:
        # Exact one-bit mask per byte, then only the nonzero XOR corrections.
        mask=a!=0
        frame=np.packbits(mask).tobytes()+a[mask].tobytes()
    else:
        # Identical reversible shuffle and DEFLATE level for both comparators.
        frame=zlib.compress(a.reshape(-1,block).T.tobytes(),1)
    return frame if len(frame)<len(raw) else raw


def unpack18(frame,n,core,block,mode):
    if len(frame)==n:
        return bytes(frame)
    if mode==2:
        mask=np.unpackbits(_u(frame)[:n//8]).astype(bool)
        if len(frame)!=n//8+np.count_nonzero(mask):
            raise ValueError('K18 sparse frame')
        a=np.zeros(n,np.uint8)
        a[mask]=_u(frame)[n//8:]
    else:
        a=_u(zlib.decompress(frame)).reshape(block,n//block).T.ravel()
    return (a if mode==0 else a^_u(core)).tobytes()


def measure18(test,core,block,mode):
    n=len(test[0])
    t=time.thread_time_ns()
    header=bytearray(struct.pack('<4sBBHII',b'K18C',mode,block,len(test),n,len(core))+core)
    arena=bytearray()
    stored=fallback=0
    for raw in test:
        frame=pack18(raw,core,block,mode)
        header.extend(struct.pack('<II',len(arena)//4096,len(frame)))
        stored+=len(frame)
        fallback+=len(frame)==n
        arena.extend(frame)
        arena.extend(bytes(-len(frame)%4096))
    encode=time.thread_time_ns()-t
    # Reload the core and directory. Decode independently in nonsequential order.
    magic,kind,width,count,stride,length=struct.unpack_from('<4sBBHII',header)
    if (magic,kind,width,count,stride,length)!=(b'K18C',mode,block,8,n,n if mode else 0):
        raise ValueError('K18 core header')
    base=bytes(header[16:16+length])
    costs=[]
    for i in range(count):
        j=(5*i+7)%count
        page,size=struct.unpack_from('<II',header,16+length+8*j)
        pos=4096*page
        if not 0<size<=n or pos+size>len(arena):
            raise ValueError('K18 directory')
        frame=memoryview(arena)[pos:pos+size]
        runs=[]
        for _ in range(3):
            t=time.thread_time_ns()
            actual=unpack18(frame,n,base,width,kind)
            runs.append(time.thread_time_ns()-t)
            if actual!=test[j]:
                raise ValueError('K18 inexact core reconstruction')
        costs.append(statistics.median(runs))
    return dict(core_bytes=length,header_bytes=len(header),payload_bytes=stored,
                frame_page_bytes=len(arena),packed_bytes=stored+len(header),
                page_bytes=len(arena)+(len(header)+4095)//4096*4096,
                raw_fallback=fallback,encode_ns=encode,decode_ns=sum(costs),exact=True,verified=count)


def study18(path,plan,tables):
    grids=[np.asarray(tables[0],np.uint8)]+[
        np.asarray(v,'<u8').view(np.uint8).reshape(-1,8) for v in tables[1:]]
    rows=[]
    fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_DIRECT)
    try:
        with mmap.mmap(-1,544*1024,flags=mmap.MAP_PRIVATE) as buf:
            for fmt,idx,base,stride,block,experts in plan:
                values=[]
                source=read=0
                start=time.monotonic_ns()
                for j,x in enumerate(experts):
                    offset=base+x*stride
                    skip=offset%4096
                    span=(skip+stride+4095)//4096*4096
                    if span>len(buf) or os.preadv(fd,[memoryview(buf)[:span]],offset-skip)!=span:
                        raise ValueError('K18 short direct read')
                    read+=span
                    if j>=7:
                        source+=span
                    values.append(buf[skip:skip+stride])
                elapsed=time.monotonic_ns()-start
                train,test=values[:7],values[7:]
                t=time.thread_time_ns()
                core=core18(train,block)
                fit=time.thread_time_ns()-t
                rows.append(dict(format=fmt,tensor_rank=idx,calibration=7,heldout=8,
                       raw_bytes=8*stride,aligned_source_bytes=source,direct_bytes=read,
                       read_wall_ns=elapsed,fit_ns=fit,
                       density=density18(train,test,core,block,grids),
                       independent=measure18(test,b'',block,0),
                       xor=measure18(test,core,block,1),
                       sparse=measure18(test,core,block,2)))
    finally:
        os.close(fd)
    return rows


if __name__=='__main__':
    print(json.dumps(study18(sys.argv[1],**json.load(sys.stdin)),allow_nan=False))


# RUNTIME
_K18_LAYOUT=(('Q2_0',48,460800,18),('IQ2_XXS',71,422400,66),('IQ2_S',25,524800,82))


def _k18_tables(src):
    import re
    header=(src/'ggml/src/ggml-common.h').read_text()
    out=[]
    for name,n in [('ksigns_iq2xs',128),('iq2xxs_grid',256),('iq2s_grid',1024)]:
        section=header.split(', '+name+', ')[1].split(')',1)[1].split('GGML_TABLE_END',1)[0]
        values=[int(v,0) for v in re.findall(r'0x[0-9a-fA-F]+|[0-9]+',section)]
        if len(values)!=n:
            raise ValueError('K18 pinned IQ2 grids')
        out.append(values)
    return out


def _k18_plan(maps,size):
    plan=[]
    spans=[]
    for rank,(fmt,n,stride,block) in enumerate(_K18_LAYOUT):
        tensors=sorted((v['offset'],v['bytes']) for name,v in maps.items()
                       if '_exps.' in name and v['quant']==fmt)
        if len(tensors)!=n or any(b!=512*stride or pos<0 or pos+b>size for pos,b in tensors):
            raise ValueError('K18 geometry')
        spans.extend((o,o+b) for o,b in tensors)
        for j in range(3):
            idx=(2*j+1)*n//6
            # Odd step visits all 512 experts before wrapping. The first seven
            # identify the core, the following eight are absent from the fit.
            experts=[(197*k+31*rank+107*j+29)%512 for k in range(15)]
            plan.append([fmt,idx,tensors[idx][0],stride,block,experts])
    spans.sort()
    if any(y[0]<x[1] for x,y in zip(spans,spans[1:])):
        raise ValueError('K18 overlapping tensors')
    return plan


def _k18_summary(rows):
    import math
    expected=[(fmt,(2*i+1)*count//6,n) for fmt,count,n,_ in _K18_LAYOUT for i in range(3)]
    if len(rows)!=len(expected):
        raise ValueError('K18 missing samples')
    methods=('independent','xor','sparse')
    def page(n):
        return (n+4095)//4096*4096
    totals=dict(raw_bytes=0,aligned_source_bytes=0,direct_bytes=0,read_wall_ns=0,fit_ns=0)
    density=dict(changed_bytes=0,changed_bits=0,changed_weights=0,core_sse=0.,mean_sse=0.,energy=0.)
    results={k:dict(core_bytes=0,packed_bytes=0,page_bytes=0,frame_page_bytes=0,
                    raw_fallback=0,decode_ns=0,encode_ns=0) for k in methods}
    estimates={k:dict(packed_bytes=0,page_bytes=0) for k in methods}
    for (fmt,idx,n),row in zip(expected,rows):
        def invalid():
            raise ValueError('K18 invalid common-core study')
        if (row['format']!=fmt or row['tensor_rank']!=idx or row['calibration']!=7 or row['heldout']!=8
            or any(type(row[k])!=int or row[k]<=0 for k in totals)
            or row['raw_bytes']!=8*n or row['aligned_source_bytes']%4096 or row['direct_bytes']%4096
            or not 8*page(n)<=row['aligned_source_bytes']<=8*page(n+4095)
            or not 7*page(n)<=row['direct_bytes']-row['aligned_source_bytes']<=7*page(n+4095)):
            invalid()
        d=row['density']
        if (any(type(d[k])!=int for k in ('changed_bytes','changed_bits','changed_weights'))
            or not 0<=d['changed_bytes']<=8*n or not d['changed_bytes']<=d['changed_bits']<=8*d['changed_bytes']
            or not 0<=d['changed_weights']<=8*640*2560
            or any(not math.isfinite(d[k]) or d[k]<0 for k in ('energy','mean_sse','core_sse'))):
            invalid()
        for k in totals:
            totals[k]+=row[k]
        for k in density:
            density[k]+=d[k]
        for key in methods:
            rec=row[key]
            core=0 if key=='independent' else n
            header=16+core+8*8
            size,aligned,raw=rec['payload_bytes'],rec['frame_page_bytes'],rec['raw_fallback']
            if (rec['exact'] is not True or rec['verified']!=8
                or any(type(rec[k])!=int for k in (*results[key],'header_bytes','payload_bytes'))
                or rec['core_bytes']!=core or rec['header_bytes']!=header
                or not 0<=raw<=8 or not raw*n+8-raw<=size<=8*n-(8-raw)
                or key=='sparse' and (size<(8-raw)*(n//8)+raw*n or
                     (not raw and size!=n+d['changed_bytes']))
                or rec['packed_bytes']!=header+size or rec['page_bytes']!=page(header)+aligned
                or aligned%4096 or not size<=aligned<=min(8*page(n),size+8*4095)
                or min(rec['decode_ns'],rec['encode_ns'])<=0):
                invalid()
            for k in results[key]:
                results[key][k]+=rec[k]
            # Scale *only* the sampled per-record payload. Keep one model and a
            # directory with 512 entries. No extrapolation across other tensors.
            full=16+core+8*512
            estimates[key]['packed_bytes']+=full+64*size
            estimates[key]['page_bytes']+=page(full)+64*aligned
    count=len(rows)*8
    for key,item in results.items():
        item.update(storage_saving=1-item['packed_bytes']/totals['raw_bytes'],
                    read_saving=1-item['page_bytes']/totals['aligned_source_bytes'],
                    decode_ms_per_record=item['decode_ns']/count/1e6)
    return dict(totals,tensors=len(rows),verified_records=count,
                residual_byte_fraction=density['changed_bytes']/totals['raw_bytes'],
                residual_bit_fraction=density['changed_bits']/(8*totals['raw_bytes']),
                residual_weight_fraction=density['changed_weights']/(count*640*2560),
                core_only_relative_l2=math.sqrt(density['core_sse']/density['energy']) if density['energy'] else None,
                fp32_train_mean_relative_l2=math.sqrt(density['mean_sse']/density['energy']) if density['energy'] else None,
                methods=results,estimate_512_per_sampled_tensor=dict(methods=estimates,raw_bytes=64*totals['raw_bytes']))


def k18_study_check(info):
    if (any(info[k] is not True for k in ('complete','exact','direct','disjoint_experts'))
        or info['scored'] is not False or info['deployed'] is not False
        or info['summary']!=_k18_summary(info['rows'])):
        raise ValueError('K18 incomplete common-core study')
    return True


def k18_study(maps,until):
    import sys,json,os,subprocess,time
    out=r['study18']=dict(complete=False,scored=False,deployed=False,exact=False,
        scope='Nine sampled tensors, seven calibration and eight other experts each. '
              'Independent shuffled zlib, core XOR shuffled zlib, sparse mask. '
              'No correction dropped in inference. Relative L2 is a weight diagnostic. '
              '512 estimates multiply sample means and are not observed sizes.')
    stream_sample('k18_study')
    _k14_safe('k18_study')
    src=_k13_path(md,document['parts'][1]['name'])
    plan=_k18_plan(maps,src.stat().st_size)
    seconds=min(290,int(until-time.monotonic()))
    if seconds<1:
        raise TimeoutError('K18 study deadline')
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    try:
        job=subprocess.run([sys.executable,'-c',_K18_STUDY_CHILD,str(src)],check=True,
            input=json.dumps(dict(plan=plan,tables=_k18_grids)).encode(),capture_output=True,timeout=seconds,env=env)
    except subprocess.TimeoutExpired:
        raise TimeoutError(f'K18 core study exceeded {seconds}s') from None
    except subprocess.CalledProcessError as ex:
        lines=(ex.stderr or b'').decode('utf8','replace').splitlines()
        # Only forward our own validation messages. Never send commands, data or paths.
        cause=lines[-1] if lines else ''
        if not cause.startswith('ValueError: K18 '):
            cause=cause.split(':',1)[0] if cause.split(':',1)[0].isidentifier() else 'child failure'
        raise RuntimeError(f'K18 core study exit {ex.returncode} {cause[:120]}') from None
    rows=json.loads(job.stdout)
    out.update(rows=rows,summary=_k18_summary(rows),direct=True,disjoint_experts=True,exact=True,complete=True)
    k18_study_check(out)
    _k14_safe('k18_study_end')
    emit('k18_study_done',summary=out['summary'],scored=False,deployed=False,exact=True)
    return out
