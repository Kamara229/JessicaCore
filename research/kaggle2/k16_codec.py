"""K16 private held-out random-access test of two exact MoE representations."""
from k37prepare import read,replace


def patch(p):
    marker='import threading\n_stop37='
    source=read('k16_codec.py').split('\n# RUNTIME\n',1)[1]
    source=source.replace('_K16_C_SOURCE=None','_K16_C_SOURCE='+repr(read('k16_codec.inc')))
    p=replace(p,marker,source+'\n\n'+marker)
    compile(p,'k16-codec','exec')
    return p


# RUNTIME
_K16_C_SOURCE=None
_K16_SHAPES=(('Q2_0',48,460800),('IQ2_XXS',71,422400),('IQ2_S',25,524800))


def _k16_samples(maps,size):
    # Stratify across tensor offsets. Every calibration and test expert is
    # drawn from a different tensor. No popularity or future route oracle.
    result=[]
    for fmt,(quant,n,stride) in enumerate(_K16_SHAPES):
        entries=sorted((v['offset'],v['bytes']) for name,v in maps.items()
                       if '_exps.' in name and v['quant']==quant)
        if len(entries)!=n or any(b!=stride*512 or o<0 or o+b>size for o,b in entries):
            raise ValueError('K16 GGUF expert geometry')
        rows=[]
        for i in range(16):
            tensor=(2*i+1)*n//32
            expert=(173*i+43*fmt+31)%512
            off=entries[tensor][0]+expert*stride
            rows.append([off,stride,i%4==0])
        result.append(rows)
    spans=sorted((a,a+b) for rows in result for a,b,_ in rows)
    if any(x[1]>y[0] for x,y in zip(spans,spans[1:])):
        raise ValueError('K16 calibration and heldout must be disjoint')
    return result


# A separate bounded process holds the only frame bytes and decode tables.
# All input to the child is private. Only aggregate lengths and timing counters
# are returned. The original source itself is pinned by two independent hashes.
_K16_CODEC_CHILD=r"""
import ctypes as ct,json,mmap,os,statistics,struct,sys,time


def bind(path):
    lib=ct.CDLL(path)
    I,P=ct.c_int,ct.c_void_p
    lib.k16_fit.argtypes=[I,I,P,I,P]
    lib.k16_load.argtypes=[I,I,P,I]
    lib.k16_pack.argtypes=[P,I,P]
    lib.k16_unpack.argtypes=[P,I,P,I]
    lib.k16_tables_bytes.argtypes=[]
    return lib


def measure(lib,fmt,mode,train,test):
    table=(ct.c_uint16*5120)()
    seed=b''.join(train)
    n=len(test[0])
    buf=ct.create_string_buffer(n+8)
    start=time.thread_time_ns()
    length=lib.k16_fit(fmt,mode,seed,len(seed),table)
    if not 0<length<=5120:
        raise ValueError('fit')
    model=struct.pack('<4sBBH',b'K16T',fmt,mode,length)+bytes(table)[:2*length]
    if not lib.k16_load(fmt,mode,model[8:],length):
        raise ValueError('load')
    fit=time.thread_time_ns()-start
    arena=bytearray()
    index=[]
    fallback=stored=0
    start=time.thread_time_ns()
    for raw in test:
        z=lib.k16_pack(raw,n,buf)
        if not 8<z<=n+8:
            raise ValueError('pack')
        index.append(struct.pack('<II',len(arena)//4096,z))
        fallback+=buf[3]==bytes(1)
        stored+=z
        arena.extend(buf[:z])
        arena.extend(bytes(-z%4096))
    # Entries are (page offset, exact frame length), eight bytes per expert.
    header=model+b''.join(index)
    encode=time.thread_time_ns()-start
    if not lib.k16_load(fmt,mode,header[8:],length):
        raise ValueError('reload')
    backing=(ct.c_char*len(arena)).from_buffer(arena)
    costs=[]
    for i in range(len(test)):
        idx=(i*5+7)%len(test)
        page,size=struct.unpack_from('<II',header,len(model)+idx*8)
        ptr=ct.addressof(backing)+page*4096
        if page*4096+size>len(arena):
            raise ValueError('directory')
        times=[]
        for _ in range(3):
            start=time.thread_time_ns()
            got=lib.k16_unpack(ptr,size,buf,n)
            times.append(time.thread_time_ns()-start)
            if got!=n or buf[:n]!=test[idx]:
                raise ValueError('expert mismatch')
        costs.append(statistics.median(times))
    return dict(model_bytes=len(model),index_bytes=len(header)-len(model),
                stored_bytes=stored+len(header),aligned_codec_bytes=len(arena)+(len(header)+4095)//4096*4096,
                raw_fallback=fallback,fit_ns=fit,encode_ns=encode,decode_ns=sum(costs),
                exact=True,records=len(costs),max_median_ns=max(costs),tables_ram=lib.k16_tables_bytes())


def run(path,source,groups):
    lib=bind(path)
    fd=os.open(source,os.O_RDONLY|os.O_DIRECT|os.O_NOFOLLOW)
    out=[]
    try:
        with mmap.mmap(-1,544*1024,flags=mmap.MAP_PRIVATE) as buf:
            for fmt,rows in enumerate(groups):
                train,test=[],[]
                source_bytes=0
                start=time.monotonic_ns()
                for off,stride,is_train in rows:
                    skip=off%4096
                    span=(skip+stride+4095)//4096*4096
                    if span>len(buf) or os.preadv(fd,[memoryview(buf)[:span]],off-skip)<skip+stride:
                        raise ValueError('short direct read')
                    (train if is_train else test).append(buf[skip:skip+stride])
                    if not is_train:
                        source_bytes+=span
                item=dict(calibration=len(train),heldout=len(test),raw_bytes=sum(map(len,test)),
                          aligned_source_bytes=source_bytes,read_wall_ns=time.monotonic_ns()-start)
                for mode,key in enumerate(('byte_rans','field_rans'),1):
                    item[key]=measure(lib,fmt,mode,train,test)
                out.append(item)
    finally:
        os.close(fd)
    return out


if __name__=='__main__':
    print(json.dumps(run(sys.argv[1],sys.argv[2],json.load(sys.stdin))))
"""


def _k16_codec_summary(rows):
    if len(rows)!=3:
        raise ValueError('K16 missing type')
    summary={}
    for mode in ('byte_rans','field_rans'):
        v=dict(raw_bytes=0,aligned_source_bytes=0,aligned_codec_bytes=0,stored_bytes=0,
               decode_ns=0,records=0,raw_fallback=0,exact=True)
        for (kind,_,stride),row in zip(_K16_SHAPES,rows):
            info=row[mode]
            model=520 if mode=='byte_rans' else {'Q2_0':1544,'IQ2_XXS':2568,'IQ2_S':4104}[kind]
            hdr=model+96
            raw=12*stride
            pages=info['aligned_codec_bytes']
            if (row['format']!=kind or row['calibration']!=4 or row['heldout']!=12
                or row['raw_bytes']!=raw or row['read_wall_ns']<=0
                or not raw<=row['aligned_source_bytes']<=raw+12*8192
                or row['aligned_source_bytes']%4096 or info['exact'] is not True
                or info['records']!=12 or info['index_bytes']!=96 or info['model_bytes']!=model
                or not 0<=info['raw_fallback']<=12 or not hdr<info['stored_bytes']<=raw+96+hdr
                or pages%4096 or not info['stored_bytes']<=pages<=info['stored_bytes']+13*4095
                or not 0<info['max_median_ns']<=info['decode_ns'] or info['encode_ns']<=0
                or info['fit_ns']<=0 or info['tables_ram']<=0):
                raise ValueError('K16 invalid expert accounting')
            for k in ('raw_bytes','aligned_source_bytes'):
                v[k]+=row[k]
            for k in ('aligned_codec_bytes','stored_bytes','records','decode_ns','raw_fallback'):
                v[k]+=info[k]
        v.update(read_saving=1-v['aligned_codec_bytes']/v['aligned_source_bytes'],
                 storage_saving=1-v['stored_bytes']/v['raw_bytes'],
                 decode_ms_per_record=v['decode_ns']/v['records']/1e6)
        summary[mode]=v
    return summary


def k16_codec_check(out):
    if (out['scored'] is not False or out['deployed'] is not False or not out['complete']
        or not out['direct'] or not out['disjoint_tensors']
        or out['summary']!=_k16_codec_summary(out['rows'])):
        raise ValueError('K16 incomplete representation test')
    return True


def k16_codec(maps,until):
    import sys,json,subprocess,tempfile,time
    from pathlib import Path
    until=min(until,time.monotonic()+225)
    out=r['codec16']=dict(complete=False,scored=False,deployed=False,rows=[],
         scope='Sampled projections. Page counts model isolated reads including directory and tables. Decode uses RAM.')
    stream_sample('k16_codec')
    _k14_safe('k16_codec')
    src=_k13_path(md,document['parts'][1]['name'])
    groups=_k16_samples(maps,src.stat().st_size)
    with tempfile.TemporaryDirectory() as td:
        so=str(Path(td)/'k16.so')
        subprocess.run(['gcc','-std=c11','-O3','-Wall','-Werror','-shared','-fPIC','-x','c','-','-o',so],
                       input=_K16_C_SOURCE.encode(),capture_output=True,timeout=25,check=True)
        job=subprocess.run([sys.executable,'-c',_K16_CODEC_CHILD,so,str(src)],input=json.dumps(groups).encode(),
                           capture_output=True,timeout=max(1,int(until-time.monotonic())),check=True)
    rows=json.loads(job.stdout)
    for (kind,_,_),row in zip(_K16_SHAPES,rows):
        row['format']=kind
        emit('k16_codec_format',**row)
    out.update(rows=rows,summary=_k16_codec_summary(rows),complete=True,direct=True,disjoint_tensors=True)
    k16_codec_check(out)
    _k14_safe('k16_codec_end')
    emit('k16_codec_done',summary=out['summary'],scored=False,deployed=False)
    return out
