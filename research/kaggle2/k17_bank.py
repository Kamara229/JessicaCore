"""Private IQ2 dictionaries and exact sparse corrections for the K17 experiment."""
import ast

from k37prepare import read,replace


def patch(p):
    # The previous Calibri patch emits this multiline source via repr.
    line,=[v for v in p.splitlines() if v.startswith('_K16_CODEC_CHILD=')]
    body=ast.literal_eval(line.partition('=')[2])
    child=read('k17_bank.py').split('\n# CHILD\n',1)[1]
    body=replace(body,'def run(path,source,groups):',child+'\n\ndef run(path,source,groups):')
    body=replace(body,"                    item['calibri']=kc_study(train,test,sys.argv[3])",
                 """                    item['calibri']=kc_study(train,test,sys.argv[3])
                else:
                    item['calibri']=kb_study(fmt,train,test)""")
    compile(body,'k17-bank-child','exec')
    p=replace(p,line,'_K16_CODEC_CHILD='+repr(body))
    compile(p,'k17-bank','exec')
    return p


def check(row):
    fmt={'IQ2_XXS':1,'IQ2_S':2}[row['format']]
    info=row['calibri']
    raw=12*6400*(66 if fmt==1 else 82)
    hdr=5+2*sum(1<<b for _,b in kb_dims(fmt))+12*8
    n=info['packed_bytes']
    pages=info['page_bytes']
    fallback=info['raw_fallback']
    if (any(type(info[k])!=int for k in ('records','verified_records','raw_bytes','packed_bytes',
            'page_bytes','raw_fallback','header_bytes','escape_bytes','fit_ns','encode_ns','decode_ns'))
        or row['calibration']!=4 or row['heldout']!=12 or info['records']!=12
        or info['deployed'] is not False or info['scored'] is not False or info['exact'] is not True
        or info['verified_records']!=12 or row['raw_bytes']!=raw or info['raw_bytes']!=raw
        or info['header_bytes']!=hdr or not 0<=fallback<=12
        or not hdr+fallback*(raw//12)+(12-fallback)*6408<=n<=raw+hdr-(12-fallback)
        or not 0<=info['escape_bytes']<=n-hdr-fallback*(raw//12)
        or info['smaller_bytes'] is not (n<raw)
        or pages%4096 or not n<=pages<=n+13*4095
        or min(info['fit_ns'],info['encode_ns'],info['decode_ns'])<=0):
        raise ValueError('K17 IQ2 bank result')
    return True


# CHILD
import statistics,struct,time
import numpy as np


def kb_dims(fmt):
    # Scale high byte, GGML grid index, sign tag, subscale. The low byte of
    # every block scale is copied verbatim. A projection contains 6400 blocks.
    if fmt not in (1,2):
        raise ValueError('IQ2 format')
    return [(6400,8),(204800,8 if fmt==1 else 10),(204800,7 if fmt==1 else 8),
            (51200 if fmt==1 else 102400,4)]


def kb_fields(fmt,raw):
    x=np.frombuffer(raw,np.uint8).reshape(6400,66 if fmt==1 else 82)
    if fmt==1:
        y=x[:,2:].reshape(-1,8)
        grid=y[:,:4].ravel()
        tags=y[:,4:].view('<u4')
        signs=((tags>>np.array([0,7,14,21],np.uint32))&127).astype(np.uint8)
        sub=tags>>28
    else:
        high=x[:,66:74].reshape(-1,1)
        grid=x[:,2:34].astype(np.uint16)
        grid|=(((high>>np.array([0,2,4,6],np.uint8))&3).reshape(-1,32).astype(np.uint16)<<8)
        signs=x[:,34:66]
        sub=(x[:,74:].reshape(-1,1)>>np.array([0,4],np.uint8))&15
    return x[:,0].tobytes(),(x[:,1],grid.ravel(),signs.ravel(),sub.ravel())


def kb_join(fmt,low,fields):
    scale,grid,signs,sub=fields
    x=np.empty((6400,66 if fmt==1 else 82),np.uint8)
    x[:,0]=np.frombuffer(low,np.uint8)
    x[:,1]=scale
    if fmt==1:
        y=x[:,2:].reshape(-1,8)
        y[:,:4]=grid.reshape(-1,4)
        tags=sub.astype('<u4')<<28
        for j in range(4):
            tags|=signs[j::4].astype('<u4')<<(7*j)
        y[:,4:]=tags.view(np.uint8).reshape(-1,4)
        x[:,2:]=y.reshape(6400,64)
    else:
        x[:,2:34]=grid.reshape(-1,32)
        x[:,34:66]=signs.reshape(-1,32)
        hi=grid>>8
        x[:,66:74]=(hi[::4]|hi[1::4]<<2|hi[2::4]<<4|hi[3::4]<<6).reshape(-1,8)
        x[:,74:]=(sub[::2]|sub[1::2]<<4).reshape(-1,8)
    return x.tobytes()


def kb_fit(fmt,train):
    dims=kb_dims(fmt)
    hist=[np.zeros(1<<b,np.int64) for _,b in dims]
    for raw in train:
        for h,f in zip(hist,kb_fields(fmt,raw)[1]):
            h+=np.bincount(f,minlength=len(h))
    return b'KB17'+bytes([fmt])+b''.join(np.argsort(-h,kind='stable').astype('<u2').tobytes() for h in hist)


def kb_load(fmt,data):
    if data[:5]!=b'KB17'+bytes([fmt]):
        raise ValueError('IQ2 bank header')
    p=5
    tables=[]
    for _,bits in kb_dims(fmt):
        n=1<<bits
        book=np.frombuffer(data,'<u2',n,p)
        if not np.array_equal(np.sort(book),np.arange(n)):
            raise ValueError('IQ2 dictionary')
        tables.append(book)
        p+=2*n
    if p!=len(data):
        raise ValueError('IQ2 bank length')
    return tables


def kb_bits(x,width):
    return np.packbits((x[None,:]>>np.arange(width,dtype=np.uint16)[:,None])&1,
                       bitorder='little').tobytes()


def kb_read(view,p,count,width):
    end=p+(count*width+7)//8
    if end>len(view):
        raise ValueError('short IQ2 field')
    if count*width%8 and view[end-1]>>(count*width%8):
        raise ValueError('IQ2 nonzero padding')
    if width==8:
        return np.frombuffer(view,np.uint8,count,p).astype(np.uint16),end
    bits=np.unpackbits(np.frombuffer(view,np.uint8,end-p,p),bitorder='little',
                       count=count*width).reshape(width,count)
    a=bits[-1].astype(np.uint16)
    for i in range(width-2,-1,-1):
        a<<=1
        a|=bits[i]
    return a,end


def kb_write(x,width):
    return x.astype(np.uint8).tobytes() if width==8 else kb_bits(x,width)


def kb_cut(width,b,t):
    # Each long prefix can represent 2^t cold ranks. Other prefixes each
    # encode one frequent code. Choose the maximum number of short ranks.
    return ((1<<(b+t))-(1<<width))//((1<<t)-1)


def kb_pack(fmt,raw,books):
    low,fields=kb_fields(fmt,raw)
    modes=bytearray()
    streams=[low]
    corrections=0
    for (count,width),x,book in zip(kb_dims(fmt),fields,books):
        rank=np.argsort(book).astype(np.uint16)[x]
        cum=np.cumsum(np.bincount(rank,minlength=len(book)))
        best=(count*width//8,width,0)
        for b in range(1,width):
            for t in range(width-b+1,width+1):
                cut=kb_cut(width,b,t)
                rare=count-int(cum[cut-1])
                cost=count*b//8+(rare*t+7)//8
                if cost<best[0]:
                    best=(cost,b,t)
        _,b,t=best
        modes.extend((b,t))
        if not t:
            streams.append(kb_write(x,width))
            continue
        cut=kb_cut(width,b,t)
        mask=rank>=cut
        extra=rank[mask]-cut
        rank[mask]=cut+(extra>>t)
        tail=kb_write(extra&((1<<t)-1),t)
        corrections+=len(tail)
        streams.extend((kb_write(rank,b),tail))
    frame=bytes(modes)+b''.join(streams)
    return (frame,corrections) if len(frame)<len(raw) else (raw,0)


def kb_unpack(fmt,buf,books):
    n=6400*(66 if fmt==1 else 82)
    if len(buf)==n:
        return bytes(buf)
    if not 6408<=len(buf)<n:
        raise ValueError('IQ2 frame length')
    p=6408
    fields=[]
    for i,((count,width),book) in enumerate(zip(kb_dims(fmt),books)):
        b,t=buf[2*i],buf[2*i+1]
        if not ((b==width and t==0) or (0<b<width and width-b<t<=width)):
            raise ValueError('IQ2 mode')
        rank,p=kb_read(buf,p,count,b)
        if t:
            cut=kb_cut(width,b,t)
            mask=rank>=cut
            tail,p=kb_read(buf,p,int(mask.sum()),t)
            rank[mask]=cut+((rank[mask]-cut)<<t)+tail
            if rank.max()>=len(book):
                raise ValueError('IQ2 invalid correction')
            rank=book[rank]
        fields.append(rank)
    if p!=len(buf):
        raise ValueError('IQ2 trailing data')
    return kb_join(fmt,buf[8:6408],fields)


def kb_study(fmt,train,test):
    if (len(train),len(test))!=(4,12):
        raise ValueError('K17 IQ2 sample')
    start=time.thread_time_ns()
    model=kb_fit(fmt,train)
    books=kb_load(fmt,model)
    fit=time.thread_time_ns()-start
    start=time.thread_time_ns()
    arena=bytearray()
    header=bytearray(model)
    stored=fallback=escape=0
    for raw in test:
        frame,extra=kb_pack(fmt,raw,books)
        header.extend(struct.pack('<II',len(arena)//4096,len(frame)))
        arena.extend(frame)
        arena.extend(bytes(-len(frame)%4096))
        fallback+=len(frame)==len(raw)
        stored+=len(frame)
        escape+=extra
    encode=time.thread_time_ns()-start
    # Decode via the serialized directory, using the same random-access
    # permutation and three thread-CPU samples as the K16 rANS reference.
    books=kb_load(fmt,bytes(header[:len(model)]))
    costs=[]
    for i in range(12):
        idx=(5*i+7)%12
        page,size=struct.unpack_from('<II',header,len(model)+idx*8)
        view=memoryview(arena)[4096*page:4096*page+size]
        samples=[]
        for _ in range(3):
            start=time.thread_time_ns()
            restored=kb_unpack(fmt,view,books)
            samples.append(time.thread_time_ns()-start)
            if restored!=test[idx]:
                raise ValueError('IQ2 reconstructed bytes differ')
        costs.append(statistics.median(samples))
    total=stored+len(header)
    raw_bytes=sum(map(len,test))
    return dict(scope='IQ2 fields, shared dictionaries, exact exceptions, NumPy decode in RAM',
                deployed=False,scored=False,exact=True,records=12,verified_records=len(costs),
                raw_bytes=raw_bytes,header_bytes=len(header),packed_bytes=total,
                page_bytes=len(arena)+(len(header)+4095)//4096*4096,raw_fallback=fallback,
                smaller_bytes=total<raw_bytes,escape_bytes=escape,fit_ns=fit,
                encode_ns=encode,decode_ns=sum(costs))
