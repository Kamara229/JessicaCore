"""FAST-9 training trace reader and matched audit; no model weight edits."""
import struct,time,tempfile
from pathlib import Path
import numpy as np
import torch
from .native_text_bridge import TextRuntime
from .native_c3p4_audit import extract
from .native_route_audit import compare
WIDTH=320+6*1536+32

def read_traces(path,prefixes):
    path=Path(path)
    expected=4+sum(4+4*len(p)*WIDTH for p in prefixes)
    if path.stat().st_size!=expected:raise ValueError('bad trace file length')
    data=np.memmap(path,dtype='<u4',mode='c')
    if int(data[0])!=len(prefixes):raise ValueError('bad trace count')
    off=1;rows=[]
    for p in prefixes:
        t=int(data[off]);off+=1
        if t!=len(p):raise ValueError('bad trace prefix length')
        a=data[off:off+t*WIDTH].view('<f4').reshape(t,WIDTH);off+=t*WIDTH
        if not np.isfinite(a).all():raise ValueError('nonfinite trace')
        rows.append(torch.from_numpy(a))
    assert off==data.size
    return rows

def capture(exe,plans,recipe,tokenizer,head,copy,prefixes,out,label):
    # Linux CI: memory map survives unlink; no multi-GB scratch artifact.
    with tempfile.TemporaryDirectory(prefix='c3_fast9_') as td:
        path=Path(td)/'trace.bin'
        rt=TextRuntime(exe,plans,out,{'C3_TRACE_DUMP':str(path)})
        start=time.perf_counter()
        native=extract(rt,label,prefixes,tokenizer,recipe,head,'context_scores',copy)
        traces=read_traces(path,prefixes)
        sec=time.perf_counter()-start
        return traces,native,{'seconds':sec,'trace_bytes':path.stat().st_size,'prefixes':len(prefixes)}

def audit_capture(normal,trace_exe,plans,recipe,tokenizer,head,copy,prefixes,out):
    # Exercise shared prefixes, divergence, shortening and repeat. Compare
    # every native output to the unchanged packed runtime.
    ps=list(prefixes[:24])+list(reversed(prefixes[:8]))+list(prefixes[:4])
    rt=TextRuntime(normal,plans,out)
    a=extract(rt,'fast9_reference',ps,tokenizer,recipe,head,'context_scores',copy)
    t,b,stats=capture(trace_exe,plans,recipe,tokenizer,head,copy,ps,out,'fast9_probe')
    parity=compare(a,b);assert parity['bitwise_equal']
    # Each isolated request has no upper cache history. Its entire trace
    # must match the corresponding cached record bitwise.
    for i in (0,7,23,24,len(ps)-1):
        solo,_,_=capture(trace_exe,plans,recipe,tokenizer,head,copy,[ps[i]],out,f'fast9_solo_{i}')
        assert torch.equal(t[i],solo[0]),i
    return {'native_output_parity':parity,'trace_history_parity':True,**stats}
