"""A6.4 preparation: physical NRA relation-plan candidates.
Layout verified by C offsetof, not guessed offsets. Existing parameter
slots only; no extra parameters, no label-dependent inference."""
import subprocess,tempfile
from pathlib import Path
import numpy as np

FIELDS={'router':48,'role_mix':8,'morph_scale':8,'affinity_gate':8,'trust':8,
        'bilinear':2048,'struct_bilinear':8192}
def layout(out):
    root=Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory(prefix='nra_layout_',dir=out) as td:
        p=Path(td);src=p/'layout.c';exe=p/'layout'
        lines=['#include "native_nra_graph.h"','#include <stdio.h>','int main(void){',
               'printf("%zu\\n",sizeof(NraProjector)+sizeof(NraGraphPlan));']
        for field in FIELDS:
            lines.append(f'printf("{field} %zu %zu\\n",sizeof(NraProjector)+offsetof(NraGraphPlan,{field}),sizeof(((NraGraphPlan*)0)->{field}));')
        src.write_text('\n'.join(lines+['return 0;}']))
        subprocess.run(['cc','-I',str(root),str(src),'-o',str(exe)],check=True)
        rows=subprocess.check_output([str(exe)],text=True).splitlines()
    offsets={}
    for line in rows[1:]:
        name,off,n=line.split();off,n=int(off),int(n)
        assert n==4*FIELDS[name] and off%4==0
        offsets[name]=(off,n)
    assert set(offsets)==set(FIELDS) and offsets['router']==(62632,192)
    return int(rows[0]),offsets

def edit(raw,offsets,field,changes):
    off,n=offsets[field];v=np.frombuffer(raw[off:off+n],dtype='<f4').copy()
    old=v.copy()
    assert len({i for i,d in changes})==len(changes)
    for i,d in changes:
        assert 0<=i<len(v) and np.isfinite(d) and 0<abs(d)<=.125
        v[i]+=d
    assert np.isfinite(v).all() and np.count_nonzero(v!=old)==len(changes)
    result=raw[:off]+v.tobytes()+raw[off+n:]
    assert len(result)==len(raw)
    return result

def proposals(raw,offsets,roles):
    """Roles must come from TRAIN-only sensitivity audit, not test labels."""
    assert len(roles)==len(set(roles)) and all(0<=r<8 for r in roles)
    result=[]
    def add(field,changes,label):
        result.append((label,field,changes,edit(raw,offsets,field,changes)))
    off,n=offsets['role_mix'];mix=np.frombuffer(raw[off:off+n],dtype='<f4')
    for role in roles:
        rival=max((i for i in range(8) if i!=role),key=lambda i:mix[i])
        for d in (-.03125,.03125):
            add('role_mix',[(role,d),(rival,-d)],f'role_{role}_{d:+g}')
            for field in ('morph_scale','affinity_gate','trust'):
                add(field,[(role,d)],f'{field}_{role}_{d:+g}')
    # Symmetric directional probes in the actual relation matrices.
    # These are finite differences, not per-coordinate backpropagation.
    # Scale existing role block; bounded additive step per physical coefficient.
    for role in roles:
        for field,width in (('bilinear',256),('struct_bilinear',1024)):
            off,n=offsets[field]
            block=np.frombuffer(raw[off:off+n],dtype='<f4')[role*width:(role+1)*width]
            direction=block/max(float(np.abs(block).max()),1e-8)
            for sign in (-1,1):
                changes=[(role*width+i,float(sign*.0625*d)) for i,d in enumerate(direction) if abs(d)>1e-5]
                if changes:add(field,changes,f'{field}_{role}_{sign:+d}')
    assert len({x[0] for x in result})==len(result)
    return result

def pair_rank(ce,margin,focus_pairs,full_weights):
    """Order-independent TRAIN pair metric; accuracy cannot be substituted
    with merely lower average CE. Pairs are disjoint first-token samples."""
    ce=np.asarray(ce);margin=np.asarray(margin);pairs=np.asarray(focus_pairs,dtype=int)
    assert pairs.ndim==2 and pairs.shape[1]==2 and len(np.unique(pairs))==pairs.size
    assert np.isfinite(ce).all() and np.isfinite(margin).all()
    m=margin[pairs];p=ce[pairs]
    return {'both_correct':int((m>0).all(1).sum()),
            'first_correct':int((m>0).sum()),
            'worst_order_ce':float(p.max(1).mean()),
            'mean_focus_ce':float(p.mean()),
            'global_ce':float(np.average(ce,weights=full_weights))}
def rank_key(q):
    return (-q['both_correct'],-q['first_correct'],q['worst_order_ce'],q['mean_focus_ce'],q['global_ce'])
