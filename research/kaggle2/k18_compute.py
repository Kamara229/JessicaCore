"""First shared-input IQ2 tile per gate/up slot. The model always uses the unchanged output."""
import ast
from k37prepare import read, replace


DECL=r"""
extern bool k18_live_probe(int,enum ggml_type,int,const uint8_t *const *,size_t,const void *);
"""
HOOK=r"""
        // The second fill barrier published every active projection and the
        // quantized input. Worker zero is sole owner of this per-server mask.
        if (ith==0 && k3_slot>=0 && k3_slot<144 && ne00==2560 && ne01>=16 &&
            vec_dot_type==GGML_TYPE_Q8_K &&
            (type==GGML_TYPE_IQ2_S || type==GGML_TYPE_IQ2_XXS)) {
            static int k18_on=-1;
            static bool k18_seen[144];
            if (k18_on<0) {
                const char *on=getenv("K18_COMPUTE");
                k18_on=on && !strcmp(on,"1");
            }
            if (k18_on && !k18_seen[k3_slot]) {
                const uint8_t *peers[10];
                const uint8_t *inputs[12];
                int experts[12], active=0;
                const uint8_t *q8=(const uint8_t *)(src1->type==vec_dot_type ? src1->data : params->wdata);
                const size_t bytes=ggml_row_size(vec_dot_type,ne10);
                const size_t step=src1_cont || src1->type!=vec_dot_type ? bytes : nb11;
                for (int e=0;e<n_as;++e) {
                    if (!matrix_row_counts[e]) continue;
                    const struct mmid_row_mapping m=MMID_MATRIX_ROW(e,0);
                    GGML_ASSERT(m.i2==0 && m.i1>=0 && ne10==2560 && ne11>0);
                    GGML_ASSERT(active<12);
                    inputs[active]=q8+(m.i1%ne11)*step;
                    experts[active++]=e;
                }
                GGML_ASSERT(active>0);
                // Choose the largest set of matching inputs before reading
                // any weights. Different inputs cannot share a dot product.
                int best=0, size=0;
                for (int a=0;a<active && size<10;++a) {
                    int matches=0;
                    for (int b=0;b<active;++b)
                        matches+=inputs[a]==inputs[b] || !memcmp(inputs[a],inputs[b],bytes);
                    if (matches>size) { best=a; size=matches; }
                }
                if (size>=2) {
                    int count=0;
                    const uint8_t *x=inputs[best];
                    for (int b=0;b<active && count<10;++b) {
                        if (x!=inputs[b] && memcmp(x,inputs[b],bytes)) continue;
                        const int e=experts[b];
                        const char *original=(const char *)src0->data+e*nb02;
                        peers[count++]=(const uint8_t *)k3_data(k3_slot,e,original);
                    }
                    GGML_ASSERT(k18_live_probe(k3_slot,type,count,peers,nb01,x));
                } else {
                    fprintf(stderr,"K18_DISTINCT %d %d %d\n",k3_slot,type==GGML_TYPE_IQ2_S?2:1,active);
                }
                k18_seen[k3_slot]=true;
            }
        }
"""


def patch(p):
    line,=[s for s in p.splitlines() if s.startswith('K3_KERNELS=')]
    source=ast.literal_eval(line.partition('=')[2])
    p=replace(p,line,'K3_KERNELS='+repr(source+'\n'+read('k18_compute.inc')))
    seam='    blocks = x86.read_text() + """'
    p=replace(p,seam,"""    body = splice(body, header, %r+header)
    target='        if (ith == 0) kio_report();'
    body = splice(body, target, target+%r)
"""%(DECL,HOOK)+seam)
    marker='import threading\n_stop37='
    p=replace(p,marker,read('k18_compute.py').split('\n# RUNTIME\n',1)[1]+'\n\n'+marker)
    compile(p,'k18-peer-compute','exec')
    return p


# RUNTIME
def k18_compute_summary(records,distinct=None):
    """Count unique outputs once. Both CPU timings sum two matched passes."""
    seen=set()
    formats={}
    for row in records:
        if len(row)!=8 or any(type(n)!=int or n<0 for n in row):
            raise ValueError('K18 live tile fields')
        slot,kind,count,nz,d0,s0,d1,s1=row
        if (not 0<=slot<144 or slot%3==0 or slot in seen or kind not in (1,2)
                or not 2<=count<=10 or nz>(count-1)*16*2560 or min(d0,s0,d1,s1)<=0):
            raise ValueError('K18 live tile coverage')
        seen.add(slot)
        fmt=('IQ2_XXS','IQ2_S')[kind-1]
        v=formats.setdefault(fmt,dict(slots=0,outputs=0,core_blocks=0,reused_blocks=0,
                         coefficients=0,nonzero=0,direct_ns=0,shared_ns=0,wins=0))
        v['slots']+=1
        v['outputs']+=count*16
        v['core_blocks']+=16*10
        v['reused_blocks']+=(count-1)*16*10
        v['coefficients']+=(count-1)*16*2560
        v['nonzero']+=nz
        v['direct_ns']+=d0+d1
        v['shared_ns']+=s0+s1
        v['wins']+=int(s0<d0)+int(s1<d1)
    # Both formats must have real paired observations. Report partial runs
    # distinctly. Some models can provide separate input rows for each expert.
    coverage={k:v['slots'] for k,v in formats.items()}
    expected={'IQ2_XXS':71,'IQ2_S':25}
    if any(count>expected[k] for k,count in coverage.items()):
        raise ValueError('K18 live format count')
    assessed=dict(coverage)
    distinct=[] if distinct is None else distinct
    for row in distinct:
        if len(row)!=3 or any(type(n)!=int for n in row):
            raise ValueError('K18 unmatched input fields')
        slot,kind,count=row
        if not 0<=slot<144 or slot%3==0 or slot in seen or kind not in (1,2) or not 1<=count<=12:
            raise ValueError('K18 unmatched input slot')
        seen.add(slot)
        fmt=('IQ2_XXS','IQ2_S')[kind-1]
        assessed[fmt]=assessed.get(fmt,0)+1
        if assessed[fmt]>expected[fmt]:
            raise ValueError('K18 unmatched format')
    return dict(enabled=bool(seen),verified=set(formats)==set(expected),complete=coverage==expected,
                assessed_all=assessed==expected,distinct=distinct,unmatched=len(distinct),
                shadow=True,scored=False,slots=len(records),outputs=sum(v['outputs'] for v in formats.values()),
                pairs=2,rows_per_slot=16,by_format=formats,records=records)


def k18_compute_stats(log):
    import re
    raw=re.findall(r'K18_COMPUTE '+r' '.join([r'(\d+)']*8)+r'\n',log)
    unmatched=re.findall(r'K18_DISTINCT (\d+) (\d+) (\d+)\n',log)
    if len(raw)!=log.count('K18_COMPUTE ') or len(unmatched)!=log.count('K18_DISTINCT '):
        raise ValueError('malformed K18 compute ledger')
    return k18_compute_summary([list(map(int,row)) for row in raw],[list(map(int,row)) for row in unmatched])


def k18_compute_check(stats,full=False):
    valid=stats.get('assessed_all') if full else stats.get('verified')
    if (not valid or not isinstance(stats.get('records'),list) or not isinstance(stats.get('distinct'),list)
            or k18_compute_summary(stats['records'],stats['distinct'])!=stats):
        raise ValueError('incomplete K18 compute evidence')
    return True
