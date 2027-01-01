"""Kamara 1.6. Concurrent demand gather for the validated K37A bridge."""
from k37prepare import read,replace


def patch(p):
    marker='def _mod_gather(s):'
    body=read('k16_ple.py').split('\n# RUNTIME\n',1)[1]
    body=body.replace('K16_GATHER_DEFINITION',repr(read('k16_ple.inc')))
    p=replace(p,marker,body+'\n\n'+marker)
    p=replace(p,'    s=_mod_gather(s.replace(needle,replacement));p.write_text(s)',
              '    s=_k16_gather(_mod_gather(s.replace(needle,replacement)));p.write_text(s)')
    compile(p,'k16-ple','exec')
    return p


# RUNTIME
def _k16_gather(s):
    anchor='static void ggml_compute_forward_get_rows_q('
    end='static void ggml_compute_forward_get_rows_f16('
    start=s.index(anchor)
    stop=s.index(end,start)
    op=s[start:stop]
    marker='    for (int64_t i = ir0; i < ir1; ++i) {'
    if op.count(marker)!=1 or op.count('GGML_ASSERT(k35_read(')!=1:
        raise ValueError('unexpected K37A operation')
    # Single publication per node. The ordinary GGML barrier at the end of
    # the op still covers all workers. Unsupported layouts use the original
    # validated per-row path. Invalid descriptors and IDs still fail closed.
    branch=r"""    static const bool k16_enabled = [](){
        const char *v=std::getenv("K16_PLE");
        return v && !std::strcmp(v,"1");
    }();
    if (k16_enabled && dst->op_params[0]==0x4137334b && nr>=2 && nr<=512 &&
        ne10==nr && nb10==sizeof(int32_t) && nb1>=160*sizeof(float) &&
        nb1%alignof(float)==0 && src1->type==GGML_TYPE_I32 && dst->type==GGML_TYPE_F32) {
        if (ith==0) {
            GGML_ASSERT(nc==160 && ne01==2 && src0->type==GGML_TYPE_IQ4_NL &&
                        src0->data && !std::memcmp(src0->data,"K37A-BRIDGE-10",14));
            static const char * const archive=std::getenv("K35_ARCHIVE");
            GGML_ASSERT(archive && *archive && src1->data && dst->data);
            static k16ple::gather pool;
            pool.run(archive,(int)nr,static_cast<const int32_t *>(src1->data),
                     static_cast<char *>(dst->data),nb1,nth);
        }
        return;
    }
"""
    return s[:start]+K16_GATHER_DEFINITION+'\n'+op.replace(marker,branch+marker)+s[stop:]


def k16_ple_stats(logs):
    import re
    keys='workers batches rows parallel_rows fallbacks ns peak outer'.split()
    matches=re.findall('K16_PLE '+' '.join(key+r'=(\d+)' for key in keys),logs)
    last=dict.fromkeys(keys,0)
    valid=bool(matches)
    for entry in matches:
        row=dict(zip(keys,map(int,entry)))
        delta=row['rows']-last['rows']
        valid &= (1<=row['workers']<=16 and 0<row['outer'] and 0<row['peak']<=row['workers']
                  and row['peak']>=last['peak'] and row['ns']>last['ns']
                  and (not last['workers'] or row['workers']==last['workers'])
                  and row['batches']==last['batches']+1 and 2<=delta<=512
                  and 0<=row['parallel_rows']-last['parallel_rows']<=delta
                  and row['fallbacks']==(row['batches'] if row['workers']==1 else 0)
                  and (row['workers']>1 or not row['parallel_rows']))
        last=row
    return dict(last,enabled=bool(matches),verified=bool(valid),
                concurrent=bool(valid and last['peak']>1 and last['parallel_rows']))
