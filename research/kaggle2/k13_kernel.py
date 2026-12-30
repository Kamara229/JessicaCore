"""Select exact per-format kernels on this CPU, without access to model tensors."""
import ast

from k37prepare import read, replace

# One process per server. Each thread reads the frozen selection once.
DISPATCH = r"""
extern bool k13_rows(enum ggml_type,int,int,float *,float *,const void *,size_t,const void *,const void *);
static inline void k13_confirm(enum ggml_type type, bool pair) {
    // Per worker, once after the first successful tile of each kind. This
    // witnesses execution somewhere in the server, not its count or speed.
    static _Thread_local unsigned seen;
    unsigned fmt = type==GGML_TYPE_Q2_0 ? 0 : type==GGML_TYPE_IQ2_XXS ? 1 : 2;
    unsigned flag = 1u << (fmt + (pair ? 3 : 0));
    if (!(seen & flag)) {
        seen |= flag;
        fprintf(stderr,"K13_KERNEL_USED bit=%u\n",flag);
    }
}
static int k13_choice(enum ggml_type type,int64_t n) {
    static _Thread_local int bits=-1;
    if (bits<0) {
        const char *flag=getenv("K13_CPU_MASK");
        bits=flag ? atoi(flag) : 0;
        if (bits<0 || bits>63) bits=0;
    }
    if (type==GGML_TYPE_Q2_0 && n==640) return bits;
    if (type==GGML_TYPE_IQ2_XXS && n==2560) return bits>>1;
    if (type==GGML_TYPE_IQ2_S && n==2560) return bits>>2;
    return 0;
}
"""

PAIR = r"""
                // A chunk never crosses a weight tensor or an expert. Keep
                // both routed slots, token indices and activation strides.
                if (k3_slot==-2 && ir1+1<ir1_end && ir1+1<iir1+blck_1 && (k13_choice(type,ne00)&8)) {
                    const struct mmid_row_mapping next=MMID_MATRIX_ROW(cur_a,ir1+1);
                    const int64_t next11=next.i1%ne11;
                    const int64_t next12=next.i2;
                    const char *act2=(const char *)wdata+
                        (src1_cont || src1->type!=vec_dot_type
                            ? (next11+next12*ne11)*row_size : (next11*nb11+next12*nb12));
                    float *dst2=(float *)((char *)dst->data+next.i1*nb1+next12*nb2);
                    const int nr=(int)(MIN(iir0+blck_0,ir0_end)-iir0);
                    float other[16];
                    if (k13_rows(type,(int)ne00,nr,tmp,other,src0_cur+iir0*nb01,nb01,src1_col,act2)) {
                        k13_confirm(type,true);
                        memcpy(dst_col+iir0,tmp,nr*sizeof(float));
                        memcpy(dst2+iir0,other,nr*sizeof(float));
                        ++ir1;
                        continue;
                    }
                }
"""

RUNNER = '''
def k13_used(logs):
    import re
    used=0
    for bit in re.findall(r'K13_KERNEL_USED bit=([0-9]+)',logs):
        if int(bit) in (1,2,4,8,16,32):
            used |= int(bit)
    return used


def k13_choose(raw):
    import statistics
    results=[]
    mask=0
    records=[list(map(int,line.split())) for line in raw.splitlines()]
    if len(records)!=6:
        raise ValueError('incomplete CPU trials')
    for index,line in enumerate(records):
        fmt,n,pair,exact,checked,tiles,*times=line
        if ((fmt,pair)!=divmod(index,2) or n!=(640 if fmt==0 else 2560)
            or exact not in (0,1) or checked!=2352*(1+pair) or tiles<=0 or len(times)!=14 or min(times)<=0):
            raise ValueError('invalid CPU trial')
        base=times[::2]
        test=times[1::2]
        old,new=map(statistics.median,(base,test))
        wins=sum(y<x for x,y in zip(base,test))
        chosen=bool(exact and wins>=5 and new*100<old*97)
        if chosen:
            mask |= 1 << (fmt+pair*3)
        results.append(dict(format=('Q2_0','IQ2_XXS','IQ2_S')[fmt],width=n,activations=1+pair,
                            exact=bool(exact),checked=checked,selected=chosen,wins=wins,
                            reference_ns_per_row=old/tiles,candidate_ns_per_row=new/tiles))
    return dict(scope='synthetic_16_row_tiles_thread_cpu_ns',repeats=7,mask=mask,trials=results)


def k13_probe_cpu(src):
    # Build from the already patched x86 TU. On failure the server uses its
    # original, verified K12 kernels. No secret or notebook text is logged.
    import subprocess
    import tempfile
    from pathlib import Path
    cpu=src/'ggml/src/ggml-cpu'
    isa=set(next((l for l in Path('/proc/cpuinfo').read_text().splitlines() if l.startswith('flags')), '').split())
    if not {'avx2','fma','f16c'}<=isa:
        return dict(mask=0,reason='isa')
    try:
        with tempfile.TemporaryDirectory(dir=src) as tmp:
            probe=Path(tmp)/'probe.c'
            exe=probe.with_suffix('')
            probe.write_text((cpu/'arch/x86/quants.c').read_text()+'\\n'+K13_PROBE)
            flags=['gcc','-O3','-std=gnu11','-DNDEBUG','-fno-strict-aliasing','-march=native',
                   '-D_GNU_SOURCE','-ffunction-sections','-fdata-sections','-Wl,--gc-sections']
            flags+=['-I'+str(d) for d in (src/'ggml/include',src/'ggml/src',cpu,cpu/'arch/x86')]
            subprocess.run(flags+[probe,'-o',exe,'-lm'],capture_output=True,check=True,timeout=60)
            test=subprocess.run([exe],capture_output=True,check=True,timeout=30,text=True)
            return k13_choose(test.stdout)
    except (OSError,ValueError,subprocess.SubprocessError) as exc:
        return dict(mask=0,reason=type(exc).__name__,code=getattr(exc,'returncode',None))
'''


def patch(payload: str) -> str:
    line,=[s for s in payload.splitlines() if s.startswith('K3_KERNELS=')]
    kernels=ast.literal_eval(line.partition('=')[2])
    declaration='K3_KERNELS='+repr(kernels+'\n'+read('k13_kernel.inc'))
    extension='\nK13_PROBE='+repr(read('k13_probe.inc'))+'\n'+RUNNER+'\n'
    p=replace(payload,line,declaration+extension)
    seam='    blocks = x86.read_text() + """'
    inject="""    body = splice(body, header, %r+header)
    body = splice(body,'ids->ne[1] == 1 && k3_packed ? k3_projection : -1;',
                       'ids->ne[1] == 1 && k3_packed ? k3_projection : (k3_cached ? -2 : -1);')
    body = splice(body,'                if (k3_slot >= 0) {',%r+'                if (k3_slot >= 0) {')
    body = splice(body,'                    GGML_ASSERT(k3_packed_rows(type,(int)ne00,nr,tmp,first,nb01,src1_col));',
                  '''                    if (!(k13_choice(type,ne00)&1) ||
                        !k13_rows(type,(int)ne00,nr,tmp,NULL,first,nb01,src1_col,NULL)) {
                        GGML_ASSERT(k3_packed_rows(type,(int)ne00,nr,tmp,first,nb01,src1_col));
                    } else {
                        k13_confirm(type,false);
                    }''')
""" % (DISPATCH,PAIR)
    p=replace(p,seam,inject+seam)
    seam='                emit(\'k11p_hardware\',**r["profile_hardware"])'
    p=replace(p,seam,seam+"""
                r['kernel_trial']=k13_probe_cpu(src)
                env['K13_CPU_MASK']=str(r['kernel_trial']['mask'])
                emit('k13_kernels',**r['kernel_trial'])""")
    seam="        run['read_queue']=lean_counts(logs)"
    p=replace(p,seam,seam+"""
        run['kernel_used_mask']=k13_used(logs)
        emit('k13_used',variant=variant,mask=run['kernel_used_mask'])""")
    compile(p,'k13-kernels','exec')
    return p
