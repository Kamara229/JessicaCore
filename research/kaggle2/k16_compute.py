"""Lossless packed expert kernels for b12966. No extra permanent weight data."""
import ast
from k37prepare import read,replace

DECL=r"""
extern bool k16_rows(enum ggml_type,int,int,float *,const void *,size_t,const void *);
static inline bool k16_try(enum ggml_type type,int n,int rows,float *out,const void *w,
                           size_t stride,const void *a,ggml_vec_dot_t oracle) {
    static _Thread_local int mask=-2;
    static _Thread_local int seen;
    if (mask==-2) {
        const char *on=getenv("K16_COMPUTE"), *value=getenv("K16_CPU_MASK");
        mask=on && !strcmp(on,"1") && value && value[0]>='0' && value[0]<='7' && !value[1]
             ? value[0]-'0' : -1;
    }
    if (mask<0) return false;
    const int bit=(type==GGML_TYPE_Q2_0 && n==640) ? 1 :
                  (type==GGML_TYPE_IQ2_XXS && n==2560) ? 2 :
                  (type==GGML_TYPE_IQ2_S && n==2560) ? 4 : 0;
    if (!bit || (!(mask&bit) && (seen&bit))) return false;
    if (!k16_rows(type,n,rows,out,w,stride,a)) return false;
    // Compare each worker's first real tile even for unselected formats.
    // The fallback overwrites every output of an unselected trial.
    if (!(seen&bit)) {
        for (int j=0;j<rows;++j) {
            float native;
            oracle(n,&native,0,(const uint8_t *)w+j*stride,0,a,0,1);
            GGML_ASSERT(isfinite(native) && !memcmp(&native,out+j,sizeof native));
        }
        seen|=bit;
        fprintf(stderr,"K16_TILE_EXACT bit=%d used=%d rows=%d\n",bit,!!(mask&bit),rows);
    }
    return !!(mask&bit);
}
"""
ONE=r"""                    if (k16_try(type,(int)ne00,nr,tmp,first,nb01,src1_col,vec_dot)) {
                        // Output is already in tmp. Keep the existing slot verification below.
                    } else """

def probe(base):
    src=base[:base.index('            if (!k3_packed_rows(')]
    src=replace(src,'static int k13_probe(int fmt,enum ggml_type type,int n) {',
                'static int k13_probe(int fmt,enum ggml_type type,int n,int prior) {')
    src=replace(src,'int exact[2]={1,1},checked=0;','int exact=1,checked=0;')
    return src+r"""
            if ((prior ? !k13_rows(type,n,count,out,NULL,first,step,a,NULL)
                       : !k3_packed_rows(type,n,count,out,first,step,a))
                 || memcmp(out,ref,count*sizeof(float))) return 16;
            if (!k16_rows(type,n,count,out,first,step,a) || memcmp(out,ref,count*sizeof(float))
                || !k16_rows(type,n,count,out2,first,step,b) || memcmp(out2,ref2,count*sizeof(float)))
                exact=0;
            checked+=count*2;
        }
    }
    printf("%d %d %d %d %d %d",fmt,n,prior,exact,checked,REPS*ROWS);
    for (int run=0;run<7;++run) {
        uint64_t elapsed[2]={0};
        for (int h=0;h<2;++h) {
            const int trial=(h+run)%2;
            uint64_t start=k13_clock();
            for (int l=0;l<REPS;++l) for (int j=0;j<TILES;++j) {
                const uint8_t *first=w+16*j*step;
                float out[16];
                if (trial) k16_rows(type,n,16,out,first,step,a);
                else if (prior) k13_rows(type,n,16,out,NULL,first,step,a,NULL);
                else k3_packed_rows(type,n,16,out,first,step,a);
                __asm__ __volatile__("" : : "r"(out) : "memory");
            }
            elapsed[trial]=k13_clock()-start;
        }
        printf(" %llu %llu",(unsigned long long)elapsed[0],(unsigned long long)elapsed[1]);
    }
    puts("");
    free(w);free(a);free(b);
    return 0;
}
int main(int argc,char **argv) {
    if (argc!=2) return 16;
    int mask=atoi(argv[1]);
    for (int i=0;i<65536;i++) ggml_table_f32_f16[i]=_cvtsh_ss((uint16_t)i);
    // Complete compact sign code domain, at all four offsets.
    for (uint32_t t=0;t<128;t++) {
        const uint32_t v=t|(t<<7)|(t<<14)|(t<<21)|UINT32_C(0xf0000000);
        uint8_t bits[32];
        _mm256_storeu_si256((__m256i *)bits,k16_expand(_mm256_set1_epi32((int)v)));
        for(int i=0;i<32;++i) for(int j=0;j<8;++j)
            if ((((bits[i]>>j)&1)?-1:1)!=keven_signs_q2xs[8*t+j]) return 17;
    }
    int code=k13_probe(0,GGML_TYPE_Q2_0,640,mask&1);
    if (!code) code=k13_probe(1,GGML_TYPE_IQ2_XXS,2560,(mask>>1)&1);
    if (!code) code=k13_probe(2,GGML_TYPE_IQ2_S,2560,(mask>>2)&1);
    return code;
}
"""

def patch(p):
    def get(key):
        line,=[v for v in p.splitlines() if v.startswith(key+'=')]
        return line,ast.literal_eval(line.partition('=')[2])
    line,c=get('K3_KERNELS')
    p=replace(p,line,'K3_KERNELS='+repr(c+'\n'+read('k16_compute.inc')))
    line,c=get('K13_PROBE')
    p=replace(p,line,line+'\nK16_PROBE='+repr(probe(c)))
    seam='    blocks = x86.read_text() + """'
    p=replace(p,seam,"""    body = splice(body, header, %r+header)
    target='                    if (type==GGML_TYPE_IQ2_XXS && ne00==2560 && k14_enabled())'
    body = splice(body, target, %r+target.lstrip())
"""%(DECL,ONE)+seam)
    start=p.index('def k13_probe_cpu(src):')
    end=p.index('\n\n',p.index("code=getattr(exc,'returncode',None)",start))
    runner=p[start:end]
    runner=replace(runner,'def k13_probe_cpu(src):','def k16_probe_cpu(src,prior):')
    runner=replace(runner,'+K13_PROBE)', '+K16_PROBE)')
    runner=replace(runner,'subprocess.run([exe],','subprocess.run([exe,str(prior)],')
    runner=replace(runner,'k13_choose(test.stdout)','k16_choose(test.stdout,prior)')
    p=p[:end]+'\n\n'+runner+'\n\n'+read('k16_compute.py').split('\n# RUNTIME\n',1)[1]+p[end:]
    marker="                emit('k13_kernels',**r['kernel_trial'])"
    p=replace(p,marker,marker+"""
                r['compute16']=k16_probe_cpu(src,r['kernel_trial']['mask'])
                if r['compute16'].get('trials') and all(x['exact'] for x in r['compute16']['trials']):
                    env['K16_CPU_MASK']=str(r['compute16']['mask'])
                else:
                    env.pop('K16_CPU_MASK',None)
                emit('k16_kernels',**r['compute16'])""")
    compile(p,'k16-compute','exec')
    return p


# RUNTIME
def k16_tiles(logs):
    import re
    checked=used=count=0
    for bit,active,rows in re.findall(r'K16_TILE_EXACT bit=([124]) used=([01]) rows=(\d+)',logs):
        if not 1<=int(rows)<=16:
            raise ValueError('incomplete K16 tile')
        checked|=int(bit)
        if int(active):
            used|=int(bit)
        count+=int(rows)
    return dict(checked_mask=checked,used_mask=used,rows=count)


def k16_used(logs):
    return k16_tiles(logs)['used_mask']


def k16_choose(raw,prior):
    import statistics
    rows=[list(map(int,s.split())) for s in raw.splitlines()]
    if len(rows)!=3 or type(prior)!=int or not 0<=prior<=63:
        raise ValueError('incomplete K16 probe')
    trials=[]
    mask=0
    for i,(fmt,n,old,exact,checked,count,*times) in enumerate(rows):
        if (fmt!=i or n!=(2560 if i else 640) or old!=((prior>>i)&1)
                or exact not in (0,1) or checked!=4704 or count!=32768 or len(times)!=14 or min(times)<=0):
            raise ValueError('invalid K16 trial')
        before,after=times[::2],times[1::2]
        baseline,candidate=map(statistics.median,(before,after))
        wins=sum(y<x for x,y in zip(before,after))
        selected=bool(exact and wins>=5 and 100*candidate<97*baseline)
        if selected:
            mask |= 1<<i
        trials.append(dict(format=('Q2_0','IQ2_XXS','IQ2_S')[i],width=n,checked=checked,
                           reference='k13' if old else 'k3',exact=bool(exact),wins=wins,
                           selected=selected,reference_ns_per_row=baseline/count,
                           candidate_ns_per_row=candidate/count,paired_ns=[[x,y] for x,y in zip(before,after)]))
    if not all(x['exact'] for x in trials):
        mask=0
        for item in trials:
            item['selected']=False
    return dict(scope='synthetic_single_activation_16_row_tiles_thread_cpu_ns',
                prior_mask=prior,mask=mask,repeats=7,rows_per_trial=32768,trials=trials)


def k16_compute_check(info,prior_mask):
    # Reconstruct the measured choices from raw alternating timings.
    raw=[]
    for i,trial in enumerate(info.get('trials',[])):
        times=trial['paired_ns']
        if (trial['exact'] is not True or len(times)!=7
                or any(len(pair)!=2 or any(type(t)!=int or t<=0 for t in pair) for pair in times)):
            raise ValueError('unchecked K16 arithmetic')
        raw.append(' '.join(map(str,[i,trial['width'],(prior_mask>>i)&1,1,trial['checked'],
                         info['rows_per_trial']]+[t for pair in times for t in pair])))
    if k16_choose('\n'.join(raw),prior_mask)!=info:
        raise ValueError('inconsistent K16 selection')
    return True
