"""Isolated 1.4 compute arms and private block divergence witnesses for b12966."""
import ast
from k37prepare import read, replace

DECL=r'''
extern void k14_decode4(int,float *,const void *,size_t,const void *);
extern void k14_reuse4(int,float **,const void *,size_t,const void **);
static bool k14_enabled(void) {
    static _Thread_local int flag=-1;
    if (flag<0) {
        const char *v=getenv("K14_QUAD");
        flag=v && !strcmp(v,"1");
    }
    return flag==1;
}
// Independently check each worker's first full tile against native vec_dot.
static void k14_verify(int n, const void *first, size_t stride, const void *x,
                       int nr, float *out, ggml_vec_dot_t oracle, int kind, int lane) {
    static _Thread_local int observed[2];
    if (observed[kind]) return;
    for (int i=0;i<nr;++i) {
        float native;
        oracle(n,&native,0,(const char *)first+i*stride,0,x,0,1);
        GGML_ASSERT(isfinite(native) && !memcmp(&native,out+i,sizeof native));
    }
    if (lane==(kind?3:0) && nr>=4) {
        observed[kind]=1;
        fprintf(stderr,"K14_TILE_EXACT kind=%d\n",kind);
    }
}
'''

GROUP=r'''
                if (k3_slot==-2 && type==GGML_TYPE_IQ2_XXS && ne00==2560 &&
                    ir1+3<ir1_end && ir1+3<iir1+blck_1 && k14_enabled()) {
                    const void *activations[4]={src1_col};
                    float *targets[4]={dst_col+iir0};
                    for (int lane=1;lane<4;++lane) {
                        const struct mmid_row_mapping m=MMID_MATRIX_ROW(cur_a,ir1+lane);
                        const int64_t tx=m.i1%ne11, ty=m.i2;
                        activations[lane]=(const char *)wdata+
                            (src1_cont || src1->type!=vec_dot_type
                                ? (tx+ty*ne11)*row_size : (tx*nb11+ty*nb12));
                        targets[lane]=(float *)((char *)dst->data+m.i1*nb1+ty*nb2)+iir0;
                    }
                    const int nr=(int)(MIN(iir0+blck_0,ir0_end)-iir0);
                    const void *first=src0_cur+iir0*nb01;
                    GGML_ASSERT(nr>0 && nr<=16 && vec_dot_type==GGML_TYPE_Q8_K);
                    k14_reuse4(nr,targets,first,nb01,activations);
                    for (int lane=0;lane<4;++lane)
                        k14_verify(2560,first,nb01,activations[lane],nr,targets[lane],vec_dot,1,lane);
                    ir1+=3;
                    continue;
                }
'''
ONE=r'''                    if (type==GGML_TYPE_IQ2_XXS && ne00==2560 && k14_enabled()) {
                        GGML_ASSERT(nr>0 && nr<=16);
                        k14_decode4(nr,tmp,first,nb01,src1_col);
                        k14_verify(2560,first,nb01,src1_col,nr,tmp,vec_dot,0,0);
                    } else '''

# Only worker zero reaches k3_before. Hash per input position (not per batch)
# so the comparison does not depend on how many rows surround position 19.
ROUTE=r'''
static void k14_route_trace(const struct ggml_tensor *ids,int slot) {
    static int on=-1;
    if (on<0) on=getenv("K13_BLOCKS")!=NULL && getenv("K11_DIR")!=NULL;
    if (!on || ids->ne[1]>16) return;
    static unsigned calls;
    static uint64_t rows[16];
    for (int t=0;t<ids->ne[1];++t) {
        if (!calls) rows[t]=UINT64_C(14695981039346656037);
        for (int j=0;j<ids->ne[0];++j) {
            int32_t id;
            memcpy(&id,(const char *)ids->data+t*ids->nb[1]+j*ids->nb[0],sizeof(id));
            if (id>=0) rows[t]=(rows[t]^((uint64_t)slot*512+(unsigned)id+1))*UINT64_C(1099511628211);
        }
    }
    if (++calls==144) {
        calls=0;
        char name[4096];
        int n=snprintf(name,sizeof name,"%s/k14-route.bin",getenv("K11_DIR"));
        if (n>0 && (size_t)n<sizeof name) {
            FILE *f=fopen(name,"ab");
            if (f) { fwrite(rows,sizeof(rows[0]),(size_t)ids->ne[1],f); fclose(f); }
        }
    }
}
'''

# Time the ordinary argmax separately. Keep IDs and scores in ephemeral private
# files and export only the margin, relative ordering, route parity and KV span.
FOCUS=r'''
    if (start<=50 && 50<start+count) {
        const int j=50-start;
        const float *v=llama_get_logits_ith(ctx,j);
        int runner=-1;
        for (int i=0;i<n_vocab;++i) {
            if (i!=best[j] && (runner<0 || v[i]>v[runner]) && !llama_vocab_is_eog(vocab,i)) runner=i;
        }
        FILE *trace=std::fopen((std::string(std::getenv("K11_DIR"))+"/k14-focus").c_str(),"w");
        if (trace) {
            const int last=(int)llama_memory_seq_pos_max(llama_get_memory(ctx),0);
            if (runner>=0) std::fprintf(trace,"%d %d %.9g %d %d\n",best[j],runner,
                                (double)v[best[j]]-v[runner],last,start+count-1);
            std::fclose(trace);
        }
    }
'''

def patch(p):
    for var in ('K3_KERNELS','K3_DISPATCH','K13_PROBE'):
        line,=[s for s in p.splitlines() if s.startswith(var+'=')]
        native=ast.literal_eval(line.partition('=')[2])
        if var=='K3_KERNELS':
            native+='\n'+read('k14_compute.inc')
        elif var=='K3_DISPATCH':
            mark='static void k3_before(const struct ggml_tensor *w, const struct ggml_tensor *ids, int slot) {'
            native=replace(native,mark,ROUTE+mark)
            mark='    if (ids->ne[1]==1) ++k3_single[slot];'
            native=replace(native,mark,'    k14_route_trace(ids,slot);\n'+mark)
        else:
            mark='            checked+=count;'
            native=replace(native,mark,'''            if (fmt==1) {
                const void *x[4]={a,b,b,a};
                float tmp[4][16];
                float *dst[4]={tmp[0],tmp[1],tmp[2],tmp[3]};
                k14_decode4(count,tmp[0],first,step,a);
                if (memcmp(tmp[0],ref,count*sizeof(float))) return 14;
                k14_reuse4(count,dst,first,step,x);
                for (int k=0;k<4;++k)
                    if (memcmp(tmp[k],x[k]==a?ref:ref2,count*sizeof(float))) return 15;
            }
'''+mark)
        p=replace(p,line,var+'='+repr(native))
    mark='    blocks = x86.read_text() + """'
    p=replace(p,mark,"""    body = splice(body, header, %r+header)
    target='                if (k3_slot==-2 && ir1+1<ir1_end'
    body = splice(body, target, %r+target)
    target='                    if (!(k13_choice(type,ne00)&1)'
    body = splice(body, target, %r+target.lstrip())
"""%(DECL,GROUP,ONE)+mark)
    mark='    const long long end = done + (k11timing::now()-select_begin);'
    p=replace(p,mark,mark+FOCUS)
    mark="    prefix=k13_http('tokenize',dict(content=prompt,"
    p=replace(p,mark,'    prompt=k14_block_prompt or prompt\n'+mark)
    mark="    scratch=root/'k13-argmax'"
    p=replace(p,mark,mark+"\n    ref19=None\n    focus=root/'k14-focus'\n    routes=root/'k14-route.bin'")
    mark='            control.write_text(str(width))'
    p=replace(p,mark,'            focus.unlink(missing_ok=True)\n            routes.unlink(missing_ok=True)\n'+mark)
    mark='            item=k13_analyze_blocks(width,known[1:],lines,graphs)'
    p=replace(p,mark,mark+"""
            pos19=k14_focus(focus,routes,ref19,item)
            if width==1:
                ref19=pos19""")
    mark='            scratch.unlink(missing_ok=True)\n        records.append(item)'
    p=replace(p,mark,"""            scratch.unlink(missing_ok=True)
            focus.unlink(missing_ok=True)
            routes.unlink(missing_ok=True)
        records.append(item)""")
    mark="    e.pop('K13_REJECTION_DIR',None)"
    p=replace(p,mark,mark+'\n    k14_flags(args,e,h)')
    mark='    return pool_wait(ram_server,'
    p=replace(p,mark,"    ram_server.k14_quad=e.get('K14_QUAD')=='1'\n"+mark)
    mark='import threading\n_stop37='
    p=replace(p,mark,read('k14_compute.py').split('\n# COMPUTE_RUNTIME\n',1)[1]+'\n'+mark)
    compile(p,'k14-compute','exec')
    return p


# COMPUTE_RUNTIME
k14_arm='A'
k14_block_prompt=None


def k14_configure(arm):
    global k14_arm
    if arm not in ('A','B','C','D','E'):
        raise ValueError('unknown compute arm')
    k14_arm=arm


def k14_used(log):
    return sum(log.count('K14_TILE_EXACT kind='+k) for k in ('0','1'))


def k14_flags(args,e,help_text):
    # Retain the original 4-way prefill. With the same 4-vCPU quota, test
    # leaving one vCPU for the readers during single-token attention/decode.
    import re
    e.pop('K14_QUAD',None)
    if k14_arm in ('B','E'):
        if len(r.get('kernel_trial',{}).get('trials',[]))!=6:
            raise ValueError('missing K14 arithmetic proof')
        e['K14_QUAD']='1'
    if k14_arm in ('C','E'):
        args[args.index('--threads')+1]='3'
        for name in ('--poll','--poll-batch'):
            if re.search(r'(?<!\S)'+name+r'(?=\s)',help_text):
                args.extend([name,'0'])


def k14_verify_process(pid):
    from pathlib import Path
    directory=Path('/proc')/str(pid)
    cmd=(directory/'cmdline').read_bytes().decode().strip('\0').split('\0')
    if pid!=ram_server.pid or ram_server.poll() is not None:
        raise ValueError('unexpected K14 server process')
    quad=ram_server.k14_quad
    return k14_check_cmd(cmd,quad)


def k14_check_cmd(cmd,quad):
    def value(flag):
        return int(cmd[cmd.index(flag)+1]) if flag in cmd else None
    obs=dict(threads=value('--threads'),threads_batch=value('--threads-batch'),
             poll=value('--poll'),poll_batch=value('--poll-batch'),quad=quad)
    low=k14_arm in ('C','E')
    if (quad!=(k14_arm in ('B','E')) or obs['threads']!=(3 if low else 4)
        or obs['threads_batch'] not in (4,None)
        or any(obs[k] not in ((0,None) if low else (None,)) for k in ('poll','poll_batch'))
        or value('--parallel')!=1 or value('--n-gpu-layers')!=0):
        raise ValueError('compute settings mismatch')
    return dict(obs,matched=True)


def k14_focus(path,routepath,ref,item):
    import math,struct
    best,runner,margin,last,expected=path.read_text().split()
    route=routepath.read_bytes()
    if len(route)!=96*8 or not math.isfinite(float(margin)) or float(margin)<0 or best==runner:
        raise ValueError('incomplete position 19 evidence')
    vector=struct.unpack('=96Q',route)
    item['position19']=dict(margin=float(margin),kv_last=int(last),kv_expected=int(expected),
                            kv_matches=None if int(last)<0 else last==expected)
    if ref is not None:
        a,b,base=ref
        changed=[i-31 for i in range(32,96) if base[i]!=vector[i]]
        item['position19'].update(
            pair_inverted=a==runner and b==best,top1_equal=a==best,
            prefix_routes_equal=vector[:32]==base[:32],routes_equal=vector[50]==base[50],
            first_route_change=changed[0] if changed else None)
    return best,runner,vector
