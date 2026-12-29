"""Wall-clock subintervals inside the existing Local Pool CPU MUL_MAT_ID path.

All timing is by worker zero. The outer node includes the following six
disjoint spans plus instrumentation and dispatch overhead. The synchronous
read-batch wait and the second barrier wait are nested diagnostics. Reads
include forward fetches at the issuing projection; reload_bytes counts
payload only, at the projection demanding it. Neither is OS physical I/O.
"""

K11E_FIELDS = ('plan_ns','lean_plan_ns','fill_ns','sync_ns','compute_ns',
               'calls','bytes','reloads','reload_bytes','hits','misses',
               'projections','lean_wait_ns','fill_wait_ns','setup_ns','lean_used')
K11E_COLUMNS = ('projections','compute_ns','lean_wait_ns','fill_ns','fill_wait_ns',
                'reload_bytes','hits','misses')

K11E_DECL = r"""
// Worker zero only, one CPU sequence. The same existing barriers continue to
// publish cache state. No times from the concurrent IO workers are summed.
#define K11E_COUNT 16
static uint64_t k11e[K11E_COUNT];
static uint64_t k11e_layer[51][8];
static uint64_t k11e_lean, k11e_wait, k11e_scale_wait;

static inline uint64_t k11e_now(void) {
    struct timespec t;
    GGML_ASSERT(clock_gettime(CLOCK_MONOTONIC,&t)==0);
    return (uint64_t)t.tv_sec*UINT64_C(1000000000)+(uint64_t)t.tv_nsec;
}
static void k11e_detail(void) {
    // Export a fixed-size sparse summary per graph, including empty graphs.
    // No expert IDs, weights, inputs or generated text leave this process.
    const char *dir=getenv("K11_DIR");
    if (dir && *dir) {
        char name[4096];
        int n=snprintf(name,sizeof(name),"%s/k11detail.bin",dir);
        GGML_ASSERT(n>0 && n<(int)sizeof(name));
        FILE *f=fopen(name,"ab");
        GGML_ASSERT(f && fwrite(k11e_layer,sizeof(k11e_layer),1,f)==1);
        GGML_ASSERT(fclose(f)==0);
    }
    memset(k11e_layer,0,sizeof(k11e_layer));
}
"""

K11E_END = r"""
    if (!ith && k3_cached) {
        const uint64_t end=k11e_now();
        GGML_ASSERT(k11e_wait<=k11e_lean && k11e_lean<=e_after-e_plan && k11e_scale_wait<=end-e_compute);
        // setup = activation conversion, grouping and control metadata.
        // compute includes fused unpack + dot, tiled kernels, scale and
        // arithmetic witnesses up to worker 0 return, NOT the outer barrier.
        const uint64_t values[K11E_COUNT]={
            e_after-e_plan-k11e_lean,
            k11e_lean,
            e_filled-e_fill,
            (e_fill-e_sync)+(e_ready-e_filled)+k11e_scale_wait,
            end-e_compute-k11e_scale_wait,
            atomic_load(&kl_calls)-e_calls,
            atomic_load(&kl_bytes)-e_bytes,
            k3_reload-e_reload, k3_reload_bytes-e_reload_bytes,
            k3_hits-e_hits, k3_misses-e_misses, 1,
            k11e_wait, e_ready-e_filled,
            (e_plan-e_begin)+(e_sync-e_after)+(e_compute-e_ready),
            lean_used-e_used
        };
        for (int j=0;j<K11E_COUNT;++j) k11e[j]+=values[j];
        const int indices[8]={11,4,12,2,13,8,9,10};
        const int fmt=k3_kind[k3_projection];
        GGML_ASSERT(fmt>=1 && fmt<=3);
        for (int j=0;j<8;++j) {
            k11e_layer[k3_projection/3][j]+=values[indices[j]];
            k11e_layer[47+fmt][j]+=values[indices[j]];
        }
    }
"""


def k11p_expert_patch(src):
    """Apply after patch_moe37 + pool_patch, before the outer graph timer."""
    import hashlib
    path=src/'ggml/src/ggml-cpu/ggml-cpu.c'
    def patch(code,old,new):
        if code.count(old)!=1:
            raise ValueError('missing or ambiguous MoE clock anchor '+old[:60])
        return code.replace(old,new)
    code=path.read_text()
    marker='static void lean_plan(int slot, const uint8_t active[512]);'
    code=patch(code,marker,K11E_DECL+'\n'+marker)
    code=patch(code,'    lean_plan(slot,active);','''    const uint64_t e_lean=k11e_now();
    lean_plan(slot,active);
    k11e_lean=k11e_now()-e_lean;''')
    code=patch(code,'        ++lean_batches;', '''        const uint64_t e_wait=k11e_now();
        ++lean_batches;''')
    marker='        pthread_mutex_unlock(&lean_lock);\n    }\n    // Only exact, fulfilled demands'
    code=patch(code,marker,marker.replace('\n    }','\n        k11e_wait=k11e_now()-e_wait;\n    }'))
    start=code.index('static void ggml_compute_forward_mul_mat_id_scale(')
    stop=code.index('static void ggml_compute_forward_mul_mat_id(',start)
    scale=patch(code[start:stop],'    ggml_barrier(params->threadpool);','''    const uint64_t e_scale=ith ? 0 : k11e_now();
    ggml_barrier(params->threadpool);
    if (!ith) k11e_scale_wait=k11e_now()-e_scale;''')
    code=code[:start]+scale+code[stop:]
    start=code.index('static void ggml_compute_forward_mul_mat_id(')
    stop=code.index('static void ggml_compute_forward(',start)
    s=code[start:stop]
    marker='    const int ith = params->ith;'
    s=patch(s,marker,marker+'''
    const uint64_t e_begin=ith ? 0 : k11e_now();
    uint64_t e_plan=0,e_after=0,e_sync=0,e_fill=0,e_filled=0,e_ready=0,e_compute=0;
    uint64_t e_calls=0,e_bytes=0,e_reload=0,e_reload_bytes=0,e_hits=0,e_misses=0,e_used=0;''')
    marker='    if (ith == 0 && k3_projection >= 0) k3_before(src0, ids, k3_projection);'
    s=patch(s,marker,'''    if (ith == 0 && k3_projection >= 0) {
        e_calls=atomic_load(&kl_calls);
        e_bytes=atomic_load(&kl_bytes);
        e_reload=k3_reload;
        e_reload_bytes=k3_reload_bytes;
        e_hits=k3_hits;
        e_misses=k3_misses;
        e_used=lean_used;
        k11e_lean=k11e_wait=k11e_scale_wait=0;
        e_plan=k11e_now();
        k3_before(src0,ids,k3_projection);
        e_after=k11e_now();
    }''')
    marker='    ggml_barrier(params->threadpool);\n\n    struct ggml_tensor k3_weight, k3_output;'
    s=patch(s,marker,'''    if (!ith && k3_cached) e_sync=k11e_now();
    ggml_barrier(params->threadpool);
    if (!ith && k3_cached) e_fill=k11e_now();

    struct ggml_tensor k3_weight, k3_output;''')
    marker='        k3_fill(k3_projection, ith, nth);\n        ggml_barrier(params->threadpool);'
    s=patch(s,marker,'''        k3_fill(k3_projection, ith, nth);
        if (!ith) e_filled=k11e_now();
        ggml_barrier(params->threadpool);
        if (!ith) e_ready=k11e_now();''')
    marker='    for (int cur_a = 0; cur_a < n_as; ++cur_a) {'
    s=patch(s,marker,'    if (!ith && k3_cached) e_compute=k11e_now();\n'+marker)
    marker='    ggml_compute_forward_mul_mat_id_scale(params, dst);'
    s=patch(s,marker,marker+'\n'+K11E_END)
    path.write_text(code[:start]+s+code[stop:])
    return hashlib.sha256(path.read_bytes()).hexdigest()


def k11p_expert_detail(root, selection, consume=True):
    """Sum selected graph records with layer and format totals cross-checked."""
    import numpy as np
    path=root/'k11detail.bin'
    keep=np.asarray(selection,dtype=bool)
    if keep.ndim!=1 or not len(keep) or path.stat().st_size!=len(keep)*51*8*8:
        raise ValueError('graph detail count mismatch')
    data=np.fromfile(path,dtype='<u8').reshape(len(keep),51,8)
    if not np.array_equal(data[:,:48].sum(axis=1),data[:,48:].sum(axis=1)):
        raise ValueError('layer/format evidence mismatch')
    totals=data[keep].sum(axis=0).tolist()
    if consume:
        path.unlink()
    return dict(graphs=int(keep.sum()),columns=list(K11E_COLUMNS),layers=totals[:48],
                formats=dict(zip(('Q2_0','IQ2_XXS','IQ2_S'),totals[48:])))
