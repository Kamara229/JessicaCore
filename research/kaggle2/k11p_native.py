"""Wall-time breakdown on the pinned single-server CPU backend, worker zero."""


def k11p_patch(src):
    import hashlib
    path = src/'ggml/src/ggml-cpu/ggml-cpu.c'
    body = path.read_text()
    prefix, marker, rest = body.partition('static thread_ret_t ggml_graph_compute_thread(void * data) {')
    core, closing, suffix = rest.partition('\n    return 0;\n}')
    if not marker or not closing or 'struct k11p_graph' in body:
        raise ValueError('unexpected CPU graph worker')

    def inject(needle, code):
        nonlocal core
        if core.count(needle)!=1:
            raise ValueError('CPU timer seam mismatch: '+needle[:60])
        core=core.replace(needle,code)

    loop='    for (int node_n = 0;'
    inject(loop,'''    struct k11p_graph k11p = {0};
    if (state->ith == 0) k11p_start(&k11p);

'''+loop)
    fusion='        const int n_fused = ggml_cpu_try_fuse_ops'
    inject(fusion,'        const uint64_t k11p_tick = k11p.root ? k11p_now() : 0;\n'+fusion)
    poll='        if (state->ith == 0 && cplan->abort_callback &&'
    inject(poll,'''        if (k11p.root) k11p_node(&k11p, node, n_fused, k11p_now()-k11p_tick);

'''+poll)
    outer='            ggml_barrier(state->threadpool);'
    inject(outer,'''            const uint64_t k11p_wait = k11p.root ? k11p_now() : 0;
            ggml_barrier(state->threadpool);
            if (k11p.root) k11p_sync(&k11p, k11p_now()-k11p_wait);''')
    final='\n    ggml_barrier(state->threadpool);'
    inject(final,'''
    const uint64_t k11p_final = k11p.root ? k11p_now() : 0;
    ggml_barrier(state->threadpool);
    if (k11p.root) {
        const uint64_t k11p_end = k11p_now();
        k11p_sync(&k11p, k11p_end-k11p_final);
        k11p_finish(&k11p, k11p_end);
    }''')
    data = prefix+K11P_NATIVE+'\n'+marker+core+closing+suffix
    path.write_text(data)
    return hashlib.sha256(path.read_bytes()).hexdigest()
