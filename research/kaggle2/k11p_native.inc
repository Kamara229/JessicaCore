// Single CPU graph, worker-zero wall timeline. No new barriers. ggml-cpu.c
// b12966 fuses RMS_NORM+MUL only; that interval belongs to the leading op.
// Outer barrier time includes waiting for work still running on other cores.
// Internal barriers remain in the enclosing op and must not be added again.
enum k11p_kind {
    K11P_MOE, K11P_ATTN, K11P_ROUTER, K11P_SHARED, K11P_OUTPUT, K11P_PLE,
    K11P_NORM, K11P_RECUR, K11P_OTHER, K11P_SYNC, K11P_OVERHEAD, K11P_N
};
static const char * const k11p_labels[K11P_N] = {
    "moe", "attention", "router", "shared", "output", "ple", "norm",
    "recur", "other", "sync", "overhead"
};

struct k11p_graph {
    const char * root;
    uint64_t begin, totals[K11P_N], moe_wait, other_mm;
    int nodes, fused, experts, batch, output;
    bool pending_moe;
};

static uint64_t k11p_now(void) {
    struct timespec value;
    GGML_ASSERT(clock_gettime(CLOCK_MONOTONIC, &value) == 0);
    return (uint64_t)value.tv_sec*UINT64_C(1000000000) + (uint64_t)value.tv_nsec;
}

static void k11p_start(struct k11p_graph * g) {
    g->root = getenv("K11_DIR");
    if (!g->root || !*g->root) {
        g->root = NULL;
        return;
    }
#ifdef K11E_COUNT
    memset(k11e, 0, sizeof(k11e));
#endif
    g->begin = k11p_now();
}

// Qwen4exp callback and frozen GGUF names. Preserve an explicit "other"
// category for untagged helper operations; do not infer layers by position.
#define K11P_PREFIX(s, lit) (strncmp((s), (lit), sizeof(lit)-1) == 0)
static enum k11p_kind k11p_category(const struct ggml_tensor * node) {
    const char * n = node->name;
    const char * w = node->src[0] ? node->src[0]->name : "";
    switch (node->op) {
        case GGML_OP_MUL_MAT_ID:
            return K11P_MOE;
        case GGML_OP_MAP_CUSTOM1: // sole custom1 op in this graph
            return K11P_RECUR;
        case GGML_OP_RMS_NORM:
        case GGML_OP_GROUP_NORM:
        case GGML_OP_NORM:
        case GGML_OP_L2_NORM:
            return K11P_NORM;
        case GGML_OP_GATED_DELTA_NET:
        case GGML_OP_GATED_LINEAR_ATTN:
        case GGML_OP_SSM_CONV:
        case GGML_OP_SSM_SCAN:
        case GGML_OP_FLASH_ATTN_EXT:
        case GGML_OP_ROPE:
        case GGML_OP_LIGHTNING_INDEXER:
            return K11P_ATTN;
        case GGML_OP_IM2COL: // Qwen4exp PLE depthwise conv
            return K11P_PLE;
        case GGML_OP_GET_ROWS:
            if (node->op_params[0] == 0x4137334b || strstr(w, "per_layer_token_embd")) return K11P_PLE;
            break;
        case GGML_OP_MUL_MAT:
            if (!strcmp(n, "result_output") || !strcmp(w, "output.weight") ||
                    !strcmp(w, "token_embd.weight")) return K11P_OUTPUT;
            if (strstr(w, "_shexp.")) return K11P_SHARED;
            if (strstr(w, ".ffn_gate_inp.")) return K11P_ROUTER;
            if (strstr(w, ".ple_")) return K11P_PLE;
            if (strstr(w, ".attn_") || strstr(w, ".ssm_") || strstr(w, ".index_")) return K11P_ATTN;
            break;
        default:
            break;
    }
    if (K11P_PREFIX(n,"ffn_moe_")) {
        const char * tail = n+8;
        if (K11P_PREFIX(tail,"logits") || K11P_PREFIX(tail,"probs") || K11P_PREFIX(tail,"group_") ||
            K11P_PREFIX(tail,"argsort") || K11P_PREFIX(tail,"topk") || K11P_PREFIX(tail,"weights")) {
            return K11P_ROUTER;
        }
        return K11P_OTHER;
    }
    if (K11P_PREFIX(n,"ffn_shexp") || K11P_PREFIX(n,"shared_expert") ||
        K11P_PREFIX(n,"ffn_swiglu") || K11P_PREFIX(n,"ffn_silu")) return K11P_SHARED;
    if (K11P_PREFIX(n,"ple_")) return K11P_PLE;
    if (K11P_PREFIX(n,"attn_") || K11P_PREFIX(n,"linear_attn_") || K11P_PREFIX(n,"indexer_") ||
        K11P_PREFIX(n,"kq") || K11P_PREFIX(n,"Qcur") || K11P_PREFIX(n,"Kcur") ||
        K11P_PREFIX(n,"Vcur") || K11P_PREFIX(n,"conv_output") || K11P_PREFIX(n,"state_predelta") ||
        K11P_PREFIX(n,"beta") || K11P_PREFIX(n,"alpha") || K11P_PREFIX(n,"q_conv") ||
        K11P_PREFIX(n,"k_conv") || K11P_PREFIX(n,"v_conv")) return K11P_ATTN;
    return K11P_OTHER;
}
#undef K11P_PREFIX

static void k11p_node(struct k11p_graph * g, const struct ggml_tensor * node, int fused, uint64_t elapsed) {
    const enum k11p_kind kind = k11p_category(node);
    ++g->nodes;
    g->fused += fused;
    g->totals[kind] += elapsed;
    g->pending_moe = kind == K11P_MOE;
    if (g->pending_moe) {
        ++g->experts;
        if (node->src[2] && node->src[2]->ne[1] > g->batch) g->batch = (int)node->src[2]->ne[1];
    }
    if (kind == K11P_OUTPUT) ++g->output;
    if (kind == K11P_OTHER && node->op == GGML_OP_MUL_MAT) g->other_mm += elapsed;
}

static void k11p_sync(struct k11p_graph * g, uint64_t elapsed) {
    g->totals[K11P_SYNC] += elapsed;
    if (g->pending_moe) g->moe_wait += elapsed;
    g->pending_moe = false;
}

static void k11p_finish(struct k11p_graph * g, uint64_t end) {
    uint64_t counted = 0;
    for (int i = 0; i < K11P_OVERHEAD; ++i) counted += g->totals[i];
    GGML_ASSERT(end >= g->begin && end - g->begin >= counted);
    g->totals[K11P_OVERHEAD] = end - g->begin - counted;
    // File output is outside graph timing but inside the parent decode call.
#ifdef K11E_COUNT
    k11e_detail();
#endif
    char file[4096];
    const int len = snprintf(file, sizeof(file), "%s/k11-graphs.jsonl", g->root);
    GGML_ASSERT(len > 0 && (size_t)len < sizeof(file));
    FILE * fp = fopen(file, "ab");
    GGML_ASSERT(fp);
    fprintf(fp,"{\"start_ns\":%" PRIu64 ",\"end_ns\":%" PRIu64 ",\"ns\":%" PRIu64
               ",\"nodes\":%d,\"fused\":%d,\"experts\":%d,\"batch\":%d,\"output\":%d"
               ",\"moe_wait_ns\":%" PRIu64 ",\"other_mm_ns\":%" PRIu64 ",\"buckets\":{",
            g->begin,end,end-g->begin,g->nodes,g->fused,g->experts,g->batch,g->output,g->moe_wait,g->other_mm);
    for (int i = 0; i < K11P_N; ++i) {
        fprintf(fp,"%s\"%s\":%" PRIu64, i ? "," : "", k11p_labels[i],g->totals[i]);
    }
    fputs("},\"k11e\":[",fp);
#ifdef K11E_COUNT
    for (int i = 0; i < K11E_COUNT; ++i) fprintf(fp,"%s%" PRIu64, i ? "," : "", k11e[i]);
#endif
    fputs("]}\n",fp);
    GGML_ASSERT(!ferror(fp) && fclose(fp) == 0);
}
