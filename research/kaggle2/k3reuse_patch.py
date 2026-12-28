"""K3-REUSE hooks for llama.cpp b12966. Keep the native prefill reduction."""
from pathlib import Path
import hashlib


def patch_moe37(src):
    def splice(s, needle, replacement):
        if s.count(needle) != 1:
            raise ValueError('reuse runtime source mismatch: ' + needle[:60])
        return s.replace(needle, replacement, 1)

    folder = Path(src)/"ggml/src/ggml-cpu"
    cpu = folder/"ggml-cpu.c"
    x86 = folder/"arch/x86/quants.c"
    body = cpu.read_text()
    header = 'static void ggml_compute_forward_mul_mat_id_one_chunk('
    body = splice(body, header, K3_DISPATCH+'\n'+header+'\n    int k3_slot,')
    body = splice(body, '''            ggml_compute_forward_mul_mat_id_one_chunk(
                dst, src0,''', '''            ggml_compute_forward_mul_mat_id_one_chunk(
                k3_slot, dst, src0,''')
    begin = '    // reset current_chunk\n    for (int cur_a = ith; cur_a < n_as; cur_a += nth) {'
    body = splice(body, begin, '''    const int k3_projection = k3_slot_of(src0);
    if (ith == 0 && k3_projection >= 0) k3_before(src0, ids, k3_projection);
    // cne1 is the number of rows routed to one expert, not the input length.
    // Even one routed row can belong to a multi-token prefill.
    const char *k3_arm = getenv("K3_REUSE");
    const int k3_slot = ids->ne[1] == 1 && k3_arm && k3_arm[0] == '2' ? k3_projection : -1;
''' + begin)
    # Count successful native tiles once, after GGML has made its own decision.
    # In particular, never replace a tiled IQ reduction with a vec_dot reduction.
    tiled = '''        if (ggml_compute_forward_mul_mat_id_tiled(params, dst, cur_a, cne1, (const int32_t *) &MMID_MATRIX_ROW(cur_a, 0), tiled_scratch)) {'''
    body = splice(body, tiled, tiled + '''
            if (ith == 0 && k3_projection >= 0) k3_tiled(k3_projection);''')
    dot = '''                for (int64_t ir0 = iir0; ir0 < iir0 + blck_0 && ir0 < ir0_end; ++ir0) {
                    vec_dot(ne00, &tmp[ir0 - iir0], 0, src0_cur + ir0*nb01, 0, src1_col, 0, 1);
                }'''
    body = splice(body, dot, '''                if (k3_slot >= 0) {
                    const int nr = (int)(MIN(iir0+blck_0,ir0_end)-iir0);
                    const void *first = src0_cur + iir0*nb01;
                    GGML_ASSERT(vec_dot_type == (type == GGML_TYPE_Q2_0 ? GGML_TYPE_Q8_0 : GGML_TYPE_Q8_K));
                    GGML_ASSERT(k3_packed_rows(type,(int)ne00,nr,tmp,first,nb01,src1_col));
                    if (iir0==0 && i12==0 && id==0) {
                        k3_verify(k3_slot,type,(int)ne00,first,nb01,src1_col,tmp,nr,true,vec_dot);
                    }
                } else {
''' + dot + "\n                }")
    blocks = x86.read_text() + """
#if !defined(__AVX2__) || !defined(__FMA__)
#error K3_REUSE_requires_AVX2_and_FMA
#endif
""" + K3_KERNELS
    x86.write_text(blocks)
    cpu.write_text(body)
    return hashlib.sha256((body + blocks).encode()).hexdigest()
