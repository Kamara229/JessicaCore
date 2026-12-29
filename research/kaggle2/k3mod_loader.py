"""Bind the existing K37A table to the Qwen4exp graph without its original PLE shard.

The first and second GGUF files keep their exact identities. Their split
metadata names three shards. The last file is a tiny GGUF index entry for
our loader, containing a marker and no embedding rows. A stock loader will
reject it because its two placeholder rows cannot span the PLE head ranges.
"""
from k37prepare import read, replace


def mod_descriptor_bytes():
    import struct

    def string(data):
        return struct.pack('<Q', len(data)) + data

    # GGUF v3, one two-dimensional tensor, original split numbering.
    header = struct.pack('<4sIQQ', b'GGUF', 3, 1, 3)
    header += string(b'split.no') + struct.pack('<IH', 2, 2)
    header += string(b'split.count') + struct.pack('<IH', 2, 3)
    header += string(b'split.tensors.count') + struct.pack('<Ii', 5, 1224)
    header += string(b'per_layer_token_embd.weight')
    header += struct.pack('<IQQIQ', 2, 160, 2, 20, 0)  # IQ4_NL, offset 0
    header += bytes(-len(header) % 32)
    marker = b'K37A-BRIDGE-10'.ljust(180, b'\x00')
    return header + marker + bytes(-len(marker) % 32)


def _mod_graph(s):
    # Require the exact descriptor shape and a real external archive. Set a
    # tag on this GET_ROWS to distinguish it from every ordinary IQ4_NL op.
    start = s.index('        // the converter pads the table;')
    end = s.index('        per_layer_tok_embd = create_tensor(', start)
    s = s[:start] + r'''        const std::string ple_name = tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight").str();
        const auto * ple_w = ml.get_weight(ple_name.c_str());
        const char * archive_path = std::getenv("K35_ARCHIVE");
        if (!archive_path || !*archive_path || !ple_w || hparams.ple_head_dim != 160 ||
                ple_rows <= 2 || ple_rows > 320001536 || ple_w->tensor->type != GGML_TYPE_IQ4_NL ||
                ple_w->tensor->ne[0] != 160 || ple_w->tensor->ne[1] != 2 ||
                ggml_nbytes(ple_w->tensor) != 180) {
            throw std::runtime_error("invalid modular PLE descriptor or missing archive");
        }
        ple_rows = 2;
''' + s[end:]
    # Even speculative reads from the GGUF placeholder are forbidden.
    anchor = '        ggml_tensor * ple = model.per_layer_tok_embd;'
    start = s.index(anchor)
    end = s.index('    ggml_backend_tensor_set(rows,', start)
    s = s[:start] + '        // K37A owns the PLE rows. No GGUF prefetch.\n    }\n\n' + s[end:]
    anchor = '    ggml_tensor * emb = ggml_get_rows(ctx0, model.per_layer_tok_embd, rows);'
    if s.count(anchor) != 1:
        raise ValueError('unexpected PLE graph')
    return s.replace(anchor, anchor+'\n    emb->op_params[0] = 0x4137334b; // K37A')


def _mod_gather(s):
    # Preserve the bound check and kernel on all ordinary get_rows. Only
    # marked PLE gathers use archive bounds, without computing an address
    # relative to the descriptor for a logical row.
    q = s.index('static void ggml_compute_forward_get_rows_q(')
    a = s.index('        GGML_ASSERT(i01 >= 0 && i01 < ne01);', q)
    b = s.index('dequantize_row_q(', a)
    if 'k35_ple_row' not in s[a:b] or 'k35_read(' not in s[a:b]:
        raise ValueError('missing K37A hook')
    s = s[:a] + r'''        const bool tagged = dst->op_params[0] == 0x4137334b;
        const bool descriptor = nc == 160 && ne01 == 2 && src0->type == GGML_TYPE_IQ4_NL &&
                src0->data && std::memcmp(src0->data, "K37A-BRIDGE-10", 14) == 0;
        if (tagged || descriptor || std::strstr(src0->name, "per_layer_token_embd")) {
            GGML_ASSERT(tagged && descriptor && i11 == 0 && i12 == 0);
            GGML_ASSERT(i01 >= 0 && i01 < 320001536);
            static const char * const path = std::getenv("K35_ARCHIVE");
            GGML_ASSERT(path && *path);
            float *out = (float *)((char *)dst->data + i10*nb1);
            GGML_ASSERT(k35_read(path, (uint32_t)i01, out));
            static const bool witnessed = []() {
                std::fprintf(stderr, "K3MOD_ARCHIVE_ONLY\n");
                return true;
            }();
            (void)witnessed;
            continue;
        }
        GGML_ASSERT(i01 >= 0 && i01 < ne01);
        ''' + s[b:]
    check = 'if (!n || length != 792ULL + 26ULL*n) fail();'
    if s.count(check) != 2:
        raise ValueError('missing archive length checks')
    return s.replace(check, 'if (n != 320001536u || length != 792ULL + 26ULL*n) fail();')


def patch_mod_loader(p):
    """Patch the source builders before they compute runtime fingerprints."""
    local = read('k3mod_loader.py')
    functions = local[local.index('def mod_descriptor_bytes('):local.index('def patch_mod_loader(')]
    p = replace(p, 'def patch_runtime(src):', functions+'def patch_runtime(src):')
    p = replace(p, '    p.write_text("#include <cstdlib>', '    s=_mod_graph(s)\n    p.write_text("#include <cstdlib>')
    p = replace(p, '    s=s.replace(needle,replacement);p.write_text(s)',
                '    s=_mod_gather(s.replace(needle,replacement));p.write_text(s)')
    compile(p, 'modular_loader_payload', 'exec')
    return p
