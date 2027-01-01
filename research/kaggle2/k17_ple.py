"""Lossless K37A scale/centroid lookup. Keep K16's row cache and gather."""
from k37prepare import read, replace
from k141_placement import _hook


def _lookup(c):
    # K3RAM_FAST=0 uses this decoder. Leave fast and ordinary GGML rows alone.
    c=replace(c,'    std::once_flag ready;',r'''    std::once_flag ready;
    struct book17 { float vector[256][32][4]; };
    static_assert(sizeof(book17)==131072,"K17 PLE table size");
    book17 *lut17 = nullptr;
    uint64_t checked17 = 0;''')
    c=replace(c,'    void report() const {',r'''    void report() const {
        if (lut17) std::fprintf(stderr,"K17_PLE rows=%llu checked=%llu bytes=%zu\n",
                (unsigned long long)hits,(unsigned long long)checked17,sizeof(book17));''')
    c=replace(c,'    ~k37_ref() {\n        report();','    ~k37_ref() {\n        report();\n        delete lut17;')
    # Reuse the original arithmetic verbatim as the disabled path and
    # first-row oracle. No extra I/O. Ready publishes the immutable table.
    start=c.index('        const uint8_t *p = bytes;')
    end=c.index('        ++requests;',start)
    decoder=c[start:c.index('        std::lock_guard<std::mutex> guard(lock);',start)]
    transform=c[start:end]
    c=replace(c,'    }\n    bool row(const char *path, uint32_t id, float *out) {',r'''        const char *on = std::getenv("K17_PLE");
        if (on && !std::strcmp(on,"1")) {
            lut17 = new book17;
            for (unsigned s=0;s<256;++s)
                for (unsigned i=0;i<32;++i)
                    for (unsigned j=0;j<4;++j)
                        lut17->vector[s][i][j] = table[128+s]*table[4*i+j];
        }
    }
    void scalar17(const uint8_t *bytes, float *out) const {
''' + decoder + r'''    }
    bool row(const char *path, uint32_t id, float *out) {''')
    return replace(c,transform,r'''        if (lut17) {
            const auto &book=lut17->vector[bytes[0]];
            for (unsigned g=0;g<5;++g) {
                // Exactly 40 bits per eight indices, little endian, no overread.
                const auto *p=bytes+1+5*g;
                uint32_t lo;
                std::memcpy(&lo,p,sizeof(lo));
                const uint64_t bits=lo|(uint64_t(p[4])<<32);
                for (unsigned j=0;j<8;++j) {
                    const unsigned idx=(bits>>(5*j))&31u;
                    std::memcpy(out+32*g+4*j,book[idx],4*sizeof(float));
                }
            }
        } else scalar17(bytes,out);
        std::lock_guard<std::mutex> guard(lock);
        if (lut17 && checked17<32) {
            float reference[160];
            scalar17(bytes,reference);
            if (std::memcmp(out,reference,sizeof(reference))) {
                std::fprintf(stderr,"K17_PLE_MISMATCH\n");
                std::abort();
            }
            ++checked17;
        }
''')


def patch(p):
    hook=_hook(p)
    p=replace(p,repr(hook),repr(_lookup(hook)))
    stats=read('k17_ple.py').split('\n# RUNTIME\n',1)[1]
    marker='def k16_ple_stats(logs):'
    p=replace(p,marker,stats+'\n\n'+marker)
    compile(p,'k17-ple','exec')
    return p


# RUNTIME
def k17_ple_stats(logs):
    import re
    rows=checked=size=0
    matches=re.findall(r'K17_PLE rows=(\d+) checked=(\d+) bytes=(\d+)',logs)
    verified=bool(matches) and 'K17_PLE_MISMATCH' not in logs
    for numbers in matches:
        last=rows
        rows,checked,size=map(int,numbers)
        verified &= rows>=last and rows>0 and checked==min(32,rows) and size==131072
    return dict(enabled=bool(matches),verified=verified,rows=rows,checked=checked,bytes=size)
