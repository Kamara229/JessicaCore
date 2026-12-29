"""Instrument existing server synchronization points. No extra forced GPU/CPU fences."""
import hashlib

K11P_SERVER = r"""
#include <cstdio>
#include <string>
#include <cstdlib>
#include <cstdint>
#include <time.h>
#include <sys/resource.h>
namespace k11timing {
static long long now(clockid_t clock = CLOCK_MONOTONIC) {
    timespec t = {};
    GGML_ASSERT(clock_gettime(clock, &t) == 0);
    return (long long)t.tv_sec * 1000000000LL + t.tv_nsec;
}
// Never log input, output, sampler candidates, or paths.
static void record(int kind, int count, long long begin, long long end) {
    const char * root = std::getenv("K11_DIR");
    if (!root) return;
    const long long cpu = now(CLOCK_PROCESS_CPUTIME_ID);
    struct rusage ru = {};
    GGML_ASSERT(getrusage(RUSAGE_SELF, &ru) == 0);
    FILE * f = std::fopen((std::string(root)+"/k11-server.txt").c_str(), "a");
    GGML_ASSERT(f);
    GGML_ASSERT(std::fprintf(f,"%d %d %lld %lld %lld %ld %ld %ld %ld\n",
                  kind,count,begin,end,cpu,ru.ru_inblock,ru.ru_majflt,ru.ru_nvcsw,ru.ru_nivcsw)>0);
    GGML_ASSERT(std::fclose(f) == 0);
}
}
"""


def k11p_patch_server(src):
    p=src/'tools/server/server-context.cpp'
    s=p.read_text()
    def add(anchor, before='', after=''):
        nonlocal s
        if s.count(anchor)!=1:
            raise ValueError('unexpected server ABI '+anchor[:68])
        s=s.replace(anchor,before+anchor+after)
    add('constexpr int HTTP_POLLING_SECONDS = 1;',before=K11P_SERVER+'\n')
    anchor='''        queue_tasks.yield_to_queue([&]() {
            ret = llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch.view.get());
            if (ret == 0 && has_output) {
                llama_synchronize(ctx_tgt);
            }
        });'''
    add(anchor, before='''        const auto k11p_begin = k11timing::now();
''',after='''
        k11timing::record(ret ? -1 : batch.tokens[off].is_prompt ? 0 : 1,
                          (int)batch.view.size(), k11p_begin, k11timing::now());''')
    add('''            llama_token id;
            {
                scoped_timer timer(t_sampl, n_sampl);
                id = common_sampler_sample(slot.smpl.get(), slot.ctx_tgt, tok_idx);''',
        before='            const auto k11p_sample = k11timing::now();\n')
    add('''            common_sampler_accept(slot.smpl.get(), id, true);

            // here we have synchronized the llama_context (due to the sampling above), so we can do time measurement''',
        after='''
            k11timing::record(2, (int)slot.stats.n_gen + 1, k11p_sample, k11timing::now());''')
    p.write_text(s)
    return hashlib.sha256(p.read_bytes()).hexdigest()
