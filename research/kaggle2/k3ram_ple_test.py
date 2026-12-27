"""Native synthetic tests for K37A decoding. Does not load the model."""
import random
import re
import resource
import signal
import statistics
import struct
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
N = 3908  # 792 + 26*N ends exactly on a 4096-byte page boundary.
STUB = r"""
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>
#include <chrono>
#include <atomic>
static float GGML_FP16_TO_FP32(uint16_t x) {
    _Float16 h; std::memcpy(&h,&x,2); return float(h);
}
"""
MAIN = r"""
int main(int argc,char **argv) {
    if (argc!=5) return 1;
    int n=std::atoi(argv[2]), threads=std::atoi(argv[3]), loops=std::atoi(argv[4]);
    std::vector<std::thread> pool;
    std::vector<float> output(threads*n*160);
    std::atomic<int> ready{0};
    std::atomic<bool> go{false};
    for(int t=0; t<threads; ++t) pool.emplace_back([&,t] {
        ++ready;
        while(!go.load()) std::this_thread::yield();
        for(int h=0; h<loops; ++h) {
            for(int j=0; j<n; ++j) {
                int id=(j*97+t*3)%n;
                if(!k35_read(argv[1],id,&output[(t*n+id)*160])) std::abort();
            }
        }
    });
    while(ready.load()!=threads) std::this_thread::yield();
    auto start=std::chrono::steady_clock::now();
    go=true;
    for(auto &w:pool) w.join();
    double sec=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
    if(loops==1) std::fwrite(output.data(),4,output.size(),stdout);
    else std::printf("%.3f\n",n*threads*loops/sec);
    return 0;
}
"""


def fixture():
    rng = random.Random(728)
    table = [rng.randrange(-1000, 1000)/1024 for _ in range(128)]
    levels = [x/64 for x in range(256)]
    buf = bytearray(struct.pack("<4s5I384e", b"K37A", 160, 4, 5, N, 32, *table, *levels))
    expected = bytearray()
    for i in range(N):
        codes = [rng.randrange(32) for _ in range(40)]
        buf.append(i % 256)
        buf.extend(sum(k << (j*5) for j,k in enumerate(codes)).to_bytes(25, "little"))
        expected.extend(struct.pack("<160f", *(levels[i % 256]*table[k*4+z]
                                                for k in codes for z in range(4))))
    assert len(buf) % 4096 == 0
    return buf, expected


def main():
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    buf, expected = fixture()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        archive = root/"rows.k37a"
        archive.write_bytes(buf)

        def run(exe, threads=1, loops=1, n=N):
            return subprocess.run([exe, archive, str(n), str(threads), str(loops)],
                                  capture_output=True, timeout=30)

        decoders = []
        for name, std in (("k37ple", "c++17"), ("k3ram_ple", "c++11")):
            src = root/(name+".cpp")
            src.write_text(STUB+(HERE/src.name).read_text()+MAIN)
            exe = root/name
            subprocess.run(["g++", "-std="+std, "-O3", "-pthread", src, "-o", exe], check=True)
            decoders.append(exe)
            for threads in (1,4):
                p = run(exe, threads)
                assert p.returncode == 0, p.stderr[-500:]
                assert p.stdout == expected*threads
                rows = re.findall(rb"K37_PLE requests=(\d+) hits=(\d+) misses=(\d+)", p.stderr)
                counts = [int(a) for a,b,c in rows if a == b and c == b"0"]
                assert len(counts) == len(rows) and counts == sorted(counts)
                assert counts[-1] == N*threads
                if threads == 1:
                    assert counts == [1, *range(128,N,128), N]

        for threads in (1,4):
            results = {exe: [] for exe in decoders}
            for trial in range(3):
                for exe in decoders[::(-1)**trial]:
                    p = run(exe, threads, 32)
                    assert p.returncode == 0
                    results[exe].append(float(p.stdout))
            print("Synthetic warm PLE rows/s, threads", threads,
                  {exe.name: round(statistics.median(rates)) for exe,rates in results.items()})

        for bad, n in [(buf, N+1), (buf[:-1], 1), (buf+b"0", 1), (buf[:791], 1),
                       (b"BAD!"+buf[4:], 1), (buf[:24]+b"\x00\x7c"+buf[26:], 1),
                       (buf[:282]+b"\x00\xbc"+buf[284:], 1)]:
            archive.write_bytes(bad)
            p = run(decoders[-1], n=n)
            assert p.returncode == -signal.SIGABRT and b"misses=1" in p.stderr
        print("K37A bit-exact reference, concurrent reads, counters and invalid input tests passed")


if __name__ == "__main__":
    main()
