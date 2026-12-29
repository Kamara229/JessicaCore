"""Exercise the actual K11 graph callback on a synthetic, strided batch."""
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
D, K = 2560, 32
MAIN = r'''
#include <sys/resource.h>
#include <cassert>
void ggml_abort(const char *, int, const char *, ...) { std::abort(); }

int main(int argc, char ** argv) {
    const rlimit limit = {0, 0};
    setrlimit(RLIMIT_CORE, &limit);
    assert(argc == 2);
    constexpr int n = 4, d = 2560;
    float inputs[n][d+3] = {}, outputs[n][d+7] = {};
    for (auto & v : inputs) assert(fread(v, sizeof(float), d, stdin) == d);
    ggml_tensor a = {}, dst = {};
    for (auto * t : {&a, &dst}) {
        t->type = GGML_TYPE_F32;
        t->ne[0] = d;
        t->ne[1] = n;
        t->ne[2] = t->ne[3] = 1;
        t->nb[0] = sizeof(float);
    }
    a.nb[1] = sizeof(inputs[0]);
    dst.nb[1] = sizeof(outputs[0]);
    a.data = inputs;
    dst.data = outputs;
    ggml_custom1_op_t fun = k11_apply;
    for (const char * m = argv[1]; *m; ++m) {
        if (*m == '-') {
            assert(std::remove("head") == 0);
            continue;
        }
        FILE * f = std::fopen("mode", "wb");
        assert(f && std::fputc(*m, f) == *m && std::fclose(f) == 0);
        std::memset(outputs, 0, sizeof(outputs));
        for (int ith = 3; ith >= 0; --ith) fun(&dst, &a, ith, 4, nullptr);
        for (auto & y : outputs) {
            assert(fwrite(y, sizeof(float), d, stdout) == d);
            for (int j = d; j < d+7; ++j) assert(y[j] == 0);
        }
    }
}
'''


class Native(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        path = Path(tmp.name)
        src = Path(os.environ.get('K3_LLAMA_SRC', HERE.parents[1]/'upstream'))
        (path/'test.cpp').write_text((HERE/'k11_recur.inc').read_text() + '\n' + MAIN)
        cls.exe = path/'test'
        subprocess.run(['g++', '-std=c++17', '-Wall', '-Wextra', '-Werror', '-O2',
                        '-I'+str(src/'ggml/include'), path/'test.cpp', '-o', cls.exe],
                       check=True, timeout=60)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.h = np.zeros((4, D), dtype='<f4')
        self.h[0, 0] = -2
        self.h[1, :2] = [3, 4]
        self.h[2, 0] = 4
        self.h[3] = self.h[1]
        rng = np.random.default_rng(4321)
        gate = np.zeros(D)
        gate[0] = 1
        self.layers = [np.zeros(D), gate, rng.normal(size=(D, K))*.3,
                       rng.normal(size=(K, K))*.075, rng.normal(size=(K, D))*.0001]

    def head(self, eps=0., cap=.02):
        return struct.pack('<4i4f', 1101, D, K, 4, .1, .8, eps, cap) + b''.join(
            x.astype('<f4').tobytes() for x in self.layers)

    def probe(self, modes, header=None, reject=False):
        if header is not None:
            (self.root/'head').write_bytes(header)
        proc = subprocess.run([self.exe, modes], cwd=self.root, input=self.h.tobytes(),
                              stdout=subprocess.PIPE, env=dict(os.environ, K11_DIR=str(self.root)),
                              timeout=10)
        if reject:
            self.assertLess(proc.returncode, 0)
            return
        self.assertEqual(proc.returncode, 0)
        return np.frombuffer(proc.stdout, '<f4').reshape(-1, 4, D)

    def counter(self):
        data = np.fromfile(self.root/'counter', '<f4').reshape(-1, 4, 3)
        self.assertTrue(np.isfinite(data).all() and np.all(data[:, :, 2] >= 0))
        return data

    def test_identity_capture(self):
        (self.root/'capture').write_bytes(b'+' * (D*8))
        out = self.probe('OTO')
        self.assertEqual(out.tobytes(), self.h.tobytes()*3)
        self.assertEqual((self.root/'capture').read_bytes(), self.h[-1].tobytes())
        np.testing.assert_array_equal(self.counter()[:, :, :2], np.zeros((2, 4, 2)))

    def test_adaptive(self):
        self.layers[0][1] = -.03
        out = self.probe('A-OA', self.head())
        self.assertEqual(out[1].tobytes(), self.h.tobytes())
        self.assertEqual(out[0].tobytes(), out[2].tobytes())
        self.assertEqual(out[0, 1].tobytes(), out[0, 3].tobytes())
        self.assertFalse((self.root/'capture').exists())
        center, gate, w, r, v = (a.astype('f').astype(float) for a in self.layers)
        evidence = self.counter()
        self.assertEqual(evidence.shape, (3, 4, 3))
        for i, h in enumerate(self.h.astype(float)):
            norm = np.linalg.norm(h)
            c = h/norm - center
            score = c @ gate
            count = 0 if score < .1 else 2 if score < .8 else 4
            z = np.zeros(K)
            for _ in range(count):
                z = .5*z + .5*np.tanh(c @ w + z @ r)
            expected = h + norm*(z @ v)
            np.testing.assert_allclose(out[0, i], expected, rtol=2e-6, atol=1e-9)
            self.assertEqual(evidence[0, i, 0], count)
            self.assertAlmostEqual(evidence[0, i, 1], np.linalg.norm(out[0, i]-h)/norm, places=8)

    def test_early_and_cap(self):
        self.layers[-1] *= 500
        out = self.probe('A', self.head(eps=10))[0]
        counter = self.counter()[0]
        np.testing.assert_array_equal(counter[:, 0], [0, 1, 1, 1])
        np.testing.assert_allclose(counter[:, 1], [0, .02, .02, .02], atol=1e-7)
        self.assertEqual(out[0].tobytes(), self.h[0].tobytes())

    def test_bad_inputs(self):
        head = self.head()
        for bad in (head[:-1], head+b'0', b'?' + head[1:], self.head(cap=.1),
                    head[:-4] + struct.pack('<f', np.nan)):
            self.probe('A', bad, reject=True)
        self.probe('?', reject=True)
        self.h[-1, 0] = np.inf
        self.probe('O', reject=True)


if __name__ == '__main__':
    unittest.main()
