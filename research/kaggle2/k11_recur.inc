#include "ggml.h"
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

// One local server, one sequence. Read the mode on every graph invocation
// because the engine can reuse its decode graph across requests.
namespace k11 {
constexpr int d = 2560, k = 32;
static_assert(sizeof(float) == 4, "K11 requires float32");

static FILE * open_local(const char * name, const char * flags) {
    const char * root = std::getenv("K11_DIR");
    GGML_ASSERT(root && *root);
    FILE * f = std::fopen((std::string(root) + "/" + name).c_str(), flags);
    GGML_ASSERT(f);
    return f;
}

static void read_floats(FILE * f, float * a, size_t n) {
    GGML_ASSERT(std::fread(a, sizeof(float), n, f) == n);
    for (size_t i = 0; i < n; ++i) {
        GGML_ASSERT(std::isfinite(a[i]));
    }
}

struct Head {
    float limits[4], center[d], gate[d], input[d*k], recurrent[k*k], output[k*d];

    Head() {
        FILE * f = open_local("head", "rb");
        std::int32_t hdr[4];
        GGML_ASSERT(std::fread(hdr, sizeof(hdr), 1, f) == 1);
        GGML_ASSERT(hdr[0] == 1101 && hdr[1] == d && hdr[2] == k && hdr[3] == 4);
        read_floats(f, limits, 4);
        GGML_ASSERT(limits[0] <= limits[1] && limits[2] >= 0 &&
                    limits[3] > 0 && limits[3] <= 0.02f);
        read_floats(f, center, d);
        read_floats(f, gate, d);
        read_floats(f, input, d*k);
        read_floats(f, recurrent, k*k);
        read_floats(f, output, k*d);
        GGML_ASSERT(std::fgetc(f) == EOF && std::feof(f) && !std::ferror(f));
        GGML_ASSERT(std::fclose(f) == 0);
    }

    int refine(const float * h, float * dst, double norm, float & relative) const {
        double c[d], score = 0;
        for (int i = 0; i < d; ++i) {
            c[i] = h[i] / norm - center[i];
            score += c[i] * gate[i];
        }
        GGML_ASSERT(std::isfinite(score));
        if (score < limits[0]) return 0;
        const int budget = score < limits[1] ? 2 : 4;
        double u[k] = {}, z[k] = {};
        for (int i = 0; i < d; ++i) {
            for (int j = 0; j < k; ++j) u[j] += c[i] * input[i*k+j];
        }
        int steps = 0;
        while (steps < budget) {
            double next[k], movement = 0;
            for (int j = 0; j < k; ++j) {
                double w = u[j];
                for (int i = 0; i < k; ++i) w += z[i] * recurrent[i*k+j];
                next[j] = 0.5 * (z[j] + std::tanh(w));
                const double diff = next[j] - z[j];
                movement += diff * diff;
            }
            std::memcpy(z, next, sizeof(z));
            ++steps;
            if (std::sqrt(movement) <= limits[2]) break;
        }
        double delta[d] = {}, magnitude = 0;
        for (int j = 0; j < k; ++j) {
            for (int i = 0; i < d; ++i) delta[i] += z[j] * output[j*d+i];
        }
        for (double v : delta) magnitude += v * v;
        magnitude = std::sqrt(magnitude);
        GGML_ASSERT(std::isfinite(magnitude));
        const double scale = magnitude > limits[3] ? limits[3] / magnitude : 1.0;
        double changed = 0;
        for (int i = 0; i < d; ++i) {
            const double original = h[i];
            dst[i] = static_cast<float>(original + norm * scale * delta[i]);
            GGML_ASSERT(std::isfinite(dst[i]));
            const double diff = dst[i] - original;
            changed += diff * diff;
        }
        relative = static_cast<float>(std::sqrt(changed) / norm);
        GGML_ASSERT(std::isfinite(relative) && relative <= limits[3] + 1e-6f);
        return steps;
    }
};
} // namespace k11

static void k11_apply(ggml_tensor * dst, const ggml_tensor * a, int ith, int, void *) {
    if (ith != 0) return;
    using namespace k11;
    using Clock = std::chrono::steady_clock;
    const size_t bytes = d * sizeof(float);
    GGML_ASSERT(a && dst && a->data && dst->data && a->ne[1] > 0);
    GGML_ASSERT(a->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(a->ne[0] == d && a->ne[2] == 1 && a->ne[3] == 1);
    GGML_ASSERT(std::memcmp(a->ne, dst->ne, sizeof(a->ne)) == 0);
    GGML_ASSERT(a->nb[0] == sizeof(float) && dst->nb[0] == sizeof(float));
    GGML_ASSERT(a->nb[1] >= bytes && dst->nb[1] >= bytes);
    FILE * control = open_local("mode", "rb");
    const int mode = std::fgetc(control);
    GGML_ASSERT(std::fclose(control) == 0);
    GGML_ASSERT(mode == 'O' || mode == 'T' || mode == 'A');
    FILE * fp = mode == 'T' ? open_local("capture", "wb") : open_local("counter", "ab");
    for (int64_t row = 0; row < a->ne[1]; ++row) {
        const auto start = Clock::now();
        const auto * h = reinterpret_cast<const float *>(static_cast<const char *>(a->data) + row*a->nb[1]);
        auto * y = reinterpret_cast<float *>(static_cast<char *>(dst->data) + row*dst->nb[1]);
        double squared = 0;
        for (int j = 0; j < d; ++j) squared += double(h[j]) * h[j];
        GGML_ASSERT(std::isfinite(squared));
        if (y != h) std::memcpy(y, h, bytes);
        if (mode == 'T') {
            if (row == a->ne[1] - 1) {
                GGML_ASSERT(std::fwrite(h, bytes, 1, fp) == 1);
            }
            continue;
        }
        float record[3] = {};
        if (mode == 'A') {
            static const Head head;
            GGML_ASSERT(squared > 0);
            record[0] = static_cast<float>(head.refine(h, y, std::sqrt(squared), record[1]));
        }
        record[2] = std::chrono::duration<float, std::micro>(Clock::now() - start).count();
        GGML_ASSERT(std::fwrite(record, sizeof(record), 1, fp) == 1);
    }
    GGML_ASSERT(std::fclose(fp) == 0);
}
