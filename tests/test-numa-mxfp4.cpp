#include "numa-repack-arithmetic.h"

struct mx_test {
    using weight = block_mxfp4;
    using activation = block_q8_0;
    using activation4 = block_q8_0x4;
    static constexpr bool upstream_layout = true;
    static float scale(const activation & b) { return ggml_fp16_to_fp32(b.d); }
    static constexpr int width = QK_MXFP4, rows = 8;
    static constexpr auto wtype = GGML_TYPE_MXFP4, xtype = GGML_TYPE_Q8_0;
    static constexpr auto supported = ggml_cpu_has_avx2;
    static constexpr auto quantize4 = ggml_quantize_mat_q8_0_4x8;
    static void copy_metadata(activation &, const activation4 &, int) {}

    static void randomize(weight & b, std::mt19937 & rng) {
        for (auto & q : b.qs) q = uint8_t(rng());
        b.e = uint8_t(100 + rng() % 38);
    }

    static double reference(const weight * w, const activation * x, int blocks, double & magnitude) {
        static constexpr double e2m1[] = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
        double sum = 0;
        magnitude = 0;
        for (int b = 0; b < blocks; ++b) {
            double scale = std::ldexp(double(ggml_fp16_to_fp32(x[b].d)), int(w[b].e) - 127);
            for (int i = 0; i < width; ++i) {
                int nibble = (w[b].qs[i % 16] >> (4 * (i / 16))) & 15;
                double term = scale * e2m1[nibble & 7] * x[b].qs[i];
                if (nibble & 8) term = -term;
                sum += term;
                magnitude += std::abs(term);
            }
        }
        return sum;
    }
};

int main(int argc, char ** argv) {
    return numa_repack_test::run<mx_test>(argc, argv);
}
