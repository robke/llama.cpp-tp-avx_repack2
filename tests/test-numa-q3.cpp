#include "numa-repack-arithmetic.h"

struct q3_test {
    using weight = block_q3_K;
    using activation = block_q8_K;
    using activation4 = block_q8_Kx4;
    static constexpr bool upstream_layout = false;
    static float scale(const activation & b) { return b.d; }
    static constexpr int width = QK_K, rows = 16;
    static constexpr auto wtype = GGML_TYPE_Q3_K, xtype = GGML_TYPE_Q8_K;
    static bool supported() {
        return ggml_cpu_has_avx512() && __builtin_cpu_supports("avx512bw");
    }
    static constexpr auto quantize4 = ggml_quantize_mat_q8_K_4x8;

    static void copy_metadata(activation & out, const activation4 & tile, int lane) {
        for (int g = 0; g < 16; ++g) out.bsums[g] = tile.bsums[(g / 4 * 4 + lane) * 4 + g % 4];
    }
    static void randomize(weight & b, std::mt19937 & rng) {
        for (auto & v : b.qs) v = uint8_t(rng());
        for (auto & v : b.hmask) v = uint8_t(rng());
        for (auto & v : b.scales) v = uint8_t(rng());
        b.d = ggml_fp32_to_fp16(float(rng() % 1024) / 8192);
    }
    // Decode a canonical GGUF row without using the production codec or dot product.
    static double reference(const block_q3_K * row, const block_q8_K * x, int blocks, double & magnitude) {
        double sum=0;
        magnitude=0;
        for (int b=0;b<blocks;++b) {
            const auto & w=row[b];
            for (int group=0;group<16;++group) {
                const unsigned lo=(w.scales[group%8]>>(group>=8 ? 4 : 0))&15;
                const unsigned hi=(w.scales[8+group%4]>>(2*(group/4)))&3;
                const double scale = (int(lo+16*hi)-32)*double(ggml_fp16_to_fp32(w.d))*x[b].d;
                for (int j=0;j<16;++j) {
                    const int k=group*16+j;
                    int q=(w.qs[(k/128)*32+k%32] >> (2*((k%128)/32)))&3;
                    if ((w.hmask[k%32] & (1u<<(k/32)))==0) q-=4;
                    const double term=scale*q*x[b].qs[k];
                    sum+=term;
                    magnitude+=std::abs(term);
                }
            }
        }
        return sum;
    }
};

int main(int argc, char ** argv) {
    return numa_repack_test::run<q3_test>(argc, argv);
}
