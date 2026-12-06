#pragma once

// A tile holds sixteen rows of a 256-column Q3_K superblock. Three bytes
// encode eight codes: six occupy the low three bits of each nibble, and
// their spare bits hold the other two codes. Each SIMD dword is one row.
#include "../../repack.h"
#include <immintrin.h>
#include <cstring>

namespace numa_q3 {
constexpr int rows = 16;
struct tile {
    uint8_t qs[8][3][rows][4];
    uint8_t scales[4][3][rows];
    ggml_half d[rows];
};
static_assert(sizeof(tile) == rows * sizeof(block_q3_K), "Q3_K tile must fit the NUMA allocation");

inline int code(const block_q3_K & b, int k) {
    return ((b.qs[(k / 128) * 32 + k % 32] >> (2 * (k / 32 % 4))) & 3) |
           (((b.hmask[k % 32] >> (k / 32)) & 1) << 2);
}

inline void pack_row(tile & out, int r, const block_q3_K & in) {
    out.d[r] = in.d;
    for (int g = 0; g < 16; ++g) {
        const int scale = ((in.scales[g % 8] >> (4 * (g / 8))) & 15) |
                          (((in.scales[8 + g % 4] >> (2 * (g / 4))) & 3) << 4);
        if (g % 4 != 3) {
            out.scales[g / 4][g % 4][r] = scale;
        } else {
            for (int j = 0; j < 3; ++j) {
                out.scales[g / 4][j][r] |= ((scale >> (2 * j)) & 3) << 6;
            }
        }
    }
    for (int g = 0; g < 8; ++g) {
        for (int k = 0; k < 4; ++k) {
            const int pos = 32 * g + k;
            const int tail0 = code(in, pos + 12), tail1 = code(in, pos + 28);
            for (int j = 0; j < 3; ++j) {
                out.qs[g][j][r][k] = code(in, pos + 4*j) | (code(in, pos + 16 + 4*j) << 4) |
                    (((tail0 >> j) & 1) << 3) | (((tail1 >> j) & 1) << 7);
            }
        }
    }
}

// The meta loader can supply strided GGUF rows or a partial-write staging tile.
inline void pack_tile(tile * dst, const char * src, size_t stride, size_t blocks) {
    for (size_t block = 0; block < blocks; ++block) {
        for (int row = 0; row < rows; ++row) {
            block_q3_K weight;
            memcpy(&weight, src + row * stride + block * sizeof(weight), sizeof(weight));
            pack_row(dst[block], row, weight);
        }
    }
}

inline void unpack_row(const tile & in, int r, block_q3_K & out) {
    out = {};
    out.d = in.d[r];
    for (int g = 0; g < 16; ++g) {
        const auto & s = in.scales[g / 4];
        int scale = g%4 == 3 ? (s[0][r] >> 6) | ((s[1][r] >> 6) << 2) | ((s[2][r] >> 6) << 4) : s[g%4][r] & 63;
        out.scales[g % 8] |= (scale & 15) << (4 * (g / 8));
        out.scales[8 + g % 4] |= (scale >> 4) << (2 * (g / 4));
    }
    for (int k = 0; k < 256; ++k) {
        const auto & v = in.qs[k / 32];
        int half = (k % 32) / 16 * 4;
        int j = k / 4 % 4, h = k % 4;
        int q = j == 3 ? ((v[0][r][h] >> (3 + half)) & 1) |
                         (((v[1][r][h] >> (3 + half)) & 1) << 1) |
                         (((v[2][r][h] >> (3 + half)) & 1) << 2) : (v[j][r][h] >> half) & 7;
        out.qs[(k / 128) * 32 + k % 32] |= (q & 3) << (2 * (k / 32 % 4));
        out.hmask[k % 32] |= (q >> 2) << (k / 32);
    }
}

inline __m512i broadcast4(const int8_t * x) {
    int32_t word;
    memcpy(&word, x, sizeof(word));
    return _mm512_set1_epi32(word);
}

inline __m128i scale_bytes(const tile & b, int g) {
    const auto & group = b.scales[g / 4];
    __m128i value;
    if (g%4 != 3) {
        value = _mm_and_si128(_mm_loadu_si128((const __m128i *)group[g%4]), _mm_set1_epi8(63));
    } else {
        const auto high = _mm_set1_epi8(char(0xc0));
        const auto a = _mm_and_si128(high, _mm_loadu_si128((const __m128i *)group[0]));
        const auto c = _mm_and_si128(high, _mm_loadu_si128((const __m128i *)group[1]));
        const auto d = _mm_and_si128(high, _mm_loadu_si128((const __m128i *)group[2]));
        value = _mm_or_si128(_mm_srli_epi16(a,6), _mm_or_si128(_mm_srli_epi16(c,4), _mm_srli_epi16(d,2)));
    }
    return _mm_sub_epi8(value,_mm_set1_epi8(32));
}

template<int batch>
inline void dot(int blocks, const tile * w, const void * activations, float * dst, size_t stride) {
    __m512 sum[batch];
    for (auto & v : sum) v = _mm512_setzero_ps();
    for (int b = 0; b < blocks; ++b) {
        __m512i total[batch];
        for (auto & v : total) v = _mm512_setzero_si512();
        for (int g = 0; g < 8; ++g) {
            const auto select = _mm512_set1_epi8(char(0x88));
            __m512i pair[4];
            for (int j = 0; j < 3; ++j) pair[j] = _mm512_loadu_si512(w[b].qs[g][j]);
            pair[3] = _mm512_or_si512(_mm512_srli_epi16(_mm512_and_si512(pair[0],select),3),
                        _mm512_or_si512(_mm512_srli_epi16(_mm512_and_si512(pair[1],select),2),
                                        _mm512_srli_epi16(_mm512_and_si512(pair[2],select),1)));
            for (int half = 0; half < 2; ++half) {
                const int s = 2*g + half;
                const auto scales = _mm512_cvtepi8_epi32(scale_bytes(w[b],s));
                __m512i q[4];
                for (int j = 0; j < 4; ++j) {
                    q[j] = _mm512_and_si512(half ? _mm512_srli_epi16(pair[j],4) : pair[j], _mm512_set1_epi8(7));
                }
                for (int lane = 0; lane < batch; ++lane) {
                    __m512i pairs = _mm512_setzero_si512();
                    for (int j = 0; j < 4; ++j) {
                        const int pos = s*16 + j*4;
                        const int8_t * x;
                        if constexpr (batch == 1) x = static_cast<const block_q8_K *>(activations)[b].qs + pos;
                        else x = static_cast<const block_q8_Kx4 *>(activations)[b].qs + (pos/8*4+lane)*8 + pos%8;
                        pairs = _mm512_add_epi16(pairs, _mm512_maddubs_epi16(q[j],broadcast4(x)));
                    }
                    int bs;
                    if constexpr (batch == 1) bs = static_cast<const block_q8_K *>(activations)[b].bsums[s];
                    else bs = static_cast<const block_q8_Kx4 *>(activations)[b].bsums[(s/4*4+lane)*4+s%4];
                    const auto centered = _mm512_sub_epi32(_mm512_madd_epi16(pairs,_mm512_set1_epi16(1)), _mm512_set1_epi32(4*bs));
                    total[lane] = _mm512_add_epi32(total[lane], _mm512_mullo_epi32(centered,scales));
                }
            }
        }
        const auto dw = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)w[b].d));
        for (int lane = 0; lane < batch; ++lane) {
            float dx;
            if constexpr (batch == 1) dx = static_cast<const block_q8_K *>(activations)[b].d;
            else dx = static_cast<const block_q8_Kx4 *>(activations)[b].d[lane];
            sum[lane] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(total[lane]), _mm512_mul_ps(dw,_mm512_set1_ps(dx)),sum[lane]);
        }
    }
    for (int lane = 0; lane < batch; ++lane) _mm512_storeu_ps(dst + lane*stride,sum[lane]);
}
}
