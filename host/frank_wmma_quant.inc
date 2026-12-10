// frank_wmma_quant.inc: one 16-byte chunk of the quantization into the fragment layout -- the code of the device kernel
// (host/frank_wmma.cpp, k_quant_frag), shared with its CPU run in test/refcheck.cpp.  CV supplies the conversions: on the GPU
// RDNA4's fp8 instructions, on the CPU host/frank_ref.hpp's.  Internal to the host API (not an interface of its own).
//
// Chunk q is lane l = q % 32 of piece p = (q / 32) % 8 of 64-row group / 64-column block q / 256: row 64 g + 4 (l % 16) + p % 4,
// columns 64 b + 32 (p / 4) + 16 (l / 16) .. + 15 (docs/ABI.md, "The fragment layout"), so consecutive chunks are consecutive 16
// bytes of the buffer.  ACT: the activations (inv = 448 / the batch amax, or 0), else a weight row (inv = 1 / its scale).
// Columns c < K: fp8(x[c] * inv); K .. K + 2 keep: the kept channels idx[j] (frank_wmma.h); beyond, and rows >= R: 0.
// Written by Claude (AI), 2026-12-11.  MIT (LICENSE).
#ifndef FRANK_HD
#define FRANK_HD
#endif

namespace frank_q {

struct f16_t  { uint16_t v; };
struct bf16_t { uint16_t v; };
struct e4m3_t { uint8_t  v; };

template <typename S, bool ACT, typename CV>
FRANK_HD inline void quant_chunk(const S * src, const int64_t R, const int64_t K, const int64_t ld, const int64_t Kg, const int keep,
                                 const int32_t * idx, const float * row_scale, const float inv_batch, const int64_t q, uint32_t w[4]) {
    constexpr bool E4M3 = std::is_same<S, e4m3_t>::value;
    const int64_t KB = Kg >> 6;
    const int l = (int) (q & 31), p = (int) ((q >> 5) & 7);
    const int64_t gb = q >> 8, g = gb / KB, b = gb - g * KB;
    const int64_t r  = 64 * g + 4 * (l & 15) + (p & 3);
    const int64_t c0 = 64 * b + 32 * (p >> 2) + 16 * (l >> 4);
    w[0] = w[1] = w[2] = w[3] = 0u;
    if (r >= R) return;
    const S * row = src + r * ld;
    float inv = inv_batch;
    if constexpr (!ACT && !E4M3) inv = 1.f / row_scale[r];
    if (c0 + 16 <= K) {   // 16 plain values
        if constexpr (E4M3) {
            CV::load16_bytes((const uint8_t *) (row + c0), w);
        } else {
            float v[16];
            CV::load16(row + c0, v);
            for (int i = 0; i < 4; ++i) w[i] = CV::cvt4(v[4 * i] * inv, v[4 * i + 1] * inv, v[4 * i + 2] * inv, v[4 * i + 3] * inv);
        }
        return;
    }
    for (int i = 0; i < 16; ++i) {   // the end of the row: plain values, the kept channels' columns, padding
        const int64_t c = c0 + i;
        uint32_t byte = 0u;
        if (c < K) {
            if constexpr (E4M3) byte = row[c].v;
            else                byte = CV::cvt1(CV::to_f32(row[c]) * inv);
        } else if (c < K + 2 * (int64_t) keep) {
            const bool second = c >= K + keep;   // column K + keep + j, else K + j
            const int64_t ch = idx[second ? c - K - keep : c - K];
            uint32_t qv, res;
            if constexpr (E4M3) {
                qv = row[ch].v; res = 0u;        // an fp8 weight is exact: no residual
            } else {
                const float x = CV::to_f32(row[ch]);
                qv  = CV::cvt1(x * inv);
                res = CV::cvt1(fmaf(x, inv, -CV::dec1(qv)));   // against the exact product: one rounding
            }
            if constexpr (ACT) byte = second ? qv : res;      // activations: the residual at K + j, the value at K + keep + j
            else               byte = second ? res : qv;      // weights: the value at K + j, the residual at K + keep + j
        }
        w[i >> 2] |= byte << (8 * (i & 3));
    }
}

}   // namespace frank_q
